# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant MXFP8 and MXFP4 quantization: row independence, replay, an independent torch reference, FlashInfer parity."""

from pathlib import Path

import pytest
import torch

import cudnn
from cudnn.quantize.batch_invariant.layout import unswizzle_sf
from determinism_utils import assert_bitwise, assert_golden, assert_replays
from quant_reference import adversarial_input, e2m1_pack, make_input

pytestmark = pytest.mark.L0

LAYOUTS = ["128x4", "8x4", "linear"]
FORMATS = ["mxfp8", "mxfp4"]
DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def quantize(fmt, x, layout="128x4", **kwargs):
    """Returns the codes as uint8 bytes and the scale bytes as a flat uint8 vector."""
    fn = cudnn.ops.mxfp8_quantize_forward if fmt == "mxfp8" else cudnn.ops.mxfp4_quantize_forward
    codes, sf = fn(x, layout, **kwargs)
    return codes.view(torch.uint8), sf.reshape(-1)


def logical_scales(sf, m, k, layout):
    return unswizzle_sf(sf, m, k, 32, layout)


def reference_codes(fmt, x):
    """TE's MX recipe in torch: UE8M0 ceil of amax * (1 / max_norm), then round-to-nearest-even onto the element grid."""
    from sdpa.mxfp8_quant import e8m0_ceil, exp2_rcp

    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    max_norm = 448.0 if fmt == "mxfp8" else 6.0
    e = e8m0_ceil(blocks.abs().amax(-1) * torch.tensor(1.0 / max_norm, dtype=torch.float32, device=x.device))
    scaled = (blocks * exp2_rcp(e).unsqueeze(-1)).clamp(-max_norm, max_norm)
    if fmt == "mxfp8":
        return scaled.to(torch.float8_e4m3fn).reshape(m, k).view(torch.uint8), e
    return e2m1_pack(scaled), e


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("fmt", FORMATS)
def test_rows_are_independent_of_the_batch(quant_device, fmt, dtype, layout):
    m, k = 135, 1056  # M crosses a 128-row tile; K = 33 scale blocks pads the 4-column scale tile
    x = make_input(quant_device, dtype, m, k, 11)
    snapshot = assert_replays(lambda: dict(zip(("codes", "sf"), quantize(fmt, x, layout))))
    codes, sf = snapshot["codes"], snapshot["sf"]
    scales = logical_scales(sf, m, k, layout)

    rows = [129, 0, 129, 134, 17]
    c2, s2 = quantize(fmt, x[rows], layout)
    assert_bitwise({"codes": c2, "scales": logical_scales(s2, len(rows), k, layout)}, {"codes": codes[rows], "scales": scales[rows]}, "reorder and duplicate")
    c1, s1 = quantize(fmt, x[129:130], layout)
    assert_bitwise({"codes": c1, "scales": logical_scales(s1, 1, k, layout)}, {"codes": codes[129:130], "scales": scales[129:130]}, "rollout row")

    # The other rows change; this row does not.
    y = x.clone()
    y[:129] = make_input(quant_device, dtype, 129, k, 12)
    c3, s3 = quantize(fmt, y, layout)
    assert_bitwise({"codes": c3[129:], "scales": logical_scales(s3, m, k, layout)[129:]}, {"codes": codes[129:], "scales": scales[129:]}, "neighbours changed")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("fmt", FORMATS)
def test_matches_independent_torch_reference(quant_device, fmt, dtype):
    m, k = 70, 512
    x = make_input(quant_device, dtype, m, k, 21)
    codes, sf = quantize(fmt, x, "linear")
    ref_codes, ref_e = reference_codes(fmt, x)
    assert_bitwise({"scales": sf.view(m, k // 32)}, {"scales": ref_e}, "scale bytes")
    assert_bitwise({"codes": codes.reshape(m, -1)}, {"codes": ref_codes.reshape(m, -1)}, "codes")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("fmt", FORMATS)
def test_matches_flashinfer_batch_invariant(quant_device, fmt, dtype, layout):
    flashinfer = pytest.importorskip("flashinfer")
    if fmt == "mxfp4" and dtype == torch.float32:
        pytest.skip("FlashInfer's MXFP4 quantizer takes 16-bit inputs")
    fl = {"128x4": flashinfer.SfLayout.layout_128x4, "8x4": flashinfer.SfLayout.layout_8x4, "linear": flashinfer.SfLayout.layout_linear}[layout]
    for m, k in ((1, 32), (5, 128), (300, 4096)):
        x = make_input(quant_device, dtype, m, k, 31)
        if fmt == "mxfp8":
            want = flashinfer.mxfp8_quantize(x, sf_swizzle_layout=fl, backend="auto", batch_invariant=True)
        else:
            want = flashinfer.mxfp4_quantize(x, sfLayout=fl, backend="auto", batch_invariant=True)
        fn = cudnn.ops.mxfp8_quantize_forward if fmt == "mxfp8" else cudnn.ops.mxfp4_quantize_forward
        got = fn(x, layout)
        assert_bitwise({"codes": got[0].view(torch.uint8), "sf": got[1]}, {"codes": want[0].view(torch.uint8), "sf": want[1]}, f"{fmt} M={m} K={k}")


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("fmt", FORMATS)
def test_boundary_inputs_match_independent_torch_reference(quant_device, fmt, dtype):
    # Zero and signed-zero blocks, subnormal and near-max values, rounding midpoints, a wide exponent range and outliers.
    m, k = 64, 512
    x = adversarial_input(quant_device, dtype, m, k, 91)
    codes, sf = quantize(fmt, x, "linear")
    ref_codes, ref_e = reference_codes(fmt, x)
    assert_bitwise({"scales": sf.view(m, k // 32)}, {"scales": ref_e}, "scale bytes")
    assert_bitwise({"codes": codes.reshape(m, -1)}, {"codes": ref_codes.reshape(m, -1)}, "codes")


@pytest.mark.parametrize("nonfinite", [False, True], ids=["finite", "with_inf_nan"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_boundary_rows_are_independent_of_the_batch(quant_device, fmt, layout, nonfinite):
    # A row holding inf or NaN must neither change nor be changed by its neighbours.
    m, k = 135, 1056
    x = adversarial_input(quant_device, torch.bfloat16, m, k, 92, nonfinite)
    codes, sf = assert_replays(lambda: dict(zip(("codes", "sf"), quantize(fmt, x, layout)))).values()
    scales = logical_scales(sf, m, k, layout)
    for rows in ([129, 0, 129, 134, 17], [5], list(range(m - 1, -1, -1))):
        c, s = quantize(fmt, x[rows], layout)
        assert_bitwise({"codes": c, "scales": logical_scales(s, len(rows), k, layout)}, {"codes": codes[rows], "scales": scales[rows]}, f"rows {rows[:3]}")


@pytest.mark.parametrize("nonfinite", [False, True], ids=["finite", "with_inf_nan"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("fmt", FORMATS)
def test_boundary_inputs_match_flashinfer_batch_invariant(quant_device, fmt, dtype, layout, nonfinite):
    flashinfer = pytest.importorskip("flashinfer")
    if fmt == "mxfp4" and dtype == torch.float32:
        pytest.skip("FlashInfer's MXFP4 quantizer takes 16-bit inputs")
    fl = {"128x4": flashinfer.SfLayout.layout_128x4, "8x4": flashinfer.SfLayout.layout_8x4, "linear": flashinfer.SfLayout.layout_linear}[layout]
    x = adversarial_input(quant_device, dtype, 70, 1056, 93, nonfinite)
    if fmt == "mxfp8":
        want = flashinfer.mxfp8_quantize(x, sf_swizzle_layout=fl, backend="auto", batch_invariant=True)
    else:
        want = flashinfer.mxfp4_quantize(x, sfLayout=fl, backend="auto", batch_invariant=True)
    fn = cudnn.ops.mxfp8_quantize_forward if fmt == "mxfp8" else cudnn.ops.mxfp4_quantize_forward
    got = fn(x, layout)
    assert_bitwise({"codes": got[0].view(torch.uint8), "sf": got[1]}, {"codes": want[0].view(torch.uint8), "sf": want[1]}, f"{fmt} boundary")


@pytest.mark.parametrize("fmt", FORMATS)
def test_quantizes_on_the_current_stream(quant_device, fmt):
    x = make_input(quant_device, torch.bfloat16, 64, 4096, 41)
    expected = quantize(fmt, x)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        y = torch.zeros_like(x)
        torch.cuda._sleep(50_000_000)  # keep the fill pending on the side stream while the quantizer is enqueued
        y.copy_(x)
        got = quantize(fmt, y)
    side.synchronize()
    assert_bitwise({"codes": got[0], "sf": got[1]}, {"codes": expected[0], "sf": expected[1]}, "side stream")


@pytest.mark.parametrize("fmt", FORMATS)
def test_strided_and_misaligned_inputs(quant_device, fmt):
    wide = make_input(quant_device, torch.bfloat16, 40, 160, 51)
    view = wide[:, 32:96]  # a row stride of 160 elements and a 64-byte offset
    odd = torch.empty(40 * 64 + 8, device=quant_device, dtype=torch.bfloat16)[8:].view(40, 64)  # 16-byte offset
    odd.copy_(view)
    shifted = torch.empty(40 * 64 + 1, device=quant_device, dtype=torch.bfloat16)[1:].view(40, 64)  # 2-byte offset
    shifted.copy_(view)
    want = quantize(fmt, view.contiguous())
    for name, t in (("strided", view), ("offset16", odd), ("offset2", shifted)):
        got = quantize(fmt, t)
        assert_bitwise({"codes": got[0], "sf": got[1]}, {"codes": want[0], "sf": want[1]}, name)


def test_mxfp8_pads_k_to_the_alignment(quant_device):
    x = make_input(quant_device, torch.bfloat16, 7, 96, 61)
    codes, sf = cudnn.ops.mxfp8_quantize_forward(x, "linear", alignment=128)
    assert codes.shape == (7, 128) and codes.dtype == torch.float8_e4m3fn
    plain, plain_sf = quantize("mxfp8", x, "linear")
    assert_bitwise({"codes": codes.view(torch.uint8)[:, :96]}, {"codes": plain}, "payload")
    assert not codes.view(torch.uint8)[:, 96:].any() and not sf.view(7, 4)[:, 3].any(), "padding is zero bytes under a zero scale"


@pytest.mark.parametrize("fmt", FORMATS)
def test_empty_batch_and_leading_dims(quant_device, fmt):
    fn = cudnn.ops.mxfp8_quantize_forward if fmt == "mxfp8" else cudnn.ops.mxfp4_quantize_forward
    codes, sf = fn(torch.empty(0, 64, device=quant_device, dtype=torch.bfloat16))
    assert codes.shape[0] == 0 and codes.shape[-1] == (64 if fmt == "mxfp8" else 32)
    x = make_input(quant_device, torch.bfloat16, 24, 128, 71)
    flat = quantize(fmt, x, "linear")
    cube = fn(x.view(2, 12, 128), "linear")
    assert cube[0].shape[:2] == (2, 12)
    assert_bitwise(
        {"codes": cube[0].reshape(24, -1).view(torch.uint8), "sf": cube[1].reshape(-1)}, {"codes": flat[0].reshape(24, -1), "sf": flat[1]}, "leading dims"
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_unsupported_inputs_raise(quant_device, fmt):
    fn = cudnn.ops.mxfp8_quantize_forward if fmt == "mxfp8" else cudnn.ops.mxfp4_quantize_forward
    good = torch.ones(4, 64, device=quant_device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="K"):
        fn(torch.ones(4, 48, device=quant_device, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="dtype"):
        fn(good.double())
    with pytest.raises(ValueError, match="layout"):
        fn(good, "64x4")
    with pytest.raises(ValueError, match="CUDA"):
        fn(good.cpu())


@pytest.mark.parametrize("fmt", FORMATS)
def test_golden(quant_device, fmt):
    # Dyadic inputs keep the golden independent of the generator's float stream.
    g = torch.Generator().manual_seed(81)
    x = (torch.randint(-64, 65, (9, 96), generator=g).float() / 8).to(device=quant_device, dtype=torch.bfloat16)
    codes, sf = quantize(fmt, x, "128x4")
    ref_codes, _ = reference_codes(fmt, x)
    assert_bitwise({"codes": codes.reshape(9, -1)}, {"codes": ref_codes.reshape(9, -1)}, "independent reference")
    assert_golden(f"batch_invariant_{fmt}_quantize_bf16_128x4", {"x": x}, {"codes": codes, "sf": sf}, baseline_dir=Path(__file__).with_name("goldens"))


@pytest.mark.parametrize("fmt", FORMATS)
def test_golden_boundary_inputs(quant_device, fmt):
    # Boundary families built from float32 values that bf16 holds exactly, so the golden does not depend on the generator's float stream.
    x = adversarial_input("cpu", torch.bfloat16, 16, 256, 82).to(quant_device)
    codes, sf = quantize(fmt, x, "128x4")
    ref_codes, _ = reference_codes(fmt, x)
    assert_bitwise({"codes": codes.reshape(16, -1)}, {"codes": ref_codes.reshape(16, -1)}, "independent reference")
    assert_golden(f"batch_invariant_{fmt}_quantize_boundary_bf16_128x4", {"x": x}, {"codes": codes, "sf": sf}, baseline_dir=Path(__file__).with_name("goldens"))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_mx_masked_rows_preserve_dead_codes_and_zero_scales(quant_device, fmt, layout):
    from cudnn.quantize.batch_invariant.api import mx_quantize
    from cudnn.quantize.batch_invariant.mx_spec import MXFP4, MXFP8

    m, k = 135, 256
    x = make_input(quant_device, torch.bfloat16, m, k, 99)
    valid = torch.tensor([(r if r % 3 != 1 else -1) for r in range(m)], dtype=torch.int32, device=quant_device)
    mx_fmt = MXFP8 if fmt == "mxfp8" else MXFP4
    kbytes = k if fmt == "mxfp8" else k // 2
    codes_out = torch.full((m, kbytes), 0x5A, dtype=torch.uint8, device=quant_device)
    sf_out = torch.full(
        (logical_scales(torch.zeros(128 * 16 * 4, dtype=torch.uint8, device=quant_device), m, k, layout).numel() * 4,),
        0xFF,
        dtype=torch.uint8,
        device=quant_device,
    )
    codes, sf = mx_quantize(x, mx_fmt, layout, out=(codes_out, sf_out), valid=valid)
    want_codes, want_sf = mx_quantize(x, mx_fmt, layout)
    live = valid >= 0
    assert_bitwise({"codes": codes[live]}, {"codes": want_codes[live]}, "live codes")
    assert bool((codes[~live] == 0x5A).all()), "dead rows must not overwrite caller codes"
    scales = logical_scales(sf, m, k, layout)
    want_scales = logical_scales(want_sf, m, k, layout)
    assert_bitwise({"scales": scales[live]}, {"scales": want_scales[live]}, "live scales")
    assert not scales[~live].any(), "dead rows must write zero scale bytes"
    misaligned = torch.empty(m * kbytes + 1, dtype=torch.uint8, device=quant_device)[1:].view(m, kbytes)
    with pytest.raises(ValueError, match="16-byte aligned"):
        mx_quantize(x, mx_fmt, layout, out=(misaligned, sf_out), valid=valid)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_mxfp8_public_allocating_masked_zeroes_dead_rows_and_replays(quant_device, layout):
    """Allocating ``mxfp8_quantize_forward(..., valid=valid)`` writes deterministic zero code bytes and zero scale bytes on
    inactive rows (including across ``alignment`` padding and poisoned allocator storage) and replays bitwise under CUDA
    Graph capture."""
    m, k, align = 128, 224, 256
    x = make_input(quant_device, torch.bfloat16, m, k, 107)
    valid = torch.tensor([(r if r % 2 == 0 else -1) for r in range(m)], dtype=torch.int32, device=quant_device)
    live = valid >= 0
    # Poison inactive input rows with NaNs and seed the caching allocator with 0x7F bytes of the exact output shape.
    x_masked = x.clone()
    x_masked[~live] = float("nan")
    poison = torch.full((m, align), 0x7F, dtype=torch.uint8, device=quant_device)
    del poison

    ref_q, ref_sf = cudnn.ops.mxfp8_quantize_forward(x, layout, alignment=align)
    got_q, got_sf = cudnn.ops.mxfp8_quantize_forward(x_masked, layout, alignment=align, valid=valid)
    got_u8 = got_q.view(torch.uint8)
    assert not torch.isnan(got_q).any(), "inactive rows must never leak NaNs from poisoned allocator storage"
    assert_bitwise({"live_codes": got_u8[live]}, {"live_codes": ref_q.view(torch.uint8)[live]}, "live codes")
    assert not got_u8[~live].any(), "inactive rows must emit zero code bytes across all padded_K columns"
    assert not got_u8[:, k:].any(), "alignment padding columns must be zero on every row"
    scales = logical_scales(got_sf, m, align, layout)
    ref_scales = logical_scales(ref_sf, m, align, layout)
    assert_bitwise({"live_scales": scales[live]}, {"live_scales": ref_scales[live]}, "live scales")
    assert not scales[~live].any(), "inactive rows must emit zero scale bytes"
    with pytest.raises(ValueError, match="1-D contiguous int32"):
        cudnn.ops.mxfp8_quantize_forward(x_masked, layout, alignment=align, valid=valid.view(m, 1))

    def run_public():
        q, s = cudnn.ops.mxfp8_quantize_forward(x_masked, layout, alignment=align, valid=valid)
        return {"codes": q.view(torch.uint8), "sf": s}

    assert_replays(run_public)

    # CUDA Graph replay with poisoned output buffers between replays.
    cap_stream = torch.cuda.Stream(device=quant_device)
    cap_stream.wait_stream(torch.cuda.current_stream(quant_device))
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(cap_stream):
            cap_q, cap_sf = cudnn.ops.mxfp8_quantize_forward(x_masked, layout, alignment=align, valid=valid)
        cap_stream.synchronize()
        with torch.cuda.graph(g, stream=cap_stream):
            cap_q, cap_sf = cudnn.ops.mxfp8_quantize_forward(x_masked, layout, alignment=align, valid=valid)
        cap_q.view(torch.uint8).fill_(0x7F)
        cap_sf.fill_(0xFF)
        g.replay()
        cap_stream.synchronize()
        assert_bitwise({"codes": cap_q.view(torch.uint8), "sf": cap_sf}, {"codes": got_u8, "sf": got_sf}, "masked graph replay")
    finally:
        g.reset()


@pytest.mark.host_only_test
def test_mx_tile_grid_y_boundary():
    from cudnn.quantize.batch_invariant import mx_schedule as MS

    k = 1024
    ok = MS.default_config(65535 * 128, k, 2, 148, "128x4")
    over = MS.default_config(65535 * 128 + 1, k, 2, 148, "128x4")
    assert ok.mode == "tile" and over.mode == "row"
