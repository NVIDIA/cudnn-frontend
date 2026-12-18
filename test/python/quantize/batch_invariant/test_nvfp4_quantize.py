# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant NVFP4 quantization, per tensor and per token (plain and 4over6): row independence, replay, an independent torch reference, FlashInfer parity."""

from enum import IntEnum
import math
from pathlib import Path
import threading

import pytest
import torch

import cudnn
from cudnn.quantize.batch_invariant import const_tensor as CT
from cudnn.quantize.batch_invariant import nvfp4_schedule as C
from cudnn.quantize.batch_invariant import nvfp4_spec as S
from cudnn.quantize.batch_invariant.api import _rows
from cudnn.quantize.batch_invariant.fp_interface import exact as fp32
from cudnn.quantize.batch_invariant.layout import unswizzle_sf
from cudnn.quantize.batch_invariant.nvfp4_api import nvfp4_quantize_rows, recipe_of
from cudnn.quantize.batch_invariant.nvfp4_spec import Recipe
from determinism_utils import assert_bitwise, assert_golden, assert_replays
from quant_reference import adversarial_input, make_input, nvfp4_exact_rows, nvfp4_reference

LAYOUTS = ["128x4", "8x4", "linear"]
DTYPES = [torch.bfloat16, torch.float16, torch.float32]
INV_BASE = 1.0 / (448 * 6)
MODES = [False, True]
MODE_IDS = ["per_tensor", "per_token"]


def global_scale(per_token):
    return INV_BASE if per_token else 0.37


def quantize(x, layout="128x4", per_token=False, scale=None, **kwargs):
    """Returns the codes and the flat scale bytes, plus the per-token scale vector when there is one."""
    out = cudnn.ops.nvfp4_quantize_forward(x, global_scale(per_token) if scale is None else scale, layout, per_token=per_token, **kwargs)
    fp4, sf, *rest = out
    return (fp4, sf.reshape(-1), *rest)


def logical_scales(sf, m, k, layout):
    return unswizzle_sf(sf, m, k, 16, layout)


def as_outputs(out, m, k, layout):
    named = {"codes": out[0], "scales": logical_scales(out[1], m, k, layout)}
    if len(out) == 3:
        named["per_token_scale"] = out[2]
    return named


@pytest.mark.L0
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_rows_are_independent_of_the_batch(quant_device, per_token, dtype, layout):
    m, k = 135, 1056  # M crosses a 128-row tile; K = 66 scale blocks pads the 4-column scale tile
    x = make_input(quant_device, dtype, m, k, 11)
    out = assert_replays(lambda: dict(zip(("codes", "sf", "pts")[: 3 if per_token else 2], quantize(x, layout, per_token))))
    full = {"codes": out["codes"], "scales": logical_scales(out["sf"], m, k, layout)}
    if per_token:
        full["per_token_scale"] = out["pts"]

    def rows_of(idx):
        return {name: value[idx] for name, value in full.items()}

    rows = [129, 0, 129, 134, 17]
    assert_bitwise(as_outputs(quantize(x[rows], layout, per_token), len(rows), k, layout), rows_of(rows), "reorder and duplicate")
    assert_bitwise(as_outputs(quantize(x[129:130], layout, per_token), 1, k, layout), rows_of(slice(129, 130)), "rollout row")

    # The other rows change; this row does not.
    y = x.clone()
    y[:129] = make_input(quant_device, dtype, 129, k, 12)
    assert_bitwise({n: v[129:] for n, v in as_outputs(quantize(y, layout, per_token), m, k, layout).items()}, rows_of(slice(129, None)), "neighbours changed")


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_matches_independent_torch_reference(quant_device, per_token, dtype):
    m, k = 70, 512
    x = make_input(quant_device, dtype, m, k, 21)
    codes, sf, *extra = quantize(x, "linear", per_token)
    want = nvfp4_reference(x, global_scale(per_token), per_token)
    assert_bitwise({"scales": sf.view(m, k // 16)}, {"scales": want[1]}, "scale bytes")
    assert_bitwise({"codes": codes}, {"codes": want[0]}, "codes")
    if per_token:
        assert_bitwise({"pts": extra[0]}, {"pts": want[2]}, "per-token scale")


@pytest.mark.L0
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_matches_flashinfer_batch_invariant(quant_device, per_token, dtype, layout):
    flashinfer = pytest.importorskip("flashinfer")
    fl = {"128x4": flashinfer.SfLayout.layout_128x4, "8x4": flashinfer.SfLayout.layout_8x4, "linear": flashinfer.SfLayout.layout_linear}[layout]
    for m, k in ((1, 16), (5, 128), (300, 4096)):
        x = make_input(quant_device, dtype, m, k, 31)
        want = flashinfer.nvfp4_quantize(x, global_scale(per_token), sfLayout=fl, per_token_activation=per_token, backend="auto", batch_invariant=True)
        got = cudnn.ops.nvfp4_quantize_forward(x, global_scale(per_token), layout, per_token=per_token)
        assert len(got) == len(want)
        assert_bitwise({str(i): g for i, g in enumerate(got)}, {str(i): w for i, w in enumerate(want)}, f"M={m} K={k}")


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_boundary_inputs_match_independent_torch_reference(quant_device, per_token, dtype):
    # Zero and signed-zero blocks, subnormal and near-max values, rounding midpoints, a wide exponent range and outliers.
    m, k = 64, 512
    x = adversarial_input(quant_device, dtype, m, k, 91)
    codes, sf, *extra = quantize(x, "linear", per_token)
    want = nvfp4_reference(x, global_scale(per_token), per_token)
    assert_bitwise({"scales": sf.view(m, k // 16)}, {"scales": want[1]}, "scale bytes")
    assert_bitwise({"codes": codes}, {"codes": want[0]}, "codes")
    if per_token:
        assert_bitwise({"pts": extra[0]}, {"pts": want[2]}, "per-token scale")


@pytest.mark.L0
@pytest.mark.parametrize("nonfinite", [False, True], ids=["finite", "with_inf_nan"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_boundary_rows_are_independent_of_the_batch(quant_device, per_token, layout, nonfinite):
    # A row holding inf or NaN must neither change nor be changed by its neighbours.
    m, k = 135, 1056
    x = adversarial_input(quant_device, torch.bfloat16, m, k, 92, nonfinite)
    out = assert_replays(lambda: dict(zip(("codes", "sf", "pts")[: 3 if per_token else 2], quantize(x, layout, per_token))))
    full = {"codes": out["codes"], "scales": logical_scales(out["sf"], m, k, layout)}
    if per_token:
        full["per_token_scale"] = out["pts"]
    for rows in ([129, 0, 129, 134, 17], [5], list(range(m - 1, -1, -1))):
        assert_bitwise(as_outputs(quantize(x[rows], layout, per_token), len(rows), k, layout), {n: v[rows] for n, v in full.items()}, f"rows {rows[:3]}")


@pytest.mark.L0
@pytest.mark.parametrize("nonfinite", [False, True], ids=["finite", "with_inf_nan"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_boundary_inputs_match_flashinfer_batch_invariant(quant_device, per_token, dtype, layout, nonfinite):
    flashinfer = pytest.importorskip("flashinfer")
    fl = {"128x4": flashinfer.SfLayout.layout_128x4, "8x4": flashinfer.SfLayout.layout_8x4, "linear": flashinfer.SfLayout.layout_linear}[layout]
    x = adversarial_input(quant_device, dtype, 70, 1056, 93, nonfinite)
    want = flashinfer.nvfp4_quantize(x, global_scale(per_token), sfLayout=fl, per_token_activation=per_token, backend="auto", batch_invariant=True)
    got = cudnn.ops.nvfp4_quantize_forward(x, global_scale(per_token), layout, per_token=per_token)
    assert len(got) == len(want)
    assert_bitwise({str(i): g for i, g in enumerate(got)}, {str(i): w for i, w in enumerate(want)}, "boundary")


@pytest.mark.L0
def test_global_scale_forms_agree(quant_device):
    x = make_input(quant_device, torch.bfloat16, 33, 256, 41)
    host = quantize(x, scale=0.37)
    device = quantize(x, scale=torch.tensor([0.37], dtype=torch.float32, device=quant_device))
    on_cpu = quantize(x, scale=torch.tensor(0.37))
    for name, other in (("device tensor", device), ("cpu tensor", on_cpu)):
        assert_bitwise({"codes": other[0], "sf": other[1]}, {"codes": host[0], "sf": host[1]}, name)


@pytest.mark.L0
def test_global_scale_changes_the_block_scales(quant_device):
    x = make_input(quant_device, torch.bfloat16, 8, 256, 42)
    a, b = quantize(x, scale=0.37), quantize(x, scale=0.74)
    assert not torch.equal(a[1], b[1]), "the global scale is an input of the per-tensor class"


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_quantizes_on_the_current_stream(quant_device, per_token):
    x = make_input(quant_device, torch.bfloat16, 64, 4096, 43)
    expected = quantize(x, per_token=per_token)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        y = torch.zeros_like(x)
        torch.cuda._sleep(50_000_000)  # keep the fill pending on the side stream while the quantizer is enqueued
        y.copy_(x)
        got = quantize(y, per_token=per_token)
    side.synchronize()
    assert_bitwise({str(i): g for i, g in enumerate(got)}, {str(i): w for i, w in enumerate(expected)}, "side stream")


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_strided_and_misaligned_inputs(quant_device, per_token):
    wide = make_input(quant_device, torch.bfloat16, 40, 160, 51)
    view = wide[:, 32:96]  # a row stride of 160 elements and a 64-byte offset
    shifted = torch.empty(40 * 64 + 1, device=quant_device, dtype=torch.bfloat16)[1:].view(40, 64)  # 2-byte offset
    shifted.copy_(view)
    want = quantize(view.contiguous(), per_token=per_token)
    for name, t in (("strided", view), ("offset2", shifted)):
        got = quantize(t, per_token=per_token)
        assert_bitwise({str(i): g for i, g in enumerate(got)}, {str(i): w for i, w in enumerate(want)}, name)


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_empty_batch_and_leading_dims(quant_device, per_token):
    empty = cudnn.ops.nvfp4_quantize_forward(torch.empty(0, 64, device=quant_device, dtype=torch.bfloat16), global_scale(per_token), per_token=per_token)
    assert empty[0].shape == (0, 32) and len(empty) == (3 if per_token else 2)
    x = make_input(quant_device, torch.bfloat16, 24, 128, 71)
    flat = quantize(x, "linear", per_token)
    cube = quantize(x.view(2, 12, 128), "linear", per_token)
    assert cube[0].shape == (2, 12, 64)
    assert_bitwise(
        {"codes": cube[0].reshape(24, 64), "sf": cube[1], **({"pts": cube[2]} if per_token else {})},
        {"codes": flat[0], "sf": flat[1], **({"pts": flat[2]} if per_token else {})},
        "leading dims",
    )


@pytest.mark.L0
def test_unsupported_inputs_raise(quant_device):
    fn = cudnn.ops.nvfp4_quantize_forward
    good = torch.ones(4, 64, device=quant_device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="K"):
        fn(torch.ones(4, 24, device=quant_device, dtype=torch.bfloat16), 1.0)
    with pytest.raises(ValueError, match="dtype"):
        fn(good.double(), 1.0)
    with pytest.raises(ValueError, match="layout"):
        fn(good, 1.0, "64x4")
    with pytest.raises(ValueError, match="global scale"):
        fn(good, torch.ones(2, device=quant_device))
    with pytest.raises(ValueError, match="CUDA"):
        fn(good.cpu(), 1.0)


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_golden(quant_device, per_token):
    # Dyadic inputs keep the golden independent of the generator's float stream.
    g = torch.Generator().manual_seed(81)
    x = (torch.randint(-64, 65, (9, 96), generator=g).float() / 8).to(device=quant_device, dtype=torch.bfloat16)
    codes, sf, *extra = quantize(x, "128x4", per_token)
    want = nvfp4_reference(x, global_scale(per_token), per_token)
    assert_bitwise({"codes": codes}, {"codes": want[0]}, "independent reference")
    outputs = {"codes": codes, "sf": sf, **({"per_token_scale": extra[0]} if per_token else {})}
    assert_golden(
        f"batch_invariant_nvfp4_quantize_{'per_token' if per_token else 'per_tensor'}_bf16_128x4",
        {"x": x},
        outputs,
        baseline_dir=Path(__file__).with_name("goldens"),
    )


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_golden_boundary_inputs(quant_device, per_token):
    # Boundary families built from float32 values that bf16 holds exactly, so the golden does not depend on the generator's float stream.
    x = adversarial_input("cpu", torch.bfloat16, 16, 256, 82).to(quant_device)
    codes, sf, *extra = quantize(x, "128x4", per_token)
    want = nvfp4_reference(x, global_scale(per_token), per_token)
    assert_bitwise({"codes": codes}, {"codes": want[0]}, "independent reference")
    outputs = {"codes": codes, "sf": sf, **({"per_token_scale": extra[0]} if per_token else {})}
    assert_golden(
        f"batch_invariant_nvfp4_quantize_boundary_{'per_token' if per_token else 'per_tensor'}_bf16_128x4",
        {"x": x},
        outputs,
        baseline_dir=Path(__file__).with_name("goldens"),
    )


# ----------------------------------------------------------------------------- #9912: constant cache & host-sync / capture contract
@pytest.mark.L0
def test_global_scale_forms_and_float_scale_cache(quant_device):
    x = adversarial_input(quant_device, torch.bfloat16, 130, 1024, 7)
    gs = 0.37
    ref = quantize(x, scale=gs)
    gs_t = torch.full((1,), gs, dtype=torch.float32, device=quant_device)
    wide = torch.tensor([gs, 0.0], dtype=torch.float32, device=quant_device)
    for name, form in (("1d_fp32", gs_t), ("0d_fp32", gs_t[0]), ("fp64", gs_t.double()), ("cpu", gs_t.cpu()), ("slice", wide[:1])):
        got = quantize(x, scale=form)
        assert_bitwise({"codes": got[0], "sf": got[1]}, {"codes": ref[0], "sf": ref[1]}, name)

    # Warm the kernel before testing cross-stream constant ordering and sync-debug.
    v = gs * (1.0 + 2.0**-12)
    ref_v = quantize(x, scale=torch.full((1,), v, dtype=torch.float32, device=quant_device))
    torch.cuda.synchronize(quant_device)
    stream_a = torch.cuda.Stream(device=quant_device)
    stream_b = torch.cuda.Stream(device=quant_device)
    stream_a.wait_stream(torch.cuda.current_stream(quant_device))
    stream_b.wait_stream(torch.cuda.current_stream(quant_device))
    with torch.cuda.stream(stream_a):
        if hasattr(torch.cuda, "_sleep"):
            torch.cuda._sleep(80_000_000)
        else:
            busy = torch.randn(4096, 4096, device=quant_device)
            busy = busy @ busy
        out_a = cudnn.ops.nvfp4_quantize_forward(x, v)
    with torch.cuda.stream(stream_b):
        torch.cuda.set_sync_debug_mode("error")
        try:
            out_b = cudnn.ops.nvfp4_quantize_forward(x, v)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize(quant_device)
    assert_bitwise({"codes": out_a[0], "sf": out_a[1].reshape(-1)}, {"codes": ref_v[0], "sf": ref_v[1]}, "creating stream")
    assert_bitwise({"codes": out_b[0], "sf": out_b[1].reshape(-1)}, {"codes": ref_v[0], "sf": ref_v[1]}, "consuming side stream")

    # CUDA-graph capture bypasses the cache and captures its own fill without host sync.
    w = gs * (1.0 + 2.0**-11)
    ref_w = quantize(x, scale=torch.full((1,), w, dtype=torch.float32, device=quant_device))
    cap_stream = torch.cuda.Stream(device=quant_device)
    cap_stream.wait_stream(torch.cuda.current_stream(quant_device))
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(cap_stream):
            outs = cudnn.ops.nvfp4_quantize_forward(x, w)
        cap_stream.synchronize()
        with torch.cuda.graph(g, stream=cap_stream):
            torch.cuda.set_sync_debug_mode("error")
            try:
                outs = cudnn.ops.nvfp4_quantize_forward(x, w)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        for _ in range(2):
            for o in outs:
                o.view(torch.uint8).fill_(0xA5)
            g.replay()
            cap_stream.synchronize()
            assert_bitwise({"codes": outs[0], "sf": outs[1].reshape(-1)}, {"codes": ref_w[0], "sf": ref_w[1]}, "cuda graph replay")
    finally:
        g.reset()


@pytest.mark.L0
def test_float_scale_cache_keys_bound_and_single_publication(quant_device):
    x = adversarial_input(quant_device, torch.bfloat16, 37, 256, 11, nonfinite=True)
    for z in (0.0, -0.0):
        zt = torch.tensor([z], dtype=torch.float32, device=quant_device)
        got, want = quantize(x, scale=z), quantize(x, scale=zt)
        assert_bitwise({"codes": got[0], "sf": got[1]}, {"codes": want[0], "sf": want[1]}, f"zero={z!r}")
    pos_out, neg_out = quantize(x, scale=0.0), quantize(x, scale=-0.0)
    assert not torch.equal(pos_out[0], neg_out[0]) or not torch.equal(pos_out[1], neg_out[1])

    try:
        p = CT.const_fill((1,), 0.0, torch.float32, quant_device, kind="test_keys")
        n = CT.const_fill((1,), -0.0, torch.float32, quant_device, kind="test_keys")
        assert p is not n and not torch.signbit(p).item() and torch.signbit(n).item()
        nan1 = CT.const_fill((1,), float("nan"), torch.float32, quant_device, kind="test_keys")
        nan2 = CT.const_fill((1,), float("nan"), torch.float32, quant_device, kind="test_keys")
        assert nan1 is nan2 and torch.isnan(nan1).item()

        for value, dtype in ((0.9, torch.float32), (float("inf"), torch.float32), (40, torch.int32), (-3, torch.int32)):
            first = CT.const_fill((2,), value, dtype, quant_device, kind="test_keys")
            for dev_arg in (quant_device, f"cuda:{quant_device.index}"):
                assert CT.const_fill((2,), value, dtype, dev_arg, kind="test_keys") is first
            assert first.dtype == dtype and bool((first == value).all())

        for i in range(CT._CACHE_MAX + 8):
            CT.const_fill((1,), 1.0 + i * 2.0**-20, torch.float32, quant_device, kind="test_bound")
        assert CT._COUNTS["test_bound"] == CT._CACHE_MAX
        extra = 7.0
        a = CT.const_fill((1,), extra, torch.float32, quant_device, kind="test_bound")
        b = CT.const_fill((1,), extra, torch.float32, quant_device, kind="test_bound")
        assert a is not b
        other = CT.const_fill((1,), extra, torch.float32, quant_device, kind="test_other")
        assert CT.const_fill((1,), extra, torch.float32, quant_device, kind="test_other") is other

        base = 2.0**-17
        for rnd in range(8):
            val = base * (1.0 + rnd * 2.0**-20)
            n_threads = 8
            barrier = threading.Barrier(n_threads)
            got_tensors = [None] * n_threads
            before = CT._COUNTS.get("test_race", 0)

            def worker(idx):
                s = torch.cuda.Stream(device=quant_device)
                with torch.cuda.stream(s):
                    barrier.wait()
                    got_tensors[idx] = CT.const_fill((1,), val, torch.float32, quant_device, kind="test_race")

            threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(n_threads)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            torch.cuda.synchronize(quant_device)
            assert all(g is got_tensors[0] for g in got_tensors)
            assert CT._COUNTS.get("test_race", 0) == before + 1

        # Distinct concurrent misses at the capacity boundary must never exceed `_CACHE_MAX`.
        for i in range(CT._CACHE_MAX - 1):
            CT.const_fill((1,), 10.0 + i * 2.0**-16, torch.float32, quant_device, kind="test_cap_race")
        assert CT._COUNTS["test_cap_race"] == CT._CACHE_MAX - 1
        cap_barrier = threading.Barrier(8)
        cap_out = [None] * 8

        def cap_worker(idx):
            s = torch.cuda.Stream(device=quant_device)
            with torch.cuda.stream(s):
                cap_barrier.wait()
                cap_out[idx] = CT.const_fill((1,), 100.0 + idx, torch.float32, quant_device, kind="test_cap_race")

        cap_threads = [threading.Thread(target=cap_worker, args=(idx,)) for idx in range(8)]
        for th in cap_threads:
            th.start()
        for th in cap_threads:
            th.join()
        torch.cuda.synchronize(quant_device)
        assert CT._COUNTS["test_cap_race"] == CT._CACHE_MAX
        assert sum(1 for k in CT._CACHE if k[0] == "test_cap_race") == CT._CACHE_MAX
    finally:
        for k in [k for k in CT._CACHE if k[0].startswith("test_")]:
            del CT._CACHE[k]
        for k in [k for k in CT._COUNTS if k.startswith("test_")]:
            del CT._COUNTS[k]

    t = torch.empty(16, 512, device=quant_device)
    assert _rows(t, 256, "t").shape == (32, 256) and _rows(t, 512, "t") is t


# ----------------------------------------------------------------------------- #9913: NVFP4 4over6 classes
RECIPES_4OVER6 = [Recipe("mae"), Recipe("mse"), Recipe("mae", 256), Recipe("mse", 256)]


def _rid(r):
    return f"{r.err_mode}{r.e4m3_max}"


def _gs_4over6(x, per_token, recipe):
    if per_token:
        return 1.0 / (6.0 * recipe.e4m3_max)
    amax = float(x.float().abs().nan_to_num(posinf=0.0, neginf=0.0).max())
    return recipe.e4m3_max * 6.0 / amax if amax > 0 else 1.0


def _special_rows_4over6(device, m, k, dtype, seed, max_row=True):
    assert m >= 13
    x = adversarial_input("cpu", dtype, m, k, seed, nonfinite=True, block=16).float()
    if not max_row:
        # Keep finite amax below 2^24 so per-tensor gs stays away from FLT_MIN when comparing against FTZ CUDA kernels.
        x = torch.where(torch.isfinite(x) & (x.abs() > 2.0**20), torch.copysign(torch.full_like(x, 1024.0), x), x)
    else:
        x[7] = torch.finfo(dtype).max
    x[1] = 0.0
    x[8] = float("nan")
    x[9, 5] = float("nan")
    x[10, k - 16 :] = float("nan")
    x[11] = -0.0
    x[12] = 0.75  # exact tie between candidate 4 and candidate 6 -> keeps 6
    return x.to(dtype=dtype, device=device)


@pytest.mark.host_only_test
@pytest.mark.L0
def test_4over6_classes_fingerprints_and_dispatcher():
    assert S.class_fingerprint(S.Variant(False, Recipe("mae"))) == "nvfp4quant-bfed5b4dae7e5206"
    assert S.class_fingerprint(S.Variant(False, Recipe("mse"))) == "nvfp4quant-f38cb68367096e58"
    assert S.class_fingerprint(S.Variant(True, Recipe("mae", 448)), 1024) == "nvfp4quant-105eb3ee0518df01"
    assert S.class_fingerprint(S.Variant(True, Recipe("mae", 256)), 1024) == "nvfp4quant-8d67eef4671b3d18"
    assert S.class_fingerprint(S.Variant(True, Recipe("mse", 448)), 1024) == "nvfp4quant-c849aab355e0912e"
    assert S.class_fingerprint(S.Variant(True, Recipe("mse", 256)), 1024) == "nvfp4quant-8d87a788889e046d"
    assert S.Variant(False, Recipe("mae", 256)) == S.Variant(False, Recipe("mae", 448))
    assert S.Variant(True, Recipe("mae", 256)) != S.Variant(True, Recipe("mae", 448))

    class ModeEnum(IntEnum):
        MAE = 0
        MSE = 1

    class ConfigLike:
        def __init__(self, err_mode, e4m3_max=448, err_use_fast_math=False):
            self.err_mode = err_mode
            self.e4m3_max = e4m3_max
            self.err_use_fast_math = err_use_fast_math

    assert recipe_of(ConfigLike(ModeEnum.MSE, 256, False), "nvfp4.quant") == Recipe("mse", 256)
    assert recipe_of(None, "nvfp4.quant") is None

    class MissingField:
        err_mode = "MAE"
        e4m3_max = 448

    with pytest.raises(ValueError, match="4over6 recipe object"):
        recipe_of(MissingField(), "nvfp4.quant")
    with pytest.raises(ValueError, match="fast_math"):
        recipe_of(ConfigLike("MAE", 448, True), "nvfp4.quant")
    with pytest.raises(ValueError, match="4over6 recipe"):
        recipe_of(ConfigLike("MAE", 300, False), "nvfp4.quant")

    for k in (48, 1024, 4096, 16384):
        for eb in (2, 4):
            for pt in (False, True):
                space = C.valid_configs_4over6(k, eb, pt)
                assert all(c.elems_per_thread == 16 for c in space)
                for m in (1, 64, 4096, 32768):
                    for sm in (148, 152, 204, 224):
                        for layout in LAYOUTS:
                            pick = C.default_config(k, m, eb, pt, sm, layout, recipe=Recipe("mae"))
                            assert pick in space

    from cudnn.quantize.batch_invariant.fp_interface.cute import get_cutlass_dtype
    from cudnn.quantize.batch_invariant.nvfp4_kernel import NvFP4QuantKernel

    worst = 0
    for ds, eb in (("bf16", 2), ("f32", 4)):
        dtype = get_cutlass_dtype(ds)
        kbp = 1
        while kbp * C.BLOCK * eb <= 131072:
            k = kbp * C.BLOCK
            for pt in (False, True):
                v = S.Variant(pt, Recipe("mae", 256))
                for cfg in C.valid_configs_4over6(k, eb, pt):
                    kern = NvFP4QuantKernel(dtype, cfg.bucket(k), cfg, v, "128x4")
                    assert kern._smem_bytes() <= 48 * 1024
                    worst = max(worst, kern._smem_bytes())
            kbp *= 2
    assert worst == 512 * 64 + 2048


@pytest.mark.host_only_test
@pytest.mark.L0
def test_4over6_table_reconstruction_identity():
    sfds = sorted({fp32.to_fp8(v, "e4m3") for v in (0.0, 2.0**-9, 2.0**-6, 0.3, 0.5, 1.0, 1.5, 7.0, 100.0, 448.0, 1e6)})
    ramaxes = [0.0, 2.0**-149, 2.0**-126, 1e-3, 1.0, 3.0, 448.0, 65504.0, 3.3e38, float("inf")]

    class _Exact:
        const = staticmethod(fp32.to_f32)
        mul = staticmethod(fp32.mul)
        div = staticmethod(fp32.div)
        neg = staticmethod(fp32.neg)

    for e4m3_max in (448, 256):
        for sfd in sfds:
            for ramax in ramaxes:
                for mag in fp32.E2M1_MAGNITUDES:
                    pos = S.recon(_Exact, _Exact.const(mag), sfd, _Exact.const(1.0), ramax, e4m3_max)
                    negq = S.recon(_Exact, _Exact.const(-mag), sfd, _Exact.const(1.0), ramax, e4m3_max)
                    if math.isnan(pos):
                        assert math.isnan(negq)
                    else:
                        assert fp32.f32_bits(negq) == fp32.f32_bits(_Exact.neg(pos))


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES_4OVER6, ids=_rid)
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_4over6_rows_invariance_and_independent_reference(quant_device, per_token, dtype, recipe):
    m, k = 135, 1056
    x = make_input(quant_device, dtype, m, k, 111)
    gs = _gs_4over6(x, per_token, recipe)
    out = assert_replays(lambda: dict(zip(("codes", "sf", "pts")[: 3 if per_token else 2], quantize(x, "128x4", per_token, scale=gs, nvfp4_4over6=recipe))))
    full = {"codes": out["codes"], "scales": logical_scales(out["sf"], m, k, "128x4")}
    if per_token:
        full["per_token_scale"] = out["pts"]

    rows = [129, 0, 129, 134, 17]
    sub = quantize(x[rows], "128x4", per_token, scale=gs, nvfp4_4over6=recipe)
    assert_bitwise(as_outputs(sub, len(rows), k, "128x4"), {n: v[rows] for n, v in full.items()}, "reorder and duplicate")

    want = nvfp4_reference(x, gs, per_token, recipe=recipe)
    assert_bitwise({"scales": full["scales"]}, {"scales": want[1]}, "scale bytes")
    assert_bitwise({"codes": full["codes"]}, {"codes": want[0]}, "codes")
    if per_token:
        assert_bitwise({"pts": full["per_token_scale"]}, {"pts": want[2]}, "per-token scale")


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES_4OVER6[:2], ids=_rid)
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_4over6_special_rows_padded_lengths_and_exact_spec(quant_device, per_token, recipe):
    pts_nan = torch.tensor([1.0 / torch.finfo(torch.float32).max], device=quant_device).view(torch.int32)
    for k in (48, 80, 1040):
        m = 13
        x = _special_rows_4over6(quant_device, m, k, torch.bfloat16, seed=k)
        gs = _gs_4over6(x, per_token, recipe)
        codes, sf, *extra = quantize(x, "128x4", per_token, scale=gs, nvfp4_4over6=recipe)
        want = nvfp4_reference(x, gs, per_token, recipe=recipe)
        assert_bitwise({"codes": codes, "scales": logical_scales(sf, m, k, "128x4")}, {"codes": want[0], "scales": want[1]}, f"K={k}")
        if per_token:
            assert torch.equal(extra[0].view(torch.int32), want[2].view(torch.int32))
            assert extra[0][8:9].view(torch.int32).item() == pts_nan.item()
            assert extra[0][1].item() == 0.0 and extra[0][11].item() == 0.0
        if k <= 80:
            ep, esf, epts = nvfp4_exact_rows(x, gs, [8, 9, 10], per_token, recipe=recipe)
            assert_bitwise({"codes": codes[[8, 9, 10]], "scales": logical_scales(sf, m, k, "128x4")[[8, 9, 10]]}, {"codes": ep, "scales": esf}, "exact spec")
            if per_token:
                assert torch.equal(extra[0][[8, 9, 10]].view(torch.int32), epts.view(torch.int32))

    # Strict tie-breaking check (`e4 < e6`, never `<=`): for 16 elements of 0.75 with global_scale=8.0,
    # candidate 6 gives sf=1.0 (0x38) and code=6.0 (0x77), while candidate 4 gives sf=1.5 (0x3C) and code=4.0 (0x66);
    # both reconstruct 0.75 exactly (error == 0.0), so only strict `<` selects candidate 6.
    tie_x = torch.full((2, 16), 0.75, dtype=torch.bfloat16, device=quant_device)
    tie_codes, tie_sf = quantize(tie_x, "linear", False, scale=8.0, nvfp4_4over6=recipe)
    assert bool((tie_codes == 0x77).all()) and bool((tie_sf == 0x38).all()), "exact zero-error tie must select candidate 6"


@pytest.mark.L1
@pytest.mark.parametrize("recipe", RECIPES_4OVER6[:2], ids=_rid)
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("k", [48, 1024, 8192])
def test_4over6_config_agreement_whole_space(quant_device, k, per_token, recipe):
    x = adversarial_input(quant_device, torch.bfloat16, 130, k, seed=k, block=16)
    gs = _gs_4over6(x, per_token, recipe)
    ref = quantize(x, "128x4", per_token, scale=gs, nvfp4_4over6=recipe)
    gs_t = torch.tensor([gs], dtype=torch.float32, device=quant_device)
    for cfg in C.valid_configs_4over6(k, 2, per_token):
        outs = nvfp4_quantize_rows(x, gs_t, "128x4", per_token=per_token, config=cfg, recipe=recipe)
        assert_bitwise(
            {"codes": outs[0], "sf": outs[1], **({"pts": outs[2]} if per_token else {})},
            {"codes": ref[0], "sf": ref[1], **({"pts": ref[2]} if per_token else {})},
            cfg.describe(),
        )


@pytest.mark.L0
def test_4over6_zero_rule_scale_pairing_and_unsupported_forms(quant_device):
    x = adversarial_input(quant_device, torch.bfloat16, 8, 256, 9)
    x[1] = 0.0
    x[2, :16] = -0.0
    for per_token in MODES:
        r = Recipe("mae", 256)
        gs = _gs_4over6(x, per_token, r)
        codes, sf, *extra = quantize(x, "linear", per_token, scale=gs, nvfp4_4over6=r)
        assert int(codes[1].abs().sum()) == 0 and int(sf.view(8, 16)[1].abs().sum()) == 0
        assert int(codes[2, :8].abs().sum()) == 0 and int(sf.view(8, 16)[2, 0]) == 0
        if per_token:
            assert extra[0][1].item() == 0.0

    # Host per-token scale contradicting e4m3_max or NaN raises ValueError; device tensor is taken without host sync.
    r256 = Recipe("mae", 256)
    wrong = 1.0 / (6.0 * 448)
    for bad_host in (wrong, torch.tensor([wrong], dtype=torch.float32), float("nan"), torch.tensor([float("nan")], dtype=torch.float32)):
        with pytest.raises(ValueError, match="does not match"):
            cudnn.ops.nvfp4_quantize_forward(x, bad_host, per_token=True, nvfp4_4over6=r256)

    dev_wrong = torch.tensor([wrong], dtype=torch.float32, device=quant_device)
    torch.cuda.set_sync_debug_mode("error")
    try:
        got_dev = cudnn.ops.nvfp4_quantize_forward(x, dev_wrong, "linear", per_token=True, nvfp4_4over6=r256)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    want_dev = nvfp4_reference(x, wrong, per_token=True, recipe=r256)
    assert_bitwise(
        {"codes": got_dev[0], "scales": got_dev[1], "pts": got_dev[2]}, {"codes": want_dev[0], "scales": want_dev[1], "pts": want_dev[2]}, "device scale"
    )

    with pytest.raises(ValueError, match="4over6 placement"):
        nvfp4_quantize_rows(x, torch.tensor([1.0], dtype=torch.float32, device=quant_device), "128x4", config=C.QuantConfig(32, 4, 8), recipe=Recipe("mae"))


@pytest.mark.L0
@pytest.mark.parametrize("recipe", RECIPES_4OVER6, ids=_rid)
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_4over6_matches_flashinfer_cuda_exact_path(quant_device, monkeypatch, per_token, recipe):
    flashinfer = pytest.importorskip("flashinfer")
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

    monkeypatch.setenv("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "1")
    fi_cfg = NVFP44Over6Config(e4m3_max=recipe.e4m3_max, err_mode=recipe.err_mode.upper(), err_use_fast_math=False)
    pts_nan = torch.tensor([1.0 / torch.finfo(torch.float32).max], device=quant_device).view(torch.int32)
    for m, k in ((37, 256), (13, 48), (130, 1024)):
        x = _special_rows_4over6(quant_device, m, k, torch.bfloat16, seed=m, max_row=False)
        all_nan = torch.isnan(x.float()).all(dim=1)
        tiny = (x.float().abs() < 2.0**-126) & (x != 0)
        x = torch.where(tiny, torch.zeros_like(x), x)
        gs = _gs_4over6(x, per_token, recipe)
        gs_t = torch.tensor([gs], dtype=torch.float32, device=quant_device)
        got = cudnn.ops.nvfp4_quantize_forward(x, gs_t, "128x4", per_token=per_token, nvfp4_4over6=fi_cfg)
        want = flashinfer.nvfp4_quantize(
            x,
            gs_t,
            sfLayout=flashinfer.SfLayout.layout_128x4,
            backend="cuda",
            per_token_activation=per_token,
            nvfp4_4over6=fi_cfg,
        )
        assert_bitwise({"codes": got[0], "sf": got[1]}, {"codes": want[0].view(torch.uint8), "sf": want[1].view(torch.uint8)}, f"M={m} K={k}")
        if per_token:
            keep = ~all_nan
            assert torch.equal(got[2][keep].view(torch.int32), want[2][keep].view(torch.int32))
            if bool(all_nan.any()):
                assert bool((got[2][all_nan].view(torch.int32) == pts_nan).all())


GOLDEN_4OVER6_CASES = [
    (False, Recipe("mae", 448)),
    (False, Recipe("mse", 448)),
    (True, Recipe("mae", 448)),
    (True, Recipe("mse", 448)),
    (True, Recipe("mae", 256)),
    (True, Recipe("mse", 256)),
]


@pytest.mark.L0
@pytest.mark.parametrize(
    "per_token,recipe",
    GOLDEN_4OVER6_CASES,
    ids=[f"{'per_token' if pt else 'per_tensor'}-{_rid(r)}" for pt, r in GOLDEN_4OVER6_CASES],
)
def test_golden_4over6(quant_device, per_token, recipe):
    g = torch.Generator().manual_seed(83)
    x = (torch.randint(-64, 65, (9, 96), generator=g).float() / 8).to(device=quant_device, dtype=torch.bfloat16)
    gs = _gs_4over6(x, per_token, recipe)
    replayed = assert_replays(
        lambda: dict(zip(("codes", "sf", "pts")[: 3 if per_token else 2], quantize(x, "128x4", per_token, scale=gs, nvfp4_4over6=recipe)))
    )
    codes, sf = replayed["codes"], replayed["sf"]
    want = nvfp4_reference(x, gs, per_token, recipe=recipe)
    assert_bitwise({"codes": codes, "scales": logical_scales(sf, 9, 96, "128x4")}, {"codes": want[0], "scales": want[1]}, "independent reference")
    # Verify padded rows/cols in 128x4 swizzled buffer are strictly zero.
    sf_tiles = sf.view(1, 2, 32, 4, 4)  # 1 row-tile of 128, 2 col-tiles of 4 (6 logical cols + 2 pad cols)
    assert not sf_tiles[:, 1, :, :, 2:].any(), "padded scale columns must be zero"
    assert not sf_tiles[:, :, 9:, 0, :].any() and not sf_tiles[:, :, :, 1:, :].any(), "padded scale rows must be zero"
    if per_token:
        assert_bitwise({"pts": replayed["pts"]}, {"pts": want[2]}, "per-token scale reference")
    outputs = {"codes": codes, "sf": sf, **({"per_token_scale": replayed["pts"]} if per_token else {})}
    tag = f"{recipe.err_mode}" + (f"_e{recipe.e4m3_max}" if per_token else "")
    assert_golden(
        f"batch_invariant_nvfp4_quantize_4over6_{tag}_{'per_token' if per_token else 'per_tensor'}_bf16_128x4",
        {"x": x},
        outputs,
        baseline_dir=Path(__file__).with_name("goldens"),
    )


@pytest.mark.L0
@pytest.mark.parametrize("per_token", MODES, ids=MODE_IDS)
def test_4over6_cuda_graph_replay_pdl_and_flashinfer_bi(quant_device, per_token):
    recipe = Recipe("mse", 256)
    m, k = 37, 256
    x = make_input(quant_device, torch.bfloat16, m, k, 131)
    gs = _gs_4over6(x, per_token, recipe)
    ref = quantize(x, "8x4", per_token, scale=gs, nvfp4_4over6=recipe)
    for pdl in (False, True):
        got_pdl = quantize(x, "8x4", per_token, scale=gs, nvfp4_4over6=recipe, enable_pdl=pdl)
        assert_bitwise(
            {"codes": got_pdl[0], "sf": got_pdl[1], **({"pts": got_pdl[2]} if per_token else {})},
            {"codes": ref[0], "sf": ref[1], **({"pts": ref[2]} if per_token else {})},
            f"pdl={pdl}",
        )

    try:
        import flashinfer
        from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
    except ImportError:
        flashinfer = None
    if flashinfer is not None:
        fi_cfg = NVFP44Over6Config(e4m3_max=recipe.e4m3_max, err_mode=recipe.err_mode.upper(), err_use_fast_math=False)
        fi_out = flashinfer.nvfp4_quantize(
            x,
            gs,
            sfLayout=flashinfer.SfLayout.layout_8x4,
            per_token_activation=per_token,
            nvfp4_4over6=fi_cfg,
            backend="auto",
            batch_invariant=True,
        )
        assert_bitwise(
            {"codes": fi_out[0], "sf": fi_out[1].reshape(-1), **({"pts": fi_out[2]} if per_token else {})},
            {"codes": ref[0], "sf": ref[1], **({"pts": ref[2]} if per_token else {})},
            "flashinfer nvfp4_quantize(..., batch_invariant=True)",
        )

    x_buf = x.clone()
    gs_buf = torch.tensor([gs], dtype=torch.float32, device=quant_device)
    cap_stream = torch.cuda.Stream(device=quant_device)
    cap_stream.wait_stream(torch.cuda.current_stream(quant_device))
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(cap_stream):
            outs = cudnn.ops.nvfp4_quantize_forward(x_buf, gs_buf, "8x4", per_token=per_token, nvfp4_4over6=recipe)
        cap_stream.synchronize()
        with torch.cuda.graph(g, stream=cap_stream):
            torch.cuda.set_sync_debug_mode("error")
            try:
                outs = cudnn.ops.nvfp4_quantize_forward(x_buf, gs_buf, "8x4", per_token=per_token, nvfp4_4over6=recipe)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        for o in outs:
            o.view(torch.uint8).fill_(0xA5)
        g.replay()
        cap_stream.synchronize()
        assert_bitwise(
            {"codes": outs[0], "sf": outs[1].reshape(-1), **({"pts": outs[2]} if per_token else {})},
            {"codes": ref[0], "sf": ref[1], **({"pts": ref[2]} if per_token else {})},
            "graph replay initial",
        )
        # Mutate inputs and device scale in place and verify replay reads updated storage.
        x2 = make_input(quant_device, torch.bfloat16, m, k, 132)
        gs2 = gs if per_token else _gs_4over6(x2, False, recipe)
        x_buf.copy_(x2)
        gs_buf.fill_(gs2)
        cap_stream.wait_stream(torch.cuda.current_stream(quant_device))
        g.replay()
        cap_stream.synchronize()
        ref2 = quantize(x2, "8x4", per_token, scale=gs2, nvfp4_4over6=recipe)
        assert_bitwise(
            {"codes": outs[0], "sf": outs[1].reshape(-1), **({"pts": outs[2]} if per_token else {})},
            {"codes": ref2[0], "sf": ref2[1], **({"pts": ref2[2]} if per_token else {})},
            "graph replay mutated",
        )
    finally:
        g.reset()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_tile_grid_y_boundary_65535_vs_65536(quant_device):
    """At M = 65535 * 128 the tile placement launches grid.y = 65535; at M = 65535 * 128 + 1 the dispatcher switches to
    the 1-D row placement so grid.y never overflows 65535, and an explicit tile config above 65535 is rejected cleanly."""
    k = 512
    m_max_tile = C.MAX_TILE_GRID_Y * C.SF_ROW_TILE  # 8,388,480 -> grid.y == 65,535
    m_over = m_max_tile + 1  # 8,388,481 -> row_tiles == 65,536
    for rec in (None, Recipe("mae")):
        pick_ok = C.default_config(k, m_max_tile, 2, False, 148, "128x4", recipe=rec)
        pick_over = C.default_config(k, m_over, 2, False, 148, "128x4", recipe=rec)
        assert pick_ok.mode == "tile" and pick_over.mode == "row"

    try:
        row_template = torch.linspace(-3.0, 3.0, k, dtype=torch.bfloat16, device=quant_device).unsqueeze(0)
        # Expand uses zero-stride rows; _rows requires contiguous/row-strided, so test explicit rejection on minimal storage
        # and run the real M = 8,388,481 launch at K = 16 (~268 MiB input, ~67 MiB codes, ~33 MiB sf) for both sides!
        k_small = 512
        x_ok = torch.ones((m_max_tile, k_small), dtype=torch.bfloat16, device=quant_device)
    except torch.OutOfMemoryError:
        pytest.skip("insufficient free GPU memory for 8.39M x 512 boundary tensor")
    x_ok[0] = row_template[0]
    x_ok[-1] = -row_template[0]
    out_ok = cudnn.ops.nvfp4_quantize_forward(x_ok, 1.0, "128x4", nvfp4_4over6=Recipe("mae"))
    ref_pair = cudnn.ops.nvfp4_quantize_forward(torch.stack([x_ok[0], x_ok[-1]]), 1.0, "linear", nvfp4_4over6=Recipe("mae"))
    assert_bitwise({"first": out_ok[0][0], "last": out_ok[0][-1]}, {"first": ref_pair[0][0], "last": ref_pair[0][1]}, "grid.y=65535")
    del x_ok, out_ok

    try:
        x_over = torch.ones((m_over, k_small), dtype=torch.bfloat16, device=quant_device)
    except torch.OutOfMemoryError:
        pytest.skip("insufficient free GPU memory for 8.39M+1 x 512 boundary tensor")
    x_over[0] = row_template[0]
    x_over[-1] = -row_template[0]
    out_over = cudnn.ops.nvfp4_quantize_forward(x_over, 1.0, "128x4", nvfp4_4over6=Recipe("mae"))
    assert_bitwise({"first": out_over[0][0], "last": out_over[0][-1]}, {"first": ref_pair[0][0], "last": ref_pair[0][1]}, "grid.y=65536->row")
    tile_cfg = C.QuantConfig(C.LANES, C.SF_ROW_TILE, 16, mode="tile", tile_warps=16, tile_bpt=1)
    with pytest.raises(ValueError, match="grid.y"):
        cudnn.ops.nvfp4_quantize_forward(x_over, 1.0, "128x4", nvfp4_4over6=Recipe("mae"), config=tile_cfg)
