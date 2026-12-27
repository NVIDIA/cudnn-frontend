# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for cudnn.ops.nvfp4_training_quantize_forward and nvfp4_weight_2d_quantize_forward."""

from __future__ import annotations

import pytest
import torch

import cudnn

pytestmark = pytest.mark.L0

_E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _require_sm100(*, stochastic_rounding=False):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    major, minor = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"NVFP4 training quantizers require SM100+, got SM{major}")
    if stochastic_rounding and (major, minor) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("NVFP4 stochastic rounding requires SM100, SM103 or SM107")


@pytest.mark.parametrize("has_target, error", [(False, "sm_107a"), (True, "CUDA 13.4")])
def test_training_quantizer_declines_before_caching_device(monkeypatch, has_target, error):
    from cudnn.frost import buffers
    from cudnn.quantize.nvfp4_training import api

    device = torch.device("cuda:0")
    monkeypatch.setattr(api, "_DEVICE_ARCHS", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 7))
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: has_target)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (13, 3))
    with pytest.raises(NotImplementedError, match=error):
        api._check_sm100_or_newer(device)
    assert device.index not in api._DEVICE_ARCHS

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (13, 4))
    assert api._check_sm100_or_newer(device) == api._DEVICE_ARCHS[device.index] == (10, 7)


def _unswizzle_f8_128x4(scale_swizzled: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    raw = scale_swizzled.view(torch.uint8).reshape(-1)
    groups_pad = ((groups + 3) // 4) * 4
    r = torch.arange(rows, device=raw.device, dtype=torch.int64)[:, None]
    g = torch.arange(groups, device=raw.device, dtype=torch.int64)[None, :]
    scale_block = (r >> 7) * (groups_pad >> 2) + (g >> 2)
    idx = scale_block * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
    return raw[idx].view(torch.float8_e4m3fn)


def _dequant_nvfp4(packed: torch.Tensor, scales: torch.Tensor, decode_scale: torch.Tensor, *, swizzled: bool) -> torch.Tensor:
    u8 = packed.view(torch.uint8)
    orig_prefix = u8.shape[:-1]
    k_half = u8.shape[-1]
    k = k_half * 2
    rows = u8.numel() // k_half
    flat = u8.reshape(rows, k_half)
    lut = torch.tensor(_E2M1_LUT, device=u8.device, dtype=torch.float32)
    lo = lut[(flat & 0xF).to(torch.int64)]
    hi = lut[((flat >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack([lo, hi], dim=-1).reshape(rows, k)
    groups = k // 16
    if swizzled:
        sf = _unswizzle_f8_128x4(scales, rows, groups).float()
    else:
        sf = scales.reshape(rows, groups).float()
    out = vals * sf.repeat_interleave(16, dim=-1) * decode_scale.float().reshape(1, 1)
    return out.reshape(*orig_prefix, k)


def _ref_rht16(x: torch.Tensor, sign_mask: int = 0xB4D2) -> torch.Tensor:
    v = x.float().reshape(-1, 16).clone()
    for i in range(16):
        if (sign_mask >> i) & 1:
            v[:, i] = -v[:, i]
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=x.device, dtype=torch.float32)
    h16 = torch.kron(torch.kron(torch.kron(h, h), h), h) * 0.25
    return (v @ h16.T).reshape_as(x)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("swizzle", [False, True])
def test_nvfp4_training_quantize_arbitrary_shape_and_dtype(dtype, swizzle):
    _require_sm100()
    torch.manual_seed(7)
    x = torch.randn((37, 80), dtype=dtype, device="cuda") * 2.5
    out = cudnn.ops.nvfp4_training_quantize_forward(x, swizzle_scales=swizzle)
    dq = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], swizzled=swizzle)
    rel_err = (dq - x.float()).norm() / x.float().norm()
    assert rel_err < 0.14, f"rel_err={rel_err:.4f} for dtype={dtype}, swizzle={swizzle}"

    # 3D [B, M, K] path with explicit encode_scale
    x3 = torch.randn((2, 19, 64), dtype=dtype, device="cuda")
    enc = torch.tensor([2688.0 / x3.abs().amax().float().item()], device="cuda", dtype=torch.float32)
    out3 = cudnn.ops.nvfp4_training_quantize_forward(x3, enc, swizzle_scales=swizzle)
    dq3 = _dequant_nvfp4(out3["packed_tensor"], out3["scale_tensor"], out3["decode_scale"], swizzled=swizzle)
    assert dq3.shape == x3.shape
    assert (dq3 - x3.float()).norm() / x3.float().norm() < 0.14


def test_nvfp4_training_quantize_rejects_stochastic_rounding_on_sm120(monkeypatch):
    from cudnn.quantize.nvfp4_training import api

    x = torch.empty((1, 16), device="cuda")
    monkeypatch.setitem(api._DEVICE_ARCHS, x.device.index, (12, 0))
    with pytest.raises(NotImplementedError, match="stochastic_rounding"):
        cudnn.ops.nvfp4_training_quantize_forward(x, stochastic_rounding=True)


def test_nvfp4_training_quantize_stochastic_rounding_unbiased():
    _require_sm100(stochastic_rounding=True)
    torch.manual_seed(11)
    x = torch.full((64, 64), 1.25, dtype=torch.bfloat16, device="cuda")
    x[:, ::16] = 6.0  # pin every 16-elem block scale to 1.0 so 1.25 sits at the midpoint between 1.0 and 1.5
    enc = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    samples = []
    for trial in range(64):
        out = cudnn.ops.nvfp4_training_quantize_forward(
            x,
            enc,
            stochastic_rounding=True,
            rng_seed=42,
            rng_offset=trial,
            swizzle_scales=False,
        )
        dq = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], swizzled=False)
        samples.append(dq.reshape(64, 4, 16)[:, :, 1:].mean().item())
    mean_val = sum(samples) / len(samples)
    assert abs(mean_val - 1.25) < 0.01, f"SR mean bias too high: {mean_val:.4f} vs 1.25"

    out_rne = cudnn.ops.nvfp4_training_quantize_forward(x, enc, stochastic_rounding=False, swizzle_scales=False)
    dq_rne = _dequant_nvfp4(out_rne["packed_tensor"], out_rne["scale_tensor"], out_rne["decode_scale"], swizzled=False)
    assert abs(dq_rne.reshape(64, 4, 16)[:, :, 1:].mean().item() - 1.0) < 1e-4


@pytest.mark.parametrize("dual", [False, True])
def test_nvfp4_training_quantize_fixed_draw_replay(dual):
    _require_sm100(stochastic_rounding=True)
    from determinism_utils import assert_bitwise, snapshot

    x = torch.full((128, 128), 1.25, dtype=torch.bfloat16, device="cuda")
    x[:, ::16] = 6.0
    x[::16, :] = 6.0
    enc = torch.ones(1, device="cuda")

    def run(offset):
        out = cudnn.ops.nvfp4_training_quantize_forward(x, enc, stochastic_rounding=True, rng_seed=42, rng_offset=offset, return_colwise=dual)
        # Inspect packed E2M1 codes as bytes, including signed zeros.
        return {key: out[key].view(torch.uint8) for key in out.keys() if key != "encode_scale"}

    first = run(7)
    expected = snapshot(first)
    for buf in first.values():
        buf.fill_(0xA5)
    assert_bitwise(run(7), expected)
    changed = run(8)
    for name in ("packed_tensor", "colwise_packed_tensor") if dual else ("packed_tensor",):
        assert not torch.equal(changed[name], expected[name])


def test_nvfp4_training_quantize_dual_row_col_and_rht_orthogonality():
    _require_sm100()
    torch.manual_seed(13)
    m, k = 144, 160
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    out = cudnn.ops.nvfp4_training_quantize_forward(x, return_colwise=True, rht_row=True, rht_col=True, swizzle_scales=True)

    dq_row = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], swizzled=True)
    dq_col = _dequant_nvfp4(out["colwise_packed_tensor"], out["colwise_scale_tensor"], out["decode_scale"], swizzled=True)

    row_ref = _ref_rht16(x)
    col_ref = _ref_rht16(x.T.contiguous())
    assert (dq_row - row_ref).norm() / row_ref.norm() < 0.14
    assert (dq_col - col_ref).norm() / col_ref.norm() < 0.14

    y = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    out_y = cudnn.ops.nvfp4_training_quantize_forward(y, rht=True, swizzle_scales=True)
    dq_y = _dequant_nvfp4(out_y["packed_tensor"], out_y["scale_tensor"], out_y["decode_scale"], swizzled=True)
    exact_mm = x.float() @ y.float().T
    rht_mm = dq_row @ dq_y.T
    assert (rht_mm - exact_mm).norm() / exact_mm.norm() < 0.14


@pytest.mark.parametrize("swizzle", [False, True])
def test_nvfp4_weight_2d_transpose_identity_and_gate_up_interleave(swizzle):
    _require_sm100()
    torch.manual_seed(17)
    w = torch.randn((256, 384), dtype=torch.bfloat16, device="cuda") * 2.0
    out = cudnn.ops.nvfp4_weight_2d_quantize_forward(w, return_transpose=True, swizzle_scales=swizzle)
    dq_w = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], swizzled=swizzle)
    dq_wt = _dequant_nvfp4(out["transposed_packed_tensor"], out["transposed_scale_tensor"], out["decode_scale"], swizzled=swizzle)
    assert torch.equal(dq_w.T, dq_wt), "2D 16x16 weight quantization must guarantee bitwise dequant(W).T == dequant(W^T)"
    assert (dq_w - w.float()).norm() / w.float().norm() < 0.14

    # 3D MoE experts with independent swizzle_transpose_scales and 16-row gate_up_interleave
    w_moe = torch.randn((4, 256, 256), dtype=torch.bfloat16, device="cuda")
    out_plain = cudnn.ops.nvfp4_weight_2d_quantize_forward(
        w_moe, return_transpose=True, swizzle_scales=True, swizzle_transpose_scales=False, gate_up_interleave=False
    )
    out_inter = cudnn.ops.nvfp4_weight_2d_quantize_forward(
        w_moe, return_transpose=True, swizzle_scales=True, swizzle_transpose_scales=False, gate_up_interleave=True
    )
    assert torch.equal(out_plain["transposed_packed_tensor"].view(torch.uint8), out_inter["transposed_packed_tensor"].view(torch.uint8))
    assert torch.equal(out_plain["transposed_scale_tensor"].view(torch.uint8), out_inter["transposed_scale_tensor"].view(torch.uint8))

    for e in range(4):
        dq_plain = _dequant_nvfp4(out_plain["packed_tensor"][e], out_plain["scale_tensor"][e], out_plain["decode_scale"], swizzled=True)
        dq_wt_e = _dequant_nvfp4(out_plain["transposed_packed_tensor"][e], out_plain["transposed_scale_tensor"][e], out_plain["decode_scale"], swizzled=False)
        assert torch.equal(dq_plain.T, dq_wt_e)
        dq_inter = _dequant_nvfp4(out_inter["packed_tensor"][e], out_inter["scale_tensor"][e], out_inter["decode_scale"], swizzled=True)
        # 16-row interleaved gate/up order: [gate_blk0, up_blk0, gate_blk1, up_blk1, ...]
        g_blks = dq_plain[:128].reshape(8, 16, 256)
        u_blks = dq_plain[128:].reshape(8, 16, 256)
        expected_inter = torch.stack([g_blks, u_blks], dim=1).reshape(256, 256)
        assert torch.equal(dq_inter, expected_inter)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_boundary_tiles_explicit_stream_and_cuda_graph_replay(dtype):
    _require_sm100()
    torch.manual_seed(97)

    # Non-128-multiple shapes exercise both 128x128 interior and partial boundary tiles.
    w = torch.randn((144, 176), dtype=dtype, device="cuda") * 2.5
    for swz in (True, False):
        out_w = cudnn.ops.nvfp4_weight_2d_quantize_forward(w, return_transpose=True, swizzle_scales=swz)
        dq_w = _dequant_nvfp4(out_w["packed_tensor"], out_w["scale_tensor"], out_w["decode_scale"], swizzled=swz)
        dq_wt = _dequant_nvfp4(out_w["transposed_packed_tensor"], out_w["transposed_scale_tensor"], out_w["decode_scale"], swizzled=swz)
        assert torch.equal(dq_w.T, dq_wt), f"2D W/W^T transpose mismatch for {dtype}, swizzle={swz}"
        assert (dq_w - w.float()).norm() / w.float().norm() < 0.14

    x = torch.randn((137, 144), dtype=dtype, device="cuda") * 1.5
    out_d = cudnn.ops.nvfp4_training_quantize_forward(x, return_colwise=True, swizzle_scales=True)
    dq_row = _dequant_nvfp4(out_d["packed_tensor"], out_d["scale_tensor"], out_d["decode_scale"], swizzled=True)
    dq_col = _dequant_nvfp4(out_d["colwise_packed_tensor"], out_d["colwise_scale_tensor"], out_d["decode_scale"], swizzled=True)[:144, :137]
    assert (dq_row - x.float()).norm() / x.float().norm() < 0.14
    assert (dq_col - x.float().T).norm() / x.float().T.norm() < 0.14

    # Explicit non-default CUDA stream ordering (Rule 5).
    s = torch.cuda.Stream()
    out_s = cudnn.ops.nvfp4_weight_2d_quantize_forward(w, return_transpose=True, stream=s)
    s.synchronize()
    dq_ws = _dequant_nvfp4(out_s["packed_tensor"], out_s["scale_tensor"], out_s["decode_scale"], swizzled=True)
    assert (dq_ws - w.float()).norm() / w.float().norm() < 0.14

    # CUDA Graph replay must self-reset amax scratch so a smaller input produces a larger encode_scale.
    if dtype == torch.bfloat16:
        buf = torch.randn((256, 256), dtype=dtype, device="cuda") * 4.0
        cudnn.ops.nvfp4_training_quantize_forward(buf)
        cudnn.ops.nvfp4_training_quantize_forward(buf, return_colwise=True)
        cudnn.ops.nvfp4_weight_2d_quantize_forward(buf, return_transpose=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            r_row = cudnn.ops.nvfp4_training_quantize_forward(buf)
            r_dual = cudnn.ops.nvfp4_training_quantize_forward(buf, return_colwise=True)
            r_w2d = cudnn.ops.nvfp4_weight_2d_quantize_forward(buf, return_transpose=True)
        g.replay()
        torch.cuda.synchronize()
        expected_hi = 2688.0 / buf.abs().amax().float().item()
        assert abs(r_w2d["encode_scale"].item() - expected_hi) / expected_hi < 1e-4

        buf.mul_(0.1)
        g.replay()
        torch.cuda.synchronize()
        expected_lo = 2688.0 / buf.abs().amax().float().item()
        for res in (r_row, r_dual, r_w2d):
            got = res["encode_scale"].item()
            assert abs(got - expected_lo) / expected_lo < 1e-4, f"CUDA Graph amax scratch did not reset: got={got}, expected={expected_lo}"


def test_nvfp4_training_quantizers_no_d2h_sync_and_plan_time_compile_cache():
    _require_sm100()
    from cudnn.quantize.nvfp4_training import kernels

    x = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    enc = torch.tensor([100.0], dtype=torch.float32, device="cuda")

    # Warm up compilation cache
    cudnn.ops.nvfp4_training_quantize_forward(x)
    cudnn.ops.nvfp4_training_quantize_forward(x, enc)
    cudnn.ops.nvfp4_training_quantize_forward(x, return_colwise=True)
    cudnn.ops.nvfp4_weight_2d_quantize_forward(x, return_transpose=True)
    cudnn.ops.nvfp4_weight_2d_quantize_forward(x, enc, return_transpose=True)
    torch.cuda.synchronize()

    cache_size_before = len(kernels._COMPILE_CACHE)

    # Rule 3: zero blocking D2H syncs on hot path; Rule 4: varying M/N/K/E reuses compiled kernels.
    x_other = torch.randn((384, 512), dtype=torch.bfloat16, device="cuda")
    w_other = torch.randn((3, 192, 320), dtype=torch.bfloat16, device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        cudnn.ops.nvfp4_training_quantize_forward(x_other)
        cudnn.ops.nvfp4_training_quantize_forward(x_other, enc)
        cudnn.ops.nvfp4_training_quantize_forward(x_other, return_colwise=True)
        cudnn.ops.nvfp4_weight_2d_quantize_forward(w_other, return_transpose=True)
        cudnn.ops.nvfp4_weight_2d_quantize_forward(w_other, enc, return_transpose=True)
        # Varying rht_sign_mask while RHT is disabled must not trigger recompilation.
        for mask in (1, 2, 3):
            cudnn.ops.nvfp4_training_quantize_forward(x_other, rht=False, rht_sign_mask=mask)
            cudnn.ops.nvfp4_training_quantize_forward(x_other, enc, rht=False, rht_sign_mask=mask)
            cudnn.ops.nvfp4_training_quantize_forward(x_other, return_colwise=True, rht=False, rht_sign_mask=mask)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert len(kernels._COMPILE_CACHE) == cache_size_before, "Runtime shape or inactive RHT mask triggered unexpected recompile"


def test_nvfp4_training_quantizer_input_validation():
    _require_sm100()
    x = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="C-contiguous"):
        cudnn.ops.nvfp4_training_quantize_forward(x.T)
    with pytest.raises(ValueError, match="C-contiguous"):
        cudnn.ops.nvfp4_weight_2d_quantize_forward(x.T)
    with pytest.raises(ValueError, match="divisible by 16"):
        cudnn.ops.nvfp4_training_quantize_forward(torch.randn((32, 24), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="K > 0"):
        cudnn.ops.nvfp4_training_quantize_forward(torch.empty((32, 0), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="M > 0"):
        cudnn.ops.nvfp4_training_quantize_forward(torch.empty((0, 32), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="divisible by 32"):
        cudnn.ops.nvfp4_weight_2d_quantize_forward(torch.randn((48, 64), dtype=torch.bfloat16, device="cuda"), gate_up_interleave=True)
    with pytest.raises(ValueError, match="torch.float32"):
        cudnn.ops.nvfp4_training_quantize_forward(x, torch.ones((1,), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="1-element"):
        cudnn.ops.nvfp4_weight_2d_quantize_forward(x, torch.ones((2,), dtype=torch.float32, device="cuda"))


def test_nvfp4_zero_input_and_concurrent_streams_auto_amax():
    _require_sm100()
    # All-zero inputs must produce finite zero outputs without NaN/inf.
    z = torch.zeros((128, 128), dtype=torch.bfloat16, device="cuda")
    oz_act = cudnn.ops.nvfp4_training_quantize_forward(z, return_colwise=True)
    oz_w = cudnn.ops.nvfp4_weight_2d_quantize_forward(z, return_transpose=True)
    for out_d in (oz_act, oz_w):
        dq = _dequant_nvfp4(out_d["packed_tensor"], out_d["scale_tensor"], out_d["decode_scale"], swizzled=True)
        assert torch.isfinite(dq).all() and dq.abs().max().item() == 0.0

    # Concurrent streams using default env_stream (stream=None) must not race on amax scratch.
    torch.manual_seed(101)
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda") * 10.0
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device="cuda") * 0.05
    exp_a = 2688.0 / a.abs().amax().float().item()
    exp_b = 2688.0 / b.abs().amax().float().item()
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    for _ in range(16):
        with torch.cuda.stream(s1):
            ra = cudnn.ops.nvfp4_training_quantize_forward(a)
        with torch.cuda.stream(s2):
            rb = cudnn.ops.nvfp4_weight_2d_quantize_forward(b, return_transpose=True)
    s1.synchronize()
    s2.synchronize()
    assert abs(ra["encode_scale"].item() - exp_a) / exp_a < 1e-4
    assert abs(rb["encode_scale"].item() - exp_b) / exp_b < 1e-4


def test_nvfp4_small_finite_fp32_auto_vs_explicit_scale():
    _require_sm100()
    val = 1e-20
    x = torch.full((128, 128), val, dtype=torch.float32, device="cuda")
    exp_enc = torch.tensor([2688.0 / val], dtype=torch.float32, device="cuda")

    # Activation rowwise + colwise
    act_auto = cudnn.ops.nvfp4_training_quantize_forward(x, return_colwise=True)
    act_expl = cudnn.ops.nvfp4_training_quantize_forward(x, exp_enc, return_colwise=True)
    torch.testing.assert_close(act_auto["encode_scale"], exp_enc, rtol=1e-5, atol=0.0)
    assert (act_auto["scale_tensor"].view(torch.uint8) != 0).all()
    assert (act_auto["colwise_scale_tensor"].view(torch.uint8) != 0).all()
    torch.testing.assert_close(act_auto["scale_tensor"].view(torch.uint8), act_expl["scale_tensor"].view(torch.uint8))
    dq_act = _dequant_nvfp4(act_auto["packed_tensor"], act_auto["scale_tensor"], act_auto["decode_scale"], swizzled=True)
    torch.testing.assert_close(dq_act, x, rtol=1e-3, atol=0.0)

    # 2D weight W + W^T
    w_auto = cudnn.ops.nvfp4_weight_2d_quantize_forward(x, return_transpose=True)
    w_expl = cudnn.ops.nvfp4_weight_2d_quantize_forward(x, exp_enc, return_transpose=True)
    torch.testing.assert_close(w_auto["encode_scale"], exp_enc, rtol=1e-5, atol=0.0)
    assert (w_auto["scale_tensor"].view(torch.uint8) != 0).all()
    assert (w_auto["transposed_scale_tensor"].view(torch.uint8) != 0).all()
    torch.testing.assert_close(w_auto["scale_tensor"].view(torch.uint8), w_expl["scale_tensor"].view(torch.uint8))
    dq_w = _dequant_nvfp4(w_auto["packed_tensor"], w_auto["scale_tensor"], w_auto["decode_scale"], swizzled=True)
    torch.testing.assert_close(dq_w, x, rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_public_quantizers_lazy_neg_views(dtype):
    _require_sm100()
    torch.manual_seed(17)
    raw = (torch.randn(128, 128, dtype=dtype, device="cuda") * 0.5 + 1.0).contiguous()
    x_neg = torch._neg_view((-raw).contiguous())
    assert x_neg.is_neg() and x_neg.is_contiguous() and x_neg.data_ptr() % 16 == 0
    s_raw = torch.tensor([128.0], dtype=torch.float32, device="cuda")
    s_neg = torch._neg_view((-s_raw).contiguous())
    assert s_neg.is_neg() and s_neg.is_contiguous()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    # Activation rowwise + dual (auto and explicit lazy-neg scale) on non-default stream
    for return_colwise in (False, True):
        for sc_ref, sc_neg in ((None, None), (s_raw, s_neg)):
            ref = cudnn.ops.nvfp4_training_quantize_forward(raw, sc_ref, return_colwise=return_colwise, stream=stream)
            got = cudnn.ops.nvfp4_training_quantize_forward(x_neg, sc_neg, return_colwise=return_colwise, stream=stream)
            stream.synchronize()
            assert torch.equal(got["packed_tensor"].view(torch.uint8), ref["packed_tensor"].view(torch.uint8))
            assert torch.equal(got["scale_tensor"].view(torch.uint8), ref["scale_tensor"].view(torch.uint8))
            assert torch.equal(got["encode_scale"].view(torch.uint8), ref["encode_scale"].view(torch.uint8))
            if return_colwise:
                assert torch.equal(got["colwise_packed_tensor"].view(torch.uint8), ref["colwise_packed_tensor"].view(torch.uint8))
                assert torch.equal(got["colwise_scale_tensor"].view(torch.uint8), ref["colwise_scale_tensor"].view(torch.uint8))

    # 2D weight W + W^T (auto and explicit lazy-neg scale)
    for sc_ref, sc_neg in ((None, None), (s_raw, s_neg)):
        w_ref = cudnn.ops.nvfp4_weight_2d_quantize_forward(raw, sc_ref, return_transpose=True, stream=stream)
        w_got = cudnn.ops.nvfp4_weight_2d_quantize_forward(x_neg, sc_neg, return_transpose=True, stream=stream)
        stream.synchronize()
        assert torch.equal(w_got["packed_tensor"].view(torch.uint8), w_ref["packed_tensor"].view(torch.uint8))
        assert torch.equal(w_got["scale_tensor"].view(torch.uint8), w_ref["scale_tensor"].view(torch.uint8))
        assert torch.equal(w_got["transposed_packed_tensor"].view(torch.uint8), w_ref["transposed_packed_tensor"].view(torch.uint8))
        assert torch.equal(w_got["transposed_scale_tensor"].view(torch.uint8), w_ref["transposed_scale_tensor"].view(torch.uint8))


def test_nvfp4_large_encode_scale_split_no_clamp():
    """Large encode_scale=2^127 with tiny 2^-126 inputs must quantize to E2M1 6.0 (0x77) and scale 0.34375."""
    _require_sm100()
    x = torch.full((128, 128), float(2.0**-126), dtype=torch.float32, device="cuda")
    enc = torch.tensor([float(2.0**127)], dtype=torch.float32, device="cuda")
    expected_sf = torch.tensor(0.34375, dtype=torch.float8_e4m3fn, device="cuda").view(torch.uint8).item()

    for return_colwise in (False, True):
        act = cudnn.ops.nvfp4_training_quantize_forward(x, enc, return_colwise=return_colwise, swizzle_scales=False)
        assert (act["packed_tensor"].view(torch.uint8) == 0x77).all()
        assert (act["scale_tensor"].view(torch.uint8) == expected_sf).all()
        if return_colwise:
            assert (act["colwise_packed_tensor"].view(torch.uint8) == 0x77).all()
            assert (act["colwise_scale_tensor"].view(torch.uint8) == expected_sf).all()

    w = cudnn.ops.nvfp4_weight_2d_quantize_forward(x, enc, return_transpose=True, swizzle_scales=False)
    assert (w["packed_tensor"].view(torch.uint8) == 0x77).all()
    assert (w["scale_tensor"].view(torch.uint8) == expected_sf).all()
    assert (w["transposed_packed_tensor"].view(torch.uint8) == 0x77).all()
    assert (w["transposed_scale_tensor"].view(torch.uint8) == expected_sf).all()
