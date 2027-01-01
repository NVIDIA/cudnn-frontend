# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for fused SM100+ NVFP4 training ops (RMSNorm, SwiGLU fwd/bwd, AdamW + 2D weight quant)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import cudnn

pytestmark = pytest.mark.L0

_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


_SR_ARCHS = ((10, 0), (10, 3), (10, 7))


def _require_sm100(device: torch.device | None = None) -> tuple[int, int]:
    if not torch.cuda.is_available():
        raise pytest.skip.Exception("CUDA required")
    try:
        from cudnn.quantize.nvfp4_training.fused_api import _check_fused_device_and_dsl

        return _check_fused_device_and_dsl(device or torch.device("cuda"), "NVFP4 fused training tests")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        raise pytest.skip.Exception(str(exc)) from None


def _unswizzle_f8_128x4_u8(scale_swz: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    raw = scale_swz.view(torch.uint8).reshape(-1)
    g_pad = ((groups + 3) // 4) * 4
    r = torch.arange(rows, device=scale_swz.device, dtype=torch.int64)[:, None]
    g = torch.arange(groups, device=scale_swz.device, dtype=torch.int64)[None, :]
    idx = ((r >> 7) * (g_pad >> 2) + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
    return raw[idx]


def _unswizzle_f8_128x4(scale_swz: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    return _unswizzle_f8_128x4_u8(scale_swz, rows, groups).view(torch.float8_e4m3fn).float()


def _unpack_e2m1_nibbles_u8(packed: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    u8 = packed.view(torch.uint8).reshape(rows, cols // 2)
    return torch.stack([u8 & 0x0F, (u8 >> 4) & 0x0F], dim=-1).reshape(rows, cols)


def _dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor, decode_scale: torch.Tensor, rows: int, cols: int, *, swizzled: bool) -> torch.Tensor:
    u8 = packed.view(torch.uint8).reshape(rows, cols // 2)
    lut = torch.tensor(_E2M1_LUT, device=packed.device, dtype=torch.float32)
    unpacked = torch.stack([lut[(u8 & 0x0F).long()], lut[((u8 >> 4) & 0x0F).long()]], dim=-1).reshape(rows, cols // 16, 16)
    sf = _unswizzle_f8_128x4(scale, rows, cols // 16) if swizzled else scale.view(torch.float8_e4m3fn).reshape(rows, cols // 16).float()
    return (unpacked * sf.unsqueeze(-1) * decode_scale.float().reshape(1, 1, 1)).reshape(rows, cols)


def _rht16_ref(x: torch.Tensor, sign_mask: int = 0xB4D2) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=x.device, dtype=torch.float32)
    for _ in range(4):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    signs = torch.tensor([-1.0 if ((sign_mask >> i) & 1) else 1.0 for i in range(16)], device=x.device, dtype=torch.float32)
    q = (h * 0.25) * signs.unsqueeze(0)
    return (x.float().reshape(-1, 16) @ q.T).reshape_as(x)


def _ref_swiglu_fwd(gu: torch.Tensor, clamp_limit: float | None = None) -> torch.Tensor:
    g, u = gu.float().chunk(2, dim=-1)
    if clamp_limit is not None:
        g = g.clamp(max=clamp_limit)
        u = u.clamp(min=-clamp_limit, max=clamp_limit)
    return F.silu(g) * u


def _ref_swiglu_bwd(gu: torch.Tensor, da: torch.Tensor, clamp_limit: float | None = None) -> torch.Tensor:
    g_raw, u_raw = gu.float().chunk(2, dim=-1)
    g = g_raw.clamp(max=clamp_limit) if clamp_limit is not None else g_raw
    u = u_raw.clamp(min=-clamp_limit, max=clamp_limit) if clamp_limit is not None else u_raw
    sig = torch.sigmoid(g)
    silu = g * sig
    dg = da.float() * u * (sig + silu * (1.0 - sig))
    du = da.float() * silu
    if clamp_limit is not None:
        dg = torch.where(g_raw > clamp_limit, torch.zeros_like(dg), dg)
        du = torch.where(u_raw.abs() > clamp_limit, torch.zeros_like(du), du)
    return torch.cat([dg, du], dim=-1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("return_colwise", [False, True])
def test_rmsnorm_rht_nvfp4_quantize_forward(dtype, return_colwise):
    _require_sm100()
    torch.manual_seed(11)
    m, k = 143, 192
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    res = torch.randn(m, k, device="cuda", dtype=dtype)
    w = (0.5 + torch.rand(k, device="cuda", dtype=dtype)).contiguous()
    eps = 1e-5

    out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(
        x,
        w,
        eps=eps,
        rht_row=False,
        rht_col=True,
        return_colwise=return_colwise,
        return_rstd=True,
        residual=res,
        swizzle_scales=True,
    )

    x_sum = (x.float() + res.float()).to(dtype)
    torch.testing.assert_close(out["residual_output"], x_sum, atol=0, rtol=0)
    ref_rstd = torch.rsqrt(x_sum.float().pow(2).mean(dim=-1) + eps)
    torch.testing.assert_close(out["rstd"], ref_rstd, atol=1e-4, rtol=1e-4)

    ref_norm = x_sum.float() * ref_rstd.unsqueeze(-1) * w.float().unsqueeze(0)
    dq_row = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], m, k, swizzled=True)
    cos_row = F.cosine_similarity(dq_row.reshape(-1), ref_norm.reshape(-1), dim=0).item()
    assert cos_row > 0.99

    if return_colwise:
        m_pad = ((m + 15) // 16) * 16
        dq_col = _dequant_nvfp4(out["colwise_packed_tensor"], out["colwise_scale_tensor"], out["decode_scale"], k, m_pad, swizzled=True)
        ref_col_pad = F.pad(ref_norm, (0, 0, 0, m_pad - m)).T.contiguous()
        ref_col_rht = _rht16_ref(ref_col_pad)
        cos_col = F.cosine_similarity(dq_col.reshape(-1), ref_col_rht.reshape(-1), dim=0).item()
        assert cos_col > 0.99


@pytest.mark.parametrize("clamp_limit", [None, 3.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_swiglu_nvfp4_quantize_forward_and_backward(clamp_limit, dtype):
    _require_sm100()
    torch.manual_seed(23)
    m, inner = 135, 160
    gu = (torch.randn(m, 2 * inner, device="cuda", dtype=dtype) * 2.0).contiguous()
    da = torch.randn(m, inner, device="cuda", dtype=dtype)

    ref_fwd = _ref_swiglu_fwd(gu, clamp_limit=clamp_limit)
    enc_fwd = torch.tensor([2688.0 / max(ref_fwd.abs().max().item(), 1e-6)], device="cuda", dtype=torch.float32)
    out_fwd = cudnn.ops.swiglu_nvfp4_quantize_forward(
        gu,
        enc_fwd,
        clamp_limit=clamp_limit,
        rht_row=False,
        rht_col=True,
        return_colwise=True,
        swizzle_scales=True,
    )
    dq_fwd = _dequant_nvfp4(out_fwd["packed_tensor"], out_fwd["scale_tensor"], out_fwd["decode_scale"], m, inner, swizzled=True)
    assert F.cosine_similarity(dq_fwd.reshape(-1), ref_fwd.reshape(-1), dim=0).item() > 0.99

    m_pad = ((m + 15) // 16) * 16
    dq_fwd_col = _dequant_nvfp4(out_fwd["colwise_packed_tensor"], out_fwd["colwise_scale_tensor"], out_fwd["decode_scale"], inner, m_pad, swizzled=True)
    ref_fwd_col_rht = _rht16_ref(F.pad(ref_fwd, (0, 0, 0, m_pad - m)).T.contiguous())
    assert F.cosine_similarity(dq_fwd_col.reshape(-1), ref_fwd_col_rht.reshape(-1), dim=0).item() > 0.99

    ref_bwd = _ref_swiglu_bwd(gu, da, clamp_limit=clamp_limit)
    enc_bwd = torch.tensor([2688.0 / max(ref_bwd.abs().max().item(), 1e-6)], device="cuda", dtype=torch.float32)
    out_bwd = cudnn.ops.swiglu_nvfp4_quantize_backward(
        gu,
        da,
        enc_bwd,
        clamp_limit=clamp_limit,
        stochastic_rounding=False,
        rht_row=False,
        rht_col=True,
        return_colwise=True,
        swizzle_scales=True,
    )
    dq_bwd = _dequant_nvfp4(out_bwd["packed_tensor"], out_bwd["scale_tensor"], out_bwd["decode_scale"], m, 2 * inner, swizzled=True)
    assert F.cosine_similarity(dq_bwd.reshape(-1), ref_bwd.reshape(-1), dim=0).item() > 0.99

    dq_bwd_col = _dequant_nvfp4(out_bwd["colwise_packed_tensor"], out_bwd["colwise_scale_tensor"], out_bwd["decode_scale"], 2 * inner, m_pad, swizzled=True)
    ref_bwd_col_rht = _rht16_ref(F.pad(ref_bwd, (0, 0, 0, m_pad - m)).T.contiguous())
    assert F.cosine_similarity(dq_bwd_col.reshape(-1), ref_bwd_col_rht.reshape(-1), dim=0).item() > 0.99


@pytest.mark.parametrize("grad_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gate_up_interleave", [False, True])
def test_nvfp4_adamw_step_forward_reference_and_bitwise_wt(grad_dtype, gate_up_interleave):
    _require_sm100()
    torch.manual_seed(31)
    e, n, k = 3, (160 if gate_up_interleave else 144), 160
    w = torch.randn(e, n, k, device="cuda", dtype=torch.float32)
    m1 = torch.randn(e, n, k, device="cuda", dtype=torch.float32) * 0.1
    v1 = torch.rand(e, n, k, device="cuda", dtype=torch.float32) * 0.05
    grad = torch.randn(e, n, k, device="cuda", dtype=grad_dtype)

    w_ref, m_ref, v_ref = w.clone(), m1.clone(), v1.clone()
    lr, beta1, beta2, eps, wd, step, gscale = 3e-4, 0.9, 0.999, 1e-8, 0.01, 5, 0.5
    g_f32 = grad.float() * gscale
    m_ref.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
    v_ref.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
    w_ref.mul_(1.0 - lr * wd).addcdiv_(m_ref, (v_ref / (1.0 - beta2**step)).sqrt().add_(eps), value=-lr / (1.0 - beta1**step))

    enc = torch.tensor([2688.0 / max(w_ref.abs().max().item(), 1e-6)], device="cuda", dtype=torch.float32)
    out = cudnn.ops.nvfp4_adamw_step_forward(
        w,
        grad,
        m1,
        v1,
        enc,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=wd,
        step=step,
        grad_scale=gscale,
        return_transpose=True,
        swizzle_scales=True,
        gate_up_interleave=gate_up_interleave,
        collect_amax=True,
    )

    torch.testing.assert_close(w, w_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m1, m_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v1, v_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["next_amax"].item(), w_ref.abs().max().item(), atol=1e-5, rtol=1e-5)

    for ei in range(e):
        nib_w = _unpack_e2m1_nibbles_u8(out["packed_tensor"][ei], n, k)
        nib_wt = _unpack_e2m1_nibbles_u8(out["transposed_packed_tensor"][ei], k, n)
        sf_w_u8 = _unswizzle_f8_128x4_u8(out["scale_tensor"][ei], n, k // 16)
        sf_wt_u8 = _unswizzle_f8_128x4_u8(out["transposed_scale_tensor"][ei], k, n // 16)
        dq_w = _dequant_nvfp4(out["packed_tensor"][ei], out["scale_tensor"][ei], out["decode_scale"], n, k, swizzled=True)
        dq_wt = _dequant_nvfp4(out["transposed_packed_tensor"][ei], out["transposed_scale_tensor"][ei], out["decode_scale"], k, n, swizzled=True)
        if gate_up_interleave:
            half = n // 2
            nib_w = torch.cat([nib_w.view(half // 16, 2, 16, k)[:, 0].reshape(half, k), nib_w.view(half // 16, 2, 16, k)[:, 1].reshape(half, k)], dim=0)
            sf_w_u8 = torch.cat(
                [sf_w_u8.view(half // 16, 2, 16, k // 16)[:, 0].reshape(half, k // 16), sf_w_u8.view(half // 16, 2, 16, k // 16)[:, 1].reshape(half, k // 16)],
                dim=0,
            )
            dq_w = torch.cat([dq_w.view(half // 16, 2, 16, k)[:, 0].reshape(half, k), dq_w.view(half // 16, 2, 16, k)[:, 1].reshape(half, k)], dim=0)
        assert torch.equal(nib_w.T, nib_wt)
        assert torch.equal(sf_w_u8.view(n // 16, 16, k // 16)[:, 0, :].T, sf_wt_u8.view(k // 16, 16, n // 16)[:, 0, :])
        assert torch.equal(sf_w_u8.view(n // 16, 16, k // 16), sf_w_u8.view(n // 16, 16, k // 16)[:, :1, :].expand(-1, 16, -1))
        assert torch.equal(sf_wt_u8.view(k // 16, 16, n // 16), sf_wt_u8.view(k // 16, 16, n // 16)[:, :1, :].expand(-1, 16, -1))
        torch.testing.assert_close(dq_w.T, dq_wt, atol=0, rtol=0)
        assert F.cosine_similarity(dq_w.reshape(-1), w_ref[ei].reshape(-1), dim=0).item() > 0.99


def test_nvfp4_fused_ops_explicit_stream_cuda_graph_and_zero_sync():
    arch = _require_sm100()
    torch.manual_seed(42)
    m, k = 128, 128
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_rms = torch.ones(k, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16)
    da = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    w_adam = torch.randn(k, k, device="cuda", dtype=torch.float32)
    g_adam = torch.randn(k, k, device="cuda", dtype=torch.bfloat16)
    m_adam = torch.zeros_like(w_adam)
    v_adam = torch.zeros_like(w_adam)
    enc = torch.tensor([100.0], device="cuda", dtype=torch.float32)

    fp4_dt = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    out_wp = torch.empty((k, k // 2), device="cuda", dtype=fp4_dt)
    out_ws = torch.empty((k, k // 16), device="cuda", dtype=torch.float8_e4m3fn)
    out_wtp = torch.empty((k, k // 2), device="cuda", dtype=fp4_dt)
    out_wts = torch.empty((k, k // 16), device="cuda", dtype=torch.float8_e4m3fn)
    out_amax = torch.zeros((1,), device="cuda", dtype=torch.float32)

    # Warmup compile cache on default stream + explicit non-default stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w_rms, return_colwise=True, stream=s)
    cudnn.ops.swiglu_nvfp4_quantize_forward(gu, return_colwise=True, stream=s)
    cudnn.ops.swiglu_nvfp4_quantize_backward(gu, da, stochastic_rounding=arch in _SR_ARCHS, stream=s)
    cudnn.ops.nvfp4_adamw_step_forward(
        w_adam,
        g_adam,
        m_adam,
        v_adam,
        enc,
        out_w_packed=out_wp,
        out_w_scales=out_ws,
        out_wt_packed=out_wtp,
        out_wt_scales=out_wts,
        out_amax=out_amax,
        stream=s,
    )
    s.synchronize()

    # Warmup env-stream variants too
    cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w_rms)
    cudnn.ops.swiglu_nvfp4_quantize_forward(gu)
    cudnn.ops.swiglu_nvfp4_quantize_backward(gu, da)
    cudnn.ops.nvfp4_adamw_step_forward(
        w_adam,
        g_adam,
        m_adam,
        v_adam,
        enc,
        out_w_packed=out_wp,
        out_w_scales=out_ws,
        out_wt_packed=out_wtp,
        out_wt_scales=out_wts,
        out_amax=out_amax,
    )
    torch.cuda.synchronize()

    # Zero D2H sync + plan-time-only compile_cached reuse
    from cudnn.frost import compiled_cache

    hits_before = compiled_cache.stats()["memo_hits"]
    torch.cuda.set_sync_debug_mode("error")
    try:
        cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w_rms)
        cudnn.ops.swiglu_nvfp4_quantize_forward(gu, clamp_limit=None)
        cudnn.ops.swiglu_nvfp4_quantize_backward(gu, da, clamp_limit=None)
        cudnn.ops.nvfp4_adamw_step_forward(
            w_adam,
            g_adam,
            m_adam,
            v_adam,
            enc,
            out_w_packed=out_wp,
            out_w_scales=out_ws,
            out_wt_packed=out_wtp,
            out_wt_scales=out_wts,
            out_amax=out_amax,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert compiled_cache.stats()["memo_hits"] >= hits_before + 4

    # Varied runtime shapes (M, K) must reuse the exact same compiled artifacts (0 new misses)
    misses_before = compiled_cache.stats()["misses"]
    hits_v_before = compiled_cache.stats()["memo_hits"]
    x_v = torch.randn(144, 192, device="cuda", dtype=torch.bfloat16)
    w_rms_v = torch.ones(192, device="cuda", dtype=torch.bfloat16)
    gu_v = torch.randn(144, 384, device="cuda", dtype=torch.bfloat16)
    da_v = torch.randn(144, 192, device="cuda", dtype=torch.bfloat16)
    w_v = torch.randn(144, 192, device="cuda", dtype=torch.float32)
    cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x_v, w_rms_v)
    cudnn.ops.swiglu_nvfp4_quantize_forward(gu_v, clamp_limit=None)
    cudnn.ops.swiglu_nvfp4_quantize_backward(gu_v, da_v, clamp_limit=None)
    cudnn.ops.nvfp4_adamw_step_forward(w_v, torch.zeros_like(w_v, dtype=torch.bfloat16), torch.zeros_like(w_v), torch.zeros_like(w_v), enc)
    torch.cuda.synchronize()
    assert compiled_cache.stats()["misses"] == misses_before
    assert compiled_cache.stats()["memo_hits"] >= hits_v_before + 4

    # CUDA Graph capture & two consecutive replays with device step tensor must match two eager steps
    w_g = torch.full((k, k), 10.0, device="cuda", dtype=torch.float32)
    g_g = torch.ones((k, k), device="cuda", dtype=torch.float32)
    m_g = torch.zeros_like(w_g)
    v_g = torch.zeros_like(w_g)
    step_g = torch.zeros((1,), device="cuda", dtype=torch.int64)

    w_e = w_g.clone()
    m_e = m_g.clone()
    v_e = v_g.clone()
    for step_idx in (1, 2):
        cudnn.ops.nvfp4_adamw_step_forward(w_e, g_g, m_e, v_e, enc, lr=1.0, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, step=step_idx)

    # Warmup step-tensor specialization on side stream before graph capture
    w_warm = w_g.clone()
    m_warm = m_g.clone()
    v_warm = v_g.clone()
    step_warm = torch.ones((1,), device="cuda", dtype=torch.int64)
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        cudnn.ops.nvfp4_adamw_step_forward(
            w_warm,
            g_g,
            m_warm,
            v_warm,
            enc,
            lr=1.0,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.0,
            step=step_warm,
            out_w_packed=out_wp,
            out_w_scales=out_ws,
            out_wt_packed=out_wtp,
            out_wt_scales=out_wts,
            out_amax=out_amax,
        )
    s_cap.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=s_cap):
            step_g.add_(1)
            cudnn.ops.nvfp4_adamw_step_forward(
                w_g,
                g_g,
                m_g,
                v_g,
                enc,
                lr=1.0,
                beta1=0.9,
                beta2=0.999,
                eps=1e-8,
                weight_decay=0.0,
                step=step_g,
                out_w_packed=out_wp,
                out_w_scales=out_ws,
                out_wt_packed=out_wtp,
                out_wt_scales=out_wts,
                out_amax=out_amax,
            )
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
    finally:
        graph.reset()
    torch.testing.assert_close(w_g, w_e, atol=1e-5, rtol=1e-5)
    # Two unit-gradient steps with lr=1, wd=0 must subtract 1.0 each (8.0, not ~7.656)
    torch.testing.assert_close(w_g, torch.full_like(w_g, 8.0), atol=1e-4, rtol=1e-4)
    assert math.isfinite(out_amax.item()) and out_amax.item() > 0.0

    # Integer steps use repeated squaring. Compare the FP32 update across step representations.
    w_i32 = torch.full((k, k), 10.0, device="cuda", dtype=torch.float32)
    m_i32 = torch.zeros_like(w_i32)
    v_i32 = torch.zeros_like(w_i32)
    for step_idx in (1, 2):
        step_t32 = torch.tensor([step_idx], device="cuda", dtype=torch.int32)
        cudnn.ops.nvfp4_adamw_step_forward(w_i32, g_g, m_i32, v_i32, enc, lr=1.0, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, step=step_t32)
    torch.testing.assert_close(w_i32, w_e, atol=1e-5, rtol=1e-5)


def test_fused_clear_memo_releases_compiled_owner(monkeypatch):
    import weakref

    from cudnn.frost import compiled_cache

    pytest.importorskip("cudnn.quantize.nvfp4_training.fused_api")
    kernels = pytest.importorskip("cudnn.quantize.nvfp4_training.fused_kernels")

    class Owner:
        pass

    monkeypatch.setattr(kernels, "_FAST_MEMO_KEYS", {})
    monkeypatch.setattr(compiled_cache, "_MEMO", {})
    monkeypatch.setattr(compiled_cache, "_stats", dict.fromkeys(compiled_cache._stats, 0))
    monkeypatch.setattr(compiled_cache, "_memo_device", lambda: (0, 0))
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "1")
    monkeypatch.setenv("CUTE_DSL_ARCH", "auto")

    calls = []

    def compile_stub(op, *, cache_key, symbol, options):
        calls.append(cache_key)
        key = compiled_cache.make_memo_key(cache_key, symbol, options, False)
        owner = Owner()
        owner._compiled_cache_raw = Owner()
        compiled_cache._MEMO[key] = owner
        return owner

    monkeypatch.setattr(kernels, "compile_cached", compile_stub)

    def resolve():
        return kernels._resolve_compiled(("release-test",), "release-test", None, (), (10, 0), 0)

    owner, entry = resolve()
    assert len(calls) == 1 and len(kernels._FAST_MEMO_KEYS) == 1
    assert resolve() == (owner, entry)
    assert len(calls) == 1 and compiled_cache._stats["memo_hits"] == 1

    from cudnn.frost import device as frost_device

    with frost_device.build_sm_budget(32):
        carved_owner, carved_entry = resolve()
        assert carved_owner is not owner and len(calls) == 2 and len(kernels._FAST_MEMO_KEYS) == 2
        assert resolve() == (carved_owner, carved_entry)
        assert len(calls) == 2 and compiled_cache._stats["memo_hits"] == 2
    del carved_owner, carved_entry

    refs = weakref.ref(owner), weakref.ref(entry)
    compiled_cache.clear_memo()
    assert owner._compiled_cache_raw is entry
    del owner, entry
    assert all(ref() is None for ref in refs)
    new_owner, new_entry = resolve()
    assert len(calls) == 3
    assert new_owner._compiled_cache_raw is new_entry


def test_adamw_step_representation_near_cancellation():
    _require_sm100()
    enc = torch.tensor([2.0**30], device="cuda")
    lr = 2.0**-25 * (1 + 2.0**-24 - 2.0**-27 - 2.0**-29)

    def run(step):
        w, g, m, v = (torch.ones((128, 128), device="cuda") for _ in range(4))
        out = cudnn.ops.nvfp4_adamw_step_forward(w, g, m, v, enc, beta1=1 - 2.0**-27, beta2=0.0, eps=0.0, weight_decay=0.0, lr=lr, step=step)
        return w, out["packed_tensor"].view(torch.uint8)

    reference, _ = run(4)
    for dtype in (torch.int32, torch.int64, torch.float64):
        step = torch.tensor([4], device="cuda", dtype=dtype)
        weight, codes = run(step)
        torch.testing.assert_close(weight, reference, atol=1e-5, rtol=1e-5)
        replay, replay_codes = run(step)
        assert torch.equal(weight.view(torch.uint8), replay.view(torch.uint8))
        assert torch.equal(codes, replay_codes)


def test_rmsnorm_persistent_grid_over_4096_rows():
    _require_sm100()
    torch.manual_seed(7)
    m, k = 4608, 4096
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(k, device="cuda", dtype=torch.bfloat16)
    out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w, rht=False, return_rstd=True, swizzle_scales=False)
    xf = x.float()
    rstd_ref = torch.rsqrt((xf * xf).mean(dim=-1) + 1e-5)
    torch.testing.assert_close(out["rstd"], rstd_ref, atol=1e-3, rtol=1e-3)
    y_ref = xf * rstd_ref.unsqueeze(-1) * w.float()
    dq = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], m, k, swizzled=False)
    assert F.cosine_similarity(dq.reshape(-1), y_ref.reshape(-1), dim=0).item() > 0.99


def test_swiglu_bwd_clamp_boundary_includes_endpoints():
    _require_sm100()
    m, inner = 16, 16
    limit = 1.0
    gu = torch.full((m, 2 * inner), limit, device="cuda", dtype=torch.float32)
    da = torch.ones((m, inner), device="cuda", dtype=torch.float32)
    enc = torch.tensor([100.0], device="cuda", dtype=torch.float32)
    out = cudnn.ops.swiglu_nvfp4_quantize_backward(
        gu, da, enc, clamp_limit=limit, stochastic_rounding=False, rht=False, return_colwise=False, swizzle_scales=False
    )
    dq = _dequant_nvfp4(out["packed_tensor"], out["scale_tensor"], out["decode_scale"], m, 2 * inner, swizzled=False)
    sig = 1.0 / (1.0 + math.exp(-limit))
    expected_dg = limit * (sig + limit * sig * (1.0 - sig))
    expected_du = limit * sig
    torch.testing.assert_close(dq[:, :inner], torch.full((m, inner), expected_dg, device="cuda"), atol=0.1, rtol=0.1)
    torch.testing.assert_close(dq[:, inner:], torch.full((m, inner), expected_du, device="cuda"), atol=0.1, rtol=0.1)


def test_fused_ops_tuple_unpacking_stream0_and_version_bump(monkeypatch):
    _require_sm100()
    m, k = 32, 32
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_rms = torch.ones(k, device="cuda", dtype=torch.bfloat16)
    res_in = torch.randn_like(x)
    gu = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16)
    da = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    # Tuple unpacking must expose optional outputs alongside named keys
    r_out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w_rms, return_rstd=True, residual=res_in)
    assert len(r_out) == 6
    assert tuple(r_out.keys()) == ("packed_tensor", "scale_tensor", "encode_scale", "decode_scale", "rstd", "residual_output")
    assert len(tuple(r_out)) == 6
    rd_out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w_rms, return_colwise=True, return_rstd=True, residual=res_in)
    assert tuple(rd_out.keys()) == (
        "packed_tensor",
        "scale_tensor",
        "encode_scale",
        "decode_scale",
        "colwise_packed_tensor",
        "colwise_scale_tensor",
        "rstd",
        "residual_output",
    )
    assert len(tuple(rd_out)) == 8

    s_out = cudnn.ops.swiglu_nvfp4_quantize_forward(gu, return_colwise=True)
    assert len(s_out) == 6 and len(tuple(s_out)) == 6

    sb_out = cudnn.ops.swiglu_nvfp4_quantize_backward(gu, da, return_colwise=True)
    assert len(sb_out) == 6 and len(tuple(sb_out)) == 6

    wf = torch.randn(k, k, device="cuda", dtype=torch.float32)
    gf = torch.randn(k, k, device="cuda", dtype=torch.float32)
    mf = torch.zeros_like(wf)
    vf = torch.zeros_like(wf)
    enc = torch.tensor([100.0], device="cuda", dtype=torch.float32)

    # Raw stream=0 must not call torch.cuda.ExternalStream (Rule 5 sentinel-aware context)
    def _forbid_external_stream(*args, **kwargs):
        raise AssertionError("ExternalStream must not be called for default stream handle 0")

    monkeypatch.setattr(torch.cuda, "ExternalStream", _forbid_external_stream)
    ver_before = wf._version
    a_out = cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, return_transpose=True, collect_amax=True, stream=0)
    assert wf._version == ver_before + 1
    assert len(a_out) == 7 and len(tuple(a_out)) == 7
    assert tuple(a_out.keys()) == (
        "packed_tensor",
        "scale_tensor",
        "encode_scale",
        "decode_scale",
        "transposed_packed_tensor",
        "transposed_scale_tensor",
        "next_amax",
    )


def test_fused_ops_multi_device_cache_separation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    for dev_idx in (0, 1):
        _require_sm100(torch.device(f"cuda:{dev_idx}"))
    for dev_idx in (0, 1):
        dev = torch.device(f"cuda:{dev_idx}")
        x = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
        w = torch.ones(64, device=dev, dtype=torch.bfloat16)
        out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w, return_rstd=True)
        assert out["packed_tensor"].device == dev
        assert torch.isfinite(out["rstd"]).all()
        wf = torch.randn(64, 64, device=dev, dtype=torch.float32)
        gf = torch.randn(64, 64, device=dev, dtype=torch.float32)
        mf = torch.zeros_like(wf)
        vf = torch.zeros_like(wf)
        enc = torch.tensor([100.0], device=dev, dtype=torch.float32)
        a_out = cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc)
        assert a_out["packed_tensor"].device == dev
        assert torch.isfinite(a_out["next_amax"]).all()


def test_nvfp4_fused_ops_input_validation():
    _require_sm100()
    x = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(32, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="eps"):
        cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w, eps=-1.0)
    with pytest.raises(ValueError, match="eps"):
        cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w, eps=False)
    with pytest.raises(ValueError, match="clamp_limit"):
        cudnn.ops.swiglu_nvfp4_quantize_forward(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16), clamp_limit=0.0)
    with pytest.raises(ValueError, match="clamp_limit"):
        cudnn.ops.swiglu_nvfp4_quantize_forward(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16), clamp_limit=True)
    with pytest.raises(ValueError, match="clamp_limit"):
        cudnn.ops.swiglu_nvfp4_quantize_backward(
            torch.randn(32, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(32, 32, device="cuda", dtype=torch.bfloat16),
            clamp_limit=-2.0,
        )

    wf = torch.randn(32, 32, device="cuda", dtype=torch.float32)
    gf = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
    mf = torch.zeros_like(wf)
    vf = torch.zeros_like(wf)
    enc = torch.tensor([100.0], device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="beta1"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, beta1=1.0)
    with pytest.raises(ValueError, match="beta1"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, beta1=False)
    with pytest.raises(ValueError, match="lr"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, lr=float("nan"))
    with pytest.raises(ValueError, match="lr"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, lr=True)
    with pytest.raises(ValueError, match="weight_decay"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, lr=0.0, weight_decay=float("inf"))
    with pytest.raises(ValueError, match="grad_scale"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, grad_scale=float("inf"))

    # Aliasing out_amax=encode_scale must be rejected BEFORE zeroing encode_scale
    with pytest.raises(ValueError, match="alias or overlap"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, collect_amax=True, out_amax=enc)
    assert enc.item() == 100.0

    # Overlapping mutated AdamW state tensors must be rejected both with and without optional outputs
    with pytest.raises(ValueError, match="alias or overlap"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, mf, enc)
    out_w_ok = torch.empty((32, 16), device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="alias or overlap"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, mf, enc, out_w_packed=out_w_ok)
    # Partially overlapping 16-byte-aligned slices of weight and exp_avg must also be rejected
    slab = torch.zeros((48, 32), device="cuda", dtype=torch.float32)
    w_ov = slab[:32]
    m_ov = slab[16:48]
    assert w_ov.data_ptr() % 16 == 0 and m_ov.data_ptr() % 16 == 0
    with pytest.raises(ValueError, match="alias or overlap"):
        cudnn.ops.nvfp4_adamw_step_forward(w_ov, gf, m_ov, vf, enc)

    # Inactive caller outputs must NOT have their autograd version bumped
    unused_wt = torch.empty((32, 16), device="cuda", dtype=torch.uint8)
    unused_amax = torch.zeros((1,), device="cuda", dtype=torch.float32)
    wt_ver, am_ver = unused_wt._version, unused_amax._version
    cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, return_transpose=False, collect_amax=False, out_wt_packed=unused_wt, out_amax=unused_amax)
    assert unused_wt._version == wt_ver
    assert unused_amax._version == am_ver
    with pytest.raises(ValueError, match="step"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, step=0)
    with pytest.raises(ValueError, match="out_w_packed"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, out_w_packed=torch.empty((16, 16), device="cuda", dtype=torch.uint8))

    # Lazy-negative views: reject writable state/output buffers and resolve read-only inputs accurately
    neg_w = torch._neg_view(wf)
    neg_g = torch._neg_view(gf)
    neg_amax = torch.complex(torch.zeros((1,), device="cuda", dtype=torch.float32), torch.ones((1,), device="cuda", dtype=torch.float32)).conj().imag
    assert neg_w.is_neg() and neg_w.is_contiguous() and neg_g.is_neg() and neg_g.is_contiguous() and neg_amax.is_neg()
    with pytest.raises(ValueError, match="lazy-negative"):
        cudnn.ops.nvfp4_adamw_step_forward(neg_w, gf, mf, vf, enc)
    with pytest.raises(ValueError, match="lazy-negative"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, neg_w, vf, enc)
    with pytest.raises(ValueError, match="lazy-negative"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, neg_w, enc)
    with pytest.raises(ValueError, match="lazy-negative"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, out_amax=neg_amax)
    neg_w_sf = torch._neg_view(torch.ones((128, 4), device="cuda", dtype=torch.float8_e4m3fn))
    assert neg_w_sf.is_neg() and neg_w_sf.is_contiguous()
    with pytest.raises(ValueError, match="lazy-negative"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, out_w_scales=neg_w_sf)
    with pytest.raises(ValueError, match="lazy-negative"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, out_wt_scales=neg_w_sf)

    w_a, m_a, v_a = wf.clone(), mf.clone(), vf.clone()
    w_b, m_b, v_b = wf.clone(), mf.clone(), vf.clone()
    out_a = cudnn.ops.nvfp4_adamw_step_forward(w_a, neg_g, m_a, v_a, enc)
    out_b = cudnn.ops.nvfp4_adamw_step_forward(w_b, neg_g.clone(), m_b, v_b, enc)
    assert torch.equal(w_a, w_b) and torch.equal(m_a, m_b) and torch.equal(v_a, v_b)
    assert torch.equal(out_a["packed_tensor"].view(torch.uint8), out_b["packed_tensor"].view(torch.uint8))
    assert torch.equal(out_a["scale_tensor"].view(torch.uint8), out_b["scale_tensor"].view(torch.uint8))

    # Explicit-stream materialization of lazy-negative inputs must happen inside the requested stream (Rule 5)
    x_neg = torch._neg_view(torch.randn((32, 32), device="cuda", dtype=torch.float32))
    rw_neg = torch._neg_view(torch.ones((32,), device="cuda", dtype=torch.float32))
    ga_neg = torch._neg_view(torch.randn((32, 16), device="cuda", dtype=torch.float32))
    x_mat, rw_mat, ga_mat = x_neg.clone(), rw_neg.clone(), ga_neg.clone()
    assert x_neg.is_neg() and x_neg.is_contiguous() and rw_neg.is_neg() and rw_neg.is_contiguous() and ga_neg.is_neg()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    r_a = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x_neg, rw_neg, rht=False, stream=s)
    r_b = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x_mat, rw_mat, rht=False, stream=s)
    s_a = cudnn.ops.swiglu_nvfp4_quantize_forward(x_neg, stream=s)
    s_b = cudnn.ops.swiglu_nvfp4_quantize_forward(x_mat, stream=s)
    sb_a = cudnn.ops.swiglu_nvfp4_quantize_backward(x_neg, ga_neg, stochastic_rounding=False, stream=s)
    sb_b = cudnn.ops.swiglu_nvfp4_quantize_backward(x_mat, ga_mat, stochastic_rounding=False, stream=s)
    s.synchronize()
    assert torch.equal(r_a["packed_tensor"].view(torch.uint8), r_b["packed_tensor"].view(torch.uint8))
    assert torch.equal(r_a["scale_tensor"].view(torch.uint8), r_b["scale_tensor"].view(torch.uint8))
    assert torch.equal(s_a["packed_tensor"].view(torch.uint8), s_b["packed_tensor"].view(torch.uint8))
    assert torch.equal(s_a["scale_tensor"].view(torch.uint8), s_b["scale_tensor"].view(torch.uint8))
    assert torch.equal(sb_a["packed_tensor"].view(torch.uint8), sb_b["packed_tensor"].view(torch.uint8))
    assert torch.equal(sb_a["scale_tensor"].view(torch.uint8), sb_b["scale_tensor"].view(torch.uint8))
    assert torch.equal(sb_a["colwise_packed_tensor"].view(torch.uint8), sb_b["colwise_packed_tensor"].view(torch.uint8))
    assert torch.equal(sb_a["colwise_scale_tensor"].view(torch.uint8), sb_b["colwise_scale_tensor"].view(torch.uint8))


def test_nvfp4_fused_ops_reject_stochastic_rounding_on_sm120(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from cudnn.quantize.nvfp4_training import fused_api

    x = torch.empty((16, 32), device="cuda")
    monkeypatch.setattr(fused_api, "_check_sm100_or_newer", lambda device: (12, 0))
    monkeypatch.setattr(fused_api, "_fused_kernels", lambda: pytest.fail("expected rejection before kernel import"))
    fused_api._check_fused_device_and_dsl(x.device)  # Warm the device cache.
    with pytest.raises(NotImplementedError, match="stochastic_rounding"):
        cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, x[0], stochastic_rounding=True)
    with pytest.raises(NotImplementedError, match="stochastic_rounding"):
        cudnn.ops.swiglu_nvfp4_quantize_backward(x, x.view(32, 16)[:16], stochastic_rounding=True)


def test_nvfp4_fused_ops_sm107_and_dsl_decline(monkeypatch):
    """Rule 7: SM107 requires CuTe DSL compiler >= CUDA 13.4 before JIT, and sub-floor DSL declines cleanly (runs independently of GPU arch)."""
    fused_api_mod = pytest.importorskip("cudnn.quantize.nvfp4_training.fused_api")

    with monkeypatch.context() as mp:
        mp.setattr(fused_api_mod, "_check_sm100_or_newer", lambda dev: (10, 7))
        mp.setattr(fused_api_mod, "cutedsl_arch_requirement_error", lambda cc: None)
        mp.setattr(fused_api_mod, "_dsl_compiler_version", lambda: (12, 9))
        with pytest.raises(RuntimeError, match="CUDA 13.4"):
            fused_api_mod._check_fused_device_and_dsl(torch.device("cuda:0"), "nvfp4_adamw_step_forward")
    with monkeypatch.context() as mp:
        mp.setattr(fused_api_mod, "_check_sm100_or_newer", lambda dev: (10, 0))
        mp.setattr(fused_api_mod, "cutedsl_requirement_error", lambda *a, **kw: "CuTe DSL >= 4.7.0 required")
        with pytest.raises(RuntimeError, match="4.7.0"):
            fused_api_mod._check_fused_device_and_dsl(torch.device("cuda:0"), "rmsnorm_rht_nvfp4_quantize_forward")

    # Verify NaN and bool scalar guards
    if torch.cuda.is_available():
        x = torch.zeros((16, 32), dtype=torch.bfloat16, device="cuda")
        w = torch.ones((32,), dtype=torch.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="eps"):
            fused_api_mod.rmsnorm_rht_nvfp4_quantize_forward(x, w, eps=float("nan"))
        with pytest.raises(ValueError, match="clamp_limit"):
            fused_api_mod.swiglu_nvfp4_quantize_forward(x, clamp_limit=float("nan"))
        w32 = torch.zeros((16, 16), dtype=torch.float32, device="cuda")
        enc = torch.ones((1,), dtype=torch.float32, device="cuda")
        with pytest.raises(ValueError, match="step"):
            fused_api_mod.nvfp4_adamw_step_forward(w32, w32.clone(), w32.clone(), w32.clone(), enc, step=True)
        with pytest.raises(ValueError, match="step"):
            fused_api_mod.nvfp4_adamw_step_forward(w32, w32.clone(), w32.clone(), w32.clone(), enc, step=float("nan"))


def test_nvfp4_fused_ops_large_encode_scale_split():
    """Fused AdamW, RMSNorm and SwiGLU match standalone split-scale packing at encode_scale=2^127."""
    _require_sm100()
    dev = torch.device("cuda")
    m, k = 128, 128
    enc = torch.tensor([2.0**127], dtype=torch.float32, device=dev)

    # 1. AdamW W and W^T at W = 2^-126, encode_scale = 2^127 (lr=wd=0 => unchanged weight, must match standalone bitwise: 0x77, not clipped 0x66)
    w = torch.full((m, k), 2.0**-126, dtype=torch.float32, device=dev)
    g = torch.zeros_like(w)
    m1 = torch.zeros_like(w)
    v1 = torch.zeros_like(w)
    a_out = cudnn.ops.nvfp4_adamw_step_forward(
        w,
        g,
        m1,
        v1,
        enc,
        lr=0.0,
        weight_decay=0.0,
        return_transpose=True,
        swizzle_scales=False,
        swizzle_transpose_scales=False,
        collect_amax=False,
    )
    sa_out = cudnn.ops.nvfp4_weight_2d_quantize_forward(
        w,
        encode_scale=enc,
        return_transpose=True,
        swizzle_scales=False,
        swizzle_transpose_scales=False,
    )
    assert torch.equal(a_out["packed_tensor"].view(torch.uint8), sa_out["packed_tensor"].view(torch.uint8))
    assert torch.equal(a_out["scale_tensor"].view(torch.uint8), sa_out["scale_tensor"].view(torch.uint8))
    assert torch.equal(a_out["transposed_packed_tensor"].view(torch.uint8), sa_out["transposed_packed_tensor"].view(torch.uint8))
    assert torch.equal(a_out["transposed_scale_tensor"].view(torch.uint8), sa_out["transposed_scale_tensor"].view(torch.uint8))
    assert torch.all(a_out["packed_tensor"].view(torch.uint8) == 0x77)
    assert torch.all(a_out["transposed_packed_tensor"].view(torch.uint8) == 0x77)

    # 2. RMSNorm (1D and dual row+col) at output = 2^-126 (x=1, eps=0 => rstd=1, weight=2^-126), encode_scale = 2^127
    x_rms = torch.ones((m, k), dtype=torch.float32, device=dev)
    w_rms = torch.full((k,), 2.0**-126, dtype=torch.float32, device=dev)
    r1_out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(
        x_rms, w_rms, encode_scale=enc, eps=0.0, rht=False, stochastic_rounding=False, return_colwise=False, swizzle_scales=False
    )
    rd_out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(
        x_rms, w_rms, encode_scale=enc, eps=0.0, rht=False, stochastic_rounding=False, return_colwise=True, swizzle_scales=False
    )
    sr_out = cudnn.ops.nvfp4_training_quantize_forward(w, encode_scale=enc, rht=False, stochastic_rounding=False, return_colwise=True, swizzle_scales=False)
    assert torch.equal(r1_out["packed_tensor"].view(torch.uint8), sr_out["packed_tensor"].view(torch.uint8))
    assert torch.equal(r1_out["scale_tensor"].view(torch.uint8), sr_out["scale_tensor"].view(torch.uint8))
    assert torch.equal(rd_out["packed_tensor"].view(torch.uint8), sr_out["packed_tensor"].view(torch.uint8))
    assert torch.equal(rd_out["colwise_packed_tensor"].view(torch.uint8), sr_out["colwise_packed_tensor"].view(torch.uint8))

    # 3. SwiGLU forward and backward at tiny outputs (~2^-126) with encode_scale = 2^127
    # SwiGLU(g=1, u=2^-125) = silu(1) * 2^-125; compare fused SwiGLU fwd/bwd directly against standalone quantize of FP32 reference.
    gu = torch.empty((m, 2 * k), dtype=torch.float32, device=dev)
    gu[:, :k] = 1.0
    gu[:, k:] = 2.0**-125
    sf_out = cudnn.ops.swiglu_nvfp4_quantize_forward(gu, encode_scale=enc, rht=False, return_colwise=True, swizzle_scales=False)
    ref_act = F.silu(gu[:, :k]) * gu[:, k:]
    ref_sf = cudnn.ops.nvfp4_training_quantize_forward(
        ref_act, encode_scale=enc, rht=False, stochastic_rounding=False, return_colwise=True, swizzle_scales=False
    )
    assert torch.equal(sf_out["packed_tensor"].view(torch.uint8), ref_sf["packed_tensor"].view(torch.uint8))
    assert torch.equal(sf_out["colwise_packed_tensor"].view(torch.uint8), ref_sf["colwise_packed_tensor"].view(torch.uint8))

    da = torch.full((m, k), 2.0**-125, dtype=torch.float32, device=dev)
    gu_b = torch.ones((m, 2 * k), dtype=torch.float32, device=dev)
    sb_out = cudnn.ops.swiglu_nvfp4_quantize_backward(
        gu_b, da, encode_scale=enc, stochastic_rounding=False, rht=False, return_colwise=True, swizzle_scales=False
    )
    g_var = gu_b[:, :k].detach().requires_grad_(True)
    u_var = gu_b[:, k:].detach().requires_grad_(True)
    dg_ref, du_ref = torch.autograd.grad((F.silu(g_var) * u_var * da).sum(), (g_var, u_var))
    dgu_ref = torch.cat([dg_ref, du_ref], dim=-1).contiguous()
    ref_sb = cudnn.ops.nvfp4_training_quantize_forward(
        dgu_ref, encode_scale=enc, rht=False, stochastic_rounding=False, return_colwise=True, swizzle_scales=False
    )
    assert torch.equal(sb_out["packed_tensor"].view(torch.uint8), ref_sb["packed_tensor"].view(torch.uint8))
    assert torch.equal(sb_out["colwise_packed_tensor"].view(torch.uint8), ref_sb["colwise_packed_tensor"].view(torch.uint8))


def test_nvfp4_fused_ops_rng_offset_control():
    if _require_sm100() not in _SR_ARCHS:
        pytest.skip("NVFP4 stochastic rounding requires SM100, SM103 or SM107")
    dev = torch.device("cuda")
    torch.manual_seed(99)
    x_sr = torch.randn((128, 128), dtype=torch.bfloat16, device=dev) * 0.5
    w_sr = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    enc_sr = torch.tensor([10.0], dtype=torch.float32, device=dev)
    o0 = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(
        x_sr, w_sr, encode_scale=enc_sr, rht=False, stochastic_rounding=True, return_colwise=True, rng_seed=17, rng_offset=0
    )
    o4 = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(
        x_sr, w_sr, encode_scale=enc_sr, rht=False, stochastic_rounding=True, return_colwise=True, rng_seed=17, rng_offset=4
    )
    assert not torch.equal(o0["packed_tensor"].view(torch.uint8), o4["packed_tensor"].view(torch.uint8))
    assert not torch.equal(o0["colwise_packed_tensor"].view(torch.uint8), o4["colwise_packed_tensor"].view(torch.uint8))
    # Graph replay reproduces captured rng_offset=0 identically even after poisoning outputs
    g_sr = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_sr):
            g_out = cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(
                x_sr,
                w_sr,
                encode_scale=enc_sr,
                rht=False,
                stochastic_rounding=True,
                return_colwise=True,
                rng_seed=17,
                rng_offset=0,
            )
        g_out["packed_tensor"].view(torch.uint8).fill_(0)
        g_out["colwise_packed_tensor"].view(torch.uint8).fill_(0)
        g_sr.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_out["packed_tensor"].view(torch.uint8), o0["packed_tensor"].view(torch.uint8))
        assert torch.equal(g_out["colwise_packed_tensor"].view(torch.uint8), o0["colwise_packed_tensor"].view(torch.uint8))
    finally:
        g_sr.reset()
