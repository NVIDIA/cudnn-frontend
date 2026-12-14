# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for fused SM100+ NVFP4 training ops (RMSNorm, SwiGLU fwd/bwd, AdamW + 2D weight quant)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import cudnn
from cudnn.quantize.nvfp4_training import fused_kernels

pytestmark = pytest.mark.L0

_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100+ required; found SM{major}")


def _unswizzle_f8_128x4(scale_swz: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    raw = scale_swz.view(torch.float8_e4m3fn).reshape(-1).float()
    g_pad = ((groups + 3) // 4) * 4
    r = torch.arange(rows, device=scale_swz.device, dtype=torch.int64)[:, None]
    g = torch.arange(groups, device=scale_swz.device, dtype=torch.int64)[None, :]
    idx = ((r >> 7) * (g_pad >> 2) + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
    return raw[idx]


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
        dg = torch.where(g_raw >= clamp_limit, torch.zeros_like(dg), dg)
        du = torch.where(u_raw.abs() >= clamp_limit, torch.zeros_like(du), du)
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
        dq_w = _dequant_nvfp4(out["packed_tensor"][ei], out["scale_tensor"][ei], out["decode_scale"], n, k, swizzled=True)
        dq_wt = _dequant_nvfp4(out["transposed_packed_tensor"][ei], out["transposed_scale_tensor"][ei], out["decode_scale"], k, n, swizzled=True)
        if gate_up_interleave:
            half = n // 2
            dq_w_un = torch.cat([dq_w.view(half // 16, 2, 16, k)[:, 0].reshape(half, k), dq_w.view(half // 16, 2, 16, k)[:, 1].reshape(half, k)], dim=0)
            torch.testing.assert_close(dq_w_un.T, dq_wt, atol=0, rtol=0)
            assert F.cosine_similarity(dq_w_un.reshape(-1), w_ref[ei].reshape(-1), dim=0).item() > 0.99
        else:
            torch.testing.assert_close(dq_w.T, dq_wt, atol=0, rtol=0)
            assert F.cosine_similarity(dq_w.reshape(-1), w_ref[ei].reshape(-1), dim=0).item() > 0.99


def test_nvfp4_fused_ops_explicit_stream_cuda_graph_and_zero_sync():
    _require_sm100()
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
    cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w_rms, return_colwise=True, stream=s)
    cudnn.ops.swiglu_nvfp4_quantize_forward(gu, return_colwise=True, stream=s)
    cudnn.ops.swiglu_nvfp4_quantize_backward(gu, da, stochastic_rounding=True, stream=s)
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

    # Zero D2H sync + plan-time-only compile cache reuse
    cache_before = len(fused_kernels._FUSED_COMPILE_CACHE)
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
    assert len(fused_kernels._FUSED_COMPILE_CACHE) == cache_before

    # CUDA Graph capture & replay with pre-allocated AdamW output buffers
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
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
    graph.replay()
    torch.cuda.synchronize()
    assert math.isfinite(out_amax.item()) and out_amax.item() > 0.0


def test_nvfp4_fused_ops_input_validation():
    _require_sm100()
    x = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(32, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="eps"):
        cudnn.ops.rmsnorm_rht_nvfp4_quantize_forward(x, w, eps=-1.0)
    with pytest.raises(ValueError, match="clamp_limit"):
        cudnn.ops.swiglu_nvfp4_quantize_forward(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16), clamp_limit=0.0)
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
    enc = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="beta1"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, beta1=1.0)
    with pytest.raises(ValueError, match="step"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, step=0)
    with pytest.raises(ValueError, match="out_w_packed"):
        cudnn.ops.nvfp4_adamw_step_forward(wf, gf, mf, vf, enc, out_w_packed=torch.empty((16, 16), device="cuda", dtype=torch.uint8))
