# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM100+ NVFP4 MegaMoE backward, deferred/scheduled/accumulated WGrad, SR, RHT, recompute_fc1, and autograd."""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch
import torch.nn.functional as F

from cudnn.moe_ep import (
    MoeEp,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpModelConfig,
    MoeEpNvfp4ForwardWeights,
    MoeEpParallelConfig,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOutputs,
    MoeFormat,
    nvfp4_moe_ep_apply,
)

pytestmark = pytest.mark.L0


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100+ required; found SM{major}")


def _alloc_bundle(reqs, cls, device):
    return cls(**{f.name: torch.empty(reqs[f.name][0], dtype=reqs[f.name][2], device=device) for f in fields(cls) if f.name in reqs})


def _ref_moe_swiglu_autograd(x, w1, w2, topk_idx, topk_weights, dy, clamp_limit=None):
    xf = x.detach().float().requires_grad_(True)
    w1f = w1.detach().float().requires_grad_(True)
    w2f = w2.detach().float().requires_grad_(True)
    pf = topk_weights.detach().float().requires_grad_(True)
    t, h = xf.shape
    out = torch.zeros((t, h), dtype=torch.float32, device=x.device)
    for ti in range(t):
        for slot in range(topk_idx.shape[1]):
            e = int(topk_idx[ti, slot].item())
            gu = xf[ti] @ w1f[e].T
            g, u = gu.chunk(2, dim=-1)
            if clamp_limit is not None:
                g = g.clamp(max=clamp_limit)
                u = u.clamp(min=-clamp_limit, max=clamp_limit)
            a = F.silu(g) * u
            out[ti] = out[ti] + (a @ w2f[e].T) * pf[ti, slot]
    loss = (out * dy.float()).sum()
    dx, dw1, dw2, dp = torch.autograd.grad(loss, (xf, w1f, w2f, pf))
    return out.detach(), dx, dw1, dw2, dp


def _make_cfg(*, t=64, e=4, h=256, i=256, k=2, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=False, clamp=None):
    p_rows = ((t * k + e * 256 + 255) // 256) * 256
    return MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t, physical_recv_pool_rows=p_rows),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            nvfp4_fused_forward=fused_fwd,
            stochastic_rounding=sr,
            rht_wgrad=rht_wgrad,
            recompute_fc1=recompute_fc1,
            gate_up_clamp=clamp,
        ),
    )


@pytest.mark.parametrize(
    "fused_fwd,sr,rht_wgrad,recompute_fc1",
    [
        (True, False, False, False),
        (True, True, True, False),
        (True, False, True, True),
        (False, False, False, False),
    ],
)
def test_nvfp4_megamoe_backward_and_wgrad_accuracy(fused_fwd, sr, rht_wgrad, recompute_fc1):
    _require_sm100()
    torch.manual_seed(17)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()

    input_norm = torch.tensor([2688.0 / max(x.abs().max().item(), 1e-6)], device="cuda", dtype=torch.float32)
    fc1_norm_const = torch.full((e,), 2688.0 / 2.0, device="cuda", dtype=torch.float32)
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, input_norm=input_norm, fc1_norm_const=fc1_norm_const, fused_forward=fused_fwd)

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=fused_fwd, sr=sr, rht_wgrad=rht_wgrad, recompute_fc1=recompute_fc1)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)

        y = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        dx, dp, _ = op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=bout,
            dw1=dw1,
            dw2=dw2,
            rng_seed=123,
            rng_offset=7,
            forward_weights=fw if recompute_fc1 else None,
        )
        torch.cuda.synchronize()

    ref_y, ref_dx, ref_dw1, ref_dw2, ref_dp = _ref_moe_swiglu_autograd(x, w1, w2, topk_idx, topk_weights, dy)
    cos_y = F.cosine_similarity(y.float().reshape(-1), ref_y.reshape(-1), dim=0).item()
    cos_dx = F.cosine_similarity(dx.float().reshape(-1), ref_dx.reshape(-1), dim=0).item()
    cos_dp = F.cosine_similarity(dp.float().reshape(-1), ref_dp.reshape(-1), dim=0).item()
    cos_dw1 = F.cosine_similarity(dw1.reshape(-1), ref_dw1.reshape(-1), dim=0).item()
    cos_dw2 = F.cosine_similarity(dw2.reshape(-1), ref_dw2.reshape(-1), dim=0).item()

    # SR adds intentional unbiased variance on small synthetic tiles; deterministic modes are tighter.
    min_cos = 0.88 if sr else 0.94
    assert cos_y > 0.96, f"y cos={cos_y:.4f}"
    assert cos_dx > min_cos, f"dx cos={cos_dx:.4f}"
    assert cos_dp > min_cos, f"dp cos={cos_dp:.4f}"
    assert cos_dw1 > min_cos, f"dw1 cos={cos_dw1:.4f}"
    assert cos_dw2 > min_cos, f"dw2 cos={cos_dw2:.4f}"


def test_nvfp4_megamoe_tma_wgrad_accumulate_and_deferred_wgrad():
    _require_sm100()
    torch.manual_seed(29)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()

    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)

        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        # Deferred wgrad via MoeEpTrainingWgradOutputs
        _, _, operands = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout)
        dw1_once = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2_once = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(fc1=dw1_once, fc2=dw2_once), accumulate=False)

        # In-place TMA accumulation across 2 identical steps must equal 2x single step
        dw1_acc = torch.zeros_like(dw1_once)
        dw2_acc = torch.zeros_like(dw2_once)
        op.training_wgrad(operands, dw1=dw1_acc, dw2=dw2_acc, accumulate_wgrad=True)
        op.training_wgrad(operands, dw1=dw1_acc, dw2=dw2_acc, accumulate_wgrad=True)
        torch.cuda.synchronize()

    torch.testing.assert_close(dw1_acc, dw1_once * 2.0, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(dw2_acc, dw2_once * 2.0, atol=1e-3, rtol=1e-3)


def test_nvfp4_moe_ep_apply_autograd_and_main_grad():
    _require_sm100()
    torch.manual_seed(41)
    t, e, h, i, k = 48, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, rht_wgrad=True)
    with MoeEp(cfg) as op:
        op.prepare_training(device="cuda")
        # 1. Standard autograd path
        y = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op)
        (y * dy).sum().backward()
        assert x.grad is not None and x.grad.dtype == x.dtype
        assert topk_weights.grad is not None and topk_weights.grad.dtype == topk_weights.dtype
        assert w1.grad is not None and w1.grad.dtype == w1.dtype
        assert w2.grad is not None and w2.grad.dtype == w2.dtype
        dw1_auto = w1.grad.float().clone()
        dw2_auto = w2.grad.float().clone()

        # 2. main_grad in-place FP32 accumulation path
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        w1_mg = torch.zeros((e, 2 * i, h), dtype=torch.float32, device=x.device)
        w2_mg = torch.zeros((e, h, i), dtype=torch.float32, device=x.device)
        y2 = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, accumulate_wgrad=True, w1_main_grad=w1_mg, w2_main_grad=w2_mg)
        (y2 * dy).sum().backward()
        assert w1.grad is None and w2.grad is None
        torch.testing.assert_close(w1_mg, dw1_auto, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(w2_mg, dw2_auto, atol=5e-2, rtol=5e-2)
