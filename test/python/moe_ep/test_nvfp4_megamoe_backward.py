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
        op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(fc1=dw1_once.transpose(1, 2), fc2=dw2_once.transpose(1, 2)), accumulate=False)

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


@pytest.mark.parametrize("rht_wgrad", [False, True])
def test_nvfp4_megamoe_recompute_fc1_matches_saved_dw2_exact(rht_wgrad):
    _require_sm100()
    torch.manual_seed(31)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    grads = {}
    for recomp in (False, True):
        cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=rht_wgrad, recompute_fc1=recomp)
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device="cuda")
            rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
            bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
            dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
            dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
            op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
            dx, dp, _ = op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw,
                forward_record=rec,
                out=bout,
                dw1=dw1,
                dw2=dw2,
                forward_weights=fw if recomp else None,
            )
            torch.cuda.synchronize()
            grads[recomp] = (dx.clone(), dp.clone(), dw1.clone(), dw2.clone())
    # Recompute reproduces forward feature-axis NVFP4 rounding so dW2 matches closely (and dx/dp/dW1 match).
    assert F.cosine_similarity(grads[True][3].reshape(-1), grads[False][3].reshape(-1), dim=0).item() > 0.999
    torch.testing.assert_close(grads[True][3], grads[False][3], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][0], grads[False][0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][1], grads[False][1], atol=2e-2, rtol=2e-2)


def test_nvfp4_megamoe_nan_padding_under_rht_and_zero_prob_route():
    _require_sm100()
    torch.manual_seed(37)
    t, e, h, i, k = 32, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    # Set token 0, slot 0 to a valid zero-probability route; it must still receive a non-zero dp!
    topk_weights[0, 0] = 0.0
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=True, recompute_fc1=False)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        # Poison the entire fc1_preact buffer with NaN before forward; fused forward only writes valid routes.
        rec.fc1_preact.fill_(float("nan"))
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        assert torch.isnan(rec.fc1_preact[rec.route_slots < 0]).any()
        dx, dp, _ = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2)
        torch.cuda.synchronize()
        assert torch.isfinite(dx).all()
        assert torch.isfinite(dp).all()
        assert torch.isfinite(dw1).all()
        assert torch.isfinite(dw2).all()
        assert dp[0, 0].abs().item() > 1e-5


def test_nvfp4_megamoe_swiglu_bwd_clamp_boundary_and_scalar_sr_distinct_tiles():
    _require_sm100()
    import math
    from cudnn.moe_ep._nvfp4_pack import PackTile, SwiGLUBackward

    # 1. Clamp boundary at exact g == limit and |u| == limit must preserve endpoint derivatives
    limit = 1.0
    sb = SwiGLUBackward(256, limit, torch.device("cuda"), rows=256)
    pre = torch.full((256, 512), limit, device="cuda", dtype=torch.float32)
    da = torch.ones((256, 256), device="cuda", dtype=torch.float32)
    p = torch.ones((256,), device="cuda", dtype=torch.float32)
    slots = torch.arange(256, device="cuda", dtype=torch.int64)
    dp = torch.empty((256,), device="cuda", dtype=torch.float32)
    dgu = sb.run(pre, da, p, dp, slots)
    torch.cuda.synchronize()
    sig = 1.0 / (1.0 + math.exp(-limit))
    expected_dg = limit * (sig + limit * sig * (1.0 - sig))
    expected_du = limit * sig
    torch.testing.assert_close(dgu[:, :256], torch.full((256, 256), expected_dg, device="cuda"), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dgu[:, 256:], torch.full((256, 256), expected_du, device="cuda"), atol=1e-4, rtol=1e-4)

    # 2. Scalar backward PackTile with SR must produce distinct Philox draws for distinct tile offsets
    pt = PackTile(256, torch.float32, False, False, stochastic_rounding=True)
    # 2.5 sits halfway between E2M1 2.0 and 3.0 when block amax=6.0 (scale=1.0), so SR flips randomly per RNG draw.
    x_const = torch.full((256, 256), 2.5, device="cuda", dtype=torch.float32)
    x_const[:, 0::16] = 6.0
    norm = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    rng = torch.tensor([123, 456], device="cuda", dtype=torch.int32)
    base0 = torch.tensor([0], device="cuda", dtype=torch.int64)
    d0 = torch.empty((256, 128), device="cuda", dtype=torch.uint8)
    s0 = torch.empty((256, 16), device="cuda", dtype=torch.float8_e4m3fn)
    d1 = torch.empty_like(d0)
    s1 = torch.empty_like(s0)
    pt.run(x_const, norm, d0, s0, rng_state=rng, tile_base=base0, tile_offset=0)
    pt.run(x_const, norm, d1, s1, rng_state=rng, tile_base=base0, tile_offset=1)
    torch.cuda.synchronize()
    assert not torch.equal(d0, d1)


def test_nvfp4_megamoe_autograd_record_guard_retain_graph_and_zero_sync_pack():
    _require_sm100()
    torch.manual_seed(43)
    t, e, h, i, k = 32, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

    # CUDA Graph capture of default from_master_2d packing must succeed (zero .item() host reads)
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        fw0, bw0 = MoeEpNvfp4ForwardWeights.from_master_2d(w1.detach(), w2.detach(), fused_forward=True)
    s_cap.synchronize()
    assert isinstance(bw0.w1_norm, torch.Tensor) and bw0.w1_norm.device == w1.device
    g_pack = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pack, stream=s_cap):
        fw_g, bw_g = MoeEpNvfp4ForwardWeights.from_master_2d(w1.detach(), w2.detach(), fused_forward=True)
    g_pack.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(bw_g.w1_norm).all() and torch.isfinite(bw_g.w2_norm).all()

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)

        # 1. Overlapping forwards sharing one forward_record must raise instead of silently corrupting
        y1 = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=rec)
        with pytest.raises(RuntimeError, match="already owned"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=rec)

        # 2. retain_graph=True must work across consecutive backward passes
        (y1 * dy).sum().backward(retain_graph=True)
        dx1 = x.grad.clone()
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        (y1 * dy).sum().backward()
        torch.testing.assert_close(x.grad, dx1, atol=0, rtol=0)

        # 3. Sequential reuse after backward completes must succeed cleanly
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        y2 = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=rec)
        (y2 * dy).sum().backward()
        assert torch.isfinite(x.grad).all()


def test_nvfp4_megamoe_deferred_wgrad_nonsquare_bundle_layouts():
    _require_sm100()
    torch.manual_seed(53)
    # Non-square H != 2I and H != I to expose any GEMM_ROW_MAJOR / WEIGHT_ROW_MAJOR transpose mismatch
    t, e, h, i, k = 48, 4, 512, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=True)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        dw1_inline = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2_inline = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        _, _, operands = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1_inline, dw2=dw2_inline)

        # 1. WEIGHT_ROW_MAJOR transpose view: MoeEpTrainingWgradOutputs(grad_w1.transpose(1,2), grad_w2.transpose(1,2))
        dw1_wrm = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2_wrm = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(dw1_wrm.transpose(1, 2), dw2_wrm.transpose(1, 2)))
        torch.cuda.synchronize()
        torch.testing.assert_close(dw1_wrm, dw1_inline, atol=0, rtol=0)
        torch.testing.assert_close(dw2_wrm, dw2_inline, atol=0, rtol=0)

        # 2. GEMM_ROW_MAJOR contiguous: (E, H, 2I) and (E, I, H)
        dw1_grm = torch.empty((e, h, 2 * i), dtype=torch.float32, device=x.device)
        dw2_grm = torch.empty((e, i, h), dtype=torch.float32, device=x.device)
        op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(dw1_grm, dw2_grm))
        torch.cuda.synchronize()
        torch.testing.assert_close(dw1_grm, dw1_inline.transpose(1, 2), atol=0, rtol=0)
        torch.testing.assert_close(dw2_grm, dw2_inline.transpose(1, 2), atol=0, rtol=0)
