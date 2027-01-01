# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM100+ NVFP4 MegaMoE backward, deferred/scheduled/accumulated WGrad, SR, RHT, recompute_fc1, and autograd."""

from __future__ import annotations

from dataclasses import fields, replace
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn.functional as F

from cudnn.moe_ep import (
    MoeEp,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpModelConfig,
    MoeEpNvfp4BackwardWeights,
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
    try:
        from cudnn.moe_ep._nvfp4_compat import require_nvfp4_cutedsl

        require_nvfp4_cutedsl("NVFP4 MegaMoE backward tests", torch.device("cuda"))
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(str(exc))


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


def _make_cfg(*, t=64, e=4, h=256, i=256, k=2, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=False, clamp=None, validation_mode="strict"):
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
        validation_mode=validation_mode,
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

        # 3. main_grad aliasing FP32 master weights (detached alias or aligned partial slice) must be rejected before forward
        w1_fp32 = w1.detach().float().requires_grad_(True)
        w2_fp32 = w2.detach().float().requires_grad_(True)
        with pytest.raises(ValueError, match="must not alias"):
            nvfp4_moe_ep_apply(x, topk_weights, w1_fp32, w2_fp32, topk_idx, op, w1_main_grad=w1_fp32.detach(), w2_main_grad=w2_mg)
        slab = torch.zeros((e + 1, 2 * i, h), dtype=torch.float32, device=x.device)
        w1_part = slab[:e].requires_grad_(True)
        w1_mg_part = slab[1 : e + 1]
        assert w1_mg_part.data_ptr() % 16 == 0
        with pytest.raises(ValueError, match="must not alias"):
            nvfp4_moe_ep_apply(x, topk_weights, w1_part, w2_fp32, topk_idx, op, w1_main_grad=w1_mg_part, w2_main_grad=w2_mg)

        # 3b. Caller forward_record or backward_out overlapping BF16 master weights must also be rejected before forward
        reqs = op._training_requirements
        rec_alias = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout_alias = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        w1_snapshot = w1.detach().clone()
        rec_w1_alias = replace(rec_alias, output=w1.detach()[0, :t, :])
        with pytest.raises(ValueError, match="must not alias"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_record=rec_w1_alias)
        bout_w1_alias = replace(bout_alias, grad_activation=w1.detach()[0, :t, :])
        with pytest.raises(ValueError, match="must not alias"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, backward_out=bout_w1_alias)
        torch.testing.assert_close(w1.detach(), w1_snapshot, atol=0, rtol=0)

        # 4. Upstream gradient aliasing forward output (e.g. y.backward(y.detach())) must match cloned gradient
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        y_det = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op)
        y_det.backward(y_det.detach())
        grads_det = (x.grad.clone(), topk_weights.grad.clone(), w1.grad.clone(), w2.grad.clone())

        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        y_cln = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op)
        y_cln.backward(y_cln.detach().clone())
        grads_cln = (x.grad.clone(), topk_weights.grad.clone(), w1.grad.clone(), w2.grad.clone())
        for g_det, g_cln in zip(grads_det, grads_cln):
            torch.testing.assert_close(g_det, g_cln, atol=0, rtol=0)

        # 5. dy aliasing a writable backward output buffer must still be rejected
        reqs = op._training_requirements
        fw_only, bw_only = MoeEpNvfp4ForwardWeights.from_master_2d(w1.detach(), w2.detach(), fused_forward=True)
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        op.training_forward(x.detach(), topk_idx, topk_weights.detach(), weights=fw_only, out=rec)
        with pytest.raises(ValueError, match="must not alias"):
            op.training_backward(bout.grad_activation[:t], topk_idx, topk_weights.detach(), weights=bw_only, forward_record=rec, out=bout)


@pytest.mark.parametrize("rht_wgrad", [False, True])
@pytest.mark.parametrize("norm_val", [1.0, 35.0])
def test_nvfp4_megamoe_recompute_fc1_matches_saved_dw2_exact(rht_wgrad, norm_val):
    _require_sm100()
    torch.manual_seed(31)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    fc1_norm_arg = None if norm_val == 1.0 else torch.full((e,), norm_val, dtype=torch.float32, device=x.device)
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fc1_norm_const=fc1_norm_arg, fused_forward=True)

    grads = {}
    for recomp in (False, True):
        base_cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=rht_wgrad, recompute_fc1=recomp)
        cfg = replace(base_cfg, data_path=replace(base_cfg.data_path, a_wgrad_norm=norm_val))
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device="cuda")
            rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
            bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
            bout.fc2_a.zero_()
            bout.fc2_sfa.zero_()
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
    # Recompute packs recomputed FP32 gated activations directly (single quantization, no NVFP4 round-trip),
    # so dX/dP/dW1 match closely and dW2 matches or improves on saved double-quantized dW2 against FP32 ref.
    _, _, _, ref_dw2, _ = _ref_moe_swiglu_autograd(x, w1, w2, topk_idx, topk_weights, dy)
    cos_saved = F.cosine_similarity(grads[False][3].reshape(-1), ref_dw2.reshape(-1), dim=0).item()
    cos_recomp = F.cosine_similarity(grads[True][3].reshape(-1), ref_dw2.reshape(-1), dim=0).item()
    assert cos_recomp > 0.96 and cos_recomp >= cos_saved - 1e-3, f"recompute dw2 cos={cos_recomp:.4f} vs saved={cos_saved:.4f}"
    assert F.cosine_similarity(grads[True][3].reshape(-1), grads[False][3].reshape(-1), dim=0).item() > 0.985
    torch.testing.assert_close(grads[True][0], grads[False][0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][1], grads[False][1], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][2], grads[False][2], atol=2e-2, rtol=2e-2)


def test_nvfp4_recompute_dequant_order_matches_saved_midpoint():
    """Both batched recompute helpers (_roundtrip_nvfp4_16 and _roundtrip_nvfp4_4lane) must use (v * sf) / norm."""
    _require_sm100()
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor
    from cudnn._cutlass_compat import SmemAllocator
    from cudnn.moe_ep._nvfp4_pack import _dequant_e2m1_lut_fill, _encode_block, _roundtrip_nvfp4_16, _roundtrip_nvfp4_4lane

    @cute.kernel
    def probe_kernel(inp, out_deq16, out_deq4, out_pk16, out_pk4, out_sf16, out_sf4):
        tid = cute.arch.thread_idx()[0]
        fc1_enc = cutlass.Float32(35.0)
        smem = SmemAllocator()
        one = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        one_and_half = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        _dequant_e2m1_lut_fill(one, one_and_half, fc1_enc, tid)
        cute.arch.sync_threads()
        # Path 1: 16-element helper per row (lanes 0..15 each own one 16-element row)
        if tid < 16:
            row = cute.make_rmem_tensor((16,), cutlass.Float32)
            for j in cutlass.range_constexpr(16):
                row[j] = inp[tid * 16 + j]
            _roundtrip_nvfp4_16(row, fc1_enc)
            out_deq16[tid] = row[0]
        # Path 2: 4-lane helper (lanes 0..3 hold row 0, lanes 4..7 hold row 1; 4 elements/lane)
        r = tid // 4
        lane4 = tid % 4
        av = cute.make_rmem_tensor((4,), cutlass.Float32)
        if r < 16:
            for j in cutlass.range_constexpr(4):
                av[j] = inp[r * 16 + lane4 * 4 + j]
        else:
            for j in cutlass.range_constexpr(4):
                av[j] = cutlass.Float32(0.0)
        _roundtrip_nvfp4_4lane(av, fc1_enc, use_lut=cutlass.Boolean(True), lut_one=one, lut_1p5=one_and_half)
        if r < 16 and lane4 == 0:
            out_deq4[r] = av[0]
        cute.arch.sync_threads()
        if tid == 0:
            col16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            col4 = cute.make_rmem_tensor((16,), cutlass.Float32)
            for j in cutlass.range_constexpr(16):
                col16[j] = out_deq16[j]
                col4[j] = out_deq4[j]
            pk16, sf16 = _encode_block(col16, fc1_enc, rht=False)
            pk4, sf4 = _encode_block(col4, fc1_enc, rht=False)
            out_pk16[0] = pk16
            out_pk4[0] = pk4
            out_sf16[0] = sf16.bitcast(cutlass.Uint8)
            out_sf4[0] = sf4.bitcast(cutlass.Uint8)

    @cute.jit
    def launch(inp, out_deq16, out_deq4, out_pk16, out_pk4, out_sf16, out_sf4):
        probe_kernel(inp, out_deq16, out_deq4, out_pk16, out_pk4, out_sf16, out_sf4).launch(grid=(1, 1, 1), block=(128, 1, 1))

    fn = cute.compile(
        launch,
        make_fake_compact_tensor(cutlass.Float32, (256,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (16,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (16,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Int64, (1,), stride_order=(0,), assumed_align=8),
        make_fake_compact_tensor(cutlass.Int64, (1,), stride_order=(0,), assumed_align=8),
        make_fake_compact_tensor(cutlass.Uint8, (1,), stride_order=(0,), assumed_align=1),
        make_fake_compact_tensor(cutlass.Uint8, (1,), stride_order=(0,), assumed_align=1),
        options="--enable-tvm-ffi",
    )

    # Exact midpoint counterexample: fc1_norm_const = a_wgrad_norm = 35.0
    # Row 0: amax = 6 * 10 / 35 -> sf = 10, col 0 = 1.5 * 10 / 35 -> FP4 value 1.5
    # Row 1: amax = 6 * 9 / 35  -> sf = 9,  col 0 = 2.0 * 9 / 35  -> FP4 value 2.0
    # Under (v * sf) / 35, token-axis scale is 3 and row 0 rounds nearest-even from 5.0 -> 4 (nibble 0x6), not 6 (0x7).
    inp = torch.zeros((16, 16), dtype=torch.float32, device="cuda")
    inp[0, 0] = 15.0 / 35.0
    inp[0, 1] = 60.0 / 35.0
    inp[1, 0] = 18.0 / 35.0
    inp[1, 1] = 54.0 / 35.0
    out_deq16 = torch.empty((16,), dtype=torch.float32, device="cuda")
    out_deq4 = torch.empty((16,), dtype=torch.float32, device="cuda")
    out_pk16 = torch.empty((1,), dtype=torch.int64, device="cuda")
    out_pk4 = torch.empty((1,), dtype=torch.int64, device="cuda")
    out_sf16 = torch.empty((1,), dtype=torch.uint8, device="cuda")
    out_sf4 = torch.empty((1,), dtype=torch.uint8, device="cuda")
    fn(inp.view(-1), out_deq16, out_deq4, out_pk16, out_pk4, out_sf16, out_sf4)
    torch.cuda.synchronize()

    # Exact saved-path expectation: FP4 nibble 0 = 4.0 (code 6), nibble 1 = 6.0 (code 7), token scale = 3.0
    assert (int(out_pk16.item()) & 0xF) == 6, f"expected nibble 6 (4.0), got {int(out_pk16.item()) & 0xF}"
    assert (int(out_pk4.item()) & 0xF) == 6, f"expected nibble 6 (4.0), got {int(out_pk4.item()) & 0xF}"
    assert out_pk16.item() == out_pk4.item()
    assert out_sf16.item() == out_sf4.item()
    assert out_sf16.view(torch.float8_e4m3fn).float().item() == 3.0
    torch.testing.assert_close(out_deq16, out_deq4, atol=0, rtol=0)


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
    try:
        with torch.cuda.graph(g_pack, stream=s_cap):
            fw_g, bw_g = MoeEpNvfp4ForwardWeights.from_master_2d(w1.detach(), w2.detach(), fused_forward=True)
        g_pack.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(bw_g.w1_norm).all() and torch.isfinite(bw_g.w2_norm).all()
    finally:
        g_pack.reset()

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)

        # Forward must not clobber a packed tensor needed later by backward.
        alias = bw0.w1_transpose.data.flatten()[: rec.fc1_a.numel()].view_as(rec.fc1_a)
        with pytest.raises(ValueError, match=r"must not alias forward_record\.fc1_a"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=replace(rec, fc1_a=alias))

        # 1. Overlapping forwards sharing one forward_record (directly OR via shallow copy) must raise,
        # and rejecting a retry on record A must NOT drop a second live record B from tracking.
        rec_b = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        y1 = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=rec)
        y_b = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=rec_b)
        with pytest.raises(RuntimeError, match="already owned"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=rec)
        with pytest.raises(RuntimeError, match="already owned"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=replace(rec))
        # B must STILL be protected after A's rejected retries
        with pytest.raises(RuntimeError, match="already owned"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=replace(rec_b))
        (y_b * dy).sum().backward()
        assert torch.isfinite(x.grad).all()
        x.grad = topk_weights.grad = w1.grad = w2.grad = None

        # Single supplied weight pack must be rejected rather than silently discarded
        with pytest.raises(ValueError, match="both forward_weights and backward_weights"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0)
        with pytest.raises(ValueError, match="both forward_weights and backward_weights"):
            nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, backward_weights=bw0)

        # 2. retain_graph=True must work across consecutive backward passes
        (y1 * dy).sum().backward(retain_graph=True)
        dx1 = x.grad.clone()
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        (y1 * dy).sum().backward(retain_graph=True)
        torch.testing.assert_close(x.grad, dx1, atol=0, rtol=0)

        # 3. Overwriting storage via shallow copy after retain_graph=True must invalidate stale replay of y1
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        y2 = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0, forward_record=replace(rec))
        with pytest.raises(RuntimeError, match="overwritten"):
            (y1 * dy).sum().backward()
        (y2 * dy).sum().backward()
        assert torch.isfinite(x.grad).all()

        # 4. Ordinary backward (retain_graph=False) must release internally allocated forward tape even while y is alive
        x.grad = topk_weights.grad = w1.grad = w2.grad = None
        captured_preact_ref = []
        orig_fwd = op.training_forward

        def _spy_fwd(*args, **kwargs):
            out_rec = kwargs["out"]
            captured_preact_ref.append(weakref.ref(out_rec.fc1_preact))
            return orig_fwd(*args, **kwargs)

        op.training_forward = _spy_fwd
        try:
            y_auto = nvfp4_moe_ep_apply(x, topk_weights, w1, w2, topk_idx, op, forward_weights=fw0, backward_weights=bw0)
        finally:
            op.training_forward = orig_fwd
        assert len(captured_preact_ref) == 1 and captured_preact_ref[0]() is not None
        (y_auto * dy).sum().backward()
        gc.collect()
        assert y_auto is not None and captured_preact_ref[0]() is None


def test_nvfp4_megamoe_deferred_wgrad_nonsquare_bundle_layouts():
    _require_sm100()
    torch.manual_seed(53)
    # Non-square H != 2I and H != I so both dW1 (2I x H = 512 x 768) and dW2 (H x I = 768 x 256) are non-square
    t, e, h, i, k = 48, 4, 768, 256, 2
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

        # 3. Overlapping GEMM_ROW_MAJOR destinations must be rejected before staging temporary outputs
        backing = torch.empty((e, h, 2 * i), dtype=torch.float32, device=x.device)
        ov_fc1 = backing
        ov_fc2 = backing.view(-1)[: e * i * h].view(e, i, h)
        with pytest.raises(ValueError, match="must not alias"):
            op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(ov_fc1, ov_fc2))

        # 4. Conflicting destination forms (out= together with dw1/dw2) must raise
        with pytest.raises(ValueError, match="not both"):
            op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(dw1_grm, dw2_grm), dw1=dw1_wrm, dw2=dw2_wrm)
        with pytest.raises(ValueError, match="both dw1 and dw2"):
            op.training_wgrad(operands, dw1=dw1_wrm)

        # 5. Tensor w1_norm aliasing a writable backward output must be rejected
        alias_norm = bout.fc1_wgrad_a.view(torch.float32).flatten()[:1].fill_(1.0)
        bw_alias = replace(bw, w1_norm=alias_norm)
        with pytest.raises(ValueError, match="must not alias"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw_alias, forward_record=rec, out=bout, dw1=dw1_inline, dw2=dw2_inline)


def test_nvfp4_scalar_window_copies_only_completed_projection():
    """The FC2 pass must leave FC1 untouched until dGU has been scaled."""
    _require_sm100()
    from cudnn.moe_ep._nvfp4_schedule import WindowBindings

    names = ("fc1_b", "fc1_sfb", "fc2_b", "fc2_sfb", "fc2_a", "fc2_sfa")
    local = {name: torch.full((1, 16), i + 1, device="cuda", dtype=torch.uint8) for i, name in enumerate(names)}
    out = {name: torch.zeros_like(value) for name, value in local.items()}
    window = WindowBindings(local, 1, torch.device("cuda"), write=True)
    window.bind(MoeEpTrainingBackwardOutputs(**out))
    base = torch.zeros(1, device="cuda", dtype=torch.int64)
    window.copy(base, 1, first_field=2)
    for name in names[:2]:
        assert not out[name].count_nonzero()
    for name in names[2:]:
        assert torch.equal(out[name], local[name])
        local[name].zero_()
    window.copy(base, 1, fields=2)
    for i, name in enumerate(names):
        assert (out[name] == i + 1).all()


def test_nvfp4_megamoe_scalar_sr_distinct_operands_rng_bounds_and_recompute_extra_buffers():
    """Verify scalar SR uses distinct Philox keys across dY vs dGU, rejects out-of-range RNG args, and rejects extra recompute buffers."""
    _require_sm100()
    from cudnn.moe_ep._nvfp4_pack import PackTile

    # 1. Distinct Philox keys for dY vs dGU on identical inputs
    x_mid = torch.full((256, 256), 2.5, device="cuda", dtype=torch.float32)
    x_mid[:, 0::16] = 6.0
    x_mid[0::16, :] = 6.0
    norm = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    rng = torch.tensor([123, 456], device="cuda", dtype=torch.int32)
    base0 = torch.tensor([0], device="cuda", dtype=torch.int64)
    p_dy = PackTile(256, torch.float32, False, False, stochastic_rounding=True, philox_key=0x27182818)
    p_dgu = PackTile(256, torch.float32, False, False, stochastic_rounding=True, philox_key=0x13579BDF)
    d_a, s_a = torch.empty((256, 128), device="cuda", dtype=torch.uint8), torch.empty((256, 16), device="cuda", dtype=torch.float8_e4m3fn)
    d_b, s_b = torch.empty_like(d_a), torch.empty_like(s_a)
    p_dy.run(x_mid, norm, d_a, s_a, rng_state=rng, tile_base=base0, tile_offset=0)
    p_dgu.run(x_mid, norm, d_b, s_b, rng_state=rng, tile_base=base0, tile_offset=0)
    torch.cuda.synchronize()
    assert not torch.equal(d_a, d_b)

    # 1b. Batched DualPack generic kernel must also produce distinct SR draws for dY (fc2_b) vs dGU (fc1_b)
    # on BOTH feature and token axes at equal width (256), while staying repeatable for the same seed.
    from cudnn.moe_ep._nvfp4_pack import DualPack
    from cudnn.moe_ep._nvfp4_schedule import WindowBindings

    dev = torch.device("cuda")
    w_out = {
        "fc1_b": torch.empty((1, 256, 128), dtype=torch.uint8, device=dev),
        "fc1_sfb": torch.empty((1, 256, 16), dtype=torch.float8_e4m3fn, device=dev),
        "fc2_b": torch.empty((1, 256, 128), dtype=torch.uint8, device=dev),
        "fc2_sfb": torch.empty((1, 256, 16), dtype=torch.float8_e4m3fn, device=dev),
    }
    wb = WindowBindings(w_out, 1, dev, write=True)
    wb.bind(MoeEpTrainingBackwardOutputs(**w_out))
    dp_dy = DualPack(256, 256, torch.float32, dev, wb, "fc2_b", "fc2_sfb", stochastic_rounding=True)
    dp_dgu = DualPack(256, 256, torch.float32, dev, wb, "fc1_b", "fc1_sfb", stochastic_rounding=True)
    dp_dy.run(x_mid, norm, wb.external, base0, 0, rng_state=rng)
    dp_dgu.run(x_mid, norm, wb.external, base0, 0, rng_state=rng)
    torch.cuda.synchronize()
    dy_feat_1 = dp_dy.payload.clone()
    dgu_feat_1 = dp_dgu.payload.clone()
    dy_tok_1 = w_out["fc2_b"].clone()
    dgu_tok_1 = w_out["fc1_b"].clone()
    assert not torch.equal(dy_feat_1, dgu_feat_1)
    assert not torch.equal(dy_tok_1, dgu_tok_1)
    # Repeatability with same seed/offset
    dp_dy.run(x_mid, norm, wb.external, base0, 0, rng_state=rng)
    dp_dgu.run(x_mid, norm, wb.external, base0, 0, rng_state=rng)
    torch.cuda.synchronize()
    assert torch.equal(dp_dy.payload, dy_feat_1) and torch.equal(w_out["fc2_b"], dy_tok_1)
    assert torch.equal(dp_dgu.payload, dgu_feat_1) and torch.equal(w_out["fc1_b"], dgu_tok_1)

    # 2. Out-of-range rng_seed / rng_offset must raise ValueError instead of masking silently
    t, e, h, i, k = 32, 4, 256, 256, 2
    x = torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5
    w1 = torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1
    dy = torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    cfg_sr = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=True, recompute_fc1=True)
    with MoeEp(cfg_sr) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)

        # Extra non-None fc1_preact supplied to recompute_fc1=True must raise descriptive ValueError (not KeyError)
        bad_rec = replace(rec, fc1_preact=torch.empty((1, 2 * i), device="cuda", dtype=torch.float32))
        with pytest.raises(ValueError, match="fc1_preact"):
            op.training_forward(x, topk_idx, topk_weights, weights=fw, out=bad_rec)

        with pytest.raises(ValueError, match="rng_seed"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, rng_seed=-1, forward_weights=fw)
        with pytest.raises(ValueError, match="rng_offset"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, rng_offset=1 << 31, forward_weights=fw)

    # 3. MXFP8 training_wgrad must reject NVFP4-only accumulate_wgrad / dw1 / dw2 kwargs
    cfg_mxfp8 = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8),
    )
    with MoeEp(cfg_mxfp8) as op_mx:
        op_mx._training_state = object()
        op_mx._training_requirements = {}
        try:
            with pytest.raises(ValueError, match="NVFP4-only"):
                op_mx.training_wgrad(None, accumulate_wgrad=True)  # type: ignore[arg-type]
        finally:
            op_mx._training_state = None
            op_mx._training_requirements = None


def test_nvfp4_megamoe_recompute_fc1_scalar_fallback_under_empty_cache_pressure():
    """Verify child-captured scalar recompute_fc1 has zero freed-scratch hazards after empty_cache() + allocation pressure."""
    _require_sm100()
    torch.manual_seed(73)
    # T=64, E=4, H=512, I=256, K=2, physical_recv_pool_rows=1280 with all tokens routed to [0, 1]:
    # 2 live tiles force the 1-tile scalar fallback inside RouteConditions.while_true.
    t, e, h, i, k = 64, 4, 512, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.tensor([[0, 1]] * t, dtype=torch.int32, device="cuda").contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    grads = {}
    for recomp in (False, True):
        cfg = MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=t, physical_recv_pool_rows=1280),
            data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=True, recompute_fc1=recomp),
        )
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device="cuda")
            torch.cuda.synchronize()
            # Release caching-allocator blocks and apply heavy memory churn before replaying eager_graphs
            torch.cuda.empty_cache()
            churn = [torch.full((4 * 1024 * 1024,), float(idx + 1), device="cuda", dtype=torch.float32) for idx in range(8)]
            del churn
            torch.cuda.empty_cache()

            rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
            bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
            dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
            dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
            for _ in range(3):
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

    torch.testing.assert_close(grads[True][0], grads[False][0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][1], grads[False][1], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][2], grads[False][2], atol=2e-2, rtol=2e-2)
    assert F.cosine_similarity(grads[True][3].reshape(-1), grads[False][3].reshape(-1), dim=0).item() > 0.985


def test_nvfp4_megamoe_paired_from_master_2d_sm107_decline(monkeypatch):
    """Rule 7: paired MoeEpNvfp4ForwardWeights.from_master_2d declines SM107 + CUDA < 13.4 before JIT."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    import cudnn.moe_ep._nvfp4_compat as compat_mod

    with monkeypatch.context() as mp:
        mp.setattr(compat_mod, "cutedsl_requirement_error", lambda *a, **kw: None)
        mp.setattr(compat_mod, "cutedsl_arch_requirement_error", lambda cc: None)
        mp.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 7))
        mp.setattr(compat_mod, "_dsl_compiler_version", lambda: (12, 9))
        w1_m = torch.empty((2, 256, 128), dtype=torch.bfloat16, device="cuda")
        w2_m = torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda")
        with pytest.raises(RuntimeError, match="CUDA 13.4"):
            MoeEpNvfp4ForwardWeights.from_master_2d(w1_m, w2_m, fused_forward=True)


def test_nvfp4_megamoe_recompute_fc1_square_h_eq_2i_logical_and_zero_sync_eager():
    """Verify H == 2I logical recompute_fc1 does not clobber W1^T dgrad, and eager pack + recompute are zero-sync."""
    _require_sm100()
    torch.manual_seed(61)
    # H == 2 * I forces dgrad1 (H, 2I) and recompute FC1 (2I, H) to have identical (N, K) = (512, 512).
    # Asymmetric W1 distinguishes W1 from W1^T immediately.
    t, e, h, i, k = 64, 4, 512, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = torch.zeros((e, 2 * i, h), device="cuda", dtype=torch.bfloat16)
    w1[:, :i, :i] = (torch.randn(e, i, i, device="cuda", dtype=torch.bfloat16) * 0.15).contiguous()
    w1[:, i:, :i] = (torch.randn(e, i, i, device="cuda", dtype=torch.bfloat16) * 0.15).contiguous()
    w1[:, :, i:] = (torch.randn(e, 2 * i, i, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

    # Warm up kernels once before sync-debug verification
    fw_log, bw_log = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)
    fw_fused, bw_fused = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    torch.cuda.synchronize()

    grads = {}
    for recomp in (False, True):
        cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=recomp)
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device="cuda")
            rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
            bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
            dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
            dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
            op.training_forward(x, topk_idx, topk_weights, weights=fw_log, out=rec)
            dx, dp, _ = op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw_log,
                forward_record=rec,
                out=bout,
                dw1=dw1,
                dw2=dw2,
                forward_weights=fw_log if recomp else None,
            )
            torch.cuda.synchronize()
            grads[recomp] = (dx.clone(), dp.clone(), dw1.clone(), dw2.clone())

    # If recompute_fc1 had clobbered W1^T with W1, dX cosine similarity would collapse near 0.
    cos_dx = F.cosine_similarity(grads[True][0].float().reshape(-1), grads[False][0].float().reshape(-1), dim=0).item()
    assert cos_dx > 0.995, f"H==2I logical recompute_fc1 dX mismatch: cos={cos_dx:.4f}"
    torch.testing.assert_close(grads[True][0], grads[False][0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(grads[True][1], grads[False][1], atol=2e-2, rtol=2e-2)

    # Zero-sync check: eager from_master_2d AND eager recompute_fc1=True backward (both fused & logical weights)
    cfg_recomp = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=True, recompute_fc1=True, validation_mode="trusted")
    with MoeEp(cfg_recomp) as op_r:
        reqs = op_r.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        op_r.training_forward(x, topk_idx, topk_weights, weights=fw_fused, out=rec)
        op_r.training_backward(dy, topk_idx, topk_weights, weights=bw_fused, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw_fused)
        op_r.training_backward(dy, topk_idx, topk_weights, weights=bw_log, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw_log)
        torch.cuda.synchronize()

        torch.cuda.set_sync_debug_mode("error")
        try:
            fw_z, bw_z = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
            fw_zl, bw_zl = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)
            op_r.training_forward(x, topk_idx, topk_weights, weights=fw_z, out=rec)
            op_r.training_backward(dy, topk_idx, topk_weights, weights=bw_z, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw_z)
            op_r.training_backward(dy, topk_idx, topk_weights, weights=bw_zl, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw_zl)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        assert torch.isfinite(dw1).all() and torch.isfinite(dw2).all()


@pytest.mark.parametrize("recompute_fc1", [False, True])
def test_nvfp4_megamoe_inline_wgrad_minimal_out_bitwise_parity(recompute_fc1):
    """Zero-duplicate inline WGrad (minimal out without 8 WGrad operand tensors) must match full out and deferred WGrad bitwise."""
    _require_sm100()
    torch.manual_seed(89 + int(recompute_fc1))
    # T=2048, E=4, H=512, I=256, K=4 -> tiles >= 32 and T*K//E = 2048 >= 128 => bounded_groups / fused_grouped_out active.
    t, e, h, i, k = 2048, 4, 512, 256, 4
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, rht_wgrad=True, recompute_fc1=recompute_fc1)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        assert op._training_state.fused_grouped_out is True
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        full_bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        min_bout = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs["grad_activation"][0], dtype=reqs["grad_activation"][2], device=x.device),
            dprob=torch.empty(reqs["dprob"][0], dtype=reqs["dprob"][2], device=x.device),
        )
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)

        # Validation: minimal out rejected when deferred (dw1=None), partial WGrad rejected, metadata without operands rejected
        with pytest.raises(ValueError, match="inline WGrad"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=min_bout, forward_weights=fw if recompute_fc1 else None)
        partial_bout = replace(min_bout, fc1_b=full_bout.fc1_b)
        dw1_ref = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2_ref = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        with pytest.raises(ValueError, match="all NVFP4 WGrad operand buffers"):
            op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw,
                forward_record=rec,
                out=partial_bout,
                dw1=dw1_ref,
                dw2=dw2_ref,
                forward_weights=fw if recompute_fc1 else None,
            )
        meta_only_bout = replace(
            min_bout,
            wgrad_expert_offsets=full_bout.wgrad_expert_offsets,
            wgrad_valid_route_counts=full_bout.wgrad_valid_route_counts,
        )
        with pytest.raises(ValueError, match="wgrad metadata"):
            op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw,
                forward_record=rec,
                out=meta_only_bout,
                dw1=dw1_ref,
                dw2=dw2_ref,
                forward_weights=fw if recompute_fc1 else None,
            )

        # Reference 1: full bout + deferred training_wgrad (exercises GroupedOperand.bind from public out)
        dx_def, dp_def, operands = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=full_bout, forward_weights=fw if recompute_fc1 else None
        )
        assert operands is not None
        dw1_def = torch.empty_like(dw1_ref)
        dw2_def = torch.empty_like(dw2_ref)
        op.training_wgrad(operands, dw1=dw1_def, dw2=dw2_def)
        dx_def, dp_def = dx_def.clone(), dp_def.clone()

        # Reference 2: full bout + inline WGrad (exercises skip_a_bind=True with public out still populated)
        dx_full, dp_full, ops_full = op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=full_bout,
            dw1=dw1_ref,
            dw2=dw2_ref,
            forward_weights=fw if recompute_fc1 else None,
        )
        assert ops_full is not None
        dx_full, dp_full = dx_full.clone(), dp_full.clone()

        # Under test: minimal bout + inline WGrad (zero-duplicate direct-to-grouped path, operands=None)
        dw1_min = torch.empty_like(dw1_ref)
        dw2_min = torch.empty_like(dw2_ref)
        dx_min, dp_min, ops_min = op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_min,
            dw2=dw2_min,
            forward_weights=fw if recompute_fc1 else None,
        )
        assert ops_min is None
        torch.cuda.synchronize()

        for a, b in (
            (dx_min, dx_def),
            (dp_min, dp_def),
            (dw1_min, dw1_def),
            (dw2_min, dw2_def),
            (dx_full, dx_def),
            (dp_full, dp_def),
            (dw1_ref, dw1_def),
            (dw2_ref, dw2_def),
        ):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

        # Also verify CUDA Graph capture + replay with minimal out
        dw1_cg = torch.empty_like(dw1_ref)
        dw2_cg = torch.empty_like(dw2_ref)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                dx_cg, dp_cg, ops_cg = op.training_backward(
                    dy,
                    topk_idx,
                    topk_weights,
                    weights=bw,
                    forward_record=rec,
                    out=min_bout,
                    dw1=dw1_cg,
                    dw2=dw2_cg,
                    forward_weights=fw if recompute_fc1 else None,
                )
            assert ops_cg is None
            min_bout.grad_activation.zero_()
            min_bout.dprob.zero_()
            dw1_cg.zero_()
            dw2_cg.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(dx_cg.contiguous().view(torch.uint8), dx_def.contiguous().view(torch.uint8))
            assert torch.equal(dp_cg.contiguous().view(torch.uint8), dp_def.contiguous().view(torch.uint8))
            assert torch.equal(dw1_cg.contiguous().view(torch.uint8), dw1_def.contiguous().view(torch.uint8))
            assert torch.equal(dw2_cg.contiguous().view(torch.uint8), dw2_def.contiguous().view(torch.uint8))
        finally:
            graph.reset()

    # Also verify small scalar-fallback shape (fused_grouped_out=False) supports minimal out & default nvfp4_moe_ep_apply
    ts, es, hs, isz, ks = 64, 4, 256, 256, 2
    xs = (torch.randn(ts, hs, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1s = (torch.randn(es, 2 * isz, hs, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2s = (torch.randn(es, hs, isz, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    dys = (torch.randn(ts, hs, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    idx_s = torch.stack([torch.randperm(es, device="cuda")[:ks] for _ in range(ts)]).to(torch.int32).contiguous()
    prob_s = torch.softmax(torch.randn(ts, ks, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fws, bws = MoeEpNvfp4ForwardWeights.from_master_2d(w1s, w2s, fused_forward=True)
    cfg_s = _make_cfg(t=ts, e=es, h=hs, i=isz, k=ks, fused_fwd=True, recompute_fc1=recompute_fc1)
    with MoeEp(cfg_s) as op_s:
        reqs_s = op_s.prepare_training(device="cuda")
        assert op_s._training_state.fused_grouped_out is False
        rec_s = _alloc_bundle(reqs_s, MoeEpTrainingForwardOutputs, xs.device)
        full_s = _alloc_bundle(reqs_s, MoeEpTrainingBackwardOutputs, xs.device)
        min_s = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs_s["grad_activation"][0], dtype=reqs_s["grad_activation"][2], device=xs.device),
            dprob=torch.empty(reqs_s["dprob"][0], dtype=reqs_s["dprob"][2], device=xs.device),
        )
        op_s.training_forward(xs, idx_s, prob_s, weights=fws, out=rec_s)
        dw1_sf, dw2_sf = torch.empty((es, 2 * isz, hs), dtype=torch.float32, device=xs.device), torch.empty(
            (es, hs, isz), dtype=torch.float32, device=xs.device
        )
        dw1_sm, dw2_sm = torch.empty_like(dw1_sf), torch.empty_like(dw2_sf)
        dx_sf, dp_sf, _ = op_s.training_backward(
            dys, idx_s, prob_s, weights=bws, forward_record=rec_s, out=full_s, dw1=dw1_sf, dw2=dw2_sf, forward_weights=fws if recompute_fc1 else None
        )
        dx_sm, dp_sm, ops_sm = op_s.training_backward(
            dys, idx_s, prob_s, weights=bws, forward_record=rec_s, out=min_s, dw1=dw1_sm, dw2=dw2_sm, forward_weights=fws if recompute_fc1 else None
        )
        assert ops_sm is None
        torch.cuda.synchronize()
        assert torch.equal(dx_sm.contiguous().view(torch.uint8), dx_sf.contiguous().view(torch.uint8))
        assert torch.equal(dp_sm.contiguous().view(torch.uint8), dp_sf.contiguous().view(torch.uint8))
        assert torch.equal(dw1_sm.contiguous().view(torch.uint8), dw1_sf.contiguous().view(torch.uint8))
        assert torch.equal(dw2_sm.contiguous().view(torch.uint8), dw2_sf.contiguous().view(torch.uint8))


def test_nvfp4_megamoe_bf16_dx_return_and_zero_atomic_local_reduce():
    """Verify H >= 1024 uses BF16 TileExchange.dx without flag atomics and matches FP32 reference accurately."""
    _require_sm100()
    torch.manual_seed(101)
    # H = 1024 triggers PeerKernels.local_reduce=True (BF16 dx plane, flag_count=1, vectorized 8-BF16 reduce_all).
    t, e, h, i, k = 64, 4, 1024, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.08).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.08).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, rht_wgrad=True, recompute_fc1=True)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        ex = op._training_state.exchange
        assert ex.dx.dtype == torch.bfloat16
        assert ex.flags.numel() == 1
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        min_bout = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs["grad_activation"][0], dtype=reqs["grad_activation"][2], device=x.device),
            dprob=torch.empty(reqs["dprob"][0], dtype=reqs["dprob"][2], device=x.device),
        )
        dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2 = torch.empty((e, h, i), dtype=torch.float32, device=x.device)
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        dx, dp, ops = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=min_bout, dw1=dw1, dw2=dw2, forward_weights=fw)
        assert ops is None
        torch.cuda.synchronize()

    _, ref_dx, ref_dw1, ref_dw2, ref_dp = _ref_moe_swiglu_autograd(x, w1, w2, topk_idx, topk_weights, dy)
    for name, got, ref in (("dx", dx, ref_dx), ("dp", dp, ref_dp), ("dw1", dw1, ref_dw1), ("dw2", dw2, ref_dw2)):
        cos = F.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
        assert cos > 0.94, f"H=1024 BF16 dx return {name} cosine too low: {cos:.4f}"


def test_nvfp4_megamoe_backward_review_guards():
    """Verify validation guards on GEMM_ROW_MAJOR wgrad outputs, accumulate_wgrad, odd w1, and lazy op_accum capture."""
    _require_sm100()
    torch.manual_seed(103)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    dy = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()

    # 1. Odd w1.shape[1] must be rejected by both forward and backward weight packers.
    bad_w1 = torch.randn(e, 2 * i + 1, h, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="expected master weights"):
        MoeEpNvfp4ForwardWeights.from_master_2d(bad_w1, w2)
    with pytest.raises(ValueError, match="expected master weights"):
        MoeEpNvfp4BackwardWeights.from_master(bad_w1, w2)

    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, rht_wgrad=False)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, x.device)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, x.device)
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)

        # 2. accumulate_wgrad must be bool and requires dw1/dw2.
        with pytest.raises(TypeError, match="accumulate_wgrad must be a bool"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, accumulate_wgrad=1)
        with pytest.raises(ValueError, match="accumulate_wgrad=True requires dw1 and dw2"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, accumulate_wgrad=True)

        # 3. Deferred op_accum compile must fail explicitly if first triggered inside CUDA Graph capture.
        dw1 = torch.zeros((e, 2 * i, h), dtype=torch.float32, device=x.device)
        dw2 = torch.zeros((e, h, i), dtype=torch.float32, device=x.device)
        _, _, operands = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout)
        assert operands is not None
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="warm up accumulate_wgrad=True"):
            with torch.cuda.graph(graph):
                op.training_wgrad(operands, dw1=dw1, dw2=dw2, accumulate=True)
        graph.reset()

        # 4. GEMM_ROW_MAJOR training_wgrad(out=...) must validate dtype, lazy-neg, alignment, and tensor type before staging.
        rm_fc1 = torch.zeros((e, h, 2 * i), dtype=torch.float32, device=x.device)
        rm_fc2 = torch.zeros((e, i, h), dtype=torch.float32, device=x.device)

        neg_fc1 = torch._neg_view(rm_fc1)
        assert neg_fc1.is_neg()
        with pytest.raises(ValueError, match="lazy-negative view"):
            op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(fc1=neg_fc1, fc2=rm_fc2))

        neg_grad_act = torch._neg_view(bout.grad_activation)
        assert neg_grad_act.is_neg()
        with pytest.raises(ValueError, match="lazy-negative view"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=replace(bout, grad_activation=neg_grad_act))

        unaligned_buf = torch.zeros(rm_fc1.numel() + 1, dtype=torch.float32, device=x.device)
        unaligned_fc1 = unaligned_buf[1:].view(e, h, 2 * i)
        assert unaligned_fc1.data_ptr() % 16 != 0
        with pytest.raises(ValueError, match="16-byte aligned"):
            op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(fc1=unaligned_fc1, fc2=rm_fc2))

        with pytest.raises(ValueError, match="float32"):
            op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(fc1=rm_fc1.to(torch.bfloat16), fc2=rm_fc2))

        with pytest.raises(TypeError, match="torch.Tensor"):
            op.training_wgrad(operands, out=MoeEpTrainingWgradOutputs(fc1=None, fc2=rm_fc2))

        # 5. Non-tensor dw1 / invalid MXFP8 kwargs / invalid rng_seed / CPU weights / nvfp4_moe_ep_apply device mismatch.
        with pytest.raises(TypeError, match="dw1 must be a torch.Tensor"):
            op.training_wgrad(operands, dw1="bad", dw2=dw2)
        with pytest.raises(ValueError, match="forward_record instead of MXFP8"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, fc1_preact=rec.fc1_preact)
        with pytest.raises(ValueError, match="rng_seed"):
            op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, rng_seed=-1)
        with pytest.raises(ValueError, match="CUDA device"):
            MoeEpNvfp4ForwardWeights.from_master_2d(w1.cpu(), w2.cpu())
        with pytest.raises(ValueError, match="CUDA device"):
            MoeEpNvfp4BackwardWeights.from_master(w1.cpu(), w2.cpu())
        with pytest.raises(ValueError, match="expected prepared device"):
            nvfp4_moe_ep_apply(x.cpu(), topk_weights, w1, w2, topk_idx, op)

        # 6. Minimal inline-WGrad capture guard on scalar-fallback shape must fail BEFORE launching exchange.begin.
        min_bout = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs["grad_activation"][0], dtype=reqs["grad_activation"][2], device=x.device),
            dprob=torch.empty(reqs["dprob"][0], dtype=reqs["dprob"][2], device=x.device),
        )
        assert op._training_state.fused_grouped_out is False
        assert op._training_state._inline_fallback_wgrad is None
        graph2 = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="warm up minimal inline-WGrad"):
            with torch.cuda.graph(graph2):
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=min_bout, dw1=dw1, dw2=dw2)
        graph2.reset()


@pytest.mark.parametrize("recompute_fc1", [True, False])
def test_nvfp4_megamoe_per_window_wgrad_parity_and_capture(recompute_fc1):
    """Per-window GroupedWgrad matches split training_wgrad across skewed multi-window routing, balanced single-window routing, empty experts, accumulate, dynamic eager pointers, and CUDA Graphs."""
    _require_sm100()
    torch.manual_seed(1234)
    # T=4096, E=32, K=2 => expected_tiles=48, window=48 < tiles=64 => windowed_wgrad=True.
    t, e, h, i, k = 4096, 32, 512, 256, 2
    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=recompute_fc1, validation_mode="trusted")
    dev = torch.device("cuda")
    x = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.2
    dy = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.2
    # Skewed routing with a straddling expert: experts 0..28 get 1 route each (29 tiles: 0..29),
    # expert 29 gets 4096 routes (16 tiles: 29..45), expert 30 gets 4067 routes (16 tiles: 45..61,
    # straddling the window=48 boundary!), and expert 31 is empty => live_tiles = 61 > window (48).
    topk_idx = torch.zeros((t, k), device=dev, dtype=torch.int32)
    topk_idx[:, 0] = 29
    topk_idx[:, 1] = 30
    for tok in range(29):
        topk_idx[tok, 1] = tok
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1)
    # Exact-boundary routing: experts 2..17 get 1 route each (16 tiles), experts 0 & 1 share remaining
    # routes (16 + 16 = 32 tiles), experts 18..31 empty => live_tiles == 48 == window (exact boundary).
    bal_idx = torch.zeros((t, k), device=dev, dtype=torch.int32)
    bal_idx[:, 0] = 0
    bal_idx[:, 1] = 1
    for tok in range(16):
        bal_idx[tok, 1] = tok + 2
    w1 = torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.05
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        state = op._training_state
        assert state.windowed_wgrad is True
        assert state.grouped[0].a.rows == state.wgrad_slot_tiles * 256
        assert state.grouped[0].a.rows < state.rows

        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        rec_bal = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        full_bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        min_bout = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs["grad_activation"][0], dtype=reqs["grad_activation"][2], device=dev),
            dprob=torch.empty(reqs["dprob"][0], dtype=reqs["dprob"][2], device=dev),
        )
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        # Verify expert 30 strictly straddles the window boundary (e_start < window < e_end).
        e30_start = int(rec.expert_offsets[29].item()) // 256
        e30_end = int(rec.expert_offsets[30].item()) // 256
        assert e30_start < state.wgrad_slot_tiles < e30_end
        op.training_forward(x, bal_idx, topk_weights, weights=fw, out=rec_bal)
        assert int(rec_bal.expert_offsets[-1].item()) // 256 == state.wgrad_slot_tiles

        # 1. Split training_backward + training_wgrad (chunked over wgrad_slot_tiles).
        dx_split, dp_split, operands = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=full_bout, forward_weights=fw if recompute_fc1 else None
        )
        assert operands is not None
        dw1_split = torch.full((e, 2 * i, h), float("nan"), dtype=torch.float32, device=dev)
        dw2_split = torch.full((e, h, i), float("nan"), dtype=torch.float32, device=dev)
        op.training_wgrad(operands, dw1=dw1_split, dw2=dw2_split, accumulate=False)

        # 2. Inline multi-window WGrad into NaN-poisoned buffers (verifies empty expert 31 gets exact 0.0).
        dw1_inline = torch.full((e, 2 * i, h), float("nan"), dtype=torch.float32, device=dev)
        dw2_inline = torch.full((e, h, i), float("nan"), dtype=torch.float32, device=dev)
        dx_inline, dp_inline, ops_inline = op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_inline,
            dw2=dw2_inline,
            forward_weights=fw if recompute_fc1 else None,
        )
        assert ops_inline is None
        assert torch.equal(dx_inline, dx_split)
        assert torch.equal(dp_inline, dp_split)
        torch.testing.assert_close(dw1_inline, dw1_split, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_inline, dw2_split, rtol=1e-5, atol=1e-5)
        assert torch.all(dw1_inline[31:] == 0.0)
        assert torch.all(dw2_inline[31:] == 0.0)

        # 2b. CUDA Graph capture + replay of split training_wgrad (chunked while_true path) before reusing full_bout.
        dw1_wg_graph = torch.full_like(dw1_inline, float("nan"))
        dw2_wg_graph = torch.full_like(dw2_inline, float("nan"))
        gw = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gw):
            op.training_wgrad(operands, dw1=dw1_wg_graph, dw2=dw2_wg_graph, accumulate=False)
        dw1_wg_graph.fill_(float("nan"))
        dw2_wg_graph.fill_(float("nan"))
        gw.replay()
        torch.testing.assert_close(dw1_wg_graph, dw1_split, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_wg_graph, dw2_split, rtol=1e-5, atol=1e-5)
        gw.reset()

        # 2c. Single-window fast path (live_tiles <= window) parity in both eager and CUDA Graph.
        _, _, ops_bal = op.training_backward(
            dy, bal_idx, topk_weights, weights=bw, forward_record=rec_bal, out=full_bout, forward_weights=fw if recompute_fc1 else None
        )
        dw1_bal_split = torch.full_like(dw1_inline, float("nan"))
        dw2_bal_split = torch.full_like(dw2_inline, float("nan"))
        op.training_wgrad(ops_bal, dw1=dw1_bal_split, dw2=dw2_bal_split, accumulate=False)
        dw1_bal_inline = torch.full_like(dw1_inline, float("nan"))
        dw2_bal_inline = torch.full_like(dw2_inline, float("nan"))
        op.training_backward(
            dy,
            bal_idx,
            topk_weights,
            weights=bw,
            forward_record=rec_bal,
            out=min_bout,
            dw1=dw1_bal_inline,
            dw2=dw2_bal_inline,
            forward_weights=fw if recompute_fc1 else None,
        )
        torch.testing.assert_close(dw1_bal_inline, dw1_bal_split, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_bal_inline, dw2_bal_split, rtol=1e-5, atol=1e-5)
        dw1_bal_cg = torch.full_like(dw1_inline, float("nan"))
        dw2_bal_cg = torch.full_like(dw2_inline, float("nan"))
        g_bal = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bal):
            op.training_backward(
                dy,
                bal_idx,
                topk_weights,
                weights=bw,
                forward_record=rec_bal,
                out=min_bout,
                dw1=dw1_bal_cg,
                dw2=dw2_bal_cg,
                forward_weights=fw if recompute_fc1 else None,
            )
        dw1_bal_cg.fill_(float("nan"))
        dw2_bal_cg.fill_(float("nan"))
        g_bal.replay()
        torch.testing.assert_close(dw1_bal_cg, dw1_bal_split, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_bal_cg, dw2_bal_split, rtol=1e-5, atol=1e-5)
        g_bal.reset()

        # 3. Dynamic eager dw1/dw2 address rebinding (fresh buffers, no recapture bug) + accumulate_wgrad=True.
        dw1_dyn = torch.zeros_like(dw1_inline)
        dw2_dyn = torch.zeros_like(dw2_inline)
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_dyn,
            dw2=dw2_dyn,
            accumulate_wgrad=False,
            forward_weights=fw if recompute_fc1 else None,
        )
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_dyn,
            dw2=dw2_dyn,
            accumulate_wgrad=True,
            forward_weights=fw if recompute_fc1 else None,
        )
        torch.testing.assert_close(dw1_dyn, 2.0 * dw1_inline, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_dyn, 2.0 * dw2_inline, rtol=1e-5, atol=1e-5)

        # 4. CUDA Graph capture + replay with changed dy at stable address.
        dw1_graph = torch.full_like(dw1_inline, float("nan"))
        dw2_graph = torch.full_like(dw2_inline, float("nan"))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw,
                forward_record=rec,
                out=min_bout,
                dw1=dw1_graph,
                dw2=dw2_graph,
                forward_weights=fw if recompute_fc1 else None,
            )
        dy.mul_(0.5)
        dw1_graph.fill_(float("nan"))
        dw2_graph.fill_(float("nan"))
        g.replay()
        dw1_ref = torch.empty_like(dw1_inline)
        dw2_ref = torch.empty_like(dw2_inline)
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_ref,
            dw2=dw2_ref,
            forward_weights=fw if recompute_fc1 else None,
        )
        torch.testing.assert_close(dw1_graph, dw1_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_graph, dw2_ref, rtol=1e-5, atol=1e-5)
        assert torch.all(dw1_graph[31:] == 0.0)
        assert torch.all(dw2_graph[31:] == 0.0)
        g.reset()

        # 5. overlap=False parity (all side streams collapsed to main).
        dw1_no_ov = torch.full_like(dw1_inline, float("nan"))
        dw2_no_ov = torch.full_like(dw2_inline, float("nan"))
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            overlap=False,
            dw1=dw1_no_ov,
            dw2=dw2_no_ov,
            forward_weights=fw if recompute_fc1 else None,
        )
        torch.testing.assert_close(dw1_no_ov, dw1_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_no_ov, dw2_ref, rtol=1e-5, atol=1e-5)

        # 6. Empty-rank (live_tiles == 0) overwrite zeroes NaN buffers and accumulate preserves seeded buffers.
        empty_rec = replace(
            rec,
            expert_offsets=torch.zeros_like(rec.expert_offsets),
            valid_route_counts=torch.zeros_like(rec.valid_route_counts),
        )
        dw1_empty = torch.full_like(dw1_inline, float("nan"))
        dw2_empty = torch.full_like(dw2_inline, float("nan"))
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=empty_rec,
            out=min_bout,
            dw1=dw1_empty,
            dw2=dw2_empty,
            accumulate_wgrad=False,
            forward_weights=fw if recompute_fc1 else None,
        )
        assert torch.all(dw1_empty == 0.0)
        assert torch.all(dw2_empty == 0.0)
        dw1_seed = torch.full_like(dw1_inline, 3.25)
        dw2_seed = torch.full_like(dw2_inline, -1.5)
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=empty_rec,
            out=min_bout,
            dw1=dw1_seed,
            dw2=dw2_seed,
            accumulate_wgrad=True,
            forward_weights=fw if recompute_fc1 else None,
        )
        assert torch.all(dw1_seed == 3.25)
        assert torch.all(dw2_seed == -1.5)

        # 7. Zero-sync Rule 3 verification under set_sync_debug_mode("error") on warm eager
        #    training_backward (single-window AND multi-window straddling) and eager training_wgrad.
        _, _, ops_zero = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=full_bout, forward_weights=fw if recompute_fc1 else None
        )
        dw1_zs = torch.empty_like(dw1_inline)
        dw2_zs = torch.empty_like(dw2_inline)
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_zs,
            dw2=dw2_zs,
            forward_weights=fw if recompute_fc1 else None,
        )
        op.training_wgrad(ops_zero, dw1=dw1_zs, dw2=dw2_zs, accumulate=False)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw,
                forward_record=rec,
                out=min_bout,
                dw1=dw1_zs,
                dw2=dw2_zs,
                forward_weights=fw if recompute_fc1 else None,
            )
            op.training_backward(
                dy,
                bal_idx,
                topk_weights,
                weights=bw,
                forward_record=rec_bal,
                out=min_bout,
                dw1=dw1_zs,
                dw2=dw2_zs,
                forward_weights=fw if recompute_fc1 else None,
            )
            op.training_wgrad(ops_zero, dw1=dw1_zs, dw2=dw2_zs, accumulate=False)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        torch.testing.assert_close(dw1_zs, dw1_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw2_zs, dw2_ref, rtol=1e-5, atol=1e-5)

        # 8. Async LRU eviction stress: >8 distinct (dw1, dw2) pairs back-to-back without synchronize()
        #    verifies event-guarded graph retirement never tears down an in-flight CUDAGraph.
        lru_pairs = [(torch.empty_like(dw1_inline), torch.empty_like(dw2_inline)) for _ in range(11)]
        for g1, g2 in lru_pairs:
            op.training_backward(
                dy,
                topk_idx,
                topk_weights,
                weights=bw,
                forward_record=rec,
                out=min_bout,
                dw1=g1,
                dw2=g2,
                forward_weights=fw if recompute_fc1 else None,
            )
        torch.cuda.synchronize()
        for g1, g2 in lru_pairs:
            torch.testing.assert_close(g1, dw1_ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(g2, dw2_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("t,e,k", [(4096, 32, 2), (16384, 128, 1)], ids=["single_group_tail", "multi_group_tail"])
def test_nvfp4_megamoe_per_window_wgrad_sr_rht_parity(t, e, k):
    """Per-window WGrad with stochastic rounding + RHT matches split training_wgrad under fixed Philox seed."""
    _require_sm100()
    torch.manual_seed(5678)
    h, i = 512, 256
    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=True, rht_wgrad=True, recompute_fc1=True)
    dev = torch.device("cuda")
    x = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.2
    dy = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.2
    topk_idx = torch.zeros((t, k), device=dev, dtype=torch.int32)
    if k == 1:
        # One tile each for experts 0..126. Expert 127 spans the first window and two tail groups.
        topk_idx[:, 0] = torch.arange(t, device=dev, dtype=torch.int32).clamp_max_(e - 1)
    else:
        topk_idx[:, 1] = 1
        for tok in range(29):
            topk_idx[tok, 1] = tok + 2
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1)
    w1 = torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.05
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        assert op._training_state.windowed_wgrad is True
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        full_bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        min_bout = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs["grad_activation"][0], dtype=reqs["grad_activation"][2], device=dev),
            dprob=torch.empty(reqs["dprob"][0], dtype=reqs["dprob"][2], device=dev),
        )
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        if k == 1:
            state = op._training_state
            tail = int(rec.expert_offsets[-1]) // 256 - state.window
            assert state.group_tiles < tail <= state.window - state.group_tiles
        dx_split, dp_split, operands = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=full_bout, rng_seed=77, rng_offset=13, forward_weights=fw
        )
        dw1_split = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_split = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        op.training_wgrad(operands, dw1=dw1_split, dw2=dw2_split, accumulate=False)

        dw1_inline = torch.empty_like(dw1_split)
        dw2_inline = torch.empty_like(dw2_split)
        dx_inline, dp_inline, _ = op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=min_bout,
            dw1=dw1_inline,
            dw2=dw2_inline,
            rng_seed=77,
            rng_offset=13,
            forward_weights=fw,
        )
        from determinism_utils import assert_bitwise, snapshot

        expected = snapshot(dict(dx=dx_split, dp=dp_split, dw1=dw1_split, dw2=dw2_split))
        assert_bitwise(dict(dx=dx_inline, dp=dp_inline, dw1=dw1_inline, dw2=dw2_inline), expected)


def test_nvfp4_backward_scale_layout_survives_extraction_and_autograd():
    from cudnn.moe_ep import BlockScaledTensor
    from cudnn.moe_ep._nvfp4_autograd import _pack_backward_weights, _unpack_backward_weights

    def weight(width):
        data = torch.full((1, 128, width // 2), 0x22, dtype=torch.uint8)  # two E2M1 ones
        groups = width // 16
        rows = torch.arange(128)[:, None]
        cols = torch.arange(groups)[None, :]
        logical = (1 + (rows + cols) % 8).float()
        index = (cols // 4) * 512 + (rows % 32) * 16 + (rows // 32) * 4 + cols % 4
        scale = torch.empty_like(logical)
        scale.view(-1)[index] = logical
        leaf = BlockScaledTensor(data, scale[None].to(torch.float8_e4m3fn), MoeFormat.NVFP4, (1, 128, width))
        return leaf, logical[None].repeat_interleave(16, dim=-1)

    w1, expected1 = weight(256)
    w2, expected2 = weight(128)
    weights = MoeEpNvfp4BackwardWeights(w1, w2, 1.0, 1.0, scales_swizzled=True)
    saved = []
    restored = _unpack_backward_weights(_pack_backward_weights(weights, saved), saved)
    for pack in (weights, restored):
        assert torch.equal(pack.w1_transpose.dequantize(), expected1)
        assert torch.equal(pack.w2_transpose.dequantize(), expected2)
    with pytest.raises(ValueError, match="scales_swizzled"):
        replace(weights, scales_swizzled=False)


def test_nvfp4_megamoe_preswizzled_scales_and_direct_weight_eager_cache():
    """Verify pre-swizzled backward scales match unswizzled bitwise, reject unaligned shapes, and reuse/fallback eager weight cache."""
    _require_sm100()
    torch.manual_seed(91)
    t, e, h, i, k = 32, 4, 256, 256, 2
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5
    dy = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5
    w1 = torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.1
    topk_idx = torch.stack([torch.randperm(e, device=dev)[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1).contiguous()

    fw_swz, bw_swz = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    _, bw_lin = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)
    assert bw_swz.scales_swizzled is True
    assert bw_lin.scales_swizzled is False

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=True)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        from determinism_utils import assert_bitwise, snapshot

        dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2 = torch.empty((e, h, i), dtype=torch.float32, device=dev)

        def gradients(fw, bw):
            op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
            dx, dp, _ = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw)
            return dict(dx=dx, dp=dp, dw1=dw1, dw2=dw2)

        # All four buffers are reused. Capture independent references before another invocation.
        direct = snapshot(gradients(fw_swz, bw_swz))
        assert_bitwise(gradients(fw_swz, bw_lin), direct)
        for name in ("w1_transpose", "w2_transpose"):
            assert torch.equal(getattr(bw_swz, name).dequantize(), getattr(bw_lin, name).dequantize())

        # Keep the allocations live and vary both masters so a stale graph binding changes the result.
        state = op._training_state
        final_w1, final_w2 = w1.roll(13, 2), w2.roll(13, 1)
        final_fw, final_bw = MoeEpNvfp4ForwardWeights.from_master_2d(final_w1, final_w2, fused_forward=True)
        _, final_linear = MoeEpNvfp4ForwardWeights.from_master_2d(final_w1, final_w2, fused_forward=False)
        expected = snapshot(gradients(final_fw, final_linear))
        assert not torch.equal(expected["dx"], direct["dx"])
        assert not torch.equal(expected["dp"], direct["dp"])
        live_weights = [MoeEpNvfp4ForwardWeights.from_master_2d(w1.roll(j, 2), w2.roll(j, 1), fused_forward=True) for j in range(1, 13)]
        for fw, bw in live_weights:
            gradients(fw, bw)
        assert_bitwise(gradients(final_fw, final_bw), expected)
        assert state._eager_direct_evictions >= 4

        # Unpadded shapes must reject scales_swizzled=True rather than double-swizzling.
        g_unpad = state.gemms[256, h, 2 * i]
        orig_pad = g_unpad.expert_sf_pad
        g_unpad.expert_sf_pad = torch.empty((1,), device=dev, dtype=torch.uint8)
        try:
            with pytest.raises(ValueError, match="scales_swizzled=True"):
                g_unpad.bind_dgrad(bw_swz.w1_transpose, scales_swizzled=True)
        finally:
            g_unpad.expert_sf_pad = orig_pad


@pytest.mark.parametrize("layout", ["logical", "fused", "fused_only"])
def test_nvfp4_repack_preserves_other_layer_norms_and_forward(layout):
    """Repacking one layer must leave its norm sources and other packs unchanged."""
    _require_sm100()
    from cudnn.moe_ep import MoeEpNvfp4FusedForwardWeights

    torch.manual_seed(102)
    t, e, h, i, k = 64, 4, 256, 256, 2
    w1 = torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1
    x = torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5
    ids = torch.arange(t * k, device="cuda", dtype=torch.int32).reshape(t, k) % e
    prob = torch.full((t, k), 1.0 / k, device="cuda")
    input_norm = torch.full((1,), 2.0, device="cuda")
    fc1_norm = torch.full((e,), 2.0, device="cuda")
    norms = dict(input_norm=input_norm, fc1_norm_const=fc1_norm)
    fused = layout != "logical"
    if layout == "fused_only":
        pack = MoeEpNvfp4FusedForwardWeights.from_master_2d
        a = target = pack(w1, w2, **norms)
        b = pack(w1, w2, **norms)
        kwargs = {}
    else:
        pack = MoeEpNvfp4ForwardWeights.from_master_2d
        kwargs = dict(fused_forward=fused)
        target = pack(w1, w2, **kwargs, **norms)
        a = target[0]
        b, _ = pack(w1, w2, **kwargs, **norms)

    protected = (input_norm, fc1_norm, b.input_norm, b.fc1_norm_const, b.fc31_alpha, b.fc2_alpha)
    if not fused:
        converted = MoeEpNvfp4FusedForwardWeights.from_logical(a)
        protected += (converted.input_norm, converted.fc1_norm_const, converted.fc31_alpha, converted.fc2_alpha)
    before = [v.clone() for v in protected]
    with MoeEp(_make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=fused)) as op:
        rec = _alloc_bundle(op.prepare_training(device="cuda"), MoeEpTrainingForwardOutputs, x.device)
        expected = op.training_forward(x, ids, prob, weights=b, out=rec).clone()
        pack(w1, w2, out=target, **kwargs)
        assert torch.equal(a.input_norm, torch.ones_like(input_norm))
        assert torch.equal(a.fc1_norm_const, torch.ones_like(fc1_norm))
        for current, original in zip(protected, before):
            assert torch.equal(current, original)
        actual = op.training_forward(x, ids, prob, weights=b, out=rec)
        assert torch.equal(actual, expected)

    strided = pack(w1, w2, fc1_norm_const=fc1_norm.repeat_interleave(2)[::2], **kwargs)
    strided_fw = strided if layout == "fused_only" else strided[0]
    assert strided_fw.fc1_norm_const.is_contiguous()
    assert torch.equal(strided_fw.fc1_norm_const, fc1_norm)


def test_nvfp4_from_master_2d_inplace_out_contracts():
    """from_master_2d(..., out=...) preserves addresses, matches fresh packing bitwise, and rejects invalid targets."""
    _require_sm100()
    from cudnn.moe_ep import MoeEpNvfp4FusedForwardWeights

    torch.manual_seed(101)
    e, h, i = 4, 256, 256
    dev = torch.device("cuda")
    w1_a = (torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    w2_a = (torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    w1_b = (torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.15).contiguous()
    w2_b = (torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.15).contiguous()
    in_norm = torch.tensor([1.5], device=dev, dtype=torch.float32)
    fc1_norm = torch.linspace(1.0, 2.0, e, device=dev, dtype=torch.float32)

    for fused_fwd in (True, False):
        fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1_a, w2_a, input_norm=in_norm, fc1_norm_const=fc1_norm, fused_forward=fused_fwd)
        ref_fw, ref_bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, input_norm=in_norm, fc1_norm_const=fc1_norm, fused_forward=fused_fwd)
        if fused_fwd:
            ptrs_before = (
                fw.fc1_weight.data_ptr(),
                fw.fc1_weight_sf.data_ptr(),
                fw.fc2_weight.data_ptr(),
                fw.fc2_weight_sf.data_ptr(),
                fw.input_norm.data_ptr(),
                fw.fc1_norm_const.data_ptr(),
                fw.fc31_alpha.data_ptr(),
                fw.fc2_alpha.data_ptr(),
                bw.w1_transpose.data.data_ptr(),
                bw.w1_transpose.scale.data_ptr(),
                bw.w2_transpose.data.data_ptr(),
                bw.w2_transpose.scale.data_ptr(),
                bw.w1_norm.data_ptr(),
                bw.w2_norm.data_ptr(),
            )
        else:
            ptrs_before = (
                fw.fc1.data.data_ptr(),
                fw.fc1.scale.data_ptr(),
                fw.fc2.data.data_ptr(),
                fw.fc2.scale.data_ptr(),
                fw.input_norm.data_ptr(),
                fw.fc1_norm_const.data_ptr(),
                fw.fc31_alpha.data_ptr(),
                fw.fc2_alpha.data_ptr(),
                bw.w1_transpose.data.data_ptr(),
                bw.w1_transpose.scale.data_ptr(),
                bw.w2_transpose.data.data_ptr(),
                bw.w2_transpose.scale.data_ptr(),
                bw.w1_norm.data_ptr(),
                bw.w2_norm.data_ptr(),
            )
        # Allow passing out's own input_norm / fc1_norm_const back in place.
        out_fw, out_bw = MoeEpNvfp4ForwardWeights.from_master_2d(
            w1_b,
            w2_b,
            input_norm=fw.input_norm,
            fc1_norm_const=fw.fc1_norm_const,
            fused_forward=fused_fwd,
            out=(fw, bw),
        )
        assert out_fw is fw and out_bw is bw
        if fused_fwd:
            ptrs_after = (
                fw.fc1_weight.data_ptr(),
                fw.fc1_weight_sf.data_ptr(),
                fw.fc2_weight.data_ptr(),
                fw.fc2_weight_sf.data_ptr(),
                fw.input_norm.data_ptr(),
                fw.fc1_norm_const.data_ptr(),
                fw.fc31_alpha.data_ptr(),
                fw.fc2_alpha.data_ptr(),
                bw.w1_transpose.data.data_ptr(),
                bw.w1_transpose.scale.data_ptr(),
                bw.w2_transpose.data.data_ptr(),
                bw.w2_transpose.scale.data_ptr(),
                bw.w1_norm.data_ptr(),
                bw.w2_norm.data_ptr(),
            )
            assert torch.equal(fw.fc1_weight, ref_fw.fc1_weight)
            assert torch.equal(fw.fc1_weight_sf, ref_fw.fc1_weight_sf)
            assert torch.equal(fw.fc2_weight, ref_fw.fc2_weight)
            assert torch.equal(fw.fc2_weight_sf, ref_fw.fc2_weight_sf)
        else:
            ptrs_after = (
                fw.fc1.data.data_ptr(),
                fw.fc1.scale.data_ptr(),
                fw.fc2.data.data_ptr(),
                fw.fc2.scale.data_ptr(),
                fw.input_norm.data_ptr(),
                fw.fc1_norm_const.data_ptr(),
                fw.fc31_alpha.data_ptr(),
                fw.fc2_alpha.data_ptr(),
                bw.w1_transpose.data.data_ptr(),
                bw.w1_transpose.scale.data_ptr(),
                bw.w2_transpose.data.data_ptr(),
                bw.w2_transpose.scale.data_ptr(),
                bw.w1_norm.data_ptr(),
                bw.w2_norm.data_ptr(),
            )
            assert torch.equal(fw.fc1.data, ref_fw.fc1.data)
            assert torch.equal(fw.fc1.scale.view(torch.uint8), ref_fw.fc1.scale.view(torch.uint8))
            assert torch.equal(fw.fc2.data, ref_fw.fc2.data)
            assert torch.equal(fw.fc2.scale.view(torch.uint8), ref_fw.fc2.scale.view(torch.uint8))
        assert ptrs_after == ptrs_before
        assert torch.equal(fw.fc31_alpha, ref_fw.fc31_alpha)
        assert torch.equal(fw.fc2_alpha, ref_fw.fc2_alpha)
        assert torch.equal(bw.w1_transpose.data, ref_bw.w1_transpose.data)
        assert torch.equal(bw.w1_transpose.scale.view(torch.uint8), ref_bw.w1_transpose.scale.view(torch.uint8))
        assert torch.equal(bw.w2_transpose.data, ref_bw.w2_transpose.data)
        assert torch.equal(bw.w2_transpose.scale.view(torch.uint8), ref_bw.w2_transpose.scale.view(torch.uint8))
        assert torch.equal(bw.w1_norm, ref_bw.w1_norm)
        assert torch.equal(bw.w2_norm, ref_bw.w2_norm)

    # Standalone MoeEpNvfp4FusedForwardWeights.from_master_2d(..., out=fw) + CUDA Graph capture safety.
    fw_only = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_a, w2_a)
    fw_only_ref = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_b, w2_b)
    p0 = fw_only.fc1_weight.data_ptr()
    assert MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_b, w2_b, out=fw_only) is fw_only
    assert fw_only.fc1_weight.data_ptr() == p0
    assert torch.equal(fw_only.fc1_weight, fw_only_ref.fc1_weight)
    assert torch.equal(fw_only.fc2_alpha, fw_only_ref.fc2_alpha)

    fw_g, bw_g = MoeEpNvfp4ForwardWeights.from_master_2d(w1_a, w2_a, fused_forward=True)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    try:
        with torch.cuda.graph(g):
            MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(fw_g, bw_g))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(fw_g.fc1_weight, fw_only_ref.fc1_weight)
    finally:
        g.reset()

    # Negative boundary checks: reject before mutating target buffers.
    fw_f, bw_f = MoeEpNvfp4ForwardWeights.from_master_2d(w1_a, w2_a, fused_forward=True)
    fw_l, bw_l = MoeEpNvfp4ForwardWeights.from_master_2d(w1_a, w2_a, fused_forward=False)
    fw_float, bw_float = MoeEpNvfp4ForwardWeights.from_master_2d(w1_a, w2_a, w1_norm=2.0, w2_norm=3.0, fused_forward=True)
    snap_fc1 = fw_f.fc1_weight.clone()

    with pytest.raises(TypeError, match="2-tuple"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=fw_f)
    with pytest.raises(TypeError, match="MoeEpNvfp4FusedForwardWeights"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(fw_l, bw_f))
    with pytest.raises(TypeError, match="MoeEpNvfp4BackwardWeights"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(fw_f, fw_f))
    with pytest.raises(ValueError, match="scales_swizzled"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(fw_f, bw_l))
    with pytest.raises(ValueError, match="shape"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b[:2].contiguous(), w2_b[:2].contiguous(), fused_forward=True, out=(fw_f, bw_f))
    with pytest.raises(ValueError, match="Tensor out"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(fw_float, bw_float))
    with pytest.raises(ValueError, match="frozen float"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, w1_norm=4.0, w2_norm=3.0, fused_forward=True, out=(fw_float, bw_float))
    # Explicit matching float norms succeed in place.
    MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, w1_norm=2.0, w2_norm=3.0, fused_forward=True, out=(fw_float, bw_float))
    # An inference tensor in a later slot must be rejected before any earlier copy.
    with torch.inference_mode():
        inference_alpha = fw_f.fc2_alpha.clone()
    mixed_fw = replace(fw_f, fc2_alpha=inference_alpha)
    with pytest.raises(RuntimeError, match="inference"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(mixed_fw, bw_f))
    assert torch.equal(fw_f.fc1_weight, snap_fc1)
    with torch.inference_mode():
        assert MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_a, w2_a, out=mixed_fw) is mixed_fw
    assert torch.equal(inference_alpha, fw_f.fc2_alpha)

    # Reject internal aliasing among writable out tensors.
    aliased_fw = replace(fw_f, fc2_alpha=fw_f.fc31_alpha)
    with pytest.raises(ValueError, match="overlap|alias"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(aliased_fw, bw_f))
    # Reject input-to-output aliasing and non-contiguous out buffers.
    noncontig_fc1_norm = torch.ones((2 * e,), device=dev, dtype=torch.float32)[::2]
    noncontig_fw = replace(fw_f, fc1_norm_const=noncontig_fc1_norm)
    with pytest.raises(ValueError, match="contiguous"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fused_forward=True, out=(noncontig_fw, bw_f))
    aliased_in = torch.empty((e, 2 * i, h), device=dev, dtype=torch.bfloat16)
    aliased_full = aliased_in.view(torch.uint8).view(-1)[: fw_f.fc1_weight.numel()].view(fw_f.fc1_weight.shape)
    aliased_overlap_fw = replace(fw_f, fc1_weight=aliased_full)
    with pytest.raises(ValueError, match="overlap|alias"):
        MoeEpNvfp4ForwardWeights.from_master_2d(aliased_in, w2_b, fused_forward=True, out=(aliased_overlap_fw, bw_f))
    # Reordering forces a stack. The original expert still aliases the output.
    reordered = list(reversed(aliased_in.unbind()))
    with pytest.raises(ValueError, match="alias"):
        MoeEpNvfp4ForwardWeights.from_master_2d(reordered, w2_b, fused_forward=True, out=(aliased_overlap_fw, bw_f))
    with pytest.raises(ValueError, match="alias"):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(reordered, w2_b, out=aliased_overlap_fw)
    # Reject non-contiguous view sharing data_ptr() with out.fc1_norm_const (same_slot requires contiguity).
    expanded_norm = fw_f.fc1_norm_const[:1].expand(e)
    with pytest.raises(ValueError, match="overlap|alias"):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_b, w2_b, fc1_norm_const=expanded_norm, fused_forward=True, out=(fw_f, bw_f))
    assert torch.equal(fw_f.fc1_weight, snap_fc1)


def test_nvfp4_megamoe_multilayer_eager_graph_cache_and_inplace_repack():
    """Shared MoeEp across 48 layers caches all per-layer graphs with zero evictions and zero steady-state recaptures."""
    _require_sm100()
    torch.manual_seed(113)
    num_layers = 48
    t, e, h, i, k = 256, 4, 256, 256, 2
    dev = torch.device("cuda")
    x = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    dy = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device=dev)[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1).contiguous()

    masters = [
        (
            (torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.1).contiguous(),
            (torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.1).contiguous(),
        )
        for _ in range(num_layers)
    ]
    layer_weights = [MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True) for w1, w2 in masters]
    layer_grads = [
        (torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev), torch.empty((e, h, i), dtype=torch.float32, device=dev)) for _ in range(num_layers)
    ]

    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t, physical_recv_pool_rows=8192),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            nvfp4_fused_forward=True,
            stochastic_rounding=False,
            rht_wgrad=False,
            recompute_fc1=True,
        ),
        validation_mode="trusted",
    )
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        state = op._training_state
        assert state.windowed_wgrad is True

        # Step 1: warm up all 48 layers in both overwrite (mb0) and accumulate (mb1) modes.
        for accum in (False, True):
            for l in range(num_layers):
                fw, bw = layer_weights[l]
                dw1, dw2 = layer_grads[l]
                op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
                op.training_backward(
                    dy,
                    topk_idx,
                    topk_weights,
                    weights=bw,
                    forward_record=rec,
                    out=bout,
                    dw1=dw1,
                    dw2=dw2,
                    accumulate_wgrad=accum,
                    forward_weights=fw,
                )
        assert state._eager_direct_evictions == 0
        assert state._eager_dw_evictions == 0
        assert len(state.eager_wgrad_graphs) == 2 * num_layers

        # Simulate optimizer step: update master weights and repack in place.
        for l in range(num_layers):
            masters[l][0].mul_(0.99)
            masters[l][1].mul_(0.99)
            MoeEpNvfp4ForwardWeights.from_master_2d(masters[l][0], masters[l][1], fused_forward=True, out=layer_weights[l])

        # Step 2: steady-state replay must instantiate ZERO new CUDA graphs.
        captures = 0
        orig_capture_begin = torch.cuda.CUDAGraph.capture_begin

        def _counting_capture_begin(self_g, *args, **kwargs):
            nonlocal captures
            captures += 1
            return orig_capture_begin(self_g, *args, **kwargs)

        torch.cuda.CUDAGraph.capture_begin = _counting_capture_begin
        try:
            for accum in (False, True):
                for l in range(num_layers):
                    fw, bw = layer_weights[l]
                    dw1, dw2 = layer_grads[l]
                    op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
                    dx_l, dp_l, _ = op.training_backward(
                        dy,
                        topk_idx,
                        topk_weights,
                        weights=bw,
                        forward_record=rec,
                        out=bout,
                        dw1=dw1,
                        dw2=dw2,
                        accumulate_wgrad=accum,
                        forward_weights=fw,
                    )
                    if l == num_layers - 1 and not accum:
                        snap_last = (dx_l.clone(), dp_l.clone(), dw1.clone(), dw2.clone())
        finally:
            torch.cuda.CUDAGraph.capture_begin = orig_capture_begin

        assert captures == 0, f"expected 0 steady-state graph captures across {num_layers} layers, got {captures}"
        assert state._eager_direct_evictions == 0
        assert state._eager_dw_evictions == 0

        # Verify updated in-place weights produced exact results matching freshly packed weights.
        fresh_fw, fresh_bw = MoeEpNvfp4ForwardWeights.from_master_2d(masters[-1][0], masters[-1][1], fused_forward=True)
        fresh_dw1 = torch.empty_like(layer_grads[-1][0])
        fresh_dw2 = torch.empty_like(layer_grads[-1][1])
        op.training_forward(x, topk_idx, topk_weights, weights=fresh_fw, out=rec)
        fresh_dx, fresh_dp, _ = op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=fresh_bw,
            forward_record=rec,
            out=bout,
            dw1=fresh_dw1,
            dw2=fresh_dw2,
            accumulate_wgrad=False,
            forward_weights=fresh_fw,
        )
        assert torch.equal(snap_last[0], fresh_dx)
        assert torch.equal(snap_last[1], fresh_dp)
        assert torch.equal(snap_last[2], fresh_dw1)
        assert torch.equal(snap_last[3], fresh_dw2)

        # Rotate live weight packs over stable gradient pairs. Together with the 96
        # warm entries this exceeds 256 main keys, while all WGrad keys still fit.
        for shift in range(1, 5):
            for layer, (dw1, dw2) in enumerate(layer_grads):
                fw, bw = layer_weights[(layer + shift) % num_layers]
                op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw)
        assert state._eager_direct_evictions >= 4
        assert len(state.eager_wgrad_graphs) == 2 * num_layers + 1
        assert state._eager_dw_evictions == 0
        assert state._fixed_dw is None

    # Also verify multi-layer deferred WGrad (dw1=None, dw2=None + training_wgrad) across 16 layers
    # does not trigger per-dw direct-weight eviction or steady-state recaptures.
    def_layers = 16
    with MoeEp(cfg) as def_op:
        reqs = def_op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        state = def_op._training_state
        assert state.windowed_wgrad is True
        for l in range(def_layers):
            fw, bw = layer_weights[l]
            dw1, dw2 = layer_grads[l]
            def_op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
            _, _, ops = def_op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, forward_weights=fw)
            def_op.training_wgrad(ops, dw1=dw1, dw2=dw2, accumulate=False)
        assert state._eager_direct_evictions == 0
        assert state._eager_dw_evictions == 0

        captures = 0
        orig_capture_begin = torch.cuda.CUDAGraph.capture_begin

        def _counting_def_capture_begin(self_g, *args, **kwargs):
            nonlocal captures
            captures += 1
            return orig_capture_begin(self_g, *args, **kwargs)

        torch.cuda.CUDAGraph.capture_begin = _counting_def_capture_begin
        try:
            for l in range(def_layers):
                fw, bw = layer_weights[l]
                dw1, dw2 = layer_grads[l]
                def_op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
                _, _, ops = def_op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, forward_weights=fw)
                def_op.training_wgrad(ops, dw1=dw1, dw2=dw2, accumulate=False)
        finally:
            torch.cuda.CUDAGraph.capture_begin = orig_capture_begin
        assert captures == 0, f"expected 0 steady-state deferred-WGrad captures across {def_layers} layers, got {captures}"
        assert state._eager_direct_evictions == 0
        assert state._eager_dw_evictions == 0


def test_nvfp4_megamoe_fixed_dw_fallback_and_deferred_wgrad():
    """Ephemeral dw1/dw2 allocations fall back to fixed staging with bitwise parity and bounded captures."""
    _require_sm100()
    torch.manual_seed(127)
    t, e, h, i, k = 256, 4, 256, 256, 2
    dev = torch.device("cuda")
    x = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    dy = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device=dev)[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t, physical_recv_pool_rows=8192),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            nvfp4_fused_forward=True,
            stochastic_rounding=False,
            rht_wgrad=False,
            recompute_fc1=True,
        ),
        validation_mode="trusted",
    )
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        state = op._training_state
        assert state.windowed_wgrad is True
        state._eager_graph_limit = 4

        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        # Direct references for overwrite and accumulate.
        init_dw1 = torch.randn((e, 2 * i, h), dtype=torch.float32, device=dev) * 0.2
        init_dw2 = torch.randn((e, h, i), dtype=torch.float32, device=dev) * 0.2
        ref_dw1_ov = torch.empty_like(init_dw1)
        ref_dw2_ov = torch.empty_like(init_dw2)
        ref_dx, ref_dp, wgrad_ops = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=ref_dw1_ov, dw2=ref_dw2_ov, forward_weights=fw
        )
        ref_dx, ref_dp = ref_dx.clone(), ref_dp.clone()
        ref_dw1_acc = init_dw1.clone()
        ref_dw2_acc = init_dw2.clone()
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=bout,
            dw1=ref_dw1_acc,
            dw2=ref_dw2_acc,
            accumulate_wgrad=True,
            forward_weights=fw,
        )

        # Pass fresh live dw buffers until fixed_dw fallback activates.
        live_dws = [(torch.empty_like(init_dw1), torch.empty_like(init_dw2)) for _ in range(10)]
        # A warmup under inference mode must not make the plan's buffers read-only
        # for subsequent accumulation outside that mode.
        with torch.inference_mode():
            for dw1_tmp, dw2_tmp in live_dws:
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1_tmp, dw2=dw2_tmp, forward_weights=fw)
            inference_dw2 = torch.empty_like(init_dw2)
        assert state._eager_dw_evictions >= 4
        assert state._fixed_dw is not None

        # Warm up fixed_dw overwrite + accumulate + deferred paths, then verify zero new captures and bitwise parity.
        warm_dw1_acc, warm_dw2_acc = init_dw1.clone(), init_dw2.clone()
        op.training_backward(
            dy,
            topk_idx,
            topk_weights,
            weights=bw,
            forward_record=rec,
            out=bout,
            dw1=warm_dw1_acc,
            dw2=warm_dw2_acc,
            accumulate_wgrad=True,
            forward_weights=fw,
        )
        assert torch.equal(warm_dw1_acc, ref_dw1_acc)
        assert torch.equal(warm_dw2_acc, ref_dw2_acc)

        def_ov_1, def_ov_2 = torch.empty_like(init_dw1), torch.empty_like(init_dw2)
        op.training_wgrad(wgrad_ops, dw1=def_ov_1, dw2=def_ov_2, accumulate=False)
        def_acc_1, def_acc_2 = init_dw1.clone(), init_dw2.clone()
        op.training_wgrad(wgrad_ops, dw1=def_acc_1, dw2=def_acc_2, accumulate=True)
        assert torch.equal(def_ov_1, ref_dw1_ov)
        assert torch.equal(def_ov_2, ref_dw2_ov)
        assert torch.equal(def_acc_1, ref_dw1_acc)
        assert torch.equal(def_acc_2, ref_dw2_acc)

        # Check both targets before copying either staged gradient back.
        untouched = init_dw1.clone()
        with pytest.raises(RuntimeError, match="inference"):
            op.training_wgrad(wgrad_ops, dw1=untouched, dw2=inference_dw2, accumulate=False)
        assert torch.equal(untouched, init_dw1)

        # Further ephemeral dw buffers must trigger ZERO graph captures and remain bitwise identical.
        captures = 0
        orig_capture_begin = torch.cuda.CUDAGraph.capture_begin

        def _counting_capture_begin(self_g, *args, **kwargs):
            nonlocal captures
            captures += 1
            return orig_capture_begin(self_g, *args, **kwargs)

        torch.cuda.CUDAGraph.capture_begin = _counting_capture_begin
        try:
            for _ in range(3):
                e_dw1, e_dw2 = torch.empty_like(init_dw1), torch.empty_like(init_dw2)
                e_dx, e_dp, _ = op.training_backward(
                    dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=e_dw1, dw2=e_dw2, forward_weights=fw
                )
                assert torch.equal(e_dx, ref_dx)
                assert torch.equal(e_dp, ref_dp)
                assert torch.equal(e_dw1, ref_dw1_ov)
                assert torch.equal(e_dw2, ref_dw2_ov)

                a_dw1, a_dw2 = init_dw1.clone(), init_dw2.clone()
                op.training_backward(
                    dy,
                    topk_idx,
                    topk_weights,
                    weights=bw,
                    forward_record=rec,
                    out=bout,
                    dw1=a_dw1,
                    dw2=a_dw2,
                    accumulate_wgrad=True,
                    forward_weights=fw,
                )
                assert torch.equal(a_dw1, ref_dw1_acc)
                assert torch.equal(a_dw2, ref_dw2_acc)

                d_dw1, d_dw2 = init_dw1.clone(), init_dw2.clone()
                op.training_wgrad(wgrad_ops, dw1=d_dw1, dw2=d_dw2, accumulate=True)
                assert torch.equal(d_dw1, ref_dw1_acc)
                assert torch.equal(d_dw2, ref_dw2_acc)
        finally:
            torch.cuda.CUDAGraph.capture_begin = orig_capture_begin

        assert captures == 0, f"expected 0 captures after fixed_dw fallback activated, got {captures}"

    # Verify skewed multi-window tail routing (_has_tail=True, _single_window=False) under use_fixed_dw=True.
    ts, es, hs, is_, ks = 4096, 32, 256, 256, 2
    skew_cfg = _make_cfg(t=ts, e=es, h=hs, i=is_, k=ks, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=True, validation_mode="trusted")
    xs = (torch.randn((ts, hs), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    dys = (torch.randn((ts, hs), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    skew_idx = torch.zeros((ts, ks), device=dev, dtype=torch.int32)
    skew_idx[:, 0] = 29
    skew_idx[:, 1] = 30
    for tok in range(29):
        skew_idx[tok, 1] = tok
    skew_w = torch.softmax(torch.randn((ts, ks), device=dev, dtype=torch.float32), dim=-1).contiguous()
    w1s = (torch.randn((es, 2 * is_, hs), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    w2s = (torch.randn((es, hs, is_), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    fws, bws = MoeEpNvfp4ForwardWeights.from_master_2d(w1s, w2s, fused_forward=True)
    with MoeEp(skew_cfg) as skew_op:
        reqs = skew_op.prepare_training(device="cuda")
        rec_s = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout_s = MoeEpTrainingBackwardOutputs(
            grad_activation=torch.empty(reqs["grad_activation"][0], dtype=reqs["grad_activation"][2], device=dev),
            dprob=torch.empty(reqs["dprob"][0], dtype=reqs["dprob"][2], device=dev),
        )
        s_state = skew_op._training_state
        assert s_state.windowed_wgrad is True
        skew_op.training_forward(xs, skew_idx, skew_w, weights=fws, out=rec_s)
        assert int(rec_s.expert_offsets[-1].item()) // 256 > s_state.window
        base_dw1 = torch.randn((es, 2 * is_, hs), dtype=torch.float32, device=dev) * 0.1
        base_dw2 = torch.randn((es, hs, is_), dtype=torch.float32, device=dev) * 0.1
        ref_s_ov1, ref_s_ov2 = torch.empty_like(base_dw1), torch.empty_like(base_dw2)
        skew_op.training_backward(dys, skew_idx, skew_w, weights=bws, forward_record=rec_s, out=bout_s, dw1=ref_s_ov1, dw2=ref_s_ov2, forward_weights=fws)
        ref_s_acc1, ref_s_acc2 = base_dw1.clone(), base_dw2.clone()
        skew_op.training_backward(
            dys, skew_idx, skew_w, weights=bws, forward_record=rec_s, out=bout_s, dw1=ref_s_acc1, dw2=ref_s_acc2, accumulate_wgrad=True, forward_weights=fws
        )
        # Force fixed_dw fallback and check skewed multi-window overwrite + accumulate match bitwise.
        s_state._eager_dw_evictions = 4
        fix_s_ov1, fix_s_ov2 = torch.empty_like(base_dw1), torch.empty_like(base_dw2)
        skew_op.training_backward(dys, skew_idx, skew_w, weights=bws, forward_record=rec_s, out=bout_s, dw1=fix_s_ov1, dw2=fix_s_ov2, forward_weights=fws)
        fix_s_acc1, fix_s_acc2 = base_dw1.clone(), base_dw2.clone()
        skew_op.training_backward(
            dys, skew_idx, skew_w, weights=bws, forward_record=rec_s, out=bout_s, dw1=fix_s_acc1, dw2=fix_s_acc2, accumulate_wgrad=True, forward_weights=fws
        )
        assert s_state._fixed_dw is not None
        assert torch.equal(fix_s_ov1, ref_s_ov1)
        assert torch.equal(fix_s_ov2, ref_s_ov2)
        assert torch.equal(fix_s_acc1, ref_s_acc1)
        assert torch.equal(fix_s_acc2, ref_s_acc2)


def test_nvfp4_auto_backward_norms_precision_and_zero_sync():
    """Auto backward norms (None) prevent FP8 scale underflow on tiny gradients with zero recaptures and zero sync."""
    _require_sm100()
    torch.manual_seed(211)
    t, e, h, i, k = 64, 4, 256, 256, 2
    dev = torch.device("cuda")
    x = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    w2 = (torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device=dev)[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1).contiguous()
    dy_tiny = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 1e-4).contiguous()

    in_norm = torch.tensor([2688.0 / max(x.abs().max().item(), 1e-6)], device=dev, dtype=torch.float32)
    fc1_norm = torch.full((e,), 2688.0 / 2.0, device=dev, dtype=torch.float32)
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, input_norm=in_norm, fc1_norm_const=fc1_norm, fused_forward=True)

    _, dx_ref, dw1_ref, dw2_ref, dp_ref = _ref_moe_swiglu_autograd(x, w1, w2, topk_idx, topk_weights, dy_tiny)

    def _cos(a, b):
        return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()

    # Static 1.0 norms underflow FP8 E4M3 block scales on |dy| ~ 1e-4.
    base_static = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=True, recompute_fc1=True, validation_mode="trusted")
    static_cfg = replace(
        base_static,
        data_path=replace(
            base_static.data_path,
            input_norm="weights",
            fc1_norm="weights",
            dy_norm=1.0,
            dgu_norm=1.0,
            x_wgrad_norm=1.0,
            a_wgrad_norm=1.0,
        ),
    )
    with MoeEp(static_cfg) as static_op:
        reqs = static_op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        dw1_s = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_s = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        static_op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        dx_s, dp_s, _ = static_op.training_backward(
            dy_tiny, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1_s, dw2=dw2_s, forward_weights=fw
        )
        assert dx_s.abs().max().item() == 0.0 or _cos(dx_s, dx_ref) < 0.5

    # Auto (None) backward norms recover full NVFP4 precision across tiny and large gradients.
    auto_cfg = replace(
        static_cfg,
        data_path=replace(static_cfg.data_path, dy_norm=None, dgu_norm=None, x_wgrad_norm=None, a_wgrad_norm=None),
    )
    with MoeEp(auto_cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2 = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        dx, dp, _ = op.training_backward(dy_tiny, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw)
        assert _cos(dx, dx_ref) > 0.94
        assert _cos(dp, dp_ref) > 0.94
        assert _cos(dw1, dw1_ref) > 0.94
        assert _cos(dw2, dw2_ref) > 0.94

        allocated = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
        op._training_state._update_auto_backward_norms(rec, bw)
        assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocated

        # Varying dy across 4 orders of magnitude must trigger 0 graph captures and 0 host syncs.
        captures = 0
        orig_cb = torch.cuda.CUDAGraph.capture_begin

        def _count_cb(self_g, *args, **kwargs):
            nonlocal captures
            captures += 1
            return orig_cb(self_g, *args, **kwargs)

        torch.cuda.synchronize()
        torch.cuda.CUDAGraph.capture_begin = _count_cb
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            scores = {}
            for scale in (1e-4, 1e-3, 1e-2, 1.0):
                dy_scaled = (dy_tiny * (scale / 1e-4)).contiguous()
                dx_i, dp_i, _ = op.training_backward(
                    dy_scaled, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw
                )
                for name, actual, ref in (("dx", dx_i, dx_ref), ("dprob", dp_i, dp_ref), ("dw1", dw1, dw1_ref), ("dw2", dw2, dw2_ref)):
                    scores[scale, name] = F.cosine_similarity(actual.float().flatten(), ref.flatten(), dim=0)
            # Zero gradient must remain finite and exact zero.
            dy_zero = torch.zeros_like(dy_tiny)
            dx_z, dp_z, _ = op.training_backward(
                dy_zero, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw
            )
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
            torch.cuda.CUDAGraph.capture_begin = orig_cb

        assert captures == 0
        for case, score in scores.items():
            assert score.item() > 0.94, case
        assert torch.equal(dx_z, torch.zeros_like(dx_z))
        assert torch.equal(dp_z, torch.zeros_like(dp_z))
        assert torch.equal(dw1, torch.zeros_like(dw1))
        assert torch.equal(dw2, torch.zeros_like(dw2))

        # CUDA Graph capture & replay with auto norms must succeed and track updated dy scale.
        dy_buf = dy_tiny.clone()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        try:
            with torch.cuda.graph(g):
                dx_g, dp_g, _ = op.training_backward(
                    dy_buf, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1, dw2=dw2, forward_weights=fw
                )
            dy_buf.copy_(dy_tiny * 100.0)
            g.replay()
            torch.cuda.synchronize()
            assert _cos(dx_g, dx_ref * 100.0) > 0.94
            assert _cos(dw1, dw1_ref * 100.0) > 0.94
            assert abs(dx_g.abs().mean().item() / (dx_ref.abs().mean().item() * 100.0) - 1.0) < 0.15
        finally:
            g.reset()


@pytest.mark.parametrize("dy_only", [False, True], ids=["all_auto", "dy_only"])
def test_nvfp4_auto_backward_norms_deferred_wgrad_parity_and_contracts(dy_only):
    """Auto norms match equivalent static config bitwise, preserve deferred WGrad bundles, and reject bad configs/operands."""
    _require_sm100()
    torch.manual_seed(223)
    t, e, h, i, k = 64, 4, 256, 256, 2
    dev = torch.device("cuda")
    x = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    w2 = (torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device=dev)[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1).contiguous()
    dy_a = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 1e-4).contiguous()
    dy_b = (torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 1.0).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)

    # MXFP8 must reject *_norm=None.
    for field_name in ("dy_norm", "dgu_norm", "x_wgrad_norm", "a_wgrad_norm"):
        with pytest.raises(ValueError, match="compute_format=MoeFormat.NVFP4"):
            MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8, **{field_name: None})

    base_cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=True)
    base_cfg = replace(base_cfg, data_path=replace(base_cfg.data_path, input_norm="weights", fc1_norm="weights"))
    auto_cfg = replace(
        base_cfg,
        data_path=(
            replace(
                base_cfg.data_path,
                dy_norm=None,
                dgu_norm=1.0,
                x_wgrad_norm=1.0,
                a_wgrad_norm=1.0,
            )
            if dy_only
            else replace(
                base_cfg.data_path,
                dy_norm=None,
                dgu_norm=None,
                x_wgrad_norm=None,
                a_wgrad_norm=None,
            )
        ),
    )

    with MoeEp(auto_cfg) as op:
        reqs = op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout_a = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        bout_b = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)

        # Inline reference for dy_a and dy_b.
        dw1_in_a = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_in_a = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        dx_a, dp_a, ops_a = op.training_backward(
            dy_a, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout_a, dw1=dw1_in_a, dw2=dw2_in_a, forward_weights=fw
        )
        dx_a, dp_a = dx_a.clone(), dp_a.clone()
        if dy_only:
            assert ops_a.encoding_norms[:3] == (1.0, 1.0, 1.0)
        assert isinstance(ops_a.encoding_norms[3], torch.Tensor)
        snap_norms_a = tuple(float(norm) for norm in ops_a.encoding_norms)

        dw1_in_b = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_in_b = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        _, _, ops_b = op.training_backward(
            dy_b, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout_b, dw1=dw1_in_b, dw2=dw2_in_b, forward_weights=fw
        )

        # Interleaved deferred WGrad: ops_a runs AFTER ops_b mutated plan norm slots and must match inline bitwise.
        dw1_def_a = torch.empty_like(dw1_in_a)
        dw2_def_a = torch.empty_like(dw2_in_a)
        dw1_def_b = torch.empty_like(dw1_in_b)
        dw2_def_b = torch.empty_like(dw2_in_b)
        op.training_wgrad(ops_a, dw1=dw1_def_a, dw2=dw2_def_a, accumulate=False)
        op.training_wgrad(ops_b, dw1=dw1_def_b, dw2=dw2_def_b, accumulate=False)
        assert torch.equal(dw1_def_a, dw1_in_a)
        assert torch.equal(dw2_def_a, dw2_in_a)
        assert torch.equal(dw1_def_b, dw1_in_b)
        assert torch.equal(dw2_def_b, dw2_in_b)

        # Reject invalid encoding_norms on deferred WGrad bundle.
        with pytest.raises(ValueError, match="encoding_norms"):
            op.training_wgrad(replace(ops_a, encoding_norms=(1.0, 1.0, 1.0, 1.0)), dw1=dw1_def_a, dw2=dw2_def_a)
        bad_cpu = (*ops_a.encoding_norms[:3], ops_a.encoding_norms[3].cpu())
        with pytest.raises(ValueError, match="encoding_norms"):
            op.training_wgrad(replace(ops_a, encoding_norms=bad_cpu), dw1=dw1_def_a, dw2=dw2_def_a)
        aliased_norm = (*ops_a.encoding_norms[:3], dw1_def_a.view(-1)[:1])
        with pytest.raises(ValueError, match="overlap|alias"):
            op.training_wgrad(replace(ops_a, encoding_norms=aliased_norm), dw1=dw1_def_a, dw2=dw2_def_a)

        # Verify out=MoeEpTrainingWgradOutputs works for both WEIGHT_ROW_MAJOR and GEMM_ROW_MAJOR
        # and rejects encoding_norms aliasing staged out buffers.
        wrm_fc1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        wrm_fc2 = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        op.training_wgrad(ops_a, out=MoeEpTrainingWgradOutputs(wrm_fc1.transpose(1, 2), wrm_fc2.transpose(1, 2)), accumulate=False)
        assert torch.equal(wrm_fc1, dw1_in_a)
        assert torch.equal(wrm_fc2, dw2_in_a)

        grm_out = MoeEpTrainingWgradOutputs(
            torch.empty((e, h, 2 * i), dtype=torch.float32, device=dev),
            torch.empty((e, i, h), dtype=torch.float32, device=dev),
        )
        op.training_wgrad(ops_a, out=grm_out, accumulate=False)
        assert torch.equal(grm_out.fc1.transpose(1, 2), dw1_in_a)
        assert torch.equal(grm_out.fc2.transpose(1, 2), dw2_in_a)
        aliased_grm = (*ops_a.encoding_norms[:3], grm_out.fc1.view(-1)[:1])
        with pytest.raises(ValueError, match="overlap|alias"):
            op.training_wgrad(replace(ops_a, encoding_norms=aliased_grm), out=grm_out)

    # Static config initialized with the exact auto-computed floats must match auto mode bitwise.
    static_match_cfg = replace(
        base_cfg,
        data_path=replace(
            base_cfg.data_path,
            x_wgrad_norm=snap_norms_a[0],
            dgu_norm=snap_norms_a[1],
            a_wgrad_norm=snap_norms_a[2],
            dy_norm=snap_norms_a[3],
        ),
    )
    with MoeEp(static_match_cfg) as static_op:
        reqs = static_op.prepare_training(device="cuda")
        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
        bout = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
        dw1_m = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_m = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        static_op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        dx_m, dp_m, _ = static_op.training_backward(
            dy_a, topk_idx, topk_weights, weights=bw, forward_record=rec, out=bout, dw1=dw1_m, dw2=dw2_m, forward_weights=fw
        )
        assert torch.equal(dx_m, dx_a)
        assert torch.equal(dp_m, dp_a)
        assert torch.equal(dw1_m, dw1_in_a)
        assert torch.equal(dw2_m, dw2_in_a)


def _auto_dy_ep8_worker(rank, init_file, fused_fwd, dy_only):
    from datetime import timedelta
    from unittest.mock import patch

    from cutlass import cute
    from determinism_utils import assert_replays
    import torch.distributed as dist

    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=8, timeout=timedelta(seconds=240))
    try:
        torch.manual_seed(231)
        t, e, h, i, k = 64, 4, 256, 256, 2
        cfg = _make_cfg(e=8 * e, fused_fwd=fused_fwd, validation_mode="trusted")
        cfg = replace(cfg, parallel=MoeEpParallelConfig(ep_group=dist.group.WORLD, max_tokens_per_rank=t))
        if dy_only:
            path = replace(cfg.data_path, input_norm="weights", fc1_norm="weights", dy_norm=None, dgu_norm=1.0, x_wgrad_norm=1.0, a_wgrad_norm=1.0)
            cfg = replace(cfg, data_path=path)
        # Rank 0 owns the experts receiving rank 1's gradients but has no local tokens.
        n = (0, t, 1, 17, 31, 32, 63, t)[rank]
        x = torch.randn((n, h), device=dev, dtype=torch.bfloat16) * 0.5
        w1 = torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.05
        fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=fused_fwd)
        ids = torch.arange(n * k, dtype=torch.int32, device=dev).reshape(n, k) % e + ((rank - 1) % 8) * e
        prob = torch.full((n, k), 0.5, device=dev)
        # The larger negative peer distinguishes max(abs(dy)) from a sum or a signed maximum.
        dy = torch.full_like(x, {1: 2**-14, 7: -(2**-13)}.get(rank, 0.0))
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device=dev)
            rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
            out = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, dev)
            dw1 = torch.empty_like(w1, dtype=torch.float32)
            dw2 = torch.empty_like(w2, dtype=torch.float32)
            op.training_forward(x, ids, prob, weights=fw, out=rec)

            def backward():
                return op.training_backward(dy, ids, prob, weights=bw, forward_record=rec, out=out, dw1=dw1, dw2=dw2)

            # Capture the first backward before an eager call can initialize collectives.
            graph = torch.cuda.CUDAGraph()
            try:
                with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce, patch.object(cute, "compile", wraps=cute.compile) as compile_kernel:
                    with torch.cuda.graph(graph):
                        sync_mode = torch.cuda.get_sync_debug_mode()
                        try:
                            torch.cuda.set_sync_debug_mode("error")
                            replay_dx, replay_dp, replay = backward()
                        finally:
                            torch.cuda.set_sync_debug_mode(sync_mode)
                    _, dp, operands = backward()
                    eager_dw2, eager_dp = dw2.clone(), dp.clone()
                    dy.mul_(2)
                    dw2.fill_(float("nan"))

                    def replay_backward():
                        graph.replay()
                        return dict(dx=replay_dx, dp=replay_dp, dw1=dw1, dw2=dw2, dy_norm=replay.encoding_norms[3])

                    doubled = assert_replays(replay_backward)
                    dy.zero_()
                    graph.replay()
                    torch.cuda.synchronize()
                    reduce.assert_not_called()
                    compile_kernel.assert_not_called()
                assert operands.encoding_norms[3].item() == 672.0 * 2**13
                assert doubled["dy_norm"].item() == 672.0 * 2**12
                assert replay.encoding_norms[3].item() == 1.0
                assert torch.count_nonzero(dw2).item() == 0
                if rank == 0:
                    assert torch.count_nonzero(eager_dw2).item() > 0
                if rank == 1:
                    assert torch.count_nonzero(eager_dp).item() > 0
                torch.testing.assert_close(doubled["dw2"], 2 * eager_dw2, rtol=1e-5, atol=0)
                torch.testing.assert_close(doubled["dp"], 2 * eager_dp, rtol=1e-5, atol=0)
            finally:
                graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("fused_fwd,dy_only", [(True, True), (False, True), (False, False)], ids=["fused", "logical", "logical-current"])
def test_nvfp4_auto_dy_ep8(tmp_path, monkeypatch, fused_fwd, dy_only):
    """Remote experts must scale received gradients even when local dy is zero."""
    from moe_ep.moe_ep_test_support import _join_spawned_with_deadline

    _require_sm100()
    if torch.cuda.device_count() < 8 or not torch.distributed.is_nccl_available():
        pytest.skip("EP8 requires eight GPUs and NCCL")
    if not all(torch.cuda.can_device_access_peer(i, j) for i in range(8) for j in range(8) if i != j):
        pytest.skip("EP8 requires peer access across all eight GPUs")
    monkeypatch.setenv("NVIDIA_IMEX_CHANNELS", "0")
    workers = torch.multiprocessing.spawn(_auto_dy_ep8_worker, args=(str(tmp_path / "init"), fused_fwd, dy_only), nprocs=8, join=False)
    _join_spawned_with_deadline(workers, timeout_seconds=360, what="NVFP4 automatic dy scaling")


@pytest.mark.parametrize("recompute_fc1", [False, True])
def test_nvfp4_megamoe_public_output_allocators_and_optional_backward_out(recompute_fc1):
    """Verify public forward/backward output allocators and optional NVFP4 training_backward(out=None)."""
    _require_sm100()
    from determinism_utils import assert_bitwise, snapshot

    torch.manual_seed(101 + int(recompute_fc1))
    t, e, h, i, k = 32, 4, 256, 256, 2
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5
    dy = torch.randn((t, h), device=dev, dtype=torch.bfloat16) * 0.5
    w1 = torch.randn((e, 2 * i, h), device=dev, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((e, h, i), device=dev, dtype=torch.bfloat16) * 0.1
    topk_idx = torch.stack([torch.randperm(e, device=dev)[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn((t, k), device=dev, dtype=torch.float32), dim=-1).contiguous()
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    fw_kw = {"forward_weights": fw} if recompute_fc1 else {}

    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, fused_fwd=True, sr=False, rht_wgrad=False, recompute_fc1=recompute_fc1)
    op = MoeEp(cfg)
    with pytest.raises(RuntimeError, match="prepare_training"):
        op.alloc_training_forward_outputs()
    with pytest.raises(RuntimeError, match="prepare_training"):
        op.alloc_training_backward_outputs()

    try:
        reqs = op.prepare_training(device="cuda")
        with pytest.raises(TypeError, match="inline_wgrad must be a bool"):
            op.alloc_training_backward_outputs(inline_wgrad=1)

        rec = op.alloc_training_forward_outputs()
        for f in fields(MoeEpTrainingForwardOutputs):
            val = getattr(rec, f.name)
            if f.name in reqs:
                shape, stride, dtype, align = reqs[f.name]
                assert isinstance(val, torch.Tensor)
                assert tuple(val.shape) == shape and tuple(val.stride()) == stride and val.dtype is dtype
                assert val.device == dev and val.data_ptr() % align == 0
            else:
                assert val is None
        if recompute_fc1:
            assert rec.fc1_preact is None and rec.saved_a is None and rec.saved_sfa is None

        full_bout = op.alloc_training_backward_outputs()
        for f in fields(MoeEpTrainingBackwardOutputs):
            val = getattr(full_bout, f.name)
            shape, stride, dtype, align = reqs[f.name]
            assert isinstance(val, torch.Tensor)
            assert tuple(val.shape) == shape and tuple(val.stride()) == stride and val.dtype is dtype
            assert val.device == dev and val.data_ptr() % align == 0

        min_bout = op.alloc_training_backward_outputs(inline_wgrad=True)
        assert min_bout.grad_activation is not None and min_bout.dprob is not None
        for f in fields(MoeEpTrainingBackwardOutputs):
            if f.name not in ("grad_activation", "dprob"):
                assert getattr(min_bout, f.name) is None

        y = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=rec)
        assert y.shape == (t, h) and torch.isfinite(y).all()

        # Deferred WGrad: explicit allocator vs out=None auto-allocation must match bitwise.
        dx_exp, dp_exp, ops_exp = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=full_bout, **fw_kw)
        dw1_exp = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_exp = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        op.training_wgrad(ops_exp, dw1=dw1_exp, dw2=dw2_exp)
        ref_deferred = snapshot(dict(dx=dx_exp, dp=dp_exp, dw1=dw1_exp, dw2=dw2_exp))

        dx_auto, dp_auto, ops_auto = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=None, **fw_kw)
        assert ops_auto is not None
        dw1_auto = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_auto = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        op.training_wgrad(ops_auto, dw1=dw1_auto, dw2=dw2_auto)
        assert_bitwise(dict(dx=dx_auto, dp=dp_auto, dw1=dw1_auto, dw2=dw2_auto), ref_deferred)

        # Inline WGrad: explicit minimal allocator vs out=None auto-allocation must match bitwise.
        dw1_min = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_min = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        dx_min, dp_min, ops_min = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, out=min_bout, dw1=dw1_min, dw2=dw2_min, **fw_kw
        )
        assert ops_min is None
        ref_inline = snapshot(dict(dx=dx_min, dp=dp_min, dw1=dw1_min, dw2=dw2_min))

        dw1_in_auto = torch.empty((e, 2 * i, h), dtype=torch.float32, device=dev)
        dw2_in_auto = torch.empty((e, h, i), dtype=torch.float32, device=dev)
        dx_in_auto, dp_in_auto, ops_in_auto = op.training_backward(
            dy, topk_idx, topk_weights, weights=bw, forward_record=rec, dw1=dw1_in_auto, dw2=dw2_in_auto, **fw_kw
        )
        assert ops_in_auto is None
        assert_bitwise(dict(dx=dx_in_auto, dp=dp_in_auto, dw1=dw1_in_auto, dw2=dw2_in_auto), ref_inline)

        # Captured allocations must keep the deferred operands alive until WGrad reads them.
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                dx_graph, dp_graph, ops_graph = op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, **fw_kw)
                op.training_wgrad(ops_graph, dw1=dw1_auto, dw2=dw2_auto)
            dx_graph.fill_(float("nan"))
            dp_graph.fill_(float("nan"))
            dw1_auto.fill_(float("nan"))
            dw2_auto.fill_(float("nan"))
            graph.replay()
            assert_bitwise(dict(dx=dx_graph, dp=dp_graph, dw1=dw1_auto, dw2=dw2_auto), ref_deferred)
        finally:
            graph.reset()

        # Validation with out=None preserves input-first exception ordering and allocates zero outputs on failure.
        alloc_calls = 0
        orig_alloc = op._training_state.alloc_backward_outputs

        def counting_alloc(*args, **kwargs):
            nonlocal alloc_calls
            alloc_calls += 1
            return orig_alloc(*args, **kwargs)

        op._training_state.alloc_backward_outputs = counting_alloc
        try:
            with pytest.raises(TypeError, match="BF16"):
                op.training_backward(dy.float(), topk_idx, topk_weights, weights=bw, forward_record=rec, dw1=dw1_in_auto, **fw_kw)
            with pytest.raises(ValueError, match="supply both master gradient buffers"):
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, dw1=dw1_in_auto, **fw_kw)
            with pytest.raises(ValueError, match="supply both master gradient buffers"):
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, dw2=dw2_in_auto, **fw_kw)
            with pytest.raises(ValueError, match="accumulate_wgrad=True requires dw1 and dw2"):
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, accumulate_wgrad=True, **fw_kw)
            if recompute_fc1:
                with pytest.raises(ValueError, match="forward_weights"):
                    op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec)
            with pytest.raises(ValueError, match="alias"):
                overlap_dw2 = dw1_in_auto.flatten()[: dw2_in_auto.numel()].view_as(dw2_in_auto)
                op.training_backward(dy, topk_idx, topk_weights, weights=bw, forward_record=rec, dw1=dw1_in_auto, dw2=overlap_dw2, **fw_kw)
            with pytest.raises(ValueError, match="alias"):
                overlap_dy = dw1_in_auto.view(torch.bfloat16).flatten()[: dy.numel()].view_as(dy)
                op.training_backward(overlap_dy, topk_idx, topk_weights, weights=bw, forward_record=rec, dw1=dw1_in_auto, dw2=dw2_in_auto, **fw_kw)
            assert alloc_calls == 0
        finally:
            op._training_state.alloc_backward_outputs = orig_alloc
    finally:
        op.close()

    with pytest.raises(RuntimeError, match="closed"):
        op.alloc_training_forward_outputs()
    with pytest.raises(RuntimeError, match="closed"):
        op.alloc_training_backward_outputs()


def test_nvfp4_megamoe_from_master_2d_per_expert_sequences(monkeypatch):
    """Verify per-expert Sequence/ParameterList inputs and zero-copy slab detection in from_master_2d."""
    _require_sm100()
    from cudnn.moe_ep import MoeEpNvfp4FusedForwardWeights
    from cudnn.moe_ep._types import _inspect_master_weights, _materialize_master_weights

    def coerce(weights):
        return _materialize_master_weights(_inspect_master_weights(weights)[2])

    torch.manual_seed(123)
    e, h, i = 4, 256, 256
    dev = torch.device("cuda", torch.cuda.current_device())

    # Allocate experts inside a larger flat buffer at a non-zero 16-byte-aligned offset (DDP flat-buffer layout).
    w1_elems = e * 2 * i * h
    w2_elems = e * h * i
    flat_w1 = torch.randn((w1_elems + 1024,), device=dev, dtype=torch.bfloat16) * 0.1
    flat_w2 = torch.randn((w2_elems + 1024,), device=dev, dtype=torch.bfloat16) * 0.1
    w1 = flat_w1[512 : 512 + w1_elems].view(e, 2 * i, h)
    w2 = flat_w2[256 : 256 + w2_elems].view(e, h, i)

    w1_slab_list = list(w1.unbind(0))
    w2_slab_tuple = tuple(w2.unbind(0))
    w1_param_list = torch.nn.ParameterList([torch.nn.Parameter(t) for t in w1.unbind(0)])
    w2_param_list = torch.nn.ParameterList([torch.nn.Parameter(t) for t in w2.unbind(0)])

    # Zero-copy slab detection must preserve exact storage pointer and base address.
    for seq, expected in ((w1_slab_list, w1), (w2_slab_tuple, w2), (w1_param_list, w1), (w2_param_list, w2)):
        coerced = coerce(seq)
        assert coerced.shape == expected.shape and coerced.is_contiguous()
        assert coerced.data_ptr() == expected.data_ptr()
        assert coerced.untyped_storage().data_ptr() == expected.untyped_storage().data_ptr()

    def assert_packs_equal(fw_a, bw_a, fw_b, bw_b):
        if isinstance(fw_a, MoeEpNvfp4FusedForwardWeights):
            for name in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf", "input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha"):
                assert torch.equal(getattr(fw_a, name), getattr(fw_b, name)), f"mismatch in fused {name}"
        else:
            for name in ("fc1", "fc2"):
                assert torch.equal(getattr(fw_a, name).data, getattr(fw_b, name).data)
                assert torch.equal(getattr(fw_a, name).scale, getattr(fw_b, name).scale)
            for name in ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha"):
                assert torch.equal(getattr(fw_a, name), getattr(fw_b, name))
        if bw_a is not None:
            for name in ("w1_transpose", "w2_transpose"):
                assert torch.equal(getattr(bw_a, name).data, getattr(bw_b, name).data)
                assert torch.equal(getattr(bw_a, name).scale, getattr(bw_b, name).scale)
            assert torch.equal(bw_a.w1_norm, bw_b.w1_norm)
            assert torch.equal(bw_a.w2_norm, bw_b.w2_norm)

    # 1. Zero-copy slab list / tuple / ParameterList matches 3D tensor bitwise across both factories.
    fw_ref_fused, bw_ref_fused = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
    fw_ref_log, bw_ref_log = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)
    fw_only_ref = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2)

    assert_packs_equal(*MoeEpNvfp4ForwardWeights.from_master_2d(w1_slab_list, w2_slab_tuple, fused_forward=True), fw_ref_fused, bw_ref_fused)
    assert_packs_equal(*MoeEpNvfp4ForwardWeights.from_master_2d(w1_param_list, w2_param_list, fused_forward=True), fw_ref_fused, bw_ref_fused)
    assert_packs_equal(*MoeEpNvfp4ForwardWeights.from_master_2d(w1_slab_list, w2_slab_tuple, fused_forward=False), fw_ref_log, bw_ref_log)
    assert_packs_equal(MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_slab_list, w2_param_list), None, fw_only_ref, None)
    # Mixed 3D tensor + sequence input.
    assert_packs_equal(*MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2_slab_tuple, fused_forward=True), fw_ref_fused, bw_ref_fused)

    # 2. Zero-copy slab packing must be CUDA Graph capturable with zero host syncs.
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            fw_g, bw_g = MoeEpNvfp4ForwardWeights.from_master_2d(w1_slab_list, w2_slab_tuple, fused_forward=True)
        g.replay()
        torch.cuda.synchronize()
        assert_packs_equal(fw_g, bw_g, fw_ref_fused, bw_ref_fused)
        w1.neg_()
        g.replay()
        assert_packs_equal(fw_g, bw_g, *MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True))
        w1.neg_()
    finally:
        g.reset()

    # 3. Separate allocations, non-contiguous transposed views, lazy-negative views, duplicate experts,
    #    and misaligned flat-buffer slices must safely fall back to stacking and match bitwise.
    w1_sep = [t.clone() for t in w1.unbind(0)]
    w2_sep = [t.clone() for t in w2.unbind(0)]
    assert coerce(w1_sep).data_ptr() != w1_sep[0].data_ptr()

    # Staging one projection at a time: W1's temporary stack must be released before W2 stacks.
    orig_stack = torch.stack
    stacked_refs = []

    def tracking_stack(*args, **kwargs):
        if stacked_refs and stacked_refs[-1]() is not None:
            # Pytest assertion formatting of a live tensor would re-enter torch.stack.
            pytest.fail("previous projection stack must be released before stacking the next")
        res = orig_stack(*args, **kwargs)
        stacked_refs.append(weakref.ref(res))
        return res

    with monkeypatch.context() as mp:
        mp.setattr(torch, "stack", tracking_stack)
        assert_packs_equal(*MoeEpNvfp4ForwardWeights.from_master_2d(w1_sep, w2_sep, fused_forward=True), fw_ref_fused, bw_ref_fused)
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_sep, w2_sep, fused_forward=True, out=(fw_ref_fused, bw_ref_fused))
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_sep, w2_sep, out=fw_only_ref)
    assert len(stacked_refs) == 6 and stacked_refs[-1]() is None
    assert_packs_equal(MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_sep, w2_sep), None, fw_only_ref, None)

    w1_neg_3d, w2_neg_3d = torch._neg_view(w1), torch._neg_view(w2)
    assert w1_neg_3d.is_neg() and w2_neg_3d.is_neg()
    assert_packs_equal(
        *MoeEpNvfp4ForwardWeights.from_master_2d(w1_neg_3d, w2_neg_3d, fused_forward=True),
        *MoeEpNvfp4ForwardWeights.from_master_2d(-w1, -w2, fused_forward=True),
    )

    w1_noncontig = [t.t().contiguous().t() for t in w1.unbind(0)]
    w2_noncontig = [t.t().contiguous().t() for t in w2.unbind(0)]
    assert not w1_noncontig[0].is_contiguous()
    assert_packs_equal(*MoeEpNvfp4ForwardWeights.from_master_2d(w1_noncontig, w2_noncontig, fused_forward=True), fw_ref_fused, bw_ref_fused)

    w1_partial_neg = [torch._neg_view(w1[0]), w1[1], torch._neg_view(w1[2]), w1[3]]
    assert w1_partial_neg[0].is_neg()
    w1_partial_neg_ref = torch.stack([t.resolve_neg() for t in w1_partial_neg], dim=0)
    assert_packs_equal(
        *MoeEpNvfp4ForwardWeights.from_master_2d(w1_partial_neg, w2_slab_tuple, fused_forward=True),
        *MoeEpNvfp4ForwardWeights.from_master_2d(w1_partial_neg_ref, w2, fused_forward=True),
    )

    w1_dup = [w1[0], w1[0], w1[0], w1[0]]
    assert coerce(w1_dup).data_ptr() != w1[0].data_ptr()
    assert_packs_equal(
        *MoeEpNvfp4ForwardWeights.from_master_2d(w1_dup, w2_slab_tuple, fused_forward=True),
        *MoeEpNvfp4ForwardWeights.from_master_2d(torch.stack(w1_dup, dim=0), w2, fused_forward=True),
    )

    w1_misaligned_3d = flat_w1[1 : 1 + w1_elems].view(e, 2 * i, h)
    assert w1_misaligned_3d.data_ptr() % 16 != 0
    w1_misaligned_list = list(w1_misaligned_3d.unbind(0))
    coerced_misaligned = coerce(w1_misaligned_list)
    assert coerced_misaligned.data_ptr() % 16 == 0 and coerced_misaligned.data_ptr() != w1_misaligned_3d.data_ptr()
    assert_packs_equal(
        *MoeEpNvfp4ForwardWeights.from_master_2d(w1_misaligned_list, w2_slab_tuple, fused_forward=True),
        *MoeEpNvfp4ForwardWeights.from_master_2d(w1_misaligned_3d.clone(), w2, fused_forward=True),
    )

    # 4. Negative boundary checks across both factories (must fail before stacking GPU memory).
    bad_w1_cases = [
        [],
        "not_weights",
        b"bytes_weights",
        [w1[0], "bad"],
        [w1],
        [w1[0], w1[1, :16]],
        [w1[0], w1[1].float()],
        [t.to(torch.int32) for t in w1.unbind(0)],
        [t.cpu() for t in w1.unbind(0)],
        w1_slab_list[:-1],
    ]
    for bad in bad_w1_cases:
        with pytest.raises(ValueError):
            MoeEpNvfp4ForwardWeights.from_master_2d(bad, w2_slab_tuple, fused_forward=True)
        with pytest.raises(ValueError):
            MoeEpNvfp4FusedForwardWeights.from_master_2d(bad, w2_slab_tuple)

    # Pre-materialization validation: invalid norms or mismatched w2 must not trigger torch.stack on w1_sep.
    def unexpected_stack(*args, **kwargs):
        pytest.fail("invalid master weights must fail before torch.stack")

    monkeypatch.setattr(torch, "stack", unexpected_stack)
    with pytest.raises(ValueError):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_sep, w2_sep[:-1], fused_forward=True)
    with pytest.raises(ValueError):
        MoeEpNvfp4ForwardWeights.from_master_2d(w1_sep, w2_sep, w1_norm=-1.0, fused_forward=True)
    with pytest.raises(ValueError):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_sep, w2_sep, input_norm=torch.ones((2,), device=dev))
    w1_noncontig_neg_3d = torch._neg_view(w1.transpose(1, 2).contiguous().transpose(1, 2))
    w1_misaligned_neg_3d = torch._neg_view(w1_misaligned_3d)
    for factory in (MoeEpNvfp4ForwardWeights.from_master_2d, MoeEpNvfp4FusedForwardWeights.from_master_2d):
        with pytest.raises(ValueError, match="contiguous"):
            factory(w1_sep, w2.transpose(1, 2))
        with pytest.raises(ValueError, match="align"):
            factory(w1_misaligned_3d, w2_sep)
        with pytest.raises(ValueError, match="bf16/fp16/fp32"):
            factory(w1_sep, w2.int())

        # Lazy-negative 3D validation must not allocate GPU memory before rejecting invalid pairs or layouts.
        allocs_before = torch.cuda.memory_stats(dev)["allocation.all.allocated"]
        with pytest.raises(ValueError, match="contiguous"):
            factory(w1_neg_3d, w2.transpose(1, 2))
        with pytest.raises(ValueError, match="contiguous"):
            factory(w1_noncontig_neg_3d, w2)
        with pytest.raises(ValueError, match="align"):
            factory(w1_misaligned_neg_3d, w2)
        assert torch.cuda.memory_stats(dev)["allocation.all.allocated"] == allocs_before

        # Expanded views expose an invalid CUDA grid without allocating large weights.
        too_wide = 65536 * 128
        with pytest.raises(ValueError, match="grid"):
            factory([w1[0, :1, :1].expand(256, too_wide)], [w2[0, :1, :1].expand(too_wide, 128)])


def test_nvfp4_rht16_matches_scalar_butterflies():
    _require_sm100()
    import cutlass
    from cutlass import cute
    from cuda.bindings import driver as cuda_drv
    from cudnn.moe_ep._nvfp4_pack import DEFAULT_RHT_SIGN_MASK
    from cudnn.quantize.nvfp4_training.primitives import rht16_inplace

    dev = torch.device("cuda")
    torch.manual_seed(137)

    @cute.kernel
    def _rht_test_kernel(inp, out):
        row = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
        if row < inp.shape[0]:
            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
            for j in cutlass.range_constexpr(16):
                vals[j] = inp[row, j]
            rht16_inplace(vals, DEFAULT_RHT_SIGN_MASK)
            for j in cutlass.range_constexpr(16):
                out[row, j] = vals[j]

    @cute.jit
    def _rht_test_launch(inp, out, stream):
        _rht_test_kernel(inp, out).launch(grid=((inp.shape[0] + 31) // 32, 1, 1), block=(32, 1, 1), stream=stream)

    x_rht = torch.randn((64, 16), device=dev, dtype=torch.float32)
    x_rht[0] = 0.0
    x_rht[1] = torch.linspace(-3.5, 3.5, 16, device=dev, dtype=torch.float32)
    y_rht = torch.empty_like(x_rht)
    compiled_rht = cute.compile(
        _rht_test_launch,
        cute.runtime.from_dlpack(x_rht),
        cute.runtime.from_dlpack(y_rht),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    compiled_rht(x_rht, y_rht, cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream))
    ref_rht = x_rht.cpu()
    for i in range(16):
        if (DEFAULT_RHT_SIGN_MASK >> i) & 1:
            ref_rht[:, i] = -ref_rht[:, i]
    for step in (1, 2, 4, 8):
        for base in range(0, 16, step * 2):
            a = ref_rht[:, base : base + step].clone()
            b = ref_rht[:, base + step : base + 2 * step].clone()
            ref_rht[:, base : base + step] = a + b
            ref_rht[:, base + step : base + 2 * step] = a - b
    ref_rht = ref_rht * 0.25
    assert torch.equal(y_rht.cpu().view(torch.int32), ref_rht.view(torch.int32))


@pytest.mark.parametrize("width", [3072, 96, 16])
def test_nvfp4_gather_swizzle_masked_tail(width):
    _require_sm100()
    from cudnn.moe_ep._nvfp4_pack import GatherSwizzleX

    dev = torch.device("cuda")
    torch.manual_seed(137)
    side_stream = torch.cuda.Stream(device=dev)
    rows, tokens, k_top = 512, 160, 2
    groups = width // 16
    sf_blocks = (width + 63) // 64
    src_x = torch.randint(0, 256, (tokens, width // 2), dtype=torch.uint8, device=dev)
    src_sf = torch.randint(1, 120, (tokens, groups), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    slots = torch.full((rows,), -1, dtype=torch.int64, device=dev)
    slots[:200] = torch.randint(0, tokens * k_top, (200,), dtype=torch.int64, device=dev)
    slots[256:350] = torch.randint(0, tokens * k_top, (94,), dtype=torch.int64, device=dev)
    ptrs = torch.tensor([src_x.data_ptr(), src_sf.data_ptr()], dtype=torch.int64, device=dev)
    # Starting one tile into [2, 4) leaves one live tile. Width 3072 takes multiple warp iterations for both copies.
    bounds = torch.tensor([2, 4], dtype=torch.int64, device=dev)
    op_g = GatherSwizzleX(width, rows, dev, indirect_k=k_top, masked=True)
    out_x = torch.full_like(op_g.payload, 0x5A)
    out_sf = torch.empty_like(op_g.sf)
    out_sf.view(torch.uint8).fill_(0x5A)
    side_stream.wait_stream(torch.cuda.current_stream())
    op_g.run(ptrs, slots, bounds, tile_offset=1, out=(out_x, out_sf), stream=side_stream)
    torch.cuda.current_stream().wait_stream(side_stream)

    ref_x = torch.zeros((256, width // 2), dtype=torch.uint8, device=dev)
    ref_sf_lin = torch.zeros((256, sf_blocks * 4), dtype=torch.uint8, device=dev)
    valid_idx = slots[:256] >= 0
    src_rows = (slots[:256][valid_idx] // k_top).long()
    ref_x[valid_idx] = src_x[src_rows]
    ref_sf_lin[valid_idx, :groups] = src_sf.view(torch.uint8)[src_rows]
    # Verify tile 0 payload and F8_128x4 swizzled scales match exactly; masked tile 1 untouched.
    assert torch.equal(out_x[:256], ref_x)
    assert torch.all(out_x[256:] == 0x5A)
    assert torch.all(out_sf[:, 2:].view(torch.uint8) == 0x5A)
    r_idx = torch.arange(256, device=dev)[:, None]
    g_idx = torch.arange(sf_blocks * 4, device=dev)[None, :]
    swz_off = ((r_idx // 128) * sf_blocks + (g_idx // 4)) * 512 + (r_idx % 32) * 16 + ((r_idx % 128) // 32) * 4 + (g_idx % 4)
    got_sf_lin = out_sf.view(torch.uint8).reshape(-1)[swz_off]
    assert torch.equal(got_sf_lin, ref_sf_lin)


@pytest.mark.parametrize("indirect", [False, True])
def test_nvfp4_repack_saved_norms(indirect):
    _require_sm100()
    from cudnn.moe_ep._nvfp4_pack import PackTile, RepackSaved

    dev = torch.device("cuda")
    torch.manual_seed(137)
    width = 160  # One full 128-channel block and a partial block.
    repack = RepackSaved(width, 0, mask_padding=True, indirect_ptrs=indirect)
    scalar = PackTile(width, torch.float32, token_axis=True, dequantize=True)
    raw = torch.randint(0, 256, (256, width // 2), dtype=torch.uint8, device=dev)
    scales = torch.randint(16, 80, (256, width // 16), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    slots = torch.arange(256, device=dev)
    slots[237:] = -1
    padded = raw.clone()
    padded[237:] = 0
    expert = torch.zeros(1, dtype=torch.int64, device=dev)
    live = torch.ones_like(expert)
    data = torch.empty((1, width, 128), dtype=torch.uint8, device=dev)
    sf = torch.empty((1, width, 16), dtype=torch.float8_e4m3fn, device=dev)
    ref_data, ref_sf = torch.empty_like(data), torch.empty_like(sf)
    for norm in (1.0, 35.0, 2.0**-115, 2.0**115):
        # Use the source norm as the encoder so even extreme cases have finite scales.
        encode = torch.tensor([norm], device=dev)
        norms = torch.tensor([[norm, 1.0]], device=dev)
        if indirect:
            ptrs = torch.tensor([v.data_ptr() for v in (raw, scales, data, sf, norms, slots)], device=dev)
            repack.run_window(ptrs, expert, encode, live, torch.zeros_like(live), 1)
        else:
            repack.run(raw, scales, data, sf, norms, expert, encode, live, route_slots=slots)
        scalar.run(padded, encode, ref_data, ref_sf, source_sf=scales, source_norm=encode)
        assert torch.equal(sf.view(torch.uint8), ref_sf.view(torch.uint8)), norm
        assert torch.equal(data, ref_data), norm


def test_nvfp4_recompute_replay_without_recompile(monkeypatch):
    _require_sm100()
    from cutlass import cute
    from determinism_utils import assert_bitwise, assert_replays, snapshot

    dev = torch.device("cuda")
    torch.manual_seed(137)
    # 44 live tiles use both gather buffers and reuse the first for a partial group.
    t, e, h, i, k = 2816, 4, 512, 256, 4
    x = torch.randn(t, h, device=dev, dtype=torch.bfloat16) * 0.5
    dy = torch.randn_like(x) * 0.5
    w1 = torch.randn(e, 2 * i, h, device=dev, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(e, h, i, device=dev, dtype=torch.bfloat16) * 0.1
    ids = torch.rand(t, e, device=dev).argsort(dim=1).int()
    prob = torch.softmax(torch.randn(t, k, device=dev), dim=-1)
    fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(
        w1, w2, input_norm=torch.tensor([3.0], device=dev), fc1_norm_const=torch.tensor([1.0, 3.0, 7.0, 35.0], device=dev), fused_forward=True
    )
    cfg = _make_cfg(t=t, e=e, h=h, i=i, k=k, sr=True, rht_wgrad=True, recompute_fc1=True)
    cfg = replace(cfg, data_path=replace(cfg.data_path, input_norm="weights", fc1_norm="weights"))
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device=dev)

        def forward():
            record = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, dev)
            op.training_forward(x, ids, prob, weights=fw, out=record)
            return record

        def backward(record, outputs, overlap=True, seed=19, offset=3):
            out = MoeEpTrainingBackwardOutputs(grad_activation=outputs["dx"], dprob=outputs["dp"])
            op.training_backward(
                dy,
                ids,
                prob,
                weights=bw,
                forward_record=record,
                out=out,
                dw1=outputs["dw1"],
                dw2=outputs["dw2"],
                rng_seed=seed,
                rng_offset=offset,
                forward_weights=fw,
                overlap=overlap,
            )

        def run():
            rec = forward()
            outputs = dict(
                dx=torch.empty_like(x), dp=torch.empty_like(prob), dw1=torch.empty_like(w1, dtype=torch.float32), dw2=torch.empty_like(w2, dtype=torch.float32)
            )
            backward(rec, outputs)
            return outputs | {name: value for name, value in vars(rec).items() if value is not None}

        expected = assert_replays(run, repeats=3)
        assert torch.equal(expected["activation_norms"][:, 0], fw.input_norm.expand(e))
        assert torch.equal(expected["activation_norms"][:, 1], fw.fc1_norm_const)
        rec = forward()
        outputs = {name: torch.empty_like(expected[name]) for name in ("dx", "dp", "dw1", "dw2")}
        ref = {name: expected[name] for name in outputs}
        monkeypatch.setattr(cute, "compile", lambda *a, **kw: pytest.fail("recompiled a warmed NVFP4 backward kernel"))
        backward(rec, outputs, overlap=False)
        assert_bitwise(outputs, ref, "serial")
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                backward(rec, outputs)
            # An eager call rewrites the device RNG state. Replay must restore the captured values.
            backward(rec, outputs, seed=37, offset=8)
            assert not torch.equal(outputs["dx"], ref["dx"])
            for value in outputs.values():
                value.zero_()
            graph.replay()
            assert_bitwise(outputs, ref, "graph replay")
            # Refill the captured record at the same addresses with different activations.
            x.neg_()
            op.training_forward(x, ids, prob, weights=fw, out=rec)
            backward(rec, outputs, overlap=False)
            changed = snapshot(outputs)
            assert not torch.equal(changed["dx"], ref["dx"])
            for value in outputs.values():
                value.zero_()
            graph.replay()
            assert_bitwise(outputs, changed, "changed input")
        finally:
            graph.reset()


@pytest.mark.parametrize(
    "encode,amax,value,scale",
    [
        # 3 / 0.9375 times 0.078125 rounds to 0.25, a tie that rounds to E2M1 zero.
        (3.0, 1.875, 0.078125, 0.9375),
        # The FP32 predecessor of 7.125 divided by 6 is just below the E4M3 midpoint 1.1875.
        (1.0, 7.125 - 2**-21, 0.0, 1.125),
    ],
)
def test_nvfp4_backward_pack_rounding_boundaries(encode, amax, value, scale):
    _require_sm100()
    from cudnn.moe_ep._nvfp4_pack import DualPack

    x = torch.full((256, 128), amax, device="cuda")
    x[::2, ::2] = value
    data = torch.empty((128, 128), dtype=torch.uint8, device=x.device)
    sf = torch.empty((128, 16), dtype=torch.float8_e4m3fn, device=x.device)
    table = torch.tensor([data.data_ptr(), sf.data_ptr()], device=x.device)
    bindings = SimpleNamespace(names=("fc1_b", "fc1_sfb"), count=2)
    pack = DualPack(128, 256, x.dtype, x.device, bindings, "fc1_b", "fc1_sfb")
    pack.run(x, torch.tensor([encode], device=x.device), table, torch.zeros(1, dtype=torch.int64, device=x.device), 0)
    assert (sf.float() == scale).all()
    assert (data[::2] == 0x70).all()
    assert (pack.payload[::2] == 0x70).all()


@pytest.mark.parametrize("persistent", [False, True])
def test_nvfp4_bf16_pack_mixed_nan_matches_scalar(persistent):
    _require_sm100()
    from cuda.bindings import driver as cuda
    from cudnn.moe_ep._nvfp4_pack import DualPack, PackTile

    rows, width = 256, 128
    x = torch.ones((rows, width), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = x[1, 17] = float("nan")
    norm = torch.ones(1, device=x.device)
    ref = torch.empty((rows, width // 2), device=x.device, dtype=torch.uint8)
    sf = torch.empty((rows, width // 16), device=x.device, dtype=torch.float8_e4m3fn)
    PackTile(width, x.dtype, token_axis=False, dequantize=False).run(x, norm, ref, sf)
    bindings = SimpleNamespace(names=("fc2_b", "fc2_sfb"), count=2)
    pack = DualPack(width, rows, x.dtype, x.device, bindings, "fc2_b", "fc2_sfb", peers=(1, rows, 1), persistent=persistent)
    peer = torch.cat((x.flatten(), torch.ones(rows, device=x.device).view(x.dtype)))
    ptrs = torch.tensor([peer.data_ptr()], device=x.device)
    slots = torch.arange(rows, device=x.device)
    prob = torch.empty(rows, device=x.device)
    table = torch.zeros(2, device=x.device, dtype=torch.int64)
    pack.receive(ptrs, slots, prob, (pack.payload, pack.sf), norm, table, slots[:1], 0, cuda.CUstream(torch.cuda.current_stream().cuda_stream), max_ctas=1)
    assert torch.equal(pack.payload, ref)
    linear_sf = pack.sf.permute(0, 1, 4, 3, 2, 5).reshape_as(sf)
    assert torch.equal(linear_sf.view(torch.uint8), sf.view(torch.uint8))


def test_nvfp4_peer_dx_rounds_after_division():
    _require_sm100()
    from cuda.bindings import driver as cuda
    from cutlass import cute
    from cudnn.moe_ep._nvfp4_peer import PeerKernels

    peer = PeerKernels(1, 1024, 1)
    heap = torch.zeros(peer.nbytes, device="cuda", dtype=torch.uint8)
    # The quotient is just below the BF16 midpoint between 1.0078125 and 1.015625.
    dx = torch.full((1, 1024), 3.03515625 - 2**-22, device=heap.device)
    args = (
        torch.tensor([heap.data_ptr()], device=heap.device),
        torch.zeros(1, dtype=torch.int64, device=heap.device),
        dx,
        torch.zeros(1, device=heap.device),
        torch.zeros(1, dtype=torch.int32, device=heap.device),
        torch.tensor([3.0], device=heap.device),
    )
    put = cute.compile(
        peer.put, *(cute.runtime.from_dlpack(t) for t in args), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi"
    )
    put(*args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    assert (heap[peer.dx : peer.dp].view(torch.bfloat16) == 1.0078125).all()


def test_nvfp4_swiglu_dprob_divides_before_reduction_at_clamp_boundaries():
    _require_sm100()
    from cudnn.moe_ep._nvfp4_pack import DualPack

    # After clamping, both lanes contribute exactly +/-1024 times the rounded grad / 3.
    pre = torch.full((256, 512), 32.0, device="cuda")
    pre[:, 1] = pre[:, 256] = 33.0
    pre[1::2, 256:] *= -1
    da = torch.zeros((256, 256), device=pre.device)
    da[:, :2] = 3.03515625 - 2**-22
    prob = torch.ones(256, device=pre.device)
    dp = torch.empty_like(prob)
    slots = torch.arange(256, device=pre.device)
    bindings = SimpleNamespace(names=("fc1_b", "fc1_sfb"), count=2)
    pack = DualPack(512, 256, pre.dtype, pre.device, bindings, "fc1_b", "fc1_sfb", activation=(32.0, 0, 1))
    pre_ptr = torch.tensor([pre.data_ptr()], device=pre.device)
    table = torch.zeros(2, dtype=torch.int64, device=pre.device)
    pack.run_swiglu(pre_ptr, da, prob, slots, torch.tensor([3.0], device=pre.device), prob[:1], table, slots[:1], 0, dp)
    expected = 2048 * (1.01171875 - 2**-23)
    assert (dp[::2] == expected).all()
    assert (dp[1::2] == -expected).all()
    # Only the endpoint derivatives survive: dG in the low nibble, dU in the high nibble.
    assert (pack.payload[::2, 0] == 0x07).all()
    assert (pack.payload[1::2, 0] == 0x0F).all()
    assert (pack.payload[:, 128] == 0x70).all()


def _check_grouped_pack(grouped, data, sf, experts, ends):
    # The separate reorder kernel is the reference for the fused grouped stores.
    packed, scales = grouped.data.clone(), grouped.sf.clone()
    grouped.bind(data, sf, experts, ends)
    assert torch.equal(packed, grouped.data)
    assert torch.equal(scales.view(torch.uint8), grouped.sf.view(torch.uint8))


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("indirect", [False, True])
def test_nvfp4_repack_saved_stage_reuse(indirect):
    _require_sm100()
    from cudnn.moe_ep._nvfp4_pack import RepackSaved
    from cudnn.moe_ep._nvfp4_wgrad import GroupedOperand
    from warm_stress import StressCase, assert_warm_stress

    # The second job on each CTA changes the norm and refills the division table.
    tiles, width = 1024, 256
    torch.manual_seed(51)
    x = torch.randint(0, 256, (tiles * 256, width // 2), device="cuda", dtype=torch.uint8)
    xs = torch.randint(16, 80, (tiles * 256, width // 16), device=x.device, dtype=torch.uint8).view(torch.float8_e4m3fn)
    data = torch.empty((tiles, width, 128), device=x.device, dtype=torch.uint8)
    sf = torch.empty((tiles, width, 16), device=x.device, dtype=torch.float8_e4m3fn)
    norms = torch.tensor([[3.0, 1.0], [35.0, 1.0]], device=x.device)
    experts = torch.arange(tiles, device=x.device) // (tiles // 2)
    encode = torch.tensor([7.0], device=x.device)
    live = torch.tensor([tiles], device=x.device)
    ends = torch.tensor([tiles * 128, tiles * 256], device=x.device, dtype=torch.int32)
    grouped = GroupedOperand(width, tiles * 256, 2, x.device)
    repack = RepackSaved(width, 0, rht_wgrad=True, fused_grouped=True, indirect_ptrs=indirect)
    base = torch.zeros_like(live)
    ptrs = torch.tensor([x.data_ptr(), xs.data_ptr(), data.data_ptr(), sf.data_ptr(), norms.data_ptr(), 0], device=x.device)

    def launch():
        if indirect:
            repack.run_window(ptrs, experts, encode, live, base, tiles, grouped_dst=grouped, ends=ends)
        else:
            repack.run(x, xs, data, sf, norms, experts, encode, live, grouped_dst=grouped, ends=ends)

    launch()
    _check_grouped_pack(grouped, data, sf, experts, ends)
    outputs = dict(data=data, sf=sf, grouped=grouped.data, grouped_sf=grouped.sf)
    assert_warm_stress(StressCase("NVFP4 RepackSaved", launch, outputs, thread_blocks=1024, refills_per_launch=1))


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_nvfp4_dual_pack_stage_reuse():
    _require_sm100()
    from cuda.bindings import driver as cuda
    from cudnn.moe_ep._nvfp4_pack import DualPack
    from cudnn.moe_ep._nvfp4_wgrad import GroupedOperand
    from warm_stress import StressCase, assert_warm_stress

    rows, width = 16384, 256
    torch.manual_seed(52)
    # Peer layout places FP32 routing probabilities after BF16 input rows.
    peer = torch.randn(rows * width + 2 * rows, device="cuda", dtype=torch.bfloat16)
    peer[rows * width :].view(torch.float32).fill_(1.0)
    dev = peer.device
    ptrs = torch.tensor([peer.data_ptr()], device=dev)
    slots = torch.arange(rows, device=dev)
    prob = torch.empty(rows, device=dev)
    data = torch.empty((width, rows // 2), dtype=torch.uint8, device=dev)
    sf = torch.empty((width, rows // 16), dtype=torch.float8_e4m3fn, device=dev)
    table = torch.tensor([data.data_ptr(), sf.data_ptr()], device=dev)
    bindings = SimpleNamespace(names=("fc2_b", "fc2_sfb"), count=2)
    pack = DualPack(width, rows, peer.dtype, dev, bindings, "fc2_b", "fc2_sfb", peers=(1, rows, 1), persistent=True, masked=True, fused_grouped_out=True)
    norm = torch.tensor([3.0], device=dev)
    base = torch.tensor([0, rows // 256], device=dev)
    experts = torch.arange(rows // 256, device=dev) // (rows // 512)
    ends = torch.tensor([rows // 2, rows], device=dev, dtype=torch.int32)
    grouped = GroupedOperand(width, rows, 2, dev)
    outputs = dict(feature=pack.payload, feature_sf=pack.sf, token=data, token_sf=sf, prob=prob, grouped=grouped.data, grouped_sf=grouped.sf)

    def launch():
        pack.receive(
            ptrs,
            slots,
            prob,
            (pack.payload, pack.sf),
            norm,
            table,
            base,
            0,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            max_ctas=384,
            grouped_a=grouped,
            experts=experts,
            group_ends=ends,
        )

    launch()
    _check_grouped_pack(grouped, data, sf, experts, ends)
    assert_warm_stress(StressCase("NVFP4 DualPack", launch, outputs, thread_blocks=384, refills_per_launch=1))
