# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM100+ NVFP4 MegaMoE fused forward and FC1 ring-space scheduling."""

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
    MoeEpNvfp4FusedForwardWeights,
    MoeEpParallelConfig,
    MoeEpTrainingForwardOutputs,
    MoeFormat,
)

pytestmark = pytest.mark.L0


def _require_sm100() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip(f"SM100+ required; found SM{major}")


def _alloc_forward_out(reqs, device):
    return MoeEpTrainingForwardOutputs(
        **{f.name: torch.empty(reqs[f.name][0], dtype=reqs[f.name][2], device=device) for f in fields(MoeEpTrainingForwardOutputs) if f.name in reqs}
    )


def _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights, clamp_limit=None):
    t, h = x.shape
    out = torch.zeros((t, h), dtype=torch.float32, device=x.device)
    xf = x.float()
    w1f = w1.float()
    w2f = w2.float()
    for ti in range(t):
        for slot in range(topk_idx.shape[1]):
            e = int(topk_idx[ti, slot].item())
            p = float(topk_weights[ti, slot].item())
            gu = xf[ti] @ w1f[e].T
            g, u = gu.chunk(2, dim=-1)
            if clamp_limit is not None:
                g = g.clamp(max=clamp_limit)
                u = u.clamp(min=-clamp_limit, max=clamp_limit)
            a = F.silu(g) * u
            out[ti] += (a @ w2f[e].T) * p
    return out


def _make_config(*, t=64, e=4, h=256, i=256, k=2, ring_slots=0, recompute_fc1=False, clamp=None, validation_mode="strict"):
    p_rows = ((t * k + e * 256 + 255) // 256) * 256
    return MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t, physical_recv_pool_rows=p_rows),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            nvfp4_fused_forward=True,
            fc1_ring_slots=ring_slots,
            recompute_fc1=recompute_fc1,
            gate_up_clamp=clamp,
        ),
        validation_mode=validation_mode,
    )


@pytest.mark.parametrize("ring_slots", [0, 4])
@pytest.mark.parametrize("recompute_fc1", [False, True])
def test_nvfp4_megamoe_forward_accuracy_and_ring(ring_slots, recompute_fc1):
    _require_sm100()
    torch.manual_seed(7)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()

    input_norm = torch.tensor([2688.0 / max(x.abs().max().item(), 1e-6)], device="cuda", dtype=torch.float32)
    fc1_norm_const = torch.full((e,), 2688.0 / 2.0, device="cuda", dtype=torch.float32)
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2, input_norm=input_norm, fc1_norm_const=fc1_norm_const)
    cfg = _make_config(t=t, e=e, h=h, i=i, k=k, ring_slots=ring_slots, recompute_fc1=recompute_fc1)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        if recompute_fc1:
            assert "fc1_preact" not in reqs and "saved_a" not in reqs
        else:
            assert "fc1_preact" in reqs and "saved_a" in reqs
        out = _alloc_forward_out(reqs, x.device)
        y = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
        torch.cuda.synchronize()

    ref = _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights)
    cos = F.cosine_similarity(y.float().reshape(-1), ref.reshape(-1), dim=0).item()
    # Two cascaded W4A4 (E2M1 x E2M1) GEMMs on i.i.d. Gaussian inputs have theoretical cosine ~0.965-0.975.
    assert cos > 0.96, f"NVFP4 MegaMoE forward cosine similarity too low: {cos:.4f}"


def test_nvfp4_megamoe_forward_ring_and_recompute_bitwise_parity():
    _require_sm100()
    torch.manual_seed(19)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2)

    outputs = []
    for ring_slots, recompute_fc1 in ((0, False), (4, False), (4, True)):
        cfg = _make_config(t=t, e=e, h=h, i=i, k=k, ring_slots=ring_slots, recompute_fc1=recompute_fc1)
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device="cuda")
            out = _alloc_forward_out(reqs, x.device)
            outputs.append(op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out).clone())
            torch.cuda.synchronize()
    torch.testing.assert_close(outputs[1], outputs[0], atol=0, rtol=0)
    torch.testing.assert_close(outputs[2], outputs[0], atol=0, rtol=0)


def test_nvfp4_megamoe_forward_cuda_graph_clamp_and_zero_sync():
    _require_sm100()
    torch.manual_seed(13)
    t, e, h, i, k = 48, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()

    input_norm = torch.tensor([2688.0 / max(x.abs().max().item(), 1e-6)], device="cuda", dtype=torch.float32)
    fc1_norm_const = torch.full((e,), 2688.0 / 2.0, device="cuda", dtype=torch.float32)
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2, input_norm=input_norm, fc1_norm_const=fc1_norm_const)
    cfg = _make_config(t=t, e=e, h=h, i=i, k=k, clamp=4.0, validation_mode="trusted")
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        out = _alloc_forward_out(reqs, x.device)
        y_eager = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out).clone()
        torch.cuda.synchronize()

        # Verify zero D2H sync during trusted-mode forward
        torch.cuda.set_sync_debug_mode("error")
        try:
            op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

        # Verify CUDA Graph capture & replay
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_graph = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
        out.output.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_graph, y_eager, atol=0, rtol=0)

        ref = _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights, clamp_limit=4.0)
        assert F.cosine_similarity(y_graph.float().reshape(-1), ref.reshape(-1), dim=0).item() > 0.96


def test_nvfp4_megamoe_forward_config_validation():
    with pytest.raises(ValueError, match="nvfp4_fused_forward"):
        MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8, nvfp4_fused_forward=True)
    with pytest.raises(ValueError, match="fc1_ring_slots"):
        MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8, fc1_ring_slots=4)
    with pytest.raises(ValueError, match="recompute_fc1"):
        MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=False, recompute_fc1=True)
