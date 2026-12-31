# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM100+ NVFP4 MegaMoE fused forward and FC1 ring-space scheduling."""

from __future__ import annotations

from dataclasses import fields, replace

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
    try:
        from cudnn.moe_ep._nvfp4_compat import require_nvfp4_cutedsl

        require_nvfp4_cutedsl("NVFP4 MegaMoE forward tests", torch.device("cuda"))
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(str(exc))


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


def _make_config(*, t=64, e=4, h=256, i=256, k=2, ring_slots=None, recompute_fc1=False, clamp=None, validation_mode="strict"):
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


@pytest.mark.parametrize("ring_slots", [None, 0, 4])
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
        if ring_slots is None:
            # Small shapes auto-disable the ring so worst-case pools are never inflated.
            assert op._training_state.fused.kernel.ring_token_blocks == 0
        if recompute_fc1:
            assert "fc1_preact" not in reqs and "saved_a" not in reqs
        else:
            assert "fc1_preact" in reqs and "saved_a" in reqs
        out = _alloc_forward_out(reqs, x.device)
        with pytest.raises(ValueError, match="shared_output"):
            op.training_forward(x, topk_idx, topk_weights, weights=fw, out=replace(out, shared_output=x))
        with pytest.raises(ValueError, match="shared inputs"):
            op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out, shared_activation_scale=x)
        y = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
        torch.cuda.synchronize()

    ref = _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights)
    cos = F.cosine_similarity(y.float().reshape(-1), ref.reshape(-1), dim=0).item()
    # Two cascaded W4A4 (E2M1 x E2M1) GEMMs on i.i.d. Gaussian inputs have theoretical cosine ~0.965-0.975.
    assert cos > 0.96, f"NVFP4 MegaMoE forward cosine similarity too low: {cos:.4f}"


def test_nvfp4_megamoe_forward_ring_and_recompute_bitwise_parity():
    _require_sm100()
    torch.manual_seed(19)
    # T=3072, E=4, H=4096, I=2048, K=4 -> 12288 routed tokens (mma_n=256); auto ring (max(32, min_ring+8)) actively wraps!
    t, e, h, i, k = 3072, 4, 4096, 2048, 4
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:k] for _ in range(t)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(t, k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2)

    records = []
    for ring_slots, recompute_fc1 in ((0, False), (None, False), (4, False), (None, True)):
        cfg = _make_config(t=t, e=e, h=h, i=i, k=k, ring_slots=ring_slots, recompute_fc1=recompute_fc1)
        with MoeEp(cfg) as op:
            reqs = op.prepare_training(device="cuda")
            eff_ring = op._training_state.fused.kernel.ring_token_blocks
            if ring_slots is None or ring_slots > 0:
                assert eff_ring > 0 and eff_ring * 256 < t * k, f"expected wrapping ring_token_blocks, got {eff_ring}"
                if ring_slots is None:
                    assert eff_ring >= 32
            else:
                assert eff_ring == 0
            out = _alloc_forward_out(reqs, x.device)
            y_cur = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out).clone()
            torch.cuda.synchronize()
            records.append(
                (
                    recompute_fc1,
                    y_cur,
                    out.route_slots.clone(),
                    None if out.saved_a is None else out.saved_a.clone(),
                    None if out.saved_sfa is None else out.saved_sfa.clone(),
                    None if out.fc1_preact is None else out.fc1_preact.clone(),
                )
            )
    _, y0, slots0, saved_a0, saved_sfa0, preact0 = records[0]
    valid0 = slots0 >= 0
    for recompute_fc1, y_i, slots_i, saved_a_i, saved_sfa_i, preact_i in records[1:]:
        assert torch.equal(y_i.contiguous().view(torch.uint8), y0.contiguous().view(torch.uint8))
        assert torch.equal(slots_i.contiguous().view(torch.uint8), slots0.contiguous().view(torch.uint8))
        if not recompute_fc1:
            assert torch.equal(saved_a_i[valid0].contiguous().view(torch.uint8), saved_a0[valid0].contiguous().view(torch.uint8))
            assert torch.equal(saved_sfa_i[valid0].contiguous().view(torch.uint8), saved_sfa0[valid0].contiguous().view(torch.uint8))
            assert torch.equal(preact_i[valid0].contiguous().view(torch.uint8), preact0[valid0].contiguous().view(torch.uint8))


def test_nvfp4_megamoe_forward_default_pool_repeated_experts_and_weight_validation():
    from cudnn.moe_ep._trt_blackwell.helpers.utils import worst_case_padded_rows

    # Repetition-aware dispatch pool sizing (matching _megamoe_backend contract)
    assert worst_case_padded_rows(8 * 16, local_experts=1, topk=2, padding_block=128) == 256
    assert worst_case_padded_rows(4 * 32, local_experts=1, topk=3, padding_block=128) == 384
    assert worst_case_padded_rows(4 * 32, local_experts=2, topk=3, padding_block=128) == 512
    assert worst_case_padded_rows(0, local_experts=2, topk=3, padding_block=128) == 0

    _require_sm100()
    torch.manual_seed(29)
    t, e, h, i, k = 64, 4, 256, 256, 2
    x = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    # Repeated expert IDs: both top-k slots route to expert 0
    topk_idx = torch.zeros((t, k), device="cuda", dtype=torch.int32)
    topk_weights = torch.full((t, k), 0.5, device="cuda", dtype=torch.float32)
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2)

    # Default physical_recv_pool_rows=None must resolve to 256-row NVFP4 padding without error
    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=True),
    )
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        out = _alloc_forward_out(reqs, x.device)
        y = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
        torch.cuda.synchronize()
        ref = _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights)
        assert F.cosine_similarity(y.float().reshape(-1), ref.reshape(-1), dim=0).item() > 0.96

        # Mismatched weight geometry must be rejected before launch
        fw_wrong_e = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1[:2], w2[:2])
        with pytest.raises(ValueError, match="do not match prepared plan"):
            op.training_forward(x, topk_idx, topk_weights, weights=fw_wrong_e, out=out)

        # Misaligned contiguous BF16 slice (data_ptr % 16 == 2) must be safely realigned before 16B vector load
        buf = torch.empty(t * h + 1, dtype=torch.bfloat16, device="cuda")
        x_misaligned = buf[1:].view(t, h)
        x_misaligned.copy_(x)
        assert x_misaligned.is_contiguous() and x_misaligned.data_ptr() % 16 != 0
        y_aligned = y.clone()
        y_mis = op.training_forward(x_misaligned, topk_idx, topk_weights, weights=fw, out=out)
        torch.cuda.synchronize()
        torch.testing.assert_close(y_mis, y_aligned, atol=0, rtol=0)

        # Unsupported FP32 activation must be rejected at entry
        with pytest.raises(TypeError, match="BF16"):
            op.training_forward(x.float(), topk_idx, topk_weights, weights=fw, out=out)

    # Inference entry point must reject compute_format=NVFP4 rather than silently running MXFP8
    with MoeEp(cfg) as op_inf:
        with pytest.raises(NotImplementedError, match="NVFP4"):
            op_inf(x, w1, w2, topk_idx, topk_weights)
        with pytest.raises(NotImplementedError, match="NVFP4"):
            op_inf.autotune_inference(x, w1, w2, topk_idx, topk_weights, candidates=[])


def test_nvfp4_megamoe_stage_meta_many_experts_small_batch():
    _require_sm100()
    from cudnn.moe_ep._nvfp4_fused import StageRoutesAndMeta

    local_experts = 512
    stage = StageRoutesAndMeta(max_tokens=1, k=1, local=local_experts, ids_is_int64=False)
    src_ids = torch.zeros((1,), device="cuda", dtype=torch.int32)
    src_prob = torch.ones((1,), device="cuda", dtype=torch.float32)
    dst_i64 = torch.empty((1,), device="cuda", dtype=torch.int64)
    dst_i32 = torch.empty((1,), device="cuda", dtype=torch.int32)
    dst_prob = torch.empty((1,), device="cuda", dtype=torch.float32)
    fc31_a = torch.arange(1, local_experts + 1, device="cuda", dtype=torch.float32)
    fc2_a = fc31_a * 2.0
    fc1_n = fc31_a * 3.0
    in_n = torch.tensor([7.0], device="cuda", dtype=torch.float32)
    alpha_buf = torch.full((3 * local_experts,), -1.0, device="cuda", dtype=torch.float32)
    act_norms = torch.full((local_experts, 2), -1.0, device="cuda", dtype=torch.float32)
    tape = torch.zeros((4,), device="cuda", dtype=torch.int64)
    from cuda.bindings import driver as cuda_drv

    stage.launch(
        src_ids,
        src_prob,
        dst_i64,
        dst_i32,
        dst_prob,
        fc31_a,
        fc2_a,
        fc1_n,
        in_n,
        alpha_buf,
        act_norms.view(-1),
        tape,
        11,
        22,
        33,
        1,
        cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(alpha_buf[:local_experts], fc31_a)
    torch.testing.assert_close(alpha_buf[local_experts : 2 * local_experts], fc2_a)
    torch.testing.assert_close(alpha_buf[2 * local_experts :], fc1_n)
    torch.testing.assert_close(act_norms[:, 0], torch.full((local_experts,), 7.0, device="cuda"))
    torch.testing.assert_close(act_norms[:, 1], fc1_n)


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
        try:
            with torch.cuda.graph(graph):
                y_graph = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
            out.output.zero_()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(y_graph, y_eager, atol=0, rtol=0)
        finally:
            graph.reset()

        ref = _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights, clamp_limit=4.0)
        assert F.cosine_similarity(y_graph.float().reshape(-1), ref.reshape(-1), dim=0).item() > 0.96

        # Valid logical MoeEpNvfp4ForwardWeights (decoded via from_trtllm) must match native pack bitwise
        # on standalone PR2 (exercising Nvfp4ForwardState.forward logical branch) and handle lazy neg views.
        from cudnn.moe_ep import MoeEpNvfp4ForwardWeights

        fw_log = MoeEpNvfp4ForwardWeights.from_trtllm(fw, fw.input_norm, input_channel_scale=None)
        y_log = op.training_forward(x, topk_idx, topk_weights, weights=fw_log, out=out).clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_log, y_eager, atol=0, rtol=0)

        neg_scale = torch.tensor([1.0 - float(fw.input_norm.item()) * 1j], dtype=torch.complex64, device=x.device).conj().imag
        assert neg_scale.is_neg() and neg_scale.item() > 0
        fw_neg = MoeEpNvfp4FusedForwardWeights(
            fw.fc1_weight,
            fw.fc1_weight_sf,
            fw.fc2_weight,
            fw.fc2_weight_sf,
            neg_scale,
            fw.fc1_norm_const,
            fw.fc31_alpha,
            fw.fc2_alpha,
        )
        y_neg = op.training_forward(x, topk_idx, topk_weights, weights=fw_neg, out=out).clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_neg, y_eager, atol=0, rtol=0)

        # Lazy-negative contiguous routing probabilities must also materialize before kernel launch
        prob_neg = torch._neg_view(-topk_weights)
        assert prob_neg.is_neg() and prob_neg.is_contiguous()
        y_prob_neg = op.training_forward(x, topk_idx, prob_neg, weights=fw, out=out).clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_prob_neg, y_eager, atol=0, rtol=0)


def test_nvfp4_megamoe_forward_config_validation(monkeypatch):
    with pytest.raises(ValueError, match="nvfp4_fused_forward"):
        MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8, nvfp4_fused_forward=True)
    with pytest.raises(ValueError, match="fc1_ring_slots"):
        MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8, fc1_ring_slots=4)
    with pytest.raises(ValueError, match="fc1_ring_slots"):
        MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=False, fc1_ring_slots=4)
    with pytest.raises(ValueError, match="recompute_fc1"):
        MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=False, recompute_fc1=True)

    # Logical forward weights must reject non-K-packed (axis=1) or mismatched-device FC2 at construction
    from cudnn.moe_ep import BlockScaledTensor, MoeEpNvfp4ForwardWeights

    e, h, i = 2, 256, 256
    fc1_ok = BlockScaledTensor(
        torch.zeros((e, 2 * i, h // 2), dtype=torch.uint8),
        torch.ones((e, 2 * i, h // 16), dtype=torch.float8_e4m3fn),
        MoeFormat.NVFP4,
        (e, 2 * i, h),
        axis=2,
    )
    fc2_axis1 = BlockScaledTensor(
        torch.zeros((e, h // 2, i), dtype=torch.uint8),
        torch.ones((e, h // 16, i), dtype=torch.float8_e4m3fn),
        MoeFormat.NVFP4,
        (e, h, i),
        axis=1,
    )
    fc2_meta = BlockScaledTensor(
        torch.empty((e, h, i // 2), dtype=torch.uint8, device="meta"),
        torch.empty((e, h, i // 16), dtype=torch.float8_e4m3fn, device="meta"),
        MoeFormat.NVFP4,
        (e, h, i),
        axis=2,
    )
    ones_1 = torch.ones((1,), dtype=torch.float32)
    ones_e = torch.ones((e,), dtype=torch.float32)
    with pytest.raises(ValueError, match="axis=2"):
        MoeEpNvfp4ForwardWeights(fc1_ok, fc2_axis1, ones_1, ones_e, ones_e, ones_e)
    with pytest.raises(ValueError, match="one device"):
        MoeEpNvfp4ForwardWeights(fc1_ok, fc2_meta, ones_1, ones_e, ones_e, ones_e)

    # Rule 7: pre-import DSL floor, SM107 CUDA 13.4 compiler floor, and from_master_2d pre-JIT gate
    import cudnn.moe_ep._nvfp4_compat as compat_mod

    with monkeypatch.context() as mp:
        mp.setattr(compat_mod, "cutedsl_requirement_error", lambda *a, **kw: "CuTe DSL >= 4.7.0 required")
        with pytest.raises(ImportError, match="4.7.0"):
            compat_mod.require_nvfp4_cutedsl("Blackwell NVFP4 MoE forward", None)
    with monkeypatch.context() as mp:
        mp.setattr(compat_mod, "cutedsl_requirement_error", lambda *a, **kw: None)
        mp.setattr(compat_mod, "cutedsl_arch_requirement_error", lambda cc: None)
        mp.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 7))
        mp.setattr(compat_mod, "_dsl_compiler_version", lambda: (12, 9))
        with pytest.raises(RuntimeError, match="CUDA 13.4"):
            compat_mod.require_nvfp4_cutedsl("Blackwell NVFP4 MoE forward", torch.device("cuda:0"))
        # from_master_2d rejects non-CUDA tensors first, and declines SM107 + CUDA 12.9 BEFORE calling the base quantizer JIT
        w1_m = torch.empty((2, 256, 128), dtype=torch.bfloat16, device="meta")
        w2_m = torch.empty((2, 128, 128), dtype=torch.bfloat16, device="meta")
        with pytest.raises(ValueError, match="CUDA device"):
            MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_m, w2_m)
        if torch.cuda.is_available():
            w1_c = torch.empty((2, 256, 128), dtype=torch.bfloat16, device="cuda")
            w2_c = torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda")
            with pytest.raises(RuntimeError, match="CUDA 13.4"):
                MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_c, w2_c)

    # Preflight signature must distinguish unset vs empty vs numeric HINT and distinct RING_BLOCKS (auto/0/N)
    with monkeypatch.context() as mp:
        mp.delenv("CUDNN_NVFP4_FUSED_HINT", raising=False)
        mp.delenv("CUDNN_NVFP4_FUSED_RING_BLOCKS", raising=False)
        sig_auto = compat_mod.env_preflight_signature(compat_mod.parse_fused_forward_env_overrides(default_ring_slots=None))
        sig_off = compat_mod.env_preflight_signature(compat_mod.parse_fused_forward_env_overrides(default_ring_slots=0))
        mp.setenv("CUDNN_NVFP4_FUSED_HINT", "")
        sig_empty = compat_mod.env_preflight_signature(compat_mod.parse_fused_forward_env_overrides())
        mp.setenv("CUDNN_NVFP4_FUSED_HINT", "7")
        mp.setenv("CUDNN_NVFP4_FUSED_RING_BLOCKS", "4")
        sig_num = compat_mod.env_preflight_signature(compat_mod.parse_fused_forward_env_overrides())
        assert len({sig_auto, sig_off, sig_empty, sig_num}) == 4
        mp.setenv("CUDNN_NVFP4_FUSED_RING_BLOCKS", "auto")
        assert compat_mod.parse_fused_forward_env_overrides(default_ring_slots=0)["ring_blocks"] is None
        mp.setenv("CUDNN_NVFP4_FUSED_RING_BLOCKS", "-1")
        with pytest.raises(ValueError, match="CUDNN_NVFP4_FUSED_RING_BLOCKS"):
            compat_mod.parse_fused_forward_env_overrides()

    # Malformed env override must fail inside preflight before collectives
    with monkeypatch.context() as mp:
        mp.setenv("CUDNN_NVFP4_FUSED_GATHER_CLUSTERS", "")
        with pytest.raises(ValueError):
            compat_mod.parse_fused_forward_env_overrides()

    # Unchecked vendor diagnostic env vars must not crash import/init or disable combine
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        MEGA_DEDUP_WAIT_SLEEP_NS="bad",
        MEGA_DEDUP_WAIT_SLEEP_MAX_NS="bad",
        MEGA_DIAG_SKIP_TOKEN_BACK="1",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cudnn.moe_ep._trt_blackwell.communication.nvlink_domain.token_comm_dedup import TokenCommDedup; "
            "assert TokenCommDedup.fc2_done_wait_sleep_ns == 500; "
            "assert TokenCommDedup.fc2_done_wait_sleep_max_ns == 8000",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(("num_tokens", "top_k"), [(65, 3), (64, 3), (65, 2)])
def test_nvfp4_megamoe_forward_odd_and_even_route_capacities(num_tokens, top_k):
    """Odd T*K capacities (e.g. 65*3=195) must use a bounded scalar router tail without OOB loads."""
    _require_sm100()
    torch.manual_seed(77 + num_tokens * 7 + top_k)
    e, h, i = 4, 256, 256
    x = (torch.randn(num_tokens, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.stack([torch.randperm(e, device="cuda")[:top_k] for _ in range(num_tokens)]).to(torch.int32).contiguous()
    topk_weights = torch.softmax(torch.randn(num_tokens, top_k, device="cuda", dtype=torch.float32), dim=-1).contiguous()
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2)
    cfg = _make_config(t=num_tokens, e=e, h=h, i=i, k=top_k)
    with MoeEp(cfg) as op:
        reqs = op.prepare_training(device="cuda")
        out = _alloc_forward_out(reqs, x.device)
        y = op.training_forward(x, topk_idx, topk_weights, weights=fw, out=out)
        torch.cuda.synchronize()
        ref = _ref_moe_swiglu(x, w1, w2, topk_idx, topk_weights)
        assert torch.isfinite(y).all()
        assert F.cosine_similarity(y.float().reshape(-1), ref.reshape(-1), dim=0).item() > 0.96


def test_nvfp4_megamoe_fast_route_table_leader_handoff_parity():
    """Verify FastRouteTable histogram and scatter match stable reference when expert leader lane switches across 32-slot chunks."""
    _require_sm100()
    from cuda.bindings import driver as cuda_drv
    from cudnn.moe_ep._nvfp4_fused import FastRouteTable, route_table

    t, k, e, i = 2048, 1, 2, 256
    rows = ((t * k + e * 256 + 255) // 256) * 256
    ids = torch.ones((t, k), dtype=torch.int32, device="cuda")
    # Route only slots 0 and 33 to expert 0: within the 64-slot chunk, leadership switches from lane 0 to lane 1.
    ids[0, 0] = 0
    ids[33, 0] = 0

    peer_buf = ids.contiguous()
    peer_bases = torch.tensor([peer_buf.data_ptr()], dtype=torch.int64, device="cuda")
    frt = FastRouteTable(1, 0, t, k, 0, e, rows, 0, i, torch.device("cuda"), zero_saved=False)
    rec = MoeEpTrainingForwardOutputs(
        route_slots=torch.full((rows,), -99, dtype=torch.int64, device="cuda"),
        valid_route_counts=torch.empty((e,), dtype=torch.int64, device="cuda"),
        expert_offsets=torch.empty((e,), dtype=torch.int64, device="cuda"),
    )
    inverse = torch.empty((t * k + 1,), dtype=torch.int32, device="cuda")

    frt.run(peer_bases, rec, inverse, cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()

    ref_slots, ref_counts, ref_ends = route_table(ids, 0, e, rows)
    torch.testing.assert_close(rec.valid_route_counts, ref_counts, atol=0, rtol=0)
    torch.testing.assert_close(rec.expert_offsets, ref_ends, atol=0, rtol=0)
    torch.testing.assert_close(rec.route_slots, ref_slots, atol=0, rtol=0)
    assert rec.valid_route_counts.tolist() == [2, 2046]
    assert rec.expert_offsets.tolist() == [256, 2304]
    assert rec.route_slots[:2].tolist() == [0, 33]
    assert inverse[0].item() == 0 and inverse[33].item() == 1


def test_nvfp4_megamoe_check_peer_norm_p2p():
    """Verify CheckPeerNorm validates matching and mismatched peer input_norm values without NCCL."""
    _require_sm100()
    from cuda.bindings import driver as cuda_drv
    from cudnn.moe_ep._nvfp4_fused import CheckPeerNorm

    bufs = [torch.tensor([3.25], dtype=torch.float32, device="cuda") for _ in range(4)]
    bases = torch.tensor([b.data_ptr() for b in bufs], dtype=torch.int64, device="cuda")
    ok = torch.zeros((), dtype=torch.bool, device="cuda")
    checker = CheckPeerNorm(ep=4, norm_off=0)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    checker.run(bases, ok, stream)
    torch.cuda.synchronize()
    assert bool(ok.item()) is True

    bufs[2].fill_(3.5)
    checker.run(bases, ok, stream)
    torch.cuda.synchronize()
    assert bool(ok.item()) is False


def test_nvfp4_megamoe_forward_review_guards(monkeypatch):
    """Cover underflowing E4M3 scale (scale==0), ring_overlap=False env guard, odd w1 shape, and NVFP4 autotune decline."""
    import cudnn.moe_ep._nvfp4_compat as compat_mod

    with monkeypatch.context() as mp:
        mp.setenv("CUDNN_NVFP4_FUSED_RING_BLOCKS", "32")
        with pytest.raises(ValueError, match="fc1_ring_overlap"):
            compat_mod.parse_fused_forward_env_overrides(default_ring_slots=0, ring_overlap=False)
        mp.setenv("CUDNN_NVFP4_FUSED_RING_BLOCKS", "auto")
        with pytest.raises(ValueError, match="fc1_ring_overlap"):
            compat_mod.parse_fused_forward_env_overrides(default_ring_slots=0, ring_overlap=False)

    # Host-only config interaction guards against develop's operand_format / batch_invariant axes.
    with pytest.raises(ValueError, match="operand_format=MXFP8_E5M2"):
        MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, operand_format=MoeFormat.MXFP8_E5M2)
    with pytest.raises(ValueError, match="batch_invariant=True is not supported with compute_format=MoeFormat.NVFP4"):
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=4, hidden_size=256, intermediate_size=256, top_k=2),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=16, physical_recv_pool_rows=1280),
            data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=True),
            batch_invariant=True,
        )

    _require_sm100()
    t, e, h, i, k = 16, 4, 256, 256, 2
    w1_odd = torch.empty((2, 257, 128), dtype=torch.bfloat16, device="cuda")
    w2_odd = torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="expected master weights"):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1_odd, w2_odd)
    # Tiny nonzero input (1e-4 with input_norm=1.0) underflows E4M3 scale to 0.0; FastForwardPackX must not divide by 0 -> NaN.
    x_tiny = torch.full((t, h), 1e-4, device="cuda", dtype=torch.bfloat16)
    x_tiny[:, 0] = 0.0
    w1 = (torch.randn(e, 2 * i, h, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w2 = (torch.randn(e, h, i, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    topk_idx = torch.zeros((t, k), device="cuda", dtype=torch.int32)
    topk_weights = torch.full((t, k), 0.5, device="cuda", dtype=torch.float32)
    fw = MoeEpNvfp4FusedForwardWeights.from_master_2d(
        w1, w2, input_norm=torch.ones((1,), device="cuda", dtype=torch.float32), fc1_norm_const=torch.ones((e,), device="cuda", dtype=torch.float32)
    )
    fw_neg_w = MoeEpNvfp4FusedForwardWeights.from_master_2d(
        torch._neg_view((-w1).contiguous()),
        torch._neg_view((-w2).contiguous()),
        input_norm=torch.ones((1,), device="cuda", dtype=torch.float32),
        fc1_norm_const=torch.ones((e,), device="cuda", dtype=torch.float32),
    )
    assert torch.equal(fw_neg_w.fc1_weight, fw.fc1_weight)
    assert torch.equal(fw_neg_w.fc2_weight, fw.fc2_weight)
    with pytest.raises(ValueError, match="lazy-negative view"):
        MoeEpNvfp4FusedForwardWeights(
            fw.fc1_weight,
            torch._neg_view(fw.fc1_weight_sf),
            fw.fc2_weight,
            fw.fc2_weight_sf,
            fw.input_norm,
            fw.fc1_norm_const,
            fw.fc31_alpha,
            fw.fc2_alpha,
        )
    cfg = _make_config(t=t, e=e, h=h, i=i, k=k)
    with MoeEp(cfg) as op:
        with pytest.raises(NotImplementedError, match="NVFP4"):
            op.autotune_training_forward(x_tiny, topk_idx, topk_weights, forward_weights=fw, candidates=[])
        reqs = op.prepare_training(device="cuda")
        out = _alloc_forward_out(reqs, x_tiny.device)
        y = op.training_forward(x_tiny, topk_idx, topk_weights, weights=fw, out=out)
        torch.cuda.synchronize()
        assert torch.isfinite(y).all()
        assert torch.all(y == 0)

        # 5. Large valid input_norm (> NVFP4_INVERSE_SPLIT, e.g. 1e38) must not produce NaN via rcp_approx underflow.
        x_huge_norm = torch.full((t, h), 1e-35, device="cuda", dtype=torch.bfloat16)
        x_huge_norm[:, 0] = 0.0
        fw_huge_norm = MoeEpNvfp4FusedForwardWeights.from_master_2d(
            w1,
            w2,
            input_norm=torch.tensor([1e38], device="cuda", dtype=torch.float32),
            fc1_norm_const=torch.ones((e,), device="cuda", dtype=torch.float32),
        )
        y_huge = op.training_forward(x_huge_norm, topk_idx, topk_weights, weights=fw_huge_norm, out=out)
        torch.cuda.synchronize()
        assert torch.isfinite(y_huge).all()

        # 5b. Lazy-negative expert IDs (logical [1, 2], physical [-1, -2]) must route identically to materialized IDs,
        # and lazy-negative writable destinations (e.g. out.fc1_preact) must be rejected before launch.
        x_norm = (torch.randn(t, h, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        ids_pos = torch.tensor([[1, 2]] * t, device="cuda", dtype=torch.int32).contiguous()
        ids_neg_view = torch._neg_view((-ids_pos).contiguous())
        assert ids_neg_view.is_neg() and ids_neg_view.is_contiguous() and torch.equal(ids_neg_view, ids_pos)
        out_ref = _alloc_forward_out(reqs, x_norm.device)
        out_neg_ids = _alloc_forward_out(reqs, x_norm.device)
        y_ref_ids = op.training_forward(x_norm, ids_pos, topk_weights, weights=fw, out=out_ref).clone()
        y_neg_ids = op.training_forward(x_norm, ids_neg_view, topk_weights, weights=fw, out=out_neg_ids).clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_neg_ids, y_ref_ids, atol=0, rtol=0)
        assert torch.equal(out_neg_ids.route_slots, out_ref.route_slots)
        valid_rows = out_ref.route_slots >= 0
        assert torch.equal(out_neg_ids.saved_a[valid_rows], out_ref.saved_a[valid_rows])
        assert torch.equal(out_neg_ids.saved_sfa[valid_rows], out_ref.saved_sfa[valid_rows])

        neg_preact_out = MoeEpTrainingForwardOutputs(
            **{**{k2: getattr(out_ref, k2) for k2 in out_ref.__dataclass_fields__}, "fc1_preact": torch._neg_view(out_ref.fc1_preact)}
        )
        with pytest.raises(ValueError, match="fc1_preact must not be a negative view"):
            op.training_forward(x_norm, ids_pos, topk_weights, weights=fw, out=neg_preact_out)

        # 5c. Large fc1_norm_const (2**127) with tiny post-SwiGLU activation (2**-126) must not clamp
        # norm_const * rcp(scale) to FP32 max (2 / 0.34375 -> E2M1 6.0 [nibble 0x7], not 4.0 [0x6]).
        x_const = torch.ones((t, h), device="cuda", dtype=torch.bfloat16)
        w1_const = torch.full((e, 2 * i, h), 1.0 / h, device="cuda", dtype=torch.bfloat16)
        w2_const = torch.full((e, h, i), 1.0 / i, device="cuda", dtype=torch.bfloat16)
        prob_tiny = torch.full((t, k), float(2.0**-126) / float(F.silu(torch.tensor(1.0)).item()), device="cuda", dtype=torch.float32)
        fw_fc1_huge = MoeEpNvfp4FusedForwardWeights.from_master_2d(
            w1_const,
            w2_const,
            input_norm=torch.ones((1,), device="cuda", dtype=torch.float32),
            fc1_norm_const=torch.full((e,), float(2.0**127), device="cuda", dtype=torch.float32),
        )
        out_fc1_huge = _alloc_forward_out(reqs, x_const.device)
        y_fc1_huge = op.training_forward(x_const, topk_idx, prob_tiny, weights=fw_fc1_huge, out=out_fc1_huge)
        torch.cuda.synchronize()
        assert torch.isfinite(y_fc1_huge).all()
        valid_rows = int(out_fc1_huge.valid_route_counts[0].item())
        assert valid_rows == t * k
        saved_bytes = out_fc1_huge.saved_a[:valid_rows].view(torch.uint8)
        assert torch.all(saved_bytes == 0x77), f"expected E2M1 6.0 (0x77), got unique bytes {saved_bytes.unique().tolist()}"
        assert torch.allclose(out_fc1_huge.saved_sfa[:valid_rows].float(), torch.tensor(0.34375, device="cuda"))

    # 6. from_master_2d rejects CPU tensors, zero-extent shapes, and invalid norm shapes before GPU work.
    with pytest.raises(ValueError, match="CUDA device"):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1.cpu(), w2.cpu())
    with pytest.raises(ValueError, match="invalid TRT-native NVFP4"):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(
            torch.empty((0, 2 * i, h), device="cuda", dtype=torch.bfloat16),
            torch.empty((0, h, i), device="cuda", dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="input_norm"):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2, input_norm=torch.ones((2,), device="cuda", dtype=torch.float32))
    with pytest.raises(ValueError, match="fc1_norm_const"):
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2, fc1_norm_const=torch.ones((e + 1,), device="cuda", dtype=torch.float32))

    # 7. recompute_fc1=True rejects non-None fc1_preact / saved_a / saved_sfa in out.
    cfg_recomp = _make_config(t=t, e=e, h=h, i=i, k=k, recompute_fc1=True)
    with MoeEp(cfg_recomp) as op_r:
        reqs_r = op_r.prepare_training(device="cuda")
        out_r = _alloc_forward_out(reqs_r, x_tiny.device)
        dummy = torch.empty((1,), device="cuda", dtype=torch.float32)
        for field_name in ("fc1_preact", "saved_a", "saved_sfa"):
            bad_out = MoeEpTrainingForwardOutputs(**{**{k2: getattr(out_r, k2) for k2 in out_r.__dataclass_fields__}, field_name: dummy})
            with pytest.raises(ValueError, match=f"out.{field_name} must be None"):
                op_r.training_forward(x_tiny, topk_idx, topk_weights, weights=fw, out=bad_out)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("method", ["call", "autotune_inference"])
def test_nvfp4_inference_refusal_participates_in_ep_preflight(monkeypatch, method):
    """Rank-local NVFP4 inference refusal must participate in the EP preflight exchange rather than stranding peers."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.distributed as dist

    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep import api as api_module
    from cudnn.moe_ep._contracts import _TrainingPreflightError

    fake_group = Mock(spec=dist.ProcessGroup, bound_device_id=None)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, index: index)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    gathered_payloads = []

    def fake_all_gather_object(out_list, obj, group=None):
        assert group is fake_group
        gathered_payloads.append(obj)
        out_list[:] = [obj, None]

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)

    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=4, hidden_size=256, intermediate_size=256, top_k=2),
        parallel=MoeEpParallelConfig(ep_group=fake_group, max_tokens_per_rank=8, physical_recv_pool_rows=512),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=True),
    )
    x = torch.empty((2, 256), dtype=torch.bfloat16)
    w1 = torch.empty((2, 256, 512), dtype=torch.bfloat16)
    w2 = torch.empty((2, 256, 256), dtype=torch.bfloat16)
    topk_idx = torch.zeros((2, 2), dtype=torch.int32)
    topk_weights = torch.ones((2, 2), dtype=torch.float32)

    with MoeEp(cfg) as op:
        if method == "call":
            with pytest.raises(NotImplementedError, match="NVFP4"):
                op(x, w1, w2, topk_idx, topk_weights)
            assert len(gathered_payloads) == 1
            assert isinstance(gathered_payloads[0], _TrainingPreflightError)
            assert gathered_payloads[0].kind == "NotImplementedError"
            assert "NVFP4" in gathered_payloads[0].message
        else:
            with pytest.raises(RuntimeError, match="NotImplementedError.*NVFP4"):
                op.autotune_inference(x, w1, w2, topk_idx, topk_weights, candidates=[MoeEpTuningConfig()])
            assert len(gathered_payloads) == 1
            assert gathered_payloads[0] == (
                "NotImplementedError",
                "NVFP4 MoeEp is supported via prepare_training() / training_forward(); autotune_inference is not supported for NVFP4",
            )

    # Also verify a peer's NVFP4 refusal surfaces cleanly on a healthy MXFP8 rank.
    def fake_peer_error_gather(out_list, obj, group=None):
        assert group is fake_group
        out_list[:] = [
            (
                _TrainingPreflightError("NotImplementedError", "NVFP4 inference unsupported")
                if method == "call"
                else ("NotImplementedError", "NVFP4 inference unsupported")
            ),
            obj,
        ]

    monkeypatch.setattr(dist, "all_gather_object", fake_peer_error_gather)
    mxfp8_cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=4, hidden_size=256, intermediate_size=256, top_k=2),
        parallel=MoeEpParallelConfig(ep_group=fake_group, max_tokens_per_rank=8, physical_recv_pool_rows=512),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.MXFP8),
    )
    with MoeEp(mxfp8_cfg) as mxfp8_op:
        if method == "call":
            monkeypatch.setattr(
                api_module,
                "validate_forward",
                lambda *args, **kwargs: SimpleNamespace(expert_ids_checked=False),
            )
            monkeypatch.setattr(
                mxfp8_op,
                "_get_backend",
                lambda request: SimpleNamespace(inference_launch_ready=True),
            )
            with pytest.raises(RuntimeError, match="first inference request failed.*NotImplementedError"):
                mxfp8_op(x, w1, w2, topk_idx, topk_weights)
        else:
            with pytest.raises(RuntimeError, match="inference entry failed.*NotImplementedError"):
                mxfp8_op.autotune_inference(x, w1, w2, topk_idx, topk_weights, candidates=[MoeEpTuningConfig()])


_NVFP4_EXPERIMENTAL_APIS = (
    ("nvfp4_moe_ep_apply", "cudnn.moe_ep.nvfp4_moe_ep_apply"),
    ("MoeEpNvfp4ForwardWeights.from_trtllm", "cudnn.moe_ep.MoeEpNvfp4ForwardWeights.from_trtllm"),
    ("MoeEpNvfp4ForwardWeights.from_master_2d", "cudnn.moe_ep.MoeEpNvfp4ForwardWeights.from_master_2d"),
    ("MoeEpNvfp4FusedForwardWeights.from_trtllm", "cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_trtllm"),
    ("MoeEpNvfp4FusedForwardWeights.from_logical", "cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_logical"),
    ("MoeEpNvfp4FusedForwardWeights.from_master_2d", "cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_master_2d"),
    ("MoeEpNvfp4BackwardWeights.from_master", "cudnn.moe_ep.MoeEpNvfp4BackwardWeights.from_master"),
    ("MoeEp.compact_training_record", "cudnn.moe_ep.MoeEp.compact_training_record"),
)


@pytest.mark.cpu_only_test
def test_nvfp4_moe_ep_apis_marked_experimental():
    """Every W4A4 NVFP4 MoeEp public callable carries the experimental cudnn_api marker."""
    import inspect

    from cudnn import moe_ep
    from cudnn._api import ApiInfo, api_info

    for attr_path, expected_name in _NVFP4_EXPERIMENTAL_APIS:
        obj = moe_ep
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        assert api_info(obj) == ApiInfo(expected_name, "experimental")
        assert inspect.signature(obj).parameters

    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=4, hidden_size=256, intermediate_size=256, top_k=2),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=8, physical_recv_pool_rows=512),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=True),
    )
    with MoeEp(cfg) as op:
        assert api_info(op.compact_training_record) == ApiInfo("cudnn.moe_ep.MoeEp.compact_training_record", "experimental")


@pytest.mark.cpu_only_test
def test_nvfp4_moe_ep_experimental_markers_emit_nvtx_ranges():
    """With CUDNN_FRONTEND_NVTX=1 at import time, every marked callable wraps calls in balanced NVTX ranges."""
    import os
    import subprocess
    import sys

    from cudnn import __file__ as cudnn_file

    env = dict(os.environ)
    env["CUDNN_FRONTEND_NVTX"] = "1"
    pkg_parent = os.path.dirname(os.path.dirname(cudnn_file))
    env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = f"""
import inspect
import torch
from cudnn import _api, moe_ep
from cudnn._api import ApiInfo, api_info

events = []
_api.push = lambda name: events.append(("push", name))
_api.pop = lambda: events.append(("pop",))

def resolve(attr_path):
    obj = moe_ep
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj

def expect_error(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {{exc_type}} from {{fn}}")

apis = {_NVFP4_EXPERIMENTAL_APIS!r}
for attr_path, name in apis:
    fn = resolve(attr_path)
    assert api_info(fn) == ApiInfo(name, "experimental"), (attr_path, api_info(fn))
    assert inspect.signature(fn).parameters

bad_w1, bad_w2 = torch.empty((1, 2, 2)), torch.empty((1, 2, 1))
expect_error(ValueError, moe_ep.MoeEpNvfp4ForwardWeights.from_trtllm, object(), None, input_channel_scale=object())
expect_error(ValueError, moe_ep.MoeEpNvfp4ForwardWeights.from_master_2d, bad_w1, bad_w2)
expect_error(ValueError, moe_ep.MoeEpNvfp4FusedForwardWeights.from_trtllm, object(), None, input_channel_scale=object())
expect_error(TypeError, moe_ep.MoeEpNvfp4FusedForwardWeights.from_logical, object())
expect_error(ValueError, moe_ep.MoeEpNvfp4FusedForwardWeights.from_master_2d, bad_w1, bad_w2)
expect_error(ValueError, moe_ep.MoeEpNvfp4BackwardWeights.from_master, bad_w1, bad_w2)

cfg = moe_ep.MoeEpConfig(
    model=moe_ep.MoeEpModelConfig(num_experts=4, hidden_size=256, intermediate_size=256, top_k=2),
    parallel=moe_ep.MoeEpParallelConfig(max_tokens_per_rank=8, physical_recv_pool_rows=512),
    data_path=moe_ep.MoeEpDataPathConfig(compute_format=moe_ep.MoeFormat.NVFP4, nvfp4_fused_forward=True),
)
with moe_ep.MoeEp(cfg) as op:
    expect_error(RuntimeError, op.compact_training_record, None)
    expect_error(
        (RuntimeError, ValueError),
        moe_ep.nvfp4_moe_ep_apply,
        torch.empty((1, 256)),
        torch.ones((1, 2)),
        torch.empty((4, 512, 256)),
        torch.empty((4, 256, 256)),
        torch.zeros((1, 2), dtype=torch.int32),
        op,
    )

expected_order = (
    "cudnn.moe_ep.MoeEpNvfp4ForwardWeights.from_trtllm",
    "cudnn.moe_ep.MoeEpNvfp4ForwardWeights.from_master_2d",
    "cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_trtllm",
    "cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_logical",
    "cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_master_2d",
    "cudnn.moe_ep.MoeEpNvfp4BackwardWeights.from_master",
    "cudnn.moe_ep.MoeEp.compact_training_record",
    "cudnn.moe_ep.nvfp4_moe_ep_apply",
)
expected = [event for name in expected_order for event in (("push", name), ("pop",))]
assert events == expected, f"unexpected NVTX events: {{events}}"
"""
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, f"subprocess failed (rc={result.returncode}):\\n{result.stderr}"


@pytest.mark.cpu_only_test
def test_nvfp4_output_positions_and_shared_keywords():
    record = MoeEpTrainingForwardOutputs(*range(10), shared_output=10)
    assert (record.saved_a, record.saved_sfa, record.route_slots, record.activation_norms) == (6, 7, 8, 9)
    assert record.shared_output == 10
    assert record.shared_fc1_preact is None


@pytest.mark.cpu_only_test
def test_nvfp4_rejects_rubin_options_before_backend_creation():
    from cudnn import MoeEpTuningConfig

    config = _make_config()
    with MoeEp(config) as op:
        with pytest.raises(NotImplementedError, match="Shared Expert"):
            op.prepare_training(enable_shared_expert=True)
        with pytest.raises(ValueError, match="enable_combine_wgrad"):
            op.prepare_training(enable_combine_wgrad=True)
    sm = MoeEpTuningConfig(dgrad_optimization="sm_specialized")
    with MoeEp(replace(config, training_backward_tuning=sm)) as op:
        with pytest.raises(NotImplementedError, match="sm_specialized"):
            op.prepare_training()
    shared = MoeEpTuningConfig(shared_expert_token_back_warps=4)
    with MoeEp(replace(config, training_forward_tuning=shared)) as op:
        with pytest.raises(ValueError, match="shared_expert_token_back_warps"):
            op.prepare_training()


@pytest.mark.cpu_only_test
def test_nvfp4_lazy_exports():
    import cudnn
    import cudnn.moe_ep as moe_ep

    for name in ("MoeEpNvfp4ForwardWeights", "MoeEpNvfp4FusedForwardWeights", "MoeEpNvfp4BackwardWeights", "nvfp4_moe_ep_apply"):
        assert name in moe_ep.__all__
        assert getattr(cudnn, name) is getattr(moe_ep, name)
