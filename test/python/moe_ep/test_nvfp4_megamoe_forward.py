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
    MoeEpNvfp4ForwardWeights,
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
            p = topk_weights[ti, slot].float()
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
        in_n,
        fc1_n,
        alpha_buf,
        act_norms.view(-1),
        None,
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
    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t, physical_recv_pool_rows=1280),
        data_path=MoeEpDataPathConfig(
            compute_format=MoeFormat.NVFP4,
            nvfp4_fused_forward=True,
            input_norm="weights",
            fc1_norm="weights",
        ),
    )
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
        with pytest.raises(ValueError, match="lazy-negative view"):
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


def test_software_grid_sync_no_int32_overflow_warning():
    """Compile all four grid barrier helpers without Int32 overflow warnings."""
    _require_sm100()
    import warnings

    import cutlass.cute as cute
    from cutlass.cutlass_dsl import Int32

    from cudnn.moe_ep._megamoe_backend.cutedsl_src._deps.pre_unification.comm.grid_sync import software_grid_sync
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.sm_dispatch.sync import EarlyTail
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.helpers.software_sync import SoftwareGridSync as MegaSync
    from cudnn.moe_ep._trt_blackwell.helpers.software_sync import SoftwareGridSync as TrtSync

    for sync_cls in (TrtSync, MegaSync):
        sync = sync_cls(barrier_id=1)

        @cute.kernel
        def _compile_const_cta_counts(counter, n_dyn):
            sync._grid_counter = counter.iterator
            cta = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]
            sync.sync(32, Int32(1), cta, tid)
            sync.sync(32, Int32(148), cta, tid)
            sync.sync(32, n_dyn, cta, tid)

        @cute.jit
        def _launch_compile_check(counter, n_dyn):
            _compile_const_cta_counts(counter, n_dyn).launch(grid=[1, 1, 1], block=[32, 1, 1])

        @cute.kernel
        def _two_round_barrier(counter, scratch, observed):
            sync._grid_counter = counter.iterator
            cta = cute.arch.block_idx()[0]
            tid = cute.arch.thread_idx()[0]
            if tid == Int32(0):
                scratch[cta] = cta + Int32(1)
            sync.sync(32, Int32(4), cta, tid)
            if tid == Int32(0):
                observed[cta] = scratch[0] + scratch[1] + scratch[2] + scratch[3]
            sync.sync(32, Int32(4), cta, tid)

        @cute.jit
        def _launch_two_round(counter, scratch, observed):
            _two_round_barrier(counter, scratch, observed).launch(grid=[4, 1, 1], block=[32, 1, 1])

        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        scratch = torch.zeros(4, dtype=torch.int32, device="cuda")
        observed = torch.zeros(4, dtype=torch.int32, device="cuda")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cute.compile(_launch_compile_check, cute.runtime.from_dlpack(counter), Int32(4))
            _launch_two_round(
                cute.runtime.from_dlpack(counter),
                cute.runtime.from_dlpack(scratch),
                cute.runtime.from_dlpack(observed),
            )
            torch.cuda.synchronize()
        overflow_warnings = [str(w.message) for w in caught if "TYPE_INT_LITERAL_OUT_OF_RANGE" in str(w.message)]
        assert not overflow_warnings, f"{sync_cls.__module__} emitted Int32 overflow warnings: {overflow_warnings}"
        assert observed.tolist() == [10, 10, 10, 10]
        assert counter.item() == 0

    tail = EarlyTail()
    tail.promised_launchable_sm_count = 148
    tail.grid_sync_barrier_id = 1
    tail.transfer_thread_count = 32

    @cute.kernel
    def _legacy_and_tail_check(counter, n_dyn):
        cta = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        software_grid_sync(counter, cta, 148, tid, num_threads=32, barrier_id=1)
        software_grid_sync(counter, cta, n_dyn, tid, num_threads=32, barrier_id=1)
        tail._linear_cta_idx = cta
        tail._transfer_warp_idx = cute.arch.warp_idx()
        tail._tail_grid(counter.iterator, tid, all_wait=False)
        tail._tail_grid(counter.iterator, tid, all_wait=True)

    @cute.jit
    def _launch_legacy_and_tail_check(counter, n_dyn):
        _legacy_and_tail_check(counter, n_dyn).launch(grid=[148, 1, 1], block=[32, 1, 1])

    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cute.compile(_launch_legacy_and_tail_check, cute.runtime.from_dlpack(counter), Int32(148))
    overflow_warnings = [str(w.message) for w in caught if "TYPE_INT_LITERAL_OUT_OF_RANGE" in str(w.message)]
    assert not overflow_warnings, f"software_grid_sync or EarlyTail emitted Int32 overflow warnings: {overflow_warnings}"


@pytest.mark.cpu_only_test
def test_nvfp4_auto_scaling_preset_and_defaults():
    """NVFP4 defaults all six scaling norms to auto (None); preset defaults to stateless exact current scaling; delayed/fused APIs are experimental."""
    from cudnn._api import api_info
    from cudnn.moe_ep import MoeEpNvfp4FusedForwardWeights, MoeEpNvfp4ScaleState

    dp_nvfp4 = MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4)
    for field_name in ("input_norm", "fc1_norm", "dy_norm", "dgu_norm", "x_wgrad_norm", "a_wgrad_norm"):
        assert getattr(dp_nvfp4, field_name) is None

    dp_preset = MoeEpDataPathConfig.nvfp4_training()
    assert dp_preset.compute_format is MoeFormat.NVFP4
    assert dp_preset.nvfp4_fused_forward is False
    assert dp_preset.stochastic_rounding is True
    assert dp_preset.rht_wgrad is True
    for field_name in ("input_norm", "fc1_norm", "dy_norm", "dgu_norm", "x_wgrad_norm", "a_wgrad_norm"):
        assert getattr(dp_preset, field_name) is None

    assert api_info(MoeEpNvfp4ScaleState.create).stability == "experimental"
    for method_name in ("from_master_2d", "from_logical", "from_trtllm"):
        assert api_info(getattr(MoeEpNvfp4FusedForwardWeights, method_name)).stability == "experimental"
    assert api_info(MoeEpNvfp4ForwardWeights.from_master_2d) is None
    assert api_info(MoeEpDataPathConfig.nvfp4_training) is None

    dp_mxfp8 = MoeEpDataPathConfig()
    for field_name in ("input_norm", "fc1_norm", "dy_norm", "dgu_norm", "x_wgrad_norm", "a_wgrad_norm"):
        assert getattr(dp_mxfp8, field_name) == 1.0
    for field_name in ("input_norm", "fc1_norm", "dy_norm", "dgu_norm", "x_wgrad_norm", "a_wgrad_norm"):
        with pytest.raises(ValueError, match="compute_format=MoeFormat.NVFP4"):
            MoeEpDataPathConfig(**{field_name: None})
    for field_name in ("input_norm", "fc1_norm"):
        with pytest.raises(ValueError, match="compute_format=MoeFormat.NVFP4"):
            MoeEpDataPathConfig(**{field_name: "weights"})


def test_nvfp4_hybrid_auto_scaling_defenses_graph_and_seq_grads():
    """Verify fused hybrid & unfused pure current-scaling, NaN/cold-expert defenses, CUDA Graph + auto rng_offset, and dw Sequence[Tensor]."""
    _require_sm100()
    import math
    from cudnn.moe_ep import MoeEpNvfp4ScaleState, nvfp4_moe_ep_apply

    t, e, h, i, k = 128, 8, 512, 256, 2
    g = torch.Generator(device="cuda").manual_seed(17)
    w1 = (torch.randn((e, 2 * i, h), generator=g, device="cuda", dtype=torch.bfloat16) / math.sqrt(h)).contiguous()
    w2 = (torch.randn((e, h, i), generator=g, device="cuda", dtype=torch.bfloat16) / math.sqrt(i)).contiguous()
    probs_full = torch.softmax(torch.randn((t, e), generator=g, device="cuda", dtype=torch.float32), dim=-1)
    topk_w, topk_i = torch.topk(probs_full, k=k, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).contiguous()
    topk_i = topk_i.to(torch.int32).contiguous()

    # 1. Fused hybrid + unfused pure current-scaling across wide dynamic range (zero host sync).
    for fused, recomp in ((False, False), (True, False), (True, True)):
        cfg = MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
            data_path=MoeEpDataPathConfig.nvfp4_training(nvfp4_fused_forward=fused, recompute_fc1=recomp, stochastic_rounding=False),
            validation_mode="trusted",
        )
        with MoeEp(cfg) as op:
            op.prepare_training(device="cuda")
            rec = op.alloc_training_forward_outputs()
            ss = MoeEpNvfp4ScaleState.create(e, "cuda") if fused else None
            fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=fused)
            dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device="cuda")
            dw2 = torch.empty((e, h, i), dtype=torch.float32, device="cuda")
            for scale in (1e-3, 1.0, 100.0):
                if ss is not None:
                    ss.reset()
                x = (torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16) * scale).contiguous()
                dy = (torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16) * scale).contiguous()
                op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
                op.training_backward(
                    dy, topk_i, topk_w, weights=bw, forward_record=rec, dw1=dw1, dw2=dw2, forward_weights=fw if recomp else None, scale_state=ss
                )
                torch.cuda.synchronize()
                prev_sync_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    y = op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
                    dx, dp, _ = op.training_backward(
                        dy,
                        topk_i,
                        topk_w,
                        weights=bw,
                        forward_record=rec,
                        dw1=dw1,
                        dw2=dw2,
                        forward_weights=fw if recomp else None,
                        scale_state=ss,
                    )
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)
                xr = x.float().detach().requires_grad_(True)
                pr = topk_w.float().detach().requires_grad_(True)
                w1r = w1.float().detach().requires_grad_(True)
                w2r = w2.float().detach().requires_grad_(True)
                ref_y = _ref_moe_swiglu(xr, w1r, w2r, topk_i, pr)
                ref_y.backward(dy.float())
                for got, want in ((y, ref_y), (dx, xr.grad), (dp, pr.grad), (dw1, w1r.grad), (dw2, w2r.grad)):
                    assert F.cosine_similarity(got.float().reshape(-1), want.reshape(-1), dim=0).item() > 0.93

    # 2. NaN/Inf + cold-expert defenses, CUDA Graph + auto rng_offset=None, and Sequence[Tensor] dw1/dw2.
    cfg_sr = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig.nvfp4_training(nvfp4_fused_forward=True, stochastic_rounding=True),
        validation_mode="trusted",
    )
    with MoeEp(cfg_sr) as op:
        op.prepare_training(device="cuda")
        rec = op.alloc_training_forward_outputs()
        bwd_out = op.alloc_training_backward_outputs(inline_wgrad=True)
        ss = MoeEpNvfp4ScaleState.create(e, "cuda", history_len=4, headroom=2.0)
        fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
        x = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16).contiguous()
        dy = torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16).contiguous()
        dw1 = torch.zeros((e, 2 * i, h), dtype=torch.float32, device="cuda")
        dw2 = torch.zeros((e, h, i), dtype=torch.float32, device="cuda")
        op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
        hist_e3 = ss.amax_history[:, 3].clone()
        norm_e3 = ss.fc1_norm_const[3].clone()
        # Cold expert 3 receives 0 routes -> history & norm remain intact.
        cold_i = torch.where(topk_i == 3, torch.zeros_like(topk_i), topk_i)
        op.training_forward(x, cold_i, topk_w, weights=fw, out=rec, scale_state=ss)
        assert torch.equal(ss.amax_history[:, 3], hist_e3)
        assert torch.equal(ss.fc1_norm_const[3], norm_e3)
        # NaN/Inf in X must never leak into amax_history or fc1_norm_const.
        x_bad = x.clone()
        x_bad[0, 0] = float("nan")
        x_bad[1, 0] = float("inf")
        op.training_forward(x_bad, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
        assert torch.isfinite(ss.amax_history).all()
        assert torch.isfinite(ss.fc1_norm_const).all() and (ss.fc1_norm_const > 0).all()

        # CUDA Graph capture/replay advances both ScaleState cursors (fc1 + dgu) and auto rng_offset=None.
        op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
        op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2, scale_state=ss)
        torch.cuda.synchronize()
        assert torch.isfinite(ss.dgu_amax_history).all() and (ss.dgu_norm_const > 0).all()
        # NaN/Inf and zero dy must never corrupt dgu_amax_history or dgu_norm_const.
        dgu_hist_before = ss.dgu_amax_history.clone()
        dgu_norm_before = ss.dgu_norm_const.clone()
        dy_zero = torch.zeros_like(dy)
        op.training_backward(dy_zero, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2, scale_state=ss)
        assert torch.equal(ss.dgu_amax_history, dgu_hist_before)
        assert torch.equal(ss.dgu_norm_const, dgu_norm_before)
        dy_bad = dy.clone()
        dy_bad[0, 0] = float("nan")
        dy_bad[1, 0] = float("inf")
        op.training_backward(dy_bad, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2, scale_state=ss)
        assert torch.isfinite(ss.dgu_amax_history).all()
        assert torch.isfinite(ss.dgu_norm_const).all() and (ss.dgu_norm_const > 0).all()

        # Negative cursors and caller-poisoned NaN/+Inf norms must never OOB or propagate.
        ss.cursor.fill_(-3)
        ss.dgu_cursor.fill_(-5)
        ss.fc1_norm_const.fill_(float("nan"))
        ss.dgu_norm_const.fill_(float("inf"))
        y_recov = op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
        dx_recov, dp_recov, _ = op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2, scale_state=ss)
        assert torch.isfinite(y_recov).all() and torch.isfinite(dx_recov).all() and torch.isfinite(dp_recov).all()
        assert torch.isfinite(ss.fc1_norm_const).all() and (ss.fc1_norm_const > 0).all()
        assert torch.isfinite(ss.dgu_norm_const).all() and (ss.dgu_norm_const > 0).all()

        c0 = int(ss.cursor.item())
        dc0 = int(ss.dgu_cursor.item())
        cg = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(cg):
                op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
                op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2, scale_state=ss)
            cg.replay()
            dx_r1 = bwd_out.grad_activation[:t].clone()
            cg.replay()
            dx_r2 = bwd_out.grad_activation[:t].clone()
            torch.cuda.synchronize()
            assert int(ss.cursor.item()) == c0 + 2
            assert int(ss.dgu_cursor.item()) == dc0 + 2
            assert not torch.equal(dx_r1, dx_r2)
        finally:
            cg.reset()

        # Sequence[Tensor] zero-copy slab and non-contiguous accumulate + autograd scale_state.
        op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, dw1=dw1, dw2=dw2, rng_offset=0)
        slab1 = torch.zeros_like(dw1)
        slab2 = torch.zeros_like(dw2)
        op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, dw1=list(slab1.unbind(0)), dw2=list(slab2.unbind(0)), rng_offset=0)
        assert torch.equal(slab1, dw1) and torch.equal(slab2, dw2)
        indiv1 = [torch.full((2 * i, h), 1.0, dtype=torch.float32, device="cuda") for _ in range(e)]
        indiv2 = [torch.full((h, i), -1.0, dtype=torch.float32, device="cuda") for _ in range(e)]
        op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, dw1=indiv1, dw2=indiv2, accumulate_wgrad=True, rng_offset=0)
        for ex in range(e):
            assert torch.allclose(indiv1[ex], dw1[ex] + 1.0, atol=1e-4, rtol=1e-4)
            assert torch.allclose(indiv2[ex], dw2[ex] - 1.0, atol=1e-4, rtol=1e-4)
        mg1 = list(torch.zeros_like(dw1).unbind(0))
        mg2 = list(torch.zeros_like(dw2).unbind(0))
        xr = x.detach().requires_grad_(True)
        pr = topk_w.detach().requires_grad_(True)
        y_ag = nvfp4_moe_ep_apply(xr, pr, w1, w2, topk_i, op, w1_main_grad=mg1, w2_main_grad=mg2, scale_state=ss)
        y_ag.backward(dy)
        assert torch.isfinite(xr.grad).all() and torch.isfinite(torch.stack(mg1)).all()


def test_nvfp4_exact_current_scaling_adversarial_paths_and_stability(caplog):
    """Verify exact 2-pass dGU current scaling on adversarial SwiGLU outliers, all tile/bounded/windowed/deferred paths, CUDA Graph, and experimental warnings."""
    _require_sm100()
    import logging
    import math
    from cudnn._experimental_warnings import _reset_experimental_api_warning_registry
    from cudnn.moe_ep import MoeEpNvfp4FusedForwardWeights, MoeEpNvfp4ScaleState, nvfp4_moe_ep_apply

    # 1. Production stateless path emits zero experimental warnings; fused/delayed APIs warn once.
    _reset_experimental_api_warning_registry()
    with caplog.at_level(logging.WARNING, logger="cudnn.moe_ep"):
        t, e, h, i, k = 2048, 8, 512, 256, 4
        g = torch.Generator(device="cuda").manual_seed(29)
        # Adversarial asymmetric SwiGLU (small/negative gate, 50x up) + correlated channels in W2/dY
        # where analytic dgu_norm underestimates max|dGU| by >50x, while exact 2-pass dGU stays accurate.
        w1_g = (torch.randn((e, i, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.01 - 0.02).contiguous()
        w1_u = (torch.randn((e, i, h), generator=g, device="cuda", dtype=torch.bfloat16) * 2.0).contiguous()
        w1 = torch.cat([w1_g, w1_u], dim=1).contiguous()
        w2_base = (torch.randn((e, 1, i), generator=g, device="cuda", dtype=torch.bfloat16) / math.sqrt(i)).expand(e, h, i)
        w2 = (w2_base + torch.randn((e, h, i), generator=g, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        x = (torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        dy = (
            torch.ones((t, h), device="cuda", dtype=torch.bfloat16) * 3.0 + torch.randn((t, h), generator=g, device="cuda", dtype=torch.bfloat16)
        ).contiguous()
        probs_full = torch.softmax(torch.randn((t, e), generator=g, device="cuda", dtype=torch.float32), dim=-1)
        topk_w, topk_i = torch.topk(probs_full, k=k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).contiguous()
        topk_i = topk_i.to(torch.int32).contiguous()

        cfg = MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
            data_path=MoeEpDataPathConfig.nvfp4_training(stochastic_rounding=False),
            validation_mode="trusted",
        )
        with MoeEp(cfg) as op:
            op.prepare_training(device="cuda")
            assert op._training_state.exact_dgu and op._training_state.bounded_groups and op._training_state.direct_pack_a
            fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)
            assert not any("experimental API" in rec.message for rec in caplog.records if rec.name.startswith("cudnn.moe_ep"))

            rec = op.alloc_training_forward_outputs()
            bwd_out = op.alloc_training_backward_outputs(inline_wgrad=True)
            dw1 = torch.empty((e, 2 * i, h), dtype=torch.float32, device="cuda")
            dw2 = torch.empty((e, h, i), dtype=torch.float32, device="cuda")
            y = op.training_forward(x, topk_i, topk_w, weights=fw, out=rec)
            dx, dp, _ = op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2)

            xr = x.float().detach().requires_grad_(True)
            pr = topk_w.float().detach().requires_grad_(True)
            w1r = w1.float().detach().requires_grad_(True)
            w2r = w2.float().detach().requires_grad_(True)
            ref_y = _ref_moe_swiglu(xr, w1r, w2r, topk_i, pr)
            ref_y.backward(dy.float())
            for got, want in ((y, ref_y), (dx, xr.grad), (dp, pr.grad), (dw1, w1r.grad), (dw2, w2r.grad)):
                assert F.cosine_similarity(got.float().reshape(-1), want.reshape(-1), dim=0).item() > 0.95

            # Deferred WGrad uses the exact finalized dgu_norm snapshot and matches inline WGrad.
            full_bwd = op.alloc_training_backward_outputs(inline_wgrad=False)
            dx_def, dp_def, operands = op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, out=full_bwd)
            dw1_def = torch.empty_like(dw1)
            dw2_def = torch.empty_like(dw2)
            op.training_wgrad(operands, dw1=dw1_def, dw2=dw2_def)
            assert torch.allclose(dx_def, dx, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dp_def, dp, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dw1_def, dw1, atol=1e-2, rtol=1e-2)
            assert torch.allclose(dw2_def, dw2, atol=1e-2, rtol=1e-2)

            # Zero dy must stay finite and produce zero gradients.
            dy_zero = torch.zeros_like(dy)
            dx0, dp0, _ = op.training_backward(dy_zero, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2)
            assert torch.equal(dx0, torch.zeros_like(dx0)) and torch.equal(dp0, torch.zeros_like(dp0))
            assert torch.equal(dw1, torch.zeros_like(dw1)) and torch.equal(dw2, torch.zeros_like(dw2))

            # CUDA Graph capture & replay with changed input values at fixed addresses, poisoned outputs, and zero host sync.
            x_buf = x.clone()
            dy_buf = dy.clone()
            op.training_forward(x_buf, topk_i, topk_w, weights=fw, out=rec)
            op.training_backward(dy_buf, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(cg):
                    prev_sync = torch.cuda.get_sync_debug_mode()
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        op.training_forward(x_buf, topk_i, topk_w, weights=fw, out=rec)
                        op.training_backward(dy_buf, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2)
                    finally:
                        torch.cuda.set_sync_debug_mode(prev_sync)
                x_buf.mul_(2.0)
                dy_buf.mul_(0.5)
                dw1.fill_(float("nan"))
                dw2.fill_(float("nan"))
                prev_sync = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    cg.replay()
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync)
                torch.cuda.synchronize()
                dx_cg = bwd_out.grad_activation[:t].clone()
                dw1_cg = dw1.clone()
                dw2_cg = dw2.clone()
            finally:
                cg.reset()
            op.training_forward(x_buf, topk_i, topk_w, weights=fw, out=rec)
            dx_eager, _, _ = op.training_backward(dy_buf, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2)
            assert torch.allclose(dx_cg, dx_eager, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dw1_cg, dw1, atol=1e-2, rtol=1e-2)
            assert torch.allclose(dw2_cg, dw2, atol=1e-2, rtol=1e-2)

            # scale_state is rejected on stateless unfused exact current scaling.
            ss = MoeEpNvfp4ScaleState.create(e, "cuda")
            with pytest.raises(ValueError, match="nvfp4_fused_forward=True"):
                op.training_forward(x, topk_i, topk_w, weights=fw, out=rec, scale_state=ss)
            with pytest.raises(ValueError, match="nvfp4_fused_forward=True"):
                op.training_backward(dy, topk_i, topk_w, weights=bw, forward_record=rec, out=bwd_out, dw1=dw1, dw2=dw2, scale_state=ss)
            with pytest.raises(ValueError, match="nvfp4_fused_forward=True"):
                nvfp4_moe_ep_apply(x.detach().requires_grad_(True), topk_w.detach().requires_grad_(True), w1, w2, topk_i, op, scale_state=ss)

        # Experimental APIs emit one-time warnings.
        MoeEpNvfp4FusedForwardWeights.from_master_2d(w1, w2)
        cfg_exp = MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=128),
            data_path=MoeEpDataPathConfig.nvfp4_training(nvfp4_fused_forward=True),
            validation_mode="trusted",
        )
        with MoeEp(cfg_exp) as op_exp:
            op_exp.prepare_training(device="cuda")
        exp_msgs = [rec.message for rec in caplog.records if "experimental API" in rec.message]
        assert "MoeEpNvfp4ScaleState is an experimental API" in exp_msgs
        assert "MoeEpNvfp4FusedForwardWeights is an experimental API" in exp_msgs
        assert "MoeEp(nvfp4_fused_forward=True) is an experimental API" in exp_msgs

    # 2. Scalar-fallback paths with ODD live_tiles (exercising _tile_run_pass1, _tile_run_pass2, and SliceCopyBf16)
    #    plus cold 0-token expert at small input scale (verifying cold expert never poisons a_wgrad_norm to 1.0).
    for t_s, e_s, h_s, i_s, scale_s in ((32, 3, 256, 256, 1.0), (200, 3, 256, 256, 1e-3), (200, 3, 256, 128, 1e-3)):
        g_s = torch.Generator(device="cuda").manual_seed(41 + i_s + t_s)
        w1_s = (torch.randn((e_s, 2 * i_s, h_s), generator=g_s, device="cuda", dtype=torch.bfloat16) / math.sqrt(h_s)).contiguous()
        w2_s = (torch.randn((e_s, h_s, i_s), generator=g_s, device="cuda", dtype=torch.bfloat16) / math.sqrt(i_s)).contiguous()
        x_s = (torch.randn((t_s, h_s), generator=g_s, device="cuda", dtype=torch.bfloat16) * scale_s).contiguous()
        dy_s = (torch.randn((t_s, h_s), generator=g_s, device="cuda", dtype=torch.bfloat16) * scale_s).contiguous()
        # Route all tokens to experts 0 and 1 (leaving expert 2 completely cold with 0 routes);
        # for t_s=200, k=2, expert 0 gets 300 routes (2 tiles) and expert 1 gets 100 routes (1 tile) => live_tiles == 3 (odd!).
        # For t_s=32, k=2, all 64 routes go to expert 0 => live_tiles == 1 (odd!).
        ti_s = torch.zeros((t_s, 2), dtype=torch.int32, device="cuda")
        if t_s > 32:
            ti_s[t_s // 2 :, 1] = 1
        tw_s = torch.full((t_s, 2), 0.5, dtype=torch.float32, device="cuda")
        cfg_s = MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e_s, hidden_size=h_s, intermediate_size=i_s, top_k=2),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=t_s),
            data_path=MoeEpDataPathConfig.nvfp4_training(stochastic_rounding=False),
            validation_mode="trusted",
        )
        with MoeEp(cfg_s) as op_s:
            op_s.prepare_training(device="cuda")
            assert op_s._training_state.exact_dgu and not op_s._training_state.bounded_groups
            fw_s, bw_s = MoeEpNvfp4ForwardWeights.from_master_2d(w1_s, w2_s, fused_forward=False)
            rec_s = op_s.alloc_training_forward_outputs()
            dw1_s = torch.empty((e_s, 2 * i_s, h_s), dtype=torch.float32, device="cuda")
            dw2_s = torch.empty((e_s, h_s, i_s), dtype=torch.float32, device="cuda")
            y_s = op_s.training_forward(x_s, ti_s, tw_s, weights=fw_s, out=rec_s)
            assert int(rec_s.expert_offsets[-1].item()) // 256 % 2 == 1
            dx_s, dp_s, _ = op_s.training_backward(dy_s, ti_s, tw_s, weights=bw_s, forward_record=rec_s, dw1=dw1_s, dw2=dw2_s)
        xr_s = x_s.float().detach().requires_grad_(True)
        pr_s = tw_s.float().detach().requires_grad_(True)
        w1r_s = w1_s.float().detach().requires_grad_(True)
        w2r_s = w2_s.float().detach().requires_grad_(True)
        ref_ys = _ref_moe_swiglu(xr_s, w1r_s, w2r_s, ti_s, pr_s)
        ref_ys.backward(dy_s.float())
        for got, want in ((y_s, ref_ys), (dx_s, xr_s.grad), (dp_s, pr_s.grad), (dw1_s, w1r_s.grad), (dw2_s, w2r_s.grad)):
            assert F.cosine_similarity(got.float().reshape(-1), want.reshape(-1), dim=0).item() > 0.93

    # 3. Windowed WGrad on exact_dgu=True (both balanced _single_window and skewed _has_tail flush + accumulate_wgrad).
    t_w, e_w, h_w, i_w, k_w = 2048, 32, 512, 256, 4
    g_w = torch.Generator(device="cuda").manual_seed(73)
    w1_w = (torch.randn((e_w, 2 * i_w, h_w), generator=g_w, device="cuda", dtype=torch.bfloat16) / math.sqrt(h_w)).contiguous()
    w2_w = (torch.randn((e_w, h_w, i_w), generator=g_w, device="cuda", dtype=torch.bfloat16) / math.sqrt(i_w)).contiguous()
    x_w = (torch.randn((t_w, h_w), generator=g_w, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    dy_w = (torch.randn((t_w, h_w), generator=g_w, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    tw_w = torch.full((t_w, k_w), 0.25, dtype=torch.float32, device="cuda")
    cfg_w = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e_w, hidden_size=h_w, intermediate_size=i_w, top_k=k_w),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t_w),
        data_path=MoeEpDataPathConfig.nvfp4_training(stochastic_rounding=False),
        validation_mode="trusted",
    )
    with MoeEp(cfg_w) as op_w:
        op_w.prepare_training(device="cuda")
        st_w = op_w._training_state
        assert st_w.exact_dgu and st_w.bounded_groups and st_w.windowed_wgrad and st_w.direct_pack_a
        fw_w, bw_w = MoeEpNvfp4ForwardWeights.from_master_2d(w1_w, w2_w, fused_forward=False)
        rec_w = op_w.alloc_training_forward_outputs()
        bout_w = op_w.alloc_training_backward_outputs(inline_wgrad=False)
        dw1_w = torch.empty((e_w, 2 * i_w, h_w), dtype=torch.float32, device="cuda")
        dw2_w = torch.empty((e_w, h_w, i_w), dtype=torch.float32, device="cuda")
        # Balanced (live_tiles == 32 <= window 48) and skewed (each expert gets 257 routes => 64 tiles > 48 window!).
        bal_ti = (torch.arange(t_w * k_w, dtype=torch.int32, device="cuda") % e_w).reshape(t_w, k_w).contiguous()
        # Skewed: give 257 routes to each of experts 0..30 (62 tiles) and remaining to expert 31 (1 tile) => 63 tiles > 48 window!
        skew_flat = torch.cat(
            [torch.full((257,), ex, dtype=torch.int32, device="cuda") for ex in range(31)]
            + [torch.full((t_w * k_w - 31 * 257,), 31, dtype=torch.int32, device="cuda")]
        )
        skew_ti = skew_flat.reshape(t_w, k_w).contiguous()
        for expect_tail, ti_case in ((False, bal_ti), (True, skew_ti)):
            op_w.training_forward(x_w, ti_case, tw_w, weights=fw_w, out=rec_w)
            live_t = int(rec_w.expert_offsets[-1].item()) // 256
            assert (live_t > st_w.window) is expect_tail
            dx_in, _, _ = op_w.training_backward(dy_w, ti_case, tw_w, weights=bw_w, forward_record=rec_w, dw1=dw1_w, dw2=dw2_w)
            dw1_acc = dw1_w.clone()
            dw2_acc = dw2_w.clone()
            op_w.training_backward(dy_w, ti_case, tw_w, weights=bw_w, forward_record=rec_w, dw1=dw1_acc, dw2=dw2_acc, accumulate_wgrad=True)
            assert torch.allclose(dw1_acc, 2.0 * dw1_w, atol=1e-2, rtol=1e-2)
            assert torch.allclose(dw2_acc, 2.0 * dw2_w, atol=1e-2, rtol=1e-2)
            dx_df, _, ops_w = op_w.training_backward(dy_w, ti_case, tw_w, weights=bw_w, forward_record=rec_w, out=bout_w)
            dw1_df = torch.empty_like(dw1_w)
            dw2_df = torch.empty_like(dw2_w)
            op_w.training_wgrad(ops_w, dw1=dw1_df, dw2=dw2_df)
            assert torch.allclose(dx_df, dx_in, atol=1e-3, rtol=1e-3)
            assert torch.allclose(dw1_df, dw1_w, atol=1e-2, rtol=1e-2)
            assert torch.allclose(dw2_df, dw2_w, atol=1e-2, rtol=1e-2)


def _small_nvfp4_problem(i=256, *, fused=False):
    t, e, h = 16, 2, 256
    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=2),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig.nvfp4_training(nvfp4_fused_forward=fused, stochastic_rounding=False),
    )
    x = torch.ones((t, h), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(e, device="cuda", dtype=torch.int32).repeat(t, 1)
    probs = torch.full((t, e), 0.5, device="cuda")
    w1 = torch.full((e, 2 * i, h), 1 / (64 * h), device="cuda")
    w2 = torch.full((e, h, i), 1 / h, device="cuda")
    return cfg, x, ids, probs, w1, w2


@pytest.mark.parametrize("i", [256, 96])
def test_nvfp4_zero_weight_route_preserves_small_dw2(i):
    """A routed expert with zero weighted A must not set the shared WGrad scale."""
    _require_sm100()
    from determinism_utils import assert_replays

    cfg, x, ids, probs, w1, w2 = _small_nvfp4_problem(i)
    probs[:, 0] = 1
    probs[:, 1] = 0
    with MoeEp(cfg) as op:
        op.prepare_training(device="cuda")
        fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=False)

        def run():
            rec = op.alloc_training_forward_outputs()
            y = op.training_forward(x, ids, probs, weights=fw, out=rec)
            dx, dp, operands = op.training_backward(x, ids, probs, weights=bw, forward_record=rec, rng_offset=0)
            dw1, dw2 = torch.empty_like(w1), torch.empty_like(w2)
            op.training_wgrad(operands, dw1=dw1, dw2=dw2)
            return dict(y=y, dx=dx, dp=dp, dw1=dw1, dw2=dw2, norms=rec.activation_norms, scales=torch.cat(operands.encoding_norms))

        result = assert_replays(run, repeats=3)
        # g = u = 1/64, dA = 1. A zero probability still has a nonzero derivative.
        g = torch.tensor(1 / 64, device="cuda")
        a = F.silu(g) * g
        torch.testing.assert_close(result["dw2"][0], (len(x) * a).expand_as(w2[0]), rtol=0.1, atol=0)
        assert not result["dw2"][1].count_nonzero()
        assert (result["dp"][:, 1] > 0).all()
        torch.testing.assert_close(result["norms"][0, 1], 672 / a)
        torch.testing.assert_close(result["scales"][2], 672 / (4 * a))
        torch.testing.assert_close(result["scales"][1], 672 / (F.silu(g) * (1 + g * torch.sigmoid(-g))))


def test_nvfp4_main_grad_list_mutation_cannot_redirect_backward():
    _require_sm100()
    from cudnn.moe_ep import nvfp4_moe_ep_apply

    cfg, x, ids, probs, w1, w2 = _small_nvfp4_problem()
    with MoeEp(cfg) as op:
        op.prepare_training(device="cuda")
        before = w1.clone(), w2.clone()
        dw1 = torch.zeros_like(w1)
        targets1, targets2 = list(dw1.unbind()), [torch.zeros_like(row) for row in w2]
        original2 = tuple(targets2)
        y = nvfp4_moe_ep_apply(x.requires_grad_(), probs, w1, w2, ids, op, w1_main_grad=targets1, w2_main_grad=targets2)
        targets1[:] = w1.unbind()
        targets2[:] = w2.unbind()
        y.backward(torch.ones_like(y))
        assert torch.equal(w1, before[0]) and torch.equal(w2, before[1])
        assert (dw1 > 0).all() and (torch.stack(original2) > 0).all()


def test_nvfp4_delayed_history_ages_only_on_valid_observations():
    _require_sm100()
    from cudnn.moe_ep import MoeEpNvfp4ScaleState

    cfg, x, ids, probs, w1, w2 = _small_nvfp4_problem(fused=True)
    with MoeEp(cfg) as op:
        op.prepare_training(device="cuda")
        fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(w1, w2, fused_forward=True)
        rec = op.alloc_training_forward_outputs()
        state = MoeEpNvfp4ScaleState.create(2, "cuda", history_len=2)
        # An outlier in slot 0 would survive forever if only odd steps have data.
        state.amax_history[:, 0] = 1e6
        state.dgu_amax_history.fill_(1e6)
        state.cursor.fill_(1)
        state.dgu_cursor.fill_(1)
        for step in range(3):
            routes = torch.ones_like(ids) if step == 1 else ids
            dy = torch.zeros_like(x) if step == 1 else x
            op.training_forward(x, routes, probs, weights=fw, out=rec, scale_state=state)
            op.training_backward(dy, routes, probs, weights=bw, forward_record=rec, scale_state=state)
            maxima = torch.stack((state.amax_history[:, 0].max(), state.dgu_amax_history.max()))
            if step < 2:
                assert (maxima == 1e6).all()
        assert ((maxima > 0) & (maxima < 1)).all()
        norms = torch.stack((state.fc1_norm_const[0], state.dgu_norm_const[0]))
        torch.testing.assert_close(norms, 672 / (state.headroom * maxima))
        assert state.cursor.item() == state.dgu_cursor.item() == 4
