# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and end-to-end GPU tests for W4A8 (MXFP4 x MXFP8) MegaMoE training."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from cudnn import (
    BlockScaledTensor,
    MoeEp,
    MoeEpBackwardWeightStaging,
    MoeEpBackwardWeights,
    MoeEpConfig,
    MoeEpDataPathConfig,
    MoeEpFc1WeightLayout,
    MoeEpForwardWeightStaging,
    MoeEpForwardWeights,
    MoeEpModelConfig,
    MoeEpNativeDiscreteBackwardWeights,
    MoeEpNativeDiscreteForwardWeights,
    MoeEpNativeDiscreteWeight,
    MoeEpNativeWeightLayout,
    MoeEpNativeWeightStorageMode,
    MoeEpParallelConfig,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingDiscreteWgradOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOutputs,
    MoeEpTuningConfig,
    MoeEpWgradLayout,
    MoeFormat,
    pack_backward_weights,
    pack_forward_weights,
)

_FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _is_blackwell_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) in ((10, 0), (10, 3))


def _require_blackwell() -> torch.device:
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    if not _is_blackwell_cuda():
        pytest.skip("W4A8 MegaMoE kernels require Blackwell SM100 or SM103")
    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    return torch.device("cuda", 0)


def _quantize_mxfp4_axis1(tensor: torch.Tensor) -> BlockScaledTensor:
    """Reference MXFP4 (E2M1 + UE8M0, block 32) quantization along axis=1."""

    assert tensor.ndim == 3
    e, k, n = tensor.shape
    assert k % 32 == 0
    x = tensor.float().permute(0, 2, 1).contiguous()  # (E, N, K)
    blocks = x.view(e, n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # UE8M0 power-of-two scale s = 2^(exp - 127) covering [-6, 6]
    safe = torch.where(amax > 0, amax / 6.0, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(safe)).clamp(-127, 127).to(torch.int32)
    scale_u8 = torch.where(amax > 0, (exp + 127).to(torch.uint8), torch.full_like(exp, 127, dtype=torch.uint8))
    scale_f32 = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    scaled = blocks / scale_f32.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs().clamp(max=6.0)
    levels = torch.tensor(_FP4_LEVELS, device=tensor.device, dtype=torch.float32)
    idx = (mag.unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    codes = (sign << 3) | idx  # (E, N, K//32, 32)
    codes_flat = codes.reshape(e, n, k)
    packed = (codes_flat[..., 0::2] & 0x0F) | ((codes_flat[..., 1::2] & 0x0F) << 4)  # (E, N, K//2)
    data = packed.permute(0, 2, 1).contiguous()  # (E, K//2, N)
    scale = scale_u8.permute(0, 2, 1).contiguous().view(torch.float8_e8m0fnu)  # (E, K//32, N)
    return BlockScaledTensor(data=data, scale=scale, format=MoeFormat.MXFP4, logical_shape=(e, k, n), axis=1)


def _quantize_mxfp8_axis1(tensor: torch.Tensor) -> BlockScaledTensor:
    """Reference MXFP8 (E4M3FN + UE8M0, block 32) quantization along axis=1."""

    assert tensor.ndim == 2
    t, h = tensor.shape
    assert h % 32 == 0
    blocks = tensor.float().view(t, h // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    safe = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(safe)).clamp(-127, 127).to(torch.int32)
    scale_u8 = torch.where(amax > 0, (exp + 127).to(torch.uint8), torch.full_like(exp, 127, dtype=torch.uint8))
    scale_f32 = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    data = (blocks / scale_f32.unsqueeze(-1)).reshape(t, h).to(torch.float8_e4m3fn).contiguous()
    scale = scale_u8.contiguous().view(torch.float8_e8m0fnu)
    return BlockScaledTensor(data=data, scale=scale, format=MoeFormat.MXFP8, logical_shape=(t, h), axis=1)


def _reference_moe_fwd_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    w1_fwd: torch.Tensor,
    w2_fwd: torch.Tensor,
    w1_bwd_t: torch.Tensor,
    w2_bwd_t: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_clamp: float | None = None,
):
    """Exact FP32 SwiGLU MoE reference over dequantized forward/backward weights."""

    t, h = x.shape
    e, _, two_i = w1_fwd.shape
    i = two_i // 2
    k = topk_idx.shape[1]

    y = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    dx = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    dprob = torch.zeros((t, k), device=x.device, dtype=torch.float32)
    dw1 = torch.zeros((e, h, 2 * i), device=x.device, dtype=torch.float32)
    dw2 = torch.zeros((e, i, h), device=x.device, dtype=torch.float32)

    x_f = x.float()
    dy_f = dy.float()
    w1_f = w1_fwd.float()
    w2_f = w2_fwd.float()
    w1_bt = w1_bwd_t.float()
    w2_bt = w2_bwd_t.float()

    for expert in range(e):
        mask = topk_idx == expert
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        if tok_ids.numel() == 0:
            continue
        xe = x_f[tok_ids]
        dye = dy_f[tok_ids]
        pe = topk_weights[tok_ids, slot_ids].float().unsqueeze(-1)

        pre = xe @ w1_f[expert]  # (M, 2I)
        gate_raw = pre[:, :i]
        up_raw = pre[:, i:]
        if gate_up_clamp is not None:
            gate = gate_raw.clamp(max=gate_up_clamp)
            up = up_raw.clamp(min=-gate_up_clamp, max=gate_up_clamp)
            dgate_mask = (gate_raw <= gate_up_clamp).float()
            dup_mask = ((up_raw >= -gate_up_clamp) & (up_raw <= gate_up_clamp)).float()
        else:
            gate = gate_raw
            up = up_raw
            dgate_mask = torch.ones_like(gate_raw)
            dup_mask = torch.ones_like(up_raw)

        sig = torch.sigmoid(gate)
        silu_gate = gate * sig
        act = silu_gate * up  # (M, I)
        h_mid = act * pe
        ye = h_mid @ w2_f[expert]  # (M, H)
        y.index_add_(0, tok_ids, ye)

        # Backward through W2^T
        d_h_mid = dye @ w2_bt[expert]  # (M, I)
        dprob[tok_ids, slot_ids] = (d_h_mid * act).sum(dim=-1)
        d_act = d_h_mid * pe
        d_up = d_act * silu_gate * dup_mask
        d_silu = d_act * up
        d_gate = d_silu * (sig * (1.0 + gate * (1.0 - sig))) * dgate_mask
        d_pre = torch.cat([d_gate, d_up], dim=-1)  # (M, 2I)

        dxe = d_pre @ w1_bt[expert]
        dx.index_add_(0, tok_ids, dxe)

        # WGrad with 32-column gate/up interleaving on dW1 to match MoeEp ABI
        d_pre_interleaved = torch.stack(
            [d_gate.view(-1, i // 32, 32), d_up.view(-1, i // 32, 32)],
            dim=2,
        ).reshape(-1, 2 * i)
        dw1[expert] = xe.t() @ d_pre_interleaved
        dw2[expert] = h_mid.t() @ dye

    return y, dx, dprob, dw1, dw2


def _cos_and_rel(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    rel = (a - b).norm().item() / max(b.norm().item(), 1e-8)
    return cos, rel


def _alloc_req_buffers(reqs, names, device, sym_bufs):
    out = {}
    for name in names:
        if name in sym_bufs:
            out[name] = sym_bufs[name]
            continue
        shape, stride, dtype, _align = reqs[name]
        out[name] = torch.empty_strided(shape, stride, dtype=dtype, device=device)
    return out


def _make_w4a8_weight_staging(e_local: int, hidden: int, intermediate: int, device: torch.device):
    fwd_staging = MoeEpForwardWeightStaging(
        fc1_payload=torch.empty((e_local, 2 * intermediate, hidden // 2), dtype=torch.uint8, device=device),
        fc1_scale=torch.empty((e_local, _round_up(2 * intermediate, 128) * _round_up(hidden // 32, 4)), dtype=torch.float8_e8m0fnu, device=device),
        fc2_payload=torch.empty((e_local, hidden, intermediate // 2), dtype=torch.uint8, device=device),
        fc2_scale=torch.empty((e_local, _round_up(hidden, 128) * _round_up(intermediate // 32, 4)), dtype=torch.float8_e8m0fnu, device=device),
    )
    bwd_staging = MoeEpBackwardWeightStaging(
        w2_transpose_payload=torch.empty((e_local, intermediate, hidden // 2), dtype=torch.uint8, device=device),
        w2_transpose_scale=torch.empty((e_local, _round_up(intermediate, 128) * _round_up(hidden // 32, 4)), dtype=torch.float8_e8m0fnu, device=device),
        w1_transpose_payload=torch.empty((e_local, hidden, intermediate), dtype=torch.uint8, device=device),
        w1_transpose_scale=torch.empty((e_local, _round_up(hidden, 128) * _round_up((2 * intermediate) // 32, 4)), dtype=torch.float8_e8m0fnu, device=device),
    )
    return fwd_staging, bwd_staging


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_mxfp4_block_scaled_tensor_and_pack_weights_cpu():
    torch.manual_seed(0)
    e, h, i = 4, 256, 256
    w1_ref = torch.randn((e, h, 2 * i)) * 0.5
    w2_ref = torch.randn((e, i, h)) * 0.5
    q_fc1 = _quantize_mxfp4_axis1(w1_ref)
    q_fc2 = _quantize_mxfp4_axis1(w2_ref)
    assert q_fc1.block_size == 32
    assert q_fc1.data.shape == (e, h // 2, 2 * i)
    assert q_fc1.scale.shape == (e, h // 32, 2 * i)
    dq1 = q_fc1.dequantize()
    assert dq1.shape == (e, h, 2 * i)
    cos, _ = _cos_and_rel(dq1, w1_ref)
    assert cos > 0.96

    q_w2t = _quantize_mxfp4_axis1(w2_ref.transpose(1, 2).contiguous())
    q_w1t = _quantize_mxfp4_axis1(w1_ref.transpose(1, 2).contiguous())

    fwd_staging, bwd_staging = _make_w4a8_weight_staging(e, h, i, torch.device("cpu"))
    native_fwd = pack_forward_weights(MoeEpForwardWeights(fc1=q_fc1, fc2=q_fc2), out=fwd_staging)
    native_bwd = pack_backward_weights(MoeEpBackwardWeights(w2_transpose=q_w2t, w1_transpose=q_w1t), out=bwd_staging)

    assert native_fwd.fc1.layout_id is MoeEpNativeWeightLayout.FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1
    assert native_fwd.fc2.layout_id is MoeEpNativeWeightLayout.FORWARD_FC2_W4A8_K_MAJOR_V1
    assert native_bwd.w2_transpose.layout_id is MoeEpNativeWeightLayout.BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1
    assert native_bwd.w1_transpose.layout_id is MoeEpNativeWeightLayout.BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1

    # Verify W2^T packing is exact transpose without altering nibble order
    torch.testing.assert_close(native_bwd.w2_transpose.payload, q_w2t.data.transpose(1, 2).contiguous())
    # Verify W1^T packing interleaves 16-byte (32 FP4 element) gate/up strips along K
    expected_w1t = q_w1t.data.view(e, 2, i // 32, 16, h).permute(0, 4, 2, 1, 3).reshape(e, h, i)
    torch.testing.assert_close(native_bwd.w1_transpose.payload, expected_w1t)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_w4a8_config_and_architecture_validation():
    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=8, hidden_size=512, intermediate_size=512, top_k=2),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=128),
        data_path=MoeEpDataPathConfig(
            operand_format=MoeFormat.MXFP4_MXFP8,
            combine_format=MoeFormat.MXFP8,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
        ),
        training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
    )
    assert cfg.data_path.operand_format is MoeFormat.MXFP4_MXFP8

    with pytest.raises(ValueError, match="combine_format or output_format"):
        MoeEpDataPathConfig(combine_format=MoeFormat.MXFP4)
    with pytest.raises(ValueError, match="combine_format or output_format"):
        MoeEpDataPathConfig(output_format=MoeFormat.MXFP4_MXFP8)
    with pytest.raises(ValueError, match="batch_invariant"):
        MoeEpConfig(
            model=MoeEpModelConfig(num_experts=8, hidden_size=512, intermediate_size=512, top_k=2),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=128),
            data_path=MoeEpDataPathConfig(operand_format=MoeFormat.MXFP4_MXFP8),
            batch_invariant=True,
        )

    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import BLACKWELL_SM100, BLACKWELL_SM103, RUBIN_SM107, architecture_for

    assert architecture_for((10, 0)) is BLACKWELL_SM100
    assert architecture_for((10, 3)) is BLACKWELL_SM103
    assert BLACKWELL_SM100.supports_w4a8 and BLACKWELL_SM103.supports_w4a8
    assert not RUBIN_SM107.supports_w4a8


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", [MoeFormat.BF16, MoeFormat.MXFP8])
@pytest.mark.parametrize("dgrad_optimization", ["baseline", "ds3_ep4_pattern"])
@pytest.mark.parametrize("gate_up_clamp", [None, 2.5])
def test_w4a8_moe_ep_training_end_to_end_ep1(combine_format, dgrad_optimization, gate_up_clamp):
    device = _require_blackwell()
    torch.manual_seed(2026)

    e, h, i, k = 8, 512, 512, 2
    max_t = 256
    t_actual = 137  # odd token count + partial capacity

    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=max_t),
        data_path=MoeEpDataPathConfig(
            operand_format=MoeFormat.MXFP4_MXFP8,
            combine_format=combine_format,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
            gate_up_clamp=gate_up_clamp,
        ),
        training_backward_tuning=MoeEpTuningConfig(dgrad_optimization=dgrad_optimization),
        validation_mode="trusted",
    )

    with MoeEp(config) as op:
        reqs = op.prepare_training(device=device)
        sym = op.training_symmetric_buffers()

        # Construct MXFP4 weights and pack allocation-free into native W4A8 storage
        w1_fp = torch.randn((e, h, 2 * i), device=device, dtype=torch.float32) * 0.25
        w2_fp = torch.randn((e, i, h), device=device, dtype=torch.float32) * 0.25
        q_fc1 = _quantize_mxfp4_axis1(w1_fp)
        q_fc2 = _quantize_mxfp4_axis1(w2_fp)
        q_w2t = _quantize_mxfp4_axis1(w2_fp.transpose(1, 2).contiguous())
        q_w1t = _quantize_mxfp4_axis1(w1_fp.transpose(1, 2).contiguous())
        fwd_staging, bwd_staging = _make_w4a8_weight_staging(e, h, i, device)
        native_fwd = op.pack_forward_weights(MoeEpForwardWeights(fc1=q_fc1, fc2=q_fc2), out=fwd_staging)
        native_bwd = op.pack_backward_weights(MoeEpBackwardWeights(w2_transpose=q_w2t, w1_transpose=q_w1t), out=bwd_staging)

        # Ragged routing leaving expert 7 completely empty
        perm = torch.argsort(torch.rand((t_actual, e - 1), device=device), dim=-1)
        topk_idx = perm[:, :k].to(torch.int32).contiguous()
        topk_weights = F.softmax(torch.randn((t_actual, k), device=device, dtype=torch.float32), dim=-1).contiguous()

        x_q = _quantize_mxfp8_axis1(torch.randn((t_actual, h), device=device, dtype=torch.float32) * 0.5)
        dy_q = _quantize_mxfp8_axis1(torch.randn((t_actual, h), device=device, dtype=torch.float32) * 0.5)

        fwd_bufs = _alloc_req_buffers(reqs, ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"), device, sym)
        bwd_bufs = _alloc_req_buffers(reqs, ("grad_activation", "dprob", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb"), device, sym)
        fwd_out = MoeEpTrainingForwardOutputs(**fwd_bufs)
        bwd_out = MoeEpTrainingBackwardOutputs(**bwd_bufs)
        dw1 = torch.empty((e, h, 2 * i), dtype=torch.bfloat16, device=device)
        dw2 = torch.empty((e, i, h), dtype=torch.bfloat16, device=device)
        wgrad_out = MoeEpTrainingWgradOutputs(fc1=dw1, fc2=dw2)

        # Warmup (compiles kernels)
        y = op.training_forward(x_q, topk_idx, topk_weights, weights=native_fwd, out=fwd_out)
        dx, dprob, wgrad_ops = op.training_backward(
            dy_q,
            topk_idx,
            topk_weights,
            weights=native_bwd,
            fc1_preact=fwd_out.fc1_preact,
            fc1_a=fwd_out.fc1_a,
            fc1_sfa=fwd_out.fc1_sfa,
            valid_route_counts=fwd_out.valid_route_counts,
            expert_offsets=fwd_out.expert_offsets,
            out=bwd_out,
        )
        op.training_wgrad(wgrad_ops, out=wgrad_out, accumulate=False)
        torch.cuda.synchronize(device)

        # Steady-state sync-free execution check (Hard Rule 1 / zero D2H syncs)
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            y = op.training_forward(x_q, topk_idx, topk_weights, weights=native_fwd, out=fwd_out)
            dx, dprob, wgrad_ops = op.training_backward(
                dy_q,
                topk_idx,
                topk_weights,
                weights=native_bwd,
                fc1_preact=fwd_out.fc1_preact,
                fc1_a=fwd_out.fc1_a,
                fc1_sfa=fwd_out.fc1_sfa,
                valid_route_counts=fwd_out.valid_route_counts,
                expert_offsets=fwd_out.expert_offsets,
                out=bwd_out,
            )
            op.training_wgrad(wgrad_ops, out=wgrad_out, accumulate=False)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)
        torch.cuda.synchronize(device)

        ref_y, ref_dx, ref_dprob, ref_dw1, ref_dw2 = _reference_moe_fwd_bwd(
            x_q.dequantize(),
            dy_q.dequantize(),
            q_fc1.dequantize(),
            q_fc2.dequantize(),
            q_w1t.dequantize(),
            q_w2t.dequantize(),
            topk_idx,
            topk_weights,
            gate_up_clamp=gate_up_clamp,
        )

        # Forward + backward + WGrad numerical parity vs exact dequantized FP32 reference
        y_cos, y_rel = _cos_and_rel(y, ref_y)
        dx_cos, dx_rel = _cos_and_rel(dx, ref_dx)
        dp_cos, dp_rel = _cos_and_rel(dprob, ref_dprob)
        dw1_cos, dw1_rel = _cos_and_rel(dw1, ref_dw1)
        dw2_cos, dw2_rel = _cos_and_rel(dw2, ref_dw2)

        assert y_cos > 0.995, f"Y cos={y_cos:.6f} rel={y_rel:.5f}"
        assert dx_cos > 0.995, f"dX cos={dx_cos:.6f} rel={dx_rel:.5f}"
        assert dp_cos > 0.999, f"dProb cos={dp_cos:.6f} rel={dp_rel:.5f}"
        assert dw1_cos > 0.990, f"dW1 cos={dw1_cos:.6f} rel={dw1_rel:.5f}"
        assert dw2_cos > 0.990, f"dW2 cos={dw2_cos:.6f} rel={dw2_rel:.5f}"
        # Empty expert 7 must produce exact zero weight gradients
        assert dw1[7].abs().max().item() == 0.0
        assert dw2[7].abs().max().item() == 0.0


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_cuda_graph_capture_replay_discrete_weights_and_compile_cache():
    device = _require_blackwell()
    torch.manual_seed(99)

    e, h, i, k = 8, 512, 512, 2
    max_t = 256
    t_run = 192

    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=max_t),
        data_path=MoeEpDataPathConfig(
            operand_format=MoeFormat.MXFP4_MXFP8,
            combine_format=MoeFormat.MXFP8,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
        ),
        training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
        training_weight_storage_mode=MoeEpNativeWeightStorageMode.DISCRETE,
    )

    with MoeEp(config) as op:
        reqs = op.prepare_training(device=device)
        sym = op.training_symmetric_buffers()

        w1_fp = torch.randn((e, h, 2 * i), device=device, dtype=torch.float32) * 0.25
        w2_fp = torch.randn((e, i, h), device=device, dtype=torch.float32) * 0.25
        q_fc1 = _quantize_mxfp4_axis1(w1_fp)
        q_fc2 = _quantize_mxfp4_axis1(w2_fp)
        q_w2t = _quantize_mxfp4_axis1(w2_fp.transpose(1, 2).contiguous())
        q_w1t = _quantize_mxfp4_axis1(w1_fp.transpose(1, 2).contiguous())
        fwd_staging, bwd_staging = _make_w4a8_weight_staging(e, h, i, device)
        native_fwd = pack_forward_weights(MoeEpForwardWeights(fc1=q_fc1, fc2=q_fc2), out=fwd_staging)
        native_bwd = pack_backward_weights(MoeEpBackwardWeights(w2_transpose=q_w2t, w1_transpose=q_w1t), out=bwd_staging)

        # Materialize per-expert discrete 256B-aligned allocations
        fc1_p_list = [native_fwd.fc1.payload[idx].clone() for idx in range(e)]
        fc1_s_list = [native_fwd.fc1.scale[idx].clone() for idx in range(e)]
        fc2_p_list = [native_fwd.fc2.payload[idx].clone() for idx in range(e)]
        fc2_s_list = [native_fwd.fc2.scale[idx].clone() for idx in range(e)]
        w2t_p_list = [native_bwd.w2_transpose.payload[idx].clone() for idx in range(e)]
        w2t_s_list = [native_bwd.w2_transpose.scale[idx].clone() for idx in range(e)]
        w1t_p_list = [native_bwd.w1_transpose.payload[idx].clone() for idx in range(e)]
        w1t_s_list = [native_bwd.w1_transpose.scale[idx].clone() for idx in range(e)]

        def ptr_table(tensors):
            return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device=device)

        disc_fwd = MoeEpNativeDiscreteForwardWeights(
            fc1=MoeEpNativeDiscreteWeight(
                ptr_table(fc1_p_list), ptr_table(fc1_s_list), MoeEpNativeWeightLayout.FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1, MoeFormat.MXFP4_MXFP8
            ),
            fc2=MoeEpNativeDiscreteWeight(
                ptr_table(fc2_p_list), ptr_table(fc2_s_list), MoeEpNativeWeightLayout.FORWARD_FC2_W4A8_K_MAJOR_V1, MoeFormat.MXFP4_MXFP8
            ),
        )
        disc_bwd = MoeEpNativeDiscreteBackwardWeights(
            w2_transpose=MoeEpNativeDiscreteWeight(
                ptr_table(w2t_p_list), ptr_table(w2t_s_list), MoeEpNativeWeightLayout.BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1, MoeFormat.MXFP4_MXFP8
            ),
            w1_transpose=MoeEpNativeDiscreteWeight(
                ptr_table(w1t_p_list),
                ptr_table(w1t_s_list),
                MoeEpNativeWeightLayout.BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1,
                MoeFormat.MXFP4_MXFP8,
            ),
        )

        x_in = torch.randn((t_run, h), device=device, dtype=torch.bfloat16) * 0.5
        dy_in = torch.randn((t_run, h), device=device, dtype=torch.bfloat16) * 0.5
        topk_idx = torch.argsort(torch.rand((t_run, e), device=device), dim=-1)[:, :k].to(torch.int32).contiguous()
        topk_weights = F.softmax(torch.randn((t_run, k), device=device, dtype=torch.float32), dim=-1).contiguous()

        fwd_bufs = _alloc_req_buffers(reqs, ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"), device, sym)
        bwd_bufs = _alloc_req_buffers(reqs, ("grad_activation", "dprob", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb"), device, sym)
        fwd_out = MoeEpTrainingForwardOutputs(**fwd_bufs)
        bwd_out = MoeEpTrainingBackwardOutputs(**bwd_bufs)
        # Test WEIGHT_ROW_MAJOR transposed gradient layout + float32 accumulation
        dw1_backing = torch.zeros((e, 2 * i, h), dtype=torch.float32, device=device)
        dw2_backing = torch.zeros((e, h, i), dtype=torch.float32, device=device)
        wgrad_out = MoeEpTrainingWgradOutputs(fc1=dw1_backing.transpose(1, 2), fc2=dw2_backing.transpose(1, 2))

        # Eager warmup
        op.training_forward(x_in, topk_idx, topk_weights, weights=disc_fwd, out=fwd_out)
        dx_e, dp_e, wops_e = op.training_backward(
            dy_in,
            topk_idx,
            topk_weights,
            weights=disc_bwd,
            fc1_preact=fwd_out.fc1_preact,
            fc1_a=fwd_out.fc1_a,
            fc1_sfa=fwd_out.fc1_sfa,
            valid_route_counts=fwd_out.valid_route_counts,
            expert_offsets=fwd_out.expert_offsets,
            out=bwd_out,
        )
        op.training_wgrad(wops_e, out=wgrad_out, accumulate=False)
        torch.cuda.synchronize(device)

        # Verify compile cache stability across varying routing & token counts (Rule 4)
        from cudnn.moe_ep._megamoe_backend.mxfp8 import _backward_compile, _compile, _wgrad_compile

        cache_before = (len(_compile._COMPILE_CACHE), len(_backward_compile._COMPILE_CACHE), len(_wgrad_compile._COMPILE_CACHE))
        alt_idx = torch.argsort(torch.rand((t_run - 17, e), device=device), dim=-1)[:, :k].to(torch.int32).contiguous()
        alt_w = F.softmax(torch.randn((t_run - 17, k), device=device, dtype=torch.float32), dim=-1).contiguous()
        op.training_forward(x_in[: t_run - 17].contiguous(), alt_idx, alt_w, weights=disc_fwd, out=fwd_out)
        _, _, wops_alt = op.training_backward(
            dy_in[: t_run - 17].contiguous(),
            alt_idx,
            alt_w,
            weights=disc_bwd,
            fc1_preact=fwd_out.fc1_preact,
            fc1_a=fwd_out.fc1_a,
            fc1_sfa=fwd_out.fc1_sfa,
            valid_route_counts=fwd_out.valid_route_counts,
            expert_offsets=fwd_out.expert_offsets,
            out=bwd_out,
        )
        op.training_wgrad(wops_alt, out=wgrad_out, accumulate=False)
        torch.cuda.synchronize(device)
        cache_after = (len(_compile._COMPILE_CACHE), len(_backward_compile._COMPILE_CACHE), len(_wgrad_compile._COMPILE_CACHE))
        assert cache_after == cache_before, f"Unexpected recompile: {cache_before} -> {cache_after}"

        # CUDA Graph capture + replay with poisoned outputs and mutated inputs
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=cap_stream):
                op.training_forward(x_in, topk_idx, topk_weights, weights=disc_fwd, out=fwd_out)
                _, _, wops_g = op.training_backward(
                    dy_in,
                    topk_idx,
                    topk_weights,
                    weights=disc_bwd,
                    fc1_preact=fwd_out.fc1_preact,
                    fc1_a=fwd_out.fc1_a,
                    fc1_sfa=fwd_out.fc1_sfa,
                    valid_route_counts=fwd_out.valid_route_counts,
                    expert_offsets=fwd_out.expert_offsets,
                    out=bwd_out,
                )
                op.training_wgrad(wops_g, out=wgrad_out, accumulate=False)
            cap_stream.synchronize()

            # Mutate inputs and poison all outputs before replay; order cap_stream behind default stream.
            x_in.copy_(torch.randn_like(x_in) * 0.5)
            dy_in.copy_(torch.randn_like(dy_in) * 0.5)
            bwd_out.grad_activation.zero_()
            bwd_out.dprob.zero_()
            dw1_backing.zero_()
            dw2_backing.zero_()

            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()
        finally:
            graph.reset()

        dx_graph = bwd_out.grad_activation[:t_run].clone()
        dp_graph = bwd_out.dprob[:t_run].clone()
        dw1_graph = dw1_backing.clone()
        dw2_graph = dw2_backing.clone()

        # Compare replayed outputs against eager run on the exact mutated inputs
        op.training_forward(x_in, topk_idx, topk_weights, weights=disc_fwd, out=fwd_out)
        dx_ref, dp_ref, wops_ref = op.training_backward(
            dy_in,
            topk_idx,
            topk_weights,
            weights=disc_bwd,
            fc1_preact=fwd_out.fc1_preact,
            fc1_a=fwd_out.fc1_a,
            fc1_sfa=fwd_out.fc1_sfa,
            valid_route_counts=fwd_out.valid_route_counts,
            expert_offsets=fwd_out.expert_offsets,
            out=bwd_out,
        )
        op.training_wgrad(wops_ref, out=wgrad_out, accumulate=False)
        torch.cuda.synchronize(device)

        assert dx_graph.float().abs().max().item() > 0
        assert dp_graph.float().abs().max().item() > 0
        assert dw1_graph.abs().max().item() > 0
        assert dw2_graph.abs().max().item() > 0
        torch.testing.assert_close(dx_graph, dx_ref, rtol=0, atol=0)
        torch.testing.assert_close(dp_graph, dp_ref, rtol=0, atol=0)
        torch.testing.assert_close(dw1_graph, dw1_backing, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dw2_graph, dw2_backing, rtol=1e-4, atol=1e-4)

        # Verify Blackwell WGrad accumulate=True (2x single step) and discrete WGrad outputs
        op.training_wgrad(wops_ref, out=wgrad_out, accumulate=True)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(dw1_backing, 2.0 * dw1_graph, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(dw2_backing, 2.0 * dw2_graph, rtol=1e-3, atol=1e-3)

        disc_dw1_list = [torch.zeros((h, 2 * i), dtype=torch.float32, device=device) for _ in range(e)]
        disc_dw2_list = [torch.zeros((i, h), dtype=torch.float32, device=device) for _ in range(e)]
        disc_wgrad_out = MoeEpTrainingDiscreteWgradOutputs(
            fc1_ptrs=ptr_table(disc_dw1_list),
            fc2_ptrs=ptr_table(disc_dw2_list),
            dtype=torch.float32,
            layout=MoeEpWgradLayout.GEMM_ROW_MAJOR,
        )
        op.training_wgrad(wops_ref, out=disc_wgrad_out, accumulate=False)
        torch.cuda.synchronize(device)
        for expert_idx in range(e):
            torch.testing.assert_close(disc_dw1_list[expert_idx], dw1_graph[expert_idx].transpose(0, 1), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(disc_dw2_list[expert_idx], dw2_graph[expert_idx].transpose(0, 1), rtol=1e-4, atol=1e-4)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", [MoeFormat.BF16, MoeFormat.MXFP8])
def test_w4a8_moe_ep_forward_phase_interleave_parity_and_graph(combine_format):
    """Blackwell W4A8 forward phase_interleave matches static output, feeds backward+WGrad, and replays under CUDA Graph.

    Uses enough experts/hidden tiles (> resident cluster count) with epi_flag_batch=(4, 2)
    so deferred consumer admission must publish FC1 completions immediately before
    blocking on consume_work() to avoid circular deadlock.
    """
    device = _require_blackwell()
    torch.manual_seed(2028)

    e, h, i, k = 16, 2048, 1024, 2
    max_t = 512
    t_run = 397

    def make_config(scheduling: str) -> MoeEpConfig:
        return MoeEpConfig(
            model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
            parallel=MoeEpParallelConfig(max_tokens_per_rank=max_t),
            data_path=MoeEpDataPathConfig(
                operand_format=MoeFormat.MXFP4_MXFP8,
                combine_format=combine_format,
                fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
                gate_up_clamp=2.5,
            ),
            training_forward_tuning=MoeEpTuningConfig(scheduling=scheduling, epi_flag_batch=(4, 2)),
            training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
            validation_mode="trusted",
        )

    w1_ref = torch.randn((e, h, 2 * i), device=device) * 0.25
    w2_ref = torch.randn((e, i, h), device=device) * 0.25
    q_fc1 = _quantize_mxfp4_axis1(w1_ref)
    q_fc2 = _quantize_mxfp4_axis1(w2_ref)
    q_w2t = _quantize_mxfp4_axis1(w2_ref.transpose(1, 2).contiguous())
    q_w1t = _quantize_mxfp4_axis1(w1_ref.transpose(1, 2).contiguous())
    fwd_staging, bwd_staging = _make_w4a8_weight_staging(e, h, i, device)
    native_fwd = pack_forward_weights(MoeEpForwardWeights(fc1=q_fc1, fc2=q_fc2), out=fwd_staging)
    native_bwd = pack_backward_weights(MoeEpBackwardWeights(w2_transpose=q_w2t, w1_transpose=q_w1t), out=bwd_staging)

    x_q = _quantize_mxfp8_axis1(torch.randn((t_run, h), device=device, dtype=torch.float32) * 0.5)
    topk_idx = torch.argsort(torch.rand((t_run, e), device=device), dim=-1)[:, :k].to(torch.int32).contiguous()
    topk_weights = F.softmax(torch.randn((t_run, k), device=device, dtype=torch.float32), dim=-1).contiguous()

    with MoeEp(make_config("static")) as op_ref:
        reqs_ref = op_ref.prepare_training(device=device)
        sym_ref = op_ref.training_symmetric_buffers()
        fwd_bufs_ref = _alloc_req_buffers(reqs_ref, ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"), device, sym_ref)
        fwd_out_ref = MoeEpTrainingForwardOutputs(**fwd_bufs_ref)
        op_ref.training_forward(x_q, topk_idx, topk_weights, weights=native_fwd, out=fwd_out_ref)
        torch.cuda.synchronize(device)
        y_static = fwd_out_ref.output[:t_run].clone()

    with MoeEp(make_config("phase_interleave")) as op:
        reqs = op.prepare_training(device=device)
        sym = op.training_symmetric_buffers()
        fwd_bufs = _alloc_req_buffers(reqs, ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"), device, sym)
        bwd_bufs = _alloc_req_buffers(reqs, ("grad_activation", "dprob", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb"), device, sym)
        fwd_out = MoeEpTrainingForwardOutputs(**fwd_bufs)
        bwd_out = MoeEpTrainingBackwardOutputs(**bwd_bufs)

        op.training_forward(x_q, topk_idx, topk_weights, weights=native_fwd, out=fwd_out)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(fwd_out.output[:t_run], y_static, rtol=0, atol=0)

        # Verify compile-cache stability across varying token counts (cutedsl-kernel-design)
        from cudnn.moe_ep._megamoe_backend.mxfp8 import _compile

        cache_before = len(_compile._COMPILE_CACHE)
        t_alt = t_run - 17
        x_alt = _quantize_mxfp8_axis1(torch.randn((t_alt, h), device=device, dtype=torch.float32) * 0.5)
        alt_idx = torch.argsort(torch.rand((t_alt, e), device=device), dim=-1)[:, :k].to(torch.int32).contiguous()
        alt_w = F.softmax(torch.randn((t_alt, k), device=device, dtype=torch.float32), dim=-1).contiguous()
        op.training_forward(x_alt, alt_idx, alt_w, weights=native_fwd, out=fwd_out)
        torch.cuda.synchronize(device)
        assert len(_compile._COMPILE_CACHE) == cache_before, "Unexpected forward phase_interleave recompile"

        # Warmup backward + CUDA Graph capture & replay with mutated BF16 inputs and poisoned outputs
        x_in = torch.randn((t_run, h), device=device, dtype=torch.bfloat16) * 0.5
        dy_in = torch.randn((t_run, h), device=device, dtype=torch.bfloat16) * 0.5
        op.training_forward(x_in, topk_idx, topk_weights, weights=native_fwd, out=fwd_out)
        op.training_backward(
            dy_in,
            topk_idx,
            topk_weights,
            weights=native_bwd,
            fc1_preact=fwd_out.fc1_preact,
            fc1_a=fwd_out.fc1_a,
            fc1_sfa=fwd_out.fc1_sfa,
            valid_route_counts=fwd_out.valid_route_counts,
            expert_offsets=fwd_out.expert_offsets,
            out=bwd_out,
        )
        torch.cuda.synchronize(device)

        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=cap_stream):
                op.training_forward(x_in, topk_idx, topk_weights, weights=native_fwd, out=fwd_out)
                op.training_backward(
                    dy_in,
                    topk_idx,
                    topk_weights,
                    weights=native_bwd,
                    fc1_preact=fwd_out.fc1_preact,
                    fc1_a=fwd_out.fc1_a,
                    fc1_sfa=fwd_out.fc1_sfa,
                    valid_route_counts=fwd_out.valid_route_counts,
                    expert_offsets=fwd_out.expert_offsets,
                    out=bwd_out,
                )

            x_in.copy_(torch.randn_like(x_in) * 0.5)
            dy_in.copy_(torch.randn_like(dy_in) * 0.5)
            fwd_out.output.zero_()
            bwd_out.grad_activation.zero_()
            bwd_out.dprob.zero_()

            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()
        finally:
            graph.reset()

        y_graph = fwd_out.output[:t_run].clone()
        dx_graph = bwd_out.grad_activation[:t_run].clone()
        dp_graph = bwd_out.dprob[:t_run].clone()

        op.training_forward(x_in, topk_idx, topk_weights, weights=native_fwd, out=fwd_out)
        op.training_backward(
            dy_in,
            topk_idx,
            topk_weights,
            weights=native_bwd,
            fc1_preact=fwd_out.fc1_preact,
            fc1_a=fwd_out.fc1_a,
            fc1_sfa=fwd_out.fc1_sfa,
            valid_route_counts=fwd_out.valid_route_counts,
            expert_offsets=fwd_out.expert_offsets,
            out=bwd_out,
        )
        torch.cuda.synchronize(device)
        assert y_graph.float().abs().max().item() > 0
        assert dx_graph.float().abs().max().item() > 0
        torch.testing.assert_close(y_graph, fwd_out.output[:t_run], rtol=0, atol=0)
        torch.testing.assert_close(dx_graph, bwd_out.grad_activation[:t_run], rtol=0, atol=0)
        # dprob reduces across intermediate N-tiles via FP32 atomicAdd, so replay order can differ by ~1 ULP.
        torch.testing.assert_close(dp_graph, bwd_out.dprob[:t_run], rtol=1e-4, atol=1e-3)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_pack_dynamic_tiles_and_graph(monkeypatch):
    from determinism_utils import assert_bitwise, assert_replays
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_weights as packing

    device = _require_blackwell()
    monkeypatch.setattr(packing, "_PACK_KERNELS", {})
    torch.manual_seed(2026)

    def source(e, rows, cols):
        return BlockScaledTensor(
            torch.randint(256, (e, rows // 2, cols), device=device, dtype=torch.uint8),
            torch.randint(255, (e, rows // 32, cols), device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            MoeFormat.MXFP4,
            (e, rows, cols),
            axis=1,
        )

    # The last shape also exercises the half-tile fallback for H/2 and I/2.
    for e, h, i in ((1, 256, 256), (3, 768, 512), (2, 384, 384)):
        fwd = MoeEpForwardWeights(source(e, h, 2 * i), source(e, i, h))
        bwd = MoeEpBackwardWeights(source(e, h, i), source(e, 2 * i, h))
        dst_f, dst_b = _make_w4a8_weight_staging(e, h, i, device)

        def pack():
            pack_forward_weights(fwd, out=dst_f)
            pack_backward_weights(bwd, out=dst_b)

        outputs = {key: t.view(torch.uint8) for obj in (dst_f, dst_b) for key, t in vars(obj).items()}
        pack()
        assert len(packing._PACK_KERNELS) == 3
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                pack()
            for matrix in (fwd.fc1, fwd.fc2, bwd.w2_transpose, bwd.w1_transpose):
                matrix.data.bitwise_xor_(0xA5)
                matrix.scale.view(torch.uint8).bitwise_xor_(0x5A)

            # Use the original strided PyTorch copies as an independent oracle.
            with monkeypatch.context() as ref:
                ref.setattr(packing, "_pack_w4a8", lambda *args: False)
                pack()
                expected = {k: v.clone() for k, v in outputs.items()}

            def replay():
                for tensor in outputs.values():
                    tensor.fill_(0xFF)
                graph.replay()
                return outputs

            assert_bitwise(assert_replays(replay), expected)
            assert len(packing._PACK_KERNELS) == 3
        finally:
            graph.reset()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_pack_unaligned_source_fallback():
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_weights as packing

    device = _require_blackwell()
    src = torch.randint(256, (128 * 256 + 1,), device=device, dtype=torch.uint8)[1:].view(1, 128, 256)
    dst = torch.empty((1, 256, 128), device=device, dtype=torch.uint8)
    sf = torch.zeros(1, 8, 256, device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w = BlockScaledTensor(src, sf, MoeFormat.MXFP4, (1, 256, 256), axis=1)
    assert not packing._pack_w4a8(dst, torch.empty_like(sf), w, "forward")
    packing._copy_gate_up_interleaved_w4a8_forward(dst, src, 128)
    assert torch.equal(dst, src.view(1, 128, 2, 4, 32).permute(0, 3, 2, 4, 1).reshape_as(dst))


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_w4a8_inline_wgrad_saved_state_and_cold_expert_contracts():
    """Positive parity + CUDA Graph replay for enable_inline_wgrad, saved_state, and cold-expert overwrite/accumulate."""
    device = _require_blackwell()
    torch.manual_seed(2029)
    e, h, i, k, t_run = 8, 512, 512, 2, 96
    config = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=e, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(max_tokens_per_rank=128),
        data_path=MoeEpDataPathConfig(operand_format=MoeFormat.MXFP4_MXFP8, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
        training_forward_tuning=MoeEpTuningConfig(scheduling="phase_interleave"),
        training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="rolling"),
        validation_mode="trusted",
    )
    w1_master = torch.randn((e, 2 * i, h), device=device, dtype=torch.bfloat16) * 0.25
    w2_master = torch.randn((e, h, i), device=device, dtype=torch.bfloat16) * 0.25
    x = torch.randn((t_run, h), device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn((t_run, h), device=device, dtype=torch.bfloat16) * 0.5
    # Leave expert 7 cold to verify NaN-poisoned overwrite and sentinel preservation
    idx = torch.argsort(torch.rand((t_run, e - 1), device=device), dim=-1)[:, :k].to(torch.int32).contiguous()
    probs = F.softmax(torch.randn((t_run, k), device=device, dtype=torch.float32), dim=-1).contiguous()

    with MoeEp(config) as op_deferred, MoeEp(config) as op_inline:
        reqs = op_deferred.prepare_training(device=device)
        sym_d = op_deferred.training_symmetric_buffers()
        weights = op_deferred.quantize_weights(w1_master, w2_master)
        fwd_d = MoeEpTrainingForwardOutputs(
            **_alloc_req_buffers(reqs, ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"), device, sym_d)
        )
        bwd_d = MoeEpTrainingBackwardOutputs(
            **_alloc_req_buffers(reqs, ("grad_activation", "dprob", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb"), device, sym_d)
        )
        dw_d = MoeEpTrainingWgradOutputs(
            torch.full((e, h, 2 * i), float("nan"), dtype=torch.float32, device=device), torch.full((e, i, h), float("nan"), dtype=torch.float32, device=device)
        )

        op_deferred.training_forward(x, idx, probs, weights=weights.forward, out=fwd_d)
        dx_ref, dp_ref, operands = op_deferred.training_backward(dy, idx, probs, weights=weights.backward, saved_state=fwd_d.saved_state(), out=bwd_d)
        op_deferred.training_wgrad(operands, out=dw_d, accumulate=False)
        torch.cuda.synchronize(device)
        assert dw_d.fc1[7].abs().max().item() == 0.0 and dw_d.fc2[7].abs().max().item() == 0.0

        reqs_i = op_inline.prepare_training(device=device, enable_inline_wgrad=True)
        sym_i = op_inline.training_symmetric_buffers()
        fwd_i = MoeEpTrainingForwardOutputs(
            **_alloc_req_buffers(reqs_i, ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"), device, sym_i)
        )
        bwd_i = MoeEpTrainingBackwardOutputs(grad_activation=sym_i["grad_activation"], dprob=sym_i["dprob"])
        dw_i = MoeEpTrainingWgradOutputs(
            torch.full((e, h, 2 * i), float("nan"), dtype=torch.float32, device=device), torch.full((e, i, h), float("nan"), dtype=torch.float32, device=device)
        )

        op_inline.training_forward(x, idx, probs, weights=weights.forward, out=fwd_i)
        dx_in, dp_in = op_inline.training_backward_with_wgrad(
            dy,
            idx,
            probs,
            weights=weights.backward,
            fc1_preact=fwd_i.fc1_preact,
            fc1_a=fwd_i.fc1_a,
            fc1_sfa=fwd_i.fc1_sfa,
            valid_route_counts=fwd_i.valid_route_counts,
            expert_offsets=fwd_i.expert_offsets,
            out=bwd_i,
            wgrad_out=dw_i,
            accumulate=False,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(dx_in, dx_ref, rtol=0, atol=0)
        torch.testing.assert_close(dp_in, dp_ref, rtol=1e-4, atol=1e-3)
        torch.testing.assert_close(dw_i.fc1, dw_d.fc1, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dw_i.fc2, dw_d.fc2, rtol=1e-4, atol=1e-4)

        # Sentinel in cold expert 7 must be preserved under accumulate=True
        dw_i.fc1[7].fill_(3.25)
        dw_i.fc2[7].fill_(-1.5)
        op_inline.training_backward_with_wgrad(
            dy,
            idx,
            probs,
            weights=weights.backward,
            fc1_preact=fwd_i.fc1_preact,
            fc1_a=fwd_i.fc1_a,
            fc1_sfa=fwd_i.fc1_sfa,
            valid_route_counts=fwd_i.valid_route_counts,
            expert_offsets=fwd_i.expert_offsets,
            out=bwd_i,
            wgrad_out=dw_i,
            accumulate=True,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(dw_i.fc1[7], torch.full_like(dw_i.fc1[7], 3.25), rtol=0, atol=0)
        torch.testing.assert_close(dw_i.fc2[7], torch.full_like(dw_i.fc2[7], -1.5), rtol=0, atol=0)
        torch.testing.assert_close(dw_i.fc1[:7], 2.0 * dw_d.fc1[:7], rtol=1e-3, atol=1e-3)

        # CUDA Graph capture + replay for inline WGrad
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=cap_stream):
                op_inline.training_forward(x, idx, probs, weights=weights.forward, out=fwd_i)
                op_inline.training_backward_with_wgrad(
                    dy,
                    idx,
                    probs,
                    weights=weights.backward,
                    fc1_preact=fwd_i.fc1_preact,
                    fc1_a=fwd_i.fc1_a,
                    fc1_sfa=fwd_i.fc1_sfa,
                    valid_route_counts=fwd_i.valid_route_counts,
                    expert_offsets=fwd_i.expert_offsets,
                    out=bwd_i,
                    wgrad_out=dw_i,
                    accumulate=False,
                )
            dw_i.fc1.zero_()
            dw_i.fc2.zero_()
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()
            torch.testing.assert_close(dw_i.fc1, dw_d.fc1, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(dw_i.fc2, dw_d.fc2, rtol=1e-4, atol=1e-4)
        finally:
            graph.reset()
