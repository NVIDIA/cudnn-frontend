# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check batch-invariant format selection and training modes before CUDA initialization."""

from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from cudnn import BlockScaledTensor, MoeEp, MoeEpNativeWeightStorageMode, MoeEpTuningConfig, MoeFormat
from moe_ep.moe_ep_test_support import _moe_ep_config

pytestmark = [pytest.mark.cpu_only_test, pytest.mark.L0]


def _config(operand_format):
    return _moe_ep_config(
        num_experts=2, hidden_size=512, intermediate_size=512, top_k=2, max_tokens_per_rank=8, operand_format=operand_format, batch_invariant=True
    )


def test_activation_format_defaults_to_operand_format():
    config = _config(MoeFormat.MXFP8)
    assert config.data_path._activation_format is MoeFormat.MXFP8
    with pytest.raises(TypeError, match="activation_format"):
        replace(config.data_path, activation_format="bf16")
    with pytest.raises(ValueError, match="activation_format"):
        replace(config.data_path, activation_format=MoeFormat.MXFP8_E5M2)
    with pytest.raises(ValueError, match="batch_invariant=True"):
        replace(config, batch_invariant=False, data_path=replace(config.data_path, activation_format=MoeFormat.BF16))


def test_w8a16_rejects_late_topk():
    from cudnn.moe_ep import _backend
    from cudnn.moe_ep._config import resolve_moe_ep_config

    config = _config(MoeFormat.MXFP8)
    mixed = replace(config.data_path, activation_format=MoeFormat.BF16, apply_topk_in_fc1=False)
    with pytest.raises(ValueError, match="apply_topk_in_fc1=True"):
        _backend.validate_config(resolve_moe_ep_config(replace(config, data_path=mixed)))


def test_mixed_format_failure_identifies_activation_setting():
    config = _config(MoeFormat.MXFP8)
    mixed = replace(config.data_path, activation_format=MoeFormat.BF16)
    x = BlockScaledTensor(
        data=torch.empty((1, 512), dtype=torch.float8_e4m3fn),
        scale=torch.empty((1, 16), dtype=torch.float8_e8m0fnu),
        logical_shape=(1, 512),
        axis=1,
        format=MoeFormat.MXFP8,
    )
    with MoeEp(replace(config, data_path=mixed)) as op, pytest.raises(ValueError, match="activation_format='bf16'"):
        op(x, torch.empty(2, 512, 1024), torch.empty(2, 512, 512), torch.tensor([[0, 1]]), torch.ones(1, 2))


def test_bi_failed_prepare_keeps_workspace_for_close_retry(monkeypatch):
    from cudnn.moe_ep._config import resolve_moe_ep_config
    from cudnn.moe_ep._megamoe_backend import _bi_forward as bi

    runtime, workspace = Mock(), Mock()
    workspace.allocate_collectively.side_effect = RuntimeError("allocation failed")
    workspace.close.side_effect = [RuntimeError("cleanup failed"), None]
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(bi._ForwardPlan, "_compile", lambda self: ((10, 0), 1))
    monkeypatch.setattr(bi._ForwardPlan, "_requirements", lambda self: ())
    monkeypatch.setattr(bi, "get_runtime_manager", lambda: Mock(acquire=lambda config, device: runtime))
    monkeypatch.setattr(bi, "WorkspaceOwner", lambda requirements, handle: workspace)
    backend = bi.BatchInvariantForwardBackend(resolve_moe_ep_config(_config(MoeFormat.BF16)), torch.device("cuda", 0))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        backend.prepare_training()
    runtime.close.assert_not_called()
    backend.close()
    assert workspace.close.call_count == 2
    runtime.close.assert_called_once()


def test_bf16_training_rejects_discrete_weights_and_combined_wgrad():
    config = _config(MoeFormat.BF16)
    with MoeEp(config) as op, pytest.raises(NotImplementedError, match="enable_combine_wgrad"):
        op.prepare_training(enable_combine_wgrad=True)
    with MoeEp(replace(config, training_weight_storage_mode=MoeEpNativeWeightStorageMode.DISCRETE)) as op:
        with pytest.raises(NotImplementedError, match="training_weight_storage_mode"):
            op.prepare_training()


@pytest.mark.parametrize("operand_format", [MoeFormat.BF16, MoeFormat.NVFP4, MoeFormat.MXFP8])
def test_inference_autotune_requires_matching_mxfp8(operand_format):
    config = _config(operand_format)
    if operand_format is MoeFormat.MXFP8:
        config = replace(config, data_path=replace(config.data_path, activation_format=MoeFormat.BF16))
    with MoeEp(config) as op, pytest.raises(NotImplementedError, match="autotune_inference requires matching MXFP8"):
        op.autotune_inference(
            torch.empty(1, 512, dtype=torch.bfloat16),
            torch.empty(2, 512, 1024, dtype=torch.bfloat16),
            torch.empty(2, 512, 512, dtype=torch.bfloat16),
            torch.tensor([[0, 1]]),
            torch.ones(1, 2),
            candidates=[MoeEpTuningConfig()],
        )


@pytest.mark.parametrize("operand_format", [MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2, MoeFormat.NVFP4])
def test_bf16_activation_with_quantized_weights_is_inference_only(operand_format):
    config = _config(operand_format)
    mixed = replace(config.data_path, activation_format=MoeFormat.BF16, apply_topk_in_fc1=operand_format is not MoeFormat.NVFP4)
    with MoeEp(replace(config, data_path=mixed)) as op, pytest.raises(NotImplementedError, match="prepare_training"):
        op.prepare_training()
