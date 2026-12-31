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


def test_bf16_training_rejects_shared_expert_before_device_setup():
    with MoeEp(_config(MoeFormat.BF16)) as op:
        with pytest.raises(NotImplementedError, match="Shared Expert"):
            op.prepare_training(device="cpu", enable_shared_expert=True)


def test_activation_format_defaults_to_operand_format():
    config = _config(MoeFormat.MXFP8)
    assert config.data_path._activation_format is MoeFormat.MXFP8
    with pytest.raises(TypeError, match="activation_format"):
        replace(config.data_path, activation_format="bf16")
    with pytest.raises(ValueError, match="activation_format"):
        replace(config.data_path, activation_format=MoeFormat.MXFP8_E5M2)
    with pytest.raises(ValueError, match="batch_invariant=True"):
        replace(config, batch_invariant=False, data_path=replace(config.data_path, activation_format=MoeFormat.BF16))


@pytest.mark.parametrize("scale", [None, True, 0, -1, 1e-60, 1e40, float("nan"), float("inf")])
def test_pointwise_clamp_requires_positive_finite_fp32(scale):
    with pytest.raises(ValueError, match="tanh_clamp_scale"):
        replace(_config(MoeFormat.BF16).data_path, act_func="tanh_clamp_srelu_act", tanh_clamp_scale=scale)


def test_bi_rejects_unsupported_sm107_compiler_before_occupancy_probe(monkeypatch):
    from cudnn.frost import buffers
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_environment

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 7))
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (12, 9))
    with pytest.raises(RuntimeError, match="SM107.*13.4.*12.9"):
        prepare_environment(torch.device("cuda", 0), batch_invariant=True)


def test_pointwise_bf16_config_and_weight_contract():
    config = _config(MoeFormat.BF16)
    path = replace(config.data_path, act_func="srelu")
    with pytest.raises(ValueError, match="act_func"):
        replace(path, act_func="relu")
    with pytest.raises(ValueError, match="operand_format"):
        replace(path, operand_format=MoeFormat.MXFP8)
    with pytest.raises(ValueError, match="apply_topk_in_fc1"):
        replace(path, apply_topk_in_fc1=False)
    with pytest.raises(ValueError, match="gate_up_clamp"):
        replace(path, gate_up_clamp=1.0)
    with pytest.raises(ValueError, match="tanh_clamp_scale"):
        replace(path, tanh_clamp_scale=16.0)
    with pytest.raises(ValueError, match="batch_invariant=True"):
        replace(config, data_path=path, batch_invariant=False)
    with MoeEp(replace(config, data_path=path)) as op, pytest.raises(ValueError, match="fc1_weight"):
        op(torch.empty(1, 512), torch.empty(2, 512, 1024), torch.empty(2, 512, 512), torch.tensor([[0, 1]]), torch.ones(1, 2))


def test_fp32_only_selects_pointwise_output():
    path = _config(MoeFormat.BF16).data_path
    with pytest.raises(ValueError, match="output_format"):
        replace(path, output_format=MoeFormat.FP32)
    for field in ("operand_format", "activation_format", "combine_format"):
        with pytest.raises(ValueError, match="output_format"):
            replace(path, act_func="identity", **{field: MoeFormat.FP32})
    with pytest.raises(ValueError, match="BlockScaledTensor"):
        BlockScaledTensor(torch.empty(1), torch.empty(1), MoeFormat.FP32, (1,))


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


def test_bi_inference_retries_request_preflight_after_pack_failure(monkeypatch):
    from cudnn.moe_ep import _validation
    from cudnn.moe_ep._megamoe_backend import _bi_forward as bi

    dist = torch.distributed
    group = Mock(spec=dist.ProcessGroup, bound_device_id=None)
    config = _config(MoeFormat.BF16)
    config = replace(config, parallel=replace(config.parallel, ep_group=group))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, index: index)
    messages = []

    def gather(output, value, *, group):
        messages.append(value)
        output[:] = [value, None]  # Only rank 0 fails. The peer reports success.

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(_validation, "_tensor_device", lambda tensor: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Mock(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    # Use CPU storage for real weight packing and input staging.
    launch = Mock()

    def prepare_plan(plan):
        plan.kernel = Mock(get_workspace_sizes=lambda: (4, 4))
        plan.quantize = plan.peer = None
        plan.run = launch
        plan._event = Mock()
        requirements = plan._requirements()
        plan.local = {r.name: torch.zeros(r.nbytes, dtype=torch.uint8) for r in requirements.local_regions}
        plan.symmetric = {r.name: torch.zeros(r.nbytes, dtype=torch.uint8) for r in requirements.symmetric_regions}
        plan.output = plan.symmetric["output"].view(torch.bfloat16).view(plan.capacity, plan.hidden)

    monkeypatch.setattr(bi._ForwardPlan, "prepare", prepare_plan)
    x = torch.zeros(1, 512, dtype=torch.bfloat16)
    w1 = torch.zeros(1, 512, 1024, dtype=torch.bfloat16)
    w2 = torch.zeros(1, 512, 512, dtype=torch.bfloat16)
    routes = (torch.tensor([[0, 1]]), torch.ones(1, 2))

    with MoeEp(config) as op:
        with monkeypatch.context() as fault, pytest.raises(ValueError, match="first pack failed"):
            fault.setattr(bi.BiWeights, "prepare", Mock(side_effect=ValueError("first pack failed")))
            op(x, w1, w2, *routes)
        assert messages[-1].message == "first pack failed"

        messages.clear()
        with pytest.raises(ValueError, match="fc1_weight"):
            op(x, w1[:0], w2, *routes)
        assert messages and "fc1_weight" in messages[-1].message
        launch.assert_not_called()

        prepare = bi.BiWeights.prepare
        monkeypatch.setattr(bi.BiWeights, "prepare", lambda self, request: prepare(self, replace(request, device=x.device)))
        messages.clear()
        op(x, w1, w2, *routes)
        assert messages
        launch.assert_called_once()

        messages.clear()
        op(x, w1, w2, *routes)
        assert launch.call_count == 2
        assert not messages

        # The tensor object and version can survive a storage replacement.
        torch.utils.swap_tensors(routes[0], torch.tensor([[-1, 1]]))
        with pytest.raises(ValueError, match="topk_idx"):
            op(x, w1, w2, *routes)

        # Capture skips device-value reads. The next eager call must still
        # validate a routing tensor first seen during capture.
        bad_ids = -torch.ones_like(routes[0])
        with monkeypatch.context() as capture:
            capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            op(x, w1, w2, bad_ids, routes[1])
        with pytest.raises(ValueError, match="topk_idx"):
            op(x, w1, w2, bad_ids, routes[1])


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
