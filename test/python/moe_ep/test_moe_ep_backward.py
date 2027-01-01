# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stateless MoE EP training contracts."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import cudnn
import pytest
import torch
import torch.multiprocessing as mp

from cudnn.moe_ep import (
    BlockScaledTensor,
    MoeEp,
    MoeEpBackwardWeightStaging,
    MoeEpBackwardWeights,
    MoeEpForwardWeights,
    MoeEpNativeBackwardWeights,
    MoeEpNativeDiscreteBackwardWeights,
    MoeEpNativeDiscreteForwardWeights,
    MoeEpNativeDiscreteWeight,
    MoeEpNativeForwardWeights,
    MoeEpNativeWeight,
    MoeEpNativeWeightLayout,
    MoeEpNativeWeightStorageMode,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOperands,
    MoeFormat,
    pack_backward_weights,
    pack_forward_weights,
)
from cudnn.moe_ep._contracts import _TrainingPreflightError
from cudnn.moe_ep._megamoe_backend.mxfp8._training_resources import (
    _Mxfp8TrainingState,
    _build_training_abi_facts,
    _harmonize_symmetric_regions,
    _reduce_symmetric_region_sizes,
)
from cudnn.moe_ep._megamoe_backend.mxfp8._training_execute import _stage_input
from cudnn.moe_ep._megamoe_backend.mxfp8._training_weights import (
    backward_discrete_native_to_kernel,
    backward_native_to_kernel,
    forward_discrete_native_to_kernel,
    forward_native_to_kernel,
)
from cudnn.moe_ep._megamoe_backend.mxfp8._training_wgrad import (
    assemble_training_wgrad_operands,
)
from cudnn.moe_ep._megamoe_backend._workspace import (
    BufferRegion,
    WorkspaceRequirements,
    WorkspaceViews,
)
from cudnn.moe_ep._megamoe_backend.mxfp8._fingerprint import canonical_json_sha256
from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig
from cudnn.moe_ep._validation import (
    validate_native_backward_weights,
    validate_native_discrete_backward_weights,
    validate_native_discrete_forward_weights,
    validate_native_forward_weights,
    validate_training_backward_outputs,
    validate_training_forward_outputs,
    validate_training_forward_state,
    validate_training_input,
    validate_training_non_aliasing,
)
from cudnn.moe_ep.api import _resolve_training_device
from determinism_utils import assert_bitwise, snapshot
from moe_ep.moe_ep_distributed_workers import (
    _distributed_backward_worker,
    _distributed_ds3_numerics_worker,
    _distributed_training_preflight_worker,
    _run_backward_reference_case,
)
from moe_ep.moe_ep_test_support import (
    _allocate_stateless_training_outputs,
    _allocate_training_wgrad_outputs,
    _allocate_training_weight_staging,
    _assert_backward_matches,
    _assert_grouped_wgrads_match_reference,
    _assert_matches_reference,
    _assert_training_wgrads_match,
    _assert_wgrad_padding_rows_contribute_zero,
    _assert_wgrads_match_reference,
    _dense_wgrads_from_grouped_kernel,
    _dense_wgrads_from_operands,
    _fixed_training_reference,
    _fixed_training_weights,
    _forward_config,
    _grad_output,
    _interleave_fc1_wgrad,
    _join_spawned_with_deadline,
    _make_discrete_training_weights,
    _make_forward_case,
    _moe_ep_config,
    _mxfp8_test_device,
    _poison_pre_reduced_for_test,
    _poison_training_outputs_for_test,
    _reference_args,
    _reference_backward,
    _require_distributed_sm107,
    _require_distributed_training,
    _run_isolated,
    _run_stateless_training_step,
    _run_training_wgrad,
    _sm107_device,
    _training_abi_prepared,
    _training_config,
    _training_device,
    _training_operand_replay_tensors,
    _training_prepared_pair,
    make_forward_inputs,
    quantize_mxfp8,
)


def _training_public_config(**overrides):
    return _training_config(**overrides).public_config


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _blocked_scale_elements(rows: int, columns: int) -> int:
    return _round_up(rows, 128) * _round_up(columns, 4)


def _native_forward(
    config,
    *,
    device: torch.device = torch.device("cpu"),
) -> MoeEpNativeForwardWeights:
    e = config.topology.experts_per_rank
    h = config.public_config.model.hidden_size
    i = config.public_config.model.intermediate_size
    fc1 = torch.empty_strided(
        (e, h, 2 * i),
        (h * 2 * i, 1, h),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    fc2 = torch.empty_strided(
        (e, i, h),
        (i * h, 1, i),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    return MoeEpNativeForwardWeights(
        fc1=MoeEpNativeWeight(
            fc1,
            torch.empty(
                (e, _blocked_scale_elements(2 * i, h // 32)),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1,
        ),
        fc2=MoeEpNativeWeight(
            fc2,
            torch.empty(
                (e, _blocked_scale_elements(h, i // 32)),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1,
        ),
    )


def _native_backward(
    config,
    *,
    device: torch.device = torch.device("cpu"),
) -> MoeEpNativeBackwardWeights:
    e = config.topology.experts_per_rank
    h = config.public_config.model.hidden_size
    i = config.public_config.model.intermediate_size
    return MoeEpNativeBackwardWeights(
        w2_transpose=MoeEpNativeWeight(
            torch.empty(
                (e, h, i),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            torch.empty(
                (e, _blocked_scale_elements(i, h // 32)),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            MoeEpNativeWeightLayout.BACKWARD_W2_TRANSPOSE_V1,
        ),
        w1_transpose=MoeEpNativeWeight(
            torch.empty(
                (e, 2 * i, h),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            torch.empty(
                (e, _blocked_scale_elements(h, 2 * i // 32)),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            MoeEpNativeWeightLayout.BACKWARD_W1_TRANSPOSE_GATE_UP_INTERLEAVED_32_V1,
        ),
    )


def _discrete_weight(experts, layout, *, offset):
    return MoeEpNativeDiscreteWeight(
        payload_ptrs=torch.arange(
            offset,
            offset + experts * 512,
            512,
            dtype=torch.int64,
        ),
        scale_ptrs=torch.arange(
            offset + 256,
            offset + 256 + experts * 768,
            768,
            dtype=torch.int64,
        ),
        layout_id=layout,
    )


def _discrete_forward(config):
    experts = config.topology.experts_per_rank
    return MoeEpNativeDiscreteForwardWeights(
        fc1=_discrete_weight(
            experts,
            MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1,
            offset=256,
        ),
        fc2=_discrete_weight(
            experts,
            MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1,
            offset=4096,
        ),
    )


def _discrete_backward(config):
    experts = config.topology.experts_per_rank
    return MoeEpNativeDiscreteBackwardWeights(
        w2_transpose=_discrete_weight(
            experts,
            MoeEpNativeWeightLayout.BACKWARD_W2_DGRAD_NK_ROW_MAJOR_V1,
            offset=8192,
        ),
        w1_transpose=_discrete_weight(
            experts,
            MoeEpNativeWeightLayout.BACKWARD_W1_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1,
            offset=12288,
        ),
    )


def _source_weights(config):
    e = config.topology.experts_per_rank
    h = config.public_config.model.hidden_size
    i = config.public_config.model.intermediate_size

    operand_format = config.public_config.data_path.operand_format

    def block_scaled(shape):
        scale_shape = list(shape)
        scale_shape[1] //= 32
        return BlockScaledTensor(
            data=torch.empty(shape, dtype=operand_format._mxfp8_dtype),
            scale=torch.empty(scale_shape, dtype=torch.float8_e8m0fnu),
            format=operand_format,
            logical_shape=shape,
            axis=1,
        )

    return (
        MoeEpForwardWeights(
            block_scaled((e, h, 2 * i)),
            block_scaled((e, i, h)),
        ),
        MoeEpBackwardWeights(
            block_scaled((e, h, i)),
            block_scaled((e, 2 * i, h)),
        ),
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_only_stateless_training_types_are_public():
    removed = (
        "MoeEpTrainingResources",
        "MoeEpTrainingSlot",
        "MoeEpTrainingWeights",
        "MoeEpExecutionLane",
    )
    for name in removed:
        assert not hasattr(cudnn, name)
    for name in (
        "MoeEpForwardWeights",
        "MoeEpBackwardWeights",
        "MoeEpNativeWeight",
        "MoeEpTrainingForwardOutputs",
        "MoeEpTrainingBackwardOutputs",
        "pack_forward_weights",
        "pack_backward_weights",
    ):
        assert hasattr(cudnn, name)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_device_prefers_explicit_then_current(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    assert _resolve_training_device(None) == torch.device("cuda:2")
    assert _resolve_training_device("cuda") == torch.device("cuda:2")
    assert _resolve_training_device(1) == torch.device("cuda:1")
    with pytest.raises(ValueError, match="must be CUDA"):
        _resolve_training_device("cpu")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_input_rejects_noncontiguous_plain_tensor():
    config = _training_config()
    hidden_size = config.public_config.model.hidden_size
    activation = torch.empty((hidden_size, 2), dtype=torch.bfloat16).t()
    topk_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    topk_weights = torch.ones((2, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="activation must be contiguous"):
        validate_training_input(
            config,
            "activation",
            activation,
            topk_idx,
            topk_weights,
            device=torch.device("cpu"),
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("operand_format", [MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2], ids=["e4m3", "e5m2"])
def test_training_input_accepts_logical_view_of_padded_instance_scale(operand_format):
    config = _training_config(
        max_tokens_per_rank=5,
        operand_format=operand_format,
        batch_invariant=operand_format is MoeFormat.MXFP8_E5M2,
    )
    token_count = 5
    model = config.public_config.model
    logical_scale_columns = model.hidden_size // 32
    instance_scale = torch.empty(
        (128, 16),
        dtype=torch.float8_e8m0fnu,
    )
    scale = instance_scale[:token_count, :logical_scale_columns]
    activation = BlockScaledTensor(
        data=torch.empty(
            (token_count, model.hidden_size),
            dtype=operand_format._mxfp8_dtype,
        ),
        scale=scale,
        format=operand_format,
        logical_shape=(token_count, model.hidden_size),
        axis=1,
    )
    topk_idx = torch.zeros((token_count, model.top_k), dtype=torch.int32)
    topk_weights = torch.ones((token_count, model.top_k), dtype=torch.float32)

    assert scale.shape == (5, 4)
    assert scale.stride() == (16, 1)
    assert not scale.is_contiguous()

    assert (
        validate_training_input(
            config,
            "activation",
            activation,
            topk_idx,
            topk_weights,
            device=torch.device("cpu"),
        )
        == token_count
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_input_strict_requires_dense_routes_and_trusted_skips_value_checks():
    config = _training_config()
    model = config.public_config.model
    activation = torch.empty((2, model.hidden_size), dtype=torch.bfloat16)
    topk_weights = torch.ones((2, model.top_k), dtype=torch.float32)

    for topk_idx in (
        torch.tensor([[0, 1], [-1, 0]], dtype=torch.int32),
        torch.tensor([[0, model.num_experts], [1, 0]], dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="valid global expert id"):
            validate_training_input(
                config,
                "activation",
                activation,
                topk_idx,
                topk_weights,
                device=torch.device("cpu"),
                validate_expert_ids=True,
            )

        assert (
            validate_training_input(
                config,
                "activation",
                activation,
                topk_idx,
                topk_weights,
                device=torch.device("cpu"),
                validate_expert_ids=False,
            )
            == 2
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_input_strict_accepts_dense_routes():
    config = _training_config()
    model = config.public_config.model
    activation = torch.empty((2, model.hidden_size), dtype=torch.bfloat16)
    topk_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    topk_weights = torch.ones((2, model.top_k), dtype=torch.float32)

    assert (
        validate_training_input(
            config,
            "activation",
            activation,
            topk_idx,
            topk_weights,
            device=torch.device("cpu"),
            validate_expert_ids=True,
        )
        == 2
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_forward_propagates_trusted_validation_mode(monkeypatch):
    import cudnn.moe_ep.api as api_module

    class ValidationObserved(Exception):
        pass

    def observe_validation(*args, **kwargs):
        assert kwargs["validate_expert_ids"] is False
        raise ValidationObserved

    op = MoeEp(_training_public_config(validation_mode="trusted"))
    op._training_state = object()
    op._training_requirements = {}
    state = op._execution_state
    backend = SimpleNamespace(
        resolved_config=state.resolved_config,
        device=torch.device("cuda", 0),
    )
    op._execution_state = replace(state, backend=backend)
    monkeypatch.setattr(api_module, "validate_training_input", observe_validation)

    with pytest.raises(ValidationObserved):
        op.training_forward(
            None,
            None,
            None,
            weights=None,
            out=None,
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_bundle_fields_match_public_contracts():
    dummy = object()
    assert [field.name for field in fields(MoeEpForwardWeights)] == ["fc1", "fc2"]
    assert [field.name for field in fields(MoeEpBackwardWeights)] == [
        "w2_transpose",
        "w1_transpose",
    ]
    assert MoeEpForwardWeights(dummy, dummy).fc1 is dummy
    assert MoeEpBackwardWeights(dummy, dummy).w2_transpose is dummy
    fwd_fields = [field.name for field in fields(MoeEpTrainingForwardOutputs)]
    assert fwd_fields == [
        "fc1_preact",
        "output",
        "fc1_a",
        "fc1_sfa",
        "valid_route_counts",
        "expert_offsets",
        "saved_a",
        "saved_sfa",
        "route_slots",
        "activation_norms",
        "shared_fc1_preact",
        "shared_fc1_a",
        "shared_fc1_sfa",
        "shared_output",
    ]
    bwd_fields = [field.name for field in fields(MoeEpTrainingBackwardOutputs)]
    assert bwd_fields[:8] == [
        "grad_activation",
        "dprob",
        "fc1_b",
        "fc1_sfb",
        "fc2_a",
        "fc2_sfa",
        "fc2_b",
        "fc2_sfb",
    ]
    assert bwd_fields == [
        "grad_activation",
        "dprob",
        "fc1_b",
        "fc1_sfb",
        "fc2_a",
        "fc2_sfa",
        "fc2_b",
        "fc2_sfb",
        "fc1_wgrad_a",
        "fc1_wgrad_sfa",
        "wgrad_expert_offsets",
        "wgrad_valid_route_counts",
    ]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_alloc_training_outputs_mxfp8_and_bf16_contracts(monkeypatch):
    """Verify alloc_training_forward_outputs / alloc_training_backward_outputs for MXFP8 and BF16."""
    from cudnn.moe_ep import _types

    seen_devices = []

    def fake_alloc(name, spec, device):
        seen_devices.append((name, device))
        shape, stride, dtype, _ = spec
        return torch.empty_strided(shape, stride, dtype=dtype, device="cpu")

    monkeypatch.setattr(_types, "_alloc_training_tensor", fake_alloc)
    fake_cuda = torch.device("cuda", 0)

    op_mxfp8 = MoeEp(_training_public_config())
    with pytest.raises(RuntimeError, match="prepare_training"):
        op_mxfp8.alloc_training_forward_outputs()
    with pytest.raises(RuntimeError, match="prepare_training"):
        op_mxfp8.alloc_training_backward_outputs()

    pool_rows = 256
    sym_out = torch.empty((4, 128), dtype=torch.bfloat16)
    sym_dx = torch.empty((4, 128), dtype=torch.bfloat16)
    sym_dp = torch.empty((4, 2), dtype=torch.float32)
    mxfp8_reqs = {
        "output": ((4, 128), (128, 1), torch.bfloat16, 16),
        "fc1_preact": ((pool_rows, 512), (512, 1), torch.bfloat16, 128),
        "fc1_a": ((pool_rows, 128), (128, 1), torch.float8_e4m3fn, 128),
        "fc1_sfa": ((128, 8), (8, 1), torch.float8_e8m0fnu, 128),
        "valid_route_counts": ((2,), (1,), torch.int32, 16),
        "expert_offsets": ((2,), (1,), torch.int32, 16),
        "grad_activation": ((4, 128), (128, 1), torch.bfloat16, 16),
        "dprob": ((4, 2), (2, 1), torch.float32, 16),
        "fc1_b": ((pool_rows, 512), (512, 1), torch.float8_e4m3fn, 128),
        "fc1_sfb": ((512, 8), (8, 1), torch.float8_e8m0fnu, 128),
        "fc2_a": ((pool_rows, 256), (256, 1), torch.float8_e4m3fn, 128),
        "fc2_sfa": ((256, 8), (8, 1), torch.float8_e8m0fnu, 128),
        "fc2_b": ((pool_rows, 128), (1, pool_rows), torch.float8_e4m3fn, 128),
        "fc2_sfb": ((128, 8), (8, 1), torch.float8_e8m0fnu, 128),
    }
    op_mxfp8._training_state = SimpleNamespace(
        public_symmetric_buffers=lambda: {
            "output": sym_out,
            "grad_activation": sym_dx,
            "dprob": sym_dp,
        }
    )
    op_mxfp8._training_requirements = mxfp8_reqs
    op_mxfp8._execution_state = replace(
        op_mxfp8._execution_state,
        backend=SimpleNamespace(
            resolved_config=op_mxfp8._execution_state.resolved_config,
            device=fake_cuda,
        ),
    )

    fwd = op_mxfp8.alloc_training_forward_outputs()
    assert fwd.output is sym_out
    for name in ("fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets"):
        t = getattr(fwd, name)
        shape, stride, dtype, _ = mxfp8_reqs[name]
        assert tuple(t.shape) == shape and tuple(t.stride()) == stride and t.dtype is dtype
    for name in ("saved_a", "saved_sfa", "route_slots", "activation_norms"):
        assert getattr(fwd, name) is None

    bwd = op_mxfp8.alloc_training_backward_outputs()
    assert bwd.grad_activation is sym_dx
    assert bwd.dprob is sym_dp
    for name in ("fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb"):
        t = getattr(bwd, name)
        shape, stride, dtype, _ = mxfp8_reqs[name]
        assert tuple(t.shape) == shape and tuple(t.stride()) == stride and t.dtype is dtype
    assert bwd.fc2_b.stride() == (1, pool_rows)
    for name in ("fc1_wgrad_a", "fc1_wgrad_sfa", "wgrad_expert_offsets", "wgrad_valid_route_counts"):
        assert getattr(bwd, name) is None

    with pytest.raises(ValueError, match="inline_wgrad=True"):
        op_mxfp8.alloc_training_backward_outputs(inline_wgrad=True)
    with pytest.raises(TypeError, match="inline_wgrad must be a bool"):
        op_mxfp8.alloc_training_backward_outputs(inline_wgrad=1)

    bf16_cfg = _moe_ep_config(
        num_experts=2,
        hidden_size=128,
        intermediate_size=256,
        top_k=2,
        max_tokens_per_rank=4,
        batch_invariant=True,
        operand_format="bf16",
    )
    op_bf16 = MoeEp(bf16_cfg)
    bf16_reqs = {
        "output": ((4, 128), (128, 1), torch.bfloat16, 16),
        "fc1_preact": ((pool_rows, 512), (512, 1), torch.bfloat16, 128),
        "fc1_a": ((pool_rows, 128), (128, 1), torch.bfloat16, 128),
    }
    op_bf16._training_state = SimpleNamespace(public_symmetric_buffers=lambda: {"output": sym_out})
    op_bf16._training_requirements = bf16_reqs
    op_bf16._execution_state = replace(
        op_bf16._execution_state,
        backend=SimpleNamespace(
            resolved_config=op_bf16._execution_state.resolved_config,
            device=fake_cuda,
        ),
    )

    bf16_fwd = op_bf16.alloc_training_forward_outputs()
    assert bf16_fwd.output is sym_out
    assert bf16_fwd.fc1_preact.shape == (pool_rows, 512) and bf16_fwd.fc1_preact.dtype is torch.bfloat16
    assert bf16_fwd.fc1_a.shape == (pool_rows, 128) and bf16_fwd.fc1_a.dtype is torch.bfloat16
    for name in ("fc1_sfa", "valid_route_counts", "expert_offsets", "saved_a", "saved_sfa", "route_slots", "activation_norms"):
        assert getattr(bf16_fwd, name) is None
    with pytest.raises(NotImplementedError, match="BF16"):
        op_bf16.alloc_training_backward_outputs()
    assert seen_devices and all(dev == fake_cuda for _, dev in seen_devices)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_native_weight_validation_and_kernel_views_are_zero_copy():
    config = _training_config()
    forward = _native_forward(config)
    backward = _native_backward(config)

    assert validate_native_forward_weights(config, forward) == torch.device("cpu")
    assert validate_native_backward_weights(config, backward) == torch.device("cpu")

    forward_kernel = forward_native_to_kernel(forward)
    backward_kernel = backward_native_to_kernel(backward)
    assert forward_kernel.fc1_weight.data_ptr() == forward.fc1.payload.data_ptr()
    assert forward_kernel.fc1_weight_sf.data_ptr() == forward.fc1.scale.data_ptr()
    assert forward_kernel.fc2_weight.data_ptr() == forward.fc2.payload.data_ptr()
    assert backward_kernel.fc1_weight.data_ptr() == backward.w2_transpose.payload.data_ptr()
    assert backward_kernel.fc2_weight_sf.data_ptr() == backward.w1_transpose.scale.data_ptr()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_discrete_native_weight_types_and_kernel_views_are_zero_copy():
    config = _training_config()
    forward = _discrete_forward(config)
    backward = _discrete_backward(config)

    assert MoeEpNativeWeightStorageMode("contiguous").value == "contiguous"
    assert MoeEpNativeWeightStorageMode("discrete").value == "discrete"
    assert [field.name for field in fields(MoeEpNativeDiscreteWeight)] == [
        "payload_ptrs",
        "scale_ptrs",
        "layout_id",
        "operand_format",
    ]
    forward_kernel = forward_discrete_native_to_kernel(forward)
    backward_kernel = backward_discrete_native_to_kernel(backward)
    assert forward_kernel.fc1_weight is forward.fc1.payload_ptrs
    assert forward_kernel.fc1_weight_sf is forward.fc1.scale_ptrs
    assert forward_kernel.fc2_weight is forward.fc2.payload_ptrs
    assert backward_kernel.fc1_weight is backward.w2_transpose.payload_ptrs
    assert backward_kernel.fc2_weight_sf is backward.w1_transpose.scale_ptrs


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_discrete_native_weight_validation_rejects_host_pointer_tables():
    config = _training_config()
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        validate_native_discrete_forward_weights(config, _discrete_forward(config))
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        validate_native_discrete_backward_weights(config, _discrete_backward(config))

    backward = _discrete_backward(config)
    wrong_layout = MoeEpNativeDiscreteBackwardWeights(
        w2_transpose=MoeEpNativeDiscreteWeight(
            backward.w2_transpose.payload_ptrs,
            backward.w2_transpose.scale_ptrs,
            MoeEpNativeWeightLayout.BACKWARD_W2_TRANSPOSE_V1,
        ),
        w1_transpose=backward.w1_transpose,
    )
    with pytest.raises(ValueError, match=r"weights\.w2_transpose\.layout_id"):
        validate_native_discrete_backward_weights(config, wrong_layout)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_discrete_native_weight_validation_checks_table_shape_and_dtype():
    config = _training_config()
    forward = _discrete_forward(config)
    wrong_shape = MoeEpNativeDiscreteForwardWeights(
        fc1=MoeEpNativeDiscreteWeight(
            forward.fc1.payload_ptrs[:1],
            forward.fc1.scale_ptrs,
            forward.fc1.layout_id,
        ),
        fc2=forward.fc2,
    )
    with pytest.raises(ValueError, match=r"weights\.fc1\.payload_ptrs shape"):
        validate_native_discrete_forward_weights(config, wrong_shape)

    wrong_dtype = MoeEpNativeDiscreteForwardWeights(
        fc1=MoeEpNativeDiscreteWeight(
            forward.fc1.payload_ptrs.to(torch.int32),
            forward.fc1.scale_ptrs,
            forward.fc1.layout_id,
        ),
        fc2=forward.fc2,
    )
    with pytest.raises(ValueError, match=r"must have dtype torch\.int64"):
        validate_native_discrete_forward_weights(config, wrong_dtype)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_strict_discrete_pointer_tables_must_be_warmed_before_capture(
    monkeypatch,
):
    op = MoeEp(
        _training_public_config(
            physical_recv_pool_rows=256,
            training_weight_storage_mode=(MoeEpNativeWeightStorageMode.DISCRETE),
        )
    )
    weights = _discrete_forward(op._execution_state.resolved_config)
    capturing = False
    validations = []
    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda device: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: capturing,
    )

    def validate(config, value, *, device, validate_pointees):
        validations.append(validate_pointees)

    op._validate_discrete_pointer_lifetime(
        weights,
        validate=validate,
        device=torch.device("cuda", 0),
    )
    op._validate_discrete_pointer_lifetime(
        weights,
        validate=validate,
        device=torch.device("cuda", 0),
    )
    capturing = True
    op._validate_discrete_pointer_lifetime(
        weights,
        validate=validate,
        device=torch.device("cuda", 0),
    )
    assert validations == [True, False, False]

    replacement = MoeEpNativeDiscreteForwardWeights(
        fc1=MoeEpNativeDiscreteWeight(
            weights.fc1.payload_ptrs.clone(),
            weights.fc1.scale_ptrs,
            weights.fc1.layout_id,
        ),
        fc2=weights.fc2,
    )
    with pytest.raises(RuntimeError, match="before CUDA Graph capture"):
        op._validate_discrete_pointer_lifetime(
            replacement,
            validate=validate,
            device=torch.device("cuda", 0),
        )

    capturing = False
    with torch.inference_mode():
        versionless = _discrete_forward(op._execution_state.resolved_config)
    op._validate_discrete_pointer_lifetime(
        versionless,
        validate=validate,
        device=torch.device("cuda", 0),
    )
    capturing = True
    with pytest.raises(RuntimeError, match="version counters"):
        op._validate_discrete_pointer_lifetime(
            versionless,
            validate=validate,
            device=torch.device("cuda", 0),
        )
    op.close()


def _attach_mock_training_group(op, group):
    parallel = object.__new__(type(op.config.parallel))
    for field in fields(parallel):
        value = group if field.name == "ep_group" else getattr(op.config.parallel, field.name)
        object.__setattr__(parallel, field.name, value)
    resolved = replace(
        op._execution_state.resolved_config,
        public_config=replace(op.config, parallel=parallel),
        topology=replace(
            op._execution_state.resolved_config.topology,
            ep_size=2,
            ep_global_ranks=(0, 1),
            experts_per_rank=1,
        ),
    )
    op._execution_state = replace(
        op._execution_state,
        resolved_config=resolved,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_prepare_training_collective_failure_blocks_retry(monkeypatch):
    op = MoeEp(_training_public_config(physical_recv_pool_rows=256))
    _attach_mock_training_group(op, object())
    monkeypatch.setattr("cudnn.moe_ep.api._resolve_training_device", lambda _: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    fault = RuntimeError("injected exchange failure")

    def fail_exchange(*args, **kwargs):
        raise fault

    monkeypatch.setattr(torch.distributed, "all_gather_object", fail_exchange)
    with pytest.raises(RuntimeError, match="injected exchange failure") as caught:
        op.prepare_training()
    assert caught.value.__cause__ is fault
    assert op._training_state is None
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda *args, **kwargs: pytest.fail("unsafe retry"))
    with pytest.raises(RuntimeError, match="unusable"):
        op.prepare_training()
    op.close()
    op.close()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_prepare_training_rejects_cross_rank_storage_mode_mismatch(monkeypatch):
    import cudnn.moe_ep.api as api_module

    op = MoeEp(
        _training_public_config(
            physical_recv_pool_rows=256,
            training_weight_storage_mode=(MoeEpNativeWeightStorageMode.DISCRETE),
        )
    )
    group = object()
    _attach_mock_training_group(op, group)
    monkeypatch.setattr(
        api_module,
        "_resolve_training_device",
        lambda device: torch.device("cuda", 0),
    )
    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda device: contextlib.nullcontext(),
    )

    def gather(output, value, *, group):
        assert value == ("discrete", False, False)
        assert group is op.config.parallel.ep_group
        output[:] = [value, ("contiguous", False, False)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="must match on every"):
        op.prepare_training()
    op.close()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("local_failure", [True, False], ids=["failing-rank", "peer-rank"])
def test_prepare_training_exchanges_entry_error_on_bound_device(monkeypatch, local_failure):

    device = torch.device("cuda", 1)
    op = MoeEp(_training_public_config(physical_recv_pool_rows=256))
    _attach_mock_training_group(op, SimpleNamespace(bound_device_id=device))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    entered_devices = []

    @contextlib.contextmanager
    def device_context(selected):
        entered_devices.append(selected)
        yield

    def gather(output, value, *, group):
        assert group is op.ep_group
        assert entered_devices == [device]
        error = _TrainingPreflightError("ValueError", "training device must be CUDA, got cpu")
        mode = ("contiguous", False, False)
        assert value == (error if local_failure else mode)
        output[:] = [error, mode]

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError if local_failure else RuntimeError, match="training device must be CUDA"):
        op.prepare_training(device="cpu" if local_failure else device)
    assert op._execution_state.backend is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("mode", ["prepare", "autotune"])
def test_training_peer_creation_error_closes_only_new_backend(monkeypatch, mode):
    from cudnn.moe_ep import _backend
    from cudnn.moe_ep import api as api_module

    device = torch.device("cuda", 1)
    op = MoeEp(_training_public_config(physical_recv_pool_rows=256))
    _attach_mock_training_group(op, SimpleNamespace(bound_device_id=device))
    original_state = op._execution_state
    closed = []

    def fail_if_prepared():
        pytest.fail("a rank entered backend preparation after its peer failed creation")

    new_backend = SimpleNamespace(
        device=device,
        resolved_config=original_state.resolved_config,
        close=lambda: closed.append("new"),
        prepare_training=fail_if_prepared,
    )
    if mode == "autotune":
        old_backend = SimpleNamespace(device=device, resolved_config=original_state.resolved_config, close=lambda: closed.append("old"))
        original_state = replace(original_state, backend=old_backend)
        op._execution_state = original_state
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda selected: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(_backend, "validate_config", lambda config: None)
    monkeypatch.setattr(_backend, "create_backend", lambda config, target: new_backend)
    monkeypatch.setattr(api_module, "validate_native_forward_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(api_module, "validate_training_input", lambda *args, **kwargs: 1)
    phases = iter(("storage", "config", "creation") if mode == "prepare" else ("entry", "candidates", "lifecycle", "preflight", "config", "creation"))

    def gather(output, value, *, group):
        assert group is op.ep_group
        peer = _TrainingPreflightError("RuntimeError", "creation failed") if next(phases) == "creation" else value
        output[:] = [value, peer]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="backend creation.*rank 1.*creation failed"):
        if mode == "prepare":
            op.prepare_training(device=device)
        else:
            op.autotune_training_forward(
                SimpleNamespace(device=device),
                None,
                None,
                forward_weights=object(),
                candidates=[op.training_forward_tuning],
            )
    assert next(phases, None) is None
    assert closed == ["new"]
    assert op._execution_state is original_state
    assert op._training_state is None
    op.close()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("local_failure", [True, False], ids=["failing-rank", "peer-rank"])
def test_training_state_construction_error_is_agreed_before_runtime(monkeypatch, local_failure):
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _backend as mxfp8
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_resources, _wgrad_compile

    device = torch.device("cuda", 1)
    op = MoeEp(_training_public_config(physical_recv_pool_rows=256))
    _attach_mock_training_group(op, SimpleNamespace(bound_device_id=device))
    backend = mxfp8.Mxfp8Backend(op._execution_state.resolved_config, device)
    backend._prepare_context = ((10, 7), 4)
    closed = []

    def build_state(*args, **kwargs):
        if local_failure:
            raise ValueError("state construction failed")
        return SimpleNamespace(
            close=lambda: closed.append(True),
            public_requirements=lambda: {},
            prepare=lambda: pytest.fail("NVSHMEM preparation should not be reached"),
        )

    def gather(output, value, *, group):
        assert group is op.ep_group
        error = _TrainingPreflightError("ValueError", "state construction failed")
        assert value == (error if local_failure else None)
        output[:] = [error, None]

    monkeypatch.setattr(torch.cuda, "device", lambda selected: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(mxfp8, "prepare_kernel", lambda *args, **kwargs: object())
    monkeypatch.setattr(mxfp8, "prepare_backward_kernel", lambda *args, **kwargs: object())
    monkeypatch.setattr(_wgrad_compile, "wgrad_unavailable_reason", lambda arch: "test setup")
    monkeypatch.setattr(_training_resources, "_Mxfp8TrainingState", build_state)
    with pytest.raises(ValueError if local_failure else RuntimeError, match="state construction failed"):
        backend.prepare_training()
    assert backend._training_state is None
    assert closed == ([] if local_failure else [True])


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "factory",
    (
        Mxfp8KernelConfig.for_training_forward,
        Mxfp8KernelConfig.for_training_backward,
    ),
)
def test_native_weight_storage_mode_separates_kernel_config_and_cache_key(
    factory,
):
    contiguous = factory(
        _training_config(),
        launch_cluster_count=16,
    )
    discrete = factory(
        _training_config(training_weight_storage_mode=(MoeEpNativeWeightStorageMode.DISCRETE)),
        launch_cluster_count=16,
    )
    assert contiguous != discrete
    assert discrete.effective_config()["weight_storage_mode"] == "discrete"
    assert contiguous.compile_key(
        torch.device("cuda", 0),
        (10, 7),
        (),
    ) != discrete.compile_key(
        torch.device("cuda", 0),
        (10, 7),
        (),
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("factory", "expected_flags"),
    (
        (
            Mxfp8KernelConfig.for_inference,
            (False, False),
        ),
        (
            Mxfp8KernelConfig.for_training_forward,
            (True, False),
        ),
        (
            Mxfp8KernelConfig.for_training_backward,
            (True, True),
        ),
    ),
)
def test_phase_kernel_config_factories_bind_launch_count_and_phase(
    factory,
    expected_flags,
):
    kernel_config = factory(
        _training_config(),
        launch_cluster_count=16,
    )

    assert kernel_config.launch_cluster_count == 16
    assert (
        kernel_config.generate_c,
        kernel_config.dfc2_recompute,
    ) == expected_flags


_DEFAULT_FORWARD_KERNEL_FIELDS = {
    "load_balance_mode": "static",
    "schedule_mode": "grouped",
    "fc2_use_bulk": False,
    "fc2_tma_stages": None,
    "cluster_shape_mnk": (2, 1, 1),
    "fallback_cluster_shape_mn": None,
    "preferred_cluster_count": None,
    "fallback_cluster_count": None,
    "launch_cluster_count": 16,
    "group_hint": 16,
}


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("factory_name", "phase"),
    (
        ("for_inference", "inference_tuning"),
        ("for_training_forward", "training_forward_tuning"),
    ),
)
def test_forward_kernel_tuning_public_values_map_to_kernel_parameters(factory_name, phase):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8MixedCgaLaunch

    factory = getattr(Mxfp8KernelConfig, factory_name)
    mixed_launch = Mxfp8MixedCgaLaunch(preferred_cluster_count=30, fallback_cluster_count=14)
    cases = (
        ({}, {}),
        ({"scheduling": "atomic"}, {"load_balance_mode": "atomic_counter"}),
        ({"scheduling": "phase_interleave"}, {"load_balance_mode": "atomic_counter", "schedule_mode": "phase_interleave"}),
        ({"fc2_bulk_store": "auto"}, {"fc2_use_bulk": True}),
        ({"fc2_bulk_store": 4}, {"fc2_use_bulk": True, "fc2_tma_stages": 4}),
        (
            {"mixed_cga": True},
            {
                "cluster_shape_mnk": (4, 1, 1),
                "fallback_cluster_shape_mn": (2, 1),
                "preferred_cluster_count": 30,
                "fallback_cluster_count": 14,
                "launch_cluster_count": 37,
                "group_hint": 37,
            },
        ),
        ({"mixed_cga": True, "group_hint": 64}, {"cluster_shape_mnk": (4, 1, 1), "launch_cluster_count": 37, "group_hint": 64}),
    )
    compile_keys = set()
    for overrides, changed in cases:
        resolved = _training_config(**{phase: MoeEpTuningConfig(**overrides)})
        kernel_config = factory(resolved, launch_cluster_count=16, mixed_cga_launch=mixed_launch)
        expected = {**_DEFAULT_FORWARD_KERNEL_FIELDS, **changed}
        if overrides.get("mixed_cga") and "fallback_cluster_shape_mn" not in changed:
            expected.update(fallback_cluster_shape_mn=(2, 1), preferred_cluster_count=30, fallback_cluster_count=14)
        assert {name: getattr(kernel_config, name) for name in expected} == expected
        compile_keys.add(kernel_config.compile_key(torch.device("cuda", 0), (10, 7), ()))
    assert len(compile_keys) == len(cases)

    # Without fallback clusters the launch collapses to uniform 4-CTA clusters.
    collapsed = factory(
        _training_config(**{phase: MoeEpTuningConfig(mixed_cga=True)}),
        launch_cluster_count=16,
        mixed_cga_launch=Mxfp8MixedCgaLaunch(preferred_cluster_count=37, fallback_cluster_count=0),
    )
    assert (collapsed.cluster_shape_mnk, collapsed.fallback_cluster_shape_mn, collapsed.launch_cluster_count) == ((4, 1, 1), None, 37)

    with pytest.raises(ValueError, match="mixed_cga requires a mixed-CGA launch geometry"):
        factory(_training_config(**{phase: MoeEpTuningConfig(mixed_cga=True)}), launch_cluster_count=16)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_forward_kernel_tuning_leaves_backward_kernel_config_unchanged():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8MixedCgaLaunch

    forward_tuning = MoeEpTuningConfig(scheduling="phase_interleave", fc2_bulk_store="auto", mixed_cga=True)
    resolved = _training_config(training_forward_tuning=forward_tuning, inference_tuning=forward_tuning)
    backward = Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=16)
    assert {name: getattr(backward, name) for name in _DEFAULT_FORWARD_KERNEL_FIELDS} == _DEFAULT_FORWARD_KERNEL_FIELDS
    assert backward == Mxfp8KernelConfig.for_training_backward(_training_config(), launch_cluster_count=16)

    forward = Mxfp8KernelConfig.for_training_forward(
        resolved,
        launch_cluster_count=16,
        mixed_cga_launch=Mxfp8MixedCgaLaunch(preferred_cluster_count=30, fallback_cluster_count=14),
    )
    assert forward.tuning_signature()[4:] == (True, None, "atomic_counter", "phase_interleave", (4, 1, 1), (2, 1))


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("preferred", "fallback_total", "expected_fallback", "expected_launch"),
    (
        (30, 74, 14, 37),
        (35, 74, 4, 37),
        (35, 73, 2, 36),
        (37, 74, 0, 37),
    ),
)
def test_resolve_mixed_cga_launch_matches_vendored_geometry(preferred, fallback_total, expected_fallback, expected_launch):
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import resolve_mixed_cga_launch

    launch = resolve_mixed_cga_launch(
        preferred_max_active_clusters=preferred,
        fallback_max_active_clusters=fallback_total,
    )
    assert (launch.preferred_cluster_count, launch.fallback_cluster_count, launch.launch_cluster_count) == (
        preferred,
        expected_fallback,
        expected_launch,
    )

    _vendored_dgrad_kernel_class()  # skips without the Rubin CuTe DSL
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.schedulers.non_clc_mixed_cga import NonClcMixedCgaConfig

    vendored = NonClcMixedCgaConfig(
        preferred_cluster_shape=(4, 1),
        fallback_cluster_shape=(2, 1),
        launch_cluster_count=launch.launch_cluster_count,
        preferred_cluster_count=launch.preferred_cluster_count,
        fallback_cluster_count=launch.fallback_cluster_count,
    )
    assert vendored.launch_cluster_cnt_merge_as_preferred == launch.launch_cluster_count
    # Every CTA the kernel promises to token communication must be resident.
    assert vendored.total_cta_cnt <= fallback_total * 2


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("tokens", [512, 513, 4096])
def test_rubin_training_preserves_saved_route_order(tokens):
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import prepare_backward_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))

    resolved = _training_config(max_tokens_per_rank=tokens, num_experts=8, top_k=8, physical_recv_pool_rows=None)
    device = torch.device("cuda", 0)

    def geometry(prepare, config):
        kernel = prepare(resolved, config(resolved, launch_cluster_count=16), device, architecture=(10, 7)).kernel
        router = kernel.token_comm._router
        return router.router_data_cta_count, router.router_elements_per_lane

    # At 513 tokens the automatic forward router would split 4104 routes across two CTAs.
    assert geometry(prepare_kernel, Mxfp8KernelConfig.for_training_forward) == geometry(prepare_backward_kernel, Mxfp8KernelConfig.for_training_backward)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_rubin_ep1_multicta_router_backward_matches_reference():
    # 4096 tokens x top-2 triggers the automatic 4096-route CTA cap in forward.
    _run_backward_reference_case(
        device=_sm107_device(),
        ep_group=None,
        ep_rank=0,
        ep_size=1,
        token_count=4096,
        dedup_peer_stride=0,
        backward_tuning_kwargs=dict(dgrad_optimization="rolling", input_dedup_mode="rank"),
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "architecture",
    ((10, 7), (10, 0)),
    ids=("sm107", "sm100"),
)
@pytest.mark.parametrize(
    ("forward_tuning", "batch_invariant"),
    [({}, False), ({"token_back_mode": "standalone_warps", "token_in_flag_batch": 8}, False), ({}, True)],
    ids=("default", "standalone-batched", "batch-invariant-e5m2"),
)
def test_prepared_kernels_stay_on_integrated_upstream_modes(architecture, forward_tuning, batch_invariant, monkeypatch):
    # Standalone backward must retain a token return path. Check the gate/up
    # layout and workspace regions that the frontend relies on after a vendor sync.
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        prepare_backward_kernel,
    )
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import (
        _TOKEN_SRC_METADATA_REGION,
        prepare_kernel,
    )
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import (
        require_megamoe_cutedsl,
    )

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))

    from cutlass.base_dsl import Arch
    from cutlass.cutlass_dsl import CuTeDSL

    # BatchInvariantMegaMoE selects the kernel from the active compiler target.
    target = Arch.from_string(f"sm_{architecture[0]}{architecture[1]}a")
    monkeypatch.setattr(CuTeDSL._get_dsl(), "get_arch_enum", lambda: target)
    device = torch.device("cuda", 0)
    resolved = _training_config(
        training_forward_tuning=MoeEpTuningConfig(**forward_tuning),
        batch_invariant=batch_invariant,
        operand_format=MoeFormat.MXFP8_E5M2 if batch_invariant else MoeFormat.MXFP8,
        physical_recv_pool_rows=None if batch_invariant else 128,
    )
    forward = prepare_kernel(
        resolved,
        Mxfp8KernelConfig.for_training_forward(resolved, launch_cluster_count=16),
        device,
        architecture=architecture,
    )
    backward = prepare_backward_kernel(
        resolved,
        Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=16),
        device,
        architecture=architecture,
    )

    assert forward.kernel.token_back_mode == forward_tuning.get("token_back_mode", "epi_warps")
    assert forward.kernel.batch_invariant is batch_invariant
    assert forward.kernel.token_comm._router.batch_invariant is batch_invariant
    # FE supplies no live-token pointer and expects a complete token-major WGrad pool.
    assert forward.kernel.apply_topk_at_fc1 is True
    assert forward.kernel.topk_reduce_persistent is False
    assert forward.kernel.col_quant.dst_k_major is False
    if architecture == (10, 7):
        assert forward.kernel.pure_mega_fast is (not batch_invariant)
        assert backward.kernel.grad_y2_col_quant_mode == "standalone"
        assert forward.kernel.fuse_routed_col_quant is False
        assert not forward.kernel.requested_ring_token_blocks
    else:
        assert not forward.kernel.token_comm.bf16_dispatch
        assert not forward.kernel.in_kernel_x_columns and not forward.kernel.pdl_columns
        assert forward.kernel.skip_topk_reduce is False
    assert forward.kernel.generate_c and forward.kernel.enable_col_quant
    if batch_invariant:
        rollout = prepare_kernel(resolved, Mxfp8KernelConfig.for_inference(resolved, launch_cluster_count=16), device, architecture=architecture)
        assert type(rollout.kernel) is type(forward.kernel)
        assert not rollout.kernel.generate_c and not rollout.kernel.enable_col_quant
        assert rollout.kernel.batch_invariant
        assert rollout.kernel.quant_kind == forward.kernel.quant_kind
    assert forward.kernel.quant_kind == backward.kernel.quant_kind == ("mxfp8_e5m2" if batch_invariant else "mxfp8_e4m3")
    assert backward.kernel.token_back_mode == "epi_warps"
    for prepared in (forward, backward):
        kernel = prepared.kernel
        assert kernel.gate_up_interleaved is True
        name = kernel.name()
        assert "_gusplit" not in name and "_notb" not in name
        assert prepared.pool_token_capacity == kernel.pool_token_capacity
        assert kernel.token_comm.physical_capacity_mode
        assert kernel.token_comm._router.logical_route_capacity == resolved.receive_capacity.raw_route_count
        assert kernel.token_comm.worst_case_sf_token_count == resolved.receive_capacity.training_sf_pool_rows
        assert kernel.get_workspace_sizes()
        kernel._mega_device_workspace.region(_TOKEN_SRC_METADATA_REGION)
    forward.kernel._mega_device_workspace.region(forward.kernel.col_quant_sizes_region)
    if hasattr(backward.kernel, "combine_row_pool_region"):
        with pytest.raises(KeyError):
            backward.kernel._mega_device_workspace.region(backward.kernel.combine_row_pool_region)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_resolve_mixed_cga_launch_rejects_unusable_occupancy():
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import resolve_mixed_cga_launch

    with pytest.raises(RuntimeError, match="no launchable 4-CTA clusters"):
        resolve_mixed_cga_launch(preferred_max_active_clusters=0, fallback_max_active_clusters=74)
    with pytest.raises(RuntimeError, match="2-CTA cluster capacity"):
        resolve_mixed_cga_launch(preferred_max_active_clusters=30, fallback_max_active_clusters=59)


@pytest.mark.L0
def test_forward_kernel_construction_enforces_tuning_constraints():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8MixedCgaLaunch

    device = _sm107_device()

    def prepare(tuning, *, mixed_cga_launch=None, **overrides):
        resolved = _training_config(training_forward_tuning=tuning, **overrides)
        config = Mxfp8KernelConfig.for_training_forward(resolved, launch_cluster_count=16, mixed_cga_launch=mixed_cga_launch)
        return prepare_kernel(resolved, config, device, architecture=(10, 7))

    # The default tuning still builds the pre-existing kernel variant.
    default_name = prepare(MoeEpTuningConfig()).kernel.name()
    for fragment in ("cluster(2, 1, 1)", "schedgrouped_workstatic", "fallbackNone_prefcNone_fallbackcNone", "fc2bulk0x0"):
        assert fragment in default_name

    mixed = prepare(
        MoeEpTuningConfig(mixed_cga=True, scheduling="phase_interleave", fc2_bulk_store="auto"),
        mixed_cga_launch=Mxfp8MixedCgaLaunch(preferred_cluster_count=6, fallback_cluster_count=4),
        hidden_size=256,
    )
    assert mixed.kernel.is_mixed_cga
    assert mixed.kernel.mixed_cga_config.launch_cluster_cnt_merge_as_preferred == mixed.config.launch_cluster_count == 8

    # The scheduler is built with the kernel, so a too-small hint fails before allocation.
    with pytest.raises(ValueError, match="phase_interleave hint 64 must be at least"):
        prepare(
            MoeEpTuningConfig(scheduling="phase_interleave", group_hint=64),
            hidden_size=256,
            intermediate_size=8448,
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_backend_queries_cluster4_only_for_mixed_cga_phase(monkeypatch):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _backend as backend_module

    queries = []

    def fake_prepare_mixed_cga_launch(device, *, fallback_max_active_clusters):
        queries.append(fallback_max_active_clusters)
        from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8MixedCgaLaunch

        return Mxfp8MixedCgaLaunch(preferred_cluster_count=30, fallback_cluster_count=14)

    monkeypatch.setattr(backend_module, "prepare_mixed_cga_launch", fake_prepare_mixed_cga_launch)
    backend = backend_module.Mxfp8Backend.__new__(backend_module.Mxfp8Backend)
    backend._device = torch.device("cuda", 0)
    backend._prepare_context = ((10, 7), 74)
    backend._mixed_cga_launch = None

    assert backend._mixed_cga_launch_for(MoeEpTuningConfig()) is None
    assert queries == []
    first = backend._mixed_cga_launch_for(MoeEpTuningConfig(mixed_cga=True))
    second = backend._mixed_cga_launch_for(MoeEpTuningConfig(mixed_cga=True, scheduling="atomic"))
    assert first is second
    assert queries == [74]


def _vendored_dgrad_kernel_class():
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import (
        require_megamoe_cutedsl,
    )

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.rubin.training.mega.bwd_dglu.dglu_mxfp8_mega_moe_kernel import (
        Sm107MegaMoEMxfp8DgluKernel,
    )

    return Sm107MegaMoEMxfp8DgluKernel


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "profile, dedup_mode",
    (("baseline", "off"), ("rolling", "off"), ("ds3_ep4_pattern", "rank"), ("baseline", "rank"), ("rolling", "rank")),
)
def test_vendored_dgrad_resolver_matches_moe_ep_profiles(profile, dedup_mode):
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        _RESOLVED_DGRAD_PROFILES,
        _dgrad_selector_kwargs,
    )

    kernel_class = _vendored_dgrad_kernel_class()
    ds3 = profile == "ds3_ep4_pattern"
    problem = {
        "world_size": 4,
        "expert_count": 32,
        "topk": 8,
        "max_tokens_per_rank": 4096,
        "max_recv_size_per_rank": 131072,
        "hidden_size": 7168,
        "intermediate_gateup_size": 2048,
        "quant_kind": "mxfp8_e4m3",
        "combine_format": "32e4m3xe8m0",
        "gate_up_clamp": None,
    }
    expanded_problem = {
        **problem,
        "world_size": 8,
        "expert_count": 64,
        "topk": 2,
        "max_tokens_per_rank": 128,
        "max_recv_size_per_rank": 2048,
        "hidden_size": 1024,
        "intermediate_gateup_size": 256,
    }
    implementation = {
        "mma_tiler_mnk": (256, 256, 128),
        "cluster_shape_mnk": (2, 1, 1),
        "use_2cta_instrs": True,
        "token_padding_block": 128,
        "sf_padding_block": 128,
        "sf_vec_size": 32,
        "launch_cluster_count": 106,
        "group_hint": None,
        "drop_on_overflow": True,
        "act_func": "swiglu",
        "dfc2_recompute": True,
        "dfc2_col_output": True,
        "enable_grad_y2_col_quant": True,
        "weight_storage_mode": "contiguous",
        "load_balance_mode": "static" if profile == "baseline" else "atomic_counter",
        "epi_flag_batch": (4, 2) if ds3 else (1, 1),
        **_dgrad_selector_kwargs(SimpleNamespace(dgrad_optimization=profile, input_dedup_mode=dedup_mode)),
    }

    expected = {**_RESOLVED_DGRAD_PROFILES[profile], "input_dedup_mode": dedup_mode}
    for description in (problem, expanded_problem):
        resolved = kernel_class._resolve_tuning(description, implementation)
        assert {name: resolved[name] for name in expected} == expected
        assert resolved["load_balance_mode"] == implementation["load_balance_mode"]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_backward_transport_tuning_defaults_and_phase_isolation():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import BLACKWELL_SM100, RUBIN_SM107

    ordinary = MoeEpTuningConfig()
    ds3 = MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern")
    assert ordinary.input_dedup_mode is ds3.input_dedup_mode is None
    assert ordinary._effective_input_dedup_mode == "off"
    assert ds3._effective_input_dedup_mode == "rank"
    assert replace(ds3, dgrad_optimization="rolling")._effective_input_dedup_mode == "off"
    with pytest.raises(ValueError, match="ds3_ep4_pattern.*requires input_dedup_mode='rank'"):
        replace(ds3, input_dedup_mode="off")
    with pytest.raises(ValueError, match="input_dedup_mode"):
        replace(ordinary, input_dedup_mode="auto")

    rank_dedup = replace(ordinary, input_dedup_mode="rank")
    for phase in ("inference_tuning", "training_forward_tuning"):
        with pytest.raises(ValueError, match=f"{phase}.input_dedup_mode"):
            _training_config(**{phase: rank_dedup})
    with pytest.raises(ValueError, match="padded full-topology capacity"):
        _training_config(training_backward_tuning=rank_dedup)
    with pytest.raises(ValueError, match="training_backward_tuning.*token_back_mode"):
        _training_config(training_backward_tuning=replace(ordinary, token_back_mode="reuse_dispatch_warps"))

    standalone = replace(ordinary, token_back_mode="standalone_warps")
    for tuning, field in ((standalone, "token_back_mode"), (rank_dedup, "input_dedup_mode")):
        RUBIN_SM107.validate_backward_tuning(tuning)
        with pytest.raises(NotImplementedError, match=f"{field}.*Blackwell SM100"):
            BLACKWELL_SM100.validate_backward_tuning(tuning)
    BLACKWELL_SM100.validate_backward_tuning(ds3)
    BLACKWELL_SM100.validate_backward_tuning(ordinary)

    combined = replace(standalone, input_dedup_mode="rank")
    resolved = _training_config(training_backward_tuning=combined, physical_recv_pool_rows=None)
    assert resolved.receive_capacity.physical_recv_pool_rows >= resolved.receive_capacity.training_required_padded_rows
    backward = Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=16)
    for config in (
        Mxfp8KernelConfig.for_inference(resolved, launch_cluster_count=16),
        Mxfp8KernelConfig.for_training_forward(resolved, launch_cluster_count=16),
    ):
        assert (config.token_back_mode, config.input_dedup_mode) == ("epi_warps", "off")
        assert len(config.tuning_signature()) == 10
    assert (backward.token_back_mode, backward.input_dedup_mode) == ("standalone_warps", "rank")
    changed = replace(backward, input_dedup_mode="off")
    device = torch.device("cuda", 0)
    assert backward.compile_key(device, (10, 7), ()) != changed.compile_key(device, (10, 7), ())
    assert canonical_json_sha256(backward.effective_config()) != canonical_json_sha256(changed.effective_config())


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("profile", ["baseline", "rolling"])
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_rubin_backward_kernel_prepares_standalone_and_rank_dedup(combine_format, profile, monkeypatch):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import prepare_backward_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_resources import _prepared_kernel_abi

    _vendored_dgrad_kernel_class()
    from cutlass.base_dsl import Arch
    from cutlass.cutlass_dsl import CuTeDSL

    # Kernel preparation normally selects the target after querying a GPU.
    monkeypatch.setattr(CuTeDSL._get_dsl(), "get_arch_enum", lambda: Arch.from_string("sm_107a"))
    resolved = _training_config(
        hidden_size=1024,
        physical_recv_pool_rows=None,
        combine_format=combine_format,
        training_backward_tuning=MoeEpTuningConfig(
            dgrad_optimization=profile,
            token_back_mode="standalone_warps",
            input_dedup_mode="rank",
            group_hint=256,
            token_in_flag_batch=2,
        ),
    )
    config = Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=16)
    prepared = prepare_backward_kernel(resolved, config, torch.device("cuda", 0), architecture=(10, 7))
    assert prepared.kernel.token_back_mode == "standalone_warps"
    assert prepared.kernel.token_comm.input_dedup_mode == "rank"
    assert prepared.kernel.threads_per_cta == 544
    wire_config = _prepared_kernel_abi(prepared)["effective_config"]
    assert wire_config["token_back_mode"] == "standalone_warps"
    assert wire_config["input_dedup_mode"] == "rank"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_rejects_a_working_device_outside_the_bound_group(monkeypatch):

    communication_device = torch.device("cuda", 1)
    op = MoeEp(_training_public_config(physical_recv_pool_rows=256))
    _attach_mock_training_group(op, SimpleNamespace(bound_device_id=communication_device))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    @contextlib.contextmanager
    def device_context(selected):
        assert selected == communication_device
        yield

    def gather(output, value, *, group):
        assert isinstance(value, _TrainingPreflightError)
        output[:] = [value, ("contiguous", False, False)]

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="EP group is bound to cuda:1, got training device cuda:0"):
        op.prepare_training(device=0)
    assert op._execution_state.backend is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("fused", [False, True])
def test_nvfp4_overlap_margin_failure_reaches_all_ranks(monkeypatch, fused):
    from cudnn.moe_ep import MoeEpDataPathConfig, _nvfp4_compat

    device = torch.device("cuda", 0)
    config = _training_public_config(drop_on_overflow=False, physical_recv_pool_rows=1024)
    op = MoeEp(replace(config, data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=fused)))
    _attach_mock_training_group(op, SimpleNamespace(bound_device_id=device))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda selected: contextlib.nullcontext())
    monkeypatch.setattr(_nvfp4_compat, "require_nvfp4_cutedsl", lambda *args: None)
    failures = []

    def gather(output, value, *, group):
        # Replay the failing rank's actual entry payload on the healthy peer.
        if not failures:
            assert isinstance(value, _TrainingPreflightError)
            failures.append(value)
        output[:] = [failures[0], value]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "bad")
    with pytest.raises(ValueError, match="CUDNNFE_CLUSTER_OVERLAP_MARGIN"):
        op.prepare_training(device=device)
    monkeypatch.delenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN")
    with pytest.raises(RuntimeError, match="prepare_training entry.*rank 0.*CUDNNFE_CLUSTER_OVERLAP_MARGIN"):
        op.prepare_training(device=device)
    assert op._training_state is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("mismatch", ["transport", "batch_invariant", "operand_format", None])
def test_training_agreement_checks_effective_config(monkeypatch, mismatch):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep import _backend
    from cudnn.moe_ep import api as api_module

    device = torch.device("cuda", 1)
    op = MoeEp(_training_public_config(physical_recv_pool_rows=None, batch_invariant=mismatch == "operand_format"))
    _attach_mock_training_group(op, SimpleNamespace(bound_device_id=device))
    resolved = op._execution_state.resolved_config
    if mismatch == "batch_invariant":
        peer_config = replace(op.config, batch_invariant=True)
    elif mismatch == "operand_format":
        peer_config = replace(op.config, data_path=replace(op.config.data_path, operand_format=MoeFormat.MXFP8_E5M2))
    elif mismatch == "transport":
        peer_config = replace(op.config, training_backward_tuning=MoeEpTuningConfig(token_back_mode="standalone_warps", input_dedup_mode="rank"))
    else:
        peer_config = op.config
    peer = replace(resolved, public_config=peer_config)
    # MXFP8 has no NVFP4 environment signature. A matching peer also participates in backend preflight.
    exchanges = iter([("contiguous", False, False), (api_module._training_prepare_signature(peer), None)] + ([None] if mismatch is None else []))

    def gather(output, value, *, group):
        assert group is op.ep_group
        output[:] = [value, next(exchanges)]

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda selected: contextlib.nullcontext())
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)

    def create_backend(*args):
        assert mismatch is None, "backend creation should not follow unequal requests"
        raise RuntimeError("reached backend creation")

    monkeypatch.setattr(_backend, "create_backend", create_backend)
    expected = "reached backend creation" if mismatch is None else "config must match on every expert-parallel rank"
    with pytest.raises(RuntimeError, match=expected):
        op.prepare_training(device=device)
    assert list(exchanges) == []


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_rank_dedup_route_limit_is_checked_only_in_training(monkeypatch):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep import _backend
    from cudnn.moe_ep import api as api_module

    resolved = _training_config(
        num_experts=64,
        ep_size=64,
        top_k=1,
        max_tokens_per_rank=65536,
        physical_recv_pool_rows=None,
        training_backward_tuning=MoeEpTuningConfig(input_dedup_mode="rank"),
    )
    assert resolved.receive_capacity.training_required_padded_rows == 1 << 22
    just_below = replace(
        resolved,
        public_config=replace(resolved.public_config, parallel=replace(resolved.public_config.parallel, max_tokens_per_rank=65534)),
    )
    assert just_below.receive_capacity.training_required_padded_rows < 1 << 22
    _backend.validate_training_config(just_below)
    _backend.validate_config(resolved)
    with pytest.raises(NotImplementedError, match=r"padded receive capacity < 2\*\*22"):
        _backend.validate_training_config(resolved)

    op = MoeEp(resolved.public_config)
    op._execution_state = replace(op._execution_state, resolved_config=resolved)
    device = torch.device("cuda", 0)
    monkeypatch.setattr(api_module, "_resolve_training_device", lambda requested: device)
    monkeypatch.setattr(torch.cuda, "device", lambda selected: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(NotImplementedError, match="rank input deduplication"):
        op.prepare_training(device=device)
    with pytest.raises(RuntimeError, match="training_backward candidate 0.*preflight.*rank input deduplication") as exc:
        op.autotune_training_backward(
            SimpleNamespace(device=device),
            object(),
            None,
            None,
            forward_weights=object(),
            backward_weights=object(),
            candidates=[op.training_backward_tuning],
        )
    assert isinstance(exc.value.__cause__, NotImplementedError)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("profile", ("baseline", "rolling", "ds3_ep4_pattern"))
def test_vendored_blackwell_dgrad_resolver_matches_moe_ep_profiles(profile):
    # The Blackwell resolver is host-only, so this runs without a CUTLASS DSL.
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.blackwell.training.mega.bwd_dglu.dgrad_config import (
        resolve_dgrad_config,
    )
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        _BLACKWELL_RESOLVED_DGRAD_PROFILES,
        _blackwell_dgrad_selector_kwargs,
    )

    ds3 = profile == "ds3_ep4_pattern"
    problem = {
        "world_size": 4,
        "expert_count": 32,
        "topk": 8,
        "max_tokens_per_rank": 4096,
        "max_recv_size_per_rank": 131072,
        "hidden_size": 7168,
        "intermediate_gateup_size": 2048,
        "quant_kind": "mxfp8_e4m3",
        "combine_format": "32e4m3xe8m0",
        "gate_up_clamp": None,
    }
    implementation = {
        "mma_tiler_mnk": (256, 256, 128),
        "cluster_shape_mnk": (2, 1, 1),
        "use_2cta_instrs": True,
        "token_padding_block": 128,
        "sf_padding_block": 128,
        "sf_vec_size": 32,
        "launch_cluster_count": 74,
        "group_hint": 74,
        "drop_on_overflow": True,
        "act_func": "swiglu",
        "dfc2_recompute": True,
        "dfc2_col_output": True,
        "enable_grad_y2_col_quant": True,
        "weight_storage_mode": "contiguous",
        "load_balance_mode": "static" if profile == "baseline" else "atomic_counter",
        "token_back_mode": "epi_warps",
        "epi_flag_batch": (4, 2) if ds3 else (1, 1),
        "flag_batch": 1,
        **_blackwell_dgrad_selector_kwargs(SimpleNamespace(dgrad_optimization=profile, force_static_sched=True, clc_bundle_size=None, num_sched_stages=None)),
    }

    resolved = resolve_dgrad_config(problem, implementation)
    expected = _BLACKWELL_RESOLVED_DGRAD_PROFILES[profile]
    assert {name: resolved[name] for name in expected} == expected
    assert resolved["dgrad_optimization_overrides"] == {}


def _qualified_ds3_training_config(
    profile,
    *,
    physical_recv_pool_rows=None,
    training_weight_storage_mode=(MoeEpNativeWeightStorageMode.CONTIGUOUS),
):
    return _training_config(
        num_experts=32,
        hidden_size=7168,
        intermediate_size=2048,
        top_k=8,
        max_tokens_per_rank=4096,
        physical_recv_pool_rows=physical_recv_pool_rows,
        combine_format="mxfp8",
        ep_size=4,
        ep_global_ranks=(0, 1, 2, 3),
        experts_per_rank=8,
        training_backward_tuning=profile,
        training_weight_storage_mode=training_weight_storage_mode,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dgrad_profiles_resolve_kernel_config_cache_and_capacity():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        _dgrad_selector_kwargs,
    )

    tunings = {name: MoeEpTuningConfig(dgrad_optimization=name) for name in ("baseline", "rolling", "ds3_ep4_pattern")}
    configs = {
        name: Mxfp8KernelConfig.for_training_backward(
            _qualified_ds3_training_config(tuning),
            launch_cluster_count=106,
        )
        for name, tuning in tunings.items()
    }

    baseline = configs["baseline"]
    rolling = configs["rolling"]
    ds3 = configs["ds3_ep4_pattern"]
    assert (baseline.load_balance_mode, baseline.epi_flag_batch) == ("static", (1, 1))
    assert (rolling.load_balance_mode, rolling.epi_flag_batch) == ("atomic_counter", (1, 1))
    assert (ds3.load_balance_mode, ds3.epi_flag_batch, ds3.group_hint) == ("atomic_counter", (4, 2), 106)

    assert {name: config.effective_config()["dgrad_optimization"] for name, config in configs.items()} == {
        "baseline": "baseline",
        "rolling": "rolling",
        "ds3_ep4_pattern": "ds3_ep4_pattern",
    }
    assert {name: _dgrad_selector_kwargs(config) for name, config in configs.items()} == {
        "baseline": {
            "schedule_mode": "grouped",
            "input_dedup_mode": "off",
            "token_in_async_flags": False,
        },
        "rolling": {
            "schedule_mode": "phase_interleave",
            "input_dedup_mode": "off",
            "token_in_async_flags": False,
        },
        "ds3_ep4_pattern": {
            "schedule_mode": "phase_interleave",
            "input_dedup_mode": "rank",
            "token_in_async_flags": True,
        },
    }
    compile_keys = {config.compile_key(torch.device("cuda", 0), (10, 7), ()) for config in configs.values()}
    assert len(compile_keys) == 3

    ds3_resolved = _qualified_ds3_training_config(
        tunings["ds3_ep4_pattern"],
    )
    forward = Mxfp8KernelConfig.for_training_forward(
        ds3_resolved,
        launch_cluster_count=106,
    )
    assert forward.dgrad_optimization == "baseline"
    # The backward dgrad profile does not leak into the forward kernel's schedule.
    assert (forward.load_balance_mode, forward.schedule_mode, forward.fc2_use_bulk, forward.cluster_shape_mnk) == (
        "static",
        "grouped",
        False,
        (2, 1, 1),
    )
    assert forward.max_recv_size_per_rank == 131072
    assert ds3.max_recv_size_per_rank == 131072
    assert (
        forward.physical_recv_pool_size,
        ds3.physical_recv_pool_size,
    ) == (131968, 131968)
    assert 4 * 4096 * 8 <= min(
        forward.max_recv_size_per_rank,
        ds3.max_recv_size_per_rank,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_ds3_public_config_accepts_upstream_expanded_topology_and_shape():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        _dgrad_selector_kwargs,
    )

    resolved = _training_config(
        num_experts=16,
        hidden_size=1024,
        intermediate_size=256,
        top_k=2,
        max_tokens_per_rank=128,
        physical_recv_pool_rows=4096,
        combine_format="mxfp8",
        ep_size=2,
        ep_global_ranks=(0, 1),
        experts_per_rank=8,
        training_backward_tuning=MoeEpTuningConfig(
            dgrad_optimization="ds3_ep4_pattern",
        ),
    )
    config = Mxfp8KernelConfig.for_training_backward(
        resolved,
        launch_cluster_count=106,
    )

    assert config.world_size == 2
    assert config.num_experts == 8
    assert config.hidden == 1024
    assert config.intermediate == 256
    assert _dgrad_selector_kwargs(config) == {
        "schedule_mode": "phase_interleave",
        "input_dedup_mode": "rank",
        "token_in_async_flags": True,
    }


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("physical_pool", (131072, 131840))
def test_ds3_rejects_undersized_public_physical_pool(physical_pool):
    from cudnn import MoeEpTuningConfig

    with pytest.raises(ValueError, match="padded full-topology capacity"):
        _qualified_ds3_training_config(
            MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
            physical_recv_pool_rows=physical_pool,
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_ds3_accepts_overprovisioned_exact_physical_pool():
    from cudnn import MoeEpTuningConfig

    config = _qualified_ds3_training_config(
        MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
        physical_recv_pool_rows=132096,
    )
    forward = Mxfp8KernelConfig.for_training_forward(
        config,
        launch_cluster_count=106,
    )
    backward = Mxfp8KernelConfig.for_training_backward(
        config,
        launch_cluster_count=106,
    )
    assert forward.max_recv_size_per_rank == 131072
    assert backward.max_recv_size_per_rank == 131072
    assert forward.physical_recv_pool_size == 132096
    assert backward.physical_recv_pool_size == 132096


@pytest.mark.L0
def _prepare_blackwell_backward(resolved):
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        prepare_backward_kernel,
    )
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import (
        require_megamoe_cutedsl,
    )

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    config = Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=74)
    return prepare_backward_kernel(resolved, config, torch.device("cuda", 0), architecture=(10, 0))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_blackwell_backward_declines_ds3_outside_qualified_workload():
    from cudnn import MoeEpTuningConfig

    resolved = _training_config(
        num_experts=32,
        hidden_size=7168,
        intermediate_size=2048,
        top_k=8,
        max_tokens_per_rank=2048,
        physical_recv_pool_rows=None,
        combine_format="mxfp8",
        ep_size=4,
        ep_global_ranks=(0, 1, 2, 3),
        experts_per_rank=8,
        training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
    )
    with pytest.raises(
        NotImplementedError, match="qualified on Blackwell SM100 only for the DS3 EP4 workload: ds3_ep4_v1 unsupported problem: max_tokens_per_rank=2048"
    ):
        _prepare_blackwell_backward(resolved)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_resolved_dgrad_profile_guard_rejects_upstream_drift():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import BLACKWELL_SM100, RUBIN_SM107
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        _BLACKWELL_RESOLVED_DGRAD_PROFILES,
        _RESOLVED_DGRAD_PROFILES,
        _validate_resolved_dgrad_profile,
    )

    baseline = Mxfp8KernelConfig.for_training_backward(
        _training_config(),
        launch_cluster_count=16,
    )
    resolved = dict(_RESOLVED_DGRAD_PROFILES["baseline"])
    _validate_resolved_dgrad_profile(baseline, SimpleNamespace(resolved_dgrad_config=resolved), RUBIN_SM107)
    # Upstream resolving a profile field differently, such as a new "auto" default, is drift.
    with pytest.raises(RuntimeError, match="resolution drifted"):
        _validate_resolved_dgrad_profile(
            baseline,
            SimpleNamespace(resolved_dgrad_config={**resolved, "input_dedup_mode": "rank"}),
            RUBIN_SM107,
        )

    ds3 = Mxfp8KernelConfig.for_training_backward(
        _qualified_ds3_training_config(
            MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
        ),
        launch_cluster_count=106,
    )
    resolved = dict(_RESOLVED_DGRAD_PROFILES["ds3_ep4_pattern"])
    _validate_resolved_dgrad_profile(ds3, SimpleNamespace(resolved_dgrad_config=resolved), RUBIN_SM107)
    with pytest.raises(RuntimeError, match="resolution drifted"):
        _validate_resolved_dgrad_profile(
            ds3,
            SimpleNamespace(resolved_dgrad_config={**resolved, "dfc1_m_group": 1}),
            RUBIN_SM107,
        )

    # Blackwell keeps upstream's named presets; overrides rename ds3_ep4_v1.
    resolved = dict(_BLACKWELL_RESOLVED_DGRAD_PROFILES["ds3_ep4_pattern"])
    _validate_resolved_dgrad_profile(ds3, SimpleNamespace(resolved_dgrad_config=resolved), BLACKWELL_SM100)
    for drift in ({"dgrad_optimization_profile": "ds3_ep4_v1_custom"}, {"token_in_async_flags": False}):
        with pytest.raises(RuntimeError, match="resolution drifted"):
            _validate_resolved_dgrad_profile(
                ds3,
                SimpleNamespace(resolved_dgrad_config={**resolved, **drift}),
                BLACKWELL_SM100,
            )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_graph_patterns_preserve_smoke_and_qualify_ds3():
    from argparse import Namespace

    from moe_ep.moe_ep_test_support import (
        _training_graph_pattern,
        make_training_graph_pattern_inputs,
        make_training_graph_pattern_weights,
    )
    from moe_ep.probe_moe_ep_training_graph import (
        _resolve_pattern_and_capacity,
    )

    smoke = _training_graph_pattern("smoke", 4)
    assert (
        smoke.num_experts,
        smoke.hidden_size,
        smoke.intermediate_size,
        smoke.top_k,
        smoke.max_tokens_per_rank,
        smoke.physical_recv_pool_size,
        smoke.combine_format,
    ) == (8, 128, 256, 2, 8, 128, "bf16")

    ds3 = _training_graph_pattern("ds3_ep4_pattern", 4)
    assert (
        ds3.num_experts,
        ds3.hidden_size,
        ds3.intermediate_size,
        ds3.top_k,
        ds3.max_tokens_per_rank,
        ds3.physical_recv_pool_size,
        ds3.combine_format,
    ) == (32, 7168, 2048, 8, 4096, 131968, "mxfp8")
    ds3_inputs = make_training_graph_pattern_inputs(
        ds3,
        rank=3,
        world_size=4,
        device=torch.device("meta"),
    )
    assert ds3_inputs[0].logical_shape == (4096, 7168)
    assert ds3_inputs[1].logical_shape == (8, 7168, 4096)
    assert tuple(ds3_inputs[1].scale.shape) == (8, 224, 4096)
    assert ds3_inputs[2].logical_shape == (8, 2048, 7168)
    assert tuple(ds3_inputs[3].shape) == (4096, 8)
    ds3_weights = make_training_graph_pattern_weights(ds3, ds3_inputs)
    assert ds3_weights[1].w2_transpose.logical_shape == (
        8,
        7168,
        2048,
    )
    assert tuple(ds3_weights[1].w2_transpose.scale.shape) == (
        8,
        224,
        2048,
    )
    assert ds3_weights[1].w1_transpose.logical_shape == (
        8,
        4096,
        7168,
    )
    assert tuple(ds3_weights[1].w1_transpose.scale.shape) == (
        8,
        128,
        7168,
    )

    args = Namespace(
        pattern="ds3_ep4_pattern",
        dgrad_optimization="ds3_ep4_pattern",
        physical_recv_pool_rows=None,
        expect_overflow_assert=False,
    )
    resolved_pattern, physical_capacity = _resolve_pattern_and_capacity(
        args,
        4,
    )
    assert resolved_pattern == ds3
    assert physical_capacity == 131968

    def probe_args(**overrides):
        return Namespace(**{**vars(args), **overrides})

    rolling_pattern, rolling_capacity = _resolve_pattern_and_capacity(
        probe_args(
            pattern="smoke",
            dgrad_optimization="rolling",
        ),
        4,
    )
    assert rolling_pattern == smoke
    assert rolling_capacity == 128

    with pytest.raises(ValueError, match="world_size=4"):
        _training_graph_pattern("ds3_ep4_pattern", 2)
    with pytest.raises(ValueError, match="requires --pattern ds3_ep4_pattern"):
        _resolve_pattern_and_capacity(
            probe_args(pattern="smoke"),
            4,
        )
    with pytest.raises(ValueError, match="does not support.*overflow"):
        _resolve_pattern_and_capacity(
            probe_args(expect_overflow_assert=True),
            4,
        )
    with pytest.raises(ValueError, match="requires physical"):
        _resolve_pattern_and_capacity(
            probe_args(physical_recv_pool_rows=131840),
            4,
        )
    overprovisioned_pattern, overprovisioned_capacity = _resolve_pattern_and_capacity(
        probe_args(physical_recv_pool_rows=132096),
        4,
    )
    assert overprovisioned_pattern == ds3
    assert overprovisioned_capacity == 132096


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("operand_format", [MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2], ids=["e4m3", "e5m2"])
def test_standalone_weight_packers_write_only_caller_staging(operand_format):
    config = _training_config(batch_invariant=operand_format is MoeFormat.MXFP8_E5M2, operand_format=operand_format)
    source = _source_weights(config)
    forward_out, backward_out = _allocate_training_weight_staging(source)

    native_forward = pack_forward_weights(source[0], out=forward_out)
    native_backward = pack_backward_weights(source[1], out=backward_out)

    assert native_forward.fc1.payload is forward_out.fc1_payload
    assert native_forward.fc2.scale is forward_out.fc2_scale
    assert native_backward.w2_transpose.payload is backward_out.w2_transpose_payload
    assert native_backward.w1_transpose.scale is backward_out.w1_transpose_scale
    validate_native_forward_weights(config, native_forward)
    validate_native_backward_weights(config, native_backward)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("operand_format", [MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2], ids=["e4m3", "e5m2"])
def test_batch_invariant_inference_packs_the_same_native_weights_as_training(operand_format):
    from cudnn.moe_ep import MoeEpFc1WeightLayout
    from cudnn.moe_ep._megamoe_backend.mxfp8._adapter import Mxfp8InputAdapter

    config = _training_config(batch_invariant=True, operand_format=operand_format)
    sources = _source_weights(config)
    weights = sources[0]
    # Distinct scale and payload bytes detect swapped strips and SF atoms.
    rng = torch.Generator().manual_seed(589)
    for weight in (weights.fc1, weights.fc2):
        for tensor in (weight.data, weight.scale):
            tensor.view(torch.uint8).random_(0, 254, generator=rng)
    staging, _ = _allocate_training_weight_staging(sources)
    native = forward_native_to_kernel(pack_forward_weights(weights, out=staging))
    adapter = Mxfp8InputAdapter(MoeEpFc1WeightLayout.GATE_THEN_UP)
    rollout = adapter._prepare_weights(
        SimpleNamespace(fc1_weight=weights.fc1, fc2_weight=weights.fc2),
        SimpleNamespace(intermediate=config.public_config.model.intermediate_size, batch_invariant=True, operand_format=operand_format),
    )
    for field in fields(native):
        trained, inferred = getattr(native, field.name), getattr(rollout, field.name)
        assert trained.dtype == inferred.dtype and trained.stride() == inferred.stride()
        assert torch.equal(trained.view(torch.uint8), inferred.view(torch.uint8)), field.name


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_mxfp8_operand_format_mismatch_rejected_before_execution():
    config = _training_config(batch_invariant=True, operand_format=MoeFormat.MXFP8_E5M2, validation_mode="trusted")
    e5_forward, e5_backward = _source_weights(config)
    e4_forward, e4_backward = _source_weights(_training_config())
    forward_out, backward_out = _allocate_training_weight_staging((e5_forward, e5_backward))
    mixed = MoeEpForwardWeights(e5_forward.fc1, e4_forward.fc2)
    topk_idx = torch.zeros(1, config.public_config.model.top_k, dtype=torch.int32)
    topk_weights = torch.ones(topk_idx.shape)

    with MoeEp(config.public_config) as op:
        with pytest.raises(ValueError, match="fc2_weight.format"):
            op(torch.empty(1, op.hidden_size), mixed.fc1, mixed.fc2, topk_idx, topk_weights)
        with pytest.raises(ValueError, match="weights.fc2.format"):
            op.pack_forward_weights(mixed, out=forward_out)
    with pytest.raises(ValueError, match="same MXFP8 operand format"):
        pack_forward_weights(mixed, out=forward_out)
    with pytest.raises(ValueError, match="same MXFP8 operand format"):
        pack_backward_weights(MoeEpBackwardWeights(e5_backward.w2_transpose, e4_backward.w1_transpose), out=backward_out)
    activation = quantize_mxfp8(torch.ones(1, config.public_config.model.hidden_size), axis=1)
    with pytest.raises(ValueError, match="activation.format"):
        validate_training_input(config, "activation", activation, topk_idx, topk_weights, device=activation.device, validate_expert_ids=False)
    with pytest.raises(ValueError, match="weights.fc1.payload"):
        validate_native_forward_weights(config, _native_forward(config))
    with pytest.raises(ValueError, match="weights.fc1.operand_format"):
        validate_native_discrete_forward_weights(config, _discrete_forward(config), validate_pointees=False)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_weight_packing_rejects_source_staging_alias():
    config = _training_config()
    source = _source_weights(config)
    _, backward_out = _allocate_training_weight_staging(source)
    aliased_out = MoeEpBackwardWeightStaging(
        w2_transpose_payload=source[1].w2_transpose.data,
        w2_transpose_scale=backward_out.w2_transpose_scale,
        w1_transpose_payload=backward_out.w1_transpose_payload,
        w1_transpose_scale=backward_out.w1_transpose_scale,
    )

    with pytest.raises(ValueError, match="must not alias"):
        pack_backward_weights(source[1], out=aliased_out)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_weight_staging_uses_singleton_expert_abi_strides():
    dtype = torch.float8_e4m3fn
    fc1_data = torch.empty_strided(
        (1, 128, 512),
        (128 * 512, 1, 128),
        dtype=dtype,
    )
    fc2_data = torch.empty_strided(
        (1, 256, 128),
        (256 * 128, 1, 256),
        dtype=dtype,
    )
    # Model the collapsed leading strides observed in the container.
    w2t_data = torch.empty_strided(
        (1, 128, 256),
        (256, 256, 1),
        dtype=dtype,
    )
    w1t_data = torch.empty_strided(
        (1, 512, 128),
        (128, 128, 1),
        dtype=dtype,
    )

    def weight(data):
        return SimpleNamespace(data=data, device=data.device)

    _, backward = _allocate_training_weight_staging(
        (
            SimpleNamespace(fc1=weight(fc1_data), fc2=weight(fc2_data)),
            SimpleNamespace(
                w2_transpose=weight(w2t_data),
                w1_transpose=weight(w1t_data),
            ),
        )
    )

    assert backward.w2_transpose_payload.stride() == (32768, 256, 1)
    assert backward.w1_transpose_payload.stride() == (65536, 128, 1)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("payload_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("batch_invariant", [False, True], ids=["ordinary", "batch-invariant"])
def test_batch_invariant_activation_staging_bytes_and_route_tail(dtype, payload_dtype, batch_invariant):
    from unittest.mock import patch

    import cutlass.cute as cute
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_stage import Mxfp8TrainingStager

    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3), (10, 7)))
    capacity, hidden, top_k = 129, 128, 2
    # Midpoints adjacent to 1 and different binades exercise both ties-to-even directions.
    limit = torch.finfo(payload_dtype).max
    ulp = torch.finfo(payload_dtype).eps
    block = torch.tensor([limit, -limit, 1.0 + ulp / 2, -(1.0 + 1.5 * ulp)], device=device).repeat(8)
    source = torch.empty(capacity * hidden + 1, device=device, dtype=dtype)[1:].view(capacity, hidden)
    # Tiny scales distinguish the unified BI input arithmetic from the ordinary FC1 soft mask.
    last_scale = 2.0**-120 if batch_invariant else 32
    source.copy_(torch.cat((torch.zeros_like(block), block, block * 2, block * last_scale)))
    assert source.data_ptr() % 16 == source.element_size()
    payload = torch.empty((capacity, hidden), device=device, dtype=payload_dtype)
    scales = torch.empty((256, 16), device=device, dtype=torch.float8_e8m0fnu)
    ids = torch.ones((capacity, top_k), device=device, dtype=torch.int32)
    scores = torch.ones((capacity, top_k), device=device)
    expected = torch.cat((torch.zeros_like(block), block.repeat(3))).to(payload.dtype)
    expected_sf = torch.tensor([1, 127, 128, 7] if batch_invariant else [0, 127, 128, 132], device=device, dtype=torch.uint8)
    stager = Mxfp8TrainingStager(hidden, top_k)
    with patch.object(cute, "compile", wraps=cute.compile) as compile_kernel:
        for count in (1, 17, capacity, 17, 0):
            ids.fill_(1)
            payload.view(torch.uint8).fill_(0x42)
            scales.view(torch.uint8).fill_(0x42)
            # A single transposed row is contiguous with strides (1, 1).
            live = source[0, :, None].T if count == 1 else source[:count]
            live_ids, live_scores = ids[:count], scores[:count]
            if count == capacity:
                live_ids, live_scores = torch._neg_view(-live_ids), torch._neg_view(-live_scores)
            stager.stage(live, live_ids, live_scores, payload, scales, ids, scores, batch_invariant=batch_invariant)
            assert torch.equal(payload[:count].view(torch.uint8), expected.view(torch.uint8).expand(count, -1))
            assert torch.equal(scales[:count, :4].view(torch.uint8), expected_sf.expand(count, -1))
            assert ids[:count].eq(1).all()
            assert scores[:count].eq(1).all()
            assert ids[count:].eq(-1).all()
        compile_kernel.assert_called_once()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_mxfp8_training_input_bypasses_quantization_stager():
    class RejectingStager:
        def stage(self, *args, **kwargs):
            raise AssertionError("MXFP8 input must bypass the quantization stager")

    token_count = 2
    hidden = 32
    top_k = 2
    value = BlockScaledTensor(
        data=torch.ones((token_count, hidden), dtype=torch.float8_e4m3fn),
        scale=torch.ones((token_count, hidden // 32), dtype=torch.float8_e8m0fnu),
        format="mxfp8",
        logical_shape=(token_count, hidden),
        axis=1,
    )
    topk_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.75, 0.25], [0.625, 0.375]], dtype=torch.float32)
    activation_data = torch.empty((4, hidden), dtype=torch.float8_e4m3fn)
    activation_sf = torch.empty((4, hidden // 32), dtype=torch.float8_e8m0fnu)
    routing_idx = torch.empty((4, top_k), dtype=torch.int32)
    routing_weights = torch.empty((4, top_k), dtype=torch.float32)

    _stage_input(
        type("Owner", (), {"stager": RejectingStager()})(),
        value,
        topk_idx,
        topk_weights,
        activation_data,
        activation_sf,
        routing_idx,
        routing_weights,
    )

    torch.testing.assert_close(activation_data[:token_count], value.data)
    torch.testing.assert_close(activation_sf[:token_count], value.scale)
    torch.testing.assert_close(routing_idx[:token_count], topk_idx)
    torch.testing.assert_close(routing_weights[:token_count], topk_weights)
    # Data, scales, and routing weights outside the runtime token range are
    # unspecified after removing the production-side poison fills.
    assert routing_idx[token_count:].eq(-1).all()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("alias_routes", [False, True])
def test_mxfp8_training_input_already_in_symmetric_staging_is_not_copied(alias_routes):
    token_count = 2
    capacity = 4
    hidden = 32
    top_k = 2
    activation_data = torch.ones((capacity, hidden), dtype=torch.float8_e4m3fn)
    activation_sf = torch.ones((capacity, hidden // 32), dtype=torch.float8_e8m0fnu)
    value = BlockScaledTensor(
        data=activation_data[:token_count],
        scale=activation_sf[:token_count],
        format="mxfp8",
        logical_shape=(token_count, hidden),
        axis=1,
    )
    topk_idx = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.75, 0.25], [1.0, 0.0]], dtype=torch.float32)
    routing_idx = torch.zeros((capacity, top_k), dtype=torch.int32)
    routing_weights = torch.empty((capacity, top_k), dtype=torch.float32)
    tail_data = activation_data[token_count:].clone()
    tail_scale = activation_sf[token_count:].clone()

    _stage_input(
        object(),
        value,
        routing_idx[:token_count].copy_(topk_idx) if alias_routes else topk_idx,
        routing_weights[:token_count].copy_(topk_weights) if alias_routes else topk_weights,
        activation_data,
        activation_sf,
        routing_idx,
        routing_weights,
    )

    torch.testing.assert_close(activation_data[token_count:], tail_data)
    torch.testing.assert_close(activation_sf[token_count:], tail_scale)
    torch.testing.assert_close(routing_idx[:token_count], topk_idx)
    torch.testing.assert_close(routing_weights[:token_count], topk_weights)
    assert routing_idx[token_count:].eq(-1).all()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_native_execution_rejects_compact_or_wrong_layout_scales():
    config = _training_config()
    model = config.public_config.model
    experts_per_rank = config.topology.experts_per_rank
    native = _native_forward(config)
    bad = MoeEpNativeForwardWeights(
        fc1=MoeEpNativeWeight(
            native.fc1.payload,
            torch.empty(
                (
                    experts_per_rank,
                    model.hidden_size // 32,
                    2 * model.intermediate_size,
                ),
                dtype=torch.float8_e8m0fnu,
            ),
            native.fc1.layout_id,
        ),
        fc2=native.fc2,
    )
    with pytest.raises(ValueError, match=r"weights\.fc1\.scale shape"):
        validate_native_forward_weights(config, bad)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("phase", "missing"),
    (
        ("forward", "fc1_preact"),
        ("forward", "output"),
        ("forward", "fc1_a"),
        ("forward", "fc1_sfa"),
        ("forward", "valid_route_counts"),
        ("forward", "expert_offsets"),
        ("backward", "grad_activation"),
        ("backward", "dprob"),
        ("backward", "fc1_b"),
        ("backward", "fc1_sfb"),
        ("backward", "fc2_a"),
        ("backward", "fc2_sfa"),
        ("backward", "fc2_b"),
        ("backward", "fc2_sfb"),
    ),
)
def test_training_output_requirements_reject_missing_fields(phase, missing):
    requirement = ((1,), (1,), torch.float32, 1)
    if phase == "forward":
        names = (
            "output",
            "fc1_preact",
            "fc1_a",
            "fc1_sfa",
            "valid_route_counts",
            "expert_offsets",
        )
        values = {name: torch.empty(1) for name in names}
        values[missing] = None
        output = MoeEpTrainingForwardOutputs(**values)
        validate = validate_training_forward_outputs
    else:
        names = (
            "grad_activation",
            "dprob",
            "fc1_b",
            "fc1_sfb",
            "fc2_a",
            "fc2_sfa",
            "fc2_b",
            "fc2_sfb",
        )
        values = {name: torch.empty(1) for name in names}
        values[missing] = None
        output = MoeEpTrainingBackwardOutputs(**values)
        validate = validate_training_backward_outputs
    requirements = {name: requirement for name in names}
    with pytest.raises(TypeError, match=rf"out\.{missing} must be a torch.Tensor"):
        validate(output, requirements, device=torch.device("cpu"))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_output_types_remain_optional_before_validation():
    empty_forward = MoeEpTrainingForwardOutputs()
    assert empty_forward.fc1_preact is None
    assert empty_forward.output is None
    forward = MoeEpTrainingForwardOutputs(fc1_preact=torch.empty(1))
    backward = MoeEpTrainingBackwardOutputs()
    assert forward.output is None
    assert backward.grad_activation is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_forward_state_validation_uses_output_contract_names():
    requirement = ((1,), (1,), torch.float32, 1)
    requirements = {
        name: requirement
        for name in (
            "fc1_preact",
            "fc1_a",
            "fc1_sfa",
            "valid_route_counts",
            "expert_offsets",
        )
    }
    with pytest.raises(
        TypeError,
        match=r"out\.fc1_a must be a torch.Tensor",
    ):
        validate_training_forward_state(
            fc1_preact=torch.empty(1),
            fc1_a=None,
            fc1_sfa=torch.empty(1),
            valid_route_counts=torch.empty(1),
            expert_offsets=torch.empty(1),
            requirements=requirements,
            device=torch.device("cpu"),
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_backward_rejects_missing_output_bundle_after_prepare():
    op = MoeEp(_training_public_config())
    op._training_state = object()
    op._training_requirements = {}
    state = op._execution_state
    backend = SimpleNamespace(
        resolved_config=state.resolved_config,
        device=torch.device("cuda", 0),
    )
    op._execution_state = replace(state, backend=backend)
    with pytest.raises(TypeError, match="out must be a MoeEpTrainingBackwardOutputs"):
        op.training_backward(
            torch.empty((0, 128), dtype=torch.bfloat16),
            torch.empty((0, 2), dtype=torch.int32),
            torch.empty((0, 2), dtype=torch.float32),
            weights=None,
            fc1_preact=torch.empty((0, 512), dtype=torch.bfloat16),
            out=None,
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_wgrad_assembly_returns_only_caller_owned_views():
    buffers = {
        name: torch.empty(1)
        for name in (
            "fc1_a",
            "fc1_sfa",
            "fc1_b",
            "fc1_sfb",
            "fc2_a",
            "fc2_sfa",
            "fc2_b",
            "fc2_sfb",
            "valid_route_counts",
            "expert_offsets",
        )
    }
    backward = MoeEpTrainingBackwardOutputs(
        fc1_b=buffers["fc1_b"],
        fc1_sfb=buffers["fc1_sfb"],
        fc2_a=buffers["fc2_a"],
        fc2_sfa=buffers["fc2_sfa"],
        fc2_b=buffers["fc2_b"],
        fc2_sfb=buffers["fc2_sfb"],
    )
    operands = assemble_training_wgrad_operands(
        fc1_a=buffers["fc1_a"],
        fc1_sfa=buffers["fc1_sfa"],
        valid_route_counts=buffers["valid_route_counts"],
        expert_offsets=buffers["expert_offsets"],
        backward=backward,
    )
    assert isinstance(operands, MoeEpTrainingWgradOperands)
    for name in buffers:
        assert getattr(operands, name).data_ptr() == buffers[name].data_ptr()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_private_training_state_has_no_bound_weights_or_wgrad_exporter():
    config = _training_config()
    forward, backward = _training_prepared_pair(config)
    state = _Mxfp8TrainingState(
        config,
        torch.device("cpu"),
        forward,
        backward,
    )
    assert not hasattr(state, "weight_bindings")
    assert not hasattr(state, "wgrad_exporter")
    assert not hasattr(state, "slot_count")
    assert not hasattr(state, "lane_count")
    assert all(
        "fc1_preact" not in region.name
        for region in (
            *state.requirements.symmetric_regions,
            *state.requirements.local_regions,
        )
    )

    requirements = state.public_requirements()
    model = config.public_config.model
    assert requirements["fc1_a"] == (
        (forward.pool_token_capacity, model.hidden_size),
        (model.hidden_size, 1),
        torch.float8_e4m3fn,
        128,
    )
    assert requirements["fc1_b"][1] == (2 * model.intermediate_size, 1)
    assert requirements["fc2_a"][:2] == (
        (forward.pool_token_capacity, model.intermediate_size),
        (model.intermediate_size, 1),
    )
    assert requirements["fc2_b"][1] == (1, forward.pool_token_capacity)
    assert requirements["grad_activation"][2] is torch.bfloat16


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_private_training_workspace_keeps_only_live_instance_scratch():
    config = _training_config()
    forward, backward = _training_prepared_pair(config)
    state = _Mxfp8TrainingState(
        config,
        torch.device("cpu"),
        forward,
        backward,
    )
    flat = WorkspaceViews(
        token_count=0,
        symmetric={region.name: torch.empty(region.nbytes, dtype=torch.uint8) for region in state.requirements.symmetric_regions},
        local={region.name: torch.empty(region.nbytes, dtype=torch.uint8) for region in state.requirements.local_regions},
        peer_mapping=object(),
    )

    scratch = state._scratch_views(flat)
    forward_workspace = state._phase_workspace(
        flat,
        forward.workspace_requirements,
        phase="forward",
    )
    backward_workspace = state._phase_workspace(
        flat,
        backward.workspace_requirements,
        phase="backward",
    )
    assert "col_quant_data" not in forward_workspace.local
    assert "col_quant_sf" not in forward_workspace.local
    assert "kernel_local_workspace" in forward_workspace.local
    assert "backward_aux_data" in backward_workspace.local
    assert "backward_aux_scale" in backward_workspace.local
    assert forward_workspace.local["topk_idx"].data_ptr() == scratch.routing_topk_idx.data_ptr()
    assert backward_workspace.local["topk_idx"].data_ptr() == scratch.routing_topk_idx.data_ptr()
    assert forward_workspace.symmetric["topk_weights"].data_ptr() == scratch.routing_topk_weights.data_ptr()
    assert backward_workspace.symmetric["topk_weights"].data_ptr() == scratch.routing_topk_weights.data_ptr()
    names = {
        region.name
        for region in (
            *state.requirements.symmetric_regions,
            *state.requirements.local_regions,
        )
    }
    removed = (
        "valid_route_counts",
        "expert_offsets",
        "fc1_recompute",
        "fc1_recompute_sf",
        "fc1_col_output",
        "fc1_col_output_sf",
        "grad_y2",
        "grad_y2_sf",
        "col_quant_data",
        "col_quant_sf",
    )
    assert not any(any(name.endswith(removed_name) for removed_name in removed) for name in names)
    assert not any(name.startswith("lane.") for name in names)
    assert "routing.local.routing_topk_idx" in names
    assert "routing.symmetric.routing_topk_weights" in names
    assert "backward.local.backward_aux_data" in names
    assert "backward.local.backward_aux_scale" in names
    assert "forward.symmetric.output_data" in names
    assert "backward.symmetric.output_data" in names
    assert "backward.symmetric.backward_dprob" in names


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_views_require_col_quant_snapshot():
    config = _training_config()
    forward, backward = _training_prepared_pair(config)
    forward.col_quant_sizes_offset = None
    state = _Mxfp8TrainingState(
        config,
        torch.device("cpu"),
        forward,
        backward,
    )
    with pytest.raises(RuntimeError, match="persistent col-quant expert-size snapshot"):
        state.views(token_count=0)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_abi_fingerprint_covers_workspace_and_native_layouts():
    config = _training_config(
        ep_size=2,
        ep_global_ranks=(0, 1),
    )
    forward = _training_abi_prepared("forward")
    backward = _training_abi_prepared("backward")
    requirements = WorkspaceRequirements(
        max_tokens_per_rank=4,
        symmetric_regions=(BufferRegion("symmetric", 256),),
        local_regions=(BufferRegion("local", 128),),
    )
    first = _build_training_abi_facts(
        config,
        forward,
        backward,
        requirements,
        source_tree_digest="source",
    )
    repeated = _build_training_abi_facts(
        config,
        forward,
        backward,
        requirements,
        source_tree_digest="source",
    )
    changed_requirements = WorkspaceRequirements(
        max_tokens_per_rank=4,
        symmetric_regions=(BufferRegion("symmetric.changed", 256),),
        local_regions=(BufferRegion("local", 128),),
    )
    changed_workspace = _build_training_abi_facts(
        config,
        forward,
        backward,
        changed_requirements,
        source_tree_digest="source",
    )
    discrete_forward = _training_abi_prepared(
        "forward",
        weight_storage_mode="discrete",
    )
    discrete_backward = _training_abi_prepared(
        "backward",
        weight_storage_mode="discrete",
    )
    changed_storage_mode = _build_training_abi_facts(
        config,
        discrete_forward,
        discrete_backward,
        requirements,
        source_tree_digest="source",
    )

    assert first["schema_version"] == 7
    assert first["wgrad_kernel"] is None
    assert first["geometry"]["physical_recv_pool_rows"] == 128
    assert first["geometry"]["logical_recv_route_capacity"] == 16
    assert first["geometry"]["required_padded_rows"] == 128
    assert first["geometry"]["activation_sf_pool_rows"] == 128
    assert first["geometry"]["combine_sf_pool_rows"] == 128
    assert "max_recv_size_per_rank" not in first["geometry"]
    assert "lane_count" not in first["resources"]
    assert first["native_weight_layouts"] == [layout.value for layout in MoeEpNativeWeightLayout]
    assert canonical_json_sha256(first) == canonical_json_sha256(repeated)
    assert canonical_json_sha256(first) != canonical_json_sha256(changed_workspace)
    assert canonical_json_sha256(first) != canonical_json_sha256(changed_storage_mode)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_workspace_harmonizes_symmetric_regions(monkeypatch):
    requirements = WorkspaceRequirements(
        max_tokens_per_rank=1,
        symmetric_regions=(
            BufferRegion("first", 1),
            BufferRegion("second", 257),
        ),
        local_regions=(BufferRegion("local", 1),),
    )
    runtime = type("Runtime", (), {"world_size": 2, "group": object()})()

    def all_reduce(tensor, *, op, group):
        assert group is runtime.group
        if tensor.numel() == 2 and op == torch.distributed.ReduceOp.MAX:
            tensor.copy_(torch.tensor([257, 257], dtype=torch.int64))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    sizes = _reduce_symmetric_region_sizes(requirements, runtime, torch.device("cpu"), preflight=lambda _: contextlib.nullcontext())
    harmonized = _harmonize_symmetric_regions(requirements, sizes)

    assert tuple(region.nbytes for region in harmonized.symmetric_regions) == (
        257,
        257,
    )
    assert harmonized.local_regions == requirements.local_regions


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_contract_rejects_cross_bundle_aliases():
    storage = torch.empty(16)
    with pytest.raises(ValueError, match="out must not alias saved"):
        validate_training_non_aliasing(
            {
                "saved": storage[:8],
                "out": storage[4:12],
            }
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_methods_require_prepare_and_do_not_expose_cleanup():
    op = MoeEp(_training_public_config())
    assert hasattr(op, "prepare_training")
    assert hasattr(op, "training_forward")
    assert hasattr(op, "training_backward")
    assert not hasattr(op, "training_lanes")
    assert not hasattr(op, "prepare_training_resources")
    assert not hasattr(op, "refresh_weights")
    assert not hasattr(op, "finalize_overflow")
    with pytest.raises(RuntimeError, match="prepare_training"):
        op.training_forward(
            torch.empty((0, 128), dtype=torch.bfloat16),
            torch.empty((0, 2), dtype=torch.int32),
            torch.empty((0, 2), dtype=torch.float32),
            weights=_native_forward(_training_config()),
            out=MoeEpTrainingForwardOutputs(
                fc1_preact=torch.empty((0, 512), dtype=torch.bfloat16),
            ),
        )

    conventional = MoeEp(
        _moe_ep_config(
            num_experts=2,
            hidden_size=128,
            intermediate_size=256,
            top_k=2,
            max_tokens_per_rank=4,
            physical_recv_pool_rows=128,
        )
    )
    with pytest.raises(
        ValueError,
        match="fc1_weight_layout=GATE_UP_INTERLEAVED_32",
    ):
        conventional.prepare_training()


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_training_graph_error_mode_overflow_asserts_on_all_ep2_ranks():
    _require_distributed_training(2)
    env = os.environ.copy()
    env.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    # The probe runs in a fresh interpreter and imports moe_ep.*, so test/python must be on its path.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
    probe = Path(__file__).with_name("probe_moe_ep_training_graph.py")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=2",
            str(probe),
            "--pattern=smoke",
            "--cycles=1",
            "--timeout-seconds=180",
            "--expect-overflow-assert",
            "--asymmetric-overflow",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    combined_output = result.stdout + result.stderr
    assert result.returncode == 0, combined_output
    assert combined_output.count("MOE_EP_EP2_ERROR_MODE_OVERFLOW_PASS") == 2


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_training_graph_drop_mode_overflow_completes_forward_and_backward():
    _require_distributed_training(2)
    env = os.environ.copy()
    env.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    # The probe runs in a fresh interpreter and imports moe_ep.*, so test/python must be on its path.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
    probe = Path(__file__).with_name("probe_moe_ep_training_graph.py")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=2",
            str(probe),
            "--pattern=smoke",
            "--cycles=1",
            "--diagnostic-replays=1",
            "--burst-replays=1",
            "--timeout-seconds=180",
            "--asymmetric-overflow",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    combined_output = result.stdout + result.stderr
    assert result.returncode == 0, combined_output
    assert "stateless MoeEP training graph probe passed" in combined_output


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    ("weight_storage_mode", "physical_recv_pool_rows"),
    (
        (MoeEpNativeWeightStorageMode.CONTIGUOUS, 131968),
        (MoeEpNativeWeightStorageMode.DISCRETE, 132096),
    ),
)
def test_ds3_prepares_qualified_upstream_kernel(
    weight_storage_mode,
    physical_recv_pool_rows,
):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        prepare_backward_kernel,
    )
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile_common import (
        _prepare_environment,
    )

    device = _training_device()
    architecture, launch_cluster_count = _prepare_environment(
        device,
        cluster_size=2,
        context="backward test",
    )
    resolved = _qualified_ds3_training_config(
        MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern"),
        physical_recv_pool_rows=physical_recv_pool_rows,
        training_weight_storage_mode=weight_storage_mode,
    )
    config = Mxfp8KernelConfig.for_training_backward(
        resolved,
        launch_cluster_count=launch_cluster_count,
    )
    prepared = prepare_backward_kernel(
        resolved,
        config,
        device,
        architecture=architecture,
    )

    assert prepared.pool_token_capacity == physical_recv_pool_rows
    assert prepared.kernel.resolved_dgrad_config["schedule_mode"] == "phase_interleave"
    # The mode actually built: an explicit "rank" never falls back to "off".
    assert prepared.kernel.input_dedup_mode == "rank"


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("operand_format", ["mxfp8", "mxfp8_e5m2"], ids=["e4m3", "e5m2"])
def test_blackwell_ep1_backward_after_batch_invariant_forward_matches_reference(operand_format):
    device = _mxfp8_test_device(1, architectures=((10, 0), (10, 3)))
    _batch_invariant_backward_case(device, operand_format)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_rubin_sm_e5m2_without_wgrad():
    from cudnn import MoeEpTuningConfig

    _batch_invariant_backward_case(_sm107_device(), "mxfp8_e5m2", training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="sm_specialized"))


def _batch_invariant_backward_case(device, operand_format, **tuning):
    args = make_forward_inputs(device, operand_format=operand_format)
    args = (*args[:4], args[4].float())
    tokens = args[0].shape[0]
    grad_output = _grad_output(device, tokens, seed=20260911)

    reference = _reference_backward(_forward_config(generate_c=True), operand_format=operand_format)
    reference_args = _reference_args(args)
    expected_y, fc1_c, routes = reference(*reference_args)
    expected_grads = reference.backward(grad_output, *reference_args[1:], fc1_c, routes, quantized_router_grad=True)

    config = _training_public_config(batch_invariant=True, operand_format=operand_format, max_tokens_per_rank=tokens, physical_recv_pool_rows=None, **tuning)
    with MoeEp(config) as op:
        op.prepare_training(device=device)
        source = _fixed_training_weights(args)
        forward, backward = _allocate_training_weight_staging(source)
        weights = op.pack_forward_weights(source[0], out=forward), op.pack_backward_weights(source[1], out=backward)

        def run(dy):
            outputs = op.alloc_training_forward_outputs(), op.alloc_training_backward_outputs()
            y, dx, dprob, operands = _run_stateless_training_step(op, args, dy, weights, outputs)
            _assert_matches_reference(y, expected_y)
            # FP32 dprob uses atomic reductions and is checked numerically on each launch.
            _assert_backward_matches((dx, dprob), expected_grads, args[3])
            return {"output": y, "dx": dx, **_training_operand_replay_tensors(operands, ("fc1_a", "fc1_b", "fc2_a", "fc2_b"))}

        first = snapshot(run(grad_output))
        assert_bitwise(run(torch._neg_view(-grad_output)), first, "EP1 training replay with a negative grad_output view")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    "dgrad_optimization",
    ("baseline", "rolling", "ds3_ep4_pattern"),
)
@pytest.mark.parametrize(
    "forward_tuning",
    ({}, {"scheduling": "phase_interleave", "mixed_cga": True}),
    ids=("forward-default", "forward-phase-mixed"),
)
def test_discrete_training_forward_backward_and_graph_match_reference(
    dgrad_optimization,
    forward_tuning,
):
    from cudnn import MoeEpTuningConfig

    device = _training_device()
    _skip_forward_tuning_declined_on_device(device, forward_tuning)
    _skip_dgrad_profile_declined_on_device(device, dgrad_optimization)
    args = make_forward_inputs(device)
    args = (*args[:4], args[4].float().contiguous())
    grad_output = _grad_output(device, args[0].shape[0], seed=20260911)
    max_tokens = args[0].shape[0]
    expected = _fixed_training_reference(
        args,
        grad_output,
        combine_format="bf16",
        gate_up_clamp=None,
        max_tokens_per_rank=max_tokens,
        physical_recv_pool_rows=256,
    )
    source_weights = _fixed_training_weights(args)

    with MoeEp(
        _training_public_config(
            top_k=args[3].shape[1],
            max_tokens_per_rank=max_tokens,
            physical_recv_pool_rows=256,
            combine_format="bf16",
            training_weight_storage_mode=(MoeEpNativeWeightStorageMode.DISCRETE),
            training_forward_tuning=MoeEpTuningConfig(**forward_tuning),
            training_backward_tuning=MoeEpTuningConfig(
                dgrad_optimization=dgrad_optimization,
            ),
        )
    ) as op:
        requirements = op.prepare_training(device=device)
        forward_staging, backward_staging = _allocate_training_weight_staging(source_weights)
        packed_forward = op.pack_forward_weights(
            source_weights[0],
            out=forward_staging,
        )
        packed_backward = op.pack_backward_weights(
            source_weights[1],
            out=backward_staging,
        )
        (
            discrete_forward,
            discrete_backward,
            discrete_owners,
        ) = _make_discrete_training_weights(
            packed_forward,
            packed_backward,
        )
        assert discrete_owners
        state = op._training_state
        assert state is not None
        for prepared in (state.forward_prepared, state.backward_prepared):
            # Mixed CGA keeps one descriptor set per preferred and fallback cluster role.
            roles = 1 + int(getattr(prepared.kernel, "is_mixed_cga", False))
            descriptor_region = prepared.kernel.weight_descriptor_region
            assert prepared.kernel._mega_device_workspace.nbytes(descriptor_region) == op.experts_per_rank * 4 * 128 * roles

        symmetric = op.training_symmetric_buffers()
        forward_out, backward_out = _allocate_stateless_training_outputs(
            requirements,
            device,
            symmetric,
        )

        def run():
            y = op.training_forward(
                args[0],
                args[3],
                args[4],
                weights=discrete_forward,
                out=forward_out,
            )
            dx, dprob, operands = op.training_backward(
                grad_output,
                args[3],
                args[4],
                weights=discrete_backward,
                fc1_preact=forward_out.fc1_preact,
                fc1_a=forward_out.fc1_a,
                fc1_sfa=forward_out.fc1_sfa,
                valid_route_counts=forward_out.valid_route_counts,
                expert_offsets=forward_out.expert_offsets,
                out=backward_out,
            )
            return y, dx, dprob, operands

        eager = run()
        torch.cuda.synchronize(device)
        _assert_matches_reference(eager[0], expected[0])
        _assert_backward_matches(
            (eager[1], eager[2]),
            (expected[1], expected[2]),
            args[3],
        )
        _assert_wgrads_match_reference(
            eager[3],
            expected[3],
            weight_interleave_size=32,
        )
        # Every dgrad profile produces the operands training_wgrad consumes in place.
        dense_wgrads = _dense_wgrads_from_operands(eager[3])
        grouped_wgrads = _dense_wgrads_from_grouped_kernel(eager[3])
        _assert_wgrad_padding_rows_contribute_zero(eager[3])
        wgrads = _run_training_wgrad(op, eager[3], _allocate_training_wgrad_outputs(dense_wgrads))
        torch.cuda.synchronize(device)
        _assert_training_wgrads_match(wgrads, dense_wgrads, grouped=grouped_wgrads)

        table_addresses = tuple(table.data_ptr() for bundle in (discrete_forward, discrete_backward) for table in MoeEp._discrete_pointer_tables(bundle))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        graph.replay()
        torch.cuda.synchronize(device)
        assert table_addresses == tuple(
            table.data_ptr() for bundle in (discrete_forward, discrete_backward) for table in MoeEp._discrete_pointer_tables(bundle)
        )
        _assert_matches_reference(captured[0], expected[0])
        _assert_backward_matches(
            (captured[1], captured[2]),
            (expected[1], expected[2]),
            args[3],
        )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("profile", ("baseline", "rolling"))
@pytest.mark.parametrize("combine_format", ("bf16", "mxfp8"))
@pytest.mark.parametrize("weight_storage_mode", ("contiguous", "discrete"))
@pytest.mark.parametrize("token_back_mode", ("epi_warps", "standalone_warps"))
@pytest.mark.parametrize("input_dedup_mode", ("off", "rank"), ids=("dedup-off", "dedup-rank"))
def test_rubin_ep1_backward_transport_matches_reference(profile, combine_format, weight_storage_mode, token_back_mode, input_dedup_mode):
    _run_backward_reference_case(
        device=_sm107_device(),
        ep_group=None,
        ep_rank=0,
        ep_size=1,
        combine_format=combine_format,
        native_weight_storage_mode=weight_storage_mode,
        backward_tuning_kwargs=dict(dgrad_optimization=profile, token_back_mode=token_back_mode, input_dedup_mode=input_dedup_mode),
        dedup_peer_stride=0,
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("world_size", [2, 4], ids=["ep2", "ep4"])
@pytest.mark.parametrize(
    "token_back_mode, input_dedup_mode",
    [
        pytest.param("standalone_warps", "rank", id="standalone-rank"),
        pytest.param("standalone_warps", "off", id="standalone-off"),
        pytest.param("epi_warps", "rank", id="epi-rank"),
    ],
)
def test_rubin_multigpu_backward_transport_matches_reference(world_size, token_back_mode, input_dedup_mode, tmp_path):
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    tuning = dict(dgrad_optimization="rolling", token_back_mode=token_back_mode, input_dedup_mode=input_dedup_mode)
    context = mp.spawn(
        _distributed_backward_worker,
        args=(world_size, str(tmp_path / "transport.init"), "contiguous", None, tuning, world_size == 2 and input_dedup_mode == "rank"),
        nprocs=world_size,
        join=False,
    )
    _join_spawned_with_deadline(context, what=f"Rubin EP{world_size} backward {token_back_mode}/{input_dedup_mode}")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("mode", ["config", "device", "create", "construct", "autotune-create"])
def test_rubin_ep2_training_preflight_failure_agrees_across_ranks(mode, tmp_path):
    _require_distributed_sm107(2)
    context = mp.spawn(
        _distributed_training_preflight_worker,
        args=(2, str(tmp_path / "preflight.init"), mode),
        nprocs=2,
        join=False,
    )
    _join_spawned_with_deadline(context, timeout_seconds=180, what=f"Rubin EP2 training preflight {mode}")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("world_size", [2, 4], ids=["ep2", "ep4"])
def test_discrete_training_multi_gpu_matches_reference(world_size, tmp_path):
    _require_distributed_training(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / f"discrete_training_ep{world_size}.init"
    mp.spawn(
        _distributed_backward_worker,
        args=(world_size, str(init_file), "discrete"),
        nprocs=world_size,
        join=True,
    )


_TRAINING_MIXED_CGA_TUNINGS = {
    "phase-mixed": {"mixed_cga": True, "scheduling": "phase_interleave"},
    "phase-mixed-standalone": {"mixed_cga": True, "scheduling": "phase_interleave", "token_back_mode": "standalone_warps"},
}


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("world_size", [4], ids=["ep4"])
@pytest.mark.parametrize("tuning_name", sorted(_TRAINING_MIXED_CGA_TUNINGS))
def test_training_multi_gpu_mixed_cga_matches_reference(world_size, tuning_name, tmp_path):
    """Mixed-CGA acceptance G2: upstream CI covers mixed CGA only at EP1.

    Discrete storage only: mixed CGA keeps one weight-descriptor set per cluster role there, and the multi-node
    mixed-CGA cases already cover contiguous storage. EP4 covers EP2's single-node transport.
    """

    storage_mode = "discrete"
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / f"mixed_cga_training_{tuning_name}_{storage_mode}_ep{world_size}.init"
    context = mp.spawn(
        _distributed_backward_worker,
        args=(world_size, str(init_file), storage_mode, _TRAINING_MIXED_CGA_TUNINGS[tuning_name]),
        nprocs=world_size,
        join=False,
    )
    _join_spawned_with_deadline(context, what=f"EP{world_size} mixed-CGA training {tuning_name} ({storage_mode})")


def _skip_forward_tuning_declined_on_device(device: torch.device, tuning: dict, combine_format: str = "bf16") -> None:
    """Skip a case whose training-forward tuning this device's forward kernel declines (see MegaMoeArchitecture)."""

    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for

    architecture = architecture_for(torch.cuda.get_device_capability(device))
    try:
        architecture.validate_forward_tuning("training_forward_tuning", MoeEpTuningConfig(**tuning), combine_format)
    except NotImplementedError as error:
        pytest.skip(str(error))


def _skip_dgrad_profile_declined_on_device(device: torch.device, dgrad_optimization: str) -> None:
    """Skip ds3_ep4_pattern off the DS3 EP4 workload on Blackwell SM100, which declines it there (see prepare_backward_kernel)."""

    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import BLACKWELL_SM100, architecture_for

    if dgrad_optimization == "ds3_ep4_pattern" and architecture_for(torch.cuda.get_device_capability(device)) is BLACKWELL_SM100:
        pytest.skip(
            "ds3_ep4_pattern is qualified on Blackwell SM100 only for the DS3 EP4 workload; test_ds3_ep4_profiles_match_baseline_and_reference covers it"
        )


_TRAINING_FORWARD_TUNING_CASES = {
    "bulk-auto": {"fc2_bulk_store": "auto"},
    "atomic": {"scheduling": "atomic"},
    "phase-mixed": {"scheduling": "phase_interleave", "mixed_cga": True},
    # atomic and phase_interleave switch token-back to atomic-counter claiming; standalone warps then claim that way too.
    "atomic-standalone": {"scheduling": "atomic", "token_back_mode": "standalone_warps"},
    "phase-mixed-standalone": {"scheduling": "phase_interleave", "mixed_cga": True, "token_back_mode": "standalone_warps"},
}


def _training_forward_tuning_worker(case_name: str) -> None:
    from cudnn import MoeEpTuningConfig

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    hidden = 256  # FC2 bulk stores need whole 256-column FC2 tiles.
    base_args = _make_forward_case(
        device,
        experts=2,
        tokens=5,
        hidden=hidden,
        intermediate=256,
        top_k=2,
        index_dtype=torch.int32,
        weight_dtype=torch.float32,
    )
    args = (base_args[0].dequantize(torch.bfloat16).contiguous(), *base_args[1:4], base_args[4].float().contiguous())
    token_count = args[0].shape[0]
    grad_output = _grad_output(device, token_count, seed=20261111, hidden_size=hidden)
    expected = _fixed_training_reference(
        args,
        grad_output,
        combine_format="bf16",
        gate_up_clamp=None,
        max_tokens_per_rank=token_count,
        physical_recv_pool_rows=256,
    )
    source_weights = _fixed_training_weights(args)

    def forward_outputs(tuning, calls):
        with MoeEp(
            _training_public_config(
                hidden_size=hidden,
                top_k=args[3].shape[1],
                max_tokens_per_rank=token_count,
                physical_recv_pool_rows=256,
                combine_format="bf16",
                training_forward_tuning=tuning,
            )
        ) as op:
            requirements = op.prepare_training(device=device)
            forward_staging, _ = _allocate_training_weight_staging(source_weights)
            native_forward = op.pack_forward_weights(source_weights[0], out=forward_staging)
            forward_out, _ = _allocate_stateless_training_outputs(requirements, device, op.training_symmetric_buffers())
            results = [op.training_forward(args[0], args[3], args[4], weights=native_forward, out=forward_out).clone() for _ in range(calls)]
            torch.cuda.synchronize(device)
            return results

    (default_output,) = forward_outputs(MoeEpTuningConfig(), 1)
    # Repeated calls reuse the zero-once workspace: the kernel's tail reset must hold.
    for output in forward_outputs(MoeEpTuningConfig(**_TRAINING_FORWARD_TUNING_CASES[case_name]), 3):
        _assert_matches_reference(output, expected[0])
        assert torch.equal(output.view(torch.int16), default_output.view(torch.int16))


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("case_name", sorted(_TRAINING_FORWARD_TUNING_CASES))
def test_training_forward_kernel_tuning_does_not_accumulate_across_calls(case_name):
    _skip_forward_tuning_declined_on_device(_training_device(), _TRAINING_FORWARD_TUNING_CASES[case_name])
    _run_isolated(
        _training_forward_tuning_worker,
        (case_name,),
        what=f"training forward tuning case {case_name}",
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
def test_ds3_ep4_profiles_match_baseline_and_reference(routing, tmp_path):
    """Run baseline, rolling and ds3_ep4_pattern on the qualified DS3 EP4 workload.

    Kernel and oracle consume one pre-quantized MXFP8 output gradient. Each profile must
    meet norm bounds against the independent oracle and stay within 10% of baseline's
    error. All profiles use the same FP8 conversion and must reproduce baseline outputs
    bit for bit, with dprob allowed FP32 reduction-order noise.
    """

    world_size = 4
    _require_distributed_training(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / f"ds3_numerics_{routing}.init"
    mp.spawn(
        _distributed_ds3_numerics_worker,
        args=(world_size, str(init_file), routing),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    (
        "input_dtype",
        "combine_format",
        "token_count",
        "capacity",
        "routing",
        "expected_physical_pool",
        "expected_effective_pool",
    ),
    (
        pytest.param(
            torch.bfloat16,
            "bf16",
            5,
            5,
            "topk2-balanced",
            256,
            256,
            id="bf16-combine-full",
        ),
        pytest.param(
            torch.float32,
            "bf16",
            5,
            129,
            "topk2-balanced",
            512,
            256,
            id="bf16-combine-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            5,
            257,
            "topk2-balanced",
            768,
            256,
            id="bf16-combine-long-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            129,
            129,
            "topk2-balanced",
            512,
            512,
            id="bf16-combine-large-effective-full",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            129,
            257,
            "topk2-balanced",
            768,
            512,
            id="bf16-combine-two-ktiles-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            129,
            385,
            "topk2-balanced",
            1024,
            512,
            id="bf16-combine-large-effective-long-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            257,
            257,
            "topk2-balanced",
            768,
            768,
            id="bf16-combine-three-block-full",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            5,
            129,
            "topk1-uneven",
            256,
            256,
            id="bf16-combine-topk1-uneven",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            5,
            129,
            "topk1-empty",
            256,
            128,
            id="bf16-combine-topk1-empty",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            5,
            257,
            "topk1-empty",
            384,
            128,
            id="bf16-combine-topk1-empty-long-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "bf16",
            129,
            257,
            "topk1-uneven",
            384,
            256,
            id="bf16-combine-topk1-dynamic-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "mxfp8",
            5,
            5,
            "topk2-balanced",
            256,
            256,
            id="mxfp8-combine-full",
        ),
        pytest.param(
            torch.float32,
            "mxfp8",
            5,
            129,
            "topk2-balanced",
            512,
            256,
            id="mxfp8-combine-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "mxfp8",
            5,
            257,
            "topk2-balanced",
            768,
            256,
            id="mxfp8-combine-long-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "mxfp8",
            257,
            385,
            "topk2-balanced",
            1024,
            768,
            id="mxfp8-combine-three-block-tail",
        ),
        pytest.param(
            torch.bfloat16,
            "mxfp8",
            5,
            129,
            "topk1-empty",
            256,
            128,
            id="mxfp8-combine-topk1-empty",
        ),
        pytest.param(
            torch.bfloat16,
            "mxfp8",
            129,
            385,
            "topk1-empty",
            512,
            256,
            id="mxfp8-combine-topk1-empty-long-tail",
        ),
    ),
)
def test_stateless_training_ep1_poisoned_capacity_matches_reference(
    input_dtype,
    combine_format,
    token_count,
    capacity,
    routing,
    expected_physical_pool,
    expected_effective_pool,
):
    """Consumers must ignore poisoned capacity tails across dynamic expert ranges."""

    device = _training_device()
    base_args = make_forward_inputs(device)
    repeats = (token_count + base_args[0].shape[0] - 1) // base_args[0].shape[0]
    activation = base_args[0].dequantize(input_dtype).repeat((repeats, 1))[:token_count].contiguous()
    repeated_topk_idx = base_args[3].repeat((repeats, 1))[:token_count].contiguous()
    repeated_topk_weights = base_args[4].repeat((repeats, 1))[:token_count].contiguous()
    if routing == "topk2-balanced":
        topk_idx = repeated_topk_idx
        topk_weights = repeated_topk_weights
    elif routing == "topk1-uneven":
        topk_idx = repeated_topk_idx[:, :1].contiguous()
        topk_weights = repeated_topk_weights[:, :1].contiguous()
    elif routing == "topk1-empty":
        topk_idx = torch.zeros_like(repeated_topk_idx[:, :1])
        topk_weights = torch.ones_like(repeated_topk_weights[:, :1])
    else:
        raise AssertionError(f"unknown routing scenario {routing!r}")
    args = (
        activation,
        base_args[1],
        base_args[2],
        topk_idx,
        topk_weights.float().contiguous(),
    )
    original_topk_idx = args[3].clone()
    assert args[0].shape[0] <= capacity
    physical_recv_pool_rows = expected_physical_pool
    grad_output = _grad_output(device, args[0].shape[0], seed=20260902)
    expected = _fixed_training_reference(
        args,
        grad_output,
        combine_format=combine_format,
        gate_up_clamp=None,
        max_tokens_per_rank=capacity,
        physical_recv_pool_rows=physical_recv_pool_rows,
    )
    if original_topk_idx.shape[1] == 2:
        alternate_topk_idx = original_topk_idx.flip(1).contiguous()
    elif routing == "topk1-uneven":
        # Concentrate all routes in expert 0. This changes the total effective
        # pool only while token_count fits in one 128-row padding block.
        alternate_topk_idx = torch.zeros_like(original_topk_idx)
    else:
        # Move the sole active expert: [128, 128] becomes [0, 128].
        alternate_topk_idx = (1 - original_topk_idx).contiguous()

    def expected_offsets(indices):
        route_counts = torch.bincount(indices.cpu().flatten(), minlength=args[1].shape[0])
        padded_counts = ((route_counts + 127) // 128) * 128
        return tuple(torch.cumsum(padded_counts, dim=0).tolist())

    expected_original_offsets = expected_offsets(original_topk_idx)
    expected_alternate_offsets = expected_offsets(alternate_topk_idx)
    assert expected_original_offsets[-1] == expected_effective_pool
    if routing == "topk1-uneven":
        assert expected_alternate_offsets[-1] == _round_up(token_count, 128)
    else:
        assert expected_alternate_offsets[-1] == expected_effective_pool
    alternate_args = (*args[:3], alternate_topk_idx, args[4])
    alternate_expected = _fixed_training_reference(
        alternate_args,
        grad_output,
        combine_format=combine_format,
        gate_up_clamp=None,
        max_tokens_per_rank=capacity,
        physical_recv_pool_rows=physical_recv_pool_rows,
    )
    source_weights = _fixed_training_weights(args)
    assert capacity % 128 != 0

    with MoeEp(
        _training_public_config(
            top_k=args[3].shape[1],
            max_tokens_per_rank=capacity,
            physical_recv_pool_rows=physical_recv_pool_rows,
            combine_format=combine_format,
        )
    ) as op:
        requirements = op.prepare_training(device=device)
        forward_staging, backward_staging = _allocate_training_weight_staging(source_weights)
        native_forward = op.pack_forward_weights(
            source_weights[0],
            out=forward_staging,
        )
        native_backward = op.pack_backward_weights(
            source_weights[1],
            out=backward_staging,
        )
        symmetric = op.training_symmetric_buffers()
        expected_scale_rows = _round_up(capacity, 128)
        assert symmetric["forward_input_scale"].shape[0] == expected_scale_rows
        assert symmetric["backward_input_scale"].shape[0] == expected_scale_rows
        forward_out, backward_out = _allocate_stateless_training_outputs(
            requirements,
            device,
            symmetric,
        )
        state = op._training_state
        assert state is not None
        execution = state.views(
            token_count=args[0].shape[0],
        )

        def run():
            _poison_training_outputs_for_test(forward_out, backward_out)
            _poison_pre_reduced_for_test(
                state.forward_prepared,
                execution.forward.workspace.symmetric["kernel_shared_workspace"],
            )
            _poison_pre_reduced_for_test(
                state.backward_prepared,
                execution.backward.workspace.symmetric["kernel_shared_workspace"],
            )
            y = op.training_forward(
                args[0],
                args[3],
                args[4],
                weights=native_forward,
                out=forward_out,
            )
            dx, dprob, operands = op.training_backward(
                grad_output,
                args[3],
                args[4],
                weights=native_backward,
                fc1_preact=forward_out.fc1_preact,
                fc1_a=forward_out.fc1_a,
                fc1_sfa=forward_out.fc1_sfa,
                valid_route_counts=forward_out.valid_route_counts,
                expert_offsets=forward_out.expert_offsets,
                out=backward_out,
            )
            assert operands is not None
            wgrads = _run_training_wgrad(op, operands, wgrad_outputs)
            return y, dx, dprob, operands, wgrads

        def assert_matches(actual, reference=expected):
            y, dx, dprob, operands, wgrads = actual
            _assert_wgrad_padding_rows_contribute_zero(operands)
            _assert_training_wgrads_match(wgrads, grouped_reference(reference))
            _assert_matches_reference(y, reference[0])
            if token_count == 5:
                _assert_backward_matches(
                    (dx, dprob),
                    (reference[1], reference[2]),
                    args[3],
                )
            else:
                # The independent reference treats activation/combine
                # quantization round-trips as straight-through identities.
                # Larger padding-stress samples expose a few bounded dprob
                # outliers unrelated to the WGrad operand ranges under test.
                assert dx.shape == reference[1].shape
                assert dx.dtype == torch.bfloat16
                assert torch.isfinite(dx).all()
                torch.testing.assert_close(
                    dx.float(),
                    reference[1],
                    rtol=0.15,
                    atol=0.125,
                    msg="grad_activation does not match the backward reference",
                )
                assert dprob.shape == reference[2].shape
                assert dprob.dtype == torch.float32
                assert torch.isfinite(dprob).all()
                torch.testing.assert_close(
                    dprob,
                    reference[2],
                    rtol=0.2,
                    atol=0.25,
                    msg="grad_topk_weights does not match the backward reference",
                )
            _assert_wgrads_match_reference(
                operands,
                reference[3],
                weight_interleave_size=32,
            )

        def grouped_reference(reference):
            expected_fc1_wgrad, expected_fc2_wgrad = reference[3].dense_wgrads()
            return (
                _interleave_fc1_wgrad(expected_fc1_wgrad),
                expected_fc2_wgrad,
            )

        grouped_expected = grouped_reference(expected)
        grouped_outputs = tuple(torch.empty_like(value, dtype=torch.bfloat16) for value in grouped_expected)
        wgrad_outputs = _allocate_training_wgrad_outputs(grouped_expected)

        def run_grouped(operands):
            return _dense_wgrads_from_grouped_kernel(
                operands,
                wgrad_tensors=grouped_outputs,
            )

        def assert_grouped_matches(grouped_wgrads, reference):
            _assert_grouped_wgrads_match_reference(
                grouped_wgrads,
                reference,
                reference_name="the independent PyTorch MXFP8 reference",
            )

        eager = run()
        eager_grouped = run_grouped(eager[3])
        torch.cuda.synchronize(device)
        assert tuple(eager[3].expert_offsets.cpu().tolist()) == expected_original_offsets
        assert int(eager[3].expert_offsets[-1].item()) == expected_effective_pool
        assert physical_recv_pool_rows >= expected_effective_pool
        if expected_physical_pool > expected_effective_pool:
            assert physical_recv_pool_rows > expected_effective_pool
        assert_matches(eager)
        assert_grouped_matches(eager_grouped, grouped_expected)
        _assert_training_wgrads_match(eager[4], grouped_expected, grouped=eager_grouped)

        capture_stream = torch.cuda.current_stream(device)
        graphs = []
        captured = None
        for _ in range(2):
            assert torch.cuda.current_stream(device) == capture_stream
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            graphs.append(graph)
        assert captured is not None
        captured_token_count = int(args[0].shape[0])
        pointers = tuple(tensor.data_ptr() for bundle in (forward_out, backward_out) for tensor in vars(bundle).values() if tensor is not None)
        for replay in range(4):
            if replay % 2:
                args[3].copy_(alternate_topk_idx)
                replay_expected = alternate_expected
            else:
                args[3].copy_(original_topk_idx)
                replay_expected = expected
            assert torch.cuda.current_stream(device) == capture_stream
            graphs[replay % len(graphs)].replay()
            torch.cuda.synchronize(device)
            assert int(args[0].shape[0]) == captured_token_count
            assert pointers == tuple(tensor.data_ptr() for bundle in (forward_out, backward_out) for tensor in vars(bundle).values() if tensor is not None)
            expected_replay_offsets = expected_alternate_offsets if replay % 2 else expected_original_offsets
            assert tuple(captured[3].expert_offsets.cpu().tolist()) == expected_replay_offsets
            assert_matches(captured, replay_expected)

        args[3].copy_(original_topk_idx)
        graphs[0].replay()
        torch.cuda.synchronize(device)
        assert tuple(captured[3].expert_offsets.cpu().tolist()) == expected_original_offsets
        assert_matches(captured)
        # The loop above validates WGrad operands from both graph executables
        # and both routing patterns. Keep the downstream grouped-WGrad smoke on
        # the original routing contract; that API owns separate mutable
        # descriptor workspace and is not part of MoeEp graph replay.
        captured_grouped = run_grouped(captured[3])
        torch.cuda.synchronize(device)
        assert_grouped_matches(captured_grouped, grouped_expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("token_count", (1, 127, 128, 129))
def test_training_wgrad_valid_range_contract_at_128_row_boundaries(token_count):
    """Decode only offsets/counts-defined rows across padding boundaries."""

    device = _training_device()
    generator = torch.Generator(device=device).manual_seed(20260904 + token_count)
    hidden = 128
    intermediate = 256
    activation = torch.randn(
        (token_count, hidden),
        generator=generator,
        dtype=torch.bfloat16,
        device=device,
    )
    fc1_weight = (
        torch.randn(
            (1, hidden, 2 * intermediate),
            generator=generator,
            dtype=torch.float32,
            device=device,
        )
        / 8
    )
    fc2_weight = (
        torch.randn(
            (1, intermediate, hidden),
            generator=generator,
            dtype=torch.float32,
            device=device,
        )
        / 8
    )
    topk_idx = torch.zeros((token_count, 1), dtype=torch.int32, device=device)
    topk_weights = torch.ones(
        (token_count, 1),
        dtype=torch.float32,
        device=device,
    )
    grad_output = _grad_output(device, token_count, seed=20261000 + token_count)
    source_weights = _fixed_training_weights(
        (
            activation,
            fc1_weight,
            fc2_weight,
            topk_idx,
            topk_weights,
        )
    )

    with MoeEp(
        _training_public_config(
            num_experts=1,
            hidden_size=hidden,
            intermediate_size=intermediate,
            top_k=1,
            max_tokens_per_rank=129,
            physical_recv_pool_rows=_round_up(129, 128),
            combine_format="bf16",
        )
    ) as op:
        requirements = op.prepare_training(device=device)
        forward_staging, backward_staging = _allocate_training_weight_staging(source_weights)
        native_forward = op.pack_forward_weights(
            source_weights[0],
            out=forward_staging,
        )
        native_backward = op.pack_backward_weights(
            source_weights[1],
            out=backward_staging,
        )
        symmetric = op.training_symmetric_buffers()
        forward_out, backward_out = _allocate_stateless_training_outputs(
            requirements,
            device,
            symmetric,
        )

        _poison_training_outputs_for_test(forward_out, backward_out)
        op.training_forward(
            activation,
            topk_idx,
            topk_weights,
            weights=native_forward,
            out=forward_out,
        )
        _, _, operands = op.training_backward(
            grad_output,
            topk_idx,
            topk_weights,
            weights=native_backward,
            fc1_preact=forward_out.fc1_preact,
            fc1_a=forward_out.fc1_a,
            fc1_sfa=forward_out.fc1_sfa,
            valid_route_counts=forward_out.valid_route_counts,
            expert_offsets=forward_out.expert_offsets,
            out=backward_out,
        )
        torch.cuda.synchronize(device)
        assert operands.valid_route_counts.tolist() == [token_count]
        assert operands.expert_offsets.tolist() == [_round_up(token_count, 128)]
        assert operands.fc1_a.shape == (operands.fc1_b.shape[0], hidden)
        assert operands.fc2_a.shape == (operands.fc2_b.shape[0], intermediate)
        assert operands.fc1_a.is_contiguous()
        assert operands.fc2_a.is_contiguous()
        dense_wgrads = _dense_wgrads_from_operands(operands)
        assert dense_wgrads[0].shape == (1, hidden, 2 * intermediate)
        assert dense_wgrads[1].shape == (1, intermediate, hidden)
        grouped_wgrads = _dense_wgrads_from_grouped_kernel(operands)
        torch.cuda.synchronize(device)
        _assert_grouped_wgrads_match_reference(
            grouped_wgrads,
            dense_wgrads,
            reference_name="the valid-range decoded MoeEP operands",
        )
        _assert_wgrad_padding_rows_contribute_zero(operands)
        wgrads = _run_training_wgrad(op, operands, _allocate_training_wgrad_outputs(dense_wgrads))
        torch.cuda.synchronize(device)
        _assert_training_wgrads_match(wgrads, dense_wgrads, grouped=grouped_wgrads)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_native_io_mxfp8_poisoned_capacity_cuda_graph_replay():
    """Validate poisoned fixed-capacity operands at fixed-T graph replay."""

    device = _training_device()
    base_args = make_forward_inputs(device)
    activation = base_args[0]
    topk_idx = base_args[3]
    topk_weights = base_args[4].float().contiguous()
    args = (
        activation,
        base_args[1],
        base_args[2],
        topk_idx,
        topk_weights,
    )
    capacity = 129
    assert activation.logical_shape[0] < capacity
    physical_recv_pool_rows = args[1].shape[0] * _round_up(capacity, 128)
    grad_output_plain = _grad_output(
        device,
        activation.shape[0],
        seed=20260903,
    )
    grad_output = quantize_mxfp8(grad_output_plain, axis=1)
    expected = _fixed_training_reference(
        args,
        grad_output.dequantize(torch.float32),
        combine_format="bf16",
        gate_up_clamp=None,
        max_tokens_per_rank=capacity,
        physical_recv_pool_rows=physical_recv_pool_rows,
    )

    op = MoeEp(
        _training_public_config(
            max_tokens_per_rank=capacity,
            physical_recv_pool_rows=physical_recv_pool_rows,
            output_format="bf16",
            combine_format="bf16",
        )
    )
    try:
        requirements = op.prepare_training(device=device)
        symmetric = op.training_symmetric_buffers()
        forward_out, backward_out = _allocate_stateless_training_outputs(
            requirements,
            device,
            symmetric,
        )

        def stage_symmetric(source, prefix):
            token_count = source.logical_shape[0]
            data = symmetric[prefix][:token_count]
            scale = symmetric[f"{prefix}_scale"][
                :token_count,
                : source.scale.shape[1],
            ]
            data.copy_(source.data)
            scale.copy_(source.scale)
            return BlockScaledTensor(
                data=data,
                scale=scale,
                format="mxfp8",
                logical_shape=source.logical_shape,
                axis=1,
            )

        activation = stage_symmetric(activation, "forward_input")
        grad_output = stage_symmetric(grad_output, "backward_input")

        # The production call below receives only native packs. The existing
        # fallback packer is used once here as a test oracle to create known-good
        # native contents, then copied into independent caller-owned tensors.
        source_weights = _fixed_training_weights(args)
        forward_staging, backward_staging = _allocate_training_weight_staging(source_weights)
        packed_forward = op.pack_forward_weights(
            source_weights[0],
            out=forward_staging,
        )
        packed_backward = op.pack_backward_weights(
            source_weights[1],
            out=backward_staging,
        )

        def clone_native_tensor(tensor):
            return torch.empty_strided(
                tensor.shape,
                tensor.stride(),
                dtype=tensor.dtype,
                device=tensor.device,
            ).copy_(tensor)

        native_forward = MoeEpNativeForwardWeights(
            fc1=MoeEpNativeWeight(
                clone_native_tensor(packed_forward.fc1.payload),
                clone_native_tensor(packed_forward.fc1.scale),
                MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1,
            ),
            fc2=MoeEpNativeWeight(
                clone_native_tensor(packed_forward.fc2.payload),
                clone_native_tensor(packed_forward.fc2.scale),
                MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1,
            ),
        )
        native_backward = MoeEpNativeBackwardWeights(
            w2_transpose=MoeEpNativeWeight(
                clone_native_tensor(packed_backward.w2_transpose.payload),
                clone_native_tensor(packed_backward.w2_transpose.scale),
                MoeEpNativeWeightLayout.BACKWARD_W2_TRANSPOSE_V1,
            ),
            w1_transpose=MoeEpNativeWeight(
                clone_native_tensor(packed_backward.w1_transpose.payload),
                clone_native_tensor(packed_backward.w1_transpose.scale),
                MoeEpNativeWeightLayout.BACKWARD_W1_TRANSPOSE_GATE_UP_INTERLEAVED_32_V1,
            ),
        )
        assert native_forward.fc1.payload.data_ptr() != packed_forward.fc1.payload.data_ptr()
        assert native_backward.w1_transpose.scale.data_ptr() != packed_backward.w1_transpose.scale.data_ptr()

        def run():
            _poison_training_outputs_for_test(forward_out, backward_out)
            output = op.training_forward(
                activation,
                topk_idx,
                topk_weights,
                weights=native_forward,
                out=forward_out,
            )
            grad_activation, dprob, operands = op.training_backward(
                grad_output,
                topk_idx,
                topk_weights,
                weights=native_backward,
                fc1_preact=forward_out.fc1_preact,
                fc1_a=forward_out.fc1_a,
                fc1_sfa=forward_out.fc1_sfa,
                valid_route_counts=forward_out.valid_route_counts,
                expert_offsets=forward_out.expert_offsets,
                out=backward_out,
            )
            wgrads = _run_training_wgrad(op, operands, wgrad_outputs)
            return output, grad_activation, dprob, operands, wgrads

        def assert_matches(result):
            output, grad_activation, dprob, operands, wgrads = result
            _assert_wgrad_padding_rows_contribute_zero(operands)
            _assert_training_wgrads_match(wgrads, grouped_expected)
            assert output.data_ptr() == forward_out.output.data_ptr()
            assert grad_activation.data_ptr() == backward_out.grad_activation.data_ptr()
            assert dprob.data_ptr() == backward_out.dprob.data_ptr()
            _assert_matches_reference(output, expected[0])
            _assert_backward_matches(
                (grad_activation, dprob),
                (expected[1], expected[2]),
                topk_idx,
            )
            _assert_wgrads_match_reference(
                operands,
                expected[3],
                weight_interleave_size=32,
            )

        expected_fc1_wgrad, expected_fc2_wgrad = expected[3].dense_wgrads()
        grouped_expected = (
            _interleave_fc1_wgrad(expected_fc1_wgrad),
            expected_fc2_wgrad,
        )
        grouped_outputs = tuple(torch.empty_like(value, dtype=torch.bfloat16) for value in grouped_expected)
        wgrad_outputs = _allocate_training_wgrad_outputs(grouped_expected)

        def assert_grouped_matches(operands):
            grouped_wgrads = _dense_wgrads_from_grouped_kernel(
                operands,
                wgrad_tensors=grouped_outputs,
            )
            torch.cuda.synchronize(device)
            _assert_grouped_wgrads_match_reference(
                grouped_wgrads,
                grouped_expected,
                reference_name="the independent PyTorch MXFP8 reference",
            )

        eager = run()
        torch.cuda.synchronize(device)
        assert_matches(eager)
        assert_grouped_matches(eager[3])

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        captured_token_count = int(activation.logical_shape[0])
        output_pointers = tuple(tensor.data_ptr() for bundle in (forward_out, backward_out) for tensor in vars(bundle).values() if tensor is not None)
        native_weight_pointers = (
            native_forward.fc1.payload.data_ptr(),
            native_forward.fc1.scale.data_ptr(),
            native_forward.fc2.payload.data_ptr(),
            native_forward.fc2.scale.data_ptr(),
            native_backward.w2_transpose.payload.data_ptr(),
            native_backward.w2_transpose.scale.data_ptr(),
            native_backward.w1_transpose.payload.data_ptr(),
            native_backward.w1_transpose.scale.data_ptr(),
        )
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize(device)
            assert int(activation.logical_shape[0]) == captured_token_count
            assert output_pointers == tuple(
                tensor.data_ptr() for bundle in (forward_out, backward_out) for tensor in vars(bundle).values() if tensor is not None
            )
            assert native_weight_pointers == (
                native_forward.fc1.payload.data_ptr(),
                native_forward.fc1.scale.data_ptr(),
                native_forward.fc2.payload.data_ptr(),
                native_forward.fc2.scale.data_ptr(),
                native_backward.w2_transpose.payload.data_ptr(),
                native_backward.w2_transpose.scale.data_ptr(),
                native_backward.w1_transpose.payload.data_ptr(),
                native_backward.w1_transpose.scale.data_ptr(),
            )
            assert_matches(captured)
        assert_grouped_matches(captured[3])
    finally:
        op.close()


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("storage,mode,drop", [("discrete", "off", False), ("contiguous", "rank", True)])
def test_sm_ordinary_geometry_and_role_bounds(storage, mode, drop):
    device = _sm107_device()
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile_common import _prepare_environment

    _, n = _prepare_environment(device, cluster_size=2, context="SM dispatch test")
    k = (n + 2) // 3 if mode == "off" else n - 1
    _run_backward_reference_case(
        device=device,
        ep_group=None,
        ep_rank=0,
        ep_size=1,
        hidden=1152,
        graph_replay=True,
        native_weight_storage_mode=storage,
        dedup_peer_stride=0,
        sm_drop=drop,
        backward_tuning_kwargs=dict(dgrad_optimization="sm_specialized", input_dedup_mode=mode, dfc2_role_clusters=k),
    )


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("backward", [False, True])
def test_training_staging_aliases(backward):
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_execute import _activation_views

    data = torch.empty(129, 1280, dtype=torch.float8_e4m3fn)
    scale = torch.empty(256, 48, dtype=torch.float8_e8m0fnu)
    workspace = SimpleNamespace(symmetric={"activation_data": data.view(torch.uint8).flatten(), "activation_scale": scale.view(torch.uint8).flatten()})
    phase = SimpleNamespace(workspace=workspace)
    execution = SimpleNamespace(forward=None if backward else phase, backward=phase if backward else None)
    source = "grad_output" if backward else "activation"
    destination = "backward_input" if backward else "forward_input"
    paired = {f"{source}.data": data, f"{source}.scale": scale[:129, :40]}
    external = {key: value.clone() for key, value in paired.items()}

    def check(tensors):
        _activation_views(execution, backward=backward, caller_tensors=tensors, dtype=data.dtype, capacity=129, hidden=1280)

    for tensors in (external, paired):
        check(tensors)
        for region in (data, scale):
            alias = region.view(torch.int32).flatten()[4:132]
            with pytest.raises(ValueError, match=f"topk_idx must not alias {destination}"):
                check({**tensors, "topk_idx": alias})
    for key in paired:
        with pytest.raises(ValueError, match=f"must not alias {destination}"):
            check({**external, key: paired[key]})
    with pytest.raises(ValueError, match=f"must not alias {destination}"):
        check({**paired, f"{source}.scale": scale.flatten()[: 129 * 40].view(129, 40)})


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("validation_mode", ["strict", "trusted"])
@pytest.mark.parametrize("fused", [False, True], ids=["ordinary", "fused"])
def test_sm_staging_rejects_alias_before_write(validation_mode, fused):
    # Use EP1 so an intentionally rejected call can never strand another rank.
    device = _sm107_device()
    t, h, i, experts = 128, 1024, 512, 4
    config = _training_config(
        num_experts=experts,
        hidden_size=h,
        intermediate_size=i,
        max_tokens_per_rank=t,
        physical_recv_pool_rows=None,
        combine_format="bf16",
        validation_mode=validation_mode,
        drop_on_overflow=False,
        training_backward_tuning=cudnn.MoeEpTuningConfig(dgrad_optimization="sm_specialized"),
    )
    with MoeEp(config.public_config) as op:
        requirements = op.prepare_training(device=device, enable_combine_wgrad=fused)
        buffers = op.training_symmetric_buffers()
        forward, backward = _allocate_stateless_training_outputs(requirements, device, buffers)
        x = BlockScaledTensor(
            torch.zeros((t, h), device=device, dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.full((t, h // 32), 127, device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            "mxfp8",
            (t, h),
        )
        ids = torch.tensor([[0, 1]], device=device, dtype=torch.int32).repeat(t, 1)
        gates = torch.full((t, 2), 0.5, device=device)
        weights = _native_forward(config, device=device)
        storage = buffers["forward_input"].view(torch.uint8).flatten()
        scale = storage[16 : 16 + weights.fc2.scale.numel()].view(weights.fc2.scale.dtype).view_as(weights.fc2.scale)
        weights = replace(weights, fc2=replace(weights.fc2, scale=scale))
        storage.fill_(127)
        before = storage.clone()
        with pytest.raises(ValueError, match=r"weights.fc2.scale must not alias forward_input"):
            op.training_forward(x, ids, gates, weights=weights, out=forward)
        assert torch.equal(storage, before)

        storage = buffers["backward_input"].view(torch.uint8).flatten()
        routes = storage.view(torch.int32)[4 : 4 + ids.numel()].view_as(ids)
        routes.copy_(ids)
        before = storage.clone()
        kwargs = dict(
            weights=_native_backward(config, device=device),
            fc1_preact=forward.fc1_preact,
            fc1_a=forward.fc1_a,
            fc1_sfa=forward.fc1_sfa,
            valid_route_counts=forward.valid_route_counts,
            expert_offsets=forward.expert_offsets,
            out=backward,
        )
        call = op.training_backward
        if fused:
            call = op.training_backward_with_wgrad
            kwargs["wgrad_out"] = cudnn.MoeEpTrainingWgradOutputs(
                fc1=torch.empty((experts, h, 2 * i), dtype=torch.bfloat16, device=device),
                fc2=torch.empty((experts, i, h), dtype=torch.bfloat16, device=device),
            )
        with pytest.raises(ValueError, match="topk_idx must not alias backward_input"):
            call(x, routes, gates, **kwargs)
        assert torch.equal(storage, before)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_training_initialization_status_is_host_only():
    from concurrent.futures import ThreadPoolExecutor
    from datetime import timedelta

    from cudnn.moe_ep._megamoe_backend.mxfp8._training_resources import _exchange_status

    store = torch.distributed.HashStore()
    store.set_timeout(timedelta(seconds=5))
    fault = RuntimeError("local sync failure")

    def arrive(rank):
        topology = SimpleNamespace(ep_rank=rank, ep_size=2)
        _exchange_status(store, topology, "sync", fault if rank else None)

    with ThreadPoolExecutor(max_workers=2) as pool:
        peer, local = (pool.submit(arrive, rank) for rank in range(2))
        with pytest.raises(RuntimeError, match=r"sync failed on EP ranks \[1\]"):
            peer.result(timeout=10)
        with pytest.raises(RuntimeError, match="local sync failure") as caught:
            local.result(timeout=10)
        assert caught.value is fault
    assert store.num_keys() == 0


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("phase", ["stream synchronization", "rollback"])
def test_training_initialization_timeout_rejects_late_rank(phase):
    from datetime import timedelta

    from cudnn.moe_ep._megamoe_backend.mxfp8._training_resources import _exchange_status

    store = torch.distributed.HashStore()
    store.set_timeout(timedelta(milliseconds=100))
    first = SimpleNamespace(ep_rank=0, ep_size=2)
    late = SimpleNamespace(ep_rank=1, ep_size=2)
    with pytest.raises(RuntimeError, match="(?i)timeout"):
        _exchange_status(store, first, phase, None)
    with pytest.raises(RuntimeError, match="aborted"):
        _exchange_status(store, late, phase, None)
    assert store.num_keys() == 0


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_training_initialization_timeout_races_commit():
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_resources import _exchange_status

    store = torch.distributed.HashStore()
    first = SimpleNamespace(ep_rank=0, ep_size=2)
    last = SimpleNamespace(ep_rank=1, ep_size=2)

    def expire_after_peer_commits(keys, timeout):
        # The wait expires, then the last rank arrives and commits before
        # the first rank can record its timeout. Both must use that decision.
        _exchange_status(store, last, "stream synchronization", None)
        raise RuntimeError("Wait timeout")

    delayed = SimpleNamespace(
        timeout=store.timeout, set=store.set, wait=expire_after_peer_commits, compare_set=store.compare_set, add=store.add, delete_key=store.delete_key
    )
    _exchange_status(delayed, first, "stream synchronization", None)
    assert store.num_keys() == 0


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("existing", [False, True])
def test_training_initialization_close_preserves_primary(monkeypatch, existing):
    from cudnn.moe_ep import _backend

    op = MoeEp(_training_public_config(physical_recv_pool_rows=256))
    device = torch.device("cuda", 0)
    calls = []
    primary = RuntimeError("initialization failed")

    def prepare_training():
        backend._failed_training_state = object()
        raise primary

    def close():
        calls.append("close")
        if len(calls) == 1:
            raise RuntimeError("cleanup failed")

    backend = SimpleNamespace(device=device, resolved_config=op._execution_state.resolved_config, prepare_training=prepare_training, close=close)
    if existing:
        op._execution_state = replace(op._execution_state, backend=backend)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(_backend, "validate_config", lambda _: None)
    monkeypatch.setattr(_backend, "create_backend", lambda *_: backend)
    with pytest.raises(RuntimeError, match="initialization failed") as caught:
        with op:
            op.prepare_training(device=device)
    assert caught.value is primary
    if hasattr(primary, "add_note"):
        assert "cleanup failed" in primary.__notes__[0]
    else:
        assert "cleanup failed" in str(primary.__cause__)
    assert calls == ["close"] and op._training_state is None
    monkeypatch.setattr("cudnn.moe_ep.api.gather_training_preflight", lambda *args, **kwargs: pytest.fail("unsafe retry"))
    with pytest.raises(RuntimeError, match="unusable"):
        op.prepare_training(device=device)
    op.close()
    op.close()
    assert calls == ["close", "close"]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("failure", ["before", "between", "after", "rendezvous", None])
def test_training_peer_preparation_coordinates_each_local_stage(monkeypatch, failure):
    from cudnn.moe_ep._contracts import _TrainingCollectiveError, training_peer_preparation

    op = MoeEp(_training_public_config())
    group = SimpleNamespace(bound_device_id=None)
    _attach_mock_training_group(op, group)
    events = []

    def gather(output, value, *, group):
        events.append("error" if isinstance(value, _TrainingPreflightError) else value or "ready")
        output[:] = [value, None]

    def rendezvous(buffer, peer_group):
        assert peer_group is group
        events.append(buffer)
        if failure == "rendezvous":
            raise RuntimeError("peer failure")
        return buffer

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    exc = _TrainingCollectiveError if failure == "rendezvous" else ValueError
    with pytest.raises(exc) if failure else contextlib.nullcontext():
        with training_peer_preparation(op._execution_state.resolved_config, torch.device("cpu")) as peers:
            if failure == "before":
                raise ValueError("before")
            assert peers.connect(rendezvous, "heap", group) == "heap"
            if failure == "between":
                raise ValueError("between")
            peers.gather("config", stage="effective environment", error=None)
            assert peers.connect(rendezvous, "arena", group) == "arena"
            if failure == "after":
                raise ValueError("after")
    assert (
        events
        == {
            "before": ["error"],
            "between": ["ready", "heap", "error"],
            "after": ["ready", "heap", "ready", "config", "ready", "arena", "error"],
            "rendezvous": ["ready", "heap"],
            None: ["ready", "heap", "ready", "config", "ready", "arena", "ready"],
        }[failure]
    )
    op.close()
