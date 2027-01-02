# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure public-contract validation for :mod:`cudnn.moe_ep`."""

from __future__ import annotations

from typing import Mapping, Tuple

import torch

from ._config import (
    MoeEpFc1WeightLayout,
    ResolvedMoeEpConfig,
)
from ._contracts import _ForwardCall
from ._math import round_up
from ._types import (
    BlockScaledTensor,
    MoeEpBackwardWeights,
    MoeEpForwardWeights,
    MoeEpNativeBackwardWeights,
    MoeEpNativeDiscreteBackwardWeights,
    MoeEpNativeDiscreteForwardWeights,
    MoeEpNativeDiscreteWeight,
    MoeEpNativeForwardWeights,
    MoeEpNativeWeight,
    MoeEpNativeWeightLayout,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingDiscreteWgradOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOperands,
    MoeEpTrainingWgradOutputs,
    MoeEpWgradLayout,
    MoeFormat,
    MoeTensor,
    _block_scaled_representation,
)

_SourceWeightSpec = tuple[str, BlockScaledTensor, Tuple[int, ...]]
_NativeWeightSpec = tuple[
    str,
    MoeEpNativeWeight,
    MoeEpNativeWeightLayout,
    Tuple[int, ...],
    Tuple[int, ...],
    int,
]


def _require_torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if dtype is None:
        raise RuntimeError(f"this PyTorch build does not provide torch.{name}")
    return dtype


def _logical_shape(tensor: MoeTensor) -> Tuple[int, ...]:
    if isinstance(tensor, BlockScaledTensor):
        return tensor.logical_shape
    if isinstance(tensor, torch.Tensor):
        return tuple(tensor.shape)
    raise ValueError(f"expected torch.Tensor or BlockScaledTensor, got {type(tensor).__name__}")


def _tensor_device(tensor: MoeTensor) -> torch.device:
    if isinstance(tensor, BlockScaledTensor):
        return tensor.device
    if isinstance(tensor, torch.Tensor):
        return tensor.device
    raise ValueError(f"expected torch.Tensor or BlockScaledTensor, got {type(tensor).__name__}")


def _validate_strided(name: str, tensor: torch.Tensor) -> None:
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use torch.strided layout, got {tensor.layout}")


def _reject_neg_or_conj(name: str, tensor: torch.Tensor) -> None:
    if tensor.is_neg():
        raise ValueError(f"{name} must not be a negative view")
    if tensor.is_conj():
        raise ValueError(f"{name} must not be a conjugate view")


def _is_training_mxfp8_scale_layout(tensor: torch.Tensor) -> bool:
    """Accept compact scales or logical views into padded instance-scale storage."""

    if tensor.is_contiguous():
        return True
    return tensor.ndim == 2 and tensor.stride(1) == 1 and tensor.stride(0) >= tensor.shape[1]


def _validate_tensor_representation(
    name: str,
    tensor: MoeTensor,
    expected_logical_shape: Tuple[int, ...],
) -> None:
    logical_shape = _logical_shape(tensor)
    if logical_shape != expected_logical_shape:
        raise ValueError(f"{name} logical shape must be {expected_logical_shape}, " f"got {logical_shape}")
    if isinstance(tensor, torch.Tensor):
        _validate_strided(name, tensor)
        if not tensor.is_floating_point():
            raise ValueError(f"{name} must be floating point, got {tensor.dtype}")
        return
    if not isinstance(tensor, BlockScaledTensor):
        raise ValueError(f"{name} must be a torch.Tensor or BlockScaledTensor, " f"got {type(tensor).__name__}")
    if tensor.axis != 1:
        raise ValueError(f"{name} block-scaled axis must be 1, got {tensor.axis}")
    _validate_strided(f"{name}.data", tensor.data)
    _reject_neg_or_conj(f"{name}.data", tensor.data)
    _validate_strided(f"{name}.scale", tensor.scale)
    _reject_neg_or_conj(f"{name}.scale", tensor.scale)

    (
        expected_data_shape,
        expected_scale_shape,
        expected_data_dtype,
        expected_scale_dtype,
    ) = _block_scaled_representation(
        tensor.format,
        expected_logical_shape,
        tensor.axis,
    )
    if tuple(tensor.data.shape) != expected_data_shape:
        raise ValueError(f"{name}.data shape must be {expected_data_shape}, " f"got {tuple(tensor.data.shape)}")
    if tuple(tensor.scale.shape) != expected_scale_shape:
        raise ValueError(f"{name}.scale shape must be {expected_scale_shape}, " f"got {tuple(tensor.scale.shape)}")
    if tensor.data.dtype != expected_data_dtype:
        raise ValueError(f"{name}.data must have dtype {expected_data_dtype}, " f"got {tensor.data.dtype}")
    if tensor.scale.dtype != expected_scale_dtype:
        raise ValueError(f"{name}.scale must have dtype {expected_scale_dtype}, " f"got {tensor.scale.dtype}")


def _validate_expert_ids(
    config: ResolvedMoeEpConfig,
    topk_idx: torch.Tensor,
) -> None:
    expert_ids = topk_idx.reshape(-1)
    num_experts = config.public_config.model.num_experts
    if config.public_config.validation_mode == "async" and expert_ids.is_cuda:
        if expert_ids.dtype == torch.int64 and config.public_config.data_path._uses_mxfp8_training_kernel:
            num_experts = min(num_experts, 1 << 31)  # MXFP8 stages routes as int32.
        torch._assert_async(((expert_ids >= 0) & (expert_ids < num_experts)).all(), "topk_idx contains an invalid global expert ID")
        return
    if expert_ids.numel() > 0 and bool(((expert_ids < 0) | (expert_ids >= num_experts)).any().item()):
        raise ValueError(
            "topk_idx must contain a valid global expert id in "
            f"[0, {num_experts}) for every route; negative and "
            "dropped-route sentinel values are not supported"
        )


def validate_training_expert_ids(
    config: ResolvedMoeEpConfig,
    topk_idx: torch.Tensor,
) -> None:
    """Validate global expert IDs for training routes (sync or async device assert)."""
    _validate_expert_ids(config, topk_idx)


def _validate_routes(
    config: ResolvedMoeEpConfig,
    token_count: int,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    validate_expert_ids: bool,
) -> None:
    if not isinstance(topk_idx, torch.Tensor):
        raise ValueError(f"topk_idx must be a torch.Tensor, got {type(topk_idx).__name__}")
    if not isinstance(topk_weights, torch.Tensor):
        raise ValueError("topk_weights must be a torch.Tensor, " f"got {type(topk_weights).__name__}")
    _validate_strided("topk_idx", topk_idx)
    _validate_strided("topk_weights", topk_weights)
    route_shape = (token_count, config.public_config.model.top_k)
    if tuple(topk_idx.shape) != route_shape:
        raise ValueError(f"topk_idx shape must be {route_shape}, got {tuple(topk_idx.shape)}")
    if tuple(topk_weights.shape) != route_shape:
        raise ValueError(f"topk_weights shape must be {route_shape}, " f"got {tuple(topk_weights.shape)}")
    if topk_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_idx must have dtype torch.int32 or torch.int64, " f"got {topk_idx.dtype}")
    if not topk_weights.is_floating_point():
        raise ValueError(f"topk_weights must be floating point, got {topk_weights.dtype}")
    max_tokens_per_rank = config.public_config.parallel.max_tokens_per_rank
    if max_tokens_per_rank is not None and token_count > max_tokens_per_rank:
        raise ValueError(f"token count {token_count} exceeds " f"max_tokens_per_rank={max_tokens_per_rank}")
    if validate_expert_ids:
        _validate_expert_ids(config, topk_idx)


def _validate_operand_format(name: str, actual: MoeFormat, expected: MoeFormat, field: str = "operand_format") -> None:
    if actual is not expected:
        raise ValueError(f"{name}.format must match {field}={expected.value!r}, got {actual.value!r}")


def validate_forward(
    config: ResolvedMoeEpConfig,
    activation: MoeTensor,
    fc1_weight: MoeTensor,
    fc2_weight: MoeTensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    validate_expert_ids: bool = True,
) -> _ForwardCall:
    """Validate inference-forward semantics without importing a device backend."""

    activation_shape = _logical_shape(activation)
    model = config.public_config.model
    data_path = config.public_config.data_path
    layout = data_path.fc1_weight_layout
    if len(activation_shape) != 2 or activation_shape[1] != model.hidden_size:
        raise ValueError(f"activation logical shape must be (T, {model.hidden_size}), " f"got {activation_shape}")
    token_count = activation_shape[0]
    _validate_tensor_representation("activation", activation, activation_shape)
    _validate_tensor_representation(
        "fc1_weight",
        fc1_weight,
        (
            config.topology.experts_per_rank,
            model.hidden_size,
            data_path._fc1_projections * model.intermediate_size,
        ),
    )
    _validate_tensor_representation(
        "fc2_weight",
        fc2_weight,
        (
            config.topology.experts_per_rank,
            model.intermediate_size,
            model.hidden_size,
        ),
    )
    for name, tensor, expected in (
        ("activation", activation, data_path._activation_format),
        ("fc1_weight", fc1_weight, data_path.operand_format._weight_format),
        ("fc2_weight", fc2_weight, data_path.operand_format._weight_format),
    ):
        if isinstance(tensor, BlockScaledTensor) and (tensor.format._is_mxfp8 or tensor.format._is_mxfp4 or not data_path._uses_mxfp8_training_kernel):
            field = "activation_format" if name == "activation" and data_path.activation_format is not None else "operand_format"
            _validate_operand_format(name, tensor.format, expected, field)
    if layout is MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32 and (
        not isinstance(fc1_weight, BlockScaledTensor) or not (fc1_weight.format._is_mxfp8 or fc1_weight.format._is_mxfp4)
    ):
        raise ValueError("fc1_weight_layout=GATE_UP_INTERLEAVED_32 requires an MXFP8 or MXFP4 " "BlockScaledTensor for fc1_weight")
    _validate_routes(
        config,
        token_count,
        topk_idx,
        topk_weights,
        validate_expert_ids=False,
    )
    device = _tensor_device(activation)
    for name, tensor in (
        ("fc1_weight", fc1_weight),
        ("fc2_weight", fc2_weight),
        ("topk_idx", topk_idx),
        ("topk_weights", topk_weights),
    ):
        tensor_device = _tensor_device(tensor)
        if tensor_device != device:
            raise ValueError(f"{name} must be on {device}, got {tensor_device}")
    if device.type == "cuda":
        with torch.cuda.device(device):
            capturing = torch.cuda.is_current_stream_capturing()
    else:
        capturing = False
    async_ids = config.public_config.validation_mode == "async"
    if validate_expert_ids and (async_ids or not capturing):
        _validate_expert_ids(config, topk_idx)
    return _ForwardCall(
        activation=activation,
        fc1_weight=fc1_weight,
        fc2_weight=fc2_weight,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        token_count=token_count,
        device=device,
        # Only strict eager checks permit synchronous int64 downcast validation.
        expert_ids_checked=validate_expert_ids and not capturing and not async_ids,
    )


def _validate_source_weight(
    name: str,
    tensor: BlockScaledTensor,
    shape: Tuple[int, ...],
    operand_format: MoeFormat,
) -> None:
    _validate_tensor_representation(name, tensor, shape)
    expected_weight_format = operand_format._weight_format
    if not isinstance(tensor, BlockScaledTensor):
        raise TypeError(f"{name} must be an {expected_weight_format.value.upper()} BlockScaledTensor")
    if not (tensor.format._is_mxfp8 or tensor.format._is_mxfp4):
        raise NotImplementedError(f"{name} must use MXFP8 or MXFP4 block scaling, got {tensor.format.value!r}")
    _validate_operand_format(name, tensor.format, expected_weight_format)
    if not tensor.data.is_contiguous() or not tensor.scale.is_contiguous():
        raise ValueError(f"{name} data and scale must be contiguous")


def _validate_source_weight_pair(
    expected: tuple[_SourceWeightSpec, _SourceWeightSpec],
    operand_format: MoeFormat,
) -> torch.device:
    for name, tensor, shape in expected:
        _validate_source_weight(name, tensor, shape, operand_format)
    device = expected[0][1].device
    second_name, second_tensor, _ = expected[1]
    if second_tensor.device != device:
        raise ValueError(f"{second_name} must be on {device}, got {second_tensor.device}")
    return device


def validate_forward_source_weights(
    config: ResolvedMoeEpConfig,
    weights: MoeEpForwardWeights,
) -> torch.device:
    """Validate source weights used by allocation-free forward packing."""

    if not isinstance(weights, MoeEpForwardWeights):
        raise TypeError("weights must be a MoeEpForwardWeights, " f"got {type(weights).__name__}")
    model = config.public_config.model
    experts = config.topology.experts_per_rank
    expected = (
        ("weights.fc1", weights.fc1, (experts, model.hidden_size, 2 * model.intermediate_size)),
        ("weights.fc2", weights.fc2, (experts, model.intermediate_size, model.hidden_size)),
    )
    return _validate_source_weight_pair(expected, config.public_config.data_path.operand_format)


def validate_backward_source_weights(
    config: ResolvedMoeEpConfig,
    weights: MoeEpBackwardWeights,
) -> torch.device:
    """Validate source weights used by allocation-free backward packing."""

    if not isinstance(weights, MoeEpBackwardWeights):
        raise TypeError("weights must be a MoeEpBackwardWeights, " f"got {type(weights).__name__}")
    model = config.public_config.model
    experts = config.topology.experts_per_rank
    expected = (
        ("weights.w2_transpose", weights.w2_transpose, (experts, model.hidden_size, model.intermediate_size)),
        ("weights.w1_transpose", weights.w1_transpose, (experts, 2 * model.intermediate_size, model.hidden_size)),
    )
    return _validate_source_weight_pair(expected, config.public_config.data_path.operand_format)


def _blocked_scale_elements(raw_rows: int, raw_columns: int) -> int:
    return round_up(raw_rows, 128) * round_up(raw_columns, 4)


def _validate_native_weight(
    name: str,
    weight: MoeEpNativeWeight,
    *,
    layout_id: MoeEpNativeWeightLayout,
    payload_shape: Tuple[int, ...],
    payload_stride: Tuple[int, ...],
    scale_elements: int,
    payload_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    device: torch.device | None,
) -> torch.device:
    if not isinstance(weight, MoeEpNativeWeight):
        raise TypeError(f"{name} must be a MoeEpNativeWeight, got {type(weight).__name__}")
    if weight.layout_id is not layout_id:
        raise ValueError(f"{name}.layout_id must be {layout_id.value!r}, " f"got {weight.layout_id.value!r}")
    _validate_strided(f"{name}.payload", weight.payload)
    _reject_neg_or_conj(f"{name}.payload", weight.payload)
    _validate_strided(f"{name}.scale", weight.scale)
    _reject_neg_or_conj(f"{name}.scale", weight.scale)
    if tuple(weight.payload.shape) != payload_shape:
        raise ValueError(f"{name}.payload shape must be {payload_shape}, " f"got {tuple(weight.payload.shape)}")
    if tuple(weight.payload.stride()) != payload_stride:
        raise ValueError(f"{name}.payload stride must be {payload_stride}, " f"got {tuple(weight.payload.stride())}")
    if weight.payload.dtype is not payload_dtype:
        raise ValueError(f"{name}.payload must have dtype {payload_dtype}, got {weight.payload.dtype}")
    expected_scale_shape = (payload_shape[0], scale_elements)
    if tuple(weight.scale.shape) != expected_scale_shape:
        raise ValueError(f"{name}.scale shape must be {expected_scale_shape}, " f"got {tuple(weight.scale.shape)}")
    if not weight.scale.is_contiguous():
        raise ValueError(f"{name}.scale must be contiguous")
    if weight.scale.dtype is not scale_dtype:
        raise ValueError(f"{name}.scale must have dtype {scale_dtype}, " f"got {weight.scale.dtype}")
    for field_name, tensor in (
        ("payload", weight.payload),
        ("scale", weight.scale),
    ):
        if tensor.data_ptr() % 16:
            raise ValueError(f"{name}.{field_name} must be at least 16-byte aligned")
    if device is not None and weight.device != device:
        raise ValueError(f"{name} must be on {device}, got {weight.device}")
    return weight.device


def _validate_native_weight_pair(
    expected: tuple[_NativeWeightSpec, _NativeWeightSpec],
    *,
    payload_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    device: torch.device | None,
) -> torch.device:
    resolved = device
    for name, weight, layout_id, payload_shape, payload_stride, scale_elements in expected:
        resolved = _validate_native_weight(
            name,
            weight,
            layout_id=layout_id,
            payload_shape=payload_shape,
            payload_stride=payload_stride,
            scale_elements=scale_elements,
            payload_dtype=payload_dtype,
            scale_dtype=scale_dtype,
            device=resolved,
        )
    assert resolved is not None
    return resolved


def validate_native_forward_weights(
    config: ResolvedMoeEpConfig,
    weights: MoeEpNativeForwardWeights,
    *,
    device: torch.device | None = None,
    shared: bool = False,
) -> torch.device:
    name = "shared_weights" if shared else "weights"
    if not isinstance(weights, MoeEpNativeForwardWeights):
        raise TypeError(f"{name} must be a MoeEpNativeForwardWeights, got {type(weights).__name__}")
    if config.public_config.data_path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32:
        raise ValueError("native training weights require " "fc1_weight_layout=GATE_UP_INTERLEAVED_32")
    experts = 1 if shared else config.topology.experts_per_rank
    hidden = config.public_config.model.hidden_size
    intermediate = config.public_config.model.intermediate_size
    sf_dtype = _require_torch_dtype("float8_e8m0fnu")
    operand_format = config.public_config.data_path.operand_format
    if operand_format._is_w4a8:
        expected = (
            (
                f"{name}.fc1",
                weights.fc1,
                MoeEpNativeWeightLayout.FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1,
                (experts, 2 * intermediate, hidden // 2),
                (2 * intermediate * (hidden // 2), hidden // 2, 1),
                _blocked_scale_elements(2 * intermediate, hidden // 32),
            ),
            (
                f"{name}.fc2",
                weights.fc2,
                MoeEpNativeWeightLayout.FORWARD_FC2_W4A8_K_MAJOR_V1,
                (experts, hidden, intermediate // 2),
                (hidden * (intermediate // 2), intermediate // 2, 1),
                _blocked_scale_elements(hidden, intermediate // 32),
            ),
        )
    else:
        expected = (
            (
                f"{name}.fc1",
                weights.fc1,
                MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1,
                (experts, hidden, 2 * intermediate),
                (hidden * 2 * intermediate, 1, hidden),
                _blocked_scale_elements(2 * intermediate, hidden // 32),
            ),
            (
                f"{name}.fc2",
                weights.fc2,
                MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1,
                (experts, intermediate, hidden),
                (intermediate * hidden, 1, intermediate),
                _blocked_scale_elements(hidden, intermediate // 32),
            ),
        )
    return _validate_native_weight_pair(
        expected,
        payload_dtype=operand_format._weight_payload_dtype,
        scale_dtype=sf_dtype,
        device=device,
    )


def validate_native_backward_weights(
    config: ResolvedMoeEpConfig,
    weights: MoeEpNativeBackwardWeights,
    *,
    device: torch.device | None = None,
) -> torch.device:
    if not isinstance(weights, MoeEpNativeBackwardWeights):
        raise TypeError("weights must be a MoeEpNativeBackwardWeights, " f"got {type(weights).__name__}")
    if config.public_config.data_path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32:
        raise ValueError("native training weights require " "fc1_weight_layout=GATE_UP_INTERLEAVED_32")
    experts = config.topology.experts_per_rank
    hidden = config.public_config.model.hidden_size
    intermediate = config.public_config.model.intermediate_size
    sf_dtype = _require_torch_dtype("float8_e8m0fnu")
    operand_format = config.public_config.data_path.operand_format
    if operand_format._is_w4a8:
        expected = (
            (
                "weights.w2_transpose",
                weights.w2_transpose,
                MoeEpNativeWeightLayout.BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1,
                (experts, intermediate, hidden // 2),
                (intermediate * (hidden // 2), hidden // 2, 1),
                _blocked_scale_elements(intermediate, hidden // 32),
            ),
            (
                "weights.w1_transpose",
                weights.w1_transpose,
                MoeEpNativeWeightLayout.BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1,
                (experts, hidden, intermediate),
                (hidden * intermediate, intermediate, 1),
                _blocked_scale_elements(hidden, 2 * intermediate // 32),
            ),
        )
    else:
        expected = (
            (
                "weights.w2_transpose",
                weights.w2_transpose,
                MoeEpNativeWeightLayout.BACKWARD_W2_TRANSPOSE_V1,
                (experts, hidden, intermediate),
                (hidden * intermediate, intermediate, 1),
                _blocked_scale_elements(intermediate, hidden // 32),
            ),
            (
                "weights.w1_transpose",
                weights.w1_transpose,
                MoeEpNativeWeightLayout.BACKWARD_W1_TRANSPOSE_GATE_UP_INTERLEAVED_32_V1,
                (experts, 2 * intermediate, hidden),
                (2 * intermediate * hidden, hidden, 1),
                _blocked_scale_elements(hidden, 2 * intermediate // 32),
            ),
        )
    return _validate_native_weight_pair(
        expected,
        payload_dtype=operand_format._weight_payload_dtype,
        scale_dtype=sf_dtype,
        device=device,
    )


def _validate_discrete_weight(
    name: str,
    weight: MoeEpNativeDiscreteWeight,
    *,
    operand_format: MoeFormat,
    layout_id: MoeEpNativeWeightLayout,
    experts: int,
    device: torch.device | None,
    validate_pointees: bool,
) -> torch.device:
    if not isinstance(weight, MoeEpNativeDiscreteWeight):
        raise TypeError(f"{name} must be a MoeEpNativeDiscreteWeight, " f"got {type(weight).__name__}")
    if weight.layout_id is not layout_id:
        raise ValueError(f"{name}.layout_id must be {layout_id.value!r}, " f"got {weight.layout_id.value!r}")
    if weight.operand_format is not operand_format:
        raise ValueError(f"{name}.operand_format must be {operand_format.value!r}, got {weight.operand_format.value!r}")
    for field_name, table in (
        ("payload_ptrs", weight.payload_ptrs),
        ("scale_ptrs", weight.scale_ptrs),
    ):
        _validate_strided(f"{name}.{field_name}", table)
        _reject_neg_or_conj(f"{name}.{field_name}", table)
        if tuple(table.shape) != (experts,):
            raise ValueError(f"{name}.{field_name} shape must be ({experts},), " f"got {tuple(table.shape)}")
        if table.dtype is not torch.int64:
            raise ValueError(f"{name}.{field_name} must have dtype torch.int64, " f"got {table.dtype}")
        if not table.is_contiguous():
            raise ValueError(f"{name}.{field_name} must be contiguous")
        if table.device.type != "cuda":
            raise ValueError(f"{name}.{field_name} must be a CUDA tensor, got {table.device}")
        if table.data_ptr() % 8:
            raise ValueError(f"{name}.{field_name} address must be 8-byte aligned")
        if device is not None and table.device != device:
            raise ValueError(f"{name}.{field_name} must be on {device}, got {table.device}")
        if validate_pointees and table.numel():
            pointees = table.detach()
            if bool((pointees <= 0).any().item()):
                raise ValueError(f"{name}.{field_name} must contain positive, non-null pointers")
            if bool((pointees.remainder(256) != 0).any().item()):
                raise ValueError(f"{name}.{field_name} pointees must be 256-byte aligned")
    return weight.device


def validate_native_discrete_forward_weights(
    config: ResolvedMoeEpConfig,
    weights: MoeEpNativeDiscreteForwardWeights,
    *,
    device: torch.device | None = None,
    validate_pointees: bool = True,
) -> torch.device:
    """Validate forward pointer tables; pointee extents remain caller-owned ABI."""

    if not isinstance(weights, MoeEpNativeDiscreteForwardWeights):
        raise TypeError("weights must be a MoeEpNativeDiscreteForwardWeights, " f"got {type(weights).__name__}")
    if config.public_config.data_path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32:
        raise ValueError("native training weights require " "fc1_weight_layout=GATE_UP_INTERLEAVED_32")
    operand_format = config.public_config.data_path.operand_format
    fc1_layout = (
        MoeEpNativeWeightLayout.FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1
        if operand_format._is_w4a8
        else MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1
    )
    fc2_layout = MoeEpNativeWeightLayout.FORWARD_FC2_W4A8_K_MAJOR_V1 if operand_format._is_w4a8 else MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1
    resolved = _validate_discrete_weight(
        "weights.fc1",
        weights.fc1,
        layout_id=fc1_layout,
        experts=config.topology.experts_per_rank,
        operand_format=operand_format,
        device=device,
        validate_pointees=validate_pointees,
    )
    return _validate_discrete_weight(
        "weights.fc2",
        weights.fc2,
        layout_id=fc2_layout,
        experts=config.topology.experts_per_rank,
        operand_format=operand_format,
        device=resolved,
        validate_pointees=validate_pointees,
    )


def validate_native_discrete_backward_weights(
    config: ResolvedMoeEpConfig,
    weights: MoeEpNativeDiscreteBackwardWeights,
    *,
    device: torch.device | None = None,
    validate_pointees: bool = True,
) -> torch.device:
    """Validate backward pointer tables; pointee extents remain caller-owned ABI."""

    if not isinstance(weights, MoeEpNativeDiscreteBackwardWeights):
        raise TypeError("weights must be a MoeEpNativeDiscreteBackwardWeights, " f"got {type(weights).__name__}")
    if config.public_config.data_path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32:
        raise ValueError("native training weights require " "fc1_weight_layout=GATE_UP_INTERLEAVED_32")
    operand_format = config.public_config.data_path.operand_format
    w2_layout = (
        MoeEpNativeWeightLayout.BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1 if operand_format._is_w4a8 else MoeEpNativeWeightLayout.BACKWARD_W2_DGRAD_NK_ROW_MAJOR_V1
    )
    w1_layout = (
        MoeEpNativeWeightLayout.BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1
        if operand_format._is_w4a8
        else MoeEpNativeWeightLayout.BACKWARD_W1_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1
    )
    resolved = _validate_discrete_weight(
        "weights.w2_transpose",
        weights.w2_transpose,
        layout_id=w2_layout,
        experts=config.topology.experts_per_rank,
        operand_format=operand_format,
        device=device,
        validate_pointees=validate_pointees,
    )
    return _validate_discrete_weight(
        "weights.w1_transpose",
        weights.w1_transpose,
        layout_id=w1_layout,
        experts=config.topology.experts_per_rank,
        operand_format=operand_format,
        device=resolved,
        validate_pointees=validate_pointees,
    )


def validate_training_input(
    config: ResolvedMoeEpConfig,
    name: str,
    value: MoeTensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    device: torch.device,
    validate_expert_ids: bool = True,
    defer_async_expert_ids: bool = False,
) -> int:
    logical_shape = _logical_shape(value)
    hidden_size = config.public_config.model.hidden_size
    if len(logical_shape) != 2 or logical_shape[1] != hidden_size:
        raise ValueError(f"{name} logical shape must be (T, {hidden_size}), " f"got {logical_shape}")
    _validate_tensor_representation(name, value, logical_shape)
    if isinstance(value, BlockScaledTensor):
        if not value.format._is_mxfp8:
            raise NotImplementedError(f"{name} only supports MXFP8 block scaling")
        _validate_operand_format(name, value.format, config.public_config.data_path.operand_format._activation_format)
        if not value.data.is_contiguous():
            raise ValueError(f"{name} MXFP8 data must be contiguous")
        if not _is_training_mxfp8_scale_layout(value.scale):
            raise ValueError(f"{name} MXFP8 scale must be contiguous or a row-major view " "with padded row stride")
    elif value.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{name} must be BF16, FP32, or an MXFP8 BlockScaledTensor")
    elif not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    token_count = logical_shape[0]
    _validate_routes(
        config,
        token_count,
        topk_idx,
        topk_weights,
        validate_expert_ids=False,
    )
    if topk_idx.dtype is not torch.int32 or not topk_idx.is_contiguous():
        raise TypeError("training topk_idx must be contiguous torch.int32")
    if topk_weights.dtype is not torch.float32 or not topk_weights.is_contiguous():
        raise TypeError("training topk_weights must be contiguous torch.float32")
    tensors = (
        (name, value),
        ("topk_idx", topk_idx),
        ("topk_weights", topk_weights),
    )
    for tensor_name, tensor in tensors:
        tensor_device = _tensor_device(tensor)
        if tensor_device != device:
            raise ValueError(f"{tensor_name} must be on {device}, got {tensor_device}")
    is_async = config.public_config.validation_mode == "async"
    if validate_expert_ids:
        if is_async:
            if not defer_async_expert_ids:
                _validate_expert_ids(config, topk_idx)
        else:
            if device.type == "cuda":
                with torch.cuda.device(device):
                    capturing = torch.cuda.is_current_stream_capturing()
            else:
                capturing = False
            if not capturing:
                _validate_expert_ids(config, topk_idx)
    return token_count


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    byte_start = tensor.data_ptr()
    if tensor.is_contiguous():
        return byte_start, byte_start + tensor.numel() * tensor.element_size()
    max_element_offset = sum((int(extent) - 1) * int(step) for extent, step in zip(tensor.shape, tensor.stride()) if int(extent) > 0)
    byte_end = byte_start + (0 if tensor.numel() == 0 else (max_element_offset + 1) * tensor.element_size())
    return byte_start, byte_end


def _assert_no_overlap(
    name: str,
    byte_range: tuple[int, int],
    ranges: list[tuple[int, int, str]],
) -> None:
    byte_start, byte_end = byte_range
    for other_start, other_end, other_name in ranges:
        if byte_start < other_end and other_start < byte_end:
            raise ValueError(f"{name} must not alias {other_name}")


def _validate_named_buffers(
    tensors: Mapping[str, object],
    requirements: Mapping[str, tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, int]],
    *,
    device: torch.device,
    prefix: str = "out",
) -> None:
    ranges: list[tuple[int, int, str]] = []
    for name, requirement in requirements.items():
        tensor = tensors[name]
        qualified_name = f"{prefix}.{name}"
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{qualified_name} must be a torch.Tensor")
        # The raw storage bound to the kernel cannot represent a logical sign or conjugate flag.
        _reject_neg_or_conj(qualified_name, tensor)
        shape, stride, dtype, alignment = requirement
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"{qualified_name} shape must be {tuple(shape)}, got {tuple(tensor.shape)}")
        if tuple(tensor.stride()) != tuple(stride):
            raise ValueError(f"{qualified_name} stride must be {tuple(stride)}, " f"got {tuple(tensor.stride())}")
        if tensor.dtype is not dtype:
            raise ValueError(f"{qualified_name} dtype must be {dtype}, got {tensor.dtype}")
        if tensor.device != device:
            raise ValueError(f"{qualified_name} must be on {device}, got {tensor.device}")
        if tensor.data_ptr() % alignment:
            raise ValueError(f"{qualified_name} must be {alignment}-byte aligned")
        byte_start, byte_end = _tensor_byte_range(tensor)
        _assert_no_overlap(qualified_name, (byte_start, byte_end), ranges)
        ranges.append((byte_start, byte_end, qualified_name))


def _validate_output_buffers(
    output: object,
    requirements: Mapping[str, tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, int]],
    *,
    device: torch.device,
) -> None:
    _validate_named_buffers(
        {name: getattr(output, name) for name in requirements},
        requirements,
        device=device,
    )


def validate_training_non_aliasing(
    tensors: Mapping[str, torch.Tensor | None],
    *,
    staging: tuple[torch.Tensor, torch.Tensor] | None = None,
    backward: bool = False,
) -> None:
    """Reject overlapping caller inputs, saved state, weights, and outputs."""

    ranges: list[tuple[int, int, str]] = []
    in_place_names: tuple[str, ...] = ()
    if staging is not None:
        data, scale = staging
        region = "backward_input" if backward else "forward_input"
        source = "grad_output" if backward else "activation"
        # Reserve both complete write regions, even when the caller supplies external inputs.
        for name, destination in ((region, data), (f"{region}_scale", scale)):
            start, end = _tensor_byte_range(destination)
            _assert_no_overlap(name, (start, end), ranges)
            ranges.append((start, end, name))
        data_name, scale_name = f"{source}.data", f"{source}.scale"
        source_data, source_scale = tensors.get(data_name), tensors.get(scale_name)
        if (
            source_data is not None
            and source_scale is not None
            and source_data.data_ptr() == data.data_ptr()
            and source_scale.data_ptr() == scale.data_ptr()
            and (source_scale.shape[0] <= 1 or source_scale.stride(0) == scale.stride(0))
        ):
            in_place_names = (data_name, scale_name)
    for name, tensor in tensors.items():
        if name in in_place_names:
            continue
        if tensor is None or tensor.numel() == 0:
            continue
        byte_start, byte_end = _tensor_byte_range(tensor)
        _assert_no_overlap(name, (byte_start, byte_end), ranges)
        ranges.append((byte_start, byte_end, name))


def shared_activation_scale_spec(config: ResolvedMoeEpConfig) -> tuple[tuple[int, int], tuple[int, int], torch.dtype, int]:
    """The shared GEMM and column quantizer consume compact 128x4 scale tiles."""
    rows = round_up(config.public_config.parallel.max_tokens_per_rank, 128)
    columns = config.public_config.model.hidden_size // 32
    return (rows, columns), (columns, 1), torch.float8_e8m0fnu, 16


def validate_shared_activation_scale(config: ResolvedMoeEpConfig, scale: torch.Tensor | None, *, device: torch.device) -> None:
    _validate_named_buffers(
        {"shared_activation_scale": scale},
        {"shared_activation_scale": shared_activation_scale_spec(config)},
        device=device,
        prefix="inputs",
    )


def validate_readonly_against_outputs(readonly: Mapping[str, torch.Tensor], outputs: Mapping[str, torch.Tensor]) -> None:
    """Read-only views may share storage with one another, but not with outputs."""
    ranges = [(*_tensor_byte_range(value), name) for name, value in outputs.items() if value.numel()]
    for name, value in readonly.items():
        if value.numel():
            _assert_no_overlap(name, _tensor_byte_range(value), ranges)


def validate_training_forward_outputs(
    output: MoeEpTrainingForwardOutputs,
    requirements: Mapping[str, tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, int]],
    *,
    device: torch.device,
) -> None:
    if not isinstance(output, MoeEpTrainingForwardOutputs):
        raise TypeError("out must be a MoeEpTrainingForwardOutputs, " f"got {type(output).__name__}")
    for name in ("saved_a", "saved_sfa", "route_slots", "activation_norms"):
        if getattr(output, name) is not None:
            raise ValueError(f"out.{name} requires NVFP4 training")
    _validate_output_buffers(output, requirements, device=device)


def validate_training_forward_state(
    *,
    fc1_preact: torch.Tensor,
    fc1_a: torch.Tensor | None,
    fc1_sfa: torch.Tensor | None,
    valid_route_counts: torch.Tensor | None,
    expert_offsets: torch.Tensor | None,
    requirements: Mapping[str, tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, int]],
    device: torch.device,
) -> None:
    _validate_named_buffers(
        {
            "fc1_preact": fc1_preact,
            "fc1_a": fc1_a,
            "fc1_sfa": fc1_sfa,
            "valid_route_counts": valid_route_counts,
            "expert_offsets": expert_offsets,
        },
        requirements,
        device=device,
    )


def validate_training_backward_outputs(
    output: MoeEpTrainingBackwardOutputs,
    requirements: Mapping[str, tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, int]],
    *,
    device: torch.device,
) -> None:
    if not isinstance(output, MoeEpTrainingBackwardOutputs):
        raise TypeError("out must be a MoeEpTrainingBackwardOutputs, " f"got {type(output).__name__}")
    for name in ("fc1_wgrad_a", "fc1_wgrad_sfa", "wgrad_expert_offsets", "wgrad_valid_route_counts"):
        if getattr(output, name) is not None:
            raise ValueError(f"out.{name} requires NVFP4 training")
    _validate_output_buffers(output, requirements, device=device)


_WGRAD_OPERAND_NAMES = (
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
_WGRAD_OUTPUT_DTYPES = (torch.bfloat16, torch.float32)
_WGRAD_OUTPUT_ALIGNMENT = 16


def validate_training_wgrad_operands(
    operands: MoeEpTrainingWgradOperands,
    requirements: Mapping[str, tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, int]],
    *,
    device: torch.device,
) -> None:
    """Require the exact producer ABI so the kernel can read every operand in place."""

    if not isinstance(operands, MoeEpTrainingWgradOperands):
        raise TypeError("operands must be a MoeEpTrainingWgradOperands, " f"got {type(operands).__name__}")
    if operands.encoding_norms is not None:
        raise ValueError("encoding_norms requires NVFP4 training")
    _validate_named_buffers(
        {name: getattr(operands, name) for name in _WGRAD_OPERAND_NAMES},
        {name: requirements[name] for name in _WGRAD_OPERAND_NAMES},
        device=device,
        prefix="operands",
    )


def wgrad_gemm_shapes(config: ResolvedMoeEpConfig) -> dict[str, tuple[int, int, int]]:
    """Logical ``(E_local, M, N)`` GEMM shapes of dW1 and dW2."""

    model = config.public_config.model
    experts = config.topology.experts_per_rank
    return {
        "fc1": (experts, model.hidden_size, 2 * model.intermediate_size),
        "fc2": (experts, model.intermediate_size, model.hidden_size),
    }


def _dense_wgrad_layout(name: str, tensor: torch.Tensor, shape: tuple[int, int, int]) -> MoeEpWgradLayout:
    experts, m, n = shape
    if tuple(tensor.shape) != shape:
        raise ValueError(f"out.{name} shape must be {shape}, got {tuple(tensor.shape)}")
    stride = tuple(tensor.stride())
    if stride == (m * n, n, 1):
        return MoeEpWgradLayout.GEMM_ROW_MAJOR
    if stride == (m * n, 1, m):
        return MoeEpWgradLayout.WEIGHT_ROW_MAJOR
    raise ValueError(
        f"out.{name} stride must be {(m * n, n, 1)} (GEMM row-major) or " f"{(m * n, 1, m)} (a transposed contiguous weight-oriented buffer), got {stride}"
    )


def validate_training_wgrad_outputs(
    config: ResolvedMoeEpConfig,
    out: MoeEpTrainingWgradOutputs,
    *,
    device: torch.device,
) -> dict[str, tuple[torch.dtype, MoeEpWgradLayout]]:
    """Validate dense dW destinations and return each one's dtype and layout."""

    if not isinstance(out, MoeEpTrainingWgradOutputs):
        raise TypeError("out must be a MoeEpTrainingWgradOutputs or " f"MoeEpTrainingDiscreteWgradOutputs, got {type(out).__name__}")
    resolved: dict[str, tuple[torch.dtype, MoeEpWgradLayout]] = {}
    for name, shape in wgrad_gemm_shapes(config).items():
        tensor = getattr(out, name)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"out.{name} must be a torch.Tensor")
        _reject_neg_or_conj(f"out.{name}", tensor)
        if tensor.dtype not in _WGRAD_OUTPUT_DTYPES:
            raise ValueError(f"out.{name} dtype must be one of {_WGRAD_OUTPUT_DTYPES}, got {tensor.dtype}")
        if tensor.device != device:
            raise ValueError(f"out.{name} must be on {device}, got {tensor.device}")
        if tensor.data_ptr() % _WGRAD_OUTPUT_ALIGNMENT:
            raise ValueError(f"out.{name} must be {_WGRAD_OUTPUT_ALIGNMENT}-byte aligned")
        resolved[name] = (tensor.dtype, _dense_wgrad_layout(name, tensor, shape))
    return resolved


def validate_training_discrete_wgrad_outputs(
    config: ResolvedMoeEpConfig,
    out: MoeEpTrainingDiscreteWgradOutputs,
    *,
    device: torch.device | None = None,
    validate_pointees: bool = True,
) -> torch.device:
    """Validate dW pointer tables; pointee extents remain caller-owned ABI."""

    if not isinstance(out, MoeEpTrainingDiscreteWgradOutputs):
        raise TypeError("out must be a MoeEpTrainingDiscreteWgradOutputs, " f"got {type(out).__name__}")
    if out.dtype not in _WGRAD_OUTPUT_DTYPES:
        raise ValueError(f"out.dtype must be one of {_WGRAD_OUTPUT_DTYPES}, got {out.dtype}")
    experts = config.topology.experts_per_rank
    resolved = device
    for name in ("fc1_ptrs", "fc2_ptrs"):
        table = getattr(out, name)
        if not isinstance(table, torch.Tensor):
            raise TypeError(f"out.{name} must be a torch.Tensor")
        _validate_strided(f"out.{name}", table)
        _reject_neg_or_conj(f"out.{name}", table)
        if tuple(table.shape) != (experts,):
            raise ValueError(f"out.{name} shape must be ({experts},), got {tuple(table.shape)}")
        if table.dtype is not torch.int64:
            raise ValueError(f"out.{name} must have dtype torch.int64, got {table.dtype}")
        if not table.is_contiguous():
            raise ValueError(f"out.{name} must be contiguous")
        if table.device.type != "cuda":
            raise ValueError(f"out.{name} must be a CUDA tensor, got {table.device}")
        if table.data_ptr() % 8:
            raise ValueError(f"out.{name} address must be 8-byte aligned")
        if resolved is not None and table.device != resolved:
            raise ValueError(f"out.{name} must be on {resolved}, got {table.device}")
        resolved = table.device
        if validate_pointees and table.numel():
            pointees = table.detach()
            if bool((pointees <= 0).any().item()):
                raise ValueError(f"out.{name} must contain positive, non-null pointers")
            if bool((pointees.remainder(_WGRAD_OUTPUT_ALIGNMENT) != 0).any().item()):
                raise ValueError(f"out.{name} pointees must be {_WGRAD_OUTPUT_ALIGNMENT}-byte aligned")
    assert resolved is not None
    return resolved


__all__ = [
    "validate_backward_source_weights",
    "validate_forward",
    "validate_forward_source_weights",
    "validate_native_backward_weights",
    "validate_native_forward_weights",
    "validate_training_backward_outputs",
    "validate_training_forward_outputs",
    "validate_training_forward_state",
    "validate_training_input",
    "validate_training_discrete_wgrad_outputs",
    "validate_training_non_aliasing",
    "validate_training_wgrad_operands",
    "validate_training_wgrad_outputs",
    "wgrad_gemm_shapes",
]
