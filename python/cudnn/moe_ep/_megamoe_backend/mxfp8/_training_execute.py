# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary/capturable stateless launch path over private instance resources."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Mapping

import torch

from ..._math import round_up
from ..._validation import validate_training_expert_ids
from ..._types import (
    BlockScaledTensor,
    MoeEpNativeBackwardWeights,
    MoeEpNativeDiscreteBackwardWeights,
    MoeEpNativeDiscreteForwardWeights,
    MoeEpNativeForwardWeights,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingDiscreteWgradOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOperands,
    MoeEpTrainingWgradOutputs,
    MoeEpWgradLayout,
    MoeTensor,
)
from .._runtime import _runtime_debug
from .._workspace import padded_mxfp8_scale_columns
from ._adapter import (
    Mxfp8LaunchInputs,
    _typed_view,
)
from ._backward_compile import (
    Mxfp8BackwardLaunchInputs,
    PreparedMxfp8BackwardKernel,
    build_backward_runtime_kwargs,
    compile_backward_or_get,
)
from ._compile import PreparedMxfp8Kernel, compile_or_get
from ._combine_wgrad_compile import build_combine_wgrad_args, launch_combine_wgrad
from ._launch import build_runtime_kwargs
from ._training_resources import (
    Mxfp8TrainingExecutionViews,
    _Mxfp8TrainingState,
)
from ._training_weights import (
    backward_discrete_native_to_kernel,
    backward_native_to_kernel,
    forward_discrete_native_to_kernel,
    forward_native_to_kernel,
)
from ._training_wgrad import assemble_training_wgrad_operands
from ._wgrad_compile import (
    Mxfp8WgradVariant,
    compile_wgrad_or_get,
    discrete_output_view,
    launch_wgrad,
    scale_view,
)


def _activation_views(
    execution: Mxfp8TrainingExecutionViews,
    *,
    backward: bool,
    caller_tensors: Mapping[str, torch.Tensor | None] | None,
    dtype: torch.dtype,
    capacity: int,
    hidden: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    workspace = execution.backward.workspace if backward else execution.forward.workspace
    staging = (
        _typed_view(
            workspace.symmetric["activation_data"],
            dtype,
            (capacity, hidden),
        ),
        _typed_view(
            workspace.symmetric["activation_scale"],
            torch.float8_e8m0fnu,
            (round_up(capacity, 128), padded_mxfp8_scale_columns(hidden)),
        ),
    )
    if caller_tensors is not None:
        from ..._validation import validate_training_non_aliasing

        validate_training_non_aliasing(caller_tensors, staging=staging, backward=backward)
    return staging


def _stage_input(
    state: _Mxfp8TrainingState,
    value: MoeTensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    activation_data: torch.Tensor,
    activation_sf: torch.Tensor,
    routing_topk_idx: torch.Tensor,
    routing_topk_weights: torch.Tensor,
    *,
    batch_invariant: bool = False,
) -> None:
    """Stage into private symmetric memory, bypassing quantization for MXFP8."""

    if not isinstance(value, BlockScaledTensor):
        state.stager.stage(
            value,
            topk_idx,
            topk_weights,
            activation_data,
            activation_sf,
            routing_topk_idx,
            routing_topk_weights,
            batch_invariant=batch_invariant,
        )
        return

    token_count = int(value.logical_shape[0])
    scale_columns = int(value.scale.shape[1])
    data_in_place = value.data.data_ptr() == activation_data.data_ptr()
    scale_in_place = value.scale.data_ptr() == activation_sf.data_ptr()
    if data_in_place != scale_in_place:
        raise ValueError("MXFP8 training input data and scale must either both use the " "instance's symmetric buffers or neither use them")
    if token_count < routing_topk_idx.shape[0]:
        routing_topk_idx[token_count:].fill_(-1)
    if token_count == 0:
        return
    if not data_in_place:
        activation_data[:token_count].copy_(value.data)
        activation_sf[:token_count, :scale_columns].copy_(value.scale)
    routing_topk_idx[:token_count].copy_(topk_idx)
    routing_topk_weights[:token_count].copy_(topk_weights)


def launch_training_forward(
    state: _Mxfp8TrainingState,
    execution: Mxfp8TrainingExecutionViews,
    activation: MoeTensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    weights: MoeEpNativeForwardWeights | MoeEpNativeDiscreteForwardWeights,
    out: MoeEpTrainingForwardOutputs | None,
    caller_tensors: Mapping[str, torch.Tensor | None] | None = None,
    shared_weights: MoeEpNativeForwardWeights | None = None,
    shared_activation_scale: torch.Tensor | None = None,
    cold_start: ExitStack | None = None,
    prepared: PreparedMxfp8Kernel | None = None,
    staged: bool = False,
    prewarm: PreparedMxfp8Kernel | None = None,
) -> torch.Tensor:
    """Launch one stateless forward over caller-owned outputs."""

    prepared = state.forward_prepared if prepared is None else prepared
    config = prepared.config
    capacity = config.max_tokens_per_rank
    scratch = execution.scratch
    token_count = int(activation.logical_shape[0] if isinstance(activation, BlockScaledTensor) else activation.shape[0])
    if out is None:
        if config.fc1_pass != "checkpoint":
            raise ValueError("only a checkpoint forward may omit saved outputs")
        fc1_preact = col_quant_data = col_quant_sf = None
    else:
        if config.fc1_pass == "checkpoint":
            raise ValueError("checkpoint forward must not pass saved outputs")
        assert out.output is not None
        assert out.fc1_a is not None
        assert out.fc1_sfa is not None
        assert out.valid_route_counts is not None
        assert out.expert_offsets is not None
        fc1_preact = out.fc1_preact
        col_quant_data = out.fc1_a
        col_quant_sf = out.fc1_sfa.view(torch.uint8).view(-1)
        expected_elements = int(prepared.col_quant_sf_elements)
        if col_quant_sf.numel() != expected_elements:
            raise ValueError("out.fc1_sfa storage does not match the forward producer ABI: " f"{col_quant_sf.numel()} != {expected_elements}")
        valid_route_counts = out.valid_route_counts
        expert_offsets = out.expert_offsets
        if out.output.data_ptr() != scratch.forward_output.data_ptr():
            raise ValueError("out.output must be the instance's symmetric output buffer from " "training_symmetric_buffers()")

    if state.weight_storage_mode == "discrete":
        if not isinstance(weights, MoeEpNativeDiscreteForwardWeights):
            raise TypeError("discrete training requires MoeEpNativeDiscreteForwardWeights")
        kernel_weights = forward_discrete_native_to_kernel(weights)
    else:
        if not isinstance(weights, MoeEpNativeForwardWeights):
            raise TypeError("contiguous training requires MoeEpNativeForwardWeights")
        kernel_weights = forward_native_to_kernel(weights)

    _runtime_debug("training-forward.begin", token_count=token_count)
    activation_data, activation_sf = _activation_views(
        execution,
        backward=False,
        caller_tensors=caller_tensors,
        dtype=config.operand_format._mxfp8_dtype,
        capacity=capacity,
        hidden=config.hidden,
    )
    if not staged and state.resolved_config.public_config.validation_mode == "async":
        validate_training_expert_ids(state.resolved_config, topk_idx)
    _runtime_debug("training-forward.stage.begin")
    if not staged:
        _stage_input(
            state,
            activation,
            topk_idx,
            topk_weights,
            activation_data,
            activation_sf,
            scratch.routing_topk_idx,
            scratch.routing_topk_weights,
            batch_invariant=config.batch_invariant,
        )
    _runtime_debug("training-forward.stage.end")

    scratch.forward_overflow.zero_()
    _runtime_debug("training-forward.reset.end")

    workspace = execution.forward.workspace
    inputs = Mxfp8LaunchInputs(
        activation=activation_data,
        activation_sf=activation_sf,
        topk_indices=scratch.routing_topk_idx,
        topk_scores=scratch.routing_topk_weights,
        weights=kernel_weights,
        fc1_c=fc1_preact,
        output_data=scratch.forward_output,
        col_quant_data=col_quant_data,
        col_quant_sf=col_quant_sf,
        overflow_flag=scratch.forward_overflow,
        local_workspace=workspace.local["kernel_local_workspace"],
        shared_workspace=workspace.symmetric["kernel_shared_workspace"],
        token_count=token_count,
    )
    _runtime_debug("training-forward.compile.begin")
    if shared_weights is not None:
        from ._shared_forward import launch_shared_forward

        assert shared_activation_scale is not None
        launch_shared_forward(state, execution, inputs, shared_weights, shared_activation_scale, out, cold_start)
    else:
        compiled = compile_or_get(
            prepared,
            inputs,
            execution.forward,
        )
        if prewarm is not None:
            compile_or_get(prewarm, inputs, execution.forward)
        _runtime_debug("training-forward.compile.end")
        _runtime_debug("training-forward.launch.begin")
        kwargs = build_runtime_kwargs(inputs, execution.forward, weight_storage_mode=state.weight_storage_mode)
        if cold_start is not None:
            cold_start.close()
        compiled.callable(**kwargs)
    _runtime_debug("training-forward.launch.end")
    _runtime_debug("training-forward.offsets.begin")
    if out is not None:
        # Use the single-launch, scratch-free warp scan for both save and recompute paths.
        state.stager.scan_experts(execution.forward_expert_size_snapshot, valid_route_counts, expert_offsets, config.token_padding_block)
    _runtime_debug("training-forward.offsets.end")
    state.apply_overflow(phase="forward")

    output = scratch.forward_output[:token_count]
    _runtime_debug("training-forward.end")
    return output


def launch_training_backward(
    state: _Mxfp8TrainingState,
    execution: Mxfp8TrainingExecutionViews,
    grad_output: MoeTensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    weights: MoeEpNativeBackwardWeights | MoeEpNativeDiscreteBackwardWeights,
    fc1_preact: torch.Tensor,
    fc1_a: torch.Tensor | None,
    fc1_sfa: torch.Tensor | None,
    valid_route_counts: torch.Tensor | None,
    expert_offsets: torch.Tensor | None,
    out: MoeEpTrainingBackwardOutputs,
    caller_tensors: Mapping[str, torch.Tensor | None] | None,
    wgrad_out: MoeEpTrainingWgradOutputs | None = None,
    staged: bool = False,
    prepared: PreparedMxfp8BackwardKernel | None = None,
    prewarm: PreparedMxfp8BackwardKernel | None = None,
    cold_start: ExitStack | None = None,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        MoeEpTrainingWgradOperands,
    ]
    | tuple[torch.Tensor, torch.Tensor]
):
    """Launch one stateless backward using explicit caller-owned saved state."""

    prepared = state.backward_prepared if prepared is None else prepared
    config = prepared.config
    capacity = config.max_tokens_per_rank
    scratch = execution.scratch
    token_count = int(grad_output.logical_shape[0] if isinstance(grad_output, BlockScaledTensor) else grad_output.shape[0])
    assert fc1_a is not None
    assert fc1_sfa is not None
    assert valid_route_counts is not None
    assert expert_offsets is not None
    assert out.grad_activation is not None
    assert out.dprob is not None
    assert out.fc1_b is not None
    assert out.fc1_sfb is not None
    assert out.fc2_a is not None
    assert out.fc2_sfa is not None
    assert out.fc2_b is not None
    assert out.fc2_sfb is not None
    if out.grad_activation.data_ptr() != scratch.backward_output.data_ptr():
        raise ValueError("out.grad_activation must be the instance's symmetric grad_activation buffer from training_symmetric_buffers()")
    if out.dprob.data_ptr() != scratch.dprob.data_ptr():
        raise ValueError("out.dprob must be the instance's symmetric dprob buffer from training_symmetric_buffers()")
    if state.weight_storage_mode == "discrete":
        if not isinstance(weights, MoeEpNativeDiscreteBackwardWeights):
            raise TypeError("discrete training requires MoeEpNativeDiscreteBackwardWeights")
        kernel_weights = backward_discrete_native_to_kernel(weights)
    else:
        if not isinstance(weights, MoeEpNativeBackwardWeights):
            raise TypeError("contiguous training requires MoeEpNativeBackwardWeights")
        kernel_weights = backward_native_to_kernel(weights)

    _runtime_debug("training-backward.begin", token_count=token_count)
    activation_data, activation_sf = _activation_views(
        execution,
        backward=True,
        caller_tensors=caller_tensors,
        dtype=config.operand_format._mxfp8_dtype,
        capacity=capacity,
        hidden=config.hidden,
    )
    if not staged and state.resolved_config.public_config.validation_mode == "async":
        validate_training_expert_ids(state.resolved_config, topk_idx)
    _runtime_debug("training-backward.stage.begin")
    if not staged:
        _stage_input(
            state,
            grad_output,
            topk_idx,
            topk_weights,
            activation_data,
            activation_sf,
            scratch.routing_topk_idx,
            scratch.routing_topk_weights,
        )
    _runtime_debug("training-backward.stage.end")

    fc1_recompute = out.fc2_a
    fc1_recompute_sf = out.fc2_sfa
    fc1_col_output = out.fc1_b
    fc1_col_output_sf = out.fc1_sfb
    grad_y2 = out.fc2_b
    grad_y2_sf = out.fc2_sfb.view(torch.uint8).view(-1)
    scratch.backward_overflow.zero_()
    scratch.dprob.zero_()
    _runtime_debug("training-backward.reset.end")

    workspace = execution.backward.workspace
    inputs = Mxfp8BackwardLaunchInputs(
        grad_out=activation_data,
        grad_out_sf=activation_sf,
        topk_idx=scratch.routing_topk_idx,
        topk_weights=scratch.routing_topk_weights,
        fc1_weight=kernel_weights.fc1_weight,
        fc1_weight_sf=kernel_weights.fc1_weight_sf,
        fc2_weight=kernel_weights.fc2_weight,
        fc2_weight_sf=kernel_weights.fc2_weight_sf,
        beta=state.beta,
        fc1_preact=fc1_preact,
        output_activation=out.grad_activation,
        overflow_flag=scratch.backward_overflow,
        dprob=out.dprob,
        fc1_recompute=fc1_recompute,
        fc1_recompute_sf=fc1_recompute_sf,
        fc1_col_output=fc1_col_output,
        fc1_col_output_sf=fc1_col_output_sf,
        grad_y2=grad_y2,
        grad_y2_sf=grad_y2_sf,
        local_workspace=workspace.local["kernel_local_workspace"],
        shared_workspace=workspace.symmetric["kernel_shared_workspace"],
        token_count=token_count,
    )
    _runtime_debug("training-backward.compile.begin")
    compiled = compile_backward_or_get(
        prepared,
        inputs,
        execution.backward,
    )
    if prewarm is not None:
        compile_backward_or_get(prewarm, inputs, execution.backward)
    _runtime_debug("training-backward.compile.end")
    grad_activation = out.grad_activation[:token_count]
    if wgrad_out is not None:
        assert state.combine_prepared is not None and state.combine_buffers is not None
        combine_args = build_combine_wgrad_args(
            state.combine_prepared,
            state.combine_buffers,
            fc1_a,
            fc1_sfa,
            expert_offsets,
            out,
            wgrad_out,
            grad_activation,
            execution.backward.runtime.current_stream(),
        )
    _runtime_debug("training-backward.launch.begin")
    kwargs = build_backward_runtime_kwargs(inputs, execution.backward, weight_storage_mode=state.weight_storage_mode)
    if cold_start is not None:
        cold_start.close()
    compiled.callable(**kwargs)
    _runtime_debug("training-backward.launch.end")
    if wgrad_out is not None:
        launch_combine_wgrad(state.combine_prepared, state.combine_callable, state.combine_buffers, combine_args)
    elif state.standalone_prepared is not None:
        state.standalone_prepared.launch(state.standalone_buffers, out.grad_activation, token_count, execution.backward.runtime.current_stream())
    state.apply_overflow(phase="backward")

    dprob = out.dprob[:token_count]
    if wgrad_out is not None:
        _runtime_debug("training-backward.end")
        return grad_activation, dprob

    operands = assemble_training_wgrad_operands(
        fc1_a=fc1_a,
        fc1_sfa=fc1_sfa,
        expert_offsets=expert_offsets,
        valid_route_counts=valid_route_counts,
        backward=out,
    )
    _runtime_debug("training-backward.end")
    return grad_activation, dprob, operands


def launch_training_wgrad(
    state: _Mxfp8TrainingState,
    execution: Mxfp8TrainingExecutionViews,
    operands: MoeEpTrainingWgradOperands,
    *,
    out: MoeEpTrainingWgradOutputs | MoeEpTrainingDiscreteWgradOutputs,
    dense_layouts: dict[str, tuple[torch.dtype, MoeEpWgradLayout]] | None,
    accumulate: bool,
    compile_only: bool = False,
    concurrent: bool = False,
) -> MoeEpTrainingWgradOutputs | MoeEpTrainingDiscreteWgradOutputs:
    """Launch dW1 then dW2 on the current stream, reading every operand in place."""

    prepared = state.wgrad_prepared
    if prepared is None:
        raise RuntimeError(state.wgrad_unavailable_reason)
    workspace = execution.wgrad_workspace
    assert workspace is not None
    discrete = isinstance(out, MoeEpTrainingDiscreteWgradOutputs)
    stream = torch.cuda.current_stream(state.device)
    _runtime_debug("training-wgrad.begin", discrete=discrete, accumulate=accumulate)
    gemms = (
        ("fc1", operands.fc1_a, operands.fc1_sfa, operands.fc1_b, operands.fc1_sfb),
        ("fc2", operands.fc2_a, operands.fc2_sfa, operands.fc2_b, operands.fc2_sfb),
    )
    for name, a, sfa, b, sfb in gemms:
        gemm = prepared.gemm(name)
        if discrete:
            dtype, layout = out.dtype, out.layout
            pointers = out.fc1_ptrs if name == "fc1" else out.fc2_ptrs
            output = discrete_output_view(pointers, dtype, (prepared.experts, gemm.m, gemm.n))
        else:
            assert dense_layouts is not None
            dtype, layout = dense_layouts[name]
            pointers = None
            output = out.fc1 if name == "fc1" else out.fc2
        variant = Mxfp8WgradVariant(
            output_dtype=dtype,
            n_major=layout is MoeEpWgradLayout.GEMM_ROW_MAJOR,
            storage="discrete" if discrete else "dense",
            accumulate=accumulate,
            concurrent=concurrent,
        )
        _runtime_debug(f"training-wgrad.{name}.compile.begin")
        mat_a = a.transpose(0, 1)
        scale_a = scale_view(sfa, gemm.m, prepared.pool_rows)
        scale_b = scale_view(sfb, gemm.n, prepared.pool_rows)
        compiled = compile_wgrad_or_get(prepared, gemm, variant, mat_a=mat_a, mat_b=b, scale_a=scale_a, scale_b=scale_b, output=output)
        if compile_only:
            continue
        _runtime_debug(f"training-wgrad.{name}.launch.begin")
        launch_wgrad(
            compiled,
            mat_a=mat_a,
            mat_b=b,
            scale_a=scale_a,
            scale_b=scale_b,
            output=output,
            expert_offsets=operands.expert_offsets,
            workspace=workspace,
            stream=stream,
            discrete_pointers=pointers,
        )
    _runtime_debug("training-wgrad.end")
    return out


__all__ = [
    "launch_training_backward",
    "launch_training_forward",
    "launch_training_wgrad",
]
