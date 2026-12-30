# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared admission checks for FROST convolution engines."""

import cudnn
from cudnn import GraphContext
from cudnn.frost import buffers

from .utils import _ONE, _ZERO, _channels_last_3d_stride, _expected_output_shape, _storage_dtype_name, _tuple_param

BLOCK_SCALE_CUTEDSL_MIN_VERSION = (4, 8)
DENSE_CUTEDSL_MIN_VERSION = (4, 9)


def _check_sm100():
    sm = buffers.current_sm()
    if sm not in (100, 103):  # the SM100-family kernels compile for the device's own target
        raise NotImplementedError(f"frost_conv requires SM100 or SM103, but found {sm}")


def _check_cutedsl(what: str, minimum_version: tuple[int, int]) -> None:
    error = buffers.cutedsl_requirement_error(what, minimum_version, require_installed=True)
    if error is not None:
        raise NotImplementedError(error)


def _check_5d_inputs(tensors) -> None:
    """Require positive rank-5 logical tensors, naming every offender."""
    bad_rank = tuple(role for role, tensor in tensors if len(tensor.dim) != 5)
    if bad_rank:
        raise NotImplementedError(f"frost_conv: tensors {bad_rank} must be rank-5")
    bad_extents = tuple(role for role, tensor in tensors if any(int(extent) <= 0 for extent in tensor.dim))
    if bad_extents:
        raise NotImplementedError(f"frost_conv: tensors {bad_extents} must have positive extents")


def _check_matching_channels(image, weight) -> None:
    if image.dim[1] != weight.dim[1]:
        raise NotImplementedError(f"frost_conv: image/filter channels differ ({image.dim[1]} vs {weight.dim[1]})")


def _check_conv_mode(node, expected_mode=cudnn._pybind_module.convolution_mode.CROSS_CORRELATION):
    """Checks if the convolution mode of node matches expected_mode."""
    conv_mode = node.params.get("convolution_mode", cudnn._pybind_module.convolution_mode.CROSS_CORRELATION)
    if conv_mode != expected_mode:
        raise NotImplementedError(f"frost_conv: expect convolution mode to be {expected_mode} but got {conv_mode}")


def _check_3d_conv_geometry(
    node,
    image,
    weight,
    *,
    unit_stride: bool = False,
    reversed_im2col: bool = False,
    owner: str = "frost_conv",
):
    """Validate shared 3D im2col limits and return the output shape."""
    pre_padding = _tuple_param(node, "pre_padding", _ZERO)
    post_padding = _tuple_param(node, "post_padding", _ZERO)
    stride = _tuple_param(node, "stride", _ONE)
    dilation = _tuple_param(node, "dilation", _ONE)
    params = (pre_padding, post_padding, stride, dilation)
    if any(len(value) != 3 for value in params):
        raise NotImplementedError(f"{owner} requires three spatial convolution parameters")
    if any(value < 0 for value in (*pre_padding, *post_padding)):
        raise NotImplementedError(f"{owner} requires non-negative padding")
    if any(value <= 0 for value in (*stride, *dilation)):
        raise NotImplementedError(f"{owner} requires positive stride and dilation")
    if unit_stride:
        if stride != _ONE:
            raise NotImplementedError(f"{owner} requires unit spatial stride (1, 1, 1); got {stride}")
    elif any(value > 8 for value in stride):
        raise NotImplementedError(f"{owner} requires spatial strides at most 8")
    for filter_extent, lower_pad, upper_pad, dilation_extent in zip(weight.dim[2:], pre_padding, post_padding, dilation):
        if reversed_im2col:
            lower_corner = lower_pad - (filter_extent - 1) * dilation_extent
            upper_corner = -upper_pad
        else:
            lower_corner = -lower_pad
            upper_corner = upper_pad - (filter_extent - 1) * dilation_extent
        if not (-16 <= lower_corner <= 15 and -16 <= upper_corner <= 15):
            raise NotImplementedError(f"{owner} requires rank-5 im2col TMA filter-window corners in [-16, 15]; got ({lower_corner}, {upper_corner})")

    output_shape = _expected_output_shape(image.dim, weight.dim, pre_padding, post_padding, stride, dilation)
    if any(extent <= 0 for extent in output_shape):
        raise NotImplementedError(f"{owner}: convolution parameters produce invalid output shape {output_shape}")
    return output_shape


def _check_dense_grad_storage(owner: str, tensors, ab_tensors, *, dtype_message: str) -> tuple[str, ...]:
    """Validate dense gradient dtypes, un-reordered storage, and 16-byte channel-row pitch."""
    names = tuple(_storage_dtype_name(t.data_type) for _, t in tensors)
    if any(name is None for name in names) or ab_tensors[0].data_type != ab_tensors[1].data_type:
        raise NotImplementedError(dtype_message)
    if any(buffers.reordering_name(t) is not None for _, t in tensors):
        raise NotImplementedError(f"{owner} does not support reordered storage")
    for (role, tensor), name in zip(tensors, names):
        if tensor.dim[1] % (16 // buffers.DTYPE_ITEMSIZE[name]):
            raise NotImplementedError(f"{owner}: {role} channel-row pitch must be 16-byte aligned")
    return names


def _check_fp32_conv_and_epilogue(owner: str, analysis, conv_output_port: str) -> None:
    """Require FP32 accumulation on the conv node and FP32 intermediate/compute for an epilogue."""
    _check_fp32_compute_type(analysis.context)
    if analysis.conv_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
        raise NotImplementedError(f"{owner} requires FP32 accumulation")
    if analysis.epilogue_node is not None:
        if analysis.context.intermediate_data_type != cudnn.data_type.FLOAT or analysis.conv_node.outputs[conv_output_port].data_type != cudnn.data_type.FLOAT:
            raise NotImplementedError(f"{owner} requires an FP32 intermediate for an epilogue")
        if analysis.epilogue_node.compute_data_type not in (None, cudnn.data_type.FLOAT):
            raise NotImplementedError(f"{owner} requires FP32 epilogue compute")


def _check_epilogue_op(owner: str, epilogue: str, epilogue_attrs, *, binary: bool = False) -> None:
    """Validate epilogue mode and attributes after the CuTeDSL version gate."""
    from cutlass.testing import CantImplementError
    from .templates.epilogue import get_backward_epilogue_op, get_unary_epilogue_op

    try:
        if binary:
            get_backward_epilogue_op(epilogue, epilogue_attrs)
        else:
            get_unary_epilogue_op(epilogue, epilogue_attrs)
    except (CantImplementError, KeyError) as exc:
        raise NotImplementedError(f"{owner}: {exc}") from exc


def _check_filter_offset_limit(owner: str, weight, dilation) -> None:
    """Enforce the 5-bit im2col TMA filter-offset limit per spatial axis."""
    if any((extent - 1) * value > 31 for extent, value in zip(weight.dim[2:], dilation)):
        raise NotImplementedError(f"{owner} requires dilated filter offsets (filter_extent - 1) * dilation at most 31")


def _check_conv_coord_bounds(owner: str, spatial_extents, pre, post, dilation, *, bound_pads) -> None:
    """Reject convolution geometry that overflows signed 32-bit device coordinates."""
    if any(v >= 2**31 for v in (*dilation, *pre, *post)) or any(extent + pad >= 2**31 for extent, pad in zip(spatial_extents, bound_pads)):
        raise NotImplementedError(f"{owner} exceeds Int32 convolution-coordinate bounds")


def _check_tma_tensor_bounds(owner: str, tensors, names) -> None:
    """Reject tensor dimensions or byte strides outside TMA descriptor limits."""
    for (_, tensor), name in zip(tensors, names):
        if any(v >= 2**31 for v in tensor.dim) or any(v * buffers.DTYPE_ITEMSIZE[name] >= 2**40 for v in tensor.stride):
            raise NotImplementedError(f"{owner} exceeds tensor-map dimensions or strides")


def _check_output_shapes(expected_shape, tensors) -> None:
    for role, tensor in tensors:
        if tuple(tensor.dim) != expected_shape:
            raise NotImplementedError(f"frost_conv: {role} shape must be {expected_shape}; got {tuple(tensor.dim)}")


def _check_alignment(image, weight, *, input_bits: int, output_bits: int, input_dtype: str, output_dtype: str) -> None:
    """Check the 16-byte contiguous channel units required by TMA."""
    input_multiple = 128 // input_bits
    output_multiple = 128 // output_bits
    if image.dim[1] % input_multiple:
        raise NotImplementedError(f"frost_conv requires input channels to be a multiple of {input_multiple} for {input_dtype}; got {image.dim[1]}")
    if weight.dim[0] % output_multiple:
        raise NotImplementedError(f"frost_conv requires output channels to be a multiple of {output_multiple} for {output_dtype}; got {weight.dim[0]}")


def _check_channels_last_3d_layout(tensors, *, logical: bool = False) -> None:
    qualifier = "logical " if logical else ""
    for role, tensor in tensors:
        expected_stride = _channels_last_3d_stride(tensor.dim)
        if tuple(tensor.stride) != expected_stride:
            raise NotImplementedError(
                f"frost_conv: {role} must use compact {qualifier}channels-last layout; expected stride {expected_stride}, got {tuple(tensor.stride)}"
            )


def _check_fp32_compute_type(context: GraphContext):
    if context.compute_data_type != cudnn.data_type.FLOAT:
        raise NotImplementedError("frost conv: compute type must be FP32")


def _effective_dtype(tensor, context: GraphContext):
    dt = tensor.get_data_type() if hasattr(tensor, "get_data_type") else tensor.data_type
    if dt is None:
        dt = context.intermediate_data_type if tensor.is_virtual else context.io_data_type
    if dt is not None and type(dt).__module__ == "torch":
        from cudnn.datatypes import _torch_to_cudnn_data_type

        dt = _torch_to_cudnn_data_type(dt)
    return dt


def _check_no_ragged_or_reordering(role: str, tensor) -> None:
    if getattr(tensor, "ragged_offset", None) is not None:
        raise NotImplementedError(f"frost_conv: {role} does not support ragged offsets")
    if getattr(tensor, "reordering_type", None) not in (None, cudnn.tensor_reordering.NONE):
        raise NotImplementedError(f"frost_conv: {role} does not support reordered storage")


def _check_dense_device_tensor(role: str, tensor) -> None:
    if tensor.is_virtual:
        raise NotImplementedError(f"frost_conv: {role} must be a materialized device tensor")
    if tensor.is_pass_by_value or getattr(tensor, "pass_by_value", None) is not None or getattr(tensor, "scalar_type", None) is not None:
        raise NotImplementedError(f"frost_conv: {role} must be a device tensor, not pass-by-value")
    _check_no_ragged_or_reordering(role, tensor)


def _check_dense_scalar(role: str, tensor, context: GraphContext) -> None:
    if tensor.is_virtual:
        raise NotImplementedError(f"frost_conv: {role} must be a materialized pass-by-value scalar")
    if not tensor.is_pass_by_value:
        raise NotImplementedError(f"frost_conv: {role} must be declared pass-by-value")
    _check_no_ragged_or_reordering(role, tensor)
    dim = tuple(int(d) for d in tensor.dim)
    if not (1 <= len(dim) <= 5) or any(d != 1 for d in dim):
        raise NotImplementedError(f"frost_conv: {role} must be a singleton scalar of rank 1..5; got dim {dim}")
    dtype = _effective_dtype(tensor, context)
    if dtype != cudnn.data_type.FLOAT:
        raise NotImplementedError(f"frost_conv: {role} must have FP32 (FLOAT) descriptor dtype; got {dtype}")
    scalar_kind = getattr(tensor, "scalar_type", None)
    embedded = getattr(tensor, "pass_by_value", None)
    if scalar_kind is None:
        if embedded is not None:
            raise NotImplementedError(f"frost_conv: {role} embedded pass-by-value requires an explicit scalar_type")
    elif scalar_kind in (cudnn.scalar_type.RUNTIME_PARAM, cudnn.scalar_type.COMPILE_TIME_CONST):
        if not isinstance(embedded, float):
            raise NotImplementedError(f"frost_conv: {role} requires a float embedded scalar value; got {type(embedded).__name__}")
    else:
        raise NotImplementedError(f"frost_conv: {role} has unsupported scalar_type {scalar_kind}")


def _check_dense_virtual_intermediates(nodes, output, expected_output, context: GraphContext) -> None:
    for fused_node in nodes:
        for tensor in fused_node.outputs.values():
            if tensor.uid == output.uid:
                continue
            if not tensor.is_virtual:
                raise NotImplementedError(f"frost_conv: intermediate tensor {tensor.name or tensor.uid} must be virtual")
            _check_no_ragged_or_reordering(f"intermediate {tensor.name or tensor.uid}", tensor)
            inter_dt = _effective_dtype(tensor, context)
            if inter_dt != cudnn.data_type.FLOAT:
                raise NotImplementedError(
                    "frost_conv requires a FLOAT convolution intermediate for fused pointwise ops because the kernel applies them "
                    f"directly to its FP32 accumulator; got {inter_dt}"
                )
            if tuple(tensor.dim) != expected_output:
                raise NotImplementedError(f"frost_conv: intermediate {tensor.name or tensor.uid} shape must be {expected_output}; got {tuple(tensor.dim)}")
