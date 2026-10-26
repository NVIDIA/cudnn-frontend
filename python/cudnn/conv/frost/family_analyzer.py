# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private 2D convolution facts, separate from upstream dense analysis.

The family hook caches this record for 2D graphs. Dense analysis retains
upstream's independent cache and exception behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from math import prod
from operator import index
from typing import Any

import cudnn


_LOG = logging.getLogger("cudnn.conv.frost.family_analyzer")


@dataclass(frozen=True)
class TensorFacts:
    uid: int
    name: str
    dim: tuple[int, ...]
    stride: tuple[int, ...]
    data_type: Any


@dataclass(frozen=True)
class Conv2dFacts:
    image: TensorFacts
    weight: TensorFacts
    output: TensorFacts
    bias: TensorFacts | None
    residual: TensorFacts | None
    relu: bool
    groups: int
    depthwise: bool
    channel_multiplier: int | None
    pre_padding: tuple[int, int]
    post_padding: tuple[int, int]
    stride: tuple[int, int]
    dilation: tuple[int, int]
    convolution_mode: Any
    intermediate_dtypes: tuple[Any, ...]
    device_cc: tuple[int, int] | None

    @property
    def bindings(self):
        """Live operands in a stable order; no virtual intermediate is bound."""
        return (self.image, self.weight, *(t for t in (self.bias, self.residual) if t is not None), self.output)


@dataclass(frozen=True)
class Conv2dAnalysis:
    conv2d: Conv2dFacts | None
    reason: str | None
    backend_layout_finalized: bool = False

    def require_2d(self) -> Conv2dFacts:
        if self.conv2d is None:
            raise NotImplementedError(self.reason)
        return self.conv2d


def _decline(message):
    raise NotImplementedError(f"frost_conv 2D: {message}")


def _integers(value, name, *, positive=True):
    try:
        result = tuple(index(v) for v in value)
    except (TypeError, ValueError):
        _decline(f"{name} must contain integers; got {value!r}")
    if any(v < (1 if positive else 0) for v in result):
        _decline(f"{name} must be {'positive' if positive else 'nonnegative'}; got {result}")
    return result


def _channels_last(dim):
    n, c, h, w = dim
    return (h * w * c, 1, w * c, c)


def _dtype(graph, tensor):
    return tensor.get_data_type() or (graph.context.intermediate_data_type if tensor.is_virtual else graph.context.io_data_type)


def _tensor(graph, tensor, role, *, dim=None, dtype=None, storage=True):
    shape = _integers(tensor.dim, f"{role} shape")
    if len(shape) != 4:
        _decline(f"{role} requires rank-4; got {shape}")
    if dim is not None and shape != dim:
        _decline(f"{role} shape must be {dim}; got {shape}")
    strides = tuple(tensor.stride)
    if storage:
        strides = _integers(strides, f"{role} strides", positive=False)
        # Singleton axes address no additional elements. Their strides may be
        # arbitrary, including zero, without changing the compact layout.
        if len(strides) != 4 or any(size > 1 and actual != expected for size, actual, expected in zip(shape, strides, _channels_last(shape))):
            _decline(f"{role} requires compact channels-last strides; got {strides} for {shape}")
    if prod(shape) >= 2**31:
        _decline(f"{role} exceeds safe 32-bit indexing")
    if getattr(tensor.reordering_type, "name", None) not in (None, "NONE"):
        _decline(f"{role} reordering is unsupported")
    if tensor.is_pass_by_value:
        _decline(f"{role} pass-by-value is unsupported")
    if tensor.ragged_offset is not None:
        _decline(f"{role} ragged offsets are unsupported")
    actual_dtype = _dtype(graph, tensor)
    if dtype is not None and actual_dtype != dtype:
        _decline(f"{role} dtype must be {dtype}; got {actual_dtype}")
    return TensorFacts(tensor.uid, tensor.name, shape, strides, actual_dtype)


def _param(node, name, default, *, positive=True):
    value = node.params.get(name)
    result = _integers(default if value is None else value, name, positive=positive)
    if len(result) != 2:
        _decline(f"{name} requires two spatial values; got {result}")
    return result


def _analyze_2d(graph):
    convs = [node for node in graph.nodes if node.node_type == cudnn.NodeType.CONV_FPROP]
    if len(convs) != 1:
        _decline(f"requires exactly one conv_fprop; got {len(convs)}")
    node = convs[0]
    if set(node.inputs) != {"image", "weight"} or set(node.outputs) != {"Y"}:
        _decline("unrecognized convolution operands")
    unknown = set(node.params) - {"padding", "pre_padding", "post_padding", "stride", "dilation", "convolution_mode"}
    if unknown:
        _decline(f"unrecognized convolution attributes {sorted(unknown)}")
    x, w, current = node.inputs["image"], node.inputs["weight"], node.outputs["Y"]
    image, weight = _tensor(graph, x, "image"), _tensor(graph, w, "weight")
    if image.data_type not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16) or weight.data_type != image.data_type:
        _decline("image and weight require matching fp16/bf16 dtypes")
    if image.dim[1] % weight.dim[1]:
        _decline("input channels must be divisible by filter channels per group")
    groups = image.dim[1] // weight.dim[1]
    if weight.dim[0] % groups:
        _decline("output channels must be divisible by groups")
    padding = _param(node, "padding", (0, 0), positive=False)
    pre = _param(node, "pre_padding", padding, positive=False)
    post = _param(node, "post_padding", padding, positive=False)
    if node.params.get("padding") is not None and (pre != padding or post != padding):
        _decline("padding aliases conflict with pre_padding/post_padding")
    stride = _param(node, "stride", (1, 1))
    dilation = _param(node, "dilation", (1, 1))
    modes = cudnn._pybind_module.convolution_mode
    mode = node.params.get("convolution_mode")
    mode = modes.CROSS_CORRELATION if mode is None else mode
    if mode not in (modes.CROSS_CORRELATION, modes.CONVOLUTION):
        _decline(f"unsupported convolution mode {mode!r}")
    shape = (
        image.dim[0],
        weight.dim[0],
        *((image.dim[i + 2] + pre[i] + post[i] - dilation[i] * (weight.dim[i + 2] - 1) - 1) // stride[i] + 1 for i in range(2)),
    )
    if min(shape) <= 0:
        _decline(f"invalid output shape {shape}")
    matched, produced, precisions = [node], [current], []
    bias = residual = None
    relu = False
    ambiguous_residual = False
    stage = 0
    while True:
        consumers = [n for n in graph.nodes if any(t is current for t in n.inputs.values())]
        if not consumers:
            break
        if len(consumers) != 1:
            _decline("intermediate must have exactly one consumer")
        next_node = consumers[0]
        if next_node in matched:
            _decline("cyclic graph")
        if next_node.node_type != cudnn.NodeType.POINTWISE or set(next_node.outputs) != {"OUT_0"}:
            _decline("unrecognized suffix node")
        params = next_node.params
        if params.get("mode") in ("add", "bias") and set(next_node.inputs) == {"IN_0", "IN_1"} and set(params) == {"mode"}:
            other = [t for t in next_node.inputs.values() if t is not current]
            if len(other) != 1:
                _decline("add requires an independent bias or residual input")
            operand = other[0]
            operand_shape = tuple(operand.dim)
            broadcast_shape = (1, shape[1], 1, 1)
            exact_output = operand_shape == shape
            explicit_bias = params["mode"] == "bias"
            if explicit_bias and next_node.inputs["IN_0"] is not current:
                _decline("bias requires the convolution suffix as its input")
            # Full output geometry takes precedence over the broad channel
            # broadcast pattern, including N=H=1 convolutions with W>1.
            # Keep malformed broadcast operands on the bias diagnostic path.
            is_bias = explicit_bias or not exact_output and len(operand_shape) == 4 and operand_shape[0] == 1 and operand_shape[2] == 1
            if is_bias:
                if stage >= 1:
                    _decline("bias/residual/ReLU operation order is unsupported")
                if operand_shape != broadcast_shape:
                    _decline("bias requires channel-broadcast geometry (1, K, 1, 1)")
                bias = _tensor(graph, operand, "bias", dtype=image.data_type)
                stage = 1
            else:
                # For (1,K,1,1) output, add operands cannot distinguish bias
                # from residual. One add is a residual; two are canonically
                # first bias, then residual. Relabel only: retain graph order
                # and every intermediate precision/rounding boundary.
                if stage == 2 and ambiguous_residual and operand_shape == shape == broadcast_shape:
                    bias, residual = residual, None
                    stage = 1
                ambiguous_residual = stage == 0 and exact_output and shape == broadcast_shape
                if stage >= 2:
                    _decline("bias/residual/ReLU operation order is unsupported")
                residual = _tensor(graph, operand, "residual", dim=shape, dtype=image.data_type)
                stage = 2
        elif params.get("mode") == "relu" and set(next_node.inputs) == {"IN_0"}:
            if stage >= 3:
                _decline("bias/residual/ReLU operation order is unsupported")
            if any(value is not None for key, value in params.items() if key != "mode"):
                _decline("only unmodified ReLU is supported")
            relu = True
            stage = 3
        else:
            _decline("unrecognized suffix; expected bias, residual, ReLU in order")
        if not current.is_virtual:
            _decline("intermediate tensors must remain virtual")
        desc = _tensor(graph, current, "intermediate", dim=shape, storage=False)
        if desc.data_type not in (cudnn.data_type.FLOAT, image.data_type):
            _decline(f"unsupported intermediate precision {desc.data_type}")
        precisions.append(desc.data_type)
        current = next_node.outputs["OUT_0"]
        produced.append(current)
        matched.append(next_node)
    if len(matched) != len(graph.nodes):
        _decline("unrecognized or disconnected nodes")
    for operation in matched:
        if (operation.compute_data_type or graph.context.compute_data_type) != cudnn.data_type.FLOAT:
            _decline("all operations require FP32 compute")
    output = _tensor(graph, current, "output", dim=shape, dtype=image.data_type)
    if current.is_virtual:
        _decline("final output must not be virtual")
    external = [x, w]
    for operation in matched[1:]:
        external.extend(t for t in operation.inputs.values() if all(t is not p for p in produced))
    for t in external:
        if t.is_virtual:
            _decline(f"input {t.name!r} must not be virtual")
        if any(t is p for p in produced):
            _decline("convolution operands must be external inputs")
    from cudnn.frost import device

    handle = graph._handle
    ordinal = handle.device.ordinal if hasattr(handle, "device") else device.current_device()
    device_cc = device.compute_capability(ordinal)
    depthwise = groups > 1 and groups == image.dim[1]
    return Conv2dFacts(
        image,
        weight,
        output,
        bias,
        residual,
        relu,
        groups,
        depthwise,
        weight.dim[0] // groups if depthwise else None,
        pre,
        post,
        stride,
        dilation,
        mode,
        tuple(precisions),
        device_cc,
    )


def analyze(graph) -> Conv2dAnalysis:
    try:
        return Conv2dAnalysis(_analyze_2d(graph), None, graph._cpp_bog_done)
    except NotImplementedError as exc:
        return Conv2dAnalysis(None, str(exc), graph._cpp_bog_done)
    except Exception as exc:  # noqa: BLE001 — retain diagnostics, not traceback/graph cycles
        _LOG.warning("convolution reader %s failed: %s", _analyze_2d.__name__, exc, exc_info=True)
        return Conv2dAnalysis(None, f"{_analyze_2d.__name__} failed: {type(exc).__name__}: {exc}", graph._cpp_bog_done)
