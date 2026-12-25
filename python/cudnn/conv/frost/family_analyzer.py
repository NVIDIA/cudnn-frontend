# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private 2D convolution facts, separate from upstream dense analysis.

The family hook caches this record for 2D graphs. Dense analysis retains
upstream's independent cache and exception behavior. The accepted suffix is
optional channel bias, full residual, then default ReLU, in that order.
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


def _topology(graph):
    producers, consumers = {}, {}
    for node in graph.nodes:
        for tensor in node.outputs.values():
            if tensor.uid in producers:
                _decline("each tensor requires exactly one producer")
            producers[tensor.uid] = node
        for uid in {tensor.uid for tensor in node.inputs.values()}:
            consumers.setdefault(uid, []).append(node)
    return producers, consumers


def _external(tensor, producers, role):
    if tensor.is_virtual or tensor.uid in producers:
        _decline(f"{role} must be an external non-virtual input")


def _epilogue(graph, conv, current, shape, producers, consumers):
    bias = residual = None
    relu = False
    intermediate_dtypes = []
    visited = {conv}
    while consumers.get(current.uid):
        following = consumers[current.uid]
        if len(following) != 1:
            _decline("intermediate requires exactly one consumer")
        if not current.is_virtual:
            _decline("intermediate must be virtual")
        intermediate_dtypes.append(_tensor(graph, current, "intermediate", dim=shape, storage=False).data_type)
        node = following[0]
        if node in visited:
            _decline("suffix contains a cycle")
        if node.node_type != cudnn.NodeType.POINTWISE or relu:
            _decline("suffix requires optional bias, residual, then ReLU")
        if set(node.outputs) != {"OUT_0"}:
            _decline("suffix requires one pointwise output")
        if (node.compute_data_type or graph.context.compute_data_type) != cudnn.data_type.FLOAT:
            _decline("suffix requires FP32 compute")
        mode = node.params.get("mode")
        if mode in ("add", "bias"):
            if set(node.params) != {"mode"}:
                _decline("addition attributes are unsupported")
            if set(node.inputs) != {"IN_0", "IN_1"} or sum(t.uid == current.uid for t in node.inputs.values()) != 1:
                _decline("addition requires one intermediate operand and one external operand")
            other = next(t for t in node.inputs.values() if t.uid != current.uid)
            _external(other, producers, "suffix auxiliary")
            if tuple(other.dim) == (1, shape[1], 1, 1) and bias is None and residual is None:
                bias = _tensor(graph, other, "bias")
            elif tuple(other.dim) == shape and residual is None:
                residual = _tensor(graph, other, "residual")
            else:
                _decline("suffix requires channel bias before full residual, each at most once")
        elif mode == "relu":
            if set(node.inputs) != {"IN_0"}:
                _decline("ReLU requires one intermediate operand")
            defaults = {"negative_slope": 0.0, "lower_clip": 0.0, "upper_clip": float("inf")}
            if set(node.params) - {"mode", *defaults}:
                _decline("unsupported ReLU attributes")
            if any(node.params.get(name) not in (None, value) for name, value in defaults.items()):
                _decline("ReLU requires default slope and clipping")
            relu = True
        else:
            _decline(f"unsupported suffix mode {mode!r}")
        visited.add(node)
        current = node.outputs["OUT_0"]
    if len(visited) != len(graph.nodes):
        _decline("disconnected nodes are unsupported")
    return current, bias, residual, relu, tuple(intermediate_dtypes)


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
    producers, consumers = _topology(graph)
    for tensor in (x, w):
        _external(tensor, producers, "convolution input")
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
    if (node.compute_data_type or graph.context.compute_data_type) != cudnn.data_type.FLOAT:
        _decline("convolution requires FP32 compute")
    current, bias, residual, relu, intermediate_dtypes = _epilogue(graph, node, current, shape, producers, consumers)
    output = _tensor(graph, current, "output", dim=shape, dtype=image.data_type)
    if current.is_virtual:
        _decline("final output must not be virtual")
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
        intermediate_dtypes,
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
