# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize the small graph envelope served by the Frost convolution engines.

The analyzer deliberately separates graph matching from kernel compilation so
new fusion patterns can be added without growing conditionals in the engine.
Forward convolutions support the fusion patterns described by ``analyze_fprop``;
weight gradients accept a convolution with an optional unary epilogue; data
gradients accept a convolution with an optional unary or binary
activation-backward epilogue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
from cudnn import pygraph, GraphContext, Node, NodeType, Tensor

from .epilogue_contract import SUPPORTED_BACKWARD_EPILOGUES, SUPPORTED_UNARY_EPILOGUES

_DGRAD_EPILOGUES = SUPPORTED_UNARY_EPILOGUES | SUPPORTED_BACKWARD_EPILOGUES


@dataclass(frozen=True)
class BlockScaleData:
    """Extra nodes and scale operands for block-scaled convolution inputs."""

    sfa: Tensor
    sfb: Tensor
    image_dequant_node: Node
    weight_dequant_node: Node
    dequantized_image: Tensor
    dequantized_weight: Tensor


@dataclass(frozen=True)
class OutputQuantizeData:
    """The fused block-scale quantizer used to produce an NVFP4 output."""

    quantize_node: Node
    input: Tensor
    scale: Tensor
    group_offset: Any = None


@dataclass(frozen=True)
class AlphaScaleData:
    """Operand and pointwise node for optional accumulator scaling (alpha * conv)."""

    alpha: Tensor
    scale_node: Node


@dataclass(frozen=True)
class BetaResidualData:
    """Operands and pointwise nodes for optional residual addition (+ [beta *] C)."""

    residual: Tensor  # AKA C/C_input. Typically the input of a few convolution layers before, added to the output to form a residual connection.
    add_node: Node
    beta: Tensor | None = None
    scale_node: Node | None = None


@dataclass(frozen=True)
class FpropGraph:
    """The kernel-relevant tensors and specialization selected from a graph."""

    context: GraphContext  # dtypes
    conv_node: Node
    image: Tensor  # The graph inputs. For nvfp4 inputs, the nvfp4 input tensor without scaling factor. See also block_scale_data.sfa/sfb.
    weight: Tensor
    output: Tensor  # The graph output. For nvfp4 outputs, the nvfp4 tensor without scaling factor. See also output_quantize_data.scale.
    epilogue: str = "identity"
    epilogue_attrs: tuple[tuple[str, float], ...] = ()
    epilogue_node: Optional[Node] = None
    block_scale_data: BlockScaleData | None = None
    output_quantize_data: OutputQuantizeData | None = None
    alpha_scale: AlphaScaleData | None = None
    beta_residual: BetaResidualData | None = None


@dataclass(frozen=True)
class WgradGraph:
    """The materialized X, dY, and dW tensors for a weight-gradient graph."""

    context: GraphContext
    conv_node: Node
    image: Tensor
    loss: Tensor
    weight: Tensor
    epilogue: str = "identity"
    epilogue_attrs: tuple[tuple[str, float], ...] = ()
    epilogue_node: Optional[Node] = None


@dataclass(frozen=True)
class DgradGraph:
    """The materialized dY, W, dX, and optional auxiliary pre-activation tensors for a data-gradient graph."""

    context: GraphContext
    conv_node: Node
    loss: Tensor
    weight: Tensor
    dx: Tensor
    epilogue: str = "identity"
    epilogue_attrs: tuple[tuple[str, float], ...] = ()
    epilogue_node: Optional[Node] = None
    aux: Optional[Tensor] = None


def _match_grad_conv_node(
    graph: pygraph, node_type: NodeType, input_ports: tuple[str, str], output_port: str, owner: str
) -> tuple[Tensor, Tensor, Tensor, Node]:
    """Match the sole gradient convolution and bind its two inputs in port order."""
    convs = [n for n in graph.nodes if n.node_type == node_type]
    if len(convs) != 1:
        raise NotImplementedError(f"{owner} requires one {node_type.name} node")
    node = convs[0]
    if node.inputs.keys() != set(input_ports) or node.outputs.keys() != {output_port}:
        raise NotImplementedError(f"{owner} requires {input_ports[0]}, {input_ports[1]}, and {output_port} ports")
    return node.inputs[input_ports[0]], node.inputs[input_ports[1]], node.outputs[output_port], node


def _match_grad_epilogue(graph: pygraph, conv_output: Tensor, supported: frozenset[str], output_port: str, owner: str) -> Optional[tuple]:
    """Match a layout-preserving unary or activation-backward epilogue."""
    match = _match_pointwise_epilogue_node(graph, conv_output, supported)
    if match is None:
        return None

    mode, attrs, epilogue_node, output = match
    inputs = epilogue_node.inputs
    aux = None
    if mode in SUPPORTED_BACKWARD_EPILOGUES:
        if inputs.keys() != {"IN_0", "IN_1"}:
            raise NotImplementedError(f"{owner} backward epilogue requires two inputs (loss on IN_0 and input on IN_1)")
        if inputs["IN_0"] is not conv_output:
            raise NotImplementedError(f"{owner} backward epilogue requires conv_dgrad output on IN_0 (loss)")
        aux = inputs["IN_1"]
        if aux.is_virtual:
            raise NotImplementedError(f"{owner} backward epilogue requires a materialized pre-activation input tensor")
    elif inputs.keys() != {"IN_0"}:
        raise NotImplementedError(f"{owner} requires a unary epilogue with one input and one output")

    if not conv_output.is_virtual:
        raise NotImplementedError(f"{owner} requires a virtual intermediate before its epilogue")
    if tuple(conv_output.dim) != tuple(output.dim) or tuple(conv_output.stride) != tuple(output.stride):
        raise NotImplementedError(f"{owner} epilogue must preserve {output_port} shape and layout")
    return mode, attrs, epilogue_node, output, aux


def _match_grad_conv(graph: pygraph, node_type: NodeType, input_ports: tuple[str, str], output_port: str, owner: str):
    """Match one gradient convolution and its optional pointwise epilogue."""
    in0, in1, output, conv_node = _match_grad_conv_node(graph, node_type, input_ports, output_port, owner)
    supported = _DGRAD_EPILOGUES if node_type == NodeType.CONV_DGRAD else SUPPORTED_UNARY_EPILOGUES
    mode, attrs, epilogue_node, aux = "identity", (), None, None
    if match := _match_grad_epilogue(graph, output, supported, output_port, owner):
        mode, attrs, epilogue_node, output, aux = match

    if any(n not in (conv_node, epilogue_node) for n in graph.nodes):
        raise NotImplementedError(f"{owner} supports only a single epilogue node")
    if any(t.is_virtual for t in (in0, in1, output)):
        raise NotImplementedError(f"{owner} requires materialized inputs and output")
    return conv_node, in0, in1, output, mode, attrs, epilogue_node, aux


def analyze_wgrad(graph: pygraph) -> WgradGraph:
    """Match one weight-gradient convolution with an optional unary epilogue::

        CONV_WGRAD(image, loss) [-> POINTWISE] -> dW

    No other nodes are accepted. The inputs and final dW must be materialized.
    If present, the epilogue consumes the virtual convolution result on
    ``IN_0`` and preserves its shape and layout.
    """
    node, x, dy, output, mode, attrs, epi, _ = _match_grad_conv(graph, NodeType.CONV_WGRAD, ("image", "loss"), "DW", "frost_conv_wgrad")
    return WgradGraph(graph.context, node, x, dy, output, mode, attrs, epi)


def analyze_dgrad(graph: pygraph) -> DgradGraph:
    """Match one data-gradient convolution with an optional unary epilogue::

        CONV_DGRAD(loss, filter) [-> POINTWISE] -> dX

    A binary activation-backward epilogue may take the place of the unary
    epilogue. It takes the convolution result on ``IN_0`` and the saved
    pre-activation on ``IN_1``::

        CONV_DGRAD(loss, filter) --IN_0--+
                                         +-> DPOINTWISE -> dX
        aux (pre-activation) ------IN_1--+

    No other nodes are accepted. All inputs, including ``aux`` when present,
    and the final dX must be materialized. Either epilogue consumes the
    virtual convolution result and preserves its shape and layout.
    """
    node, dy, w, output, mode, attrs, epi, aux = _match_grad_conv(graph, NodeType.CONV_DGRAD, ("loss", "filter"), "DX", "frost_conv_dgrad")
    return DgradGraph(graph.context, node, dy, w, output, mode, attrs, epi, aux)


def _conv_operands(node: Node) -> tuple[Tensor, Tensor, Tensor]:
    unexpected = set(node.inputs) - {"image", "weight"}
    if unexpected:
        raise NotImplementedError(f"frost_conv: convolution does not support extra operands {tuple(sorted(unexpected))}")
    try:
        return node.inputs["image"], node.inputs["weight"], node.outputs["Y"]
    except KeyError as exc:
        raise NotImplementedError(f"frost_conv: missing convolution port {exc}") from exc


def _dequant_operands(node: Node) -> tuple[Any, Any, Any]:
    unexpected = set(node.inputs) - {"input", "descale"}
    if unexpected:
        raise NotImplementedError(f"frost_conv: block-scale dequantize does not support extra operands {tuple(sorted(unexpected))}")
    try:
        return node.inputs["input"], node.inputs["descale"], node.outputs["OUT_0"]
    except KeyError as exc:
        raise NotImplementedError(f"frost_conv: missing block-scale dequantize port {exc}") from exc


def _match_conv_node(graph: pygraph) -> tuple[Tensor, Tensor, Tensor, Node]:
    """Match the sole forward convolution."""
    conv_nodes = [n for n in graph.nodes if n.node_type == NodeType.CONV_FPROP]
    if len(conv_nodes) != 1:
        raise NotImplementedError(f"frost_conv: expects exactly one convolution node, but got {len(conv_nodes)}")
    conv_node = conv_nodes[0]
    image, weight, output = _conv_operands(conv_node)
    if conv_node.outputs.keys() != {"Y"}:
        raise NotImplementedError("frost_conv: convolution requires a single Y output")
    return image, weight, output, conv_node


def _fprop_edges(graph: pygraph) -> tuple[dict[int, Node], dict[int, Node]]:
    """Index produced tensors by UID. External inputs may feed multiple ports."""
    producers, consumers = {}, {}
    for node in graph.nodes:
        for tensor in node.outputs.values():
            if tensor.uid in producers:
                raise NotImplementedError("frost_conv: multiple producers for one tensor")
            producers[tensor.uid] = node
    for node in graph.nodes:
        for tensor in node.inputs.values():
            if tensor.uid not in producers:
                if tensor.is_virtual:
                    raise NotImplementedError(f"Initial input tensor {tensor.name} must not be virtual")
                continue
            if tensor.uid in consumers:
                raise NotImplementedError(f"frost_conv: intermediate {tensor.name} requires exactly one consuming port")
            consumers[tensor.uid] = node
    return producers, consumers


def _pointwise_mode(node: Node | None) -> str | None:
    return node.params.get("mode") if node is not None and node.node_type == NodeType.POINTWISE else None


def _binary_inputs(node: Node) -> tuple[Tensor, Tensor]:
    if node.inputs.keys() != {"IN_0", "IN_1"} or node.outputs.keys() != {"OUT_0"}:
        raise NotImplementedError("frost_conv: binary pointwise requires IN_0, IN_1 and OUT_0")
    if node.params.keys() != {"mode"}:
        raise NotImplementedError("frost_conv: binary pointwise only supports the mode attribute")
    return node.inputs["IN_0"], node.inputs["IN_1"]


def _require_external_scalar(tensor: Tensor, producers: dict[int, Node], role: str) -> None:
    if tensor.uid in producers or not tensor.is_pass_by_value or not tensor.dim or any(d != 1 for d in tensor.dim):
        raise NotImplementedError(f"frost_conv: {role} requires an external pass-by-value scalar")


def _match_alpha_scale(current: Tensor, producers: dict[int, Node], consumers: dict[int, Node]) -> tuple[Tensor, AlphaScaleData | None]:
    """Match an optional accumulator multiplier (alpha * conv)."""
    scale = consumers.get(current.uid)
    if _pointwise_mode(scale) not in ("mul", "scale"):
        return current, None
    left, right = _binary_inputs(scale)
    alpha = right if left.uid == current.uid else left
    _require_external_scalar(alpha, producers, "alpha")
    return scale.outputs["OUT_0"], AlphaScaleData(alpha=alpha, scale_node=scale)


def _match_beta_residual(current: Tensor, producers: dict[int, Node], consumers: dict[int, Node]) -> tuple[Tensor, BetaResidualData | None]:
    """Match an optional residual addition (+ [beta *] C)."""
    add = consumers.get(current.uid)
    if _pointwise_mode(add) != "add":
        return current, None
    left, right = _binary_inputs(add)
    residual = right if left.uid == current.uid else left
    beta = None
    source_scale = producers.get(residual.uid)
    if source_scale is not None:
        if _pointwise_mode(source_scale) not in ("mul", "scale"):
            raise NotImplementedError("frost_conv: only scaling may precede the residual addition")
        left, right = _binary_inputs(source_scale)
        beta, residual = (left, right) if left.is_pass_by_value else (right, left)
        _require_external_scalar(beta, producers, "beta")
    if residual.uid in producers or residual.is_pass_by_value:
        raise NotImplementedError("frost_conv: residual requires an external device tensor")
    return add.outputs["OUT_0"], BetaResidualData(residual=residual, add_node=add, beta=beta, scale_node=source_scale)


def _match_block_scale_dequantize(graph: pygraph, output_tensor: Tensor) -> Optional[tuple]:
    """Match an optional BLOCK_SCALE_DEQUANTIZE type node whose output is output_tensor. Returns None if not found."""
    block_scale_dequantize_nodes = [n for n in graph.nodes if n.node_type == NodeType.BLOCK_SCALE_DEQUANTIZE and output_tensor in n.outputs.values()]
    if len(block_scale_dequantize_nodes) == 0:
        return None
    elif len(block_scale_dequantize_nodes) > 1:
        raise NotImplementedError(
            f"frost_conv: expects exactly one block-scale dequantize node for tensor {output_tensor.name}, but got {len(block_scale_dequantize_nodes)}"
        )

    block_scale_dequantize_node = block_scale_dequantize_nodes[0]
    input, scaling_factor, _ = _dequant_operands(block_scale_dequantize_node)
    return input, scaling_factor, block_scale_dequantize_node


def _match_pointwise_epilogue_node(graph: pygraph, tensor: Tensor, supported_epilogues=SUPPORTED_UNARY_EPILOGUES) -> Optional[tuple]:
    """Match an optional POINTWISE type epilogue node after a tensor."""
    epilogue_nodes = [n for n in graph.nodes if n.node_type == NodeType.POINTWISE and tensor in n.inputs.values()]
    if len(epilogue_nodes) == 0:
        return None
    elif len(epilogue_nodes) > 1:
        raise NotImplementedError(f"frost_conv: expects exactly one epilogue node for tensor {tensor.name}, but got {len(epilogue_nodes)}")

    epilogue_node = epilogue_nodes[0]
    if len(epilogue_node.outputs) != 1:
        raise NotImplementedError("frost_conv: epilogue node must have exactly one output")
    epilogue = epilogue_node.params.get("mode")
    if epilogue not in supported_epilogues:
        supported = ", ".join(sorted(supported_epilogues))
        raise NotImplementedError(f"frost_conv: unsupported epilogue {epilogue!r}; supported modes: {supported}")

    scalar_attrs = {name: value for name, value in epilogue_node.params.items() if name != "mode" and value is not None}
    try:
        epilogue_attrs = tuple(sorted((name, float(value)) for name, value in scalar_attrs.items()))
    except (TypeError, ValueError) as exc:
        raise NotImplementedError(f"frost_conv: epilogue {epilogue!r} attributes must be numeric") from exc

    epilogue_output = next(iter(epilogue_node.outputs.values()))
    return epilogue, epilogue_attrs, epilogue_node, epilogue_output


def _match_block_scale_quantize(graph: pygraph, tensor: Tensor) -> Optional[tuple]:
    """Match an optional BLOCK_SCALE_QUANTIZE type node after a tensor. Returns None if not found."""
    block_scale_quantize = [n for n in graph.nodes if n.node_type == NodeType.BLOCK_SCALE_QUANTIZE and tensor in n.inputs.values()]
    if len(block_scale_quantize) == 0:
        return None
    elif len(block_scale_quantize) > 1:
        raise NotImplementedError(f"frost_conv: expects exactly one block quantize node for tensor {tensor.name}, but got {len(block_scale_quantize)}")

    block_scale_quantize_node = block_scale_quantize[0]

    unexpected = set(block_scale_quantize_node.inputs) - {"input", "group_offset"}
    if unexpected:
        raise NotImplementedError(f"frost_conv: block-scale quantize does not support extra operands {tuple(sorted(unexpected))}")

    try:
        graph_output = block_scale_quantize_node.outputs["Y"]
        scale = block_scale_quantize_node.outputs["scale"]
    except KeyError as exc:
        raise NotImplementedError(f"frost_conv: missing block-scale quantize output port {exc}") from exc

    output_quantize_data = OutputQuantizeData(
        quantize_node=block_scale_quantize_node,
        input=block_scale_quantize_node.inputs.get("input"),
        scale=scale,
        group_offset=block_scale_quantize_node.inputs.get("group_offset"),
    )
    return output_quantize_data, graph_output


def analyze_fprop(graph: pygraph) -> FpropGraph:
    """Describe a structurally supported Frost convolution graph.

    Dense rank-5 convolutions accept optional pointwise scaling and residual
    addition before a supported unary epilogue::

        CONV_FPROP(image, weight) [* alpha] [+ (residual [* beta])] [-> UNARY] -> output

    Both multiplication spellings (mul and scale) and either binary operand
    order are accepted. Only the block-scaled plan can emit quantized output.
    Block-scaled inputs must use direct dequantization together::

        BLOCK_SCALE_DEQUANTIZE(A, SFA) --+
                                          +-> CONV_FPROP [-> POINTWISE] [-> BLOCK_SCALE_QUANTIZE] -> output
        BLOCK_SCALE_DEQUANTIZE(B, SFB) --+

    Each intermediate must be virtual with a single consuming port. External
    inputs and final outputs (including a quantizer's scale) must be materialized.

    This function checks topology and fusion structure only. Device, dtype,
    shape, stride, scale layout, block size, and the narrower executable
    epilogue contract are validated later by ``FrostConvFpropEngine.check_support``.

    Raises:
        NotImplementedError: If the graph does not match one of these forms.
    """
    image, weight, conv_output, conv_node = _match_conv_node(graph)
    producers, consumers = _fprop_edges(graph)
    matched_nodes: set[Node] = {conv_node}
    graph_output: Tensor = conv_output

    # Either both inputs are nvfp4, or neither of them are.
    block_scale_data: Optional[BlockScaleData] = None
    image_block_scale = _match_block_scale_dequantize(graph, image)
    weight_block_scale = _match_block_scale_dequantize(graph, weight)
    if image_block_scale or weight_block_scale:
        if not image_block_scale or not weight_block_scale:
            raise NotImplementedError("frost_conv: It is not supported for now that only one of image or weight is nvfp4.")

        quantized_image, sf_image, image_dequant_node = image_block_scale
        quantized_weight, sf_weight, weight_dequant_node = weight_block_scale
        block_scale_data = BlockScaleData(
            sfa=sf_image,
            sfb=sf_weight,
            image_dequant_node=image_dequant_node,
            weight_dequant_node=weight_dequant_node,
            dequantized_image=image,
            dequantized_weight=weight,
        )
        matched_nodes.add(image_dequant_node)
        matched_nodes.add(weight_dequant_node)
        image, weight = quantized_image, quantized_weight

    alpha_scale: Optional[AlphaScaleData] = None
    beta_residual: Optional[BetaResidualData] = None
    if block_scale_data is None and len(image.dim) == 5:
        graph_output, alpha_scale = _match_alpha_scale(graph_output, producers, consumers)
        if alpha_scale is not None:
            matched_nodes.add(alpha_scale.scale_node)
        graph_output, beta_residual = _match_beta_residual(graph_output, producers, consumers)
        if beta_residual is not None:
            matched_nodes.add(beta_residual.add_node)
            if beta_residual.scale_node is not None:
                matched_nodes.add(beta_residual.scale_node)

    epilogue, epilogue_attrs, epilogue_node = "identity", tuple(), None
    if match := _match_pointwise_epilogue_node(graph, graph_output):
        epilogue, epilogue_attrs, epilogue_node, graph_output = match
        if epilogue_node.inputs.keys() != {"IN_0"} or epilogue_node.outputs.keys() != {"OUT_0"}:
            raise NotImplementedError("frost_conv: unary epilogue requires IN_0 and OUT_0")
        matched_nodes.add(epilogue_node)

    output_quantize_data: Optional[OutputQuantizeData] = None
    if match := _match_block_scale_quantize(graph, graph_output):
        if alpha_scale is not None or beta_residual is not None:
            raise NotImplementedError("frost_conv: scaling and residual addition do not support block-scale quantization")
        output_quantize_data, graph_output = match
        matched_nodes.add(output_quantize_data.quantize_node)

    # Reject extra nodes that are not matched before.
    extra_nodes = [n for n in graph.nodes if n not in matched_nodes]
    if extra_nodes:
        raise NotImplementedError(f"Unrecognized node {extra_nodes}")

    # Duplicate names are legal and disappear from the graph's name index.
    final_uids = {graph_output.uid}
    if output_quantize_data is not None:
        final_uids.add(output_quantize_data.scale.uid)
    for node in matched_nodes:
        for tensor in node.outputs.values():
            if tensor.uid in final_uids:
                if tensor.is_virtual or tensor.uid in consumers:
                    raise NotImplementedError(f"Final output tensor {tensor.name} must be materialized and unconsumed")
            elif not tensor.is_virtual or tensor.uid not in consumers:
                raise NotImplementedError(f"Intermediate tensor {tensor.name} must be virtual and consumed exactly once")

    return FpropGraph(
        context=graph.context,
        conv_node=conv_node,
        image=image,
        weight=weight,
        output=graph_output,
        epilogue=epilogue,
        epilogue_attrs=epilogue_attrs,
        epilogue_node=epilogue_node,
        block_scale_data=block_scale_data,
        output_quantize_data=output_quantize_data,
        alpha_scale=alpha_scale,
        beta_residual=beta_residual,
    )


__all__ = [
    "AlphaScaleData",
    "BetaResidualData",
    "BlockScaleData",
    "DgradGraph",
    "FpropGraph",
    "OutputQuantizeData",
    "SUPPORTED_BACKWARD_EPILOGUES",
    "SUPPORTED_UNARY_EPILOGUES",
    "WgradGraph",
    "analyze_dgrad",
    "analyze_fprop",
    "analyze_wgrad",
]
