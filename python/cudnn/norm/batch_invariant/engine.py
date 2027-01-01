# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph engine for RMSNorm forward graphs that request the ``BATCH_INVARIANT`` numerical note.

The graph's X may be the output of a pointwise add of two tensors of its shape and dtype (a residual add,
``h = x + residual`` followed by ``rmsnorm(h)``). The engine then reads both addends, writes their sum, rounded to the
dtype of X, and normalizes the sum as stored: Y and the inverse RMS are those of the same graph without the add over
the written sum. When the sum is virtual, in FP32, and a pointwise ``identity`` of it is a graph output of X's dtype,
the engine normalizes the FP32 sum and writes it rounded through the identity's output instead.

Y may be quantized (``_spec`` states the arithmetic): a pointwise ``mul`` or ``div`` of Y by a one-element FP32 device
tensor (or a ``mul`` by the pointwise ``reciprocal`` of one) whose output Q is FP8_E4M3 or FP8_E5M2, a Y declared FP8
itself, or a ``block_scale_quantize`` of Y along its last axis to NVFP4 (blocks of 16 or 32, FP4_E2M1 codes, FP8_E4M3
scales, with an optional one-element FP32 ``global_scale`` input), MXFP4 or MXFP8 (blocks of 32, FP4_E2M1 or FP8_E4M3
codes, FP8_E8M0 scales), with its scale bytes linear or in the F8_128x4 layout, padding zeroed, or 1x128 FP8 (blocks of
128, FP8_E4M3 codes, FLOAT scales), with its scales by row, or by column at a column stride of the row count rounded up
to 4, padding zeroed. Two ``block_scale_quantize`` nodes of Y that differ only in the layout of their scale bytes, one
F8_128x4 and one linear, of which one writes its codes, write the codes once and the scale bytes in both layouts. Q is
then written in place of Y, which is also written when it is a graph output; Y is rounded to its declared dtype (for a
virtual Y, the graph's intermediate dtype) before it is quantized. A virtual quantized Y may also be stored by a
pointwise ``identity`` whose output is FP32, FP16 or BF16: the kernel writes that output, Y converted to its dtype,
under the rules of Y.

The scale may be zero-centered: a pointwise add of the weight and a one-element pass-by-value scalar of value 1 (a
``tensor_scalar``, or a host FP32 tensor bound at execute; every execute checks the value of a ``RUNTIME_PARAM`` or a
host tensor), in either operand order, whose virtual output of dtype FP32, FP16 or BF16 is the rmsnorm scale. The engine then reads the weight and scales by its
sum with 1, rounded to that dtype (``_spec``), under every epilogue above.

With the rmsnorm node's ``enable_pdl`` the kernel launches with programmatic dependent launch: it may start while
the preceding kernel on the stream finishes, waits for that kernel's writes before it reads an operand, and lets the
next kernel start once its rows are written. The bits are those of the same graph without it. Under
``CUDNN_FRONTEND_DISABLE_PDL=1`` (``cudnn.frost.pdl``), read when the plan is built, it launches plainly.

An output may overwrite an input in place: Y or the sum may be bound to the buffer of X or of the residual when it
covers the same rows at the same strides with elements of the same size, such as the sum over the residual and Y over
X. Any other overlap of an output with an operand is rejected.

The rows of every operand lie at one row stride, or at a token stride and a head stride: the row axes of a
``[tokens, heads, hidden]`` view, such as the per-head queries or keys sliced from a fused QKV projection, collapse to
two strides. The number of heads is compiled into the kernel.

A graph built with ``is_override_shape_enabled`` runs any token count through execute-time shape overrides of X, Y
and the inverse RMS; the normalized axes and the heads stay as declared. Each execute picks the placement for its own
row count. Such a plan compiles every placement the heuristic can pick for the class when it is built, so execute
does not compile. A graph built without the flag rejects overrides.

The kernel reads and writes rows one granule of the class at a time, so the row strides of the row operands must be
whole granules (checked when the plan is built, and for overridden strides at execute) and the row operands and the
scale must be aligned to their granule accesses (checked at execute).

An ordered execute (``tensor_uids``) whose geometry the plan has executed launches from the native binder
(``pygraph/norm_bi_binding.cpp``), which makes every check on the buffers that the Python execute makes; any other
execute, and any whose buffers fail a check, runs the Python execute, which records each geometry it launches.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from math import prod
from typing import Dict, Optional

from cudnn import behavior_note, data_type, numerical_note, scalar_type, tensor_reordering
from cudnn._device import pointer_device
from cudnn.datatypes import _dlpack_code_bits
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import device as devices
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state

from cudnn.quantize.batch_invariant.layout import sf_numel

from ._heuristic import Part
from ._spec import ELEMENT_BYTES, FP8_1X128, RECIPES, SCALE_COLUMN_ALIGN, QuantEpilogue, class_for

_DTYPES = {data_type.BFLOAT16: "bf16", data_type.HALF: "fp16", data_type.FLOAT: "fp32"}
_FP8 = {data_type.FP8_E4M3: "e4m3", data_type.FP8_E5M2: "e5m2"}
_ARCHS = ((10, 0), (10, 3), (10, 7))
NAME = "batch_invariant_rmsnorm"
#: The buffers the native binder checks and passes, in its Role order (pygraph/norm_bi_binding.cpp).
_BINDER_ROLES = ("X", "scale", "Y", "residual", "sum", "Q", "quantization scale", "scale bytes", "linear scale bytes", "inverse RMS")


def _native_module():
    import cudnn

    return cudnn._pybind_module


#: Row operands the kernel reads and writes, by the name its messages use: X (with a residual add, the add's first
#: operand) and the residual (its second), Y, the sum (the add's output) and Q (the quantized Y).
READS = ("X", "residual")
WRITES = ("Y", "sum", "Q")


@dataclass(frozen=True)
class RowLayout:
    """Where the rows of X or Y lie: ``tokens * heads`` rows, row ``r`` starting at element
    ``(r // heads) * token_stride + (r % heads) * head_stride``. With one head the head stride is unused."""

    tokens: int
    heads: int
    token_stride: int
    head_stride: int

    @property
    def rows(self) -> int:
        return self.tokens * self.heads

    def span(self, hidden: int) -> int:
        """Elements from the start of the first row to the end of the last."""
        return (self.tokens - 1) * self.token_stride + (self.heads - 1) * self.head_stride + hidden

    def with_heads(self, heads: int) -> Optional["RowLayout"]:
        """The same rows cut into ``heads`` rows per token, if they can be: rows at one stride ``s`` (or the heads of a
        single token) lie at token stride ``heads * s`` and head stride ``s``."""
        if heads == self.heads:
            return self
        flat = RowLayout(self.heads, 1, self.head_stride, self.head_stride) if self.tokens == 1 else self
        if flat.heads != 1 or flat.rows % heads:
            return None
        return RowLayout(flat.rows // heads, heads, flat.token_stride * heads, flat.token_stride)


@dataclass(frozen=True)
class _RmsNorm:
    """The graph's RMSNorm forward, flattened to rows of ``hidden`` elements.

    ``operands`` maps each row operand (``READS`` and ``WRITES``; the residual and the sum only with a residual add, Q
    only with a quantized Y, and Y unless it is virtual) to its tensor, and ``layouts`` to its rows, all cut into the
    same heads. ``out_dtype`` is the dtype of Y; ``quant`` the encoding of Q, whose FP32 scale tensor is ``factor``,
    and ``sf`` the tensor of the scale bytes of a block-scaled Q, laid out as ``sf_layout``. ``pdl`` launches the kernel
    with programmatic dependent launch. ``fp32_sum`` normalizes the FP32 sum of the residual add, which
    ``operands["sum"]`` stores rounded. ``sf_linear`` is the tensor of the scale bytes in the linear layout when the
    graph writes both layouts. The row operand Y of a quantized graph is Y itself or, with ``copy_dtype``, the output of
    an identity of the virtual Y in that dtype. With ``zero_centered``, a dtype tag, ``scale`` is the weight ``w`` of a
    scale ``1 + w`` rounded to that dtype, and ``one`` the scalar the graph adds to it when an execute may set it (a
    ``RUNTIME_PARAM`` or a host tensor; a ``COMPILE_TIME_CONST`` is 1).
    """

    operands: Dict[str, object]
    layouts: Dict[str, RowLayout]
    scale: object
    eps: object
    rstd: Optional[object]
    hidden: int
    stat_ld: int
    in_dtype: str
    w_dtype: str
    out_dtype: str
    vector: int
    quant: Optional[QuantEpilogue] = None
    factor: Optional[object] = None
    sf: Optional[object] = None
    sf_layout: str = ""
    pdl: bool = False
    fp32_sum: bool = False
    sf_linear: Optional[object] = None
    copy_dtype: str = ""
    zero_centered: str = ""
    one: Optional[object] = None

    @property
    def residual(self) -> bool:
        return "residual" in self.operands

    @property
    def store_y(self) -> bool:
        return "Y" in self.operands

    @property
    def y_dtype(self) -> str:
        """The dtype the kernel stores Y in: ``out_dtype``, or that of the identity that copies a quantized Y."""
        return self.copy_dtype or self.out_dtype

    @property
    def rows(self) -> int:
        return self.layouts["X"].rows

    @property
    def heads(self) -> int:
        return self.layouts["X"].heads


def _row_layout(dims, strides, hidden, what) -> RowLayout:
    """The rows of a tensor whose trailing ``hidden`` elements are one packed row: its row axes must collapse to one
    stride, or to a token stride and a head stride. A leading axis of one token whose stride does not continue the
    rows after it is a token axis, so a QK view declared for one token keeps its heads."""
    dims, strides = tuple(dims), tuple(strides)
    layout = f"{what} (dims {list(dims)}, strides {list(strides)})"
    tail, inner = 1, 1
    k = len(dims)
    while k > 0 and tail < hidden:
        k -= 1
        if dims[k] != 1:
            if strides[k] != inner:
                raise NotImplementedError(f"{NAME} requires the normalized axes of {layout} to be packed")
            inner *= dims[k]
        tail *= dims[k]
    if tail != hidden:
        raise NotImplementedError(f"{NAME} requires the normalized axes of {layout} to form its trailing dimensions")
    outer = [(d, s) for d, s in zip(dims[:k], strides[:k]) if d != 1]
    if not outer:
        return RowLayout(1, 1, hidden, hidden)
    # Adjacent row axes collapse where the outer one steps over the inner one; the rest split tokens from heads.
    splits = [i for i in range(1, len(outer)) if outer[i - 1][1] != outer[i][1] * outer[i][0]]
    if len(splits) > 1:
        raise NotImplementedError(f"{NAME} requires the row axes of {layout} to collapse to one stride, or to a token stride and a head stride")
    if not splits:
        rows, stride = prod(d for d, _ in outer), outer[-1][1]
        if k > 1 and dims[0] == 1 and strides[0] != rows * stride:
            return RowLayout(1, rows, strides[0], stride)
        return RowLayout(rows, 1, stride, stride)
    tokens, heads = outer[: splits[0]], outer[splits[0] :]
    return RowLayout(prod(d for d, _ in tokens), prod(d for d, _ in heads), tokens[-1][1], heads[-1][1])


def _match(graph) -> _RmsNorm:
    from cudnn.norm import graph_analyzer as ga
    from cudnn.norm.config_sm100 import NormVariant

    facts = ga.analyze(graph)
    if facts is None or facts.invalid:
        raise NotImplementedError(f"{NAME} requires a single RMSNorm forward node" + (f": {facts.invalid}" if facts is not None and facts.invalid else ""))
    if facts.variant != NormVariant.RMS_NORM or facts.phase != "fprop":
        raise NotImplementedError(f"{NAME} serves RMSNorm forward only")
    if facts.compute_dtype not in (None, data_type.FLOAT):
        raise NotImplementedError(f"{NAME} computes in FP32")
    if facts.adaptive:
        raise NotImplementedError(f"{NAME} requires a per-channel scale, not an adaptive one")
    if facts.bias_t is not None:
        raise NotImplementedError(f"{NAME} does not support a bias")
    if facts.scale_t is None:
        raise NotImplementedError(f"{NAME} requires a scale")
    if any(facts.scale_t is t for node in graph.nodes for t in node.outputs.values()):
        # An output of the graph bound as the scale overlaps it at every execute, which rejects the binding.
        raise NotImplementedError(f"{NAME} requires the scale to be an input of the graph, not a tensor one of its nodes writes")
    eps = facts.eps_t
    # A graph constant (``tensor_scalar``) has no buffer in the variant pack to read the value from.
    if eps is None or not eps.is_pass_by_value or eps.pass_by_value is not None or _DTYPES.get(eps.get_data_type()) != "fp32":
        raise NotImplementedError(f"{NAME} requires a pass-by-value FP32 epsilon bound at execute")
    reason = ga.rowwise_axes_mismatch(facts) or ga.quantize_coverage_mismatch(facts)
    if reason:
        raise NotImplementedError(f"{NAME}: {reason}")
    zero_centered = _match_zero_centered(facts)
    operands = {"X": facts.x_t, "Y": facts.y_t}
    fp32_sum = facts.x_addends != () and _match_residual_add(facts, operands)
    quantized = _match_quantization(facts, operands)
    scale = facts.scale_t
    for what, tensor in (*operands.items(), ("scale", scale)):
        _require_dense(tensor, what)
        if what != "Q" and tensor.get_data_type() not in _DTYPES:
            raise NotImplementedError(f"{NAME} requires FP32, FP16 or BF16 {what}")
    hidden = 1
    for d in facts.normalized_shape:
        hidden *= int(d)
    layouts = {what: _row_layout(t.get_dim(), t.get_stride(), hidden, what) for what, t in operands.items()}
    _row_layout(scale.get_dim(), scale.get_stride(), hidden, "scale")
    x = operands["X"]
    for what in ("Y", "Q"):
        if what in operands and tuple(operands[what].get_dim()) != tuple(x.get_dim()):
            raise NotImplementedError(f"{NAME} requires {what} to have the shape of X")
    # Rows at one stride can be cut into heads at any count; rows split into heads must agree on the count.
    heads = max(lay.heads for lay in layouts.values())
    cut = {what: lay.with_heads(heads) for what, lay in layouts.items()}
    if any(lay is None for lay in cut.values()):
        strides = ", ".join(f"{what} {list(t.get_stride())}" for what, t in operands.items())
        raise NotImplementedError(
            f"{NAME} requires its row operands to split their row axes into tokens and heads at the same axis, got strides "
            f"{strides} for dims {list(x.get_dim())}"
        )
    layouts = cut
    rows = layouts["X"].rows
    rstd, stat_ld = None, 1
    if facts.training:
        rstd = facts.inv_var_t
        if rstd is None or rstd.is_virtual:
            raise NotImplementedError(f"{NAME} training forward requires an inverse-RMS output")
        _require_dense(rstd, "the inverse RMS")
        if _DTYPES.get(rstd.get_data_type()) != "fp32":
            raise NotImplementedError(f"{NAME} requires an FP32 inverse-RMS output")
        stats = _row_layout(rstd.get_dim(), rstd.get_stride(), 1, "inverse RMS").with_heads(1)
        if stats is None or stats.rows != rows or (rows > 1 and stats.token_stride != 1):
            raise NotImplementedError(
                f"{NAME} requires a packed inverse-RMS output with one value per row, got dims {list(rstd.get_dim())} and strides {list(rstd.get_stride())}"
            )
        stat_ld = stats.token_stride
    in_dtype = _DTYPES[x.get_data_type()]
    quant = quantized.quant if quantized is not None else None
    out_dtype = quant.leaf_dtype if quant is not None else _DTYPES[operands["Y"].get_data_type()]
    vector = class_for(hidden, in_dtype, facts.x_addends != (), fp32_sum=fp32_sum).vector
    reason = _geometry_error(layouts, hidden, vector)
    if reason:
        raise NotImplementedError(reason)
    w_dtype = _DTYPES[scale.get_data_type()]
    extra = {}
    if quantized is not None:
        sf_layout = quantized.sf_layout
        if quant.block and hidden % quant.block:
            raise NotImplementedError(f"{NAME} requires the normalized size {hidden} to be a multiple of the quantization block {quant.block}")
        if quantized.sf is not None:
            sf_layout = _check_scale_bytes(quantized.sf, x, hidden, quant, sf_layout)
        if quantized.sf_linear is not None:
            _check_scale_bytes(quantized.sf_linear, x, hidden, quant, "linear")
        extra = dict(quant=quant, factor=quantized.factor, sf=quantized.sf, sf_layout=sf_layout, sf_linear=quantized.sf_linear)
        copy = facts.y_epilogue.copy_t if facts.y_epilogue is not None else None
        extra.update(copy_dtype=_DTYPES[copy.get_data_type()] if copy is not None else "")
    from cudnn.frost.pdl import graph_pdl_default

    # ``CUDNN_FRONTEND_DISABLE_PDL=1`` launches every graph-API plan plainly, this one included.
    pdl = facts.enable_pdl and graph_pdl_default()
    return _RmsNorm(
        operands, layouts, scale, eps, rstd, hidden, stat_ld, in_dtype, w_dtype, out_dtype, vector, **extra, pdl=pdl, fp32_sum=fp32_sum, **zero_centered
    )


def _match_zero_centered(facts) -> dict:
    """The ``_RmsNorm`` fields of a zero-centered scale (the dtype ``1 + w`` is rounded to, and the scalar added to the
    weight when an execute may set it), empty without one. The analyzer admits a declared value of 1 only, so only a
    ``COMPILE_TIME_CONST`` folds; a ``RUNTIME_PARAM`` or a host tensor is read, and checked, at every execute."""
    if not facts.zero_centered_gamma:
        return {}
    dtype = _DTYPES.get(facts.scale_add_dtype)
    if dtype is None:
        raise NotImplementedError(f"{NAME} rounds a zero-centered scale 1 + w to FP32, FP16 or BF16, got {facts.scale_add_dtype}")
    one = facts.scale_one_t
    if one.scalar_type == scalar_type.COMPILE_TIME_CONST:
        return dict(zero_centered=dtype)
    if _DTYPES.get(one.get_data_type()) != "fp32":
        raise NotImplementedError(f"{NAME} requires the offset of a zero-centered scale read at execute to be an FP32 scalar")
    return dict(zero_centered=dtype, one=one)


@dataclass(frozen=True)
class _Quantized:
    """A quantized Y: its encoding, the FP32 scale tensor the encoding applies (or None), and for a block-scaled Q the
    tensor of its scale bytes and their layout, and the tensor of the same bytes linear when the graph writes both."""

    quant: QuantEpilogue
    factor: Optional[object] = None
    sf: Optional[object] = None
    sf_layout: str = ""
    sf_linear: Optional[object] = None


def _match_quantization(facts, operands: dict) -> Optional[_Quantized]:
    """The quantization of Y, if the graph quantizes it. A quantized Y adds its codes as the row operand Q and keeps Y
    as an operand only when Y is a graph output; the output of an identity that copies a virtual Y takes its place."""
    y, epilogue = facts.y_t, facts.y_epilogue
    if epilogue is None:
        fmt = _FP8.get(y.get_data_type())
        if fmt is None:
            return None
        # A Y declared FP8 is the unscaled encoding of the unrounded value.
        operands["Q"] = operands.pop("Y")
        return _Quantized(QuantEpilogue("tensor", fmt, "", "fp32"))
    if epilogue.quantizes:
        quantized = _match_block_quantization(facts, operands)
    elif epilogue.factor_op is not None:
        quantized = _match_tensor_quantization(facts, operands)
    else:
        raise NotImplementedError(f"{NAME} stores an identity of Y only beside a quantization of Y; declare Y itself an output to store it")
    if epilogue.copy_t is not None:
        if "Y" in operands:
            raise NotImplementedError(f"{NAME} stores Y once: an identity copies a virtual Y only, not a Y the graph also outputs")
        operands["Y"] = epilogue.copy_t
    return quantized


def _match_tensor_quantization(facts, operands: dict) -> _Quantized:
    """A pointwise ``mul`` or ``div`` of Y by a one-element FP32 scale (or a ``mul`` by its reciprocal) to FP8."""
    y, epilogue = facts.y_t, facts.y_epilogue
    q, factor = epilogue.scaled_t, epilogue.factor_t
    fmt = _FP8.get(q.get_data_type())
    if fmt is None:
        raise NotImplementedError(f"{NAME} requires the {epilogue.factor_op} of Y to be an FP8_E4M3 or FP8_E5M2 output, got {q.get_data_type()}")
    _check_factor(factor)
    operands["Q"] = q
    op = "mul_rcp" if epilogue.factor_reciprocal else epilogue.factor_op
    if epilogue.factor_reciprocal:
        if epilogue.factor_op != "mul":
            raise NotImplementedError(f"{NAME} applies the reciprocal of a scale to Y only by a mul")
        if epilogue.reciprocal_t.get_data_type() != data_type.FLOAT:
            raise NotImplementedError(f"{NAME} requires the reciprocal of the scale to be FP32, got {epilogue.reciprocal_t.get_data_type()}")
        if not epilogue.reciprocal_t.is_virtual:
            raise NotImplementedError(f"{NAME} forms the reciprocal of the scale in the kernel and writes no reciprocal output; declare it virtual")
    return _Quantized(QuantEpilogue("tensor", fmt, op, _leaf_dtype(y, operands)), factor)


#: Block-scaled Q the engine encodes: (quantize block size, code dtype, scale dtype) -> (recipe, code format).
_BLOCK_RECIPES = {
    (16, data_type.FP4_E2M1, data_type.FP8_E4M3): ("nvfp4", "e2m1"),
    (32, data_type.FP4_E2M1, data_type.FP8_E4M3): ("nvfp4_b32", "e2m1"),
    (32, data_type.FP4_E2M1, data_type.FP8_E8M0): ("mx", "e2m1"),
    (32, data_type.FP8_E4M3, data_type.FP8_E8M0): ("mx", "e4m3"),
    (128, data_type.FP8_E4M3, data_type.FLOAT): (FP8_1X128, "e4m3"),
}


def _match_block_quantization(facts, operands: dict) -> _Quantized:
    """A ``block_scale_quantize`` of Y along its normalized axis, NVFP4 with or without its ``global_scale`` input; or
    two that differ only in the layout of their scale bytes, one F8_128x4 and one linear, of which exactly one writes
    its codes. A pointwise op between Y and the quantize is declined: the fused kernel would not round its product as
    the graph does, and the NVFP4 global scale has its own input."""
    y, epilogue = facts.y_t, facts.y_epilogue
    if epilogue.factor_op is not None:
        raise NotImplementedError(
            f"{NAME} does not fuse a pointwise {epilogue.factor_op} before a block_scale_quantize; an NVFP4 global scale is "
            "the quantize's global_scale input"
        )
    quantizes = epilogue.quantizes
    if len(quantizes) > 2:
        raise NotImplementedError(f"{NAME} writes the scale bytes of at most two block_scale_quantize nodes of Y, one per layout; got {len(quantizes)}")
    recipe, fmt = _block_recipe(quantizes[0], len(y.get_dim()))
    factor = quantizes[0].global_scale_t
    if factor is not None:
        if "gs" not in RECIPES[recipe][2]:
            raise NotImplementedError(f"{NAME} applies a block_scale_quantize global_scale to NVFP4 (FP8_E4M3 scales) only")
        _check_factor(factor)
    layouts = [_sf_layout(quantize.sf_t) for quantize in quantizes]
    if recipe == FP8_1X128:
        # The pairing of two quantizes writes scale bytes in the F8_128x4 and the linear layout; FLOAT scales take neither
        # the F8_128x4 layout nor a second copy.
        if len(quantizes) == 2:
            raise NotImplementedError(f"{NAME} writes the FLOAT scales of one block_scale_quantize of Y; got two")
        if layouts[0] != "linear":
            raise NotImplementedError(f"{NAME} lays FLOAT block scales out by row or by column, without a reordering type")
    q, sf, layout, sf_linear = quantizes[0].q_t, quantizes[0].sf_t, layouts[0], None
    if len(quantizes) == 2:
        other = quantizes[1]
        if _block_recipe(other, len(y.get_dim())) != (recipe, fmt):
            raise NotImplementedError(f"{NAME} requires two block_scale_quantize nodes of Y to share the block size and the code and scale dtypes")
        if other.global_scale_t is not factor:
            raise NotImplementedError(f"{NAME} requires two block_scale_quantize nodes of Y to share one global_scale tensor, or to take none")
        if sorted(layouts) != ["128x4", "linear"]:
            raise NotImplementedError(f"{NAME} requires two block_scale_quantize nodes of Y to lay out their scale bytes one in F8_128x4 and one linear")
        written = [quantize.q_t for quantize in quantizes if not quantize.q_t.is_virtual]
        if len(written) != 1:
            raise NotImplementedError(f"{NAME} writes the codes of two block_scale_quantize nodes of Y once: declare exactly one of their Y outputs virtual")
        by_layout = dict(zip(layouts, quantizes))
        q, sf, layout, sf_linear = written[0], by_layout["128x4"].sf_t, "128x4", by_layout["linear"].sf_t
    operands["Q"] = q
    leaf = _leaf_dtype(y, operands)
    return _Quantized(QuantEpilogue(recipe, fmt, "gs" if factor is not None else "", leaf), factor, sf, layout, sf_linear)


def _block_recipe(quantize, rank: int) -> tuple:
    """``(recipe, code format)`` of a ``block_scale_quantize`` of Y, which must run along the normalized (last) axis."""
    if quantize.axis not in (None, -1, rank - 1) or quantize.transpose or quantize.group_offset_t is not None:
        raise NotImplementedError(f"{NAME} requires a block_scale_quantize along the normalized (last) axis, without transpose or group offsets")
    key = (quantize.block_size, quantize.q_t.get_data_type(), quantize.sf_t.get_data_type())
    if key not in _BLOCK_RECIPES:
        raise NotImplementedError(
            f"{NAME} quantizes blocks of 16 or 32 to FP4_E2M1 with FP8_E4M3 scales (NVFP4), of 32 to FP4_E2M1 or FP8_E4M3 "
            f"with FP8_E8M0 scales (MXFP4, MXFP8), or of 128 to FP8_E4M3 with FLOAT scales (1x128 FP8); got block {key[0]}, "
            f"{key[1]} codes and {key[2]} scales"
        )
    return _BLOCK_RECIPES[key]


def _sf_layout(sf) -> str:
    """The layout of a quantize's scale bytes, which must lie in device memory, linear or in the F8_128x4 layout."""
    layout = {None: "linear", tensor_reordering.NONE: "linear", tensor_reordering.F8_128x4: "128x4"}.get(sf.reordering_type)
    if layout is None or sf.is_virtual or sf.is_pass_by_value or sf.ragged_offset is not None:
        raise NotImplementedError(f"{NAME} requires the quantize's scale output in device memory, linear or in the F8_128x4 layout")
    return layout


def _fp4_elements(dims, strides) -> tuple:
    """The element geometry of an FP4 operand from the slot geometry the variant pack holds for it (two codes per slot
    along the unit-stride axis; ``graph_types.storage_geometry`` inverted): that axis doubles, and every other stride
    above one doubles."""
    dims, strides = list(dims), list(strides)
    packed = next((i for i, (d, s) in enumerate(zip(dims, strides)) if s == 1 and d > 1), None)
    if packed is None:
        return dims, strides
    return [d * 2 if i == packed else d for i, d in enumerate(dims)], [s if (i == packed or s == 1) else s * 2 for i, s in enumerate(strides)]


def _check_factor(factor) -> None:
    """Raise unless the scale a quantization applies is one FP32 element in device memory."""
    in_memory = not (factor.is_virtual or factor.is_pass_by_value or factor.ragged_offset is not None)
    plain = factor.reordering_type in (None, tensor_reordering.NONE) and factor.get_data_type() == data_type.FLOAT
    if not (in_memory and plain) or any(d != 1 for d in factor.get_dim()):
        raise NotImplementedError(f"{NAME} requires the scale of a quantized Y to be one FP32 element in device memory")


def _leaf_dtype(y, operands: dict) -> str:
    """The dtype Y is declared in, which a quantization rounds it to; a virtual Y leaves the row operands."""
    leaf = _DTYPES.get(y.get_data_type())
    if leaf is None:
        raise NotImplementedError(f"{NAME} requires a quantized Y declared FP32, FP16 or BF16, got {y.get_data_type()}")
    if y.is_virtual:
        del operands["Y"]
    return leaf


def _check_scale_bytes(sf, x, hidden: int, quant: QuantEpilogue, layout: str) -> str:
    """The layout of the scales: ``layout``, or ``"column"`` for FLOAT scales laid out by column (:func:`_scale_columns`).
    Raise unless the rows the quantize scales are the norm's rows (X's last axis is the whole normalized axis) and the
    scales are declared with the dims a ``block_scale_quantize`` infers, ``hidden / block`` per row, packed by row or,
    for FLOAT scales, by column: the kernel lays them out (linear, in 128x4 tiles or by column) over the flattened rows."""
    if x.get_dim()[-1] != hidden:
        raise NotImplementedError(f"{NAME} quantizes blocks of rows normalized over X's last axis alone, got X dims {list(x.get_dim())} over {hidden} elements")
    expected = [*x.get_dim()[:-1], hidden // quant.block]
    if list(sf.get_dim()) != expected:
        raise NotImplementedError(f"{NAME} requires scale dims {expected} for X dims {list(x.get_dim())}, got {list(sf.get_dim())}")
    if quant.float_scales:
        if _scale_columns(sf.get_dim(), sf.get_stride()) is not None:
            return "column"
        try:
            by_row = _packed_rows(_row_layout(sf.get_dim(), sf.get_stride(), expected[-1], "scales"), expected[-1])
        except NotImplementedError:
            by_row = False
        if not by_row:
            raise NotImplementedError(
                f"{NAME} requires FLOAT block scales packed by row, or by column at a column stride of the row count rounded "
                f"up to {SCALE_COLUMN_ALIGN}, got dims {list(sf.get_dim())} and strides {list(sf.get_stride())}"
            )
        return layout
    if not _packed_rows(_row_layout(sf.get_dim(), sf.get_stride(), expected[-1], "scale bytes"), expected[-1]):
        raise NotImplementedError(f"{NAME} requires scale bytes packed by row, got strides {list(sf.get_stride())}")
    return layout


def _column_pitch(rows: int) -> int:
    """Elements between the columns of FLOAT block scales laid out by column: the row count rounded up to
    ``SCALE_COLUMN_ALIGN``."""
    return -(-rows // SCALE_COLUMN_ALIGN) * SCALE_COLUMN_ALIGN


def _scale_columns(dims, strides) -> Optional[int]:
    """The row count of block scales of dims ``[*rows, blocks]`` laid out by column, flattened row ``r`` of block ``b``
    at element ``b * _column_pitch(rows) + r``; None for any other layout. The stride of a single block is checked too:
    it states the size of the padded layout."""
    dims, strides = tuple(dims), tuple(strides)
    try:
        lead = _row_layout(dims[:-1], strides[:-1], 1, "scale rows")
    except NotImplementedError:
        return None
    rows = prod(dims[:-1])
    if not _packed_rows(lead, 1) or strides[-1] != _column_pitch(rows):
        return None
    return rows


def _scale_span(rows: int, hidden: int, quant: QuantEpilogue, layout: str) -> int:
    """Bytes of the scales of ``rows`` rows: scale bytes as their layout pads them; FLOAT scales, ``rows * blocks`` by
    row and ``blocks`` padded columns by column."""
    if quant.byte_scales:
        return sf_numel(rows, hidden, quant.block, layout)
    return quant.scale_bytes * (hidden // quant.block) * (_column_pitch(rows) if layout == "column" else rows)


def _packed_rows(layout: RowLayout, width: int) -> bool:
    """Whether row ``r`` of ``layout`` (row ``t * heads + h`` for token ``t`` and head ``h``) starts at ``r * width``:
    the flattened rows the kernel lays scale bytes out over."""
    return (layout.heads == 1 or layout.head_stride == width) and (layout.tokens == 1 or layout.token_stride == layout.heads * width)


def _match_residual_add(facts, operands: dict) -> bool:
    """Add the operands of the graph's residual add: X becomes its first operand, and the norm's input its sum, or the
    identity that stores the sum when the norm reads it virtual. Returns whether the norm reads the FP32 sum."""
    total = facts.x_t
    fp32_sum = facts.x_sum_t is not None
    if fp32_sum:
        if not total.is_virtual or _DTYPES.get(total.get_data_type()) != "fp32":
            raise NotImplementedError(f"{NAME} requires a residual add whose sum an identity stores to have a virtual FP32 sum")
        if facts.x_sum_compute not in (None, data_type.FLOAT):
            # The kernel rounds the FP32 sum once, to the stored dtype; an identity computed in another dtype rounds twice.
            raise NotImplementedError(f"{NAME} requires the identity that stores the FP32 sum to compute in FP32")
        total = facts.x_sum_t
    elif total.is_virtual:
        raise NotImplementedError(f"{NAME} requires the sum of the residual add to be a graph output, or an identity of it")
    x, residual = facts.x_addends
    for tensor in (x, residual):
        if tuple(tensor.get_dim()) != tuple(total.get_dim()):
            raise NotImplementedError(
                f"{NAME} requires both operands of the residual add to have the shape of its sum {list(total.get_dim())}, got {list(tensor.get_dim())}"
            )
    if len({x.get_data_type(), residual.get_data_type(), total.get_data_type()}) != 1:
        raise NotImplementedError(f"{NAME} requires both operands of the residual add and its sum to share one dtype")
    operands.update(X=x, residual=residual, sum=total)
    return fp32_sum


def _require_dense(tensor, what: str) -> None:
    """Raise unless ``tensor`` is a device buffer the kernel addresses by its dims and strides alone: not virtual or
    pass-by-value, and without ragged offsets or storage reordering, which the kernel does not read."""
    if tensor.is_virtual or tensor.is_pass_by_value or tensor.ragged_offset is not None:
        raise NotImplementedError(f"{NAME} requires a dense device tensor for {what}")
    if tensor.reordering_type not in (None, tensor_reordering.NONE):
        raise NotImplementedError(f"{NAME} does not support storage reordering on {what}")


def _geometry_error(layouts: Dict[str, RowLayout], hidden: int, vector: int) -> Optional[str]:
    """Why the kernel, reading and writing rows ``vector`` elements (one granule) at a time, cannot address the rows of
    its row operands at these layouts, if it cannot."""
    rows = layouts["X"].rows
    if rows <= 0:
        return f"{NAME} requires at least one row, got {rows}"
    # Row indices are int32. A CTA forms row-group indices up to three grid strides past its last row group, so every
    # row index stays below 4 * (rows + 32).
    axes = {what: [(s, n) for s, n in ((lay.token_stride, lay.tokens), (lay.head_stride, lay.heads)) if n > 1] for what, lay in layouts.items()}
    if any(s < 0 for steps in axes.values() for s, _ in steps):
        shown = ", ".join(f"{axes[what]} for {what}" for what in layouts)
        return f"{NAME} requires non-negative row strides, got (stride, rows) {shown}"
    if rows >= 2**28 or max(lay.span(hidden) for lay in layouts.values()) >= 2**62:
        return f"{NAME} geometry exceeds the kernel's index range"
    # Rows of an output are disjoint when each row axis, from the smaller stride up, steps past every row the smaller
    # ones reach.
    for what in (w for w in WRITES if w in layouts):
        reach = hidden
        for stride, count in sorted(axes[what]):
            if stride < reach:
                return (
                    f"{NAME} requires {what} row strides that nest, each stepping past the {reach} elements the smaller ones reach, "
                    f"got (stride, rows) {axes[what]}: rows of {what} must not overlap"
                )
            reach += (count - 1) * stride
    used = [s for steps in axes.values() for s, _ in steps]
    if any(s % vector for s in used):
        return f"{NAME} requires row strides of multiples of {vector} elements, the class granule, got {used}"
    return None


@dataclass(frozen=True)
class _Launch:
    """One execute geometry: the kernel and grid of its placement and the bytes each operand spans."""

    compiled: object
    grid: int
    #: Bytes from the first element of each row operand to the end of its last row.
    bytes: Dict[str, int]
    rstd_bytes: int
    #: Bytes of the scale bytes of a block-scaled Q, padding included, and of their linear copy.
    sf_bytes: int = 0
    sf_linear_bytes: int = 0


class _BatchInvariantRmsNormPlan(CompiledPlan):
    takes_variant_pack = True

    #: Execute geometries remembered per plan; a serving loop sees one per batch size.
    MAX_LAUNCHES = 4096

    def __init__(self, op: _RmsNorm, kernels, overrides: bool, device: int, part: Part, sm_count: int):
        """``kernels`` maps every placement the plan may launch to its kernel; ``overrides`` admits shape overrides.
        ``part`` and ``sm_count`` are those the placements were chosen for: every row count is scheduled on them, so
        the plan never asks the device again and never picks a placement it did not compile."""
        self.op = op
        self.kernels = kernels
        self.overrides = overrides
        self.device = device
        self.cls = class_for(op.hidden, op.in_dtype, op.residual, op.quant, op.fp32_sum, op.zero_centered)
        self.part = part
        self.sm_count = sm_count
        from ._schedule import compiled_ctas

        self._ctas = {knobs: compiled_ctas(compiled, knobs, self.cls, device) for knobs, compiled in kernels.items()}
        self.w_bytes = ELEMENT_BYTES[op.w_dtype] * op.hidden
        bits = {"Y": 8 * ELEMENT_BYTES[op.y_dtype], "Q": op.quant.element_bits if op.quant is not None else 0}
        self.element_bits = {what: bits.get(what, 8 * ELEMENT_BYTES[op.in_dtype]) for what in op.operands}
        tensors = (*op.operands.values(), op.scale, op.rstd, op.eps, op.factor, op.sf, op.sf_linear, op.one)
        self._dtypes = {t.uid: _dlpack_code_bits(t.get_data_type()) for t in tensors if t is not None}
        self._launches = {}
        self._geometries = {}
        self.declared = self._launch(op.layouts)
        # The granule alignments depend on the class and the dtypes only, so every placement of the plan shares them.
        cfg = self.declared.compiled.config
        align = {"X": cfg.x_align, "residual": cfg.x_align, "sum": cfg.x_align, "Y": cfg.y_align, "Q": cfg.q_align}
        self._row_operands = tuple((what, tensor, align[what]) for what, tensor in op.operands.items())
        self._w_align = cfg.w_align
        self._sf_align = cfg.sf_align
        self._sf_linear_align = cfg.sf_linear_align if op.sf_linear is not None else 1
        self._disjoint, self._in_place = self._overlap_rules()
        # The ordered native binder (pygraph/norm_bi_binding.cpp): made for the graph's operand order on the first
        # ordered execute; None until then, False where this extension or graph has none.
        self._binder = None
        self._positional = {}
        self._ordered_native = getattr(_native_module(), "_BatchInvariantRmsNormBinder", None)

    def _overlap_rules(self):
        """The pairs of buffers an execute checks: ``(output, other)`` pairs that must be disjoint (another output or
        a scale), and ``(output, input, in_place)`` pairs that may overlap only when ``in_place`` and the two are the
        same rows (the same first byte and row layout)."""
        op = self.op
        outputs = [what for what in WRITES if what in op.operands]
        outputs += [what for what, tensor in (("scale bytes", op.sf), ("linear scale bytes", op.sf_linear), ("inverse RMS", op.rstd)) if tensor is not None]
        scales = ("scale", "quantization scale") if op.factor is not None else ("scale",)
        inputs = [what for what in READS if what in op.operands]
        disjoint, in_place = [], []
        for i, what in enumerate(outputs):
            disjoint += [(what, other) for other in (*scales, *outputs[:i])]
            for read in inputs:
                same_size = what in self.element_bits and self.element_bits[what] == self.element_bits[read]
                in_place.append((what, read, same_size))
        return tuple(disjoint), tuple(in_place)

    def _launch(self, layouts: Dict[str, RowLayout]) -> _Launch:
        key = tuple(layouts.items())
        launch = self._launches.get(key)
        if launch is None:
            from ._schedule import grid_for, schedule_for
            from .kernel import launch_grid

            rows = layouts["X"].rows
            schedule = schedule_for(self.cls, rows, self.part, self.sm_count, pdl=self.op.pdl)
            spans = {what: -(-self.element_bits[what] * lay.span(self.op.hidden) // 8) for what, lay in layouts.items()}
            sf_bytes = _scale_span(rows, self.op.hidden, self.op.quant, self.op.sf_layout) if self.op.sf is not None else 0
            sf_linear_bytes = sf_numel(rows, self.op.hidden, self.op.quant.block, "linear") if self.op.sf_linear is not None else 0
            compiled = self.kernels[schedule.knobs]
            # The persistent grid also fits the compiled kernel's occupancy, which the schedule only estimates.
            grid = grid_for(schedule.knobs, self.cls, rows, self.part, self.sm_count, self._ctas[schedule.knobs])
            launch = _Launch(compiled, launch_grid(compiled.config, rows, grid), spans, 4 * rows, sf_bytes, sf_linear_bytes)
            if len(self._launches) >= self.MAX_LAUNCHES:
                self._launches.clear()
            self._launches[key] = launch
        return launch

    def _overridden_rows(self, pack, tensor, hidden: int, what: str) -> Optional[RowLayout]:
        """The rows of an operand under this execute's override, else None."""
        index = pack.index_of(tensor)
        if index not in pack.overridden:
            return None
        dims, strides = pack.native.shape(index), pack.native.stride(index)
        if tensor.get_data_type() == data_type.FP4_E2M1:
            dims, strides = _fp4_elements(dims, strides)
        try:
            return _row_layout(dims, strides, hidden, what)
        except NotImplementedError as exc:
            raise ValueError(f"{exc}; an override may change only the row axes") from None

    def _overridden_heads(self, pack, tensor, what: str) -> Optional[RowLayout]:
        """The rows of a row operand under this execute's override, cut into the heads the plan compiled, else None."""
        rows = self._overridden_rows(pack, tensor, self.op.hidden, what)
        if rows is None:
            return None
        cut = rows.with_heads(self.op.heads)
        if cut is None:
            raise ValueError(
                f"{NAME}: an override of {what} must keep {self.op.heads} rows per token, the count the plan compiled from "
                f"the declared strides of its row operands; got {rows.tokens} tokens of {rows.heads} rows"
            )
        return cut

    def _geometry(self, pack) -> Dict[str, RowLayout]:
        """The rows of every row operand in this execute: the declaration, or the overridden row axes. The rows are a
        function of the overridden operands' uids, shapes and strides alone, so an execute with the overrides of an
        earlier one takes its rows, and only new overrides are checked and cut into rows (a rejected one is never
        remembered)."""
        if not pack.overridden:
            return self.op.layouts
        native = pack.native
        key = tuple(sorted((pack.uids[i], tuple(native.shape(i)), tuple(native.stride(i))) for i in pack.overridden))
        layouts = self._geometries.get(key)
        if layouts is None:
            layouts = self._overridden_geometry(pack)
            if len(self._geometries) >= self.MAX_LAUNCHES:
                self._geometries.clear()
            self._geometries[key] = layouts
        return layouts

    def _overridden_geometry(self, pack) -> Dict[str, RowLayout]:
        """The rows of every row operand under this execute's overrides, checked."""
        op = self.op
        if not self.overrides:
            raise ValueError(f"{NAME}: shape overrides require a graph built with is_override_shape_enabled=True")
        scalars = ((op.scale, "scale"), (op.eps, "epsilon"), (op.factor, "scale of the quantized Y"), (op.one, "offset of the zero-centered scale"))
        for tensor, what in scalars:
            if tensor is not None and pack.index_of(tensor) in pack.overridden:
                raise ValueError(f"{NAME}: the {what} takes no shape override")
        # Every other override must reach an operand the plan reads its rows from; a bound tensor the plan does not
        # address (a virtual Y the kernel never writes) would otherwise drop its override silently.
        addressed = {pack.index_of(t) for t in (*op.operands.values(), op.rstd, op.sf, op.sf_linear) if t is not None}
        for index in pack.overridden:
            if index not in addressed:
                raise ValueError(f"{NAME}: tensor UID {pack.uids[index]} is not addressed by this plan and takes no shape override")
        layouts = {what: self._overridden_heads(pack, tensor, what) or op.layouts[what] for what, tensor in op.operands.items()}
        rows = layouts["X"].rows
        for what, lay in layouts.items():
            if lay.rows != rows:
                raise ValueError(f"{NAME}: X and {what} must have the same row count, got {rows} and {lay.rows}")
        if op.rstd is not None:
            stats = self._overridden_rows(pack, op.rstd, 1, "inverse RMS") or RowLayout(op.rows, 1, op.stat_ld, op.stat_ld)
            packed = stats.with_heads(1)
            if packed is None or (packed.rows > 1 and packed.token_stride != 1):
                raise ValueError(f"{NAME} requires a packed inverse-RMS output with one value per row")
            if packed.rows != rows:
                raise ValueError(f"{NAME}: the inverse RMS must have the row count of X, {rows}, got {packed.rows}")
        for sf, what in ((op.sf, "scale bytes"), (op.sf_linear, "linear scale bytes")):
            if sf is None:
                continue
            width = op.hidden // op.quant.block
            if op.sf_layout == "column" and sf is op.sf:
                scale_rows = self._overridden_columns(pack, width)
            else:
                scales = self._overridden_rows(pack, sf, width, what) or RowLayout(op.rows, 1, width, width)
                if not _packed_rows(scales, width):
                    raise ValueError(f"{NAME} requires {what} packed by row, got (tokens, heads, strides) {scales}")
                scale_rows = scales.rows
            if scale_rows != rows:
                raise ValueError(f"{NAME}: the {what} must have the row count of X, {rows}, got {scale_rows}")
        reason = _geometry_error(layouts, op.hidden, op.vector)
        if reason:
            raise ValueError(reason)
        return layouts

    def _overridden_columns(self, pack, width: int) -> int:
        """The row count of block scales laid out by column under this execute's override, else the declared one. An
        override keeps the ``width`` blocks and lays the rows out by column at the column stride of its own row count."""
        index = pack.index_of(self.op.sf)
        if index not in pack.overridden:
            return self.op.rows
        dims, strides = pack.native.shape(index), pack.native.stride(index)
        rows = _scale_columns(dims, strides)
        if rows is None or dims[-1] != width:
            raise ValueError(
                f"{NAME} requires block scales laid out by column, {width} blocks at a column stride of the row count rounded "
                f"up to {SCALE_COLUMN_ALIGN}, as declared; got dims {list(dims)} and strides {list(strides)}"
            )
        return rows

    def get_workspace_size(self) -> int:
        return 0

    def _device_buffer(self, pack, tensor, nbytes, align):
        index = pack.index_of(tensor)
        ptr = pack.native.pointer(index)
        if not ptr or ptr % align:
            raise ValueError(f"{NAME}: tensor UID {tensor.uid} requires a non-null {align}-byte aligned pointer")
        observed = pack.observed_bytes(index)
        if 0 <= observed < nbytes:
            raise ValueError(f"{NAME}: tensor UID {tensor.uid} requires {nbytes} bytes, got {observed}")
        kind, ordinal = pack.observed_device(index)
        if kind >= 0 and (kind != 2 or ordinal != self.device):
            raise ValueError(f"{NAME}: tensor UID {tensor.uid} must be on CUDA device {self.device}")
        if index not in pack.graph_described and pack.native.dtype(index) != self._dtypes[tensor.uid]:
            raise ValueError(f"{NAME}: tensor UID {tensor.uid} must match its declared dtype")
        return ptr, ptr + nbytes

    def _host_scalar(self, pack, tensor, what: str) -> float:
        index = pack.index_of(tensor)
        ptr = pack.native.pointer(index)
        kind, _ = pack.observed_device(index)
        wrong_dtype = index not in pack.graph_described and pack.native.dtype(index) != self._dtypes[tensor.uid]
        if not ptr or kind not in (-1, 1) or 0 <= pack.observed_bytes(index) < 4 or wrong_dtype:
            raise ValueError(f"{NAME}: {what} must be a host FP32 scalar")
        # A binding that names no device (a bare address, or a buffer without device metadata) is read only if the
        # runtime places it in host memory: a host read of device memory ends the process.
        if kind == -1 and pointer_device(ptr) >= 0:
            raise ValueError(f"{NAME}: {what} must be a host FP32 scalar")
        return ctypes.c_float.from_address(ptr).value

    def _check_offset(self, pack) -> None:
        """The offset of a zero-centered scale read at execute is 1, the value the class adds to the weight: the bound
        value, or the declared value of a ``RUNTIME_PARAM`` the execute leaves unbound (1, the only one the analyzer
        admits). A bound buffer is a binding even when it is empty."""
        one = self.op.one
        if one is None:
            return
        index = pack.index_of_uid.get(one.uid)
        if one.pass_by_value is not None and (index is None or not pack.native.is_filled(index)):
            return
        if self._host_scalar(pack, one, "the offset of the zero-centered scale") != 1.0:
            raise ValueError(f"{NAME}: a zero-centered scale requires an offset of 1")

    def _check_overlaps(self, spans: Dict[str, tuple], layouts: Dict[str, RowLayout]) -> None:
        """Outputs are disjoint from each other and from the scales (the RMSNorm scale, and the scale of a quantized Y);
        an output overlaps an input row operand only in place, as the same rows: the same first byte, row layout and
        element size."""
        for what, other in self._disjoint:
            lo, hi = spans[what]
            begin, end = spans[other]
            if lo < end and begin < hi:
                raise ValueError(f"{NAME}: outputs must be disjoint from each other and from the scales")
        for what, read, same_size in self._in_place:
            lo, hi = spans[what]
            begin, end = spans[read]
            if lo < end and begin < hi and not (same_size and lo == begin and layouts[what] == layouts[read]):
                raise ValueError(
                    f"{NAME}: {what} overlaps {read}; an output may overlap an input only in place, as the same rows "
                    "at the same address, strides and element size"
                )

    def _execute_ordered(self, graph, schema, buffers, uids, workspace, override_uids, override_shapes, override_strides, stream):
        """An ordered execute: launched by the native binder when it has recorded this geometry and every check on the
        buffers passes; otherwise the read result, which the graph completes through :meth:`execute`."""
        binder = self._binder
        if binder is None:
            binder = self._binder = self._make_binder(graph)
        if binder is False:
            return schema.read(buffers, uids, graph._data_bindings, workspace, override_uids, override_shapes, override_strides)
        return binder.execute_ordered(schema, buffers, uids, graph._data_bindings, workspace, override_uids, override_shapes, override_strides, stream)

    def _make_binder(self, graph):
        """The native binder for ``graph``'s operand slots, or False when a buffer the kernel reads has no slot."""
        op = self.op
        slot_of_uid = graph._slot_of_uid
        cfg = self.declared.compiled.config
        aligns = {what: align for what, _, align in self._row_operands}
        aligns.update(
            {"scale": self._w_align, "quantization scale": 4, "scale bytes": self._sf_align, "linear scale bytes": self._sf_linear_align, "inverse RMS": 4}
        )
        tensors = {
            **op.operands,
            "scale": op.scale,
            "quantization scale": op.factor,
            "scale bytes": op.sf,
            "linear scale bytes": op.sf_linear,
            "inverse RMS": op.rstd,
        }
        one = op.one
        if any(t is not None and t.uid not in slot_of_uid for t in (*tensors.values(), op.eps, one)):
            return False

        def spec(tensor):
            return (slot_of_uid[tensor.uid], *self._dtypes[tensor.uid]) if tensor is not None else (-1, 0, 0)

        roles = [spec(tensors.get(what)) for what in _BINDER_ROLES]
        return self._ordered_native(
            device=self.device,
            slots=[r[0] for r in roles],
            aligns=[aligns.get(what, 1) for what in _BINDER_ROLES],
            dtypes=[(r[1], r[2]) for r in roles],
            eps=spec(op.eps),
            one=spec(one),
            one_default=one is not None and one.pass_by_value is not None,
            disjoint=[(_BINDER_ROLES.index(a), _BINDER_ROLES.index(b)) for a, b in self._disjoint],
            in_place=[(_BINDER_ROLES.index(w), _BINDER_ROLES.index(r), same) for w, r, same in self._in_place],
            slot_of_uid=dict(slot_of_uid),
            y_stored=op.store_y,
            sf_linear=bool(cfg.sf_linear),
            max_launches=self.MAX_LAUNCHES,
        )

    def _record(self, pack, layouts: Dict[str, RowLayout], launch: _Launch) -> None:
        """Record this execute's geometry with the native binder, which launches it from the next ordered execute."""
        fn = self._positional.get(id(launch.compiled))
        if fn is None:
            from cudnn.frost.compiled_cache import positional_entry

            fn = self._positional[id(launch.compiled)] = positional_entry(launch.compiled.launch) or False
        if fn is False:
            return
        op = self.op
        x = layouts["X"]
        y = layouts["Y"] if op.store_y else x
        r, h, q = layouts.get("residual"), layouts.get("sum"), layouts.get("Q")
        sizes = {**launch.bytes, "scale": self.w_bytes, "quantization scale": 4, "scale bytes": launch.sf_bytes}
        sizes.update({"linear scale bytes": launch.sf_linear_bytes, "inverse RMS": launch.rstd_bytes})
        geometry = (x.rows, x.token_stride, y.token_stride, launch.grid, x.head_stride or 0, y.head_stride or 0)
        geometry += (r.token_stride, h.token_stride, r.head_stride or 0, h.head_stride or 0) if r is not None else (0, 0, 0, 0)
        geometry += (q.token_stride, q.head_stride or 0) if q is not None else (0, 0)
        same_rows = [bool(same and layouts[w] == layouts[rd]) for w, rd, same in self._in_place]
        self._binder.remember(pack.native, list(pack.overridden), fn, [sizes.get(what, 0) for what in _BINDER_ROLES], list(geometry), same_rows)

    def execute(self, graph, pack, ctx):
        if ctx.context is not None:
            raise ValueError(f"{NAME} takes no context")
        if pack.device != self.device:
            raise ValueError(f"{NAME}: plan was built for device {self.device}, attempted execute on device {pack.device}")
        op = self.op
        self._check_offset(pack)
        layouts = self._geometry(pack)
        launch = self.declared if layouts is op.layouts else self._launch(layouts)
        spans = {what: self._device_buffer(pack, tensor, launch.bytes[what], align) for what, tensor, align in self._row_operands}
        spans["scale"] = self._device_buffer(pack, op.scale, self.w_bytes, self._w_align)
        rstd = 0
        if op.rstd is not None:
            spans["inverse RMS"] = self._device_buffer(pack, op.rstd, launch.rstd_bytes, 4)
            rstd = spans["inverse RMS"][0]
        quant = {}
        if op.quant is not None:
            if op.factor is not None:
                spans["quantization scale"] = self._device_buffer(pack, op.factor, 4, 4)
            if op.sf is not None:
                spans["scale bytes"] = self._device_buffer(pack, op.sf, launch.sf_bytes, self._sf_align)
            if op.sf_linear is not None:
                spans["linear scale bytes"] = self._device_buffer(pack, op.sf_linear, launch.sf_linear_bytes, self._sf_linear_align)
            q = layouts["Q"]
            quant = dict(
                q=spans["Q"][0],
                q_ld=q.token_stride,
                q_hs=q.head_stride,
                scale=spans["quantization scale"][0] if op.factor is not None else 0,
                sf=spans["scale bytes"][0] if op.sf is not None else 0,
                sf_linear=spans["linear scale bytes"][0] if op.sf_linear is not None else 0,
            )
        self._check_overlaps(spans, layouts)
        stream = require_stream(ctx.stream, NAME)
        # Without Y the kernel takes no Y, and its strides are unused.
        x = layouts["X"]
        y = layouts["Y"] if op.store_y else x
        y_ptr = spans["Y"][0] if op.store_y else 0
        args = (
            spans["X"][0],
            spans["scale"][0],
            y_ptr,
            rstd,
            x.rows,
            x.token_stride,
            y.token_stride,
            self._host_scalar(pack, op.eps, "epsilon"),
            launch.grid,
            stream,
        )
        if op.residual:
            r, h = layouts["residual"], layouts["sum"]
            launch.compiled.execute(
                *args,
                x.head_stride,
                y.head_stride,
                spans["residual"][0],
                spans["sum"][0],
                r.token_stride,
                h.token_stride,
                r.head_stride,
                h.head_stride,
                **quant,
            )
        else:
            launch.compiled.execute(*args, x.head_stride, y.head_stride, **quant)
        if self._binder:
            self._record(pack, layouts, launch)


class BatchInvariantRmsNormEngine(BaseEngine):
    name = NAME
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)
    numerical_notes = (numerical_note.BATCH_INVARIANT,)

    def check_support(self, graph):
        self._operation(graph)

    def _operation(self, graph) -> _RmsNorm:
        op = graph._facts_for(_match)
        device = devices.current_device()
        cc = devices.compute_capability(device)
        if cc not in _ARCHS:
            raise NotImplementedError(f"{NAME} requires SM100, SM103 or SM107, got {cc}")
        if not cutedsl_state()[0]:
            raise NotImplementedError(f"{NAME} requires nvidia-cutlass-dsl >= 4.8.0")
        reason = cutedsl_requirement_error(NAME, (4, 8, 0)) or cutedsl_arch_requirement_error(cc)
        if reason:
            raise NotImplementedError(reason)
        from ._schedule import select_schedule

        select_schedule(
            op.rows, op.hidden, op.in_dtype, device, residual=op.residual, quant=op.quant, fp32_sum=op.fp32_sum, pdl=op.pdl, zero_centered=op.zero_centered
        )
        return op

    def build_plan(self, graph, plan, ctx=None):
        if plan.knobs:
            raise NotImplementedError(f"{NAME} accepts no tuning knobs")
        op = self._operation(graph)
        device = devices.current_device()
        from ._heuristic import reachable
        from ._schedule import part_for, schedule_for
        from .kernel import compile_config, make_config

        cls = class_for(op.hidden, op.in_dtype, op.residual, op.quant, op.fp32_sum, op.zero_centered)
        part, sm_count = part_for(device, cls)
        schedule = schedule_for(cls, op.rows, part, sm_count, pdl=op.pdl)
        overrides = bool(graph._cpp_graph_kwargs.get("is_override_shape_enabled"))
        placements = reachable(cls, part, sm_count, op.pdl) if overrides else {schedule.knobs}
        kernels = {
            k: compile_config(
                make_config(
                    cls,
                    k,
                    op.w_dtype,
                    op.out_dtype,
                    op.rstd is not None,
                    op.heads,
                    op.store_y,
                    op.sf_layout,
                    pdl=op.pdl,
                    copy_dtype=op.copy_dtype,
                    sf_linear=op.sf_linear is not None,
                ),
                device,
            )
            for k in placements
        }
        return _BatchInvariantRmsNormPlan(op, kernels, overrides, device, part, sm_count)
