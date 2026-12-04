# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph engine for RMSNorm forward graphs that request the ``BATCH_INVARIANT`` numerical note.

The rows of X and Y lie at one row stride, or at a token stride and a head stride: the row axes of a
``[tokens, heads, hidden]`` view, such as the per-head queries or keys sliced from a fused QKV projection, collapse to
two strides. The number of heads is compiled into the kernel.

A graph built with ``is_override_shape_enabled`` runs any token count through execute-time shape overrides of X, Y
and the inverse RMS; the normalized axes and the heads stay as declared. Each execute picks the placement for its own
row count. Such a plan compiles every placement the heuristic can pick for the class when it is built, so execute
does not compile. A graph built without the flag rejects overrides.

The kernel reads and writes rows one granule of the class at a time, so the row strides of X and Y must be whole
granules (checked when the plan is built, and for overridden strides at execute) and X, Y and the scale must be
aligned to their granule accesses (checked at execute).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from math import prod
from typing import Optional

from cudnn import behavior_note, data_type, numerical_note, tensor_reordering
from cudnn.datatypes import _dlpack_code_bits
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import device as devices
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state

from ._heuristic import Part
from ._spec import ELEMENT_BYTES, class_for

_DTYPES = {data_type.BFLOAT16: "bf16", data_type.HALF: "fp16", data_type.FLOAT: "fp32"}
_ARCHS = ((10, 0), (10, 3), (10, 7))
NAME = "batch_invariant_rmsnorm"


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
    """The graph's RMSNorm forward, flattened to rows of ``hidden`` elements."""

    x: object
    scale: object
    eps: object
    y: object
    rstd: Optional[object]
    x_rows: RowLayout
    y_rows: RowLayout
    hidden: int
    stat_ld: int
    in_dtype: str
    w_dtype: str
    out_dtype: str
    vector: int

    @property
    def rows(self) -> int:
        return self.x_rows.rows

    @property
    def heads(self) -> int:
        return self.x_rows.heads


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
    if facts.adaptive or facts.extended_affine or facts.zero_centered_gamma:
        raise NotImplementedError(f"{NAME} requires a per-channel scale without adaptive or zero-centered affine")
    if facts.bias_t is not None:
        raise NotImplementedError(f"{NAME} does not support a bias")
    if facts.scale_t is None:
        raise NotImplementedError(f"{NAME} requires a scale")
    eps = facts.eps_t
    # A graph constant (``tensor_scalar``) has no buffer in the variant pack to read the value from.
    if eps is None or not eps.is_pass_by_value or eps.pass_by_value is not None or _DTYPES.get(eps.get_data_type()) != "fp32":
        raise NotImplementedError(f"{NAME} requires a pass-by-value FP32 epsilon bound at execute")
    reason = ga.rowwise_axes_mismatch(facts)
    if reason:
        raise NotImplementedError(f"{NAME}: {reason}")
    x, scale, y = facts.x_t, facts.scale_t, facts.y_t
    for tensor, what in ((x, "X"), (scale, "scale"), (y, "Y")):
        _require_dense(tensor, what)
        if tensor.get_data_type() not in _DTYPES:
            raise NotImplementedError(f"{NAME} requires FP32, FP16 or BF16 {what}")
    hidden = 1
    for d in facts.normalized_shape:
        hidden *= int(d)
    x_rows = _row_layout(x.get_dim(), x.get_stride(), hidden, "X")
    y_rows = _row_layout(y.get_dim(), y.get_stride(), hidden, "Y")
    _row_layout(scale.get_dim(), scale.get_stride(), hidden, "scale")
    if tuple(y.get_dim()) != tuple(x.get_dim()):
        raise NotImplementedError(f"{NAME} requires Y to have the shape of X")
    # Rows at one stride can be cut into heads at any count; rows split into heads must agree on the count.
    heads = max(x_rows.heads, y_rows.heads)
    x_rows, y_rows = x_rows.with_heads(heads), y_rows.with_heads(heads)
    if x_rows is None or y_rows is None:
        raise NotImplementedError(
            f"{NAME} requires X and Y to split their row axes into tokens and heads at the same axis, got X strides "
            f"{list(x.get_stride())} and Y strides {list(y.get_stride())} for dims {list(x.get_dim())}"
        )
    rows = x_rows.rows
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
    in_dtype, out_dtype = _DTYPES[x.get_data_type()], _DTYPES[y.get_data_type()]
    vector = class_for(hidden, in_dtype).vector
    reason = _geometry_error(x_rows, y_rows, hidden, vector)
    if reason:
        raise NotImplementedError(reason)
    return _RmsNorm(
        x,
        scale,
        eps,
        y,
        rstd,
        x_rows,
        y_rows,
        hidden,
        stat_ld,
        in_dtype,
        _DTYPES[scale.get_data_type()],
        out_dtype,
        vector,
    )


def _require_dense(tensor, what: str) -> None:
    """Raise unless ``tensor`` is a device buffer the kernel addresses by its dims and strides alone: not virtual or
    pass-by-value, and without ragged offsets or storage reordering, which the kernel does not read."""
    if tensor.is_virtual or tensor.is_pass_by_value or tensor.ragged_offset is not None:
        raise NotImplementedError(f"{NAME} requires a dense device tensor for {what}")
    if tensor.reordering_type not in (None, tensor_reordering.NONE):
        raise NotImplementedError(f"{NAME} does not support storage reordering on {what}")


def _geometry_error(x: RowLayout, y: RowLayout, hidden: int, vector: int) -> Optional[str]:
    """Why the kernel, reading and writing rows ``vector`` elements (one granule) at a time, cannot address the rows of
    X and Y at these layouts, if it cannot."""
    rows = x.rows
    if rows <= 0:
        return f"{NAME} requires at least one row, got {rows}"
    # Row indices are int32. A CTA forms row-group indices up to three grid strides past its last row group, so every
    # row index stays below 4 * (rows + 32).
    axes = {what: [(s, n) for s, n in ((lay.token_stride, lay.tokens), (lay.head_stride, lay.heads)) if n > 1] for what, lay in (("X", x), ("Y", y))}
    if any(s < 0 for steps in axes.values() for s, _ in steps):
        return f"{NAME} requires non-negative row strides, got (stride, rows) {axes['X']} for X and {axes['Y']} for Y"
    if rows >= 2**28 or max(x.span(hidden), y.span(hidden)) >= 2**62:
        return f"{NAME} geometry exceeds the kernel's index range"
    # Rows of Y are disjoint when each row axis, from the smaller stride up, steps past every row the smaller ones reach.
    reach = hidden
    for stride, count in sorted(axes["Y"]):
        if stride < reach:
            return (
                f"{NAME} requires Y row strides that nest, each stepping past the {reach} elements the smaller ones reach, "
                f"got (stride, rows) {axes['Y']}: rows of Y must not overlap"
            )
        reach += (count - 1) * stride
    used = [s for steps in axes.values() for s, _ in steps]
    if any(s % vector for s in used):
        return f"{NAME} requires X and Y row strides of multiples of {vector} elements, the class granule, got {used}"
    return None


@dataclass(frozen=True)
class _Launch:
    """One execute geometry: the kernel and grid of its placement and the bytes each operand spans."""

    compiled: object
    grid: int
    x_bytes: int
    y_bytes: int
    rstd_bytes: int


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
        self.cls = class_for(op.hidden, op.in_dtype)
        self.part = part
        self.sm_count = sm_count
        self.w_bytes = ELEMENT_BYTES[op.w_dtype] * op.hidden
        self._dtypes = {t.uid: _dlpack_code_bits(t.get_data_type()) for t in (op.x, op.scale, op.y, op.rstd, op.eps) if t is not None}
        self._launches = {}
        self.declared = self._launch(op.x_rows, op.y_rows)

    def _launch(self, x_rows: RowLayout, y_rows: RowLayout) -> _Launch:
        key = (x_rows, y_rows)
        launch = self._launches.get(key)
        if launch is None:
            from ._schedule import schedule_for

            rows = x_rows.rows
            schedule = schedule_for(self.cls, rows, self.part, self.sm_count)
            launch = _Launch(
                self.kernels[schedule.knobs],
                schedule.grid,
                ELEMENT_BYTES[self.op.in_dtype] * x_rows.span(self.op.hidden),
                ELEMENT_BYTES[self.op.out_dtype] * y_rows.span(self.op.hidden),
                4 * rows,
            )
            if len(self._launches) >= self.MAX_LAUNCHES:
                self._launches.clear()
            self._launches[key] = launch
        return launch

    def _overridden_rows(self, pack, tensor, hidden: int, what: str) -> Optional[RowLayout]:
        """The rows of an operand under this execute's override, else None."""
        index = pack.index_of(tensor)
        if index not in pack.overridden:
            return None
        try:
            return _row_layout(pack.native.shape(index), pack.native.stride(index), hidden, what)
        except NotImplementedError as exc:
            raise ValueError(f"{exc}; an override may change only the row axes") from None

    def _overridden_heads(self, pack, tensor, what: str) -> Optional[RowLayout]:
        """The rows of X or Y under this execute's override, cut into the heads the plan compiled, else None."""
        rows = self._overridden_rows(pack, tensor, self.op.hidden, what)
        if rows is None:
            return None
        cut = rows.with_heads(self.op.heads)
        if cut is None:
            raise ValueError(
                f"{NAME}: an override of {what} must keep {self.op.heads} rows per token, the count the plan compiled from "
                f"the declared strides of X and Y; got {rows.tokens} tokens of {rows.heads} rows"
            )
        return cut

    def _geometry(self, pack) -> tuple[RowLayout, RowLayout]:
        """The rows of X and Y in this execute: the declaration, or the overridden row axes."""
        op = self.op
        if not pack.overridden:
            return op.x_rows, op.y_rows
        if not self.overrides:
            raise ValueError(f"{NAME}: shape overrides require a graph built with is_override_shape_enabled=True")
        for tensor, what in ((op.scale, "scale"), (op.eps, "epsilon")):
            if pack.index_of(tensor) in pack.overridden:
                raise ValueError(f"{NAME}: the {what} takes no shape override")
        x = self._overridden_heads(pack, op.x, "X") or op.x_rows
        y = self._overridden_heads(pack, op.y, "Y") or op.y_rows
        rows = x.rows
        if y.rows != rows:
            raise ValueError(f"{NAME}: X and Y must have the same row count, got {x.rows} and {y.rows}")
        if op.rstd is not None:
            stats = self._overridden_rows(pack, op.rstd, 1, "inverse RMS") or RowLayout(op.rows, 1, op.stat_ld, op.stat_ld)
            packed = stats.with_heads(1)
            if packed is None or (packed.rows > 1 and packed.token_stride != 1):
                raise ValueError(f"{NAME} requires a packed inverse-RMS output with one value per row")
            if packed.rows != rows:
                raise ValueError(f"{NAME}: the inverse RMS must have the row count of X, {rows}, got {packed.rows}")
        reason = _geometry_error(x, y, op.hidden, op.vector)
        if reason:
            raise ValueError(reason)
        return x, y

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

    def _epsilon(self, pack) -> float:
        index = pack.index_of(self.op.eps)
        ptr = pack.native.pointer(index)
        kind, _ = pack.observed_device(index)
        wrong_dtype = index not in pack.graph_described and pack.native.dtype(index) != self._dtypes[self.op.eps.uid]
        if not ptr or kind not in (-1, 1) or 0 <= pack.observed_bytes(index) < 4 or wrong_dtype:
            raise ValueError(f"{NAME}: epsilon must be a host FP32 scalar")
        return ctypes.c_float.from_address(ptr).value

    def execute(self, graph, pack, ctx):
        if ctx.context is not None:
            raise ValueError(f"{NAME} takes no context")
        if pack.device != self.device:
            raise ValueError(f"{NAME}: plan was built for device {self.device}, attempted execute on device {pack.device}")
        x_rows, y_rows = self._geometry(pack)
        launch = self.declared if (x_rows, y_rows) == (self.op.x_rows, self.op.y_rows) else self._launch(x_rows, y_rows)
        config = launch.compiled.config
        x = self._device_buffer(pack, self.op.x, launch.x_bytes, config.x_align)
        w = self._device_buffer(pack, self.op.scale, self.w_bytes, config.w_align)
        y = self._device_buffer(pack, self.op.y, launch.y_bytes, config.y_align)
        writes = [y]
        rstd = None
        if self.op.rstd is not None:
            rstd = self._device_buffer(pack, self.op.rstd, launch.rstd_bytes, 4)
            writes.append(rstd)
        for i, (lo, hi) in enumerate(writes):
            if any(lo < end and begin < hi for begin, end in [x, w] + writes[:i]):
                raise ValueError(f"{NAME}: outputs must be disjoint from each other and from the inputs")
        stream = require_stream(ctx.stream, NAME)
        launch.compiled.execute(
            x[0],
            w[0],
            y[0],
            rstd[0] if rstd else 0,
            x_rows.rows,
            x_rows.token_stride,
            y_rows.token_stride,
            self._epsilon(pack),
            launch.grid,
            stream,
            x_rows.head_stride,
            y_rows.head_stride,
        )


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

        select_schedule(op.rows, op.hidden, op.in_dtype, device)
        return op

    def build_plan(self, graph, plan, ctx=None):
        if plan.knobs:
            raise NotImplementedError(f"{NAME} accepts no tuning knobs")
        op = self._operation(graph)
        device = devices.current_device()
        from ._heuristic import reachable
        from ._schedule import part_for, schedule_for
        from .kernel import compile_config, make_config

        cls = class_for(op.hidden, op.in_dtype)
        part, sm_count = part_for(device, cls)
        schedule = schedule_for(cls, op.rows, part, sm_count)
        overrides = bool(graph._cpp_graph_kwargs.get("is_override_shape_enabled"))
        placements = reachable(cls, part, sm_count) if overrides else {schedule.knobs}
        kernels = {k: compile_config(make_config(cls, k, op.w_dtype, op.out_dtype, op.rstd is not None, op.heads), device) for k in placements}
        return _BatchInvariantRmsNormPlan(op, kernels, overrides, device, part, sm_count)
