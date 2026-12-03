# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph engine for RMSNorm forward graphs that request the ``BATCH_INVARIANT`` numerical note.

Normalized axes (identified by the scale tensor) may sit at any positions of X, Y and the scale as long as they form a
contiguous slice in the same element order across all three tensors. Row axes may have arbitrary non-negative strides,
including multi-axis strided layouts such as 3-D QK-norm sliced from a packed QKV buffer and non-trailing reduction
layouts, with coalescing collapsing contiguous row axes to the minimum rank; ``INV_VARIANCE`` must be packed in X's
row order.

A graph built with ``is_override_shape_enabled`` runs any row-axis shapes and strides through execute-time shape
overrides of X, Y and the inverse RMS; the normalized axes stay as declared. Each execute picks the placement for its
own row count. Such a plan compiles every placement the heuristic can pick for the class when it is built, so execute
does not compile. A graph built without the flag rejects overrides.

The kernel reads and writes rows one granule of the class at a time, so the row strides of X and Y must be whole
granules (checked when the plan is built, and for overridden strides at execute) and X, Y and the scale must be
aligned to their granule accesses (checked at execute).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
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
class _RowLayout:
    """Coalesced row-axis geometry in innermost-first order."""

    rows: int
    row_rank: int
    dims: tuple[int, ...]
    x_strides: tuple[int, ...]
    y_strides: tuple[int, ...]
    x_span: int
    y_span: int


@dataclass(frozen=True)
class _RmsNorm:
    """The graph's RMSNorm forward with its normalized-axis order and decomposed row layout."""

    x: object
    scale: object
    eps: object
    y: object
    rstd: Optional[object]
    rank: int
    norm_axes: tuple[int, ...]
    norm_axes_set: frozenset[int]
    norm_dims: tuple[int, ...]
    norm_order: tuple[int, ...]
    row_axes: tuple[int, ...]
    hidden: int
    x_dims: tuple[int, ...]
    x_strides: tuple[int, ...]
    y_strides: tuple[int, ...]
    rstd_dims: tuple[int, ...]
    rstd_strides: tuple[int, ...]
    layout: _RowLayout
    in_dtype: str
    w_dtype: str
    out_dtype: str
    vector: int


def _norm_order(dims, strides, norm_axes: tuple[int, ...], what: str) -> tuple[tuple[int, ...], int]:
    """``(axes_inner_to_outer, hidden)`` for packed normalized axes, else raise ``NotImplementedError``."""
    dims, strides = tuple(int(d) for d in dims), tuple(int(s) for s in strides)
    layout = f"{what} (dims {list(dims)}, strides {list(strides)})"
    active = []
    for axis in norm_axes:
        dim = dims[axis]
        if dim <= 0:
            raise NotImplementedError(f"{NAME} requires positive normalized dimensions on {layout}")
        if dim > 1:
            active.append((axis, dim, strides[axis]))
    active.sort(key=lambda item: (item[2], item[0]))
    expect = 1
    for _, dim, stride in active:
        if stride != expect:
            raise NotImplementedError(f"{NAME} requires the normalized axes of {layout} to be packed")
        expect *= dim
    return tuple(axis for axis, _, _ in active), expect


def _decompose_rows(
    row_axes: tuple[int, ...],
    x_dims: tuple[int, ...],
    x_strides: tuple[int, ...],
    y_strides: tuple[int, ...],
    rstd_strides: tuple[int, ...],
    hidden: int,
    vector: int,
    with_rstd: bool,
) -> tuple[Optional[_RowLayout], Optional[str]]:
    """Decompose row axes into innermost-first coalesced strides and check alignment, non-overlap, and index range."""
    rows = 1
    active = []
    for axis in row_axes:
        dim = int(x_dims[axis])
        if dim <= 0:
            return None, f"{NAME} requires at least one row, got {dim}"
        rows *= dim
        if dim > 1:
            sx = int(x_strides[axis])
            sy = int(y_strides[axis])
            sr = int(rstd_strides[axis]) if with_rstd else 1
            active.append((dim, sx, sy, sr))
    if rows >= 1 << 28:
        return None, f"{NAME}: row count {rows} exceeds the kernel's index range"
    if not active:
        return _RowLayout(1, 1, (), (hidden,), (hidden,), hidden, hidden), None

    for _, sx, sy, _ in active:
        if sx < 0 or sy < 0:
            return None, f"{NAME} requires non-negative row strides, got X {sx} and Y {sy}"
        if sx % vector or sy % vector:
            return None, f"{NAME} requires row strides to be multiples of {vector} elements, got X {sx} and Y {sy}"

    min_next = hidden
    for sy, dim in sorted((sy, dim) for dim, _, sy, _ in active):
        if sy < min_next:
            return None, f"{NAME}: Y row stride {sy} must not overlap the {min_next}-element row span"
        min_next += (dim - 1) * sy
    y_span = min_next

    x_span = hidden + sum((dim - 1) * sx for dim, sx, _, _ in active)
    if max(x_span, y_span) >= 1 << 60:
        return None, f"{NAME}: addressed span exceeds the kernel's index range"

    active.sort(key=lambda item: (item[1] == 0, item[1], item[2]))
    if with_rstd:
        expect = 1
        for dim, _, _, sr in active:
            if sr != expect:
                return None, f"{NAME} requires the inverse RMS to be packed in X's row order"
            expect *= dim

    coalesced = [(active[0][0], active[0][1], active[0][2])]
    for dim, sx, sy, _ in active[1:]:
        d_in, sx_in, sy_in = coalesced[-1]
        if sx == sx_in * d_in and sy == sy_in * d_in:
            coalesced[-1] = (d_in * dim, sx_in, sy_in)
        else:
            coalesced.append((dim, sx, sy))

    row_rank = len(coalesced)
    dims = tuple(dim for dim, _, _ in coalesced[:-1])
    x_s = tuple(sx for _, sx, _ in coalesced)
    y_s = tuple(sy for _, _, sy in coalesced)
    return _RowLayout(rows, row_rank, dims, x_s, y_s, x_span, y_span), None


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
    reason = ga.arbitrary_axes_mismatch(facts)
    if reason:
        raise NotImplementedError(f"{NAME}: {reason}")
    x, scale, y = facts.x_t, facts.scale_t, facts.y_t
    for tensor, what in ((x, "X"), (scale, "scale"), (y, "Y")):
        _require_dense(tensor, what)
        if tensor.get_data_type() not in _DTYPES:
            raise NotImplementedError(f"{NAME} requires FP32, FP16 or BF16 {what}")

    x_dims = tuple(int(d) for d in x.get_dim())
    x_strides = tuple(int(s) for s in x.get_stride())
    y_dims = tuple(int(d) for d in y.get_dim())
    y_strides = tuple(int(s) for s in y.get_stride())
    if y_dims != x_dims:
        raise NotImplementedError(f"{NAME} requires Y to have the shape of X")

    rank = len(x_dims)
    s_dims = tuple(int(d) for d in scale.get_dim())
    s_strides = tuple(int(s) for s in scale.get_stride())
    pad = rank - len(s_dims)
    ps_dims = (1,) * pad + s_dims
    ps_strides = (0,) * pad + s_strides
    norm_axes = tuple(i for i, d in enumerate(ps_dims) if d != 1) or (rank - 1,)
    norm_axes_set = frozenset(norm_axes)
    norm_dims = tuple(x_dims[i] for i in norm_axes)
    row_axes = tuple(i for i in range(rank) if i not in norm_axes_set)

    x_order, hidden = _norm_order(x_dims, x_strides, norm_axes, "X")
    y_order, y_hidden = _norm_order(y_dims, y_strides, norm_axes, "Y")
    w_order, w_hidden = _norm_order(ps_dims, ps_strides, norm_axes, "scale")
    if y_order != x_order or w_order != x_order or y_hidden != hidden or w_hidden != hidden:
        raise NotImplementedError(f"{NAME} requires X, Y and scale to share the contiguous normalized-axis order")

    rstd = None
    rstd_dims = ()
    rstd_strides = ()
    if facts.training:
        rstd = facts.inv_var_t
        if rstd is None or rstd.is_virtual:
            raise NotImplementedError(f"{NAME} training forward requires an inverse-RMS output")
        _require_dense(rstd, "the inverse RMS")
        if _DTYPES.get(rstd.get_data_type()) != "fp32":
            raise NotImplementedError(f"{NAME} requires an FP32 inverse-RMS output")
        rstd_dims = tuple(int(d) for d in rstd.get_dim())
        rstd_strides = tuple(int(s) for s in rstd.get_stride())
        expected_rstd_dims = tuple(1 if i in norm_axes_set else x_dims[i] for i in range(rank))
        if rstd_dims != expected_rstd_dims:
            raise NotImplementedError(f"{NAME} requires an inverse-RMS output with dims {list(expected_rstd_dims)}, got {list(rstd_dims)}")

    in_dtype, out_dtype = _DTYPES[x.get_data_type()], _DTYPES[y.get_data_type()]
    vector = class_for(hidden, in_dtype).vector
    layout, reason = _decompose_rows(row_axes, x_dims, x_strides, y_strides, rstd_strides, hidden, vector, rstd is not None)
    if reason:
        raise NotImplementedError(reason)
    return _RmsNorm(
        x,
        scale,
        eps,
        y,
        rstd,
        rank,
        norm_axes,
        norm_axes_set,
        norm_dims,
        x_order,
        row_axes,
        hidden,
        x_dims,
        x_strides,
        y_strides,
        rstd_dims,
        rstd_strides,
        layout,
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


@dataclass(frozen=True)
class _Launch:
    """Resolved launch parameters for one decomposed row layout: cached so repeated overrides skip scheduling."""

    compiled: object
    grid: int
    rows: int
    row_rank: int
    dims: tuple[int, ...]
    x_strides: tuple[int, ...]
    y_strides: tuple[int, ...]
    x_ld: int
    y_ld: int
    x_bytes: int
    y_bytes: int
    rstd_bytes: int


class _BatchInvariantRmsNormPlan(CompiledPlan):
    takes_variant_pack = True

    #: Execute geometries remembered per plan; a serving loop sees one per batch size.
    MAX_LAUNCHES = 4096

    def __init__(self, op: _RmsNorm, kernels, overrides: bool, device: int, part: Part, sm_count: int, max_row_rank: int):
        """``kernels`` maps ``(placement, row_rank)`` to compiled kernels; ``overrides`` admits shape
        overrides. ``part`` and ``sm_count`` are those the placements were chosen for: every row count is scheduled on
        them, so the plan never asks the device again and never picks a placement it did not compile."""
        self.op = op
        self.kernels = kernels
        self.overrides = overrides
        self.device = device
        self.cls = class_for(op.hidden, op.in_dtype)
        self.part = part
        self.sm_count = sm_count
        self.max_row_rank = max_row_rank
        self.w_bytes = ELEMENT_BYTES[op.w_dtype] * op.hidden
        self._dtypes = {t.uid: _dlpack_code_bits(t.get_data_type()) for t in (op.x, op.scale, op.eps, op.y, op.rstd) if t is not None}
        self._launches = {}
        self.declared = self._make_launch(op.layout)

    def _make_launch(self, layout: _RowLayout) -> _Launch:
        from ._schedule import schedule_for

        schedule = schedule_for(self.cls, layout.rows, self.part, self.sm_count)
        compiled_rank = 1 if layout.row_rank == 1 else self.max_row_rank
        compiled = self.kernels[(schedule.knobs, compiled_rank)]
        if compiled_rank == 1:
            dims = ()
            x_strides = layout.x_strides
            y_strides = layout.y_strides
            x_ld = x_strides[0]
            y_ld = y_strides[0]
        else:
            pad = compiled_rank - layout.row_rank
            if pad > 0:
                dims = layout.dims + (1,) * pad
                x_strides = layout.x_strides[:-1] + (0,) * pad + (layout.x_strides[-1],)
                y_strides = layout.y_strides[:-1] + (0,) * pad + (layout.y_strides[-1],)
            else:
                dims = layout.dims
                x_strides = layout.x_strides
                y_strides = layout.y_strides
            x_ld = 0
            y_ld = 0
        return _Launch(
            compiled,
            schedule.grid,
            layout.rows,
            compiled_rank,
            dims,
            x_strides,
            y_strides,
            x_ld,
            y_ld,
            ELEMENT_BYTES[self.op.in_dtype] * layout.x_span,
            ELEMENT_BYTES[self.op.out_dtype] * layout.y_span,
            4 * layout.rows,
        )

    def _resolve_override(self, pack) -> _Launch:
        if not self.overrides:
            raise ValueError(f"{NAME}: shape overrides require a graph built with is_override_shape_enabled=True")
        op = self.op
        overridden = pack.overridden
        for tensor, what in ((op.scale, "scale"), (op.eps, "epsilon")):
            if pack.index_of(tensor) in overridden:
                raise ValueError(f"{NAME}: the {what} takes no shape override")
        xi = pack.index_of(op.x)
        if xi in overridden:
            x_shape = tuple(pack.native.shape(xi))
            x_stride = tuple(pack.native.stride(xi))
        else:
            x_shape = op.x_dims
            x_stride = op.x_strides
        yi = pack.index_of(op.y)
        if yi in overridden:
            y_shape = tuple(pack.native.shape(yi))
            y_stride = tuple(pack.native.stride(yi))
        else:
            y_shape = op.x_dims
            y_stride = op.y_strides
        with_rstd = op.rstd is not None
        if with_rstd:
            ri = pack.index_of(op.rstd)
            if ri in overridden:
                r_shape = tuple(pack.native.shape(ri))
                r_stride = tuple(pack.native.stride(ri))
            else:
                r_shape = op.rstd_dims
                r_stride = op.rstd_strides
            key = (x_shape, x_stride, y_shape, y_stride, r_shape, r_stride)
        else:
            r_shape = ()
            r_stride = ()
            key = (x_shape, x_stride, y_shape, y_stride)

        launch = self._launches.get(key)
        if launch is not None:
            return launch

        if len(x_shape) != op.rank or len(x_stride) != op.rank:
            raise ValueError(f"{NAME}: X rank mismatch; an override may change only the row axes")
        if y_shape != x_shape or len(y_stride) != op.rank:
            raise ValueError(f"{NAME}: X and Y must have the same shape, got {list(x_shape)} and {list(y_shape)}; an override may change only the row axes")
        if tuple(x_shape[a] for a in op.norm_axes) != op.norm_dims:
            raise ValueError(f"{NAME}: normalized axes changed; an override may change only the row axes")
        try:
            x_order, x_hidden = _norm_order(x_shape, x_stride, op.norm_axes, "X")
            y_order, y_hidden = _norm_order(y_shape, y_stride, op.norm_axes, "Y")
        except NotImplementedError as exc:
            raise ValueError(f"{exc}; an override may change only the row axes") from None
        if x_order != op.norm_order or y_order != op.norm_order or x_hidden != op.hidden or y_hidden != op.hidden:
            raise ValueError(f"{NAME}: normalized axis order changed; an override may change only the row axes")
        if with_rstd:
            expected_r_shape = tuple(1 if i in op.norm_axes_set else x_shape[i] for i in range(op.rank))
            if r_shape != expected_r_shape or len(r_stride) != op.rank:
                raise ValueError(f"{NAME}: the inverse RMS must match the row axes of X, expected {list(expected_r_shape)}, got {list(r_shape)}")

        layout, reason = _decompose_rows(op.row_axes, x_shape, x_stride, y_stride, r_stride, op.hidden, op.vector, with_rstd)
        if reason:
            raise ValueError(reason)
        launch = self._make_launch(layout)
        if len(self._launches) >= self.MAX_LAUNCHES:
            self._launches.clear()
        self._launches[key] = launch
        return launch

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
        launch = self._resolve_override(pack) if pack.overridden else self.declared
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
        r_ptr = rstd[0] if rstd else 0
        if launch.row_rank == 1:
            launch.compiled.execute(x[0], w[0], y[0], r_ptr, launch.rows, launch.x_ld, launch.y_ld, self._epsilon(pack), launch.grid, stream)
        else:
            launch.compiled.execute_nd(
                x[0], w[0], y[0], r_ptr, launch.rows, launch.dims, launch.x_strides, launch.y_strides, self._epsilon(pack), launch.grid, stream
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

        select_schedule(op.layout.rows, op.hidden, op.in_dtype, device)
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
        schedule = schedule_for(cls, op.layout.rows, part, sm_count)
        overrides = bool(graph._cpp_graph_kwargs.get("is_override_shape_enabled"))
        with_rstd = op.rstd is not None
        if overrides:
            max_row_rank = max(1, len(op.row_axes))
            ranks = (1,) if max_row_rank == 1 else (1, max_row_rank)
            specs = {(k, rr) for k in reachable(cls, part, sm_count) for rr in ranks}
        else:
            max_row_rank = op.layout.row_rank
            specs = {(schedule.knobs, op.layout.row_rank)}
        kernels = {(k, rr): compile_config(make_config(cls, k, op.w_dtype, op.out_dtype, with_rstd, row_rank=rr), device) for k, rr in specs}
        return _BatchInvariantRmsNormPlan(op, kernels, overrides, device, part, sm_count, max_row_rank)
