# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph engine for RMSNorm forward graphs that request the ``BATCH_INVARIANT`` numerical note.

Normalized axes (identified by the scale tensor) may sit at any positions of X, Y and the scale as long as they form a
contiguous slice in the same element order across all three tensors. Row axes may have arbitrary non-negative strides,
including multi-axis strided layouts such as 3-D QK-norm sliced from a packed QKV buffer and non-trailing reduction
layouts, with coalescing collapsing contiguous row axes to the minimum rank.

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
    rstd_strides: tuple[int, ...]
    rstd_strided: bool
    x_span: int
    y_span: int
    rstd_span: int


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
        return _RowLayout(1, 1, (), (hidden,), (hidden,), (1,), False, hidden, hidden, 1), None

    for _, sx, sy, sr in active:
        if sx < 0 or sy < 0:
            return None, f"{NAME} requires non-negative row strides, got X {sx} and Y {sy}"
        if with_rstd and sr < 0:
            return None, f"{NAME} requires non-negative inverse RMS row strides, got {sr}"
        if sx % vector or sy % vector:
            return None, f"{NAME} requires row strides to be multiples of {vector} elements, got X {sx} and Y {sy}"

    min_next = hidden
    for sy, dim in sorted((sy, dim) for dim, _, sy, _ in active):
        if sy < min_next:
            return None, f"{NAME}: Y row stride {sy} must not overlap the {min_next}-element row span"
        min_next += (dim - 1) * sy
    y_span = min_next

    if with_rstd:
        min_next = 1
        for sr, dim in sorted((sr, dim) for dim, _, _, sr in active):
            if sr < min_next:
                return None, f"{NAME}: inverse RMS row stride {sr} must not overlap the {min_next}-element span"
            min_next += (dim - 1) * sr
        rstd_span = min_next
    else:
        rstd_span = 1

    x_span = hidden + sum((dim - 1) * sx for dim, sx, _, _ in active)
    if max(x_span, y_span, rstd_span) >= 1 << 60:
        return None, f"{NAME}: addressed span exceeds the kernel's index range"

    active.sort(key=lambda item: (item[1] == 0, item[1], item[2], item[3]))
    coalesced = [active[0]]
    for dim, sx, sy, sr in active[1:]:
        d_in, sx_in, sy_in, sr_in = coalesced[-1]
        if sx == sx_in * d_in and sy == sy_in * d_in and (not with_rstd or sr == sr_in * d_in):
            coalesced[-1] = (d_in * dim, sx_in, sy_in, sr_in)
        else:
            coalesced.append((dim, sx, sy, sr))

    row_rank = len(coalesced)
    dims = tuple(dim for dim, *_ in coalesced[:-1])
    x_s = tuple(sx for _, sx, _, _ in coalesced)
    y_s = tuple(sy for _, _, sy, _ in coalesced)
    r_s = tuple(sr for _, _, _, sr in coalesced) if with_rstd else (1,) * row_rank

    rstd_strided = False
    if with_rstd:
        expect = 1
        for dim, _, _, sr in coalesced:
            if sr != expect:
                rstd_strided = True
                break
            expect *= dim

    return _RowLayout(rows, row_rank, dims, x_s, y_s, r_s, rstd_strided, x_span, y_span, rstd_span), None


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


def _check_device_buffer(native, index: int, uid: int, nbytes: int, align: int, expected_dtype, device: int, graph_described) -> int:
    ptr = native.pointer(index)
    if not ptr or ptr % align:
        raise ValueError(f"{NAME}: tensor UID {uid} requires a non-null {align}-byte aligned pointer")
    observed = native.observed_bytes(index)
    if 0 <= observed < nbytes:
        raise ValueError(f"{NAME}: tensor UID {uid} requires {nbytes} bytes, got {observed}")
    kind, ordinal = native.observed_device(index)
    if kind >= 0 and (kind != 2 or ordinal != device):
        raise ValueError(f"{NAME}: tensor UID {uid} must be on CUDA device {device}")
    if (not graph_described or index not in graph_described) and native.dtype(index) != expected_dtype:
        raise ValueError(f"{NAME}: tensor UID {uid} must match its declared dtype")
    return ptr


@dataclass(frozen=True)
class _Launch:
    """Resolved launch parameters for one decomposed row layout: cached so repeated overrides skip scheduling."""

    compiled: object
    entry: object
    grid: int
    rows: int
    row_rank: int
    rstd_strided: bool
    dims: tuple[int, ...]
    x_strides: tuple[int, ...]
    y_strides: tuple[int, ...]
    rstd_strides: tuple[int, ...]
    x_ld: int
    y_ld: int
    rstd_ld: int
    x_bytes: int
    y_bytes: int
    rstd_bytes: int
    x_align: int
    w_align: int
    y_align: int


class _BatchInvariantRmsNormPlan(CompiledPlan):
    takes_variant_pack = True

    #: Execute geometries remembered per plan; a serving loop sees one per batch size.
    MAX_LAUNCHES = 4096

    def __init__(self, op: _RmsNorm, kernels, overrides: bool, device: int, part: Part, sm_count: int, max_row_rank: int):
        """``kernels`` maps ``(placement, row_rank, rstd_strided)`` to compiled kernels; ``overrides`` admits shape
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
        self._x_uid = op.x.uid
        self._w_uid = op.scale.uid
        self._y_uid = op.y.uid
        self._r_uid = op.rstd.uid if op.rstd is not None else None
        self._e_uid = op.eps.uid
        self._x_dtype = _dlpack_code_bits(op.x.get_data_type())
        self._w_dtype = _dlpack_code_bits(op.scale.get_data_type())
        self._y_dtype = _dlpack_code_bits(op.y.get_data_type())
        self._r_dtype = _dlpack_code_bits(op.rstd.get_data_type()) if op.rstd is not None else None
        self._eps_dtype = _dlpack_code_bits(op.eps.get_data_type())
        self._slots = None
        self._launches = {}
        self.declared = self._make_launch(op.layout)

    def _make_launch(self, layout: _RowLayout) -> _Launch:
        from ._schedule import schedule_for

        schedule = schedule_for(self.cls, layout.rows, self.part, self.sm_count)
        compiled_rank = 1 if layout.row_rank == 1 else self.max_row_rank
        compiled = self.kernels[(schedule.knobs, compiled_rank, layout.rstd_strided)]
        config = compiled.config
        if compiled_rank == 1:
            dims = ()
            x_strides = layout.x_strides
            y_strides = layout.y_strides
            rstd_strides = layout.rstd_strides
            x_ld = x_strides[0]
            y_ld = y_strides[0]
            rstd_ld = rstd_strides[0]
        else:
            pad = compiled_rank - layout.row_rank
            if pad > 0:
                dims = layout.dims + (1,) * pad
                x_strides = layout.x_strides[:-1] + (0,) * pad + (layout.x_strides[-1],)
                y_strides = layout.y_strides[:-1] + (0,) * pad + (layout.y_strides[-1],)
                rstd_strides = layout.rstd_strides[:-1] + (0,) * pad + (layout.rstd_strides[-1],)
            else:
                dims = layout.dims
                x_strides = layout.x_strides
                y_strides = layout.y_strides
                rstd_strides = layout.rstd_strides
            x_ld = 0
            y_ld = 0
            rstd_ld = 1
        return _Launch(
            compiled,
            compiled.entry,
            schedule.grid,
            layout.rows,
            compiled_rank,
            layout.rstd_strided,
            dims,
            x_strides,
            y_strides,
            rstd_strides,
            x_ld,
            y_ld,
            rstd_ld,
            ELEMENT_BYTES[self.op.in_dtype] * layout.x_span,
            ELEMENT_BYTES[self.op.out_dtype] * layout.y_span,
            4 * layout.rstd_span,
            config.x_align,
            config.w_align,
            config.y_align,
        )

    def _resolve_slots(self, uids):
        index_of = {uid: idx for idx, uid in enumerate(uids)}
        slots = (
            uids,
            index_of[self._x_uid],
            index_of[self._w_uid],
            index_of[self._y_uid],
            index_of[self._r_uid] if self._r_uid is not None else -1,
            index_of[self._e_uid],
        )
        self._slots = slots
        return slots

    def _resolve_override(self, native, overridden, xi: int, wi: int, yi: int, ri: int, ei: int) -> _Launch:
        if not self.overrides:
            raise ValueError(f"{NAME}: shape overrides require a graph built with is_override_shape_enabled=True")
        if wi in overridden:
            raise ValueError(f"{NAME}: the scale takes no shape override")
        if ei in overridden:
            raise ValueError(f"{NAME}: the epsilon takes no shape override")
        op = self.op
        if xi in overridden:
            x_shape = tuple(native.shape(xi))
            x_stride = tuple(native.stride(xi))
        else:
            x_shape = op.x_dims
            x_stride = op.x_strides
        if yi in overridden:
            y_shape = tuple(native.shape(yi))
            y_stride = tuple(native.stride(yi))
        else:
            y_shape = op.x_dims
            y_stride = op.y_strides
        if ri >= 0:
            if ri in overridden:
                r_shape = tuple(native.shape(ri))
                r_stride = tuple(native.stride(ri))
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
        if ri >= 0:
            expected_r_shape = tuple(1 if i in op.norm_axes_set else x_shape[i] for i in range(op.rank))
            if r_shape != expected_r_shape or len(r_stride) != op.rank:
                raise ValueError(f"{NAME}: the inverse RMS must match the row axes of X, expected {list(expected_r_shape)}, got {list(r_shape)}")

        layout, reason = _decompose_rows(op.row_axes, x_shape, x_stride, y_stride, r_stride, op.hidden, op.vector, ri >= 0)
        if reason:
            raise ValueError(reason)
        launch = self._make_launch(layout)
        if len(self._launches) >= self.MAX_LAUNCHES:
            self._launches.clear()
        self._launches[key] = launch
        return launch

    def get_workspace_size(self) -> int:
        return 0

    def execute(self, graph, pack, ctx):
        if ctx.context is not None:
            raise ValueError(f"{NAME} takes no context")
        device = self.device
        if pack.device != device:
            raise ValueError(f"{NAME}: plan was built for device {device}, attempted execute on device {pack.device}")
        uids = pack.uids
        slots = self._slots
        if slots is None or slots[0] is not uids:
            slots = self._resolve_slots(uids)
        _, xi, wi, yi, ri, ei = slots

        native = pack.native
        overridden = pack.overridden
        launch = self._resolve_override(native, overridden, xi, wi, yi, ri, ei) if overridden else self.declared

        graph_described = pack.graph_described
        x_ptr = _check_device_buffer(native, xi, self._x_uid, launch.x_bytes, launch.x_align, self._x_dtype, device, graph_described)
        w_ptr = _check_device_buffer(native, wi, self._w_uid, self.w_bytes, launch.w_align, self._w_dtype, device, graph_described)
        y_ptr = _check_device_buffer(native, yi, self._y_uid, launch.y_bytes, launch.y_align, self._y_dtype, device, graph_described)

        x_hi = x_ptr + launch.x_bytes
        w_hi = w_ptr + self.w_bytes
        y_hi = y_ptr + launch.y_bytes
        if (y_ptr < x_hi and x_ptr < y_hi) or (y_ptr < w_hi and w_ptr < y_hi):
            raise ValueError(f"{NAME}: outputs must be disjoint from each other and from the inputs")
        if ri >= 0:
            r_ptr = _check_device_buffer(native, ri, self._r_uid, launch.rstd_bytes, 4, self._r_dtype, device, graph_described)
            r_hi = r_ptr + launch.rstd_bytes
            if (r_ptr < x_hi and x_ptr < r_hi) or (r_ptr < w_hi and w_ptr < r_hi) or (r_ptr < y_hi and y_ptr < r_hi):
                raise ValueError(f"{NAME}: outputs must be disjoint from each other and from the inputs")
        else:
            r_ptr = 0

        e_ptr = native.pointer(ei)
        e_kind, _ = native.observed_device(ei)
        wrong_dtype = (not graph_described or ei not in graph_described) and native.dtype(ei) != self._eps_dtype
        if not e_ptr or e_kind not in (-1, 1) or 0 <= native.observed_bytes(ei) < 4 or wrong_dtype:
            raise ValueError(f"{NAME}: epsilon must be a host FP32 scalar")
        eps = ctypes.c_float.from_address(e_ptr).value

        stream = require_stream(ctx.stream, NAME)
        entry = launch.entry
        if launch.row_rank == 1:
            if entry is not None:
                if launch.rstd_strided:
                    entry(x_ptr, w_ptr, y_ptr, r_ptr, launch.rows, launch.x_ld, launch.y_ld, launch.rstd_ld, eps, launch.grid, stream)
                else:
                    entry(x_ptr, w_ptr, y_ptr, r_ptr, launch.rows, launch.x_ld, launch.y_ld, eps, launch.grid, stream)
            else:
                launch.compiled.execute(x_ptr, w_ptr, y_ptr, r_ptr, launch.rows, launch.x_ld, launch.y_ld, eps, launch.grid, stream, launch.rstd_ld)
        elif entry is not None:
            if launch.rstd_strided:
                entry(x_ptr, w_ptr, y_ptr, r_ptr, launch.rows, launch.dims, launch.x_strides, launch.y_strides, launch.rstd_strides, eps, launch.grid, stream)
            else:
                entry(x_ptr, w_ptr, y_ptr, r_ptr, launch.rows, launch.dims, launch.x_strides, launch.y_strides, eps, launch.grid, stream)
        else:
            launch.compiled.execute_nd(
                x_ptr, w_ptr, y_ptr, r_ptr, launch.rows, launch.dims, launch.x_strides, launch.y_strides, eps, launch.grid, stream, launch.rstd_strides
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
            rstd_modes = (False, True) if with_rstd else (False,)
            specs = {(k, rr, rs) for k in reachable(cls, part, sm_count) for rr in ranks for rs in rstd_modes}
        else:
            max_row_rank = op.layout.row_rank
            specs = {(schedule.knobs, op.layout.row_rank, op.layout.rstd_strided)}
        kernels = {
            (k, rr, rs): compile_config(make_config(cls, k, op.w_dtype, op.out_dtype, with_rstd, row_rank=rr, rstd_strided=rs), device) for k, rr, rs in specs
        }
        return _BatchInvariantRmsNormPlan(op, kernels, overrides, device, part, sm_count, max_row_rank)
