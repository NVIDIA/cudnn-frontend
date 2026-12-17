# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph engine of the collective nodes: ``pygraph.all_reduce``, ``reduce_scatter``, ``reduce``, ``all_gather``,
``all_to_all``, ``broadcast``, ``gather`` and ``scatter``.

A graph holds one collective node. Its input and output are dense row-major device tensors of one dtype (bf16, f16 or
f32 for the reducing nodes; any whole-byte dtype for the copying ones); the node's ``group`` attribute is a
``torch.distributed`` process group (absent: the default group) and ``root`` a rank of it. Every rank builds the same
graph. An output that lands on the root only (reduce, gather) is left untouched on the other ranks. The input and the
output may be the same buffer for all_reduce, reduce and broadcast; otherwise every operand and the workspace are
disjoint.
"""

from dataclasses import dataclass
from typing import Any

from cudnn import behavior_note, data_type, numerical_note, tensor_reordering
from cudnn.datatypes import _dlpack_code_bits, _library_type
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import device as devices
from cudnn.frost.workspace import Workspace, check_workspace_device
from cudnn.graph_types import Tensor, storage_slot_bytes

from ._plan import NAME, make_plan, require_fold_dsl
from ._spec import KINDS, REDUCING, ROOTED, output_dims

_KINDS = {kind.upper(): kind for kind in KINDS}  # NodeType name -> collective
_IN_PLACE = frozenset(("all_reduce", "reduce", "broadcast"))
_REDUCE_DTYPES = {data_type.BFLOAT16: "bf16", data_type.HALF: "f16", data_type.FLOAT: "f32"}


@dataclass(frozen=True)
class _Collective:
    kind: str
    x: Tensor
    y: Tensor
    dtype: Any  # the REDUCE dtype name, or None for a copying node
    elem_bytes: int
    group: Any
    root: int


def _dense(tensor):
    """Row-major compact strides, ignoring the stride of an extent-1 dimension."""
    step = 1
    for extent, stride in reversed(list(zip(tensor.dim, tensor.stride))):
        if extent != 1 and stride != step:
            return False
        step *= extent
    return True


def _match(graph) -> _Collective:
    nodes = graph.nodes
    if len(nodes) != 1 or nodes[0].node_type.name not in _KINDS:
        raise NotImplementedError(f"{NAME} serves a graph of exactly one collective node")
    if any(graph._cpp_graph_kwargs.get(key) for key in ("is_dynamic_shape_enabled", "is_override_shape_enabled")):
        raise NotImplementedError(f"{NAME} requires fixed shapes")
    node = nodes[0]
    kind = _KINDS[node.node_type.name]
    x, y = node.inputs.get("input"), node.outputs.get("output")
    if x is None or y is None or not x.dim:
        raise NotImplementedError(f"{NAME}: {kind} needs its input, with dims, and its output")
    from . import _transport

    group = node.params.get("group")
    try:
        _, world = _transport.membership(group)
    except (RuntimeError, TypeError, ValueError) as error:
        raise NotImplementedError(f"{NAME}: {error}") from None
    root = node.params.get("root", 0)
    if kind in ROOTED and (isinstance(root, bool) or not isinstance(root, int) or not 0 <= root < world):
        raise NotImplementedError(f"{NAME}: {kind} root must be a rank of the group, 0 <= root < {world}; got {root!r}")
    # Before the layout checks: a leading extent that does not split over the group leaves the output without dims.
    try:
        expected = output_dims(kind, x.dim, world)
    except ValueError as error:
        raise NotImplementedError(f"{NAME}: {error}") from None
    if list(y.dim or ()) != expected:
        raise NotImplementedError(f"{NAME}: {kind} over {world} ranks maps input dims {list(x.dim)} to {expected}; the output declares {list(y.dim or ())}")
    for tensor in (x, y):
        if tensor.is_virtual or tensor.is_pass_by_value or tensor.ragged_offset is not None:
            raise NotImplementedError(f"{NAME}: {kind} takes device tensors in and out (tensor {tensor.name!r})")
        if tensor.reordering_type not in (None, tensor_reordering.NONE):
            raise NotImplementedError(f"{NAME}: {kind} takes tensors without storage reordering (tensor {tensor.name!r})")
        if not tensor.dim or not tensor.stride or not _dense(tensor):
            raise NotImplementedError(f"{NAME}: {kind} takes dense row-major tensors; {tensor.name!r} has dims {tensor.dim}, strides {tensor.stride}")
    dtype = x.get_data_type()
    if y.get_data_type() != dtype:
        raise NotImplementedError(f"{NAME}: {kind} needs one dtype in and out; got {dtype} and {y.get_data_type()}")
    elem_bytes = storage_slot_bytes(dtype)
    if elem_bytes is None or dtype == data_type.FP4_E2M1:
        raise NotImplementedError(f"{NAME}: {kind} moves whole-byte elements; got {dtype}")
    reduce_dtype = None
    if kind in REDUCING:
        reduce_dtype = _REDUCE_DTYPES.get(dtype)
        if reduce_dtype is None:
            raise NotImplementedError(f"{NAME}: {kind} adds BF16, FP16 or FP32 tensors; got {dtype}")
        if node.compute_data_type is not None and _library_type(node.compute_data_type) != data_type.FLOAT:
            raise NotImplementedError(f"{NAME}: {kind} adds in FP32; got compute data type {node.compute_data_type}")
    return _Collective(kind, x, y, reduce_dtype, elem_bytes, group, root)


def _span(tensor, elem_bytes):
    count = 1
    for extent in tensor.dim:
        count *= int(extent)
    return count * elem_bytes


def _layout(tensor):
    return tuple((int(size), int(step)) for size, step in zip(tensor.dim, tensor.stride) if size != 1)


class _CollectiveGraphPlan(CompiledPlan):
    takes_variant_pack = True

    def __init__(self, op, plan):
        self.op = op
        self.plan = plan
        code_bits = _dlpack_code_bits(op.x.get_data_type())
        out_align = 16 if plan.geometry.fold_rows and plan.geometry.vec > 1 else 1
        self.input = (op.x.uid, _span(op.x, op.elem_bytes), _layout(op.x), code_bits, 1)
        self.output = (op.y.uid, _span(op.y, op.elem_bytes), _layout(op.y), code_bits, out_align)

    def get_workspace_size(self):
        return self.plan.workspace_bytes

    def _buffer(self, pack, uid, nbytes, layout, code_bits, alignment):
        index = pack.index_of(uid)
        ptr = pack.native.pointer(index)
        if nbytes and (not ptr or ptr % alignment):
            raise ValueError(f"{NAME}: tensor UID {uid} requires a non-null {alignment}-byte aligned pointer")
        observed = pack.observed_bytes(index)
        if 0 <= observed < nbytes:
            raise ValueError(f"{NAME}: tensor UID {uid} requires {nbytes} bytes, got {observed}")
        kind, ordinal = pack.observed_device(index)
        if kind >= 0 and (kind != 2 or ordinal != self.plan.device):
            raise ValueError(f"{NAME}: tensor UID {uid} must be on CUDA device {self.plan.device}")
        if index not in pack.graph_described:
            actual = tuple((int(s), int(t)) for s, t in zip(pack.native.shape(index), pack.native.stride(index)) if s != 1)
            if actual != layout:
                raise ValueError(f"{NAME}: tensor UID {uid} must match its declared shape and strides")
            if pack.native.dtype(index) != code_bits:
                raise ValueError(f"{NAME}: tensor UID {uid} must match its declared dtype")
        return ptr, ptr + nbytes

    def execute(self, graph, pack, ctx):
        plan = self.plan
        if pack.overridden or ctx.context is not None:
            raise ValueError(f"{NAME} requires its declared tensor geometry and takes no context")
        if pack.device != plan.device:
            raise ValueError(f"{NAME}: plan was built for device {plan.device}, attempted execute on device {pack.device}")
        x = self._buffer(pack, *self.input)
        y = self._buffer(pack, *self.output)
        spans = [x, y]
        workspace = 0
        if plan.workspace_bytes:
            Workspace.over(pack, plan.workspace_bytes, NAME, align=16)
            check_workspace_device(ctx.workspace, pack.workspace, plan.device, NAME)
            workspace = pack.workspace
            spans.append((workspace, workspace + plan.workspace_bytes))
        in_place = x == y and self.op.kind in _IN_PLACE
        for i, (begin, end) in enumerate(spans):
            for j in range(i):
                lo, hi = spans[j]
                if begin < hi and lo < end and not (in_place and (i, j) == (1, 0)):
                    raise ValueError(
                        f"{NAME}: the input, the output and the workspace must be disjoint"
                        + (" (or the input and output identical)" if self.op.kind in _IN_PLACE else "")
                    )
        plan.run(x[0], y[0], workspace, require_stream(ctx.stream, NAME))


class BatchInvariantCollectiveEngine(BaseEngine):
    name = NAME
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)
    numerical_notes = (numerical_note.BATCH_INVARIANT,)

    def get_behavior_notes(self, graph, plan):
        # Only a reducing collective compiles a kernel; a copying one runs the process group's own copies.
        try:
            op = graph._facts_for(_match)
        except NotImplementedError:
            return self.behavior_notes
        return self.behavior_notes if op.kind in REDUCING else ()

    def check_support(self, graph):
        self._operation(graph)

    def _operation(self, graph):
        op = graph._facts_for(_match)
        if op.kind in REDUCING:
            require_fold_dsl(devices.current_device())  # ImportError naming the version is a decline
        return op

    def build_plan(self, graph, plan, ctx=None):
        if plan.knobs:
            raise NotImplementedError(f"{NAME} accepts no tuning knobs")
        op = self._operation(graph)
        device = devices.current_device()
        return _CollectiveGraphPlan(op, make_plan(op.kind, op.group, op.root, op.dtype, op.elem_bytes, op.x.dim, device))


def CommunicationEngines(ids):
    """The communication engines the manifest asked for, with the ids it assigned."""
    out = []
    if NAME in ids:
        engine = BatchInvariantCollectiveEngine()
        engine.engine_id = ids[NAME]
        out.append(engine)
    return out
