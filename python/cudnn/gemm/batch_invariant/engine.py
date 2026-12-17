# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-reduction matmul engines for batch-invariant forward graphs."""

from dataclasses import dataclass

from cudnn import behavior_note, data_type, numerical_note, tensor_reordering
from cudnn.datatypes import _dlpack_code_bits, _library_type
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import device as devices
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state
from cudnn.frost.workspace import Workspace, check_workspace_device
from cudnn.graph_types import NodeType, Tensor, storage_geometry, storage_slot_bytes

from ._scaled_graph import ScaledMatmul, is_scaled, match_scaled

# A_WIDEN values (knobs.h) -> Geometry.widen
_WIDENS = {0: "prepass", 1: "kernel", 2: "tmem"}


@dataclass(frozen=True)
class GemmKnobs:
    """The engine's native knobs. ``widen``: where a BF16 activation of an FP32 weight is widened (``Geometry.widen``);
    None leaves it to the cost model. Every choice gives the same bits."""

    widen: str | None = None

    def to_public(self) -> dict:
        import cudnn

        if self.widen is None:
            return {}
        return {cudnn.knob_type.A_WIDEN: next(v for v, w in _WIDENS.items() if w == self.widen)}

    @classmethod
    def from_public(cls, public: dict) -> "GemmKnobs":
        import cudnn

        unknown = [k for k in public if k != cudnn.knob_type.A_WIDEN]
        if unknown:
            raise NotImplementedError(f"batch_invariant_gemm takes only the A_WIDEN knob, got {unknown}")
        value = int(public[cudnn.knob_type.A_WIDEN])
        if value not in _WIDENS:
            raise NotImplementedError(f"batch_invariant_gemm: A_WIDEN must be one of {sorted(_WIDENS)}, got {value}")
        return cls(widen=_WIDENS[value])


@dataclass(frozen=True)
class _Matmul:
    a: Tensor
    b: Tensor
    out: Tensor
    bias: Tensor | None
    m: int
    n: int
    k: int
    lda: int
    b_major: str
    out_fmt: str
    in_fmt: str = "bf16"


def _widens(op) -> bool:
    """tf32 with a BF16 activation: A is widened to FP32 on the way to the MMA."""
    return op.in_fmt == "tf32" and op.a.get_data_type() == data_type.BFLOAT16


def _match(graph) -> _Matmul | ScaledMatmul:
    nodes = graph.nodes
    if any(graph._cpp_graph_kwargs.get(key) for key in ("is_dynamic_shape_enabled", "is_override_shape_enabled")):
        raise NotImplementedError("batch_invariant_gemm requires fixed matrix shapes")
    if is_scaled(nodes):
        return match_scaled(nodes)
    if len(nodes) not in (1, 2) or nodes[0].node_type != NodeType.MATMUL:
        raise NotImplementedError("batch_invariant_gemm requires a supported GEMM")
    mm = nodes[0]
    if mm.params.get("enable_pdl"):
        raise NotImplementedError("batch_invariant_gemm supports PDL for mixed MXFP8/MXFP4 GEMM")
    if mm.params["padding"] != 0 or mm.compute_data_type is None or _library_type(mm.compute_data_type) != data_type.FLOAT:
        raise NotImplementedError("batch_invariant_gemm requires FP32 matmul computation and zero padding")
    a, b, out = mm.inputs["A"], mm.inputs["B"], mm.outputs["C"]
    shape_a, shape_b = tuple(a.dim), tuple(b.dim)
    if len(shape_a) not in (2, 3) or len(shape_b) != len(shape_a) or shape_a[:-2] not in ((), (1,)) or shape_b[:-2] != shape_a[:-2]:
        raise NotImplementedError("batch_invariant_gemm requires rank-2 matrices or singleton rank-3 batches")
    m, k = shape_a[-2:]
    kb, n = shape_b[-2:]
    if m <= 0 or min(k, n) <= 0 or k != kb or k % 8 or n % 8:
        raise NotImplementedError("batch_invariant_gemm requires M > 0 and positive matching K and N multiples of 8")
    if max(m, n, k) >= 2**31:
        raise NotImplementedError("batch_invariant_gemm exceeds the kernel's signed 32-bit shape or grid limits")
    matrix_shape = shape_a[:-2] + (m, n)
    if tuple(out.dim) != matrix_shape:
        raise NotImplementedError("batch_invariant_gemm requires a matmul output of shape (..., M, N)")

    bias = None
    if len(nodes) == 2:
        add = nodes[1]
        if add.node_type != NodeType.POINTWISE or add.params.get("mode") not in ("add", "bias"):
            raise NotImplementedError("batch_invariant_gemm supports a column bias after matmul")
        if (
            add.compute_data_type is None
            or _library_type(add.compute_data_type) != data_type.FLOAT
            or out.get_data_type() != data_type.FLOAT
            or not out.is_virtual
            or out.ragged_offset is not None
            or out.is_pass_by_value
            or out.reordering_type not in (None, tensor_reordering.NONE)
        ):
            raise NotImplementedError("batch_invariant_gemm requires a virtual FP32 accumulator and FP32 bias addition")
        first, second = add.inputs["IN_0"], add.inputs["IN_1"]
        if out is first:
            bias = second
        elif out is second:
            bias = first
        else:
            raise NotImplementedError("batch_invariant_gemm requires the matmul accumulator as an input to the bias addition")
        if tuple(bias.dim) not in ((n,), (1, n), (1, 1, n)) or bias.stride[-1] != 1:
            raise NotImplementedError("batch_invariant_gemm requires a contiguous bias vector broadcast over rows")
        out = add.outputs["OUT_0"]

    # FP32 weight: the TF32 class (the MMA rounds it to TF32, to nearest even); the activation is BF16 (widened exactly) or FP32
    in_fmt = "tf32" if b.get_data_type() == data_type.FLOAT else "bf16"
    if in_fmt == "tf32":
        if b_major_of(b, n, k) != "k":
            raise NotImplementedError("batch_invariant_gemm with an FP32 weight requires a K-major (N, K) weight")
        if bias is not None:
            raise NotImplementedError("batch_invariant_gemm with an FP32 weight takes no bias")
        for tensor in (a, b):
            if tensor.is_virtual or tensor.get_data_type() not in ((data_type.BFLOAT16, data_type.FLOAT) if tensor is a else (data_type.FLOAT,)):
                raise NotImplementedError("batch_invariant_gemm with an FP32 weight requires a BF16 or FP32 activation")
    else:
        for tensor in (a, b) + ((bias,) if bias is not None else ()):
            if tensor.is_virtual or tensor.get_data_type() != data_type.BFLOAT16:
                raise NotImplementedError("batch_invariant_gemm requires BF16 input and bias buffers")
    if out.is_virtual or out.get_data_type() not in (data_type.BFLOAT16, data_type.FLOAT):
        raise NotImplementedError("batch_invariant_gemm requires a BF16 or FP32 output buffer")
    for tensor in (a, b, out) + ((bias,) if bias is not None else ()):
        if tensor.is_pass_by_value or tensor.ragged_offset is not None or tensor.reordering_type not in (None, tensor_reordering.NONE):
            raise NotImplementedError("batch_invariant_gemm requires dense device tensors without storage reordering")
    if tuple(out.dim) != matrix_shape or out.stride[-1] != 1 or (m > 1 and out.stride[-2] != n):
        raise NotImplementedError("batch_invariant_gemm requires a row-major (..., M, N) output")
    lda = a.stride[-2] if m > 1 else k
    if a.stride[-1] != 1 or lda < k or lda % 8:
        raise NotImplementedError("batch_invariant_gemm requires row-major A with an aligned leading dimension")
    b_major = b_major_of(b, n, k)
    if b_major is None:
        raise NotImplementedError("batch_invariant_gemm requires compact row-major or column-major B")
    return _Matmul(a, b, out, bias, m, n, k, lda, b_major, "f32" if out.get_data_type() == data_type.FLOAT else "bf16", in_fmt)


def b_major_of(b, n, k):
    if tuple(b.stride[-2:]) == (n, 1):
        return "n"
    if tuple(b.stride[-2:]) == (1, k):
        return "k"
    return None


def _geometry(shape, strides):
    # The graph commonly describes a 2-D input with a leading singleton
    # batch. Neither the dimension nor its arbitrary stride addresses a byte.
    return tuple((size, step) for size, step in zip(shape, strides) if size != 1)


class _BatchInvariantGemmPlan(CompiledPlan):
    takes_variant_pack = True

    def __init__(self, op, kernel, device):
        self.kernel = kernel
        self.device = device

        def binding(tensor):
            dtype = tensor.get_data_type()
            shape, strides = storage_geometry(tensor.dim, tensor.stride, dtype)
            layout = _geometry(shape, strides)
            nbytes = storage_slot_bytes(dtype) * (1 + sum((size - 1) * step for size, step in layout))
            reordered = tensor.get_reordering_type() == tensor_reordering.F8_128x4
            # FP32 scalars and scales need 4 bytes; matrix operands and the output are TMA boxes.
            alignment = 4 if dtype == data_type.FLOAT and tensor not in (op.a, op.b, op.out) else 16
            if self.scaled and tensor is op.b and op.kind == "mxfp8_mxfp4" and devices.compute_capability(device) != (10, 7):
                # The SM100/SM103 TMA unpacking format requires a 32-byte weight base.
                alignment = 32
            return tensor.uid, nbytes, layout, _dlpack_code_bits(dtype), alignment, reordered

        self.scaled = isinstance(op, ScaledMatmul)
        extra = (op.sa, op.sb, op.alpha) if self.scaled else (op.bias,)
        self.inputs = [binding(t) for t in (op.a, op.b, *extra) if t is not None]
        self.output = binding(op.out)

    def get_workspace_size(self):
        return self.kernel.workspace_bytes

    def _buffer(self, pack, uid, nbytes, layout, dtype, alignment, reordered):
        index = pack.index_of(uid)
        ptr = pack.native.pointer(index)
        if not ptr or ptr % alignment:
            raise ValueError(f"batch_invariant_gemm: tensor UID {uid} requires a non-null {alignment}-byte aligned pointer")
        observed = pack.observed_bytes(index)
        if observed >= 0 and observed < nbytes:
            raise ValueError(f"batch_invariant_gemm: tensor UID {uid} requires {nbytes} bytes, got {observed}")
        kind, ordinal = pack.observed_device(index)
        if kind >= 0 and (kind != 2 or ordinal != self.device):
            raise ValueError(f"batch_invariant_gemm: tensor UID {uid} must be on CUDA device {self.device}")
        if index not in pack.graph_described:
            actual = _geometry(pack.native.shape(index), pack.native.stride(index))
            if reordered:
                # F8_128x4 is a physical byte layout. Producers can present its
                # contiguous storage as a flat blob or a transpose of a matrix.
                extent = 1
                for size, stride in sorted(actual, key=lambda axis: axis[1]):
                    if stride != extent:
                        raise ValueError(f"batch_invariant_gemm: reordered scale UID {uid} requires a dense buffer")
                    extent *= size
                if extent < nbytes:
                    raise ValueError(f"batch_invariant_gemm: reordered scale UID {uid} requires {nbytes} bytes, got {extent}")
            elif actual != layout:
                raise ValueError(f"batch_invariant_gemm: tensor UID {uid} must match its declared shape and strides")
            if pack.native.dtype(index) != dtype:
                raise ValueError(f"batch_invariant_gemm: tensor UID {uid} must match its declared dtype")
        return ptr, ptr + nbytes

    def execute(self, graph, pack, ctx):
        if pack.overridden or ctx.context is not None:
            raise ValueError("batch_invariant_gemm requires its declared tensor geometry and takes no context")
        if pack.device != self.device:
            raise ValueError(f"batch_invariant_gemm: plan was built for device {self.device}, attempted execute on device {pack.device}")
        reads = [self._buffer(pack, *desc) for desc in self.inputs]
        out = self._buffer(pack, *self.output)
        writes = [out]
        if self.kernel.workspace_bytes:
            Workspace.over(pack, self.kernel.workspace_bytes, "batch_invariant_gemm", align=16)
            check_workspace_device(ctx.workspace, pack.workspace, self.device, "batch_invariant_gemm")
            writes.append((pack.workspace, pack.workspace + self.kernel.workspace_bytes))
        for i, (begin, end) in enumerate(writes):
            if any(begin < hi and lo < end for lo, hi in reads + writes[:i]):
                raise ValueError("batch_invariant_gemm: output and workspace must be disjoint from each other and all inputs")
        stream = require_stream(ctx.stream, "batch_invariant_gemm")
        if self.scaled:
            self.kernel.execute(reads[0][0], reads[1][0], out[0], reads[2][0], reads[3][0], reads[4][0] if len(reads) == 5 else None, pack.workspace, stream)
        else:
            self.kernel.execute(reads[0][0], reads[1][0], out[0], reads[2][0] if len(reads) == 3 else None, pack.workspace, stream)


class BatchInvariantGemmEngine(BaseEngine):
    name = "batch_invariant_gemm"
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)
    numerical_notes = (numerical_note.BATCH_INVARIANT, numerical_note.TENSOR_CORE)

    def get_numerical_notes(self, graph, plan):
        # An FP32 weight is read as TF32: the backend's vocabulary for that is DOWN_CONVERT_INPUTS.
        try:
            op = graph._facts_for(_match)
        except NotImplementedError:
            return self.numerical_notes
        return self.numerical_notes + ((numerical_note.DOWN_CONVERT_INPUTS,) if getattr(op, "in_fmt", "bf16") == "tf32" else ())

    def check_support(self, graph):
        self._operation(graph)

    def knobs_to_public(self, knobs) -> dict:
        if isinstance(knobs, GemmKnobs):
            return knobs.to_public()
        return super().knobs_to_public(knobs)

    def knobs_from_public(self, public: dict):
        return GemmKnobs.from_public(public) if public else None

    def _operation(self, graph):
        op = graph._facts_for(_match)
        device = devices.current_device()
        cc = devices.compute_capability(device)
        if cc not in ((9, 0), (10, 0), (10, 3), (10, 7)):
            raise NotImplementedError(f"batch_invariant_gemm requires SM90, SM100, SM103 or SM107, got {cc}")
        if not cutedsl_state()[0]:
            raise NotImplementedError("batch_invariant_gemm requires nvidia-cutlass-dsl >= 4.8.0")
        reason = cutedsl_requirement_error("batch_invariant_gemm", (4, 8, 0)) or cutedsl_arch_requirement_error(cc)
        if reason:
            raise NotImplementedError(reason)
        if cc == (9, 0):
            if isinstance(op, ScaledMatmul):
                if op.kind != "per_tensor_fp8":
                    raise NotImplementedError("batch_invariant_gemm on SM90 supports BF16 and per-tensor scaled FP8 matmul; block-scaled formats need SM100+")
                if op.b_major != "k":
                    raise NotImplementedError("batch_invariant_gemm FP8 on SM90 requires a K-major (N, K) weight")
            elif op.in_fmt != "bf16":
                raise NotImplementedError("batch_invariant_gemm on SM90 supports BF16 matmul only; an FP32 weight (TF32) needs SM100+")
            from ._sm90.schedule import sm90_schedule

            sm90_schedule(op.m, op.n, op.k, device, op.in_fmt)
        elif isinstance(op, ScaledMatmul):
            from ._quantized.config import schedule_for as scaled_schedule

            if op.kind == "mxfp8_mxfp4" and cc != (10, 7) and op.k % 128:
                raise NotImplementedError("batch_invariant_gemm mixed MXFP8/MXFP4 on SM100/SM103 requires K aligned to 128")
            scaled_schedule(op, device)
        else:
            from ._schedule import select_schedule

            select_schedule(op.m, op.n, op.k, op.b_major, device, in_fmt=op.in_fmt, widen_a=_widens(op))
        return op

    def build_plan(self, graph, plan, ctx=None):
        knobs = plan.knobs if plan is not None else None
        if isinstance(knobs, dict):  # a replayed public record, not yet converted
            knobs = self.knobs_from_public(knobs)
        widen = knobs.widen if knobs is not None else None
        # a native GemmKnobs skips from_public; an unknown mode would launch without any widen and read BF16 storage as TF32
        if widen is not None and widen not in _WIDENS.values():
            raise NotImplementedError(f"batch_invariant_gemm: A_WIDEN mode must be one of {sorted(_WIDENS.values())}, got {widen!r}")
        op = self._operation(graph)
        if widen is not None and (isinstance(op, ScaledMatmul) or not _widens(op)):
            raise NotImplementedError("batch_invariant_gemm: A_WIDEN applies to an FP32 weight with a BF16 activation only")
        device = devices.current_device()
        if isinstance(op, ScaledMatmul):
            from .quantized import build

            kernel = build(op, device)
        else:
            from .kernel import build

            kernel = build(op.m, op.n, op.k, op.lda, op.b_major, op.bias is not None, device, op.out_fmt, op.in_fmt, _widens(op), widen)
        return _BatchInvariantGemmPlan(op, kernel, device)
