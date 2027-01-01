# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional gather fusion with a caller-workspace materialization alternative.

A route is prepared from an independent graph snapshot. Declining a fused
loader never consumes or rewrites the graph that the next route analyzes.
"""

from dataclasses import dataclass, replace
from math import prod

from cudnn.graph_types import Tensor
from cudnn.frost import buffers
from cudnn.frost.execution import BufferBinding, ExecutionStep, SequentialPlan, VariantPackPlan

from .dtypes import DTYPE_BYTES
from .fusion_ir import IndexMap, Dtype, FusionChain
from .graph_analyzer import (
    _graph_shapes_fixed,
    _graph_dynamic_shapes,
    GemmBinding,
    _analyze_state,
    _state_from_graph,
    _operand_view_path,
    _reachable_recorded_ops,
)
from .layouts import OperandView, checked_layout

_BUFFER_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32", "int32": "int32", "int64": "int64"}


@dataclass(frozen=True)
class GatherStage:
    source: Tensor
    indices: Tensor
    output: Tensor
    access: IndexMap
    source_stride: tuple[int, ...]
    indices_stride: tuple[int, ...]
    output_stride: tuple[int, ...]
    dtype: Dtype
    indices_dtype: Dtype
    observable: bool
    source_view: OperandView | None = None
    indices_view: OperandView | None = None

    @property
    def indices_shape(self):
        return self.indices_view.target_shape if self.indices_view is not None else tuple(self.indices.get_dim())


@dataclass(frozen=True)
class ExecutionRoute:
    chain: FusionChain | None
    binding: GemmBinding
    gathers: tuple[GatherStage, ...] = ()


def execution_routes(graph):
    """Yield fused first, then an independently analyzed materialized route.

    Invalid public gather contracts are errors, not optimization misses. Each
    route's storage/backend restrictions may decline without invalidating the
    other. No device storage is allocated during analysis or compilation.
    """
    from cudnn._gemm_validate import validate_node

    for node in graph.nodes:
        if node.node_type.name == "GATHER":
            validate_node(node)
    state = _state_from_graph(graph)
    gathers = [op for op in state["ops"] if op.cudnn_name == "gather"]
    if not gathers:
        chain, binding = _analyze_state(state)
        yield ExecutionRoute(chain, binding)
        return
    fused_decline = None
    try:
        from .grouped_lowering import lower_gather_state

        chain, binding = lower_gather_state(state)
        reason = _binding_operand_stride_reject(chain, binding)
        if reason is not None:
            raise NotImplementedError(reason)
    except (NotImplementedError, ValueError) as exc:
        # Storage projections can decline a mathematically valid gather. The
        # unmodified snapshot below remains available to the materializer.
        fused_decline = str(exc)
    else:
        yield ExecutionRoute(chain, binding)
    if not _graph_shapes_fixed(graph):
        detail = f"; fused route declined: {fused_decline}" if fused_decline else ""
        raise NotImplementedError(
            f"materialized gather currently requires fixed graph shapes; dynamic/override graphs need a workspace shape contract{detail}"
        )
    meta = {tid: replace(m) for tid, m in state["tensor_meta"].items()}
    producers = {op.output: op for op in state["ops"]}

    def input_view(tid):
        source_id, steps, _ = _operand_view_path(tid, producers, meta)
        source = meta[source_id]
        if not source.is_input:
            raise NotImplementedError("materialized gather inputs must be graph inputs or earlier materialized gathers")
        view = OperandView.prepare(source.dim, source.stride, steps) if steps else None
        logical = replace(source, dim=view.target_shape, stride=view.target_stride) if view is not None else source
        return logical, view

    stages = []
    for op in gathers:
        source, source_view = input_view(op.inputs[0])
        indices, indices_view = input_view(op.inputs[1])
        out = meta[op.output]
        if source.dtype not in _BUFFER_DTYPES or out.dtype != source.dtype or indices.dtype not in ("int32", "int64"):
            raise NotImplementedError("materialized gather supports FP16/BF16/FP32/INT32/INT64 sources and INT32/INT64 indices without casting")
        access = IndexMap.take(indices.name, source.dim, indices.dim, dict(op.op_attrs)["axis"])
        for item in (source, indices, out):
            if len(item.dim) != len(item.stride) or any(s < 0 for s in item.stride):
                raise NotImplementedError("materialized gather requires nonnegative strides matching the tensor rank")
            span = 1 + sum((d - 1) * s for d, s in zip(item.dim, item.stride))
            if span * DTYPE_BYTES[item.dtype] > (1 << 63) - 1:
                raise NotImplementedError("materialized gather storage exceeds signed Int64 geometry")
        if out.dim != access.consumer_shape:
            raise ValueError("gather output shape does not match its access domain")
        checked_layout(out.dim, out.stride, context="gather output", writable=True)
        if (prod(out.dim) + 255) // 256 > (1 << 31) - 1:
            raise NotImplementedError("materialized gather exceeds CUDA's one-dimensional grid capacity")
        observable = out.output_index is not None
        stages.append(
            GatherStage(
                source.tensor,
                indices.tensor,
                out.tensor,
                access,
                source.stride,
                indices.stride,
                out.stride,
                source.dtype,
                indices.dtype,
                observable,
                source_view,
                indices_view,
            )
        )
        meta[op.output] = replace(out, is_input=True, output_index=None)
    remaining = _reachable_recorded_ops([op for op in state["ops"] if op.cudnn_name != "gather"], meta)
    if remaining:
        referenced = {tid for op in remaining for tid in (*op.inputs, op.output)}
        chain, binding = _analyze_state({**state, "ops": remaining, "tensor_meta": {tid: meta[tid] for tid in referenced}})
        if chain.has_moe:
            raise NotImplementedError("materialized gather currently composes with dense GEMM plans, not grouped routing")
        if any(meta[id(t)].dtype not in _BUFFER_DTYPES for t in binding.bound_tensors()):
            raise NotImplementedError("materialized gather GEMM binding currently supports FP16/BF16/FP32/INT32/INT64 buffers only")
        reason = _binding_operand_stride_reject(chain, binding)
        if reason is not None:
            raise NotImplementedError(reason)
    else:
        if not any(stage.observable for stage in stages):
            raise NotImplementedError("materialized gather graph has no observable output")
        chain, binding = None, GemmBinding()
    yield ExecutionRoute(chain, binding, tuple(stages))


def _binding_operand_stride_reject(chain, binding) -> str | None:
    """Reject a route whose declared/projected operand strides the template cannot bind.

    Both the grouped gather templates and the dense templates derive operand
    stride divisibility from the epilogue vector width and from the 16-byte
    ``problem_size`` stride contract.  A layout that breaks either contract
    passes graph validation and plan building, then fails inside the TVM FFI
    call on a ``problem_size`` or tensor-stride field.  Validate the projected
    declared layouts during preparation so the route declines before it is
    offered; dynamic/override graphs have no materialized fallback, so their
    declared layout must be valid too.
    """
    from .fusion_ir import MoeSwapAbSpec
    from .layouts import fold_batch_layout
    from .operand_contracts import kernel_operand_stride_reject, template_stride_contract

    if chain is None or isinstance(chain.moe, MoeSwapAbSpec):
        return None
    contract = template_stride_contract(chain)
    if contract is None:
        return None
    ab_stride_elems, out_vec_elems = contract
    views = {id(t): view for t, view in binding.operand_views}
    matrix_batches = {id(t): prefix for t, prefix in binding.matrix_batches}

    def projected(tensor, transposed):
        dim = tuple(int(d) for d in tensor.get_dim())
        stride = tuple(int(s) for s in tensor.get_stride())
        view = views.get(id(tensor))
        if view is not None:
            dim, stride = view.layout(dim, stride)
        if id(tensor) in matrix_batches:
            dim, stride = fold_batch_layout(dim, stride)
        if transposed and len(dim) >= 2:
            dim = (*dim[:-2], dim[-1], dim[-2])
            stride = (*stride[:-2], stride[-1], stride[-2])
        return dim, stride

    roles = (
        ("A", binding.a_operands, binding.a_transposed, False, chain.matmul.a_major),
        ("B", binding.b_operands, binding.b_transposed, True, chain.matmul.b_major),
    )
    for role, tensors, flags, is_b, major in roles:
        for i, tensor in enumerate(tensors):
            dim, stride = projected(tensor, bool(flags and flags[i]))
            if len(stride) != 3:
                return f"gather route requires a rank-3 {role} operand[{i}], got dim={dim}"
            # Kernel order is (M|N, K, L): A's normalized view is [L, M, K],
            # B's is [L, K, N].
            kernel_stride = (stride[2], stride[1], stride[0]) if is_b else (stride[1], stride[2], stride[0])
            reason = kernel_operand_stride_reject(
                f"{role} operand[{i}]",
                is_b=is_b,
                major=major,
                strides=kernel_stride,
                ab_stride_elems=ab_stride_elems,
                out_vec_elems=out_vec_elems,
            )
            if reason is not None:
                return f"gather route cannot bind {reason}"
    return None


def available_routes(graph):
    routes = []
    try:
        for route in execution_routes(graph):
            routes.append(route)
    except (NotImplementedError, ValueError):
        if not routes:
            raise
    return tuple(routes)


def _span(shape, stride):
    return 1 + sum((d - 1) * s for d, s in zip(shape, stride))


def render_gather(stage):
    """Lower the complete IndexMap through the shared integer renderer."""
    from .dtypes import DTYPE_TO_CUTLASS
    from .epilogue_codegen import _render_index_expr
    from .fusion_ir import IndexExpr

    shape = stage.access.consumer_shape
    coordinates = {i: f"((position // {prod(shape[i + 1:])}) % {d})" for i, d in enumerate(shape)}
    loads = []
    predicates = []

    def load(ref, coords, extent):
        if ref != stage.indices.get_name():
            raise ValueError("gather stage references an unbound index tensor")
        offset = " + ".join(f"({c}) * {s}" for c, s in zip(coords, stage.indices_stride))
        name = f"index_{len(loads)}"
        loads.append(f"        {name} = cutlass.Int64(indices.iterator[{offset}])")
        predicates.append(f"({name} >= 0) & ({name} < {extent})")
        return name

    source_coords = stage.access.lower(tuple(IndexExpr.coordinate(i) for i in range(len(shape))), lambda expr: _render_index_expr(expr, coordinates), load)
    source_offset = " + ".join(f"({c}) * {s}" for c, s in zip(source_coords, stage.source_stride))
    output_offset = " + ".join(f"cutlass.Int64({coordinates[i]}) * {s}" for i, s in enumerate(stage.output_stride))
    dtype, indices_dtype = DTYPE_TO_CUTLASS[stage.dtype], DTYPE_TO_CUTLASS[stage.indices_dtype]
    return f"""# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_tensor, make_fake_stream

@cute.kernel
def gather(source, indices, output):
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    position = cutlass.Int64(block) * 256 + thread
    if position < {prod(shape)}:
{chr(10).join(loads)}
        if {" & ".join(predicates)}:
            output.iterator[{output_offset}] = source.iterator[{source_offset}]
        else:
            output.iterator[{output_offset}] = {dtype}(0)

gather.set_name_prefix("cudnn")

@cute.jit
def launch(source, indices, output, stream):
    gather(source, indices, output).launch(grid=({(prod(shape) + 255) // 256}, 1, 1), block=(256, 1, 1), stream=stream)

def compile():
    return cute.compile(launch,
        make_fake_tensor({dtype}, ({_span(stage.access.producer_shape, stage.source_stride)},), (1,), assumed_align={DTYPE_BYTES[stage.dtype]}),
        make_fake_tensor({indices_dtype}, ({_span(stage.indices_shape, stage.indices_stride)},), (1,), assumed_align={DTYPE_BYTES[stage.indices_dtype]}),
        make_fake_tensor({dtype}, ({_span(shape, stage.output_stride)},), (1,), assumed_align={DTYPE_BYTES[stage.dtype]}),
        make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi")
"""


class MaterializedGatherPlan(SequentialPlan):
    """Gather-specific step preparation; shared execution owns workspace/guards."""

    def __init__(self, route, gemm=None):
        from functools import partial
        from .source_loader import _import_kernel
        from .graph_analyzer import _map_dtype
        from cudnn.frost.device import current_device

        if gemm is not None and hasattr(gemm, "lowered") and gemm.lowered is None:
            raise NotImplementedError(f"materialized GEMM has no executable binding: {gemm.declined}")
        self.route, self.gemm, self.chain = route, gemm, route.chain
        device = current_device()
        declarations = {}

        def declare(tensor, shape, strides, dtype, role):
            declaration = BufferBinding(tensor, shape, strides, dtype, role, tensor.get_name(), alignment=buffers.DTYPE_ITEMSIZE[dtype])
            previous = declarations.get(tensor)
            if previous is not None and previous != declaration:
                # An intermediate read retains the producer's storage role.
                if role == "input" and (previous.shape, previous.strides, previous.dtype) == (shape, strides, dtype):
                    return
                raise ValueError("gather execution has conflicting buffer declarations")
            declarations[tensor] = declaration

        for tensor in route.binding.bound_tensors():
            role = "output" if tensor in route.binding.outputs else "input"
            declare(tensor, tuple(tensor.get_dim()), tuple(tensor.get_stride()), _BUFFER_DTYPES[_map_dtype(tensor.get_data_type())], role)
        # Virtual gather values may already appear as downstream GEMM inputs.
        for stage in route.gathers:
            declarations.pop(stage.output, None)
        steps = []
        for number, stage in enumerate(route.gathers):
            for tensor, shape, strides, dtype, role in (
                (
                    stage.source,
                    stage.source_view.source_shape if stage.source_view else stage.access.producer_shape,
                    stage.source_view.source_stride if stage.source_view else stage.source_stride,
                    stage.dtype,
                    "input",
                ),
                (
                    stage.indices,
                    stage.indices_view.source_shape if stage.indices_view else stage.indices_shape,
                    stage.indices_view.source_stride if stage.indices_view else stage.indices_stride,
                    stage.indices_dtype,
                    "input",
                ),
                (stage.output, stage.access.consumer_shape, stage.output_stride, stage.dtype, "output" if stage.observable else "temporary"),
            ):
                declare(tensor, shape, strides, _BUFFER_DTYPES[dtype], role)
            kernel = _import_kernel(render_gather(stage)).compile()
            keys = (stage.source, stage.indices, stage.output)
            specs = tuple(declarations[key] for key in keys)

            def prepare_gather(values, scratch, stream, *, kernel=kernel, keys=keys, specs=specs):
                from cuda.bindings import driver

                carriers = tuple(buffers.DeviceView(buffers.data_ptr(values[key]), (spec.span,), spec.dtype, device) for key, spec in zip(keys, specs))
                cuda_stream = stream if isinstance(stream, driver.CUstream) else driver.CUstream(0 if stream is None else int(stream))
                return partial(kernel, *carriers, cuda_stream)

            steps.append(ExecutionStep(f"gather {number}", (stage.source, stage.indices), (stage.output,), prepare_gather))
        if gemm is not None:

            def prepare_gemm(values, scratch, stream):
                gemm_values = {tensor: values[tensor] for tensor in gemm.bound}
                validate = getattr(gemm, "validate_operands", None)
                if validate is not None:
                    validate(list(gemm_values.values()))
                validate_strides = getattr(gemm, "validate_operand_strides", None)
                if validate_strides is not None:
                    validate_strides(list(gemm_values.values()))
                return partial(gemm, gemm_values, workspace=scratch, stream=stream)

            output_keys = tuple(route.binding.outputs)
            input_keys = tuple(t for t in route.binding.bound_tensors() if t not in output_keys)
            steps.append(ExecutionStep("GEMM", input_keys, output_keys, prepare_gemm, int(getattr(gemm, "workspace_bytes", 0) or 0)))
        super().__init__(declarations.values(), steps, device=device, owner="materialized gather")
        self.binding = GemmBinding(a_operands=list(self.bound))


def probe_execution_plan(graph, config=None, *, backend):
    """Cheap admission across loader alternatives, without JIT or allocations."""
    backend._check_block_scale_sign(_state_from_graph(graph))

    backend.probe_cutedsl()
    reasons = []
    for route in available_routes(graph):
        if route.chain is None:
            if config is not None:
                raise NotImplementedError("standalone gather does not accept a GEMM tile config")
            return
        try:
            selected = config or backend.plan_config(route.chain, dynamic_shapes=_graph_dynamic_shapes(graph), shapes_fixed=_graph_shapes_fixed(graph))
            backend.probe_chain(route.chain, selected)
        except (NotImplementedError, ValueError) as exc:
            reasons.append(str(exc))
        else:
            return
    raise NotImplementedError("no fused or materialized gather plan: " + "; ".join(reasons))


def build_execution_plan(graph, config=None, *, knobs=None, backend):
    """The graph API and direct compiled-plan API share the same route selection."""
    backend._check_block_scale_sign(_state_from_graph(graph))

    backend.probe_cutedsl()
    reasons = []
    for route in available_routes(graph):
        try:
            if route.chain is None:
                if knobs is not None or config is not None:
                    raise NotImplementedError("standalone gather has no GEMM tile knobs or config")
                return MaterializedGatherPlan(route)
            selected = config or backend.plan_config(
                route.chain, knobs=knobs, dynamic_shapes=_graph_dynamic_shapes(graph), shapes_fixed=_graph_shapes_fixed(graph)
            )
            backend.probe_chain(route.chain, selected)
            compiled = backend.jit_from_chain(route.chain, route.binding, selected)
            return MaterializedGatherPlan(route, compiled) if route.gathers else VariantPackPlan(compiled)
        except (NotImplementedError, ValueError) as exc:
            reasons.append(str(exc))
    raise NotImplementedError("no fused or materialized gather plan: " + "; ".join(reasons))
