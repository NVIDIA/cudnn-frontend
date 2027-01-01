# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row gather -> matmul uses the existing grouped gather operand loader."""

from math import prod
from types import SimpleNamespace

import pytest
import torch
import cudnn

from cudnn._gemm_validate import validate_graph
from cudnn.gemm.frost.graph_analyzer import analyze_with_binding, _state_from_graph
from cudnn.gemm.frost.grouped_lowering import lower_gather_state
from cudnn.graph_types import NodeType
from cudnn.nodes import gather_shape

pytestmark = pytest.mark.L0


def _lowered_graph(graph):
    return lower_gather_state(_state_from_graph(graph))


def _stride(shape):
    return [prod(shape[i + 1 :]) for i in range(len(shape))]


def _graph(prefix=(), *, broadcast=False, dtype=cudnn.data_type.BFLOAT16, rows=37, k=136, n=128, source_rows=71):
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def tensor(shape, dt, name):
        return g.tensor(dim=list(shape), stride=_stride(shape), data_type=dt, name=name)

    source = tensor((source_rows, k), dtype, "cache")
    indices = tensor((*prefix, rows), cudnn.data_type.INT32, "indices")
    weight = tensor((*((1,) * len(prefix) if broadcast else prefix), k, n), dtype, "weight")
    gathered = g.gather(source, indices, axis=0, name="selected")
    out = g.matmul(gathered, weight, name="scores").set_output(True).set_data_type(dtype)
    for node in g.nodes:
        node.infer_properties(g.context)
    return g, source, indices, weight, gathered, out


@pytest.mark.parametrize("prefix", [(), (2,), (2, 3)])
@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_frost_row_gather_lowering(prefix, broadcast, dtype):
    g, source, indices, weight, gathered, out = _graph(prefix, broadcast=broadcast, dtype=dtype)
    valid = validate_graph(g)
    assert valid
    chain, binding = _lowered_graph(g)
    assert chain.moe.mode == "gather"
    assert chain.group_partition.rows_per_group == 37
    assert chain.moe.num_experts == (1 if broadcast else prod(prefix))
    assert chain.group_partition.offset_dtype is None
    assert chain.moe.num_groups == prod(prefix)
    assert chain.moe.num_experts == (1 if broadcast else prod(prefix))
    assert (chain.matmul.M, chain.matmul.K, chain.matmul.N) == (prod(prefix) * 37, 136, 128)
    assert binding.first_token_offset is None
    assert binding.token_index is indices
    assert binding.a_operands == [source]
    assert binding.b_operands == [weight]
    assert binding.outputs == [out]
    views = {id(t): v for t, v in binding.operand_views}
    assert views[id(indices)].target_shape == (1, prod(prefix) * 37, 1)
    assert source.get_dim() == [71, 136]
    assert gathered.get_dim() == [*prefix, 37, 136]
    assert [node.node_type for node in g.nodes] == [NodeType.GATHER, NodeType.MATMUL]
    assert not g._backend_lowerable()


@pytest.mark.parametrize("prefix", [(), (2,), (2, 3)])
@pytest.mark.parametrize("broadcast", [False, True])
def test_frost_gather_analysis_keeps_plain_gemm_semantics(prefix, broadcast):
    graph, source, indices, weight, gathered, output = _graph(prefix, broadcast=broadcast)
    original = tuple((node.node_type, tuple(node.inputs)) for node in graph.nodes)
    chain, binding = analyze_with_binding(graph)
    assert chain.moe is None
    assert chain.group_partition is None
    assert chain.source_access is None
    assert (chain.matmul.batch, chain.matmul.M, chain.matmul.K, chain.matmul.N) == (prod(prefix), 37, 136, 128)
    assert chain.matmul.b_batch == (1 if broadcast else prod(prefix))
    assert binding.a_operands == [gathered]
    assert binding.b_operands == [weight]
    assert binding.gather_inputs == ((source, indices, gathered),)
    assert binding.token_index is None
    (spec,) = chain.gathers
    assert spec.access.consumer_shape == (*prefix, 37, 136)
    assert spec.access.producer_shape == (71, 136)
    assert spec.indices == indices.get_name()
    lowered, _ = _lowered_graph(graph)
    assert not lowered.gathers
    assert chain.moe is None
    assert tuple((node.node_type, tuple(node.inputs)) for node in graph.nodes) == original
    from cudnn.gemm.frost.kernel_registry import select_template
    from cudnn.gemm.frost.tile_config import by_name

    with pytest.raises(NotImplementedError, match="execution-route lowering"):
        select_template(chain, by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1"))


@pytest.mark.parametrize("axis,side", [(0, "a"), (1, "a"), (0, "b"), (1, "b")])
def test_frost_gather_semantics_independent_of_fused_loader(axis, side):
    graph, source, indices, weight, selected, output = _materialization_graph(axis=axis, side=side, observed=True)
    chain, binding = analyze_with_binding(graph)
    assert chain.moe is None
    assert chain.group_partition is None
    assert binding.gather_inputs == ((source, indices, selected),)
    (spec,) = chain.gathers
    assert spec.observable
    assert spec.access.consumer_shape == tuple(selected.get_dim())
    assert spec.access.producer_shape == tuple(source.get_dim())
    assert spec.access.tensor_dependencies == frozenset({indices.get_name()})
    assert indices.get_data_type() == cudnn.data_type.INT64


@pytest.mark.parametrize("axis", [0, 1, -1, -2])
def test_frost_gather_logical_shape(axis):
    result = gather_shape((5, 7), (2, 3), axis)
    expected = [2, 3, 7] if axis in (0, -2) else [5, 2, 3]
    assert result == expected


@pytest.mark.parametrize(
    "case,reason",
    [
        ("axis", "axis=0"),
        ("dtype", "matching FP16/BF16"),
        ("int64", "INT32"),
        ("materialized", "virtual"),
        ("indices_stride", "contiguous"),
        ("output_overlap", "non-overlapping"),
        ("source_stride", "K-major"),
        ("partial_broadcast", "batch"),
    ],
)
def test_frost_row_gather_declines_unsupported(case, reason):
    g, source, indices, weight, gathered, out = _graph((2, 3))
    if case == "axis":
        g.nodes[0].params["axis"] = 1
    elif case == "dtype":
        weight.set_data_type(cudnn.data_type.FLOAT)
    elif case == "int64":
        indices.set_data_type(cudnn.data_type.INT64)
    elif case == "materialized":
        gathered.set_output(True)
    elif case == "indices_stride":
        indices.set_stride([222, 74, 2])
    elif case == "output_overlap":
        out.set_stride([0, 0, 0, 1])
    elif case == "source_stride":
        source.set_stride([1, 71])
    else:
        weight.set_dim([2, 1, 136, 128]).set_stride([136 * 128, 136 * 128, 128, 1])
    with pytest.raises((ValueError, NotImplementedError), match=reason):
        _lowered_graph(g)


def _row_pitch_graph(*, a_pitch, b_pitch, rows=128, k=128, n=128, **graph_kwargs):
    """``matmul(gather(source, indices), weight)`` with padded row pitches."""
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        **graph_kwargs,
    )
    source = graph.tensor(dim=[rows, k], stride=[a_pitch, 1], data_type=cudnn.data_type.BFLOAT16, name="source")
    indices = graph.tensor(dim=[rows], stride=[1], data_type=cudnn.data_type.INT32, name="indices")
    weight = graph.tensor(dim=[k, n], stride=[b_pitch, 1], data_type=cudnn.data_type.BFLOAT16, name="weight")
    gathered = graph.gather(source, indices, axis=0, name="selected")
    out = graph.matmul(gathered, weight, name="out").set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    return graph, source, indices, weight, out


@pytest.mark.parametrize(
    "a_pitch,b_pitch,routes",
    [(136, 128, [0, 1]), (129, 128, [1]), (136, 144, [0, 1]), (136, 129, None)],
)
def test_frost_gather_route_operand_stride_contract(a_pitch, b_pitch, routes):
    """Every offered route can bind its projected operand pitches; otherwise preparation declines."""
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, *_ = _row_pitch_graph(a_pitch=a_pitch, b_pitch=b_pitch)
    if routes is None:
        with pytest.raises(NotImplementedError, match=r"B operand\[0\] K stride 129"):
            available_routes(graph)
        return
    found = available_routes(graph)
    assert [len(route.gathers) for route in found] == routes
    if 0 in routes:
        assert found[0].chain.has_moe
    if 1 in routes:
        materialized = found[-1]
        assert materialized.chain is not None and not materialized.chain.has_moe


def test_frost_gather_row_major_b_pitch_matches_template_contract():
    """The extra B-stride divisibility comes from the template's ``sym_n``, not the 16-byte rule alone."""
    from cudnn.gemm.frost import arch_family
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, *_ = _row_pitch_graph(a_pitch=136, b_pitch=136)
    if arch_family.active_family() == "sm100":
        with pytest.raises(NotImplementedError, match=r"B operand\[0\] K stride 136 must be a multiple of 16 elements"):
            available_routes(graph)
    else:
        assert [len(route.gathers) for route in available_routes(graph)] == [0, 1]


@pytest.mark.parametrize("flag", ["is_dynamic_shape_enabled", "is_override_shape_enabled"])
@pytest.mark.parametrize("a_pitch,b_pitch", [(129, 128), (136, 129)])
def test_frost_gather_dynamic_or_override_rejects_unaligned_pitches(flag, a_pitch, b_pitch):
    """Dynamic and override graphs have no materialized route, so an unaligned declaration declines at preparation."""
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, *_ = _row_pitch_graph(a_pitch=a_pitch, b_pitch=b_pitch, **{flag: True})
    with pytest.raises(NotImplementedError, match="stride"):
        available_routes(graph)


@pytest.mark.parametrize("flag", ["is_dynamic_shape_enabled", "is_override_shape_enabled"])
def test_frost_gather_dynamic_or_override_keeps_aligned_fused_route(flag):
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, *_ = _row_pitch_graph(a_pitch=136, b_pitch=128, **{flag: True})
    routes = available_routes(graph)
    assert [len(route.gathers) for route in routes] == [0]
    assert routes[0].chain.has_moe


@pytest.mark.parametrize(
    "a_pitch,b_pitch,outcome",
    [(136, 128, "run"), (129, 128, "run"), (136, 144, "run"), (136, 129, "reject"), (136, 136, "family")],
)
def test_frost_gather_public_graph_handles_operand_pitches(a_pitch, b_pitch, outcome):
    """The public graph serves supported pitches natively and declines unsupported ones before execution."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12):
        pytest.skip("FROST GEMM requires Blackwell")
    if outcome == "family":
        from cudnn.gemm.frost import arch_family

        outcome = "reject" if arch_family.active_family() == "sm100" else "run"
    graph, source, indices, weight, out = _row_pitch_graph(a_pitch=a_pitch, b_pitch=b_pitch)
    graph.validate()
    graph.create_execution_plans([cudnn.heur_mode.A])
    if outcome == "reject":
        with pytest.raises((NotImplementedError, cudnn.cudnnGraphNotSupportedError)):
            graph.check_support()
            graph.build_plans()
        return
    graph.check_support()
    graph.build_plans()
    src = torch.empty_strided(source.dim, source.stride, device="cuda", dtype=torch.bfloat16).normal_()
    ids = torch.arange(128, device="cuda", dtype=torch.int32)
    w = torch.empty_strided(weight.dim, weight.stride, device="cuda", dtype=torch.bfloat16).normal_()
    y = torch.full(out.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    handle = cudnn.create_handle()
    stream = torch.cuda.Stream()
    cudnn.set_stream(handle, stream.cuda_stream)
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.execute({source: src, indices: ids, weight: w, out: y}, workspace, handle=handle)
        stream.synchronize()
        expected = (src.float() @ w.float()).to(torch.bfloat16)
        torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-2)
    finally:
        cudnn.destroy_handle(handle)


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("port", ["source", "weight"])
def test_frost_fused_gather_runtime_stride_change_rejected(port):
    """An execute-time stride override reaches the binder with live strides; reject before launch."""
    if not torch.cuda.is_available():
        pytest.skip("runtime binding requires CUDA")
    from cudnn.gemm.frost import compiler
    from cudnn.gemm.frost.graph_analyzer import _state_from_graph
    from cudnn.gemm.frost.grouped_lowering import lower_gather_state

    graph, source, indices, weight, out = _row_pitch_graph(a_pitch=128, b_pitch=128)
    chain, binding = lower_gather_state(_state_from_graph(graph))
    compiled = SimpleNamespace(chain=chain, binding=binding, _compiler=compiler, device=torch.cuda.current_device())
    src = torch.empty_strided((128, 128), (129 if port == "source" else 128, 1), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(128, device="cuda", dtype=torch.int32)
    w = torch.empty_strided((128, 128), (129 if port == "weight" else 128, 1), device="cuda", dtype=torch.bfloat16)
    y = torch.empty((128, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"can not bind|must be a multiple"):
        compiler._resolve_moe_variant_pack(compiled, {source: src, indices: ids, weight: w, out: y})


@pytest.mark.parametrize("pipeline", ["sm100", "sm120"])
def test_frost_row_gather_loader_selection(pipeline):
    from dataclasses import replace
    from cudnn.gemm.frost.kernel_registry import select_template
    from cudnn.gemm.frost.tile_config import by_name

    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1" if pipeline == "sm100" else "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2")
    g, *_ = _graph()
    chain, _ = _lowered_graph(g)
    template = select_template(chain, cfg)
    assert template.async_gather == (pipeline == "sm100")
    with pytest.raises(NotImplementedError, match="non-swapped"):
        select_template(chain, replace(cfg, swap_ab=True))


def test_frost_gather_validation():
    g, source, indices, _, gathered, _ = _graph()
    gathered.set_data_type(cudnn.data_type.FLOAT)
    with pytest.raises(ValueError, match="preserves"):
        validate_graph(g)
    gathered.set_data_type(source.get_data_type())
    indices.set_data_type(cudnn.data_type.FLOAT)
    with pytest.raises(ValueError, match="INT32 or INT64"):
        validate_graph(g)
    with pytest.raises(ValueError, match="axis"):
        gather_shape((5, 7), (2,), 2)


def test_frost_row_gather_runtime_projection_and_rejection():
    # Actual CUDA carriers, but no SM100 launch. Exercise the prepared transport
    # used by compiled plans independently of kernel availability.
    if not torch.cuda.is_available():
        pytest.skip("runtime carrier test requires CUDA")
    from cudnn.gemm.frost.compiler import _resolve_moe_variant_pack
    from cudnn.gemm.frost import compiler

    g, source, indices, weight, _, out = _graph((2, 3))
    chain, binding = _lowered_graph(g)
    compiled = SimpleNamespace(chain=chain, binding=binding, _compiler=compiler, device=torch.cuda.current_device())
    source_buf = torch.randn(source.get_dim(), device="cuda", dtype=torch.bfloat16)
    index_buf = torch.zeros(indices.get_dim(), device="cuda", dtype=torch.int32)
    weight_buf = torch.randn(weight.get_dim(), device="cuda", dtype=torch.bfloat16)
    output_buf = torch.full(out.get_dim(), float("nan"), device="cuda", dtype=torch.bfloat16)
    pack = {source: source_buf, indices: index_buf, weight: weight_buf, out: output_buf}
    resolved = _resolve_moe_variant_pack(compiled, pack)
    assert resolved[0][0].shape == (1, 71, 136)
    assert resolved[1][0].shape == (6, 128, 136)
    assert resolved[2][0].shape == (1, 222, 128)
    assert resolved[4] is None
    assert resolved[7].shape == (222,)
    assert resolved[0][0].data_ptr() == source_buf.data_ptr()
    # Native slots are the public graph execution transport; declarations stay
    # logical rank-N, while the prepared ABI view keeps the same addresses.
    from cudnn.frost.buffers import DTYPES, dtype_name

    native_pack = {}
    for tensor, value in pack.items():
        code, bits = DTYPES[dtype_name(value)]
        native_pack[tensor] = cudnn._pybind_module.make_operand_buffer(value.data_ptr(), list(value.shape), code, bits, compiled.device)
    native = _resolve_moe_variant_pack(compiled, native_pack)
    assert tuple(native[1][0].shape) == (6, 128, 136)
    assert native[1][0].data_ptr() == weight_buf.data_ptr()
    assert native[2][0].data_ptr() == output_buf.data_ptr()
    bad = dict(pack)
    bad[indices] = torch.zeros((2, 4, 37), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="source shape"):
        _resolve_moe_variant_pack(compiled, bad)
    bad[indices] = index_buf.float()
    with pytest.raises(ValueError, match="dtype"):
        _resolve_moe_variant_pack(compiled, bad)
    bad = dict(pack)
    bad[source] = source_buf.cpu()
    with pytest.raises(ValueError, match="device"):
        _resolve_moe_variant_pack(compiled, bad)
    bad = dict(pack)
    bad[source] = output_buf.reshape(-1)[: source_buf.numel()].view(source_buf.shape)
    with pytest.raises(ValueError, match="overlap"):
        _resolve_moe_variant_pack(compiled, bad)
    # Same-plan bindings stay valid after rejected calls.
    resolved = _resolve_moe_variant_pack(compiled, pack)
    assert resolved[10] == (222, 128, 136)


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("prefix,broadcast", [((), False), ((2, 3), True), pytest.param((2, 3), False, marks=pytest.mark.L1)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("public_api", [False, pytest.param(True, marks=pytest.mark.L1)])
def test_frost_row_gather_native_capture(prefix, broadcast, dtype, public_api):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("full GEMM qualification requires SM100/SM103")
    from cudnn.gemm.frost.compiler import jit_from_cudnn_graph
    from cudnn.gemm.frost.tile_config import by_name

    dt = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g, source, indices, weight, _, out = _graph(prefix, broadcast=broadcast, dtype=dt)
    cache = torch.randn(source.get_dim(), device="cuda", dtype=dtype)
    ids = torch.arange(prod(indices.get_dim()), device="cuda", dtype=torch.int32).reshape(indices.get_dim()) % 71
    ids.reshape(-1)[::7] = -1
    ids.reshape(-1)[1::11] = 71
    w = torch.randn(weight.get_dim(), device="cuda", dtype=dtype)
    y = torch.full(out.get_dim(), float("nan"), device="cuda", dtype=dtype)
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    handle = None
    if public_api:
        from cudnn.engines.manifest import MANIFEST
        from cudnn.gemm.frost.knobs import GemmKnobs

        g.validate()
        g.build_operation_graph()
        engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
        g.create_execution_plan(engine_id, GemmKnobs.from_config(cfg).to_public())
        g.check_support()
        g.build_plans()
        workspace_bytes = g.get_workspace_size()
        handle = cudnn.create_handle()
        cudnn.set_stream(handle, stream.cuda_stream)

        def launch(pack, workspace):
            g.execute(pack, workspace, handle=handle)

    else:
        compiled = jit_from_cudnn_graph(g, config=cfg)
        workspace_bytes = compiled.workspace_bytes

        def launch(pack, workspace):
            compiled(pack, workspace=workspace, stream=stream.cuda_stream)

    workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
    pack = {source: cache, indices: ids, weight: w, out: y}
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            launch(pack, workspace)
        with torch.cuda.graph(captured, stream=stream):
            launch(pack, workspace)
        for delta in (0, 1):
            cache.add_(delta * 0.25)
            ids.copy_((ids + delta) % 73 - 1)
            y.fill_(float("nan"))
            captured.replay()
            valid = (ids >= 0) & (ids < cache.shape[0])
            selected = cache[ids.clamp(0, cache.shape[0] - 1).long()]
            selected = torch.where(valid[..., None], selected, torch.zeros_like(selected))
            ref = (selected.float() @ w.float()).to(dtype)
            torch.testing.assert_close(y, ref, rtol=0.03, atol=0.03)
            same = y.clone()
            captured.replay()
            torch.testing.assert_close(y, same, rtol=0, atol=0)
    finally:
        captured.reset()
        if handle is not None:
            cudnn.destroy_handle(handle)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_frost_row_gather_index_helper_on_hopper(dtype):
    """Qualifies index/padding semantics, not the SM100 MMA pipeline."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("index helper probe requires Hopper or newer")
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor
    from cudnn.gemm.frost.tile_helpers import moe_gather_row
    from cutlass.cute.runtime import make_fake_stream
    from cuda.bindings import driver

    @cute.kernel
    def probe(src, ids, dst):
        tid, _, _ = cute.arch.thread_idx()
        for pos in range(tid, 12 * 13, 32):
            row, col = pos // 13, pos % 13
            # Same indirect row lookup and unsigned range test as the loader.
            token = moe_gather_row(ids, row, cutlass.Int32(12), cutlass.Int32(-1))
            value = cutlass.Float32(0)
            if cutlass.Uint32(token) < cutlass.Uint32(8):
                value = src[token, col].to(cutlass.Float32)
            dst[row, col] = value.to(dst.element_type)

    probe.set_name_prefix("cudnn")

    @cute.jit
    def host(src, ids, dst, stream):
        probe(src, ids, dst).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    dt = cutlass.Float16 if dtype == torch.float16 else cutlass.BFloat16
    fake = (
        make_fake_tensor(dt, (8, 13), (13, 1), assumed_align=16),
        make_fake_tensor(cutlass.Int32, (12,), (1,), assumed_align=16),
        make_fake_tensor(dt, (12, 13), (13, 1), assumed_align=16),
    )
    fn = cute.compile(host, *fake, make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi")
    src = torch.arange(8 * 13, device="cuda", dtype=torch.float32).reshape(8, 13).to(dtype)
    ids = torch.tensor([7, 2, -1, 0, 8, 7, 3, 3, 100, -100, 6, 1], device="cuda", dtype=torch.int32)
    out = torch.full((12, 13), float("nan"), device="cuda", dtype=dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            fn(src, ids, out, driver.CUstream(stream.cuda_stream))
        with torch.cuda.graph(captured, stream=stream):
            fn(src, ids, out, driver.CUstream(stream.cuda_stream))
        for delta in (0, 1):
            src.add_(delta)
            ids.copy_(torch.roll(ids, shifts=delta))
            out.fill_(float("nan"))
            captured.replay()
            expected = src[ids.clamp(0, 7).long()]
            expected = torch.where(((ids >= 0) & (ids < 8))[:, None], expected, torch.zeros_like(expected))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
    finally:
        captured.reset()


@pytest.mark.parametrize("source_shape,axis", [((3, 4), 0), ((3, 4), -1), ((2, 3, 4), 1), ((2, 3, 4), 2)])
@pytest.mark.parametrize("view", ["identity", "reshape", "transpose"])
def test_frost_indirect_index_map(source_shape, axis, view):
    from itertools import product
    from cudnn.gemm.frost.fusion_ir import IndexMap

    indices_shape = (2, 2)
    access = IndexMap.take("indices", source_shape, indices_shape, axis)
    normalized_axis = axis % len(source_shape)
    logical = access.consumer_shape
    mapping = (
        IndexMap.identity(logical)
        if view == "identity"
        else IndexMap.reshape(logical, (prod(logical),)) if view == "reshape" else IndexMap.permutation(logical, tuple(reversed(range(len(logical)))))
    )
    projected = access.compose(mapping)
    assert projected.indirections[0][1].indices_ref == "indices"
    assert projected.indirections[0][0] == normalized_axis
    for coordinates in product(*(range(d) for d in mapping.consumer_shape)):
        if view == "reshape":
            linear = coordinates[0]
            original = tuple((linear // prod(logical[i + 1 :])) % d for i, d in enumerate(logical))
        elif view == "transpose":
            original = tuple(reversed(coordinates))
        else:
            original = coordinates
        actual = tuple(expr.evaluate(coordinates) for expr in projected.indirections[0][1].indices_map.coordinates)
        assert actual == original[normalized_axis : normalized_axis + len(indices_shape)]


def _composition_graph(*, source_prefix=(), repartition=False, epilogue="relu", dtype=cudnn.data_type.BFLOAT16):
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def tensor(shape, dt, name):
        return graph.tensor(dim=list(shape), stride=_stride(shape), data_type=dt, name=name)

    source = tensor((*source_prefix, 71, 128), dtype, "source")
    indices = tensor((2, 3, 16), cudnn.data_type.INT32, "indices")
    gathered = graph.gather(source, indices, axis=len(source_prefix))
    shape = (*source_prefix, 2, 3, 16, 128)
    if repartition:
        shape = (3, 32, 128)
        gathered = graph.reshape(gathered).set_dim(list(shape)).set_stride(_stride(shape))
    weight = tensor((*shape[:-2], 128, 128), dtype, "weight")
    raw = graph.matmul(gathered, weight).set_data_type(dtype)
    aux = None
    if epilogue == "bias":
        aux = tensor((128,), cudnn.data_type.FLOAT, "bias")
        out = graph.add(raw, aux)
    elif epilogue == "shared":
        raw.set_output(True)
        out = graph.add(graph.relu(raw), graph.neg(raw))
    elif epilogue == "index":
        out = raw
        for axis in range(len(shape)):
            out = graph.add(out, graph.gen_index(raw, axis=axis))
    else:
        out = graph.relu(raw)
    out.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    return graph, source, indices, weight, raw, out, aux


@pytest.mark.parametrize("source_prefix,repartition", [((), False), ((1,), False), ((1, 1), False), ((), True)])
@pytest.mark.parametrize("epilogue", ["relu", "shared", "bias", "index"])
def test_frost_gather_composes_with_epilogue_and_views(source_prefix, repartition, epilogue):
    graph, source, indices, weight, raw, out, aux = _composition_graph(source_prefix=source_prefix, repartition=repartition, epilogue=epilogue)
    assert validate_graph(graph)
    logical, logical_binding = analyze_with_binding(graph)
    assert logical.moe is None
    assert logical.group_partition is None
    assert logical.matmul.batch * logical.matmul.M == 96
    assert logical.gathers[0].access.producer_shape == tuple(source.get_dim())
    assert logical_binding.gather_inputs[0][0] is source
    chain, binding = _lowered_graph(graph)
    assert binding.a_operands == [source]
    assert binding.b_operands == [weight]
    assert out in binding.outputs
    assert (raw in binding.outputs) == (epilogue == "shared")
    assert chain.source_access.indirections[0][1].indices_ref == "indices"
    assert chain.source_access.indirections[0][0] == len(source_prefix)
    assert chain.group_partition.rows_per_group == (32 if repartition else 16)
    assert chain.matmul.M == 96
    if aux is not None:
        assert chain.aux_tensors[0].dtype == "fp32"
        assert binding.aux == [aux]
    if epilogue == "index":
        from cudnn.gemm.frost.fusion_ir import Axis

        shape = tuple(raw.get_dim())
        index_ops = [op for op in chain.ops if op.op == "gen_index"]
        for row in range(96):
            coords = {Axis.BATCH: 0, Axis.M: row, Axis.N: 17}
            expected = tuple((row // prod(shape[i + 1 : -1])) % d for i, d in enumerate(shape[:-1])) + (17,)
            assert tuple(op.index_expr.evaluate(coords) for op in index_ops) == expected


@pytest.mark.parametrize("dtype", [cudnn.data_type.INT8, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2])
def test_frost_gather_declines_unsupported_output_before_binding(dtype):
    graph, *_, out, _aux = _composition_graph()
    out.set_data_type(dtype)
    with pytest.raises(NotImplementedError, match="outputs only"):
        _lowered_graph(graph)


def test_frost_gather_epilogue_runtime_binding():
    if not torch.cuda.is_available():
        pytest.skip("runtime binding requires CUDA")
    from cudnn.gemm.frost import compiler

    graph, source, indices, weight, raw, out, aux = _composition_graph(epilogue="bias", repartition=True)
    chain, binding = _lowered_graph(graph)
    compiled = SimpleNamespace(chain=chain, binding=binding, _compiler=compiler, device=torch.cuda.current_device())
    pack = {
        source: torch.empty(source.get_dim(), device="cuda", dtype=torch.bfloat16),
        indices: torch.zeros(indices.get_dim(), device="cuda", dtype=torch.int32),
        weight: torch.empty(weight.get_dim(), device="cuda", dtype=torch.bfloat16),
        out: torch.empty(out.get_dim(), device="cuda", dtype=torch.float32),
        aux: torch.empty(aux.get_dim(), device="cuda", dtype=torch.float32),
    }
    resolved = compiler._resolve_moe_variant_pack(compiled, pack)
    assert tuple(resolved[2][0].shape) == (1, 96, 128)
    assert tuple(resolved[3][0].shape) == (1, 1, 128)
    assert resolved[3][0].data_ptr() == pack[aux].data_ptr()
    prepared = compiled._operand_view_bindings
    rebound = {**pack, source: torch.empty_like(pack[source]), aux: torch.empty_like(pack[aux])}
    rebound_values = compiler._resolve_moe_variant_pack(compiled, rebound)
    assert compiled._operand_view_bindings is prepared
    assert rebound_values[0][0].data_ptr() == rebound[source].data_ptr()
    assert rebound_values[3][0].data_ptr() == rebound[aux].data_ptr()
    bad = {**pack, aux: pack[aux].bfloat16()}
    with pytest.raises(ValueError, match="dtype"):
        compiler._resolve_moe_variant_pack(compiled, bad)


def test_frost_gather_rejects_same_buffer_in_distinct_output_slots():
    if not torch.cuda.is_available():
        pytest.skip("runtime binding requires CUDA")
    from cudnn.gemm.frost import compiler

    graph, source, indices, weight, selected, raw = _graph((1,))
    output = graph.relu(raw).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    chain, binding = _lowered_graph(graph)
    compiled = SimpleNamespace(chain=chain, binding=binding, _compiler=compiler, device=torch.cuda.current_device())
    shared = torch.empty(raw.get_dim(), device="cuda", dtype=torch.bfloat16)
    pack = {
        source: torch.empty(source.get_dim(), device="cuda", dtype=torch.bfloat16),
        indices: torch.zeros(indices.get_dim(), device="cuda", dtype=torch.int32),
        weight: torch.empty(weight.get_dim(), device="cuda", dtype=torch.bfloat16),
        raw: shared,
        output: shared,
    }
    # Both prepared output views are identity, so object identity cannot be
    # used to skip comparisons between different graph output slots.
    with pytest.raises(ValueError, match="another output"):
        compiler._resolve_moe_variant_pack(compiled, pack)
    pack[output] = torch.empty_like(shared)
    resolved = compiler._resolve_moe_variant_pack(compiled, pack)
    assert len(resolved[2]) == 2
    assert {value.data_ptr() for value in resolved[2]} == {pack[raw].data_ptr(), pack[output].data_ptr()}


@pytest.mark.parametrize("epilogue", ["bias", "shared", "index"])
def test_frost_gather_composed_launch_uses_fixed_groups_without_allocating(epilogue, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("runtime launch-frame test requires CUDA")
    from pathlib import Path
    import cutlass.cute as cute
    from cudnn.gemm.frost.sm100 import compiler
    from cudnn.gemm.frost.tile_config import by_name

    graph, source, indices, weight, raw, out, aux = _composition_graph(epilogue=epilogue, repartition=True)
    chain, binding = _lowered_graph(graph)
    frames = []
    compiled = compiler.CompiledMoeGemm(
        chain,
        by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1"),
        Path("unused"),
        lambda *args, **kwargs: frames.append((args, kwargs)),
        binding=binding,
        device=torch.cuda.current_device(),
        vec_bytes_epi=16,
    )
    pack = {
        source: torch.empty(source.get_dim(), device="cuda", dtype=torch.bfloat16),
        indices: torch.zeros(indices.get_dim(), device="cuda", dtype=torch.int32),
        weight: torch.empty(weight.get_dim(), device="cuda", dtype=torch.bfloat16),
        out: torch.empty(out.get_dim(), device="cuda", dtype=torch.float32),
    }
    if aux is not None:
        pack[aux] = torch.empty(aux.get_dim(), device="cuda", dtype=torch.float32)
    if raw in binding.outputs:
        pack[raw] = torch.empty(raw.get_dim(), device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    stream = torch.cuda.Stream()

    def forbidden(*args, **kwargs):
        raise AssertionError("prepared gather launch must not allocate or compile")

    monkeypatch.setattr(torch, "empty", forbidden)
    monkeypatch.setattr(cute, "compile", forbidden)
    torch.cuda.set_sync_debug_mode("error")
    try:
        compiled(pack, workspace=workspace, stream=stream.cuda_stream)
        compiled(pack, workspace=workspace, stream=stream.cuda_stream)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert len(frames) == 2
    for args, kwargs in frames:
        assert args[0][:5] == (96, 128, 128, 3, 3)
        assert args[1] is None  # No dummy offsets or host-read routing metadata.
        assert int(kwargs["stream"]) == stream.cuda_stream


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("pipeline", ["sm100", "sm120"])
@pytest.mark.parametrize("epilogue", ["bias", pytest.param("index", marks=pytest.mark.L1), pytest.param("shared", marks=pytest.mark.L1)])
def test_frost_gather_composed_native_capture(pipeline, epilogue):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("full grouped GEMM requires SM100/SM103; sm120 template is tested in SM100 compatibility mode")
    from cudnn.gemm.frost.sm100 import compiler as sm100
    from cudnn.gemm.frost.sm120 import compiler as sm120
    from cudnn.gemm.frost.tile_config import by_name

    graph, source, indices, weight, raw, out, aux = _composition_graph(epilogue=epilogue, repartition=True)
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1" if pipeline == "sm100" else "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2")
    compiled = (sm100 if pipeline == "sm100" else sm120).jit_from_cudnn_graph(graph, config=cfg)
    x = torch.randn(source.get_dim(), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(96, device="cuda", dtype=torch.int32).reshape(indices.get_dim()) % 71
    ids.reshape(-1)[::7] = -1
    ids.reshape(-1)[1::11] = 71
    w = torch.randn(weight.get_dim(), device="cuda", dtype=torch.bfloat16)
    y = torch.full(out.get_dim(), float("nan"), device="cuda", dtype=torch.float32)
    pack = {source: x, indices: ids, weight: w, out: y}
    if aux is not None:
        pack[aux] = torch.randn(aux.get_dim(), device="cuda", dtype=torch.float32)
    if raw in compiled.binding.outputs:
        pack[raw] = torch.full(raw.get_dim(), float("nan"), device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            compiled(pack, workspace=workspace, stream=stream.cuda_stream)
        with torch.cuda.graph(captured, stream=stream):
            compiled(pack, workspace=workspace, stream=stream.cuda_stream)
        for iteration in range(2):
            with torch.cuda.stream(stream):
                x.mul_(-0.5)
                ids.add_(3).remainder_(73).sub_(1)
                y.fill_(float("nan"))
                captured.replay()
            stream.synchronize()
            valid = (ids >= 0) & (ids < 71)
            materialized = torch.where(valid[..., None], x[ids.clamp(0, 70).long()], 0).reshape(3, 32, 128)
            reference_raw = (materialized.float() @ w.float()).bfloat16()
            if epilogue == "bias":
                reference = reference_raw.float() + pack[aux]
            elif epilogue == "shared":
                reference = reference_raw.float().relu() - reference_raw.float()
                torch.testing.assert_close(pack[raw], reference_raw, rtol=0.02, atol=0.25)
            else:
                reference = reference_raw.float()
                for axis, extent in enumerate(raw.get_dim()):
                    shape = [1] * len(raw.get_dim())
                    shape[axis] = extent
                    reference = reference + torch.arange(extent, device="cuda").reshape(shape)
            assert torch.isfinite(y).all()
            torch.testing.assert_close(y, reference, rtol=0.02, atol=0.25)
            previous = y.clone()
            with torch.cuda.stream(stream):
                captured.replay()
            stream.synchronize()
            assert torch.equal(y, previous)
    finally:
        captured.reset()


def test_frost_moe_gather_uses_the_same_indirect_description():
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def tensor(shape, dt, name):
        return graph.tensor(dim=list(shape), stride=_stride(shape), data_type=dt, name=name)

    source = tensor((1, 71, 128), cudnn.data_type.BFLOAT16, "source")
    weight = tensor((3, 128, 128), cudnn.data_type.BFLOAT16, "weight")
    indices = tensor((1, 96, 1), cudnn.data_type.INT32, "indices")
    offsets = tensor((4, 1, 1), cudnn.data_type.INT32, "offsets")
    raw = graph.moe_grouped_matmul(source, weight, offsets, token_index=indices, mode=cudnn.moe_grouped_matmul_mode.GATHER)
    graph.relu(raw).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    chain, binding = _lowered_graph(graph)
    access = chain.source_access
    assert access.indirections[0][1].indices_ref == "indices"
    assert access.indirections[0][0] == 1
    assert tuple(expr.evaluate((0, 29, 37)) for expr in access.indirections[0][1].indices_map.coordinates) == (0, 29, 0)
    assert binding.first_token_offset is offsets
    assert not chain.group_partition.is_uniform
    assert chain.group_partition.num_groups == 3
    assert chain.group_partition.offset_dtype == "int32"
    assert chain.moe.num_experts == 3
    assert [op.op for op in chain.ops] == ["relu"]


@pytest.mark.parametrize("uniform", [False, True], ids=["offsets", "uniform"])
def test_frost_group_partition_preserves_moe_adapter_and_swap(uniform):
    from dataclasses import replace
    from cudnn.gemm.frost.fusion_ir import GroupPartition, MoeSpec, swap_ab

    partition = GroupPartition.uniform(3, 37) if uniform else GroupPartition.offsets(3, "int64", 8)
    # Existing positional arguments keep their order; the row partition
    # is keyword-only and survives swap without becoming a nested dict.
    moe = MoeSpec(3, "gather", "int64", 3, 8, 1, partition=partition)
    chain, _ = _lowered_graph(_graph(prefix=(3,))[0])
    chain = replace(chain, moe=moe)
    assert chain.group_partition is partition
    assert swap_ab(chain).group_partition is partition
    assert swap_ab(swap_ab(chain)).moe == moe
    if not uniform:
        assert MoeSpec(3, "gather", "int64", 3, 8, 1).partition == partition
    from cudnn.gemm.frost.compiler import _CompiledMoeBase

    executor = SimpleNamespace(chain=chain, _compiler=SimpleNamespace(_offset_vector=lambda value: value))
    offsets = object()
    if uniform:
        assert _CompiledMoeBase._group_offsets(executor, None) is None
        with pytest.raises(ValueError, match="does not accept"):
            _CompiledMoeBase._group_offsets(executor, offsets)
    else:
        assert _CompiledMoeBase._group_offsets(executor, offsets) is offsets
        with pytest.raises(ValueError, match="requires first_token_offset"):
            _CompiledMoeBase._group_offsets(executor, None)


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"num_groups": 0, "rows_per_group": 3}, "group count"),
        ({"num_groups": 2, "rows_per_group": 0}, "positive Int64"),
        ({"num_groups": 2, "rows_per_group": 1 << 63}, "Int64"),
        ({"num_groups": 2, "rows_per_group": 3, "offset_dtype": "int32"}, "do not have"),
        ({"num_groups": 2, "offset_dtype": "fp32"}, "int32 or int64"),
        ({"num_groups": 2, "offset_dtype": "int32", "offset_alignment": 0}, "alignment"),
    ],
)
def test_frost_group_partition_rejects_invalid_declarations(kwargs, reason):
    from cudnn.gemm.frost.fusion_ir import GroupPartition

    with pytest.raises(ValueError, match=reason):
        GroupPartition(**kwargs)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("rows_per_group", [0, 5], ids=["offsets", "uniform"])
def test_frost_group_partition_device_bounds_and_replay(dtype, rows_per_group):
    """Same partition decoder serves fixed groups and runtime ragged offsets."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("partition helper probe requires Hopper or newer")
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor, make_fake_stream
    from cuda.bindings import driver
    from cudnn.gemm.frost.kernel_templates.group_partition import group_row_bounds, group_used_rows

    @cute.kernel
    def probe(offsets, output):
        tid, _, _ = cute.arch.thread_idx()
        if tid < 4:
            begin, end = group_row_bounds(tid, cutlass.Int64(17), offsets, rows_per_group)
            output[tid, 0] = begin
            output[tid, 1] = end
            output[tid, 2] = cutlass.Int32(group_used_rows(cutlass.Int64(17), cutlass.Int32(4), offsets, rows_per_group))

    probe.set_name_prefix("cudnn")

    @cute.jit
    def host(offsets, output, stream):
        probe(offsets, output).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    dt = cutlass.Int32 if dtype == torch.int32 else cutlass.Int64
    fake_offsets = None if rows_per_group else make_fake_tensor(dt, (5,), (1,), assumed_align=16)
    fn = cute.compile(
        host,
        fake_offsets,
        make_fake_tensor(cutlass.Int32, (4, 3), (3, 1), assumed_align=16),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    offsets = None if rows_per_group else torch.tensor([0, 0, 7, 7, 17], device="cuda", dtype=dtype)
    output = torch.full((4, 3), -99, device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            fn(offsets, output, driver.CUstream(stream.cuda_stream))
        with torch.cuda.graph(captured, stream=stream):
            fn(offsets, output, driver.CUstream(stream.cuda_stream))
        # Empty groups, malformed offsets, empty routing, and changed device
        # offsets use the same compiled plan. Int64 is checked before narrowing.
        scenarios = [[0, 0, 7, 7, 17], [0, 3, 8, 11, 17], [9, -3, 23, 5, 17], [0, 0, 0, 0, 0]]
        if dtype == torch.int64:
            scenarios.append([0, 3, 1 << 40, -(1 << 40), 17])
        for values in scenarios:
            if offsets is not None:
                offsets.copy_(torch.tensor(values, device="cuda", dtype=dtype))
            output.fill_(-99)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            bounds = []
            for g in range(4):
                lo, hi = (g * rows_per_group, (g + 1) * rows_per_group) if rows_per_group else (0 if g == 0 else values[g], values[g + 1])
                hi = min(max(hi, 0), 17)
                bounds.append([min(max(lo, 0), hi), hi, 17 if rows_per_group else max(min(max(values[-1], 0), 17), 1)])
            torch.testing.assert_close(output, torch.tensor(bounds, device="cuda", dtype=torch.int32), rtol=0, atol=0)
            previous = output.clone()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            assert torch.equal(output.view(torch.uint8), previous.view(torch.uint8))
    finally:
        captured.reset()


def test_frost_indirect_map_matches_sparse_attention_key_and_value_views():
    """One query/slot index relation serves both QK and PV operand layouts."""
    from cudnn.gemm.frost.fusion_ir import IndexMap

    keys = IndexMap.take("topk_indices", (71, 576), (3, 5), 0)
    qk_keys = keys.compose(IndexMap.permutation((3, 5, 576), (0, 2, 1)))
    values = IndexMap.take("topk_indices", (71, 512), (3, 5), 0)
    for query in range(3):
        for slot in range(5):
            assert tuple(expr.evaluate((query, 575, slot)) for expr in qk_keys.indirections[0][1].indices_map.coordinates) == (query, slot)
            assert tuple(expr.evaluate((query, slot, 511)) for expr in values.indirections[0][1].indices_map.coordinates) == (query, slot)


@pytest.mark.parametrize("indirect", [False, True], ids=["direct", "indirect"])
def test_frost_index_map_composition_and_lowering(indirect):
    from itertools import product
    from cudnn.gemm.frost.fusion_ir import IndexExpr, IndexMap

    access = IndexMap.take("indices", (5, 7), (2, 3), 0) if indirect else IndexMap.identity((2, 3, 7))
    view = IndexMap.permutation(access.consumer_shape, (0, 2, 1))
    composed = access.compose(view).compose(IndexMap.reshape(view.consumer_shape, (42,)))
    assert access.is_direct is not indirect
    assert composed.is_direct is not indirect
    assert composed.tensor_dependencies == (frozenset({"indices"}) if indirect else frozenset())
    assert composed.axes == frozenset({0})
    table = [[4, 0, -1], [2, 5, 4]]
    reader = lambda ref, coords: table[coords[0]][coords[1]]
    for coords in product(*(range(d) for d in composed.consumer_shape)):
        old = (coords[0] // 21, coords[0] % 3, (coords[0] // 3) % 7)
        assert composed.evaluate(coords, reader) == access.evaluate(old, reader)
    if indirect:
        with pytest.raises(ValueError, match="index reader"):
            composed.apply((IndexExpr.coordinate(0),))
    else:
        assert composed.apply((IndexExpr.coordinate(0),)) == composed.lower((IndexExpr.coordinate(0),), lambda expr: expr)
    with pytest.raises(ValueError, match="consumer domain"):
        composed.evaluate((42,), reader)
    with pytest.raises(ValueError, match="producer extent"):
        IndexMap((2,), (1,), (IndexExpr.coordinate(0),))


def _materialization_graph(axis=0, *, side="a", observed=False, index_dtype=cudnn.data_type.INT64, rows=None, source_view=False):
    if rows is None:
        # A K-major weight read by the dense B-side GEMM requires an 8-element
        # multiple M stride; 37 is deliberately unaligned for the A-side row pitch.
        rows = 32 if (side == "b" or axis == 1) else 37
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    shape = (71, 128) if axis == 0 else (128, 71)
    source = graph.tensor(dim=list(shape), stride=_stride(shape), data_type=cudnn.data_type.BFLOAT16, name="source")
    indices = graph.tensor(dim=[rows], stride=[1], data_type=index_dtype, name="indices")
    logical_source = graph.reshape(source).set_dim(list(shape)).set_stride(_stride(shape)) if source_view else source
    selected = graph.gather(logical_source, indices, axis=axis)
    if observed:
        selected.set_output(True)
    if side == "a":
        weight_shape = (selected.dim[-1], 128)
        weight = graph.tensor(dim=list(weight_shape), stride=_stride(weight_shape), data_type=cudnn.data_type.BFLOAT16, name="weight")
        result = graph.matmul(selected, weight)
    else:
        weight_shape = (128, selected.dim[0])
        weight = graph.tensor(dim=list(weight_shape), stride=_stride(weight_shape), data_type=cudnn.data_type.BFLOAT16, name="weight")
        result = graph.matmul(weight, selected)
    result.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    return graph, source, indices, weight, selected, result


@pytest.mark.parametrize("axis,side,observed", [(0, "a", False), (1, "a", False), (0, "b", False), (0, "a", True)])
def test_frost_materialization_is_an_independent_route(axis, side, observed):
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, source, indices, weight, selected, result = _materialization_graph(axis, side=side, observed=observed)
    before = [(tuple(t.dim), tuple(t.stride), t.is_virtual) for node in graph.nodes for t in node.outputs.values()]
    routes = available_routes(graph)
    assert len(routes) == 1  # INT64 indices deliberately decline the fused loader
    route = routes[0]
    assert len(route.gathers) == 1
    assert route.gathers[0].observable == observed
    assert route.gathers[0].access.producer_shape == tuple(source.dim)
    assert route.binding.a_operands == ([selected] if side == "a" else [weight])
    assert route.binding.b_operands == ([weight] if side == "a" else [selected])
    assert route.binding.outputs == [result]
    assert before == [(tuple(t.dim), tuple(t.stride), t.is_virtual) for node in graph.nodes for t in node.outputs.values()]
    assert [node.node_type for node in graph.nodes] == [NodeType.GATHER, NodeType.MATMUL]


@pytest.mark.parametrize("axis,side", [(1, "a"), (0, "b")])
def test_frost_materialized_gather_declines_unaligned_dense_operand(axis, side):
    """If the dense GEMM cannot bind the projected layout, preparation declines before any route is offered."""
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, *_ = _materialization_graph(axis=axis, side=side, rows=37)
    with pytest.raises(NotImplementedError, match="stride 37"):
        available_routes(graph)


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("indices_dtype", [torch.int32, torch.int64])
def test_frost_materialized_gather_native_capture(axis, dtype, indices_dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("materialized gather requires CUDA SM80 or newer")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    graph_dt = {torch.float16: cudnn.data_type.HALF, torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float32: cudnn.data_type.FLOAT}[dtype]
    index_dt = cudnn.data_type.INT32 if indices_dtype == torch.int32 else cudnn.data_type.INT64
    graph = cudnn.pygraph(io_data_type=graph_dt, compute_data_type=cudnn.data_type.FLOAT)
    # Strided storage, duplicate indices, negative/OOB IDs and a K tail.
    source_value = torch.arange(3 * 5 * 14, device="cuda", dtype=torch.float32).to(dtype).reshape(3, 5, 14)[..., ::2]
    extreme = 1 << (40 if indices_dtype == torch.int64 else 30)
    index_storage = torch.tensor([0, 99, -extreme, 99, 1, 99, extreme, 99, 0, 99, 2, 99], device="cuda", dtype=indices_dtype)
    indices_value = index_storage[::2].reshape(2, 3)
    source = graph.tensor(dim=list(source_value.shape), stride=list(source_value.stride()), data_type=graph_dt, name="source")
    indices = graph.tensor(dim=[2, 3], stride=list(indices_value.stride()), data_type=index_dt, name="indices")
    output = graph.gather(source, indices, axis=axis).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    plan = MaterializedGatherPlan(available_routes(graph)[0])
    assert plan.workspace_bytes == 0
    output_value = torch.full(output.dim, float("nan"), device="cuda", dtype=dtype)
    pack = {source: source_value, indices: indices_value, output: output_value}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            plan(pack, stream=stream.cuda_stream)
        with torch.cuda.graph(captured, stream=stream):
            plan(pack, stream=stream.cuda_stream)
        for changed in (False, True):
            if changed:
                source_value.add_(1)
                indices_value.copy_(torch.roll(indices_value.flatten(), 1).reshape(2, 3))
            output_value.fill_(float("nan"))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            flat_ids = indices_value.flatten().long()
            actual_axis = axis % 3
            valid = (flat_ids >= 0) & (flat_ids < source_value.shape[actual_axis])
            expected = torch.index_select(source_value, actual_axis, flat_ids.clamp(0, source_value.shape[actual_axis] - 1))
            mask_shape = [1] * 3
            mask_shape[actual_axis] = 6
            expected = torch.where(valid.reshape(mask_shape), expected, torch.zeros_like(expected)).reshape(output.dim)
            torch.testing.assert_close(output_value, expected, rtol=0, atol=0)
            previous = output_value.clone()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            assert torch.equal(output_value.view(torch.uint8), previous.view(torch.uint8))
        bad = dict(pack)
        bad[source] = source_value.to(torch.float64)
        with pytest.raises(ValueError, match="prepared shape/stride/dtype"):
            plan(bad, stream=stream.cuda_stream)
    finally:
        captured.reset()


def test_frost_index_map_multiple_index_dependencies():
    from cudnn.gemm.frost.fusion_ir import IndexExpr, IndexLookup, IndexMap

    index_map = IndexMap.identity((3,))
    access = IndexMap((3,), (5, 7), (IndexLookup("rows", index_map), IndexLookup("columns", index_map)))
    assert not access.is_direct
    assert index_map.is_direct
    assert index_map.tensor_dependencies == frozenset()
    assert access.tensor_dependencies == frozenset({"rows", "columns"})
    assert access.axes == frozenset({0})
    tables = {"rows": [4, -1, 2], "columns": [6, 1, 7]}
    reader = lambda ref, coords: tables[ref][coords[0]]
    assert access.evaluate((0,), reader) == (4, 6)
    assert access.evaluate((1,), reader) is None
    assert access.evaluate((2,), reader) is None
    assert access.compose(IndexMap.reshape((3,), (1, 3))).evaluate((0, 0), reader) == (4, 6)
    with pytest.raises(ValueError, match="domain"):
        IndexMap((2,), (5,), (IndexLookup("rows", index_map),))
    with pytest.raises(ValueError, match="matching intermediate shapes"):
        access.compose(IndexMap.identity((2,)))
    with pytest.raises(ValueError, match="every consumer coordinate"):
        access.lower((), lambda expr: expr)
    bound = access.lower((IndexExpr.coordinate(0),), lambda expr: expr, lambda ref, coords, extent: (ref, coords, extent))
    assert bound == (("rows", (IndexExpr.coordinate(0),), 5), ("columns", (IndexExpr.coordinate(0),), 7))
    with pytest.raises(ValueError, match="direct coordinate map"):
        IndexLookup("nested", access)
    indirect_consumer = IndexMap.take("rows", (3,), (3,), 0)
    with pytest.raises(ValueError, match="direct consumer map"):
        access.compose(indirect_consumer)
    with pytest.raises(ValueError, match="direct consumer map"):
        index_map.compose(indirect_consumer)
    with pytest.raises(ValueError, match="producer extent"):
        IndexMap((3,), (5, 2), (IndexLookup("rows", index_map), IndexExpr.coordinate(0)))


def test_frost_materialized_gather_public_graph_capture():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("materialized gather requires CUDA SM80 or newer")
    from cudnn.gemm.frost.heuristics import analyze_facts

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[5, 7], stride=[7, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[3], stride=[1], data_type=cudnn.data_type.INT64, name="indices")
    output = graph.gather(source, indices, axis=1).set_output(True)
    graph.validate()
    facts = analyze_facts(graph)
    assert facts.chain is None
    graph.create_execution_plans([cudnn.heur_mode.A])
    graph.check_support()
    graph.build_plans()
    assert graph.get_workspace_size() == 0
    src = torch.randn(5, 7, device="cuda")
    ids = torch.tensor([6, -1, 2], device="cuda", dtype=torch.int64)
    out = torch.full((5, 3), float("nan"), device="cuda")
    pack = {source: src, indices: ids, output: out}
    handle = cudnn.create_handle()
    stream = torch.cuda.Stream()
    cudnn.set_stream(handle, stream.cuda_stream)
    captured = torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.execute(pack, None, handle=handle)
        with torch.cuda.graph(captured, stream=stream):
            graph.execute(pack, None, handle=handle)
        src.add_(1)
        ids.copy_(torch.tensor([1, 7, 4], device="cuda", dtype=torch.int64))
        out.fill_(float("nan"))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            captured.replay()
        torch.cuda.current_stream().wait_stream(stream)
        expected = src[:, [1, 0, 4]].clone()
        expected[:, 1] = 0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    finally:
        captured.reset()
        cudnn.destroy_handle(handle)


@pytest.mark.parametrize(
    "observed,padded,source_view",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
    ids=["workspace", "caller-output", "padded-workspace", "source-view"],
)
@pytest.mark.parametrize("side", ["a", "b"])
def test_frost_materialized_gather_gemm_transport_on_hopper(observed, padded, source_view, side):
    """Runs the native gather plus a GEMM spy, not a Blackwell MMA kernel."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("materialized gather requires CUDA SM80 or newer")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes
    from cudnn._torch_stream import stream_context
    from cudnn.gemm.frost.graph_analyzer import resolve_variant_pack

    graph, source, indices, weight, selected, output = _materialization_graph(observed=observed, source_view=source_view, side=side)
    if padded:
        selected.set_stride([selected.dim[-1] + 16, 1])
    route = available_routes(graph)[0]
    calls = []
    gemm_workspace_bytes = 128

    def gemm_spy(values, *, stream, workspace):
        # Inspect the exact source pointer, graph-order shape and nested scratch
        # transport without pretending to qualify the Blackwell GEMM kernel.
        gathered = values[selected]
        assert tuple(gathered.shape) == tuple(selected.dim)
        assert workspace.numel() == gemm_workspace_bytes
        assert buffers.data_ptr(workspace) % 128 == 0
        calls.append((gathered.data_ptr(), int(stream)))
        gathered_torch = gathered if isinstance(gathered, torch.Tensor) else torch.utils.dlpack.from_dlpack(gathered)
        with stream_context(stream, torch.cuda.current_device()):
            lhs, rhs = (gathered_torch, values[weight]) if side == "a" else (values[weight], gathered_torch)
            torch.matmul(lhs, rhs, out=values[output])

    from cudnn.frost import buffers

    class GemmSpy:
        binding = route.binding
        bound = tuple(binding.bound_tensors())
        workspace_bytes = gemm_workspace_bytes
        reject = False
        validations = 0

        def validate_operands(self, operands):
            assert len(operands) == len(self.bound)
            if self.reject:
                raise ValueError("downstream GEMM validation failed")
            self.validations += 1

        def __call__(self, values, **kwargs):
            # Use the real resolver: a permissive spy previously hid unrelated
            # source/index keys passed to the dense GEMM subplan.
            resolved = resolve_variant_pack(values, self.binding)
            assert tuple(values) == self.bound
            assert len(resolved) == len(self.bound)
            assert self.validations == len(calls) + 1
            gemm_spy(values, **kwargs)

    gemm = GemmSpy()
    plan = MaterializedGatherPlan(route, gemm)
    src = torch.randn(source.dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(indices.dim[0], device="cuda", dtype=torch.int64)
    ids[0], ids[-1] = -1, 1 << 40
    weights = torch.randn(weight.dim, device="cuda", dtype=torch.bfloat16)
    out = torch.full(output.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(plan.workspace_bytes, device="cuda", dtype=torch.uint8)
    pack = {source: src, indices: ids, weight: weights, output: out}
    if observed:
        pack[selected] = torch.full(selected.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    captured = torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plan(pack, workspace=ws, stream=stream.cuda_stream)
        first_ptr = calls[-1][0]
        with torch.cuda.graph(captured, stream=stream):
            plan(pack, workspace=ws, stream=stream.cuda_stream)
        assert calls[-1][0] == first_ptr
        src.add_(1)
        ids.copy_(torch.roll(ids, 3))
        out.fill_(float("nan"))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            captured.replay()
        torch.cuda.current_stream().wait_stream(stream)
        expected = src[ids.clamp(0, 70).long()].clone()
        expected[(ids < 0) | (ids >= 71)] = 0
        reference = expected @ weights if side == "a" else weights @ expected
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
        if observed:
            torch.testing.assert_close(pack[selected], expected, rtol=0, atol=0)
        else:
            assert first_ptr == ws.data_ptr()
        before = out.clone()
        for bad_workspace in (None, ws[:0], ws[: plan.workspace_bytes - 1]):
            with pytest.raises(ValueError, match="workspace"):
                plan(pack, workspace=bad_workspace, stream=stream.cuda_stream)
        bad_pack = dict(pack)
        bad_pack[indices] = ids.to(torch.int32)
        with pytest.raises(ValueError, match="prepared shape/stride/dtype"):
            plan(bad_pack, workspace=ws, stream=stream.cuda_stream)
        assert torch.equal(out.view(torch.uint8), before.view(torch.uint8))

        # A downstream guard must fail before the native gather writes either
        # the caller's observable intermediate or its workspace-backed value.
        gemm.reject = True
        ws.fill_(0xA5)
        if observed:
            pack[selected].fill_(float("nan"))
        guarded = [ws, out, *([pack[selected]] if observed else [])]
        snapshots = [value.clone() for value in guarded]
        call_count = len(calls)
        stream.wait_stream(torch.cuda.current_stream())
        with pytest.raises(ValueError, match="downstream GEMM validation failed"):
            plan(pack, workspace=ws, stream=stream.cuda_stream)
        torch.cuda.current_stream().wait_stream(stream)
        assert len(calls) == call_count
        for value, snapshot in zip(guarded, snapshots):
            assert torch.equal(value.view(torch.uint8), snapshot.view(torch.uint8))
    finally:
        captured.reset()


def test_frost_materialized_gather_rejects_alias_and_output_overlap():
    if not torch.cuda.is_available():
        pytest.skip("buffer binding checks require CUDA")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[5, 7], stride=[7, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[5], stride=[1], data_type=cudnn.data_type.INT32, name="indices")
    output = graph.gather(source, indices, axis=0).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    plan = MaterializedGatherPlan(available_routes(graph)[0])
    src = torch.randn(5, 7, device="cuda")
    ids = torch.arange(5, device="cuda", dtype=torch.int32)
    previous = src.clone()
    with pytest.raises(ValueError, match="overlap"):
        plan({source: src, indices: ids, output: src})
    assert torch.equal(src, previous)
    output.set_stride([0, 1])
    with pytest.raises(ValueError, match="non-overlapping"):
        available_routes(graph)


@pytest.mark.parametrize("side", ["a", "b"])
def test_frost_materialized_gather_full_gemm_native_capture(side):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12):
        pytest.skip("full FROST GEMM fallback requires Blackwell")
    from cudnn.gemm.frost.engine import FrostGemmEngine
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan
    from cudnn.engines.base import ExecutionContext, PlanConfig

    rows = 37 if side == "a" else 32
    graph, source, indices, weight, selected, output = _materialization_graph(side=side, rows=rows)
    engine = FrostGemmEngine()
    engine.check_support(graph)
    compiled = engine.build_plan(graph, PlanConfig(0), ExecutionContext())
    plan = compiled._compiled
    assert isinstance(plan, MaterializedGatherPlan)
    src = torch.randn(source.dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(rows, device="cuda", dtype=torch.int64)
    ids[0], ids[-1] = -1, 1 << 40
    weights = torch.empty_strided(weight.dim, weight.stride, device="cuda", dtype=torch.bfloat16).normal_()
    out = torch.full(output.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(compiled.get_workspace_size(), device="cuda", dtype=torch.uint8)
    stream = torch.cuda.Stream()
    pack = {source: src, indices: ids, weight: weights, output: out}
    captured = torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plan(pack, workspace=ws, stream=stream.cuda_stream)
        with torch.cuda.graph(captured, stream=stream):
            plan(pack, workspace=ws, stream=stream.cuda_stream)
        for changed in (False, True):
            if changed:
                src.add_(1)
                ids.copy_(torch.roll(ids, 5))
            out.fill_(float("nan"))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            gathered = src[ids.clamp(0, 70)].clone()
            gathered[(ids < 0) | (ids >= 71)] = 0
            expected = gathered.float() @ weights.float() if side == "a" else weights.float() @ gathered.float()
            torch.testing.assert_close(out, expected.to(torch.bfloat16), rtol=2e-2, atol=2e-2)
            previous = out.clone()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            assert torch.equal(out.view(torch.uint8), previous.view(torch.uint8))
    finally:
        captured.reset()


def test_frost_materialization_survives_fused_loader_decline(monkeypatch, compile_allocates_nothing):
    if not torch.cuda.is_available():
        pytest.skip("plan compilation detector requires CUDA")
    from cudnn.gemm.frost import compiler
    from cudnn.gemm.frost.engine import FrostGemmEngine
    from cudnn.gemm.frost.heuristics import analyze_facts, recommend
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan
    from cudnn.gemm.frost.tile_config import by_name
    from cudnn.engines.base import ExecutionContext, PlanConfig

    graph, *_ = _graph((2,))  # INT32 row gather: both execution routes exist.
    facts = analyze_facts(graph)
    assert facts.chain.has_moe and len(facts.alternatives) == 1
    assert not facts.alternatives[0].has_moe
    config = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1")

    def probe(chain, config):
        if chain.has_moe:
            raise NotImplementedError("selected indirect loader cannot serve this layout")

    built = []

    def jit(chain, binding, config):
        assert not chain.has_moe
        built.append(chain)
        return SimpleNamespace(binding=binding, workspace_bytes=0, lowered=lambda *args, **kwargs: None)

    monkeypatch.setattr(compiler, "probe_chain", probe)
    monkeypatch.setattr(compiler, "plan_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(compiler, "plan_configs", lambda *args, **kwargs: [config])
    monkeypatch.setattr(compiler, "jit_from_chain", jit)
    proposed = recommend("A", facts, {"frost_gemm": 42})
    assert len(proposed) == 1
    engine = FrostGemmEngine()
    engine.check_support(graph)
    captured = []
    compile_allocates_nothing(SimpleNamespace(compile=lambda: captured.append(engine.build_plan(graph, PlanConfig(42), ExecutionContext()))))
    assert len(built) == 1
    assert isinstance(captured[0]._compiled, MaterializedGatherPlan)
    assert captured[0].get_workspace_size() > 0
    # The low-level compiler entry must not stop at the rejected fused analysis.
    direct = compiler.jit_from_cudnn_graph(graph, config=config)
    assert isinstance(direct, MaterializedGatherPlan)
    assert direct.workspace_bytes == captured[0].get_workspace_size()
    assert [node.node_type for node in graph.nodes] == [NodeType.GATHER, NodeType.MATMUL]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_frost_materialized_integer_gather_strided_output(dtype):
    if not torch.cuda.is_available():
        pytest.skip("materialized gather requires CUDA")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    dt = cudnn.data_type.INT32 if dtype == torch.int32 else cudnn.data_type.INT64
    graph = cudnn.pygraph(io_data_type=dt, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[7], stride=[0], data_type=dt, name="source")
    indices = graph.tensor(dim=[2, 3], stride=[3, 1], data_type=cudnn.data_type.INT64, name="indices")
    output = graph.gather(source, indices).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    output.set_stride([1, 2])
    plan = MaterializedGatherPlan(available_routes(graph)[0])
    src = torch.full((1,), (1 << 40) + 7 if dtype == torch.int64 else 7, device="cuda", dtype=dtype).expand(7)
    ids = torch.tensor([[0, -1, 6], [7, 3, -(1 << 40)]], device="cuda", dtype=torch.int64)
    dst = torch.full((3, 2), -99, device="cuda", dtype=dtype).T
    stream = torch.cuda.current_stream().cuda_stream
    plan({source: src, indices: ids, output: dst}, stream=stream)
    expected = torch.where((ids >= 0) & (ids < 7), src[0], 0)
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
    previous = dst.clone()
    plan({source: src, indices: ids, output: dst}, stream=stream)
    assert torch.equal(dst, previous)


@pytest.mark.parametrize("family", ["sm100", "sm120"])
def test_frost_standalone_gather_default_direct_config(family, monkeypatch):
    from importlib import import_module
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan

    backend = import_module(f"cudnn.gemm.frost.{family}.compiler")
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[3, 4], stride=[4, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[2], stride=[1], data_type=cudnn.data_type.INT64, name="indices")
    graph.gather(source, indices).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    backend.probe_supported(graph)
    assert isinstance(backend.jit_from_cudnn_graph(graph), MaterializedGatherPlan)
    with pytest.raises(NotImplementedError, match="standalone gather"):
        backend.jit_from_cudnn_graph(graph, config=backend.DEFAULT_CONFIG)

    # Omitted config still means the historical default for ordinary GEMMs.
    ordinary = SimpleNamespace(nodes=[])
    marker = object()
    monkeypatch.setattr(backend, "_analyze_graph", lambda _: ("chain", "binding"))
    monkeypatch.setattr(backend, "jit_from_chain", lambda chain, binding, config, **kwargs: marker if config is backend.DEFAULT_CONFIG else None)
    assert backend.jit_from_cudnn_graph(ordinary) is marker


@pytest.mark.parametrize("mode", ["identity", "transpose", "chain"])
@pytest.mark.parametrize("transpose_indices", [False, True])
def test_frost_materialized_gather_input_views_native_capture(mode, transpose_indices):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("materialized gather requires CUDA SM80 or newer")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[3, 4, 5], stride=[20, 5, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[2, 3], stride=[3, 1], data_type=cudnn.data_type.INT64, name="indices")
    if mode == "identity":
        logical_source = graph.reshape(source).set_dim([3, 4, 5]).set_stride([20, 5, 1])
    elif mode == "transpose":
        logical_source = graph.transpose(source, permutation=[2, 0, 1])
    else:
        reshaped = graph.reshape(source).set_dim([3, 20]).set_stride([20, 1])
        logical_source = graph.transpose(reshaped, permutation=[1, 0])
    logical_indices = graph.transpose(indices, permutation=[1, 0]) if transpose_indices else indices
    output = graph.gather(logical_source, logical_indices, axis=0).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    route = available_routes(graph)[0]
    assert route.gathers[0].source is source
    assert route.gathers[0].indices is indices
    plan = MaterializedGatherPlan(route)
    assert set(plan.bound) == {source, indices, output}
    assert plan.workspace_bytes == 0
    src = torch.arange(60, device="cuda", dtype=torch.float32).reshape(3, 4, 5)
    ids = torch.tensor([[0, 1, -1], [2, 99, 0]], device="cuda", dtype=torch.int64)
    out = torch.full(output.dim, float("nan"), device="cuda")
    pack = {source: src, indices: ids, output: out}
    stream, captured = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(torch.cuda.current_stream())
        plan(pack, stream.cuda_stream)
        with torch.cuda.graph(captured, stream=stream):
            plan(pack, stream.cuda_stream)
        for changed in (False, True):
            if changed:
                src.add_(7)
                ids.copy_(torch.roll(ids.flatten(), 1).reshape(2, 3))
            out.fill_(float("nan"))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                captured.replay()
            torch.cuda.current_stream().wait_stream(stream)
            viewed = src if mode == "identity" else src.permute(2, 0, 1) if mode == "transpose" else src.view(3, 20).T
            selected_ids = ids.T if transpose_indices else ids
            flat_ids = selected_ids.flatten()
            expected = viewed[flat_ids.clamp(0, viewed.shape[0] - 1)]
            valid = ((flat_ids >= 0) & (flat_ids < viewed.shape[0])).reshape(-1, *([1] * (viewed.ndim - 1)))
            expected = torch.where(valid, expected, 0).reshape(out.shape)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        before = out.clone()
        bad = dict(pack)
        bad[source] = src.transpose(1, 2).contiguous().reshape(src.shape)
        # The changed storage is still a legal binding with the original shape
        # and strides; the plan must read the newly bound source, not cache it.
        plan(bad, stream.cuda_stream)
        torch.cuda.current_stream().wait_stream(stream)
        assert not torch.equal(out, before)
    finally:
        captured.reset()


@pytest.mark.parametrize("port", ["source", "indices", "output"])
def test_frost_materialized_gather_alignment_rejects_before_enqueue(port, monkeypatch):
    from cudnn.frost import buffers
    from cudnn.gemm.frost import source_loader
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[3, 4], stride=[4, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[2], stride=[1], data_type=cudnn.data_type.INT64, name="indices")
    output = graph.gather(source, indices).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    calls = []

    monkeypatch.setattr(source_loader, "_import_kernel", lambda _: SimpleNamespace(compile=lambda: lambda *args: calls.append("enqueue")))
    plan = MaterializedGatherPlan(available_routes(graph)[0])
    pack = {}
    for tensor, name, dt, address in (
        (source, "source", "float32", 0x200000),
        (indices, "indices", "int64", 0x300000),
        (output, "output", "float32", 0x400000),
    ):
        code, bits = buffers.DTYPES[dt]
        pack[tensor] = cudnn._pybind_module.make_operand_buffer(
            address + (1 if name == port else 0), list(tensor.dim), code, bits, plan.device, list(tensor.stride)
        )
    # Native metadata addresses are inspected, never exported or dereferenced.
    monkeypatch.setattr(buffers, "probe", lambda value: (value.data_ptr(), tuple(value.shape), tuple(value.stride()), buffers.dtype_name(value), plan.device))
    with pytest.raises(ValueError, match="pointer alignment"):
        plan(pack, 17)
    assert calls == []


def test_frost_fused_gather_preserves_shared_call_convention():
    from cudnn.gemm.frost.gather_execution import build_execution_plan

    graph, *_ = _graph((2,))
    calls = []

    class GroupedExecutor:
        def __init__(self, chain, binding):
            self.chain, self.binding, self.workspace_bytes = chain, binding, 128

        def __call__(self, pack, workspace=None, stream=None):
            calls.append((pack, workspace, stream))

    backend = SimpleNamespace(
        _check_block_scale_sign=lambda state: None,
        probe_cutedsl=lambda: None,
        plan_config=lambda *args, **kwargs: object(),
        probe_chain=lambda *args: None,
        jit_from_chain=lambda chain, binding, config: GroupedExecutor(chain, binding),
    )
    plan = build_execution_plan(graph, backend=backend)
    assert plan.chain.has_moe
    assert plan.workspace_bytes == 128
    plan("pack", 17, "workspace")
    assert calls == [("pack", "workspace", 17)]

    # The wrapper exposes the plan capabilities the graph reads; the graph's
    # own plan adapter must see them without attribute forwarding.
    from cudnn.gemm.frost.engine import _FrostGemmPlan

    assert plan.takes_variant_pack is True
    assert plan.get_workspace_size() == 128 and plan.get_context_size() == 0
    wrapped = _FrostGemmPlan(plan)
    assert wrapped.get_workspace_size() == 128
    assert wrapped.get_workspace_size_for_shapes([], []) == 128


def _negative_gather_graph():
    """The 5x7 row gather from the review: INT64 row ids select columns of a FP32 source."""
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[5, 7], stride=[7, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[3], stride=[1], data_type=cudnn.data_type.INT64, name="indices")
    output = graph.gather(source, indices, axis=1).set_output(True)
    graph.validate()
    graph.create_execution_plans([cudnn.heur_mode.A])
    graph.check_support()
    graph.build_plans()
    return graph, source, indices, output


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("view", ["indices", "source"])
def test_frost_gather_public_execute_rejects_negative_view(view):
    """A lazy negative view's sign lives only in producer metadata.

    `torch._neg_view` keeps data_ptr, shape, strides and contiguity; DLPack and
    the raw-pointer binding drop the sign, so the logical indices [0,-1,-2]
    silently loaded rows [1,2,3] instead of zero-filling. The public binding
    boundary must reject it before conversion / any launch and leave the output
    untouched. `resolve_neg()` is the documented call, and then the same
    indices zero-fill as documented.
    """
    if not torch.cuda.is_available():
        pytest.skip("graph.execute requires a device")
    graph, source, indices, output = _negative_gather_graph()
    src = torch.arange(1, 36, device="cuda", dtype=torch.float32).reshape(5, 7)
    ids = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int64)
    out = torch.full((5, 3), float("nan"), device="cuda", dtype=torch.float32)
    pack = {source: src, indices: ids, output: out}
    if view == "indices":
        # The review's probe: the *logical* indices are [0, -1, -2].
        pack[indices] = torch._neg_view(ids)
    else:
        pack[source] = torch._neg_view(src)
    handle = cudnn.create_handle()
    try:
        target = indices if view == "indices" else source
        with pytest.raises(ValueError, match=f"uid {target.get_uid()}.*negative bit"):
            graph.execute(pack, None, handle=handle)
        # Rejected during binding: nothing was enqueued and no output was written.
        assert torch.isnan(out).all()
        plain = {key: (value.resolve_neg() if value.is_neg() else value) for key, value in pack.items()}
        graph.execute(plain, None, handle=handle)
        torch.cuda.synchronize()
        # With the negated values materialized the documented contract holds:
        # the logical indices [0, -1, -2] zero-fill the negative slots, and a
        # negative source view reads the negated source.
        if view == "indices":
            logical = plain[indices]
            valid = (logical >= 0) & (logical < src.shape[1])
            expected = torch.where(valid, plain[source][:, logical.clamp(0, src.shape[1] - 1)], 0)
        else:
            expected = plain[source][:, ids]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    finally:
        cudnn.destroy_handle(handle)


@pytest.mark.no_workspace_shim
def test_frost_gather_direct_materialized_plan_rejects_negative_view():
    """The direct compiled plan is a caller boundary too, not only graph.execute."""
    if not torch.cuda.is_available():
        pytest.skip("materialized gather requires CUDA")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[5, 7], stride=[7, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[3], stride=[1], data_type=cudnn.data_type.INT64, name="indices")
    output = graph.gather(source, indices, axis=1).set_output(True)
    plan = MaterializedGatherPlan(available_routes(graph)[0])
    src = torch.arange(1, 36, device="cuda", dtype=torch.float32).reshape(5, 7)
    ids = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int64)
    out = torch.full((5, 3), float("nan"), device="cuda", dtype=torch.float32)
    pack = {source: src, indices: torch._neg_view(ids), output: out}
    stream = torch.cuda.current_stream().cuda_stream
    with pytest.raises(ValueError, match="negative view"):
        plan(pack, stream=stream)
    assert torch.isnan(out).all()
    # The values were never negated on the device: resolve_neg copies them.
    pack[indices] = ids.resolve_neg()
    plan(pack, stream=stream)
    torch.cuda.synchronize()
    expected = src[:, [0, 1, 2]]
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("view", ["indices", "source"])
def test_frost_fused_gather_resolver_rejects_negative_view(view):
    """Fused grouped plans resolve through the same shared boundary.

    The SM100/SM120 fused launch is not available on Hopper, so the resolver
    the fused compiled plan calls (`_resolve_moe_variant_pack` ->
    `resolve_variant_pack`) is exercised directly with real CUDA carriers.
    """
    if not torch.cuda.is_available():
        pytest.skip("runtime carrier test requires CUDA")
    from cudnn.gemm.frost import compiler
    from cudnn.gemm.frost.compiler import _resolve_moe_variant_pack

    g, source, indices, weight, _, out = _graph((2,))
    chain, binding = _lowered_graph(g)
    compiled = SimpleNamespace(chain=chain, binding=binding, _compiler=compiler, device=torch.cuda.current_device())
    pack = {
        source: torch.randn(source.get_dim(), device="cuda", dtype=torch.bfloat16),
        indices: torch.zeros(indices.get_dim(), device="cuda", dtype=torch.int32),
        weight: torch.randn(weight.get_dim(), device="cuda", dtype=torch.bfloat16),
        out: torch.full(out.get_dim(), float("nan"), device="cuda", dtype=torch.bfloat16),
    }
    pack[indices] = torch.randn(indices.get_dim(), device="cuda", dtype=torch.float32).to(torch.int32)
    target = indices if view == "indices" else source
    pack[target] = torch._neg_view(pack[target])
    with pytest.raises(ValueError, match="negative view"):
        _resolve_moe_variant_pack(compiled, pack)
    # The same pack with materialized values still resolves.
    pack[target] = pack[target].resolve_neg()
    resolved = _resolve_moe_variant_pack(compiled, pack)
    assert resolved[0][0].data_ptr() == pack[source].data_ptr()


def _shared_transpose_graph(weight):
    """``matmul(gather(transpose(X), ids), weight)`` with the same storage on both sides."""
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = graph.tensor(dim=[128, 128], stride=[128, 1], data_type=cudnn.data_type.BFLOAT16, name="X")
    transposed = graph.transpose(x, permutation=[1, 0])
    indices = graph.tensor(dim=[37], stride=[1], data_type=cudnn.data_type.INT32, name="indices")
    selected = graph.gather(transposed, indices, axis=0, name="selected")
    weight_tensor = transposed if weight == "transposed" else x
    out = graph.matmul(selected, weight_tensor, name="scores").set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    return graph, x, transposed, indices, out


@pytest.mark.parametrize("weight", ["transposed", "direct"])
def test_frost_shared_transpose_keeps_roles_independent(weight):
    """Two roles on one storage tensor cannot compose their projections.

    Appending the gather source's transpose and the weight's transpose onto the
    same metadata cancels them and silently computes gather(X) @ X. Identical
    projections still decline the fused loader for MN-major rows; every case
    must keep the logical materialized route instead.
    """
    from cudnn.gemm.frost.gather_execution import available_routes
    from cudnn.gemm.frost.layouts import ViewStep

    graph, x, transposed, indices, out = _shared_transpose_graph(weight)
    with pytest.raises(NotImplementedError):
        _lowered_graph(graph)
    routes = available_routes(graph)
    assert [len(route.gathers) for route in routes] == [1]
    stage = routes[0].gathers[0]
    assert stage.source is x and stage.source_view is not None
    assert stage.source_view.steps == (ViewStep("transpose", (1, 0)),)
    assert (stage.source_view.target_shape, stage.source_view.target_stride) == ((128, 128), (1, 128))


@pytest.mark.parametrize("weight", ["transposed", "direct"])
def test_frost_shared_transpose_matches_the_logical_product(weight):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12):
        pytest.skip("full FROST GEMM fallback requires Blackwell")
    from cudnn.gemm.frost.engine import FrostGemmEngine
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan
    from cudnn.engines.base import ExecutionContext, PlanConfig

    graph, x, transposed, indices, out = _shared_transpose_graph(weight)
    engine = FrostGemmEngine()
    engine.check_support(graph)
    compiled = engine.build_plan(graph, PlanConfig(0), ExecutionContext())
    plan = compiled._compiled
    assert isinstance(plan, MaterializedGatherPlan) and len(plan.route.gathers) == 1
    x_value = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    x_value[0, 1] = 1
    ids = torch.arange(37, device="cuda", dtype=torch.int32)
    out_value = torch.full(out.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(compiled.get_workspace_size(), device="cuda", dtype=torch.uint8)
    plan({x: x_value, indices: ids, out: out_value}, workspace=workspace)
    torch.cuda.synchronize()
    t_value = x_value.T
    gathered = t_value[ids.long()]
    weight_value = t_value if weight == "transposed" else x_value
    expected = (gathered.float() @ weight_value.float()).to(torch.bfloat16)
    assert expected[0, 1].item() == (0 if weight == "transposed" else 1)  # cancelled gather(X) @ X gives 2
    torch.testing.assert_close(out_value, expected, rtol=2e-2, atol=2e-2)


def test_frost_materialized_gather_omitted_stream_uses_caller_stream():
    """A direct plan call with no stream follows the caller's nondefault stream."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("materialized gather requires CUDA SM80 or newer")
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan, available_routes

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    source = graph.tensor(dim=[5, 7], stride=[7, 1], data_type=cudnn.data_type.FLOAT, name="source")
    indices = graph.tensor(dim=[3], stride=[1], data_type=cudnn.data_type.INT64, name="indices")
    output = graph.gather(source, indices, axis=1).set_output(True)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    plan = MaterializedGatherPlan(available_routes(graph)[0])
    src = torch.arange(1, 36, device="cuda", dtype=torch.float32).reshape(5, 7)
    ids = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int64)
    out = torch.full((5, 3), float("nan"), device="cuda", dtype=torch.float32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plan({source: src, indices: ids, output: out})
    stream.synchronize()
    torch.testing.assert_close(out, src[:, [0, 1, 2]], rtol=0, atol=0)

    # Changed inputs published on the same nondefault stream, still no stream=.
    with torch.cuda.stream(stream):
        src.mul_(2)
        ids.copy_(torch.tensor([4, 3, 2], device="cuda", dtype=torch.int64))
        out.fill_(float("nan"))
        plan({source: src, indices: ids, output: out})
    stream.synchronize()
    torch.testing.assert_close(out, src[:, [4, 3, 2]], rtol=0, atol=0)

    # Capture on a nondefault stream without naming it: a launch on stream 0
    # would not be part of the capture stream at all.
    captured = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    try:
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(captured, stream=capture_stream):
            plan({source: src, indices: ids, output: out})
        out.fill_(float("nan"))
        captured.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, src[:, [4, 3, 2]], rtol=0, atol=0)
    finally:
        captured.reset()


def test_frost_materialized_gather_full_gemm_omitted_stream_nondefault():
    """Gather and GEMM share the caller's resolved stream when stream is omitted."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12):
        pytest.skip("full FROST GEMM fallback requires Blackwell")
    from cudnn.gemm.frost.engine import FrostGemmEngine
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan
    from cudnn.engines.base import ExecutionContext, PlanConfig

    graph, source, indices, weight, selected, output = _materialization_graph(side="a")
    engine = FrostGemmEngine()
    engine.check_support(graph)
    compiled = engine.build_plan(graph, PlanConfig(0), ExecutionContext())
    plan = compiled._compiled
    assert isinstance(plan, MaterializedGatherPlan)
    src = torch.randn(source.dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(37, device="cuda", dtype=torch.int64)
    ids[0], ids[-1] = -1, 1 << 40
    weights = torch.empty_strided(weight.dim, weight.stride, device="cuda", dtype=torch.bfloat16).normal_()
    out = torch.full(output.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(compiled.get_workspace_size(), device="cuda", dtype=torch.uint8)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    pack = {source: src, indices: ids, weight: weights, output: out}
    for changed in (False, True):
        if changed:
            with torch.cuda.stream(stream):
                src.add_(1)
                ids.copy_(torch.roll(ids, 5))
                out.fill_(float("nan"))
                plan(pack, workspace=workspace)  # stream omitted
        else:
            with torch.cuda.stream(stream):
                plan(pack, workspace=workspace)  # stream omitted
        stream.synchronize()
        gathered = src[ids.clamp(0, 70)].clone()
        gathered[(ids < 0) | (ids >= 71)] = 0
        expected = gathered.float() @ weights.float()
        torch.testing.assert_close(out, expected.to(torch.bfloat16), rtol=2e-2, atol=2e-2)


def _shared_residual_graph():
    """``matmul(gather(transpose(X), ids), B=0) + X`` on one MN-major input X."""
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = graph.tensor(dim=[1, 128, 128], stride=[16384, 1, 128], data_type=cudnn.data_type.BFLOAT16, name="X")
    transposed = graph.transpose(x, permutation=[0, 2, 1])
    indices = graph.tensor(dim=[128], stride=[1], data_type=cudnn.data_type.INT32, name="indices")
    selected = graph.gather(transposed, indices, axis=1)
    weight = graph.tensor(dim=[1, 128, 128], stride=[16384, 128, 1], data_type=cudnn.data_type.BFLOAT16, name="B")
    residual = graph.matmul(selected, weight, name="scores")
    out = graph.add(residual, x, name="with_residual")
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    for node in graph.nodes:
        node.infer_properties(graph.context)
    return graph, x, transposed, indices, weight, out


def test_frost_shared_projected_auxiliary_keeps_declared_view():
    """An epilogue residual on the gather source's storage reads its own declaration."""
    from cudnn.gemm.frost.gather_execution import available_routes

    graph, x, transposed, indices, weight, out = _shared_residual_graph()
    with pytest.raises(NotImplementedError, match="auxiliary"):
        _lowered_graph(graph)
    routes = available_routes(graph)
    assert [len(route.gathers) for route in routes] == [1]
    route = routes[0]
    assert route.gathers[0].source is x
    assert route.binding.aux == [x]
    assert all(t is not x for t, _ in route.binding.operand_views)


def test_frost_shared_projected_auxiliary_matches_declared_residual():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12):
        pytest.skip("full FROST GEMM fallback requires Blackwell")
    from cudnn.gemm.frost.engine import FrostGemmEngine
    from cudnn.gemm.frost.gather_execution import MaterializedGatherPlan
    from cudnn.engines.base import ExecutionContext, PlanConfig

    graph, x, transposed, indices, weight, out = _shared_residual_graph()
    engine = FrostGemmEngine()
    engine.check_support(graph)
    compiled = engine.build_plan(graph, PlanConfig(0), ExecutionContext())
    plan = compiled._compiled
    assert isinstance(plan, MaterializedGatherPlan) and len(plan.route.gathers) == 1
    x_value = torch.empty_strided(x.get_dim(), x.get_stride(), device="cuda", dtype=torch.bfloat16).normal_()
    x_value[0, 0, 1] = 1
    x_value[0, 1, 0] = 0
    ids = torch.arange(128, device="cuda", dtype=torch.int32)
    weight_value = torch.zeros(1, 128, 128, device="cuda", dtype=torch.bfloat16)
    out_value = torch.full(out.dim, float("nan"), device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(compiled.get_workspace_size(), device="cuda", dtype=torch.uint8)
    plan({x: x_value, indices: ids, weight: weight_value, out: out_value}, workspace=workspace)
    torch.cuda.synchronize()
    assert out_value[0, 0, 1].item() == 1
    torch.testing.assert_close(out_value, x_value)
