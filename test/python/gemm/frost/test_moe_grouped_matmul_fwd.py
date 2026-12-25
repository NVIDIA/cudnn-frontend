# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoE grouped matmul forward (NONE, GATHER and SCATTER): analyzer detection + end-to-end
correctness vs a torch group-loop reference (uneven + empty groups)."""

from __future__ import annotations

import pathlib

import cudnn
import cutlass
from dataclasses import replace

import pytest
import torch

from gemm_test_utils import (
    requires_sm100_tree,
    requires_sm100,
    requires_sm120,
    requires_matmul_gpu,
    assert_quant_scale_blob_guard as _assert_quant_scale_blob_guard,
    Plan as _plan,
    ceil_div as _ceil_div,
    to_blocked as _to_blocked,
    block_quant_ref as _block_quant_ref,
    reduction_ref as _reduction_ref,
    reduction_dims as _reduction_dims,
    keep_kernel_ptx,
    kernel_ptx,
    brev_bfind_types,
    FULL_EXPERT_REDUCE_OFFSETS as _FULL_EXPERT_REDUCE_OFFSETS,
    plan_as_sm100,
    INT8_STORE_VALUES,
    int8_store_ref,
)

from cudnn.gemm.frost.compiler import force_stg_epi, jit_from_cudnn_graph
from cudnn.gemm.frost.graph_analyzer import analyze, analyze_with_binding
from cudnn.gemm.frost.tile_config import by_name

pytestmark = pytest.mark.L0


def _vp_moe(compiled, token, weight, fto, output):
    """MoE single-GEMM variant-pack dict from the binding."""
    from gemm_test_utils import graph_binding

    bd = graph_binding(compiled)
    outs = list(output) if isinstance(output, (list, tuple)) else [output]
    vp = {
        bd.a_operands[0]: token,
        bd.b_operands[0]: weight,
        bd.first_token_offset: fto,
    }
    vp.update({t: buf for t, buf in zip(bd.outputs, outs)})
    return vp


_CFG = "CONFIG_sm100_128x256x128_128x256x32_cluster2x1"
# (config name, cta_group): 2-CTA cluster2x1 (reference) + 1-CTA cluster1x1.
_GEOMETRIES = [
    ("CONFIG_sm100_128x256x128_128x256x32_cluster2x1", 2),
    ("CONFIG_sm100_128x256x128_128x256x32_cluster1x1", 1),
    # CTA tiles split across several MMA instructions along M (mma_size_m).
    ("CONFIG_sm100_256x256x128_128x256x32_cluster2x1", 2),  # mma_size_m=2 on the pair
    ("CONFIG_sm100_256x128x128_128x128x32_cluster1x1", 1),  # mma_size_m=2
    ("CONFIG_sm100_128x128x128_64x128x32_cluster1x1", 1),  # mma_size_m=2 at mma_inst_m=64
    ("CONFIG_sm100_512x128x128_128x128x32_cluster1x1", 1),  # mma_size_m=4, two A TMA boxes
    ("CONFIG_sm100_512x128x128_128x128x32_cluster2x1", 2),
    ("CONFIG_sm100_128x256x128_128x256x32_cluster2x2", 1),
    ("CONFIG_sm100_128x256x128_128x256x32_cluster4x2", 2),
]

# The plain-e2e test additionally covers N-tiles that are not a multiple of 32
# (pow2 epilogue subtile spans). Kept OUT of _GEOMETRIES: the N-major-weight
# and block-quant tests legitimately reject these tiles (swizzle-group /
# vsize-divisibility gates).
_GEOMETRIES_STEP8 = _GEOMETRIES + [
    ("CONFIG_sm100_128x40x128_128x40x32_cluster1x1", 1),
    ("CONFIG_sm100_128x144x128_128x144x32_cluster2x1", 2),
]

_QUANT_CASES = [
    (
        "e4m3_out_e8m0_scale",
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        False,
        [64, 0, 128, 64],
        256,
    ),
    (
        "e5m2_out_e8m0_scale",
        cudnn.data_type.FP8_E5M2,
        torch.float8_e5m2,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        False,
        [64, 0, 128, 64],
        256,
    ),
    (
        "e4m3_out_e4m3_scale",
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        False,
        [64, 0, 128, 64],
        256,
    ),
    (
        "e4m3_out_e8m0_scale_f8_128x4",
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        True,
        [100, 0, 120, 80],
        160,
    ),
]


def _quant_scale_shape(S: int, N: int, reorder: bool) -> tuple[int, int, int]:
    if reorder:
        return (1, _ceil_div(S, 128) * 128, _ceil_div(N // 32, 4) * 4)
    return (1, S, N // 32)


def _build_graph(
    E: int,
    S: int,
    N: int,
    K: int,
    mode=cudnn.moe_grouped_matmul_mode.NONE,
    token_index=None,
    offset_dt=cudnn.data_type.INT32,
    num_groups: int | None = None,
    output_dt=cudnn.data_type.BFLOAT16,
    reduction_mode=None,
    reduction_dims: tuple[int, int, int] | None = None,
    reduction_stride: tuple[int, int, int] | None = None,
    reduction_dt=cudnn.data_type.FLOAT,
    reduction_compute_dt=None,
    reduction_group_offset: bool = False,
    quant: bool = False,
    quant_out_dt=cudnn.data_type.FP8_E4M3,
    quant_scale_dt=cudnn.data_type.FP8_E8M0,
    quant_scale_reorder: bool = False,
    quant_scale_dim: tuple[int, int, int] | None = None,
    weight_major: str = "k",
    gather_rows: int | None = None,
    quant_block_size: int = 32,
):
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    tok = g.tensor(
        name="token",
        dim=[1, S, K],
        stride=[S * K, K, 1],
        data_type=cudnn.data_type.BFLOAT16,
    )
    w = g.tensor(
        name="weight",
        dim=[E, K, N],
        stride=[K * N, 1, K] if weight_major == "k" else [K * N, N, 1],
        data_type=cudnn.data_type.BFLOAT16,
    )
    fto_groups = E if num_groups is None else num_groups
    fto = g.tensor(
        name="first_token_offset",
        dim=[fto_groups + 1, 1, 1],
        stride=[1, 1, 1],
        data_type=offset_dt,
    )
    kwargs = {} if token_index is None else {"token_index": token_index}
    if gather_rows is not None:
        mode = cudnn.moe_grouped_matmul_mode.GATHER
        kwargs["token_index"] = g.tensor(name="token_index", dim=[1, gather_rows, 1], stride=[gather_rows, 1, 1], data_type=cudnn.data_type.INT32)
    out = g.moe_grouped_matmul(
        tok,
        w,
        fto,
        mode=mode,
        compute_data_type=cudnn.data_type.FLOAT,
        name="moe",
        **kwargs,
    )
    if reduction_mode is not None:
        red_kwargs = {}
        if reduction_compute_dt is not None:
            red_kwargs["compute_data_type"] = reduction_compute_dt
        if reduction_group_offset:
            red_kwargs["group_offset"] = fto
        R = g.reduction(input=out, mode=reduction_mode, name="red", **red_kwargs)
        assert reduction_dims is not None
        stride = reduction_stride
        if stride is None:
            stride = (
                reduction_dims[1] * reduction_dims[2],
                reduction_dims[2],
                1,
            )
        R.set_dim(list(reduction_dims)).set_stride(list(stride))
        R.set_output(True).set_data_type(reduction_dt)
    if quant:
        q, q_scale = g.block_scale_quantize(input=out, block_size=quant_block_size, name="q")
        q.set_data_type(quant_out_dt).set_output(True)
        if quant_scale_dim is not None:
            q_scale.set_dim(list(quant_scale_dim)).set_stride([quant_scale_dim[1] * quant_scale_dim[2], quant_scale_dim[2], 1])
        q_scale.set_data_type(quant_scale_dt).set_output(True)
        if quant_scale_reorder:
            q_scale.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
        return g
    out.set_data_type(output_dt).set_output(True)
    return g


# --------------------------------------------------------------------------- #
# Analyzer (no GPU needed)
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only_test
def test_analyzer_detects_moe_grouped_matmul_fwd() -> None:
    E, S, N, K = 8, 768, 256, 128
    chain = analyze(_build_graph(E, S, N, K))
    assert chain.has_moe
    assert chain.moe.num_experts == E
    assert chain.moe.mode == "none"
    assert chain.moe.offset_dtype == "int32"
    assert (chain.matmul.M, chain.matmul.N, chain.matmul.K) == (S, N, K)
    assert chain.matmul.a_major == "k" and chain.matmul.b_major == "k"
    assert chain.output_dtype == "bf16"


@pytest.mark.cpu_only_test
def test_analyzer_offset_dtype_int64() -> None:
    chain = analyze(_build_graph(8, 768, 256, 128, offset_dt=cudnn.data_type.INT64))
    assert chain.moe.offset_dtype == "int64"


@pytest.mark.cpu_only_test
def test_analyzer_detects_moe_grouped_matmul_fwd_reduction() -> None:
    chain = analyze(
        _build_graph(
            8,
            768,
            256,
            128,
            reduction_mode=cudnn.reduction_mode.AMAX,
            reduction_dims=(1, 1, 256),
        )
    )
    assert chain.has_moe
    assert len(chain.reductions) == 1
    assert chain.reductions[0].mode == "amax"
    assert chain.reductions[0].source_ref < 0
    assert not chain.reductions[0].grouped_by_moe
    assert [o.source for o in chain.outputs] == ["matmul", "reduction_0"]


@pytest.mark.cpu_only_test
def test_analyzer_detects_moe_grouped_matmul_fwd_group_reduction() -> None:
    chain = analyze(
        _build_graph(
            8,
            768,
            256,
            128,
            reduction_mode=cudnn.reduction_mode.AMAX,
            reduction_dims=(8, 1, 1),
            reduction_group_offset=True,
        )
    )
    assert chain.has_moe
    assert len(chain.reductions) == 1
    assert chain.reductions[0].mode == "amax"
    assert chain.reductions[0].dim == (8, 1, 1)
    assert chain.reductions[0].grouped_by_moe


@pytest.mark.cpu_only_test
def test_analyzer_rejects_moe_group_reduction_without_group_offset() -> None:
    with pytest.raises(ValueError, match="axis 0"):
        analyze(
            _build_graph(
                8,
                768,
                256,
                128,
                reduction_mode=cudnn.reduction_mode.AMAX,
                reduction_dims=(8, 1, 1),
            )
        )


@pytest.mark.cpu_only_test
def test_analyzer_rejects_moe_group_reduction_wrong_offset_dim() -> None:
    with pytest.raises(ValueError, match="groupOffset.*num_groups"):
        analyze(
            _build_graph(
                8,
                768,
                256,
                128,
                reduction_mode=cudnn.reduction_mode.AMAX,
                reduction_dims=(1, 1, 1),
                reduction_group_offset=True,
            )
        )


@pytest.mark.cpu_only_test
def test_analyzer_rejects_gather_index_with_wrong_axes() -> None:
    E, S, N, K = 8, 768, 256, 128
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    tok = g.tensor(
        name="token",
        dim=[1, S, K],
        stride=[S * K, K, 1],
        data_type=cudnn.data_type.BFLOAT16,
    )
    w = g.tensor(
        name="weight",
        dim=[E, K, N],
        stride=[K * N, 1, K],
        data_type=cudnn.data_type.BFLOAT16,
    )
    fto = g.tensor(
        name="first_token_offset",
        dim=[E + 1, 1, 1],
        stride=[1, 1, 1],
        data_type=cudnn.data_type.INT32,
    )
    idx = g.tensor(name="idx", dim=[S, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    out = g.moe_grouped_matmul(
        tok,
        w,
        fto,
        token_index=idx,
        mode=cudnn.moe_grouped_matmul_mode.GATHER,
        name="moe",
    )
    out.set_output(True)
    with pytest.raises(ValueError, match="token_index must have shape"):
        analyze(g)


# --------------------------------------------------------------------------- #
# GATHER: indexed token loads, with independent source and routed extents
# --------------------------------------------------------------------------- #


def _build_gather_graph(
    *,
    source_rows=137,
    rows=257,
    k=96,
    n=96,
    swiglu=False,
    m_major=False,
    index_stride=1,
    activation=False,
    input_dt=cudnn.data_type.BFLOAT16,
    compute_dt=cudnn.data_type.FLOAT,
):
    g = cudnn.pygraph(
        io_data_type=input_dt,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=compute_dt,
    )
    x = g.tensor(name="token", dim=[1, source_rows, k], stride=[source_rows * k, k, 1])
    weights = [g.tensor(name=f"w{i}", dim=[3, k, n], stride=[k * n, 1, k]) for i in range(2 if swiglu else 1)]
    offsets = g.tensor(name="offsets", dim=[7, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    indices = g.tensor(name="indices", dim=[1, rows, 1], stride=[rows * index_stride, index_stride, 1], data_type=cudnn.data_type.INT32)
    mm = [g.moe_grouped_matmul(x, w, offsets, token_index=indices, mode=cudnn.moe_grouped_matmul_mode.GATHER) for w in weights]
    y = g.mul(a=g.swish(input=mm[0]), b=mm[1]) if swiglu else mm[0]
    if activation:
        y = g.swish(input=y)
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    if m_major:
        y.set_stride([n * (rows + 7), 1, rows + 7])
    return g, x, weights, offsets, indices, y


def _build_scatter_graph(*, rows=387, n=96, k=96, top_k=3, m_major=False, activation=False):
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = g.tensor(name="tokens", dim=[1, rows, k], stride=[rows * k, k, 1])
    w = g.tensor(name="weights", dim=[3, k, n], stride=[k * n, 1, k])
    offsets = g.tensor(name="offsets", dim=[7, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    indices = g.tensor(name="indices", dim=[1, rows, 1], stride=[rows, 1, 1], data_type=cudnn.data_type.INT32)
    ks = g.tensor(name="ks", dim=[1, rows, 1], stride=[rows, 1, 1], data_type=cudnn.data_type.INT32)
    y = g.moe_grouped_matmul(x, w, offsets, token_index=indices, token_ks=ks, top_k=top_k, mode=cudnn.moe_grouped_matmul_mode.SCATTER)
    if activation:
        y = g.swish(input=y)
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    if m_major:
        y.set_stride([n * (rows + 5), 1, rows + 5])
    return g, x, w, offsets, indices, ks, y


def _build_combine_graph(*, m_major=False, output_dt=cudnn.data_type.BFLOAT16, rows=387, tokens=129, n=96):
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = g.tensor(name="tokens", dim=[1, rows, 96], stride=[rows * 96, 96, 1])
    w = g.tensor(name="weights", dim=[3, 96, n], stride=[96 * n, 1, 96])
    offsets = g.tensor(name="offsets", dim=[7, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    indices = g.tensor(name="indices", dim=[1, rows, 1], stride=[rows, 1, 1], data_type=cudnn.data_type.INT32)
    ks = g.tensor(name="ks", dim=[1, rows, 1], stride=[rows, 1, 1], data_type=cudnn.data_type.INT32)
    scores = g.tensor(name="scores", dim=[1, tokens, 3], stride=[tokens * 3, 3, 1], data_type=cudnn.data_type.FLOAT)
    y = g.moe_grouped_matmul(x, w, offsets, token_index=indices, token_ks=ks, top_k_scores=scores, top_k=3, mode=cudnn.moe_grouped_matmul_mode.COMBINE)
    y.set_output(True).set_data_type(output_dt)
    y.set_stride([n * (tokens + 5), 1, tokens + 5] if m_major else [tokens * (n + 16), n + 16, 1])
    return g, x, w, offsets, indices, ks, scores, y


def test_combine_shape_binding_and_support():
    from cudnn.gemm.frost.sm100 import compiler as C
    from cudnn.gemm.frost.sm120 import compiler as C120

    g, x, w, offsets, indices, ks, scores, y = _build_combine_graph()
    # Build through the public keyword API as well as analyze the graph.
    z = g.moe_grouped_matmul(x, w, offsets, token_index=indices, token_ks=ks, top_k_scores=scores, top_k=3, mode=cudnn.moe_grouped_matmul_mode.COMBINE)
    assert z.get_dim() == [1, 129, 96]
    with pytest.raises(NotImplementedError, match="COMBINE"):
        analyze(g)  # Two GEMMs cannot share the combined output yet.
    g, *_, scores, y = _build_combine_graph()
    g.validate()
    chain, binding = analyze_with_binding(g)
    assert chain.moe.mode == "combine" and chain.moe.top_k == 3
    assert chain.matmul.M == 387 and chain.matmul.out_dtype == "fp32"
    assert binding.top_k_scores is scores and scores in binding.bound_tensors()
    assert y.get_dim() == [1, 129, 96]
    C._check_executable(chain)
    C120._check_executable(chain)
    # The frontend can represent the enum; native operation construction declines.
    cpp = _build_combine_graph()[0]._lower_to_cpp()
    cpp.validate()
    assert '"COMBINE"' in repr(cpp)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="COMBINE"):
        cpp.build_operation_graph()
    from cudnn._gemm_validate import validate_graph

    scores.set_dim([1, 129, 2])
    with pytest.raises(ValueError, match="top_k_scores"):
        validate_graph(g)
    scores.set_dim([1, 129, 3])
    y.set_output(False)
    g.swish(input=y).set_output(True)
    with pytest.raises(NotImplementedError, match="COMBINE"):
        analyze(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fault", ["missing", "dtype", "shape", "stride", "output", "other_mode"])
def test_combine_metadata_rejected(fault):
    g, *_, scores, y = _build_combine_graph()
    if fault == "missing":
        g.nodes[0].inputs.pop("top_k_scores")
    elif fault == "dtype":
        scores.set_data_type(cudnn.data_type.BFLOAT16)
    elif fault == "shape":
        scores.set_dim([1, 129, 2])
    elif fault == "stride":
        scores.set_stride([774, 6, 2])
    elif fault == "output":
        y.set_dim([1, 387, 96])
    else:
        g.nodes[0].params["mode"] = cudnn.moe_grouped_matmul_mode.SCATTER
    with pytest.raises((ValueError, NotImplementedError), match="top_k_scores|COMBINE"):
        analyze(g)


@requires_sm100
@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("m_major,output_dt", [(False, torch.bfloat16), (False, torch.float16), (True, torch.float16), (False, torch.float32)])
def test_combine_numerics(swap_ab, m_major, output_dt, monkeypatch):
    from cuda.bindings import runtime
    from cudnn.gemm.frost import compiler as C
    from cudnn.engines.manifest import MANIFEST
    from cudnn.gemm.frost.knobs import GemmKnobs

    dtype = {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float16: cudnn.data_type.HALF, torch.float32: cudnn.data_type.FLOAT}[output_dt]
    g, x, w, offsets, indices, ks, scores, y = _build_combine_graph(m_major=m_major, output_dt=dtype)
    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap_ab)
    compiled = C.jit_from_cudnn_graph(g, config=cfg)
    assert compiled.store_modes == ("stg",)
    torch.manual_seed(734)
    tokens = torch.randn(1, 387, 96, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(3, 96, 96, dtype=torch.bfloat16, device="cuda") * 0.1
    starts = [0, 3, 3, 134, 257, 258, 383]  # Unused capacity at the end.
    fto = torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1)
    destination = torch.randperm(387, device="cuda", dtype=torch.int32)
    index = (destination // 3).view(1, 387, 1)
    slots = (destination % 3).view(1, 387, 1)
    index[0, 10, 0], index[0, 11, 0] = -1, 129
    slots[0, 12, 0], slots[0, 13, 0] = -1, 3
    routing = torch.rand(1, 129, 3, device="cuda")
    routing[0, 0] = 0
    backing = torch.full((96, 134) if m_major else (134, 112), 123, device="cuda", dtype=output_dt)
    out = (backing[:, :129].T if m_major else backing[:129, :96]).unsqueeze(0)
    vp = {x: tokens, w: weights, offsets: fto, indices: index, ks: slots, scores: routing, y: out}
    workspace = torch.empty(compiled.workspace_bytes, dtype=torch.uint8, device="cuda")
    memset_calls = []
    memset, memset2d = runtime.cudaMemsetAsync, runtime.cudaMemset2DAsync

    def record_memset(ptr, value, nbytes, stream):
        memset_calls.append(("1d", int(ptr), int(nbytes), int(stream)))
        assert value == 0
        return memset(ptr, value, nbytes, stream)

    def record_memset2d(ptr, pitch, value, width, height, stream):
        memset_calls.append(("2d", int(ptr), int(pitch), int(width), int(height), int(stream)))
        assert value == 0
        return memset2d(ptr, pitch, value, width, height, stream)

    monkeypatch.setattr(runtime, "cudaMemsetAsync", record_memset)
    monkeypatch.setattr(runtime, "cudaMemset2DAsync", record_memset2d)

    def check_memset(stream=0):
        elem = out.element_size()
        if not m_major and out.stride(1) == 96:
            expected = ("1d", out.data_ptr(), out.numel() * elem, stream)
        else:
            pitch, width, height = (out.stride(2), 129, 96) if m_major else (out.stride(1), 96, 129)
            expected = ("2d", out.data_ptr(), pitch * elem, width * elem, height, stream)
        assert memset_calls == [expected]
        memset_calls.clear()

    def check():
        ref = torch.zeros(129, 96, device="cuda")
        for group, (begin, end) in enumerate(zip(starts, starts[1:])):
            result = tokens[0, begin:end].float() @ weights[group % 3].float().T
            ids, k = index.flatten()[begin:end].long(), slots.flatten()[begin:end].long()
            valid = (ids >= 0) & (ids < 129) & (k >= 0) & (k < 3)
            weighted = result[valid] * routing[0, ids[valid], k[valid], None]
            ref.index_add_(0, ids[valid], weighted.to(output_dt).float())
        tolerance = {torch.bfloat16: 0.025, torch.float16: 0.003, torch.float32: 2e-5}[output_dt]
        torch.testing.assert_close(out[0].float(), ref, atol=tolerance, rtol=tolerance)
        if m_major:
            assert torch.all(backing[:, 129:] == 123)
        else:
            assert torch.all(backing[129:] == 123) and torch.all(backing[:, 96:] == 123)

    compiled(vp, workspace=workspace)
    check_memset()
    check()
    if not swap_ab and not m_major:
        # Reuse the same plan with 16/8/4/2-byte destination alignment. Routing
        # changes row alignment for odd pitches; padding must never be added to.
        for shift, pitch in ((0, 96), (0, 100), (0, 98), (0, 97), (1, 112), (2, 112), (4, 112)):
            storage = torch.full((shift + 134 * pitch + 8,), 123, device="cuda", dtype=output_dt)
            backing = storage[shift:-8].view(134, pitch)
            out = backing[:129, :96].unsqueeze(0)
            vp[y] = out
            compiled(vp, workspace=workspace)
            check_memset()
            check()
            assert torch.all(storage[:shift] == 123) and torch.all(storage[-8:] == 123)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            compiled(vp, workspace=workspace, stream=torch.cuda.current_stream().cuda_stream)
        index.copy_(128 - index)
        slots.copy_(2 - slots)
        routing.mul_(0.5)
        starts[:] = [0, 0, 17, 129, 129, 380, 381]
        fto.copy_(torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1))
        out.fill_(99)
        graph.replay()
        check()
        index.fill_(-1)
        graph.replay()
        assert torch.count_nonzero(out) == 0
    finally:
        graph.reset()
    memset_calls.clear()
    out.fill_(77)
    for bad_scores in (routing.to(torch.float16), routing[:, :, :2], torch.empty(1, 129, 6, device="cuda")[:, :, ::2]):
        with pytest.raises(ValueError, match="top_k_scores"):
            compiled({**vp, scores: bad_scores}, workspace=workspace)
    with pytest.raises(ValueError, match="output"):
        compiled({**vp, y: out[:, :-1]}, workspace=workspace)
    with pytest.raises(ValueError, match="workspace"):
        compiled(vp)
    assert not memset_calls
    assert torch.all(out == 77)
    # Public engine lifecycle and exact knob replay must keep COMBINE in FROST.
    g.validate()
    g.build_operation_graph()
    engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
    g.create_execution_plan(engine_id, GemmKnobs.from_config(cfg).to_public())
    g.check_support()
    g.build_plans()
    assert g.selected_engine.name == "frost_gemm"
    ws = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
    index.copy_((destination // 3).view_as(index))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    handle = cudnn.create_handle()
    try:
        cudnn.set_stream(handle, side.cuda_stream)
        memset_calls.clear()
        g.execute(vp, ws, handle=handle)
        check_memset(side.cuda_stream)
        torch.cuda.current_stream().wait_stream(side)
        check()
    finally:
        cudnn.destroy_handle(handle)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize(
    "count,n,geometry",
    [
        (1, 96, "64x128x128_64x128x32_cluster1x1_1ctamma"),
        (5, 96, "128x128x128_128x128x32_cluster2x2_2ctamma"),
        (3, 96, "512x128x128_128x128x32_cluster1x1_1ctamma"),
        (2, 40, "128x128x128_128x128x32_cluster1x1_1ctamma"),
    ],
)
def test_combine_small_tokens_and_runtime_shape(swap_ab, count, n, geometry):
    from cudnn.gemm.frost import compiler as C

    rows = count * 3 + 2
    g, x, w, offsets, indices, ks, scores, y = _build_combine_graph(rows=rows, tokens=count, n=n, output_dt=cudnn.data_type.FLOAT)
    cfg = replace(by_name("CONFIG_sm100_" + geometry), swap_ab=swap_ab)
    compiled = C.jit_from_cudnn_graph(g, config=cfg)
    if count == 1 and not swap_ab:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()
        g.build_plans()
        assert g.selected_engine.name == "frost_gemm"
    token = torch.ones(1, rows, 96, device="cuda", dtype=torch.bfloat16)
    weight = torch.arange(1, 4, device="cuda", dtype=torch.bfloat16).view(3, 1, 1).expand(3, n, 96).contiguous()
    starts = [0, 1, 1, 2, count * 3 - 1, count * 3, count * 3]
    fto = torch.tensor(starts, device="cuda", dtype=torch.int64).to(torch.int32)
    destination = torch.arange(rows, device="cuda", dtype=torch.int32)
    index = (destination // 3).view(1, rows, 1)
    slots = (destination % 3).view(1, rows, 1)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    # T is runtime geometry, independent of routed capacity S. No recompilation.
    for t in (count, count + 2):
        routing = torch.rand(1, t, 3, device="cuda")
        out = torch.full((1, t, n), 99.0, device="cuda")
        vp = {x: token, w: weight, offsets: fto, indices: index, ks: slots, scores: routing, y: out}
        compiled(vp, workspace=workspace)
        if count == 1 and not swap_ab:
            public_workspace = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
            g.execute(vp, public_workspace)
        ref = torch.zeros(t, n, device="cuda")
        for group, (begin, end) in enumerate(zip(starts, starts[1:])):
            for r in range(begin, end):
                ref[r // 3] += 96 * (group % 3 + 1) * routing[0, r // 3, r % 3]
        torch.testing.assert_close(out[0], ref, atol=1e-4, rtol=1e-5)


@pytest.mark.cpu_only_test
def test_scatter_shape_and_binding():
    g, _, _, _, indices, ks, y = _build_scatter_graph()
    chain, binding = analyze_with_binding(g)
    assert chain.moe.mode == "scatter"
    assert chain.moe.top_k == 3
    assert chain.matmul.M == 387
    assert binding.token_index is indices
    assert binding.token_ks is ks
    assert ks in binding.bound_tensors()
    assert y.get_dim() == [1, 387, 96]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fault", ["missing_ks", "ks_dtype", "ks_stride", "ks_shape", "index_rows", "top_k_zero", "top_k_large", "top_k_indivisible"])
def test_scatter_metadata_rejected(fault):
    g, _, _, _, indices, ks, _ = _build_scatter_graph()
    if fault == "missing_ks":
        g.nodes[0].inputs.pop("token_ks")
        with pytest.raises(ValueError, match="token_ks"):
            g.validate()
    elif fault == "ks_dtype":
        ks.set_data_type(cudnn.data_type.INT64)
    elif fault == "ks_stride":
        ks.set_stride([774, 2, 1])
    elif fault == "ks_shape":
        ks.set_dim([1, 386, 1])
    elif fault == "index_rows":
        indices.set_dim([1, 384, 1])
        ks.set_dim([1, 384, 1])
    else:
        g.nodes[0].params["top_k"] = {"top_k_zero": 0, "top_k_large": 4, "top_k_indivisible": 2}[fault]
    with pytest.raises((ValueError, NotImplementedError), match="token_ks|token_index|top_k"):
        analyze_with_binding(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("feature", ["quant", "reduction", "packed_output"])
def test_scatter_epilogue_support_surface(family, feature):
    from importlib import import_module

    compiler = import_module(f"cudnn.gemm.frost.{family}.compiler")
    g, *_, y = _build_scatter_graph()
    if feature == "quant":
        q, sf = g.block_scale_quantize(input=y, block_size=32)
        q.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
        sf.set_output(True).set_data_type(cudnn.data_type.FP8_E8M0)
    elif feature == "reduction":
        r = g.reduction(input=y, mode=cudnn.reduction_mode.ADD)
        r.set_dim([1, 1, 96]).set_stride([96, 96, 1]).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    else:
        y.set_data_type(cudnn.data_type.FP4_E2M1)
    with pytest.raises(NotImplementedError, match="SCATTER"):
        compiler._check_executable(analyze(g))


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize(
    "geometry",
    [
        "128x128x128_128x128x32_cluster2x2_2ctamma",
        "64x128x128_64x128x32_cluster1x1_1ctamma",
        "64x128x128_64x128x32_cluster2x1_2ctamma",
        "512x128x128_128x128x32_cluster1x1_1ctamma",
    ],
)
def test_scatter_tma_geometry(geometry, swap_ab):
    from cudnn.gemm.frost import compiler as C

    _run_scatter_numerics(C, replace(by_name("CONFIG_sm100_" + geometry), swap_ab=swap_ab))


def _run_scatter_numerics(compiler, cfg, *, m_major=False, stg=False, activation=False):
    g, x, w, offsets, indices, ks, y = _build_scatter_graph(m_major=m_major, activation=activation)
    if stg:
        with compiler.force_stg_epi():
            compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
    else:
        compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
    if cfg.pipeline == "sm100" and not m_major and not stg:
        assert compiled.tma_slots == frozenset({0})
        assert "tma_scatter4(" in compiled.generated_path.read_text()
    torch.manual_seed(136)
    tokens = torch.randn(1, 387, 96, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(3, 96, 96, dtype=torch.bfloat16, device="cuda") * 0.1
    starts = [0, 3, 3, 134, 257, 258, 387]
    fto = torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1)
    destination = torch.randperm(387, device="cuda", dtype=torch.int32)
    index = (destination // 3).view(1, 387, 1)
    slots = (destination % 3).view(1, 387, 1)
    backing = torch.full((96, 392) if m_major else (392, 112), 123, device="cuda", dtype=torch.bfloat16)
    out = (backing[:, :387].T if m_major else backing[:387, :96]).unsqueeze(0)
    vp = {x: tokens, w: weights, offsets: fto, indices: index, ks: slots, y: out}
    workspace = torch.empty(compiled.workspace_bytes, dtype=torch.uint8, device="cuda")

    def check():
        grouped = torch.empty(387, 96, device="cuda", dtype=torch.float32)
        for group, begin in enumerate(starts[:-1]):
            end = starts[group + 1]
            grouped[begin:end] = tokens[0, begin:end].float() @ weights[group % 3].float().T
        if activation:
            grouped = torch.nn.functional.silu(grouped)
        ref = torch.empty_like(grouped)
        ref[(index.flatten() * 3 + slots.flatten()).long()] = grouped
        torch.testing.assert_close(out[0].float(), ref.to(torch.bfloat16).float(), atol=0.03, rtol=0.02)
        if m_major:
            assert torch.all(backing[:, 387:] == 123)
        else:
            assert torch.all(backing[387:] == 123)
            assert torch.all(backing[:, 96:] == 123)

    compiled(vp, workspace=workspace)
    check()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            compiled(vp, workspace=workspace, stream=torch.cuda.current_stream().cuda_stream)
        index.copy_(128 - index)
        slots.copy_(2 - slots)
        starts[:] = [0, 0, 17, 129, 129, 386, 387]
        fto.copy_(torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1))
        graph.replay()
        check()
    finally:
        graph.reset()


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("m_major,stg,activation", [(False, False, False), (False, True, True), (True, False, True)])
def test_scatter_numerics(swap_ab, m_major, stg, activation):
    from cudnn.gemm.frost import compiler as C

    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap_ab)
    _run_scatter_numerics(C, cfg, m_major=m_major, stg=stg, activation=activation)


@requires_matmul_gpu
@pytest.mark.parametrize("m_major,activation", [(False, False), (False, True), (True, True)])
def test_scatter_numerics_sm120(m_major, activation):
    from cudnn.gemm.frost.sm120 import compiler as C

    _run_scatter_numerics(C, by_name(_SM120_CFG), m_major=m_major, activation=activation)


def _run_scatter_coordinates(compiler, cfg):
    from cudnn.engines.manifest import MANIFEST
    from cudnn.gemm.frost.knobs import GemmKnobs

    g, x, w, offsets, indices, ks, base = _build_scatter_graph()
    base.set_output(False).set_data_type(cudnn.data_type.FLOAT)
    base = g.identity(input=base)
    base.set_data_type(cudnn.data_type.FLOAT)
    value = base
    aux_buffers = {}
    for name, shape in (("rows", (1, 387, 1)), ("columns", (1, 1, 96)), ("elements", (1, 387, 96))):
        buf = torch.arange(shape[1] * shape[2], device="cuda", dtype=torch.float32).view(shape) % 7
        aux = g.tensor(name=name, dim=list(shape), stride=list(buf.stride()), data_type=cudnn.data_type.FLOAT)
        aux_buffers[aux] = buf
        value = g.add(a=value, b=aux)
    for axis in (1, 2):
        value = g.add(a=value, b=g.gen_index(input=base, axis=axis))
    base.set_output(True)
    value.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_stride([96 * 392, 1, 392])
    compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
    assert compiled.store_modes == (("tma", "stg") if cfg.pipeline == "sm100" else ("stg", "stg"))
    tokens = (torch.arange(387, device="cuda") % 7).to(torch.bfloat16).view(1, 387, 1).expand(1, 387, 96).contiguous()
    weights = torch.arange(1, 4, device="cuda", dtype=torch.bfloat16).view(3, 1, 1).expand(3, 96, 96).contiguous()
    starts = [0, 3, 3, 134, 257, 258, 387]
    fto = torch.tensor(starts, device="cuda", dtype=torch.int32)
    destination = torch.randperm(387, device="cuda", dtype=torch.int32)
    index, slots = (destination // 3).view(1, 387, 1), (destination % 3).view(1, 387, 1)
    out_base = torch.empty(1, 387, 96, device="cuda", dtype=torch.float32)
    backing = torch.full((96, 392), 123, device="cuda", dtype=torch.bfloat16)
    out_value = backing[:, :387].T.unsqueeze(0)
    vp = {x: tokens, w: weights, offsets: fto, indices: index, ks: slots, base: out_base, value: out_value, **aux_buffers}
    ref = torch.empty_like(out_base)
    for group, (begin, end) in enumerate(zip(starts, starts[1:])):
        ref[0, destination[begin:end].long()] = tokens[0, begin:end].float() * (96 * (group % 3 + 1))
    expected = ref + sum(aux_buffers.values()) + torch.arange(387, device="cuda").view(1, 387, 1) + torch.arange(96, device="cuda")

    g.validate()
    g.build_operation_graph()
    engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
    g.create_execution_plan(engine_id, GemmKnobs.from_config(cfg).to_public())
    g.check_support()
    g.build_plans()
    assert g.selected_engine.name == "frost_gemm"
    workspace = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
    g.execute(vp, workspace)
    torch.testing.assert_close(out_base, ref, atol=0, rtol=0)
    torch.testing.assert_close(out_value, expected.to(torch.bfloat16), atol=0, rtol=0)
    assert torch.all(backing[:, 387:] == 123)
    for bad_ks in (slots.to(torch.int64), slots[:, :-1], torch.empty(1, 387, 2, device="cuda", dtype=torch.int32)[:, :, :1]):
        with pytest.raises(ValueError, match="token_ks"):
            compiled({**vp, ks: bad_ks})


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
def test_scatter_coordinates_and_public_replay(swap_ab):
    from cudnn.gemm.frost import compiler as C

    _run_scatter_coordinates(C, replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap_ab))


@requires_matmul_gpu
def test_scatter_coordinates_and_public_replay_sm120():
    from cudnn.gemm.frost.arch_family import active_family
    from cudnn.gemm.frost.sm120 import compiler as C

    if active_family() != "sm120":
        pytest.skip("set CUDNN_FRONTEND_GEMM_ARCH_FAMILY=sm120 before import to replay the public SM120 plan on SM10.x")
    _run_scatter_coordinates(C, by_name(_SM120_CFG))


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
def test_scatter_parallel_gemms(swap_ab):
    from cudnn.gemm.frost import compiler as C

    g, x, w, offsets, indices, ks, first = _build_scatter_graph()
    first.set_output(False).set_data_type(cudnn.data_type.FLOAT)
    w2 = g.tensor(name="weights2", dim=[3, 96, 96], stride=[96 * 96, 1, 96])
    second = g.moe_grouped_matmul(x, w2, offsets, token_index=indices, token_ks=ks, top_k=3, mode=cudnn.moe_grouped_matmul_mode.SCATTER)
    y = g.mul(a=g.swish(input=first), b=second)
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap_ab)
    compiled = C.jit_from_cudnn_graph(g, config=cfg)
    token_values = (torch.arange(387, device="cuda") % 7).float()
    tokens = token_values.to(torch.bfloat16).view(1, 387, 1).expand(1, 387, 96).contiguous()
    expert_values = torch.arange(1, 4, device="cuda", dtype=torch.bfloat16)
    weights = (expert_values / 128).view(3, 1, 1).expand(3, 96, 96).contiguous()
    weights2 = ((expert_values + 1) / 128).view(3, 1, 1).expand(3, 96, 96).contiguous()
    starts = [0, 3, 3, 134, 257, 258, 387]
    fto = torch.tensor(starts, device="cuda", dtype=torch.int32)
    destination = torch.randperm(387, device="cuda", dtype=torch.int32)
    out = torch.empty_like(tokens)
    compiled({x: tokens, w: weights, w2: weights2, offsets: fto, indices: (destination // 3).view(1, 387, 1), ks: (destination % 3).view(1, 387, 1), y: out})
    ref = torch.empty(387, device="cuda")
    for group, (begin, end) in enumerate(zip(starts, starts[1:])):
        a = token_values[begin:end] * (96 * (group % 3 + 1) / 128)
        b = token_values[begin:end] * (96 * (group % 3 + 2) / 128)
        ref[destination[begin:end].long()] = torch.nn.functional.silu(a) * b
    torch.testing.assert_close(out, ref.to(torch.bfloat16).view(1, 387, 1).expand_as(out), atol=0.01, rtol=0.01)


@pytest.mark.cpu_only_test
def test_gather_shape_and_binding():
    g, x, weights, offsets, indices, y = _build_gather_graph(swiglu=True)
    assert g.nodes[0].outputs["OUT_0"].get_dim() == [1, 257, 96]
    chain, binding = analyze_with_binding(g)
    assert chain.matmul.M == 257
    assert chain.moe.mode == "gather"
    assert chain.num_a_operands == 1
    assert chain.num_gemms == 2
    assert binding.token_index is indices
    assert indices in binding.bound_tensors()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fault", ["missing", "dtype", "stride", "different_indices", "different_modes"])
def test_gather_metadata_rejected(fault):
    g, _, _, _, indices, _ = _build_gather_graph(swiglu=True)
    if fault == "missing":
        for node in g.nodes[:2]:
            node.inputs.pop("token_index")
    elif fault == "dtype":
        indices.set_data_type(cudnn.data_type.INT64)
    elif fault == "stride":
        indices.set_stride([514, 2, 1])
    elif fault == "different_indices":
        g.nodes[1].inputs["token_index"] = g.tensor(name="other_index", dim=[1, 257, 1], stride=[257, 1, 1], data_type=cudnn.data_type.INT32)
    else:
        g.nodes[1].params["mode"] = cudnn.moe_grouped_matmul_mode.NONE
    with pytest.raises((ValueError, NotImplementedError), match="token_index|same mode"):
        analyze_with_binding(g)


@pytest.mark.cpu_only_test
def test_gather_requires_index_in_frontend_validation():
    g, *_ = _build_gather_graph()
    g.nodes[0].inputs.pop("token_index")
    with pytest.raises(ValueError, match="token_index not set"):
        g.validate()


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
@pytest.mark.parametrize(
    "geometry,swiglu,m_major,stg",
    [
        ("128x128x128_128x128x32_cluster1x1_1ctamma", False, False, False),
        ("128x128x128_128x128x32_cluster2x1_2ctamma", False, False, False),
        ("128x128x128_128x128x32_cluster2x2_1ctamma", False, True, True),
        ("128x128x128_128x128x32_cluster4x2_2ctamma", False, False, False),
        ("128x128x128_128x128x32_cluster1x1_1ctamma", True, False, False),
        ("128x128x128_128x128x32_cluster2x1_2ctamma", True, True, True),
        ("512x128x128_128x128x32_cluster2x1_2ctamma", False, False, False),
        ("128x128x128_64x128x32_cluster1x1_1ctamma", False, False, False),
        ("128x32x128_128x32x32_cluster2x2_2ctamma", False, False, False),
        ("64x64x128_64x64x32_cluster2x1_2ctamma", False, True, True),
        ("256x96x128_128x96x32_cluster4x2_2ctamma", False, False, False),
        ("128x256x128_128x256x32_cluster4x1_1ctamma", False, False, False),
    ],
)
def test_gather_numerics(geometry, swiglu, m_major, stg, swap_ab):
    from cudnn.gemm.frost import compiler as C

    cfg = replace(by_name("CONFIG_sm100_" + geometry), swap_ab=swap_ab)
    _run_gather_numerics(C, cfg, swiglu=swiglu, m_major=m_major, stg=stg)


def _run_gather_numerics(compiler, cfg, *, swiglu=False, m_major=False, stg=False, activation=False):
    g, x, weights, offsets, indices, y = _build_gather_graph(swiglu=swiglu, m_major=m_major, activation=activation)
    if stg:
        with compiler.force_stg_epi():
            compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
    else:
        compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
    torch.manual_seed(123)
    token = torch.randn(1, 137, 96, device="cuda", dtype=torch.bfloat16)
    wbufs = [torch.randn(3, 96, 96, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in weights]
    starts = [0, 65, 65, 68, 197, 198, 257]
    fto = torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1)
    index = torch.randint(137, (1, 257, 1), device="cuda", dtype=torch.int32)
    # Guard every unused output row/column, including the group tail.
    backing = torch.full((96, 264) if m_major else (264, 112), 123, device="cuda", dtype=torch.bfloat16)
    out = (backing[:, :257].T if m_major else backing[:257, :96]).unsqueeze(0)
    vp = {x: token, offsets: fto, indices: index, y: out, **dict(zip(weights, wbufs))}
    workspace = torch.empty(compiled.workspace_bytes, dtype=torch.uint8, device="cuda")

    def check():
        ref = torch.empty(257, 96, device="cuda", dtype=torch.float32)
        for group, begin in enumerate(starts[:-1]):
            end = starts[group + 1]
            a = token[0, index.flatten()[begin:end].long()].float()
            vals = [a @ w[group % 3].float().T for w in wbufs]
            ref[begin:end] = torch.nn.functional.silu(vals[0]) * vals[1] if swiglu else vals[0]
        if activation:
            ref = torch.nn.functional.silu(ref)
        torch.testing.assert_close(out[0].float(), ref.to(torch.bfloat16).float(), atol=0.03, rtol=0.02)
        if m_major:
            assert torch.all(backing[:, 257:] == 123)
        else:
            assert torch.all(backing[257:] == 123)
            assert torch.all(backing[:, 96:] == 123)

    compiled(vp, workspace=workspace)
    check()
    if (swiglu or activation) and not m_major:
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                compiled(vp, workspace=workspace, stream=torch.cuda.current_stream().cuda_stream)
            index.copy_(136 - index)
            starts[:] = [0, 0, 17, 129, 129, 256, 257]
            fto.copy_(torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1))
            graph.replay()
            check()
        finally:
            graph.reset()


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
@pytest.mark.parametrize("case", ["tiny_fp16", "aligned_fp8", "n_major_weight", "frontend"])
def test_gather_layouts_and_frontend(case, swap_ab):
    from cudnn.gemm.frost import compiler as C

    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"), swap_ab=swap_ab)
    _run_gather_layouts_and_frontend(C, cfg, case)


def _run_gather_layouts_and_frontend(compiler, cfg, case):
    tiny = case == "tiny_fp16"
    aligned = case == "aligned_fp8"
    source_rows, rows, k, n = (137, 3, 80, 40) if tiny else (17, 384, 96, 80)
    starts = [0, 0, 1, 1, 2, 3, rows] if tiny else [0, 128, 128, 256, 256, 384, rows]
    g, x, weights, offsets, indices, y = _build_gather_graph(
        source_rows=source_rows,
        rows=rows,
        k=k,
        n=n,
        input_dt=cudnn.data_type.INT8 if case == "int8" else cudnn.data_type.BFLOAT16,
        compute_dt=cudnn.data_type.INT32 if case == "int8" else cudnn.data_type.FLOAT,
    )
    if case == "n_major_weight":
        weights[0].set_stride([k * n, n, 1])
    a_dtype, b_dtype = torch.bfloat16, torch.bfloat16
    if case == "int8":
        a_dtype = b_dtype = torch.int8
    if tiny:
        x.set_data_type(cudnn.data_type.HALF)
        weights[0].set_data_type(cudnn.data_type.HALF)
        a_dtype = b_dtype = torch.float16
    elif aligned:
        x.set_data_type(cudnn.data_type.FP8_E4M3)
        weights[0].set_data_type(cudnn.data_type.FP8_E5M2)
        a_dtype, b_dtype = torch.float8_e4m3fn, torch.float8_e5m2
        offsets.set_alignment_value(128)
        y.set_stride([rows * n, 1, rows])
    offsets.set_data_type(cudnn.data_type.INT64)
    if case == "frontend":
        g.validate()
        g.build_operation_graph()
        if cfg.swap_ab or cfg.pipeline == "sm120":
            from cudnn.engines.manifest import MANIFEST
            from cudnn.gemm.frost.knobs import GemmKnobs

            engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
            public = GemmKnobs.from_config(cfg).to_public()
            assert public[cudnn.knob_type.SWAP_AB] == int(cfg.swap_ab)
            g.create_execution_plan(engine_id, public)
        else:
            g.create_execution_plans([cudnn.heur_mode.A])
        plan = next(i for i in range(g.get_execution_plan_count()) if g.get_plan_name_at_index(i).startswith("frost_gemm"))
        g.select_plan(plan)
        g.check_support()
        g.build_plans()
        workspace_bytes = g.get_workspace_size()
    else:
        compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
        workspace_bytes = compiled.workspace_bytes
        if aligned:
            assert compiled.store_modes == (("stg",) if cfg.pipeline == "sm120" else ("tma",))
    torch.manual_seed(321)
    token = (torch.randn(1, source_rows, k, device="cuda") * 0.3).to(a_dtype)
    weight = (torch.randn(3, n, k, device="cuda") * 0.3).to(b_dtype)
    if case == "int8":
        token = torch.randint(-3, 4, (1, source_rows, k), device="cuda", dtype=a_dtype)
        weight = torch.randint(-3, 4, (3, n, k), device="cuda", dtype=b_dtype)
    if case == "n_major_weight":
        weight = weight.transpose(1, 2).contiguous().transpose(1, 2)
    fto = torch.tensor(starts, device="cuda", dtype=torch.int64).view(7, 1, 1)
    index = torch.randint(source_rows, (1, rows, 1), device="cuda", dtype=torch.int32)
    out = torch.empty((n, rows) if aligned else (rows, n), device="cuda", dtype=torch.bfloat16)
    out = (out.T if aligned else out).unsqueeze(0)
    vp = {x: token, weights[0]: weight.transpose(1, 2), offsets: fto, indices: index, y: out}
    workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
    if case == "frontend":
        # Bare addresses inherit graph shapes, including source vs routed M.
        g.execute({t: buf.data_ptr() for t, buf in vp.items()}, workspace)
    else:
        compiled(vp, workspace=workspace)
    ref = torch.empty(rows, n, device="cuda", dtype=torch.float32)
    for group, begin in enumerate(starts[:-1]):
        end = starts[group + 1]
        ref[begin:end] = token[0, index.flatten()[begin:end].long()].float() @ weight[group % 3].float().T
    torch.testing.assert_close(out[0].float(), ref.bfloat16().float(), atol=0.01, rtol=0.01)
    if tiny:
        # Metadata failures must precede the reset/launch and any output write.
        out.fill_(123)
        for bad in (index.to(torch.int64), torch.empty(1, rows * 2, 1, dtype=torch.int32, device="cuda")[:, ::2]):
            with pytest.raises(ValueError, match="token_index"):
                compiled({**vp, indices: bad}, workspace=workspace)
        with pytest.raises(KeyError, match="token_index"):
            compiled({t: v for t, v in vp.items() if t is not indices}, workspace=workspace)
        assert torch.all(out == 123)


# --------------------------------------------------------------------------- #
# End-to-end correctness (GPU)
# --------------------------------------------------------------------------- #


def _offsets(group_sizes, S, dtype=torch.int32):
    starts, cur = [], 0
    for gs in group_sizes:
        starts.append(cur)
        cur += gs
    assert cur == S
    starts.append(cur)
    return torch.tensor(starts, dtype=dtype, device="cuda")


def _ref_f32(token, weight, offsets, S, N, E):
    out = torch.zeros((S, N), dtype=torch.float32, device="cuda")
    starts = offsets.tolist()
    for g in range(len(starts) - 1):
        b = starts[g]
        e = starts[g + 1]
        if b == e:
            continue
        out[b:e] = token[0, b:e].float() @ weight[g % E].float().T
    return out


def _block_quant_q_atol(scale_dtype) -> float:
    # Non-pow2 E4M3 scales use the kernel's approximate reciprocal → up to one
    # smallest E4M3 output step off the torch reference.
    return 1.0 / 512.0 if scale_dtype is torch.float8_e4m3fn else 0.0


def _group_reduction_ref(
    x: torch.Tensor,
    offsets: torch.Tensor,
    mode,
    out_dims: tuple[int, int, int],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    group_count, _, n = out_dims
    starts = offsets.tolist()
    out = torch.empty(out_dims, dtype=out_dtype, device=x.device)
    if mode in (cudnn.reduction_mode.ADD, cudnn.reduction_mode.AMAX, cudnn.reduction_mode.NORM1, cudnn.reduction_mode.AVG):
        out.fill_(0)
    elif mode in (cudnn.reduction_mode.MUL, cudnn.reduction_mode.MUL_NO_ZEROS):
        out.fill_(1)
    elif mode == cudnn.reduction_mode.MAX:
        out.fill_(-(2**31) if out_dtype == torch.int32 else -float("inf"))
    elif mode == cudnn.reduction_mode.MIN:
        out.fill_(2**31 - 1 if out_dtype == torch.int32 else float("inf"))
    else:
        raise AssertionError(f"unsupported reduction mode {mode!r}")
    for g in range(group_count):
        begin = starts[g]
        end = starts[g + 1]
        if begin == end:
            continue
        src = x[begin:end].to(out_dtype) if out_dtype == torch.int32 else x[begin:end]
        if out_dims[1:] == (1, 1):
            reduce_dims = (0, 1)
            out[g, 0, 0] = _reduction_ref(src, mode, reduce_dims)
        elif out_dims[1:] == (1, x.shape[1]):
            out[g, 0, :n] = _reduction_ref(src, mode, (0,)).view(-1)
        elif out_dims[1:] == (x.shape[0], 1):
            out[g, begin:end, 0] = _reduction_ref(src, mode, (1,)).view(-1)
        else:
            raise AssertionError(f"unsupported group reduction dims {out_dims}")
    return out


def _group_sizes_from_offsets(offsets: list[int]) -> list[int]:
    return [end - begin for begin, end in zip(offsets, offsets[1:])]


def _mk_nonpacked_data(S, N, K, E, mode):
    torch.manual_seed(0)
    if mode == "zero_stride":
        token_base = torch.randn(K, dtype=torch.bfloat16, device="cuda")
        weight_base = torch.randn(K, dtype=torch.bfloat16, device="cuda")
        token = torch.as_strided(token_base, (1, S, K), (0, 0, 1))
        weight = torch.as_strided(weight_base, (E, N, K), (0, 0, 1))
    else:
        pad = 16
        token_storage = torch.randn(1, S, K + pad, dtype=torch.bfloat16, device="cuda")
        weight_storage = torch.randn(E, N, K + pad, dtype=torch.bfloat16, device="cuda")
        token = token_storage[:, :, :K]
        weight = weight_storage[:, :, :K]
    output_storage = torch.zeros(1, S, N + 16, dtype=torch.bfloat16, device="cuda")
    return token, weight, output_storage[:, :, :N]


# first_token_offset accepts INT32 or INT64; the kernel bakes the dtype at JIT
# and casts reads to Int32 internally.
_OFFSET_DTYPES = [
    (cudnn.data_type.INT32, torch.int32),
    (cudnn.data_type.INT64, torch.int64),
]


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", _GEOMETRIES_STEP8)
@pytest.mark.parametrize("offset_cudnn_dt,offset_torch_dt", _OFFSET_DTYPES)
@pytest.mark.parametrize(
    "group_sizes",
    [
        [64, 0, 200, 128, 100, 12, 196, 68],  # uneven + one empty group
        [96, 96, 96, 96, 96, 96, 96, 96],  # balanced
        [768, 0, 0, 0, 0, 0, 0, 0],  # all tokens in group 0
    ],
)
def test_moe_grouped_matmul_fwd_e2e(group_sizes, offset_cudnn_dt, offset_torch_dt, cfg_name, cta_group) -> None:
    E, N, K = 8, 256, 128
    S = sum(group_sizes)
    cfg = by_name(cfg_name)
    compiled = _plan(
        _build_graph(E, S, N, K, offset_dt=offset_cudnn_dt),
        config=cfg,
        cta_group=cta_group,
    )

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    offsets = _offsets(group_sizes, S, dtype=offset_torch_dt)

    compiled(_vp_moe(compiled, token, weight, offsets, output))
    torch.cuda.synchronize()
    torch.testing.assert_close(output[0], _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16), atol=1e-1, rtol=1e-2)


@requires_sm100
@pytest.mark.no_workspace_shim
def test_moe_grouped_matmul_fwd_direct_call_requires_workspace() -> None:
    """Rule 8: the plan owns no workspace. A direct call without one is a contract
    error naming the byte count; the test harness supplies ``workspace_bytes``."""
    E, N, K = 8, 256, 128
    group_sizes = [96] * E
    S = sum(group_sizes)
    compiled = _plan(_build_graph(E, S, N, K), config=by_name(_CFG))
    assert compiled.workspace_bytes > 0
    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    vp = _vp_moe(compiled, token, weight, _offsets(group_sizes, S, dtype=torch.int32), output)
    with pytest.raises(ValueError, match="workspace"):
        compiled._compiled(vp)
    compiled(vp)
    torch.cuda.synchronize()
    torch.testing.assert_close(output[0], _ref_f32(token, weight, _offsets(group_sizes, S), S, N, E).to(torch.bfloat16), atol=1e-1, rtol=1e-2)


# Group 0, then 31 empty groups: a CTA whose first claim lies past group 0 finds
# no tile in the first 32-group window and takes group 32 at lane 0 of the next.
_LANE0_GROUP_SIZES = [128] + [0] * 31 + [256, 37]


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True])
def test_sm120_moe_scheduler_lane_search_is_unsigned(swap_ab, monkeypatch, tmp_path) -> None:
    """The grouped scheduler takes the lowest lane of a suffix ballot. On the Int32
    ballot, ``cute.arch.bfind`` emitted bfind.s32, which returns 0xFFFFFFFF for
    brev(0xFFFFFFFF) == -1: whenever lane 0 won (a first claim in group 0, or the
    first group of a later 32-group window) the lane came out as 32, and shfl.sync
    read lane 0 only through its 5-bit lane field. Both cases run against the
    reference here; the bfind that reads the bit-reversed ballot must then be
    bfind.u32."""
    from cudnn.gemm.frost.sm120 import compiler as C120

    keep_kernel_ptx(monkeypatch, C120, tmp_path)
    E, N, K = len(_LANE0_GROUP_SIZES), 128, 128  # one expert per group: groups are visited in index order
    S = sum(_LANE0_GROUP_SIZES)
    compiled = C120.jit_from_cudnn_graph(_build_graph(E, S, N, K), config=replace(by_name(_SM120_CFG), swap_ab=swap_ab))

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    output = torch.full((1, S, N), -123, dtype=torch.bfloat16, device="cuda")
    offsets = _offsets(_LANE0_GROUP_SIZES, S)
    compiled(_vp_moe(compiled, token, weight, offsets, output))
    torch.cuda.synchronize()
    torch.testing.assert_close(output[0], _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16), atol=1e-1, rtol=1e-2)

    ptx = kernel_ptx(compiled)
    assert "vote.sync.ballot.b32" in ptx
    lane_search = brev_bfind_types(ptx)  # the scheduler's 31 - bfind(brev(ballot))
    assert lane_search, "no bfind reads a brev.b32 result in the kernel PTX"
    assert set(lane_search) == {"u32"}, f"the grouped scheduler's lane search uses {['bfind.' + t for t in lane_search]}, not bfind.u32"


@pytest.mark.cpu_only_test
def test_analyzer_detects_n_major_weight() -> None:
    chain = analyze(_build_graph(8, 768, 256, 128, weight_major="n"))
    assert chain.matmul.a_major == "k" and chain.matmul.b_major == "n"


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", _GEOMETRIES)
@pytest.mark.parametrize(
    "group_sizes",
    [
        [64, 0, 200, 128, 100, 12, 196, 68],  # uneven + one empty group
        [96, 96, 96, 96, 96, 96, 96, 96],  # balanced
        [768, 0, 0, 0, 0, 0, 0, 0],  # all tokens in group 0
    ],
)
def test_moe_grouped_matmul_fwd_e2e_weight_n_major(group_sizes, cfg_name, cta_group) -> None:
    E, N, K = 8, 256, 128
    S = sum(group_sizes)
    cfg = by_name(cfg_name)

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight_k = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    weight_n = weight_k.transpose(1, 2).contiguous().transpose(1, 2)
    offsets = _offsets(group_sizes, S, dtype=torch.int32)
    ref = _ref_f32(token, weight_k, offsets, S, N, E).to(torch.bfloat16)

    out_n = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    compiled_n = _plan(_build_graph(E, S, N, K, weight_major="n"), config=cfg, cta_group=cta_group)
    assert compiled_n.chain.matmul.b_major == "n"
    compiled_n(_vp_moe(compiled_n, token, weight_n, offsets, out_n))

    out_k = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    compiled_k = _plan(_build_graph(E, S, N, K), config=cfg, cta_group=cta_group)
    compiled_k(_vp_moe(compiled_k, token, weight_k, offsets, out_k))
    torch.cuda.synchronize()

    torch.testing.assert_close(out_n[0], ref, atol=1e-1, rtol=1e-2)
    torch.testing.assert_close(out_n, out_k, atol=0, rtol=0)


@requires_sm100
def test_moe_grouped_matmul_fwd_n_major_weight_more_groups_than_experts() -> None:
    E, N, K = 4, 256, 128
    group_sizes = [64, 0, 128, 64, 96, 32, 160, 96, 32, 32, 32, 32]
    S = sum(group_sizes)
    cfg = by_name(_CFG)
    compiled = _plan(
        _build_graph(E, S, N, K, num_groups=len(group_sizes), weight_major="n"),
        config=cfg,
        cta_group=2,
    )

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight_k = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    weight_n = weight_k.transpose(1, 2).contiguous().transpose(1, 2)
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    offsets = _offsets(group_sizes, S, dtype=torch.int32)

    compiled(_vp_moe(compiled, token, weight_n, offsets, output))
    torch.cuda.synchronize()
    torch.testing.assert_close(output[0], _ref_f32(token, weight_k, offsets, S, N, E).to(torch.bfloat16), atol=1e-1, rtol=1e-2)


@pytest.mark.cpu_only_test
def test_select_config_lifts_the_n_tile_for_n_major_b() -> None:
    """N-major B loads whole swizzle groups of columns, so the auto heuristic
    must not hand back a per-CTA N tile smaller than one group."""
    from cudnn.gemm.frost.tile_config import select_config

    cfg_k = select_config(64, 32, 1)
    assert (cfg_k.cta_tile_n, cfg_k.cta_group) == (32, 1)

    cfg_n = select_config(64, 32, 1, b_n_major=True)
    assert (cfg_n.cta_tile_n, cfg_n.cta_group) == (64, 1)

    cfg_2 = select_config(256, 32, 1, b_n_major=True)
    assert (cfg_2.cta_tile_n, cfg_2.cta_group) == (128, 2)


@requires_sm100
def test_moe_grouped_matmul_fwd_auto_config_n_major_small_n() -> None:
    """The auto path on the N tile the K-major heuristic would have picked too
    small (32) — it must lift to a legal geometry, not fail to build."""
    from cudnn.gemm.frost.graph_analyzer import build_gemm_plan

    E, N, K = 4, 32, 128
    group_sizes = [64, 64, 64, 64]
    S = sum(group_sizes)
    compiled = build_gemm_plan(_build_graph(E, S, N, K, weight_major="n"))
    assert compiled.config.cta_tile_n >= 64

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight_k = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    weight_n = weight_k.transpose(1, 2).contiguous().transpose(1, 2)
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    offsets = _offsets(group_sizes, S, dtype=torch.int32)

    compiled(_vp_moe(compiled, token, weight_n, offsets, output))
    torch.cuda.synchronize()
    torch.testing.assert_close(output[0], _ref_f32(token, weight_k, offsets, S, N, E).to(torch.bfloat16), atol=1e-1, rtol=1e-2)


@pytest.mark.cpu_only_test
@requires_sm100_tree
@pytest.mark.L0
@pytest.mark.parametrize("major", ("n", "m"))
def test_moe_tma_store_uses_rank2_output_descriptor(major: str) -> None:
    """MoE's output is one flat (S, N) surface, so its TMA store must not carry
    the fixed-one batch dimension paid by ordinary batched GEMM. Besides being
    redundant in the descriptor, that extra coordinate selects UTMASTG.3D
    instead of UTMASTG.2D in SASS."""
    from cudnn.gemm.frost.sm100.compiler import _epi_n, _host_tma_c_descs, _tma_c_plumbing, _tma_store_sequence

    g = _build_graph(E=4, S=512, N=256, K=128)
    if major == "m":
        g.tensors["moe::OUT_0"].set_stride([512 * 256, 1, 512])
        g.tensors["first_token_offset"].set_alignment_value(8)
    chain = analyze(g)
    cfg = by_name(_CFG)
    epi_n = _epi_n(cfg, chain.output_dtype)
    host = _host_tma_c_descs(chain, cfg, frozenset({0}), epi_n)
    sequence = _tma_store_sequence(chain, cfg, frozenset({0}), epi_n)

    assert ("global_dims=[m, n]" if major == "m" else "global_dims=[n, m]") in host
    assert (f"box_dims=[64, {epi_n}]" if major == "m" else f"box_dims=[{epi_n}, epi_tile_mn[0]]") in host
    assert "out_stride_l_0" not in host
    assert ("(coord_m + 0, col)" if major == "m" else "(col, coord_m)") in sequence
    assert "tile_l" not in sequence
    assert f"tma_c_m_major = ({major == 'm'},)" in _tma_c_plumbing(chain)["INJECT_TMA_C_LISTS"]


@pytest.mark.cpu_only_test
def test_moe_dim0_descriptor_patch_ir() -> None:
    """Keep the dim-0 update below the public NVVM ordinal verifier, with
    memory side effects so the following descriptor copy cannot pass it."""
    import cutlass.cute as cute
    from cudnn.gemm.frost.tile_helpers import replace_tensormap_global_dim_0

    @cute.kernel
    def patch_dim(new_dim: cutlass.Int32):
        desc = cutlass.Array(cutlass.Int64, 16, space=cutlass.AddressSpace.smem, alignment=128)
        replace_tensormap_global_dim_0(desc, new_dim)

    @cute.jit
    def host(new_dim: cutlass.Int32):
        patch_dim(new_dim).launch(grid=(1, 1, 1), block=(32, 1, 1))

    modules = []

    def capture_ir(dsl, module, function_name):
        modules.append(str(module))

    # Only trace IR: this also runs with public DSL builds that cannot target
    # the local GPU's architecture, and never launches a synthetic descriptor.
    cute.compile.to_precompiled_mlir(host, 104, options="--gpu-arch=sm_100a", trace_finalize_hooks=capture_ir)
    src = "\n".join(modules)
    assert "llvm.inline_asm has_side_effects" in src
    assert "tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [$0], 0, $1;" in src
    assert '"r,r,~{memory}"' in src
    assert "nvvm.tensormap.replace" not in src


@requires_sm100
@pytest.mark.parametrize("cta_group", (1, 2))
@pytest.mark.parametrize(
    "offset_multiple,bounds,S,store_mode,global_descriptors",
    [
        (1, [0, 100, 300, 512], 512, "stg", False),
        (4, [0, 104, 304, 512], 512, "stg", False),
        (8, [0, 104, 304, 512], 512, "tma", False),
        (256, [0, 256, 256, 512], 512, "tma", True),
        (2, [0, 104, 304, 510], 510, "stg", False),
        (2, [0, 256, 256, 510], 510, "stg", False),
        (256, [0, 256, 256, 512], 520, "tma", True),
    ],
)
@pytest.mark.parametrize("tap", (False, True))
def test_moe_m_major_output(cta_group: int, offset_multiple: int, bounds: list[int], S: int, store_mode: str, global_descriptors: bool, tap: bool) -> None:
    """TMA needs a promise of 16-byte group boundaries, independently for each
    output layout. Partial groups must clip on M even beside an N-major tap."""
    from cudnn.gemm.frost.compiler import jit_from_cudnn_graph
    from cudnn.gemm.frost.sm100.compiler import _moe_aligned_offsets, _store_modes
    from cudnn.gemm.frost.graph_analyzer import analyze
    from cudnn.gemm.frost.tile_config import by_name

    N, K, E = 256, 128, 3
    ldm = _ceil_div(S, 8) * 8
    BF = cudnn.data_type.BFLOAT16
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma" if cta_group == 1 else "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma")

    def build():
        g = cudnn.pygraph(io_data_type=BF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tok = g.tensor(name="token", dim=[1, S, K], stride=[S * K, K, 1], data_type=BF)
        w = g.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=BF)
        fto = g.tensor(name="first_token_offset", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
        fto.set_alignment_value(offset_multiple)
        out = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=cudnn.data_type.FLOAT, name="moe")
        if tap:
            tap_tensor = g.identity(input=out, name="tap")
            out = g.relu(input=tap_tensor, name="relu")
            tap_tensor.set_data_type(cudnn.data_type.FLOAT).set_output(True).set_stride([S * N, N, 1])
        out.set_data_type(BF).set_output(True)
        out.set_stride([ldm * N, 1, ldm])
        return g, tok, w, fto, out

    g, _, _, _, _ = build()
    chain = analyze(g)
    assert tuple(out.major for out in chain.output_specs) == (("n", "m") if tap else ("m",))
    assert chain.moe.offset_multiple == offset_multiple
    assert _store_modes(chain, cfg) == (("tma", store_mode) if tap else (store_mode,))
    assert _moe_aligned_offsets(chain, cfg) is global_descriptors

    torch.manual_seed(0)
    tk = torch.randn(1, S, K, device="cuda", dtype=torch.bfloat16)
    wt = torch.randn(E, N, K, device="cuda", dtype=torch.bfloat16)
    ft = torch.tensor(bounds, device="cuda", dtype=torch.int32)
    slack = 4096
    raw = torch.full((2 * ldm * N + slack,), 0xAB, device="cuda", dtype=torch.uint8)
    storage = raw[: 2 * ldm * N].view(1, N, 2 * ldm)
    out = storage.view(torch.bfloat16).transpose(1, 2)[:, :S, :]
    out.fill_(-123)
    tail = raw[2 * ldm * N :].clone()
    compiled = jit_from_cudnn_graph(g, config=cfg)
    assert f"moe_aligned_offsets = {global_descriptors}\n" in pathlib.Path(compiled.generated_path).read_text()
    tap_out = torch.full((1, S, N), -123, device="cuda", dtype=torch.float32) if tap else None
    compiled(_vp_moe(compiled, tk, wt, ft, [tap_out, out] if tap else out))
    torch.cuda.synchronize()

    ref = torch.full((1, S, N), -123, device="cuda", dtype=torch.float32)
    b = bounds
    for gi in range(E):
        ref[0, b[gi] : b[gi + 1]] = tk[0, b[gi] : b[gi + 1]].float() @ wt[gi].float().T
    if tap:
        torch.testing.assert_close(tap_out, ref, atol=1e-4, rtol=1e-4)
        ref[:, : bounds[-1]].relu_()
    assert torch.equal(raw[2 * ldm * N :], tail), "the store ran past the output"
    assert (storage[:, :, 2 * S :] == 0xAB).all(), "the store overwrote column padding"
    assert (out.float() - ref).abs().max().item() < 0.5


@requires_sm100
@pytest.mark.parametrize(
    "offset_multiple,S,store_modes",
    [
        (1, 768, ("stg", "stg", "stg")),
        (4, 768, ("tma", "stg", "stg")),
        (8, 768, ("tma", "tma", "stg")),
        (12, 768, ("tma", "stg", "stg")),
        (16, 768, ("tma", "tma", "tma")),
        (24, 768, ("tma", "tma", "stg")),
        (4, 772, ("tma", "stg", "stg")),
        (8, 776, ("tma", "tma", "stg")),
        (1, 767, ("stg", "stg", "stg")),
    ],
)
def test_moe_m_major_alignment_is_per_output_dtype(offset_multiple: int, S: int, store_modes: tuple[str, ...]) -> None:
    from cudnn.gemm.frost.compiler import _store_modes, jit_from_cudnn_graph

    ldm = (S + 15) // 16 * 16
    g = _build_graph(E=4, S=S, N=256, K=128)
    fto = next(t for t in g.tensors.values() if t.get_name() == "first_token_offset")
    fto.set_alignment_value(offset_multiple)
    # One promise can suffice for fp32/bf16 while fp8 still needs STG.
    mm = g.tensors["moe::OUT_0"].set_data_type(cudnn.data_type.FLOAT).set_output(False)
    c = g.identity(input=mm, name="float")
    h = g.relu(input=c, name="half")
    z = g.relu(input=h, name="byte")
    for t, dt in ((c, cudnn.data_type.FLOAT), (h, cudnn.data_type.BFLOAT16), (z, cudnn.data_type.FP8_E4M3)):
        t.set_data_type(dt).set_output(True).set_stride([ldm * 256, 1, ldm])
    chain = analyze(g)
    assert chain.moe.offset_multiple == offset_multiple
    assert _store_modes(chain, by_name(_CFG)) == store_modes
    torch.manual_seed(0)
    token = torch.randint(-2, 3, (1, S, 128), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (4, 256, 128), device="cuda").to(torch.bfloat16)
    offsets = torch.tensor([0, 96, 96, 288, S], dtype=torch.int32, device="cuda")
    outputs = [torch.empty(1, 256, ldm, dtype=dt, device="cuda").transpose(1, 2)[:, :S, :] for dt in (torch.float32, torch.bfloat16, torch.float8_e4m3fn)]
    compiled = jit_from_cudnn_graph(g, config=by_name(_CFG))
    compiled(_vp_moe(compiled, token, weight, offsets, outputs))
    ref = _ref_f32(token, weight, offsets, S, 256, 4).unsqueeze(0)
    for actual, expected in zip(outputs, (ref, ref.relu(), ref.relu())):
        torch.testing.assert_close(actual.float(), expected.to(actual.dtype).float(), atol=0, rtol=0)


@pytest.mark.cpu_only_test
def test_moe_grouped_matmul_fwd_rejects_m_major_token() -> None:
    from cudnn.gemm.frost.compiler import jit_from_cudnn_graph

    E, S, N, K = 4, 256, 256, 128
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    tok = g.tensor(name="token", dim=[1, S, K], stride=[S * K, 1, S], data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.BFLOAT16)
    fto = g.tensor(name="first_token_offset", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    out = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE)
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)

    with pytest.raises(NotImplementedError, match="K-major token"):
        jit_from_cudnn_graph(g, config=by_name(_CFG))


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", _GEOMETRIES)
@pytest.mark.parametrize(
    "case_name,out_dt,out_torch_dt,scale_dt,scale_torch_dt,scale_reorder,group_sizes,N",
    _QUANT_CASES,
    ids=[case[0] for case in _QUANT_CASES],
)
def test_moe_grouped_matmul_fwd_block_quant_epilogue(
    cfg_name,
    cta_group,
    case_name,
    out_dt,
    out_torch_dt,
    scale_dt,
    scale_torch_dt,
    scale_reorder,
    group_sizes,
    N,
) -> None:
    E, K = 4, 128
    N = int(N)
    S = sum(group_sizes)
    scale_shape = _quant_scale_shape(S, N, scale_reorder)
    cfg = by_name(cfg_name)
    compiled = _plan(
        _build_graph(
            E,
            S,
            N,
            K,
            quant=True,
            quant_out_dt=out_dt,
            quant_scale_dt=scale_dt,
            quant_scale_reorder=scale_reorder,
            quant_scale_dim=scale_shape if scale_reorder else None,
        ),
        config=cfg,
        cta_group=cta_group,
    )

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    q = torch.empty(1, S, N, dtype=out_torch_dt, device="cuda")
    if scale_reorder:
        q_scale = torch.zeros(*scale_shape, dtype=scale_torch_dt, device="cuda")
    else:
        q_scale = torch.empty(*scale_shape, dtype=scale_torch_dt, device="cuda")
    offsets = _offsets(group_sizes, S)

    compiled(_vp_moe(compiled, token, weight, offsets, [q, q_scale]))
    torch.cuda.synchronize()

    ref = _ref_f32(token, weight, offsets, S, N, E)
    q_ref, scale_ref = _block_quant_ref(ref, 32, out_torch_dt, scale_torch_dt)
    if scale_reorder:
        scale_ref = _to_blocked(scale_ref[0]).view_as(q_scale)
    torch.testing.assert_close(q_scale.float(), scale_ref.float(), atol=0, rtol=0)
    torch.testing.assert_close(
        q.float(),
        q_ref.float(),
        atol=_block_quant_q_atol(scale_torch_dt),
        rtol=0,
    )


def _run_moe_reduction(
    cfg_name,
    cta_group,
    mode,
    red_dims,
    *,
    E=4,
    N=128,
    K=128,
    red_stride=None,
    red_dt=cudnn.data_type.FLOAT,
    red_torch_dt=torch.float32,
    red_compute_dt=None,
    integer_inputs=False,
    group_sizes=None,
    group_reduction=False,
) -> None:
    if group_sizes is None:
        group_sizes = [64, 0, 120, 72]
    S = sum(group_sizes)
    cfg = by_name(cfg_name)
    compiled = _plan(
        _build_graph(
            E,
            S,
            N,
            K,
            reduction_mode=mode,
            reduction_dims=tuple(red_dims),
            reduction_stride=red_stride,
            reduction_dt=red_dt,
            reduction_compute_dt=red_compute_dt,
            reduction_group_offset=group_reduction,
            num_groups=len(group_sizes),
        ),
        config=cfg,
        cta_group=cta_group,
    )

    torch.manual_seed(0)
    if integer_inputs:
        token = torch.randint(-2, 3, (1, S, K), device="cuda").to(torch.bfloat16)
        weight = torch.randint(-2, 3, (E, N, K), device="cuda").to(torch.bfloat16)
    else:
        token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    output = torch.empty(1, S, N, dtype=torch.bfloat16, device="cuda")
    if red_stride is None:
        red = torch.empty(*red_dims, dtype=red_torch_dt, device="cuda")
    else:
        red = torch.empty_strided(red_dims, red_stride, dtype=red_torch_dt, device="cuda")
    offsets = _offsets(group_sizes, S)

    compiled(_vp_moe(compiled, token, weight, offsets, [output, red]))
    torch.cuda.synchronize()

    ref = _ref_f32(token, weight, offsets, S, N, E)
    torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=1e-1, rtol=1e-2)
    red_src = ref.to(red_torch_dt) if red_torch_dt == torch.int32 else ref
    if group_reduction:
        red_ref = _group_reduction_ref(red_src, offsets, mode, tuple(red_dims), red_torch_dt)
    else:
        ref_dims = _reduction_dims(tuple(red_dims), (1, S, N))
        red_ref = _reduction_ref(red_src.view(1, S, N), mode, ref_dims).to(red_torch_dt)
    torch.testing.assert_close(
        red,
        red_ref,
        atol=1e-4 if mode == cudnn.reduction_mode.AVG else 1e-1 if red_torch_dt == torch.float32 else 0,
        rtol=1e-5 if mode == cudnn.reduction_mode.AVG else 1e-2 if red_torch_dt == torch.float32 else 0,
    )


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", _GEOMETRIES)
@pytest.mark.parametrize(
    "mode",
    [
        cudnn.reduction_mode.ADD,
        cudnn.reduction_mode.AMAX,
        cudnn.reduction_mode.MAX,
        cudnn.reduction_mode.MIN,
    ],
)
def test_moe_grouped_matmul_fwd_reduction_scalar_fp32(mode, cfg_name, cta_group) -> None:
    _run_moe_reduction(cfg_name, cta_group, mode, [1, 1, 1])


@requires_sm100
@pytest.mark.parametrize(
    "mode,red_dims,red_stride",
    [
        (cudnn.reduction_mode.ADD, [1, 256, 1], [0, 2, 1]),
        (cudnn.reduction_mode.AMAX, [1, 1, 128], [0, 0, 2]),
    ],
)
def test_moe_grouped_matmul_fwd_reduction_partial_strided_fp32(mode, red_dims, red_stride) -> None:
    _run_moe_reduction(
        _CFG,
        2,
        mode,
        red_dims,
        red_stride=red_stride,
        integer_inputs=True,
    )


@requires_sm100
@pytest.mark.parametrize(
    "mode",
    [
        cudnn.reduction_mode.ADD,
        cudnn.reduction_mode.AMAX,
        cudnn.reduction_mode.MAX,
        cudnn.reduction_mode.MIN,
    ],
)
def test_moe_grouped_matmul_fwd_reduction_scalar_int32(mode) -> None:
    _run_moe_reduction(
        _GEOMETRIES[1][0],
        _GEOMETRIES[1][1],
        mode,
        [1, 1, 1],
        red_dt=cudnn.data_type.INT32,
        red_torch_dt=torch.int32,
        red_compute_dt=cudnn.data_type.INT32,
        integer_inputs=True,
    )


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", _GEOMETRIES)
def test_moe_grouped_matmul_fwd_group_reduction_amax_scalar_fp32(cfg_name, cta_group) -> None:
    _run_moe_reduction(
        cfg_name,
        cta_group,
        cudnn.reduction_mode.AMAX,
        [4, 1, 1],
        group_sizes=[64, 0, 120, 72],
        group_reduction=True,
    )


@requires_sm100
def test_moe_grouped_matmul_fwd_group_reduction_full_expert_amax_fp32() -> None:
    group_sizes = _group_sizes_from_offsets(_FULL_EXPERT_REDUCE_OFFSETS)
    _run_moe_reduction(
        _CFG,
        2,
        cudnn.reduction_mode.AMAX,
        [36, 1, 1],
        E=9,
        N=248,
        K=520,
        group_sizes=group_sizes,
        group_reduction=True,
    )


@requires_sm100
@pytest.mark.parametrize(
    "mode",
    [
        cudnn.reduction_mode.ADD,
        cudnn.reduction_mode.MAX,
        cudnn.reduction_mode.MIN,
    ],
)
def test_moe_grouped_matmul_fwd_group_reduction_per_col_fp32(mode) -> None:
    _run_moe_reduction(
        _CFG,
        2,
        mode,
        [4, 1, 128],
        group_sizes=[32, 96, 0, 128],
        group_reduction=True,
        integer_inputs=True,
    )


@requires_sm100
@pytest.mark.parametrize(
    "cfg_name,cta_group,mode",
    [
        ("CONFIG_sm100_128x256x128_128x256x32_cluster2x1", 2, "padded"),
        ("CONFIG_sm100_128x256x128_128x256x32_cluster1x1", 1, "padded"),
        ("CONFIG_sm100_128x256x128_128x256x32_cluster1x1", 1, "zero_stride"),
    ],
)
def test_moe_grouped_matmul_fwd_nonpacked_tensors(cfg_name, cta_group, mode) -> None:
    group_sizes = [64, 0, 200, 128, 100, 12, 196, 68]
    E, N, K = 8, 256, 128
    S = sum(group_sizes)
    cfg = by_name(cfg_name)
    compiled = _plan(_build_graph(E, S, N, K), config=cfg, cta_group=cta_group)

    token, weight, output = _mk_nonpacked_data(S, N, K, E, mode)
    offsets = _offsets(group_sizes, S)
    assert not token.is_contiguous() or not weight.is_contiguous()
    assert not output.is_contiguous()

    compiled(_vp_moe(compiled, token, weight, offsets, output))
    torch.cuda.synchronize()
    torch.testing.assert_close(
        output[0],
        _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16),
        atol=1e-1,
        rtol=1e-2,
    )


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", _GEOMETRIES)
def test_moe_grouped_matmul_fwd_bxe_gt_e(cfg_name, cta_group) -> None:
    """num_groups (BxE) > num_experts (E): expert = group % E."""
    S, N, K, E = 2000, 248, 520, 9
    offset_values = _FULL_EXPERT_REDUCE_OFFSETS
    cfg = by_name(cfg_name)
    compiled = _plan(_build_graph(E, S, N, K), config=cfg, cta_group=cta_group)

    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    offsets = torch.tensor(offset_values, dtype=torch.int32, device="cuda")

    compiled(_vp_moe(compiled, token, weight, offsets, output))
    torch.cuda.synchronize()
    torch.testing.assert_close(
        output[0],
        _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16),
        atol=2e-1,
        rtol=5e-2,
    )


# INT8 × INT8 → INT32 MoE (integer tensor-core MMA) — the MoE pipeline follows
# the plain-matmul combos exactly; int8's GPU support comes from the shared
# MMA_GPU_ARCH_SPECIAL_CASES entry (SM 100 / SM 110 only).


@requires_sm100
@pytest.mark.parametrize("cta_group", [1, 2])
def test_moe_int8(cta_group):
    from cudnn.gemm.frost.compiler import jit_from_cudnn_graph
    from cudnn.gemm.frost.kernel_registry import MMA_GPU_ARCH_SPECIAL_CASES
    from gemm_test_utils import _active_sm

    sm = _active_sm()
    ranges = MMA_GPU_ARCH_SPECIAL_CASES[("sm100", ("int8", "int8", "int32"))]
    if sm is not None and not any(lo <= sm < hi for lo, hi in ranges):
        pytest.skip(f"int8 MMA unsupported on sm_{sm} (SM 100/110 only)")

    E, S, N, K = 4, 512, 256, 512
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.INT8,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.INT32,
    )
    tok = g.tensor(name="token", dim=[1, S, K], stride=[S * K, K, 1], data_type=cudnn.data_type.INT8)
    w = g.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.INT8)
    fto = g.tensor(name="first_token_offset", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    out = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE)
    out.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    cfg_name = "CONFIG_sm100_128x128x128_128x128x32_cluster1x1" if cta_group == 1 else "CONFIG_sm100_128x128x128_128x128x32_cluster2x1"
    compiled = jit_from_cudnn_graph(g, config=by_name(cfg_name))
    assert compiled.chain.matmul.accum_dtype == "int32"

    torch.manual_seed(0)
    a = torch.randint(-8, 8, (1, S, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-8, 8, (E, N, K), dtype=torch.int8, device="cuda")
    fto_t = torch.tensor([0, 128, 200, 384, S], dtype=torch.int32, device="cuda")
    outb = torch.zeros(1, S, N, dtype=torch.bfloat16, device="cuda")
    from gemm_test_utils import graph_binding

    bd = graph_binding(compiled)
    compiled({bd.a_operands[0]: a, bd.b_operands[0]: b, bd.first_token_offset: fto_t, bd.outputs[0]: outb})
    torch.cuda.synchronize()

    ref = torch.zeros(1, S, N, dtype=torch.float32, device="cuda")
    bounds = fto_t.tolist()
    for gi in range(E):
        lo, hi = bounds[gi], bounds[gi + 1]
        if hi > lo:
            ref[0, lo:hi] = a[0, lo:hi].float() @ b[gi].float().t()
    # Small-magnitude integer products are exact in bf16's range → bit-exact.
    torch.testing.assert_close(outb, ref.to(torch.bfloat16), atol=0.0, rtol=0.0)


# --- launch ABI -------------------------------------------------------------

# MoE has no recipe (`_check_executable` returns early for it), so its four
# launch sites are hand-written positional calls and nothing else pins their
# order against the rendered `_host` signature.


@pytest.mark.cpu_only_test
def test_moe_launch_tail_puts_the_tma_slot_last():
    """The host signature is TAP, AUX, then the trailing TMA-C parameter. Under
    STG every dense output rides a tap slot; an output on the TMA surface binds a
    trailing TMA-only parameter and moves to the END. Passing `*cs, *aux` in both modes
    keeps the ARITY but shifts the mapping by one, which binds the output buffer
    to an aux parameter -- both are `cute.Tensor`, so nothing raises."""
    from cudnn.gemm.frost.compiler import _moe_launch_tail

    NONE, S0, S1, BOTH = frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1})

    assert _moe_launch_tail(["c0"], (), tma_slots=NONE) == ("c0",)
    assert _moe_launch_tail(["c0"], (), tma_slots=S0) == ("c0",)
    assert _moe_launch_tail(["c0"], ["x"], tma_slots=NONE) == ("c0", "x")
    assert _moe_launch_tail(["c0"], ["x"], tma_slots=S0) == ("x", "c0")
    assert _moe_launch_tail(["c0", "c1"], ["x"], tma_slots=NONE) == ("c0", "c1", "x")
    assert _moe_launch_tail(["c0", "c1"], ["x"], tma_slots=S0) == ("c1", "x", "c0")
    assert _moe_launch_tail([], ["x"], tma_slots=S0) == ("x",)
    # Which slot takes the surface is a CHOICE, so the order follows the SET, not
    # the position: slot 1 on the surface leaves slot 0 as the tap.
    assert _moe_launch_tail(["c0", "c1"], ["x"], tma_slots=S1) == ("c0", "x", "c1")
    assert _moe_launch_tail(["c0", "c1"], ["x"], tma_slots=BOTH) == ("x", "c0", "c1")


@requires_sm100
@pytest.mark.parametrize("force_stg", [False, True], ids=["tmastg", "stg"])
def test_moe_host_signature_matches_the_launch_order(force_stg: bool) -> None:
    """Pin the rendered `_host` parameter list the four launchers feed: every
    dense output is a `c_tap_<i>`, except the slot-0 output under TMA-store,
    which becomes the trailing `c_<i>` the TMA-C marker injects."""
    import re

    from cudnn.gemm.frost.compiler import _moe_launch_tail

    g = _build_graph(E=8, S=2048, N=256, K=256)
    plan = _plan(g, config=by_name("CONFIG_sm100_128x256x128_128x256x32_cluster2x1"), cta_group=2, force_stg_epi=force_stg)
    tma = plan._compiled.use_tma_store
    assert tma is not force_stg

    src = pathlib.Path(plan.generated_path).read_text()
    m = re.search(r"^def _host\(\n(.*?)^\) -> None:", src, re.S | re.M)
    assert m, f"no _host signature in {plan.generated_path}"
    body = m.group(1)
    params = [ln.strip().split(":")[0] for ln in body.splitlines() if ln.strip()]
    taps = [p for p in params if p.startswith("c_tap_")]
    tma_c = [p for p in params if re.fullmatch(r"c_\d+", p)]
    n_out = len(plan.chain.outputs)

    assert len(taps) == n_out - (1 if tma else 0)
    assert len(tma_c) == (1 if tma else 0)
    if tma:
        assert params[-2] == tma_c[0], params
    assert len(_moe_launch_tail(range(n_out), plan.aux_names, tma_slots=plan._compiled.tma_slots)) == len(taps) + len(plan.aux_names) + len(tma_c)


# SM120 GATHER uses the shared numerical checks through its own compiler.

_SM120_GEOMETRIES = [
    "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2",  # the flagship grid
    "CONFIG_sm120_64x256x128_16x16x32_cluster1x1_warps2x4",  # short-M tiles: every group is a ragged tail
    "CONFIG_sm120_256x128x64_16x16x32_cluster1x1_warps8x1",  # tall tile, narrow K row (s64b swizzle)
]
_SM120_CFG = _SM120_GEOMETRIES[0]


@requires_matmul_gpu
@pytest.mark.parametrize("cfg_name", _SM120_GEOMETRIES)
@pytest.mark.parametrize("m_major,activation,swiglu", [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_gather_numerics_sm120(cfg_name, m_major, activation, swiglu):
    # The ordinary SM120 instruction path also runs on SM10.x. Select its
    # compiler explicitly so this test covers both supported hardware families.
    from cudnn.gemm.frost.sm120 import compiler as C120

    _run_gather_numerics(C120, by_name(cfg_name), m_major=m_major, activation=activation, swiglu=swiglu)


@requires_sm120
@pytest.mark.parametrize(
    "gather,swap_ab,call_n",
    [(False, False, 256), (False, True, 224), (True, False, 256), (True, True, 224)],
    ids=["normal", "swap_ab", "gather", "gather_swap_ab"],
)
def test_moe_quant_scale_blob_admits_runtime_s_in_its_padding_sm120(gather, swap_ab, call_n):
    """MoE twin of test_matmul.py::test_sm120_quant_scale_blob_admits_runtime_m_in_its_padding.
    Built at S == N == 256, the F8_128x4 row-quant scale has rup(S, 128) == 256 rows, which
    equal the kernel's M: the token count, or the weights' N under swap-AB. A call with fewer
    tokens in the same 128-row padding runs; under swap-AB it also has fewer weight columns,
    in the same 4-block padding, which is what moves the kernel's M. GATHER counts S in routed
    rows (token_index), apart from the token operand's 137 source rows."""
    E, N, K, bs = 2, 256, 128, 32
    build_s, call_s, source_rows = 256, 200, 137
    scale_shape = _quant_scale_shape(build_s, N, True)
    graph = _build_graph(
        E, source_rows if gather else build_s, N, K, quant=True, quant_scale_reorder=True, quant_scale_dim=scale_shape, gather_rows=build_s if gather else None
    )
    compiled = _plan(graph, config=by_name(_SM120_CFG), swap_ab=swap_ab)
    assert compiled._compiled.config.swap_ab is swap_ab
    assert compiled.chain.moe.mode == ("gather" if gather else "none")

    torch.manual_seed(0)
    token = torch.randint(-2, 3, (1, source_rows if gather else call_s, K), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (E, call_n, K), device="cuda").to(torch.bfloat16)
    offsets = _offsets([120, call_s - 120], call_s)
    q = torch.empty(1, call_s, call_n, dtype=torch.float8_e4m3fn, device="cuda")
    q_scale = torch.zeros(*scale_shape, dtype=torch.float8_e8m0fnu, device="cuda")
    vp = _vp_moe(compiled, token, weight, offsets, [q, q_scale])
    routed = token
    if gather:
        index = torch.randint(source_rows, (1, call_s, 1), dtype=torch.int32, device="cuda")
        vp[compiled.binding.token_index] = index
        routed = token[:, index.flatten().long()]
    compiled(vp)
    torch.cuda.synchronize()

    q_ref, scale_ref = _block_quant_ref(_ref_f32(routed, weight, offsets, call_s, call_n, E), bs, torch.float8_e4m3fn, torch.float8_e8m0fnu)
    torch.testing.assert_close(q_scale.float(), _to_blocked(scale_ref[0]).view_as(q_scale).float(), atol=0, rtol=0)
    torch.testing.assert_close(q.float(), q_ref.float(), atol=0, rtol=0)


@requires_sm100
@pytest.mark.parametrize("N", [256, 288], ids=["tma_drain", "stg_drain"])
def test_moe_gather_nvfp4_reordered_row_scales_sm100(N):
    """NVFP4 GATHER with F8_128x4 row scales on a 256-column tile, the packed FP4 output tensor dimensioned [1, S, N]:
    its kernel argument must bind N // 2 bytes per row, as the undimensioned output does. N=256 drains through TMA;
    N=288 drains a partial 32-column tile through STG, which used to stop at the packed-output shape check before
    launch. Only the real scale slots are checked (N=288 ends each scale row two slots into its last quad)."""
    E, K, bs = 2, 256, 16
    source_rows, routed = 137, 259
    blocks = N // bs
    scale_shape = (1, _ceil_div(routed, 128) * 128, _ceil_div(blocks, 4) * 4)
    graph = _build_graph(
        E,
        source_rows,
        N,
        K,
        quant=True,
        quant_out_dt=cudnn.data_type.FP4_E2M1,
        quant_scale_dt=cudnn.data_type.FP8_E4M3,
        quant_scale_reorder=True,
        quant_scale_dim=scale_shape,
        gather_rows=routed,
        quant_block_size=bs,
    )
    compiled = _plan(graph, config=by_name("CONFIG_sm100_256x256x128_128x256x32_cluster1x1_1ctamma"))
    assert compiled.chain.moe.mode == "gather"

    torch.manual_seed(0)
    token = torch.randint(-2, 3, (1, source_rows, K), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (E, N, K), device="cuda").to(torch.bfloat16)
    offsets = _offsets([120, routed - 120], routed)
    q = torch.zeros(1, routed, N // 2, dtype=torch.uint8, device="cuda")
    q_scale = torch.full(scale_shape, 0xFF, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    vp = _vp_moe(compiled, token, weight, offsets, [q, q_scale])
    index = torch.randint(source_rows, (1, routed, 1), dtype=torch.int32, device="cuda")
    vp[compiled.binding.token_index] = index
    compiled(vp)
    torch.cuda.synchronize()

    ref = _ref_f32(token[:, index.flatten().long()], weight, offsets, routed, N, E)
    scale_ref = (ref.view(1, routed, blocks, bs).abs().amax(dim=-1) / 6.0).to(torch.float8_e4m3fn)
    # Undo the F8_128x4 blocking (128-row x 4-column atoms, 32 x 16 bytes each) back to (rows, slots).
    nrb, ncb = scale_shape[1] // 128, scale_shape[2] // 4
    slots = q_scale.view(torch.uint8).view(nrb, ncb, 32, 4, 4).transpose(2, 3).reshape(nrb, ncb, 128, 4).permute(0, 2, 1, 3).reshape(nrb * 128, ncb * 4)
    scales = slots[:routed, :blocks].view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(scales, scale_ref[0].float(), atol=0, rtol=0.07)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device="cuda")
    deq = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], dim=-1).view(1, routed, N) * scales.repeat_interleave(bs, dim=1)
    assert ((deq - ref).abs() <= 0.34 * ref.abs() + 0.05 * ref.abs().amax()).float().mean().item() > 0.999


@requires_matmul_gpu
@pytest.mark.parametrize("case", ["tiny_fp16", "aligned_fp8", "n_major_weight", "int8", "frontend"])
def test_gather_layouts_and_frontend_sm120(case):
    from cudnn.gemm.frost.arch_family import active_family
    from cudnn.gemm.frost.sm120 import compiler as C120

    if case == "frontend" and active_family() != "sm120":
        pytest.skip("set CUDNN_FRONTEND_GEMM_ARCH_FAMILY=sm120 before import to replay the public SM120 plan on SM10.x")
    _run_gather_layouts_and_frontend(C120, by_name(_SM120_CFG), case)


def _f8_128x4_logical(blob: torch.Tensor, cols: int) -> torch.Tensor:
    """Undo an F8_128x4 blob's reordering: (rows rounded up to 128, cols) bytes."""
    flat = blob.view(torch.uint8).flatten()
    order = _to_blocked(torch.arange(flat.numel(), device=flat.device).view(-1, cols))
    logical = torch.empty_like(flat)
    logical[order] = flat
    return logical.view(-1, cols)


def _check_moe_quant_scale_k_padding_is_zeroed(cfg, axis, swap_ab, runs):
    """The slots after each real scale row's last block come out as raw 0x00 bytes from a 0xFF buffer. Each axis is
    the row quant in one kernel orientation and the col quant in the other. Every ``(groups, N)`` in ``runs`` goes
    through ONE kernel compiled for the first, with the same padded scale extent."""
    from gemm_test_utils import skip_unless_pipeline_active

    skip_unless_pipeline_active(cfg)  # check the active family before quant-chunk admission
    E, K, bs = 4, 128, 32

    def dims_of(groups, N):
        S = sum(groups)
        rows, blocks = (N, S // bs) if axis == 1 else (S, N // bs)
        return rows, blocks, (1, _ceil_div(rows, 128) * 128, _ceil_div(blocks, 4) * 4)

    groups0, N0 = runs[0]
    S0, dims = sum(groups0), dims_of(*runs[0])[2]
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tok = g.tensor(name="token", dim=[1, S0, K], stride=[S0 * K, K, 1], data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(name="weight", dim=[E, K, N0], stride=[K * N0, 1, K], data_type=cudnn.data_type.BFLOAT16)
    fto = g.tensor(name="first_token_offset", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    if axis == 1:
        fto.set_alignment_value(bs)  # token-axis blocks never straddle a group
    out = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=cudnn.data_type.FLOAT, name="moe")
    q, q_scale = g.block_scale_quantize(input=out, block_size=bs, axis=axis, name="q")
    q.set_data_type(cudnn.data_type.FP8_E4M3).set_output(True)
    q_scale.set_dim(list(dims)).set_stride([dims[1] * dims[2], dims[2], 1])
    q_scale.set_data_type(cudnn.data_type.FP8_E8M0).set_output(True)
    q_scale.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    compiled = _plan(g, config=cfg, swap_ab=swap_ab)

    for groups, N in runs:
        S = sum(groups)
        rows, blocks, run_dims = dims_of(groups, N)
        assert run_dims == dims, "the runs of one compile share a padded scale extent"
        torch.manual_seed(0)
        token = torch.randint(-2, 2, (1, S, K), device="cuda").to(torch.bfloat16)
        weight = torch.randint(-2, 2, (E, N, K), device="cuda").to(torch.bfloat16)
        offsets = _offsets(groups, S)
        q_buf = torch.empty(1, S, N, dtype=torch.float8_e4m3fn, device="cuda")
        scale_buf = torch.full(dims, 0xFF, dtype=torch.uint8, device="cuda")
        compiled({tok: token, w: weight, fto: offsets, q: q_buf, q_scale: scale_buf.view(torch.float8_e8m0fnu)})
        torch.cuda.synchronize()

        ref = _ref_f32(token, weight, offsets, S, N, E)
        q_ref, s_ref = _block_quant_ref(ref.T.contiguous() if axis == 1 else ref, bs, torch.float8_e4m3fn, torch.float8_e8m0fnu)
        expected = torch.zeros(rows, dims[2], dtype=torch.uint8, device="cuda")
        expected[:, :blocks] = s_ref[0].view(torch.uint8)
        where = f"groups={groups} N={N}"
        torch.testing.assert_close(_f8_128x4_logical(scale_buf, dims[2])[:rows], expected, atol=0, rtol=0, msg=lambda m: f"{where}: {m}")
        torch.testing.assert_close(q_buf.float(), (q_ref.transpose(1, 2) if axis == 1 else q_ref).float(), atol=0, rtol=0, msg=lambda m: f"{where}: {m}")


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
@pytest.mark.parametrize("axis", [-1, 1], ids=["feature_axis", "token_axis"])
def test_moe_quant_scale_k_padding_is_zeroed_sm120(axis, swap_ab):
    """MoE twin of test_matmul.py::test_sm120_quant_scale_k_padding_is_zeroed."""
    # 11 token blocks pad to 12, 5 feature blocks to 8; the last group ends at S.
    run = ([96, 0, 128, 128], 128) if axis == 1 else ([100, 0, 120, 80], 160)
    _check_moe_quant_scale_k_padding_is_zeroed(by_name(_SM120_CFG), axis, swap_ab, [run])


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
@pytest.mark.parametrize("axis", [-1, 1], ids=["feature_axis", "token_axis"])
def test_moe_quant_scale_k_padding_is_zeroed_sm100(axis, swap_ab):
    """MoE twin of test_matmul.py::test_sm100_quant_scale_k_padding_is_zeroed: one kernel per orientation serves a
    block count of every residue mod 4 -- 9 / 10 / 11 / 12 token blocks (the routed S is a runtime extent) or
    5 / 6 / 7 / 8 feature blocks, each padding to the same slot count."""
    if axis == 1:
        runs = [([96, 0, 128, last], 128) for last in (64, 96, 128, 160)]
    else:
        runs = [([100, 0, 120, 80], n) for n in (160, 192, 224, 256)]
    _check_moe_quant_scale_k_padding_is_zeroed(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), axis, swap_ab, runs)


@requires_matmul_gpu
# The normal template also runs on SM10.x, like the GATHER / SCATTER SM120 tests above; the
# swap-AB case is SM120-only, like every other SM120 swap-AB test.
@pytest.mark.parametrize(
    "swap_ab,out_dt", [pytest.param(False, torch.int8, id="int8"), pytest.param(True, torch.uint8, id="swap_ab-uint8", marks=requires_sm120)]
)
def test_moe_int8_output_rounds_to_nearest_even_and_saturates_sm120(swap_ab, out_dt):
    """A bf16 MoE GEMM stored straight to INT8 / UINT8 rounds half to even,
    saturates and stores NaN as 0, as cuDNN's native engines do. The epilogue's
    bare .to() rounded toward zero and kept the low byte (2.75 -> 2, 300 -> 44).
    Token row s is x_s exactly: one nonzero K term against unit weights."""
    from cudnn.gemm.frost.sm120 import compiler as C120

    E, S, N, K = 2, 256, 128, 128
    output_dt = cudnn.data_type.UINT8 if out_dt is torch.uint8 else cudnn.data_type.INT8
    compiled = C120.jit_from_cudnn_graph(_build_graph(E, S, N, K, output_dt=output_dt), config=replace(by_name(_SM120_CFG), swap_ab=swap_ab))
    x = torch.tensor(INT8_STORE_VALUES, dtype=torch.bfloat16).repeat(-(-S // len(INT8_STORE_VALUES)))[:S].cuda()
    token = torch.zeros(1, S, K, dtype=torch.bfloat16, device="cuda")
    token[0, :, 0] = x
    weight = torch.zeros(E, N, K, dtype=torch.bfloat16, device="cuda")
    weight[:, :, 0] = 1.0
    out = torch.full((1, S, N), 0x5A, dtype=out_dt, device="cuda")
    compiled(_vp_moe(compiled, token, weight, _offsets([128, 128], S), out))
    torch.cuda.synchronize()
    ref = int8_store_ref(x, out_dt).view(1, S, 1).expand(1, S, N)
    bad = (out != ref).any(dim=2)[0].nonzero().flatten().tolist()
    assert not bad, "x -> got (expected): " + ", ".join(f"{float(x[s])} -> {int(out[0, s, 0])} ({int(ref[0, s, 0])})" for s in bad[:8])


@requires_sm120
@pytest.mark.parametrize("relu,swap", [(False, False), (True, False), (False, True)], ids=["one_gemm", "epilogue_op", "swap_ab"])
def test_moe_quant_scale_output_must_be_a_packed_blob_sm120(relu, swap):
    """All three plain MoE launchers (one GEMM, the multi-GEMM path an epilogue op takes, and
    swap-AB) decline an F8_128x4 quant-scale binding the blob would spill out of, before any
    write. S = 512 gives the [1, 512, 8] scale a row-aliasing view whose span equals its
    element count, which the swap-AB launcher's whole-blob check alone accepts."""
    from cudnn.gemm.frost.fusion_ir import MoeSwapAbSpec

    E, K, N, bs = 4, 128, 256, 32
    group_sizes = [128, 0, 288, 96]
    S = sum(group_sizes)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tok = g.tensor(name="token", dim=[1, S, K], stride=[S * K, K, 1], data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.BFLOAT16)
    fto = g.tensor(name="first_token_offset", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    y = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=cudnn.data_type.FLOAT, name="moe")
    if relu:
        y = g.relu(input=y, name="relu")
    q, sf = g.block_scale_quantize(input=y, block_size=bs, name="q")
    q.set_data_type(cudnn.data_type.FP8_E4M3).set_output(True)
    sf.set_dim([1, S, N // bs]).set_stride([S * N // bs, N // bs, 1]).set_data_type(cudnn.data_type.FP8_E8M0).set_output(True)
    sf.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    compiled = _plan(g, config=by_name(_SM120_CFG), swap_ab=swap)
    assert bool(compiled.chain.ops) == relu
    assert isinstance(compiled.chain.moe, MoeSwapAbSpec) == swap
    token = torch.randint(-2, 3, (1, S, K), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (E, N, K), device="cuda").to(torch.bfloat16)
    offsets = _offsets(group_sizes, S)
    out = torch.empty(1, S, N, dtype=torch.float8_e4m3fn, device="cuda")
    _assert_quant_scale_blob_guard(
        lambda view: compiled(_vp_moe(compiled, token, weight, offsets, [out, view])), (1, S, N // bs), torch.float8_e8m0fnu, others=[out.view(torch.uint8)]
    )


@requires_matmul_gpu
@pytest.mark.parametrize("swap", [False, True], ids=["token_by_weight", "weight_by_token"])
def test_sm120_moe_empty_call_runs_as_a_no_op(swap):
    """An expert-parallel rank that received no tokens calls its plan with S = 0.

    The template host encoded a zero-extent TMA descriptor, and the DSL answered
    with abort(). Both empty extents now return without a launch, and the plan
    still serves the next call.
    """
    from cudnn.gemm.frost.sm120 import compiler as C120

    E, S, N, K = 8, 768, 256, 128
    compiled = C120.jit_from_cudnn_graph(_build_graph(E, S, N, K), config=replace(by_name(_SM120_CFG), swap_ab=swap))
    workspace = torch.empty(compiled.workspace_bytes, dtype=torch.uint8, device="cuda")
    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    no_rows = torch.zeros(E + 1, dtype=torch.int32, device="cuda")
    compiled(_vp_moe(compiled, token[:, :0], weight, no_rows, torch.empty(1, 0, N, dtype=torch.bfloat16, device="cuda")), workspace=workspace)
    offsets = _offsets([64, 0, 200, 128, 100, 12, 196, 68], S)
    compiled(_vp_moe(compiled, token, weight[:, :0], offsets, torch.empty(1, S, 0, dtype=torch.bfloat16, device="cuda")), workspace=workspace)
    out = torch.empty(1, S, N, dtype=torch.bfloat16, device="cuda")
    compiled(_vp_moe(compiled, token, weight, offsets, out), workspace=workspace)
    torch.cuda.synchronize()
    torch.testing.assert_close(out[0], _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16), atol=1e-1, rtol=1e-2)


@pytest.mark.parametrize("weight_major", ["k", "n"])
@pytest.mark.parametrize("gather", [False, True])
def test_sm120_moe_render_smoke(weight_major: str, gather: bool) -> None:
    """Render the sm120 MoE template end-to-end (tile constants + epilogue
    snippets, no cute.compile) through the sm120 tree by name, so this covers
    every lane. Marker-free, parseable, and carrying the grouped-scheduler
    constants the dense sm120 kernel does not have."""
    import ast
    import re

    from cudnn.gemm.frost.dtypes import DTYPE_BYTES
    from cudnn.gemm.frost.sm120 import compiler as C120
    from cudnn.gemm.frost.sm120.epilogue_codegen import generate

    if gather:
        g, _, weights, _, _, _ = _build_gather_graph(k=128, n=256)
        if weight_major == "n":
            weights[0].set_stride([128 * 256, 256, 1])
    else:
        g = _build_graph(8, 768, 256, 128, weight_major=weight_major)
    chain = analyze(g)
    cfg = by_name(_SM120_CFG)
    snippets = generate(
        chain,
        vec_bytes_epi=C120._epi_chunk_bytes(chain, cfg, False),
        output_elem_bytes=DTYPE_BYTES[chain.output_dtype],
        tma_slots=frozenset(),
        packed_lanes=C120._epi_packed_lanes(cfg),
    )
    src = C120._render_template(chain, snippets, cfg)
    assert "@@" not in "\n".join(line for line in src.splitlines() if not line.lstrip().startswith(("#", '"""')) and "marker" not in line)
    ast.parse(src)
    assert re.search(r"^external_counter_reset = False$", src, re.M)
    assert "if cutlass.const_expr(not external_counter_reset):" in src
    assert "frost_sm120_moe_grouped_matmul_fwd_" in src
    assert re.search(r"^grid_num_clusters = \d+$", src, re.M) and re.search(r"^offset_cutlass_dtype = cutlass\.Int32$", src, re.M)
    assert "moe_desc_slots = 0" in src  # the workspace is the scheduler counter alone
    assert "tensormap_replace" not in src and "fallback_cluster_shape_mnk" not in src
    assert "if row < group_end:" in src  # the ragged tail is masked at the store, not clipped by a descriptor
    # the host takes the MoE launch ABI the compiler feeds: problem_size, offsets, workspace, A, B, taps
    m = re.search(r"^def _host\(\n(.*?)^\) -> None:", src, re.S | re.M)
    params = [ln.strip().split(":")[0] for ln in m.group(1).splitlines() if ln.strip()]
    assert params == ["problem_size", "first_token_offset", "a_tma_workspace", *(["token_index"] if gather else []), "a_0", "b_0", "c_tap_0", "stream"], params


@requires_matmul_gpu
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
def test_moe_offsets_outside_the_contract_stay_in_bounds_sm120(swap_ab):
    """first_token_offset is device data the host never checks. A table that breaks the
    contract (a boundary past S, or below zero) is clamped into the S routed rows: rows
    it no longer covers keep their contents, and nothing is stored outside the output."""
    from cudnn.gemm.frost.sm120 import compiler as C120

    E, S, N, K, guard, sentinel = 2, 256, 256, 128, 128, 123.0
    compiled = C120.jit_from_cudnn_graph(_build_graph(E, S, N, K), config=replace(by_name(_SM120_CFG), swap_ab=swap_ab))
    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    per_expert = [(token[0].float() @ weight[e].float().T).to(torch.bfloat16) for e in range(E)]
    # The exactly shaped [1, S, N] output between two guard regions.
    backing = torch.empty(guard + S + guard, N, dtype=torch.bfloat16, device="cuda")
    out = backing[guard : guard + S].unsqueeze(0)
    # Each table with the rows every group computes once it is clamped into [0, S].
    for table, rows in (
        ([0, 128, 256], [(0, 128), (128, 256)]),
        ([0, 128, 384], [(0, 128), (128, 256)]),
        ([0, -64, 128], [(0, 0), (0, 128)]),
    ):
        backing.fill_(sentinel)
        compiled(_vp_moe(compiled, token, weight, torch.tensor(table, dtype=torch.int32, device="cuda"), out))
        torch.cuda.synchronize()
        assert torch.all(backing[:guard] == sentinel) and torch.all(backing[guard + S :] == sentinel), f"offsets {table} stored outside the output"
        expected = torch.full((S, N), sentinel, dtype=torch.bfloat16, device="cuda")
        for group, (begin, end) in enumerate(rows):
            expected[begin:end] = per_expert[group % E][begin:end]
        torch.testing.assert_close(out[0], expected, atol=0.125, rtol=0.01)


@requires_matmul_gpu
def test_gather_offsets_outside_the_contract_stay_in_bounds_sm120():
    """A GATHER table whose last boundary passes the R routed rows reads token_index and
    stores output rows below R only: its last group is clamped to R."""
    from cudnn.gemm.frost.sm120 import compiler as C120

    g, x, weights, offsets, indices, y = _build_gather_graph()
    compiled = C120.jit_from_cudnn_graph(g, config=by_name(_SM120_CFG))
    source_rows, R, n, guard, sentinel = 137, 257, 96, 64, 123.0
    torch.manual_seed(123)
    token = torch.randn(1, source_rows, 96, device="cuda", dtype=torch.bfloat16)
    wbuf = torch.randn(3, n, 96, device="cuda", dtype=torch.bfloat16) * 0.1
    # The index entries past R name a real source row, so a read past R would also feed a store.
    index_backing = torch.full((R + guard,), 5, dtype=torch.int32, device="cuda")
    index_backing[:R] = torch.randint(source_rows, (R,), device="cuda", dtype=torch.int32)
    index = index_backing[:R].view(1, R, 1)
    backing = torch.full((R + guard, n), sentinel, dtype=torch.bfloat16, device="cuda")
    out = backing[:R].unsqueeze(0)
    starts = [0, 65, 65, 68, 197, 198, R + 40]
    fto = torch.tensor(starts, device="cuda", dtype=torch.int32).view(7, 1, 1)
    compiled({x: token, offsets: fto, indices: index, y: out, weights[0]: wbuf})
    torch.cuda.synchronize()
    assert torch.all(backing[R:] == sentinel), "a row past R was stored"
    ref = torch.empty(R, n, device="cuda", dtype=torch.float32)
    for group in range(6):
        begin, end = starts[group], min(starts[group + 1], R)
        ref[begin:end] = token[0, index.flatten()[begin:end].long()].float() @ wbuf[group % 3].float().T
    torch.testing.assert_close(out[0].float(), ref.to(torch.bfloat16).float(), atol=0.03, rtol=0.02)


_SM120_MOE_TEMPLATES = (
    "sm120_moe_grouped_matmul_fwd.py",
    "sm120_moe_grouped_matmul_fwd_swap_ab.py",
    "sm120_moe_grouped_block_scale_matmul_fwd.py",
    "sm120_moe_grouped_block_scale_matmul_fwd_swap_ab.py",
)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("template", _SM120_MOE_TEMPLATES)
def test_sm120_moe_external_counter_reset_states_its_contract(template: str) -> None:
    """Rendering ``external_counter_reset = True`` drops the host's counter-zeroing
    launch, and the kernel never writes the counter back. The comment at the guard
    is the only statement of what such a runtime owes (a zero before every launch,
    visible to the kernel's griddepcontrol.wait), so pin it together with the kernel
    facts it rests on: one atomic add per claim and no other use of the counter."""
    import ast

    from cudnn.gemm.frost.kernel_registry import template_path

    src = template_path(template).read_text()
    lines = src.splitlines()
    (guard,) = [i for i, line in enumerate(lines) if line.strip() == "if cutlass.const_expr(not external_counter_reset):"]
    assert "_dynamic_scheduler_counter_initialization(" in lines[guard + 1]
    assert lines[guard - 1].strip().startswith("counter_qword = ")
    top = guard - 1
    while lines[top - 1].lstrip().startswith("#"):
        top -= 1
    contract = " ".join(line.strip().lstrip("#").strip() for line in lines[top : guard - 1])
    for fact in ("+ grid_num_clusters", "before every launch", "griddepcontrol.wait"):
        assert fact in contract, f"{template}: the external_counter_reset comment must state {fact!r}; got {contract!r}"
    tree = ast.parse(src)
    names = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "sched_counter_ptr"]
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and any(isinstance(a, ast.Name) and a.id == "sched_counter_ptr" for a in node.args)]
    assert len(names) == 2 and len(calls) == 1, f"{template}: the scheduler counter has a new use; revisit the external_counter_reset comment"
    assert ast.unparse(calls[0].func) == "nvvm.atomicrmw" and ast.literal_eval(calls[0].args[0]) == "add"


@requires_matmul_gpu
@pytest.mark.parametrize("external_reset", [False, True], ids=["host_reset", "external_reset"])
def test_sm120_moe_scheduler_counter_needs_a_zero_before_every_launch(external_reset: bool, monkeypatch) -> None:
    """FC1 then FC2 on one workspace, so both launches use one counter word, as in FlashInfer's
    MoE adapters (two compiled kernels, FC1 and FC2, that share one ``desc`` scratch; one
    compiled kernel stands in for both here). Each launch leaves the counter at its tile
    count + grid_num_clusters. The default host zeroes it before every launch, so a stale
    count is harmless; with ``external_counter_reset`` rendered True and one zero for both
    launches (a per-layer reset), FC2 starts at FC1's final count and skips the tiles below
    it without an error."""
    from cudnn.gemm.frost.sm120 import compiler as C120

    cfg = by_name(_SM120_CFG)  # 128 x 128 CTA tiles
    grid = C120._grid_num_clusters(cfg)
    m_tiles = grid // 2 + 10  # FC2's 2 * m_tiles tiles outnumber FC1's 2 + grid
    E, S, N, K = 4, 128 * m_tiles, 256, 128
    if external_reset:
        render = C120._render_template

        def render_external_reset(*args, **kwargs):
            src = render(*args, **kwargs)
            assert src.count("\nexternal_counter_reset = False\n") == 1
            return src.replace("\nexternal_counter_reset = False\n", "\nexternal_counter_reset = True\n")

        monkeypatch.setattr(C120, "_render_template", render_external_reset)
    compiled = C120.jit_from_cudnn_graph(_build_graph(E, S, N, K), config=cfg)
    torch.manual_seed(0)
    token = torch.randn(1, S, K, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(E, N, K, dtype=torch.bfloat16, device="cuda")
    workspace = torch.empty(compiled.workspace_bytes, dtype=torch.uint8, device="cuda")
    counter = workspace.view(torch.int32)[:1]  # moe_desc_slots = 0: the workspace is the counter
    counter.fill_(0 if external_reset else 1 << 30)  # the runtime's one zero / a stale count

    def launch(starts):
        offsets = torch.tensor(starts, dtype=torch.int32, device="cuda")
        out = torch.full((1, S, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        compiled(_vp_moe(compiled, token, weight, offsets, out), workspace=workspace)
        tiles = sum(_ceil_div(end - begin, 128) * (N // 128) for begin, end in zip(starts, starts[1:]))
        assert counter.item() == tiles + grid  # every CTA stops at its first claim past the last tile
        return out, _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16), tiles

    out, ref, fc1_tiles = launch([0, 128, 128, 128, 128])  # trailing rows unused
    torch.testing.assert_close(out[0, :128], ref[:128], atol=1e-1, rtol=1e-2)
    half = 128 * (m_tiles // 2)
    out, ref, _ = launch([0, half, half, S - 128, S])
    unwritten = out[0].isnan()
    assert int(unwritten.sum()) == ((fc1_tiles + grid) * 128 * 128 if external_reset else 0)
    torch.testing.assert_close(out[0][~unwritten], ref[~unwritten], atol=1e-1, rtol=1e-2)
    if external_reset:  # zeroed before FC2 too, as the template comment asks
        counter.zero_()
        out, ref, _ = launch([0, half, half, S - 128, S])
        torch.testing.assert_close(out[0], ref, atol=1e-1, rtol=1e-2)


@requires_sm100
@pytest.mark.parametrize(
    "cta_group,cta_n,mma_m,cta_m,cluster",
    [
        (1, 32, 128, 128, "1x1"),
        (2, 32, 128, 128, "2x1"),
        (1, 64, 64, 64, "1x1"),
        (2, 64, 64, 64, "2x1"),
        (1, 40, 128, 128, "2x2"),
        (2, 96, 128, 256, "4x2"),
    ],
)
@pytest.mark.parametrize("major,aligned,force_stg", [("n", False, False), ("m", False, False), ("m", True, False), ("n", False, True)])
def test_moe_swap_ab_plain(cta_group, cta_n, mma_m, cta_m, cluster, major, aligned, force_stg):
    from dataclasses import replace
    from contextlib import nullcontext
    from cudnn.gemm.frost import fusion_ir
    from cudnn.gemm.frost.sm100 import compiler as C

    torch.manual_seed(17)
    E, S, N, K = 2, (264 if aligned else 263), 272, 136
    starts = [0, 8, 8, 32, 128, S, S] if aligned else [0, 3, 3, 35, 129, S, S]
    g = _build_graph(E, S, N, K, num_groups=len(starts) - 1, weight_major="n", offset_dt=cudnn.data_type.INT64)
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding

    _, binding = analyze_with_binding(g)
    out = binding.outputs[0]
    fto = binding.first_token_offset
    fto.set_alignment_value(8 if aligned else 1)
    ld = ((S if major == "m" else N) + 7) // 8 * 8
    out.set_dim([1, S, N]).set_stride([N * ld, 1, ld] if major == "m" else [S * ld, ld, 1])
    before = analyze(g)
    cfg = replace(by_name(f"CONFIG_sm100_{cta_m}x{cta_n}x128_{mma_m}x{cta_n}x32_cluster{cluster}"), cta_group=cta_group)

    with C.force_stg_epi() if force_stg else nullcontext():
        compiled = C.jit_from_cudnn_graph(g, config=replace(cfg, swap_ab=True))
    assert compiled.chain == fusion_ir.swap_ab(before)
    assert analyze(g) == before
    assert "sm100_moe_grouped_matmul_fwd_swap_ab" in compiled.generated_path.read_text()
    assert compiled.store_modes == (("stg",) if force_stg or (major == "m" and not aligned) else ("tma",))
    token = torch.randn(1, S, K, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(E, K, N, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    offsets = torch.tensor(starts, device="cuda", dtype=torch.int64)
    size = ld * (N if major == "m" else S)
    raw = torch.full((size + 2048,), -123, device="cuda", dtype=torch.bfloat16)
    output = raw[:size].view(1, N, ld).transpose(1, 2)[:, :S] if major == "m" else raw[:size].view(1, S, ld)[:, :, :N]
    for _ in range(2):
        compiled(_vp_moe(compiled, token, weight, offsets, output))
    torch.cuda.synchronize()
    ref = _ref_f32(token, weight, offsets, S, N, E)
    torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=0.125, rtol=0.01)
    assert (raw[size:] == -123).all()
    if major == "m":
        assert (raw[:size].view(N, ld)[:, S:] == -123).all()


@requires_sm100
@pytest.mark.parametrize(
    "a_dt,b_dt,cta_group,cta_n,mma_k,S,N,starts,alignment,major,global_desc",
    [
        ("HALF", "HALF", 1, 32, 32, 1, 1, [0, 0, 1], 1, "n", False),
        ("BFLOAT16", "BFLOAT16", 2, 64, 32, 256, 256, [0, 64, 64, 128, 256], 64, "m", True),
        ("BFLOAT16", "BFLOAT16", 2, 64, 32, 264, 256, [0, 64, 64, 128, 256], 64, "m", True),
        ("FP8_E4M3", "FP8_E5M2", 1, 40, 32, 173, 19, [0, 3, 3, 99, 173], 1, "n", False),
        ("FP8_E5M2", "FP8_E4M3", 2, 32, 32, 173, 256, [0, 3, 3, 99, 173], 1, "m", False),
        ("FP8_E4M3", "FP8_E5M2", 2, 64, 64, 256, 256, [0, 64, 64, 128, 256], 64, "m", True),
    ],
)
def test_moe_swap_ab_plain_dtypes(a_dt, b_dt, cta_group, cta_n, mma_k, S, N, starts, alignment, major, global_desc):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C

    if mma_k == 64 and not 107 <= C._current_arch() < 110:
        pytest.skip("plain FP8 K64 requires SM10.7–10.9")
    E, K = 2, 144
    g = _build_graph(E, S, N, K, num_groups=len(starts) - 1, output_dt=cudnn.data_type.FLOAT)
    _, binding = analyze_with_binding(g)
    binding.a_operands[0].set_data_type(getattr(cudnn.data_type, a_dt))
    binding.b_operands[0].set_data_type(getattr(cudnn.data_type, b_dt))
    binding.first_token_offset.set_alignment_value(alignment)
    ld = ((S if major == "m" else N) + 3) // 4 * 4
    binding.outputs[0].set_stride([N * ld, 1, ld] if major == "m" else [S * ld, ld, 1])
    cfg = by_name(f"CONFIG_sm100_128x{cta_n}x128_128x{cta_n}x{mma_k}_cluster{cta_group}x1_{cta_group}ctamma")
    compiled = C.jit_from_cudnn_graph(g, config=replace(cfg, swap_ab=True))
    from cudnn.gemm.frost.sm100.compiler import _moe_aligned_offsets as aligned_offsets

    assert aligned_offsets(compiled.chain, cfg) is global_desc
    types = {"HALF": torch.float16, "BFLOAT16": torch.bfloat16, "FP8_E4M3": torch.float8_e4m3fn, "FP8_E5M2": torch.float8_e5m2}
    token = torch.randint(-3, 4, (1, S, K), device="cuda").to(types[a_dt])
    weight = torch.randint(-3, 4, (E, N, K), device="cuda").to(types[b_dt])
    output = torch.empty_strided((1, S, N), (N * ld, 1, ld) if major == "m" else (S * ld, ld, 1), device="cuda", dtype=torch.float32)
    output.fill_(-123)
    end = starts[-1]
    offsets = torch.tensor(starts, device="cuda", dtype=torch.int32)
    compiled(_vp_moe(compiled, token, weight, offsets, output))
    torch.cuda.synchronize()
    ref = _ref_f32(token, weight, offsets, S, N, E)
    ref[end:] = -123
    torch.testing.assert_close(output[0], ref, atol=0, rtol=0)


@requires_sm100
@pytest.mark.parametrize("cta_group", [1, 2])
def test_moe_swap_ab_plain_swiglu(cta_group, monkeypatch):
    from functools import partial
    import test_moe_grouped_matmul_fwd_swiglu as cases

    monkeypatch.setattr(cases, "_plan", partial(_plan, swap_ab=True))
    from test_moe_grouped_matmul_fwd_swiglu import test_dual_moe_grouped_matmul_fwd_swiglu_exact_case

    cfg = f"CONFIG_sm100_128x32x128_128x32x32_cluster{cta_group}x1_{cta_group}ctamma"
    test_dual_moe_grouped_matmul_fwd_swiglu_exact_case(cfg, cta_group)


@requires_sm100
@pytest.mark.parametrize("aligned", (False, True))
def test_moe_swap_ab_plain_graph_coordinates_and_public_replay(aligned):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.engines.manifest import MANIFEST
    from cudnn.gemm.frost.knobs import GemmKnobs

    S, N, K, G, E = (256 if aligned else 173), (256 if aligned else 136), 128, 4, 2
    bounds = [0, 8, 8, 80, S]
    graph = _build_graph(E, S, N, K, num_groups=G, output_dt=cudnn.data_type.FLOAT)
    _, binding = analyze_with_binding(graph)
    binding.first_token_offset.set_alignment_value(8 if aligned else 1)
    binding.outputs[0].set_output(False)
    base = graph.identity(input=binding.outputs[0], name="materialized")
    base.set_data_type(cudnn.data_type.FLOAT)
    bias = graph.tensor(name="group_bias", dim=[G, 1, N], stride=[N, N, 1], data_type=cudnn.data_type.FLOAT)
    value = graph.add(a=base, b=bias, name="biased")
    for axis in (1, 2):
        value = graph.add(a=value, b=graph.gen_index(input=base, axis=axis), name=f"index_{axis}")
    base.set_output(True)
    ldm = _ceil_div(S, 8) * 8
    value.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_stride([ldm * N, 1, ldm])
    cfg = by_name("CONFIG_sm100_128x32x128_128x32x32_cluster2x2_2ctamma")
    plan = _plan(graph, config=cfg, swap_ab=True)
    assert plan._compiled.store_modes == ("tma", "tma" if aligned else "stg")
    tok = torch.ones((1, S, K), dtype=torch.bfloat16, device="cuda")
    weight = torch.ones((E, N, K), dtype=torch.bfloat16, device="cuda")
    offsets = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    bias_buf = torch.arange(G * N, dtype=torch.float32, device="cuda").view(G, 1, N)
    raw = torch.full((4 * S * N + 4096,), 0xAB, dtype=torch.uint8, device="cuda")
    base_buf = raw[: 4 * S * N].view(torch.float32).view(1, S, N)
    raw_m = torch.full((2 * ldm * N + 4096,), 0xAB, dtype=torch.uint8, device="cuda")
    value_buf = raw_m[: 2 * ldm * N].view(torch.bfloat16).view(1, N, ldm).transpose(1, 2)[:, :S, :]
    vp = _vp_moe(plan, tok, weight, offsets, [base_buf, value_buf])
    vp[bias] = bias_buf
    if aligned:
        engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
        graph.validate()
        graph.build_operation_graph()
        public = GemmKnobs.from_config(replace(cfg, swap_ab=True)).to_public()
        assert public[cudnn.knob_type.SWAP_AB] == 1
        graph.create_execution_plan(engine_id, public)
        graph.check_support()
        graph.build_plans()
        assert graph.get_engine_and_knobs_at_index(0) == (engine_id, public)
        assert graph.selected_engine.name == "frost_gemm"
        workspace = torch.empty(max(graph.get_workspace_size(), plan.workspace_bytes), dtype=torch.uint8, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        handle = cudnn.create_handle()
        cudnn.set_stream(handle, stream.cuda_stream)
        try:
            with torch.cuda.stream(stream):
                graph.execute(vp, workspace, handle=handle)
                base_expected = torch.full_like(base_buf, K)
                torch.testing.assert_close(base_buf, base_expected, atol=0, rtol=0)
                base_buf.fill_(float("nan"))
                value_buf.fill_(float("nan"))
                plan._compiled(vp, workspace=workspace, stream=stream.cuda_stream)
            stream.synchronize()
        finally:
            cudnn.destroy_handle(handle)
    else:
        plan(vp)
    torch.cuda.synchronize()
    torch.testing.assert_close(base_buf, torch.full_like(base_buf, K), atol=0, rtol=0)
    ref = torch.empty(S, N, device="cuda")
    for group, (begin, end) in enumerate(zip(bounds, bounds[1:])):
        ref[begin:end] = K + bias_buf[group] + torch.arange(begin, end, device="cuda")[:, None] + torch.arange(N, device="cuda")[None, :]
    torch.testing.assert_close(value_buf[0], ref.to(torch.bfloat16), atol=0, rtol=0)
    assert (raw[4 * S * N :] == 0xAB).all()
    assert (raw_m[2 * ldm * N :] == 0xAB).all()
    assert (raw_m[: 2 * ldm * N].view(N, 2 * ldm)[:, 2 * S :] == 0xAB).all()


@requires_sm100
@pytest.mark.parametrize("block_scale", [False, True])
def test_moe_templates_follow_internal_operation(block_scale, monkeypatch):
    from cudnn.gemm.frost import fusion_ir, kernel_registry as R
    from cudnn.gemm.frost.sm100 import compiler as C
    from moe_block_scale_test_utils import _build_graph as build_bs

    graph = (build_bs if block_scale else _build_graph)(2, 176, 256, 256, num_groups=4)
    chain = analyze(graph)
    swapped = fusion_ir.swap_ab(chain)
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")
    monkeypatch.setattr(R, "CATALOG", (cfg,))
    matches = R.candidates(chain, sweep_swap_ab=True)
    assert len(matches) == 2
    assert {candidate.swap_ab for _, candidate in matches} == {False, True}
    for template, candidate in matches:
        lowered = swapped if candidate.swap_ab else chain
        other = chain if candidate.swap_ab else swapped
        assert R.select_template(lowered, candidate) is template
        assert template.accepts(lowered, candidate) is None
        assert "graph_type" in template.accepts(other, candidate)
        C.probe_chain(chain, candidate)
    assert analyze(graph) == chain
    assert fusion_ir.swap_ab(swapped) == chain


@requires_sm100
def test_moe_swap_ab_config_executes_the_same_public_graph():
    from cudnn.gemm.frost.fusion_ir import swap_ab
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C

    E, S, N, K = 2, 173, 256, 128
    graph = _build_graph(E, S, N, K, num_groups=4)
    chain, binding = analyze_with_binding(graph)
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")
    offsets = torch.tensor([0, 7, 7, 80, S], dtype=torch.int32, device="cuda")
    token = torch.randint(-2, 3, (1, S, K), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (E, N, K), device="cuda").to(torch.bfloat16)
    output = torch.empty((1, S, N), dtype=torch.bfloat16, device="cuda")
    vp = {binding.a_operands[0]: token, binding.b_operands[0]: weight, binding.first_token_offset: offsets, binding.outputs[0]: output}
    reference = _ref_f32(token, weight, offsets, S, N, E).to(torch.bfloat16)
    for flag in (False, True):
        config = replace(cfg, swap_ab=flag)
        compiled = C.jit_from_cudnn_graph(graph, config=config)
        assert compiled.chain == (swap_ab(chain) if flag else chain)
        assert compiled.config == config
        output.fill_(float("nan"))
        compiled(vp)
        torch.cuda.synchronize()
        torch.testing.assert_close(output[0], reference, atol=0, rtol=0)


@requires_sm100
@pytest.mark.parametrize("stg", [False, True])
@pytest.mark.parametrize("aux_major", ["n", "m"])
def test_moe_swap_ab_transposes_strided_aux(stg, aux_major):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C

    E, S, N, K = 2, 173, 136, 128
    graph = _build_graph(E, S, N, K, num_groups=4, output_dt=cudnn.data_type.FLOAT)
    _, binding = analyze_with_binding(graph)
    base = binding.outputs[0].set_output(False)
    stride = (S * N, N, 1) if aux_major == "n" else (S * N, 1, S)
    elem = graph.tensor(name="elem", dim=[1, S, N], stride=list(stride), data_type=cudnn.data_type.FLOAT)
    row = graph.tensor(name="token_bias", dim=[1, S, 1], stride=[2 * S, 2, 1], data_type=cudnn.data_type.FLOAT)
    value = graph.add(a=graph.add(a=base, b=elem), b=row).set_output(True).set_data_type(cudnn.data_type.FLOAT)
    config = replace(by_name("CONFIG_sm100_128x32x128_128x32x32_cluster2x1_2ctamma"), swap_ab=True)
    with C.force_stg_epi(stg):
        compiled = C.jit_from_cudnn_graph(graph, config=config)
    assert compiled.store_modes == ("stg" if stg else "tma",)
    token = torch.ones(1, S, K, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(E, N, K, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 3, 3, 99, S], device="cuda", dtype=torch.int32)
    elem_buf = torch.empty_strided((1, S, N), stride, device="cuda", dtype=torch.float32)
    elem_buf.copy_(torch.arange(S * N, device="cuda").view(1, S, N))
    row_buf = torch.arange(2 * S, device="cuda", dtype=torch.float32)[::2].view(1, S, 1)
    output = torch.full((1, S, N), float("nan"), device="cuda", dtype=torch.float32)
    compiled({binding.a_operands[0]: token, binding.b_operands[0]: weight, binding.first_token_offset: offsets, elem: elem_buf, row: row_buf, value: output})
    torch.cuda.synchronize()
    torch.testing.assert_close(output, K + elem_buf + row_buf, atol=0, rtol=0)


@requires_sm100
def test_moe_swap_ab_sweep_includes_geometry_rejected_by_original_graph(monkeypatch):
    from cudnn.gemm.frost import kernel_registry as R
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C

    graph = _build_graph(2, 173, 256, 256, num_groups=4, weight_major="n")
    _, binding = analyze_with_binding(graph)
    for tensor in binding.a_operands + binding.b_operands:
        tensor.set_data_type(cudnn.data_type.FP8_E4M3)
    chain = analyze(graph)
    cfg = by_name("CONFIG_sm100_128x40x128_128x40x32_cluster1x1_1ctamma")
    monkeypatch.setattr(R, "CATALOG", (cfg,))
    assert R.candidates(chain) == []
    [(template, swapped)] = R.candidates(chain, sweep_swap_ab=True)
    assert swapped == replace(cfg, swap_ab=True)
    assert template.graph_type is R.GraphType.MOE_SWAP_AB
    C.probe_chain(chain, swapped)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block_scale", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_moe_norm2_is_refused_at_probe_and_jit(block_scale, swap):
    from cudnn.gemm.frost.sm100 import compiler
    from moe_block_scale_test_utils import _build_graph as build_bs

    graph = (build_bs if block_scale else _build_graph)(
        2,
        256,
        256,
        256,
        num_groups=4,
        reduction_mode=cudnn.reduction_mode.NORM2,
        reduction_dims=(1, 1, 256),
    )
    config = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap)
    chain = analyze(graph)
    with pytest.raises(NotImplementedError, match="norm2.*square root"):
        compiler.probe_chain(chain, config)
    with pytest.raises(NotImplementedError, match="norm2.*square root"):
        compiler.jit_from_cudnn_graph(graph, config=config)


def _run_moe_swap_ab_quant(case, *, block_scale=False):
    from contextlib import nullcontext
    from cudnn.gemm.frost.fusion_ir import segmented_row_scale_capacity_rows
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C
    from moe_block_scale_test_utils import _build_graph as build_bs

    col = case in ("col", "col_grouped", "multi")
    grouped = case in ("row_grouped", "col_grouped")
    reorder = case not in ("row", "row_stg", "multi")
    bs = 16 if case == "packed" else 32
    S = (512 if grouped else 320) if col else 173
    starts = ([0, 128, 128, 256, 384, S, S] if grouped else [0, 32, 32, 192, 256, S, S]) if col else [0, 3, 3, 99, 151, S, S]
    E, N, K, G = 2, 160, 256, len(starts) - 1
    graph = (build_bs if block_scale else _build_graph)(E, S, N, K, num_groups=G, output_dt=cudnn.data_type.FLOAT)
    _, binding = analyze_with_binding(graph)
    base = binding.outputs[0]
    base.set_output(False)
    binding.first_token_offset.set_alignment_value((128 if grouped else 32) if col else 1)
    bias = graph.tensor(name="quant_bias", dim=[1, S, 1], stride=[S, 1, 1], data_type=cudnn.data_type.FLOAT)
    source = graph.add(a=base, b=bias, name="quant_source")
    quant_outputs = []
    for axis in ([1, 2] if case == "multi" else [1 if col else 2]):
        kwargs = {"group_offset": binding.first_token_offset} if grouped else {}
        q, sf = graph.block_scale_quantize(input=source, block_size=bs, axis=axis, name=f"quant_{axis}", **kwargs)
        q_dtype = torch.float8_e5m2 if case == "col" else torch.float8_e4m3fn
        q.set_data_type(cudnn.data_type.FP8_E5M2 if case == "col" else cudnn.data_type.FP8_E4M3).set_output(True)
        q.set_dim([1, S, N]).set_stride([S * N, 1, S] if col or case == "row_mmajor" else [S * N, N, 1])
        sf_dtype = torch.float8_e4m3fn if case == "row_reorder" else torch.float8_e8m0fnu
        sf.set_data_type(cudnn.data_type.FP8_E4M3 if case == "row_reorder" else cudnn.data_type.FP8_E8M0).set_output(True)
        if reorder:
            rows = N if axis == 1 else (segmented_row_scale_capacity_rows(S, G) if grouped else S)
            cols = (S if axis == 1 else N) // bs
            dims = (1, _ceil_div(rows, 128) * 128, _ceil_div(cols, 4) * 4)
            sf.set_dim(dims).set_stride([dims[1] * dims[2], dims[2], 1]).set_reordering_type(cudnn.tensor_reordering.F8_128x4)
        else:
            dims = (1, S // bs, N) if axis == 1 else (1, S, N // bs)
            sf.set_dim(dims).set_stride([dims[1] * dims[2] * 2, dims[2] * 2, 2])
        quant_outputs.append((axis, q, sf, q_dtype, sf_dtype, dims))
    red = graph.reduction(input=source, mode=cudnn.reduction_mode.ADD, name="sum")
    red.set_dim([1, 1, 1]).set_stride([1, 1, 1]).set_data_type(cudnn.data_type.FLOAT).set_output(True)
    pair = 2 if case in ("row_reorder", "col_grouped", "multi") else 1
    mma_m = 64 if case == "packed" and not block_scale else 128
    cta_n = 128 if block_scale else 64
    cfg = replace(by_name(f"CONFIG_sm100_{mma_m}x{cta_n}x128_{mma_m}x{cta_n}x32_cluster{pair}x1_{pair}ctamma"), swap_ab=True)
    with C.force_stg_epi() if case in ("row_stg", "packed") else nullcontext():
        compiled = C.jit_from_cudnn_graph(graph, config=cfg)
    assert compiled.chain.quants[0].axis == (2 if col else 1)
    assert compiled.store_modes[0] == ("stg" if case in ("row_stg", "row_mmajor", "packed") else "tma")
    tok_values = torch.arange(S, device="cuda") % 3 + 1
    w_values = (torch.arange(N, device="cuda") % 3 + 1)[None, :].expand(E, N)
    signs = torch.where((torch.arange(N, device="cuda")[None, :] + torch.arange(E, device="cuda")[:, None]) % 2 == 0, 1, -1)
    token = torch.zeros((1, S, K), device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros((E, N, K), device="cuda", dtype=torch.bfloat16)
    token[0, :, 0] = tok_values
    weight[:, :, 0] = w_values * signs
    if block_scale:
        codes = torch.tensor([2, 4, 5], device="cuda", dtype=torch.uint8)
        token = torch.zeros((1, S, K // 2), device="cuda", dtype=torch.uint8)
        weight = torch.zeros((E, N, K // 2), device="cuda", dtype=torch.uint8)
        token[0, :, 0] = codes[tok_values - 1]
        weight[:, :, 0] = codes[w_values - 1] + (signs < 0).to(torch.uint8) * 8
        token = token.view(torch.float4_e2m1fn_x2)
        weight = weight.view(torch.float4_e2m1fn_x2)
    offsets = torch.tensor(starts, device="cuda", dtype=torch.int32)
    bias_buf = (torch.arange(S, device="cuda") % 5 - 2).float().view(1, S, 1)
    vp = {binding.a_operands[0]: token, binding.b_operands[0]: weight, binding.first_token_offset: offsets, bias: bias_buf}
    if block_scale:
        sf_rows = segmented_row_scale_capacity_rows(S, G)
        vp[binding.sfa_operands[0]] = torch.ones((1, sf_rows, K // 16), device="cuda", dtype=torch.float8_e4m3fn)
        vp[binding.sfb_operands[0]] = torch.ones((E, 256, K // 16), device="cuda", dtype=torch.float8_e4m3fn)
    ref = torch.empty((S, N), device="cuda")
    for group, (begin, end) in enumerate(zip(starts, starts[1:])):
        ref[begin:end] = tok_values[begin:end, None] * (w_values * signs)[group % E] + bias_buf[0, begin:end]
    guards = []
    for axis, q, sf, q_dtype, sf_dtype, dims in quant_outputs:
        for tensor, shape, dtype in ((q, (1, S, N), q_dtype), (sf, dims, sf_dtype)):
            stride = tuple(tensor.get_stride())
            size = 1 + sum((d - 1) * st for d, st in zip(shape, stride))
            raw = torch.full((size + 32,), 0xA5, device="cuda", dtype=torch.uint8)
            vp[tensor] = raw[:size].view(dtype).as_strided(shape, stride)
            untouched = torch.ones_like(raw, dtype=torch.bool)
            untouched.as_strided(shape, stride).fill_(False)
            guards.append((raw, untouched))
    vp[red] = torch.empty((1, 1, 1), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    if case == "row":
        bad = dict(vp)
        bad[binding.a_operands[0]] = torch.empty((1, S + 1, token.shape[2]), device="cuda", dtype=token.dtype)
        with pytest.raises(ValueError, match="scale_dim"):
            compiled(bad, workspace=workspace, stream=stream.cuda_stream)
    if reorder:
        scale = quant_outputs[0][2]
        valid = vp[scale]
        vp[scale] = torch.empty_strided(valid.shape, (valid.numel() * 2, valid.shape[2] * 2, 2), device="cuda", dtype=valid.dtype)
        with pytest.raises(ValueError, match="dense byte run"):
            compiled(vp, workspace=workspace, stream=stream.cuda_stream)
        vp[scale] = valid
    for _ in range(2):
        compiled(vp, workspace=workspace, stream=stream.cuda_stream)
        stream.synchronize()
        torch.testing.assert_close(vp[red], ref.sum().reshape(1, 1, 1), atol=0, rtol=0)
        for axis, q, sf, q_dtype, sf_dtype, dims in quant_outputs:
            data = ref.T.contiguous() if axis == 1 else ref
            q_ref, scale_ref = _block_quant_ref(data, bs, q_dtype, sf_dtype)
            if axis == 1:
                q_ref = q_ref.transpose(1, 2)
            torch.testing.assert_close(vp[q].float(), q_ref.float(), atol=_block_quant_q_atol(sf_dtype), rtol=0)
            if reorder:
                expected = torch.full(dims, 0xA5, device="cuda", dtype=torch.uint8).flatten()
                cursor = 0
                for begin, end in (list(zip(starts, starts[1:])) if grouped else [(0, S)]):
                    part = scale_ref[0, :, begin // bs : end // bs] if axis == 1 else scale_ref[0, begin:end]
                    if part.numel() == 0:
                        continue
                    padded = torch.full((_ceil_div(part.shape[0], 128) * 128, _ceil_div(part.shape[1], 4) * 4), 0xA5, device="cuda", dtype=torch.uint8)
                    if not (grouped and axis == 1):
                        # A real scale row's K padding slots come out 0 (token-axis group segments have none);
                        # rows that only pad the 128-row atom stay unwritten.
                        padded[: part.shape[0], part.shape[1] :] = 0
                    padded[: part.shape[0], : part.shape[1]] = part.view(torch.uint8)
                    packed = _to_blocked(padded).flatten()
                    expected[cursor : cursor + packed.numel()] = packed
                    cursor += packed.numel()
                torch.testing.assert_close(vp[sf].view(torch.uint8).flatten(), expected, atol=0, rtol=0)
            else:
                expected = scale_ref.transpose(1, 2) if axis == 1 else scale_ref
                torch.testing.assert_close(vp[sf].float(), expected.float(), atol=0, rtol=0)
        for raw, untouched in guards:
            assert (raw[untouched] == 0xA5).all()


@requires_sm100
@pytest.mark.parametrize("case", ["row", "row_stg", "row_mmajor", "row_reorder", "col", "col_grouped", "multi", "packed"])
def test_moe_swap_ab_quant(case):
    _run_moe_swap_ab_quant(case)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block_scale", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_moe_swap_ab_token_quant_requires_aligned_groups(block_scale, grouped, monkeypatch):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from moe_block_scale_test_utils import _build_graph as build_bs

    C = plan_as_sm100(monkeypatch)
    graph = (build_bs if block_scale else _build_graph)(2, 256, 128, 256, num_groups=4)
    _, binding = analyze_with_binding(graph)
    base = binding.outputs[0].set_output(False)
    kwargs = {"group_offset": binding.first_token_offset} if grouped else {}
    q, sf = graph.block_scale_quantize(input=base, block_size=32, axis=1, **kwargs)
    q.set_data_type(cudnn.data_type.FP8_E4M3).set_output(True)
    sf.set_data_type(cudnn.data_type.FP8_E8M0).set_output(True)
    if grouped:
        sf.set_dim([1, 128, 8]).set_stride([1024, 8, 1]).set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=True)
    with pytest.raises(NotImplementedError, match="first_token_offset value alignment"):
        C.probe_chain(analyze(graph), cfg)
    binding.first_token_offset.set_alignment_value(128 if grouped else 32)
    C.probe_chain(analyze(graph), cfg)


@pytest.mark.cpu_only_test
def test_moe_swap_ab_segmented_feature_quant_requires_scale_prefix(monkeypatch):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding

    C = plan_as_sm100(monkeypatch)
    graph = _build_graph(2, 173, 128, 256, num_groups=4)
    _, binding = analyze_with_binding(graph)
    base = binding.outputs[0].set_output(False)
    q, sf = graph.block_scale_quantize(input=base, block_size=32, group_offset=binding.first_token_offset)
    q.set_data_type(cudnn.data_type.FP8_E4M3).set_output(True)
    sf.set_data_type(cudnn.data_type.FP8_E8M0).set_dim([1, 640, 4]).set_stride([2560, 4, 1])
    sf.set_reordering_type(cudnn.tensor_reordering.F8_128x4).set_output(True)
    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=True)
    with pytest.raises(NotImplementedError, match="requires a block-scaled MoE"):
        C.probe_chain(analyze(graph), cfg)


def _run_moe_swap_ab_reductions(axis, *, block_scale=False, reduction_kind="basic", swap=True):
    from contextlib import nullcontext
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C
    from moe_block_scale_test_utils import _build_graph as build_bs

    avg = reduction_kind == "avg"
    products = reduction_kind == "products"
    red_dt = cudnn.data_type.INT32 if reduction_kind == "int32" else cudnn.data_type.FLOAT
    red_torch_dt = torch.int32 if reduction_kind == "int32" else torch.float32
    E, N, K = 2, (136 if swap else 128), 256
    aligned = axis == "group_feature"
    S = 176 if aligned else 173
    starts = [0, 8, 8, 80, 152, S, S] if aligned else [0, 3, 3, 99, 151, S, S]
    G = len(starts) - 1
    graph = (build_bs if block_scale else _build_graph)(E, S, N, K, num_groups=G, output_dt=cudnn.data_type.FLOAT)
    _, binding = analyze_with_binding(graph)
    base = binding.outputs[0]
    if axis == "feature":
        base.set_output(False)
        base = graph.identity(input=base, name="materialized").set_data_type(cudnn.data_type.FLOAT)
    base.set_dim([1, S, N]).set_stride([S * N, N, 1])
    binding.first_token_offset.set_alignment_value(8 if aligned else 1)
    if aligned:
        base.set_stride([S * N, 1, S])
    source = graph.add(a=base, b=base, name="twice") if axis == "feature" and not products else base
    reduction_only = axis == "group"
    base.set_output(not reduction_only)
    dims = {
        "scalar": (1, 1, 1),
        "feature": (1, 1, N),
        "token": (1, S, 1),
        "group": (G, 1, 1),
        "group_feature": (G, 1, N),
        "group_token": (G, S, 1),
    }[axis.removesuffix("_tma")]
    strides = (dims[1] * dims[2] * 2 + 8, dims[2] * 2, 2)
    modes = [cudnn.reduction_mode.AMAX, cudnn.reduction_mode.ADD, cudnn.reduction_mode.MAX, cudnn.reduction_mode.MIN, cudnn.reduction_mode.NORM1]
    if avg:
        modes = [cudnn.reduction_mode.AVG]
    if products:
        modes = [cudnn.reduction_mode.MUL, cudnn.reduction_mode.MUL_NO_ZEROS]
    reductions = []
    for i, mode in enumerate(modes):
        kwargs = {"group_offset": binding.first_token_offset} if axis.startswith("group") else {}
        red = graph.reduction(input=source, mode=mode, name=f"red_{i}", compute_data_type=red_dt, **kwargs)
        red.set_dim(list(dims)).set_stride(list(strides)).set_data_type(red_dt).set_output(True)
        reductions.append(red)
    pair = 2 if axis in ("token", "token_tma", "group", "group_feature") else 1
    mma_m = 64 if axis == "scalar" and not block_scale else 128
    cta_n = 128 if block_scale else 64
    cfg = by_name(f"CONFIG_sm100_{mma_m}x{cta_n}x128_{mma_m}x{cta_n}x32_cluster{pair}x1_{pair}ctamma")
    with C.force_stg_epi() if axis == "token" else nullcontext():
        compiled = C.jit_from_cudnn_graph(graph, config=replace(cfg, swap_ab=swap))
    dense_modes = () if reduction_only else ("stg" if axis == "token" else "tma",)
    assert compiled.store_modes == dense_modes + ("stg",) * len(modes)

    # Exact, nonzero integer products: negative feature columns catch accidental
    # zero contributions to MAX; positive columns do the same for MIN.
    token_ref = (torch.arange(S, device="cuda") % 3 + 1).view(1, S, 1).expand(1, S, K).to(torch.bfloat16).contiguous()
    signs = torch.where(torch.arange(N, device="cuda") % (3 if avg else 2) == 0, 1, -1)
    weight_ref = (torch.arange(1, E + 1, device="cuda")[:, None, None] * signs[None, :, None]).expand(E, N, K).to(torch.bfloat16).contiguous()
    if products:
        token_ref.zero_()
        token_ref[0, :, 0] = torch.where(torch.arange(S, device="cuda") % 3 == 0, -1, 1)
        weight_ref.zero_()
        weight_ref[:, :, 0] = signs
    token, weight = token_ref, weight_ref
    if block_scale:
        codes = torch.tensor([2, 4, 5], device="cuda", dtype=torch.uint8)
        tok_codes = codes[torch.arange(S, device="cuda") % 3]
        token = (tok_codes * 17).view(1, S, 1).expand(1, S, K // 2).contiguous().view(torch.float4_e2m1fn_x2)
        w_codes = 2 * torch.arange(1, E + 1, device="cuda")[:, None] + (signs < 0)[None, :] * 8
        weight = (w_codes * 17).to(torch.uint8)[:, :, None].expand(E, N, K // 2).contiguous().view(torch.float4_e2m1fn_x2)
        if products:
            token.view(torch.uint8).zero_()
            weight.view(torch.uint8).zero_()
            token.view(torch.uint8)[0, :, 0] = (token_ref[0, :, 0] < 0).to(torch.uint8) * 8 + 2
            weight.view(torch.uint8)[:, :, 0] = (weight_ref[:, :, 0] < 0).to(torch.uint8) * 8 + 2
    offsets = torch.tensor(starts, device="cuda", dtype=torch.int32)
    vp = {binding.a_operands[0]: token, binding.b_operands[0]: weight, binding.first_token_offset: offsets}
    if block_scale:
        sf_rows = (min(S, G) + (S - min(S, G)) // 128) * 128
        vp[binding.sfa_operands[0]] = torch.ones((1, sf_rows, K // 16), device="cuda", dtype=torch.float8_e4m3fn)
        vp[binding.sfb_operands[0]] = torch.ones((E, 256, K // 16), device="cuda", dtype=torch.float8_e4m3fn)
    if not reduction_only:
        vp[base] = torch.empty_strided((1, S, N), tuple(base.get_stride()), device="cuda", dtype=torch.float32)
    guards = []
    for red in reductions:
        size = sum((d - 1) * s for d, s in zip(dims, strides)) + 1
        raw = torch.full((size + 32,), -12345, dtype=red_torch_dt, device="cuda")
        vp[red] = raw.as_strided(dims, strides)
        untouched = torch.ones_like(raw, dtype=torch.bool)
        untouched.as_strided(dims, strides).fill_(False)
        guards.append((raw, untouched))
    ref = _ref_f32(token_ref, weight_ref, offsets, S, N, E)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    if axis == "feature":
        valid = vp[reductions[-1]]
        for bad, message in (
            (valid.as_strided(dims, (0, 0, 0)), "cannot write an element twice"),
            (torch.empty_strided(dims, strides, device="cuda", dtype=torch.float16), "4-byte elements"),
        ):
            vp[reductions[-1]] = bad
            with pytest.raises(ValueError, match=message):
                compiled(vp, stream=stream.cuda_stream, workspace=workspace)
            stream.synchronize()
            assert all((raw == -12345).all() for raw, _ in guards)
        vp[reductions[-1]] = valid
    # Repeat with explicit stream/workspace: every call must reseed each output,
    # including the empty group's identity, without touching stride padding.
    for iteration in range(2):
        if products and iteration == 1:
            token_ref[0, [1, 100], 0] = 0
            if block_scale:
                token.view(torch.uint8)[0, [1, 100], 0] = 0
            ref = _ref_f32(token_ref, weight_ref, offsets, S, N, E)
            stream.wait_stream(torch.cuda.current_stream())
        compiled(vp, stream=stream.cuda_stream, workspace=workspace)
        stream.synchronize()
        if not reduction_only:
            torch.testing.assert_close(vp[base][0], ref, atol=0, rtol=0)
        for red, mode in zip(reductions, modes):
            red_ref = (ref * 2 if axis == "feature" and not products else ref).to(red_torch_dt)
            if axis.startswith("group"):
                expected = _group_reduction_ref(red_ref, offsets, mode, dims, red_torch_dt)
            else:
                expected = _reduction_ref(red_ref[None], mode, _reduction_dims(dims, (1, S, N)))
            approximate = avg
            torch.testing.assert_close(
                vp[red], expected.to(red_torch_dt), atol=1e-4 if approximate else 0, rtol=1e-4 if approximate else 0, msg=lambda message: f"{mode}: {message}"
            )
        for raw, untouched in guards:
            assert (raw[untouched] == -12345).all()


@requires_sm100
@pytest.mark.parametrize("axis", ["scalar", "feature", "token", "token_tma", "group", "group_feature"])
def test_moe_swap_ab_reductions_fp32(axis):
    _run_moe_swap_ab_reductions(axis)


@requires_sm100
@pytest.mark.parametrize("axis", ["scalar", "feature", "token", "token_tma", "group", "group_feature", "group_token"])
def test_moe_swap_ab_avg_fp32(axis):
    _run_moe_swap_ab_reductions(axis, reduction_kind="avg")


@requires_sm100
@pytest.mark.parametrize("axis", ["scalar", "feature", "token", "token_tma", "group", "group_feature", "group_token"])
@pytest.mark.parametrize("kind", ["products", "int32"])
def test_moe_swap_ab_remaining_reductions(axis, kind):
    _run_moe_swap_ab_reductions(axis, reduction_kind=kind)


@requires_sm100
@pytest.mark.parametrize("block_scale", [False, True])
def test_moe_product_reductions_fp32(block_scale):
    _run_moe_swap_ab_reductions("feature", block_scale=block_scale, reduction_kind="products", swap=False)


@requires_sm100
@pytest.mark.parametrize("mode", [cudnn.reduction_mode.ADD, cudnn.reduction_mode.AVG], ids=["add", "avg"])
def test_moe_swap_ab_reduction_runtime_token_tail(mode):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler as C

    E, S, N, K = 2, 192, 136, 128
    graph = _build_graph(E, S, N, K, num_groups=4, output_dt=cudnn.data_type.FLOAT, reduction_mode=mode, reduction_dims=(1, 1, 1))
    _, binding = analyze_with_binding(graph)
    binding.outputs[0].set_stride([S * N, 1, S])
    binding.first_token_offset.set_alignment_value(8)
    cfg = replace(by_name("CONFIG_sm100_128x64x128_128x64x32_cluster1x1_1ctamma"), swap_ab=True)
    compiled = C.jit_from_cudnn_graph(graph, config=cfg)
    assert compiled.store_modes == ("tma", "stg")
    weight = torch.ones((E, N, K), device="cuda", dtype=torch.bfloat16)
    red = torch.empty((1, 1, 1), device="cuda")
    # The declared S divides the 32-column TMA chunk; a legal runtime S need
    # only divide the compiled 8-column STG/alignment contract.
    for runtime_s in (192, 200):
        offsets = torch.tensor([0, 32, 32, 96, runtime_s], device="cuda", dtype=torch.int32)
        token = torch.ones((1, runtime_s, K), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((1, N, runtime_s), device="cuda").transpose(1, 2)
        compiled(_vp_moe(compiled, token, weight, offsets, [out, red]))
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.full_like(out, K), atol=0, rtol=0)
        expected = K if mode == cudnn.reduction_mode.AVG else runtime_s * N * K
        torch.testing.assert_close(red, torch.full_like(red, expected), atol=1e-4, rtol=1e-5)


@requires_sm120
@pytest.mark.parametrize("align", [1, 8], ids=["align1", "align8"])
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
def test_moe_reductions_skip_nan_sm120(swap_ab, align):
    """AMAX, MAX and MIN skip NaN elements in both SM120 MoE orientations, as the
    native cuDNN engines do. ``fusion_ir.swap_ab`` transposes each reduction, so a
    per-token or per-feature reduction moves between per-element atomics and
    per-chunk folds with the orientation; the swap-AB plan's chunks are as many
    tokens wide as the declared ``first_token_offset`` alignment (1 or 8 here). The
    scalar and per-expert ones fold through register partials. The NaN token used
    to make every per-feature AMAX NaN on the normal plan and on the swap-AB plan at
    alignment 1, but none on the swap-AB plan at alignment 8."""
    from cudnn.gemm.frost.recipe import REDUCTION_INIT_VALUE

    E, S, N, K = 2, 64, 64, 64
    starts = [0, 24, S]
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tok = g.tensor(name="token", dim=[1, S, K], stride=[S * K, K, 1], data_type=cudnn.data_type.BFLOAT16)
    w = g.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.BFLOAT16)
    fto = g.tensor(name="first_token_offset", dim=[E + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
    fto.set_alignment_value(align)
    C = g.moe_grouped_matmul(tok, w, fto, mode=cudnn.moe_grouped_matmul_mode.NONE, compute_data_type=cudnn.data_type.FLOAT, name="moe")
    reds = []
    for src_name, src in (("c", C), ("neg", g.neg(input=C, name="neg"))):
        for mode in ("amax", "max", "min"):
            for dims in ((1, 1, 1), (1, S, 1), (1, 1, N), (E, 1, 1)):
                kw = {"group_offset": fto} if dims[0] == E else {}
                r = g.reduction(input=src, mode=getattr(cudnn.reduction_mode, mode.upper()), name=f"{src_name}_{mode}_{'x'.join(map(str, dims))}", **kw)
                r.set_dim(list(dims)).set_stride([dims[1] * dims[2], dims[2], 1]).set_output(True).set_data_type(cudnn.data_type.FLOAT)
                reds.append((src_name, mode, dims, r))
    compiled = _plan(g, config=by_name(_SM120_CFG), swap_ab=swap_ab)

    torch.manual_seed(0)
    token = torch.randint(-3, 4, (1, S, K), device="cuda").to(torch.bfloat16)
    weight = torch.randint(-3, 4, (E, N, K), device="cuda").to(torch.bfloat16)
    token[0, 5, 3] = float("nan")  # token 5 (expert 0) is NaN in every feature
    weight[1, 9, 3] = float("nan")  # feature 9 is NaN for every token of expert 1
    offsets = torch.tensor(starts, dtype=torch.int32, device="cuda")
    outs = [torch.full(dims, 12345.0, device="cuda") for _s, _m, dims, _r in reds]
    compiled({tok: token, w: weight.transpose(1, 2), fto: offsets, **{r: out for (_s, _m, _d, r), out in zip(reds, outs)}})
    torch.cuda.synchronize()

    c = _ref_f32(token, weight, offsets, S, N, E)
    bad = []
    for (src_name, mode, dims, _r), out in zip(reds, outs):
        x = c if src_name == "c" else -c
        x = torch.where(torch.isnan(x), REDUCTION_INIT_VALUE["fp32"][mode], x)  # a NaN element contributes nothing
        x = x.abs() if mode == "amax" else x
        fold = torch.amin if mode == "min" else torch.amax
        if dims[0] == E:
            want = torch.stack([fold(x[starts[e] : starts[e + 1]]) for e in range(E)])
        else:
            want = fold(x, dim=tuple(i for i, extent in enumerate(dims[1:]) if extent == 1))
        want = want.reshape(dims)
        if not torch.equal(out, want):
            bad.append(f"{src_name} {mode} {dims}: {int(torch.isnan(out).sum())} NaN cells, {int((~torch.isnan(out) & (out != want)).sum())} other mismatches")
    assert not bad, "\n".join(bad)


@requires_sm100
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("axis", ["scalar", "feature", "token"])
def test_moe_avg_fp32(grouped, axis):
    _run_moe_reduction(
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        1,
        cudnn.reduction_mode.AVG,
        [6 if grouped else 1, 173 if axis == "token" else 1, 136 if axis == "feature" else 1],
        E=2,
        N=136,
        group_sizes=[3, 0, 96, 52, 22, 0],
        group_reduction=grouped,
        integer_inputs=True,
    )


def _check_moe_avg_divides_by_used_rows(compiler, config_name, block_scale, swap, gather):
    """An ungrouped AVG over the token axis averages the rows the groups cover,
    first_token_offset[G], not the routed capacity (Token.shape[1], or
    len(token_index) under GATHER): trailing routed rows are unused, and ADD/MAX and
    the grouped AVG already leave them out. The scalar AVG flushes per-CTA partials,
    the per-feature AVG adds per chunk."""
    from cudnn.gemm.frost.fusion_ir import segmented_row_scale_capacity_rows
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from moe_block_scale_test_utils import _build_graph as build_bs

    E, S, N, K, G = 2, 192, 128, 128, 4
    rows = 64 if gather else S  # token rows; under GATHER, S is the routed capacity len(token_index)
    F = cudnn.data_type.FLOAT
    if block_scale:
        graph = build_bs(E, rows, N, K, G, combo="nvfp4", output_dt=F, offset_multiple=8, gather_rows=S if gather else None)
        _, binding = analyze_with_binding(graph)
        token_t, weight_t, fto_t, out_t = binding.a_operands[0], binding.b_operands[0], binding.first_token_offset, binding.outputs[0]
        index_t = binding.token_index
    else:
        graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=F, compute_data_type=F)
        token_t = graph.tensor(name="token", dim=[1, rows, K], stride=[rows * K, K, 1], data_type=cudnn.data_type.BFLOAT16)
        weight_t = graph.tensor(name="weight", dim=[E, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.BFLOAT16)
        fto_t = graph.tensor(name="first_token_offset", dim=[G + 1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.INT32)
        fto_t.set_alignment_value(8)
        routing = {"mode": cudnn.moe_grouped_matmul_mode.NONE}
        if gather:
            index_t = graph.tensor(name="token_index", dim=[1, S, 1], stride=[S, 1, 1], data_type=cudnn.data_type.INT32)
            routing = {"mode": cudnn.moe_grouped_matmul_mode.GATHER, "token_index": index_t}
        out_t = graph.moe_grouped_matmul(token_t, weight_t, fto_t, compute_data_type=F, name="moe", **routing)
        out_t.set_output(True).set_data_type(F)
    reductions = []
    for name, dims in (("avg_scalar", (1, 1, 1)), ("avg_feature", (1, 1, N))):
        red = graph.reduction(input=out_t, mode=cudnn.reduction_mode.AVG, name=name, compute_data_type=F)
        red.set_dim(list(dims)).set_stride([dims[1] * dims[2], dims[2], 1]).set_data_type(F).set_output(True)
        reductions.append(red)
    compiled = compiler.jit_from_cudnn_graph(graph, config=replace(by_name(config_name), swap_ab=swap))

    # Exact integer products that do not cancel across features: out[s, n] = K * x[s] * w[g % E, n].
    x = (torch.arange(rows, device="cuda") % 3 + 1).float()
    signs = torch.where(torch.arange(N, device="cuda") % 3 == 0, -1.0, 1.0)
    w = torch.arange(1, E + 1, device="cuda").float()[:, None] * signs
    vp = {}
    if block_scale:
        codes = torch.tensor([0, 2, 4, 5], device="cuda", dtype=torch.uint8)  # E2M1 codes of 0, 1, 2, 3
        vp[token_t] = (codes[x.long()] * 17).view(1, rows, 1).expand(1, rows, K // 2).contiguous().view(torch.float4_e2m1fn_x2)
        w_codes = codes[w.abs().long()] + (w < 0).to(torch.uint8) * 8
        vp[weight_t] = (w_codes * 17)[:, :, None].expand(E, N, K // 2).contiguous().view(torch.float4_e2m1fn_x2)
        if gather:
            vp[binding.sfa_operands[0]] = torch.ones((1, rows, 16), device="cuda").to(torch.float8_e4m3fn)[:, :, : K // 16]
        else:
            vp[binding.sfa_operands[0]] = torch.ones((1, segmented_row_scale_capacity_rows(S, G), K // 16), device="cuda").to(torch.float8_e4m3fn)
        vp[binding.sfb_operands[0]] = torch.ones((E, N, K // 16), device="cuda").to(torch.float8_e4m3fn)
    else:
        vp[token_t] = x.view(1, rows, 1).expand(1, rows, K).to(torch.bfloat16).contiguous()
        vp[weight_t] = w[:, :, None].expand(E, N, K).to(torch.bfloat16).contiguous()
    routed = x
    if gather:
        index = (torch.arange(S, device="cuda") * 5 % rows).to(torch.int32)
        vp[index_t] = index.view(1, S, 1)
        routed = x[index.long()]
    out = torch.empty((1, S, N), device="cuda")
    vp[out_t] = out
    avg_scalar = torch.empty((1, 1, 1), device="cuda")
    avg_feature = torch.empty((1, 1, N), device="cuda")
    vp.update(zip(reductions, (avg_scalar, avg_feature)))
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    # One plan, several routings: below capacity, far below it, at capacity, and empty
    # (nothing to average: the AVG outputs keep their zero seed instead of 0 * inf).
    for starts in ([0, 32, 32, 96, 160], [0, 8, 8, 16, 24], [0, 32, 32, 96, S], [0] * (G + 1)):
        vp[fto_t] = torch.tensor(starts, device="cuda", dtype=torch.int32)
        for buf in (out, avg_scalar, avg_feature):
            buf.fill_(-12345.0)
        compiled(vp, workspace=workspace)
        torch.cuda.synchronize()
        used = starts[-1]
        ref = torch.zeros((S, N), device="cuda")
        for g in range(G):
            ref[starts[g] : starts[g + 1]] = K * routed[starts[g] : starts[g + 1], None] * w[g % E]
        torch.testing.assert_close(out[0, :used], ref[:used], atol=0, rtol=0)
        expected_scalar = ref[:used].mean() if used else torch.zeros((), device="cuda")
        expected_feature = ref[:used].mean(0) if used else torch.zeros(N, device="cuda")
        torch.testing.assert_close(avg_scalar, expected_scalar.view(1, 1, 1), atol=1e-3, rtol=1e-5, msg=lambda m: f"scalar AVG, offsets {starts}: {m}")
        torch.testing.assert_close(avg_feature, expected_feature.view(1, 1, N), atol=1e-3, rtol=1e-5, msg=lambda m: f"per-feature AVG, offsets {starts}: {m}")


@requires_sm120
@pytest.mark.parametrize(
    "block_scale,swap,gather",
    [(False, False, False), (False, True, False), (False, False, True), (True, False, False), (True, True, False)],
    ids=["plain", "plain_swap_ab", "plain_gather", "block_scale", "block_scale_swap_ab"],
)
def test_moe_avg_divides_by_used_rows_sm120(block_scale, swap, gather):
    from cudnn.gemm.frost.sm120 import compiler as C120

    _check_moe_avg_divides_by_used_rows(C120, "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2", block_scale, swap, gather)


@requires_sm100
@pytest.mark.parametrize(
    "block_scale,swap,gather",
    [
        (False, False, False),
        (False, True, False),
        (False, False, True),
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
    ids=[
        "plain",
        "plain_swap_ab",
        "plain_gather",
        "plain_gather_swap_ab",
        "block_scale",
        "block_scale_swap_ab",
        "block_scale_gather",
        "block_scale_gather_swap_ab",
    ],
)
def test_moe_avg_divides_by_used_rows_sm100(block_scale, swap, gather):
    from cudnn.gemm.frost.sm100 import compiler as C100

    _check_moe_avg_divides_by_used_rows(C100, "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma", block_scale, swap, gather)


def test_moe_reduction_initialization_validates_all_outputs_before_writing():
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding
    from cudnn.gemm.frost.sm100 import compiler

    graph = _build_graph(2, 128, 128, 128, reduction_mode=cudnn.reduction_mode.ADD, reduction_dims=(1, 1, 128))
    _, binding = analyze_with_binding(graph)
    source = binding.outputs[0].set_output(False)
    last = graph.reduction(input=source, mode=cudnn.reduction_mode.MAX)
    last.set_dim([1, 1, 128]).set_stride([256, 256, 2]).set_data_type(cudnn.data_type.FLOAT).set_output(True)
    chain = analyze(graph)
    first = torch.full((1, 1, 128), -12345.0, device="cuda")
    last_raw = torch.full((256,), -12345.0, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for bad in (last_raw.as_strided((1, 1, 128), (0, 0, 0)), torch.empty((1, 1, 128), device="cuda", dtype=torch.float16)):
        with pytest.raises(ValueError, match="cannot write an element twice|4-byte elements"):
            compiler._initialize_reduction_outputs(chain, [first, bad], stream.cuda_stream)
        stream.synchronize()
        assert (first == -12345).all()
        assert (last_raw == -12345).all()
    compiler._initialize_reduction_outputs(chain, [first, last_raw.as_strided((1, 1, 128), (256, 256, 2))], stream.cuda_stream)
    stream.synchronize()
    assert (first == 0).all()
    assert torch.isneginf(last_raw[::2]).all()
    assert (last_raw[1::2] == -12345).all()


def _recorded_moe_plan(family, block_scale, multi, reduction, swap=False, *, rows=128, n=128, k=128, combo="nvfp4"):
    """Build a launch recorder for MoE runtime validation; ``rows``, ``n`` and ``k`` size the call's buffers."""
    import importlib
    from pathlib import Path
    from dataclasses import replace
    from cudnn.gemm.frost.fusion_ir import FusionOp, swap_ab
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding, swap_ab_binding

    if block_scale:
        from moe_block_scale_test_utils import _build_graph as bs_graph

        graph = bs_graph(2, 128, 128, 128, 2, combo)
    else:
        graph = _build_graph(2, 128, 128, 128, num_groups=2)
    _, original = analyze_with_binding(graph)
    if reduction:
        source = original.outputs[0].set_output(False)
        graph.reduction(input=source, mode=cudnn.reduction_mode.ADD).set_dim([1, 1, 1]).set_stride([1, 1, 1]).set_data_type(cudnn.data_type.FLOAT).set_output(
            True
        )
    chain, binding = analyze_with_binding(graph)
    if multi:
        old = binding.b_operands[0]
        second = graph.tensor(name="weight2", dim=list(old.get_dim()), stride=list(old.get_stride()), data_type=old.get_data_type())
        binding = replace(binding, b_operands=[old, second])
        if block_scale:
            sf = binding.sfb_operands[0]
            second_sf = graph.tensor(
                name="sf2", dim=list(sf.get_dim()), stride=list(sf.get_stride()), data_type=sf.get_data_type(), reordering_type=cudnn.tensor_reordering.F8_128x4
            )
            binding = replace(binding, sfb_operands=[sf, second_sf])
        chain = replace(
            chain,
            num_b_operands=2,
            gemm_operands=[(0, 0), (0, 1)],
            ops=[FusionOp("add", parent_idx=-1, parent_idx_b=-2)],
            output_specs=[replace(spec, source_ref=0) for spec in chain.output_specs],
            reductions=[replace(red, source_ref=0) for red in chain.reductions],
        )
    storage_k = k // 2 if block_scale and combo != "mxfp8" else k
    dtype = torch.uint8 if block_scale else torch.bfloat16
    vp = {t: torch.ones((1, rows, storage_k), device="cuda", dtype=dtype) for t in binding.a_operands}
    vp.update({t: torch.ones((2, n, storage_k), device="cuda", dtype=dtype) for t in binding.b_operands})
    vp.update({t: torch.ones((1, 1, 8192), device="cuda", dtype=torch.uint8) for t in binding.sfa_operands})
    vp.update({t: torch.ones((2, 1, 8192), device="cuda", dtype=torch.uint8) for t in binding.sfb_operands})
    vp[binding.first_token_offset] = torch.tensor([0, min(64, rows), rows], device="cuda", dtype=torch.int32)
    output = torch.full((1, 1, 1) if reduction else (1, rows, n), 17.0, device="cuda", dtype=torch.float32 if reduction else torch.bfloat16)
    vp[binding.outputs[0]] = output
    if swap:
        chain, binding = swap_ab(chain), swap_ab_binding(binding)
    compiler = importlib.import_module(f"cudnn.gemm.frost.{family}.compiler")
    cfg = replace(
        by_name("CONFIG_sm100_128x128x64_128x128x32_cluster1x1_1ctamma" if family == "sm100" else "CONFIG_sm120_64x64x64_16x16x32_cluster1x1_warps2x4"),
        swap_ab=swap,
    )
    calls = []
    cls = compiler.CompiledMoeBlockScaleGemm if block_scale else compiler.CompiledMoeGemm
    compiled = cls(
        chain=chain, config=cfg, generated_path=Path("unused"), _launchable=lambda *args, **kwargs: calls.append(args), binding=binding, vec_bytes_epi=32
    )
    return compiled, vp, output, calls, original.b_operands[0] if not multi else second


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("block_scale", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_moe_rejects_mismatched_k_before_launch(family, block_scale, multi, swap):
    """Validate every operand's logical K before launch."""
    compiled, vp, _, calls, weight = _recorded_moe_plan(family, block_scale, multi, False, swap)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    compiled(vp, workspace=workspace)
    assert len(calls) == 1
    calls.clear()
    good = vp[weight]
    bad = torch.empty((*good.shape[:2], good.shape[2] // 2), device="cuda", dtype=good.dtype)
    with pytest.raises(ValueError, match=r"K|\[E,N,K\]|\[1,S,K\]"):
        compiled({**vp, weight: bad}, workspace=workspace)
    assert calls == []


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("block_scale", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("scratch", ["missing", "short"])
def test_moe_workspace_failure_preserves_reduction_outputs(family, block_scale, multi, swap, scratch):
    """Reject invalid scratch before initializing reduction outputs."""
    compiled, vp, output, calls, _ = _recorded_moe_plan(family, block_scale, multi, True, swap)
    workspace = None if scratch == "missing" else torch.empty(compiled.workspace_bytes - 1, device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="workspace|requires"):
        compiled(vp, workspace=workspace)
    assert calls == []
    torch.testing.assert_close(output, torch.full_like(output, 17.0), atol=0, rtol=0)


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize("block_scale", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_moe_operand_rejections_name_graph_roles(family, block_scale, swap):
    """Name a misaligned or missing operand by its graph role; swap-AB puts the weight in kernel A."""
    from gemm_test_utils import graph_binding

    compiled, vp, _, calls, _ = _recorded_moe_plan(family, block_scale, False, False, swap)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    bd = graph_binding(compiled)
    roles = [("token", bd.a_operands[0]), ("weight", bd.b_operands[0])]
    if block_scale:
        roles += [("token SF", bd.sfa_operands[0]), ("weight SF", bd.sfb_operands[0])]
    for role, tensor in roles:
        good = vp[tensor]
        storage = torch.empty(good.numel() * good.element_size() + 8, device="cuda", dtype=torch.uint8)
        misaligned = storage[8:].view(good.dtype).view(good.shape)
        with pytest.raises(ValueError, match=f"requirement: {role}: alignment 8B < required 16B"):
            compiled({**vp, tensor: misaligned}, workspace=workspace)
        # str(KeyError) quotes its message; the closing quote pins the exact role.
        with pytest.raises(KeyError, match=f"missing a buffer for {role}'"):
            compiled({key: buf for key, buf in vp.items() if key is not tensor}, workspace=workspace)
    assert calls == []


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("block_scale", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("empty", ["rows", "n"])
def test_sm120_moe_empty_call_seeds_and_skips_the_launch(block_scale, multi, swap, empty):
    """No routed rows (an expert-parallel rank that received none) or no output
    features leave nothing to compute. The template host would encode a TMA
    descriptor with a zero extent, which the DSL answers with abort(), so the
    launch is skipped; the seeded reduction identity is the whole result."""
    compiled, vp, output, calls, _ = _recorded_moe_plan("sm120", block_scale, multi, True, swap, **{empty: 0})
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    compiled(vp, workspace=workspace)
    torch.cuda.synchronize()
    assert calls == []
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("combo,k", [("bf16", 0), ("nvfp4", 0), ("mxfp8", 16)])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_sm120_moe_unencodable_k_is_refused_before_anything_is_written(combo, k, multi, swap):
    """K = 0, or an MXFP8 K below one 32-element scale block (its scale-factor K
    extent rounds down to 0), still has outputs to write but no K extent a TMA
    descriptor can encode: refuse the call before the reduction seed.

    K = 16 also ends inside a scale block, and checks of the scale factors may
    refuse it first, each in its own words, so that case checks the refusal
    (ValueError, no launch, nothing written) and not the message."""
    compiled, vp, output, calls, _ = _recorded_moe_plan("sm120", combo != "bf16", multi, True, swap, k=k, combo=combo)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match="K=0 is a zero K extent" if k == 0 else None):
        compiled(vp, workspace=workspace)
    torch.cuda.synchronize()
    assert calls == []
    torch.testing.assert_close(output, torch.full_like(output, 17.0), atol=0, rtol=0)


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("swap", [False, True])
def test_sm120_moe_gather_from_an_empty_token_buffer_is_refused(swap):
    """GATHER reads every routed row from the token buffer; an empty one leaves the
    source descriptor a zero row extent, so the call is refused, not launched."""
    from cudnn.gemm.frost.fusion_ir import swap_ab
    from cudnn.gemm.frost.graph_analyzer import swap_ab_binding
    from cudnn.gemm.frost.sm120 import compiler as C120

    g, x, weights, offsets, indices, y = _build_gather_graph()
    chain, binding = analyze_with_binding(g)
    if swap:
        chain, binding = swap_ab(chain), swap_ab_binding(binding)
    calls = []
    compiled = C120.CompiledMoeGemm(
        chain=chain,
        config=replace(by_name(_SM120_CFG), swap_ab=swap),
        generated_path=pathlib.Path("unused"),
        _launchable=lambda *args, **kwargs: calls.append(args),
        binding=binding,
        vec_bytes_epi=32,
    )
    out = torch.full((1, 257, 96), 17.0, device="cuda", dtype=torch.bfloat16)
    vp = {
        offsets: torch.tensor([0, 65, 65, 68, 197, 198, 257], device="cuda", dtype=torch.int32).view(7, 1, 1),
        indices: torch.zeros((1, 257, 1), device="cuda", dtype=torch.int32),
        y: out,
        weights[0]: torch.ones((3, 96, 96), device="cuda", dtype=torch.bfloat16),
    }
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    compiled({**vp, x: torch.ones((1, 137, 96), device="cuda", dtype=torch.bfloat16)}, workspace=workspace)
    assert len(calls) == 1
    calls.clear()
    with pytest.raises(ValueError, match="token buffer that has none"):
        compiled({**vp, x: torch.ones((1, 0, 96), device="cuda", dtype=torch.bfloat16)}, workspace=workspace)
    assert calls == []
    assert torch.all(out == 17.0)


@pytest.mark.parametrize("family", ["sm100", "sm120"])
@requires_sm100
def test_moe_materializes_raw_and_pointwise_outputs(family):
    """Write both raw and pointwise MoE materializations."""
    import importlib
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding

    graph = _build_graph(2, 128, 128, 128, num_groups=4)
    _, binding = analyze_with_binding(graph)
    raw = binding.outputs[0].set_data_type(cudnn.data_type.FLOAT)
    relu = graph.relu(input=raw).set_data_type(cudnn.data_type.BFLOAT16).set_output(True)
    chain, binding = analyze_with_binding(graph)
    assert binding.outputs == [raw, relu]
    assert len(chain.output_specs) == 2
    compiler = importlib.import_module(f"cudnn.gemm.frost.{family}.compiler")
    cfg = by_name("CONFIG_sm100_128x128x64_128x128x32_cluster1x1_1ctamma" if family == "sm100" else "CONFIG_sm120_64x64x64_16x16x32_cluster1x1_warps2x4")
    compiled = compiler.jit_from_cudnn_graph(graph, cfg)
    a = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
    a[:, :, 0] = torch.arange(128, device="cuda") - 64
    b = torch.zeros((2, 128, 128), device="cuda", dtype=torch.bfloat16)
    b[0, :, 0], b[1, :, 0] = 1, 2
    offsets = torch.tensor([0, 0, 64, 128, 128], device="cuda", dtype=torch.int32)
    first = torch.full((1, 128, 128), float("nan"), device="cuda")
    second = torch.full_like(first, float("nan"), dtype=torch.bfloat16)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    compiled({binding.a_operands[0]: a, binding.b_operands[0]: b, binding.first_token_offset: offsets, raw: first, relu: second}, workspace=workspace)
    expected = a[:, :, :1].float().expand_as(first).clone()
    expected[:, :64] *= 2
    torch.testing.assert_close(first, expected, atol=0, rtol=0)
    torch.testing.assert_close(second, expected.relu().to(torch.bfloat16), atol=0, rtol=0)
