# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block-scaled matmul (FP4/FP8 + per-block scale factors): analyzer
pattern-match unit tests (no GPU) + end-to-end numerics vs a torch reference.

Covers both template families: sm100 (K=32B MMA) and sm103 (fp4 K=48B UTCOMMA,
K-tile 384 B) — the sm103 sections are at the end of the file."""

from __future__ import annotations

import re

import cudnn
import cudnn.gemm.frost  # noqa: F401  (installs recorder)
import dataclasses

import pytest
import torch

from gemm_test_utils import (
    _SM,
    requires_sm100,
    requires_sm107,
    requires_sm120,
    Plan as _plan,
    vp_bs as _vp_bs,
    kw as _kw,
    E2M1 as _E2M1,
    ceil_div as _ceil_div,
    to_blocked as _to_blocked,
    unpack_fp4 as _unpack_fp4,
    rand_e8m0 as _rand_e8m0,
    rand_e5m3 as _rand_e5m3,
    e5m3_to_float as _e5m3_to_float,
    block_quant_ref as _block_quant_ref,
    reduction_ref as _reduction_ref,
    assert_block_scale_reduction_close as _assert_block_scale_reduction_close,
    plan_as_sm100,
)

from cudnn.gemm.frost import compiler as C

# The two arch trees by name: their tile-constant renderers exist only in their own tree.
from cudnn.gemm.frost.sm100 import compiler as C100
from cudnn.gemm.frost.sm120 import compiler as C120
from cudnn.gemm.frost.dtypes import DTYPE_FROM_CUDNN as _DTYPE_FROM_CUDNN
from cudnn.gemm.frost.compiler import jit_from_cudnn_graph
from cudnn.gemm.frost.graph_analyzer import analyze, analyze_with_binding
from cudnn.gemm.frost.kernel_registry import GraphType, TEMPLATES, select_template
from cudnn.gemm.frost.tile_config import (
    CATALOG,
    ConfigSm100,
    ConfigSm103,
    TileConfig,
    by_name,
    validate_block_scale_config,
    validate_block_scale_config_sm100,
    validate_block_scale_config_sm120,
)

pytestmark = pytest.mark.L0


# Helpers


def _build_nvfp4_graph(
    M,
    N,
    K,
    block_size=16,
    sf_dt=cudnn.data_type.FP8_E4M3,
    a_dt=cudnn.data_type.FP4_E2M1,
    b_dt=None,
    a_major="k",
    b_major="k",
    reorder=True,
    out_major="n",
    negative_scale=(False, False),
):
    sf_k = K // block_size
    sf_m, sf_n = M, N
    if reorder:
        # F8_128x4 descriptors include the padding in the reordered SF buffers.
        sf_m, sf_n = _ceil_div(M, 128) * 128, _ceil_div(N, 128) * 128
        sf_k = _ceil_div(sf_k, 4) * 4
    b_dt = b_dt if b_dt is not None else a_dt
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    # A: K-major (stride[-1]=1) or M-major (stride[-2]=1).
    a_stride = [M * K, K, 1] if a_major == "k" else [M * K, 1, M]
    # B logical (K, N): K-major (stride[-2]=1) or N-major.
    b_stride = [K * N, 1, K] if b_major == "k" else [K * N, N, 1]
    A = g.tensor(name="A", dim=[1, M, K], stride=a_stride, data_type=a_dt)
    B = g.tensor(name="B", dim=[1, K, N], stride=b_stride, data_type=b_dt)
    sf_kw = dict(reordering_type=cudnn.tensor_reordering.F8_128x4) if reorder else {}
    SFA = g.tensor(
        name="SFA",
        dim=[1, sf_m, sf_k],
        stride=[sf_m * sf_k, sf_k, 1],
        data_type=sf_dt,
        **sf_kw,
    )
    SFB = g.tensor(
        name="SFB",
        dim=[1, sf_k, sf_n],
        stride=[sf_k * sf_n, 1, sf_k],
        data_type=sf_dt,
        **sf_kw,
    )
    # ``negative_scale`` = (A side, B side); None leaves is_negative_scale unset.
    Ad = g.block_scale_dequantize(input=A, descale=SFA, block_size=[1, block_size], is_negative_scale=negative_scale[0] or None)
    Bd = g.block_scale_dequantize(input=B, descale=SFB, block_size=[block_size, 1], is_negative_scale=negative_scale[1] or None)
    C = g.matmul(A=Ad, B=Bd, name="mm")
    if out_major == "m":
        C.set_stride([M * N, 1, M])
    C.set_output(True).set_data_type(cudnn.data_type.HALF)
    return g


def _build_one_sided_block_scale_graph(*, fake_a, raw_dt, scaled_dt, sf_dt, block_size):
    """Dense GEMM with one real block_scale_dequantize and one raw FP8 side."""
    M = N = 256
    K = 512
    sf_k = K // block_size
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(name="A", dim=[1, M, K], stride=[M * K, K, 1], data_type=raw_dt if fake_a else scaled_dt)
    B = g.tensor(name="B", dim=[1, K, N], stride=[K * N, 1, K], data_type=scaled_dt if fake_a else raw_dt)
    sf_kw = dict(reordering_type=cudnn.tensor_reordering.F8_128x4)
    if fake_a:
        SF = g.tensor(name="SFB", dim=[1, sf_k, N], stride=[sf_k * N, 1, sf_k], data_type=sf_dt, **sf_kw)
        lhs = A
        rhs = g.block_scale_dequantize(input=B, descale=SF, block_size=[block_size, 1])
    else:
        SF = g.tensor(name="SFA", dim=[1, M, sf_k], stride=[M * sf_k, sf_k, 1], data_type=sf_dt, **sf_kw)
        lhs = g.block_scale_dequantize(input=A, descale=SF, block_size=[1, block_size])
        rhs = B
    C = g.matmul(A=lhs, B=rhs, name="mm")
    C.set_output(True).set_data_type(cudnn.data_type.HALF)
    return g, A, B, SF, C


@pytest.mark.cpu_only_test
def test_block_scale_matmul_rejects_virtual_quantizer_outputs():
    """The GEMM consumes explicit packed inputs; it never hides a producer."""
    m = n = k = 128
    sf_k = k // 16
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    x = g.tensor(dim=[1, m, k], stride=[m * k, k, 1], data_type=cudnn.data_type.BFLOAT16)
    packed, scales = g.block_scale_quantize(input=x, block_size=16, axis=-1)
    packed.set_dim([1, m, k]).set_stride([m * k, k, 1]).set_data_type(cudnn.data_type.FP4_E2M1)
    scales.set_dim([1, m, sf_k]).set_stride([m * sf_k, sf_k, 1]).set_data_type(cudnn.data_type.FP8_E4M3).set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    weight = g.tensor(dim=[1, k, n], stride=[k * n, 1, k], data_type=cudnn.data_type.FP4_E2M1)
    weight_scales = g.tensor(
        dim=[1, sf_k, n],
        stride=[sf_k * n, 1, sf_k],
        data_type=cudnn.data_type.FP8_E4M3,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    a = g.block_scale_dequantize(input=packed, descale=scales, block_size=[1, 16])
    b = g.block_scale_dequantize(input=weight, descale=weight_scales, block_size=[16, 1])
    g.matmul(A=a, B=b).set_output(True).set_data_type(cudnn.data_type.BFLOAT16)

    with pytest.raises(
        NotImplementedError,
        match=re.escape("call cudnn.ops.nvfp4_block_scale_quantize_forward explicitly"),
    ):
        analyze_with_binding(g)


@requires_sm100
@pytest.mark.L1
@pytest.mark.parametrize("k", [2048, 5376])
def test_explicit_nvfp4_quantizer_output_composes_with_frost_matmul(k):
    """The public materialized tensors are directly consumable by FROST."""
    m = n = 128
    graph = _build_nvfp4_graph(m, n, k)
    compiled = _plan(graph)

    torch.manual_seed(20260901)
    x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16)
    one = torch.ones((1, 1, 1), device="cuda", dtype=torch.float32)
    packed, activation_scales = cudnn.ops.nvfp4_block_scale_quantize_forward(x, one)

    # E2M1 code 2 is +1.0, so 0x22 represents two +1.0 values.
    weight_bytes = torch.full((1, n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
    weight = weight_bytes.view(torch.float4_e2m1fn_x2)
    logical_weight_scales = torch.ones((n, k // 16), device="cuda", dtype=torch.float8_e4m3fn)
    weight_scales = _to_blocked(logical_weight_scales).view(1, n, k // 16)
    output = torch.empty((1, m, n), device="cuda", dtype=torch.float16)

    compiled(_vp_bs(compiled, packed, weight, output, activation_scales, weight_scales))
    restored = cudnn.ops.nvfp4_block_scale_dequantize_forward(packed, activation_scales, one)
    torch.cuda.synchronize()

    expected_column = restored.float().sum(dim=-1, keepdim=True)
    expected = expected_column.expand(1, m, n).to(torch.float16)
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-1)


def _build_block_scale_reduction_graph(
    M,
    N,
    K,
    mode,
    red_dims,
    block_size=16,
    sf_dt=cudnn.data_type.FP8_E4M3,
    a_dt=cudnn.data_type.FP4_E2M1,
    red_stride=None,
    red_dtype=cudnn.data_type.FLOAT,
    red_compute_dtype=None,
):
    sf_k = K // block_size
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(
        name="A",
        dim=[1, M, K],
        stride=[M * K, K, 1],
        data_type=a_dt,
    )
    B = g.tensor(
        name="B",
        dim=[1, K, N],
        stride=[K * N, 1, K],
        data_type=a_dt,
    )
    SFA = g.tensor(
        name="SFA",
        dim=[1, M, sf_k],
        stride=[M * sf_k, sf_k, 1],
        data_type=sf_dt,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    SFB = g.tensor(
        name="SFB",
        dim=[1, sf_k, N],
        stride=[sf_k * N, 1, sf_k],
        data_type=sf_dt,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    Ad = g.block_scale_dequantize(input=A, descale=SFA, block_size=[1, block_size])
    Bd = g.block_scale_dequantize(input=B, descale=SFB, block_size=[block_size, 1])
    C = g.matmul(A=Ad, B=Bd, name="mm")
    C.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    red_kwargs = {}
    if red_compute_dtype is not None:
        red_kwargs["compute_data_type"] = red_compute_dtype
    R = g.reduction(input=C, mode=mode, name="red", **red_kwargs)
    if red_stride is None:
        red_stride = [red_dims[1] * red_dims[2], red_dims[2], 1]
    R.set_dim(red_dims).set_stride(red_stride)
    R.set_output(True).set_data_type(red_dtype)
    return g


def _build_block_scale_quant_graph(
    M,
    N,
    K,
    dequant_block_size=16,
    quant_block_size=32,
    sf_dt=cudnn.data_type.FP8_E8M0,
    a_dt=cudnn.data_type.FP8_E4M3,
    out_dt=cudnn.data_type.FP8_E4M3,
    scale_dt=cudnn.data_type.FP8_E8M0,
    scale_reorder=False,
    scale_dim=None,
    global_scale=False,
):
    sf_k = K // dequant_block_size
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(
        name="A",
        dim=[1, M, K],
        stride=[M * K, K, 1],
        data_type=a_dt,
    )
    B = g.tensor(
        name="B",
        dim=[1, K, N],
        stride=[K * N, 1, K],
        data_type=a_dt,
    )
    SFA = g.tensor(
        name="SFA",
        dim=[1, M, sf_k],
        stride=[M * sf_k, sf_k, 1],
        data_type=sf_dt,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    SFB = g.tensor(
        name="SFB",
        dim=[1, sf_k, N],
        stride=[sf_k * N, 1, sf_k],
        data_type=sf_dt,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    Ad = g.block_scale_dequantize(input=A, descale=SFA, block_size=[1, dequant_block_size])
    Bd = g.block_scale_dequantize(input=B, descale=SFB, block_size=[dequant_block_size, 1])
    C = g.matmul(A=Ad, B=Bd, name="mm")
    if global_scale:
        scale = g.tensor(
            name="global_scale",
            dim=[1, 1, 1],
            stride=[1, 1, 1],
            data_type=cudnn.data_type.FLOAT,
        )
        C = g.mul(a=C, b=scale, name="global_scale_mul")
    Q, QS = g.block_scale_quantize(input=C, block_size=quant_block_size, name="q")
    Q.set_output(True).set_data_type(out_dt)
    if scale_dim is not None:
        QS.set_dim(list(scale_dim)).set_stride([scale_dim[1] * scale_dim[2], scale_dim[2], 1])
    QS.set_output(True).set_data_type(scale_dt)
    if scale_reorder:
        QS.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    return g


# Compile-stage support gate: sm100_block_scale_matmul exact per-side cases

_DT_FP4, _DT_E4M3, _DT_E5M2, _DT_E8M0 = (
    cudnn.data_type.FP4_E2M1,
    cudnn.data_type.FP8_E4M3,
    cudnn.data_type.FP8_E5M2,
    cudnn.data_type.FP8_E8M0,
)
# (a_dt, sf_dt, b_dt, block_size) for the supported cases.
_SUPPORTED_BS_CASES = [
    (_DT_FP4, _DT_E4M3, _DT_FP4, 16),  # 1 nvfp4
    (_DT_FP4, _DT_E8M0, _DT_FP4, 32),  # 2 mxfp4
    (_DT_E4M3, _DT_E8M0, _DT_E4M3, 32),  # 3 mxfp8 e4m3×e4m3
    (_DT_E4M3, _DT_E8M0, _DT_E5M2, 32),  # 4 mxfp8 e4m3×e5m2
    (_DT_E5M2, _DT_E8M0, _DT_E4M3, 32),  # 5 mxfp8 e5m2×e4m3
    (_DT_E5M2, _DT_E8M0, _DT_E5M2, 32),  # 6 mxfp8 e5m2×e5m2
]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("a_dt,sf_dt,b_dt,bs", _SUPPORTED_BS_CASES)
def test_block_scale_matmul_gate_accepts_supported(a_dt, sf_dt, b_dt, bs):
    from cudnn.gemm.frost.compiler import _check_block_scale_supported

    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=bs, sf_dt=sf_dt, a_dt=a_dt, b_dt=b_dt))
    _check_block_scale_supported(chain, "sm100")


@pytest.mark.parametrize("a_dt,b_dt", [(_DT_FP4, _DT_E4M3), (_DT_FP4, _DT_E5M2), (_DT_E4M3, _DT_FP4), (_DT_E5M2, _DT_FP4)])
def test_block_scale_matmul_gate_accepts_mixed_mxfp8_mxfp4(a_dt, b_dt, monkeypatch):
    from cudnn.gemm.frost import compiler as C

    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=_DT_E8M0, a_dt=a_dt, b_dt=b_dt))
    C._check_block_scale_supported(chain, "sm100")
    assert chain.block_scale.mma_block_scale_kind == "MXF8F6F4"
    cfg32 = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")
    cfg64 = by_name(_SM107_128 + "_1ctamma")
    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    assert select_template(chain, cfg32).accepts(chain, cfg32) is None
    src32 = C._render_block_scale_tile_constants(cfg32, chain, select_template(chain, cfg32))
    assigned32 = dict(re.findall(r"^(\w+) = (.*)$", src32, re.M))
    assert assigned32["a_smem_dtype"] == ("cutlass.Uint8" if a_dt == _DT_FP4 else C.DTYPE_TO_CUTLASS[_DTYPE_FROM_CUDNN[a_dt]])
    assert assigned32["b_smem_dtype"] == ("cutlass.Uint8" if b_dt == _DT_FP4 else C.DTYPE_TO_CUTLASS[_DTYPE_FROM_CUDNN[b_dt]])
    assert "Float4E2M1FN_unpack" not in src32
    monkeypatch.setattr(C, "_current_arch", lambda: 107)
    assert select_template(chain, cfg64).accepts(chain, cfg64) is None
    src64 = C._render_block_scale_tile_constants(cfg64, chain, select_template(chain, cfg64))
    assigned64 = dict(re.findall(r"^(\w+) = (.*)$", src64, re.M))
    assert assigned64["a_smem_dtype"] == C.DTYPE_TO_CUTLASS[_DTYPE_FROM_CUDNN[a_dt]]
    assert assigned64["b_smem_dtype"] == C.DTYPE_TO_CUTLASS[_DTYPE_FROM_CUDNN[b_dt]]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fake_a", [True, False], ids=["raw_fp8_a", "raw_fp8_b"])
def test_one_sided_dequant_normalizes_to_existing_block_scale_case(fake_a):
    g, A, B, SF, C_out = _build_one_sided_block_scale_graph(
        fake_a=fake_a,
        raw_dt=_DT_E4M3,
        scaled_dt=_DT_E5M2,
        sf_dt=_DT_E8M0,
        block_size=32,
    )
    chain, binding = analyze_with_binding(g)
    bs = chain.block_scale
    assert bs is not None
    assert (bs.fake_dequant_a, bs.fake_dequant_b) == ((True, False) if fake_a else (False, True))
    assert (bs.block_size_a, bs.block_size_b) == ((1, 32), (32, 1))
    assert (bs.sf_dtype_a, bs.sf_dtype_b) == ("fp8_e8m0", "fp8_e8m0")
    assert (bs.sfa_reorder, bs.sfb_reorder) == ("F8_128x4", "F8_128x4")
    assert binding.a_operands == [A]
    assert binding.b_operands == [B]
    assert binding.sfa_operands == ([] if fake_a else [SF])
    assert binding.sfb_operands == ([SF] if fake_a else [])
    assert binding.outputs == [C_out]
    C._check_block_scale_supported(chain, "sm100")


@pytest.mark.cpu_only_test
def test_one_sided_dequant_does_not_expand_the_registry_cases():
    # Normalizing raw FP8 x NVFP4 creates a full per-side key, but that key is
    # intentionally absent from _BLOCK_SCALE_CASES.  The fake mark must not
    # bypass or broaden the existing support table.
    g, *_ = _build_one_sided_block_scale_graph(
        fake_a=True,
        raw_dt=_DT_E4M3,
        scaled_dt=_DT_FP4,
        sf_dt=_DT_E4M3,
        block_size=16,
    )
    chain = analyze(g)
    assert chain.block_scale.fake_dequant_a
    with pytest.raises(NotImplementedError, match="does not support this configuration"):
        C._check_block_scale_supported(chain, "sm100")


@requires_sm100
@pytest.mark.parametrize("fake_a", [True, False], ids=["raw_fp8_a", "raw_fp8_b"])
@pytest.mark.parametrize("scaled_kind", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize(
    "config_name",
    [
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma",
        pytest.param(
            "CONFIG_sm100_128x128x128_128x128x64_cluster1x1_1ctamma",
            marks=requires_sm107,
        ),
        pytest.param(
            "CONFIG_sm100_128x128x128_128x128x64_cluster2x1_2ctamma",
            marks=requires_sm107,
        ),
    ],
)
def test_one_sided_dequant_e2e(fake_a, scaled_kind, config_name):
    """The fake side consumes a persistent TMEM unity scale and no SF buffer."""
    dev = "cuda"
    torch.manual_seed(0)
    M = N = 256
    K = 512
    block_size = 32
    raw_dt = cudnn.data_type.FP8_E4M3
    scaled_dt = cudnn.data_type.FP8_E5M2 if scaled_kind == "mxfp8" else cudnn.data_type.FP4_E2M1
    g, A, B, SF, C_out = _build_one_sided_block_scale_graph(
        fake_a=fake_a,
        raw_dt=raw_dt,
        scaled_dt=scaled_dt,
        sf_dt=cudnn.data_type.FP8_E8M0,
        block_size=block_size,
    )
    compiled = _plan(g, config=by_name(config_name))
    raw_a = (torch.randn(1, M, K, device=dev) * 0.25).to(torch.float8_e4m3fn)
    raw_b = (torch.randn(1, N, K, device=dev) * 0.25).to(torch.float8_e4m3fn)
    if scaled_kind == "mxfp8":
        scaled_a = (torch.randn(1, M, K, device=dev) * 0.25).to(torch.float8_e5m2)
        scaled_b = (torch.randn(1, N, K, device=dev) * 0.25).to(torch.float8_e5m2)
        scaled_a_ref = scaled_a.float().view(M, K)
        scaled_b_ref = scaled_b.float().view(N, K)
    else:
        lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
        scaled_a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
        scaled_b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
        scaled_a = scaled_a_u8.view(torch.float4_e2m1fn_x2)
        scaled_b = scaled_b_u8.view(torch.float4_e2m1fn_x2)
        scaled_a_ref = _unpack_fp4(scaled_a_u8, lut).view(M, K)
        scaled_b_ref = _unpack_fp4(scaled_b_u8, lut).view(N, K)
    a, b = (raw_a, scaled_b) if fake_a else (scaled_a, raw_b)
    sf_log = _rand_e8m0((N if fake_a else M, K // block_size), dev)
    sf = _to_blocked(sf_log).view(1, N if fake_a else M, K // block_size)
    out = torch.empty(1, M, N, dtype=torch.float16, device=dev)
    compiled({A: a, B: b, SF: sf, C_out: out})
    torch.cuda.synchronize()

    a_ref = raw_a.float().view(M, K) if fake_a else scaled_a_ref
    b_ref = scaled_b_ref if fake_a else raw_b.float().view(N, K)
    if fake_a:
        b_ref = b_ref * sf_log.float().repeat_interleave(block_size, 1)
    else:
        a_ref = a_ref * sf_log.float().repeat_interleave(block_size, 1)
    torch.testing.assert_close(out.float().view(M, N), a_ref @ b_ref.T, rtol=2e-2, atol=2e-1)


@pytest.mark.cpu_only_test
def test_block_scale_matmul_gate_rejects_mismatches():
    from cudnn.gemm.frost.compiler import _check_block_scale_supported

    # Missing F8_128x4 SF reorder layout.
    with pytest.raises(NotImplementedError, match="does not support"):
        _check_block_scale_supported(analyze(_build_nvfp4_graph(256, 256, 512, block_size=16, sf_dt=_DT_E4M3, reorder=False)), "sm100")
    # FP8 data at block 16 — the fp8 rows are block-32 only, on every pipeline.
    with pytest.raises(NotImplementedError, match="does not support"):
        _check_block_scale_supported(analyze(_build_nvfp4_graph(256, 256, 512, block_size=16, sf_dt=_DT_E8M0, a_dt=_DT_E4M3)), "sm100")
    # Mixed width with a non-E8 scale has no mixed block-scale MMA encoding.
    with pytest.raises(NotImplementedError, match="does not support"):
        _check_block_scale_supported(
            analyze(
                _build_nvfp4_graph(
                    256,
                    256,
                    512,
                    block_size=32,
                    sf_dt=_DT_E4M3,
                    a_dt=_DT_FP4,
                    b_dt=_DT_E4M3,
                )
            ),
            "sm100",
        )


@pytest.mark.cpu_only_test
def test_block_scale_matmul_gate_rejects_wrong_arch(monkeypatch):
    """The nvfp4 COMBO is arch-free (it exists on the whole sm100 family and
    is not an MMA_GPU_ARCH_SPECIAL_CASES entry); a wrong-family GPU is
    rejected by the template's PIPELINE_ARCH_RANGES gate in the jit path,
    before any compile."""
    import cudnn.gemm.frost.compiler as compiler

    g = _build_nvfp4_graph(256, 256, 512, block_size=16)
    monkeypatch.setattr(compiler, "_current_arch", lambda: 90)
    with pytest.raises(NotImplementedError, match="100 <= SM < 120.*sm_90"):
        jit_from_cudnn_graph(g, **_kw("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"))


# Analyzer pattern matching (no GPU)


@pytest.mark.cpu_only_test
def test_analyze_detects_nvfp4_block_scale_matmul():
    chain = analyze(_build_nvfp4_graph(128, 256, 256, block_size=16))
    assert chain.has_block_scale
    bs = chain.block_scale
    assert bs.a_dtype == "fp4_e2m1"
    assert bs.block_size == 16
    assert bs.sf_dtype == "fp8_e4m3"
    assert bs.mma_block_scale_kind == "MXF4NVF4"
    assert bs.scale_vec_size == "BLOCK16"
    assert bs.sf_scale_format == 0
    # Operands redirected to the packed FP4 data tensors.
    assert chain.matmul.a_dtype == "fp4_e2m1"
    assert chain.matmul.b_dtype == "fp4_e2m1"
    assert chain.matmul.M == 128 and chain.matmul.N == 256 and chain.matmul.K == 256
    # Per-side info: SF tensors are runtime-positional, not stored as TensorRefs.
    assert bs.both_sided
    assert bs.block_size_a == (1, 16) and bs.block_size_b == (16, 1)
    assert bs.sf_dtype_a == "fp8_e4m3" and bs.sf_dtype_b == "fp8_e4m3"


@pytest.mark.cpu_only_test
def test_analyze_detects_mxfp8_block_scale_matmul():
    chain = analyze(
        _build_nvfp4_graph(
            128,
            256,
            256,
            block_size=32,
            sf_dt=cudnn.data_type.FP8_E8M0,
            a_dt=cudnn.data_type.FP8_E4M3,
        )
    )
    bs = chain.block_scale
    assert bs.a_dtype == "fp8_e4m3"
    assert bs.block_size == 32 and bs.sf_dtype == "fp8_e8m0"
    assert bs.mma_block_scale_kind == "MXF8F6F4"
    assert bs.scale_vec_size == "BLOCK32"
    assert bs.sf_scale_format == 1


@pytest.mark.cpu_only_test
def test_analyze_detects_mxfp4_block_scale_matmul():
    chain = analyze(_build_nvfp4_graph(128, 256, 256, block_size=32, sf_dt=cudnn.data_type.FP8_E8M0))
    bs = chain.block_scale
    assert bs.a_dtype == "fp4_e2m1"
    assert bs.block_size == 32 and bs.sf_dtype == "fp8_e8m0"
    assert bs.mma_block_scale_kind == "MXF4NVF4"


@pytest.mark.cpu_only_test
def test_plain_matmul_has_no_block_scale_matmul():
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(name="A", dim=[1, 128, 128], stride=[128 * 128, 128, 1])
    B = g.tensor(name="B", dim=[1, 128, 128], stride=[128 * 128, 1, 128])
    C = g.matmul(A=A, B=B, name="mm")
    C.set_output(True)
    assert not analyze(g).has_block_scale


# End-to-end numerics (GPU)

_GPU = requires_sm100


def _make_block_scale_inputs(combo, M, N, K, dev="cuda"):
    is_fp4 = combo in ("nvfp4", "mxfp4")
    bs = 16 if combo == "nvfp4" else 32
    sf_k = K // bs
    a_dt = cudnn.data_type.FP4_E2M1 if is_fp4 else cudnn.data_type.FP8_E4M3
    sf_dt = cudnn.data_type.FP8_E4M3 if combo == "nvfp4" else cudnn.data_type.FP8_E8M0

    if is_fp4:
        lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
        a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
        b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
        a_rt = a_u8.view(torch.float4_e2m1fn_x2)
        b_rt = b_u8.view(torch.float4_e2m1fn_x2)
        a_deq = _unpack_fp4(a_u8, lut).view(M, K)
        b_deq = _unpack_fp4(b_u8, lut).view(N, K)
    else:
        a_rt = (torch.randn(1, M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        b_rt = (torch.randn(1, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        a_deq = a_rt.float().view(M, K)
        b_deq = b_rt.float().view(N, K)

    if combo == "nvfp4":
        sfa_log = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb_log = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)
    else:
        sfa_log = _rand_e8m0((M, sf_k), dev)
        sfb_log = _rand_e8m0((N, sf_k), dev)

    a_s = a_deq * sfa_log.float().repeat_interleave(bs, 1)
    b_s = b_deq * sfb_log.float().repeat_interleave(bs, 1)
    ref = a_s @ b_s.t()
    return a_rt, b_rt, sfa_log, sfb_log, ref, bs, sf_dt, a_dt


@requires_sm100
@pytest.mark.parametrize(
    "combo,a_dtype,b_dtype,out_dtype",
    [
        ("nvfp4", "fp4_e2m1", "fp4_e2m1", "bf16"),
        ("mxfp4", "fp4_e2m1", "fp4_e2m1", "fp16"),
        ("mxfp8", "fp8_e4m3", "fp8_e4m3", "bf16"),
        ("mxfp8", "fp8_e5m2", "fp8_e5m2", "fp16"),
        ("mxfp8", "fp8_e4m3", "fp8_e5m2", "fp16"),
        ("mxfp8", "fp8_e5m2", "fp8_e4m3", "bf16"),
    ],
)
@pytest.mark.parametrize("profile_device", ["b200", "rubin"])
def test_block_scale_eight_public_plans_replay(monkeypatch, profile_device, combo, a_dtype, b_dtype, out_dtype):
    from gemm_test_utils import skip_unless_pipeline_active
    from cudnn.engines import is_python_engine
    from cudnn.gemm.frost import planning, tile_config
    from cudnn.gemm.frost.dtypes import CUDNN_FROM_DTYPE
    from cudnn.gemm.frost.knobs import GemmKnobs

    skip_unless_pipeline_active(by_name(_SPLITK_BS_CFG))
    if profile_device == "b200":
        monkeypatch.setattr(planning, "current_device_properties", lambda: planning.DeviceProperties(100, "NVIDIA B200", 148, 132644864))
        monkeypatch.setattr(tile_config, "_sm_count", lambda: 148)
        monkeypatch.setattr(C, "_sm_count", lambda: 148)
    elif torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Rubin profile requires an SM107 GPU")
    m, n, k = 192, 160, 4160
    torch.manual_seed(919)
    a, b, sfa, sfb, reference, bs, sf_dt, _ = _make_block_scale_inputs(combo, m, n, k)
    if combo == "mxfp8":
        torch_dtypes = {"fp8_e4m3": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2}
        a = torch.randint(-2, 3, (1, m, k), device="cuda").to(torch_dtypes[a_dtype])
        b = torch.randint(-2, 3, (1, n, k), device="cuda").to(torch_dtypes[b_dtype])
        reference = (a[0].double() * sfa.double().repeat_interleave(bs, -1)) @ (b[0].double() * sfb.double().repeat_interleave(bs, -1)).t()
    output_torch = torch.bfloat16 if out_dtype == "bf16" else torch.float16
    reference = reference.to(output_torch)
    sfa = _to_blocked(sfa).view(1, _ceil_div(m, 128) * 128, -1)
    sfb = _to_blocked(sfb).view(1, _ceil_div(n, 128) * 128, -1)

    def graph():
        g = _build_nvfp4_graph(m, n, k, block_size=bs, sf_dt=sf_dt, a_dt=CUDNN_FROM_DTYPE[a_dtype], b_dt=CUDNN_FROM_DTYPE[b_dtype])
        _, binding = analyze_with_binding(g)
        binding.outputs[0].set_data_type(CUDNN_FROM_DTYPE[out_dtype])
        g.validate()
        g.build_operation_graph()
        return g, binding

    g, _ = graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    records = [g.get_engine_and_knobs_at_index(i) for i in range(g.get_execution_plan_count())]
    records = [(engine, knobs) for engine, knobs in records if is_python_engine(engine)]
    assert len(records) == 8
    assert len({GemmKnobs.from_public(knobs).to_config() for _, knobs in records}) == 8
    if profile_device == "rubin":
        assert all(GemmKnobs.from_public(knobs).to_config().mma_tile_k_bytes == 64 for _, knobs in records)
    for engine, knobs in records:
        replay, binding = graph()
        replay.create_execution_plan(engine, knobs)
        index = replay.get_execution_plan_count() - 1
        replay.select_plan(index)
        replay.check_support()
        replay.build_plans()
        assert replay.get_engine_and_knobs_at_index(index) == (engine, knobs)
        y = torch.full((1, m, n), float("nan"), device="cuda", dtype=output_torch)
        workspace = torch.empty(max(1, replay.get_workspace_size()), device="cuda", dtype=torch.uint8)
        pack = {binding.a_operands[0]: a, binding.b_operands[0]: b, binding.sfa_operands[0]: sfa, binding.sfb_operands[0]: sfb, binding.outputs[0]: y}
        replay.execute_plan_at_index(pack, workspace, index=index)
        torch.cuda.synchronize()
        torch.testing.assert_close(y[0], reference, rtol=0, atol=0)


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize(
    "m,shape_flag,width", [(1, None, 8), (8, None, 8), (9, None, 16), (16, None, 16), (17, None, 32), (32, None, 32), (8, "is_override_shape_enabled", 64)]
)
def test_small_m_block_scale_public_plan_and_replay(combo, m, shape_flag, width):
    """Replay a narrow-token public plan numerically and through CUDA Graph capture."""
    from gemm_test_utils import skip_unless_pipeline_active
    from cudnn.engines import is_python_engine
    from cudnn.gemm.frost.graph_analyzer import build_gemm_plan
    from cudnn.gemm.frost.heuristics import analyze_facts
    from cudnn.gemm.frost.knobs import GemmKnobs

    skip_unless_pipeline_active(by_name(_SPLITK_BS_CFG))
    n, k = 512, 4096
    torch.manual_seed(192)
    a, b, sa, sb, ref, bs, sf_dt, a_dt = _make_block_scale_inputs(combo, m, n, k)
    sa = _to_blocked(sa).view(1, _ceil_div(m, 128) * 128, -1)
    sb = _to_blocked(sb).view(1, n, -1)

    def graph():
        """Create a fresh graph and binding for exact public-plan replay."""
        g = _build_nvfp4_graph(m, n, k, block_size=bs, sf_dt=sf_dt, a_dt=a_dt)
        if shape_flag:
            g._cpp_graph_kwargs[shape_flag] = True
        _, binding = analyze_with_binding(g)
        g.validate()
        g.build_operation_graph()
        return g, binding

    g, binding = graph()
    assert analyze_facts(g).shapes_fixed == (shape_flag is None)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    indices = [i for i in range(g.get_execution_plan_count()) if is_python_engine(g.get_engine_and_knobs_at_index(i)[0])]
    index = next(
        i for i in indices if (candidate := GemmKnobs.from_public(g.get_engine_and_knobs_at_index(i)[1]).to_config()).swap_ab and candidate.cta_tile_n == width
    )
    engine, public = g.get_engine_and_knobs_at_index(index)
    knobs = GemmKnobs.from_public(public)
    config = knobs.to_config()
    assert config.swap_ab and config.cta_tile_n == width and config.split_k_slices == 16
    assert not config.cluster_k_reduce
    g.select_plan(index)
    g.check_support()
    g.build_plans()
    assert g.get_workspace_size() > 0

    out = torch.full((1, m, n), float("nan"), device="cuda", dtype=torch.float16)
    workspace = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)

    def pack(bd):
        """Bind the original graph roles independently of the selected operand orientation."""
        return {bd.a_operands[0]: a, bd.b_operands[0]: b, bd.sfa_operands[0]: sa, bd.sfb_operands[0]: sb, bd.outputs[0]: out}

    g.execute(pack(binding), workspace)
    torch.cuda.synchronize()
    torch.testing.assert_close(out[0], ref.half(), atol=2e-1, rtol=2e-2)

    replay, replay_binding = graph()
    replay.create_execution_plan(engine, public)
    replay.select_plan(replay.get_execution_plan_count() - 1)
    replay.check_support()
    replay.build_plans()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    handle = cudnn.create_handle()
    cudnn.set_stream(handle, stream.cuda_stream)
    try:
        with torch.cuda.graph(capture, stream=stream):
            replay.execute(pack(replay_binding), workspace, handle=handle)
    finally:
        cudnn.destroy_handle(handle)
    # Scale every value by two without changing the blocked physical layout.
    sb.copy_((sb.float() * 2).to(sb.dtype))
    out.fill_(float("nan"))
    capture.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out[0], (ref * 2).half(), atol=4e-1, rtol=2e-2)

    # The direct graph builder must receive the same shape facts as heuristics.
    direct = build_gemm_plan(g)
    assert direct.config == GemmKnobs.from_public(g.get_engine_and_knobs_at_index(indices[0])[1]).to_config()


@requires_sm100
def test_small_m_override_plan_reuses_changed_tokens(monkeypatch):
    """Reuse an override plan without recompiling and reject incompatible chunks before writes."""
    import cutlass.cute as cute
    from cudnn.frost.workspace import Workspace
    from cudnn.gemm.frost.graph_analyzer import build_gemm_plan
    from cudnn.gemm.frost.knobs import GemmKnobs

    g = _build_nvfp4_graph(8, 512, 4096)
    g._cpp_graph_kwargs["is_override_shape_enabled"] = True
    chain, binding = analyze_with_binding(g)
    config = next(config for config in C.plan_configs(chain) if config.swap_ab and config.cta_tile_n == 64)
    compiled = build_gemm_plan(g, knobs=GemmKnobs.from_config(config))
    assert compiled.config.swap_ab and compiled.config.cta_tile_n == 64
    size = compiled.workspace_bytes_for(1, 136, 512)
    backing = torch.empty(size, device="cuda", dtype=torch.uint8)
    workspace = Workspace(backing, size, "small-M override test")

    def unexpected_compile(*args, **kwargs):
        """Fail if an unsupported config or runtime extent triggers compilation."""
        pytest.fail("a runtime token count must not recompile the plan")

    monkeypatch.setattr(cute, "compile", unexpected_compile)
    for m in (8, 72, 136):
        a, b, sa, sb, ref, _, _, _ = _make_block_scale_inputs("nvfp4", m, 512, 4096)
        out = torch.full((1, m, 512), float("nan"), device="cuda", dtype=torch.float16)
        pack = {
            binding.a_operands[0]: a,
            binding.b_operands[0]: b,
            binding.sfa_operands[0]: _to_blocked(sa).view(1, _ceil_div(m, 128) * 128, -1),
            binding.sfb_operands[0]: _to_blocked(sb).view(1, 512, -1),
            binding.outputs[0]: out,
        }
        compiled(pack, workspace=workspace)
        torch.cuda.synchronize()
        torch.testing.assert_close(out[0], ref.half(), atol=2e-1, rtol=2e-2)
    # Override shapes must still honor the reducer chunk promised by the plan.
    rejected = torch.full((1, 129, 512), float("nan"), device="cuda", dtype=torch.float16)
    pack[binding.a_operands[0]] = a[:, :129]
    pack[binding.outputs[0]] = rejected
    with pytest.raises(ValueError, match="reducer chunk"):
        compiled(pack, workspace=workspace)
    torch.cuda.synchronize()
    assert torch.isnan(rejected).all().item()


def _splitk_workspace(compiled):
    """(Workspace, buffer); the caller keeps both alive across the launch."""
    from cudnn.frost.workspace import Workspace

    if not compiled.workspace_bytes:
        return None, None
    buf = torch.empty(compiled.workspace_bytes, dtype=torch.uint8, device="cuda")
    return Workspace(buf, compiled.workspace_bytes, "test_block_scale_splitk"), buf


def _run_bs_numeric(combo, config_name, M, N, K, out_major="n", split_k=1, force_stg=False, cluster_k_reduce=False, k_pad_byte=0):
    """Block-scale matmul vs a torch dequant-matmul reference.

    ``combo`` is ``nvfp4`` / ``mxfp4`` / ``mxfp8`` (both sides alike) or ``mxfp8_x_mxfp4`` -- the
    MIXED catalog row: e4m3 A against an e2m1 B under E8M0 / 32 scales (the gated attention
    block's stage (1) with an MXFP4 weight), so the shape/cluster sweep covers it beyond the
    single 256x256x512 shape of ``test_mixed_mxfp8_mxfp4_numerics``. ``k_pad_byte`` fills the
    K-padding slots of both F8_128x4 blobs."""
    dev = "cuda"
    torch.manual_seed(0)
    mixed = combo == "mxfp8_x_mxfp4"
    a_fp4 = combo in ("nvfp4", "mxfp4")
    b_fp4 = a_fp4 or mixed
    bs = 16 if combo == "nvfp4" else 32
    sf_k = K // bs
    a_dt = cudnn.data_type.FP4_E2M1 if a_fp4 else cudnn.data_type.FP8_E4M3
    b_dt = cudnn.data_type.FP4_E2M1 if b_fp4 else cudnn.data_type.FP8_E4M3
    sf_dt = cudnn.data_type.FP8_E4M3 if combo == "nvfp4" else cudnn.data_type.FP8_E8M0

    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    if a_fp4:
        a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
        a_rt = a_u8.view(torch.float4_e2m1fn_x2)
        a_deq = _unpack_fp4(a_u8, lut).view(M, K)
    else:
        a_rt = (torch.randn(1, M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        a_deq = a_rt.float().view(M, K)
    if b_fp4:
        b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
        b_rt = b_u8.view(torch.float4_e2m1fn_x2)
        b_deq = _unpack_fp4(b_u8, lut).view(N, K)
    else:
        b_rt = (torch.randn(1, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        b_deq = b_rt.float().view(N, K)

    if combo == "nvfp4":
        sfa_log = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb_log = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)
    else:
        sfa_log = _rand_e8m0((M, sf_k), dev)
        sfb_log = _rand_e8m0((N, sf_k), dev)

    g = _build_nvfp4_graph(M, N, K, block_size=bs, sf_dt=sf_dt, a_dt=a_dt, b_dt=b_dt, out_major=out_major)
    # Runtime buffers belong to the public graph's roles even when the compiled
    # plan's binding has been swapped into kernel coordinates.
    _, binding = analyze_with_binding(g)
    compiled = _plan(g, config=dataclasses.replace(by_name(config_name), split_k_slices=split_k, cluster_k_reduce=cluster_k_reduce), force_stg_epi=force_stg)
    assert compiled.block_scale
    if mixed:
        assert compiled.chain.block_scale.mma_block_scale_kind == "MXF8F6F4"
    ws, _ws_buf = _splitk_workspace(compiled)
    assert (compiled.chain.block_scale.sf_dtype, compiled.chain.block_scale.block_size) == (_DTYPE_FROM_CUDNN[sf_dt], bs)

    if out_major == "m":
        c = torch.zeros(1, N, M, dtype=torch.float16, device=dev).transpose(1, 2)
    else:
        c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    compiled(
        {
            binding.a_operands[0]: a_rt,
            binding.b_operands[0]: b_rt,
            binding.outputs[0]: c,
            # The F8_128x4 blob is padded to whole 128-row blocks (and 4-wide
            # K words), so its rank-3 view carries the PADDED extents when M / N
            # (or sf_k) are not multiples -- the kernel reads it as a base
            # pointer plus the layout it rebuilds from the problem size.
            binding.sfa_operands[0]: _to_blocked(sfa_log, k_pad_byte).view(1, -(-M // 128) * 128, -1),
            binding.sfb_operands[0]: _to_blocked(sfb_log, k_pad_byte).view(1, -(-N // 128) * 128, -1),
        },
        workspace=ws,
    )
    torch.cuda.synchronize()

    a_s = a_deq * sfa_log.float().repeat_interleave(bs, 1)
    b_s = b_deq * sfb_log.float().repeat_interleave(bs, 1)
    ref = (a_s @ b_s.t()).to(torch.float16)
    # nvfp4 is bit-exact; mx paths carry fp16 rounding.
    torch.testing.assert_close(c[0], ref, atol=2e-1, rtol=2e-2)
    return compiled


# Dense sm100 N sub-tiles, independent of operand orientation and N extent.


def _narrow_n_config(width, *, m_blocks=1, cluster="1x1", swap=False, mma_k=32):
    """Build an exact narrow-N config while preserving the requested strategy axes."""
    return f"CONFIG_sm100_{128 * m_blocks}x{width}x128_128x{width}x{mma_k}_cluster{cluster}_1ctamma" + ("_swapAB" if swap else "")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("width", range(8, 128, 8))
def test_narrow_n_geometry(width):
    """Admit every supported eight-column step as a real block-scale geometry."""
    validate_block_scale_config_sm100(by_name(_narrow_n_config(width)), 16, 256)


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("width", range(8, 128, 8))
def test_narrow_n_multiple_sf_blocks(combo, width):
    """Address narrow tiles correctly across multiple physical scale-factor blocks."""
    # Walks every reachable SF sub-block, including 32/64/96 offsets and
    # tiles spanning two 128-row blocks. N is intentionally much larger than 32.
    _run_bs_numeric(combo, _narrow_n_config(width), 136, 264, 1024)


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 32, 48, 64, 96, 120])
@pytest.mark.parametrize("swap", [False, True])
def test_narrow_n_tail_and_swap(width, swap):
    """Preserve values at an N tail in either operand orientation."""
    _run_bs_numeric("nvfp4", _narrow_n_config(width, swap=swap), 259, 267, 768, force_stg=True)


@requires_sm100
@pytest.mark.parametrize("cluster,m_blocks", [("2x1", 1), ("1x2", 1), ("2x2", 1), ("1x1", 2), ("1x1", 4)])
@pytest.mark.parametrize("width", [16, 48, 96])
def test_narrow_n_cluster_and_m_blocks(cluster, m_blocks, width):
    """Combine narrow N with multicast clusters and multiple MMA-M blocks."""
    _run_bs_numeric("nvfp4", _narrow_n_config(width, cluster=cluster, m_blocks=m_blocks), 384, 272, 1024)


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 64, 96])
@pytest.mark.parametrize("out_major", ["n", "m"])
def test_narrow_n_split_k(width, out_major):
    """Reduce narrow-N partials correctly for both output storage orders."""
    _run_bs_numeric("mxfp8", _narrow_n_config(width), 136, 272, 2048, out_major=out_major, split_k=2)


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 48, 96])
def test_narrow_n_persistent_raster(width):
    """Reuse narrow tiles across persistent scheduler work items."""
    # More than two waves: the MMA warp must follow CLC and the L2 raster,
    # rather than keep extracting the first tile's SFB rows.
    _run_bs_numeric("nvfp4", _narrow_n_config(width), 384, 4104, 512)


@requires_sm100
@pytest.mark.parametrize("width", [8, 48, 96])
@pytest.mark.parametrize("swap", [False, True])
def test_narrow_n_mixed_input_widths(width, swap):
    """Keep data and scale addressing independent for mixed-width operands."""
    _run_bs_numeric("mxfp8_x_mxfp4", _narrow_n_config(width, swap=swap), 136, 264, 1024)


@requires_sm100
@pytest.mark.parametrize("fake_a", [False, True])
@pytest.mark.parametrize("combo", ["mxfp4", "mxfp8"])
def test_narrow_n_one_sided_dequant(fake_a, combo):
    """Extract real scale sub-tiles while synthesizing the identity scale side."""
    test_one_sided_dequant_e2e(fake_a, combo, _narrow_n_config(24))


@requires_sm107
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8", "mxfp8_x_mxfp4"])
@pytest.mark.parametrize("width", [8, 48, 96])
def test_narrow_n_k64(combo, width):
    """Exercise narrow-N scale extraction with the gated K64 instruction."""
    _run_bs_numeric(combo, _narrow_n_config(width, mma_k=64), 136, 264, 1024)


@requires_sm100
@pytest.mark.parametrize("width", [8, 48, 96])
def test_narrow_n_multi_gemm_fusion(width):
    """Share narrow geometry across multiple GEMMs and their fused epilogue."""
    from test_block_scale_matmul_swiglu import _run as _dual_bs_numeric

    _dual_bs_numeric("nvfp4", _narrow_n_config(width), 256, 384, 512)


@requires_sm100
@pytest.mark.parametrize("shape_flag", ["is_override_shape_enabled", "is_dynamic_shape_enabled"])
def test_narrow_n_replay_changed_extents_and_capture(shape_flag, monkeypatch):
    """Rebind N extents and replay changed scales through the same compiled plan."""
    from cudnn.gemm.frost.graph_analyzer import build_gemm_plan
    from cudnn.gemm.frost.knobs import GemmKnobs

    # Exercise runtime widths 1, 2 and 3, including the last partial super-block.
    monkeypatch.setattr(C, "_l2_swizzle_budget_bytes", lambda: 3 * 512 * 24)
    g = _build_nvfp4_graph(136, 264, 1024)
    g._cpp_graph_kwargs[shape_flag] = True
    _, bd = analyze_with_binding(g)
    compiled = build_gemm_plan(g, knobs=GemmKnobs.from_config(by_name(_narrow_n_config(24))))
    for n in (24, 40, 272, 520):
        a, b, sfa, sfb, ref, _, _, _ = _make_block_scale_inputs("nvfp4", 136, n, 1024)
        sa = _to_blocked(sfa).view(1, 256, -1)
        sb = _to_blocked(sfb).view(1, -(-n // 128) * 128, -1)
        out = torch.full((1, 136, n), float("nan"), device="cuda", dtype=torch.float16)
        pack = {bd.a_operands[0]: a, bd.b_operands[0]: b, bd.sfa_operands[0]: sa, bd.sfb_operands[0]: sb, bd.outputs[0]: out}
        compiled(pack)
        torch.cuda.synchronize()
        torch.testing.assert_close(out[0], ref.half(), atol=2e-1, rtol=2e-2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        compiled(pack, stream=stream.cuda_stream)
    sb.copy_(_to_blocked((sfb.float() * 2).to(sfb.dtype)).view_as(sb))
    out.fill_(float("nan"))
    capture.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out[0], (ref * 2).half(), atol=2e-1, rtol=2e-2)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("width", [16, 32, 64, 96])
def test_narrow_n_pair_mma_stays_declined(width):
    """Keep narrow scale-factor geometry restricted to supported CTA-group modes."""
    cfg = by_name(f"CONFIG_sm100_256x{width}x128_128x{width}x32_cluster2x1_2ctamma")
    with pytest.raises(NotImplementedError, match="mma_tile_n"):
        validate_block_scale_config_sm100(cfg, 16, 256)


_SPLITK_BS_CFG = "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"


@pytest.mark.parametrize("arch", [100, 107])
@pytest.mark.parametrize("cta_m,cta_n", [(128, 24), (128, 128), (128, 256), (256, 128), (512, 32)])
@pytest.mark.parametrize("kind", ["dense", "moe", "moe_swap_ab", "dual"])
@requires_sm100
def test_block_scale_resident_sf_tmem_budget(arch, cta_m, cta_n, kind, monkeypatch):
    """Reserve accumulators and real scale operands before choosing resident SF words."""
    import ast
    from cudnn.gemm.frost.fusion_ir import MoeSpec, swap_ab

    monkeypatch.setattr(C100, "_current_arch", lambda: arch)
    chain = analyze(_build_nvfp4_graph(512, 512, 1024))
    if kind.startswith("moe"):
        chain = dataclasses.replace(chain, moe=MoeSpec(num_experts=1, num_groups=3))
        if kind == "moe_swap_ab":
            chain = swap_ab(chain)
    elif kind == "dual":
        chain = dataclasses.replace(chain, num_b_operands=2, gemm_operands=[(0, 0), (0, 1)])
    cfg = by_name(f"CONFIG_sm100_{cta_m}x{cta_n}x128_128x{cta_n}x32_cluster1x1_1ctamma")
    try:
        src = C100._render_block_scale_tile_constants(cfg, chain, select_template(chain, cfg))
    except NotImplementedError as exc:
        # Two accumulators can already exceed TMEM before any resident scales.
        if kind == "dual" and "per-GEMM TMEM budget" in str(exc):
            one_acc = (cta_m // 128) * cta_n
            one_sf_set = 4 * (cta_m // 128 + 2 * _ceil_div(cta_n, 128))
            assert 2 * one_acc + one_sf_set > (512 if arch == 100 else 576)
            return
        raise
    v = {
        k: ast.literal_eval(x)
        for k, x in re.findall(r"^(\w+) = (.*)$", src, re.M)
        if k
        in {
            "sf_word_stride_cols",
            "sfa_col_bases",
            "sfb_col_bases",
            "sfa_tmem_cols",
            "sfb_tmem_cols",
            "num_sf_atoms",
            "num_tmem_alloc_cols",
            "num_gemms",
            "acc_gemm_stride",
        }
    }
    acc_end = v["num_gemms"] * v["acc_gemm_stride"]
    word_cols = len(v["sfa_col_bases"]) * v["sfa_tmem_cols"] + len(v["sfb_col_bases"]) * v["sfb_tmem_cols"]
    fits = acc_end + v["num_sf_atoms"] * word_cols <= v["num_tmem_alloc_cols"]
    assert (v["sf_word_stride_cols"] > 0) == fits
    if fits:
        assert v["sf_word_stride_cols"] == word_cols
    intervals = [(0, acc_end)]
    for word in range(v["num_sf_atoms"] if fits else 1):
        for side in ("a", "b"):
            for base in v[f"sf{side}_col_bases"]:
                start = base + word * v["sf_word_stride_cols"]
                intervals.append((start, start + v[f"sf{side}_tmem_cols"]))
    intervals.sort()
    assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
    assert intervals[-1][1] <= v["num_tmem_alloc_cols"]


@pytest.mark.parametrize("budget,resident", [(79, False), (80, True)])
def test_block_scale_resident_sf_exact_fit(budget, resident, monkeypatch):
    """Enable resident scale words only when their complete allocation fits."""
    monkeypatch.setattr(C100, "_tmem_cols_for_arch", lambda: budget)
    chain = analyze(_build_nvfp4_graph(256, 256, 1024))
    cfg = by_name(_narrow_n_config(24))
    src = C100._render_block_scale_tile_constants(cfg, chain, select_template(chain, cfg))
    v = dict(re.findall(r"^(\w+) = (.*)$", src, re.M))
    # Two 24-column accumulators stay intact; four SF sets need 32 columns.
    assert v["acc_gemm_stride"] == "48" and v["acc_stages"] == "2"
    assert int(v["sf_word_stride_cols"]) == (8 if resident else 0)


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("cta_m,cta_n,cta_group", [(256, 128, 1), (256, 128, 2), (512, 32, 1)])
def test_block_scale_resident_sf_multi_mma_m(combo, cta_m, cta_n, cta_group):
    """Address resident scale words correctly across multiple MMA-M blocks."""
    cluster, mode = ("1x1", "1ctamma") if cta_group == 1 else ("2x1", "2ctamma")
    cfg = f"CONFIG_sm100_{cta_m}x{cta_n}x128_128x{cta_n}x32_cluster{cluster}_{mode}"
    _run_bs_numeric(combo, cfg, 1024, 512, 2048)


@pytest.mark.parametrize(
    "moe,force_stg,budget,stages",
    [
        (False, True, 27648, 0),
        (False, True, 28672, 1),
        (False, True, 334848, 12),
        (False, True, 335359, 12),
        (False, True, 335872, 13),
        (False, False, 351248, 12),
        (False, False, 352272, 13),
        (True, True, 336896, 12),
        (True, True, 337920, 13),
        (True, False, 353296, 12),
        (True, False, 354320, 13),
    ],
)
def test_block_scale_sf_ring_budget(moe, force_stg, budget, stages, monkeypatch):
    from cudnn.gemm.frost import tile_config
    from cudnn.gemm.frost.fusion_ir import MoeSpec

    plan_as_sm100(monkeypatch)  # an SM100 config: its own compiler, whatever the active family
    monkeypatch.setattr(tile_config, "_sm_smem_budget_bytes", lambda device=None: budget)
    # The rendered grid size asks the active GPU how many 2-CTA clusters fit; a part
    # without clusters (pre-SM90) has none. The stage budget checked here does not
    # depend on it.
    monkeypatch.setattr(C100, "_grid_num_clusters", lambda cfg, device=None: 1)
    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=_DT_E8M0, a_dt=_DT_E4M3))
    if moe:
        chain = dataclasses.replace(chain, moe=MoeSpec(num_experts=1, num_groups=3))
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")
    # Both templates declare the SF rings FIRST (their Tcgen05SmemDesc.build()
    # roots must stay below 256 KiB on sm107), then A, then B; the dense template
    # puts D after the rings, MoE before them.  So EVERY SF ring is followed by
    # another ring and pads to 1024 B: at an odd depth the two 512 B-per-stage SF
    # rings cost 2 x 512 B of padding, at an even depth none -- which is why the
    # odd-depth exact-fit budgets below sit 1024 B above the payload sum.
    with C100.force_stg_epi(force_stg):
        if stages == 0:
            with pytest.raises(NotImplementedError, match="no AB stage fits"):
                C100._render_block_scale_tile_constants(cfg, chain, select_template(chain, cfg))
            return
        src = C100._render_block_scale_tile_constants(cfg, chain, select_template(chain, cfg))
    assigned = dict(re.findall(r"^(\w+) = (.*)$", src, re.M))
    assert assigned["ab_stages"] == str(stages)


@pytest.mark.parametrize("fake_a", (True, False))
def test_block_scale_sf_ring_budget_omits_fake_scales(fake_a, monkeypatch):
    from cudnn.gemm.frost import tile_config

    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    monkeypatch.setattr(tile_config, "_sm_smem_budget_bytes", lambda device=None: 328704)
    g, *_ = _build_one_sided_block_scale_graph(fake_a=fake_a, raw_dt=_DT_E4M3, scaled_dt=_DT_E4M3, sf_dt=_DT_E8M0, block_size=32)
    chain = analyze(g)
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")
    with C.force_stg_epi(True):
        src = C._render_block_scale_tile_constants(cfg, chain, select_template(chain, cfg))
    assert "ab_stages = 13\n" in src  # a single SF ring, padded to 1024 B ahead of the A ring (13 x 512 -> 6656 + 512)


@pytest.mark.parametrize(
    "na,nb,budget,stages", [(1, 2, 310784, 8), (1, 2, 312320, 9), (2, 1, 299520, 6), (2, 1, 301056, 7), (2, 2, 258048, 4), (2, 2, 260096, 5)]
)
def test_block_scale_sf_ring_budget_distinct_operands(na, nb, budget, stages, monkeypatch):
    from cudnn.gemm.frost import tile_config

    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    monkeypatch.setattr(tile_config, "_sm_smem_budget_bytes", lambda device=None: budget)
    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=_DT_E8M0, a_dt=_DT_E4M3))
    chain = dataclasses.replace(chain, num_a_operands=na, num_b_operands=nb, gemm_operands=[(i % na, i % nb) for i in range(2)])
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")
    with C.force_stg_epi(True):
        src = C._render_block_scale_tile_constants(cfg, chain, select_template(chain, cfg))
    assert f"ab_stages = {stages}\n" in src


@requires_sm100
@pytest.mark.parametrize("K", (128, 2048))
def test_block_scale_stg_sf_ring_alignment(K):
    # On sm107 the old payload-only budget selects 13 stages, leaving two
    # 6656-byte SF rings. Their 1024-byte alignment adds an unbudgeted 512 B
    # and launch fails at 335360 B > 334848 B. The larger K wraps the ring.
    _run_bs_numeric("mxfp8", "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma", 257, 132, K, force_stg=True)


@requires_sm100
@pytest.mark.parametrize(
    "combo,config_name,S,out_major,force_stg",
    [
        ("nvfp4", _SPLITK_BS_CFG, 5, "n", False),
        ("mxfp8", "CONFIG_sm100_256x128x128_128x128x32_cluster2x1_2ctamma", 4, "n", False),
        ("nvfp4", _SPLITK_BS_CFG, 2, "m", True),
    ],
    ids=("nvfp4-S5", "mxfp8-2ctamma-S4", "nvfp4-mmajor-stg-S2"),
)
def test_block_scale_matmul_splitk_numerics(combo, config_name, S, out_major, force_stg):
    _run_bs_numeric(combo, config_name, 256, 256, 4096, out_major=out_major, split_k=S, force_stg=force_stg)


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8", "mxfp8_x_mxfp4"])
@pytest.mark.parametrize(
    "cta_m,cta_n,group,cluster,slices",
    [
        (128, 24, 1, "1x1", 2),
        (128, 96, 1, "1x1", 8),
        (128, 256, 1, "1x1", 4),
        (512, 96, 1, "1x1", 2),
        (128, 128, 1, "2x2", 2),
        (256, 128, 2, "2x1", 4),
    ],
)
@pytest.mark.parametrize("swap", [False, True])
def test_cluster_splitk_block_scale(combo, cta_m, cta_n, group, cluster, slices, swap):
    """Reduce block-scale partials across supported clusters in either orientation."""
    from cudnn.frost.occupancy import occupancy_map

    name = f"CONFIG_sm100_{cta_m}x{cta_n}x128_128x{cta_n}x32_cluster{cluster}_{group}ctamma" + ("_swapAB" if swap else "")
    cfg = by_name(name)
    supported = occupancy_map()[cfg.cga_size_m * cfg.cga_size_n * slices - 1] > 0
    if not supported:
        with pytest.raises(NotImplementedError, match="cluster"):
            _run_bs_numeric(combo, name, 520, 520, 2048, split_k=slices, cluster_k_reduce=True)
        return
    plan = _run_bs_numeric(combo, name, 520, 520, 2048, split_k=slices, cluster_k_reduce=True)
    assert plan._compiled.config.cluster_k_reduce
    if supported:
        assert plan.workspace_bytes == plan._compiled.workspace_bytes_for(1, 520, 520) == 0


@requires_sm107
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp8", "mxfp8_x_mxfp4"])
@pytest.mark.parametrize("width", [24, 128, 256])
def test_cluster_splitk_block_scale_k64(combo, width):
    """Combine K64 scale handling with full cluster split-K reduction."""
    name = f"CONFIG_sm100_128x{width}x128_128x{width}x64_cluster1x1_1ctamma"
    plan = _run_bs_numeric(combo, name, 520, 520, 2048, split_k=4, cluster_k_reduce=True)
    assert plan._compiled.config.cluster_k_reduce


@requires_sm100
def test_cluster_splitk_mixed_width_k_tiles_after_swap():
    """Partition mixed-width K by the common tile width after swapping operands."""
    # The swapped A is FP4, but the common CTA-K is sized in FP8 bytes.
    # K=512 contains four 128-element tiles, not two 256-element tiles.
    plan = _run_bs_numeric("mxfp8_x_mxfp4", _narrow_n_config(24, swap=True), 136, 264, 512, split_k=4, cluster_k_reduce=True)
    assert plan._compiled.config.cluster_k_reduce and plan.workspace_bytes == 0


@pytest.mark.cpu_only_test
def test_block_scale_splitk_auto_select_and_quant_reject():
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding

    cfg = by_name(_SPLITK_BS_CFG)
    # fp4 packs two K elements per byte: 4096 K = 2 KiB per row, 16 CTA-K tiles.
    chain, _ = analyze_with_binding(_bs_chain("nvfp4", 256, 256, 4096))
    assert C._auto_split_k(chain, cfg, sm_count=148).split_k_slices == 8
    chain, _ = analyze_with_binding(_bs_chain("nvfp4", 256, 256, 2048))
    assert C._auto_split_k(chain, cfg, sm_count=148).split_k_slices == 1
    chain, _ = analyze_with_binding(_build_block_scale_quant_graph(256, 256, 4096))
    assert "block-scale quantize" in C._splitk_reject_reason(chain, dataclasses.replace(cfg, split_k_slices=2))


def _run_bs_nonpacked_numeric(combo, config_name, M, N, K, mode):
    dev = "cuda"
    torch.manual_seed(0)
    is_fp4 = combo in ("nvfp4", "mxfp4")
    bs = 16 if combo == "nvfp4" else 32
    sf_k = K // bs
    a_dt = cudnn.data_type.FP4_E2M1 if is_fp4 else cudnn.data_type.FP8_E4M3
    sf_dt = cudnn.data_type.FP8_E4M3 if combo == "nvfp4" else cudnn.data_type.FP8_E8M0
    c_pad = 16

    if is_fp4:
        assert mode == "padded"
        lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
        pad = 16
        a_storage = torch.randint(0, 256, (1, M, K // 2 + pad), dtype=torch.uint8, device=dev)
        b_storage = torch.randint(0, 256, (1, N, K // 2 + pad), dtype=torch.uint8, device=dev)
        a_u8 = a_storage[:, :, : K // 2]
        b_u8 = b_storage[:, :, : K // 2]
        a_rt = a_u8.view(torch.float4_e2m1fn_x2)
        b_rt = b_u8.view(torch.float4_e2m1fn_x2)
        a_deq = _unpack_fp4(a_u8, lut).view(M, K)
        b_deq = _unpack_fp4(b_u8, lut).view(N, K)
    elif mode == "zero_stride":
        a_base = (torch.randn(K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        b_base = (torch.randn(K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        a_rt = torch.as_strided(a_base, (1, M, K), (0, 0, 1))
        b_rt = torch.as_strided(b_base, (1, N, K), (0, 0, 1))
        a_deq = a_rt.float()[0]
        b_deq = b_rt.float()[0]
    else:
        pad = 16
        a_storage = (torch.randn(1, M, K + pad, device=dev) * 0.5).to(torch.float8_e4m3fn)
        b_storage = (torch.randn(1, N, K + pad, device=dev) * 0.5).to(torch.float8_e4m3fn)
        a_rt = a_storage[:, :, :K]
        b_rt = b_storage[:, :, :K]
        a_deq = a_rt.float()[0]
        b_deq = b_rt.float()[0]

    if combo == "nvfp4":
        sfa_log = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb_log = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)
    else:
        sfa_log = _rand_e8m0((M, sf_k), dev)
        sfb_log = _rand_e8m0((N, sf_k), dev)

    g = _build_nvfp4_graph(M, N, K, block_size=bs, sf_dt=sf_dt, a_dt=a_dt)
    compiled = _plan(g, **_kw(config_name))
    c_storage = torch.zeros(1, M, N + c_pad, dtype=torch.float16, device=dev)
    c = c_storage[:, :, :N]
    assert not a_rt.is_contiguous() or not b_rt.is_contiguous()
    assert not c.is_contiguous()

    compiled(
        _vp_bs(
            compiled,
            a_rt,
            b_rt,
            c,
            _to_blocked(sfa_log).view(1, M, sf_k),
            _to_blocked(sfb_log).view(1, N, sf_k),
        )
    )
    torch.cuda.synchronize()

    a_s = a_deq * sfa_log.float().repeat_interleave(bs, 1)
    b_s = b_deq * sfb_log.float().repeat_interleave(bs, 1)
    ref = (a_s @ b_s.t()).to(torch.float16)
    torch.testing.assert_close(c[0], ref, atol=2e-1, rtol=2e-2)


@_GPU
@pytest.mark.parametrize(
    "combo,config_name,M,N,K",
    [
        # nvfp4 (fp4 + e4m3 scale, block16) — bit-exact (integer-valued operands).
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster1x1_1ctamma",
            256,
            256,
            512,
        ),  # acc_stages=1
        (
            "nvfp4",
            "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
            128,
            128,
            256,
        ),  # acc_stages=2
        # CTA tile split across two MMA instructions along M (mma_size_m=2). The SF
        # words are one per 128-row block, so an M sub-block is exactly one block.
        (
            "nvfp4",
            "CONFIG_sm100_256x128x128_128x128x32_cluster1x1_1ctamma",
            256,
            256,
            512,
        ),
        (
            "mxfp4",
            "CONFIG_sm100_256x128x128_128x128x32_cluster1x1_1ctamma",
            256,
            256,
            512,
        ),
        # ... and on the pair, where each CTA drains its own half of every M block.
        (
            "nvfp4",
            "CONFIG_sm100_256x128x128_128x128x32_cluster2x1_2ctamma",
            256,
            256,
            512,
        ),
        # mxfp4 (fp4 + e8m0 scale, block32).
        (
            "mxfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster1x1_1ctamma",
            256,
            256,
            512,
        ),
        # mxfp8 (fp8 e4m3 + e8m0 scale, block32) — multi N-block + single N-block.
        (
            "mxfp8",
            "CONFIG_sm100_128x256x128_128x256x32_cluster1x1_1ctamma",
            256,
            512,
            512,
        ),
        (
            "mxfp8",
            "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
            128,
            128,
            256,
        ),
        # Multicast cluster configs — validate SF multicast. 512³ keeps every CTA active.
        (
            "nvfp4",
            "CONFIG_sm100_128x128x128_128x128x32_cluster1x4_1ctamma",
            512,
            512,
            512,
        ),  # A-multicast x4
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x2_1ctamma",
            512,
            512,
            512,
        ),  # A+B multicast
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster4x1_1ctamma",
            512,
            512,
            512,
        ),  # B-multicast x4
        (
            "mxfp8",
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x2_1ctamma",
            512,
            512,
            512,
        ),  # mx + A+B multicast
        # 2-CTA MMA pair: cta_n=128 → non-overlap acc (acc_stages=2); cta_n=256 → acc-overlap.
        (
            "nvfp4",
            "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma",
            256,
            128,
            512,
        ),  # non-overlap
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
            256,
            256,
            512,
        ),  # acc-overlap
        (
            "mxfp8",
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
            256,
            256,
            512,
        ),  # mx + overlap
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster4x1_2ctamma",
            512,
            512,
            512,
        ),  # B-mcast pair
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster4x2_2ctamma",
            512,
            512,
            512,
        ),  # A+B-mcast pair
        (
            "mxfp8",
            "CONFIG_sm100_128x256x128_128x256x32_cluster4x2_2ctamma",
            512,
            512,
            512,
        ),  # mx + A+B pair
    ],
)
def test_block_scale_matmul_numerics(combo, config_name, M, N, K):
    _run_bs_numeric(combo, config_name, M, N, K)


def _run_bs_quant_numeric(
    config_name,
    M,
    N,
    K,
    out_dt,
    out_torch_dt,
    scale_dt,
    scale_torch_dt,
    scale_reorder=False,
    combo="nvfp4",
    scale_dim=None,
    global_scale=None,
):
    dev = "cuda"
    torch.manual_seed(0)
    a_rt, b_rt, sfa_log, sfb_log, ref, bs, sf_dt, a_dt = _make_block_scale_inputs(combo, M, N, K, dev)
    global_scale_tensor = None
    if global_scale is not None:
        global_scale_tensor = torch.tensor([[[global_scale]]], dtype=torch.float32, device=dev)
        ref = ref * global_scale
    g = _build_block_scale_quant_graph(
        M,
        N,
        K,
        dequant_block_size=bs,
        quant_block_size=32,
        sf_dt=sf_dt,
        a_dt=a_dt,
        out_dt=out_dt,
        scale_dt=scale_dt,
        scale_reorder=scale_reorder,
        scale_dim=scale_dim,
        global_scale=global_scale is not None,
    )
    compiled = _plan(g, **_kw(config_name))
    assert compiled.block_scale and compiled.chain.quants

    q = torch.empty(1, M, N, dtype=out_torch_dt, device=dev)
    q_scale_shape = scale_dim if scale_dim is not None else (1, M, N // 32)
    # torch has no E5M3 dtype; the kernel writes the scale through an int8 byte
    # carrier (a raw_ptr store to a uint8 tensor is rejected by the DSL).
    scale_buf_dt = torch.int8 if scale_torch_dt == "e5m3" else scale_torch_dt
    if scale_reorder:
        q_scale = torch.zeros(*q_scale_shape, dtype=scale_buf_dt, device=dev)
    else:
        q_scale = torch.empty(*q_scale_shape, dtype=scale_buf_dt, device=dev)
    aux = () if global_scale_tensor is None else (global_scale_tensor,)
    sf_k_padded = _ceil_div(K // bs, 4) * 4
    sfa_rows_padded = _ceil_div(M, 128) * 128
    sfb_rows_padded = _ceil_div(N, 128) * 128
    compiled(
        _vp_bs(
            compiled,
            a_rt,
            b_rt,
            [q, q_scale],
            _to_blocked(sfa_log).view(1, sfa_rows_padded, sf_k_padded),
            _to_blocked(sfb_log).view(1, sfb_rows_padded, sf_k_padded),
            *aux,
        )
    )
    torch.cuda.synchronize()

    q_ref, scale_ref = _block_quant_ref(ref, 32, out_torch_dt, scale_torch_dt)
    if scale_reorder:
        scale_ref = _to_blocked(scale_ref[0]).view_as(q_scale.view(scale_ref.dtype))
    # E5M3 scales are compared as raw BYTES — the strictest form, and the only
    # one available since torch cannot interpret the format.
    got_scale = q_scale.view(torch.uint8) if scale_torch_dt == "e5m3" else q_scale
    torch.testing.assert_close(got_scale.float(), scale_ref.float(), atol=0, rtol=0)
    torch.testing.assert_close(q.float(), q_ref.float(), atol=0, rtol=0)


@_GPU
@pytest.mark.parametrize(
    "out_dt,out_torch_dt,scale_dt,scale_torch_dt,scale_reorder",
    [
        (
            cudnn.data_type.FP8_E4M3,
            torch.float8_e4m3fn,
            cudnn.data_type.FP8_E8M0,
            torch.float8_e8m0fnu,
            False,
        ),
        (
            cudnn.data_type.FP8_E5M2,
            torch.float8_e5m2,
            cudnn.data_type.FP8_E8M0,
            torch.float8_e8m0fnu,
            False,
        ),
        (
            cudnn.data_type.FP8_E4M3,
            torch.float8_e4m3fn,
            cudnn.data_type.FP8_E4M3,
            torch.float8_e4m3fn,
            False,
        ),
        (
            cudnn.data_type.FP8_E4M3,
            torch.float8_e4m3fn,
            cudnn.data_type.FP8_E8M0,
            torch.float8_e8m0fnu,
            True,
        ),
    ],
    ids=(
        "e4m3_out_e8m0_scale",
        "e5m2_out_e8m0_scale",
        "e4m3_out_e4m3_scale",
        "e4m3_out_e8m0_scale_f8_128x4",
    ),
)
def test_block_scale_matmul_quant_epilogue_1cta(out_dt, out_torch_dt, scale_dt, scale_torch_dt, scale_reorder):
    _run_bs_quant_numeric(
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        128,
        128,
        256,
        out_dt,
        out_torch_dt,
        scale_dt,
        scale_torch_dt,
        scale_reorder=scale_reorder,
    )


@_GPU
def test_block_scale_matmul_quant_epilogue_2cta():
    _run_bs_quant_numeric(
        "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
        256,
        256,
        512,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
    )


@_GPU
def test_block_scale_matmul_quant_epilogue_fp4_input_global_scale_padded_f8_scale():
    _run_bs_quant_numeric(
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        144,
        160,
        256,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        scale_reorder=True,
        combo="nvfp4",
        scale_dim=(1, 256, 8),
        global_scale=0.5,
    )


@_GPU
@pytest.mark.parametrize(
    "combo,config_name,M,N,K",
    [
        (
            "nvfp4",
            "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
            256,
            256,
            256,
        ),
        (
            "mxfp8",
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
            256,
            256,
            512,
        ),
    ],
)
def test_block_scale_matmul_m_major(combo, config_name, M, N, K):
    """M-major block-scale output across 1-CTA and 2-CTA."""
    _run_bs_numeric(combo, config_name, M, N, K, out_major="m")


@_GPU
@pytest.mark.parametrize(
    "combo,config_name,mode",
    [
        ("nvfp4", "CONFIG_sm100_128x256x128_128x256x32_cluster1x1_1ctamma", "padded"),
        ("nvfp4", "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma", "padded"),
    ],
)
def test_block_scale_matmul_nonpacked_tensors(combo, config_name, mode):
    _run_bs_nonpacked_numeric(combo, config_name, 256, 256, 512, mode)


def _run_bs_reduction_numeric(combo, config_name, M, N, K, mode, red_dims, red_stride, ref_dims, split_k=1):
    dev = "cuda"
    torch.manual_seed(0)
    a_rt, b_rt, sfa_log, sfb_log, ref, bs, sf_dt, a_dt = _make_block_scale_inputs(combo, M, N, K, dev)
    g = _build_block_scale_reduction_graph(
        M,
        N,
        K,
        mode,
        red_dims,
        block_size=bs,
        sf_dt=sf_dt,
        a_dt=a_dt,
        red_stride=red_stride,
    )
    compiled = _plan(g, config=dataclasses.replace(by_name(config_name), split_k_slices=split_k))
    assert compiled.block_scale and compiled.chain.reductions
    ws, _ws_buf = _splitk_workspace(compiled)

    c_term = torch.empty(1, M, N, dtype=torch.float32, device=dev)
    if red_stride is None:
        c_red = torch.empty(*red_dims, dtype=torch.float32, device=dev)
    else:
        c_red = torch.empty_strided(tuple(red_dims), tuple(red_stride), dtype=torch.float32, device=dev)
        assert not c_red.is_contiguous()
    compiled(
        _vp_bs(
            compiled,
            a_rt,
            b_rt,
            [c_term, c_red],
            _to_blocked(sfa_log).view(1, M, K // bs),
            _to_blocked(sfb_log).view(1, N, K // bs),
        ),
        workspace=ws,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(c_term[0], ref, atol=2e-1, rtol=2e-2)
    red_ref = _reduction_ref(c_term, mode, ref_dims)
    _assert_block_scale_reduction_close(c_red, red_ref, mode)


@_GPU
@pytest.mark.parametrize(
    "mode",
    [
        cudnn.reduction_mode.ADD,
        cudnn.reduction_mode.AMAX,
        cudnn.reduction_mode.MAX,
        cudnn.reduction_mode.MIN,
    ],
    ids=("add", "amax", "max", "min"),
)
@pytest.mark.parametrize(
    "combo,config_name,M,N,K",
    [
        (
            "nvfp4",
            "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
            128,
            128,
            256,
        ),
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
            256,
            256,
            512,
        ),
        (
            "nvfp4",
            "CONFIG_sm100_128x256x128_128x256x32_cluster4x2_2ctamma",
            512,
            512,
            512,
        ),
    ],
)
def test_block_scale_matmul_reduction_scalar(mode, combo, config_name, M, N, K):
    _run_bs_reduction_numeric(
        combo,
        config_name,
        M,
        N,
        K,
        mode,
        red_dims=[1, 1, 1],
        red_stride=None,
        ref_dims=(0, 1, 2),
    )


@_GPU
def test_block_scale_matmul_splitk_reduction():
    """The reduction atomics run in the reducer, once per output element."""
    _run_bs_reduction_numeric(
        "nvfp4", _SPLITK_BS_CFG, 256, 256, 4096, cudnn.reduction_mode.AMAX, red_dims=[1, 1, 1], red_stride=None, ref_dims=(0, 1, 2), split_k=4
    )


@_GPU
@pytest.mark.parametrize(
    "mode,red_dims,red_stride,ref_dims",
    [
        (cudnn.reduction_mode.ADD, [1, 1, 256], [0, 0, 2], (0, 1)),
        (cudnn.reduction_mode.AMAX, [1, 256, 1], [0, 2, 1], (0, 2)),
    ],
    ids=("add_per_col_strided_n", "amax_per_row_strided_m"),
)
def test_block_scale_matmul_reduction_strided_output(mode, red_dims, red_stride, ref_dims):
    _run_bs_reduction_numeric(
        "nvfp4",
        "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
        256,
        256,
        512,
        mode,
        red_dims,
        red_stride,
        ref_dims,
    )


@pytest.mark.cpu_only_test
def test_block_scale_matmul_reduction_rejects_int32():
    g = _build_block_scale_reduction_graph(
        128,
        128,
        256,
        cudnn.reduction_mode.ADD,
        [1, 1, 1],
        red_dtype=cudnn.data_type.INT32,
        red_compute_dtype=cudnn.data_type.INT32,
    )
    with pytest.raises(NotImplementedError, match="fp32 compute/output"):
        jit_from_cudnn_graph(g, **_kw("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"))


@_GPU
@pytest.mark.parametrize(
    "config_name",
    [
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_1ctamma",  # M-OOB with cgrp_m > 1
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x2_1ctamma",  # N tile/cluster > N
        "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",  # 2-CTA pair + acc-overlap
    ],
)
def test_nvfp4_oob_shape(config_name):
    """nvfp4 -> bf16 on an awkward shape (M=23, N=56, K=736): exercises
    ceil-padded SF descriptors + M/N/K OOB."""
    dev = "cuda"
    M, N, K, bs = 23, 56, 736, 16
    sf_k = K // bs
    Kp = ((sf_k + 3) // 4) * 4
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    torch.manual_seed(0)
    a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
    b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
    sfa_log = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
    sfb_log = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)

    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    A = g.tensor(
        name="A",
        dim=[1, M, K],
        stride=[M * K, K, 1],
        data_type=cudnn.data_type.FP4_E2M1,
    )
    B = g.tensor(
        name="B",
        dim=[1, K, N],
        stride=[K * N, 1, K],
        data_type=cudnn.data_type.FP4_E2M1,
    )
    SFA = g.tensor(
        name="SFA",
        dim=[1, M, sf_k],
        stride=[M * sf_k, sf_k, 1],
        data_type=cudnn.data_type.FP8_E4M3,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    SFB = g.tensor(
        name="SFB",
        dim=[1, sf_k, N],
        stride=[sf_k * N, 1, sf_k],
        data_type=cudnn.data_type.FP8_E4M3,
        reordering_type=cudnn.tensor_reordering.F8_128x4,
    )
    Ad = g.block_scale_dequantize(input=A, descale=SFA, block_size=[1, bs])
    Bd = g.block_scale_dequantize(input=B, descale=SFB, block_size=[bs, 1])
    C = g.matmul(A=Ad, B=Bd, name="mm")
    C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    compiled = _plan(g, **_kw(config_name))

    c = torch.zeros(1, M, N, dtype=torch.bfloat16, device=dev)
    compiled(
        _vp_bs(
            compiled,
            a_u8.view(torch.float4_e2m1fn_x2),
            b_u8.view(torch.float4_e2m1fn_x2),
            c,
            _to_blocked(sfa_log).view(1, 128, Kp),
            _to_blocked(sfb_log).view(1, 128, Kp),
        )
    )
    torch.cuda.synchronize()

    a_deq = _unpack_fp4(a_u8, lut).view(M, K) * sfa_log.float().repeat_interleave(bs, 1)
    b_deq = _unpack_fp4(b_u8, lut).view(N, K) * sfb_log.float().repeat_interleave(bs, 1)
    ref = (a_deq @ b_deq.t()).to(torch.bfloat16)
    torch.testing.assert_close(c[0], ref, atol=2e-1, rtol=2e-2)


# mxfp8 M-major A / N-major B (operand-major layouts). FP4 stays K-major only;
# the SF layout is unchanged — only the packed-data descriptor flips.
@_GPU
@pytest.mark.parametrize(
    "config_name,M,N,K",
    [
        ("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma", 128, 128, 256),
        (
            "CONFIG_sm100_128x256x128_128x256x32_cluster1x1_1ctamma",
            256,
            512,
            512,
        ),  # B has 2 N-groups
        (
            "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
            256,
            256,
            512,
        ),  # 2-CTA + overlap
    ],
)
def test_mxfp8_m_major_a_n_major_b(config_name, M, N, K):
    _run_mxfp8_mn_major_numeric(config_name, M, N, K)


def _run_mxfp8_mn_major_numeric(config_name, M, N, K):
    """mxfp8 with M-major A and N-major B vs the K-major torch reference (the
    same values re-laid-out, so the reference is unchanged)."""
    dev = "cuda"
    torch.manual_seed(0)
    bs = 32
    sf_k = K // bs

    # K-major data re-laid-out so A is M-contiguous, B N-contiguous (same values → same ref).
    a_rt = (torch.randn(1, M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    b_rt = (torch.randn(1, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    a_deq = a_rt.float()[0]
    b_deq = b_rt.float()[0]
    a_rt_m = a_rt.transpose(1, 2).contiguous().transpose(1, 2)  # M contiguous
    b_rt_n = b_rt.transpose(1, 2).contiguous().transpose(1, 2)  # N contiguous
    assert a_rt_m.stride() == (M * K, 1, M) and b_rt_n.stride() == (N * K, 1, N)

    sfa_log = _rand_e8m0((M, sf_k), dev)
    sfb_log = _rand_e8m0((N, sf_k), dev)

    g = _build_nvfp4_graph(
        M,
        N,
        K,
        block_size=bs,
        sf_dt=cudnn.data_type.FP8_E8M0,
        a_dt=cudnn.data_type.FP8_E4M3,
        a_major="m",
        b_major="n",
    )
    chain = analyze(g)
    assert chain.matmul.a_major == "m" and chain.matmul.b_major == "n"
    compiled = _plan(g, **_kw(config_name))

    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    compiled(
        _vp_bs(
            compiled,
            a_rt_m,
            b_rt_n,
            c,
            _to_blocked(sfa_log).view(1, M, sf_k),
            _to_blocked(sfb_log).view(1, N, sf_k),
        )
    )
    torch.cuda.synchronize()

    a_s = a_deq * sfa_log.float().repeat_interleave(bs, 1)
    b_s = b_deq * sfb_log.float().repeat_interleave(bs, 1)
    ref = (a_s @ b_s.t()).to(torch.float16)
    torch.testing.assert_close(c[0], ref, atol=2e-1, rtol=2e-2)


@requires_sm100
def test_fp4_rejects_non_k_major():
    """FP4 must be K-major — sub-byte packing mis-strides an M/N-major
    descriptor, so the compiler rejects it at JIT time."""
    M = N = K = 256
    for a_major, b_major in (("m", "k"), ("k", "n")):
        g = _build_nvfp4_graph(
            M,
            N,
            K,
            block_size=16,
            sf_dt=cudnn.data_type.FP8_E4M3,
            a_dt=cudnn.data_type.FP4_E2M1,
            a_major=a_major,
            b_major=b_major,
        )
        with pytest.raises(ValueError, match="must be K-major"):
            jit_from_cudnn_graph(g, **_kw("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"))


# sm103 (fp4 K=48B UTCOMMA, K-tile 384 B): config / registry / renderer unit
# tests (run anywhere), cute.compile smokes (any Blackwell GPU), and runtime
# numerics vs a torch reference (sm103 GPU only).

_CFG_128 = "CONFIG_sm103_128x128x384_128x128x48_cluster1x1"
_CFG_256 = "CONFIG_sm103_128x256x384_128x256x48_cluster1x1"

# The kernel compiles on any Blackwell-family GPU (the K=96 mode is an idesc
requires_sm103 = pytest.mark.skipif(
    _SM is None or not (103 <= _SM < 110),
    reason="sm103 block-scale kernels run only on 103 <= SM < 110, have " + ("none" if _SM is None else f"sm_{_SM}"),
)


def _sm103_kw(config_name, cta_group=1):
    return dict(config=dataclasses.replace(by_name(config_name), cta_group=cta_group))


@pytest.fixture
def _pretend_sm103(monkeypatch):
    from cudnn.gemm.frost import tile_config

    monkeypatch.setattr(C, "_current_arch", lambda: 103)
    monkeypatch.setattr(tile_config, "_sm_smem_budget_bytes", lambda device=None: 232448)


# Config catalog / geometry guards


@requires_sm100
def test_block_scale_sf_rule_is_on_the_instruction_tile() -> None:
    """The SF 128x4 swizzle rule is "each MMA instruction covers whole SF blocks",
    so it reads off mma_inst_m/n. The old cta_tile form let mma_inst_m=64 through."""
    from cudnn.gemm.frost.tile_config import validate_block_scale_config

    validate_block_scale_config(by_name("CONFIG_sm100_256x128x128_128x128x32_cluster1x1"), 16, 256)
    with pytest.raises(NotImplementedError) as e:
        # cta_tile_m % 128 == 0 but each instruction covers only half an SF block
        validate_block_scale_config(by_name("CONFIG_sm100_128x128x128_64x128x32_cluster1x1"), 16, 256)
    assert "mma_tile_m % 128" in str(e.value)


@pytest.mark.cpu_only_test
def test_catalog_has_sm103_geometries():
    sm103 = [c for c in CATALOG if c.pipeline == "sm103"]
    # 2 cta_n × (15 single-CTA clusters + 10 even-M CTA-pair clusters).
    assert len(sm103) == 50
    pat = re.compile(r"^CONFIG_sm103_128x(128|256)x384_128x(128|256)x48_cluster\d+x\d+_[12]ctamma$")
    for c in sm103:
        assert pat.match(c.name), c.name
        assert c.cta_tile_m == 128 and c.cta_tile_k_bytes == 384
        assert c.mma_tile_k_bytes == 48
    assert by_name(_CFG_128).geometry_name == "128x128x384_128x128x48_cluster1x1_1ctamma"


@pytest.mark.cpu_only_test
def test_config_families():
    """Validate the family-specific geometry constraints without changing requested axes."""

    def cfg(cls, pipeline, cta_tile_k_bytes, mma_tile_k_bytes):
        """Construct the exact tile geometry used by the surrounding family check."""
        # The pair families pin the warp tile to the CTA tile; the K axes are
        # what this test varies, so the derived counts follow them.
        return cls(
            pipeline=pipeline,
            cta_tile_m=128,
            cta_tile_n=128,
            cta_tile_k_bytes=cta_tile_k_bytes,
            warp_tile_m=128,
            warp_tile_n=128,
            warp_tile_k_bytes=cta_tile_k_bytes,
            mma_tile_m=128,
            mma_tile_n=128,
            mma_tile_k_bytes=mma_tile_k_bytes,
            mma_size_m=1,
            mma_size_n=1,
            mma_size_k=cta_tile_k_bytes // mma_tile_k_bytes,
            cga_size_m=1,
            cga_size_n=1,
            warps_per_cta=8,
            split_k_slices=1,
            swap_ab=False,
            **({"cta_group": 1} if "cta_group" in cls.__dataclass_fields__ else {}),
        )

    # 384-B K-tile is sm103-only; sm100 keeps the 128-B SWIZZLE_128B cap.
    with pytest.raises(NotImplementedError, match="cta_tile_k_bytes=384"):
        cfg(ConfigSm100, "sm100", 384, 48)
    cfg(ConfigSm103, "sm103", 384, 48)
    # The sm103 K axes are the FAMILY's, not free geometry -- wider or narrower
    # are the same rejection.
    for kb, mkb in ((512, 48), (128, 32)):
        with pytest.raises(NotImplementedError, match="fixes cta_tile_k_bytes=384"):
            cfg(ConfigSm103, "sm103", kb, mkb)
    # A raw base does NOT inherit the pin by naming the pipeline -- family facts
    # are ClassVars on the family class. It does not need to: the base is not the
    # family, so no template pairs with it (see the imposter in
    # test_select_template_dispatches_on_config_arch).
    assert not hasattr(TileConfig, "CTA_TILE_K_BYTES_FIXED")
    assert ConfigSm103.CTA_TILE_K_BYTES_FIXED == 384
    # The K-tile walks the MMA instruction, so it is a multiple of the CONFIG's
    # own K width: 96 B is three 32-byte instructions but not a whole number of
    # 64-byte ones.
    cfg(ConfigSm100, "sm100", 96, 32)
    with pytest.raises(NotImplementedError, match="mma_tile_k_bytes=64 must divide warp_tile_k_bytes=96"):
        cfg(ConfigSm100, "sm100", 96, 64)
    # Catalog entries carry their family class (the template-pairing key).
    assert all(isinstance(c, ConfigSm103) for c in CATALOG if c.pipeline == "sm103")
    assert all(isinstance(c, ConfigSm100) for c in CATALOG if c.pipeline == "sm100")


@pytest.mark.cpu_only_test
def test_validate_block_scale_config_arch_fork():
    """Apply the correct K-tile constraints for each block-scale pipeline."""
    validate_block_scale_config(by_name(_CFG_128), 16, 768)
    validate_block_scale_config(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1"), 16, 256)
    # A wrong-K sm103 config cannot even be CONSTRUCTED (family invariant),
    # so validate's arch fork only ever sees kb=384 for sm103.
    with pytest.raises(NotImplementedError, match="fixes cta_tile_k_bytes=384"):
        ConfigSm103(
            cta_tile_m=128,
            cta_tile_n=128,
            cta_tile_k_bytes=128,
            warp_tile_m=128,
            warp_tile_n=128,
            warp_tile_k_bytes=128,
            mma_tile_m=128,
            mma_tile_n=128,
            mma_tile_k_bytes=48,
            mma_size_m=1,
            mma_size_n=1,
            mma_size_k=128 // 48,
            cga_size_m=1,
            cga_size_n=1,
            warps_per_cta=8,
            split_k_slices=1,
            swap_ab=False,
            cta_group=1,
            pipeline="sm103",
        )


# Registry / template selection


def _bs_chain(combo="nvfp4", M=256, N=256, K=1536):
    is_fp4 = combo in ("nvfp4", "mxfp4")
    bs = 16 if combo == "nvfp4" else 32
    a_dt = cudnn.data_type.FP4_E2M1 if is_fp4 else cudnn.data_type.FP8_E4M3
    sf_dt = cudnn.data_type.FP8_E4M3 if combo == "nvfp4" else cudnn.data_type.FP8_E8M0
    return _build_nvfp4_graph(M, N, K, block_size=bs, sf_dt=sf_dt, a_dt=a_dt)


@pytest.mark.cpu_only_test
def test_select_template_dispatches_on_config_arch():
    """Select templates by the config family while preserving graph compatibility."""
    chain = analyze(_bs_chain())
    t103 = select_template(chain, by_name(_CFG_128))
    assert t103.file == "sm103_block_scale_matmul.py"
    from cudnn.gemm.frost.kernel_registry import PIPELINE_ARCH_RANGES

    assert PIPELINE_ARCH_RANGES[t103.pipeline] == ((103, 110),)
    t100 = select_template(chain, by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1"))
    assert t100.file == "sm100_block_scale_matmul.py"
    t103_2 = select_template(chain, by_name(_CFG_128))
    assert t103_2.file == "sm103_block_scale_matmul.py"
    # Pairing is by config CLASS (from the template's filename arch token): a
    # base TileConfig posing as sm103 matches no template. It also cannot even
    # spell sm103's K axes -- those are ClassVars on ConfigSm103, not facts
    # imported by writing the pipeline string.
    base_kw = dict(
        pipeline="sm103",
        cta_tile_m=128,
        cta_tile_n=128,
        cta_tile_k_bytes=128,
        warp_tile_m=128,
        warp_tile_n=128,
        warp_tile_k_bytes=128,
        mma_tile_m=128,
        mma_tile_n=128,
        mma_tile_k_bytes=32,
        mma_size_m=1,
        mma_size_n=1,
        mma_size_k=4,
        cga_size_m=1,
        cga_size_n=1,
        warps_per_cta=8,
        split_k_slices=1,
        swap_ab=False,
    )
    imposter = TileConfig(**base_kw)
    # It could not even be asked for sm103's fixed K width: that is a ClassVar
    # on ConfigSm103, and the base declares none.
    assert not hasattr(TileConfig, "MMA_TILE_K_BYTES") and ConfigSm103.MMA_TILE_K_BYTES == (48,)
    with pytest.raises(ValueError, match="no kernel template"):
        select_template(chain, imposter)


@pytest.mark.cpu_only_test
def test_sm103_template_rejects_mxfp8(_pretend_sm103):
    """mxfp8 is absent from the sm103 family's MMA_TYPE_SUPPORT existence set
    (the K=48B UTCOMMA has no fp8 variant) — expressed as data, not code."""
    chain = analyze(_bs_chain(combo="mxfp8", K=512))
    tmpl = next(t for t in TEMPLATES if t.pipeline == "sm103" and t.graph_type is GraphType.BLOCK_SCALE_MATMUL)
    reason = tmpl.accepts(chain, by_name(_CFG_128))
    assert reason is not None and "sm103" in reason and "does not support" in reason


@pytest.mark.cpu_only_test
def test_sm103_template_accepts_fp4(_pretend_sm103):
    tmpl = next(t for t in TEMPLATES if t.pipeline == "sm103" and t.graph_type is GraphType.BLOCK_SCALE_MATMUL)
    for combo in ("nvfp4", "mxfp4"):
        chain = analyze(_bs_chain(combo=combo))
        assert tmpl.accepts(chain, by_name(_CFG_128)) is None
        assert tmpl.accepts(chain, by_name(_CFG_256)) is None


@pytest.mark.cpu_only_test
def test_mma_gpu_arch_special_cases(monkeypatch):
    """Most combos are arch-free (template family gate decides); the rare
    instruction-level exceptions live in MMA_GPU_ARCH_SPECIAL_CASES — int8
    UTCIMMA exists only on SM 100 / SM 110, NOT on other family members."""
    from types import SimpleNamespace

    from cudnn.gemm.frost import kernel_registry as kr

    int8_chain = SimpleNamespace(has_moe=False, matmul=SimpleNamespace(a_dtype="int8", b_dtype="int8", accum_dtype="int32"))
    monkeypatch.setattr(C, "_current_arch", lambda: 103)
    assert "exists only on" in kr.mma_arch_reject(int8_chain, kr.GraphType.MATMUL, "sm100")
    for ok_sm in (100, 110):
        monkeypatch.setattr(C, "_current_arch", lambda v=ok_sm: v)
        assert kr.mma_arch_reject(int8_chain, kr.GraphType.MATMUL, "sm100") is None
    # Mixed MXFP8/MXFP4 is a baseline SM100 block-scale MMA encoding (K32); Rubin adds
    # a K64 form, but the MMA type itself needs no narrow arch exception.
    mixed_chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=_DT_E8M0, a_dt=_DT_FP4, b_dt=_DT_E4M3))
    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    assert kr.mma_arch_reject(mixed_chain, kr.GraphType.BLOCK_SCALE_MATMUL, "sm100") is None
    monkeypatch.setattr(C, "_current_arch", lambda: 107)
    assert kr.mma_arch_reject(mixed_chain, kr.GraphType.BLOCK_SCALE_MATMUL, "sm100") is None
    # A family-portable combo is arch-free at this gate (stage 0 handles GPUs).
    bf16_chain = SimpleNamespace(has_moe=False, matmul=SimpleNamespace(a_dtype="bf16", b_dtype="bf16", accum_dtype="fp32"))
    monkeypatch.setattr(C, "_current_arch", lambda: 90)
    assert kr.mma_arch_reject(bf16_chain, kr.GraphType.MATMUL, "sm100") is None


@pytest.mark.cpu_only_test
def test_jit_rejects_wrong_active_arch(monkeypatch):
    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    with pytest.raises(NotImplementedError, match=r"103 <= SM < 110.*sm_100"):
        jit_from_cudnn_graph(_bs_chain(), **_sm103_kw(_CFG_128))


@pytest.mark.cpu_only_test
def test_sm103_rejects_multi_mma_m():
    """The sm103 chunk pipeline has NOT been adapted to a CTA tile spanning
    several MMA instructions along M: it miscomputes (A reads unwritten SMEM in
    K) and its ab_stages budget under-counts, so cta_tile_m=256 also overruns the
    SMEM cap. Both are silent-wrong / launch-fail.

    How many MMA instructions a CTA tile may span is GEOMETRY, so the bound is a
    family fact on the config class -- the split geometry cannot be built at all,
    the way sm103's fixed K axes cannot. Raise `MMA_SIZE_M_MAX` when it is fixed."""
    from cudnn.gemm.frost.tile_config import ConfigSm100, ConfigSm103

    assert ConfigSm103.MMA_SIZE_M_MAX == 1
    with pytest.raises(NotImplementedError, match="MMA instruction"):
        by_name("CONFIG_sm103_256x128x384_128x128x48_cluster1x1")
    assert by_name(_CFG_128).mma_size_m == 1
    # The other pipelines DO implement it — the bound is sm103-specific.
    assert ConfigSm100.MMA_SIZE_M_MAX == 4
    assert by_name("CONFIG_sm100_256x128x128_128x128x32_cluster1x1_1ctamma").mma_size_m == 2


@requires_sm103
def test_sm103_multi_mma_m_is_declined_not_miscomputed():
    """The bound reaches the JIT path, so the geometry raises instead of running
    -- it raises while the config is being BUILT, before any template is picked."""
    with pytest.raises(NotImplementedError, match="MMA instruction"):
        jit_from_cudnn_graph(_bs_chain(), **_sm103_kw("CONFIG_sm103_256x128x384_128x128x48_cluster1x1"))


@pytest.mark.cpu_only_test
def test_tma_alignment_unified():
    """ONE alignment rule for every pipeline: contiguous extent × elem bits
    must be a multiple of 128 (the TMA 16-byte stride encode)."""
    rej = C._tma_alignment_reject
    assert rej("fp4_e2m1", "fp4_e2m1", "k", "k", 128, 128, 1024) is None
    assert "K % 32" in rej("fp4_e2m1", "fp4_e2m1", "k", "k", 128, 128, 1040)
    assert rej("fp8_e4m3", "fp8_e4m3", "k", "k", 128, 128, 1040) is None  # 1040 % 16 == 0
    assert "K % 16" in rej("fp8_e4m3", "fp8_e4m3", "k", "k", 128, 128, 1032)
    assert "K % 8" in rej("bf16", "bf16", "k", "k", 128, 128, 1004)
    # MN-major operands are gated on their OWN contiguous extent, not K.
    assert "M % 16" in rej("fp8_e4m3", "fp8_e4m3", "m", "k", 200, 128, 512)
    assert rej("fp8_e4m3", "fp8_e4m3", "m", "k", 208, 128, 512) is None


@requires_sm100
def test_sm103_rejects_misaligned_runtime_k(_pretend_sm103):
    """The kernel is shape-agnostic — the graph may be aligned while the CALL
    carries a misaligned K. The unified runtime gate must reject before any
    launch. (Partial K-tiles — K % 768 != 0 — are legal; see the K=4096
    numerics case.)"""
    M, N = 128, 128
    g = _bs_chain(M=M, N=N, K=1536)  # aligned graph → JIT succeeds
    compiled = _plan(g, **_sm103_kw(_CFG_128))
    K = 1040  # runtime K % 32 == 16
    dev = "cuda"
    sf_k = (K // 16 + 3) // 4 * 4
    a = torch.zeros(1, M, K // 2, dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    b = torch.zeros(1, N, K // 2, dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    sfa = torch.zeros(1, M, sf_k, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    sfb = torch.zeros(1, N, sf_k, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="K % 32"):
        compiled(_vp_bs(compiled, a, b, c, sfa, sfb))


# End-to-end numerics (sm103 GPU only)


def _run_sm103_numeric(combo, config_name, M, N, K, cta_group=1, split_k=1):
    dev = "cuda"
    torch.manual_seed(0)
    bs = 16 if combo == "nvfp4" else 32
    sf_k = K // bs
    a_dt = cudnn.data_type.FP4_E2M1
    sf_dt = cudnn.data_type.FP8_E4M3 if combo == "nvfp4" else cudnn.data_type.FP8_E8M0

    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
    b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
    a_rt = a_u8.view(torch.float4_e2m1fn_x2)
    b_rt = b_u8.view(torch.float4_e2m1fn_x2)
    a_deq = _unpack_fp4(a_u8, lut).view(M, K)
    b_deq = _unpack_fp4(b_u8, lut).view(N, K)

    if combo == "nvfp4":
        sfa_log = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb_log = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)
    else:
        sfa_log = _rand_e8m0((M, sf_k), dev)
        sfb_log = _rand_e8m0((N, sf_k), dev)

    g = _build_nvfp4_graph(M, N, K, block_size=bs, sf_dt=sf_dt, a_dt=a_dt)
    compiled = _plan(g, config=dataclasses.replace(by_name(config_name), cta_group=cta_group, split_k_slices=split_k))
    assert compiled.block_scale
    assert (compiled.chain.block_scale.sf_dtype, compiled.chain.block_scale.block_size) == (_DTYPE_FROM_CUDNN[sf_dt], bs)
    ws, _ws_buf = _splitk_workspace(compiled)

    # The F8_128x4 reorder pads to 128-row × 4-SF blocks; view with the
    # padded dims (matters for M/N not multiples of 128).
    mp = (M + 127) // 128 * 128
    np_ = (N + 127) // 128 * 128
    kp = (sf_k + 3) // 4 * 4
    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    compiled(
        _vp_bs(
            compiled,
            a_rt,
            b_rt,
            c,
            _to_blocked(sfa_log).view(1, mp, kp),
            _to_blocked(sfb_log).view(1, np_, kp),
        ),
        workspace=ws,
    )
    torch.cuda.synchronize()

    a_s = a_deq * sfa_log.float().repeat_interleave(bs, 1)
    b_s = b_deq * sfb_log.float().repeat_interleave(bs, 1)
    ref = (a_s @ b_s.t()).to(torch.float16)
    torch.testing.assert_close(c[0], ref, atol=2e-1, rtol=2e-2)


@requires_sm103
@pytest.mark.parametrize(
    "combo,config_name,shape",
    [
        ("nvfp4", _CFG_128, (256, 256, 1536)),
        ("nvfp4", _CFG_128, (255, 384, 768)),  # M-OOB + multi-tile N
        ("nvfp4", _CFG_128, (256, 256, 4096)),  # partial K-tile (4096 % 768 != 0)
        ("nvfp4", _CFG_256, (256, 512, 1536)),  # N=256 tile + acc overlap
        ("mxfp4", _CFG_128, (256, 256, 1536)),
        ("mxfp4", _CFG_128, (384, 256, 2304)),
        ("mxfp4", _CFG_128, (256, 256, 4096)),  # partial K-tile
    ],
    ids=lambda v: v if isinstance(v, str) else "x".join(map(str, v)),
)
def test_sm103_block_scale_matmul_numerics(combo, config_name, shape):
    _run_sm103_numeric(combo, config_name, *shape)


@requires_sm103
@pytest.mark.parametrize(
    "combo,config_name,shape",
    [
        ("nvfp4", "CONFIG_sm103_128x128x384_128x128x48_cluster2x1", (512, 512, 1536)),
        ("nvfp4", "CONFIG_sm103_128x128x384_128x128x48_cluster2x2", (512, 512, 1536)),
        ("nvfp4", "CONFIG_sm103_128x256x384_128x256x48_cluster2x1", (512, 512, 1536)),
        ("nvfp4", "CONFIG_sm103_128x128x384_128x128x48_cluster2x1", (255, 384, 4096)),  # M-OOB + partial K
        ("mxfp4", "CONFIG_sm103_128x128x384_128x128x48_cluster2x1", (512, 512, 2304)),
    ],
    ids=lambda v: v if isinstance(v, str) else "x".join(map(str, v)),
)
def test_sm103_block_scale_matmul_numerics_2ctamma(combo, config_name, shape):
    _run_sm103_numeric(combo, config_name, *shape, cta_group=2)


@requires_sm103
@pytest.mark.parametrize(
    "config_name,cta_group,shape,S",
    [
        (_CFG_128, 1, (256, 256, 4096), 3),  # partial K-tile lands in the last slice
        ("CONFIG_sm103_128x256x384_128x256x48_cluster2x1", 2, (512, 512, 6144), 7),
    ],
    ids=("S3-partialK", "2ctamma-S7"),
)
def test_sm103_block_scale_matmul_splitk_numerics(config_name, cta_group, shape, S):
    _run_sm103_numeric("nvfp4", config_name, *shape, cta_group=cta_group, split_k=S)


@requires_sm103
@pytest.mark.parametrize(
    "cluster,M,N",
    [
        ("cluster2x1", 512, 512),
        ("cluster1x2", 512, 512),
        ("cluster2x2", 512, 512),
        # Large clusters (shared sm100 enumeration); shapes sized so the grid
        # holds at least one full cluster per axis.
        ("cluster1x4", 512, 1024),
        ("cluster4x1", 1024, 512),
        ("cluster4x4", 1024, 1024),
        ("cluster8x1", 2048, 512),
        ("cluster16x1", 2048, 512),
    ],
)
def test_sm103_block_scale_matmul_clusters(cluster, M, N):
    _run_sm103_numeric("nvfp4", f"CONFIG_sm103_128x128x384_128x128x48_{cluster}", M, N, 1536)


@requires_sm100
@pytest.mark.parametrize("M,N", [(64, 4096), (4096, 64), (128, 128), (4096, 4096)])
def test_auto_config_is_accepted_by_the_registry(M, N):
    """``select_config`` is a second decision path that does not consult the
    registry funnel, so its pick can be one the funnel rejects — the graph then
    fails to build and falls back to native cuDNN with only an INFO log. Block
    scale is the narrow case: the F8_128x4 SF swizzle needs 128-multiple tiles,
    so the plain 32/64 ladder is illegal. Pin the invariant the funnel owns:
    whatever the heuristic picks must be in ``candidates(chain)``."""
    from cudnn.gemm.frost.kernel_registry import candidates, preferred_pipeline
    from cudnn.gemm.frost.tile_config import as_pipeline, select_config

    chain = analyze(_build_nvfp4_graph(M, N, 512))
    assert chain.has_block_scale
    cfg = select_config(chain.matmul.M, chain.matmul.N, chain.num_gemms, block_scale=chain.has_block_scale)
    cfg = as_pipeline(cfg, preferred_pipeline(chain))  # the config build_gemm_plan actually builds
    accepted = {c.name for _t, c in candidates(chain)}
    assert accepted, "the registry accepts no geometry at all for this chain"
    assert cfg.name in accepted, f"select_config picked {cfg.name!r}, which the registry rejects for this graph"


# --- SF blob packing guard -------------------------------------------------
# The templates rebuild the F8_128x4 layout from the SF BASE POINTER alone (a
# packed run of 512-B atoms, 128 rows x 4 SF-K), so a blob that is not one dense
# byte run of that size is read out of bounds and silently miscomputes. Padded
# graph descriptors alone cannot guarantee the runtime blob's storage span;
# the call site must check it too.
_SF_GUARD_CFG = "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"


def _sf_guard_case(M, N, K, kind):
    """Returns (compiled, variant-pack args, expect_reject)."""
    dev = "cuda"
    torch.manual_seed(0)
    bs, sf_k = 16, K // 16
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
    b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
    a_rt, b_rt = a_u8.view(torch.float4_e2m1fn_x2), b_u8.view(torch.float4_e2m1fn_x2)
    sfa_log = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
    sfb_log = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)
    sfa_ok = _to_blocked(sfa_log).view(1, -1, sf_k)
    sfb_ok = _to_blocked(sfb_log).view(1, -1, sf_k)

    if kind == "packed":
        sfa = sfa_ok
    elif kind == "padded_slice":
        arena = torch.zeros(1, sfa_ok.shape[1], sf_k + 4, dtype=torch.uint8, device=dev)
        arena[:, :, :sf_k] = sfa_ok.reshape(1, -1, sf_k).view(torch.uint8)
        sfa = arena[:, :, :sf_k].view(torch.float8_e4m3fn)
    elif kind == "undersized":
        sfa = sfa_log.reshape(1, M, sf_k).clone()
    elif kind == "arena_row_slice":
        rows = sfa_ok.shape[1]
        arena = torch.zeros(1, 2 * rows, sf_k, dtype=torch.uint8, device=dev)
        arena[:, rows:, :] = sfa_ok.reshape(1, -1, sf_k).view(torch.uint8)
        sfa = arena[:, rows:, :].view(torch.float8_e4m3fn)
    else:
        raise AssertionError(kind)

    g = _build_nvfp4_graph(M, N, K, block_size=bs)
    compiled = _plan(g, **_kw(_SF_GUARD_CFG))
    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    return compiled, _vp_bs(compiled, a_rt, b_rt, c, sfa, sfb_ok)


@requires_sm100
@pytest.mark.parametrize(
    "M,K,kind,rejected",
    [
        (256, 512, "packed", False),
        (256, 512, "arena_row_slice", False),
        (256, 512, "padded_slice", True),
        (192, 512, "undersized", True),
    ],
)
def test_sf_blob_must_be_packed(M, K, kind, rejected):
    compiled, vp = _sf_guard_case(M, 256, K, kind)
    if rejected:
        with pytest.raises(ValueError, match="F8_128x4 scale factors must be a packed blob"):
            compiled(vp)
    else:
        compiled(vp)
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# sm107 block-scale pipeline (the sm100 pipeline on the 64-byte-K MMA)
# ---------------------------------------------------------------------------

_SM107_128 = "CONFIG_sm100_128x128x128_128x128x64_cluster1x1"
_SM107_256 = "CONFIG_sm100_128x256x128_128x256x64_cluster1x1"


@pytest.fixture
def _pretend_sm107(monkeypatch):
    monkeypatch.setattr(C, "_current_arch", lambda: 107)


def _sm107_kw(config_name, cta_group=1):
    return dict(config=dataclasses.replace(by_name(config_name), cta_group=cta_group))


@pytest.mark.cpu_only_test
def test_catalog_carries_both_mma_k_widths():
    """The 64-byte MMA K is a geometry AXIS of the sm100 family, crossed over the
    same M / N / cluster enumeration as the 32-byte one — not a family of its own."""
    sm100 = [c for c in CATALOG if c.pipeline == "sm100"]
    by_width = {32: [], 64: []}
    for c in sm100:
        by_width[c.mma_tile_k_bytes].append(c)
    assert len(by_width[32]) == len(by_width[64]) > 0

    # Same geometry, different width -> same name modulo the MMA-inst K token.
    def strip(c):
        return (c.cta_tile_mn, c.cga_size_mn, c.cta_tile_k_bytes, c.mma_tile_m, c.mma_size_m)

    assert {strip(c) for c in by_width[32]} == {strip(c) for c in by_width[64]}
    assert all(isinstance(c, ConfigSm100) for c in sm100)
    assert by_name(_SM107_128).geometry_name == "128x128x128_128x128x64_cluster1x1_1ctamma"
    assert by_name(_SM107_128).mma_tile_k_bytes == 64
    # The K-tile walks the instruction, so it is always a multiple of the width.
    assert all(c.cta_tile_k_bytes % c.mma_tile_k_bytes == 0 for c in CATALOG)


@pytest.mark.cpu_only_test
def test_a_pipeline_that_fixes_its_k_width_still_does():
    """Folding sm107 in widened sm100 to {32, 64}; it did not make the axis free
    for families whose MMA instruction dictates it."""

    def cfg(cls, pipeline, cta_tile_k_bytes, mma_tile_k_bytes):
        """Construct the exact tile geometry used by the surrounding family check."""
        return cls(
            pipeline=pipeline,
            cta_tile_m=128,
            cta_tile_n=128,
            cta_tile_k_bytes=cta_tile_k_bytes,
            warp_tile_m=128,
            warp_tile_n=128,
            warp_tile_k_bytes=cta_tile_k_bytes,
            mma_tile_m=128,
            mma_tile_n=128,
            mma_tile_k_bytes=mma_tile_k_bytes,
            mma_size_m=1,
            mma_size_n=1,
            mma_size_k=cta_tile_k_bytes // mma_tile_k_bytes,
            cga_size_m=1,
            cga_size_n=1,
            warps_per_cta=8,
            split_k_slices=1,
            swap_ab=False,
            cta_group=1,
        )

    cfg(ConfigSm103, "sm103", 384, 48)
    for bad in (32, 64):
        with pytest.raises(NotImplementedError, match=r"sm103 issues mma_tile_k_bytes \[48\]"):
            cfg(ConfigSm103, "sm103", 384, bad)
    # sm100 takes either width, and nothing else.
    cfg(ConfigSm100, "sm100", 128, 32)
    cfg(ConfigSm100, "sm100", 128, 64)
    with pytest.raises(NotImplementedError, match=r"sm100 issues mma_tile_k_bytes \[32, 64\]"):
        cfg(ConfigSm100, "sm100", 128, 48)


@pytest.mark.cpu_only_test
def test_k64_geometry_pairs_with_the_sm100_template(_pretend_sm107):
    """The 64-byte MMA-inst K is a geometry axis of the sm100 family, not a
    family of its own — both widths render from the same template."""
    chain = analyze(_bs_chain())
    for cta_group in (1, 2):
        cfg = by_name(_SM107_128 if cta_group == 1 else "CONFIG_sm100_128x128x128_128x128x64_cluster2x1")
        tmpl = select_template(chain, cfg)
        assert tmpl.file == "sm100_block_scale_matmul.py"
        assert tmpl.accepts(chain, cfg) is None
    sm100_cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1")
    assert select_template(chain, sm100_cfg).file == "sm100_block_scale_matmul.py"


@pytest.mark.cpu_only_test
def test_k64_is_rejected_on_older_blackwell(monkeypatch):
    """The width is SILICON: the gate reads the ACTIVE arch, not the family."""
    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    with pytest.raises(NotImplementedError, match="107 <= SM < 110"):
        validate_block_scale_config(by_name(_SM107_128), 16, 256)
    # the 32-byte width is unaffected on the same GPU
    validate_block_scale_config(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1"), 16, 256)


@requires_sm107
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize(
    "config_name,cta_group",
    [
        (_SM107_128 + "_1ctamma", 1),
        (_SM107_256 + "_1ctamma", 1),
        ("CONFIG_sm100_128x128x128_128x128x64_cluster1x2_1ctamma", 1),
        ("CONFIG_sm100_128x128x128_128x128x64_cluster2x1_2ctamma", 2),
        ("CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma", 2),
        ("CONFIG_sm100_128x256x128_128x256x64_cluster2x2_2ctamma", 2),
    ],
    ids=lambda v: v if isinstance(v, str) else f"cta{v}",
)
def test_sm107_block_scale_matmul_numerics(combo, config_name, cta_group):
    _run_bs_numeric(combo, config_name, 256, 256, 512)


@requires_sm100
@pytest.mark.parametrize("fp8_on_a", [True, False], ids=["mxfp8_x_mxfp4", "mxfp4_x_mxfp8"])
@pytest.mark.parametrize("fp8_torch_dt,fp8_cudnn_dt", [(torch.float8_e4m3fn, _DT_E4M3), (torch.float8_e5m2, _DT_E5M2)])
@pytest.mark.parametrize("fp8_mn_major", [False, True], ids=["k_major", "mn_major"])
@pytest.mark.parametrize(
    "config_name",
    [
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma",
        pytest.param(_SM107_128 + "_1ctamma", marks=requires_sm107),
        pytest.param("CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma", marks=requires_sm107),
    ],
)
def test_mixed_mxfp8_mxfp4_numerics(fp8_on_a, fp8_torch_dt, fp8_cudnn_dt, fp8_mn_major, config_name):
    """K32 padded and Rubin K64 native-packed mixed block-scale MMA, both operand orders."""
    dev = "cuda"
    torch.manual_seed(0)
    M = N = 256
    K = 512
    bs = 32
    sf_k = K // bs
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)

    fp8_a = (torch.randn(1, M, K, device=dev) * 0.5).to(fp8_torch_dt)
    fp8_b = (torch.randn(1, N, K, device=dev) * 0.5).to(fp8_torch_dt)
    fp4_a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
    fp4_b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
    fp4_a = fp4_a_u8.view(torch.float4_e2m1fn_x2)
    fp4_b = fp4_b_u8.view(torch.float4_e2m1fn_x2)

    if fp8_on_a:
        a_rt, a_ref, a_dt = fp8_a, fp8_a.float().view(M, K), fp8_cudnn_dt
        b_rt, b_ref, b_dt = fp4_b, _unpack_fp4(fp4_b_u8, lut).view(N, K), _DT_FP4
        if fp8_mn_major:
            a_rt = a_rt.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        a_rt, a_ref, a_dt = fp4_a, _unpack_fp4(fp4_a_u8, lut).view(M, K), _DT_FP4
        b_rt, b_ref, b_dt = fp8_b, fp8_b.float().view(N, K), fp8_cudnn_dt
        if fp8_mn_major:
            b_rt = b_rt.transpose(1, 2).contiguous().transpose(1, 2)

    sfa_log = _rand_e8m0((M, sf_k), dev)
    sfb_log = _rand_e8m0((N, sf_k), dev)
    g = _build_nvfp4_graph(
        M,
        N,
        K,
        block_size=bs,
        sf_dt=_DT_E8M0,
        a_dt=a_dt,
        b_dt=b_dt,
        a_major="m" if fp8_on_a and fp8_mn_major else "k",
        b_major="n" if not fp8_on_a and fp8_mn_major else "k",
    )
    compiled = _plan(g, **_kw(config_name))
    assert compiled.chain.block_scale.mma_block_scale_kind == "MXF8F6F4"

    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    compiled(
        _vp_bs(
            compiled,
            a_rt,
            b_rt,
            c,
            _to_blocked(sfa_log).view(1, M, sf_k),
            _to_blocked(sfb_log).view(1, N, sf_k),
        )
    )
    torch.cuda.synchronize()

    a_deq = a_ref * sfa_log.float().repeat_interleave(bs, 1)
    b_deq = b_ref * sfb_log.float().repeat_interleave(bs, 1)
    torch.testing.assert_close(c[0], (a_deq @ b_deq.t()).to(torch.float16), atol=2e-1, rtol=2e-2)


@requires_sm107
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("cta_group", [1, 2])
@pytest.mark.parametrize("cta_m,cta_n", [(128, 256), (256, 128), (256, 256), (512, 128)])
def test_sm107_block_scale_matmul_multi_mma_m(combo, cta_group, cta_m, cta_n):
    """The CTA tile spanning several MMA instructions along M, on the 64-byte-K
    pipeline. This is where the two SF regions stop agreeing: at nvfp4 a scale
    word spans word_atoms=2 atoms, and SFA is indexed per M block (one MMA
    instruction covers one 128-row block, so its word must be contiguous) while
    SFB is walked across all N blocks by one instruction. Both layouts collapse
    to the same addresses at a single block, so only cta_m/cta_n = 256 tells
    them apart -- 256x256 is the case where both regions split at once."""
    cluster = "cluster1x1" if cta_group == 1 else "cluster2x1"
    suffix = "1ctamma" if cta_group == 1 else "2ctamma"
    geometry = f"CONFIG_sm100_{cta_m}x{cta_n}x128_128x{cta_n}x64_{cluster}"
    assert by_name(geometry).mma_size_m == cta_m // 128
    _run_bs_numeric(combo, f"{geometry}_{suffix}", cta_m * cta_group if cta_m == 512 else 256, 256, 512)


@requires_sm107
@pytest.mark.parametrize(
    "combo,config_name,M,N,K",
    [
        ("nvfp4", _SM107_128 + "_1ctamma", 256, 384, 768),  # multi-tile N
        ("mxfp4", _SM107_256 + "_1ctamma", 256, 256, 4096),  # many K-tiles
        ("mxfp8", "CONFIG_sm100_128x128x128_128x128x64_cluster2x1_2ctamma", 384, 512, 256),
        ("nvfp4", "CONFIG_sm100_128x128x128_128x128x64_cluster4x1_2ctamma", 1024, 512, 512),
        ("nvfp4", "CONFIG_sm100_128x128x128_128x128x64_cluster1x4_1ctamma", 512, 1024, 512),
        # The MIXED row (e4m3 A x e2m1 B, E8M0 / 32) beyond its single 256x256x512 case: the gated
        # attention block's forced stage-(1) config in BOTH MMA K forms (K32 padded E2M1, Rubin K64
        # native-packed), a tail M, a multi-tile N and a deep K -- the shapes its numerics are read at.
        ("mxfp8_x_mxfp4", "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma", 1000, 512, 4096),
        ("mxfp8_x_mxfp4", "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma", 1000, 512, 4096),
        ("mxfp8_x_mxfp4", _SM107_128 + "_1ctamma", 256, 384, 768),
        ("mxfp8_x_mxfp4", "CONFIG_sm100_128x128x128_128x128x64_cluster4x1_2ctamma", 1024, 512, 512),
    ],
    ids=lambda v: v if isinstance(v, str) else str(v),
)
def test_sm107_block_scale_matmul_shapes_and_clusters(combo, config_name, M, N, K):
    _run_bs_numeric(combo, config_name, M, N, K)


@requires_sm107
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "config_name",
    [
        "CONFIG_sm100_128x128x128_128x128x64_cluster4x1_2ctamma",
        "CONFIG_sm100_128x128x128_128x128x64_cluster4x2_2ctamma",
        "CONFIG_sm100_256x256x128_128x256x64_cluster2x4_2ctamma",
        "CONFIG_sm100_128x128x128_128x128x64_cluster4x1_1ctamma",
        "CONFIG_sm100_128x128x128_128x128x64_cluster1x4_1ctamma",
        "CONFIG_sm100_128x128x128_128x128x64_cluster2x2_1ctamma",
    ],
)
def test_sm107_block_scale_mixed_cga(combo, config_name):
    """Mixed CGA rides along with no caller change: any config whose cluster is
    wider than the MMA mode's minimum launches it as the PREFERRED shape plus that
    minimum as the fallback. The tile decomposition is the identity map for either
    cluster shape, so both kinds cover the problem exactly once; only the multicast
    masks, mbarrier arrival counts and rank math follow the shape the CTA actually
    landed in. M is large enough that the grid outruns what the preferred clusters
    hold resident, which is when the device substitutes the fallback shape."""
    cta_group = 2 if config_name.endswith("_2ctamma") else 1
    cfg = by_name(config_name)
    assert C._mixed_cga_fallback(cfg, "sm100_block_scale_matmul.py") == (cta_group, 1, 1)
    _run_bs_numeric(combo, config_name, 1920, 1920, 512)


@requires_sm107
@pytest.mark.parametrize("cta_group", [1, 2])
def test_mixed_cga_fallback_is_the_mma_mode_minimum(cta_group):
    """The fallback shape is derived, never passed: one CTA for a 1-CTA MMA, the
    pair for a 2-CTA one — and a config already AT that minimum has nothing to
    fall back to, so it launches as a plain fixed cluster."""
    tmpl = "sm100_block_scale_matmul.py"
    wide = by_name(f"CONFIG_sm100_128x128x128_128x128x64_cluster4x2_{cta_group}ctamma")
    assert C._mixed_cga_fallback(wide, tmpl) == (cta_group, 1, 1)
    minimal = by_name(f"CONFIG_sm100_128x128x128_128x128x64_cluster{cta_group}x1_{cta_group}ctamma")
    assert C._mixed_cga_fallback(minimal, tmpl) is None


@requires_sm107
def test_mixed_cga_is_off_where_it_cannot_be_honored(monkeypatch):
    """Every gate is a fact, not a knob: the GPU's ability to substitute clusters,
    whether the template consumes the fallback constant at all (an unported one
    would hang — its cluster constants are baked to the preferred shape), and
    whether the config pins the N-super-block walk (not invariant across the two
    cluster shapes)."""
    wide = by_name("CONFIG_sm100_128x128x128_128x128x64_cluster4x2_2ctamma")
    sm107_tmpl = "sm100_block_scale_matmul.py"
    assert C._mixed_cga_fallback(wide, sm107_tmpl) == (2, 1, 1)

    # Template that never reads the constant -> no fallback attached. The MoE
    # ones stay that way: their fixed-grid persistent scheduler strides by a
    # host-computed cluster count, which mixed clusters invalidate.
    moe_tmpl = "sm100_moe_grouped_block_scale_matmul_fwd.py"
    assert not C._template_reads_fallback_cluster(moe_tmpl)
    assert C._mixed_cga_fallback(wide, moe_tmpl) is None

    # Substitution is a floor, not a range: every part from SM 10.0 up can do it.
    assert C._mixed_cga_supported(100) and C._mixed_cga_supported(110)
    # A pre-Blackwell part -> plain fixed cluster, as before.
    monkeypatch.setattr(C, "_current_arch", lambda: 90)
    assert not C._mixed_cga_supported()
    assert C._mixed_cga_fallback(wide, sm107_tmpl) is None
    monkeypatch.undo()

    # The escape hatch for A/B measurement.
    monkeypatch.setenv("CUDNN_FROST_DISABLE_MIXED_CGA", "1")
    assert C._mixed_cga_fallback(wide, sm107_tmpl) is None


@requires_sm107
def test_mixed_cga_ported_templates_attach_a_fallback():
    """A ported template on a wide-cluster config launches with both shapes and
    still computes the same result; an unported one renders exactly as it did
    before mixed CGA existed."""
    sm100_cfg = "CONFIG_sm100_128x128x128_128x128x32_cluster4x2_2ctamma"
    _run_bs_numeric("nvfp4", sm100_cfg, 512, 512, 512)
    g = _build_nvfp4_graph(256, 256, 512)
    src = _plan(g, **_kw(sm100_cfg)).generated_path.read_text()
    assert "fallback_cluster=fallback_cluster_shape_mnk" in src
    assert "fallback_cluster_shape_mnk = (2, 1, 1)" in src
    # What makes the tile walk the identity map for BOTH shapes: the renderer
    # pins the N-super-block width, so _auto_swizzle_w const-folds to 1.
    assert "tile_swizzle_n = 1" in src

    # Already-minimal cluster -> nothing to fall back to, plain fixed launch.
    minimal_cfg = "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"
    src = _plan(_build_nvfp4_graph(256, 256, 512), **_kw(minimal_cfg)).generated_path.read_text()
    assert "fallback_cluster_shape_mnk = None" in src


@requires_sm107
@pytest.mark.parametrize(
    "config_name",
    [
        _SM107_128 + "_1ctamma",
        "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_1ctamma",  # M-OOB with cgrp_m > 1
        "CONFIG_sm100_128x128x128_128x128x64_cluster1x2_1ctamma",  # N tile/cluster > N
        "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma",  # 2-CTA pair
    ],
)
def test_sm107_nvfp4_oob_shape(config_name):
    """M=23, N=56, K=736 — ceil-padded SF descriptors + M/N/K OOB, on the
    64-byte-K MMA (the last K-tile is only 736 % 256 = 224 elements)."""
    test_nvfp4_oob_shape(config_name)


@requires_sm107
@pytest.mark.parametrize(
    "combo,config_name",
    [
        ("nvfp4", _SM107_128 + "_1ctamma"),
        ("mxfp8", "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma"),
    ],
)
def test_sm107_block_scale_matmul_m_major(combo, config_name):
    _run_bs_numeric(combo, config_name, 256, 256, 512, out_major="m")


@requires_sm107
@pytest.mark.parametrize("scale_reorder", [False, True])
@pytest.mark.parametrize("config_name", [_SM107_128 + "_1ctamma", "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma"])
def test_e5m3_quant_epilogue(config_name, scale_reorder):
    """The epilogue can PRODUCE E5M3 scales, bit-exact against the torch
    reference. The `cvt ... ue5m3x2.f32` this needs exists only on sm_107 —
    strictly narrower than CONSUMING E5M3 scales, where the format is a
    descriptor field every pipeline emits."""
    _run_bs_quant_numeric(
        config_name,
        256,
        256,
        512,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E5M3,
        "e5m3",
        scale_reorder=scale_reorder,
    )


@pytest.mark.cpu_only_test
def test_e5m3_quant_rejects_off_sm107(monkeypatch):
    """...and off sm_107 it declines cleanly rather than emitting PTX ptxas
    would reject."""
    g = _build_block_scale_quant_graph(256, 256, 512, dequant_block_size=32, scale_dt=cudnn.data_type.FP8_E5M3)
    for arch in (100, 103, 110, 120):
        monkeypatch.setattr(C, "_current_arch", lambda a=arch: a)
        with pytest.raises(NotImplementedError, match=f"sm_{arch}"):
            jit_from_cudnn_graph(g, **_kw(_SM107_128 + "_1ctamma"))


@requires_sm107
@pytest.mark.parametrize("config_name", [_SM107_128 + "_1ctamma", "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma"])
def test_sm107_block_scale_matmul_quant_epilogue(config_name):
    _run_bs_quant_numeric(
        config_name,
        256,
        256,
        512,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
    )


@requires_sm107
@pytest.mark.parametrize("mode", [cudnn.reduction_mode.ADD, cudnn.reduction_mode.AMAX], ids=("add", "amax"))
def test_sm107_block_scale_matmul_reduction_scalar(mode):
    _run_bs_reduction_numeric(
        "nvfp4",
        _SM107_128 + "_1ctamma",
        128,
        128,
        256,
        mode,
        red_dims=[1, 1, 1],
        red_stride=None,
        ref_dims=(0, 1, 2),
    )


@requires_sm107
@pytest.mark.parametrize("config_name", [_SM107_128 + "_1ctamma", "CONFIG_sm100_128x256x128_128x256x64_cluster2x1_2ctamma"])
def test_sm107_mxfp8_m_major_a_n_major_b(config_name):
    test_mxfp8_m_major_a_n_major_b(config_name, 256, 256, 512)


@pytest.mark.cpu_only_test
def test_auto_path_takes_the_64_byte_mma_k_on_10_7(monkeypatch):
    """The auto path picks the 64-byte block-scale MMA on the silicon that
    issues it. It is a K-WIDTH choice inside one pipeline, not a family choice:
    plain matmul keeps 32 everywhere, and older Blackwell keeps 32 outright."""
    from cudnn.gemm.frost.kernel_registry import preferred_mma_tile_k_bytes, preferred_pipeline
    from cudnn.gemm.frost.tile_config import as_mma_tile_k, as_pipeline, select_config

    pg = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    pa = pg.tensor(name="A", dim=[1, 128, 128], stride=[128 * 128, 128, 1])
    pb = pg.tensor(name="B", dim=[1, 128, 128], stride=[128 * 128, 1, 128])
    pg.matmul(A=pa, B=pb, name="mm").set_output(True)

    bs_chain = analyze(_bs_chain())
    plain_chain = analyze(pg)
    geo = select_config(4096, 4096, 1, block_scale=True)

    monkeypatch.setattr(C, "_current_arch", lambda: 107)
    assert preferred_pipeline(bs_chain) == "sm100"
    assert preferred_mma_tile_k_bytes(bs_chain) == 64
    assert preferred_mma_tile_k_bytes(plain_chain) == 32

    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    assert preferred_mma_tile_k_bytes(bs_chain) == 32

    # Re-stamping the width keeps every other axis, and is a no-op for a family
    # that cannot issue it.
    wide = as_mma_tile_k(geo, 64)
    assert wide.pipeline == "sm100" and wide.mma_tile_k_bytes == 64
    assert (wide.cta_tile_mn, wide.cga_size_mn) == (geo.cta_tile_mn, geo.cga_size_mn)
    assert wide.cta_tile_k_bytes == geo.cta_tile_k_bytes
    assert as_mma_tile_k(geo, 32) is geo
    # sm103 fixes a 384-byte K-tile, so a scored geometry cannot become one — the
    # family invariant lives on the config, not in a second whitelist.
    with pytest.raises(NotImplementedError, match="cta_tile_k_bytes=384"):
        as_pipeline(geo, "sm103")


# ---------------------------------------------------------------------------
# FP4 with E5M3 scale factors (SM 10.7+)
#
# UTCOMMA's instruction descriptor picks the SF format (0=E4M3, 1=E8M0,
# 2=E5M3); only SM 10.7 decodes 2, and unlike nvfp4/mxfp4 -- which each fix one
# K-block -- E5M3 is legal with both 16 and 32. Nothing else moves: the SF is
# still a byte in the F8_128x4 layout, so the templates are untouched.
# ---------------------------------------------------------------------------


def _e5m3_graph(M, N, K, block_size, **kw):
    return _build_nvfp4_graph(
        M,
        N,
        K,
        block_size=block_size,
        sf_dt=cudnn.data_type.FP8_E5M3,
        a_dt=cudnn.data_type.FP4_E2M1,
        **kw,
    )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block_size", [16, 32])
def test_e5m3_analyzer_reads_the_scale_dtype(block_size):
    bs = analyze(_e5m3_graph(256, 256, 512, block_size)).block_scale
    assert bs.sf_dtype_a == "fp8_e5m3" and bs.sf_dtype_b == "fp8_e5m3"
    assert bs.block_size == block_size
    assert bs.a_dtype == "fp4_e2m1"
    assert bs.sf_scale_format == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "sf_dt,sf_name", [(cudnn.data_type.FP8_E4M3, "fp8_e4m3"), (cudnn.data_type.FP8_E8M0, "fp8_e8m0"), (cudnn.data_type.FP8_E5M3, "fp8_e5m3")]
)
@pytest.mark.parametrize("block_size", [16, 32])
def test_fp4_scale_dtype_and_block_are_orthogonal(sf_dt, sf_name, block_size):
    """All three FP4 scale-factor dtypes are legal at BOTH K-blocks — nvfp4
    (e4m3/16) and mxfp4 (e8m0/32) are just the best-known corners, not a
    coupling. The registry must carry the full 3x2 matrix on every pipeline that
    has fp4 at all."""
    from cudnn.gemm.frost.kernel_registry import GraphType as _GT, MMA_TYPE_SUPPORT, _bs_key

    key = _bs_key("fp4_e2m1", sf_name, "fp4_e2m1", sf_name, block_size)
    for pipeline in ("sm100", "sm103"):
        assert key in MMA_TYPE_SUPPORT[pipeline][_GT.BLOCK_SCALE_MATMUL], f"{pipeline} is missing fp4+{sf_name}/{block_size}"
    # and the analyzer reads the pair back off a graph built with it
    bs = analyze(_build_nvfp4_graph(256, 256, 512, block_size=block_size, sf_dt=sf_dt, a_dt=cudnn.data_type.FP4_E2M1)).block_scale
    assert (bs.a_dtype, bs.sf_dtype, bs.block_size) == ("fp4_e2m1", sf_name, block_size)


# Block-scale cases that only some GPUs decode: SM 10.7 added the E5M3 scale
# format (either K-block) and E4M3 at block 32. Keyed by (SF dtype, K-block).
_GPU_GATED_FP4_CASES = {("fp8_e5m3", 16), ("fp8_e5m3", 32), ("fp8_e4m3", 32)}
_DTYPE_GATED_SF_DTYPES = {"fp8_e5m3"}
_GPU_GATED_RANGES = ((107, 110),)


@_GPU
@pytest.mark.parametrize("sf_dt,sf_name", [(cudnn.data_type.FP8_E4M3, "fp8_e4m3"), (cudnn.data_type.FP8_E8M0, "fp8_e8m0")])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("config_name", ["CONFIG_sm100_128x128x128_128x128x32_cluster1x1", pytest.param(_SM107_128, marks=requires_sm107)])
def test_fp4_all_scale_block_corners_numerics(config_name, sf_dt, sf_name, block_size):
    """Numerics for the whole non-E5M3 fp4 matrix, including the two corners the
    nvfp4 / mxfp4 pair leaves out: e4m3 at block 32 and e8m0 at block 16.

    e4m3 at block 32 is one of the GPU-gated cases — it is a 10.7 addition on
    EVERY pipeline, so it runs here only on a 10.7 part."""
    if (sf_name, block_size) in _GPU_GATED_FP4_CASES and not any(lo <= _SM < hi for lo, hi in _GPU_GATED_RANGES):
        spans = " or ".join(f"{lo} <= SM < {hi}" for lo, hi in _GPU_GATED_RANGES)
        pytest.skip(f"fp4+{sf_name} at block {block_size} decodes only on {spans}, have sm_{_SM}")
    dev = "cuda"
    torch.manual_seed(0)
    M, N, K = 256, 256, 512
    sf_k = K // block_size
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
    b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
    if sf_name == "fp8_e8m0":
        sfa, sfb = _rand_e8m0((M, sf_k), dev), _rand_e8m0((N, sf_k), dev)
    else:
        sfa = torch.randint(1, 4, (M, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb = torch.randint(1, 4, (N, sf_k), device=dev).to(torch.float8_e4m3fn)

    g = _build_nvfp4_graph(M, N, K, block_size=block_size, sf_dt=sf_dt, a_dt=cudnn.data_type.FP4_E2M1)
    compiled = _plan(g, config=by_name(config_name), cta_group=1)
    assert (compiled.chain.block_scale.sf_dtype, compiled.chain.block_scale.block_size) == (sf_name, block_size)

    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    compiled(
        _vp_bs(
            compiled, a_u8.view(torch.float4_e2m1fn_x2), b_u8.view(torch.float4_e2m1fn_x2), c, _to_blocked(sfa).view(1, 1, -1), _to_blocked(sfb).view(1, 1, -1)
        )
    )
    torch.cuda.synchronize()

    a_s = _unpack_fp4(a_u8, lut).view(M, K) * sfa.float().repeat_interleave(block_size, 1)
    b_s = _unpack_fp4(b_u8, lut).view(N, K) * sfb.float().repeat_interleave(block_size, 1)
    torch.testing.assert_close(c[0], (a_s @ b_s.t()).to(torch.float16), atol=2e-1, rtol=2e-2)


@pytest.mark.cpu_only_test
def test_gpu_gated_cases_are_narrowed_everywhere():
    """The load-bearing invariant behind putting the GPU-gated fp4 cases in the
    ordinary case sets: EVERY one of them, on EVERY pipeline that carries it,
    needs its own MMA_GPU_ARCH_SPECIAL_CASES entry. Miss one — a new K-block, a
    new family inheriting _BLOCK_SCALE_CASES — and that combo is accepted on a
    part whose descriptor cannot encode it: silently wrong scales, not a clean
    rejection. The registry cannot derive this, so it is pinned here."""
    from cudnn.gemm.frost.kernel_registry import GraphType as _GT, MMA_GPU_ARCH_SPECIAL_CASES, MMA_TYPE_SUPPORT, _bs_key

    # sm120 serves fp4 + e4m3 at block 32 on every SM 12.x part (its 4X ue4m3 warp MMA reads each
    # scale twice), pinned to [120, 130) like all of its block-scale rows.
    support = {pipeline: by_type for pipeline, by_type in MMA_TYPE_SUPPORT.items() if pipeline != "sm120"}
    gated = [
        (pipeline, _bs_key("fp4_e2m1", sf, "fp4_e2m1", sf, blk))
        for pipeline, by_type in support.items()
        for sf, blk in _GPU_GATED_FP4_CASES
        if _bs_key("fp4_e2m1", sf, "fp4_e2m1", sf, blk) in by_type.get(_GT.BLOCK_SCALE_MATMUL, ())
    ]
    carriers = [
        pipeline
        for pipeline, by_type in support.items()
        if any(_bs_key("fp4_e2m1", sf, "fp4_e2m1", sf, blk) in by_type.get(_GT.BLOCK_SCALE_MATMUL, ()) for sf, blk in _GPU_GATED_FP4_CASES)
    ]
    assert carriers, "no pipeline carries the GPU-gated fp4 cases — the invariant lost its subject"
    assert len(gated) == len(carriers) * len(
        _GPU_GATED_FP4_CASES
    ), f"expected every carrying pipeline to carry EVERY gated case, got {len(gated)} over {carriers}"
    bad = [pk for pk in gated if MMA_GPU_ARCH_SPECIAL_CASES.get(pk) != _GPU_GATED_RANGES]
    assert not bad, f"GPU-gated cases missing their {_GPU_GATED_RANGES} narrowing: {bad}"


@pytest.mark.cpu_only_test
def test_dtype_and_mma_arch_gates_are_independent():
    """A narrow DTYPE and a narrow MMA INSTRUCTION are separate facts that happen
    to share a range today. Keep both: the dtype's range can widen on a later
    part (E5M3 elsewhere than a block-scale MMA operand), while this fp4+E5M3
    instruction's cannot. Collapsing either into the other would let one widen
    the other silently."""
    from cudnn.gemm.frost.dtypes import DTYPE_GPU_ARCH_RANGES
    from cudnn.gemm.frost.kernel_registry import MMA_GPU_ARCH_SPECIAL_CASES, _bs_key

    for sf in _DTYPE_GATED_SF_DTYPES:
        assert DTYPE_GPU_ARCH_RANGES.get(sf) == _GPU_GATED_RANGES, f"{sf} is not narrowed by the dtype table"
        for pipeline in ("sm100", "sm103"):
            for blk in (16, 32):
                key = (pipeline, _bs_key("fp4_e2m1", sf, "fp4_e2m1", sf, blk))
                assert MMA_GPU_ARCH_SPECIAL_CASES.get(key) == _GPU_GATED_RANGES, f"{key} lost its independent MMA-instruction narrowing"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("sf_name,block_size", sorted(_GPU_GATED_FP4_CASES))
@pytest.mark.parametrize("pipeline", ["sm100", "sm103"])
def test_gpu_gated_cases_reject_off_sm107(pipeline, sf_name, block_size, monkeypatch):
    """...and the narrowing actually bites: accepted on 10.7/10.9, turned away
    by the ARCH gate everywhere else, on every pipeline."""
    from cudnn.gemm.frost.kernel_registry import GraphType as _GT, mma_arch_reject

    sf_dt = {"fp8_e5m3": cudnn.data_type.FP8_E5M3, "fp8_e4m3": cudnn.data_type.FP8_E4M3}[sf_name]
    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=block_size, sf_dt=sf_dt, a_dt=cudnn.data_type.FP4_E2M1))
    for arch in (107, 109):
        monkeypatch.setattr(C, "_current_arch", lambda a=arch: a)
        assert mma_arch_reject(chain, _GT.BLOCK_SCALE_MATMUL, pipeline) is None
    for arch in (100, 103, 120):
        monkeypatch.setattr(C, "_current_arch", lambda a=arch: a)
        reason = mma_arch_reject(chain, _GT.BLOCK_SCALE_MATMUL, pipeline)
        assert reason is not None, f"{pipeline} accepted fp4+{sf_name}/{block_size} on sm_{arch}"
        assert f"sm_{arch}" in reason and "107 <= SM < 110" in reason, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("block_size", [16, 32])
def test_dtype_gated_scales_reject_off_sm107(block_size, monkeypatch):
    """The dtype gate bites wherever the dtype is NAMED — it reads the chain, so
    it does not care which pipeline, graph shape or code path would have run."""
    from cudnn.gemm.frost.dtypes import dtype_arch_reject

    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=block_size, sf_dt=cudnn.data_type.FP8_E5M3, a_dt=cudnn.data_type.FP4_E2M1))
    assert "fp8_e5m3" in chain.dtypes_used()
    for arch in (107, 109):
        assert dtype_arch_reject(chain, arch) is None
    for arch in (100, 103, 110, 120):
        reason = dtype_arch_reject(chain, arch)
        assert reason is not None, f"accepted an E5M3 scale on sm_{arch}"
        assert f"sm_{arch}" in reason and "107 <= SM < 110" in reason, reason
    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    with pytest.raises(NotImplementedError, match="sm_100"):
        jit_from_cudnn_graph(
            _build_nvfp4_graph(256, 256, 512, block_size=block_size, sf_dt=cudnn.data_type.FP8_E5M3, a_dt=cudnn.data_type.FP4_E2M1),
            **_kw(_SM107_128 + "_1ctamma"),
        )


@requires_sm107
@pytest.mark.parametrize("block_size", [16, 32])
def test_e5m3_runs_on_the_sm100_pipeline(block_size):
    """The sm100 templates reach scale_format=2 through the MX descriptor rather
    than the OMMA one, and SM 10.7 decodes it there too — so an sm100-pipeline
    config is a legitimate way to run E5M3 on this part."""
    _run_e5m3_numeric("CONFIG_sm100_128x128x128_128x128x32_cluster1x1", 1, block_size)


def _run_e5m3_numeric(config_name, cta_group, block_size, M=256, N=256, K=512):
    dev = "cuda"
    torch.manual_seed(0)
    sf_k = K // block_size
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    a_u8 = torch.randint(0, 256, (1, M, K // 2), dtype=torch.uint8, device=dev)
    b_u8 = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
    a_deq = _unpack_fp4(a_u8, lut).view(M, K)
    b_deq = _unpack_fp4(b_u8, lut).view(N, K)
    sfa, sfb = _rand_e5m3((M, sf_k), dev), _rand_e5m3((N, sf_k), dev)

    g = _e5m3_graph(M, N, K, block_size)
    compiled = _plan(g, config=by_name(config_name), cta_group=cta_group)
    assert (compiled.chain.block_scale.sf_dtype, compiled.chain.block_scale.block_size) == ("fp8_e5m3", block_size)

    # The SF blob is read by base pointer and to_blocked() ceil-pads to whole
    # 128x4 atoms, so its element count is not M*sf_k for a ragged shape — pass
    # the byte run itself rather than a logical view of it.
    c = torch.zeros(1, M, N, dtype=torch.float16, device=dev)
    compiled(
        _vp_bs(
            compiled,
            a_u8.view(torch.float4_e2m1fn_x2),
            b_u8.view(torch.float4_e2m1fn_x2),
            c,
            _to_blocked(sfa).view(1, 1, -1),
            _to_blocked(sfb).view(1, 1, -1),
        )
    )
    torch.cuda.synchronize()

    a_s = a_deq * _e5m3_to_float(sfa).repeat_interleave(block_size, 1)
    b_s = b_deq * _e5m3_to_float(sfb).repeat_interleave(block_size, 1)
    torch.testing.assert_close(c[0], (a_s @ b_s.t()).to(torch.float16), atol=2e-1, rtol=2e-2)


@requires_sm107
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize(
    "config_name,cta_group",
    [
        (_SM107_128, 1),
        (_SM107_256, 1),
        ("CONFIG_sm100_128x128x128_128x128x64_cluster1x2", 1),
        ("CONFIG_sm100_128x128x128_128x128x64_cluster2x1", 2),
        ("CONFIG_sm100_128x256x128_128x256x64_cluster2x1", 2),
    ],
    ids=lambda v: v if isinstance(v, str) else f"cta{v}",
)
def test_e5m3_block_scale_matmul_numerics(config_name, cta_group, block_size):
    _run_e5m3_numeric(config_name, cta_group, block_size)


@requires_sm107
@pytest.mark.parametrize("block_size", [16, 32])
def test_e5m3_block_scale_matmul_oob_shape(block_size):
    """M-OOB / K past a tile boundary is TMA zero-fill, same as every other
    block-scale combo."""
    _run_e5m3_numeric(_SM107_128, 1, block_size, M=255, N=256, K=512 + 4 * block_size)


# =============================================================================
# sm120 (consumer Blackwell, warp-scoped block-scaled MMA): the family's own
# wiring, config rules, renderer and numerics. Same graphs and torch
# references as the sm100 sections above; only the config names differ.
# =============================================================================

_SM120_BS_128 = "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2"
_SM120_BS_128_W24 = "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps2x4"
_SM120_BS_128x64 = "CONFIG_sm120_128x64x128_16x16x32_cluster1x1_warps4x2"
_SM120_BS_64x128 = "CONFIG_sm120_64x128x128_16x16x32_cluster1x1_warps2x4"
_SM120_BS_256x128 = "CONFIG_sm120_256x128x128_16x16x32_cluster1x1_warps8x1"
# Explicit (non-catalog) tiles with a CTA extent above the 256-element TMA box dimension.
_SM120_BS_512x16 = "CONFIG_sm120_512x16x128_16x16x32_cluster1x1_warps8x1"
_SM120_BS_384x16 = "CONFIG_sm120_384x16x128_16x16x32_cluster1x1_warps8x1"
_SM120_BS_32x384 = "CONFIG_sm120_32x384x128_16x16x32_cluster1x1_warps1x8"


def _build_dense_bf16_graph(M, N, K):
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    A = g.tensor(name="A", dim=[1, M, K], stride=[M * K, K, 1])
    B = g.tensor(name="B", dim=[1, K, N], stride=[K * N, 1, K])
    g.matmul(A=A, B=B, name="mm").set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    return g


def _sm120_bs_template():
    (tmpl,) = [t for t in TEMPLATES if t.pipeline == "sm120" and t.graph_type is GraphType.BLOCK_SCALE_MATMUL]
    return tmpl


@pytest.mark.cpu_only_test
def test_sm120_block_scale_registry_wiring():
    """The sm120 block-scale template: registered under the dense template's
    class, own MMA-type table, routed to by the config family alone; fp4 stays
    K-major, mxfp8 may be MN-major."""
    from cudnn.gemm.frost.kernel_registry import (
        MMA_TYPE_SUPPORT,
        Sm120KernelTemplate,
        _bs_key,
        mma_arch_reject,
    )

    tmpl = _sm120_bs_template()
    assert tmpl.file == "sm120_block_scale_matmul.py"
    assert isinstance(tmpl, Sm120KernelTemplate)  # the dense template's class fronts both sm120 templates
    assert tmpl.block_scale and not tmpl.supports_multi_gemm and not tmpl.supports_mainloop_fusion

    cases = MMA_TYPE_SUPPORT["sm120"][GraphType.BLOCK_SCALE_MATMUL]
    assert _bs_key("fp4_e2m1", "fp8_e4m3", "fp4_e2m1", "fp8_e4m3", 16) in cases  # nvfp4
    assert _bs_key("fp4_e2m1", "fp8_e8m0", "fp4_e2m1", "fp8_e8m0", 32) in cases  # mxfp4
    assert _bs_key("fp8_e4m3", "fp8_e8m0", "fp8_e5m2", "fp8_e8m0", 32) in cases  # mxfp8 mix
    # fp4 + e8m0 at block 16 (4X ue8m0) and fp4 + e4m3 at block 32 (4X ue4m3, each scale read twice)
    # are rows too -- the MoE block-scale templates issue them; no warp-MMA kind for e5m3 scales.
    assert _bs_key("fp4_e2m1", "fp8_e8m0", "fp4_e2m1", "fp8_e8m0", 16) in cases
    assert _bs_key("fp4_e2m1", "fp8_e4m3", "fp4_e2m1", "fp8_e4m3", 32) in cases
    assert not any(k[1] == "fp8_e5m3" for k in cases)
    # The renderer's instruction table mirrors the support table exactly.
    assert set(C120._SM120_BLOCK_SCALE_MMA) == {(k[0] == "fp4_e2m1", k[2][1], k[1]) for k in cases}
    # The family's range starts at SM 10.0 for its dense template, but the
    # block-scaled warp MMA is SM 12.x silicon: every block-scale combo is pinned
    # to [120, 130) the way int8 is pinned on sm100.
    from cudnn.gemm.frost.kernel_registry import MMA_GPU_ARCH_SPECIAL_CASES

    assert all(MMA_GPU_ARCH_SPECIAL_CASES[("sm120", k)] == ((120, 130),) for k in cases)
    dense_chain = analyze(_build_dense_bf16_graph(256, 256, 512))
    bs_chain = analyze(_build_nvfp4_graph(256, 256, 512))
    for arch, bs_ok in ((100, False), (103, False), (120, True), (121, True)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(C, "_current_arch", lambda *a, _v=arch, **k: _v)
            reason = mma_arch_reject(bs_chain, GraphType.BLOCK_SCALE_MATMUL, "sm120")
            assert (reason is None) == bs_ok, (arch, reason)
            if not bs_ok:
                assert "exists only on 120 <= SM < 130" in reason
            # the dense sm120 template keeps running on the whole family range
            assert mma_arch_reject(dense_chain, GraphType.MATMUL, "sm120") is None

    chain = analyze(_build_nvfp4_graph(256, 256, 512))
    cfg = by_name(_SM120_BS_128)
    assert select_template(chain, cfg) is tmpl
    reason = tmpl.accepts(chain, cfg)
    # Only the active-GPU gates may refuse -- the family range (sm < 100) or the
    # block-scale MMA special case (100 <= sm < 120) -- never the wiring itself.
    assert reason is None or "runs only on" in reason or "exists only on 120 <= SM < 130" in reason, reason

    # fp4 + e8m0 at block 16 is refused for this template (Sm120KernelTemplate.block_scale_form_reject) ...
    chain16 = analyze(_build_nvfp4_graph(256, 256, 512, block_size=16, sf_dt=cudnn.data_type.FP8_E8M0))
    assert "does not support" in mma_arch_reject(chain16, GraphType.BLOCK_SCALE_MATMUL, "sm120")
    # ... MN-major fp4 by the template class (a 4-bit operand has no transposed ldmatrix) ...
    chain_m = analyze(_build_nvfp4_graph(256, 256, 512, a_major="m"))
    assert "must be K-major" in tmpl._extra_reject(chain_m, cfg)
    # ... and mxfp8 M-major A / N-major B is in scope (the dense b8-transpose path).
    chain_mn = analyze(
        _build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, a_dt=cudnn.data_type.FP8_E4M3, a_major="m", b_major="n")
    )
    assert tmpl._extra_reject(chain_mn, cfg) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fake_a", [True, False], ids=["raw-a", "raw-b"])
def test_sm120_rejects_one_sided_mxfp8_without_identity_scale(fake_a):
    """The normalized MMA key stays generic, but sm120 cannot yet materialize
    the fake side's all-one scale factors required by a one-sided graph."""
    from cudnn.gemm.frost.kernel_registry import mma_arch_reject

    g, *_ = _build_one_sided_block_scale_graph(
        fake_a=fake_a,
        raw_dt=cudnn.data_type.FP8_E4M3,
        scaled_dt=cudnn.data_type.FP8_E5M2,
        sf_dt=cudnn.data_type.FP8_E8M0,
        block_size=32,
    )
    chain = analyze(g)

    # This is still an existing block-scale MMA combination.  sm100 supports
    # the renderer-level fake-dequant path; sm120 must fail before it indexes a
    # missing scale-factor descriptor.
    assert mma_arch_reject(chain, GraphType.BLOCK_SCALE_MATMUL, "sm100") is None
    reason = mma_arch_reject(chain, GraphType.BLOCK_SCALE_MATMUL, "sm120")
    assert reason is not None
    assert "one-sided dequantization" in reason
    assert "identity handling is not implemented" in reason

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, "_current_arch", lambda: 120)
        assert _sm120_bs_template().accepts(chain, by_name(_SM120_BS_128)) == reason
        with pytest.raises(NotImplementedError, match="one-sided dequantization"):
            jit_from_cudnn_graph(g, config=by_name(_SM120_BS_128))


@pytest.mark.cpu_only_test
def test_sm120_block_scale_config_rules():
    """validate_block_scale_config_sm120: the CTA tile is a multiple or a divisor
    of the 128-row SF block, and the K row is one 128-byte span. Whether the SF
    boxes leave an AB stage in SMEM is the renderer's call. The dispatcher
    routes an sm120 config here; the tcgen05 rules would reject every sm120
    config outright (its warp-MMA tile is 16, never a whole SF block)."""
    validate_block_scale_config_sm120(by_name(_SM120_BS_128), 16, 256)
    validate_block_scale_config_sm120(by_name(_SM120_BS_128x64), 32, 128)  # a 64-wide tile sits inside one SF block
    validate_block_scale_config_sm120(by_name(_SM120_BS_64x128), 16, 256)
    validate_block_scale_config(by_name(_SM120_BS_128), 16, 256)  # the dispatcher takes the sm120 branch
    with pytest.raises(NotImplementedError, match="mma_tile_m % 128"):
        validate_block_scale_config_sm100(by_name(_SM120_BS_128), 16, 256)
    with pytest.raises(NotImplementedError, match="multiple or a divisor of 128"):
        validate_block_scale_config_sm120(by_name("CONFIG_sm120_128x192x128_16x16x32_cluster1x1_warps4x2"), 16, 256)
    with pytest.raises(NotImplementedError, match="multiple or a divisor of 128"):
        validate_block_scale_config(by_name("CONFIG_sm120_128x192x128_16x16x32_cluster1x1_warps4x2"), 16, 256)
    with pytest.raises(NotImplementedError, match="cta_tile_k_bytes == 128"):
        validate_block_scale_config_sm120(by_name("CONFIG_sm120_128x128x64_16x16x32_cluster1x1_warps4x2"), 16, 128)
    # The funnel applies the same rule (stage 3), so the 192-wide tile is no candidate.
    chain = analyze(_build_nvfp4_graph(256, 256, 512))
    assert "divisor of 128" in _sm120_bs_template()._config_reject(chain, by_name("CONFIG_sm120_128x192x128_16x16x32_cluster1x1_warps4x2"))


@pytest.mark.cpu_only_test
def test_sm120_block_scale_k_major_tile_fits_one_tma_box():
    """A K-major operand is one [cta_k, CTA extent] TMA box per stage, and
    cuTensorMapEncodeTiled refuses a box dimension above 256 when the host stub
    encodes it at launch, where CuTe DSL aborts the process. The tile rules admit
    a 384- or 512-row tile (a multiple of 128), so the geometry gate declines it
    on the operand layout. An MN-major operand is loaded in 128-element group
    boxes and keeps its wide tile."""
    mxfp8 = dict(block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, a_dt=cudnn.data_type.FP8_E4M3)
    k_major = analyze(_build_nvfp4_graph(512, 384, 256, **mxfp8))
    for name, extent in ((_SM120_BS_512x16, "cta_tile_m=512"), (_SM120_BS_384x16, "cta_tile_m=384"), (_SM120_BS_32x384, "cta_tile_n=384")):
        with pytest.raises(NotImplementedError, match=f"{extent} exceeds the TMA box_dim ceiling of 256"):
            C120._check_block_scale_geometry(k_major, by_name(name))
    with pytest.raises(NotImplementedError, match="cta_tile_m=512 exceeds the TMA box_dim ceiling of 256"):
        C120._check_block_scale_geometry(analyze(_build_nvfp4_graph(512, 384, 512)), by_name(_SM120_BS_512x16))
    C120._check_block_scale_geometry(k_major, by_name(_SM120_BS_256x128))  # a 256-row box is the ceiling itself
    C120._check_block_scale_geometry(analyze(_build_nvfp4_graph(384, 256, 256, a_major="m", **mxfp8)), by_name(_SM120_BS_384x16))
    C120._check_block_scale_geometry(analyze(_build_nvfp4_graph(64, 384, 256, b_major="n", **mxfp8)), by_name(_SM120_BS_32x384))


@pytest.mark.parametrize(
    "combo, kind, vec, fmt, ptx",
    [
        ("nvfp4", "MXF4NVF4", "X4", "UE4M3", "e2m1"),
        ("mxfp4", "MXF4", "X2", "UE8M0", "e2m1"),
        ("mxfp8", "MXF8F6F4", "X1", "UE8M0", "e4m3"),
    ],
)
def test_sm120_block_scale_tile_constants_render(combo, kind, vec, fmt, ptx):
    """The sm120 block-scale renderer emits the template's names -- packed K
    row, SF box, the warp MMA's kind / scale-vec / format -- and nothing of the
    tcgen05 renderer's world (no TMEM budget, descriptors or utccp schedule)."""
    is_fp4 = combo != "mxfp8"
    bs = 16 if combo == "nvfp4" else 32
    sf_dt = cudnn.data_type.FP8_E4M3 if combo == "nvfp4" else cudnn.data_type.FP8_E8M0
    a_dt = cudnn.data_type.FP4_E2M1 if is_fp4 else cudnn.data_type.FP8_E4M3
    chain = analyze(_build_nvfp4_graph(256, 256, 512, block_size=bs, sf_dt=sf_dt, a_dt=a_dt))
    k_elems = 256 if is_fp4 else 128
    sf_k = k_elems // bs
    for config_name in (_SM120_BS_128, _SM120_BS_128_W24, _SM120_BS_128x64, _SM120_BS_64x128):
        cfg = by_name(config_name)
        nb_m = -(-cfg.cta_tile_m // 128)
        nb_n = -(-cfg.cta_tile_n // 128)
        tmpl = select_template(chain, cfg)
        src = C120._render_block_scale_tile_constants(cfg, chain, tmpl)
        # The sm100 tree has no sm120 renderer: it declines the template outright.
        with pytest.raises(NotImplementedError, match="served by the sm120 arch tree"):
            C100._render_block_scale_tile_constants(cfg, chain, tmpl)
        assigned = dict(re.findall(r"^(\w+) = (.*)$", src, re.M))
        assert assigned["mma_block_scale_kind"] == repr(kind)
        assert assigned["mma_scale_vec_size"] == repr(vec)
        assert assigned["mma_sf_format"] == repr(fmt)
        assert assigned["mma_a_ptx_type"] == repr(ptx) and assigned["mma_b_ptx_type"] == repr(ptx)
        assert assigned["cta_tile_mnk"] == f"({cfg.cta_tile_m}, {cfg.cta_tile_n}, {k_elems})"
        assert assigned["mma_inst_shape_mnk"] == f"(16, 16, {64 if is_fp4 else 32})"
        assert assigned["ab_packed_per_row"] == "128"  # one 128-byte swizzle span per K row
        assert assigned["sA_packed_elems"] == str(cfg.cta_tile_m * 128)
        assert assigned["sf_scales_per_inst"] == str((64 if is_fp4 else 32) // bs)
        assert assigned["sf_tma_box_k"] == str(sf_k // 4)
        assert assigned["sfa_tma_box_mn"] == str(nb_m)
        assert assigned["sfb_tma_box_mn"] == str(nb_n)
        # a 64-wide tile still pulls its whole 128-row block
        assert assigned["sfa_smem_bytes"] == str(128 * nb_m * sf_k)
        assert assigned["sfb_smem_bytes"] == str(128 * nb_n * sf_k)
        assert assigned["ab_dtype"] == ("cutlass.Float4E2M1FNx2" if is_fp4 else "cutlass.Float8E4M3FN")
        assert assigned["ab_tma_desc_dtype"] == ("cutlass.Float4E2M1FN" if is_fp4 else "cutlass.Float8E4M3FN")
        assert assigned["ab_tma_format"] == ("_tma.TensorMapDataFormat.B4X16" if is_fp4 else "None")
        assert assigned["mma_c_dtype"] == "cutlass.Float32" and assigned["acc_widen_to_fp32"] == "False"
        assert int(assigned["ab_stages"]) >= 1
        for banned in ("acc_stages", "tmem", "utccp", "num_sf_atoms", "sfa_col_bases", "smem_desc", "multicast", "cta_group", "idesc"):
            assert banned not in src, banned
    # The ring depth funds the 16.5 KB epilogue staging in BYTES: a 128x128
    # nvfp4 stage is 36 KB, so two of them plus the staging fit a ~99 KB part
    # (one stage would, wrongly, be all that surviving whole-stage rounding).
    # Whether a tile fits at all is the active device's budget, decided by the
    # renderer (not the funnel).
    from cudnn.gemm.frost.tile_config import smem_ab_stages

    staging = 4 * 528 * 8
    cfg128 = by_name(_SM120_BS_128)
    per_stage_128 = (128 + 128) * 128 + (128 + 128) * sf_k + 16
    src128 = C._render_block_scale_tile_constants(cfg128, chain, select_template(chain, cfg128))
    want = smem_ab_stages(per_stage_128, smem_fixed_reserve=2048, extra_smem_bytes=staging)
    assert int(dict(re.findall(r"^(\w+) = (.*)$", src128, re.M))["ab_stages"]) == want
    tall = by_name(_SM120_BS_256x128)
    per_stage = (256 + 128) * 128 + (256 + 128) * sf_k + 16
    if smem_ab_stages(per_stage, smem_fixed_reserve=2048, extra_smem_bytes=staging) < 1:
        with pytest.raises(NotImplementedError, match="does not fit"):
            C._render_block_scale_tile_constants(tall, chain, select_template(chain, tall))
    else:
        C._render_block_scale_tile_constants(tall, chain, select_template(chain, tall))


@requires_sm120
@pytest.mark.parametrize(
    "combo, config_name, M, N, K",
    [
        ("nvfp4", _SM120_BS_128, 256, 256, 512),
        ("mxfp4", _SM120_BS_128, 256, 256, 512),
        ("mxfp8", _SM120_BS_128, 256, 256, 512),
        ("nvfp4", _SM120_BS_128_W24, 512, 384, 1024),  # 2x4 warp grid: 4 m-frags / 2 n-frags per warp
        ("mxfp8", _SM120_BS_128_W24, 512, 256, 512),
        ("nvfp4", _SM120_BS_128x64, 384, 320, 768),  # 64-wide tile inside one SF block
        ("mxfp4", _SM120_BS_128x64, 256, 192, 512),
        ("nvfp4", _SM120_BS_64x128, 320, 256, 512),  # 64-tall tile inside one SF block
        ("mxfp8", _SM120_BS_64x128, 192, 256, 384),
        ("nvfp4", _SM120_BS_128, 200, 136, 1088),  # M/N tails + a K tail (4.25 K-tiles)
        ("mxfp8", _SM120_BS_128, 256, 200, 320),  # K tail (2.5 K-tiles of 128 fp8)
    ],
)
def test_sm120_block_scale_matmul_numerics(combo, config_name, M, N, K):
    _run_bs_numeric(combo, config_name, M, N, K)


@requires_sm120
@pytest.mark.parametrize(
    "combo, config_name, K, split_k",
    [
        ("mxfp8", _SM120_BS_128, 320, 1),  # 10 K-scales: pad slots 10-11 scale whole zero-filled 1X K blocks
        ("mxfp4", _SM120_BS_128, 416, 1),  # 13: pad slot 13 shares a 2X K block with live slot 12
        ("nvfp4", _SM120_BS_128, 352, 1),  # 22: pad slots 22-23 share a 4X K block with live slots 20-21
        ("mxfp8", _SM120_BS_128_W24, 1088, 3),  # 34: the padded word is in the last split's last K tile
    ],
)
def test_sm120_block_scale_ignores_k_padding_scales(combo, config_name, K, split_k):
    """When ceil(K / block_size) is not a multiple of 4, each row's last F8_128x4 word holds K-padding
    bytes, which the SF box loads and the MMAs of the zero-filled K blocks read. A NaN encoding there
    (UE8M0 0xFF, UE4M3 0x7F) must not reach the output: it used to make every output element NaN."""
    _run_bs_numeric(combo, config_name, 256, 200, K, split_k=split_k, k_pad_byte=0x7F if combo == "nvfp4" else 0xFF)


@requires_sm120
@pytest.mark.parametrize(
    "combo,config_name,S,M,N,K",
    [
        ("nvfp4", _SM120_BS_128, 5, 256, 256, 4096),
        ("mxfp8", _SM120_BS_128_W24, 3, 512, 384, 1088),  # 8.5 K-tiles over 3 slices
        # The RTX PRO 6000 Blackwell Server Edition plan for these shapes: its first pick,
        # and for mxfp8 also the swap-AB plan third in the same shortlist. S >= 9 folds the
        # slices with the reducer's four lane groups; 11 also leaves a three-slice tail.
        ("nvfp4", _SM120_BS_128, 16, 128, 1024, 16384),
        ("mxfp8", "CONFIG_sm120_64x64x128_16x16x32_cluster1x1_warps4x2", 11, 64, 1024, 16384),
        ("mxfp8", "CONFIG_sm120_64x64x128_16x16x32_cluster1x1_warps4x2_swapAB", 11, 64, 1024, 16384),
    ],
    ids=("nvfp4-S5", "mxfp8-w24-ktail-S3", "nvfp4-S16", "mxfp8-64x64-S11", "mxfp8-64x64-swapAB-S11"),
)
def test_sm120_block_scale_matmul_splitk_numerics(combo, config_name, S, M, N, K):
    _run_bs_numeric(combo, config_name, M, N, K, split_k=S)


@requires_sm120
def test_sm120_block_scale_splitk_declines_tile_invariant_fp32_sum(monkeypatch):
    """The block-scale template shares the split-K reducer, so an explicit split declines an fp32 sum over
    all of M and N (one same-address atomic per output vector drifts) before any kernel is rendered."""
    g = _build_block_scale_reduction_graph(256, 256, 4096, cudnn.reduction_mode.AVG, [1, 1, 1])

    def no_render(src):
        pytest.fail("a declined split-K config must not render a kernel")

    monkeypatch.setattr(C, "_import_kernel", no_render)
    with pytest.raises(NotImplementedError, match="fp32 avg reduction over all of M and N"):
        jit_from_cudnn_graph(g, config=dataclasses.replace(by_name(_SM120_BS_128), split_k_slices=2))


@requires_sm120
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp8"])
def test_sm120_block_scale_matmul_m_major_out(combo):
    _run_bs_numeric(combo, _SM120_BS_128, 256, 256, 512, out_major="m")


@requires_sm120
def test_sm120_block_scale_splitk_batched_row_aux():
    """Split-K over three batches with a per-batch row aux. Grid z carries batch * S, so each
    slice loads A, B and both scale factors of batch z // S, and the reducer applies that
    batch's aux. A per-row aux keeps the graph out of the cost model; the power-of-two baseline
    (_auto_split_k) picks S=16 on the 128x128 tile for this shape on an RTX PRO 6000."""
    B, M, N, K, bs = 3, 128, 256, 8192, 16
    dev = "cuda"
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    A = g.tensor(name="A", dim=[B, M, K], stride=[M * K, K, 1], data_type=cudnn.data_type.FP4_E2M1)
    Bt = g.tensor(name="B", dim=[B, K, N], stride=[K * N, 1, K], data_type=cudnn.data_type.FP4_E2M1)
    sf_kw = dict(data_type=cudnn.data_type.FP8_E4M3, reordering_type=cudnn.tensor_reordering.F8_128x4)
    SFA = g.tensor(name="SFA", dim=[B, M, K // bs], stride=[M * K // bs, K // bs, 1], **sf_kw)
    SFB = g.tensor(name="SFB", dim=[B, K // bs, N], stride=[K // bs * N, 1, K // bs], **sf_kw)
    row_scale = g.tensor(name="row_scale", dim=[B, M, 1], stride=[M, 1, 1], data_type=cudnn.data_type.FLOAT)
    Ad = g.block_scale_dequantize(input=A, descale=SFA, block_size=[1, bs])
    Bd = g.block_scale_dequantize(input=Bt, descale=SFB, block_size=[bs, 1])
    Y = g.mul(a=g.matmul(A=Ad, B=Bd, name="mm"), b=row_scale, name="rw")
    # nvfp4 values times e4m3 scales in {1, 2, 3} sum exactly in fp32, so an fp32 output compares bit for bit.
    Y.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    compiled = jit_from_cudnn_graph(g, config=by_name("CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2_splitK16"))
    ws, _ws_buf = _splitk_workspace(compiled)

    torch.manual_seed(0)
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    a_u8 = torch.randint(0, 256, (B, M, K // 2), dtype=torch.uint8, device=dev)
    b_u8 = torch.randint(0, 256, (B, N, K // 2), dtype=torch.uint8, device=dev)
    sfa = torch.randint(1, 4, (B, M, K // bs), device=dev).to(torch.float8_e4m3fn)
    sfb = torch.randint(1, 4, (B, N, K // bs), device=dev).to(torch.float8_e4m3fn)
    # Differs from batch to batch, so a dropped batch stride shows.
    rows = torch.arange(B * M, dtype=torch.float32, device=dev).reshape(B, M, 1) % 3 + 1
    y = torch.full((B, M, N), float("nan"), device=dev)
    compiled(
        {
            A: a_u8.view(torch.float4_e2m1fn_x2),
            Bt: b_u8.view(torch.float4_e2m1fn_x2),
            # One compact F8_128x4 plane per batch, back to back.
            SFA: torch.stack([_to_blocked(sfa[i]) for i in range(B)]).view(B, M, -1),
            SFB: torch.stack([_to_blocked(sfb[i]) for i in range(B)]).view(B, N, -1),
            row_scale: rows,
            Y: y,
        },
        workspace=ws,
    )
    torch.cuda.synchronize()
    a_s = _unpack_fp4(a_u8, lut).view(B, M, K) * sfa.float().repeat_interleave(bs, 2)
    b_s = _unpack_fp4(b_u8, lut).view(B, N, K) * sfb.float().repeat_interleave(bs, 2)
    ref = torch.einsum("bmk,bnk->bmn", a_s, b_s) * rows
    assert torch.equal(y, ref), f"{(y != ref).sum().item()}/{y.numel()} elements differ"


@requires_sm120
@pytest.mark.parametrize("config_name", [_SM120_BS_128, _SM120_BS_128_W24])
def test_sm120_mxfp8_m_major_a_n_major_b(config_name):
    _run_mxfp8_mn_major_numeric(config_name, 256, 256, 512)


@requires_sm120
@pytest.mark.parametrize("public", [False, True], ids=["jit", "knob_replay"])
@pytest.mark.parametrize(
    "combo, config_name, M, N",
    [("mxfp8", _SM120_BS_512x16, 512, 128), ("nvfp4", _SM120_BS_512x16, 512, 128), ("mxfp8", _SM120_BS_32x384, 64, 384)],
    ids=["mxfp8-k_major_a_512", "nvfp4-k_major_a_512", "mxfp8-k_major_b_384"],
)
def test_sm120_block_scale_wide_k_major_tile_declines_before_compile(combo, config_name, M, N, public, monkeypatch):
    """Both routes that take an explicit tile -- jit_from_cudnn_graph and a
    replayed FROST knob record -- decline a K-major operand wider than one TMA
    box before a kernel is rendered and compiled. Without the gate the plan
    built and its first execute aborted the process ("CUDA Dialect Assertion
    failed on CUDA error: cudaErrorInvalidValue"), leaving nothing to decline
    on. One case per route, so each route fails on its own without the gate."""
    from cudnn.engines import is_python_engine
    from cudnn.gemm.frost.knobs import GemmKnobs

    def no_compile(src):
        raise AssertionError(f"rendered a kernel for {config_name}")

    monkeypatch.setattr(C120, "_import_kernel", no_compile)
    kw = dict(block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, a_dt=cudnn.data_type.FP8_E4M3) if combo == "mxfp8" else {}
    K = 256 if combo == "mxfp8" else 512
    if not public:
        with pytest.raises(NotImplementedError, match="exceeds the TMA box_dim ceiling of 256"):
            jit_from_cudnn_graph(_build_nvfp4_graph(M, N, K, **kw), config=by_name(config_name))
        return

    def graph():
        g = _build_nvfp4_graph(M, N, K, **kw)
        g.validate()
        g.build_operation_graph()
        return g

    g = graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    engine = next(e for e, _ in (g.get_engine_and_knobs_at_index(i) for i in range(g.get_execution_plan_count())) if is_python_engine(e))
    replay = graph()
    replay.create_execution_plan(engine, GemmKnobs.from_config(by_name(config_name)).to_public())
    replay.select_plan(replay.get_execution_plan_count() - 1)
    with pytest.raises(NotImplementedError, match="exceeds the TMA box_dim ceiling of 256"):
        replay.check_support()
        replay.build_plans()


@requires_sm120
def test_sm120_fp4_rejects_non_k_major():
    """A packed sub-byte operand has no transposed ldmatrix: fp4 must be K-major."""
    for a_major, b_major in (("m", "k"), ("k", "n")):
        g = _build_nvfp4_graph(256, 256, 256, a_major=a_major, b_major=b_major)
        with pytest.raises((ValueError, NotImplementedError), match="must be K-major"):
            jit_from_cudnn_graph(g, **_kw(_SM120_BS_128))


_SM120_MXFP8 = dict(block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, a_dt=cudnn.data_type.FP8_E4M3)
_SM100_BS_128 = "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"


def _check_mxfp8_partial_scale_block_graph_is_declined(config_name, K, a_major, b_major):
    """MXFP8 scales whole 32-element K blocks, yet only the 16-byte TMA rule gated K: K % 16 for
    a K-major fp8 operand, nothing for M-major A with N-major B. A K ending inside a scale block
    planned, and the kernel -- whose F8_128x4 scale-factor view holds floor(K / 32) scales per row
    -- read zero-filled scales for the tail and another 128-row block's scales past the first
    (audit finding B01: at M = N = 256, K = 144, 54025 of 65536 outputs wrong)."""
    g = _build_nvfp4_graph(256, 256, K, a_major=a_major, b_major=b_major, **_SM120_MXFP8)
    with pytest.raises(NotImplementedError, match="not a multiple of the scale block size 32"):
        jit_from_cudnn_graph(g, **_kw(config_name))


@requires_sm120
@pytest.mark.parametrize("K,a_major,b_major", [(144, "k", "k"), (130, "m", "n")], ids=["k_major", "mn_major"])
def test_sm120_mxfp8_partial_scale_block_graph_is_declined(K, a_major, b_major):
    _check_mxfp8_partial_scale_block_graph_is_declined(_SM120_BS_128, K, a_major, b_major)


@requires_sm100
@pytest.mark.parametrize("K,a_major,b_major", [(144, "k", "k"), (130, "m", "n")], ids=["k_major", "mn_major"])
def test_sm100_mxfp8_partial_scale_block_graph_is_declined(K, a_major, b_major):
    _check_mxfp8_partial_scale_block_graph_is_declined(_SM100_BS_128, K, a_major, b_major)


def _check_mxfp8_partial_scale_block_call_is_refused(config_name):
    """The kernel binds K per call: a plan built at a whole-block K refuses a call whose K ends
    inside a scale block before it launches or writes anything, and still serves a K tail of whole
    blocks. A check of the declared scale factors against the call's problem size may refuse that
    call first, in its own words, so the refusal is checked by its effect (ValueError, no launch,
    output untouched) and by a message naming either reason, not by which guard fired."""
    M = N = 256
    g = _build_nvfp4_graph(M, N, 160, **_SM120_MXFP8)
    _, binding = analyze_with_binding(g)
    compiled = jit_from_cudnn_graph(g, **_kw(config_name))
    launches, launch = [], compiled._launchable

    def recorded_launch(*args, **kwargs):
        launches.append(args)
        return launch(*args, **kwargs)

    # The launch path captures its launchable when the plan is lowered: lower a copy around the recorder.
    compiled = dataclasses.replace(compiled, _launchable=recorded_launch)
    torch.manual_seed(0)

    def call(K):
        a = (torch.randn(1, M, K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        b = (torch.randn(1, N, K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        # ceil(K / 32) scales per row: a partial last block would carry a scale of its own.
        sfa, sfb = _rand_e8m0((M, _ceil_div(K, 32)), "cuda"), _rand_e8m0((N, _ceil_div(K, 32)), "cuda")
        c = torch.full((1, M, N), 7.0, dtype=torch.float16, device="cuda")
        pack = {
            binding.a_operands[0]: a,
            binding.b_operands[0]: b,
            binding.outputs[0]: c,
            binding.sfa_operands[0]: _to_blocked(sfa).view(1, M, -1),
            binding.sfb_operands[0]: _to_blocked(sfb).view(1, N, -1),
        }
        ref = (a[0].float() * sfa.float().repeat_interleave(32, 1)[:, :K]) @ (b[0].float() * sfb.float().repeat_interleave(32, 1)[:, :K]).t()
        return pack, c, ref.to(torch.float16)

    pack, c, ref = call(160)  # 1.25 K tiles, whole scale blocks
    compiled(pack)
    torch.cuda.synchronize()
    torch.testing.assert_close(c[0], ref, atol=2e-1, rtol=2e-2)
    assert len(launches) == 1
    assert dict(compiled.deferrals) == {}

    pack, c, _ = call(144)
    with pytest.raises(ValueError, match=r"not a multiple of the scale block size 32|problem size.*\b144\b"):
        compiled(pack)
    torch.cuda.synchronize()
    assert len(launches) == 1
    assert torch.all(c == 7.0)


@requires_sm120
def test_sm120_mxfp8_partial_scale_block_call_is_refused():
    _check_mxfp8_partial_scale_block_call_is_refused(_SM120_BS_128)


@requires_sm100
def test_sm100_mxfp8_partial_scale_block_call_is_refused():
    _check_mxfp8_partial_scale_block_call_is_refused(_SM100_BS_128)


@pytest.mark.cpu_only_test
def test_sm120_analyze_graph_declines_signed_negative_scale():
    """Host-only, so every lane runs it: the sm120 tree's ``_analyze_graph`` declines
    ``is_negative_scale=True`` on either operand's E4M3 scales before any architecture-dependent
    step. The same graph without it, and a flagged E8M0 graph (no sign bit), pass the analysis."""
    for side in ("SFA", "SFB"):
        flagged = _build_nvfp4_graph(256, 256, 512, negative_scale=(side == "SFA", side == "SFB"))
        with pytest.raises(NotImplementedError, match=f"is_negative_scale=True on its fp8_e4m3 scale factors '{side}'"):
            C120._analyze_graph(flagged)
    C120._analyze_graph(_build_nvfp4_graph(256, 256, 512))
    C120._analyze_graph(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, negative_scale=(True, True)))


@requires_sm120
def test_sm120_block_scale_declines_signed_negative_scale():
    """``is_negative_scale=True`` asks for ``x * s`` with signed E4M3 scales, but the sm120 block-scale
    MMA reads every scale as unsigned ``.ue4m3`` and ignores the sign bit: the plan ran and returned
    ``x * |s|``. The FROST engine and the direct JIT decline the attribute on either operand's E4M3
    scales, and the front door offers the graph no frost_gemm plan; the same graph without it, and a
    flagged E8M0 graph (no sign bit), keep their plans."""
    from cudnn.gemm.frost.engine import FrostGemmEngine

    engine = FrostGemmEngine()
    for side in ("SFA", "SFB"):
        flagged = _build_nvfp4_graph(256, 256, 512, negative_scale=(side == "SFA", side == "SFB"))
        match = f"is_negative_scale=True on its fp8_e4m3 scale factors '{side}'"
        with pytest.raises(NotImplementedError, match=match):
            engine.check_support(flagged)
        with pytest.raises(NotImplementedError, match=match):
            jit_from_cudnn_graph(flagged, **_kw(_SM120_BS_128))
    engine.check_support(_build_nvfp4_graph(256, 256, 512))
    engine.check_support(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, negative_scale=(True, True)))
    g = _build_nvfp4_graph(256, 256, 512, negative_scale=(True, True))
    g.validate()
    g.build_operation_graph()
    try:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as exc:  # no backend plan either: the error names the decline
        assert "is_negative_scale=True" in str(exc)
    else:
        assert not any(g.get_plan_name_at_index(i).startswith("frost_gemm") for i in range(g.get_execution_plan_count()))


@pytest.mark.cpu_only_test
def test_sm100_analyze_graph_declines_signed_negative_scale():
    """Host-only: the sm100 tree's ``_analyze_graph`` declines ``is_negative_scale=True`` on either
    operand's E4M3 scales, as the sm120 tree does. The same graph without it, and a flagged E8M0
    graph (no sign bit), pass the analysis."""
    for side in ("SFA", "SFB"):
        flagged = _build_nvfp4_graph(256, 256, 512, negative_scale=(side == "SFA", side == "SFB"))
        with pytest.raises(NotImplementedError, match=f"is_negative_scale=True on its fp8_e4m3 scale factors '{side}'"):
            C100._analyze_graph(flagged)
    C100._analyze_graph(_build_nvfp4_graph(256, 256, 512))
    C100._analyze_graph(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, negative_scale=(True, True)))


@requires_sm100
def test_sm100_block_scale_declines_signed_negative_scale():
    """``is_negative_scale=True`` asks for ``x * s`` with signed E4M3 scales, but the tcgen05
    block-scale MMA reads every scale as unsigned ``.ue4m3``: the plan ran and ignored the sign. The
    FROST engine and the sm100 JIT decline the attribute on either operand's E4M3 scales; the same
    graph without it, and a flagged E8M0 graph, keep their plans."""
    from cudnn.gemm.frost.engine import FrostGemmEngine

    engine = FrostGemmEngine()
    for side in ("SFA", "SFB"):
        flagged = _build_nvfp4_graph(256, 256, 512, negative_scale=(side == "SFA", side == "SFB"))
        match = f"is_negative_scale=True on its fp8_e4m3 scale factors '{side}'"
        with pytest.raises(NotImplementedError, match=match):
            engine.check_support(flagged)
        with pytest.raises(NotImplementedError, match=match):
            C100.jit_from_cudnn_graph(flagged, **_kw(_SM100_BS_128))
    engine.check_support(_build_nvfp4_graph(256, 256, 512))
    engine.check_support(_build_nvfp4_graph(256, 256, 512, block_size=32, sf_dt=cudnn.data_type.FP8_E8M0, negative_scale=(True, True)))


@requires_sm120
def test_sm120_block_scale_n_past_grid_y_is_refused():
    """The block-scale template launches one CTA per output tile like the dense one, so N tiles
    past CUDA's 65535 grid.y are declined at plan time and refused per call, before any write."""
    narrow = "CONFIG_sm120_128x16x128_16x16x32_cluster1x1_warps8x1"
    M, K, n = 32, 256, 65536 * 16
    C120.probe_chain(analyze(_build_nvfp4_graph(M, 65535 * 16, K)), by_name(narrow))
    with pytest.raises(NotImplementedError, match=r"grid\.y = ceil\(N=1048576 / 16\) = 65536"):
        jit_from_cudnn_graph(_build_nvfp4_graph(M, n, K), **_kw(narrow))
    g = _build_nvfp4_graph(M, 256, K)
    _, binding = analyze_with_binding(g)
    plan = jit_from_cudnn_graph(g, **_kw(narrow))
    c = torch.full((1, M, n), -123.0, dtype=torch.float16, device="cuda")
    pack = {
        binding.a_operands[0]: torch.zeros(1, M, K // 2, dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2),
        binding.b_operands[0]: torch.zeros(1, n, K // 2, dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2),
        binding.outputs[0]: c,
        binding.sfa_operands[0]: torch.ones(1, 128, K // 16, device="cuda").to(torch.float8_e4m3fn),
        binding.sfb_operands[0]: torch.ones(1, n, K // 16, device="cuda").to(torch.float8_e4m3fn),
    }
    with pytest.raises(ValueError, match=r"grid\.y = ceil\(N=1048576 / 16\) = 65536"):
        plan(pack)
    torch.cuda.synchronize()
    assert torch.all(c == -123)


# The dense template reads each F8_128x4 scale-factor operand as the packed blob of the call's own problem size (B29):
# 512 B per atom of 128 rows x 4 scales, ceil((K / block) / 4) atoms per 128-row block, the row blocks of a batch plane
# and then the planes back to back. A bound buffer supplies only pointer, bytes and alignment, so any buffer holding that
# blob at its start is read correctly; a DECLARED layout that puts a plane or a row block elsewhere -- at the declared
# problem size, or at the size a call runs -- is declined at check_support or refused before the launch. At another size
# only an SF slot of exactly the run's own SF extents (an override to them, or a buffer of them) escapes the refusal,
# and a call that reads no scale factor (no row, no column or no whole scale block along K) is not judged at all.
# MXFP8 (block 32) with K=512 reads 4 atoms (16 scales) per row; scales vary per block, so a misread shows up in the
# numbers.
_SF_K = 512


def _build_sm120_sf_graph(B, M, N, sfa_dim, sfb_dim, nvfp4=False, override=False):
    """Batched MXFP8 (or NVFP4) matmul declaring SFA ``sfa_dim`` = [planes, rows, SF-K] and SFB ``sfb_dim`` =
    [planes, SF-K, rows]: ``(graph, {name: tensor})``."""
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        **({"is_override_shape_enabled": True} if override else {}),
    )
    data_dt, block = (cudnn.data_type.FP4_E2M1, 16) if nvfp4 else (cudnn.data_type.FP8_E4M3, 32)
    sf = dict(data_type=cudnn.data_type.FP8_E4M3 if nvfp4 else cudnn.data_type.FP8_E8M0, reordering_type=cudnn.tensor_reordering.F8_128x4)
    t = dict(
        A=g.tensor(name="A", dim=[B, M, _SF_K], stride=[M * _SF_K, _SF_K, 1], data_type=data_dt),
        B=g.tensor(name="B", dim=[B, _SF_K, N], stride=[_SF_K * N, 1, _SF_K], data_type=data_dt),
        SFA=g.tensor(name="SFA", dim=list(sfa_dim), stride=[sfa_dim[1] * sfa_dim[2], sfa_dim[2], 1], **sf),
        SFB=g.tensor(name="SFB", dim=list(sfb_dim), stride=[sfb_dim[1] * sfb_dim[2], 1, sfb_dim[1]], **sf),
    )
    Ad = g.block_scale_dequantize(input=t["A"], descale=t["SFA"], block_size=[1, block])
    Bd = g.block_scale_dequantize(input=t["B"], descale=t["SFB"], block_size=[block, 1])
    t["O"] = g.matmul(A=Ad, B=Bd, name="mm")
    t["O"].set_output(True).set_data_type(cudnn.data_type.HALF)
    return g, t


def _packed_sf_dims(B, M, N):
    """The MXFP8 declarations of the packed blob: ``(sfa_dim, sfb_dim)`` padded to whole 128 x 4 atoms."""
    return (B, _ceil_div(M, 128) * 128, _SF_K // 32), (B, _SF_K // 32, _ceil_div(N, 128) * 128)


def _sm120_mxfp8_sf_case(B, M, N):
    """(A, B, logical E8M0 SFA / SFB as uint8 [B, rows, K / 32], fp16 reference)."""
    torch.manual_seed(29)
    a = (torch.randn(B, M, _SF_K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(B, N, _SF_K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sfa = _rand_e8m0((B, M, _SF_K // 32), "cuda").view(torch.uint8)
    sfb = _rand_e8m0((B, N, _SF_K // 32), "cuda").view(torch.uint8)

    def deq(x, s):
        return x.float() * s.view(torch.float8_e8m0fnu).float().repeat_interleave(32, -1)

    ref = torch.stack([deq(a[i], sfa[i]) @ deq(b[i], sfb[i]).t() for i in range(B)]).to(torch.float16)
    return a, b, sfa, sfb, ref


def _sf_planes(scales, rows, sf_k):
    """``(B, rows, sf_k)`` E8M0 buffer: batch plane l is the F8_128x4 blob of ``scales[l]`` padded to ``rows x sf_k``."""
    planes = []
    for plane in scales:
        padded = torch.zeros(rows, sf_k, dtype=torch.uint8, device=plane.device)
        padded[: plane.shape[0], : plane.shape[1]] = plane
        planes.append(_to_blocked(padded))
    return torch.stack(planes).view(len(planes), rows, sf_k).view(torch.float8_e8m0fnu)


def _sf_prefix(scales, shape):
    """A zeroed E8M0 buffer of ``shape`` whose first bytes are the packed blob of ``scales`` (the run's own planes)."""
    blob = _sf_planes(scales, _ceil_div(scales.shape[1], 128) * 128, _ceil_div(scales.shape[2], 4) * 4).view(torch.uint8).flatten()
    buf = torch.zeros(shape, dtype=torch.uint8, device=scales.device)
    buf.view(-1)[: blob.numel()] = blob
    return buf.view(torch.float8_e8m0fnu)


def _sm120_sf_plan(g, python):
    """Index of the first FROST (``python``) or cuDNN backend plan of ``g`` that passes check_support, left selected
    and built; ``None`` when that engine offers none. That includes a graph no engine proposes a plan for, which
    ``create_execution_plans`` reports by raising: the cuDNN 9.29 and 9.30 backends reject an F8_128x4 scale tensor
    declared at other than the packed blob's extents at finalize, where 9.24 accepts it."""
    from cudnn.engines import is_python_engine

    g.validate()
    g.build_operation_graph()
    try:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError:
        return None
    for i in range(g.get_execution_plan_count()):
        if is_python_engine(g.get_engine_and_knobs_at_index(i)[0]) != python:
            continue
        g.select_plan(i)
        try:
            g.check_support()
        except (NotImplementedError, cudnn.cudnnGraphNotSupportedError):
            continue
        g.build_plans()
        return i
    return None


@requires_sm120
@pytest.mark.parametrize(
    "B, M, N, sfa_dim, sfb_dim, nvfp4, swap_ab, declined",
    [
        (2, 100, 128, (2, 256, 16), (2, 16, 128), False, False, "SFA [2, 256, 16] spaces its 2 planes 8 atoms apart"),
        (2, 128, 100, (2, 128, 16), (2, 16, 256), False, False, "SFB [2, 16, 256] spaces its 2 planes 8 atoms apart"),
        (2, 128, 100, (2, 128, 16), (2, 16, 256), False, True, "SFB [2, 16, 256] spaces its 2 planes 8 atoms apart"),
        (1, 256, 128, (1, 256, 32), (1, 16, 128), False, False, "SFA [1, 256, 32] has 32 scales along K (8 atoms)"),
        (2, 100, 128, (1, 256, 32), (2, 16, 128), False, False, "SFA [1, 256, 32] has 32 scales along K (8 atoms)"),
        (2, 100, 128, (2, 256, 32), (2, 32, 128), True, False, "SFA [2, 256, 32] spaces its 2 planes 16 atoms apart"),
    ],
    ids=["sfa-batch-planes", "sfb-batch-planes", "sfb-batch-planes-swap-ab", "sfa-k-padding", "stacked-rows-k-padding", "nvfp4-sfa-batch-planes"],
)
def test_sm120_block_scale_declines_sf_declared_past_the_packed_blob(B, M, N, sfa_dim, sfb_dim, nvfp4, swap_ab, declined):
    """B29: the dense template reads F8_128x4 scales as the packed blob of the problem size, so a declared layout that
    pads a batch plane past it, or makes SF-K wider than its row-block pitch, would be read from the wrong rows (batch 1,
    or rows 128..255, came out all zero on SM120). It is declined by check_support and the direct JIT; a swap-AB plan
    names the graph's tensors and extents."""
    from cudnn.gemm.frost.compiler import probe_supported

    g, _ = _build_sm120_sf_graph(B, M, N, sfa_dim, sfb_dim, nvfp4=nvfp4)
    config = dataclasses.replace(by_name(_SM120_BS_128), swap_ab=swap_ab)
    declined = rf"\(M={M}, N={N}, K={_SF_K}, block {16 if nvfp4 else 32};.*" + re.escape(declined + ", but the template reads")
    with pytest.raises(NotImplementedError, match=declined):
        probe_supported(g)
    with pytest.raises(NotImplementedError, match=declined):
        C120.probe_supported(g, config)
    with pytest.raises(NotImplementedError, match=declined):
        jit_from_cudnn_graph(g, config=config)


@requires_sm120
@pytest.mark.parametrize(
    "B, M, sfa_dim",
    [
        (2, 100, (2, 100, 16)),  # logical rows
        (2, 100, (2, 128, 16)),  # padded to whole atoms
        (1, 200, (1, 512, 16)),  # batch 1: more rows leave the row blocks the template reads where they are
        (1, 100, (1, 128, 32)),  # one row block: the template reads its first 4 atoms
        (2, 100, (1, 256, 16)),  # the batch planes stacked as rows, the template's own order
    ],
    ids=["logical", "padded", "batch1-max-m", "k-padding-one-row-block", "batches-stacked-as-rows"],
)
def test_sm120_block_scale_runs_sf_declared_where_the_template_reads_it(B, M, sfa_dim):
    """The controls of the decline above (accept means run): a declared layout the template reads where it lies is
    accepted, and a buffer laid out as declared gives the reference result."""
    from cudnn.gemm.frost.compiler import probe_supported

    N = 128
    sfb_dim = _packed_sf_dims(B, M, N)[1]
    g, _ = _build_sm120_sf_graph(B, M, N, sfa_dim, sfb_dim)
    probe_supported(g)
    a, b, sfa_log, sfb_log, ref = _sm120_mxfp8_sf_case(B, M, N)
    rows, sf_k = _ceil_div(sfa_dim[1], 128) * 128, _ceil_div(sfa_dim[2], 4) * 4
    sfa = _sf_planes(sfa_log, rows // B, sf_k).view(1, rows, sf_k) if sfa_dim[0] != B else _sf_planes(sfa_log, rows, sf_k)
    plan = _plan(g, config=by_name(_SM120_BS_128))
    out = torch.full((B, M, N), float("nan"), dtype=torch.float16, device="cuda")
    plan(_vp_bs(plan, a, b, out, sfa, _sf_planes(sfb_log, sfb_dim[2], sfb_dim[1])))
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=2e-1, rtol=2e-2)


@requires_sm120
@pytest.mark.parametrize(
    "binding",
    [
        "packed",
        "flat",
        "plane-per-batch-flat",
        "batches-stacked-as-rows",
        "packed-prefix-in-larger-planes",
        "packed-prefix-in-wider-rows",
        "atom-rows-of-4",
        "atom-planes",
        "one-atom-row",
    ],
)
def test_sm120_block_scale_reads_any_sf_binding_as_the_packed_blob(binding):
    """A bound SF buffer supplies pointer, bytes and alignment only (the declaration is the contract), which is how every
    cuDNN backend engine reads it: under the packed declaration, every dense view of the packed blob and a larger buffer
    holding it at its start give the reference result. A buffer's own shape is never read as a layout: at the declared
    problem size it is not checked, and at another size it only decides whether the call runs (see the refusal test)."""
    wide = binding in ("packed-prefix-in-wider-rows", "atom-rows-of-4", "atom-planes", "one-atom-row")
    B, M, N = (1, 256, 128) if wide else (2, 100, 128)
    a, b, sfa_log, sfb_log, ref = _sm120_mxfp8_sf_case(B, M, N)
    g, _ = _build_sm120_sf_graph(B, M, N, *_packed_sf_dims(B, M, N))
    plan = _plan(g, config=by_name(_SM120_BS_128))
    packed = _sf_planes(sfa_log, _ceil_div(M, 128) * 128, 16)
    sfa = {
        "packed": lambda: packed,
        "flat": lambda: packed.view(1, 1, -1),
        "plane-per-batch-flat": lambda: packed.view(B, -1, 1),
        "batches-stacked-as-rows": lambda: packed.view(1, -1, 16),
        "packed-prefix-in-larger-planes": lambda: _sf_prefix(sfa_log, (B, 256, 16)),  # the run's blob in a max-M buffer
        "packed-prefix-in-wider-rows": lambda: _sf_prefix(sfa_log, (B, 256, 32)),
        "atom-rows-of-4": lambda: packed.view(1, -1, 4),
        "atom-planes": lambda: packed.view(-1, 32, 16),
        "one-atom-row": lambda: packed.view(1, -1, 512),
    }[binding]()
    out = torch.full((B, M, N), float("nan"), dtype=torch.float16, device="cuda")
    plan(_vp_bs(plan, a, b, out, sfa, _sf_planes(sfb_log, 128, 16)))
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=2e-1, rtol=2e-2)


def _sm120_sf_override(t, B, M, N, sf_rows=None, side="SFA"):
    """Execute-time override kwargs running M rows (``side`` SFA: A and O) or N columns (SFB: B and O), plus that side's
    SF at ``[B, sf_rows, 16]`` (SFB: ``[B, 16, sf_rows]``) when ``sf_rows`` is given."""
    if side == "SFA":
        geometry = {t["A"]: ([B, M, _SF_K], [M * _SF_K, _SF_K, 1]), t["O"]: ([B, M, N], [M * N, N, 1])}
        sf = ([B, sf_rows, 16], [sf_rows * 16, 16, 1]) if sf_rows is not None else None
    else:
        geometry = {t["B"]: ([B, _SF_K, N], [_SF_K * N, 1, _SF_K]), t["O"]: ([B, M, N], [M * N, N, 1])}
        sf = ([B, 16, sf_rows], [sf_rows * 16, 1, 16]) if sf_rows is not None else None
    if sf is not None:
        geometry[t[side]] = sf
    return dict(
        override_uids=[x.get_uid() for x in geometry],
        override_shapes=[s for s, _ in geometry.values()],
        override_strides=[st for _, st in geometry.values()],
    )


@requires_sm120
@pytest.mark.parametrize(
    "case",
    ["packed-prefix-in-larger-planes", "override-shape-sf-at-run-extents", "override-shape-batch1-sf-as-declared"],
)
def test_sm120_block_scale_sf_bindings_run_alike_on_frost_and_the_backend(case):
    """Rule 9 for the bindings above: the same caller code gives the reference result on the FROST plan and on the cuDNN
    backend plan. A larger buffer holding the packed blob under the packed declaration; a graph built at M=256 that runs
    M=100 with SFA overridden to the run's extents [2, 128, 16] along with A and O (as cuDNN's dynamic-shape quantize test
    and FlashInfer do), its buffer still the larger one; and a batch-1 graph built at M=256 that runs M=200 with SFA left
    at its declaration, which lays out the 2 row blocks the template reads at M=200 where it reads them."""
    B, built_m, M = {"packed-prefix-in-larger-planes": (2, 100, 100), "override-shape-sf-at-run-extents": (2, 256, 100)}.get(case, (1, 256, 200))
    N = 128
    a, b, sfa_log, sfb_log, ref = _sm120_mxfp8_sf_case(B, M, N)
    sfa = _sf_planes(sfa_log, 256, 16) if B == 1 else _sf_prefix(sfa_log, (B, 256, 16))
    outs = {}
    for python in (True, False):
        g, t = _build_sm120_sf_graph(B, built_m, N, *_packed_sf_dims(B, built_m, N), override=built_m != M)
        index = _sm120_sf_plan(g, python)
        if index is None:
            assert not python, "the FROST engine declined this graph"
            pytest.skip("no cuDNN backend plan for this graph on this build")
        kw = _sm120_sf_override(t, B, M, N, 128 if case == "override-shape-sf-at-run-extents" else None) if built_m != M else {}
        workspace = torch.empty(max(1, g.get_workspace_size()), dtype=torch.uint8, device="cuda")
        out = torch.full((B, M, N), float("nan"), dtype=torch.float16, device="cuda")
        pack = {t["A"]: a, t["B"]: b.transpose(1, 2), t["SFA"]: sfa, t["SFB"]: _sf_planes(sfb_log, 128, 16), t["O"]: out}
        g.execute_plan_at_index(pack, workspace, index=index, **kw)
        torch.cuda.synchronize()
        outs["frost" if python else "backend"] = out
    for engine, out in outs.items():
        torch.testing.assert_close(out, ref, atol=2e-1, rtol=2e-2, msg=lambda m, engine=engine: f"{engine}: {m}")


@requires_sm120
@pytest.mark.parametrize("route", ["engine", "engine-sfb", "direct", "direct-swap-ab"])
def test_sm120_block_scale_refuses_sf_declared_for_another_problem_size(route):
    """B29 at a problem size the plan was not declared for: built at 256 rows (M; N on the SFB routes) with that side's
    SF declared for them ([2, 256, 16]: batch planes 4096 B apart), a call running one 128-row block (M = 100; N = 120,
    which keeps the fp16 output rows 16-B aligned) -- A or B and O overridden on the engine routes, smaller buffers on
    the direct ones -- would have the template read batch 1 at 2048 B, while the declaration (which the cuDNN backend
    engines that honour it read) keeps it at 4096 B. Scales laid out as declared are refused before the launch through
    every view of their bytes, naming the graph's tensors and extents. An SF slot of exactly the run's extents runs: a
    buffer of them, the same bytes with the planes stacked as rows, and on the engine routes an SF override to them over
    the larger buffer (what FlashInfer passes)."""
    sfb = route in ("engine-sfb", "direct-swap-ab")
    engine = route.startswith("engine")
    B, M, N = (2, 128, 120) if sfb else (2, 100, 128)
    a, b, sfa_log, sfb_log, ref = _sm120_mxfp8_sf_case(B, M, N)
    side, other, scales = ("SFB", "SFA", sfb_log) if sfb else ("SFA", "SFB", sfa_log)
    packed = {"SFA": _sf_planes(sfa_log, 128, 16), "SFB": _sf_planes(sfb_log, 128, 16)}
    built = (M, 256) if sfb else (256, N)
    g, t = _build_sm120_sf_graph(B, *built, *_packed_sf_dims(B, *built), override=engine)
    if engine:
        index = _sm120_sf_plan(g, python=True)
        assert index is not None, "the FROST engine declined this graph"
        workspace = torch.empty(max(1, g.get_workspace_size()), dtype=torch.uint8, device="cuda")

        def run(sf, out, sf_rows=None):  # an overridden B in kernel order: the pack writes the override in its axis order
            pack = {t["A"]: a, t["B"]: b if sfb else b.transpose(1, 2), t[side]: sf, t[other]: packed[other], t["O"]: out}
            g.execute_plan_at_index(pack, workspace, index=index, **_sm120_sf_override(t, B, M, N, sf_rows, side))

    else:
        plan = _plan(g, config=dataclasses.replace(by_name(_SM120_BS_128), swap_ab=route == "direct-swap-ab"))

        def run(sf, out, sf_rows=None):  # B in kernel order: the call's N cannot be read off a graph-order view
            plan({t["A"]: a, t["B"]: b, t[side]: sf, t[other]: packed[other], t["O"]: out})

    declared = "SFB [2, 16, 256]" if sfb else "SFA [2, 256, 16]"
    refused = (
        rf"declared for \(M, N, K\) = \({built[0]}, {built[1]}, 512\) and runs \({M}, {N}, 512\), where "
        + re.escape(f"{declared} (as declared) spaces its 2 planes 8 atoms apart, but the template reads batch l at l x 4 atoms")
        + ".*"
        + re.escape(f"override {side} to {[2, 16, 128] if sfb else [2, 128, 16]}")
    )
    as_declared = _sf_planes(scales, 256, 16)  # batch 1 at 4096 B, where the declaration puts it
    for view in ((2, 256, 16), (1, 512, 16), (4, 128, 16), (512, 16, 1), (-1,)):
        out = torch.full((B, M, N), float("nan"), dtype=torch.float16, device="cuda")
        with pytest.raises(ValueError, match=refused):
            run(as_declared.view(view), out)
        torch.cuda.synchronize()
        assert torch.isnan(out).all().item(), f"the call refused with the SF bound as {view} must not launch"
    runs = [(packed[side], None), (packed[side].view(1, 256, 16), None)]
    if engine:
        runs.append((_sf_prefix(scales, (B, 256, 16)), 128))
    for sf, sf_rows in runs:
        out = torch.full((B, M, N), float("nan"), dtype=torch.float16, device="cuda")
        run(sf, out, sf_rows)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=2e-1, rtol=2e-2, msg=lambda m, s=tuple(sf.shape), r=sf_rows: f"SF {s}, SF override rows {r}: {m}")


@pytest.mark.cpu_only_test
def test_sm120_block_scale_sf_check_leaves_an_empty_call_to_the_launch_path():
    """The execute-time check above judges where the template would read the declared scale factors at the call's size.
    A call with no row, no column or no whole scale block along K (K below the block size) reads none, so the check
    leaves it to the launch path, which owns zero extents. Judging it would compare the declaration with an empty plane:
    at 0 rows any declaration of several batch planes, the packed one included, would look misplaced, and at 0 atoms per
    row so would any declaration read over more than one 128-row block, batch 1 included. The exemption ends at one
    scale block: from K = block size the call reads one atom per row block and is judged like any other call. The
    declared packed SF (4 atoms per row block) is refused at K = 32 (one scale) and K = 128 (one full atom of 4 scales),
    on the batched plan and on the batch-1 plan read over two row blocks, while SF slots of the run's own extents pass;
    NVFP4 draws the same line at its block of 16. More rows than the declared planes hold are still refused.
    Host-only: each plan declares the packed SFs at (M, N, K) = (100, 128, 512) and is built the way the JIT path builds
    it, without compiling; both SF slots are bound with the declared extents unless noted, and only the extents of the
    CPU buffers are read."""
    from pathlib import Path

    def plan(B, nvfp4=False):
        """``reject(m, n, k, sf)``: the check's verdict on a call at (m, n, k), A and B in kernel order and both SF slots
        bound with extents ``sf`` (kernel orientation; by default the declared ones)."""
        block = 16 if nvfp4 else 32
        declared = (B, 128, _SF_K // block)
        g, _ = _build_sm120_sf_graph(B, 100, 128, declared, (B, _SF_K // block, 128), nvfp4=nvfp4)
        config = by_name(_SM120_BS_128)
        chain, binding = C120._analyze_graph(g)
        use_tma = C120._use_tma_store_epi(chain, config)
        compiled = C120.CompiledFusedGemm(
            chain=chain,
            config=config,
            aux_names=[aux.name for aux in chain.aux_tensors],
            generated_path=Path("unused"),
            _launchable=lambda *args, **kwargs: pytest.fail("the scale-factor check launched the kernel"),
            block_scale=True,
            binding=binding,
            store_modes=C120._store_modes(chain, config),
            use_tma_store=use_tma,
            vec_bytes_epi=C120._out_vec_bytes(chain, config, use_tma),
            workspace_bytes=C120._splitk_workspace_bytes(chain, config),
        )
        recipe = compiled.recipe
        assert recipe.block_size == block

        def reject(m, n, k, sf=declared):
            bufs = [None] * len(compiled.bound)
            for op in recipe.inputs:
                bufs[op.index] = torch.empty(op.batch, n if op.is_b else m, k // op.kpack, dtype=torch.uint8)
            for slot in recipe.sf:
                bufs[slot.index] = torch.empty(sf, dtype=torch.uint8)
            for out in recipe.outputs:
                bufs[out.index] = torch.empty(B, m, n, dtype=torch.float16)
            return C120._dense_sf_runtime_reject(compiled, bufs)

        return reject

    batched, batch1, nvfp4 = plan(2), plan(1), plan(2, nvfp4=True)
    for mnk in ((0, 128, _SF_K), (100, 0, _SF_K), (100, 128, 0), (100, 128, 16), (100, 128, 31)):
        assert batched(*mnk) is None, f"B = 2, (M, N, K) = {mnk}"
    assert batch1(200, 128, 16) is None, "B = 1, (M, N, K) = (200, 128, 16)"
    assert nvfp4(100, 128, 8) is None, "NVFP4, (M, N, K) = (100, 128, 8)"
    planes = "SFA [2, 128, 16] (as declared) spaces its 2 planes 4 atoms apart, but the template reads batch l at l x 1 atoms"
    sf_k = "SFA [1, 128, 16] (as declared) has 16 scales along K (4 atoms), but the template reads its 2 128-row blocks 1 atoms apart"
    for k in (32, 128):
        reason = batched(100, 128, k)
        assert reason is not None and planes in reason, f"B = 2, K = {k}: {reason}"
        assert batched(100, 128, k, sf=(2, 128, 4)) is None, f"B = 2, K = {k}, SF slots of the run's extents"
        reason = batch1(200, 128, k)
        assert reason is not None and sf_k in reason, f"B = 1, M = 200, K = {k}: {reason}"
    reason = nvfp4(100, 128, 16)
    assert (
        reason is not None and "SFA [2, 128, 32] (as declared) spaces its 2 planes 8 atoms apart, but the template reads batch l at l x 1 atoms" in reason
    ), f"NVFP4, K = 16: {reason}"
    reason = batched(200, 128, _SF_K)
    assert reason is not None and "SFA [2, 128, 16] (as declared) spaces its 2 planes 4 atoms apart" in reason, f"B = 2, M = 200: {reason}"


@requires_sm120
def test_sm120_block_scale_engine_route_declines_sf_declared_past_the_packed_blob():
    """B29 through the FROST engine: SFA declared [2, 256, 16] for M=100 (each batch plane laid out for 256 rows) leaves
    the graph without a FROST plan that passes check_support, so it is routed to another engine, or to none where the
    cuDNN backend rejects that declaration too (9.29 and 9.30 do); the packed declaration keeps its FROST plan."""
    for sfa_dim, served in (((2, 256, 16), False), ((2, 128, 16), True)):
        g, _ = _build_sm120_sf_graph(2, 100, 128, sfa_dim, (2, 16, 128))
        assert (_sm120_sf_plan(g, python=True) is not None) == served, f"SFA declared {list(sfa_dim)}"
