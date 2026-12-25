# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoE grouped block-scale matmul forward (NVFP4, mode=NONE): analyzer detection
(dequant + moe folded → both `moe` and `block_scale` set) + end-to-end vs a torch
dequant + group-loop reference. Covers the BxE > E case."""

from __future__ import annotations

import math
import pathlib

import cudnn
from dataclasses import replace

import pytest
import torch

from gemm_test_utils import (
    requires_sm100_tree,
    requires_sm100,
    requires_sm107,
    requires_sm120,
    keep_kernel_ptx,
    kernel_ptx,
    brev_bfind_types,
    Plan as _plan,
    vp_bs as _vp_bs,
    E2M1 as _E2M1,
    ceil_div as _ceil_div,
    to_blocked as _to_blocked,
    unpack_fp4 as _unpack_fp4,
    rand_e8m0 as _rand_e8m0,
    block_quant_ref as _block_quant_ref,
    reduction_ref as _reduction_ref,
    reduction_dims as _reduction_dims,
    assert_block_scale_reduction_close as _assert_block_scale_reduction_close,
    assert_quant_scale_blob_guard as _assert_quant_scale_blob_guard,
    with_static_segmented_capacity as _with_static_segmented_capacity,
    plan_as_sm100,
)
from moe_block_scale_test_utils import _COMBOS, _build_graph

from cudnn.gemm.frost.dtypes import DTYPE_FROM_CUDNN as _DTYPE_FROM_CUDNN
from cudnn.gemm.frost import compiler as C
from cudnn.gemm.frost.compiler import jit_from_cudnn_graph
from cudnn.gemm.frost.fusion_ir import segmented_row_scale_capacity_rows
from cudnn.gemm.frost.graph_analyzer import analyze, analyze_with_binding
from cudnn.gemm.frost.tile_config import by_name
from test_matmul import _f8_row_scale_addr

pytestmark = pytest.mark.L0

_WEIGHT_TEMPLATE = "sm100_moe_grouped_block_scale_matmul_fwd_swap_ab.py"


@pytest.mark.cpu_only_test
def test_moe_swap_ab_lowers_internal_operation():
    from cudnn.gemm.frost.fusion_ir import MoeSwapAbSpec, swap_ab
    from cudnn.gemm.frost.graph_analyzer import swap_ab_binding
    from cudnn.gemm.frost.kernel_registry import GraphType, classify_graph_type, select_template

    graph = _build_graph(2, 173, 256, 256, num_groups=6)
    chain, binding = analyze_with_binding(graph)
    swapped = swap_ab(chain)
    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=True)
    C.probe_chain(chain, cfg)
    assert isinstance(swapped.moe, MoeSwapAbSpec)
    assert classify_graph_type(swapped) is GraphType.MOE_BLOCK_SCALE_SWAP_AB
    assert select_template(swapped, cfg).file == _WEIGHT_TEMPLATE
    assert (swapped.matmul.M, swapped.matmul.N) == (256, 173)
    assert swapped.output_specs[0].major == "m"
    swapped_binding = swap_ab_binding(binding)
    assert swapped_binding.a_operands == binding.b_operands
    assert swapped_binding.sfa_operands == binding.sfb_operands
    assert swapped_binding.first_token_offset is binding.first_token_offset
    assert swapped_binding.outputs == binding.outputs
    assert swap_ab(swapped) == chain
    assert analyze(graph) == chain


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cta_n", (32, 64))
def test_moe_swap_ab_preserves_block_scale_tile_constraints(cta_n, monkeypatch):
    """Keep the transformed MoE scale layout within supported tile geometry."""
    sm100 = plan_as_sm100(monkeypatch)
    chain = analyze(_build_graph(2, 173, 256, 256, num_groups=6))
    cfg = by_name(f"CONFIG_sm100_256x{cta_n}x128_128x{cta_n}x32_cluster2x1_2ctamma")
    with pytest.raises(NotImplementedError, match="mma_tile_n % 128 == 0"):
        sm100.probe_chain(chain, replace(cfg, swap_ab=True))


def _narrow_n_config(width, *, mma_k=32, cluster="1x1", m_blocks=1):
    """Build an exact narrow-N config while preserving the requested strategy axes."""
    return f"CONFIG_sm100_{128 * m_blocks}x{width}x128_128x{width}x{mma_k}_cluster{cluster}_1ctamma"


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("cta_m,cta_n,cta_group", [(256, 128, 1), (256, 128, 2), (512, 32, 1)])
def test_moe_block_scale_resident_sf_multi_mma_m(combo, swap_ab, cta_m, cta_n, cta_group):
    """Preserve segmented MoE scale addressing with resident words and MMA-M blocks."""
    cluster, mode = ("1x1", "1ctamma") if cta_group == 1 else ("2x1", "2ctamma")
    _run_e2e(
        E=2,
        S=811,
        N=264,
        K=1024,
        offsets_list=[0, 1, 1, 304, 433, 807, 811],
        combo=combo,
        config_name=f"CONFIG_sm100_{cta_m}x{cta_n}x128_128x{cta_n}x32_cluster{cluster}_{mode}",
        cta_group=cta_group,
        swap_ab=swap_ab,
    )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("width", range(8, 128, 8))
@pytest.mark.parametrize("swap_ab", [False, True])
def test_moe_block_scale_narrow_n_support(width, swap_ab):
    """Admit supported narrow MoE geometry through the registry funnel."""
    chain = analyze(_build_graph(2, 811, 264, 512, num_groups=6))
    C.probe_chain(chain, replace(by_name(_narrow_n_config(width)), swap_ab=swap_ab))


@requires_sm100
@pytest.mark.parametrize("width", range(8, 128, 8))
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
def test_moe_block_scale_narrow_n_ragged_groups(width, swap_ab, combo):
    """Handle ragged and empty token groups with narrow feature tiles."""
    _run_e2e(
        E=2,
        S=811,
        N=264,
        K=512,
        offsets_list=[0, 1, 1, 304, 433, 807, 811],
        combo=combo,
        config_name=_narrow_n_config(width),
        cta_group=1,
        swap_ab=swap_ab,
    )


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 64, 96, 120])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("cluster,m_blocks", [("2x1", 1), ("1x2", 1), ("2x2", 1), ("1x1", 2)])
def test_moe_block_scale_narrow_n_cluster(width, swap_ab, cluster, m_blocks):
    """Preserve grouped scale addressing under cluster multicast."""
    _run_e2e(
        E=2,
        S=811,
        N=264,
        K=512,
        offsets_list=[0, 1, 1, 304, 433, 807, 811],
        config_name=_narrow_n_config(width, cluster=cluster, m_blocks=m_blocks),
        cta_group=1,
        swap_ab=swap_ab,
    )


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 64, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("force_stg", [False, True])
def test_moe_block_scale_narrow_n_aligned_m_major(width, swap_ab, force_stg):
    """Store aligned M-major MoE outputs without changing narrow scale addressing."""
    _run_e2e(
        E=2,
        S=768,
        N=256,
        K=512,
        offsets_list=[0, 0, 384, 384, 768, 768, 768],
        offset_multiple=384,
        config_name=_narrow_n_config(width),
        cta_group=1,
        swap_ab=swap_ab,
        output_major="m",
        force_stg=force_stg,
    )


@requires_sm107
@pytest.mark.parametrize("width", [8, 48, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
def test_moe_block_scale_narrow_n_k64(width, swap_ab, combo):
    """Execute narrow MoE tiles with the gated K64 block-scale instruction."""
    _run_e2e(
        E=2,
        S=811,
        N=264,
        K=512,
        offsets_list=[0, 1, 1, 304, 433, 807, 811],
        combo=combo,
        config_name=_narrow_n_config(width, mma_k=64),
        cta_group=1,
        swap_ab=swap_ab,
    )


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 48, 96, 120])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
def test_moe_block_scale_narrow_n_gather(width, swap_ab, combo):
    """Gather routed tokens while extracting the correct narrow weight scales."""
    _run_gather_block_scale(C, replace(by_name(_narrow_n_config(width)), swap_ab=swap_ab), combo=combo)


@requires_sm100
@pytest.mark.parametrize("width", [24, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("fp8_on_a", [False, True])
@pytest.mark.parametrize("mma_k", [32, pytest.param(64, marks=requires_sm107)])
def test_moe_block_scale_narrow_n_mixed(width, swap_ab, fp8_on_a, mma_k):
    """Keep mixed-width MoE data and scale extents independent."""
    _run_e2e_mixed(fp8_on_a, _narrow_n_config(width, mma_k=mma_k), swap_ab=swap_ab)


@requires_sm100
@pytest.mark.parametrize("width", [24, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("fake_a", [False, True])
@pytest.mark.parametrize("combo", ["mxfp4", "mxfp8"])
def test_moe_block_scale_narrow_n_one_sided(width, swap_ab, fake_a, combo):
    """Preserve the synthesized identity scale for one-sided MoE dequantization."""
    name = _narrow_n_config(width) + ("_swapAB" if swap_ab else "")
    test_e2e_one_sided_dequant(fake_a, combo, True, name)


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
def test_moe_block_scale_narrow_n_swiglu(width, swap_ab, combo):
    """Apply the fused SwiGLU epilogue to narrow grouped block-scale tiles."""
    from test_moe_grouped_block_scale_matmul_fwd_swiglu import test_dual_moe_grouped_block_scale_matmul_fwd_swiglu as run

    name = _narrow_n_config(width) + ("_swapAB" if swap_ab else "")
    run(combo, name, 1)


@requires_sm100
@pytest.mark.parametrize("width", [8, 24, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("dims", [[1, 1, 1], [1, 1, 256], [1, 811, 1]])
def test_moe_block_scale_narrow_n_reduction(width, swap_ab, dims):
    """Reduce narrow grouped outputs using the declared graph reduction semantics."""
    _run_e2e(
        E=2,
        S=811,
        N=256,
        K=512,
        offsets_list=[0, 1, 1, 304, 433, 807, 811],
        config_name=_narrow_n_config(width),
        cta_group=1,
        swap_ab=swap_ab,
        reduction_mode=cudnn.reduction_mode.ADD,
        reduction_dims=dims,
    )


@requires_sm100
@pytest.mark.parametrize("width", [32, 64, 96])
@pytest.mark.parametrize("swap_ab", [False, True])
def test_moe_block_scale_narrow_n_quant(width, swap_ab):
    """Quantize narrow grouped outputs while respecting token and scale boundaries."""
    _run_e2e(
        E=2,
        S=811,
        N=256,
        K=512,
        offsets_list=[0, 1, 1, 304, 433, 807, 811],
        config_name=_narrow_n_config(width),
        cta_group=1,
        swap_ab=swap_ab,
        quant=True,
    )


@requires_sm100
@pytest.mark.parametrize("width", [24, 64])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("mode", ["scatter", "combine"])
def test_moe_block_scale_narrow_n_routing(width, swap_ab, mode):
    """Preserve gather and scatter routing, output guards and capture replay."""
    plan = _run_e2e(
        E=2,
        S=258,
        N=256,
        K=512,
        offsets_list=[0, 3, 3, 131, 257, 258, 258],
        config_name=_narrow_n_config(width),
        cta_group=1,
        swap_ab=swap_ab,
        **{f"{mode}_top_k": 2},
    )
    if mode == "scatter" and not swap_ab:
        # Four 16-byte rows advance only 64 bytes: every second scatter4
        # source would violate TMA's 128-byte SMEM address alignment.
        assert plan._compiled.store_modes == (("stg",) if width == 24 else ("tma",))


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp8"])
def test_moe_block_scale_narrow_n_gather_public(swap_ab, combo, cudnn_handle):
    """Execute a narrow gather plan through the public graph lifecycle."""
    previous_stream = cudnn.get_stream(cudnn_handle)
    try:
        _run_gather_block_scale(
            C,
            replace(by_name(_narrow_n_config(24)), swap_ab=swap_ab),
            combo=combo,
            public=True,
            handle=cudnn_handle,
        )
    finally:
        cudnn.set_stream(cudnn_handle, previous_stream)


@requires_sm100
@pytest.mark.parametrize("cta_group", (1, 2))
@pytest.mark.parametrize(
    "output_major,offset_multiple,S,offsets,mode",
    [
        ("n", 1, 173, [0, 7, 7, 80, 151, 173, 173], "tma"),
        ("m", 1, 173, [0, 7, 7, 80, 151, 173, 173], "stg"),
        ("m", 8, 176, [0, 8, 8, 80, 152, 176, 176], "tma"),
    ],
)
def test_e2e_moe_swap_ab(cta_group, output_major, offset_multiple, S, offsets, mode):
    compiled = _run_e2e(
        swap_ab=True,
        E=2,
        S=S,
        N=256,
        K=256,
        offsets_list=offsets,
        config_name=f"CONFIG_sm100_128x128x128_128x128x32_cluster{cta_group}x1_{cta_group}ctamma",
        cta_group=cta_group,
        output_major=output_major,
        offset_multiple=offset_multiple,
    )
    assert compiled._compiled.store_modes == (mode,)
    assert (compiled.chain.matmul.M, compiled.chain.matmul.N) == (256, S)
    assert "sm100_moe_grouped_block_scale_matmul_fwd_swap_ab" in compiled.generated_path.read_text()


@requires_sm100
@pytest.mark.parametrize(
    "combo,cta_n,cta_group,cluster,weight_major,mma_k",
    [
        ("nvfp4", 128, 1, "1x2", "k", 32),
        ("nvfp4", 128, 2, "2x2", "k", 32),
        ("mxfp4", 128, 1, "2x2", "k", 32),
        ("mxfp8", 128, 2, "4x1", "k", 32),
        ("mxfp8", 128, 1, "1x2", "n", 32),
        ("nvfp4", 256, 2, "2x1", "k", 32),
        ("nvfp4", 256, 1, "1x1", "k", 32),
        pytest.param("nvfp4", 128, 2, "2x1", "k", 64, marks=requires_sm107),
        pytest.param("mxfp8", 128, 1, "1x1", "n", 64, marks=requires_sm107),
    ],
)
def test_e2e_moe_swap_ab_tiles(combo, cta_n, cta_group, cluster, weight_major, mma_k):
    _run_e2e(
        swap_ab=True,
        E=2,
        S=513,
        N=256,
        K=512,
        offsets_list=[0, 1, 1, 304, 401, 513, 513],
        combo=combo,
        config_name=f"CONFIG_sm100_128x{cta_n}x128_128x{cta_n}x{mma_k}_cluster{cluster}_{cta_group}ctamma",
        cta_group=cta_group,
        weight_major=weight_major,
    )


@requires_sm100
@pytest.mark.parametrize(
    "output_major,offset_multiple,S,offsets,force_stg",
    [
        ("n", 1, 173, [0, 7, 7, 80, 151, 173, 173], True),
        ("m", 1, 1, [0, 0, 0, 0, 0, 1, 1], False),
        ("m", 32, 512, [0, 32, 128, 256, 384, 512, 512], True),
        ("m", 2, 174, [0, 6, 6, 80, 150, 174, 174], False),
        ("m", 2, 174, [0, 8, 8, 80, 152, 174, 174], False),
        ("m", 256, 520, [0, 0, 256, 256, 512, 512, 512], False),
        ("n", 256, 520, [0, 0, 256, 256, 512, 512, 512], False),
    ],
)
def test_e2e_moe_swap_ab_alignment(output_major, offset_multiple, S, offsets, force_stg):
    plan = _run_e2e(
        swap_ab=True,
        E=2,
        S=S,
        N=256,
        K=256,
        offsets_list=offsets,
        config_name="CONFIG_sm100_128x128x128_128x128x32_cluster2x2_2ctamma",
        cta_group=2,
        output_major=output_major,
        offset_multiple=offset_multiple,
        force_stg=force_stg,
    )
    if force_stg or S % 8:
        assert plan._compiled.store_modes == ("stg",)
    if offset_multiple == 256:
        from cudnn.gemm.frost.sm100.compiler import _moe_aligned_offsets as aligned_offsets

        assert aligned_offsets(plan.chain, plan._compiled.config)


@requires_sm100
def test_e2e_moe_swap_ab_multiple_m_blocks_and_int64_offsets():
    _run_e2e(
        swap_ab=True,
        E=2,
        S=513,
        N=512,
        K=256,
        offsets_list=[0, 7, 7, 301, 481, 513, 513],
        config_name="CONFIG_sm100_256x128x128_128x128x32_cluster4x2_2ctamma",
        cta_group=2,
        offset_dt=cudnn.data_type.INT64,
        offset_torch_dt=torch.int64,
    )


@requires_sm100
@pytest.mark.parametrize("fp8_on_a", (True, False))
def test_e2e_moe_swap_ab_mixed_inputs(fp8_on_a, monkeypatch):
    from functools import partial

    monkeypatch.setattr(__import__(__name__), "_plan", partial(_plan, swap_ab=True))
    test_e2e_mixed_mxfp8_mxfp4(fp8_on_a, "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")


@requires_sm100
@pytest.mark.parametrize("fake_a", (True, False))
def test_e2e_moe_swap_ab_one_sided_dequant(fake_a, monkeypatch):
    from functools import partial

    monkeypatch.setattr(__import__(__name__), "_plan", partial(_plan, swap_ab=True))
    test_e2e_one_sided_dequant(fake_a, "mxfp4", True, "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")


@requires_sm100
@pytest.mark.parametrize("cta_group", (1, 2))
def test_e2e_moe_swap_ab_swiglu(cta_group, monkeypatch):
    from functools import partial
    import test_moe_grouped_block_scale_matmul_fwd_swiglu as cases

    monkeypatch.setattr(cases, "_plan", partial(_plan, swap_ab=True))
    from test_moe_grouped_block_scale_matmul_fwd_swiglu import test_dual_moe_grouped_block_scale_matmul_fwd_swiglu

    test_dual_moe_grouped_block_scale_matmul_fwd_swiglu(
        "nvfp4",
        f"CONFIG_sm100_128x128x128_128x128x32_cluster{cta_group}x1_{cta_group}ctamma",
        cta_group,
    )


@requires_sm100
@pytest.mark.parametrize("aligned", (False, True))
def test_e2e_moe_swap_ab_graph_coordinates_and_public_replay(aligned):
    from cudnn.engines.manifest import MANIFEST
    from cudnn.gemm.frost.knobs import GemmKnobs

    S, N, K, G, E = (256 if aligned else 173), (256 if aligned else 136), 128, 4, 2
    bounds = [0, 8, 8, 80, S]
    graph = _build_graph(E, S, N, K, G, output_dt=cudnn.data_type.FLOAT, offset_multiple=8 if aligned else 1)
    _, binding = analyze_with_binding(graph)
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
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x2_2ctamma")
    plan = _plan(graph, config=cfg, swap_ab=True)
    assert plan._compiled.store_modes == ("tma", "tma" if aligned else "stg")
    tok = torch.full((1, S, K // 2), 0x22, dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
    weight = torch.full((E, N, K // 2), 0x22, dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
    sf_k = K // 16
    sf_tok = torch.ones(segmented_row_scale_capacity_rows(S, G) * sf_k, device="cuda").to(torch.float8_e4m3fn).view(1, -1, sf_k)
    sf_weight = torch.ones(E, 256, sf_k, device="cuda").to(torch.float8_e4m3fn)
    offsets = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    bias_buf = torch.arange(G * N, dtype=torch.float32, device="cuda").view(G, 1, N)
    raw = torch.full((4 * S * N + 4096,), 0xAB, dtype=torch.uint8, device="cuda")
    base_buf = raw[: 4 * S * N].view(torch.float32).view(1, S, N)
    raw_m = torch.full((2 * ldm * N + 4096,), 0xAB, dtype=torch.uint8, device="cuda")
    value_buf = raw_m[: 2 * ldm * N].view(torch.bfloat16).view(1, N, ldm).transpose(1, 2)[:, :S, :]
    vp = _vp_bs(plan, tok, weight, [base_buf, value_buf], sf_tok, sf_weight, bias_buf, fto=offsets)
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
                graph.execute(
                    {**vp, binding.sfa_operands[0]: sf_tok.view(torch.uint8).view(-1)},
                    workspace,
                    handle=handle,
                )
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


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "kwargs,message",
    [
        (
            {
                "reduction_mode": cudnn.reduction_mode.AVG,
                "reduction_dims": [1, 1, 256],
                "reduction_dt": cudnn.data_type.INT32,
                "reduction_compute_dt": cudnn.data_type.INT32,
            },
            "requires fp32 compute",
        ),
        ({"output_dt": cudnn.data_type.FP4_E2M1}, "M-major"),
    ],
)
def test_moe_swap_ab_rejects_unsupported_epilogues(kwargs, message):
    cfg = by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma")
    with pytest.raises((ValueError, NotImplementedError), match=message):
        chain = analyze(_build_graph(2, 176, 256, 256, 4, **kwargs))
        C.probe_chain(chain, replace(cfg, swap_ab=True))


@requires_sm100
@pytest.mark.parametrize("case", ["row", "row_stg", "row_mmajor", "row_reorder", "row_grouped", "col", "col_grouped", "multi", "packed"])
def test_moe_swap_ab_quant(case):
    from test_moe_grouped_matmul_fwd import _run_moe_swap_ab_quant

    _run_moe_swap_ab_quant(case, block_scale=True)


@requires_sm100
@pytest.mark.parametrize("axis", ["scalar", "feature", "token", "token_tma", "group", "group_feature"])
def test_moe_swap_ab_block_scale_reductions_fp32(axis):
    from test_moe_grouped_matmul_fwd import _run_moe_swap_ab_reductions

    _run_moe_swap_ab_reductions(axis, block_scale=True)


@requires_sm100
@pytest.mark.parametrize("axis", ["scalar", "feature", "token", "token_tma", "group", "group_feature", "group_token"])
def test_moe_swap_ab_block_scale_avg_fp32(axis):
    from test_moe_grouped_matmul_fwd import _run_moe_swap_ab_reductions

    _run_moe_swap_ab_reductions(axis, block_scale=True, reduction_kind="avg")


@requires_sm100
@pytest.mark.parametrize("axis", ["scalar", "feature", "token", "token_tma", "group", "group_feature", "group_token"])
@pytest.mark.parametrize("kind", ["products", "int32"])
def test_moe_swap_ab_block_scale_remaining_reductions(axis, kind):
    from test_moe_grouped_matmul_fwd import _run_moe_swap_ab_reductions

    _run_moe_swap_ab_reductions(axis, block_scale=True, reduction_kind=kind)


@requires_sm100
@pytest.mark.parametrize("feature", [False, True])
def test_moe_block_scale_avg_fp32(feature):
    _run_e2e(
        E=2,
        S=173,
        N=256,
        K=256,
        offsets_list=[0, 3, 3, 99, 151, 173, 173],
        config_name="CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        cta_group=1,
        reduction_mode=cudnn.reduction_mode.AVG,
        reduction_dims=[1, 1, 256 if feature else 1],
    )


_CFG = "CONFIG_sm100_128x256x128_128x256x32_cluster2x1"
_CFG_1CTA = "CONFIG_sm100_128x256x128_128x256x32_cluster1x1"
_SEGMENTED_ROW_CFG = "CONFIG_sm100_128x128x128_128x128x32_cluster1x2_1ctamma"
_SEGMENTED_ROW_CFG_2CTA = "CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"


def _block_quant_q_atol(scale_dtype) -> float:
    # Non-pow2 E4M3 scales use the kernel's approximate reciprocal → up to one
    # smallest E4M3 output step off the torch reference.
    return 1.0 / 512.0 if scale_dtype is torch.float8_e4m3fn else 0.0


_QUANT_CASES = [
    (
        "nvfp4_2cta_e4m3_out_e8m0_scale",
        "nvfp4",
        _CFG,
        2,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        False,
        512,
        256,
        [0, 100, 300, 512, 512],
    ),
    (
        "nvfp4_1cta_e4m3_out_e8m0_scale",
        "nvfp4",
        _CFG_1CTA,
        1,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        False,
        512,
        256,
        [0, 100, 300, 512, 512],
    ),
    (
        "mxfp8_1cta_e4m3_out_e8m0_scale",
        "mxfp8",
        _CFG_1CTA,
        1,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        False,
        512,
        256,
        [0, 100, 300, 512, 512],
    ),
    (
        "nvfp4_1cta_e5m2_out_e8m0_scale",
        "nvfp4",
        _CFG_1CTA,
        1,
        cudnn.data_type.FP8_E5M2,
        torch.float8_e5m2,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        False,
        512,
        256,
        [0, 100, 300, 512, 512],
    ),
    (
        "nvfp4_1cta_e4m3_out_e4m3_scale",
        "nvfp4",
        _CFG_1CTA,
        1,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        False,
        512,
        256,
        [0, 100, 300, 512, 512],
    ),
    (
        "nvfp4_1cta_e4m3_out_e8m0_scale_f8_128x4",
        "nvfp4",
        _CFG_1CTA,
        1,
        cudnn.data_type.FP8_E4M3,
        torch.float8_e4m3fn,
        cudnn.data_type.FP8_E8M0,
        torch.float8_e8m0fnu,
        True,
        300,
        256,
        [0, 100, 220, 300, 300],
    ),
]


def _quant_scale_shape(S: int, N: int, reorder: bool) -> tuple[int, int, int]:
    if reorder:
        return (1, _ceil_div(S, 128) * 128, _ceil_div(N // 32, 4) * 4)
    return (1, S, N // 32)


# --------------------------------------------------------------------------- #
# Analyzer (no GPU needed)
# --------------------------------------------------------------------------- #


def _run_gather_block_scale(
    compiler,
    cfg,
    *,
    combo="nvfp4",
    k=512,
    activation=False,
    output_major="n",
    public=False,
    handle=None,
    fp8_side=None,
    fake_side=None,
    swiglu=False,
    aligned=False,
):
    from cudnn.gemm.frost.graph_analyzer import analyze_with_binding

    torch.manual_seed(208)
    t, r, n, e = 137, (768 if aligned else 259), 128, 2
    block_size, _, _ = _COMBOS[combo]
    g = _build_graph(
        e,
        t,
        n,
        k,
        6,
        combo=combo,
        gather_rows=r,
        epilogue_relu=activation,
        output_major=output_major,
        a_dt_override=cudnn.data_type.FP8_E4M3 if fp8_side == "token" else None,
        b_dt_override=cudnn.data_type.FP8_E4M3 if fp8_side == "weight" else None,
        dequant_a=fake_side != "token",
        dequant_b=fake_side != "weight",
        offset_multiple=256 if aligned else 1,
        offset_dt=cudnn.data_type.INT64 if aligned else cudnn.data_type.INT32,
    )
    _, binding = analyze_with_binding(g)
    if swiglu:
        first = binding.outputs[0]
        first.set_output(False).set_data_type(cudnn.data_type.FLOAT)
        moe = next(node for node in g.nodes if node.node_type == cudnn.graph_types.NodeType.MOE_GROUPED_MATMUL)
        second = g.moe_grouped_matmul(
            moe.inputs["token"], moe.inputs["weight"], binding.first_token_offset, token_index=binding.token_index, mode=cudnn.moe_grouped_matmul_mode.GATHER
        )
        g.mul(a=g.swish(input=first), b=second).set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
        _, binding = analyze_with_binding(g)

    def make_data(shape, fp4):
        if fp4:
            packed = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), device="cuda", dtype=torch.uint8)
            return packed.view(torch.float4_e2m1fn_x2), _unpack_fp4(packed, torch.tensor(_E2M1, device="cuda")).view(shape)
        data = torch.randint(-3, 4, shape, device="cuda").to(torch.float8_e4m3fn)
        return data, data.float()

    x, xd = make_data((1, t, k), combo != "mxfp8" and fp8_side != "token")
    w, wd = make_data((e, n, k), combo != "mxfp8" and fp8_side != "weight")
    xd = xd[0]
    sf_k = k // block_size
    sf_dtype = torch.float8_e4m3fn if combo == "nvfp4" else torch.float8_e8m0fnu
    scales = (2.0 ** torch.randint(-2, 2, (1, t, sf_k), device="cuda")).to(sf_dtype)
    ws = (2.0 ** torch.randint(-2, 2, (e, n, sf_k), device="cuda")).to(sf_dtype)
    backing = torch.full((1, t, _ceil_div(sf_k, 16) * 16 + 16), 0xA5, device="cuda", dtype=torch.uint8)
    sf = backing[:, :, :sf_k].view(sf_dtype)
    sf.copy_(scales)
    wsf = torch.stack([_to_blocked(ws[j]).view(torch.uint8) for j in range(e)]).view(e, _ceil_div(n, 128) * 128, _ceil_div(sf_k, 4) * 4).view(sf_dtype)
    starts = [0, 256, 256, 512, 768] if aligned else [0, 3, 3, 131, 258]
    starts.extend([r, r])
    fto = torch.tensor(starts, device="cuda", dtype=torch.int64 if aligned else torch.int32)
    index = (torch.arange(r, device="cuda", dtype=torch.int32) * 37 % t).view(1, r, 1)
    out = (
        torch.empty(1, r, n, device="cuda", dtype=torch.bfloat16)
        if output_major == "n"
        else torch.empty(1, n, _ceil_div(r, 8) * 8, device="cuda", dtype=torch.bfloat16)[:, :, :r].transpose(1, 2)
    )
    vp = {binding.a_operands[0]: x, binding.b_operands[0]: w, binding.first_token_offset: fto, binding.token_index: index, binding.outputs[0]: out}
    if binding.sfa_operands:
        vp[binding.sfa_operands[0]] = sf
        # Bare pointers inherit these graph strides; object bindings may override them.
        binding.sfa_operands[0].set_stride(list(sf.stride()))
    if binding.sfb_operands:
        vp[binding.sfb_operands[0]] = wsf
    compiled = compiler.jit_from_cudnn_graph(g, config=cfg)
    workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)
    launch = lambda: compiled(vp, workspace=workspace, stream=torch.cuda.current_stream().cuda_stream)
    if public:
        from cudnn.engines.manifest import MANIFEST
        from cudnn.gemm.frost.knobs import GemmKnobs

        g.validate()
        g.build_operation_graph()
        engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
        g.create_execution_plan(engine_id, GemmKnobs.from_config(cfg).to_public())
        g.check_support()
        g.build_plans()
        assert g.selected_engine.name == "frost_gemm"
        workspace = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
        ptrs = {tensor: buf.data_ptr() for tensor, buf in vp.items()}

        def launch():
            cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
            g.execute(ptrs, workspace, handle=handle)

    def check():
        a = xd if fake_side == "token" else xd * sf[0].float().repeat_interleave(block_size, dim=-1)
        b = wd if fake_side == "weight" else wd * ws.float().repeat_interleave(block_size, dim=-1)
        ref = torch.empty(r, n, device="cuda")
        for group, begin in enumerate(starts[:-1]):
            end = starts[group + 1]
            ref[begin:end] = a[index.flatten()[begin:end].long()] @ b[group % e].T
        if activation:
            ref = torch.relu(ref)
        if swiglu:
            ref = torch.nn.functional.silu(ref) * ref
        torch.testing.assert_close(out[0], ref.to(torch.bfloat16), atol=0.5, rtol=0.02)
        assert torch.all(backing[:, :, sf_k:] == 0xA5)

    launch()
    check()
    if not public and binding.sfa_operands:
        # Reject malformed SF metadata before touching any output or scratch.
        out.fill_(123)
        invalid = [
            (sf[:, :-1], "shape"),
            (torch.empty(1, t, sf_k * 2, device="cuda", dtype=torch.uint8)[:, :, ::2].view(sf_dtype), "contiguous K"),
            (torch.empty(1, t, sf_k + 1, device="cuda", dtype=torch.uint8)[:, :, :sf_k].view(sf_dtype), "row stride"),
        ]
        for bad, message in invalid:
            with pytest.raises(ValueError, match=message):
                compiled({**vp, binding.sfa_operands[0]: bad}, workspace=workspace)
        assert torch.all(out == 123)
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture):
            launch()
        index.copy_(136 - index)
        sf.copy_((sf.float() * 2).to(sf_dtype))
        starts[:] = [0, 0, 256, 512, 768, r, r] if aligned else [0, 0, 17, 128, 258, r, r]
        fto.copy_(torch.tensor(starts, device="cuda", dtype=fto.dtype))
        capture.replay()
        check()
    finally:
        capture.reset()
    if binding.sfa_operands:
        backing = backing.clone()
        sf = backing[:, :, :sf_k].view(sf_dtype)
        sf.copy_((sf.float() * 0.5).to(sf_dtype))
        vp[binding.sfa_operands[0]] = sf
        if public:
            ptrs[binding.sfa_operands[0]] = sf.data_ptr()
        launch()
        check()
    return compiled


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True])
def test_gather_block_scale(combo, swap_ab):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    _run_gather_block_scale(C, replace(by_name(_CFG_1CTA), swap_ab=swap_ab), combo=combo)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
def test_gather_block_scale_aligned_multi_m(swap_ab):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    cfg = replace(by_name("CONFIG_sm100_256x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap_ab)
    _run_gather_block_scale(C, cfg, aligned=True, output_major="m")


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("fp8_side,fake_side", [("token", None), ("weight", None), ("token", "token"), ("weight", "weight")])
def test_gather_block_scale_mixed_and_fake(fp8_side, fake_side, swap_ab):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma"), swap_ab=swap_ab)
    _run_gather_block_scale(C, cfg, combo="mxfp4", fp8_side=fp8_side, fake_side=fake_side)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
def test_gather_block_scale_swiglu(swap_ab):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    cfg = replace(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"), swap_ab=swap_ab)
    _run_gather_block_scale(C, cfg, swiglu=True)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
def test_gather_block_scale_public_pointers(swap_ab, cudnn_handle):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    saved = cudnn.get_stream(cudnn_handle)
    try:
        _run_gather_block_scale(C, replace(by_name(_CFG_1CTA), swap_ab=swap_ab), public=True, handle=cudnn_handle, activation=True)
    finally:
        cudnn.set_stream(cudnn_handle, saved)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize(
    "combo,cluster,cta_group,output_major",
    [
        ("nvfp4", "2x2", 2, "n"),
        ("mxfp4", "1x2", 1, "m"),
        ("mxfp8", "2x2", 2, "m"),
    ],
)
def test_gather_block_scale_geometry(combo, cluster, cta_group, output_major, swap_ab):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    cfg = by_name(f"CONFIG_sm100_128x128x128_128x128x32_cluster{cluster}_{cta_group}ctamma")
    _run_gather_block_scale(C, replace(cfg, swap_ab=swap_ab), combo=combo, k=544, activation=True, output_major=output_major)


@requires_sm120
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
def test_gather_block_scale_sm120(combo):
    from cudnn.gemm.frost.sm120 import compiler as C

    _run_gather_block_scale(C, by_name(_SM120_BS_CFG), combo=combo, k=544, activation=True)


@requires_sm100
def test_gather_linear_sf_support():
    from cudnn.gemm.frost import compiler as C

    g = _build_graph(2, 137, 128, 512, 4, gather_rows=259)
    chain = analyze(g)
    assert chain.block_scale.sfa_reorder is None
    assert chain.matmul.M == 259
    C.probe_chain(chain, by_name(_CFG_1CTA))


@pytest.mark.parametrize("family,swap_ab", [("sm100", False), ("sm100", True), ("sm120", False), ("sm120", True)])
@pytest.mark.parametrize(
    "layout,accepted",
    [
        ("compact", True),
        ("inner_transpose", True),
        ("padded_experts", True),
        ("visible_padding", True),
        ("interleaved_experts", False),
        ("overlapping_experts", False),
        ("misaligned_experts", False),
        ("short_plane", False),
        ("wrong_expert_count", False),
        ("inner_holes", False),
        ("inner_aliases", False),
    ],
)
def test_moe_weight_sf_plane_binding(family, swap_ab, layout, accepted, monkeypatch):
    """Exercise each family's actual binding guard without launching a kernel."""
    from importlib import import_module
    from cudnn.gemm.frost.fusion_ir import swap_ab as swap_chain
    from cudnn.gemm.frost.graph_analyzer import swap_ab_binding

    compiler = import_module(f"cudnn.gemm.frost.{family}.compiler")
    E, S, N, K = 3, 173, 256, 256
    graph = _build_graph(E, S, N, K, E)
    chain, binding = analyze_with_binding(graph)
    cfg = replace(by_name(_CFG_1CTA if family == "sm100" else _SM120_BS_CFG), swap_ab=swap_ab)
    if swap_ab:
        chain, binding = swap_chain(chain), swap_ab_binding(binding)
    launches = []
    compiled = compiler.CompiledMoeBlockScaleGemm(chain, cfg, pathlib.Path("unused"), lambda *a, **kw: None, binding=binding, vec_bytes_epi=16)
    monkeypatch.setattr(compiled, "_launch_single", lambda *a, **kw: launches.append(True))
    monkeypatch.setattr(compiler, "_launch_moe_swap_ab", lambda *a, **kw: launches.append(True), raising=False)
    token = torch.empty(1, S, K // 2, device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    weight = torch.empty(E, N, K // 2, device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    output = torch.full((1, S, N), 123, device="cuda", dtype=torch.bfloat16)
    sfa = torch.empty(1, segmented_row_scale_capacity_rows(S, E), K // 16, device="cuda", dtype=torch.float8_e4m3fn)
    storage = torch.empty(3 * 8192, device="cuda", dtype=torch.uint8)
    if layout == "compact":
        sfb = storage[: E * 4096].view(E, 16, 256)
    elif layout == "inner_transpose":
        sfb = storage[: E * 4096].view(E, 16, 256).transpose(1, 2)
    elif layout == "padded_experts":
        sfb = storage.as_strided((E, 1, 4096), (4608, 4096, 1))
    elif layout == "visible_padding":
        sfb = storage[: E * 4608].view(E, 18, 256)
    elif layout == "interleaved_experts":
        sfb = storage[: E * 4096].view(16, E, 256).transpose(0, 1)
    elif layout == "overlapping_experts":
        sfb = storage.as_strided((E, 16, 256), (256, 256, 1))
    elif layout == "misaligned_experts":
        sfb = storage.as_strided((E, 1, 4096), (4097, 4096, 1))
    elif layout == "short_plane":
        sfb = storage.as_strided((E, 1, 3072), (8192, 3072, 1))
    elif layout == "wrong_expert_count":
        sfb = storage[: E * 4096].view(1, 16, E * 256)
    elif layout == "inner_holes":
        sfb = storage.as_strided((E, 16, 256), (8192, 512, 1))
    else:
        # numel == span is insufficient: these inner strides alias and leave holes.
        sfb = storage.as_strided((E, 64, 64), (4096, 32, 33))
    sfb = sfb.view(torch.float8_e4m3fn)
    offsets = torch.tensor([0, 7, 80, S], device="cuda", dtype=torch.int32)
    vp = _vp_bs(compiled, token, weight, output, sfa, sfb, fto=offsets)
    if accepted:
        compiled._call_variant_pack(vp)
        assert launches == [True]
    else:
        with pytest.raises(ValueError, match="packed expert planes"):
            compiled._call_variant_pack(vp)
        assert not launches
    assert torch.all(output == 123)


@pytest.mark.parametrize(
    "family,swap_ab",
    [
        pytest.param("sm100", False, marks=requires_sm100),
        pytest.param("sm100", True, marks=requires_sm100),
        pytest.param("sm120", False, marks=requires_sm120),
        pytest.param("sm120", True, marks=requires_sm120),
    ],
)
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("public", [False, True], ids=["direct", "public"])
def test_moe_weight_sf_runtime_stride(family, swap_ab, combo, public, cudnn_handle):
    """Rebind one plan across compact/padded planes and reject the review's view."""
    from importlib import import_module
    from cudnn.engines.manifest import MANIFEST
    from cudnn.gemm.frost.knobs import GemmKnobs

    compiler = import_module(f"cudnn.gemm.frost.{family}.compiler")
    E, S, N, K = 3, 173, 256, 256
    block_size, _, _ = _COMBOS[combo]
    sf_k = K // block_size
    graph = _build_graph(E, S, N, K, E, combo=combo)
    _, binding = analyze_with_binding(graph)
    cfg = replace(by_name(_CFG_1CTA if family == "sm100" else _SM120_BS_CFG), swap_ab=swap_ab)
    if combo == "mxfp8":
        token = torch.randint(-3, 4, (1, S, K), device="cuda").to(torch.float8_e4m3fn)
        weight = torch.randint(-3, 4, (E, N, K), device="cuda").to(torch.float8_e4m3fn)
        token_ref, weight_ref = token[0].float(), weight.float()
    else:
        token = torch.randint(0, 256, (1, S, K // 2), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        weight = torch.randint(0, 256, (E, N, K // 2), device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        lut = torch.tensor(_E2M1, device="cuda")
        token_ref = _unpack_fp4(token.view(torch.uint8), lut)[0]
        weight_ref = _unpack_fp4(weight.view(torch.uint8), lut)
    sf_dtype = torch.float8_e4m3fn if combo == "nvfp4" else torch.float8_e8m0fnu
    token_scales = (2.0 ** torch.randint(-2, 2, (S, sf_k), device="cuda")).to(sf_dtype)
    weight_scales = (2.0 ** torch.randint(-2, 2, (E, N, sf_k), device="cuda")).to(sf_dtype)
    bounds = [0, 7, 80, S]
    offsets = torch.tensor(bounds, device="cuda", dtype=torch.int32)
    sfa_live = torch.cat([_to_blocked(token_scales[a:b]).view(torch.uint8) for a, b in zip(bounds, bounds[1:])]).view(sf_dtype)
    sfa = _with_static_segmented_capacity(sfa_live, S, E, sf_k)
    compact = torch.stack([_to_blocked(weight_scales[e]).view(torch.uint8) for e in range(E)]).view(E, sf_k, N)
    plane_bytes = compact[0].numel()
    token_ref *= token_scales.float().repeat_interleave(block_size, 1)
    weight_ref *= weight_scales.float().repeat_interleave(block_size, 2)
    expected = torch.empty(1, S, N, device="cuda", dtype=torch.bfloat16)
    for e, (a, b) in enumerate(zip(bounds, bounds[1:])):
        expected[0, a:b] = token_ref[a:b] @ weight_ref[e].T
    output = torch.empty_like(expected)
    vp = {
        binding.a_operands[0]: token,
        binding.b_operands[0]: weight,
        binding.sfa_operands[0]: sfa,
        binding.sfb_operands[0]: compact.view(sf_dtype),
        binding.first_token_offset: offsets,
        binding.outputs[0]: output,
    }
    if public:
        graph.validate()
        graph.build_operation_graph()
        engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
        graph.create_execution_plan(engine_id, GemmKnobs.from_config(cfg).to_public())
        graph.check_support()
        graph.build_plans()
        assert graph.selected_engine.name == "frost_gemm"
        workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)

        def launch():
            cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
            graph.execute(vp, workspace, handle=cudnn_handle)

    else:
        compiled = compiler.jit_from_cudnn_graph(graph, config=cfg)
        workspace = torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8)

        def launch():
            compiled(vp, workspace=workspace, stream=torch.cuda.current_stream().cuda_stream)

    old_stream = cudnn.get_stream(cudnn_handle)
    capture = torch.cuda.CUDAGraph()
    try:
        launch()
        torch.testing.assert_close(output, expected, atol=0.5, rtol=0.02)
        baseline = output.clone()
        vp[binding.sfb_operands[0]] = compact.transpose(1, 2).view(sf_dtype)
        launch()
        torch.testing.assert_close(output, baseline, atol=0, rtol=0)
        for padding in (512, 1536):
            storage = torch.full((E, plane_bytes + padding), 0xA5, device="cuda", dtype=torch.uint8)
            padded = storage[:, :plane_bytes]
            padded.copy_(compact.view(E, -1))
            vp[binding.sfb_operands[0]] = storage.view(E, sf_k + padding // N, N).view(sf_dtype)
            launch()
            torch.testing.assert_close(output, baseline, atol=0, rtol=0)
            vp[binding.sfb_operands[0]] = padded.view(E, sf_k, N).view(sf_dtype)
            launch()
            torch.testing.assert_close(output, baseline, atol=0, rtol=0)
            with torch.cuda.graph(capture):
                launch()
            # Change the scale payload under replay, with the same padded addresses.
            doubled = torch.stack([_to_blocked((weight_scales[e].float() * 2).to(sf_dtype)).view(torch.uint8) for e in range(E)])
            padded.copy_(doubled)
            capture.replay()
            torch.testing.assert_close(output, baseline * 2, atol=0, rtol=0)
            assert torch.all(storage[:, plane_bytes:] == 0xA5)
            capture.reset()
        vp[binding.sfb_operands[0]] = compact.view(sf_dtype)
        launch()
        torch.testing.assert_close(output, baseline, atol=0, rtol=0)
        output.fill_(123)
        workspace.fill_(0xA5)
        # Identical bytes, dense overall, but the expert-labelled axis is interleaved.
        vp[binding.sfb_operands[0]] = compact.flatten().view(sf_k, E, N).transpose(0, 1).view(sf_dtype)
        with pytest.raises(ValueError, match="packed expert planes"):
            launch()
        assert torch.all(output == 123)
        assert torch.all(workspace == 0xA5)
    finally:
        capture.reset()
        cudnn.set_stream(cudnn_handle, old_stream)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("bad,match", [("reorder", "reorder=NONE"), ("shape", "linear scale shape"), ("stride", "row stride"), ("weight", "mma type")])
def test_gather_block_scale_rejects_sf_layout(bad, match, swap_ab):
    from dataclasses import replace
    from cudnn.gemm.frost import compiler as C

    g = _build_graph(2, 137, 128, 512, 4, gather_rows=259)
    _, binding = analyze_with_binding(g)
    sf = binding.sfa_operands[0]
    if bad == "reorder":
        sf.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    elif bad == "shape":
        sf.set_dim([1, 259, 32])
    elif bad == "stride":
        sf.set_stride([137 * 33, 33, 1])
    else:
        binding.sfb_operands[0].set_reordering_type(cudnn.tensor_reordering.NONE)
    with pytest.raises((ValueError, NotImplementedError), match=match):
        C.probe_chain(analyze(g), replace(by_name(_CFG_1CTA), swap_ab=swap_ab))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "block_size,sf_k,match",
    [
        ([1, 16], 31, "linear scale shape"),
        ([1, 16], 33, "linear scale shape"),
        ([], 32, "token SF must have shape"),
        ([1, 0], 32, "K block size must be positive"),
        ([1, -16], 32, "K block size must be positive"),
    ],
)
def test_gather_block_scale_analyzer_rejects_bad_scale_metadata(block_size, sf_k, match):
    """Direct analysis must validate SF width even without frontend validation."""
    from cudnn.graph_types import NodeType

    g = _build_graph(2, 137, 128, 512, 4, gather_rows=259)
    dequant = next(node for node in g.nodes if node.node_type == NodeType.BLOCK_SCALE_DEQUANTIZE)
    dequant.params["block_size"] = block_size
    dequant.inputs["descale"].set_dim([1, 137, sf_k]).set_stride([137 * 64, 64, 1])
    with pytest.raises((ValueError, NotImplementedError), match=match):
        analyze(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("case", ["dequant_output", "block_size", "pointwise_shape"])
def test_gather_block_scale_native_validation(case):
    from cudnn.graph_types import NodeType

    g = _build_graph(2, 137, 128, 512, 4, gather_rows=259, epilogue_relu=True)
    if case == "pointwise_shape":
        analyze_with_binding(g)[1].outputs[0].set_dim([1, 259, 64])
        message = "broadcast"
    else:
        dequant = next(node for node in g.nodes if node.node_type == NodeType.BLOCK_SCALE_DEQUANTIZE)
        if case == "dequant_output":
            dequant.outputs["OUT_0"].set_output(True)
            message = "should be virtual"
        else:
            dequant.params["block_size"] = []
            message = "Block size not set"
    with pytest.raises((ValueError, cudnn.cudnnGraphNotSupportedError), match=message):
        g.validate()
    assert not g._is_validated


@pytest.mark.cpu_only_test
def test_analyzer_detects_moe_grouped_block_scale_matmul_fwd() -> None:
    E, S, N, K = 2, 1024, 256, 512
    chain = analyze(_build_graph(E, S, N, K, num_groups=4))
    assert chain.has_moe and chain.has_block_scale
    assert chain.moe.num_experts == E
    assert chain.moe.mode == "none"
    assert (chain.block_scale.sf_dtype, chain.block_scale.block_size) == ("fp8_e4m3", 16)
    assert chain.matmul.a_dtype == "fp4_e2m1"
    assert chain.matmul.b_dtype == "fp4_e2m1"
    assert (chain.matmul.M, chain.matmul.N, chain.matmul.K) == (S, N, K)
    assert chain.output_dtype == "bf16"


@pytest.mark.cpu_only_test
def test_build_graph_keeps_one_sided_dtype_overrides_independent() -> None:
    """An override on one MMA operand must not change the other's combo default."""
    shape = dict(E=2, S=256, N=128, K=256, num_groups=2, combo="mxfp4")
    fp8 = cudnn.data_type.FP8_E4M3

    a_mixed = analyze(_build_graph(**shape, a_dt_override=fp8))
    assert (a_mixed.matmul.a_dtype, a_mixed.matmul.b_dtype) == ("fp8_e4m3", "fp4_e2m1")

    b_mixed = analyze(_build_graph(**shape, b_dt_override=fp8))
    assert (b_mixed.matmul.a_dtype, b_mixed.matmul.b_dtype) == ("fp4_e2m1", "fp8_e4m3")


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fake_a", [True, False], ids=["raw_fp8_token", "raw_fp8_weight"])
def test_analyzer_normalizes_one_sided_moe_dequant(fake_a) -> None:
    kwargs = dict(E=2, S=256, N=128, K=256, num_groups=2, combo="mxfp4")
    fp8 = cudnn.data_type.FP8_E4M3
    if fake_a:
        kwargs.update(a_dt_override=fp8, dequant_a=False)
    else:
        kwargs.update(b_dt_override=fp8, dequant_b=False)
    chain, binding = analyze_with_binding(_build_graph(**kwargs))
    bs = chain.block_scale
    assert chain.has_moe and bs is not None
    assert (bs.fake_dequant_a, bs.fake_dequant_b) == ((True, False) if fake_a else (False, True))
    assert (bs.block_size_a, bs.block_size_b) == ((1, 32), (32, 1))
    assert (bs.sf_dtype_a, bs.sf_dtype_b) == ("fp8_e8m0", "fp8_e8m0")
    assert len(binding.sfa_operands) == (0 if fake_a else 1)
    assert len(binding.sfb_operands) == (1 if fake_a else 0)
    C._check_block_scale_supported(chain, "sm100")


@pytest.mark.cpu_only_test
def test_one_sided_moe_dequant_does_not_expand_registry_cases() -> None:
    chain = analyze(
        _build_graph(
            E=2,
            S=256,
            N=128,
            K=256,
            num_groups=2,
            combo="nvfp4",
            a_dt_override=cudnn.data_type.FP8_E4M3,
            dequant_a=False,
        )
    )
    assert chain.block_scale.fake_dequant_a
    with pytest.raises(NotImplementedError, match="does not support this configuration"):
        C._check_block_scale_supported(chain, "sm100")


@pytest.mark.cpu_only_test
def test_analyzer_offset_dtype_int64() -> None:
    chain = analyze(_build_graph(2, 1024, 256, 512, num_groups=4, offset_dt=cudnn.data_type.INT64))
    assert chain.moe.offset_dtype == "int64"


@pytest.mark.cpu_only_test
@requires_sm100_tree
@pytest.mark.L0
def test_moe_block_scale_tma_store_uses_rank2_output_descriptor() -> None:
    """The block-scale MoE template shares the flat (S, N) TMA output surface
    with plain MoE; neither descriptor nor store coordinates carry batch=1."""
    from cudnn.gemm.frost.sm100.compiler import _epi_n, _host_tma_c_descs, _tma_store_sequence

    chain = analyze(_build_graph(E=4, S=512, N=256, K=512, num_groups=4))
    cfg = by_name(_CFG)
    epi_n = _epi_n(cfg, chain.output_dtype)
    host = _host_tma_c_descs(chain, cfg, frozenset({0}), epi_n)
    sequence = _tma_store_sequence(chain, cfg, frozenset({0}), epi_n)

    assert "global_dims=[n, m]" in host
    assert f"box_dims=[{epi_n}, epi_tile_mn[0]]" in host
    assert "out_stride_l_0" not in host
    assert "(col, coord_m)" in sequence
    assert "tile_l" not in sequence
    assert chain.has_moe and chain.has_block_scale


@pytest.mark.cpu_only_test
def test_analyzer_detects_moe_grouped_block_scale_matmul_fwd_reduction() -> None:
    chain = analyze(
        _build_graph(
            2,
            1024,
            256,
            512,
            num_groups=4,
            reduction_mode=cudnn.reduction_mode.ADD,
            reduction_dims=(1, 1, 1),
        )
    )
    assert chain.has_moe and chain.has_block_scale
    assert len(chain.reductions) == 1
    assert chain.reductions[0].mode == "add"
    assert [o.source for o in chain.outputs] == ["matmul", "reduction_0"]


_SEGMENTED_SCALE_DIM_M2816_G512_N2688 = (1, 67840, 168)


def _segmented_row_quant_graph(*, axis=-1, scale_dim=_SEGMENTED_SCALE_DIM_M2816_G512_N2688, reorder=True):
    """Metadata-only 512-group, 2816-row, 1024-to-2688 projection shape."""
    return _build_graph(
        512,
        2816,
        2688,
        1024,
        num_groups=512,
        quant=True,
        quant_out_dt=cudnn.data_type.FP4_E2M1,
        quant_scale_dt=cudnn.data_type.FP8_E4M3,
        quant_scale_reorder=reorder,
        quant_scale_dim=scale_dim,
        quant_block_size=16,
        quant_axis=axis,
        quant_group_offset=True,
    )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("axis", [-1, 2])
def test_analyzer_accepts_explicit_segmented_row_scale_capacity(axis) -> None:
    chain = analyze(_segmented_row_quant_graph(axis=axis))
    quant = chain.quants[0]
    assert chain.has_moe and chain.has_block_scale
    assert (quant.axis, quant.block_size, quant.scale_dtype) == (axis, 16, "fp8_e4m3")
    assert quant.scale_reorder == "F8_128x4"
    assert quant.scale_dim == _SEGMENTED_SCALE_DIM_M2816_G512_N2688
    assert quant.grouped_by_moe


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "scale_dim,message",
    [
        (None, "explicit scale dim"),
        ((2, 67840, 168), "batch=1"),
        ((1, 67839, 168), "128-row-aligned"),
        ((1, 65536, 168), "static worst-case capacity"),
        ((1, 67840, 164), "padded N/block_size"),
    ],
)
def test_segmented_row_quant_rejects_invalid_capacity(scale_dim, message) -> None:
    with pytest.raises(ValueError, match=message):
        analyze(_segmented_row_quant_graph(scale_dim=scale_dim))


@pytest.mark.cpu_only_test
def test_segmented_row_quant_requires_f8_128x4() -> None:
    with pytest.raises(ValueError, match="requires F8_128x4"):
        analyze(_segmented_row_quant_graph(reorder=False))


# --------------------------------------------------------------------------- #
# End-to-end (GPU)
# --------------------------------------------------------------------------- #


def _run_e2e(
    E,
    S,
    N,
    K,
    offsets_list,
    combo="nvfp4",
    offset_dt=cudnn.data_type.INT32,
    offset_torch_dt=torch.int32,
    config_name=_CFG,
    cta_group=2,
    quant=False,
    reduction_mode=None,
    reduction_dims=None,
    reduction_stride=None,
    reduction_dt=cudnn.data_type.FLOAT,
    reduction_torch_dt=torch.float32,
    reduction_compute_dt=None,
    quant_out_dt=cudnn.data_type.FP8_E4M3,
    quant_out_torch_dt=torch.float8_e4m3fn,
    quant_scale_dt=cudnn.data_type.FP8_E8M0,
    quant_scale_torch_dt=torch.float8_e8m0fnu,
    quant_scale_reorder=False,
    weight_major="k",
    output_major="n",
    offset_multiple=1,
    force_stg=False,
    swap_ab=False,
    scatter_top_k=None,
    combine_top_k=None,
    epilogue_relu=False,
    k_pad_byte=0,
):
    """Compare routed block-scale execution and fused outputs with independent references.

    ``k_pad_byte`` fills the K-padding slots of the token and weight F8_128x4 blobs."""
    dev = "cuda"
    torch.manual_seed(0)
    block_size = _COMBOS[combo][0]
    is_fp4 = combo in ("nvfp4", "mxfp4")
    sf_k = K // block_size
    num_groups = len(offsets_list) - 1
    end = offsets_list[-1]

    if is_fp4:
        lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
        tok_u8 = torch.randint(0, 256, (1, S, K // 2), dtype=torch.uint8, device=dev)
        w_u8 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        tok_rt = tok_u8.view(torch.float4_e2m1fn_x2)
        w_rt = w_u8.view(torch.float4_e2m1fn_x2)
        tok_deq = _unpack_fp4(tok_u8, lut).view(S, K)
        w_deq = _unpack_fp4(w_u8, lut).view(E, N, K)
    else:  # mxfp8: FP8 E4M3 data, 1 byte/elem (not packed)
        tok_rt = (torch.randn(1, S, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        w_rt = (torch.randn(E, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        tok_deq = tok_rt.float().view(S, K)
        w_deq = w_rt.float().view(E, N, K)
    if weight_major == "n":
        w_rt = w_rt.transpose(1, 2).contiguous().transpose(1, 2)
    if combo == "nvfp4":
        sfa_log = torch.randint(1, 4, (S, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb_log = torch.randint(1, 4, (E, N, sf_k), device=dev).to(torch.float8_e4m3fn)
    else:  # mxfp4 / mxfp8 use an E8M0 (power-of-2) scale
        sfa_log = _rand_e8m0((S, sf_k), dev)
        sfb_log = _rand_e8m0((E, N, sf_k), dev)

    cfg = by_name(config_name)
    quant_scale_shape = _quant_scale_shape(S, N, quant_scale_reorder)
    compiled = _plan(
        _build_graph(
            E,
            S,
            N,
            K,
            num_groups,
            combo,
            offset_dt,
            quant=quant,
            output_dt=(cudnn.data_type.FLOAT if reduction_mode is not None or combine_top_k is not None else cudnn.data_type.BFLOAT16),
            reduction_mode=reduction_mode,
            reduction_dims=reduction_dims,
            reduction_stride=reduction_stride,
            reduction_dt=reduction_dt,
            reduction_compute_dt=reduction_compute_dt,
            quant_out_dt=quant_out_dt,
            quant_scale_dt=quant_scale_dt,
            quant_scale_reorder=quant_scale_reorder,
            quant_scale_dim=quant_scale_shape if quant_scale_reorder else None,
            weight_major=weight_major,
            output_major=output_major,
            offset_multiple=offset_multiple,
            scatter_top_k=scatter_top_k,
            combine_top_k=combine_top_k,
            epilogue_relu=epilogue_relu,
        ),
        config=cfg,
        swap_ab=swap_ab,
        cta_group=cta_group,
        force_stg_epi=force_stg,
    )
    _blk, _, _sf_dt = _COMBOS[combo]
    _bs = compiled.chain.block_scale
    assert (_bs.sf_dtype, _bs.block_size) == (_DTYPE_FROM_CUDNN[_sf_dt], _blk)

    # SFA reordered + padded to 128 rows PER GROUP, then concatenated (for
    # 128-aligned groups this equals a single global _to_blocked). SFB per-expert.
    sfa_parts = []
    for gi in range(num_groups):
        b = offsets_list[gi]
        e = offsets_list[gi + 1]
        sfa_parts.append(_to_blocked(sfa_log[b:e], k_pad_byte))
    # Byte views also support empty E8M0 segments, which torch.cat's generic
    # CUDA path does not implement for that dtype.
    sfa_live = torch.cat([part.view(torch.uint8) for part in sfa_parts]).view(sfa_log.dtype)
    sfa_blk = _with_static_segmented_capacity(sfa_live, S, num_groups, _ceil_div(sf_k, 4) * 4)
    sfb_blk = torch.cat([_to_blocked(sfb_log[e], k_pad_byte) for e in range(E)]).view(E, _ceil_div(N, 128) * 128, _ceil_div(sf_k, 4) * 4)
    offsets = torch.tensor(offsets_list, dtype=offset_torch_dt, device=dev)
    if quant:
        q = torch.empty(1, S, N, dtype=quant_out_torch_dt, device=dev)
        if quant_scale_reorder:
            q_scale = torch.zeros(*quant_scale_shape, dtype=quant_scale_torch_dt, device=dev)
        else:
            q_scale = torch.empty(*quant_scale_shape, dtype=quant_scale_torch_dt, device=dev)
        output = [q, q_scale]
    elif reduction_mode is not None:
        term = torch.zeros(1, S, N, dtype=torch.float32, device=dev)
        if reduction_stride is None:
            red = torch.empty(*reduction_dims, dtype=reduction_torch_dt, device=dev)
        else:
            red = torch.empty_strided(
                reduction_dims,
                reduction_stride,
                dtype=reduction_torch_dt,
                device=dev,
            )
        output = [term, red]
    elif combine_top_k is not None:
        output = torch.full((1, S // combine_top_k, N), -123, dtype=torch.float32, device=dev)
    else:
        if output_major == "m":
            ldm = _ceil_div(S, 8) * 8
            raw = torch.full((2 * ldm * N + 4096,), 0xAB, device=dev, dtype=torch.uint8)
            storage = raw[: 2 * ldm * N].view(1, N, 2 * ldm)
            output = storage.view(torch.bfloat16).transpose(1, 2)[:, :S, :]
            output.fill_(-123)
        else:
            output = torch.full((1, S, N), -123, dtype=torch.bfloat16, device=dev)

    vp = _vp_bs(compiled, tok_rt, w_rt, output, sfa_blk, sfb_blk, fto=offsets)
    if scatter_top_k is not None:
        from gemm_test_utils import graph_binding

        binding = graph_binding(compiled)
        dest = torch.randperm(S, device=dev, dtype=torch.int32)
        index = (dest // scatter_top_k).view(1, S, 1)
        slots = (dest % scatter_top_k).view(1, S, 1)
        vp.update({binding.token_index: index, binding.token_ks: slots})
    if combine_top_k is not None:
        from gemm_test_utils import graph_binding

        binding = graph_binding(compiled)
        dest = torch.randperm(S, device=dev, dtype=torch.int32)
        index = (dest // combine_top_k).view(1, S, 1)
        slots = (dest % combine_top_k).view(1, S, 1)
        scores = torch.rand(1, S // combine_top_k, combine_top_k, device=dev)
        vp.update({binding.token_index: index, binding.token_ks: slots, binding.top_k_scores: scores})
    compiled(vp)
    torch.cuda.synchronize()

    tok_s = tok_deq * sfa_log.float().repeat_interleave(block_size, 1)
    w_s = w_deq * sfb_log.float().repeat_interleave(block_size, 2)
    ref = torch.zeros((S, N), dtype=torch.float32, device=dev)
    for gi in range(num_groups):
        b = offsets_list[gi]
        e = offsets_list[gi + 1]
        if b == e:
            continue
        ref[b:e] = tok_s[b:e] @ w_s[gi % E].T
    if epilogue_relu:
        ref = ref.relu()
    if scatter_top_k is not None:
        grouped_ref = ref
        ref = torch.empty_like(grouped_ref)
        ref[dest.long()] = grouped_ref
    if combine_top_k is not None:
        expected = torch.zeros_like(output[0])
        ids, k = index.flatten()[:end].long(), slots.flatten()[:end].long()
        expected.index_add_(0, ids, ref[:end] * scores[0, ids, k, None])
        torch.testing.assert_close(output[0], expected, atol=1e-3, rtol=1e-4)
        output.fill_(99)
        compiled(vp)
        torch.testing.assert_close(output[0], expected, atol=1e-3, rtol=1e-4)
        return compiled
    # nvfp4 (integer operands) is tight; mx paths carry fp16 rounding.
    tol = (1e-1, 1e-2) if combo == "nvfp4" else (2e-1, 2e-2)
    if quant:
        q_ref, scale_ref = _block_quant_ref(ref, 32, quant_out_torch_dt, quant_scale_torch_dt)
        if quant_scale_reorder:
            scale_ref = _to_blocked(scale_ref[0]).view_as(q_scale)
        torch.testing.assert_close(q_scale.float(), scale_ref.float(), atol=0, rtol=0)
        torch.testing.assert_close(
            q.float(),
            q_ref.float(),
            atol=_block_quant_q_atol(quant_scale_torch_dt),
            rtol=0,
        )
    elif reduction_mode is not None:
        term, red = output
        torch.testing.assert_close(term[0], ref, atol=2e-1, rtol=2e-2)
        ref_dims = _reduction_dims(tuple(reduction_dims), (1, S, N))
        _assert_block_scale_reduction_close(
            red,
            _reduction_ref(term, reduction_mode, ref_dims).to(reduction_torch_dt),
            reduction_mode,
        )
    else:
        ref[end:] = -123
        torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=tol[0], rtol=tol[1])
        if output_major == "m":
            assert (raw[2 * ldm * N :] == 0xAB).all(), "the store ran past the output"
            assert (storage[:, :, 2 * S :] == 0xAB).all(), "the store overwrote column padding"
    if scatter_top_k is not None:
        capture = torch.cuda.CUDAGraph()
        workspace = torch.empty(compiled.workspace_bytes, device=dev, dtype=torch.uint8)
        try:
            with torch.cuda.graph(capture):
                compiled._compiled(vp, workspace=workspace, stream=torch.cuda.current_stream().cuda_stream)
            index.copy_(S // scatter_top_k - 1 - index)
            slots.copy_(scatter_top_k - 1 - slots)
            capture.replay()
            torch.testing.assert_close(output[0], ref.flip(0).to(torch.bfloat16), atol=tol[0], rtol=tol[1])
        finally:
            capture.reset()
    return compiled


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True])
def test_combine_block_scale(combo, swap_ab):
    _run_e2e(
        E=2, S=258, N=256, K=256, offsets_list=[0, 3, 3, 131, 257, 257, 257], combo=combo, config_name=_CFG_1CTA, cta_group=1, swap_ab=swap_ab, combine_top_k=2
    )


@requires_sm100
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("output_major,force_stg", [("n", False), ("n", True), ("m", False)])
def test_scatter_block_scale(combo, swap_ab, output_major, force_stg):
    compiled = _run_e2e(
        E=2,
        S=258,
        N=256,
        K=256,
        offsets_list=[0, 3, 3, 131, 257, 258, 258],
        combo=combo,
        config_name=_CFG_1CTA,
        cta_group=1,
        output_major=output_major,
        force_stg=force_stg,
        swap_ab=swap_ab,
        scatter_top_k=2,
        epilogue_relu=True,
    )
    if output_major == "n" and not force_stg:
        assert compiled._compiled.tma_slots == frozenset({0})


@requires_sm120
@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("output_major", ["n", "m"])
def test_scatter_block_scale_sm120(combo, output_major):
    _run_e2e(
        E=2,
        S=258,
        N=256,
        K=256,
        offsets_list=[0, 3, 3, 131, 257, 258, 258],
        combo=combo,
        config_name=_SM120_BS_CFG,
        cta_group=None,
        output_major=output_major,
        scatter_top_k=2,
        epilogue_relu=True,
    )


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True])
def test_scatter_block_scale_cluster(swap_ab):
    _run_e2e(
        E=2,
        S=258,
        N=256,
        K=256,
        offsets_list=[0, 3, 3, 131, 257, 258, 258],
        combo="mxfp8",
        config_name="CONFIG_sm100_128x128x128_128x128x32_cluster2x2_2ctamma",
        cta_group=2,
        swap_ab=swap_ab,
        scatter_top_k=2,
        epilogue_relu=True,
    )


@requires_sm100
@pytest.mark.parametrize("combo", ("nvfp4", "mxfp4", "mxfp8"))
@pytest.mark.parametrize("cta_group", (1, 2))
@pytest.mark.parametrize(
    "offset_multiple,bounds,S,store_mode,global_descriptors",
    [
        (8, [0, 104, 104, 304, 512, 512, 512], 512, "tma", False),
        (256, [0, 256, 256, 512, 512, 512, 512], 512, "tma", True),
        (2, [0, 256, 256, 510], 510, "stg", False),
        (256, [0, 256, 256, 512], 520, "tma", True),
    ],
)
def test_moe_block_scale_m_major_output(combo, cta_group, offset_multiple, bounds, S, store_mode, global_descriptors):
    from cudnn.gemm.frost.sm100.compiler import _moe_aligned_offsets, _store_modes

    compiled = _run_e2e(
        E=3,
        S=S,
        N=256,
        K=256,
        offsets_list=bounds,
        combo=combo,
        config_name="CONFIG_sm100_128x256x128_128x256x32_cluster1x1" if cta_group == 1 else _CFG,
        cta_group=cta_group,
        output_major="m",
        offset_multiple=offset_multiple,
    )
    assert compiled.chain.moe.offset_multiple == offset_multiple
    assert _store_modes(compiled.chain, compiled._compiled.config) == (store_mode,)
    assert _moe_aligned_offsets(compiled.chain, compiled._compiled.config) is global_descriptors
    assert f"moe_aligned_offsets = {global_descriptors}\n" in pathlib.Path(compiled.generated_path).read_text()


def _run_nonpacked_e2e(combo, config_name, cta_group, mode):
    dev = "cuda"
    torch.manual_seed(0)
    E, S, N, K = 2, 512, 256, 512
    offsets_list = [0, 100, 300, S, S]
    block_size = _COMBOS[combo][0]
    is_fp4 = combo in ("nvfp4", "mxfp4")
    sf_k = K // block_size

    if is_fp4:
        lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
        if mode == "zero_stride":
            tok_base = torch.randint(0, 256, (K // 2,), dtype=torch.uint8, device=dev)
            w_base = torch.randint(0, 256, (K // 2,), dtype=torch.uint8, device=dev)
            tok_u8 = torch.as_strided(tok_base, (1, S, K // 2), (0, 0, 1))
            w_u8 = torch.as_strided(w_base, (E, N, K // 2), (0, 0, 1))
        else:
            pad = 16
            tok_store = torch.randint(0, 256, (1, S, K // 2 + pad), dtype=torch.uint8, device=dev)
            w_store = torch.randint(0, 256, (E, N, K // 2 + pad), dtype=torch.uint8, device=dev)
            tok_u8 = tok_store[:, :, : K // 2]
            w_u8 = w_store[:, :, : K // 2]
        tok_rt = tok_u8.view(torch.float4_e2m1fn_x2)
        w_rt = w_u8.view(torch.float4_e2m1fn_x2)
        tok_deq = _unpack_fp4(tok_u8, lut).view(S, K)
        w_deq = _unpack_fp4(w_u8, lut).view(E, N, K)
    elif mode == "zero_stride":
        tok_base = (torch.randn(K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        w_base = (torch.randn(K, device=dev) * 0.5).to(torch.float8_e4m3fn)
        tok_rt = torch.as_strided(tok_base, (1, S, K), (0, 0, 1))
        w_rt = torch.as_strided(w_base, (E, N, K), (0, 0, 1))
        tok_deq = tok_rt.float().view(S, K)
        w_deq = w_rt.float().view(E, N, K)
    else:
        pad = 16
        tok_store = (torch.randn(1, S, K + pad, device=dev) * 0.5).to(torch.float8_e4m3fn)
        w_store = (torch.randn(E, N, K + pad, device=dev) * 0.5).to(torch.float8_e4m3fn)
        tok_rt = tok_store[:, :, :K]
        w_rt = w_store[:, :, :K]
        tok_deq = tok_rt.float().view(S, K)
        w_deq = w_rt.float().view(E, N, K)

    if combo == "nvfp4":
        sfa_log = torch.randint(1, 4, (S, sf_k), device=dev).to(torch.float8_e4m3fn)
        sfb_log = torch.randint(1, 4, (E, N, sf_k), device=dev).to(torch.float8_e4m3fn)
    else:
        sfa_log = _rand_e8m0((S, sf_k), dev)
        sfb_log = _rand_e8m0((E, N, sf_k), dev)

    cfg = by_name(config_name)
    compiled = _plan(
        _build_graph(E, S, N, K, len(offsets_list) - 1, combo),
        config=cfg,
        cta_group=cta_group,
    )

    sfa_live = torch.cat([_to_blocked(sfa_log[begin:end]) for begin, end in zip(offsets_list, offsets_list[1:]) if begin < end])
    sfa_blk = _with_static_segmented_capacity(sfa_live, S, len(offsets_list) - 1, sf_k)
    sfb_blk = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, sf_k, N)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)
    output_store = torch.zeros(1, S, N + 16, dtype=torch.bfloat16, device=dev)
    output = output_store[:, :, :N]

    assert not tok_rt.is_contiguous() or not w_rt.is_contiguous()
    assert not output.is_contiguous()

    compiled(_vp_bs(compiled, tok_rt, w_rt, output, sfa_blk, sfb_blk, fto=offsets))
    torch.cuda.synchronize()

    tok_s = tok_deq * sfa_log.float().repeat_interleave(block_size, 1)
    w_s = w_deq * sfb_log.float().repeat_interleave(block_size, 2)
    ref = torch.zeros((S, N), dtype=torch.float32, device=dev)
    for gi in range(len(offsets_list) - 1):
        b = offsets_list[gi]
        e = offsets_list[gi + 1]
        if b != e:
            ref[b:e] = tok_s[b:e] @ w_s[gi % E].T
    torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=2e-1, rtol=2e-2)


@pytest.mark.parametrize(
    "offsets_list",
    [
        [0, 512, 1024],  # 2 groups over E=2
        [0, 512, 768, 896, 1024],  # 4 groups over E=2 (BxE > E)
        [0, 256, 384, 512, 1024],  # 4 groups ending at S
    ],
)
@requires_sm100
def test_e2e_nvfp4_groups(offsets_list) -> None:
    _run_e2e(E=2, S=1024, N=256, K=512, offsets_list=offsets_list)


@pytest.mark.parametrize(
    "cfg_name,cta_group",
    [
        ("CONFIG_sm100_256x128x128_128x128x32_cluster1x1", 1),
        ("CONFIG_sm100_256x128x128_128x128x32_cluster2x1", 2),
    ],
)
@requires_sm100
def test_e2e_split_m_tile(cfg_name, cta_group) -> None:
    """CTA tile spanning two MMA instructions along M. The SF words are one per
    128-row block, so M block mi reads SF word block mi; the per-routed-group A
    descriptor patch and the `row < group_end` guard are untouched."""
    _run_e2e(
        E=2,
        S=1024,
        N=256,
        K=512,
        offsets_list=[0, 256, 384, 512, 1024],
        combo="nvfp4",
        config_name=cfg_name,
        cta_group=cta_group,
    )


@pytest.mark.parametrize("combo", ["mxfp4", "mxfp8"])
@requires_sm100
def test_e2e_mx_combos(combo) -> None:
    # mxfp4 (FP4 + E8M0, block32) / mxfp8 (FP8 E4M3 + E8M0, block32), K-major.
    _run_e2e(E=2, S=1024, N=256, K=512, offsets_list=[0, 256, 384, 512, 1024], combo=combo)


@requires_sm100
@pytest.mark.parametrize("fp8_on_a", [True, False], ids=["mxfp8_x_mxfp4", "mxfp4_x_mxfp8"])
@pytest.mark.parametrize(
    "config_name",
    [
        "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma",
        pytest.param("CONFIG_sm100_128x128x128_128x128x64_cluster1x1_1ctamma", marks=requires_sm107),
    ],
)
def test_e2e_mixed_mxfp8_mxfp4(fp8_on_a, config_name) -> None:
    """Grouped K32 padded and Rubin K64 native-packed mixed block-scale MMA."""
    _run_e2e_mixed(fp8_on_a, config_name)


def _run_e2e_mixed(fp8_on_a, config_name, *, K=256, swap_ab=False, check_sm120_source=False, padded_e2m1=False, fp4_offset_bytes=0):
    """One mixed MXFP8 x MXFP4 grouped block-scale GEMM against a dequantized
    reference. ``check_sm120_source`` also pins the sm120 rendering: the e2m1
    side's TMA form (``.b4x16``, two values a byte, by default; ``.b4x16_p64``
    with one-byte SMEM containers when ``padded_e2m1`` opts in) and the
    128-byte L2 promotion hint on every data descriptor (in the kernel's own
    orientation: the weight is A after the swap-AB lowering). ``fp4_offset_bytes``
    places the fp4 operand that many bytes past a 32-byte aligned allocation."""
    dev = "cuda"
    torch.manual_seed(0)
    E, S, N = 2, 256, 128
    offsets_list = [0, 128, S]
    bs, sf_k = 32, K // 32
    sf_cols = _ceil_div(sf_k, 4) * 4  # the F8_128x4 blob pads K scales to whole words
    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    a_dt, b_dt = (fp8, fp4) if fp8_on_a else (fp4, fp8)
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)

    tok_fp8 = (torch.randn(1, S, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    w_fp8 = (torch.randn(E, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)

    def _u8(*shape):
        # Torch allocations are at least 32-byte aligned; the view starts fp4_offset_bytes past that.
        raw = torch.randint(0, 256, (math.prod(shape) + fp4_offset_bytes,), dtype=torch.uint8, device=dev)
        return raw[fp4_offset_bytes:].view(*shape)

    tok_u8 = _u8(1, S, K // 2)
    w_u8 = _u8(E, N, K // 2)
    if fp8_on_a:
        tok_rt, tok_ref = tok_fp8, tok_fp8.float().view(S, K)
        w_rt, w_ref = w_u8.view(torch.float4_e2m1fn_x2), _unpack_fp4(w_u8, lut).view(E, N, K)
    else:
        tok_rt, tok_ref = tok_u8.view(torch.float4_e2m1fn_x2), _unpack_fp4(tok_u8, lut).view(S, K)
        w_rt, w_ref = w_fp8, w_fp8.float().view(E, N, K)

    sfa_log = _rand_e8m0((S, sf_k), dev)
    sfb_log = _rand_e8m0((E, N, sf_k), dev)
    g = _build_graph(
        E,
        S,
        N,
        K,
        len(offsets_list) - 1,
        combo="mxfp8",
        a_dt_override=a_dt,
        b_dt_override=b_dt,
    )
    # Only an explicit swap reaches _plan: the sm100 swap-AB tests patch _plan
    # with a partial that already carries swap_ab=True.
    compiled = _plan(g, config=by_name(config_name), **({"swap_ab": True} if swap_ab else {}), **({"padded_e2m1": True} if padded_e2m1 else {}))
    assert compiled.chain.block_scale.mma_block_scale_kind == "MXF8F6F4"
    assert compiled.chain.block_scale.padded_e2m1 is padded_e2m1
    if check_sm120_source:
        fp4_side = "b" if fp8_on_a else "a"
        if swap_ab:
            fp4_side = {"a": "b", "b": "a"}[fp4_side]
        source = pathlib.Path(compiled.generated_path).read_text()
        form = "B4X16_P64" if padded_e2m1 else "B4X16"
        smem_dtype = "cutlass.Uint8" if padded_e2m1 else "cutlass.Float4E2M1FNx2"
        assert f"{fp4_side}_tma_format = _tma.TensorMapDataFormat.{form}" in source
        assert f"{fp4_side}_smem_dtype = {smem_dtype}" in source
        # Two A descriptor variants (M-major / K-major) and one B descriptor, in either form.
        assert source.count("l2_promotion=_tma.TensorMapL2Promotion.l2_128b") == 3

    sfa_blk = torch.cat([_to_blocked(sfa_log[b : offsets_list[i + 1]]) for i, b in enumerate(offsets_list[:-1])])
    sfa_blk = _with_static_segmented_capacity(sfa_blk, S, len(offsets_list) - 1, sf_cols)
    sfb_blk = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, sf_cols, N)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device=dev)
    compiled(_vp_bs(compiled, tok_rt, w_rt, output, sfa_blk, sfb_blk, fto=offsets))
    torch.cuda.synchronize()

    tok_deq = tok_ref * sfa_log.float().repeat_interleave(bs, 1)
    w_deq = w_ref * sfb_log.float().repeat_interleave(bs, 2)
    ref = torch.zeros(S, N, dtype=torch.float32, device=dev)
    for i, begin in enumerate(offsets_list[:-1]):
        end = offsets_list[i + 1]
        ref[begin:end] = tok_deq[begin:end] @ w_deq[i % E].T
    torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=2e-1, rtol=2e-2)


@requires_sm120
@pytest.mark.parametrize("fp8_on_a", [True, False], ids=["mxfp8_x_mxfp4", "mxfp4_x_mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
@pytest.mark.parametrize("K,padded", [(256, False), (160, False), (256, True)], ids=["k256_packed", "k160_tail_packed", "k256_padded"])
def test_e2e_mixed_mxfp8_mxfp4_sm120(fp8_on_a, swap_ab, K, padded) -> None:
    """The sm120 mixed pair in both kernel orientations and operand orders: the
    packed e2m1 operand by default (a whole number of K-tiles and a K tail) and
    the opt-in padded form (``padded_e2m1=True``, K a multiple of 128), every
    data descriptor with the 128-byte TMA L2 promotion hint, numerics against
    the dequantized reference."""
    _run_e2e_mixed(fp8_on_a, _SM120_BS_CFG, K=K, swap_ab=swap_ab, check_sm120_source=True, padded_e2m1=padded)


@pytest.mark.cpu_only_test
def test_sm120_padded_e2m1_sides_rule() -> None:
    """The renderer's per-side form choice (no GPU): packed unless the chain opts
    in; opted in, a mixed pair's e2m1 side is padded at K % 128 == 0 only, never
    when it is the gathered token, and a request no side can honor is a decline
    with its reason, never a silent fallback to the packed form."""
    from cudnn.gemm.frost.kernel_registry import sm120_padded_e2m1_reject, sm120_padded_e2m1_sides

    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3

    def opted(chain):
        return replace(chain, block_scale=replace(chain.block_scale, padded_e2m1=True))

    mixed = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp8", a_dt_override=fp8, b_dt_override=fp4))
    mixed_a = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp8", a_dt_override=fp4, b_dt_override=fp8))
    tail = analyze(_build_graph(2, 256, 128, 160, 2, combo="mxfp8", a_dt_override=fp8, b_dt_override=fp4))
    same = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp4"))
    for chain in (mixed, mixed_a, tail, same):
        assert sm120_padded_e2m1_sides(chain) == (False, False)
        assert sm120_padded_e2m1_reject(chain) is None
    assert sm120_padded_e2m1_sides(opted(mixed)) == (False, True)
    assert sm120_padded_e2m1_sides(opted(mixed_a)) == (True, False)
    assert sm120_padded_e2m1_reject(opted(mixed)) is None
    assert sm120_padded_e2m1_sides(opted(tail)) == (False, False)
    assert "multiple of 128" in sm120_padded_e2m1_reject(opted(tail))
    assert sm120_padded_e2m1_sides(opted(same)) == (False, False)
    assert "mixed MXFP4 x MXFP8" in sm120_padded_e2m1_reject(opted(same))


@requires_sm120
def test_sm120_padded_e2m1_declines_k_tail() -> None:
    """``padded_e2m1=True`` on a K that is only a multiple of 32 is declined at
    plan time with the reason, not snapped to the packed form."""
    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    g = _build_graph(2, 256, 128, 160, 2, combo="mxfp8", a_dt_override=fp8, b_dt_override=fp4)
    with pytest.raises(NotImplementedError, match="multiple of 128"):
        _plan(g, config=by_name(_SM120_BS_CFG), padded_e2m1=True)


@requires_sm120
@pytest.mark.parametrize("fp8_on_a", [True, False], ids=["mxfp8_x_mxfp4", "mxfp4_x_mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
def test_sm120_padded_e2m1_rejects_misaligned_operands(fp8_on_a, swap_ab) -> None:
    """PTX tensor-copy rule for ``.b4x16_p64``: the padded operand's global
    address and strides must be 32-byte aligned. A 16-byte-offset view of the fp4
    operand runs on the packed kernel (the 16-byte TMA rule) and is rejected at
    the launch boundary by the padded one, before any descriptor is encoded. The
    rejection names the fp4 operand by its graph role in both orientations
    (swap-AB puts the weight in kernel A)."""
    _run_e2e_mixed(fp8_on_a, _SM120_BS_CFG, swap_ab=swap_ab, fp4_offset_bytes=16)
    fp4_role = "weight" if fp8_on_a else "token"
    with pytest.raises(ValueError, match=f"32-byte aligned strides: {fp4_role}: base address"):
        _run_e2e_mixed(fp8_on_a, _SM120_BS_CFG, swap_ab=swap_ab, padded_e2m1=True, fp4_offset_bytes=16)


@pytest.mark.no_workspace_shim
@pytest.mark.parametrize("family", ["sm100", "sm120"])
@pytest.mark.parametrize(
    "case,expected",
    [
        ("fp4_weight", "B (k-major, fp4_e2m1) requires K % 32 == 0, got K=48"),
        ("fp4_token", "A (k-major, fp4_e2m1) requires K % 32 == 0, got K=48"),
        ("n_major_weight", "B (n-major, fp8_e4m3) requires N % 16 == 0, got N=136"),
    ],
    ids=["fp4_weight", "fp4_token", "n_major_weight"],
)
def test_moe_tma_extent_rejection_names_graph_operands(family, case, expected) -> None:
    """The runtime 16-byte TMA extent check names the operands in the graph's
    frame in both orientations: A is the token and B the weight, with the graph's
    majors and M / N, although swap-AB puts the weight in kernel A. Launch-recorder
    plans (no kernel build) reject one bad extent with the same text, before any launch."""
    import importlib
    from cudnn.gemm.frost.fusion_ir import swap_ab
    from cudnn.gemm.frost.graph_analyzer import swap_ab_binding

    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    E, S, N, K = 2, 256, 128, 256
    if case == "n_major_weight":
        graph = _build_graph(E, S, N, K, 2, combo="mxfp8", weight_major="n")
        n, k, token_dt, weight_dt = 136, K, fp8, fp8
    else:
        token_dt, weight_dt = (fp8, fp4) if case == "fp4_weight" else (fp4, fp8)
        graph = _build_graph(E, S, N, K, 2, combo="mxfp8", a_dt_override=token_dt, b_dt_override=weight_dt)
        n, k = N, 48

    def data(shape, dt):
        """fp8 elements, or fp4 packed two per byte along the last (K) dim."""
        if dt == fp4:
            return torch.zeros((*shape[:-1], shape[-1] // 2), device="cuda", dtype=torch.uint8)
        return torch.zeros(shape, device="cuda", dtype=torch.float8_e4m3fn)

    chain, binding = analyze_with_binding(graph)
    # Kernel order [E, N, K]; the N-major weight is a transposed view, as in _run_e2e.
    weight = data((E, k, n), weight_dt).transpose(1, 2) if case == "n_major_weight" else data((E, n, k), weight_dt)
    vp = {
        binding.a_operands[0]: data((1, S, k), token_dt),
        binding.b_operands[0]: weight,
        binding.sfa_operands[0]: torch.zeros((1, 1, 8192), device="cuda", dtype=torch.uint8),
        binding.sfb_operands[0]: torch.zeros((E, 1, 8192), device="cuda", dtype=torch.uint8),
        binding.first_token_offset: torch.tensor([0, 128, S], device="cuda", dtype=torch.int32),
        binding.outputs[0]: torch.zeros((1, S, n), device="cuda", dtype=torch.bfloat16),
    }
    compiler = importlib.import_module(f"cudnn.gemm.frost.{family}.compiler")
    config = by_name(_CFG_1CTA if family == "sm100" else _SM120_BS_CFG)
    calls = []
    for swap in (False, True):
        compiled = compiler.CompiledMoeBlockScaleGemm(
            chain=swap_ab(chain) if swap else chain,
            config=replace(config, swap_ab=swap),
            generated_path=pathlib.Path("unused"),
            _launchable=lambda *args, **kwargs: calls.append(args),
            binding=swap_ab_binding(binding) if swap else binding,
            vec_bytes_epi=32,
        )
        with pytest.raises(ValueError) as rejected:
            compiled(vp, workspace=torch.empty(compiled.workspace_bytes, device="cuda", dtype=torch.uint8))
        assert str(rejected.value) == f"TMA input contiguous dimensions must be 16-byte aligned: {expected}", f"swap_ab={swap}"
    assert calls == []


@pytest.mark.cpu_only_test
def test_sm120_mixed_pair_smem_footprint_budgets_packed_rows() -> None:
    """The sm120 SMEM footprint check (multi_gemm_smem_bytes) sizes the packed e2m1
    side of a mixed pair at its real 64-byte row, as multi_gemm_ab_stages does and
    as the kernel lays its ring out, instead of the fp8 side's 128 bytes (no GPU)."""
    from cudnn.gemm.frost.kernel_registry import select_template

    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    cfg = by_name(_SM120_BS_CFG)
    mixed = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp8", a_dt_override=fp8, b_dt_override=fp4))
    same = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp8"))
    assert mixed.block_scale.mixed_width and not same.block_scale.mixed_width
    t_mixed, t_same = select_template(mixed, cfg), select_template(same, cfg)
    for stages in (1, 2, 3):
        saved = t_same.multi_gemm_smem_bytes(same, cfg, stages) - t_mixed.multi_gemm_smem_bytes(mixed, cfg, stages)
        assert saved == stages * cfg.cta_tile_n * (cfg.cta_tile_k_bytes // 2) * mixed.num_b_operands


def test_sm120_mixed_pair_smem_footprint_padded_rows_opt_in() -> None:
    """Opted in, the padded e2m1 side is budgeted at the full 128-byte row -- the
    footprint of a same-width pair -- by multi_gemm_smem_bytes and
    multi_gemm_ab_stages alike, so the stage count it loses is accounted for
    (no GPU)."""
    from cudnn.gemm.frost.kernel_registry import select_template

    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    cfg = by_name(_SM120_BS_CFG)
    mixed = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp8", a_dt_override=fp8, b_dt_override=fp4))
    padded = replace(mixed, block_scale=replace(mixed.block_scale, padded_e2m1=True))
    same = analyze(_build_graph(2, 256, 128, 256, 2, combo="mxfp8"))
    t_padded, t_same = select_template(padded, cfg), select_template(same, cfg)
    for stages in (1, 2, 3):
        assert t_padded.multi_gemm_smem_bytes(padded, cfg, stages) == t_same.multi_gemm_smem_bytes(same, cfg, stages)
    assert t_padded.multi_gemm_ab_stages(padded, cfg)[:2] == t_same.multi_gemm_ab_stages(same, cfg)[:2]


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
def test_sm120_padded_e2m1_matches_packed_relu_large(swap_ab) -> None:
    """The padded and packed forms feed the same e2m1 containers to the same MMAs
    in the same order, so on one input their outputs are bitwise equal: checked
    with a ReLU epilogue on a FlashInfer-sized mixed problem (an MXFP8 token
    against MXFP4 weights, 3072 routed rows over 4 experts, N 1024, K 1024), in
    both kernel orientations, and both against the dequantized reference.

    Background (PR #1882's report): FlashInfer's unified-MoE benchmark flagged
    its ReLU^2 12-expert 7168x3072 MXFP8 x MXFP4 case at 4096 tokens as failing
    the all-elements ``torch.testing.assert_close(rtol=0.25, atol=1.0)`` with
    the padded catalog. Re-measured on the packed kernels (2026-10-26, RTX PRO
    6000): the same case fails identically, by 1 element of 29,360,128 (|diff|
    1.168 against a bound of 1.147), with a relative L2 error of 0.1831 -- the
    same 0.1831 as CUTLASS's MXFP8 x MXFP4 kernel, whose largest deviation
    (1.141) stays just under the bound, the two outputs differing by at most
    0.148. It is a tolerance artifact of 4-bit weight quantization at that
    element count, not a defect of either form; this test pins what the padded
    form must keep instead: bit-for-bit agreement with the packed one."""
    dev = "cuda"
    torch.manual_seed(0)
    E, S, N, K = 4, 3072, 1024, 1024
    offsets_list = [0, 768, 1536, 2304, S]
    bs, sf_k = 32, K // 32
    fp4, fp8 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    tok_fp8 = (torch.randn(1, S, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    w_u8 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    w_rt, w_ref = w_u8.view(torch.float4_e2m1fn_x2), _unpack_fp4(w_u8, lut).view(E, N, K)
    sfa_log = _rand_e8m0((S, sf_k), dev)
    sfb_log = _rand_e8m0((E, N, sf_k), dev)
    sfa_blk = torch.cat([_to_blocked(sfa_log[b : offsets_list[i + 1]]) for i, b in enumerate(offsets_list[:-1])])
    sfa_blk = _with_static_segmented_capacity(sfa_blk, S, len(offsets_list) - 1, sf_k)
    sfb_blk = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, sf_k, N)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)

    outputs = {}
    for padded in (False, True):
        g = _build_graph(E, S, N, K, len(offsets_list) - 1, combo="mxfp8", a_dt_override=fp8, b_dt_override=fp4, epilogue_relu=True)
        compiled = _plan(g, config=by_name(_SM120_BS_CFG), **({"swap_ab": True} if swap_ab else {}), **({"padded_e2m1": True} if padded else {}))
        assert compiled.chain.block_scale.padded_e2m1 is padded
        output = torch.zeros(1, S, N, dtype=torch.bfloat16, device=dev)
        compiled(_vp_bs(compiled, tok_fp8, w_rt, output, sfa_blk, sfb_blk, fto=offsets))
        torch.cuda.synchronize()
        outputs[padded] = output.clone()
    assert torch.equal(outputs[False], outputs[True]), "padded and packed e2m1 forms disagree bitwise"

    tok_deq = tok_fp8.float().view(S, K) * sfa_log.float().repeat_interleave(bs, 1)
    w_deq = w_ref * sfb_log.float().repeat_interleave(bs, 2)
    ref = torch.zeros(S, N, dtype=torch.float32, device=dev)
    for i, begin in enumerate(offsets_list[:-1]):
        end = offsets_list[i + 1]
        ref[begin:end] = torch.relu(tok_deq[begin:end] @ w_deq[i % E].T)
    torch.testing.assert_close(outputs[False][0], ref.to(torch.bfloat16), atol=2e-1, rtol=2e-2)


@requires_sm100
@pytest.mark.parametrize("fake_a", [True, False], ids=["raw_fp8_token", "raw_fp8_weight"])
@pytest.mark.parametrize("scaled_kind", ["mxfp8", "mxfp4"])
@pytest.mark.parametrize("epilogue_relu", [False, True], ids=["direct", "relu"])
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
def test_e2e_one_sided_dequant(fake_a, scaled_kind, epilogue_relu, config_name) -> None:
    """MoE fake SF has no runtime tensor or dynamic descriptor workspace."""
    dev = "cuda"
    torch.manual_seed(0)
    E, S, N, K = 2, 256, 128, 256
    offsets_list = [0, 128, S]
    sf_k = K // 32
    raw_dt = cudnn.data_type.FP8_E4M3
    scaled_dt = cudnn.data_type.FP8_E5M2 if scaled_kind == "mxfp8" else cudnn.data_type.FP4_E2M1

    raw_tok = (torch.randn(1, S, K, device=dev) * 0.25).to(torch.float8_e4m3fn)
    raw_w = (torch.randn(E, N, K, device=dev) * 0.25).to(torch.float8_e4m3fn)
    if scaled_kind == "mxfp8":
        scaled_tok = (torch.randn(1, S, K, device=dev) * 0.25).to(torch.float8_e5m2)
        scaled_w = (torch.randn(E, N, K, device=dev) * 0.25).to(torch.float8_e5m2)
        scaled_tok_ref = scaled_tok.float().view(S, K)
        scaled_w_ref = scaled_w.float().view(E, N, K)
    else:
        lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
        tok_u8 = torch.randint(0, 256, (1, S, K // 2), dtype=torch.uint8, device=dev)
        w_u8 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        scaled_tok = tok_u8.view(torch.float4_e2m1fn_x2)
        scaled_w = w_u8.view(torch.float4_e2m1fn_x2)
        scaled_tok_ref = _unpack_fp4(tok_u8, lut).view(S, K)
        scaled_w_ref = _unpack_fp4(w_u8, lut).view(E, N, K)

    tok_rt, w_rt = (raw_tok, scaled_w) if fake_a else (scaled_tok, raw_w)
    tok_ref = raw_tok.float().view(S, K) if fake_a else scaled_tok_ref
    w_ref = scaled_w_ref if fake_a else raw_w.float().view(E, N, K)
    g = _build_graph(
        E,
        S,
        N,
        K,
        len(offsets_list) - 1,
        combo="mxfp4",
        a_dt_override=raw_dt if fake_a else scaled_dt,
        b_dt_override=scaled_dt if fake_a else raw_dt,
        dequant_a=not fake_a,
        dequant_b=fake_a,
        epilogue_relu=epilogue_relu,
    )
    compiled = _plan(g, config=by_name(config_name))
    bs = compiled.chain.block_scale
    assert (bs.fake_dequant_a, bs.fake_dequant_b) == ((not fake_a, fake_a) if compiled._compiled.config.swap_ab else (fake_a, not fake_a))
    from gemm_test_utils import graph_binding

    bd = graph_binding(compiled)
    assert compiled._compiled._desc_slots_per_cta == (len(bd.a_operands) + len(bd.sfa_operands) + len(compiled._compiled.tma_slots))

    sf_log = _rand_e8m0(((E, N, sf_k) if fake_a else (S, sf_k)), dev)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device=dev)
    from gemm_test_utils import graph_binding

    bd = graph_binding(compiled)
    variant_pack = {
        bd.a_operands[0]: tok_rt,
        bd.b_operands[0]: w_rt,
        bd.first_token_offset: offsets,
        bd.outputs[0]: output,
    }
    if fake_a:
        sfb_blk = torch.cat([_to_blocked(sf_log[e]) for e in range(E)]).view(E, sf_k, N)
        variant_pack[bd.sfb_operands[0]] = sfb_blk
    else:
        sfa_parts = [_to_blocked(sf_log[b : offsets_list[i + 1]]) for i, b in enumerate(offsets_list[:-1])]
        sfa_blk = _with_static_segmented_capacity(torch.cat(sfa_parts), S, len(offsets_list) - 1, sf_k)
        variant_pack[bd.sfa_operands[0]] = sfa_blk
    compiled(variant_pack)
    torch.cuda.synchronize()

    if fake_a:
        w_ref = w_ref * sf_log.float().repeat_interleave(32, 2)
    else:
        tok_ref = tok_ref * sf_log.float().repeat_interleave(32, 1)
    ref = torch.zeros(S, N, dtype=torch.float32, device=dev)
    for i, begin in enumerate(offsets_list[:-1]):
        end = offsets_list[i + 1]
        ref[begin:end] = tok_ref[begin:end] @ w_ref[i % E].T
    if epilogue_relu:
        ref = torch.relu(ref)
    torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=2e-1, rtol=2e-2)


@pytest.mark.parametrize("cfg_name,cta_group", [(_CFG, 2), (_CFG_1CTA, 1)])
@requires_sm100
def test_e2e_mxfp8_n_major_weight(cfg_name, cta_group) -> None:
    # mxfp8 is the only MoE block-scale combo that allows an N-major weight
    # (fp4 sub-byte packing is rejected as non-K-major at JIT time).
    _run_e2e(
        E=2,
        S=1024,
        N=256,
        K=512,
        offsets_list=[0, 256, 384, 512, 1024],
        combo="mxfp8",
        config_name=cfg_name,
        cta_group=cta_group,
        weight_major="n",
    )


@requires_sm100
def test_e2e_fp4_rejects_n_major_weight() -> None:
    g = _build_graph(2, 512, 256, 512, num_groups=2, combo="nvfp4", weight_major="n")
    with pytest.raises(ValueError, match="must be K-major"):
        _plan(g, config=by_name(_CFG), cta_group=2)


@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@requires_sm100
def test_e2e_1ctamma(combo) -> None:
    # 1-CTA MMA path (cluster1x1), all three block-scale combos. BxE>E groups.
    _run_e2e(
        E=2,
        S=512,
        N=256,
        K=512,
        offsets_list=[0, 256, 384, 512, 512],
        combo=combo,
        config_name=_CFG_1CTA,
        cta_group=1,
    )


@pytest.mark.parametrize(
    "case_name,combo,config_name,cta_group,out_dt,out_torch_dt,scale_dt," "scale_torch_dt,scale_reorder,S,N,offsets_list",
    _QUANT_CASES,
    ids=[case[0] for case in _QUANT_CASES],
)
@requires_sm100
def test_e2e_block_quant_epilogue(
    case_name,
    combo,
    config_name,
    cta_group,
    out_dt,
    out_torch_dt,
    scale_dt,
    scale_torch_dt,
    scale_reorder,
    S,
    N,
    offsets_list,
) -> None:
    _run_e2e(
        E=2,
        S=S,
        N=N,
        K=512,
        offsets_list=offsets_list,
        combo=combo,
        config_name=config_name,
        cta_group=cta_group,
        quant=True,
        quant_out_dt=out_dt,
        quant_out_torch_dt=out_torch_dt,
        quant_scale_dt=scale_dt,
        quant_scale_torch_dt=scale_torch_dt,
        quant_scale_reorder=scale_reorder,
    )


def _run_e2e_segmented_row_quant_matches_bridge_and_down_output(config_name: str, cta_group: int) -> None:
    """Direct segmented scales equal today's bridge on every consumer-live byte."""
    torch.manual_seed(7)
    dev = "cuda"
    E, S, N, K, bs = 2, 512, 256, 512, 16
    offsets_list = [0, 100, 100, 300, S]
    counts = [offsets_list[i + 1] - offsets_list[i] for i in range(len(offsets_list) - 1)]
    scale_cols = N // bs
    live_segmented_rows = sum(_ceil_div(count, 128) * 128 for count in counts)
    capacity_rows = segmented_row_scale_capacity_rows(S, len(offsets_list) - 1)
    segmented_dim = (1, capacity_rows, _ceil_div(scale_cols, 4) * 4)
    common = {
        "E": E,
        "S": S,
        "N": N,
        "K": K,
        "num_groups": len(offsets_list) - 1,
        "combo": "nvfp4",
        "quant": True,
        "quant_out_dt": cudnn.data_type.FP4_E2M1,
        "quant_scale_dt": cudnn.data_type.FP8_E4M3,
        "quant_scale_reorder": True,
        "quant_block_size": bs,
        "quant_axis": -1,
    }
    direct = _plan(
        _build_graph(**common, quant_scale_dim=segmented_dim, quant_group_offset=True),
        config=by_name(config_name),
        cta_group=cta_group,
    )
    global_dim = (1, _ceil_div(S, 128) * 128, segmented_dim[2])
    global_up = _plan(
        _build_graph(**common, quant_scale_dim=global_dim),
        config=by_name(config_name),
        cta_group=cta_group,
    )

    tok_u8 = torch.randint(0, 256, (1, S, K // 2), dtype=torch.uint8, device=dev)
    weight_u8 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    token, weight = tok_u8.view(torch.float4_e2m1fn_x2), weight_u8.view(torch.float4_e2m1fn_x2)
    sfa_log = torch.randint(1, 4, (S, K // bs), device=dev).to(torch.float8_e4m3fn)
    sfb_log = torch.randint(1, 4, (E, N, K // bs), device=dev).to(torch.float8_e4m3fn)
    sfa_live = torch.cat([_to_blocked(sfa_log[begin : begin + count]) for begin, count in zip(offsets_list, counts) if count]).reshape(-1)
    sfa = torch.full((1, capacity_rows, K // bs), 0x33, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    sfa.view(-1)[: sfa_live.numel()].copy_(sfa_live)
    sfb = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, K // bs, N)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)
    q_direct = torch.full((1, S, N // 2), 0xA5, dtype=torch.uint8, device=dev)
    q_global = torch.full((1, S, N // 2), 0x5A, dtype=torch.uint8, device=dev)
    sf_direct = torch.full(segmented_dim, 0x55, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    sf_global = torch.full(global_dim, 0x2A, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    bad_sf_store = torch.empty((1, capacity_rows, segmented_dim[2] + 16), dtype=torch.uint8, device=dev)
    bad_sf = bad_sf_store[:, :, : segmented_dim[2]].view(torch.float8_e4m3fn)
    assert not bad_sf.is_contiguous()
    with pytest.raises(ValueError, match="packed blob"):
        direct(_vp_bs(direct, token, weight, [q_direct, bad_sf], sfa, sfb, fto=offsets))
    with pytest.raises(ValueError, match=r"token SF\[0\].*kernel reads"):
        direct(_vp_bs(direct, token, weight, [q_direct, sf_direct], sfa_live.view(1, -1, 1), sfb, fto=offsets))

    # A compiled plan admits runtime N from the weight/output shapes. The
    # grouped-row scale blob remains graph-shaped, so a larger runtime N must
    # be rejected before the epilogue can address past its last scale column.
    runtime_n = N * 2
    runtime_weight = torch.randint(0, 256, (E, runtime_n, K // 2), dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    runtime_sfb_log = torch.randint(1, 4, (E, runtime_n, K // bs), device=dev).to(torch.float8_e4m3fn)
    runtime_sfb = torch.cat([_to_blocked(runtime_sfb_log[e]) for e in range(E)]).view(E, K // bs, runtime_n)
    runtime_q = torch.full((1, S, runtime_n // 2), 0xC3, dtype=torch.uint8, device=dev)
    sf_before = sf_direct.view(torch.uint8).clone()
    with pytest.raises(ValueError, match=r"grouped row quant scale output\[0\].*kernel reads"):
        direct(_vp_bs(direct, token, runtime_weight, [runtime_q, sf_direct], sfa, runtime_sfb, fto=offsets))
    assert torch.all(runtime_q == 0xC3)
    assert torch.equal(sf_direct.view(torch.uint8), sf_before)
    global_up(_vp_bs(global_up, token, weight, [q_global, sf_global], sfa, sfb, fto=offsets))
    direct(_vp_bs(direct, token, weight, [q_direct, sf_direct], sfa, sfb, fto=offsets))
    torch.cuda.synchronize()

    global_logical = sf_global.view(-1)[_f8_row_scale_addr(S, N, bs)]
    bridged = torch.zeros_like(sf_direct)
    valid_mask = torch.zeros(segmented_dim, dtype=torch.uint8, device=dev)
    source_row = destination_byte = 0
    for count in counts:
        segment_bytes = _ceil_div(count, 128) * 128 * segmented_dim[2]
        if count:
            bridged.view(-1)[destination_byte : destination_byte + segment_bytes].copy_(_to_blocked(global_logical[source_row : source_row + count]))
            live = torch.ones((count, scale_cols), dtype=torch.uint8, device=dev)
            valid_mask.view(-1)[destination_byte : destination_byte + segment_bytes].copy_(_to_blocked(live))
        source_row += count
        destination_byte += segment_bytes
    assert source_row == S
    assert destination_byte == live_segmented_rows * segmented_dim[2]
    valid = valid_mask.bool()
    torch.testing.assert_close(q_direct, q_global, atol=0, rtol=0)
    torch.testing.assert_close(sf_direct.view(torch.uint8)[valid], bridged.view(torch.uint8)[valid], atol=0, rtol=0)
    assert torch.all(sf_direct.view(torch.uint8)[~valid] == 0x55)
    assert torch.all(bridged.view(torch.uint8)[~valid] == 0)

    recovered, cursor = [], 0
    for count in counts:
        segment_bytes = _ceil_div(count, 128) * 128 * segmented_dim[2]
        if count:
            recovered.append(sf_direct.view(-1)[cursor : cursor + segment_bytes][_f8_row_scale_addr(count, N, bs)])
        cursor += segment_bytes
    torch.testing.assert_close(torch.cat(recovered), global_logical, atol=0, rtol=0)

    # Both handoffs feed the same down plan. Poisoned padding differs, so exact
    # output equality proves no semantic output dependence on padded rows.
    H = 128
    down = _plan(_build_graph(E, S, H, N, len(offsets_list) - 1, combo="nvfp4"), config=by_name(config_name), cta_group=cta_group)
    down_weight = torch.randint(0, 256, (E, H, N // 2), dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    down_sfb_log = torch.randint(1, 4, (E, H, N // bs), device=dev).to(torch.float8_e4m3fn)
    down_sfb = torch.cat([_to_blocked(down_sfb_log[e]) for e in range(E)]).view(E, N // bs, H)
    out_direct = torch.full((1, S, H), float("nan"), dtype=torch.bfloat16, device=dev)
    out_bridged = torch.full((1, S, H), float("nan"), dtype=torch.bfloat16, device=dev)
    down(_vp_bs(down, q_global.view(torch.float4_e2m1fn_x2), down_weight, out_bridged, bridged, down_sfb, fto=offsets))
    down(_vp_bs(down, q_direct.view(torch.float4_e2m1fn_x2), down_weight, out_direct, sf_direct, down_sfb, fto=offsets))
    torch.cuda.synchronize()
    assert torch.isfinite(out_direct).all() and torch.isfinite(out_bridged).all()
    torch.testing.assert_close(out_direct.view(torch.uint16), out_bridged.view(torch.uint16), atol=0, rtol=0)

    # Reuse the exact same up/down plans and buffers with a second group
    # partition. This exercises the runtime S/G envelope independently of the
    # graph's original offsets and catches stale scheduler-prefix state.
    balanced_offsets_list = [0, 128, 256, 384, S]
    balanced_counts = [128, 128, 128, 128]
    balanced_sfa_live = torch.cat([_to_blocked(sfa_log[begin : begin + count]) for begin, count in zip(balanced_offsets_list, balanced_counts)]).reshape(-1)
    sfa.view(torch.uint8).fill_(0x44)
    sfa.view(-1)[: balanced_sfa_live.numel()].copy_(balanced_sfa_live)
    offsets.copy_(torch.tensor(balanced_offsets_list, dtype=torch.int32, device=dev))
    q_direct.fill_(0xA5)
    q_global.fill_(0x5A)
    sf_direct.view(torch.uint8).fill_(0x55)
    sf_global.view(torch.uint8).fill_(0x2A)
    out_direct.fill_(float("nan"))
    out_bridged.fill_(float("nan"))

    global_up(_vp_bs(global_up, token, weight, [q_global, sf_global], sfa, sfb, fto=offsets))
    direct(_vp_bs(direct, token, weight, [q_direct, sf_direct], sfa, sfb, fto=offsets))
    torch.cuda.synchronize()
    torch.testing.assert_close(q_direct, q_global, atol=0, rtol=0)

    balanced_global_logical = sf_global.view(-1)[_f8_row_scale_addr(S, N, bs)]
    balanced_bridged = torch.zeros_like(sf_direct)
    balanced_valid_mask = torch.zeros(segmented_dim, dtype=torch.uint8, device=dev)
    source_row = destination_byte = 0
    for count in balanced_counts:
        segment_bytes = _ceil_div(count, 128) * 128 * segmented_dim[2]
        balanced_bridged.view(-1)[destination_byte : destination_byte + segment_bytes].copy_(
            _to_blocked(balanced_global_logical[source_row : source_row + count])
        )
        balanced_live = torch.ones((count, scale_cols), dtype=torch.uint8, device=dev)
        balanced_valid_mask.view(-1)[destination_byte : destination_byte + segment_bytes].copy_(_to_blocked(balanced_live))
        source_row += count
        destination_byte += segment_bytes
    balanced_valid = balanced_valid_mask.bool()
    torch.testing.assert_close(
        sf_direct.view(torch.uint8)[balanced_valid],
        balanced_bridged.view(torch.uint8)[balanced_valid],
        atol=0,
        rtol=0,
    )
    assert torch.all(sf_direct.view(torch.uint8)[~balanced_valid] == 0x55)

    down(_vp_bs(down, q_global.view(torch.float4_e2m1fn_x2), down_weight, out_bridged, balanced_bridged, down_sfb, fto=offsets))
    down(_vp_bs(down, q_direct.view(torch.float4_e2m1fn_x2), down_weight, out_direct, sf_direct, down_sfb, fto=offsets))
    torch.cuda.synchronize()
    assert torch.isfinite(out_direct).all() and torch.isfinite(out_bridged).all()
    torch.testing.assert_close(out_direct.view(torch.uint16), out_bridged.view(torch.uint16), atol=0, rtol=0)


@requires_sm100
@pytest.mark.L1
@pytest.mark.parametrize(
    "config_name,cta_group,use_non_default_stream",
    [
        (_SEGMENTED_ROW_CFG, 1, False),
        (_SEGMENTED_ROW_CFG_2CTA, 2, True),
    ],
    ids=("1cta-default-stream", "2cta-non-default-stream"),
)
def test_e2e_segmented_row_quant_matches_bridge_and_down_output(config_name, cta_group, use_non_default_stream) -> None:
    if not use_non_default_stream:
        _run_e2e_segmented_row_quant_matches_bridge_and_down_output(config_name, cta_group)
        return
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _run_e2e_segmented_row_quant_matches_bridge_and_down_output(config_name, cta_group)
    stream.synchronize()


@requires_sm100
@pytest.mark.parametrize("cfg_name,cta_group", [(_CFG, 2), (_CFG_1CTA, 1)])
@pytest.mark.parametrize(
    "mode",
    [
        cudnn.reduction_mode.ADD,
        cudnn.reduction_mode.AMAX,
        cudnn.reduction_mode.MAX,
        cudnn.reduction_mode.MIN,
    ],
)
def test_e2e_reduction_epilogue(mode, cfg_name, cta_group) -> None:
    _run_e2e(
        E=2,
        S=512,
        N=256,
        K=512,
        offsets_list=[0, 100, 300, 512, 512],
        config_name=cfg_name,
        cta_group=cta_group,
        reduction_mode=mode,
        reduction_dims=[1, 1, 1],
    )


@requires_sm100
@pytest.mark.parametrize(
    "mode,red_dims,red_stride",
    [
        (cudnn.reduction_mode.ADD, [1, 512, 1], [0, 2, 1]),
        (cudnn.reduction_mode.AMAX, [1, 1, 256], [0, 0, 2]),
    ],
)
def test_e2e_reduction_epilogue_strided_output(mode, red_dims, red_stride) -> None:
    _run_e2e(
        E=2,
        S=512,
        N=256,
        K=512,
        offsets_list=[0, 100, 300, 512, 512],
        config_name=_CFG,
        cta_group=2,
        reduction_mode=mode,
        reduction_dims=red_dims,
        reduction_stride=red_stride,
    )


@pytest.mark.cpu_only_test
def test_moe_grouped_block_scale_matmul_fwd_reduction_rejects_int32() -> None:
    g = _build_graph(
        2,
        512,
        256,
        512,
        num_groups=4,
        reduction_mode=cudnn.reduction_mode.ADD,
        reduction_dims=(1, 1, 1),
        reduction_dt=cudnn.data_type.INT32,
        reduction_compute_dt=cudnn.data_type.INT32,
    )
    cfg = by_name(_CFG_1CTA)
    with pytest.raises(
        NotImplementedError,
        match="MoE block-scale reduction supports only fp32 compute/output",
    ):
        jit_from_cudnn_graph(g, config=cfg)


# Group boundaries NOT multiples of 128: SFA is padded to 128 rows PER GROUP, so
# the kernel must track each group's start SF-block (scheduler cumsum), not
# group_begin//128 — else silent miscompute.
@pytest.mark.parametrize(
    "cta_group,config_name",
    [
        (2, _CFG),
        (1, _CFG_1CTA),
    ],
)
@requires_sm100
def test_e2e_unaligned_groups(cta_group, config_name) -> None:
    _run_e2e(
        E=2,
        S=512,
        N=256,
        K=512,
        offsets_list=[0, 100, 300, 512, 512],
        combo="nvfp4",
        config_name=config_name,
        cta_group=cta_group,
    )


@requires_sm100
def test_e2e_nvfp4_offset_int64() -> None:
    _run_e2e(
        E=2,
        S=1024,
        N=256,
        K=512,
        offsets_list=[0, 256, 384, 512, 1024],
        offset_dt=cudnn.data_type.INT64,
        offset_torch_dt=torch.int64,
    )


@requires_sm100
def test_e2e_nvfp4_empty_group() -> None:
    # An empty routed group (begin == end) must be skipped cleanly.
    _run_e2e(E=2, S=1024, N=256, K=512, offsets_list=[0, 256, 256, 512, 1024])


@pytest.mark.parametrize(
    "combo,config_name,cta_group,mode",
    [
        ("nvfp4", _CFG, 2, "padded"),
        ("nvfp4", _CFG_1CTA, 1, "padded"),
        ("mxfp8", _CFG_1CTA, 1, "zero_stride"),
    ],
)
@requires_sm100
def test_e2e_nonpacked_tensors(combo, config_name, cta_group, mode) -> None:
    _run_nonpacked_e2e(combo, config_name, cta_group, mode)


@requires_sm100
@pytest.mark.parametrize("S,N", [(64, 4096), (4096, 64), (4096, 4096)])
def test_auto_config_is_accepted_by_the_registry(S, N):
    """Same invariant as the dense block-scale case: the grouped path shares the
    BlockScaleSpec machinery, so its 128-multiple tile constraint applies too and
    ``select_config`` must not pick a geometry the registry rejects."""
    from cudnn.gemm.frost.kernel_registry import candidates, preferred_pipeline
    from cudnn.gemm.frost.tile_config import as_pipeline, select_config

    chain = analyze(_build_graph(8, S, N, 512, 8))
    assert chain.has_block_scale and chain.has_moe
    cfg = select_config(chain.matmul.M, chain.matmul.N, chain.num_gemms, block_scale=chain.has_block_scale)
    cfg = as_pipeline(cfg, preferred_pipeline(chain))  # the config build_gemm_plan actually builds
    accepted = {c.name for _t, c in candidates(chain)}
    assert accepted, "the registry accepts no geometry at all for this chain"
    assert cfg.name in accepted, f"select_config picked {cfg.name!r}, which the registry rejects for this graph"


# ---------------------------------------------------------------------------
# sm107 pipeline (the sm100 grouped pipeline on the 64-byte-K block-scale MMA)
# ---------------------------------------------------------------------------

_SM107_CFG = "CONFIG_sm100_128x256x128_128x256x64_cluster2x1"
_SM107_CFG_1CTA = "CONFIG_sm100_128x256x128_128x256x64_cluster1x1"


@pytest.mark.cpu_only_test
def test_sm107_template_selection_and_arch_gate(monkeypatch) -> None:
    from cudnn.gemm.frost import compiler as C
    from cudnn.gemm.frost.kernel_registry import TEMPLATES, select_template

    monkeypatch.setattr(C, "_current_arch", lambda: 107)
    chain = analyze(_build_graph(2, 512, 256, 512, num_groups=2))
    for cta_group, cfg_name, want in (
        (1, _SM107_CFG_1CTA, "sm100_moe_grouped_block_scale_matmul_fwd.py"),
        (2, _SM107_CFG, "sm100_moe_grouped_block_scale_matmul_fwd.py"),
    ):
        cfg = by_name(cfg_name)
        tmpl = select_template(chain, cfg)
        assert tmpl.file == want
        assert tmpl.accepts(chain, cfg) is None
    # An sm100 config still pairs with the sm100 grouped templates on the same GPU.
    assert select_template(chain, by_name(_CFG)).file == "sm100_moe_grouped_block_scale_matmul_fwd.py"
    # ... and the sm107 templates are gated off older Blackwell.
    monkeypatch.setattr(C, "_current_arch", lambda: 100)
    tmpl = next(t for t in TEMPLATES if t.file == "sm100_moe_grouped_block_scale_matmul_fwd.py")
    assert "107 <= SM < 110" in tmpl.accepts(chain, by_name(_SM107_CFG_1CTA))


@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("cfg_name,cta_group", [(_SM107_CFG, 2), (_SM107_CFG_1CTA, 1)])
@requires_sm107
def test_e2e_sm107(combo, cfg_name, cta_group) -> None:
    _run_e2e(
        E=2,
        S=1024,
        N=256,
        K=512,
        offsets_list=[0, 256, 384, 512, 1024],
        combo=combo,
        config_name=cfg_name,
        cta_group=cta_group,
    )


@pytest.mark.parametrize("combo", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("cta_group", [1, 2])
@pytest.mark.parametrize("cta_m,cta_n", [(128, 256), (256, 128), (256, 256), (512, 128)])
@requires_sm107
def test_e2e_sm107_multi_mma_m(combo, cta_group, cta_m, cta_n) -> None:
    # The grouped pipeline with the CTA tile split along M. The per-group-padded
    # SF blob is unchanged; what moves is the TMEM side, where SFA is indexed per
    # M block and SFB is walked across N blocks (they only differ once a block
    # count exceeds one, i.e. at cta_m/cta_n = 256).
    cluster = "cluster1x1" if cta_group == 1 else "cluster2x1"
    name = f"CONFIG_sm100_{cta_m}x{cta_n}x128_128x{cta_n}x64_{cluster}"
    group_m = cta_m * cta_group if cta_m == 512 else 128
    _run_e2e(E=4, S=4 * group_m, N=256, K=256, offsets_list=[i * group_m for i in range(5)], combo=combo, config_name=name, cta_group=cta_group)


@pytest.mark.parametrize("cfg_name,cta_group", [(_SM107_CFG, 2), (_SM107_CFG_1CTA, 1)])
@requires_sm107
def test_e2e_sm107_unaligned_groups(cfg_name, cta_group) -> None:
    # Group offsets that are not 128-aligned — the per-group-padded SF blob
    # layout is the sm100 one, so the 64-byte-K MMA must not disturb it.
    _run_e2e(E=2, S=512, N=256, K=512, offsets_list=[0, 100, 300, 512, 512], config_name=cfg_name, cta_group=cta_group)


# --- sm120 (consumer Blackwell, warp-scoped block-scaled MMA) --------------------
#
# The sm120 MoE block-scale template is the dense sm120 block-scale kernel's
# mainloop + STG epilogue under the grouped persistent scheduler, which walks
# the groups in index order and carries each group's first SFA 128-row block
# (the segmented blob restarts at a block boundary per group). A and SFA are
# addressed by coordinate on one global descriptor each -- no per-group
# tensormap replacement -- so the ragged-tail rows past group_end are masked
# at the store. These tests mirror the sm100 e2e coverage above.

_SM120_BS_CFGS = [
    "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps4x2",
    "CONFIG_sm120_128x128x128_16x16x32_cluster1x1_warps2x4",
]
_SM120_BS_CFG = _SM120_BS_CFGS[0]
_SM100_BS_CFG = "CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma"


@pytest.mark.cpu_only_test
def test_sm120_moe_block_scale_template_is_registered_in_the_sm120_tree() -> None:
    """Registry wiring: one MoE block-scale template of the sm120 family, rendered
    by the sm120 tree only, and the auto path targets it on an SM 12.x part."""
    import cudnn.gemm.frost.compiler as C
    from cudnn.gemm.frost.kernel_registry import GraphType, TEMPLATES, Sm120KernelTemplate, preferred_pipeline, select_template
    from cudnn.gemm.frost.sm100 import compiler as C100

    (tmpl,) = [t for t in TEMPLATES if t.pipeline == "sm120" and t.graph_type is GraphType.MOE_BLOCK_SCALE]
    assert tmpl.file == "sm120_moe_grouped_block_scale_matmul_fwd.py" and tmpl.family == "sm120"
    assert isinstance(tmpl, Sm120KernelTemplate) and tmpl.supports_multi_gemm
    assert tmpl.path.is_file()

    chain = analyze(_build_graph(2, 1024, 256, 512, num_groups=4))
    cfg = by_name(_SM120_BS_CFG)
    assert select_template(chain, cfg) is tmpl
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("CUDNN_FRONTEND_GEMM_ARCH_FAMILY", raising=False)
        mp.setattr(C, "_current_arch", lambda: 120)
        assert preferred_pipeline(chain) == "sm120"
        mp.setattr(C, "_current_arch", lambda: 100)
        assert preferred_pipeline(chain) == "sm100"
    with pytest.raises(NotImplementedError, match="served by the sm120 arch tree"):
        C100._render_block_scale_tile_constants(cfg, chain, tmpl)


@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("swap_ab", [False, True])
def test_sm120_moe_weight_sf_stride_render(combo, swap_ab):
    """Both SM120 orientations retain the validated runtime weight SF pitch."""
    import ast
    from cudnn.gemm.frost.dtypes import DTYPE_BYTES
    from cudnn.gemm.frost.fusion_ir import swap_ab as swap_chain
    from cudnn.gemm.frost.sm120 import compiler as C120
    from cudnn.gemm.frost.sm120.epilogue_codegen import generate

    chain = analyze(_build_graph(3, 173, 256, 256, num_groups=3, combo=combo))
    cfg = replace(by_name(_SM120_BS_CFG), swap_ab=swap_ab)
    if swap_ab:
        chain = swap_chain(chain)
    snippets = generate(
        chain,
        vec_bytes_epi=C120._epi_chunk_bytes(chain, cfg, False),
        output_elem_bytes=DTYPE_BYTES[chain.output_dtype],
        tma_slots=frozenset(),
        packed_lanes=C120._epi_packed_lanes(cfg),
    )
    src = C120._render_block_scale_template(chain, snippets, cfg)
    ast.parse(src)
    side = "a" if swap_ab else "b"
    assert f"cute.assume(_sf{side}_op.stride[2] // 2, 8)" in src


@pytest.mark.parametrize("combo", ["nvfp4", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("mode", ["none", "gather", "scatter"])
def test_sm120_moe_block_scale_render_smoke(combo: str, mode: str) -> None:
    """Render the template (tile constants + epilogue snippets, no cute.compile)
    through the sm120 tree by name: marker-free, parseable, the grouped-scheduler
    constants present, no descriptor patching."""
    import ast
    import re

    from cudnn.gemm.frost.dtypes import DTYPE_BYTES
    from cudnn.gemm.frost.sm120 import compiler as C120
    from cudnn.gemm.frost.sm120.epilogue_codegen import generate

    scatter = mode == "scatter"
    chain = analyze(
        _build_graph(2, 1024, 256, 512, num_groups=4, combo=combo, scatter_top_k=2 if scatter else None, gather_rows=259 if mode == "gather" else None)
    )
    cfg = by_name(_SM120_BS_CFG)
    snippets = generate(
        chain,
        vec_bytes_epi=C120._epi_chunk_bytes(chain, cfg, False),
        output_elem_bytes=DTYPE_BYTES[chain.output_dtype],
        tma_slots=frozenset(),
        packed_lanes=C120._epi_packed_lanes(cfg),
    )
    src = C120._render_block_scale_template(chain, snippets, cfg)
    assert "@@" not in "\n".join(line for line in src.splitlines() if not line.lstrip().startswith(("#", '"""')) and "marker" not in line)
    ast.parse(src)
    assert "frost_sm120_moe_grouped_block_scale_matmul_fwd_" in src
    assert "my_end = cutlass.Int32(first_token_arr[my_group + 1])" in src
    assert chain.moe.num_groups == 4
    assert re.search(r"^grid_num_clusters = \d+$", src, re.M) and re.search(r"^offset_cutlass_dtype = cutlass\.Int32$", src, re.M)
    assert "moe_desc_slots = 0" in src and "tensormap_replace" not in src and "fallback_cluster_shape_mnk" not in src
    # Every data descriptor (two A variants, one B) carries the 128-byte TMA L2 promotion.
    assert src.count("l2_promotion=_tma.TensorMapL2Promotion.l2_128b") == 3
    # The host's scheduler-counter launch stays unless a runtime renders this True.
    assert re.search(r"^external_counter_reset = False$", src, re.M)
    assert "if cutlass.const_expr(not external_counter_reset):" in src
    assert "if row < group_end:" in src
    m = re.search(r"^def _host\(\n(.*?)^\) -> None:", src, re.S | re.M)
    params = [ln.strip().split(":")[0] for ln in m.group(1).splitlines() if ln.strip()]
    assert params == [
        "problem_size",
        "first_token_offset",
        "a_tma_workspace",
        *(["token_ks", "token_index"] if scatter else ["token_index"] if mode == "gather" else []),
        "a_0",
        "b_0",
        "sfa_0",
        "sfb_0",
        "c_tap_0",
        "stream",
    ], params
    if scatter:
        assert "moe_scatter_row(token_index, token_ks" in src


# Explicit (non-catalog) tiles with a CTA extent above the 256-element TMA box dimension.
_SM120_BS_512x16 = "CONFIG_sm120_512x16x128_16x16x32_cluster1x1_warps8x1"
_SM120_BS_32x384 = "CONFIG_sm120_32x384x128_16x16x32_cluster1x1_warps1x8"


@pytest.mark.cpu_only_test
def test_sm120_moe_block_scale_k_major_tile_fits_one_tma_box() -> None:
    """The sm120 MoE block-scale templates load a K-major token or weight as one
    [cta_k, CTA extent] TMA box per stage, as the dense one does: above 256 rows
    the host stub's descriptor encode aborts the process at launch, so the
    geometry gate declines the tile in both kernel orientations. A GATHER token
    is loaded one [cta_k, 1] box per routed row and keeps its wide tile; the
    weight beside it is still one box."""
    from cudnn.gemm.frost.fusion_ir import swap_ab
    from cudnn.gemm.frost.sm120 import compiler as C120

    wide_m, wide_n = by_name(_SM120_BS_512x16), by_name(_SM120_BS_32x384)
    chain = analyze(_build_graph(2, 1024, 384, 256, num_groups=4, combo="mxfp8"))
    for kernel_chain in (chain, swap_ab(chain)):  # A, B = token, weight; then weight, token
        with pytest.raises(NotImplementedError, match="cta_tile_m=512 exceeds the TMA box_dim ceiling of 256"):
            C120._check_block_scale_geometry(kernel_chain, wide_m)
        with pytest.raises(NotImplementedError, match="cta_tile_n=384 exceeds the TMA box_dim ceiling of 256"):
            C120._check_block_scale_geometry(kernel_chain, wide_n)
    gather = analyze(_build_graph(2, 137, 128, 544, 6, combo="mxfp8", gather_rows=259))
    C120._check_block_scale_geometry(gather, by_name("CONFIG_sm120_384x16x128_16x16x32_cluster1x1_warps8x1"))
    C120._check_block_scale_geometry(swap_ab(gather), wide_n)
    with pytest.raises(NotImplementedError, match="cta_tile_n=384 exceeds the TMA box_dim ceiling of 256"):
        C120._check_block_scale_geometry(gather, wide_n)
    with pytest.raises(NotImplementedError, match="cta_tile_m=512 exceeds the TMA box_dim ceiling of 256"):
        C120._check_block_scale_geometry(swap_ab(gather), wide_m)


@pytest.mark.parametrize("cfg_name", _SM120_BS_CFGS, ids=lambda n: n.removeprefix("CONFIG_sm120_"))
@pytest.mark.parametrize(
    "offsets_list",
    [
        [0, 512, 1024],  # 2 groups over E=2
        [0, 512, 768, 896, 1024],  # 4 groups over E=2 (BxE > E)
        [0, 256, 384, 512, 1024],  # 4 groups ending at S
        [0, 130, 130, 517, 1024],  # ragged tails + an empty group: every SFA segment restarts at a block boundary
    ],
)
@requires_sm120
def test_e2e_nvfp4_groups_sm120(offsets_list, cfg_name) -> None:
    _run_e2e(E=2, S=1024, N=256, K=512, offsets_list=offsets_list, config_name=cfg_name, cta_group=None)


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True])
def test_sm120_moe_block_scale_scheduler_lane_search_is_unsigned(swap_ab, monkeypatch, tmp_path) -> None:
    """The block-scale scheduler's twin of test_moe_grouped_matmul_fwd.py::
    test_sm120_moe_scheduler_lane_search_is_unsigned: lane 0 wins for a first claim
    in group 0 and, after 31 empty groups, at group 32 in the second 32-group
    window. The routed result matches the reference and the bfind of the
    bit-reversed ballot is bfind.u32 (bfind.s32 made the lane 32 whenever lane 0
    won)."""
    from cudnn.gemm.frost.sm120 import compiler as C120

    keep_kernel_ptx(monkeypatch, C120, tmp_path)
    offsets_list = [0, 128] + [128] * 31 + [384, 421]
    compiled = _run_e2e(
        E=len(offsets_list) - 1,
        S=421,
        N=128,
        K=256,
        offsets_list=offsets_list,
        config_name=_SM120_BS_CFG,
        cta_group=None,
        swap_ab=swap_ab,
    )
    ptx = kernel_ptx(compiled)
    assert "vote.sync.ballot.b32" in ptx
    lane_search = brev_bfind_types(ptx)  # the scheduler's 31 - bfind(brev(ballot))
    assert lane_search, "no bfind reads a brev.b32 result in the kernel PTX"
    assert set(lane_search) == {"u32"}, f"the grouped scheduler's lane search uses {['bfind.' + t for t in lane_search]}, not bfind.u32"


@pytest.mark.parametrize("combo", ["mxfp4", "mxfp8"])
@requires_sm120
def test_e2e_mx_combos_sm120(combo) -> None:
    _run_e2e(E=2, S=1024, N=256, K=512, offsets_list=[0, 256, 384, 512, 1024], combo=combo, config_name=_SM120_BS_CFG, cta_group=None)


@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
@pytest.mark.parametrize(
    "combo,K",
    [
        ("mxfp8", 2880),  # gpt-oss hidden: 90 K-scales, pad slots 90-91 scale whole zero-filled 1X K blocks
        ("mxfp4", 160),  # 5: pad slot 5 shares a 2X K block with live slot 4
        ("nvfp4", 288),  # 18: pad slots 18-19 share a 4X K block with live slots 16-17
    ],
)
@requires_sm120
def test_e2e_k_padding_scales_are_ignored_sm120(combo, K, swap_ab) -> None:
    """When ceil(K / block_size) is not a multiple of 4, each token and weight row's last F8_128x4
    word holds K-padding bytes, which the SF box loads and the MMAs of the zero-filled K blocks read.
    A NaN encoding there (UE8M0 0xFF, UE4M3 0x7F) must not reach the output: it used to turn whole
    token rows (and, for a weight row, that column of every group using the expert) into NaN."""
    k_pad_byte = 0x7F if combo == "nvfp4" else 0xFF
    _run_e2e(
        E=2,
        S=384,
        N=256,
        K=K,
        offsets_list=[0, 130, 130, 300, 384],
        combo=combo,
        config_name=_SM120_BS_CFG,
        cta_group=None,
        swap_ab=swap_ab,
        k_pad_byte=k_pad_byte,
    )


@requires_sm120
def test_e2e_mxfp8_n_major_weight_sm120() -> None:
    # mxfp8 is the only combo that allows an N-major weight (the b8 transposing ldmatrix).
    _run_e2e(E=2, S=1024, N=256, K=512, offsets_list=[0, 256, 384, 512, 1024], combo="mxfp8", config_name=_SM120_BS_CFG, cta_group=None, weight_major="n")


@requires_sm120
def test_e2e_fp4_rejects_n_major_weight_sm120() -> None:
    g = _build_graph(2, 512, 256, 512, num_groups=2, combo="nvfp4", weight_major="n")
    with pytest.raises(ValueError, match="must be K-major"):
        _plan(g, config=by_name(_SM120_BS_CFG))


@requires_sm120
def test_sm120_moe_block_scale_declines_signed_negative_scale() -> None:
    """The MoE block-scale templates (normal and swap-AB) read the E4M3 token and weight scales as
    unsigned ``.ue4m3`` too, so a graph that declares signed scales is declined instead of run on
    ``|s|``; without the attribute, or on E8M0 scales (no sign bit), the graph keeps its plan."""
    from cudnn.gemm.frost.engine import FrostGemmEngine

    engine = FrostGemmEngine()
    for side in ("SFA", "SFB"):
        flagged = _build_graph(2, 512, 256, 512, num_groups=2, combo="nvfp4", negative_scale=(side == "SFA", side == "SFB"))
        match = f"is_negative_scale=True on its fp8_e4m3 scale factors '{side}'"
        with pytest.raises(NotImplementedError, match=match):
            engine.check_support(flagged)
        for swap_ab in (False, True):
            with pytest.raises(NotImplementedError, match=match):
                jit_from_cudnn_graph(flagged, config=replace(by_name(_SM120_BS_CFG), swap_ab=swap_ab))
    engine.check_support(_build_graph(2, 512, 256, 512, num_groups=2, combo="nvfp4"))
    engine.check_support(_build_graph(2, 512, 256, 512, num_groups=2, combo="mxfp4", negative_scale=(True, True)))


@requires_sm100
def test_sm100_moe_block_scale_declines_signed_negative_scale() -> None:
    """The SM100 MoE block-scale templates (normal and swap-AB) read the E4M3 token and weight scales
    as unsigned ``.ue4m3`` too, so a graph that declares signed scales is declined instead of run on
    ``|s|``; without the attribute, or on E8M0 scales (no sign bit), the graph keeps its plan."""
    from cudnn.gemm.frost.engine import FrostGemmEngine
    from cudnn.gemm.frost.sm100 import compiler as C100

    engine = FrostGemmEngine()
    for side in ("SFA", "SFB"):
        flagged = _build_graph(2, 512, 256, 512, num_groups=2, combo="nvfp4", negative_scale=(side == "SFA", side == "SFB"))
        match = f"is_negative_scale=True on its fp8_e4m3 scale factors '{side}'"
        with pytest.raises(NotImplementedError, match=match):
            engine.check_support(flagged)
        for swap_ab in (False, True):
            with pytest.raises(NotImplementedError, match=match):
                C100.jit_from_cudnn_graph(flagged, config=replace(by_name(_SM100_BS_CFG), swap_ab=swap_ab))
    engine.check_support(_build_graph(2, 512, 256, 512, num_groups=2, combo="nvfp4"))
    engine.check_support(_build_graph(2, 512, 256, 512, num_groups=2, combo="mxfp4", negative_scale=(True, True)))


@requires_sm120
@pytest.mark.parametrize("public", [False, True], ids=["jit", "knob_replay"])
@pytest.mark.parametrize("swap_ab", [False, True], ids=["fwd", "swap_ab"])
@pytest.mark.parametrize("config_name", [_SM120_BS_512x16, _SM120_BS_32x384], ids=["m512", "n384"])
def test_sm120_moe_block_scale_wide_k_major_tile_declines_before_compile(config_name, swap_ab, public, monkeypatch) -> None:
    """jit_from_cudnn_graph and a replayed FROST knob record decline such a tile
    before a kernel is rendered and compiled. Without the gate the plan built
    and its first launch aborted the process."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.gemm.frost.knobs import GemmKnobs
    from cudnn.gemm.frost.sm120 import compiler as C120

    def no_compile(src):
        raise AssertionError(f"rendered a kernel for {config_name}")

    monkeypatch.setattr(C120, "_import_kernel", no_compile)
    g = _build_graph(2, 1024, 512, 256, num_groups=4, combo="mxfp8")
    cfg = replace(by_name(config_name), swap_ab=swap_ab)
    if not public:
        with pytest.raises(NotImplementedError, match="exceeds the TMA box_dim ceiling of 256"):
            jit_from_cudnn_graph(g, config=cfg)
        return
    g.validate()
    g.build_operation_graph()
    engine_id = next(row.engine_id for row in MANIFEST if row.name == "frost_gemm")
    g.create_execution_plan(engine_id, GemmKnobs.from_config(cfg).to_public())
    g.select_plan(g.get_execution_plan_count() - 1)
    with pytest.raises(NotImplementedError, match="exceeds the TMA box_dim ceiling of 256"):
        g.check_support()
        g.build_plans()


@requires_sm120
@pytest.mark.parametrize(
    "offset_cudnn_dt,offset_torch_dt", [(cudnn.data_type.INT32, torch.int32), (cudnn.data_type.INT64, torch.int64)], ids=["int32", "int64"]
)
def test_e2e_offset_dtypes_sm120(offset_cudnn_dt, offset_torch_dt) -> None:
    _run_e2e(
        E=3,
        S=768,
        N=128,
        K=256,
        offsets_list=[0, 300, 301, 768],
        config_name=_SM120_BS_CFG,
        cta_group=None,
        offset_dt=offset_cudnn_dt,
        offset_torch_dt=offset_torch_dt,
    )


@requires_sm120
@pytest.mark.parametrize("swap_ab,call_n", [(False, 256), (True, 224)], ids=["normal", "swap_ab"])
def test_e2e_quant_scale_blob_admits_runtime_s_in_its_padding_sm120(swap_ab, call_n) -> None:
    """Block-scale twin of test_moe_grouped_matmul_fwd.py::test_moe_quant_scale_blob_admits_runtime_s_in_its_padding_sm120:
    built at S == N == 256, the F8_128x4 row-quant scale has 256 rows, which equal the kernel's
    M (the token count, or the weights' N under swap-AB). A call with fewer tokens in the same
    128-row padding runs; under swap-AB it also has fewer weight columns, in the same 4-block
    padding, which is what moves the kernel's M."""
    dev = "cuda"
    torch.manual_seed(0)
    E, N, K = 2, 256, 256
    build_s, call_s = 256, 200
    offsets_list = [0, 120, call_s]
    block_size = _COMBOS["nvfp4"][0]
    sf_k = K // block_size
    scale_shape = _quant_scale_shape(build_s, N, True)
    compiled = _plan(
        _build_graph(E, build_s, N, K, len(offsets_list) - 1, quant=True, quant_scale_reorder=True, quant_scale_dim=scale_shape),
        config=by_name(_SM120_BS_CFG),
        swap_ab=swap_ab,
    )
    assert compiled._compiled.config.swap_ab is swap_ab
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    tok_u8 = torch.randint(0, 256, (1, call_s, K // 2), dtype=torch.uint8, device=dev)
    w_u8 = torch.randint(0, 256, (E, call_n, K // 2), dtype=torch.uint8, device=dev)
    sfa_log = torch.randint(1, 4, (call_s, sf_k), device=dev).to(torch.float8_e4m3fn)
    sfb_log = torch.randint(1, 4, (E, call_n, sf_k), device=dev).to(torch.float8_e4m3fn)
    sfa_parts = [_to_blocked(sfa_log[b:e]) for b, e in zip(offsets_list, offsets_list[1:])]
    sfa_blk = _with_static_segmented_capacity(torch.cat(sfa_parts), call_s, len(offsets_list) - 1, sf_k)
    sfb_blk = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, _ceil_div(call_n, 128) * 128, _ceil_div(sf_k, 4) * 4)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)
    q = torch.empty(1, call_s, call_n, dtype=torch.float8_e4m3fn, device=dev)
    q_scale = torch.zeros(*scale_shape, dtype=torch.float8_e8m0fnu, device=dev)
    tokens, weights = tok_u8.view(torch.float4_e2m1fn_x2), w_u8.view(torch.float4_e2m1fn_x2)
    compiled(_vp_bs(compiled, tokens, weights, [q, q_scale], sfa_blk, sfb_blk, fto=offsets))
    torch.cuda.synchronize()

    tok_s = _unpack_fp4(tok_u8, lut).view(call_s, K) * sfa_log.float().repeat_interleave(block_size, 1)
    w_s = _unpack_fp4(w_u8, lut).view(E, call_n, K) * sfb_log.float().repeat_interleave(block_size, 2)
    ref = torch.zeros((call_s, call_n), dtype=torch.float32, device=dev)
    for gi, (b, e) in enumerate(zip(offsets_list, offsets_list[1:])):
        ref[b:e] = tok_s[b:e] @ w_s[gi % E].T
    q_ref, scale_ref = _block_quant_ref(ref, 32, torch.float8_e4m3fn, torch.float8_e8m0fnu)
    torch.testing.assert_close(q_scale.float(), _to_blocked(scale_ref[0]).view_as(q_scale).float(), atol=0, rtol=0)
    torch.testing.assert_close(q.float(), q_ref.float(), atol=0, rtol=0)


@pytest.mark.parametrize("combo,mode", [("nvfp4", "padded"), ("mxfp8", "zero_stride")])
@requires_sm120
def test_e2e_nonpacked_sm120(combo, mode) -> None:
    _run_nonpacked_e2e(combo, _SM120_BS_CFG, None, mode)


@requires_sm120
def test_e2e_reduction_amax_scalar_sm120() -> None:
    """The fused reduction epilogue is the shared codegen; on sm120 it rides the STG drain."""
    _run_e2e(
        E=2,
        S=1024,
        N=256,
        K=512,
        offsets_list=[0, 256, 384, 512, 1024],
        config_name=_SM120_BS_CFG,
        cta_group=None,
        reduction_mode=cudnn.reduction_mode.AMAX,
        reduction_dims=(1, 1, 1),
    )


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
@pytest.mark.parametrize("grouped", [False, True], ids=["global", "segmented"])
def test_e2e_quant_scale_k_padding_is_zeroed_sm120(grouped, swap_ab) -> None:
    """Block-scale twin of test_matmul.py::test_sm120_quant_scale_k_padding_is_zeroed
    for the feature-axis quant: N=160 has 5 scale blocks, so every routed row's
    three padding slots must come out 0 from a 0xFF buffer, in the global blob and
    in the per-group segmented one (each group starts a fresh 128-row atom)."""
    from gemm_test_utils import skip_unless_pipeline_active
    from test_moe_grouped_matmul_fwd import _f8_128x4_logical

    skip_unless_pipeline_active(by_name(_SM120_BS_CFG))  # the sm100 tree's quant chunk check declines this config before its family check
    E, S, N, K, bs = 2, 300, 160, 256, 32
    offsets_list = [0, 100, 100, 220, S]
    num_groups, sf_k, blocks = len(offsets_list) - 1, K // bs, N // bs
    cols = _ceil_div(blocks, 4) * 4
    dims = (1, segmented_row_scale_capacity_rows(S, num_groups) if grouped else _ceil_div(S, 128) * 128, cols)
    g = _build_graph(E, S, N, K, num_groups, combo="mxfp8", quant=True, quant_scale_reorder=True, quant_scale_dim=dims, quant_group_offset=grouped)
    compiled = _plan(g, config=by_name(_SM120_BS_CFG), swap_ab=swap_ab)

    # Small integers under unit E8M0 scales keep the GEMM, and so the quant reference, exact.
    torch.manual_seed(0)
    token = torch.randint(-2, 3, (1, S, K), device="cuda").float().to(torch.float8_e4m3fn)
    weight = torch.randint(-2, 3, (E, N, K), device="cuda").float().to(torch.float8_e4m3fn)
    sfa = torch.full((1, segmented_row_scale_capacity_rows(S, num_groups), sf_k), 0x7F, dtype=torch.uint8, device="cuda")
    sfb = torch.full((E, _ceil_div(N, 128) * 128, _ceil_div(sf_k, 4) * 4), 0x7F, dtype=torch.uint8, device="cuda")
    q = torch.empty(1, S, N, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.full(dims, 0xFF, dtype=torch.uint8, device="cuda")
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device="cuda")
    e8m0 = torch.float8_e8m0fnu
    compiled(_vp_bs(compiled, token, weight, [q, scale.view(e8m0)], sfa.view(e8m0), sfb.view(e8m0), fto=offsets))
    torch.cuda.synchronize()

    ref = torch.zeros((S, N), dtype=torch.float32, device="cuda")
    live, base = [], 0
    for gi, (begin, end) in enumerate(zip(offsets_list, offsets_list[1:])):
        ref[begin:end] = token[0, begin:end].float() @ weight[gi % E].float().T
        live.extend(range(base, base + end - begin) if grouped else range(begin, end))
        base += _ceil_div(end - begin, 128) * 128
    q_ref, s_ref = _block_quant_ref(ref, bs, torch.float8_e4m3fn, e8m0)
    expected = torch.zeros(S, cols, dtype=torch.uint8, device="cuda")
    expected[:, :blocks] = s_ref[0].view(torch.uint8)
    torch.testing.assert_close(_f8_128x4_logical(scale, cols)[live], expected, atol=0, rtol=0)
    torch.testing.assert_close(q.float(), q_ref.float(), atol=0, rtol=0)


@requires_sm120
@pytest.mark.parametrize("axis,relu", [(-1, False), (1, True)], ids=["row_one_gemm", "col_epilogue_op"])
def test_moe_block_scale_quant_scale_output_must_be_a_packed_blob_sm120(axis, relu) -> None:
    """F8_128x4 quant scales that are not grouped by the MoE offsets (row, and col) are
    checked like the grouped row ones: both launchers (one GEMM, and the multi-GEMM path an
    epilogue op takes) decline a binding the blob would spill out of, before any write."""
    E, S, N, K, bs = 2, 512, 256, 512, 32
    offsets_list = [0, 96, 96, 288, S]
    groups = len(offsets_list) - 1
    dims = (1, N, S // bs) if axis == 1 else (1, S, N // bs)
    graph = _build_graph(
        E, S, N, K, groups, quant=True, quant_scale_reorder=True, quant_scale_dim=dims, quant_axis=axis, epilogue_relu=relu, offset_multiple=32
    )
    compiled = _plan(graph, config=by_name(_SM120_BS_CFG))
    assert bool(compiled.chain.ops) == relu
    sf_k = K // _COMBOS["nvfp4"][0]
    token = torch.randint(0, 256, (1, S, K // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
    weight = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2)
    sfa_log = torch.randint(1, 4, (S, sf_k), device="cuda").to(torch.float8_e4m3fn)
    sfb_log = torch.randint(1, 4, (E, N, sf_k), device="cuda").to(torch.float8_e4m3fn)
    sfa_live = torch.cat([_to_blocked(sfa_log[b:e]) for b, e in zip(offsets_list, offsets_list[1:]) if e > b])
    sfa = _with_static_segmented_capacity(sfa_live, S, groups, sf_k)
    sfb = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, N, sf_k)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device="cuda")
    out = torch.empty(1, S, N, dtype=torch.float8_e4m3fn, device="cuda")
    _assert_quant_scale_blob_guard(
        lambda view: compiled(_vp_bs(compiled, token, weight, [out, view], sfa, sfb, fto=offsets)), dims, torch.float8_e8m0fnu, others=[out.view(torch.uint8)]
    )


@requires_sm120
def test_e2e_auto_config_sm120() -> None:
    """The engine's auto path on an SM 12.x part: preferred_pipeline lands on the
    sm120 MoE block-scale template and select_config hands it a legal geometry."""
    from cudnn.gemm.frost.graph_analyzer import build_gemm_plan

    dev = "cuda"
    torch.manual_seed(0)
    E, S, N, K = 2, 1024, 256, 512
    offsets_list = [0, 256, 384, 512, S]
    block_size = _COMBOS["nvfp4"][0]
    sf_k = K // block_size
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    tok_u8 = torch.randint(0, 256, (1, S, K // 2), dtype=torch.uint8, device=dev)
    w_u8 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    sfa_log = torch.randint(1, 4, (S, sf_k), device=dev).to(torch.float8_e4m3fn)
    sfb_log = torch.randint(1, 4, (E, N, sf_k), device=dev).to(torch.float8_e4m3fn)

    compiled = build_gemm_plan(_build_graph(E, S, N, K, num_groups=len(offsets_list) - 1))
    assert compiled.config.pipeline == "sm120", compiled.config.name

    sfa_parts = [_to_blocked(sfa_log[offsets_list[gi] : offsets_list[gi + 1]]) for gi in range(len(offsets_list) - 1)]
    sfa_blk = _with_static_segmented_capacity(torch.cat(sfa_parts), S, len(offsets_list) - 1, sf_k)
    sfb_blk = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, sf_k, N)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=dev)
    output = torch.zeros(1, S, N, dtype=torch.bfloat16, device=dev)
    compiled(_vp_bs(compiled, tok_u8.view(torch.float4_e2m1fn_x2), w_u8.view(torch.float4_e2m1fn_x2), output, sfa_blk, sfb_blk, fto=offsets))
    torch.cuda.synchronize()

    tok_s = _unpack_fp4(tok_u8, lut).view(S, K) * sfa_log.float().repeat_interleave(block_size, 1)
    w_s = _unpack_fp4(w_u8, lut).view(E, N, K) * sfb_log.float().repeat_interleave(block_size, 2)
    ref = torch.zeros((S, N), dtype=torch.float32, device=dev)
    for gi in range(len(offsets_list) - 1):
        b = offsets_list[gi]
        e = offsets_list[gi + 1]
        if b != e:
            ref[b:e] = tok_s[b:e] @ w_s[gi % E].T
    torch.testing.assert_close(output[0], ref.to(torch.bfloat16), atol=1e-1, rtol=1e-2)


def _check_moe_mxfp8_partial_scale_block_graph_is_declined(config_name, mode, swap_ab):
    """MXFP8 scales whole 32-element K blocks, but the token's 16-byte TMA rule only needs
    K % 16. Both orientations size the F8_128x4 scale-factor views from floor(K / 32) scales per
    row, so at K = 144 the last K tile read zero-filled scales and every 128-row SF block past the
    first read another block's (audit finding B01: 53917 of 65536 outputs wrong). GATHER, whose
    linear token SF holds ceil(K / 32) scales, was declined for naming a floor(K / 32) SF shape."""
    if mode == "gather":
        g = _build_graph(2, 137, 128, 144, 4, combo="mxfp8", gather_rows=259, scale_k=_ceil_div(144, 32))
    else:
        g = _build_graph(2, 256, 256, 144, 2, combo="mxfp8")
    with pytest.raises(NotImplementedError, match="not a multiple of the scale block size 32"):
        _plan(g, config=by_name(config_name), swap_ab=swap_ab)


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
@pytest.mark.parametrize("mode", ["none", "gather"])
def test_sm120_moe_mxfp8_partial_scale_block_graph_is_declined(mode, swap_ab) -> None:
    _check_moe_mxfp8_partial_scale_block_graph_is_declined(_SM120_BS_CFG, mode, swap_ab)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
@pytest.mark.parametrize("mode", ["none", "gather"])
def test_sm100_moe_mxfp8_partial_scale_block_graph_is_declined(mode, swap_ab) -> None:
    _check_moe_mxfp8_partial_scale_block_graph_is_declined(_SM100_BS_CFG, mode, swap_ab)


def _check_moe_mxfp8_partial_scale_block_call_is_refused(config_name, swap_ab, monkeypatch):
    """The kernel binds K per call: a plan built at a whole-block K refuses a call whose K ends
    inside a scale block before it launches or writes anything, and still serves a K tail of whole
    blocks."""
    E, S, N = 2, 256, 256
    offsets_list = [0, 128, S]
    compiled = _plan(_build_graph(E, S, N, 160, 2, combo="mxfp8"), config=by_name(config_name), swap_ab=swap_ab)
    launches, launch = [], compiled._compiled._launchable

    def recorded_launch(*args, **kwargs):
        launches.append(args)
        return launch(*args, **kwargs)

    monkeypatch.setattr(compiled._compiled, "_launchable", recorded_launch)
    torch.manual_seed(0)

    def call(K):
        n_sc = _ceil_div(K, 32)  # a partial last block would carry a scale of its own
        sf_cols = _ceil_div(n_sc, 4) * 4
        tok = (torch.randn(1, S, K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        w = (torch.randn(E, N, K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        sfa, sfb = _rand_e8m0((S, n_sc), "cuda"), _rand_e8m0((E, N, n_sc), "cuda")
        groups = list(zip(offsets_list, offsets_list[1:]))
        sfa_live = torch.cat([_to_blocked(sfa[b:e]).view(torch.uint8) for b, e in groups]).view(sfa.dtype)
        sfa_blk = _with_static_segmented_capacity(sfa_live, S, len(groups), sf_cols)
        sfb_blk = torch.cat([_to_blocked(sfb[e]) for e in range(E)]).view(E, _ceil_div(N, 128) * 128, sf_cols)
        out = torch.full((1, S, N), 7.0, dtype=torch.bfloat16, device="cuda")
        fto = torch.tensor(offsets_list, dtype=torch.int32, device="cuda")
        tok_s = tok[0].float() * sfa.float().repeat_interleave(32, 1)[:, :K]
        w_s = w.float() * sfb.float().repeat_interleave(32, 2)[:, :, :K]
        ref = torch.cat([tok_s[b:e] @ w_s[gi % E].T for gi, (b, e) in enumerate(groups)])
        return _vp_bs(compiled, tok, w, out, sfa_blk, sfb_blk, fto=fto), out, ref.to(torch.bfloat16)

    vp, out, ref = call(160)  # 1.25 K tiles, whole scale blocks
    compiled(vp)
    torch.cuda.synchronize()
    torch.testing.assert_close(out[0], ref, atol=2e-1, rtol=2e-2)
    assert len(launches) == 1

    vp, out, _ = call(144)
    with pytest.raises(ValueError, match="not a multiple of the scale block size 32"):
        compiled(vp)
    torch.cuda.synchronize()
    assert len(launches) == 1
    assert torch.all(out == 7.0)


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
def test_sm120_moe_mxfp8_partial_scale_block_call_is_refused(swap_ab, monkeypatch) -> None:
    _check_moe_mxfp8_partial_scale_block_call_is_refused(_SM120_BS_CFG, swap_ab, monkeypatch)


@requires_sm100
@pytest.mark.parametrize("swap_ab", [False, True], ids=["normal", "swap_ab"])
def test_sm100_moe_mxfp8_partial_scale_block_call_is_refused(swap_ab, monkeypatch) -> None:
    _check_moe_mxfp8_partial_scale_block_call_is_refused(_SM100_BS_CFG, swap_ab, monkeypatch)


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
def test_moe_block_scale_offsets_outside_the_contract_stay_in_bounds_sm120(swap_ab) -> None:
    """first_token_offset is device data the host never checks. A table that breaks the
    contract (a boundary past S, or below zero) is clamped into the S routed rows: rows
    it no longer covers keep their contents, and nothing is stored outside the output."""
    dev = "cuda"
    E, S, N, K, guard, sentinel = 2, 256, 256, 256, 128, 123.0
    sf_k = K // 32
    plan = _plan(_build_graph(E, S, N, K, 2, "mxfp8"), config=by_name(_SM120_BS_CFG), swap_ab=swap_ab)
    torch.manual_seed(0)
    tok = (torch.randn(1, S, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    w = (torch.randn(E, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    sfa_log = _rand_e8m0((S, sf_k), dev)
    sfb_log = _rand_e8m0((E, N, sf_k), dev)
    # Every clamped group below starts on a 128-row block, so one blocked SFA serves all the tables.
    sfa = _with_static_segmented_capacity(_to_blocked(sfa_log), S, 2, sf_k)
    sfb = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, sf_k, N)
    tok_s = tok.float().view(S, K) * sfa_log.float().repeat_interleave(32, 1)
    w_s = w.float() * sfb_log.float().repeat_interleave(32, 2)
    # The exactly shaped [1, S, N] output between two guard regions.
    backing = torch.empty(guard + S + guard, N, dtype=torch.bfloat16, device=dev)
    out = backing[guard : guard + S].unsqueeze(0)
    # Each table with the rows every group computes once it is clamped into [0, S].
    for table, rows in (
        ([0, 128, 256], [(0, 128), (128, 256)]),
        ([0, 128, 384], [(0, 128), (128, 256)]),
        ([0, -64, 128], [(0, 0), (0, 128)]),
    ):
        backing.fill_(sentinel)
        plan(_vp_bs(plan, tok, w, out, sfa, sfb, fto=torch.tensor(table, dtype=torch.int32, device=dev)))
        torch.cuda.synchronize()
        assert torch.all(backing[:guard] == sentinel) and torch.all(backing[guard + S :] == sentinel), f"offsets {table} stored outside the output"
        expected = torch.full((S, N), sentinel, dtype=torch.float32, device=dev)
        for group, (begin, end) in enumerate(rows):
            expected[begin:end] = tok_s[begin:end] @ w_s[group % E].T
        torch.testing.assert_close(out[0], expected.to(torch.bfloat16), atol=2e-1, rtol=2e-2)


@requires_sm120
@pytest.mark.parametrize("swap_ab", [False, True], ids=["token_by_weight", "weight_by_token"])
def test_moe_block_scale_bad_offsets_keep_segmented_scales_in_bounds_sm120(swap_ab) -> None:
    """A grouped row-quantized scale output addresses each group's 128-row segment through
    the scheduler's SF block prefix, so a bad first_token_offset table must not push that
    prefix past the segmented capacity: neither a boundary past S nor a decreasing table,
    whose clamped groups overlap, stores past the quantized or the scale output."""
    dev = "cuda"
    E = G = 5
    S, N, K, bs = 512, 256, 256, 32
    scale_dim = (1, segmented_row_scale_capacity_rows(S, G), _ceil_div(N // bs, 4) * 4)
    graph = _build_graph(
        E, S, N, K, G, "mxfp8", quant=True, quant_scale_reorder=True, quant_scale_dim=scale_dim, quant_block_size=bs, quant_axis=-1, quant_group_offset=True
    )
    plan = _plan(graph, config=by_name(_SM120_BS_CFG), swap_ab=swap_ab)
    torch.manual_seed(0)
    tok = (torch.randn(1, S, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    w = (torch.randn(E, N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    sfa = _with_static_segmented_capacity(_to_blocked(_rand_e8m0((S, K // 32), dev)), S, G, K // 32)
    sfb_log = _rand_e8m0((E, N, K // 32), dev)
    sfb = torch.cat([_to_blocked(sfb_log[e]) for e in range(E)]).view(E, K // 32, N)
    # Exactly sized outputs, each followed by a guard as large as the stores past it that the
    # unclamped tables below would make.
    scale_bytes = math.prod(scale_dim)
    q_store = torch.empty((2 * S, N), dtype=torch.uint8, device=dev)
    scale_store = torch.empty(scale_bytes + 8192, dtype=torch.uint8, device=dev)
    q = q_store[:S].view(torch.float8_e4m3fn).unsqueeze(0)
    scale = scale_store[:scale_bytes].view(scale_dim).view(torch.float8_e8m0fnu)
    for table in (
        [0, 100, 200, 300, 400, S],  # in contract
        [0, 1, 2, 3, 4, 2 * S],  # the last group runs S rows past the output
        [0, S, 0, S, 0, S],  # clamped, groups 0, 2 and 4 all cover [0, S)
    ):
        q_store.fill_(0x5A)
        scale_store.fill_(0x7B)
        plan(_vp_bs(plan, tok, w, [q, scale], sfa, sfb, fto=torch.tensor(table, dtype=torch.int32, device=dev)))
        torch.cuda.synchronize()
        assert torch.all(q_store[S:] == 0x5A), f"offsets {table} stored past the quantized output"
        assert torch.all(scale_store[scale_bytes:] == 0x7B), f"offsets {table} stored past the {scale_bytes}-byte segmented scale output"
