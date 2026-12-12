# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical FC1 storage through the existing fused RHT/NVFP4 epilogue."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden
from gemm.cutedsl.test_grouped_gemm_glu_branch_layout import (
    make_problem,
    pack_scales,
    unpack_fp4,
    canonicalize_c,
    snapshot_inputs,
    select_experts,
    decode_scales,
)
from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant import (
    _rht_ref,
    _check_nvfp4_output,
    _check_colwise_rht,
    _swizzled_sf_to_flat,
)


@pytest.fixture(autouse=True)
def require_canonical_glu_device(request):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Canonical RHT quant requires SM100/103/107")
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if torch.cuda.get_device_capability() == (10, 7) and params.get("tile_m") == 128:
        pytest.skip("Canonical RHT quant on SM107 requires the 256-row two-CTA tile")


def sf_view(sf):
    e, rows, cols = sf.shape
    return pack_scales(sf).view(e, (rows + 127) // 128, (cols + 3) // 4, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)


def kwargs_for(problem, mode, discrete=False, layout="gate_then_up", tile_m=None, norm_const=16.0, d_dtype=None):
    options, b, sb, sa, counts = problem
    m, k = options["a_tensor"].shape
    n, e = b.shape[1], b.shape[0]
    bias = options["bias_tensor"]
    if layout == "interleaved_32":
        order = torch.arange(n, device=b.device).view(2, n // 64, 32).permute(1, 0, 2).reshape(-1)
        b = b.view(torch.uint8).index_select(1, order).view(b.dtype)
        sb = sb.view(torch.uint8).index_select(1, order).view(sb.dtype)
        if bias is not None:
            bias = bias.t().index_select(1, order).t()
    sfb = sf_view(sb)
    kwargs = dict(
        a_tensor=options["a_tensor"].as_strided((m, k, 1), (k, 1, m * k)),
        sfa_tensor=sf_view(sa),
        padded_offsets=options["padded_offsets"],
        alpha_tensor=options["alpha_tensor"],
        prob_tensor=options["prob_tensor"].as_strided((m, 1, 1), (1, m, m)),
        bias_tensor=bias,
        c_dtype=torch.bfloat16,
        d_dtype=d_dtype if d_dtype is not None else torch.bfloat16 if mode == "row_bf16" else torch.float4_e2m1fn_x2,
        rht_rowwise_dtype=torch.bfloat16 if mode == "row_bf16" else torch.float4_e2m1fn_x2 if mode == "row_fp4" else None,
        rht_colwise_dtype=torch.float4_e2m1fn_x2 if mode == "col_fp4" else None,
        norm_const=norm_const,
        rht_norm_const=norm_const,
        glu_layout=layout,
        use_dynamic_sched=True,
        sf_fp8_dtype_override=options.get("sf_fp8_dtype_override"),
    )
    if tile_m is not None:
        kwargs.update(mma_tiler_mn=(tile_m, 256), cluster_shape_mn=(2, 1) if tile_m == 256 else (1, 1))
    if discrete:
        kwargs.update(
            b_ptrs=torch.tensor([x.data_ptr() for x in b], dtype=torch.int64, device=b.device),
            sfb_ptrs=torch.tensor([sfb.data_ptr() + i * sfb.numel() // e for i in range(e)], dtype=torch.int64, device=b.device),
            n=n,
            b_dtype=b.dtype,
        )
    else:
        kwargs.update(b_tensor=b.permute(1, 2, 0), sfb_tensor=sfb)
    return kwargs, (b, sfb)


def run(problem, mode, discrete=False, layout="gate_then_up", tile_m=None, norm_const=16.0, d_dtype=None):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100

    kwargs, owners = kwargs_for(problem, mode, discrete, layout, tile_m, norm_const, d_dtype)
    out = grouped_gemm_glu_hadamard_quant_wrapper_sm100(**kwargs)
    torch.cuda.synchronize()
    return out


def live_bits(out):
    return {key: value.view(torch.uint8) if value.dtype == torch.float4_e2m1fn_x2 else value for key, value in out.items() if value is not None}


def check_reference(problem, out, mode, norm_const=16.0, stagewise_bf16_rht=False):
    options, b, sb, sa, counts = problem
    f = b.shape[1] // 2
    k = options["a_tensor"].shape[1] * 2
    a_deq = unpack_fp4(options["a_tensor"]) * decode_scales(sa[0], options).repeat_interleave(16, dim=1)[:, :k]
    b_deq = unpack_fp4(b) * decode_scales(sb, options).repeat_interleave(16, dim=2)[:, :, :k]
    ref_d = torch.empty((a_deq.shape[0], f), device=b.device)
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        pre = a_deq[start:end].double() @ b_deq[expert].double().t()
        pre = pre * options["alpha_tensor"][expert].double()
        if options["bias_tensor"] is not None:
            pre += options["bias_tensor"][:, expert].double()
        torch.testing.assert_close(out["c_tensor"][start:end, :, 0].float(), pre.float(), atol=0.005, rtol=0.01)
        ref_d[start:end] = (torch.nn.functional.silu(pre[:, :f]) * pre[:, f:] * options["prob_tensor"][start:end, None]).float()
        start = end
    if out["d_tensor"].dtype == torch.bfloat16:
        torch.testing.assert_close(out["d_tensor"][:, :, 0].float(), ref_d, atol=0.005, rtol=0.015)
        assert out["sfd_tensor"] is None
    else:
        _check_nvfp4_output(unpack_fp4(out["d_tensor"][:, :, 0]), decode_scales(out["sfd_tensor"], options), ref_d, norm_const, "D")
    if mode == "none":
        assert all(out[name] is None for name in ("rht_rowwise_tensor", "sfrht_rowwise_tensor", "rht_colwise_tensor", "sfrht_colwise_tensor"))
        return
    rht = _rht_ref(ref_d.unsqueeze(-1), rowwise=mode != "col_fp4")
    if mode == "row_bf16":
        if stagewise_bf16_rht:
            # D passed the independent GEMM/SwiGLU oracle. Long-K BF16
            # rounding can change a cancelling H16 sum, so isolate this stage.
            assert out["d_tensor"].dtype == torch.bfloat16
            rht = _rht_ref(out["d_tensor"], rowwise=True)
        torch.testing.assert_close(out["rht_rowwise_tensor"][:, :, 0].float(), rht.float(), atol=0.01, rtol=0.03)
        assert out["sfrht_rowwise_tensor"] is None
    elif mode == "row_fp4":
        _check_nvfp4_output(
            unpack_fp4(out["rht_rowwise_tensor"][:, :, 0]), decode_scales(out["sfrht_rowwise_tensor"], options), rht.float(), norm_const, "RHT rowwise"
        )
    else:
        _check_colwise_rht({"aligned_group_m_list": counts}, out, rht.cpu(), norm_const, options.get("sf_fp8_dtype_override"))


@pytest.mark.parametrize("mode", ["row_bf16", "row_fp4", "col_fp4"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("f", [128, 1024])
@pytest.mark.parametrize("precision", ["nvfp4", "nvfp4_ue5m3"])
@pytest.mark.parametrize("tile_m", [None, 128], ids=["default-2cta", "explicit-1cta"])
@pytest.mark.L0
def test_canonical_rht_quant_reference_legacy_replay(mode, discrete, f, tile_m, precision):
    problem = make_problem(f=f, precision=precision)
    original = snapshot_inputs(problem)
    old = run(problem, mode, discrete, "interleaved_32")
    old["c_tensor"] = canonicalize_c(old["c_tensor"][:, :, 0]).unsqueeze(-1)
    out = run(problem, mode, discrete, tile_m=tile_m)
    assert_bitwise(live_bits(out), live_bits(old), "legacy32")
    check_reference(problem, out, mode)
    expected = {name: value.clone() for name, value in live_bits(out).items()}
    noise_stream = torch.cuda.Stream()
    noise = torch.ones(1024 * 1024, device="cuda")
    noise_stream.wait_stream(torch.cuda.current_stream())
    for _ in range(3):
        with torch.cuda.stream(noise_stream):
            noise.mul_(1.001).add_(0.001)
        fresh = make_problem(f=f, precision=precision)
        assert_bitwise(live_bits(run(fresh, mode, discrete, tile_m=tile_m)), expected, "fresh allocation / noise replay")
    torch.cuda.current_stream().wait_stream(noise_stream)
    assert_bitwise(snapshot_inputs(problem), original, "inputs preserved")


@pytest.mark.parametrize("mode", ["row_bf16", "row_fp4", "col_fp4"])
@pytest.mark.parametrize("precision", ["nvfp4", "nvfp4_ue5m3"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("tile_m", [None, 128], ids=["default-2cta", "explicit-1cta"])
@pytest.mark.L0
def test_canonical_rht_quant_graph_changed_weights_scales(mode, discrete, tile_m, precision):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

    problem = make_problem(f=128, precision=precision)
    kwargs, owners = kwargs_for(problem, mode, discrete, tile_m=tile_m)
    call(**kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = call(**kwargs)
        for value in (kwargs["a_tensor"], kwargs["sfa_tensor"], *owners):
            value.view(torch.uint8).bitwise_xor_(1)
            expected = {name: tensor.clone() for name, tensor in live_bits(call(**kwargs)).items()}
            graph.replay()
            torch.cuda.synchronize()
            assert_bitwise(live_bits(captured), expected, "changed input payload or scale")
    finally:
        graph.reset()


def expert_outputs(out, start, count, f):
    selected = {}
    for key, value in out.items():
        if value is None:
            continue
        if key == "rht_colwise_tensor":
            selected[key] = value.view(torch.uint8)[start * f // 2 : (start + count) * f // 2]
        elif key == "sfrht_colwise_tensor":
            selected[key] = value[start * f // 16 : (start + count) * f // 16]
        elif key in ("sfd_tensor", "sfrht_rowwise_tensor"):
            selected[key] = _swizzled_sf_to_flat(value, out["c_tensor"].shape[0], f)[start : start + count]
        else:
            selected[key] = (value.view(torch.uint8) if value.dtype == torch.float4_e2m1fn_x2 else value)[start : start + count]
    return selected


@pytest.mark.parametrize("mode", ["row_bf16", "row_fp4", "col_fp4"])
@pytest.mark.parametrize("precision", ["nvfp4", "nvfp4_ue5m3"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("tile_m", [None, 128], ids=["default-2cta", "explicit-1cta"])
@pytest.mark.L0
def test_canonical_rht_quant_batch_invariance(mode, discrete, tile_m, precision):
    problem = make_problem(f=128, counts=(256, 0, 512, 256), precision=precision)
    target = select_experts(problem, (0,))
    expected = expert_outputs(run(target, mode, discrete, tile_m=tile_m), 0, 256, 128)
    for selected in ((0, 1, 2, 3), (3, 0, 1, 2), (0, 0, 2), (0, 3)):
        packed = select_experts(problem, selected)
        out = run(packed, mode, discrete, tile_m=tile_m)
        start = 0
        for index, count in zip(selected, packed[-1]):
            if index == 0:
                assert_bitwise(expert_outputs(out, start, count, 128), expected, str(selected))
            start += count
    changed = select_experts(problem, (0, 1, 2, 3))
    changed[1][1:].view(torch.uint8).zero_()
    changed[0]["a_tensor"][256:].view(torch.uint8).zero_()
    assert_bitwise(expert_outputs(run(changed, mode, discrete, tile_m=tile_m), 0, 256, 128), expected, "changed neighbors")


@pytest.mark.parametrize("option", ["layout", "tile", "cluster", "branch", "activation"])
@pytest.mark.L0
def test_canonical_rht_quant_rejects_unsupported(option):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

    kwargs, owners = kwargs_for(make_problem(f=128, precision="nvfp4"), "row_fp4")
    if option == "layout":
        kwargs["glu_layout"] = "invalid"
    elif option == "tile":
        kwargs["mma_tiler_mn"], kwargs["cluster_shape_mn"] = (128, 128), (1, 1)
    elif option == "cluster":
        kwargs["cluster_shape_mn"] = (4, 1)
    elif option == "branch":
        kwargs["b_tensor"] = kwargs["b_tensor"][:128]
    else:
        kwargs["act_func"] = "geglu"
    with pytest.raises(ValueError, match="glu_layout|gate_then_up"):
        call(**kwargs)


@pytest.mark.parametrize("layout", ["interleaved_32", "gate_then_up"])
@pytest.mark.parametrize("f,discrete", [(128, False), (1024, True)])
@pytest.mark.L0
def test_rht_quant_mma_scales_reference_replay_graph(layout, f, discrete):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

    problem = make_problem(f=f, precision="nvfp4")
    original = snapshot_inputs(problem)
    out = run(problem, "col_fp4", discrete, layout)
    expected = {name: value.clone() for name, value in live_bits(out).items()}
    canonical = dict(out)
    if layout == "interleaved_32":
        canonical["c_tensor"] = canonicalize_c(out["c_tensor"][:, :, 0]).unsqueeze(-1)
    check_reference(problem, canonical, "col_fp4")
    noise_stream = torch.cuda.Stream()
    noise = torch.ones(1024 * 1024, device="cuda")
    noise_stream.wait_stream(torch.cuda.current_stream())
    for _ in range(3):
        with torch.cuda.stream(noise_stream):
            noise.mul_(1.001).add_(0.001)
        fresh = make_problem(f=f, precision="nvfp4")
        assert_bitwise(live_bits(run(fresh, "col_fp4", discrete, layout)), expected, "MMA fresh/noise replay")
    torch.cuda.current_stream().wait_stream(noise_stream)
    assert_bitwise(snapshot_inputs(problem), original, "MMA inputs preserved")
    kwargs, owners = kwargs_for(problem, "col_fp4", discrete, layout)
    call(**kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = call(**kwargs)
        owners[0].view(torch.uint8).bitwise_xor_(1)
        owners[1].view(torch.uint8).bitwise_xor_(1)
        expected = {name: value.clone() for name, value in live_bits(call(**kwargs)).items()}
        graph.replay()
        torch.cuda.synchronize()
        assert_bitwise(live_bits(captured), expected, "MMA graph changed weights and scales")
    finally:
        graph.reset()


@pytest.mark.parametrize("layout", ["interleaved_32", "gate_then_up"])
@pytest.mark.L0
def test_rht_quant_mma_scales_batch_invariance(layout):
    problem = make_problem(f=128, counts=(256, 512, 256), precision="nvfp4")
    target = select_experts(problem, (0,))
    expected = expert_outputs(run(target, "col_fp4", layout=layout), 0, 256, 128)
    for selected in ((0, 1, 2), (2, 0, 1), (0, 0, 2), (0, 2)):
        packed = select_experts(problem, selected)
        out = run(packed, "col_fp4", layout=layout)
        start = 0
        for index, count in zip(selected, packed[-1]):
            if index == 0:
                assert_bitwise(expert_outputs(out, start, count, 128), expected, str(selected))
            start += count
    changed = select_experts(problem, (0, 1, 2))
    changed[1][1:].view(torch.uint8).zero_()
    changed[0]["a_tensor"][256:].view(torch.uint8).zero_()
    assert_bitwise(expert_outputs(run(changed, "col_fp4", layout=layout), 0, 256, 128), expected, "MMA changed neighbors")


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.L0
def test_canonical_rht_quant_default_and_advertised_geometry(discrete, monkeypatch):
    import importlib

    api_module = importlib.import_module("cudnn.gemm.cutedsl.grouped.glu_hadamard_quant.api")
    api_type = api_module.GroupedGemmGluHadamardQuantSm100
    cache = {}
    monkeypatch.setattr(api_module, "_cache_of_GroupedGemmGluHadamardQuantSm100Objects", cache)
    kwargs, owners = kwargs_for(make_problem(f=128, precision="nvfp4"), "col_fp4", discrete)
    assert "mma_tiler_mn" not in kwargs and "cluster_shape_mn" not in kwargs
    expected = {name: value.clone() for name, value in live_bits(api_module.grouped_gemm_glu_hadamard_quant_wrapper_sm100(**kwargs)).items()}
    default_api = next(iter(cache.values()))
    assert default_api.use_2cta_instrs, "Canonical default must use the two-CTA implementation"
    configs = api_type.supports_gate_then_up_launch_configs_by_arch[torch.cuda.get_device_capability()]
    assert (default_api.mma_tiler_mn, default_api.cluster_shape_mn) in configs
    for tile, cluster in configs:
        actual = api_module.grouped_gemm_glu_hadamard_quant_wrapper_sm100(**dict(kwargs, mma_tiler_mn=tile, cluster_shape_mn=cluster))
        torch.cuda.synchronize()
        assert_bitwise(live_bits(actual), expected, "advertised canonical geometry")


@pytest.mark.parametrize("f,k,counts", [(128, 576, (256, 0, 768)), (384, 1088, (512, 256, 0, 768))])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("mode", ["row_fp4", "col_fp4"])
@pytest.mark.L0
def test_canonical_rht_quant_k_tail(f, k, counts, discrete, mode):
    # Input K ends one 64-value SF atom beyond a full mainloop tile; the
    # declared expert lengths remain aligned to this API's 256-token contract.
    problem = make_problem(f=f, k=k, counts=counts, precision="nvfp4")
    original = snapshot_inputs(problem)
    expected = run(problem, mode, discrete, "interleaved_32")
    expected["c_tensor"] = canonicalize_c(expected["c_tensor"][:, :, 0]).unsqueeze(-1)
    actual = run(problem, mode, discrete)
    check_reference(problem, actual, mode)
    assert_bitwise(live_bits(actual), live_bits(expected), "partial K tile")
    if torch.cuda.get_device_capability() in ((10, 0), (10, 3)):
        assert_bitwise(live_bits(run(problem, mode, discrete, tile_m=128)), live_bits(actual), "one/two CTA partial K tile")
    assert_bitwise(snapshot_inputs(problem), original, "tail inputs preserved")


@pytest.mark.parametrize("mode", ["row_bf16", "row_fp4", "col_fp4"])
@pytest.mark.L0
def test_canonical_rht_quant_small_golden(mode):
    problem = make_problem(f=128, counts=(256, 0, 256), precision="nvfp4")
    actual = run(problem, mode)
    check_reference(problem, actual, mode)
    expected = {name: value.clone() for name, value in live_bits(actual).items()}
    assert_bitwise(live_bits(run(problem, mode)), expected, "golden replay")
    assert_golden("grouped_glu_hadamard_quant_gate_then_up_2cta_" + mode, snapshot_inputs(problem), expected)


@pytest.mark.parametrize("mode,discrete", [("row_bf16", False), ("row_fp4", False), ("col_fp4", True)])
@pytest.mark.L0
def test_canonical_rht_quant_sfb_warm_stress(monkeypatch, mode, discrete):
    """Warm stress of the canonical GLU + RHT + quant kernel over its refilled input/SFB ring and epilogue buffers.

    Any differing byte fails. The warm-stress calibration control (the unsafe twin ring of ``stress_validation``) is not
    launched in this suite, so by ``assert_warm_stress``'s rule a clean run reports a skip (a coverage gap), not a pass."""
    import cutlass
    from warm_stress import StressCase, Validation, assert_warm_stress
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

    monkeypatch.delenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", raising=False)
    # K=4096 refills the input/SFB ring; the output grid also spans persistent
    # tiles and refills the ACT/RHT epilogue buffers within one launch.
    problem = make_problem(f=1024, k=4096, counts=(1024, 0, 2048), precision="nvfp4")
    kwargs, owners = kwargs_for(problem, mode, discrete, norm_const=1.0)
    actual = call(**kwargs)
    check_reference(problem, actual, mode, norm_const=1.0, stagewise_bf16_rht=mode == "row_bf16")
    legacy = run(problem, mode, discrete, "interleaved_32", norm_const=1.0)
    legacy["c_tensor"] = canonicalize_c(legacy["c_tensor"][:, :, 0]).unsqueeze(-1)
    assert_bitwise(live_bits(actual), live_bits(legacy), "warm-shape legacy32")
    if torch.cuda.get_device_capability() in ((10, 0), (10, 3)):
        single_cta = run(problem, mode, discrete, tile_m=128, norm_const=1.0)
        assert_bitwise(live_bits(actual), live_bits(single_cta), "warm-shape one/two CTA")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = call(**kwargs)
        outputs = {}
        for name, value in live_bits(captured).items():
            # The logical six-dimensional SF view is not contiguous; expose
            # its physical storage without allocating or dropping scale bytes.
            physical = value.permute(5, 2, 4, 0, 1, 3) if value.ndim == 6 else value
            assert physical.is_contiguous() and physical.data_ptr() == value.data_ptr()
            outputs[name] = physical.view(-1)
        clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
        assert_warm_stress(
            StressCase(
                f"canonical GLU/RHT quant {mode} discrete={discrete} M=[1024,0,2048] N=2048 K=4096",
                launch=graph.replay,
                outputs=outputs,
                thread_blocks=2 * clusters,
                refills_per_launch=1,
            ),
            validation=Validation(False, "the calibration control is not run in this suite"),
        )
    finally:
        graph.reset()


def check_interleave128_modes(d_dtype, mode, discrete, f, k, tile_m=None, bias=True, prob=True, capture=False):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

    problem = make_problem(f=f, k=k, counts=(256, 0, 768), precision="nvfp4")
    if not bias:
        problem[0]["bias_tensor"] = None
    if not prob:
        problem[0]["prob_tensor"].fill_(1.0)
    original = snapshot_inputs(problem)
    actual = run(problem, mode, discrete, tile_m=tile_m, d_dtype=d_dtype)
    check_reference(problem, actual, mode)
    legacy = run(problem, mode, discrete, layout="interleaved_32", d_dtype=d_dtype)
    legacy["c_tensor"] = canonicalize_c(legacy["c_tensor"][:, :, 0]).unsqueeze(-1)
    assert_bitwise(live_bits(actual), live_bits(legacy), "D/RHT mode legacy32")
    expected = {name: tensor.clone() for name, tensor in live_bits(actual).items()}
    assert_bitwise(live_bits(run(problem, mode, discrete, tile_m=tile_m, d_dtype=d_dtype)), expected, "D/RHT mode replay")
    assert_bitwise(snapshot_inputs(problem), original, "D/RHT mode input bytes")
    if capture:
        kwargs, owners = kwargs_for(problem, mode, discrete, tile_m=tile_m, d_dtype=d_dtype)
        call(**kwargs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                captured = call(**kwargs)
            for tensor in (kwargs["a_tensor"], kwargs["sfa_tensor"], *owners):
                tensor.view(torch.uint8).bitwise_xor_(1)
                changed = call(**kwargs)
                expected = {name: value.clone() for name, value in live_bits(changed).items()}
                graph.replay()
                torch.cuda.synchronize()
                assert_bitwise(live_bits(captured), expected, "D/RHT mode changed graph inputs")
        finally:
            graph.reset()


@pytest.mark.L0
@pytest.mark.parametrize("mode", ["none", "row_bf16", "row_fp4", "col_fp4"])
@pytest.mark.parametrize("d_dtype,discrete", [(torch.bfloat16, False), (torch.float4_e2m1fn_x2, True)], ids=["D-bf16-dense", "D-nvfp4-discrete"])
def test_canonical_rht_quant_interleave128_output_modes(d_dtype, discrete, mode):
    # F=384 crosses N tiles while retaining the supported F % 128 contract.
    check_interleave128_modes(d_dtype, mode, discrete, f=384, k=544, capture=True)


@pytest.mark.L1
@pytest.mark.parametrize("mode", ["none", "row_bf16", "row_fp4", "col_fp4"])
@pytest.mark.parametrize("d_dtype", [torch.bfloat16, torch.float4_e2m1fn_x2], ids=["D-bf16", "D-nvfp4"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("tile_m", [128, 256], ids=["1cta", "2cta"])
@pytest.mark.parametrize("f,k,bias,prob", [(128, 544, False, False), (256, 576, True, False), (384, 1056, False, True)])
def test_canonical_rht_quant_interleave128_feature_matrix(d_dtype, mode, discrete, tile_m, f, k, bias, prob):
    check_interleave128_modes(d_dtype, mode, discrete, f, k, tile_m, bias, prob)
