# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for Unified Grouped GEMM GLU Forward Kernel (SM100+)

Tests the GroupedGemmGluSm100 API which supports both dense (contiguous)
and discrete weight modes, with SwiGLU and GeGLU activations.
"""

import torch
import pytest
import cudnn
from test_utils import bitwise_bits, torch_fork_set_rng
from core.cutedsl.test_fe_api_utils import DYNAMIC_SHAPES_M_VALUES, reencode_sf_tensor_as_ue5m3
from gemm.cutedsl.test_grouped_gemm_wgrad_utils import _skip_unless_e5m3_supported
from gemm.cutedsl.test_grouped_gemm_swiglu_utils import (
    RUBIN_MXFP8_CUSTOM,
    RUBIN_MXFP8_DEFAULTS,
    RUBIN_MXFP8_DSV4,
    rubin_mxfp8_weight_arguments,
    make_rubin_mxfp8_glu_problem,
    rubin_mxfp8_glu_reference,
    check_rubin_mxfp8_glu_unquantized,
    check_rubin_mxfp8_glu_quantized,
    GROUPED_GEMM_SWIGLU_COMMON_MARKS,
    GROUPED_GEMM_SWIGLU_FP4_TYPE_MARKS,
    grouped_gemm_swiglu_init,
    with_grouped_gemm_swiglu_params_fp4,
    with_grouped_gemm_swiglu_params_fp8,
    with_grouped_gemm_swiglu_params_bias_fp4,
    with_grouped_gemm_swiglu_params_bias_fp8,
    allocate_grouped_gemm_input_tensors,
    allocate_grouped_gemm_output_tensors,
    check_ref_grouped_gemm_swiglu,
)
from gemm.cutedsl.test_discrete_grouped_gemm_swiglu_utils import (
    discrete_grouped_gemm_init,
    allocate_discrete_input_tensors,
    allocate_discrete_output_tensors,
    check_ref_discrete_grouped_gemm,
)
from test_grouped_gemm_glu_bf16_utils import (
    assert_grouped_gemm_glu_close as assert_grouped_gemm_glu_bf16_close,
    grouped_gemm_glu_bf16_reference,
    make_grouped_gemm_glu_bf16_problem,
)

with_scheduler_modes = pytest.mark.parametrize(
    "use_dynamic_sched",
    [False, True],
    ids=["static_sched", "dynamic_sched"],
)


def _apply_grouped_gemm_cfg_overrides(cfg, cfg_overrides=None):
    if cfg_overrides is None:
        return cfg

    cfg = dict(cfg)
    cfg.update(cfg_overrides)
    if "group_m_list" in cfg_overrides:
        cfg["group_m_list"] = list(cfg["group_m_list"])
        cfg["l"] = len(cfg["group_m_list"])
    return cfg


# ---------------------------------------------------------------------------
#  Dense mode: Class API (reuses same tensor setup as contiguous swiglu)
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize(
    ("discrete", "b_major"),
    [(False, "k"), (True, "k"), (True, "n")],
    ids=["bf16-dense", "bf16-discrete-k-major", "bf16-discrete-n-major"],
)
@pytest.mark.parametrize("offsets_dtype", [torch.int32, torch.int64], ids=["offsets-int32", "offsets-int64"])
def test_grouped_gemm_glu_wrapper_bf16(discrete, b_major, offsets_dtype):
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM GLU BF16 kernel.")

    problem = make_grouped_gemm_glu_bf16_problem(discrete=discrete, b_major=b_major)
    expected_c, expected_d = grouped_gemm_glu_bf16_reference(
        problem,
        act_func="swiglu",
        linear_offset=0.0,
        geglu_alpha=1.702,
        glu_clamp_max=7.0,
        glu_clamp_min=-7.0,
    )
    kwargs = dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"].to(offsets_dtype),
        alpha_tensor=problem["alpha"],
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
    )
    if discrete:
        kwargs.update(b_ptrs=problem["b_ptrs"], n=problem["n"], b_dtype=torch.bfloat16, b_major=b_major)
    else:
        kwargs.update(b_tensor=problem["b"], sfb_tensor=None)
    result = cudnn.grouped_gemm_glu_wrapper_sm100(generate_c=True, **kwargs)
    assert_grouped_gemm_glu_bf16_close(result["d_tensor"], expected_d)
    assert_grouped_gemm_glu_bf16_close(result["c_tensor"], expected_c)


@pytest.mark.L0
def test_grouped_gemm_glu_bf16_replay_rejects_negative_view(monkeypatch):
    """A negative view of A has the recorded call's signature and data pointer; it must not replay the recording."""
    import functools
    import inspect

    from cudnn import cpp_launcher
    from cudnn.gemm.cutedsl.grouped.backend_utils import LAUNCHER_ENV

    _require_bf16_glu_device()
    if not cpp_launcher.ENABLED or cpp_launcher.VERIFY:
        pytest.skip("needs the C++ launcher's replay: CUDNN_FRONTEND_CPP_LAUNCHER is 0 or verify")
    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", 2)  # record a signature's second call
    plain = inspect.unwrap(cudnn.grouped_gemm_glu_wrapper_sm100)
    python_calls = []

    @functools.wraps(plain)
    def counted(*args, **kwargs):
        python_calls.append(1)
        return plain(*args, **kwargs)

    run = cpp_launcher.cpp_launched(counted, env=LAUNCHER_ENV, stream="current_stream")
    problem = make_grouped_gemm_glu_bf16_problem()
    kwargs = dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=problem["b"],
        sfb_tensor=None,
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
    )
    for _ in range(3):  # compile, record, replay
        run(**kwargs)
    torch.cuda.synchronize()
    assert [type(r).__name__ for r in run.recordings.values()] == ["_Recording"]
    assert len(python_calls) == 2, "the third call ran the Python wrapper instead of the replay"
    with pytest.raises(ValueError, match="negative view"):
        run(**dict(kwargs, a_tensor=torch._neg_view(problem["a"])))


@pytest.mark.L0
@pytest.mark.parametrize(
    ("discrete", "dynamic", "glu_layout"),
    [(False, None, "interleaved_32"), (True, True, "interleaved_32"), (False, None, "gate_then_up")],
    ids=["bf16-dense-default", "bf16-discrete-dynamic", "bf16-dense-gate-then-up"],
)
def test_grouped_gemm_glu_forward_matches_sm100_wrapper(discrete, dynamic, glu_layout):
    """On SM100, cudnn.ops.grouped_gemm_glu_forward is grouped_gemm_glu_wrapper_sm100: the same bytes for the same call.

    Its defaults ``mma_tiler_mn=None`` and ``use_dynamic_sched=None`` select (256, 256) and the static scheduler there.
    """
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM GLU BF16 kernel.")

    problem = make_grouped_gemm_glu_bf16_problem(discrete=discrete, b_major="k", enable_bias=glu_layout == "interleaved_32")
    kwargs = dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
        glu_layout=glu_layout,
    )
    if discrete:
        kwargs.update(b_ptrs=problem["b_ptrs"], n=problem["n"], b_dtype=torch.bfloat16)
    else:
        kwargs.update(b_tensor=problem["b"])
    forward = cudnn.ops.grouped_gemm_glu_forward(**kwargs, **({} if dynamic is None else {"use_dynamic_sched": dynamic}))
    wrapper = cudnn.grouped_gemm_glu_wrapper_sm100(**kwargs, use_dynamic_sched=bool(dynamic))
    torch.cuda.synchronize()
    if glu_layout == "interleaved_32":
        expected_c, expected_d = grouped_gemm_glu_bf16_reference(
            problem, act_func="swiglu", linear_offset=0.0, geglu_alpha=1.702, glu_clamp_max=7.0, glu_clamp_min=-7.0
        )
        assert_grouped_gemm_glu_bf16_close(forward["d_tensor"], expected_d)
        assert_grouped_gemm_glu_bf16_close(forward["c_tensor"], expected_c)
    assert list(forward.keys()) == list(wrapper.keys())
    for name in ("c_tensor", "d_tensor"):
        assert torch.equal(bitwise_bits(forward[name].flatten()), bitwise_bits(wrapper[name].flatten())), name
    for name in ("d_col_tensor", "amax_tensor", "sfd_row_tensor", "sfd_col_tensor"):
        assert forward[name] is None and wrapper[name] is None, name


@pytest.mark.L0
def test_grouped_gemm_glu_forward_rejects_cpu_and_non_torch_inputs():
    """cudnn.ops.grouped_gemm_glu_forward takes CUDA torch tensors: CPU tensors and other frameworks raise ValueError."""
    numpy = pytest.importorskip("numpy")

    a = torch.zeros((256, 128), dtype=torch.bfloat16)
    common = dict(sfa_tensor=None, padded_offsets=torch.tensor([256], dtype=torch.int32), alpha_tensor=torch.ones(1))
    with pytest.raises(ValueError, match="CUDA torch tensors"):
        cudnn.ops.grouped_gemm_glu_forward(a_tensor=a, **common)
    with pytest.raises(ValueError, match="CUDA torch tensors"):
        cudnn.ops.grouped_gemm_glu_forward(a_tensor=numpy.zeros((256, 128), dtype=numpy.float32), **common)


@pytest.mark.L0
def test_grouped_gemm_glu_class_bf16_rejects_single_group_runtime_offsets():
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM GLU BF16 kernel.")

    problem = make_grouped_gemm_glu_bf16_problem(discrete=False, b_major="k")
    expected_c, expected_d = grouped_gemm_glu_bf16_reference(
        problem,
        act_func="swiglu",
        linear_offset=0.0,
        geglu_alpha=1.702,
        glu_clamp_max=7.0,
        glu_clamp_min=-7.0,
    )
    api = cudnn.GroupedGemmGluSm100(
        sample_a=problem["a"],
        sample_c=torch.empty_like(expected_c),
        sample_d=torch.empty_like(expected_d),
        sample_sfa=None,
        sample_padded_offsets=problem["offsets"],
        sample_alpha=problem["alpha"],
        sample_d_col=None,
        sample_b=problem["b"],
        sample_sfb=None,
        sample_bias=problem["bias"],
        sample_prob=problem["prob"],
        use_single_group_runtime_offsets=True,
    )

    with pytest.raises(ValueError, match="supported only by the block-scaled kernel"):
        api.check_support()


_BF16_GLU_GLM53_FLASH = dict(
    act_func="geglu",
    geglu_alpha=1.0,
    glu_clamp_min=-10.0,
    glu_clamp_max=10.0,
    linear_offset=0.0,
)
_BF16_GLU_ASYMMETRIC = dict(
    act_func="geglu",
    geglu_alpha=0.625,
    glu_clamp_min=-3.0,
    glu_clamp_max=5.0,
    linear_offset=0.5,
)
_BF16_GLU_SITU_DEFAULT = dict(act_func="situglu")
_BF16_GLU_SITU_CUSTOM = dict(
    act_func="situglu",
    situ_beta1=2.0,
    situ_beta2=8.0,
)


def _require_bf16_glu_device():
    from cudnn.tensor_adapter import has_tcgen05

    if not torch.cuda.is_available() or not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM GLU BF16 kernel.")


def _run_bf16_glu_case(
    problem,
    *,
    discrete: bool,
    b_major: str,
    generate_c: bool,
    vector_f32: bool,
    use_wrapper: bool,
    act_kwargs: dict,
):
    act_func = act_kwargs["act_func"]
    scalar_keys = ("linear_offset", "geglu_alpha", "glu_clamp_max", "glu_clamp_min", "situ_beta1", "situ_beta2")
    if use_wrapper:
        kwargs = dict(
            a_tensor=problem["a"],
            sfa_tensor=None,
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            bias_tensor=problem["bias"],
            prob_tensor=problem["prob"],
            c_dtype=torch.bfloat16,
            d_dtype=torch.bfloat16,
            vector_f32=vector_f32,
            generate_c=generate_c,
            act_func=act_func,
        )
        for key in scalar_keys:
            if key in act_kwargs:
                kwargs[key] = act_kwargs[key]
        if discrete:
            kwargs.update(b_ptrs=problem["b_ptrs"], n=problem["n"], b_dtype=torch.bfloat16, b_major=b_major)
        else:
            kwargs.update(b_tensor=problem["b"], sfb_tensor=None)
        result = cudnn.grouped_gemm_glu_wrapper_sm100(**kwargs)
        torch.cuda.synchronize()
        return result["c_tensor"], result["d_tensor"]

    m = problem["a"].shape[0]
    n = problem["n"]
    c_out = torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16, device="cuda")
    d_out = torch.full((m, n // 2, 1), float("nan"), dtype=torch.bfloat16, device="cuda")
    init_kwargs = dict(
        sample_a=problem["a"],
        sample_c=c_out,
        sample_d=d_out,
        sample_sfa=None,
        sample_padded_offsets=problem["offsets"],
        sample_alpha=problem["alpha"],
        sample_d_col=None,
        sample_bias=problem["bias"],
        sample_prob=problem["prob"],
        vector_f32=vector_f32,
        generate_c=generate_c,
        act_func=act_func,
        b_major=b_major,
    )
    if "situ_beta1" in act_kwargs:
        init_kwargs["situ_beta1"] = act_kwargs["situ_beta1"]
    if discrete:
        init_kwargs.update(num_experts=problem["experts"], b_shape=(n, problem["k"]), b_dtype=torch.bfloat16)
    else:
        init_kwargs.update(sample_b=problem["b"], sample_sfb=None)
    api = cudnn.GroupedGemmGluSm100(**init_kwargs)
    assert api.check_support()
    api.compile()

    exec_kwargs = dict(
        a_tensor=problem["a"],
        c_tensor=c_out,
        d_tensor=d_out,
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
    )
    if discrete:
        exec_kwargs["b_ptrs"] = problem["b_ptrs"]
    else:
        exec_kwargs["b_tensor"] = problem["b"]
    for key in scalar_keys:
        if key in act_kwargs:
            exec_kwargs[key] = act_kwargs[key]
    api.execute(**exec_kwargs)
    torch.cuda.synchronize()
    if not generate_c:
        assert torch.isnan(c_out).all(), "generate_c=False must not write to c_tensor"
        return None, d_out
    return c_out, d_out


def _bf16_ref_for_act(problem, act_kwargs: dict):
    act_func = act_kwargs["act_func"]
    return grouped_gemm_glu_bf16_reference(
        problem,
        act_func=act_func,
        linear_offset=act_kwargs.get("linear_offset", 1.0 if act_func == "geglu" else 0.0),
        geglu_alpha=act_kwargs.get("geglu_alpha", 1.702),
        glu_clamp_max=act_kwargs.get("glu_clamp_max", 7.0),
        glu_clamp_min=act_kwargs.get("glu_clamp_min", -7.0),
        situ_beta1=act_kwargs.get("situ_beta1", 4.0),
        situ_beta2=act_kwargs.get("situ_beta2", 25.0),
    )


@pytest.mark.L0
@pytest.mark.parametrize(
    ("act_kwargs", "discrete", "b_major", "enable_bias", "generate_c", "vector_f32", "use_wrapper"),
    [
        pytest.param(_BF16_GLU_GLM53_FLASH, False, "k", True, True, False, True, id="glm53-dense-scalar-wrapper"),
        pytest.param(_BF16_GLU_GLM53_FLASH, True, "n", False, False, True, False, id="glm53-discrete-n-nobias-noc-packed-class"),
        pytest.param(_BF16_GLU_ASYMMETRIC, False, "k", True, True, True, True, id="asymmetric-geglu-dense-packed-wrapper"),
        pytest.param(_BF16_GLU_SITU_DEFAULT, False, "k", True, True, False, True, id="situ-default-omitted-dense-wrapper"),
        pytest.param(_BF16_GLU_SITU_CUSTOM, True, "k", True, True, True, False, id="situ-custom-discrete-class"),
    ],
)
def test_grouped_gemm_glu_bf16_activation_parity_smoke(act_kwargs, discrete, b_major, enable_bias, generate_c, vector_f32, use_wrapper):
    """L0 BF16 parity smoke for clamped SwiGLU (GLM-5.3-Flash), custom GeGLU, and SiTU-GLU."""
    _require_bf16_glu_device()
    # scale=1.0 puts pre-activation C at std ~11*|alpha| (spanning ~+-60), so +-3/5/7/10 clamps,
    # large negative gates, and SiTU saturation are exercised (default 0.125 stays near +-0.2).
    problem = make_grouped_gemm_glu_bf16_problem(discrete=discrete, b_major=b_major, enable_bias=enable_bias, scale=1.0)
    if act_kwargs["act_func"] == "situglu" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        with pytest.raises(NotImplementedError, match="does not support situglu"):
            _run_bf16_glu_case(
                problem,
                discrete=discrete,
                b_major=b_major,
                generate_c=generate_c,
                vector_f32=vector_f32,
                use_wrapper=use_wrapper,
                act_kwargs=act_kwargs,
            )
        return

    c_out, d_out = _run_bf16_glu_case(
        problem,
        discrete=discrete,
        b_major=b_major,
        generate_c=generate_c,
        vector_f32=vector_f32,
        use_wrapper=use_wrapper,
        act_kwargs=act_kwargs,
    )
    expected_c, expected_d = _bf16_ref_for_act(problem, act_kwargs)
    if generate_c:
        assert_grouped_gemm_glu_bf16_close(c_out, expected_c)
    else:
        assert c_out is None
    assert_grouped_gemm_glu_bf16_close(d_out, expected_d)


@pytest.mark.L0
@pytest.mark.parametrize(
    "act_kwargs",
    [
        pytest.param(_BF16_GLU_ASYMMETRIC, id="asymmetric-geglu"),
        pytest.param(_BF16_GLU_SITU_CUSTOM, id="situ-2-8"),
    ],
)
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32], ids=["bias_bf16", "bias_fp32"])
def test_grouped_gemm_glu_bf16_fp32_numerics_and_tail_n(act_kwargs, bias_dtype):
    """Partial N tile (N=320) and FP32 C/D outputs with tight tolerance and deterministic clamp probes."""
    _require_bf16_glu_device()
    if act_kwargs["act_func"] == "situglu" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SiTU-GLU requires SM100/SM103")

    problem = make_grouped_gemm_glu_bf16_problem(n=320, enable_bias=True, bias_dtype=bias_dtype, scale=1.0)
    if act_kwargs["act_func"] == "geglu":
        # Zero row 0 of A with prob[0]=1 so row 0 pre-activation C equals bias[:, 0] exactly.
        # With bounds [-3, 5], pairs (-6, 4), (2, -8), (8, 9) unambiguously distinguish:
        # gate upper-only vs symmetric clamp, lower up clamp, upper clamp, and pre-clamp C store.
        problem["a"][0, :, 0] = 0.0
        problem["prob"][0] = 1.0
        problem["bias"][[0, 1, 2], 0] = torch.tensor([-6.0, 2.0, 8.0], dtype=bias_dtype, device="cuda")
        problem["bias"][[32, 33, 34], 0] = torch.tensor([4.0, -8.0, 9.0], dtype=bias_dtype, device="cuda")

    result = cudnn.grouped_gemm_glu_wrapper_sm100(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=problem["b"],
        sfb_tensor=None,
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.float32,
        d_dtype=torch.float32,
        generate_c=True,
        **act_kwargs,
    )
    torch.cuda.synchronize()
    assert result["c_tensor"].dtype == torch.float32
    assert result["d_tensor"].dtype == torch.float32
    expected_c, expected_d = _bf16_ref_for_act(problem, act_kwargs)
    assert_grouped_gemm_glu_bf16_close(result["c_tensor"], expected_c, rtol=5e-3, atol=1e-3)
    assert_grouped_gemm_glu_bf16_close(result["d_tensor"], expected_d, rtol=5e-3, atol=1e-3)
    if act_kwargs["act_func"] == "geglu":
        # Raw C must remain unclamped for all 3 probe pairs.
        torch.testing.assert_close(
            result["c_tensor"][0, [0, 1, 2, 32, 33, 34], 0],
            torch.tensor([-6.0, 2.0, 8.0, 4.0, -8.0, 9.0], dtype=torch.float32, device="cuda"),
            rtol=0.0,
            atol=1e-5,
        )


@pytest.mark.L0
@pytest.mark.parametrize("tile_n", [64, 128, 192])
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32], ids=["bias_bf16", "bias_fp32"])
def test_grouped_gemm_glu_bf16_bias_narrow_tile_n(tile_n, bias_dtype):
    """Tiles narrower than one warp-wide bias copy (256 columns for 16-bit bias, 128 for fp32).

    Lanes past the tile must not write shared memory: a stray write lands in the other bias
    stage, so three N tiles per expert let a neighbouring tile's bias be overwritten.
    """
    _require_bf16_glu_device()
    # Enough tiles that each CTA processes several and reuses both bias stages.
    problem = make_grouped_gemm_glu_bf16_problem(m=32768, n=3 * tile_n, enable_bias=True, bias_dtype=bias_dtype, scale=1.0)
    act_kwargs = {"act_func": "swiglu"}
    result = cudnn.grouped_gemm_glu_wrapper_sm100(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=problem["b"],
        sfb_tensor=None,
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.float32,
        d_dtype=torch.float32,
        generate_c=True,
        mma_tiler_mn=(256, tile_n),
        **act_kwargs,
    )
    torch.cuda.synchronize()
    expected_c, expected_d = _bf16_ref_for_act(problem, act_kwargs)
    assert_grouped_gemm_glu_bf16_close(result["c_tensor"], expected_c, rtol=5e-3, atol=1e-3)
    assert_grouped_gemm_glu_bf16_close(result["d_tensor"], expected_d, rtol=5e-3, atol=1e-3)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_swiglu_params_fp4
def test_grouped_gemm_glu_dense_compile_execute_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    use_dynamic_sched,
    request,
):
    _test_grouped_gemm_glu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_swiglu_params_fp8
def test_grouped_gemm_glu_dense_compile_execute_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    use_dynamic_sched,
    request,
):
    _test_grouped_gemm_glu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize(("mma_tiler_mn", "cluster_shape_mn"), [((256, 256), (2, 1)), ((128, 256), (1, 1))], ids=["2cta", "1cta"])
@pytest.mark.parametrize(
    ("ab_dtype", "d_dtype", "sf_vec_size"),
    [(torch.float8_e4m3fn, torch.float8_e4m3fn, 32), (torch.float4_e2m1fn_x2, torch.bfloat16, 32)],
    ids=["mxfp8", "mxfp4_bf16_d"],
)
def test_grouped_gemm_glu_dense_compile_execute_without_c(ab_dtype, d_dtype, sf_vec_size, mma_tiler_mn, cluster_shape_mn, use_dynamic_sched, request):
    """sample_c=None (SM100/103): no C output, and D, D_col, both SFD planes (or amax) byte-equal to the run with C on the
    same inputs. 64 experts, among them empty, one-row and multi-tile experts."""
    runs = []
    for with_c in (True, False):
        torch.manual_seed(0)
        _, outputs, _ = _test_grouped_gemm_glu_dense_compile_execute(
            ab_dtype=ab_dtype,
            c_dtype=torch.bfloat16,
            d_dtype=d_dtype,
            cd_major="n",
            acc_dtype=torch.float32,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            sf_vec_size=sf_vec_size,
            sf_dtype=torch.float8_e8m0fnu,
            vector_f32=True,
            discrete_col_sfd=False,
            request=request,
            cfg_overrides={"group_m_list": [(0, 1, 255, 256, 257, 700, 1300)[i % 7] for i in range(64)]},
            use_dynamic_sched=use_dynamic_sched,
            with_c=with_c,
        )
        runs.append(outputs)
    for name in ("d_tensor", "d_col_tensor", "sfd_row_tensor", "sfd_col_tensor", "amax_tensor"):
        if runs[0].get(name) is not None:
            assert torch.equal(bitwise_bits(runs[1][name].flatten()), bitwise_bits(runs[0][name].flatten())), f"{name} differs without C"


# ---------------------------------------------------------------------------
#  Dense mode: Wrapper API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_swiglu_params_fp4(with_e5m3=True)
def test_grouped_gemm_glu_dense_wrapper_fp4(
    sf_fp8_dtype_override,
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    use_dynamic_sched,
    request,
):
    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        use_dynamic_sched=use_dynamic_sched,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_swiglu_params_fp8
def test_grouped_gemm_glu_dense_wrapper_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    use_dynamic_sched,
    request,
):
    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_dense_wrapper_fp4_amax_on_launch_stream(request, monkeypatch):
    """NVFP4 with BF16 D on a launch stream other than torch's current one: the -inf amax fill is ordered before the
    kernel on the cold call and on the memoized ones, though the current stream runs late."""
    from cudnn import grouped_gemm_glu_wrapper_sm100
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api
    from cuda.bindings import driver as cuda

    cfg = grouped_gemm_swiglu_init(
        request, torch.float4_e2m1fn_x2, torch.bfloat16, torch.bfloat16, "n", torch.float32, (256, 256), (2, 1), 16, torch.float8_e4m3fn
    )
    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
    )
    kwargs = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        use_pdl=False,
    )
    ambient = torch.cuda.current_stream()
    # The same-stream reference compiles and loads the kernel: loading a module waits for the device, which would
    # order a first call's fill on its own.
    expected = grouped_gemm_glu_wrapper_sm100(**kwargs, current_stream=cuda.CUstream(ambient.cuda_stream))["amax_tensor"]
    torch.cuda.synchronize()
    assert expected is not None and torch.isfinite(expected).all()
    monkeypatch.setattr(glu_api, "_glu_wrapper_memo", {})  # the first call below is a cold one, past the compiled kernel
    launch = torch.cuda.Stream()
    wrong = []
    for call in ("cold", "memoized", "memoized again"):
        launch.wait_stream(ambient)
        torch.cuda._sleep(200_000_000)  # torch's current stream runs late: work enqueued on it lands after the launch
        amax = grouped_gemm_glu_wrapper_sm100(**kwargs, current_stream=cuda.CUstream(launch.cuda_stream))["amax_tensor"]
        torch.cuda.synchronize()
        assert len(glu_api._glu_wrapper_memo) == 1
        if not torch.equal(amax, expected):
            wrong.append(f"{call}: {amax.flatten().tolist()}")
    assert not wrong, f"amax differs from the same-stream {expected.flatten().tolist()} on " + "; ".join(wrong)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_dense_compile_execute_rectangular_zero_prob(request):
    def input_mutator(inputs, _cfg):
        inputs["prob_tensor"].zero_()
        inputs["alpha_tensor"].copy_(torch.tensor([1.0, -1.5, 0.75], dtype=torch.float32, device=inputs["alpha_tensor"].device))

    inputs, outputs, _ = _test_grouped_gemm_glu_dense_compile_execute(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float32,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(1, 1),
        sf_vec_size=16,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        request=request,
        cfg_overrides={
            "n": 384,
            "k": 192,
            "group_m_list": [128, 320, 96],
        },
        input_mutator=input_mutator,
    )

    assert torch.count_nonzero(outputs["c_tensor"][: inputs["valid_m"]]).item() > 0
    assert torch.count_nonzero(outputs["d_tensor"][: inputs["valid_m"]]).item() == 0


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_dense_wrapper_without_prob(request):
    def input_mutator(inputs, _cfg):
        inputs["prob_tensor"].fill_(1.0)

    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=True,
        request=request,
        cfg_overrides={"group_m_list": [256]},
        input_mutator=input_mutator,
        omit_prob=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_swiglu_params_bias_fp4
def test_grouped_gemm_glu_dense_compile_execute_with_bias_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    request,
):
    _test_grouped_gemm_glu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_swiglu_params_bias_fp8
def test_grouped_gemm_glu_dense_compile_execute_with_bias_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    request,
):
    _test_grouped_gemm_glu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_swiglu_params_bias_fp4
def test_grouped_gemm_glu_dense_wrapper_with_bias_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    request,
):
    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_swiglu_params_bias_fp8
def test_grouped_gemm_glu_dense_wrapper_with_bias_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    request,
):
    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_dense_compile_execute_with_bias_partial_n(request):
    _test_grouped_gemm_glu_dense_compile_execute(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=True,
        discrete_col_sfd=False,
        request=request,
        cfg_overrides={"n": 384},
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32], ids=["bias_bf16", "bias_fp32"])
def test_grouped_gemm_glu_dense_wrapper_with_bias_partial_n(request, bias_dtype):
    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=True,
        discrete_col_sfd=False,
        request=request,
        cfg_overrides={"n": 384},
        enable_bias=True,
        bias_dtype=bias_dtype,
    )


# ---------------------------------------------------------------------------
#  Impl: Dense Class API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_glu_dense_compile_execute(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    request,
    cfg_overrides=None,
    input_mutator=None,
    enable_bias=False,
    use_dynamic_sched=False,
    omit_prob=False,
    use_single_group_runtime_offsets=False,
    with_c=True,
):
    try:
        from cudnn import GroupedGemmGluSm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = grouped_gemm_swiglu_init(
        request,
        ab_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        acc_dtype,
        mma_tiler_mn,
        cluster_shape_mn,
        sf_vec_size,
        sf_dtype,
        vector_f32,
        discrete_col_sfd,
        enable_bias=enable_bias,
    )
    cfg = _apply_grouped_gemm_cfg_overrides(cfg, cfg_overrides)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        enable_bias=cfg["enable_bias"],
    )

    outputs = allocate_grouped_gemm_output_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        l=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
    )
    if not with_c:
        outputs["c_tensor"] = None

    if input_mutator is not None:
        input_mutator(inputs, cfg)

    # Use the new unified GLU API in dense mode
    api = GroupedGemmGluSm100(
        sample_a=inputs["a_tensor"],
        sample_c=outputs["c_tensor"],
        sample_d=outputs["d_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_d_col=outputs["d_col_tensor"],
        sample_bias=inputs.get("bias_tensor"),
        # Dense mode:
        sample_b=inputs["b_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        # Optional:
        sample_sfd_row=outputs.get("sfd_row_tensor"),
        sample_sfd_col=outputs.get("sfd_col_tensor"),
        sample_amax=outputs.get("amax_tensor"),
        sample_norm_const=inputs.get("norm_const_tensor"),
        sample_prob=inputs.get("prob_tensor"),
        # Configuration:
        acc_dtype=cfg["acc_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="swiglu",
        use_dynamic_sched=use_dynamic_sched,
        use_single_group_runtime_offsets=use_single_group_runtime_offsets,
    )

    try:
        assert api.check_support(), "Unsupported testcase"
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    api.compile()
    api.execute(
        a_tensor=inputs["a_tensor"],
        c_tensor=outputs["c_tensor"],
        d_tensor=outputs["d_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        bias_tensor=inputs.get("bias_tensor"),
        d_col_tensor=outputs["d_col_tensor"],
        sfd_row_tensor=outputs.get("sfd_row_tensor"),
        sfd_col_tensor=outputs.get("sfd_col_tensor"),
        amax_tensor=outputs.get("amax_tensor"),
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        current_stream=stream,
    )

    check_ref_grouped_gemm_swiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])
    return inputs, outputs, cfg


# ---------------------------------------------------------------------------
#  Impl: Dense Wrapper API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_glu_dense_wrapper(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    request,
    cfg_overrides=None,
    input_mutator=None,
    enable_bias=False,
    bias_dtype=torch.bfloat16,
    use_dynamic_sched=False,
    omit_prob=False,
    use_single_group_runtime_offsets=False,
    sf_fp8_dtype_override=None,
    act_func="swiglu",
    situ_beta1=4.0,
    situ_beta2=25.0,
    skip_reference=False,
):
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = grouped_gemm_swiglu_init(
        request,
        ab_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        acc_dtype,
        mma_tiler_mn,
        cluster_shape_mn,
        sf_vec_size,
        sf_dtype,
        vector_f32,
        discrete_col_sfd,
        enable_bias=enable_bias,
    )
    cfg = _apply_grouped_gemm_cfg_overrides(cfg, cfg_overrides)
    cfg["act_func"] = act_func
    cfg["situ_beta1"] = situ_beta1
    cfg["situ_beta2"] = situ_beta2

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        enable_bias=cfg["enable_bias"],
        bias_dtype=bias_dtype,
    )

    if input_mutator is not None:
        input_mutator(inputs, cfg)

    if sf_fp8_dtype_override == "e5m3":
        # Re-encode the scale factors in place. The generator emits values that are
        # exact in both e4m3 and ue5m3, so sfa_ref/sfb_ref stay valid and the shared
        # reference check below is reused unchanged -- only the bytes differ.
        inputs["sfa_tensor"] = reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        inputs["sfb_tensor"] = reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])

    try:
        for _ in range(2):  # Run twice to test caching path
            outputs = grouped_gemm_glu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                bias_tensor=inputs.get("bias_tensor"),
                # Dense mode:
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                # Common:
                norm_const_tensor=inputs.get("norm_const_tensor"),
                prob_tensor=None if omit_prob else inputs.get("prob_tensor"),
                acc_dtype=cfg["acc_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                sf_fp8_dtype_override=sf_fp8_dtype_override,
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func=act_func,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                use_dynamic_sched=use_dynamic_sched,
                use_single_group_runtime_offsets=use_single_group_runtime_offsets,
                current_stream=stream,
            )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    if not skip_reference:
        check_ref_grouped_gemm_swiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])
    return inputs, outputs, cfg


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_dense_wrapper_situglu_mxfp8(request):
    """Smoke-test the dense MXFP8 compile and execute path for SiTU-GLU."""

    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        request=request,
        act_func="situglu",
        skip_reference=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=1)
@pytest.mark.parametrize(
    "ab_dtype",
    [
        pytest.param(torch.float4_e2m1fn_x2, id="fp4"),
        pytest.param(torch.float8_e4m3fn, id="fp8"),
    ],
)
def test_grouped_gemm_glu_dense_wrapper_cache_partial_dynamic_smoke(request, monkeypatch, ab_dtype):
    compile_count, cache_entries = _test_grouped_gemm_glu_dense_wrapper_dynamic_m_cache_behavior(
        request=request,
        monkeypatch=monkeypatch,
        use_full_dynamic=False,
        ab_dtype=ab_dtype,
    )

    assert compile_count == 1
    assert cache_entries == 1


@pytest.mark.L0
@torch_fork_set_rng(seed=2)
@pytest.mark.parametrize("ab_dtype", [pytest.param(torch.float4_e2m1fn_x2, id="fp4")])
def test_grouped_gemm_glu_dense_wrapper_cache_full_dynamic_smoke(request, monkeypatch, ab_dtype):
    compile_count, cache_entries = _test_grouped_gemm_glu_dense_wrapper_dynamic_nk_cache_behavior(
        request=request,
        monkeypatch=monkeypatch,
        ab_dtype=ab_dtype,
    )

    assert compile_count == 1
    assert cache_entries == 1


def _test_grouped_gemm_glu_dense_wrapper_dynamic_m_cache_behavior(request, monkeypatch, use_full_dynamic, ab_dtype):
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.glu import api as grouped_gemm_glu_api
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn optional dependencies not installed")

    if use_full_dynamic:
        monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    else:
        monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "0")

    monkeypatch.setattr(grouped_gemm_glu_api, "_glu_wrapper_memo", {})
    grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects.clear()

    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "execute", lambda self, **kwargs: None)

    d_dtype = torch.float8_e4m3fn if ab_dtype in [torch.float8_e4m3fn, torch.float8_e5m2] else torch.bfloat16
    cfg = grouped_gemm_swiglu_init(
        request=request,
        ab_dtype=ab_dtype,
        c_dtype=torch.bfloat16,
        d_dtype=d_dtype,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32 if ab_dtype in [torch.float8_e4m3fn, torch.float8_e5m2] else 16,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    try:
        for group_m in DYNAMIC_SHAPES_M_VALUES:
            inputs = allocate_grouped_gemm_input_tensors(
                n=cfg["n"],
                k=cfg["k"],
                l=cfg["l"],
                group_m_list=[group_m] * cfg["l"],
                ab_dtype=cfg["ab_dtype"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                m_aligned=cfg["m_aligned"],
            )

            grouped_gemm_glu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                prob_tensor=inputs.get("prob_tensor"),
                acc_dtype=cfg["acc_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func="swiglu",
                current_stream=stream,
            )
    finally:
        cache_entries = len(grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects)
        grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects.clear()

    return compile_count["value"], cache_entries


def _test_grouped_gemm_glu_dense_wrapper_dynamic_nk_cache_behavior(request, monkeypatch, ab_dtype):
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.glu import api as grouped_gemm_glu_api
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn optional dependencies not installed")

    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    monkeypatch.setattr(grouped_gemm_glu_api, "_glu_wrapper_memo", {})
    grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects.clear()

    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "execute", lambda self, **kwargs: None)

    cfg = grouped_gemm_swiglu_init(
        request=request,
        ab_dtype=ab_dtype,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=16,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    try:
        for n, k in [(cfg["n"], cfg["k"]), (cfg["n"] + 256, cfg["k"] + 128)]:
            inputs = allocate_grouped_gemm_input_tensors(
                n=n,
                k=k,
                l=cfg["l"],
                group_m_list=cfg["group_m_list"],
                ab_dtype=cfg["ab_dtype"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                m_aligned=cfg["m_aligned"],
            )

            grouped_gemm_glu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                prob_tensor=inputs.get("prob_tensor"),
                acc_dtype=cfg["acc_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func="swiglu",
                current_stream=stream,
            )
    finally:
        cache_entries = len(grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects)
        grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects.clear()

    return compile_count["value"], cache_entries


# ---------------------------------------------------------------------------
#  Discrete mode: Class API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("act_func", ["swiglu", "geglu"])
@pytest.mark.parametrize(
    "sf_vec_size,sf_dtype,sf_fp8_dtype_override",
    [
        (32, torch.float8_e8m0fnu, None),
        (16, torch.float8_e4m3fn, None),
        (16, torch.float8_e4m3fn, "e5m3"),
    ],
    ids=["mxfp4", "nvfp4_e4m3", "nvfp4_e5m3"],
)
def test_grouped_gemm_glu_discrete_compile_execute_fp4(sf_vec_size, sf_dtype, sf_fp8_dtype_override, act_func, use_dynamic_sched, request):
    _test_grouped_gemm_glu_discrete_compile_execute(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func=act_func,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("act_func", ["swiglu", "geglu"])
@pytest.mark.parametrize("b_major", ["k", "n"])
def test_grouped_gemm_glu_discrete_compile_execute_fp8(act_func, b_major, use_dynamic_sched, request):
    _test_grouped_gemm_glu_discrete_compile_execute(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func=act_func,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
        b_major=b_major,
    )


# ---------------------------------------------------------------------------
#  Discrete mode: Wrapper API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("act_func", ["swiglu", "geglu"])
def test_grouped_gemm_glu_discrete_wrapper_fp4(act_func, use_dynamic_sched, request):
    _test_grouped_gemm_glu_discrete_wrapper(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func=act_func,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("act_func", ["swiglu", "geglu"])
@pytest.mark.parametrize("b_major", ["k", "n"])
def test_grouped_gemm_glu_discrete_wrapper_fp8(act_func, b_major, use_dynamic_sched, request):
    _test_grouped_gemm_glu_discrete_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func=act_func,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
        b_major=b_major,
    )


def _test_grouped_gemm_glu_discrete_compile_execute(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    act_func,
    request,
    b_major="k",
    enable_bias=False,
    use_dynamic_sched=False,
    sf_fp8_dtype_override=None,
):
    try:
        from cudnn import GroupedGemmGluSm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_grouped_gemm_init(
        request,
        ab_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        acc_dtype,
        mma_tiler_mn,
        cluster_shape_mn,
        sf_vec_size,
        sf_dtype,
        vector_f32,
        discrete_col_sfd,
        act_func,
        b_major=b_major,
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_discrete_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
        enable_bias=enable_bias,
    )

    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place. The generator emits values exact
        # in both E4M3 and UE5M3, so the reference stays valid; in place is required
        # because sfb_ptrs already holds the per-expert device addresses.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        for sfb in inputs["sfb_list"]:
            reencode_sf_tensor_as_ue5m3(sfb)

    outputs = allocate_discrete_output_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        num_experts=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
    )

    api = GroupedGemmGluSm100(
        sample_a=inputs["a_tensor"],
        sample_c=outputs["c_tensor"],
        sample_d=outputs["d_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_d_col=outputs["d_col_tensor"],
        sample_bias=inputs.get("bias_tensor"),
        num_experts=len(inputs["b_list"]),
        b_shape=(cfg["n"], cfg["k"]),
        b_dtype=inputs["b_list"][0].dtype,
        sample_sfd_row=outputs.get("sfd_row_tensor"),
        sample_sfd_col=outputs.get("sfd_col_tensor"),
        sample_amax=outputs.get("amax_tensor"),
        sample_norm_const=inputs.get("norm_const_tensor"),
        sample_prob=inputs.get("prob_tensor"),
        acc_dtype=cfg["acc_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func=cfg["act_func"],
        b_major=cfg["b_major"],
        use_dynamic_sched=use_dynamic_sched,
    )

    try:
        assert api.check_support(), "Unsupported testcase"
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    api.compile()
    api.execute(
        a_tensor=inputs["a_tensor"],
        c_tensor=outputs["c_tensor"],
        d_tensor=outputs["d_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        bias_tensor=inputs.get("bias_tensor"),
        d_col_tensor=outputs["d_col_tensor"],
        sfd_row_tensor=outputs.get("sfd_row_tensor"),
        sfd_col_tensor=outputs.get("sfd_col_tensor"),
        amax_tensor=outputs.get("amax_tensor"),
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        current_stream=stream,
    )

    check_ref_discrete_grouped_gemm(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])


def _test_grouped_gemm_glu_discrete_wrapper(
    ab_dtype,
    c_dtype,
    d_dtype,
    cd_major,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    vector_f32,
    discrete_col_sfd,
    act_func,
    request,
    b_major="k",
    enable_bias=False,
    use_dynamic_sched=False,
    situ_beta1=4.0,
    situ_beta2=25.0,
):
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_grouped_gemm_init(
        request,
        ab_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        acc_dtype,
        mma_tiler_mn,
        cluster_shape_mn,
        sf_vec_size,
        sf_dtype,
        vector_f32,
        discrete_col_sfd,
        act_func,
        b_major=b_major,
    )
    cfg["situ_beta1"] = situ_beta1
    cfg["situ_beta2"] = situ_beta2

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_discrete_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
        enable_bias=enable_bias,
    )

    try:
        for _ in range(2):  # Run twice to test caching path
            outputs = grouped_gemm_glu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                b_ptrs=inputs["b_ptrs_tensor"],
                sfb_ptrs=inputs["sfb_ptrs_tensor"],
                bias_tensor=inputs.get("bias_tensor"),
                n=cfg["n"],
                b_dtype=inputs["b_list"][0].dtype,
                b_major=cfg["b_major"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                prob_tensor=inputs.get("prob_tensor"),
                acc_dtype=cfg["acc_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func=cfg["act_func"],
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                use_dynamic_sched=use_dynamic_sched,
                current_stream=stream,
            )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    check_ref_discrete_grouped_gemm(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize(
    ("ab_dtype", "d_dtype", "sf_dtype", "sf_vec_size"),
    [
        (torch.float4_e2m1fn_x2, torch.bfloat16, torch.float8_e8m0fnu, 32),
        (torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float8_e8m0fnu, 32),
        (torch.float4_e2m1fn_x2, torch.bfloat16, torch.float8_e4m3fn, 16),
    ],
    ids=["mxfp4", "mxfp8", "nvfp4"],
)
@pytest.mark.parametrize(("situ_beta1", "situ_beta2"), [(4.0, 25.0), (2.0, 8.0)])
def test_grouped_gemm_glu_discrete_wrapper_situglu(ab_dtype, d_dtype, sf_dtype, sf_vec_size, situ_beta1, situ_beta2, request):
    """Exercise SiTU-GLU with the inherited MXFP4, MXFP8, and NVFP4 layouts."""

    _test_grouped_gemm_glu_discrete_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=torch.bfloat16,
        d_dtype=d_dtype,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="situglu",
        request=request,
        b_major="k",
        situ_beta1=situ_beta1,
        situ_beta2=situ_beta2,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_discrete_compile_execute_with_bias(request):
    _test_grouped_gemm_glu_discrete_compile_execute(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="swiglu",
        request=request,
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_discrete_wrapper_with_bias(request):
    _test_grouped_gemm_glu_discrete_wrapper(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="swiglu",
        request=request,
        enable_bias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=3)
def test_grouped_gemm_glu_discrete_wrapper_cache_dynamic_m_smoke(request, monkeypatch):
    compile_count, cache_entries = _test_grouped_gemm_glu_discrete_wrapper_dynamic_m_cache_behavior(
        request=request,
        monkeypatch=monkeypatch,
    )

    assert compile_count == 1
    assert cache_entries == 1


def _test_grouped_gemm_glu_discrete_wrapper_dynamic_m_cache_behavior(request, monkeypatch):
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.glu import api as grouped_gemm_glu_api
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn optional dependencies not installed")

    monkeypatch.setattr(grouped_gemm_glu_api, "_glu_wrapper_memo", {})
    grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects.clear()

    compile_count = {"value": 0}
    original_compile = grouped_gemm_glu_api.GroupedGemmGluSm100.compile

    def counted_compile(self):
        compile_count["value"] += 1
        return original_compile(self)

    monkeypatch.setattr(grouped_gemm_glu_api.GroupedGemmGluSm100, "compile", counted_compile)

    cfg = discrete_grouped_gemm_init(
        request=request,
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="swiglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    try:
        for group_m in DYNAMIC_SHAPES_M_VALUES:
            inputs = allocate_discrete_input_tensors(
                n=cfg["n"],
                k=cfg["k"],
                num_experts=cfg["l"],
                group_m_list=[group_m] * cfg["l"],
                ab_dtype=cfg["ab_dtype"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                m_aligned=cfg["m_aligned"],
                b_major=cfg["b_major"],
            )

            grouped_gemm_glu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                b_ptrs=inputs["b_ptrs_tensor"],
                sfb_ptrs=inputs["sfb_ptrs_tensor"],
                n=cfg["n"],
                b_dtype=cfg["ab_dtype"],
                b_major=cfg["b_major"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                prob_tensor=inputs.get("prob_tensor"),
                acc_dtype=cfg["acc_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func=cfg["act_func"],
                current_stream=stream,
            )
            torch.cuda.synchronize()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")
    finally:
        cache_entries = len(grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects)
        grouped_gemm_glu_api._cache_of_GroupedGemmGluSm100Objects.clear()

    return compile_count["value"], cache_entries


# ---------------------------------------------------------------------------
#  Linear-offset plumbing tests (act_func="geglu")
# ---------------------------------------------------------------------------
#
# These tests verify that ``linear_offset`` is correctly threaded through the
# wrapper / class API down to the kernel. The kernel computes
#     d = (clamp(up, min=-7, max=7) + linear_offset) * silu_scaled(gate') * prob
# where ``gate' = clamp(gate, max=7)``,
# ``silu_scaled(x) = x * sigmoid(1.702 * x)``, and ``up`` / ``gate`` are taken
# from interleaved 32-column blocks of the GEMM output ``c_tensor``.
# Therefore, with the same inputs:
#     d(linear_offset=L) - d(linear_offset=0) = L * silu_scaled(gate') * prob
# We use this identity (rather than recomputing the full GeGLU reference) to
# avoid duplicating the existing reference infrastructure and to keep the
# tests cheap.


def _interleaved_gate_up_from_c(c_tensor: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
    """Extract gate / up halves from the GEMM intermediate ``c_tensor``.

    The kernel splits ``c`` along the N dimension into 32-column blocks and
    treats even-indexed blocks as ``gate`` and odd-indexed blocks as ``up``
    (matching the activation reference in ``test_grouped_gemm_swiglu_utils``).
    ``c_tensor`` is expected to have shape ``(valid_m, n, 1)``.
    """

    _, n, last_dim = c_tensor.shape
    group = 32
    assert last_dim == 1
    assert n % group == 0 and (n // group) % 2 == 0
    cols = torch.arange(n, device=c_tensor.device)
    block_cols = cols.view(n // group, group)
    gate_idx = block_cols[0::2].reshape(-1)
    up_idx = block_cols[1::2].reshape(-1)
    return c_tensor.index_select(1, gate_idx), c_tensor.index_select(1, up_idx)


def _expected_geglu_offset_delta(
    c_tensor: torch.Tensor,
    prob_tensor: torch.Tensor,
    linear_offset: float,
    glu_clamp_max: float = 7.0,
) -> torch.Tensor:
    """Return ``L * silu_scaled(clamp(gate)) * prob`` matching the kernel."""

    gate, _ = _interleaved_gate_up_from_c(c_tensor.float())
    gate = torch.clamp(gate, max=glu_clamp_max)
    n_out = gate.shape[1]
    silu_scaled = gate * torch.sigmoid(1.702 * gate)
    prob_expanded = prob_tensor.float().expand(-1, n_out, -1)
    return linear_offset * silu_scaled * prob_expanded


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("linear_offset", [0.0, 0.5, 1.0])
def test_grouped_gemm_glu_discrete_wrapper_linear_offset_geglu(linear_offset, request):
    """Parity test: ``linear_offset`` reaches the kernel for the geglu activation.

    The wrapper is invoked twice with the same inputs but different
    ``linear_offset`` values; the difference between the two output ``d``
    tensors must match ``linear_offset * silu_scaled(gate) * prob``, where
    ``gate`` is read back from the intermediate ``c`` tensor.
    """
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_grouped_gemm_init(
        request=request,
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float32,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="geglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_discrete_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    common_kwargs = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        acc_dtype=cfg["acc_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="geglu",
        current_stream=stream,
    )

    try:
        out_zero = grouped_gemm_glu_wrapper_sm100(linear_offset=0.0, **common_kwargs)
        out_offset = grouped_gemm_glu_wrapper_sm100(linear_offset=linear_offset, **common_kwargs)
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    torch.cuda.synchronize()

    valid_m = inputs["valid_m"]
    d_zero = out_zero["d_tensor"][:valid_m].float()
    d_offset = out_offset["d_tensor"][:valid_m].float()

    expected_delta = _expected_geglu_offset_delta(
        c_tensor=out_zero["c_tensor"][:valid_m],
        prob_tensor=inputs["prob_tensor"][:valid_m],
        linear_offset=linear_offset,
    )

    actual_delta = d_offset - d_zero
    torch.testing.assert_close(actual_delta.cpu(), expected_delta.cpu(), atol=1e-1, rtol=1e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_discrete_wrapper_linear_offset_default_geglu_is_one(request):
    """Default ``linear_offset=None`` must reproduce ``linear_offset=1.0`` for geglu.

    This guards the documented backwards-compatibility behavior: callers that
    do not pass ``linear_offset`` continue to get the legacy
    ``1.0 if act_func == "geglu" else 0.0`` value.
    """
    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_grouped_gemm_init(
        request=request,
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float32,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="geglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    inputs = allocate_discrete_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    common_kwargs = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        acc_dtype=cfg["acc_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="geglu",
        current_stream=stream,
    )

    try:
        out_default = grouped_gemm_glu_wrapper_sm100(**common_kwargs)
        out_one = grouped_gemm_glu_wrapper_sm100(linear_offset=1.0, **common_kwargs)
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    torch.cuda.synchronize()
    valid_m = inputs["valid_m"]
    torch.testing.assert_close(
        out_default["d_tensor"][:valid_m].float().cpu(),
        out_one["d_tensor"][:valid_m].float().cpu(),
        atol=0.0,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
#  Alpha + clamp plumbing tests (act_func="geglu")
# ---------------------------------------------------------------------------
#
# Once linear_offset is wired, alpha (default 1.702) and the clamp limits
# (default +-7.0) follow the same pattern: they are runtime cutlass.Float32
# arguments, so the same compiled kernel must serve any value. The kernel
# computes
#     gate' = clamp(gate, max=glu_clamp_max)
#     up'   = clamp(up,   min=glu_clamp_min, max=glu_clamp_max)
#     d     = (up' + linear_offset) * gate' * sigmoid(alpha * gate') * prob
# where gate / up are the interleaved 32-column halves of the GEMM
# intermediate ``c_tensor``. We use this closed form (computed from C, which
# is the *same* tensor across runs that only differ in alpha / clamp / offset)
# as the reference, rather than re-running the full GeGLU reference path.


def _expected_geglu_d(
    c_tensor: torch.Tensor,
    prob_tensor: torch.Tensor,
    alpha: float,
    linear_offset: float,
    glu_clamp_max: float,
    glu_clamp_min: float,
) -> torch.Tensor:
    """Closed-form fp32 reference for the kernel's geglu activation."""

    gate, up = _interleaved_gate_up_from_c(c_tensor.float())
    gate_clamped = torch.clamp(gate, max=glu_clamp_max)
    up_clamped = torch.clamp(up, min=glu_clamp_min, max=glu_clamp_max)
    silu_scaled = gate_clamped * torch.sigmoid(alpha * gate_clamped)
    n_out = gate.shape[1]
    prob_expanded = prob_tensor.float().expand(-1, n_out, -1)
    return (up_clamped + linear_offset) * silu_scaled * prob_expanded


def _run_geglu_wrapper(request, *, alpha, glu_clamp_max, glu_clamp_min, linear_offset):
    """Helper: run grouped_gemm_glu_wrapper_sm100 with act_func="geglu" once."""

    from cudnn import grouped_gemm_glu_wrapper_sm100
    from cuda.bindings import driver as cuda

    cfg = discrete_grouped_gemm_init(
        request=request,
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float32,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="geglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_discrete_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    out = grouped_gemm_glu_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        acc_dtype=cfg["acc_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="geglu",
        linear_offset=linear_offset,
        geglu_alpha=alpha,
        glu_clamp_max=glu_clamp_max,
        glu_clamp_min=glu_clamp_min,
        current_stream=stream,
    )
    torch.cuda.synchronize()
    return cfg, inputs, out


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("alpha", [1.0, 1.702, 2.0])
def test_grouped_gemm_glu_discrete_wrapper_geglu_alpha(alpha, request):
    """Forward parity vs. closed-form reference for several ``alpha`` values."""
    try:
        import cudnn  # noqa: F401
        from cuda.bindings import driver as cuda  # noqa: F401
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    try:
        _, inputs, out = _run_geglu_wrapper(
            request,
            alpha=alpha,
            glu_clamp_max=7.0,
            glu_clamp_min=-7.0,
            linear_offset=1.0,
        )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    expected = _expected_geglu_d(
        c_tensor=out["c_tensor"][:valid_m],
        prob_tensor=inputs["prob_tensor"][:valid_m],
        alpha=alpha,
        linear_offset=1.0,
        glu_clamp_max=7.0,
        glu_clamp_min=-7.0,
    )
    actual = out["d_tensor"][:valid_m].float()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=1e-1, rtol=1e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("glu_clamp_max", [3.5, 7.0, 1.0e6])
def test_grouped_gemm_glu_discrete_wrapper_clamp_max_geglu(glu_clamp_max, request):
    """Forward parity vs. closed-form reference for several upper-clamp values.

    ``glu_clamp_max == 1e6`` exercises the "effectively no clamp" path; small
    values like ``3.5`` exercise the path where many ``up`` / ``gate`` entries
    are saturated.
    """
    try:
        import cudnn  # noqa: F401
        from cuda.bindings import driver as cuda  # noqa: F401
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    try:
        _, inputs, out = _run_geglu_wrapper(
            request,
            alpha=1.702,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=-glu_clamp_max,
            linear_offset=1.0,
        )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    expected = _expected_geglu_d(
        c_tensor=out["c_tensor"][:valid_m],
        prob_tensor=inputs["prob_tensor"][:valid_m],
        alpha=1.702,
        linear_offset=1.0,
        glu_clamp_max=glu_clamp_max,
        glu_clamp_min=-glu_clamp_max,
    )
    actual = out["d_tensor"][:valid_m].float()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=1e-1, rtol=1e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_discrete_wrapper_alpha_default_is_1702(request):
    """Default ``geglu_alpha`` must reproduce ``geglu_alpha=1.702`` for geglu."""
    try:
        import cudnn  # noqa: F401
        from cuda.bindings import driver as cuda  # noqa: F401
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_grouped_gemm_init(
        request=request,
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float32,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        act_func="geglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    inputs = allocate_discrete_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    common_kwargs = dict(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        acc_dtype=cfg["acc_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="geglu",
        linear_offset=1.0,
        current_stream=stream,
    )

    try:
        out_default = grouped_gemm_glu_wrapper_sm100(**common_kwargs)
        out_explicit = grouped_gemm_glu_wrapper_sm100(
            geglu_alpha=1.702,
            glu_clamp_max=7.0,
            glu_clamp_min=-7.0,
            **common_kwargs,
        )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    torch.cuda.synchronize()
    valid_m = inputs["valid_m"]
    torch.testing.assert_close(
        out_default["d_tensor"][:valid_m].float().cpu(),
        out_explicit["d_tensor"][:valid_m].float().cpu(),
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_single_group_runtime_offsets(request):
    """The single-group kernel derives padded_offsets=[M] instead of loading the input value."""

    def invalidate_runtime_offset(inputs, _cfg):
        inputs["padded_offsets_tensor"].zero_()

    _test_grouped_gemm_glu_dense_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=False,
        discrete_col_sfd=False,
        request=request,
        cfg_overrides={"group_m_list": [256]},
        input_mutator=invalidate_runtime_offset,
        use_single_group_runtime_offsets=True,
    )


_NVFP4_E5M3_CFG = dict(
    ab_dtype=torch.float4_e2m1fn_x2,
    c_dtype=torch.bfloat16,
    d_dtype=torch.bfloat16,
    cd_major="n",
    acc_dtype=torch.float32,
    mma_tiler_mn=(256, 256),
    cluster_shape_mn=(2, 1),
    sf_vec_size=16,
    sf_dtype=torch.float8_e4m3fn,
    vector_f32=False,
    discrete_col_sfd=False,
)


def _make_glu_inputs(request, **overrides):
    """Build a dense NVFP4 problem without running the reference check."""
    cfg = grouped_gemm_swiglu_init(request, **{**_NVFP4_E5M3_CFG, **overrides})
    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        enable_bias=cfg["enable_bias"],
    )
    return cfg, inputs


def _run_glu_wrapper(cfg, inputs, sf_fp8_dtype_override):
    """Call the wrapper directly.

    The shared harness turns ValueError into pytest.skip and always runs the
    reference check, neither of which suits the rejection and cache tests below.
    """
    from cudnn import grouped_gemm_glu_wrapper_sm100

    return grouped_gemm_glu_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        prob_tensor=inputs.get("prob_tensor"),
        acc_dtype=cfg["acc_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="swiglu",
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_e5m3_is_not_cached_as_e4m3(request):
    """sf_fp8_dtype_override must take part in the compile cache key.

    Identical scale-factor bytes decode to different values under E4M3 and
    UE5M3, so if sf_fp8_dtype_override were omitted from the key the second call would
    reuse the first kernel and silently return E4M3 results.
    """
    _skip_unless_e5m3_supported()

    # One problem, one set of scale-factor bytes, two interpretations. Any
    # difference in the output can only come from sf_fp8_dtype_override.
    cfg, inputs = _make_glu_inputs(request)
    d_e4m3 = _run_glu_wrapper(cfg, inputs, None)["d_tensor"].float().clone()
    d_e5m3 = _run_glu_wrapper(cfg, inputs, "e5m3")["d_tensor"].float().clone()

    assert not torch.equal(
        d_e5m3, d_e4m3
    ), "e5m3 and e4m3 produced identical output from identical scale-factor bytes; sf_fp8_dtype_override is likely missing from the compile cache key"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize(
    "sf_fp8_dtype_override,overrides,expected",
    [
        pytest.param(
            "e5m3",
            dict(ab_dtype=torch.float8_e4m3fn, sf_vec_size=32, sf_dtype=torch.float8_e8m0fnu),
            "requires the NVFP4 recipe",
            id="fp8_ab",
        ),
        pytest.param(
            "e5m3",
            dict(sf_vec_size=32, sf_dtype=torch.float8_e8m0fnu),
            "requires the NVFP4 recipe",
            id="mxfp4_e8m0_carrier",
        ),
        pytest.param("e4m3", {}, "sf_fp8_dtype_override must be", id="e4m3_is_not_an_override"),
        pytest.param("e5m2", {}, "sf_fp8_dtype_override must be", id="unknown_format"),
    ],
)
def test_grouped_gemm_glu_rejects_unsupported_sf_fp8_dtype(request, sf_fp8_dtype_override, overrides, expected):
    """e5m3 is only reachable through the Rubin FP4xFP4 atom with e4m3-carried scales."""
    if sf_fp8_dtype_override == "e5m3":
        _skip_unless_e5m3_supported()
    cfg, inputs = _make_glu_inputs(request, **overrides)
    with pytest.raises(ValueError, match=expected):
        _run_glu_wrapper(cfg, inputs, sf_fp8_dtype_override)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_mxfp4_ignores_sf_fp8_dtype_override_default(request):
    """Leaving the override at None must keep inferring E8M0 for MXFP4."""
    _test_grouped_gemm_glu_dense_wrapper(
        request=request,
        sf_fp8_dtype_override=None,
        **{**_NVFP4_E5M3_CFG, "sf_vec_size": 32, "sf_dtype": torch.float8_e8m0fnu},
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_glu_bf16_rejects_sf_fp8_dtype_override(request):
    """The BF16 backend has no scale factors, so any explicit override is an error.

    This is what the None default buys: with an "e4m3" default the value would
    always be non-None and could not be distinguished from an explicit request.
    """
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM GLU BF16 kernel.")

    try:
        from cudnn import grouped_gemm_glu_wrapper_sm100
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    problem = make_grouped_gemm_glu_bf16_problem(discrete=False, b_major="k")
    kwargs = dict(
        a_tensor=problem["a"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        b_tensor=problem["b"],
        sfb_tensor=None,
    )
    # None is accepted and dispatches to BF16 as usual.
    grouped_gemm_glu_wrapper_sm100(**kwargs, sf_fp8_dtype_override=None)
    with pytest.raises(ValueError, match="BF16 forbids scale control sf_fp8_dtype_override"):
        grouped_gemm_glu_wrapper_sm100(**kwargs, sf_fp8_dtype_override="e5m3")


# =============================================================================
# Focused Rubin MXFP8 clamped GLU regression tests
# =============================================================================


@pytest.fixture
def require_rubin_mxfp8():
    """Gate only the explicitly marked Rubin regressions, not the generic suite."""
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Requires Rubin SM107")


def _make_rubin_mxfp8_glu_api(p, vector_f32):
    api = cudnn.GroupedGemmGluSm100(
        sample_a=p["a"],
        sample_c=p["c"],
        sample_d=p["d"],
        sample_sfa=p["sfa"],
        sample_padded_offsets=p["offsets"],
        sample_alpha=p["alpha"],
        sample_prob=p["prob"],
        sample_d_col=p["d_col"],
        sample_sfd_row=p["sfd_row"],
        sample_sfd_col=p["sfd_col"],
        sample_amax=p["amax"],
        sample_norm_const=p["norm"],
        act_func="geglu",
        sf_vec_size=32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vector_f32=vector_f32,
        generate_c=True,
        **rubin_mxfp8_weight_arguments(p, samples=True),
    )
    assert api.check_support()
    assert api._implementation._is_rubin_kernel
    assert api._implementation._kernel.__module__.endswith("moe_blockscaled_grouped_gemm_glu_rubin")
    api.compile()
    return api


def _execute_rubin_mxfp8_glu(api, p, parameters):
    from cuda.bindings import driver as cuda

    p["amax"].fill_(float("-inf"))
    api.execute(
        a_tensor=p["a"],
        c_tensor=p["c"],
        d_tensor=p["d"],
        sfa_tensor=p["sfa"],
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        prob_tensor=p["prob"],
        d_col_tensor=p["d_col"],
        sfd_row_tensor=p["sfd_row"],
        sfd_col_tensor=p["sfd_col"],
        amax_tensor=p["amax"],
        norm_const_tensor=p["norm"],
        current_stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **rubin_mxfp8_weight_arguments(p),
        **parameters,
    )
    torch.cuda.synchronize()


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_geglu_smoke():
    """Small mandatory DSv4 case: unsupported on Rubin must fail, not skip."""
    p = make_rubin_mxfp8_glu_problem(discrete=False, with_prob=False)
    api = _make_rubin_mxfp8_glu_api(p, vector_f32=False)
    _execute_rubin_mxfp8_glu(api, p, RUBIN_MXFP8_DSV4)
    check_rubin_mxfp8_glu_unquantized(p, RUBIN_MXFP8_DSV4)


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L1
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("vector_f32", [False, True], ids=["scalar", "packed"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_geglu_runtime_parameters(discrete, vector_f32, monkeypatch):
    import cutlass.cute as cute

    p = make_rubin_mxfp8_glu_problem(discrete=discrete, with_prob=True)
    api = _make_rubin_mxfp8_glu_api(p, vector_f32)
    compiled = api._implementation._compiled_kernel

    def unexpected_compile(*args, **kwargs):
        pytest.fail("Changing runtime activation parameters must reuse the compiled kernel")

    monkeypatch.setattr(cute, "compile", unexpected_compile)
    for parameters in (RUBIN_MXFP8_DSV4, {}, RUBIN_MXFP8_CUSTOM, RUBIN_MXFP8_DSV4):
        _execute_rubin_mxfp8_glu(api, p, parameters)
        check_rubin_mxfp8_glu_unquantized(p, parameters)
        assert api._implementation._compiled_kernel is compiled


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L1
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_geglu_wrapper_defaults(discrete, monkeypatch):
    from cuda.bindings import driver as cuda
    from cudnn.gemm.cutedsl.grouped.glu import api as glu_api

    # The wrapper generates output scales for MXFP8 inputs. Use actual MXFP8
    # output here; the class tests above isolate the unquantized activation.
    p = make_rubin_mxfp8_glu_problem(discrete=discrete, with_prob=True, quantized=True)
    monkeypatch.setattr(glu_api, "_cache_of_GroupedGemmGluSm100Objects", {})
    monkeypatch.setattr(glu_api, "_glu_wrapper_memo", {})
    compile_count = 0
    original_compile = cudnn.GroupedGemmGluSm100.compile

    def count_compile(self, *args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(cudnn.GroupedGemmGluSm100, "compile", count_compile)
    weights = rubin_mxfp8_weight_arguments(p)
    if discrete:
        weights.update(n=p["n"], b_dtype=p["a"].dtype)
    common = dict(
        a_tensor=p["a"],
        sfa_tensor=p["sfa"],
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        prob_tensor=p["prob"],
        norm_const_tensor=p["norm"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        act_func="geglu",
        sf_vec_size=32,
        cluster_shape_mn=(2, 1),
        generate_c=True,
        current_stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **weights,
    )
    saved_default = None
    for parameters in ({}, RUBIN_MXFP8_DSV4, RUBIN_MXFP8_CUSTOM, RUBIN_MXFP8_DEFAULTS, {}):
        result = cudnn.grouped_gemm_glu_wrapper_sm100(**common, **parameters)
        torch.cuda.synchronize()
        assert compile_count == 1, "Parameter changes across wrapper memo keys must reuse the compiled kernel"
        rows = p["valid_rows"]
        for name in ("c", "d", "d_col", "sfd_row", "sfd_col"):
            p[name] = result[f"{name}_tensor"]
        check_rubin_mxfp8_glu_quantized(p, parameters)
        if not parameters and saved_default is None:
            saved_default = result["d_tensor"].clone()
        if parameters == RUBIN_MXFP8_DEFAULTS or (not parameters and saved_default is not None):
            torch.testing.assert_close(result["d_tensor"].float()[rows], saved_default.float()[rows], rtol=0, atol=0)


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L1
@pytest.mark.parametrize(("discrete", "vector_f32"), [(False, True), (True, False)], ids=["dense-packed", "discrete-scalar"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_geglu_quantized_output(discrete, vector_f32):
    p = make_rubin_mxfp8_glu_problem(discrete=discrete, with_prob=True, quantized=True)
    api = _make_rubin_mxfp8_glu_api(p, vector_f32)
    _execute_rubin_mxfp8_glu(api, p, RUBIN_MXFP8_DSV4)
    check_rubin_mxfp8_glu_quantized(p, RUBIN_MXFP8_DSV4)
    expected = rubin_mxfp8_glu_reference(p, RUBIN_MXFP8_DSV4)
    start = 0
    for expert, padded in enumerate(p["aligned_m"]):
        torch.testing.assert_close(p["amax"][expert, 0], expected[start : start + padded].abs().max(), rtol=2e-5, atol=1e-7)
        start += padded


# =============================================================================
# TMA-store buffer reuse without C: generate_c=False (Rubin) or sample_c=None (SM100/103) must not change D (#2350)
# =============================================================================

# Two A/B stages instead of the stock budget: at this budget the unpatched kernel corrupted 44% of launches (#2350).
_NO_C_SMEM_CAPACITY = 232448
_NO_C_LAUNCHES = 16


def _rubin_glu_kernel_factory(kernel_cls, generate_c):
    """The block-scaled API never forwards generate_c, so the test builds the Rubin kernel itself."""

    def make(**kwargs):
        kernel = kernel_cls(**kwargs, generate_c=generate_c)
        kernel.num_smem_capacity = _NO_C_SMEM_CAPACITY
        return kernel

    return make


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_glu_without_c_matches_with_c():
    _check_mxfp8_glu_without_c_matches_with_c(rubin=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_sm100_mxfp8_glu_without_c_matches_with_c():
    """The same check for sample_c=None on SM100/103 (stock shared-memory budget)."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("sample_c=None requires SM100/103")
    _check_mxfp8_glu_without_c_matches_with_c(rubin=False)


def _check_mxfp8_glu_without_c_matches_with_c(rubin):
    """With generate_c=False (Rubin) or sample_c=None (SM100/103), every launch must write the same D, D_col and SFD
    bytes as with C.

    Without the D store's producer_acquire, a later subtile overwrote sD while the bulk store issued two subtiles earlier
    was still reading it; with generate_c=True the C store's acquire hid the race. The shape is the one #2350 measured
    (32 experts, K=7168, N=4096 gate + up, MXFP8 with SFD, 2-CTA 256x256 tiles, dynamic scheduler). At the Rubin test's
    shared-memory budget the unpatched kernel corrupted 1,568 of 3,600 launches, so 16 launches all miss it with
    probability about 1e-4. test_tma_store_buffer_reuse.py pins the acquire in the source.
    """
    from cudnn import GroupedGemmGluSm100
    from cuda.bindings import driver as cuda

    n, k, experts = 4096, 7168, 32
    ab_dtype, sf_dtype, sf_vec_size = torch.float8_e4m3fn, torch.float8_e8m0fnu, 32
    inputs = allocate_grouped_gemm_input_tensors(
        n=n,
        k=k,
        l=experts,
        group_m_list=[2048] * experts,
        ab_dtype=ab_dtype,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        m_aligned=256,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    checked = ("d_tensor", "d_col_tensor", "sfd_row_tensor", "sfd_col_tensor")
    golden = None
    for generate_c in (True, False):
        outputs = allocate_grouped_gemm_output_tensors(
            tensor_m=inputs["tensor_m"],
            n=n,
            l=experts,
            ab_dtype=ab_dtype,
            c_dtype=torch.bfloat16,
            d_dtype=torch.float8_e4m3fn,
            cd_major="n",
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
        )
        c_tensor = outputs["c_tensor"] if generate_c or rubin else None
        api = GroupedGemmGluSm100(
            sample_a=inputs["a_tensor"],
            sample_c=c_tensor,
            sample_d=outputs["d_tensor"],
            sample_sfa=inputs["sfa_tensor"],
            sample_padded_offsets=inputs["padded_offsets_tensor"],
            sample_alpha=inputs["alpha_tensor"],
            sample_d_col=outputs["d_col_tensor"],
            sample_b=inputs["b_tensor"],
            sample_sfb=inputs["sfb_tensor"],
            sample_sfd_row=outputs["sfd_row_tensor"],
            sample_sfd_col=outputs["sfd_col_tensor"],
            sample_amax=outputs.get("amax_tensor"),
            sample_norm_const=inputs.get("norm_const_tensor"),
            sample_prob=inputs.get("prob_tensor"),
            acc_dtype=torch.float32,
            mma_tiler_mn=(256, 256),
            cluster_shape_mn=(2, 1),
            sf_vec_size=sf_vec_size,
            vector_f32=True,
            m_aligned=256,
            discrete_col_sfd=False,
            act_func="swiglu",
            use_dynamic_sched=True,
        )
        assert api.check_support()
        assert api._implementation._is_rubin_kernel == rubin
        if rubin:
            api._implementation._kernel = _rubin_glu_kernel_factory(api._implementation._kernel, generate_c)
        api.compile()
        for launch in range(_NO_C_LAUNCHES if not generate_c else 1):
            for name in checked:
                outputs[name].view(torch.uint8).fill_(0xFF)
            api.execute(
                a_tensor=inputs["a_tensor"],
                c_tensor=c_tensor,
                d_tensor=outputs["d_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                d_col_tensor=outputs["d_col_tensor"],
                sfd_row_tensor=outputs["sfd_row_tensor"],
                sfd_col_tensor=outputs["sfd_col_tensor"],
                amax_tensor=outputs.get("amax_tensor"),
                norm_const_tensor=inputs.get("norm_const_tensor"),
                prob_tensor=inputs.get("prob_tensor"),
                current_stream=stream,
            )
            torch.cuda.synchronize()
            if golden is None:
                golden = {name: outputs[name].view(torch.uint8).clone() for name in checked}
                continue
            for name in checked:
                differing = (outputs[name].view(torch.uint8) != golden[name]).sum().item()
                assert differing == 0, f"generate_c=False launch {launch}: {differing} bytes of {name} differ from generate_c=True"


# =============================================================================
# Rubin MXFP8 GLU without the column outputs: d_col and sfd_col_tensor None
# =============================================================================


def _compile_without(api, drop, monkeypatch):
    """Compile ``api`` with the ``drop`` kernel arguments set to None; the block-scaled API always passes d_col and
    sfd_col."""
    import inspect
    import cutlass.cute as cute

    compile_ = cute.compile

    def compile_without(kernel, *args, **kwargs):
        try:
            signature = inspect.signature(type(kernel).__call__)
        except (TypeError, ValueError):
            signature = None
        if signature is None or not drop or not all(name in signature.parameters for name in drop):
            return compile_(kernel, *args, **kwargs)
        # The dense path passes the kernel arguments by name, the discrete path by position.
        options = {name: value for name, value in kwargs.items() if name not in signature.parameters}
        bound = signature.bind_partial(kernel, *args, **{name: value for name, value in kwargs.items() if name in signature.parameters})
        bound.arguments.update({name: None for name in drop})
        return compile_(*bound.args, **bound.kwargs, **options)

    with monkeypatch.context() as patch:
        patch.setattr(cute, "compile", compile_without)
        api.compile()


def _rubin_mxfp8_glu_api_without_col(inputs, outputs, discrete_col_sfd):
    from cudnn import GroupedGemmGluSm100

    api = GroupedGemmGluSm100(
        sample_a=inputs["a_tensor"],
        sample_c=outputs["c_tensor"],
        sample_d=outputs["d_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_d_col=outputs["d_col_tensor"],
        sample_b=inputs["b_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_sfd_row=outputs["sfd_row_tensor"],
        sample_sfd_col=outputs["sfd_col_tensor"],
        sample_norm_const=inputs["norm_const_tensor"],
        sample_prob=inputs["prob_tensor"],
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        vector_f32=True,
        m_aligned=256,
        discrete_col_sfd=discrete_col_sfd,
        act_func="swiglu",
        use_dynamic_sched=True,
    )
    assert api.check_support()
    assert api._implementation._is_rubin_kernel
    return api


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L0
@pytest.mark.parametrize("discrete_col_sfd", [False, True], ids=["col_sfd", "discrete_col_sfd"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_glu_without_column_outputs(discrete_col_sfd, monkeypatch):
    """d_col and sfd_col_tensor None: C, D and the row SFD are byte-equal to the launch with the column outputs, and the
    column D is not written. Giving only one of them raises."""
    from cuda.bindings import driver as cuda

    n, k, experts = 512, 256, 4
    ab_dtype, sf_dtype, sf_vec_size = torch.float8_e4m3fn, torch.float8_e8m0fnu, 32
    inputs = allocate_grouped_gemm_input_tensors(
        n=n,
        k=k,
        l=experts,
        group_m_list=[256, 100, 512, 300],
        ab_dtype=ab_dtype,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        m_aligned=256,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    runs = {}
    for with_col in (True, False):
        outputs = allocate_grouped_gemm_output_tensors(
            tensor_m=inputs["tensor_m"],
            n=n,
            l=experts,
            ab_dtype=ab_dtype,
            c_dtype=torch.bfloat16,
            d_dtype=torch.float8_e4m3fn,
            cd_major="n",
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
        )
        for name in ("d_tensor", "d_col_tensor", "sfd_row_tensor", "sfd_col_tensor"):
            outputs[name].view(torch.uint8).fill_(0xFF)
        if not with_col:
            for one_sided_drop in (("d_col",), ("sfd_col_tensor",)):
                with pytest.raises(ValueError, match="sfd_col_tensor"):
                    _compile_without(_rubin_mxfp8_glu_api_without_col(inputs, outputs, discrete_col_sfd), one_sided_drop, monkeypatch)
        api = _rubin_mxfp8_glu_api_without_col(inputs, outputs, discrete_col_sfd)
        _compile_without(api, () if with_col else ("d_col", "sfd_col_tensor"), monkeypatch)
        api.execute(
            a_tensor=inputs["a_tensor"],
            c_tensor=outputs["c_tensor"],
            d_tensor=outputs["d_tensor"],
            sfa_tensor=inputs["sfa_tensor"],
            padded_offsets=inputs["padded_offsets_tensor"],
            alpha_tensor=inputs["alpha_tensor"],
            b_tensor=inputs["b_tensor"],
            sfb_tensor=inputs["sfb_tensor"],
            d_col_tensor=outputs["d_col_tensor"] if with_col else None,
            sfd_row_tensor=outputs["sfd_row_tensor"],
            sfd_col_tensor=outputs["sfd_col_tensor"] if with_col else None,
            norm_const_tensor=inputs["norm_const_tensor"],
            prob_tensor=inputs["prob_tensor"],
            current_stream=stream,
        )
        torch.cuda.synchronize()
        runs[with_col] = outputs
    for name in ("c_tensor", "d_tensor", "sfd_row_tensor"):
        assert torch.equal(bitwise_bits(runs[False][name].flatten()), bitwise_bits(runs[True][name].flatten())), f"{name} differs"
    assert (runs[True]["d_col_tensor"].view(torch.uint8) != 0xFF).any(), "the full launch wrote no d_col"
    assert (runs[False]["d_col_tensor"].view(torch.uint8) == 0xFF).all(), "d_col written without the column outputs"


def _rubin_mxfp8_glu_discrete_row_only(inputs, n, k, cluster_n, dynamic, monkeypatch, launches):
    """Outputs of ``launches`` row-only launches (d_col and sfd_col_tensor None) of the discrete-weight Rubin kernel
    with 128x256 tiles and an N cluster of ``cluster_n``, each on freshly poisoned buffers."""
    from cuda.bindings import driver as cuda
    from cudnn import GroupedGemmGluSm100

    experts = len(inputs["b_list"])
    outputs = allocate_discrete_output_tensors(
        tensor_m=inputs["tensor_m"],
        n=n,
        num_experts=experts,
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        sf_dtype=torch.float8_e8m0fnu,
        sf_vec_size=32,
    )
    outputs["amax_tensor"] = torch.empty((experts, 1), dtype=torch.float32, device="cuda")
    api = GroupedGemmGluSm100(
        sample_a=inputs["a_tensor"],
        sample_c=outputs["c_tensor"],
        sample_d=outputs["d_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_d_col=outputs["d_col_tensor"],
        num_experts=experts,
        b_shape=(n, k),
        b_dtype=inputs["b_list"][0].dtype,
        sample_sfd_row=outputs["sfd_row_tensor"],
        sample_sfd_col=outputs["sfd_col_tensor"],
        sample_amax=outputs["amax_tensor"],
        sample_norm_const=inputs["norm_const_tensor"],
        sample_prob=inputs["prob_tensor"],
        acc_dtype=torch.float32,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, cluster_n),
        sf_vec_size=32,
        vector_f32=True,
        m_aligned=256,
        act_func="swiglu",
        use_dynamic_sched=dynamic,
    )
    assert api.check_support()
    assert api._implementation._is_rubin_kernel
    _compile_without(api, ("d_col", "sfd_col_tensor"), monkeypatch)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    runs = []
    for _ in range(launches):
        for name in ("d_tensor", "d_col_tensor", "sfd_row_tensor", "sfd_col_tensor"):
            outputs[name].view(torch.uint8).fill_(0xFF)
        outputs["c_tensor"].fill_(float("nan"))
        outputs["amax_tensor"].fill_(float("-inf"))
        api.execute(
            a_tensor=inputs["a_tensor"],
            c_tensor=outputs["c_tensor"],
            d_tensor=outputs["d_tensor"],
            sfa_tensor=inputs["sfa_tensor"],
            padded_offsets=inputs["padded_offsets_tensor"],
            alpha_tensor=inputs["alpha_tensor"],
            b_ptrs=inputs["b_ptrs_tensor"],
            sfb_ptrs=inputs["sfb_ptrs_tensor"],
            d_col_tensor=None,
            sfd_row_tensor=outputs["sfd_row_tensor"],
            sfd_col_tensor=None,
            amax_tensor=outputs["amax_tensor"],
            norm_const_tensor=inputs["norm_const_tensor"],
            prob_tensor=inputs["prob_tensor"],
            current_stream=stream,
        )
        torch.cuda.synchronize()
        runs.append({name: tensor.clone() for name, tensor in outputs.items() if tensor is not None})
    return runs


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L0
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_glu_without_column_outputs_partial_n_cluster(dynamic, monkeypatch):
    """Row-only launch with discrete weights and one N tile under an N cluster of 2: C, D, the row SFD and amax are
    byte-equal to the N cluster of 1 on every replay, and the column D and SFD are not written."""
    n, k = 256, 256
    inputs = allocate_discrete_input_tensors(
        n=n,
        k=k,
        num_experts=3,
        group_m_list=[256, 0, 700],
        ab_dtype=torch.float8_e4m3fn,
        sf_dtype=torch.float8_e8m0fnu,
        sf_vec_size=32,
        m_aligned=256,
    )
    inputs["alpha_tensor"].copy_(torch.tensor([1.0, 0.5, 0.75]))
    inputs["prob_tensor"].uniform_(0.5, 1.0)
    (reference,) = _rubin_mxfp8_glu_discrete_row_only(inputs, n, k, 1, dynamic, monkeypatch, launches=1)
    assert torch.isfinite(reference["amax_tensor"][[0, 2]]).all(), "amax not written"
    for launch, run in enumerate(_rubin_mxfp8_glu_discrete_row_only(inputs, n, k, 2, dynamic, monkeypatch, launches=3)):
        for name in ("c_tensor", "d_tensor", "sfd_row_tensor", "amax_tensor"):
            assert torch.equal(bitwise_bits(run[name].flatten()), bitwise_bits(reference[name].flatten())), f"launch {launch}: {name} differs"
        for name in ("d_col_tensor", "sfd_col_tensor"):
            assert (run[name].view(torch.uint8) == 0xFF).all(), f"launch {launch}: {name} written"
