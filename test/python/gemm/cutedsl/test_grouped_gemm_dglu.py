# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for Unified Grouped GEMM dGLU Backward Kernel (SM100+)

Tests the GroupedGemmDgluSm100 API which supports both dense (contiguous)
and discrete weight modes, with dSwiGLU and dGeGLU activations.
"""

import functools

import torch
import pytest
import cudnn
from unittest.mock import Mock
from test_utils import torch_fork_set_rng, assert_bitwise_runs, bitwise_bits
from core.cutedsl.test_fe_api_utils import DYNAMIC_SHAPES_M_VALUES
from gemm.cutedsl.test_grouped_gemm_swiglu_utils import (
    RUBIN_MXFP8_CUSTOM,
    RUBIN_MXFP8_DEFAULTS,
    RUBIN_MXFP8_DSV4,
    rubin_mxfp8_weight_arguments,
    grouped_gemm_swiglu_init,
    allocate_grouped_gemm_input_tensors as allocate_grouped_gemm_input_tensors_base,
)
from core.cutedsl.test_fe_api_utils import reencode_sf_tensor_as_ue5m3
from gemm.cutedsl._workspace import ws
from gemm.cutedsl.test_grouped_gemm_wgrad_utils import _skip_unless_e5m3_supported
from gemm.cutedsl.test_grouped_gemm_dswiglu_utils import (
    make_rubin_mxfp8_dglu_problem,
    check_rubin_mxfp8_dglu_quantized,
    GROUPED_GEMM_DSWIGLU_COMMON_MARKS,
    GROUPED_GEMM_DSWIGLU_FP4_TYPE_MARKS,
    with_grouped_gemm_dswiglu_params_fp4,
    with_grouped_gemm_dswiglu_params_fp8,
    with_grouped_gemm_dswiglu_params_dbias_fp4,
    with_grouped_gemm_dswiglu_params_dbias_fp8,
    allocate_grouped_gemm_dswiglu_tensors,
    allocate_dglu_h_tensors,
    assert_mxfp8_close,
    check_ref_dglu_h,
    check_ref_grouped_gemm_dswiglu,
    e8m0_boundary,
)
from gemm.cutedsl.test_discrete_grouped_gemm_dswiglu_utils import (
    discrete_dswiglu_init,
    allocate_discrete_dswiglu_input_tensors,
    allocate_discrete_dswiglu_output_tensors,
    check_ref_discrete_dswiglu,
)
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import (
    assert_grouped_gemm_dglu_close as assert_grouped_gemm_dglu_bf16_close,
    grouped_gemm_dglu_bf16_reference,
    make_grouped_gemm_dglu_bf16_problem,
)

with_scheduler_modes = pytest.mark.parametrize(
    "use_dynamic_sched",
    [False, True],
    ids=["static_sched", "dynamic_sched"],
)


def allocate_grouped_gemm_input_tensors(*args, **kwargs):
    """Restore the upstream dGLU test-input range for backward kernels."""

    tensors = allocate_grouped_gemm_input_tensors_base(*args, **kwargs)

    alpha_tensor = tensors["alpha_tensor"]
    tensors["alpha_tensor"] = torch.randint(1, 2, alpha_tensor.shape, dtype=torch.float32, device=alpha_tensor.device)

    beta_tensor = tensors["beta_tensor"]
    tensors["beta_tensor"] = torch.randint(1, 2, beta_tensor.shape, dtype=torch.float32, device=beta_tensor.device)

    prob_tensor = tensors["prob_tensor"]
    tensors["prob_tensor"] = torch.randint(1, 2, prob_tensor.shape, dtype=torch.float32, device=prob_tensor.device)

    return tensors


def _apply_grouped_gemm_cfg_overrides(cfg, cfg_overrides=None):
    if cfg_overrides is None:
        return cfg

    cfg = dict(cfg)
    cfg.update(cfg_overrides)
    if "group_m_list" in cfg_overrides:
        cfg["group_m_list"] = list(cfg["group_m_list"])
        cfg["l"] = len(cfg["group_m_list"])
    return cfg


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_grouped_gemm_dglu_blockscaled_discrete_records_pointer_streams(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.dglu._blockscaled_api import GroupedGemmDgluBlockScaledAPI

    from cudnn.gemm.cutedsl.grouped.dglu import _blockscaled_api as blockscaled_module

    api = object.__new__(GroupedGemmDgluBlockScaledAPI)
    api.glu_layout = "interleaved_32"
    api._logger = Mock()
    api._get_default_stream = lambda stream: stream
    api._runtime_error_if = lambda condition, message: None
    api._has_dbias = False
    api.a_desc = Mock(device=torch.device("cuda:0"))
    api.weight_mode = None
    api.d_col_desc = Mock()
    api._compiled_kernel = Mock()
    api.scratch_workspace_bytes = lambda: 128  # the workspace contract (R2) is stubbed: this test is about pointer streams

    recorded = []
    monkeypatch.setattr(
        GroupedGemmDgluBlockScaledAPI,
        "_record_pointer_stream",
        staticmethod(lambda pointers, stream: recorded.append((pointers, stream))),
        raising=False,
    )
    carved = Mock()
    carved.take.return_value.data_ptr.return_value = 0
    monkeypatch.setattr(blockscaled_module, "Workspace", lambda buffer, nbytes, owner, *, device: carved)
    monkeypatch.setattr(blockscaled_module, "validate_workspace_aliases", lambda *args, **kwargs: None)  # isolated pointer-stream test

    b_ptrs = object()
    sfb_ptrs = object()
    stream = object()
    api.execute(
        workspace=object(),
        a_tensor=torch.ones(1),
        c_tensor=object(),
        d_row_tensor=object(),
        d_col_tensor=object(),
        sfa_tensor=object(),
        padded_offsets=object(),
        alpha_tensor=object(),
        beta_tensor=object(),
        prob_tensor=object(),
        dprob_tensor=object(),
        b_ptrs=b_ptrs,
        sfb_ptrs=sfb_ptrs,
        current_stream=stream,
    )

    assert recorded == [(b_ptrs, stream), (sfb_ptrs, stream)]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_cudnn_all_excludes_module_implementation_helpers():
    unexpected_names = {
        "ctypes",
        "glob",
        "os",
        "sys",
        "sysconfig",
        "importlib",
        "is_windows",
        "module_name",
        "symbols_to_import",
        "symbol_name",
        "load_cudnn",
        "Any",
    }
    assert unexpected_names.isdisjoint(cudnn.__all__)
    assert {"backend_version", "__version__", "Node", "pygraph", "graph", "Graph", "wrapper"}.issubset(cudnn.__all__)


# ---------------------------------------------------------------------------
#  Dense mode: Class API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize(
    ("discrete", "b_major"),
    [(False, "k"), (True, "k"), (True, "n")],
    ids=["bf16-dense", "bf16-discrete-k-major", "bf16-discrete-n-major"],
)
@pytest.mark.parametrize("offsets_dtype", [torch.int32, torch.int64], ids=["offsets-int32", "offsets-int64"])
def test_grouped_gemm_dglu_wrapper_bf16(discrete, b_major, offsets_dtype):
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU BF16 kernel.")

    problem = make_grouped_gemm_dglu_bf16_problem(discrete=discrete, b_major=b_major)
    expected_d, expected_dprob, _ = grouped_gemm_dglu_bf16_reference(
        problem,
        act_func="dswiglu",
        linear_offset=0.0,
        generate_dbias=False,
    )
    kwargs = dict(
        a_tensor=problem["a"],
        c_tensor=problem["c"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"].to(offsets_dtype),
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=problem["prob"],
        dprob_tensor=problem["dprob"],
        d_dtype=torch.bfloat16,
    )
    if discrete:
        kwargs.update(b_ptrs=problem["b_ptrs"], n=problem["n"], b_dtype=torch.bfloat16, b_major=b_major)
    else:
        kwargs.update(b_tensor=problem["b"], sfb_tensor=None)
    result = cudnn.grouped_gemm_dglu_wrapper_sm100(**kwargs)
    assert_grouped_gemm_dglu_bf16_close(result["d_row_tensor"], expected_d)
    assert_grouped_gemm_dglu_bf16_close(result["dprob_tensor"], expected_dprob)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("discrete", "b_major", "dynamic"),
    [(False, "k", False), (True, "n", True)],
    ids=["bf16-dense-static", "bf16-discrete-n-major-dynamic"],
)
def test_grouped_gemm_dglu_backward_matches_sm100_wrapper(discrete, b_major, dynamic, monkeypatch):
    """On SM100, cudnn.ops.grouped_gemm_dglu_backward is grouped_gemm_dglu_wrapper_sm100: the same bytes for the same
    call (deterministic dprob, so dprob compares bitwise too). The plan cache and memo are private to this test, so
    the deterministic BF16 plans it builds are not seen by tests that inspect the shared cache."""
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api
    from cudnn.tensor_adapter import has_tcgen05

    monkeypatch.setattr(dglu_api, "_cache_of_GroupedGemmDgluSm100Objects", {})
    monkeypatch.setattr(dglu_api, "_dglu_wrapper_memo", {})

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU BF16 kernel.")

    problem = make_grouped_gemm_dglu_bf16_problem(discrete=discrete, b_major=b_major)
    expected_d, expected_dprob, _ = grouped_gemm_dglu_bf16_reference(problem, act_func="dswiglu", linear_offset=0.0, generate_dbias=False)
    kwargs = dict(
        a_tensor=problem["a"],
        c_tensor=problem["c"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=problem["prob"],
        d_dtype=torch.bfloat16,
        use_dynamic_sched=dynamic,
        deterministic=True,
    )
    if discrete:
        kwargs.update(b_ptrs=problem["b_ptrs"], n=problem["n"], b_dtype=torch.bfloat16, b_major=b_major)
    else:
        kwargs.update(b_tensor=problem["b"], sfb_tensor=None)
    backward = cudnn.ops.grouped_gemm_dglu_backward(dprob_tensor=torch.zeros_like(problem["dprob"]), **kwargs)
    wrapper = cudnn.grouped_gemm_dglu_wrapper_sm100(dprob_tensor=torch.zeros_like(problem["dprob"]), **kwargs)
    torch.cuda.synchronize()
    assert_grouped_gemm_dglu_bf16_close(backward["d_row_tensor"], expected_d)
    assert_grouped_gemm_dglu_bf16_close(backward["dprob_tensor"], expected_dprob)
    assert list(backward.keys()) == list(wrapper.keys())
    for name, value in backward.items():
        if value is None:
            assert wrapper[name] is None, name
        else:
            assert torch.equal(bitwise_bits(value.flatten()), bitwise_bits(wrapper[name].flatten())), name


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_grouped_gemm_dglu_backward_rejects_cpu_inputs():
    """cudnn.ops.grouped_gemm_dglu_backward takes CUDA tensors: a CPU torch tensor raises ValueError."""
    a = torch.zeros((256, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA tensors"):
        cudnn.ops.grouped_gemm_dglu_backward(
            a_tensor=a,
            c_tensor=torch.zeros((256, 256), dtype=torch.bfloat16),
            sfa_tensor=None,
            padded_offsets=torch.tensor([256], dtype=torch.int32),
            alpha_tensor=torch.ones(1),
            beta_tensor=torch.ones(1),
            prob_tensor=torch.ones(256),
            dprob_tensor=torch.zeros(256),
        )


@pytest.mark.L0
def test_grouped_gemm_dglu_class_bf16_rejects_single_group_runtime_offsets():
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU BF16 kernel.")

    problem = make_grouped_gemm_dglu_bf16_problem(discrete=False, b_major="k")
    expected_d, _, _ = grouped_gemm_dglu_bf16_reference(
        problem,
        act_func="dswiglu",
        linear_offset=0.0,
        generate_dbias=False,
    )
    api = cudnn.GroupedGemmDgluSm100(
        sample_a=problem["a"],
        sample_c=problem["c"],
        sample_d_row=torch.empty_like(expected_d),
        sample_d_col=None,
        sample_sfa=None,
        sample_padded_offsets=problem["offsets"],
        sample_alpha=problem["alpha"],
        sample_beta=problem["beta"],
        sample_prob=problem["prob"],
        sample_dprob=problem["dprob"],
        sample_b=problem["b"],
        sample_sfb=None,
        use_single_group_runtime_offsets=True,
    )

    with pytest.raises(ValueError, match="supported only by the block-scaled kernel"):
        api.check_support()


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_dswiglu_params_fp4(with_e5m3=True)
def test_grouped_gemm_dglu_dense_compile_execute_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_dglu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_dswiglu_params_fp8
def test_grouped_gemm_dglu_dense_compile_execute_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    _test_grouped_gemm_dglu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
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
@pytest.mark.parametrize(
    ("mma_tiler_mn", "cluster_shape_mn", "vector_f32"),
    [((256, 256), (2, 1), True), ((128, 256), (1, 1), True), ((256, 256), (2, 1), False)],
    ids=["2cta", "1cta", "2cta_scalar"],
)
def test_grouped_gemm_dglu_dense_compile_execute_with_h(mma_tiler_mn, cluster_shape_mn, vector_f32, use_dynamic_sched, request):
    """sample_h / sample_sfh_col (MXFP8 dSwiGLU, SM100/103/107): h and its scales match the reference, and dH and both SFD
    planes are byte-equal to the run without h on the same inputs. The experts include an empty, a one-row and a multi-tile
    one."""
    runs = []
    for generate_h in (False, True):
        torch.manual_seed(0)
        _, outputs, _ = _test_grouped_gemm_dglu_dense_compile_execute(
            ab_dtype=torch.float8_e4m3fn,
            c_dtype=torch.bfloat16,
            d_dtype=torch.float8_e4m3fn,
            b_major="k",
            cd_major="n",
            acc_dtype=torch.float32,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            sf_vec_size=32,
            sf_dtype=torch.float8_e8m0fnu,
            vector_f32=vector_f32,
            discrete_col_sfd=True,
            request=request,
            cfg_overrides={"group_m_list": [700, 0, 256, 1]},
            use_dynamic_sched=use_dynamic_sched,
            generate_h=generate_h,
        )
        runs.append(outputs)
    for name in ("d_row_tensor", "d_col_tensor", "sfd_row_tensor", "sfd_col_tensor"):
        assert torch.equal(bitwise_bits(runs[1][name]), bitwise_bits(runs[0][name])), f"{name} changes with h"
    # Once the h code is live, ptxas may fuse some of the epilogue's FP32 multiply-adds differently, so dprob (an FP32
    # sum) may move in its last bits.
    torch.testing.assert_close(runs[1]["dprob_tensor"], runs[0]["dprob_tensor"], rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
#  Dense mode: Wrapper API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_dswiglu_params_fp4(with_e5m3=True)
def test_grouped_gemm_dglu_dense_wrapper_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        use_dynamic_sched=use_dynamic_sched,
        request=request,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@with_grouped_gemm_dswiglu_params_fp8
def test_grouped_gemm_dglu_dense_wrapper_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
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
def test_grouped_gemm_dglu_dense_compile_execute_rectangular_zero_prob(request):
    def input_mutator(inputs, _cfg):
        inputs["prob_tensor"].zero_()
        inputs["alpha_tensor"].copy_(torch.tensor([1.0, -1.25, 0.75], dtype=torch.float32, device=inputs["alpha_tensor"].device))
        inputs["beta_tensor"].copy_(torch.tensor([0.5, -1.0, 1.5], dtype=torch.float32, device=inputs["beta_tensor"].device))

    inputs, outputs, _ = _test_grouped_gemm_dglu_dense_compile_execute(
        ab_dtype=torch.float4_e2m1fn_x2,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float32,
        b_major="k",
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
            "n": 192,
            "k": 320,
            "group_m_list": [96, 320, 128],
        },
        input_mutator=input_mutator,
    )

    assert torch.count_nonzero(outputs["d_row_tensor"][: inputs["valid_m"]]).item() == 0
    assert torch.count_nonzero(outputs["dprob_tensor"][: inputs["valid_m"]]).item() > 0


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_dense_wrapper_without_prob_or_dprob(request):
    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        b_major="n",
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
        omit_prob=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_dswiglu_params_dbias_fp4
def test_grouped_gemm_dglu_dense_compile_execute_with_dbias_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    _test_grouped_gemm_dglu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        generate_dbias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_dswiglu_params_dbias_fp8
def test_grouped_gemm_dglu_dense_compile_execute_with_dbias_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    _test_grouped_gemm_dglu_dense_compile_execute(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        generate_dbias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_dswiglu_params_dbias_fp4
def test_grouped_gemm_dglu_dense_wrapper_with_dbias_fp4(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        generate_dbias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_dswiglu_params_dbias_fp8
def test_grouped_gemm_dglu_dense_wrapper_with_dbias_fp8(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        b_major=b_major,
        cd_major=cd_major,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        request=request,
        generate_dbias=True,
    )


# ---------------------------------------------------------------------------
#  Impl: Dense Class API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_dglu_dense_compile_execute(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    generate_dbias=False,
    use_dynamic_sched=False,
    omit_prob=False,
    use_single_group_runtime_offsets=False,
    sf_fp8_dtype_override=None,
    generate_h=False,
):
    try:
        from cudnn import GroupedGemmDgluSm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = grouped_gemm_swiglu_init(
        request=request,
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
        b_major=b_major,
    )
    cfg = _apply_grouped_gemm_cfg_overrides(cfg, cfg_overrides)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        b_major=cfg["b_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
    )

    inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        l=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        generate_dbias=generate_dbias,
        input_tensors=inputs,
    )
    if generate_h:
        outputs.update(allocate_dglu_h_tensors(inputs["tensor_m"], cfg["n"], cfg["d_dtype"]))

    if input_mutator is not None:
        input_mutator(inputs, cfg)

    # Use the new unified dGLU API in dense mode
    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place; values are exact in both
        # formats so the fp32 reference stays valid.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])

    api = GroupedGemmDgluSm100(
        sample_a=inputs["a_tensor"],
        sample_c=inputs["c_tensor"],
        sample_d_row=outputs["d_row_tensor"],
        sample_d_col=outputs["d_col_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_beta=inputs["beta_tensor"],
        sample_prob=inputs["prob_tensor"],
        sample_dprob=outputs["dprob_tensor"],
        sample_dbias=outputs.get("dbias_tensor"),
        # Dense mode:
        sample_b=inputs["b_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        # Optional:
        sample_sfd_row=outputs.get("sfd_row_tensor"),
        sample_sfd_col=outputs.get("sfd_col_tensor"),
        sample_amax=outputs.get("amax_tensor"),
        sample_norm_const=inputs.get("norm_const_tensor"),
        sample_h=outputs.get("h_tensor"),
        sample_sfh_col=outputs.get("sfh_col_tensor"),
        # Configuration:
        acc_dtype=cfg["acc_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="dswiglu",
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
        c_tensor=inputs["c_tensor"],
        d_row_tensor=outputs["d_row_tensor"],
        d_col_tensor=outputs["d_col_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=outputs["dprob_tensor"],
        dbias_tensor=outputs.get("dbias_tensor"),
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        sfd_row_tensor=outputs.get("sfd_row_tensor"),
        sfd_col_tensor=outputs.get("sfd_col_tensor"),
        amax_tensor=outputs.get("amax_tensor"),
        norm_const_tensor=inputs.get("norm_const_tensor"),
        current_stream=stream,
        workspace=ws(api),
        h_tensor=outputs.get("h_tensor"),
        sfh_col_tensor=outputs.get("sfh_col_tensor"),
    )

    torch.cuda.synchronize()
    check_ref_grouped_gemm_dswiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])
    return inputs, outputs, cfg


# ---------------------------------------------------------------------------
#  Impl: Dense Wrapper API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_dglu_dense_wrapper(
    ab_dtype,
    c_dtype,
    d_dtype,
    b_major,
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
    generate_dbias=False,
    use_dynamic_sched=False,
    omit_prob=False,
    use_single_group_runtime_offsets=False,
    sf_fp8_dtype_override=None,
    act_func="dswiglu",
    situ_beta1=4.0,
    situ_beta2=25.0,
):
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = grouped_gemm_swiglu_init(
        request=request,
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
        b_major=b_major,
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
        b_major=cfg["b_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
    )

    inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        l=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        generate_dbias=generate_dbias,
        input_tensors=inputs,
    )

    if input_mutator is not None:
        input_mutator(inputs, cfg)

    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place; values are exact in both
        # formats so the fp32 reference stays valid.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])

    try:
        for _ in range(2):  # Run twice to test caching path
            if not omit_prob:
                outputs["dprob_tensor"].zero_()
            wrapper_outputs = grouped_gemm_dglu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                c_tensor=inputs["c_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                beta_tensor=inputs["beta_tensor"],
                prob_tensor=None if omit_prob else inputs["prob_tensor"],
                dprob_tensor=None if omit_prob else outputs["dprob_tensor"],
                generate_dbias=generate_dbias,
                # Dense mode:
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                # Common:
                norm_const_tensor=inputs.get("norm_const_tensor"),
                acc_dtype=cfg["acc_dtype"],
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

    torch.cuda.synchronize()
    check_ref_grouped_gemm_dswiglu(inputs, wrapper_outputs, cfg, skip_ref=cfg["skip_ref"])
    return inputs, wrapper_outputs, cfg


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize(
    "alpha_beta_dtype,situ_beta1,vector_f32",
    [
        pytest.param(torch.float32, 4.0, False, id="fp32-default-scalar"),
        pytest.param(torch.bfloat16, 4.0, False, id="bf16-default-scalar"),
        pytest.param(torch.bfloat16, 4.0, True, id="bf16-default-vector"),
        pytest.param(torch.bfloat16, 2.0, False, id="bf16-generic-scalar"),
        pytest.param(torch.bfloat16, 2.0, True, id="bf16-generic-vector"),
    ],
)
def test_grouped_gemm_dglu_dense_wrapper_dsituglu_mxfp8(request, alpha_beta_dtype, situ_beta1, vector_f32):
    """Validate dense MXFP8 dSiTU-GLU with caller-provided scaling dtypes.

    Transformer Engine supplies BF16 alpha and beta tensors in its MXFP8 fused
    grouped-MLP path. Cover both the K3-default packed specialization and the
    generic-beta implementation, with the generic vectorization knob on and off.
    """

    def cast_scaling_tensors(inputs, _cfg):
        inputs["alpha_tensor"] = inputs["alpha_tensor"].to(alpha_beta_dtype)
        inputs["beta_tensor"] = inputs["beta_tensor"].to(alpha_beta_dtype)

    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        b_major="k",
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=vector_f32,
        discrete_col_sfd=False,
        request=request,
        input_mutator=cast_scaling_tensors,
        act_func="dsituglu",
        situ_beta1=situ_beta1,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("kernel_error", [-(2.0**-19), 2.0**-19], ids=["kernel_below", "kernel_above"])
def test_mxfp8_check_accepts_only_boundary_scale_flips(kernel_error):
    """A block may be one exponent away from the reference only at a power-of-two scale, with its codes and scale together."""

    def quantize(src):
        amax = src.abs().unflatten(1, (-1, 32)).amax(dim=2)
        scales = torch.exp2(torch.ceil(torch.log2(amax.double() / 448.0))).float()
        return (src / scales.repeat_interleave(32, dim=1)).to(torch.float8_e4m3fn).float(), scales

    def check(codes, scales):
        assert_mxfp8_close(codes, codes_ref, scales, scales_ref, boundary, atol=1e-1, rtol=1e-2, code_atol=0.125, code_rtol=0.125)

    def shift(block, exponents):
        codes, scales = codes_ref.clone(), scales_ref.clone()
        codes[0, block * 32 : (block + 1) * 32] *= 2.0**-exponents
        scales[0, block] *= 2.0**exponents
        return codes, scales

    src = torch.linspace(-1.0, 1.0, 4 * 64).view(4, 64, 1)
    # Block (0, 0) sits just across the boundary from the kernel's value.
    src[0, :32] *= 448.0 * 2.0**-9 * (1.0 - kernel_error / 2) / src[0, :32].abs().max()
    codes_ref, scales_ref = quantize(src)
    boundary = e8m0_boundary(src, torch.float8_e4m3fn, 32, 1.0)
    assert boundary.nonzero().tolist() == [[0, 0, 0]] and boundary[0, 0] == 2.0**-9

    codes, scales = quantize(src * (1.0 + kernel_error))
    assert scales[0, 0] / scales_ref[0, 0] == (2.0 if kernel_error > 0 else 0.5)
    check(codes_ref, scales_ref)
    check(codes, scales)
    toward = 1 if kernel_error > 0 else -1
    wrong_way, wrong_block = shift(0, -toward)[1], shift(1, toward)[1]
    for bad_codes, bad_scales in [
        shift(1, toward),
        shift(0, 2 * toward),
        shift(0, -toward),
        (codes, scales_ref),
        (codes_ref, scales),
        (codes, wrong_way),
        (codes, wrong_block),
    ]:
        with pytest.raises(AssertionError):
            check(bad_codes, bad_scales)


@pytest.mark.L0
@torch_fork_set_rng(seed=2)
@pytest.mark.parametrize(
    "ab_dtype",
    [
        pytest.param(torch.float4_e2m1fn_x2, id="fp4"),
        pytest.param(torch.float8_e4m3fn, id="fp8"),
    ],
)
def test_grouped_gemm_dglu_dense_wrapper_cache_partial_dynamic_smoke(request, monkeypatch, ab_dtype):
    compile_count, cache_entries = _test_grouped_gemm_dglu_dense_wrapper_dynamic_m_cache_behavior(
        request=request,
        monkeypatch=monkeypatch,
        use_full_dynamic=False,
        ab_dtype=ab_dtype,
    )

    assert compile_count == 1
    assert cache_entries == 1


@pytest.mark.L0
@torch_fork_set_rng(seed=3)
@pytest.mark.parametrize("ab_dtype", [pytest.param(torch.float4_e2m1fn_x2, id="fp4")])
def test_grouped_gemm_dglu_dense_wrapper_cache_full_dynamic_smoke(request, monkeypatch, ab_dtype):
    compile_count, cache_entries = _test_grouped_gemm_dglu_dense_wrapper_dynamic_nk_cache_behavior(
        request=request,
        monkeypatch=monkeypatch,
        ab_dtype=ab_dtype,
    )

    assert compile_count == 1
    assert cache_entries == 1


def _test_grouped_gemm_dglu_dense_wrapper_dynamic_m_cache_behavior(request, monkeypatch, use_full_dynamic, ab_dtype):
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.dglu import api as grouped_gemm_dglu_api
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn optional dependencies not installed")

    if use_full_dynamic:
        monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    else:
        monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "0")

    monkeypatch.setattr(grouped_gemm_dglu_api, "_dglu_wrapper_memo", {})
    grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects.clear()

    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "execute", lambda self, **kwargs: None)
    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "scratch_workspace_bytes", lambda self: 128)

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
        b_major="k",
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
                b_major=cfg["b_major"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                m_aligned=cfg["m_aligned"],
            )
            inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
                tensor_m=inputs["tensor_m"],
                n=cfg["n"],
                l=cfg["l"],
                ab_dtype=cfg["ab_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                generate_dbias=False,
                input_tensors=inputs,
            )

            grouped_gemm_dglu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                c_tensor=inputs["c_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                beta_tensor=inputs["beta_tensor"],
                prob_tensor=inputs["prob_tensor"],
                dprob_tensor=outputs["dprob_tensor"],
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                acc_dtype=cfg["acc_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func="dswiglu",
                current_stream=stream,
            )
    finally:
        cache_entries = len(grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects)
        grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects.clear()

    return compile_count["value"], cache_entries


def _test_grouped_gemm_dglu_dense_wrapper_dynamic_nk_cache_behavior(request, monkeypatch, ab_dtype):
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.dglu import api as grouped_gemm_dglu_api
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn optional dependencies not installed")

    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    monkeypatch.setattr(grouped_gemm_dglu_api, "_dglu_wrapper_memo", {})
    grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects.clear()

    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "execute", lambda self, **kwargs: None)
    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "scratch_workspace_bytes", lambda self: 128)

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
        b_major="k",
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
                b_major=cfg["b_major"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                m_aligned=cfg["m_aligned"],
            )
            inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
                tensor_m=inputs["tensor_m"],
                n=n,
                l=cfg["l"],
                ab_dtype=cfg["ab_dtype"],
                c_dtype=cfg["c_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                generate_dbias=False,
                input_tensors=inputs,
            )

            grouped_gemm_dglu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                c_tensor=inputs["c_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                beta_tensor=inputs["beta_tensor"],
                prob_tensor=inputs["prob_tensor"],
                dprob_tensor=outputs["dprob_tensor"],
                b_tensor=inputs["b_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                acc_dtype=cfg["acc_dtype"],
                d_dtype=cfg["d_dtype"],
                cd_major=cfg["cd_major"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                vector_f32=cfg["vector_f32"],
                m_aligned=cfg["m_aligned"],
                discrete_col_sfd=cfg["discrete_col_sfd"],
                act_func="dswiglu",
                current_stream=stream,
            )
    finally:
        cache_entries = len(grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects)
        grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects.clear()

    return compile_count["value"], cache_entries


# ---------------------------------------------------------------------------
#  Discrete mode: Class API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu"])
def test_grouped_gemm_dglu_discrete_compile_execute_fp4(act_func, use_dynamic_sched, request):
    _test_grouped_gemm_dglu_discrete_compile_execute(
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
@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu"])
@pytest.mark.parametrize("b_major", ["k", "n"])
def test_grouped_gemm_dglu_discrete_compile_execute_fp8(act_func, b_major, use_dynamic_sched, request):
    _test_grouped_gemm_dglu_discrete_compile_execute(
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


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_discrete_compile_execute_with_h(request):
    """sample_h / sample_sfh_col with discrete weights: h and its scales match the reference."""
    _test_grouped_gemm_dglu_discrete_compile_execute(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=32,
        sf_dtype=torch.float8_e8m0fnu,
        vector_f32=True,
        discrete_col_sfd=True,
        act_func="dswiglu",
        use_dynamic_sched=True,
        request=request,
        generate_h=True,
    )


# ---------------------------------------------------------------------------
#  Discrete mode: Wrapper API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu"])
def test_grouped_gemm_dglu_discrete_wrapper_fp4(act_func, use_dynamic_sched, request):
    _test_grouped_gemm_dglu_discrete_wrapper(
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
@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu"])
@pytest.mark.parametrize("b_major", ["k", "n"])
def test_grouped_gemm_dglu_discrete_wrapper_fp8(act_func, b_major, use_dynamic_sched, request):
    _test_grouped_gemm_dglu_discrete_wrapper(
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


def _test_grouped_gemm_dglu_discrete_compile_execute(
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
    generate_dbias=False,
    use_dynamic_sched=False,
    generate_h=False,
):
    try:
        from cudnn import GroupedGemmDgluSm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_dswiglu_init(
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

    inputs = allocate_discrete_dswiglu_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    outputs = allocate_discrete_dswiglu_output_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        num_experts=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        generate_dbias=generate_dbias,
    )
    if generate_h:
        outputs.update(allocate_dglu_h_tensors(inputs["tensor_m"], cfg["n"], cfg["d_dtype"]))

    api = GroupedGemmDgluSm100(
        sample_a=inputs["a_tensor"],
        sample_c=inputs["c_tensor"],
        sample_d_row=outputs["d_row_tensor"],
        sample_d_col=outputs["d_col_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_beta=inputs["beta_tensor"],
        sample_prob=inputs["prob_tensor"],
        sample_dprob=inputs["dprob_tensor"],
        sample_dbias=outputs.get("dbias_tensor"),
        num_experts=len(inputs["b_list"]),
        b_shape=(cfg["n"], cfg["k"]),
        b_dtype=inputs["b_list"][0].dtype,
        sample_sfd_row=outputs.get("sfd_row_tensor"),
        sample_sfd_col=outputs.get("sfd_col_tensor"),
        sample_amax=outputs.get("amax_tensor"),
        sample_norm_const=inputs.get("norm_const_tensor"),
        sample_h=outputs.get("h_tensor"),
        sample_sfh_col=outputs.get("sfh_col_tensor"),
        acc_dtype=cfg["acc_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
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
        c_tensor=inputs["c_tensor"],
        d_row_tensor=outputs["d_row_tensor"],
        d_col_tensor=outputs["d_col_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=inputs["dprob_tensor"],
        dbias_tensor=outputs.get("dbias_tensor"),
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        sfd_row_tensor=outputs.get("sfd_row_tensor"),
        sfd_col_tensor=outputs.get("sfd_col_tensor"),
        amax_tensor=outputs.get("amax_tensor"),
        norm_const_tensor=inputs.get("norm_const_tensor"),
        current_stream=stream,
        workspace=ws(api),
        h_tensor=outputs.get("h_tensor"),
        sfh_col_tensor=outputs.get("sfh_col_tensor"),
    )

    torch.cuda.synchronize()
    check_ref_discrete_dswiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])
    if generate_h and not cfg["skip_ref"]:
        check_ref_dglu_h(inputs, outputs, cfg)


def _test_grouped_gemm_dglu_discrete_wrapper(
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
    generate_dbias=False,
    use_dynamic_sched=False,
    situ_beta1=4.0,
    situ_beta2=25.0,
    deterministic=False,
):
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_dswiglu_init(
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

    inputs = allocate_discrete_dswiglu_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    dprob_runs = []
    try:
        for _ in range(2):  # Run twice to test caching path
            inputs["dprob_tensor"].zero_()
            outputs = grouped_gemm_dglu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                c_tensor=inputs["c_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                beta_tensor=inputs["beta_tensor"],
                prob_tensor=inputs["prob_tensor"],
                dprob_tensor=inputs["dprob_tensor"],
                generate_dbias=generate_dbias,
                b_ptrs=inputs["b_ptrs_tensor"],
                sfb_ptrs=inputs["sfb_ptrs_tensor"],
                n=cfg["n"],
                b_dtype=inputs["b_list"][0].dtype,
                b_major=cfg["b_major"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                acc_dtype=cfg["acc_dtype"],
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
                deterministic=deterministic,
            )
            dprob_runs.append(outputs["dprob_tensor"].clone())
    except (ValueError, NotImplementedError) as e:
        if deterministic:
            # The deterministic cases use configurations the default path supports, so a rejection
            # here is the flag being refused (e.g. a dense-only gate), not an unsupported config.
            raise
        pytest.skip(f"Unsupported testcase: {e}")

    torch.cuda.synchronize()
    if deterministic:
        assert torch.equal(bitwise_bits(dprob_runs[0]), bitwise_bits(dprob_runs[1]))
    check_ref_discrete_dswiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_scheduler_modes
@pytest.mark.parametrize("b_major", ["k", "n"])
def test_grouped_gemm_dglu_deterministic_dprob_discrete(b_major, use_dynamic_sched, request):
    """deterministic=True with discrete weights (MXFP8): bit-exact and reference-correct dprob."""
    run = functools.partial(
        _test_grouped_gemm_dglu_discrete_wrapper,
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
        act_func="dswiglu",
        use_dynamic_sched=use_dynamic_sched,
        request=request,
        b_major=b_major,
        deterministic=True,
    )
    run()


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
@pytest.mark.parametrize("vector_f32", [False, True], ids=["vector-f32-off", "vector-f32-on"])
def test_grouped_gemm_dglu_discrete_wrapper_dsituglu(
    ab_dtype,
    d_dtype,
    sf_dtype,
    sf_vec_size,
    situ_beta1,
    situ_beta2,
    vector_f32,
    request,
):
    """Exercise dSiTU-GLU layouts and its activation-specific vectorization policy."""

    _test_grouped_gemm_dglu_discrete_wrapper(
        ab_dtype=ab_dtype,
        c_dtype=torch.bfloat16,
        d_dtype=d_dtype,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=False,
        act_func="dsituglu",
        request=request,
        b_major="k",
        situ_beta1=situ_beta1,
        situ_beta2=situ_beta2,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_discrete_compile_execute_with_dbias(request):
    _test_grouped_gemm_dglu_discrete_compile_execute(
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
        act_func="dswiglu",
        request=request,
        generate_dbias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_discrete_wrapper_with_dbias(request):
    _test_grouped_gemm_dglu_discrete_wrapper(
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
        act_func="dswiglu",
        request=request,
        generate_dbias=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=4)
def test_grouped_gemm_dglu_discrete_wrapper_cache_dynamic_m_smoke(request, monkeypatch):
    compile_count, cache_entries = _test_grouped_gemm_dglu_discrete_wrapper_dynamic_m_cache_behavior(
        request=request,
        monkeypatch=monkeypatch,
    )

    assert compile_count == 1
    assert cache_entries == 1


def _test_grouped_gemm_dglu_discrete_wrapper_dynamic_m_cache_behavior(request, monkeypatch):
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cudnn.gemm.cutedsl.grouped.dglu import api as grouped_gemm_dglu_api
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn optional dependencies not installed")

    monkeypatch.setattr(grouped_gemm_dglu_api, "_dglu_wrapper_memo", {})
    grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects.clear()

    compile_count = {"value": 0}
    original_compile = grouped_gemm_dglu_api.GroupedGemmDgluSm100.compile

    def counted_compile(self):
        compile_count["value"] += 1
        return original_compile(self)

    monkeypatch.setattr(grouped_gemm_dglu_api.GroupedGemmDgluSm100, "compile", counted_compile)

    cfg = discrete_dswiglu_init(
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
        act_func="dswiglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    try:
        for group_m in DYNAMIC_SHAPES_M_VALUES:
            inputs = allocate_discrete_dswiglu_input_tensors(
                n=cfg["n"],
                k=cfg["k"],
                num_experts=cfg["l"],
                group_m_list=[group_m] * cfg["l"],
                ab_dtype=cfg["ab_dtype"],
                c_dtype=cfg["c_dtype"],
                sf_dtype=cfg["sf_dtype"],
                sf_vec_size=cfg["sf_vec_size"],
                m_aligned=cfg["m_aligned"],
                b_major=cfg["b_major"],
            )
            inputs["dprob_tensor"].zero_()

            grouped_gemm_dglu_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                c_tensor=inputs["c_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                padded_offsets=inputs["padded_offsets_tensor"],
                alpha_tensor=inputs["alpha_tensor"],
                beta_tensor=inputs["beta_tensor"],
                prob_tensor=inputs["prob_tensor"],
                dprob_tensor=inputs["dprob_tensor"],
                b_ptrs=inputs["b_ptrs_tensor"],
                sfb_ptrs=inputs["sfb_ptrs_tensor"],
                n=cfg["n"],
                b_dtype=cfg["ab_dtype"],
                b_major=cfg["b_major"],
                norm_const_tensor=inputs.get("norm_const_tensor"),
                acc_dtype=cfg["acc_dtype"],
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
        cache_entries = len(grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects)
        grouped_gemm_dglu_api._cache_of_GroupedGemmDgluSm100Objects.clear()

    return compile_count["value"], cache_entries


# ---------------------------------------------------------------------------
#  Linear-offset plumbing tests (act_func="dgeglu")
# ---------------------------------------------------------------------------
#
# The backward kernel computes
#     dx_gate = x_gate_filter * g * sigmoid_out * (1 + 1.702 * y_gate * (1 - sigmoid_out)) * (y_up + linear_offset)
#     dx_up   = x_up_filter   * g * y_gate * sigmoid_out
#     prob_grad += y_gate * sigmoid_out * (y_up + linear_offset) * fc2_dgrad
# with y_gate / y_up taken from interleaved 32-column blocks of the forward
# activation tensor C (and clamped to [-7.0, 7.0] / [..., 7.0] inside the
# kernel). Because dx_up is independent of ``linear_offset``, varying
# ``linear_offset`` while keeping every other input fixed must leave the
# "up" 32-column blocks of d_row / d_col exactly unchanged. The "gate"
# blocks must change, and ``dprob_tensor`` must also change.


def _interleaved_block_indices(n_out: int, device) -> "tuple[torch.Tensor, torch.Tensor]":
    group = 32
    assert n_out % group == 0 and (n_out // group) % 2 == 0
    cols = torch.arange(n_out, device=device)
    block_cols = cols.view(n_out // group, group)
    return block_cols[0::2].reshape(-1), block_cols[1::2].reshape(-1)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("linear_offset", [0.5, 1.0])
def test_grouped_gemm_dglu_discrete_wrapper_linear_offset_dgeglu(linear_offset, request):
    """Verify ``linear_offset`` correctly reaches the backward kernel.

    Plumbing checks performed:

    * ``dx_up`` (odd 32-column blocks of ``d_row_tensor``) is independent of
      ``linear_offset`` and must be bit-identical between a run with
      ``linear_offset=0.0`` and a run with the parameterized value.
    * ``dx_gate`` (even 32-column blocks) and ``dprob_tensor`` must differ
      between the two runs (otherwise the kernel ignored the new value).
    """
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_dswiglu_init(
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
        act_func="dgeglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    inputs = allocate_discrete_dswiglu_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    common_kwargs = dict(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        acc_dtype=cfg["acc_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="dgeglu",
        current_stream=stream,
    )

    try:
        # First run: linear_offset = 0.0
        inputs["dprob_tensor"].zero_()
        dprob_zero_in = inputs["dprob_tensor"]
        out_zero = grouped_gemm_dglu_wrapper_sm100(
            dprob_tensor=dprob_zero_in,
            linear_offset=0.0,
            **common_kwargs,
        )
        torch.cuda.synchronize()
        d_row_zero = out_zero["d_row_tensor"].clone()
        dprob_zero = out_zero["dprob_tensor"].clone()

        # Second run: linear_offset = parameterized value, with a freshly zeroed dprob
        inputs["dprob_tensor"].zero_()
        out_offset = grouped_gemm_dglu_wrapper_sm100(
            dprob_tensor=inputs["dprob_tensor"],
            linear_offset=linear_offset,
            **common_kwargs,
        )
        torch.cuda.synchronize()
        d_row_offset = out_offset["d_row_tensor"].clone()
        dprob_offset = out_offset["dprob_tensor"].clone()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    n_out = 2 * cfg["n"]
    gate_idx, up_idx = _interleaved_block_indices(n_out, d_row_zero.device)

    # dx_up does not depend on linear_offset -> must be bit-identical
    torch.testing.assert_close(
        d_row_zero[:valid_m].index_select(1, up_idx).cpu(),
        d_row_offset[:valid_m].index_select(1, up_idx).cpu(),
        atol=0.0,
        rtol=0.0,
    )

    # dx_gate must move with linear_offset (otherwise the kernel ignored it).
    gate_zero = d_row_zero[:valid_m].index_select(1, gate_idx).float()
    gate_offset = d_row_offset[:valid_m].index_select(1, gate_idx).float()
    assert not torch.equal(gate_zero, gate_offset), "dx_gate did not change when linear_offset was varied"

    # dprob also picks up linear_offset (it must differ unless prob_tensor or
    # forward activations happen to be identically zero, which would be a
    # degenerate test setup).
    assert not torch.equal(dprob_zero, dprob_offset), "dprob did not change when linear_offset was varied"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_discrete_wrapper_linear_offset_default_dgeglu_is_one(request):
    """Default ``linear_offset=None`` must reproduce ``linear_offset=1.0`` for dgeglu.

    Mirrors the forward-side default test to guard the documented backwards-
    compatibility behavior.
    """
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_dswiglu_init(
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
        act_func="dgeglu",
        b_major="k",
    )

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    inputs = allocate_discrete_dswiglu_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    common_kwargs = dict(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        acc_dtype=cfg["acc_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="dgeglu",
        current_stream=stream,
    )

    try:
        inputs["dprob_tensor"].zero_()
        out_default = grouped_gemm_dglu_wrapper_sm100(
            dprob_tensor=inputs["dprob_tensor"],
            **common_kwargs,
        )
        torch.cuda.synchronize()
        d_row_default = out_default["d_row_tensor"].clone()
        dprob_default = out_default["dprob_tensor"].clone()

        inputs["dprob_tensor"].zero_()
        out_one = grouped_gemm_dglu_wrapper_sm100(
            dprob_tensor=inputs["dprob_tensor"],
            linear_offset=1.0,
            **common_kwargs,
        )
        torch.cuda.synchronize()
        d_row_one = out_one["d_row_tensor"].clone()
        dprob_one = out_one["dprob_tensor"].clone()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    torch.testing.assert_close(
        d_row_default[:valid_m].cpu(),
        d_row_one[:valid_m].cpu(),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        dprob_default[:valid_m].cpu(),
        dprob_one[:valid_m].cpu(),
        atol=0.0,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
#  Alpha + clamp plumbing tests (act_func="dgeglu")
# ---------------------------------------------------------------------------


def _run_dgeglu_wrapper(request, *, alpha, glu_clamp_max, glu_clamp_min, linear_offset, cfg=None, inputs=None):
    """Helper: run grouped_gemm_dglu_wrapper_sm100 with act_func="dgeglu" once.

    If *cfg* and *inputs* are supplied they are reused (no fresh allocation),
    allowing callers to compare runs that differ only in runtime knobs.
    """

    from cudnn import grouped_gemm_dglu_wrapper_sm100
    from cuda.bindings import driver as cuda

    if cfg is None:
        cfg = discrete_dswiglu_init(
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
            act_func="dgeglu",
            b_major="k",
        )

    if inputs is None:
        inputs = allocate_discrete_dswiglu_input_tensors(
            n=cfg["n"],
            k=cfg["k"],
            num_experts=cfg["l"],
            group_m_list=cfg["group_m_list"],
            ab_dtype=cfg["ab_dtype"],
            c_dtype=cfg["c_dtype"],
            sf_dtype=cfg["sf_dtype"],
            sf_vec_size=cfg["sf_vec_size"],
            m_aligned=cfg["m_aligned"],
            b_major=cfg["b_major"],
        )

    inputs["dprob_tensor"].zero_()

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    out = grouped_gemm_dglu_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=inputs["dprob_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        acc_dtype=cfg["acc_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="dgeglu",
        linear_offset=linear_offset,
        geglu_alpha=alpha,
        glu_clamp_max=glu_clamp_max,
        glu_clamp_min=glu_clamp_min,
        current_stream=stream,
    )
    torch.cuda.synchronize()
    return cfg, inputs, out


def _make_dgeglu_clamp_sensitive_inputs(inputs, n):
    n_out = 2 * n
    gate_idx, up_idx = _interleaved_block_indices(n_out, inputs["c_tensor"].device)

    with torch.no_grad():
        inputs["alpha_tensor"].fill_(1.0)
        inputs["beta_tensor"].fill_(1.0)
        inputs["prob_tensor"].fill_(1.0)

        inputs["c_tensor"][:, gate_idx, :] = 3.0
        inputs["c_tensor"][:, up_idx, :] = 1.0


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("alpha", [1.0, 1.702, 2.0])
def test_grouped_gemm_dglu_discrete_wrapper_alpha_dgeglu(alpha, request):
    """Verify that varying ``geglu_alpha`` reaches the backward kernel.

    ``dx_up = g * y_gate * sigmoid(alpha * y_gate)`` depends on ``alpha`` only
    through ``sigmoid(alpha * y_gate)``, while ``dx_gate`` and ``dprob``
    additionally pick up the ``(1 + alpha * y_gate * (1 - sigmoid))`` factor.
    Two runs differing only in ``alpha`` must produce different ``d_row``
    tensors and different ``dprob`` outputs (otherwise ``alpha`` was ignored).
    """
    try:
        import cudnn  # noqa: F401
        from cuda.bindings import driver as cuda  # noqa: F401
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    try:
        cfg, inputs, out_a = _run_dgeglu_wrapper(
            request,
            alpha=alpha,
            glu_clamp_max=7.0,
            glu_clamp_min=-7.0,
            linear_offset=1.0,
        )
        d_row_a = out_a["d_row_tensor"].clone()
        dprob_a = out_a["dprob_tensor"].clone()

        _, _, out_b = _run_dgeglu_wrapper(
            request,
            alpha=1.0 if alpha != 1.0 else 2.5,
            glu_clamp_max=7.0,
            glu_clamp_min=-7.0,
            linear_offset=1.0,
            cfg=cfg,
            inputs=inputs,
        )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    assert not torch.equal(
        d_row_a[:valid_m].float().cpu(),
        out_b["d_row_tensor"][:valid_m].float().cpu(),
    ), "d_row did not change when alpha was varied"
    assert not torch.equal(
        dprob_a[:valid_m].float().cpu(),
        out_b["dprob_tensor"][:valid_m].float().cpu(),
    ), "dprob did not change when alpha was varied"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("glu_clamp_max", [3.5, 7.0, 1.0e6])
def test_grouped_gemm_dglu_discrete_wrapper_clamp_max_dgeglu(glu_clamp_max, request):
    """Verify that varying ``glu_clamp_max`` reaches the backward kernel.

    Two runs differing only in ``glu_clamp_max`` must produce different
    gradient outputs (otherwise the clamp/mask was ignored). The very-large
    ``1.0e6`` value exercises the "effectively no clamp" path; ``3.5``
    saturates a meaningful fraction of the inputs.
    """
    try:
        import cudnn  # noqa: F401
        from cuda.bindings import driver as cuda  # noqa: F401
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    try:
        cfg, inputs, _ = _run_dgeglu_wrapper(
            request,
            alpha=1.702,
            glu_clamp_max=7.0,
            glu_clamp_min=-7.0,
            linear_offset=1.0,
        )
        _make_dgeglu_clamp_sensitive_inputs(inputs, cfg["n"])

        _, _, out_a = _run_dgeglu_wrapper(
            request,
            alpha=1.702,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=-glu_clamp_max,
            linear_offset=1.0,
            cfg=cfg,
            inputs=inputs,
        )
        d_row_a = out_a["d_row_tensor"].clone()

        _, _, out_b = _run_dgeglu_wrapper(
            request,
            alpha=1.702,
            glu_clamp_max=2.0 if glu_clamp_max != 2.0 else 5.0,
            glu_clamp_min=-(2.0 if glu_clamp_max != 2.0 else 5.0),
            linear_offset=1.0,
            cfg=cfg,
            inputs=inputs,
        )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    assert not torch.equal(
        d_row_a[:valid_m].float().cpu(),
        out_b["d_row_tensor"][:valid_m].float().cpu(),
    ), "d_row did not change when glu_clamp_max was varied"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_discrete_wrapper_alpha_default_is_1702(request):
    """Default ``geglu_alpha`` / clamp values must reproduce the explicit defaults."""
    try:
        from cudnn import grouped_gemm_dglu_wrapper_sm100
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("cudnn optional dependencies not installed")

    cfg = discrete_dswiglu_init(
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
        act_func="dgeglu",
        b_major="k",
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    inputs = allocate_discrete_dswiglu_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        num_experts=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
        b_major=cfg["b_major"],
    )

    common_kwargs = dict(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        b_ptrs=inputs["b_ptrs_tensor"],
        sfb_ptrs=inputs["sfb_ptrs_tensor"],
        n=cfg["n"],
        b_dtype=inputs["b_list"][0].dtype,
        b_major=cfg["b_major"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        acc_dtype=cfg["acc_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="dgeglu",
        linear_offset=1.0,
        current_stream=stream,
    )

    try:
        inputs["dprob_tensor"].zero_()
        out_default = grouped_gemm_dglu_wrapper_sm100(
            dprob_tensor=inputs["dprob_tensor"],
            **common_kwargs,
        )
        torch.cuda.synchronize()
        d_row_default = out_default["d_row_tensor"].clone()
        dprob_default = out_default["dprob_tensor"].clone()

        inputs["dprob_tensor"].zero_()
        out_explicit = grouped_gemm_dglu_wrapper_sm100(
            dprob_tensor=inputs["dprob_tensor"],
            geglu_alpha=1.702,
            glu_clamp_max=7.0,
            glu_clamp_min=-7.0,
            **common_kwargs,
        )
        torch.cuda.synchronize()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    valid_m = inputs["valid_m"]
    torch.testing.assert_close(
        d_row_default[:valid_m].cpu(),
        out_explicit["d_row_tensor"][:valid_m].cpu(),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        dprob_default[:valid_m].cpu(),
        out_explicit["dprob_tensor"][:valid_m].cpu(),
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_single_group_runtime_offsets(request):
    """The single-group kernel derives padded_offsets=[M] instead of loading the input value."""

    def invalidate_runtime_offset(inputs, _cfg):
        inputs["padded_offsets_tensor"].zero_()

    _test_grouped_gemm_dglu_dense_wrapper(
        ab_dtype=torch.float8_e4m3fn,
        c_dtype=torch.bfloat16,
        d_dtype=torch.float8_e4m3fn,
        b_major="k",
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


def _dglu_nvfp4_inputs(request, sf_vec_size=16, sf_dtype=torch.float8_e4m3fn, ab_dtype=torch.float4_e2m1fn_x2):
    cfg = grouped_gemm_swiglu_init(
        request=request,
        ab_dtype=ab_dtype,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=False,
        discrete_col_sfd=False,
        b_major="k",
    )
    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        b_major=cfg["b_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
    )
    inputs, outputs = allocate_grouped_gemm_dswiglu_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        l=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        generate_dbias=False,
        input_tensors=inputs,
    )
    return cfg, inputs, outputs


def _run_dglu_wrapper(cfg, inputs, outputs, sf_fp8_dtype_override):
    """Call the wrapper directly; the harnesses turn ValueError into a skip."""
    outputs["dprob_tensor"].zero_()
    return cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=outputs["dprob_tensor"],
        generate_dbias=False,
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        acc_dtype=cfg["acc_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        act_func="dswiglu",
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize(
    "sf_fp8_dtype_override,overrides,expected",
    [
        pytest.param("e5m3", dict(sf_vec_size=32, sf_dtype=torch.float8_e8m0fnu), "requires the NVFP4 recipe", id="mxfp4_e8m0_carrier"),
        pytest.param(
            "e5m3",
            dict(ab_dtype=torch.float8_e4m3fn, sf_vec_size=32, sf_dtype=torch.float8_e8m0fnu),
            "requires the NVFP4 recipe",
            id="fp8_ab",
        ),
        pytest.param("e4m3", {}, "sf_fp8_dtype_override must be", id="e4m3_is_not_an_override"),
        pytest.param("e5m2", {}, "sf_fp8_dtype_override must be", id="unknown_format"),
    ],
)
def test_grouped_gemm_dglu_rejects_unsupported_sf_fp8_dtype(request, sf_fp8_dtype_override, overrides, expected):
    """e5m3 is only reachable through the Rubin FP4xFP4 atom with e4m3-carried scales."""
    if sf_fp8_dtype_override == "e5m3":
        _skip_unless_e5m3_supported()
    cfg, inputs, outputs = _dglu_nvfp4_inputs(request, **overrides)
    with pytest.raises(ValueError, match=expected):
        _run_dglu_wrapper(cfg, inputs, outputs, sf_fp8_dtype_override)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_e5m3_is_not_cached_as_e4m3(request):
    """sf_fp8_dtype_override must take part in the compile cache key.

    Identical scale-factor bytes decode differently under E4M3 and UE5M3, so if
    the override were missing from the key the second call would reuse the first
    kernel and silently return E4M3 results.
    """
    _skip_unless_e5m3_supported()
    cfg, inputs, outputs = _dglu_nvfp4_inputs(request)
    d_e4m3 = _run_dglu_wrapper(cfg, inputs, outputs, None)["d_row_tensor"].float().clone()
    d_e5m3 = _run_dglu_wrapper(cfg, inputs, outputs, "e5m3")["d_row_tensor"].float().clone()
    torch.cuda.synchronize()
    assert not torch.equal(
        d_e4m3, d_e5m3
    ), "e5m3 and e4m3 produced identical output from identical scale-factor bytes; sf_fp8_dtype_override is likely missing from the compile cache key"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_dglu_bf16_rejects_sf_fp8_dtype_override():
    """The BF16 backend has no scale factors, so any explicit override is an error.

    The None case matters as much as the rejection: it pins down that merely
    adding the parameter did not break BF16 dispatch.
    """
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU BF16 kernel.")
    problem = make_grouped_gemm_dglu_bf16_problem(discrete=False, b_major="k")
    kwargs = dict(
        a_tensor=problem["a"],
        c_tensor=problem["c"],
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=problem["prob"],
        dprob_tensor=problem["dprob"],
        d_dtype=torch.bfloat16,
        b_tensor=problem["b"],
        sfb_tensor=None,
    )
    # None is accepted and dispatches to BF16 as usual.
    cudnn.grouped_gemm_dglu_wrapper_sm100(**kwargs, sf_fp8_dtype_override=None)
    with pytest.raises(ValueError, match="BF16 forbids scale control sf_fp8_dtype_override"):
        cudnn.grouped_gemm_dglu_wrapper_sm100(**kwargs, sf_fp8_dtype_override="e5m3")


# =============================================================================
# Focused Rubin MXFP8 clamped GLU regression tests
# =============================================================================


@pytest.fixture
def require_rubin_mxfp8():
    """Gate only the explicitly marked Rubin regressions, not the generic suite."""
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Requires Rubin SM107")


def _make_rubin_mxfp8_dglu_api(p, parameters, vector_f32):
    api = cudnn.GroupedGemmDgluSm100(
        sample_a=p["a"],
        sample_c=p["c"],
        sample_d_row=p["d_row"],
        sample_d_col=p["d_col"],
        sample_sfa=p["sfa"],
        sample_padded_offsets=p["offsets"],
        sample_alpha=p["alpha"],
        sample_beta=p["beta"],
        sample_prob=p["prob"],
        sample_dprob=p["dprob"],
        sample_sfd_row=p["sfd_row"],
        sample_sfd_col=p["sfd_col"],
        sample_amax=p["amax"],
        sample_norm_const=p["norm"],
        act_func="dgeglu",
        sf_vec_size=32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        vector_f32=vector_f32,
        **rubin_mxfp8_weight_arguments(p, samples=True),
        **parameters,
    )
    assert api.check_support()
    assert api._implementation._is_rubin_kernel
    assert api._implementation._kernel.__module__.endswith("moe_blockscaled_grouped_gemm_dglu_rubin")
    api.compile()
    return api


def _execute_rubin_mxfp8_dglu(api, p):
    from cuda.bindings import driver as cuda

    p["dprob"].zero_()
    p["amax"].fill_(float("-inf"))
    api.execute(
        a_tensor=p["a"],
        c_tensor=p["c"],
        d_row_tensor=p["d_row"],
        d_col_tensor=p["d_col"],
        sfa_tensor=p["sfa"],
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        beta_tensor=p["beta"],
        prob_tensor=p["prob"],
        dprob_tensor=p["dprob"],
        sfd_row_tensor=p["sfd_row"],
        sfd_col_tensor=p["sfd_col"],
        amax_tensor=p["amax"],
        norm_const_tensor=p["norm"],
        workspace=ws(api, p["a"].device),
        current_stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **rubin_mxfp8_weight_arguments(p),
    )
    torch.cuda.synchronize()


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L0
@pytest.mark.parametrize("parameters", [RUBIN_MXFP8_DSV4, {}], ids=["dsv4", "default-nonunit-gemm-alpha"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_dgeglu_smoke(parameters):
    p = make_rubin_mxfp8_dglu_problem(discrete=False)
    api = _make_rubin_mxfp8_dglu_api(p, parameters, vector_f32=False)
    _execute_rubin_mxfp8_dglu(api, p)
    check_rubin_mxfp8_dglu_quantized(p, parameters)


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L1
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("vector_f32", [False, True], ids=["scalar", "packed"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_dgeglu_gradients(discrete, vector_f32, monkeypatch):
    import cutlass.cute as cute

    p = make_rubin_mxfp8_dglu_problem(discrete=discrete)
    for parameters in (RUBIN_MXFP8_DSV4, RUBIN_MXFP8_DEFAULTS, RUBIN_MXFP8_CUSTOM):
        api = _make_rubin_mxfp8_dglu_api(p, parameters, vector_f32)
        _execute_rubin_mxfp8_dglu(api, p)
        check_rubin_mxfp8_dglu_quantized(p, parameters)
        saved = p["d_row"].clone()
        saved_dprob = p["dprob"].clone()
        compiled = api._implementation._compiled_kernel

        def unexpected_compile(*args, **kwargs):
            pytest.fail("Executing the same specialized dGLU object must reuse its kernel")

        with monkeypatch.context() as scope:
            scope.setattr(cute, "compile", unexpected_compile)
            p["beta"].mul_(2.0)
            _execute_rubin_mxfp8_dglu(api, p)
        torch.testing.assert_close(p["d_row"].float(), saved.float(), rtol=0, atol=0)
        torch.testing.assert_close(p["dprob"], saved_dprob, rtol=2e-6, atol=2e-4)
        assert api._implementation._compiled_kernel is compiled


@pytest.mark.usefixtures("require_rubin_mxfp8")
@pytest.mark.L1
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@torch_fork_set_rng(seed=0)
def test_rubin_mxfp8_clamped_dgeglu_wrapper_quantization_cache(discrete, monkeypatch):
    from cuda.bindings import driver as cuda
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    p = make_rubin_mxfp8_dglu_problem(discrete=discrete)
    monkeypatch.setattr(dglu_api, "_cache_of_GroupedGemmDgluSm100Objects", {})
    monkeypatch.setattr(dglu_api, "_dglu_wrapper_memo", {})
    original_compile = cudnn.GroupedGemmDgluSm100.compile
    compile_count = 0

    def count_compile(self, *args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return original_compile(self, *args, **kwargs)

    monkeypatch.setattr(cudnn.GroupedGemmDgluSm100, "compile", count_compile)
    weights = rubin_mxfp8_weight_arguments(p)
    if discrete:
        weights.update(n=p["n"], b_dtype=p["a"].dtype)
    common = dict(
        a_tensor=p["a"],
        c_tensor=p["c"],
        sfa_tensor=p["sfa"],
        padded_offsets=p["offsets"],
        alpha_tensor=p["alpha"],
        beta_tensor=p["beta"],
        prob_tensor=p["prob"],
        dprob_tensor=p["dprob"],
        norm_const_tensor=p["norm"],
        d_dtype=torch.float8_e4m3fn,
        act_func="dgeglu",
        sf_vec_size=32,
        cluster_shape_mn=(2, 1),
        vector_f32=True,
        current_stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **weights,
    )
    for parameters, expected_compiles in ((RUBIN_MXFP8_DSV4, 1), ({}, 2), (RUBIN_MXFP8_CUSTOM, 3), (RUBIN_MXFP8_DSV4, 3), (RUBIN_MXFP8_DEFAULTS, 3)):
        p["dprob"].zero_()
        output = cudnn.grouped_gemm_dglu_wrapper_sm100(**common, **parameters)
        torch.cuda.synchronize()
        assert compile_count == expected_compiles, "dGLU cache must specialize parameter values and reuse repeated configurations"
        for name in ("d_row", "d_col", "sfd_row", "sfd_col"):
            p[name] = output[f"{name}_tensor"]
        p["amax"] = output["amax_tensor"]
        check_rubin_mxfp8_dglu_quantized(p, parameters)


# ---------------------------------------------------------------------------
#  Deterministic dprob (block-scaled wrapper)
# ---------------------------------------------------------------------------

_DGLU_FP8_ARGS = (torch.float8_e4m3fn, torch.bfloat16, torch.float8_e4m3fn, 32, torch.float8_e8m0fnu, False, True)


def _build_dglu_case(request, ab_dtype, c_dtype, d_dtype, sf_vec_size, sf_dtype, vector_f32, discrete_col_sfd, overrides=None):
    cfg = grouped_gemm_swiglu_init(
        request=request,
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major="n",
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        cluster_shape_mn=(2, 1),
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        vector_f32=vector_f32,
        discrete_col_sfd=discrete_col_sfd,
        b_major="k",
    )
    cfg = _apply_grouped_gemm_cfg_overrides(cfg, overrides)
    inputs = allocate_grouped_gemm_input_tensors(
        n=cfg["n"],
        k=cfg["k"],
        l=cfg["l"],
        group_m_list=cfg["group_m_list"],
        ab_dtype=cfg["ab_dtype"],
        b_major=cfg["b_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        m_aligned=cfg["m_aligned"],
    )
    inputs, _ = allocate_grouped_gemm_dswiglu_tensors(
        tensor_m=inputs["tensor_m"],
        n=cfg["n"],
        l=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
        input_tensors=inputs,
    )
    return inputs, cfg


def _run_dglu_case(case, use_dynamic_sched=False, **kwargs):
    """One wrapper call on a fresh, zeroed dprob (dprob is caller-owned and accumulated into)."""
    inputs, cfg = case
    dprob = torch.zeros_like(inputs["prob_tensor"])
    return cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=dprob,
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        norm_const_tensor=inputs.get("norm_const_tensor"),
        acc_dtype=cfg["acc_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        vector_f32=cfg["vector_f32"],
        m_aligned=cfg["m_aligned"],
        discrete_col_sfd=cfg["discrete_col_sfd"],
        use_dynamic_sched=use_dynamic_sched,
        **kwargs,
    )


def _assert_dprob_deterministic(case, use_dynamic_sched, dprob_tol=1e-4):
    inputs, cfg = case
    try:
        baseline = _run_dglu_case(case, use_dynamic_sched=use_dynamic_sched, deterministic=False)
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")
    deterministic = _run_dglu_case(case, use_dynamic_sched=use_dynamic_sched, deterministic=True)
    torch.cuda.synchronize()
    # Bit-exact run to run; same values as the default path up to fp32 reordering; and the
    # other outputs untouched.
    assert_bitwise_runs(lambda: (_run_dglu_case(case, use_dynamic_sched=use_dynamic_sched, deterministic=True)["dprob_tensor"],), label="dglu dprob")
    torch.testing.assert_close(deterministic["dprob_tensor"], baseline["dprob_tensor"], rtol=dprob_tol, atol=dprob_tol)
    assert torch.equal(bitwise_bits(deterministic["d_row_tensor"]), bitwise_bits(baseline["d_row_tensor"]))
    check_ref_grouped_gemm_dswiglu(inputs, deterministic, cfg, skip_ref=cfg["skip_ref"])
    return deterministic


@pytest.mark.L0
@torch_fork_set_rng(seed=17)
@pytest.mark.parametrize("use_dynamic_sched", [False, True], ids=["static_sched", "dynamic_sched"])
def test_grouped_gemm_dglu_deterministic_dprob(request, use_dynamic_sched):
    """Check deterministic dprob on the SM100 and SM107 block-scaled kernels."""
    case = _build_dglu_case(request, *_DGLU_FP8_ARGS)
    _assert_dprob_deterministic(case, use_dynamic_sched)

    # The default 256x256 tile overlaps the accumulator, so the per-subtile ordering is compiled in.
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    kernels = [
        o._implementation._kernel_obj for o in dglu_api._cache_of_GroupedGemmDgluSm100Objects.values() if getattr(o._implementation, "_deterministic", False)
    ]
    # The cache is module-wide: BF16 kernels from earlier tests in this worker have no dprob slots.
    assert any(getattr(k, "dprob_slot_parking", False) for k in kernels)


@pytest.mark.L1
@torch_fork_set_rng(seed=23)
@pytest.mark.parametrize("use_dynamic_sched", [False, True], ids=["static_sched", "dynamic_sched"])
def test_grouped_gemm_dglu_deterministic_dprob_at_scale(request, use_dynamic_sched):
    """DSv3-like shape (n=2048, 8 experts x 1024 tokens), where the default path's dprob
    differs from launch to launch, so the bitwise check above can actually fail."""
    case = _build_dglu_case(request, *_DGLU_FP8_ARGS, overrides={"n": 2048, "group_m_list": [1024] * 8})
    # dprob sums n terms, so fp32 reordering against the (itself run-to-run varying) default path
    # grows with n: 1e-4 is calibrated at n=512, and here 2-3 elements in 8192 land at ~5e-4.
    # A dropped partial would move dprob by tens of percent. Same bound as the dsReLU test (#521).
    _assert_dprob_deterministic(case, use_dynamic_sched, dprob_tol=1e-3)


@pytest.mark.L0
@torch_fork_set_rng(seed=29)
def test_grouped_gemm_dglu_deterministic_unsupported(request):
    """Configurations the flag does not cover raise instead of silently running the atomic path."""
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU.")
    case = _build_dglu_case(request, *_DGLU_FP8_ARGS)
    with pytest.raises(NotImplementedError):
        _run_dglu_case(case, deterministic=True, generate_dbias=True)

    problem = make_grouped_gemm_dglu_bf16_problem(discrete=False, b_major="k")
    with pytest.raises(NotImplementedError, match="without dbias"):
        cudnn.grouped_gemm_dglu_wrapper_sm100(
            a_tensor=problem["a"],
            c_tensor=problem["c"],
            sfa_tensor=None,
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            beta_tensor=problem["beta"],
            prob_tensor=problem["prob"],
            dprob_tensor=problem["dprob"],
            b_tensor=problem["b"],
            sfb_tensor=None,
            generate_dbias=True,
            d_dtype=torch.bfloat16,
            deterministic=True,
        )


# ---------------------------------------------------------------------------
#  dbias: launch-stream ordering and cache keying
# ---------------------------------------------------------------------------


@pytest.mark.L0
@torch_fork_set_rng(seed=31)
def test_grouped_gemm_dglu_dbias_init_on_launch_stream(request):
    """dbias must be zeroed on the launch stream. Keep torch's current stream busy and launch on
    another one: if the zero-fill is queued behind the busy stream, it lands after the kernel and
    wipes the result."""
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU.")
    from cuda.bindings import driver as cuda

    case = _build_dglu_case(request, *_DGLU_FP8_ARGS)
    expected = _run_dglu_case(case, generate_dbias=True)["dbias_tensor"]  # also compiles, so the timed call below does not
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    torch.cuda._sleep(200_000_000)  # torch's current stream stays busy while the side-stream call is issued
    actual = _run_dglu_case(case, generate_dbias=True, current_stream=cuda.CUstream(side.cuda_stream))["dbias_tensor"]
    torch.cuda.synchronize()
    assert torch.count_nonzero(expected).item() > 0
    assert torch.equal(actual, expected)


@pytest.mark.L0
@torch_fork_set_rng(seed=37)
def test_grouped_gemm_dglu_dbias_cache_keys_on_n(request, monkeypatch):
    """The compiled dbias descriptor bakes n, so under the default full-dynamic cache key a call
    with a new n must compile its own kernel instead of reusing the one built for another n."""
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM dGLU.")
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    monkeypatch.setattr(dglu_api, "_cache_of_GroupedGemmDgluSm100Objects", {})
    monkeypatch.setattr(dglu_api, "_dglu_wrapper_memo", {})
    _run_dglu_case(_build_dglu_case(request, *_DGLU_FP8_ARGS, overrides={"n": 512}), generate_dbias=True)
    inputs, cfg = case = _build_dglu_case(request, *_DGLU_FP8_ARGS, overrides={"n": 768})
    outputs = _run_dglu_case(case, generate_dbias=True)
    torch.cuda.synchronize()
    assert len(dglu_api._cache_of_GroupedGemmDgluSm100Objects) == 2
    check_ref_grouped_gemm_dswiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])


# ---------------------------------------------------------------------------
#  Optional h output (MXFP8 dSwiGLU, SM100/103/107): wrapper and rejections
# ---------------------------------------------------------------------------


def _skip_unless_h_supported():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("the h output requires SM100/103/107")


@pytest.mark.L0
@torch_fork_set_rng(seed=41)
@pytest.mark.parametrize("dynamic_mnkl", ["1", "0"], ids=["dynamic_mnkl", "static_mnkl"])
def test_grouped_gemm_dglu_wrapper_generate_h(request, monkeypatch, dynamic_mnkl):
    """generate_h=True with the deterministic dprob returns the default results unchanged (dprob to FP32 rounding) plus
    h_tensor and sfh_col_tensor (checked against the reference), from one plan keyed as the default plan plus "h" that a
    call with other data reuses."""
    _skip_unless_h_supported()
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", dynamic_mnkl)
    monkeypatch.setattr(dglu_api, "_cache_of_GroupedGemmDgluSm100Objects", {})
    monkeypatch.setattr(dglu_api, "_dglu_wrapper_memo", {})
    cache = dglu_api._cache_of_GroupedGemmDgluSm100Objects
    plans = None
    for _ in range(2):
        inputs, cfg = case = _build_dglu_case(request, *_DGLU_FP8_ARGS)
        default = _run_dglu_case(case, deterministic=True)
        outputs = _run_dglu_case(case, deterministic=True, generate_h=True)
        torch.cuda.synchronize()
        assert list(outputs.keys()) == list(default.keys()) + ["h_tensor", "sfh_col_tensor"]
        (default_key,) = [key for key in cache if key[-1] != "h"]
        assert set(cache) == {default_key, (*default_key, "h")}
        if plans is None:
            plans = dict(cache)
        assert all(cache[key] is plan for key, plan in plans.items()), "the second call reuses both plans"
        for name in ("d_row_tensor", "d_col_tensor", "sfd_row_tensor", "sfd_col_tensor"):
            assert torch.equal(bitwise_bits(outputs[name]), bitwise_bits(default[name])), f"{name} changes with h"
        # dprob sums products of large terms, so FP32 rounding is relative to the largest of them.
        dprob_atol = 2.0**-20 * default["dprob_tensor"].abs().max().item()
        torch.testing.assert_close(outputs["dprob_tensor"], default["dprob_tensor"], rtol=2.0**-20, atol=dprob_atol)
        check_ref_grouped_gemm_dswiglu(inputs, outputs, cfg, skip_ref=cfg["skip_ref"])


@pytest.mark.L0
@torch_fork_set_rng(seed=42)
@pytest.mark.parametrize("act_func", ["dswiglu", "dgeglu", "dsituglu"])
def test_grouped_gemm_dglu_h_cached_width(request, monkeypatch, act_func):
    """A dynamic interleaved plan must reject N=192 even after a valid N=256 call."""
    _skip_unless_h_supported()
    if torch.cuda.get_device_capability() == (10, 7) and act_func != "dswiglu":
        pytest.skip("SM107 h requires dswiglu")
    from cudnn.gemm.cutedsl.grouped.dglu import api as dglu_api

    launches = []

    def record_compile(api):
        api._implementation._compiled_kernel = lambda **kwargs: launches.append(kwargs)

    monkeypatch.setenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1")
    monkeypatch.setattr(dglu_api, "_cache_of_GroupedGemmDgluSm100Objects", {})
    monkeypatch.setattr(dglu_api, "_dglu_wrapper_memo", {})
    monkeypatch.setattr(dglu_api.GroupedGemmDgluSm100, "compile", record_compile)

    def run(n):
        case = _build_dglu_case(request, *_DGLU_FP8_ARGS, overrides={"n": n, "k": 256, "group_m_list": [256]})
        _run_dglu_case(case, act_func=act_func, generate_h=True)

    run(256)
    with pytest.raises(ValueError, match="divisible by 128"):
        run(192)
    run(128)
    assert [call["b_tensor"].shape[0] for call in launches] == [256, 128]
    assert len(dglu_api._cache_of_GroupedGemmDgluSm100Objects) == 1


@pytest.mark.L0
@torch_fork_set_rng(seed=43)
def test_grouped_gemm_dglu_h_rejections(request):
    """Invalid h requests raise ValueError: at check_support, at execute when the h tensors do not match the plan, and
    in the wrapper."""
    _skip_unless_h_supported()

    inputs, cfg = case = _build_dglu_case(request, *_DGLU_FP8_ARGS)
    rows, n = inputs["tensor_m"], cfg["n"]
    _, outputs = allocate_grouped_gemm_dswiglu_tensors(
        tensor_m=rows,
        n=n,
        l=cfg["l"],
        ab_dtype=cfg["ab_dtype"],
        c_dtype=cfg["c_dtype"],
        d_dtype=cfg["d_dtype"],
        cd_major=cfg["cd_major"],
        sf_dtype=cfg["sf_dtype"],
        sf_vec_size=cfg["sf_vec_size"],
    )
    outputs.update(allocate_dglu_h_tensors(rows, n, cfg["d_dtype"]))
    tensors = dict(
        a_tensor=inputs["a_tensor"],
        c_tensor=inputs["c_tensor"],
        d_row_tensor=outputs["d_row_tensor"],
        d_col_tensor=outputs["d_col_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        beta_tensor=inputs["beta_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=outputs["dprob_tensor"],
        b_tensor=inputs["b_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        sfd_row_tensor=outputs["sfd_row_tensor"],
        sfd_col_tensor=outputs["sfd_col_tensor"],
        norm_const_tensor=inputs["norm_const_tensor"],
        h_tensor=outputs["h_tensor"],
        sfh_col_tensor=outputs["sfh_col_tensor"],
    )

    def make_api(**overrides):
        kwargs = {"sample_" + name.removesuffix("_tensor"): value for name, value in tensors.items()}
        kwargs.update(sf_vec_size=cfg["sf_vec_size"], discrete_col_sfd=cfg["discrete_col_sfd"], **overrides)
        return cudnn.GroupedGemmDgluSm100(**kwargs)

    def rejected(match, **overrides):
        with pytest.raises(ValueError, match=match):
            make_api(**overrides).check_support()

    rejected("together", sample_sfh_col=None)
    rejected("together", sample_h=None)
    if torch.cuda.get_device_capability() == (10, 7):
        rejected("dswiglu", act_func="dgeglu")
    rejected("h dtype", sample_h=tensors["h_tensor"].view(torch.float8_e5m2))
    rejected("h", sample_h=tensors["h_tensor"][:, : n // 2])
    rejected("SFH_col", sample_sfh_col=tensors["sfh_col_tensor"][: rows * n // 64])
    rejected("SFH_col dtype", sample_sfh_col=tensors["sfh_col_tensor"].view(torch.uint8))

    # The h tensors at execute must match the plan.
    api = make_api()
    assert api.check_support()
    with pytest.raises(ValueError, match="presence"):
        api.execute(**{**tensors, "h_tensor": None, "sfh_col_tensor": None})
    api = make_api(sample_h=None, sample_sfh_col=None)
    assert api.check_support()
    with pytest.raises(ValueError, match="presence"):
        api.execute(**tensors)

    # Replacement h buffers are checked against the current rows and N before the launch: a recorder stands in for
    # the compiled kernel of the block-scaled implementation, so a malformed buffer never reaches the GPU.
    api = make_api()
    assert api.check_support()
    launches = []
    api._implementation._compiled_kernel = lambda **kwargs: launches.append(kwargs)
    api.execute(**tensors, workspace=ws(api))
    assert len(launches) == 1
    h, sfh = tensors["h_tensor"], tensors["sfh_col_tensor"]
    h_strided = torch.empty((rows, 2 * n, *h.shape[2:]), dtype=h.dtype, device=h.device)[:, :n]
    sfh_strided = torch.empty(2 * sfh.numel(), dtype=sfh.dtype, device=sfh.device)[::2]
    h_misaligned = torch.empty(h.numel() + 16, dtype=h.dtype, device=h.device)[16:].view(h.shape)
    for match, overrides in [
        ("h_tensor must have shape", {"h_tensor": h[:1]}),
        ("h_tensor must have shape", {"h_tensor": h[:, : n // 2]}),
        ("h_tensor must be dense", {"h_tensor": h_strided}),
        ("h_tensor must have dtype", {"h_tensor": h.view(torch.float8_e5m2)}),
        ("h_tensor must have a 32-byte aligned", {"h_tensor": h_misaligned}),
        ("sfh_col_tensor must have shape", {"sfh_col_tensor": sfh[:1]}),
        ("sfh_col_tensor must be contiguous", {"sfh_col_tensor": sfh_strided}),
        ("sfh_col_tensor must have dtype", {"sfh_col_tensor": sfh.view(torch.uint8)}),
    ]:
        with pytest.raises(ValueError, match=match):
            api.execute(**{**tensors, **overrides}, workspace=ws(api))
    # Both widths are aligned, but C must have exactly twice the current weight N.
    for layout in ("interleaved_32", "gate_then_up"):
        api = make_api(glu_layout=layout)
        assert api.check_support()
        api._implementation._compiled_kernel = lambda **kwargs: launches.append(kwargs)
        with pytest.raises(ValueError, match="C width"):
            api.execute(**{**tensors, "b_tensor": tensors["b_tensor"][: n - 128]}, workspace=ws(api))
    assert len(launches) == 1, "a malformed h buffer reached the launch"

    if torch.cuda.get_device_capability() == (10, 7):
        with pytest.raises(ValueError, match="dswiglu"):
            _run_dglu_case(case, act_func="dgeglu", generate_h=True)

    # The BF16 backend has no h output, in the class API or the wrapper.
    problem = make_grouped_gemm_dglu_bf16_problem(discrete=False, b_major="k")
    with pytest.raises(ValueError, match="sample_h"):
        cudnn.GroupedGemmDgluSm100(
            sample_a=problem["a"],
            sample_c=problem["c"],
            sample_d_row=problem["c"],
            sample_d_col=None,
            sample_sfa=None,
            sample_padded_offsets=problem["offsets"],
            sample_alpha=problem["alpha"],
            sample_beta=problem["beta"],
            sample_prob=problem["prob"],
            sample_dprob=problem["dprob"],
            sample_b=problem["b"],
            sample_h=tensors["h_tensor"],
            sample_sfh_col=tensors["sfh_col_tensor"],
        ).check_support()
    with pytest.raises(ValueError, match="generate_h"):
        cudnn.grouped_gemm_dglu_wrapper_sm100(
            a_tensor=problem["a"],
            c_tensor=problem["c"],
            sfa_tensor=None,
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            beta_tensor=problem["beta"],
            prob_tensor=problem["prob"],
            dprob_tensor=problem["dprob"],
            b_tensor=problem["b"],
            sfb_tensor=None,
            d_dtype=torch.bfloat16,
            generate_h=True,
        )


# BF16 dSwiGLU recomputed activation past 2^31 elements (rows x N).
_LARGE_ROWS, _LARGE_K, _LARGE_N = 532480, 128, 4096  # rows x N = 2,181,038,080 > 2^31
_LARGE_BLOCK = 16384
_LARGE_NEEDED_BYTES = 30 * 2**30


def _require_sm100_and_large_memory():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 is required")
    if torch.cuda.mem_get_info()[0] < _LARGE_NEEDED_BYTES:
        pytest.skip("needs about 30 GB of free device memory")


def _large_repeated_rows(columns, scale, generator):
    block = (torch.randn((_LARGE_BLOCK, columns), generator=generator, device="cuda") * scale).to(torch.bfloat16)
    out = torch.empty((_LARGE_ROWS, columns), device="cuda", dtype=torch.bfloat16)
    for row in range(0, _LARGE_ROWS, _LARGE_BLOCK):
        out[row : row + _LARGE_BLOCK] = block[: min(_LARGE_BLOCK, _LARGE_ROWS - row)]
    return out


def _large_expected_activation(c, beta, prob, rows):
    pair = (c[rows].float() * beta[:, None]).reshape(len(rows), _LARGE_N // 32, 2, 32)
    gate, up = pair[:, :, 0].reshape(len(rows), _LARGE_N), pair[:, :, 1].reshape(len(rows), _LARGE_N)
    return (torch.nn.functional.silu(gate) * up * prob[rows, None]).bfloat16()


@pytest.mark.L1
def test_dglu_bf16_activation_rows_past_2g_elements():
    """BF16 dSwiGLU recomputed activation with rows x N past 2^31 elements (about 24 GB of device memory).

    The activation is written with per-thread stores from a memory tensor, so its row offsets must be 64-bit: expert 0
    covers rows 0 .. M - 2048 (its tiles past 2^31 / N rows need a 64-bit tile offset) and expert 1 starts past 2^31 / N
    rows (a 64-bit expert offset).  A and C repeat one block of rows, so any stray store into them is detected.
    """
    _require_sm100_and_large_memory()
    generator = torch.Generator(device="cuda").manual_seed(2031)
    a = _large_repeated_rows(_LARGE_K, 0.125, generator)
    c = _large_repeated_rows(2 * _LARGE_N, 2.0, generator)
    weights = (torch.randn((2, _LARGE_N, _LARGE_K), generator=generator, device="cuda") * 0.125).to(torch.bfloat16)
    prob = torch.rand(_LARGE_ROWS, generator=generator, device="cuda") * 0.9 + 0.1
    split = _LARGE_ROWS - 2048
    offsets = torch.tensor([split, _LARGE_ROWS], dtype=torch.int32, device="cuda")
    beta = torch.tensor([0.5, 1.5], device="cuda")
    activation = torch.full((_LARGE_ROWS, _LARGE_N), float("nan"), device="cuda", dtype=torch.bfloat16)
    cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=a,
        c_tensor=c,
        sfa_tensor=None,
        padded_offsets=offsets,
        alpha_tensor=torch.tensor([1.0, 0.5], device="cuda"),
        beta_tensor=beta,
        prob_tensor=prob,
        dprob_tensor=torch.zeros(_LARGE_ROWS, device="cuda"),
        b_tensor=weights,
        d_dtype=torch.bfloat16,
        act_func="dswiglu",
        activation_tensor=activation,
    )
    torch.cuda.synchronize()

    boundary = 2**31 // _LARGE_N
    for first, last in ((0, 512), (boundary - 512, boundary + 512), (split - 256, split), (split, _LARGE_ROWS)):
        rows = torch.arange(first, last, device="cuda")
        expert_beta = beta[(rows >= split).long()]
        expected = _large_expected_activation(c, expert_beta, prob, rows)
        torch.testing.assert_close(activation[first:last], expected, rtol=0.008, atol=2e-5, msg=f"rows {first}..{last}")
    assert not torch.isnan(activation).any(), "activation rows left unwritten"
    for name, tensor in (("a", a), ("c", c)):
        for row in range(_LARGE_BLOCK, _LARGE_ROWS, _LARGE_BLOCK):
            count = min(_LARGE_BLOCK, _LARGE_ROWS - row)
            assert torch.equal(tensor[row : row + count], tensor[:count]), f"{name} rows {row}.. changed by a stray store"
