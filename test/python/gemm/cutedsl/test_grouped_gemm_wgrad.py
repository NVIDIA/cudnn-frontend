# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for grouped GEMM wgrad FE API."""

import ast
import contextlib
import inspect
from pathlib import Path

import pytest
import torch
import cudnn

from test_utils import torch_fork_set_rng
from core.cutedsl.test_fe_api_utils import reencode_sf_tensor_as_ue5m3
from gemm.cutedsl.test_grouped_gemm_wgrad_utils import (
    _skip_unless_e5m3_supported,
    grouped_gemm_wgrad_init,
    with_grouped_gemm_wgrad_params_fp4,
    with_grouped_gemm_wgrad_params_fp8,
    allocate_grouped_gemm_wgrad_tensors,
    allocate_grouped_gemm_wgrad_output,
    check_ref_grouped_gemm_wgrad,
    wgrad_to_ragged_layout,
)
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import (
    assert_grouped_gemm_wgrad_close as assert_grouped_gemm_wgrad_bf16_close,
    grouped_gemm_wgrad_bf16_reference,
    make_grouped_gemm_wgrad_bf16_problem,
)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("callable_obj", "legacy_positional_parameters"),
    (
        (
            cudnn.GroupedGemmWgradSm100.execute,
            (
                "self",
                "a_tensor",
                "b_tensor",
                "sfa_tensor",
                "sfb_tensor",
                "offsets_tensor",
                "wgrad_tensor",
                "wgrad_ptrs",
                "global_scale_a",
                "global_scale_b",
                "current_stream",
            ),
        ),
        (
            cudnn.grouped_gemm_wgrad_wrapper_sm100,
            (
                "a_tensor",
                "b_tensor",
                "sfa_tensor",
                "sfb_tensor",
                "offsets_tensor",
                "output_mode",
                "wgrad_tensor",
                "wgrad_ptrs",
                "global_scale_a",
                "global_scale_b",
                "acc_dtype",
                "wgrad_dtype",
                "mma_tiler_mn",
                "cluster_shape_mn",
                "sf_vec_size",
                "sf_fp8_dtype_override",
                "accumulate_on_output",
                "input_order",
                "current_stream",
            ),
        ),
    ),
    ids=("facade-execute", "wrapper"),
)
def test_grouped_gemm_wgrad_preserves_legacy_positional_prefix(callable_obj, legacy_positional_parameters):
    signature = inspect.signature(callable_obj)
    parameters = signature.parameters
    positional_parameters = tuple(
        name for name, parameter in parameters.items() if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    assert positional_parameters == legacy_positional_parameters

    descriptor_workspace = parameters["descriptor_workspace"]
    assert descriptor_workspace.kind is inspect.Parameter.KEYWORD_ONLY
    assert descriptor_workspace.default is None

    sentinels = [object() for _ in legacy_positional_parameters]
    bound = signature.bind(*sentinels)
    for name, sentinel in zip(legacy_positional_parameters, sentinels):
        assert bound.arguments[name] is sentinel
    assert "descriptor_workspace" not in bound.arguments

    workspace = object()
    bound_with_workspace = signature.bind(*sentinels, descriptor_workspace=workspace)
    assert bound_with_workspace.arguments["descriptor_workspace"] is workspace
    with pytest.raises(TypeError):
        signature.bind(*(sentinels + [workspace]))


# ---------------------------------------------------------------------------
# Dense mode: Class API
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("discrete", [False, True], ids=["bf16-dense", "bf16-discrete"])
@pytest.mark.parametrize("offsets_dtype", [torch.int32, torch.int64], ids=["offsets-int32", "offsets-int64"])
def test_grouped_gemm_wgrad_wrapper_bf16(discrete, offsets_dtype):
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM WGrad BF16 kernel.")

    problem = make_grouped_gemm_wgrad_bf16_problem(discrete=discrete)
    expected = grouped_gemm_wgrad_bf16_reference(problem)
    kwargs = dict(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"].to(offsets_dtype),
        output_mode="discrete" if discrete else "dense",
        wgrad_tensor=problem["output"],
        wgrad_ptrs=problem["output_ptrs"],
        acc_dtype=torch.float32,
        wgrad_dtype=problem["output_dtype"],
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        input_order=problem["input_order"],
    )
    result = cudnn.grouped_gemm_wgrad_wrapper_sm100(**kwargs)
    assert result["wgrad_tensor"] is problem["output"]
    assert_grouped_gemm_wgrad_bf16_close(result["wgrad_tensor"], expected)


def _test_grouped_gemm_wgrad_dense_compile_execute(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override=None,
):
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )
    inputs = allocate_grouped_gemm_wgrad_tensors(cfg)

    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place; values are exact in both
        # formats so inputs["ref_result"] stays valid.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])
    wgrad_tensor = allocate_grouped_gemm_wgrad_output(cfg)

    op = cudnn.GroupedGemmWgradSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_offsets=inputs["offsets_tensor"],
        sample_wgrad=wgrad_tensor,
        sample_global_scale_a=inputs["global_scale_a"],
        sample_global_scale_b=inputs["global_scale_b"],
        acc_dtype=cfg["acc_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
    )
    try:
        assert op.check_support()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")
    op.compile()
    op.execute(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        offsets_tensor=inputs["offsets_tensor"],
        wgrad_tensor=wgrad_tensor,
        global_scale_a=inputs["global_scale_a"],
        global_scale_b=inputs["global_scale_b"],
    )
    torch.cuda.synchronize()
    check_ref_grouped_gemm_wgrad(wgrad_tensor, inputs["ref_result"], cfg["tolerance"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp4
def test_grouped_gemm_wgrad_dense_compile_execute_fp4(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_wgrad_dense_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp8
def test_grouped_gemm_wgrad_dense_compile_execute_fp8(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
):
    _test_grouped_gemm_wgrad_dense_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )


# ---------------------------------------------------------------------------
# Dense mode: Wrapper API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_wgrad_dense_wrapper(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override=None,
):
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )
    inputs = allocate_grouped_gemm_wgrad_tensors(cfg)

    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place; values are exact in both
        # formats so inputs["ref_result"] stays valid.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])
    try:
        for _ in range(2):  # Run twice to test caching path
            result = cudnn.grouped_gemm_wgrad_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                b_tensor=inputs["b_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                offsets_tensor=inputs["offsets_tensor"],
                output_mode="dense",
                global_scale_a=inputs["global_scale_a"],
                global_scale_b=inputs["global_scale_b"],
                acc_dtype=cfg["acc_dtype"],
                wgrad_dtype=cfg["wgrad_dtype"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                sf_fp8_dtype_override=sf_fp8_dtype_override,
            )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")
    torch.cuda.synchronize()
    check_ref_grouped_gemm_wgrad(result["wgrad_tensor"], inputs["ref_result"], cfg["tolerance"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp4
def test_grouped_gemm_wgrad_dense_wrapper_fp4(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_wgrad_dense_wrapper(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp8
def test_grouped_gemm_wgrad_dense_wrapper_fp8(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
):
    _test_grouped_gemm_wgrad_dense_wrapper(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )


# ---------------------------------------------------------------------------
# Discrete mode: Class API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_wgrad_discrete_compile_execute(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    accumulate_on_output=False,
    sf_fp8_dtype_override=None,
):
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )
    inputs = allocate_grouped_gemm_wgrad_tensors(cfg)

    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place; values are exact in both
        # formats so inputs["ref_result"] stays valid.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])
    wgrad_tensor = allocate_grouped_gemm_wgrad_output(cfg, accumulate_on_output=accumulate_on_output)
    expected = inputs["ref_result"]
    if accumulate_on_output:
        wgrad_tensor.fill_(1)
        if expected is not None:
            expected = expected + 1

    op = cudnn.GroupedGemmWgradSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_offsets=inputs["offsets_tensor"],
        sample_wgrad_expert=None,
        num_experts=cfg["l"],
        wgrad_shape=(cfg["m"], cfg["n"]),
        wgrad_dtype=cfg["wgrad_dtype"],
        sample_global_scale_a=inputs["global_scale_a"],
        sample_global_scale_b=inputs["global_scale_b"],
        acc_dtype=cfg["acc_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        accumulate_on_output=accumulate_on_output,
    )
    try:
        assert op.check_support()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")
    op.compile()
    op.execute(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        offsets_tensor=inputs["offsets_tensor"],
        wgrad_tensor=wgrad_tensor,
        global_scale_a=inputs["global_scale_a"],
        global_scale_b=inputs["global_scale_b"],
    )
    torch.cuda.synchronize()
    check_ref_grouped_gemm_wgrad(wgrad_tensor, expected, cfg["tolerance"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp4
def test_grouped_gemm_wgrad_discrete_compile_execute_fp4(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_wgrad_discrete_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp8
def test_grouped_gemm_wgrad_discrete_compile_execute_fp8(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
):
    _test_grouped_gemm_wgrad_discrete_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp4
def test_grouped_gemm_wgrad_discrete_accumulate_compile_execute_fp4(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_wgrad_discrete_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        accumulate_on_output=True,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp8
def test_grouped_gemm_wgrad_discrete_accumulate_compile_execute_fp8(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
):
    _test_grouped_gemm_wgrad_discrete_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        accumulate_on_output=True,
    )


# ---------------------------------------------------------------------------
# Discrete mode: Wrapper API
# ---------------------------------------------------------------------------


def _test_grouped_gemm_wgrad_discrete_wrapper(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override=None,
):
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )
    inputs = allocate_grouped_gemm_wgrad_tensors(cfg)

    if sf_fp8_dtype_override == "e5m3":
        # Rewrite the scale bytes as UE5M3 in place; values are exact in both
        # formats so inputs["ref_result"] stays valid.
        reencode_sf_tensor_as_ue5m3(inputs["sfa_tensor"])
        reencode_sf_tensor_as_ue5m3(inputs["sfb_tensor"])
    try:
        for _ in range(2):  # Run twice to test caching path
            result = cudnn.grouped_gemm_wgrad_wrapper_sm100(
                a_tensor=inputs["a_tensor"],
                b_tensor=inputs["b_tensor"],
                sfa_tensor=inputs["sfa_tensor"],
                sfb_tensor=inputs["sfb_tensor"],
                offsets_tensor=inputs["offsets_tensor"],
                output_mode="discrete",
                global_scale_a=inputs["global_scale_a"],
                global_scale_b=inputs["global_scale_b"],
                acc_dtype=cfg["acc_dtype"],
                wgrad_dtype=cfg["wgrad_dtype"],
                mma_tiler_mn=cfg["mma_tiler_mn"],
                cluster_shape_mn=cfg["cluster_shape_mn"],
                sf_vec_size=cfg["sf_vec_size"],
                sf_fp8_dtype_override=sf_fp8_dtype_override,
            )
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")
    torch.cuda.synchronize()
    check_ref_grouped_gemm_wgrad(result["wgrad_tensor"], inputs["ref_result"], cfg["tolerance"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp4
def test_grouped_gemm_wgrad_discrete_wrapper_fp4(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    sf_fp8_dtype_override,
):
    _test_grouped_gemm_wgrad_discrete_wrapper(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_grouped_gemm_wgrad_params_fp8
def test_grouped_gemm_wgrad_discrete_wrapper_fp8(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
):
    _test_grouped_gemm_wgrad_discrete_wrapper(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )


def _cfg_with_group_k_list(cfg, group_k_list):
    updated_cfg = dict(cfg)
    updated_cfg["l"] = len(group_k_list)
    updated_cfg["group_k_list"] = list(group_k_list)
    return updated_cfg


def _test_grouped_gemm_wgrad_dynamic_tokens_compile_execute(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    output_mode,
):
    compile_cfg = grouped_gemm_wgrad_init(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )
    runtime_group_k_list = [128, 128]
    if torch.cuda.get_device_capability() == (10, 7) and ab_dtype == torch.float4_e2m1fn_x2:
        runtime_group_k_list = [256, 256]
    runtime_cfg = _cfg_with_group_k_list(compile_cfg, runtime_group_k_list)

    compile_inputs = allocate_grouped_gemm_wgrad_tensors(compile_cfg)
    runtime_inputs = allocate_grouped_gemm_wgrad_tensors(runtime_cfg)
    runtime_wgrad = allocate_grouped_gemm_wgrad_output(runtime_cfg)

    if output_mode == "dense":
        op = cudnn.GroupedGemmWgradSm100(
            sample_a=compile_inputs["a_tensor"],
            sample_b=compile_inputs["b_tensor"],
            sample_sfa=compile_inputs["sfa_tensor"],
            sample_sfb=compile_inputs["sfb_tensor"],
            sample_offsets=compile_inputs["offsets_tensor"],
            sample_wgrad=allocate_grouped_gemm_wgrad_output(compile_cfg),
            sample_global_scale_a=compile_inputs["global_scale_a"],
            sample_global_scale_b=compile_inputs["global_scale_b"],
            acc_dtype=compile_cfg["acc_dtype"],
            mma_tiler_mn=compile_cfg["mma_tiler_mn"],
            cluster_shape_mn=compile_cfg["cluster_shape_mn"],
            sf_vec_size=compile_cfg["sf_vec_size"],
        )
    else:
        op = cudnn.GroupedGemmWgradSm100(
            sample_a=compile_inputs["a_tensor"],
            sample_b=compile_inputs["b_tensor"],
            sample_sfa=compile_inputs["sfa_tensor"],
            sample_sfb=compile_inputs["sfb_tensor"],
            sample_offsets=compile_inputs["offsets_tensor"],
            sample_wgrad_expert=None,
            num_experts=compile_cfg["l"],
            wgrad_shape=(compile_cfg["m"], compile_cfg["n"]),
            wgrad_dtype=compile_cfg["wgrad_dtype"],
            sample_global_scale_a=compile_inputs["global_scale_a"],
            sample_global_scale_b=compile_inputs["global_scale_b"],
            acc_dtype=compile_cfg["acc_dtype"],
            mma_tiler_mn=compile_cfg["mma_tiler_mn"],
            cluster_shape_mn=compile_cfg["cluster_shape_mn"],
            sf_vec_size=compile_cfg["sf_vec_size"],
        )

    try:
        assert op.check_support()
    except (ValueError, NotImplementedError) as e:
        pytest.skip(f"Unsupported testcase: {e}")

    op.compile()
    op.execute(
        a_tensor=runtime_inputs["a_tensor"],
        b_tensor=runtime_inputs["b_tensor"],
        sfa_tensor=runtime_inputs["sfa_tensor"],
        sfb_tensor=runtime_inputs["sfb_tensor"],
        offsets_tensor=runtime_inputs["offsets_tensor"],
        wgrad_tensor=runtime_wgrad,
        global_scale_a=runtime_inputs["global_scale_a"],
        global_scale_b=runtime_inputs["global_scale_b"],
    )
    torch.cuda.synchronize()
    check_ref_grouped_gemm_wgrad(runtime_wgrad, runtime_inputs["ref_result"], runtime_cfg["tolerance"])


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
@with_grouped_gemm_wgrad_params_fp4
def test_grouped_gemm_wgrad_dynamic_tokens_compile_execute_fp4(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    output_mode,
    sf_fp8_dtype_override,  # noqa: ARG001
):
    if sf_fp8_dtype_override is not None:
        pytest.skip("Skip e5m3 test. This test is not for numerical correctness and covering e5m3's gain is marginal.")

    _test_grouped_gemm_wgrad_dynamic_tokens_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        output_mode=output_mode,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
@with_grouped_gemm_wgrad_params_fp8
def test_grouped_gemm_wgrad_dynamic_tokens_compile_execute_fp8(
    ab_dtype,
    wgrad_dtype,
    acc_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    sf_vec_size,
    sf_dtype,
    output_mode,
):
    _test_grouped_gemm_wgrad_dynamic_tokens_compile_execute(
        ab_dtype=ab_dtype,
        wgrad_dtype=wgrad_dtype,
        acc_dtype=acc_dtype,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
        output_mode=output_mode,
    )


def _make_wgrad_wrapper_cache_inputs(group_k_list, sf_vec_size=16):
    hidden = 32
    intermediate = 64
    expert_cnt = len(group_k_list)
    tokens_sum = sum(group_k_list)

    scale_cols = ((tokens_sum + sf_vec_size - 1) // sf_vec_size + 3) // 4 * 4

    return {
        "a_tensor": torch.empty((hidden, tokens_sum), dtype=torch.bfloat16),
        "b_tensor": torch.empty_strided((tokens_sum, intermediate), (1, tokens_sum), dtype=torch.bfloat16),
        "sfa_tensor": torch.empty((128, scale_cols), dtype=torch.bfloat16),
        "sfb_tensor": torch.empty((128, scale_cols), dtype=torch.bfloat16),
        "offsets_tensor": torch.tensor([sum(group_k_list[: i + 1]) for i in range(expert_cnt)], dtype=torch.int32),
    }


@pytest.mark.L0
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
def test_grouped_gemm_wgrad_wrapper_dynamic_tokens_cache_behavior(monkeypatch, output_mode):
    from cudnn.gemm.cutedsl.grouped.wgrad import api as grouped_gemm_wgrad_api

    # The wrapper memo is consulted before the backend cache, so a prior test's
    # entry could bypass compile(); give this test an empty one.
    monkeypatch.setattr(grouped_gemm_wgrad_api, "_wgrad_wrapper_memo", {})
    grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()

    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "execute", lambda self, **kwargs: None)
    monkeypatch.setattr(
        grouped_gemm_wgrad_api,
        "select_grouped_gemm_backend",
        lambda **_: grouped_gemm_wgrad_api.GroupedGemmBackend.BLOCK_SCALED,
    )

    first_inputs = _make_wgrad_wrapper_cache_inputs([8, 12])
    second_inputs = _make_wgrad_wrapper_cache_inputs([80, 80])

    try:
        cudnn.grouped_gemm_wgrad_wrapper_sm100(
            **first_inputs,
            output_mode=output_mode,
            acc_dtype=torch.float32,
            wgrad_dtype=torch.bfloat16,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            sf_vec_size=16,
        )
        cudnn.grouped_gemm_wgrad_wrapper_sm100(
            **second_inputs,
            output_mode=output_mode,
            acc_dtype=torch.float32,
            wgrad_dtype=torch.bfloat16,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            sf_vec_size=16,
        )
    finally:
        cache_entries = len(grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects)
        grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()

    assert compile_count["value"] == 1
    assert cache_entries == 1


@pytest.mark.L0
@pytest.mark.parametrize("caller_owned_workspace", [False, True], ids=["internal-workspace", "caller-workspace"])
def test_grouped_gemm_wgrad_wrapper_explicit_dense_output_cache(
    monkeypatch,
    caller_owned_workspace,
):
    """Distinct dense outputs share one compiled kernel, with or without a caller workspace."""
    from cudnn.gemm.cutedsl.grouped.wgrad import api as grouped_gemm_wgrad_api

    # The wrapper memo is consulted before the backend cache, so a prior test's
    # entry could bypass compile(); give this test an empty one.
    monkeypatch.setattr(grouped_gemm_wgrad_api, "_wgrad_wrapper_memo", {})
    grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()
    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "execute", lambda self, **kwargs: None)
    monkeypatch.setattr(
        grouped_gemm_wgrad_api,
        "select_grouped_gemm_backend",
        lambda **_: grouped_gemm_wgrad_api.GroupedGemmBackend.BLOCK_SCALED,
    )

    inputs = _make_wgrad_wrapper_cache_inputs([8, 12])
    outputs = [torch.empty((2, 32, 64), dtype=torch.bfloat16) for _ in range(2)]
    workspaces = [torch.empty(512, dtype=torch.uint8) for _ in range(2)]
    try:
        for output, workspace in zip(outputs, workspaces):
            workspace_kwargs = {"descriptor_workspace": workspace} if caller_owned_workspace else {}
            cudnn.grouped_gemm_wgrad_wrapper_sm100(
                **inputs,
                **workspace_kwargs,
                output_mode="dense",
                wgrad_tensor=output,
                acc_dtype=torch.float32,
                wgrad_dtype=torch.bfloat16,
                mma_tiler_mn=(128, 128),
                cluster_shape_mn=(1, 1),
                sf_vec_size=16,
            )
    finally:
        cache_entries = len(grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects)
        grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()

    assert outputs[0].data_ptr() != outputs[1].data_ptr()
    assert compile_count["value"] == 1
    assert cache_entries == 1


@pytest.mark.L0
def test_grouped_gemm_wgrad_wrapper_discrete_accepts_caller_workspace(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.wgrad import api as grouped_gemm_wgrad_api

    grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()
    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(
        grouped_gemm_wgrad_api.GroupedGemmWgradSm100,
        "check_support",
        lambda self: True,
    )
    monkeypatch.setattr(
        grouped_gemm_wgrad_api.GroupedGemmWgradSm100,
        "compile",
        counted_compile,
    )
    monkeypatch.setattr(
        grouped_gemm_wgrad_api.GroupedGemmWgradSm100,
        "execute",
        lambda self, **kwargs: None,
    )
    monkeypatch.setattr(
        grouped_gemm_wgrad_api,
        "select_grouped_gemm_backend",
        lambda **_: grouped_gemm_wgrad_api.GroupedGemmBackend.BLOCK_SCALED,
    )

    inputs = _make_wgrad_wrapper_cache_inputs([8, 12])
    outputs = [torch.empty((2, 32, 64), dtype=torch.bfloat16) for _ in range(2)]
    workspaces = [torch.empty(512, dtype=torch.uint8) for _ in range(2)]
    try:
        for output, workspace in zip(outputs, workspaces):
            cudnn.grouped_gemm_wgrad_wrapper_sm100(
                **inputs,
                output_mode="discrete",
                wgrad_tensor=output,
                descriptor_workspace=workspace,
                acc_dtype=torch.float32,
                wgrad_dtype=torch.bfloat16,
                mma_tiler_mn=(128, 128),
                cluster_shape_mn=(1, 1),
                sf_vec_size=16,
            )
    finally:
        cache_entries = len(grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects)
        grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()

    assert compile_count["value"] == 1
    assert cache_entries == 1


@pytest.mark.L0
def test_grouped_gemm_wgrad_workspace_size():
    assert cudnn.get_grouped_gemm_wgrad_workspace_size_sm100(2) == 1024
    assert (
        cudnn.get_grouped_gemm_wgrad_workspace_size_sm100(
            2,
            input_order="tensor_ragged",
        )
        == 1024
    )


@pytest.mark.L0
def test_blockscaled_wgrad_execute_uses_caller_workspace(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.wgrad import _blockscaled_api

    api = object.__new__(_blockscaled_api.GroupedGemmWgradBlockScaledAPI)
    api._workspace_bytes = 16
    api._workspace = torch.empty(16, dtype=torch.uint8)
    api.a_desc = type("TensorDesc", (), {"device": torch.device("cpu")})()
    api.weight_mode = _blockscaled_api.MoEWeightMode.DENSE
    api._get_default_stream = lambda stream: stream
    api._runtime_error_if = lambda condition, message: None
    api._value_error_if = lambda condition, message: None
    monkeypatch.setattr(
        _blockscaled_api,
        "from_dlpack",
        lambda tensor, **kwargs: tensor,
    )

    launch_workspaces = []

    def compiled_kernel(*args):
        launch_workspaces.append(args[6])

    api._compiled_kernel = compiled_kernel
    operand = torch.empty((1, 1))
    offsets = torch.tensor([1], dtype=torch.int32)
    outputs = [torch.empty((2, 32, 64), dtype=torch.bfloat16) for _ in range(2)]
    workspaces = [torch.empty(16, dtype=torch.uint8) for _ in range(2)]
    for output, workspace in (
        (outputs[0], workspaces[0]),
        (outputs[0], workspaces[0]),
        (outputs[1], workspaces[1]),
    ):
        api.execute(
            operand,
            operand,
            operand,
            operand,
            offsets,
            wgrad_tensor=output,
            descriptor_workspace=workspace,
            current_stream=object(),
        )

    assert launch_workspaces[0] is workspaces[0]
    assert launch_workspaces[1] is workspaces[0]
    assert launch_workspaces[2] is workspaces[1]
    assert launch_workspaces[0].data_ptr() != launch_workspaces[2].data_ptr()


@pytest.mark.L0
def test_blockscaled_discrete_wgrad_execute_uses_caller_workspace(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.wgrad import _blockscaled_api

    api = object.__new__(_blockscaled_api.GroupedGemmWgradBlockScaledAPI)
    api._workspace_bytes = 16
    api._workspace_arg = torch.empty(16, dtype=torch.uint8)
    api.a_desc = type("TensorDesc", (), {"device": torch.device("cpu")})()
    api.weight_mode = _blockscaled_api.MoEWeightMode.DISCRETE
    api.expert_cnt = 2
    api._get_default_stream = lambda stream: stream
    api._runtime_error_if = lambda condition, message: None
    api._value_error_if = lambda condition, message: None
    monkeypatch.setattr(
        _blockscaled_api,
        "from_dlpack",
        lambda tensor, **kwargs: tensor,
    )
    monkeypatch.setattr(
        _blockscaled_api,
        "_validate_pointer_tensor",
        lambda tensor, name, count: None,
    )

    launch_workspaces = []

    def compiled_kernel(*args):
        launch_workspaces.append(args[6])

    api._compiled_kernel = compiled_kernel
    operand = torch.empty((1, 1))
    offsets = torch.tensor([1, 2], dtype=torch.int32)
    wgrad_ptrs = torch.empty(2, dtype=torch.int64)
    workspaces = [torch.empty(16, dtype=torch.uint8) for _ in range(2)]
    for workspace in (workspaces[0], workspaces[0], workspaces[1]):
        api.execute(
            operand,
            operand,
            operand,
            operand,
            offsets,
            wgrad_ptrs=wgrad_ptrs,
            descriptor_workspace=workspace,
            current_stream=object(),
        )

    assert launch_workspaces[0] is workspaces[0]
    assert launch_workspaces[1] is workspaces[0]
    assert launch_workspaces[2] is workspaces[1]
    assert launch_workspaces[0].data_ptr() != launch_workspaces[2].data_ptr()


@pytest.mark.L0
def test_grouped_gemm_wgrad_wrapper_input_order_cache_key(monkeypatch):
    from cudnn.gemm.cutedsl.grouped.wgrad import api as grouped_gemm_wgrad_api

    grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()

    compile_count = {"value": 0}

    def counted_compile(self):
        compile_count["value"] += 1

    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "check_support", lambda self: True)
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "compile", counted_compile)
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "execute", lambda self, **kwargs: None)
    monkeypatch.setattr(
        grouped_gemm_wgrad_api,
        "select_grouped_gemm_backend",
        lambda **_: grouped_gemm_wgrad_api.GroupedGemmBackend.BLOCK_SCALED,
    )

    inputs = _make_wgrad_wrapper_cache_inputs([8, 12])

    try:
        for input_order in ("tensor2d", "tensor_ragged"):
            cudnn.grouped_gemm_wgrad_wrapper_sm100(
                **inputs,
                output_mode="dense",
                acc_dtype=torch.float32,
                wgrad_dtype=torch.bfloat16,
                mma_tiler_mn=(128, 128),
                cluster_shape_mn=(1, 1),
                sf_vec_size=16,
                input_order=input_order,
            )
    finally:
        cache_entries = len(grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects)
        grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects.clear()

    assert compile_count["value"] == 2
    assert cache_entries == 2


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_wgrad_dense_wrapper_tensor_ragged_fp4():
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=torch.float4_e2m1fn_x2,
        wgrad_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        sf_vec_size=16,
        sf_dtype=torch.float8_e4m3fn,
    )
    inputs = allocate_grouped_gemm_wgrad_tensors(cfg)
    a_ragged = wgrad_to_ragged_layout(inputs["a_tensor"], cfg["group_k_list"], k_dim=1)
    b_ragged = wgrad_to_ragged_layout(inputs["b_tensor"], cfg["group_k_list"], k_dim=0)

    result = cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=a_ragged,
        b_tensor=b_ragged,
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        offsets_tensor=inputs["offsets_tensor"],
        output_mode="dense",
        global_scale_a=inputs["global_scale_a"],
        global_scale_b=inputs["global_scale_b"],
        acc_dtype=cfg["acc_dtype"],
        wgrad_dtype=cfg["wgrad_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        input_order="tensor_ragged",
    )

    torch.cuda.synchronize()
    check_ref_grouped_gemm_wgrad(result["wgrad_tensor"], inputs["ref_result"], cfg["tolerance"])


# ---------------------------------------------------------------------------
# Block-scaled scale-factor layout: expert starts on scale-factor atom boundaries
# ---------------------------------------------------------------------------
# Each expert's scale factors are its own block of 128x4 atoms at element round_up(rows, 128) * start / sf_vec_size; an
# atom spans 4 * sf_vec_size tokens. A non-empty expert starting inside an atom would share its first atom with the
# previous expert's scales (and, near the end of the tokens, read past the scale tensor), so the API rejects it.


def _host_blockscaled_wgrad_inputs(groups, pad=0, m=256, n=512, sf_vec_size=32):
    """Host-only K-major operands (contents unused): MXFP8 for sf_vec_size 32, packed NVFP4 for 16."""
    tokens = sum(groups) + pad
    nvfp4 = sf_vec_size == 16
    ab_dtype = torch.float4_e2m1fn_x2 if nvfp4 else torch.float8_e4m3fn
    sf_dtype = torch.float8_e4m3fn if nvfp4 else torch.float8_e8m0fnu
    token_cols = tokens // 2 if nvfp4 else tokens
    scale_cols = -(-(-(-tokens // sf_vec_size)) // 4) * 4
    return {
        "a_tensor": torch.empty((m, token_cols), dtype=ab_dtype),
        "b_tensor": torch.empty((n, token_cols), dtype=ab_dtype).t(),
        "sfa_tensor": torch.empty((-(-m // 128) * 128, scale_cols), dtype=sf_dtype),
        "sfb_tensor": torch.empty((-(-n // 128) * 128, scale_cols), dtype=sf_dtype),
        "offsets_tensor": torch.tensor(groups, dtype=torch.int32).cumsum(0, dtype=torch.int32),
        "global_scale_a": torch.ones(len(groups), dtype=torch.float32) if nvfp4 else None,
        "global_scale_b": torch.ones(len(groups), dtype=torch.float32) if nvfp4 else None,
    }


# (groups, trailing tokens, m, n, sf_vec_size, expected error or None). The rejected layouts give wrong or NaN results,
# or an illegal address, on the kernels: with no trailing tokens the last off-boundary expert's scales are read past
# the tensor, and trailing tokens leave its first atom shared with the previous expert.
_EXPERT_START_LAYOUTS = [
    pytest.param([288, 208, 160, 288, 336, 288, 32], 0, 768, 2048, 32, "expert 1 starts at token 288", id="mxfp8-7e-tail"),
    pytest.param([288, 208, 160, 288, 336, 288, 32], 128, 768, 2048, 32, "expert 1 starts at token 288", id="mxfp8-7e-trailing128"),
    pytest.param([32, 16, 32, 16, 32, 32, 32], 0, 1024, 768, 32, "expert 1 starts at token 32", id="mxfp8-small-experts"),
    pytest.param([64, 192], 256, 256, 512, 32, "expert 1 starts at token 64", id="mxfp8-64-192"),
    pytest.param([96, 160, 32], 256, 256, 512, 32, "expert 1 starts at token 96", id="mxfp8-96-160-32"),
    pytest.param([32, 32, 64, 128], 256, 256, 512, 32, "expert 1 starts at token 32", id="mxfp8-32-32-64-128"),
    pytest.param([96, 0, 160], 0, 256, 512, 32, "expert 2 starts at token 96", id="mxfp8-empty-then-off"),
    pytest.param([96, 160], 0, 256, 256, 16, "expert 1 starts at token 96.*multiple of 64", id="nvfp4-96-160"),
    pytest.param([128, 128], 256, 256, 512, 32, None, id="mxfp8-aligned-trailing"),
    pytest.param([256, 384, 96], 0, 256, 512, 32, None, id="mxfp8-partial-last"),
    pytest.param([128, 0, 256, 32], 0, 256, 512, 32, None, id="mxfp8-empty-partial-last"),
    pytest.param([0, 0, 384], 0, 256, 512, 32, None, id="mxfp8-leading-empty"),
    pytest.param([96, 0, 0], 32, 256, 512, 32, None, id="mxfp8-partial-then-empty"),
    pytest.param([64, 192], 0, 256, 256, 16, None, id="nvfp4-64-192"),
]


@pytest.mark.L0
@pytest.mark.parametrize("input_order", ["tensor2d", "tensor_ragged"])
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
@pytest.mark.parametrize("groups,pad,m,n,sf_vec_size,error", _EXPERT_START_LAYOUTS)
def test_grouped_gemm_wgrad_blockscaled_expert_starts_check_support(monkeypatch, groups, pad, m, n, sf_vec_size, error, output_mode, input_order):
    # Host-only: with CUDA reported unavailable, check_support() stops at its device query once every host check passed.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    inputs = _host_blockscaled_wgrad_inputs(groups, pad, m, n, sf_vec_size)
    output = (
        dict(sample_wgrad=torch.empty((len(groups), m, n), dtype=torch.bfloat16))
        if output_mode == "dense"
        else dict(num_experts=len(groups), wgrad_shape=(m, n), wgrad_dtype=torch.bfloat16)
    )
    op = cudnn.GroupedGemmWgradSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_offsets=inputs["offsets_tensor"],
        sample_global_scale_a=inputs["global_scale_a"],
        sample_global_scale_b=inputs["global_scale_b"],
        acc_dtype=torch.float32,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        sf_vec_size=sf_vec_size,
        input_order=input_order,
        **output,
    )
    if error is None:
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            op.check_support()
    else:
        with pytest.raises(ValueError, match=f"sample_offsets: {error}"):
            op.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
def test_grouped_gemm_wgrad_wrapper_rejects_off_atom_expert_starts(monkeypatch, output_mode):
    from cudnn.gemm.cutedsl.grouped.wgrad import api as grouped_gemm_wgrad_api

    monkeypatch.setattr(grouped_gemm_wgrad_api, "_wgrad_wrapper_memo", {})
    monkeypatch.setattr(grouped_gemm_wgrad_api, "_cache_of_GroupedGemmWgradSm100Objects", {})
    calls = []
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "compile", lambda self: calls.append("compile"))
    monkeypatch.setattr(grouped_gemm_wgrad_api.GroupedGemmWgradSm100, "execute", lambda self, **kwargs: calls.append("execute"))

    for groups, pad, m, n in (
        ([288, 208, 160, 288, 336, 288, 32], 0, 768, 2048),
        ([288, 208, 160, 288, 336, 288, 32], 128, 768, 2048),
        ([32, 16, 32, 16, 32, 32, 32], 0, 1024, 768),
    ):
        inputs = _host_blockscaled_wgrad_inputs(groups, pad, m, n)
        with pytest.raises(ValueError, match="expert 1 starts at token"):
            cudnn.grouped_gemm_wgrad_wrapper_sm100(
                **inputs,
                output_mode=output_mode,
                acc_dtype=torch.float32,
                wgrad_dtype=torch.bfloat16,
                mma_tiler_mn=(256, 256),
                cluster_shape_mn=(2, 1),
                sf_vec_size=32,
            )
    assert calls == []
    assert len(grouped_gemm_wgrad_api._cache_of_GroupedGemmWgradSm100Objects) == 0
    assert len(grouped_gemm_wgrad_api._wgrad_wrapper_memo) == 0


@pytest.mark.L0
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
def test_blockscaled_wgrad_debug_execute_checks_expert_starts(monkeypatch, output_mode):
    from cudnn.gemm.cutedsl.grouped import backend_utils
    from cudnn.gemm.cutedsl.grouped.wgrad import _blockscaled_api

    captures = []
    monkeypatch.setattr(_blockscaled_api, "from_dlpack", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(_blockscaled_api, "_validate_pointer_tensor", lambda tensor, name, count: None)
    monkeypatch.setattr(backend_utils, "_check_not_capturing", lambda stream, what: captures.append(what))
    monkeypatch.setattr(backend_utils, "_torch_stream_context", lambda stream, device: contextlib.nullcontext())

    def built_api(groups, sf_vec_size):
        # Built from host samples and never compiled: the launch is a spy that records the offsets it receives.
        inputs = _host_blockscaled_wgrad_inputs(groups, sf_vec_size=sf_vec_size)
        output = (
            dict(sample_wgrad=torch.empty((len(groups), 256, 512), dtype=torch.bfloat16))
            if output_mode == "dense"
            else dict(num_experts=len(groups), wgrad_shape=(256, 512), wgrad_dtype=torch.bfloat16)
        )
        api = _blockscaled_api.GroupedGemmWgradBlockScaledAPI(
            sample_a=inputs["a_tensor"],
            sample_b=inputs["b_tensor"],
            sample_sfa=inputs["sfa_tensor"],
            sample_sfb=inputs["sfb_tensor"],
            sample_offsets=inputs["offsets_tensor"],
            sample_global_scale_a=inputs["global_scale_a"],
            sample_global_scale_b=inputs["global_scale_b"],
            sf_vec_size=sf_vec_size,
            **output,
        )
        api._workspace_bytes = 16
        api._compiled_kernel = lambda *args: launches.append(args[5])
        return api

    def execute(api, groups, pad=0, sf_vec_size=32):
        inputs = _host_blockscaled_wgrad_inputs(groups, pad, sf_vec_size=sf_vec_size)
        output = (
            dict(wgrad_tensor=torch.empty((len(groups), 256, 512), dtype=torch.bfloat16))
            if output_mode == "dense"
            else dict(wgrad_ptrs=torch.empty(len(groups), dtype=torch.int64))
        )
        api.execute(
            inputs["a_tensor"],
            inputs["b_tensor"],
            inputs["sfa_tensor"],
            inputs["sfb_tensor"],
            inputs["offsets_tensor"],
            descriptor_workspace=torch.empty(16, dtype=torch.uint8),
            global_scale_a=inputs["global_scale_a"],
            global_scale_b=inputs["global_scale_b"],
            current_stream=object(),
            **output,
        )

    launches = []
    monkeypatch.setattr(backend_utils, "DEBUG_VALIDATE_DEVICE_VALUES", True)
    mxfp8 = built_api([256, 384], sf_vec_size=32)
    with pytest.raises(ValueError, match="offsets_tensor: expert 1 starts at token 64"):
        execute(mxfp8, [64, 192], pad=256)
    assert launches == []
    execute(mxfp8, [128, 128], pad=256)
    assert [offsets.tolist() for offsets in launches] == [[128, 256]]

    # Packed FP4: the token extent of A counts bytes, the offsets count tokens.
    nvfp4 = built_api([64, 192], sf_vec_size=16)
    with pytest.raises(ValueError, match="offsets_tensor: expert 1 starts at token 96.*multiple of 64"):
        execute(nvfp4, [96, 160], sf_vec_size=16)
    execute(nvfp4, [64, 192], sf_vec_size=16)
    assert [offsets.tolist() for offsets in launches] == [[128, 256], [64, 256]]
    assert captures == ["validating offsets_tensor values"] * 4

    # Off by default: the offsets stay on the device and are not read.
    monkeypatch.setattr(backend_utils, "DEBUG_VALIDATE_DEVICE_VALUES", False)
    mxfp8._validate_offsets = lambda *args, **kwargs: pytest.fail("offsets_tensor was read with the debug check off")
    execute(mxfp8, [64, 192], pad=256)
    assert len(launches) == 3 and len(captures) == 4


_ATOM_ALIGNED_MMA_CONFIGS = [
    pytest.param(((128, 128), (1, 1)), marks=pytest.mark.L0, id="tile128x128-cluster1x1"),
    pytest.param(((256, 256), (2, 1)), marks=pytest.mark.L1, id="tile256x256-cluster2x1"),
]
# Four experts each (one compiled kernel per configuration): empty experts, a partial last expert, trailing tokens.
_ATOM_ALIGNED_LAYOUTS = {
    "mxfp8": [([128, 128, 256, 0], 256), ([256, 384, 128, 96], 0), ([128, 0, 256, 32], 128), ([384, 128, 0, 0], 0)],
    "nvfp4": [([64, 192, 0, 64], 0), ([128, 64, 0, 64], 64)],
}


@torch_fork_set_rng(seed=0)
@pytest.mark.parametrize("config", _ATOM_ALIGNED_MMA_CONFIGS)
@pytest.mark.parametrize("input_order", ["tensor2d", "tensor_ragged"])
@pytest.mark.parametrize("output_mode", ["dense", "discrete"])
@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
def test_grouped_gemm_wgrad_distinct_expert_scales_atom_aligned(recipe, output_mode, input_order, config):
    """Expert starts on scale-factor atom boundaries; every expert has its own uniform scale, so an expert that read
    another expert's scale factors would be off by a power of two. Values and scales are exact: the result must match
    the reference bit for bit."""
    mma_tiler_mn, cluster_shape_mn = config
    nvfp4 = recipe == "nvfp4"
    if nvfp4 and torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7):
        pytest.skip("Rubin FP4 wgrad expects every expert K to be a multiple of 256 tokens (see grouped_gemm_wgrad_init)")
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=torch.float4_e2m1fn_x2 if nvfp4 else torch.float8_e4m3fn,
        wgrad_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=16 if nvfp4 else 32,
        sf_dtype=torch.float8_e4m3fn if nvfp4 else torch.float8_e8m0fnu,
    )
    cfg.update(m=256, n=384)
    for groups, pad in _ATOM_ALIGNED_LAYOUTS[recipe]:
        layout_cfg = _cfg_with_group_k_list(cfg, groups)
        inputs = allocate_grouped_gemm_wgrad_tensors(layout_cfg, pad_tokens=pad, expert_scales=[2.0, 0.5, 4.0, 1.0])
        a_tensor, b_tensor = inputs["a_tensor"], inputs["b_tensor"]
        if input_order == "tensor_ragged":
            segments = groups + [pad]
            a_tensor = wgrad_to_ragged_layout(a_tensor, segments, k_dim=1)
            b_tensor = wgrad_to_ragged_layout(b_tensor, segments, k_dim=0)
        result = cudnn.grouped_gemm_wgrad_wrapper_sm100(
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            sfa_tensor=inputs["sfa_tensor"],
            sfb_tensor=inputs["sfb_tensor"],
            offsets_tensor=inputs["offsets_tensor"],
            output_mode=output_mode,
            global_scale_a=inputs["global_scale_a"],
            global_scale_b=inputs["global_scale_b"],
            acc_dtype=cfg["acc_dtype"],
            wgrad_dtype=cfg["wgrad_dtype"],
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            sf_vec_size=cfg["sf_vec_size"],
            input_order=input_order,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            result["wgrad_tensor"].float(), inputs["ref_result"].float(), atol=0, rtol=0, msg=lambda msg: f"groups {groups} + {pad}: {msg}"
        )


def _wgrad_nvfp4_inputs(sf_vec_size=16, sf_dtype=torch.float8_e4m3fn, ab_dtype=torch.float4_e2m1fn_x2):
    cfg = grouped_gemm_wgrad_init(
        ab_dtype=ab_dtype,
        wgrad_dtype=torch.bfloat16,
        acc_dtype=torch.float32,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        sf_vec_size=sf_vec_size,
        sf_dtype=sf_dtype,
    )
    return cfg, allocate_grouped_gemm_wgrad_tensors(cfg)


def _run_wgrad_wrapper(cfg, inputs, sf_fp8_dtype_override):
    """Call the wrapper directly; the harnesses turn ValueError into a skip."""
    return cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        offsets_tensor=inputs["offsets_tensor"],
        output_mode="dense",
        global_scale_a=inputs["global_scale_a"],
        global_scale_b=inputs["global_scale_b"],
        acc_dtype=cfg["acc_dtype"],
        wgrad_dtype=cfg["wgrad_dtype"],
        mma_tiler_mn=cfg["mma_tiler_mn"],
        cluster_shape_mn=cfg["cluster_shape_mn"],
        sf_vec_size=cfg["sf_vec_size"],
        sf_fp8_dtype_override=sf_fp8_dtype_override,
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
def test_grouped_gemm_wgrad_rejects_unsupported_sf_fp8_dtype(sf_fp8_dtype_override, overrides, expected):
    """e5m3 is only reachable through the Rubin FP4xFP4 atom with e4m3-carried scales."""
    if sf_fp8_dtype_override == "e5m3":
        _skip_unless_e5m3_supported()
    cfg, inputs = _wgrad_nvfp4_inputs(**overrides)
    with pytest.raises(ValueError, match=expected):
        _run_wgrad_wrapper(cfg, inputs, sf_fp8_dtype_override)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_wgrad_e5m3_is_not_cached_as_e4m3():
    """sf_fp8_dtype_override must take part in the compile cache key.

    Identical scale-factor bytes decode differently under E4M3 and UE5M3, so if
    the override were missing from the key the second call would reuse the first
    kernel and silently return E4M3 results.
    """
    _skip_unless_e5m3_supported()
    cfg, inputs = _wgrad_nvfp4_inputs()
    w_e4m3 = _run_wgrad_wrapper(cfg, inputs, None)["wgrad_tensor"].float().clone()
    w_e5m3 = _run_wgrad_wrapper(cfg, inputs, "e5m3")["wgrad_tensor"].float().clone()
    torch.cuda.synchronize()
    assert not torch.equal(
        w_e4m3, w_e5m3
    ), "e5m3 and e4m3 produced identical output from identical scale-factor bytes; sf_fp8_dtype_override is likely missing from the compile cache key"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_grouped_gemm_wgrad_bf16_rejects_sf_fp8_dtype_override():
    """The BF16 backend has no scale factors, so any explicit override is an error.

    The None case is the important one: wgrad forwards **kwargs to both backends,
    so merely adding the parameter once broke every BF16 call with a TypeError,
    which a rejection-only test would not have caught.
    """
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM WGrad BF16 kernel.")
    problem = make_grouped_gemm_wgrad_bf16_problem(discrete=False)
    kwargs = dict(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        output_mode="dense",
        wgrad_tensor=problem["output"],
        wgrad_ptrs=problem["output_ptrs"],
        acc_dtype=torch.float32,
        wgrad_dtype=problem["output_dtype"],
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        input_order=problem["input_order"],
    )
    # None is accepted and dispatches to BF16 as usual.
    cudnn.grouped_gemm_wgrad_wrapper_sm100(**kwargs, sf_fp8_dtype_override=None)
    with pytest.raises(ValueError, match="BF16 forbids scale control sf_fp8_dtype_override"):
        cudnn.grouped_gemm_wgrad_wrapper_sm100(**kwargs, sf_fp8_dtype_override="e5m3")


@pytest.mark.L0
@pytest.mark.parametrize("kernel", ["moe_grouped_gemm_wgrad.py", "moe_blockscaled_grouped_gemm_wgrad.py"])
def test_wgrad_scheduler_advances_before_producer_tail(kernel):
    """Without the advance, producer_tail's first wait reuses the END sentinel's parity and can hang the CTA forever."""

    def calls(statement, receiver, method):
        call = statement.value if isinstance(statement, ast.Expr) else None
        return (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == method
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == receiver
        )

    source = Path(__file__).resolve().parents[4] / "python" / "cudnn" / "gemm" / "cutedsl" / "grouped" / "wgrad" / kernel
    tails = 0
    for node in ast.walk(ast.parse(source.read_text())):
        for block in (getattr(node, "body", None), getattr(node, "orelse", None)):
            if not isinstance(block, list):
                continue
            for previous, statement in zip([None] + block, block):
                if calls(statement, "sched_pipeline", "producer_tail"):
                    tails += 1
                    assert previous is not None and calls(previous, "sched_producer_state", "advance"), f"{source}:{statement.lineno}"
    assert tails == 1


@pytest.mark.L0
@pytest.mark.parametrize("a_major,b_major", [("m", "n"), ("k", "n"), ("m", "k"), ("k", "k")])
def test_grouped_gemm_wgrad_bf16_infers_zero_token_majors(a_major, b_major):
    """Zero tokens (every expert empty): torch's dense K-major operands have stride (1, 1), which must still infer."""
    from types import SimpleNamespace

    from cudnn.gemm.cutedsl.grouped.wgrad._bf16_api import GroupedGemmWgradBf16API

    m, n = 64, 32
    a = torch.empty((0, m)).t() if a_major == "m" else torch.empty((m, 0))
    b = torch.empty((0, n)) if b_major == "n" else torch.empty((n, 0)).t()

    def desc(t):
        return SimpleNamespace(shape=tuple(t.shape), stride=tuple(t.stride()))

    assert GroupedGemmWgradBf16API._infer_a_major(desc(a)) == a_major
    assert GroupedGemmWgradBf16API._infer_b_major(desc(b)) == b_major


@pytest.mark.L0
@pytest.mark.parametrize("a_major,b_major", [("k", "n"), ("m", "k"), ("k", "k")])
def test_grouped_gemm_wgrad_bf16_zero_token_k_major(monkeypatch, a_major, b_major):
    """A plan compiled from zero-token stride (1, 1) K-major operands zeroes dW (eager and replayed), then runs T > 0."""
    from cudnn.gemm.cutedsl.grouped.wgrad import api as wgrad_api
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("Requires SM100+ for grouped GEMM WGrad BF16 kernel.")
    monkeypatch.setattr(wgrad_api, "_cache_of_GroupedGemmWgradSm100Objects", {})
    monkeypatch.setattr(wgrad_api, "_wgrad_wrapper_memo", {})
    m, n = 256, 256
    empty = dict(dtype=torch.bfloat16, device="cuda")
    a = torch.empty((m, 0), **empty) if a_major == "k" else torch.empty((0, m), **empty).t()
    b = torch.empty((n, 0), **empty).t() if b_major == "k" else torch.empty((0, n), **empty)
    offsets = torch.zeros(3, dtype=torch.int32, device="cuda")
    output = torch.full((3, m, n), float("nan"), **empty)

    def run(a, b, offsets, output):
        cudnn.grouped_gemm_wgrad_wrapper_sm100(
            a_tensor=a,
            b_tensor=b,
            sfa_tensor=None,
            sfb_tensor=None,
            offsets_tensor=offsets,
            wgrad_tensor=output,
            acc_dtype=torch.float32,
            wgrad_dtype=torch.bfloat16,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
        )

    run(a, b, offsets, output)
    torch.cuda.synchronize()
    assert torch.count_nonzero(output.nan_to_num(1.0)) == 0
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run(a, b, offsets, output)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(output.nan_to_num(1.0)) == 0
    finally:
        graph.reset()

    monkeypatch.setattr(wgrad_api.GroupedGemmWgradSm100, "compile", lambda self: pytest.fail("T > 0 must reuse the zero-token plan"))
    problem = make_grouped_gemm_wgrad_bf16_problem(group_k_list=(256, 0, 512), m=m, n=n, a_major=a_major, b_major=b_major)
    run(problem["a"], problem["b"], problem["offsets"], problem["output"])
    assert_grouped_gemm_wgrad_bf16_close(problem["output"], grouped_gemm_wgrad_bf16_reference(problem))
