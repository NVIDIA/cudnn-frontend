# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BF16 coverage for the unfused SM100 grouped GEMM wrapper."""

from __future__ import annotations

import pytest
import torch

from test_utils import assert_bitwise_runs
from test_grouped_gemm_bf16_utils import (
    assert_grouped_gemm_close,
    grouped_gemm_bf16_reference,
    make_grouped_gemm_bf16_problem,
)


@pytest.fixture(autouse=True)
def require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(major):
        pytest.skip("SM100 is required")


@pytest.mark.L0
@pytest.mark.parametrize("discrete", [False, True], ids=["bf16-dense", "bf16-discrete"])
def test_grouped_gemm_bf16_wrapper(discrete):
    from cudnn import grouped_gemm_wrapper_sm100

    problem = make_grouped_gemm_bf16_problem(discrete=discrete, enable_bias=True)
    expected_c, expected_d = grouped_gemm_bf16_reference(problem)
    kwargs = dict(
        a_tensor=problem["a"],
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
    )
    if discrete:
        kwargs.update(b_ptrs=problem["b_ptrs"], n=problem["n"], b_dtype=torch.bfloat16)
    else:
        kwargs.update(b_tensor=problem["b"])

    result = grouped_gemm_wrapper_sm100(**kwargs)
    assert_grouped_gemm_close(result["c_tensor"], expected_c)
    assert_grouped_gemm_close(result["d_tensor"], expected_d)


@pytest.mark.L0
def test_grouped_gemm_bf16_wrapper_one_cta_cluster_dynamic_sched():
    """Dynamic scheduler with a one-CTA cluster: each CTA claims its own tiles from the counter.

    256 tiles of 128x256 exceed the SM count, so CTAs claim repeatedly; replay must be bitwise stable.
    """
    from cudnn import grouped_gemm_wrapper_sm100

    problem = make_grouped_gemm_bf16_problem(m=8192, n=1024, enable_bias=True)
    expected_c, expected_d = grouped_gemm_bf16_reference(problem)

    def launch():
        result = grouped_gemm_wrapper_sm100(
            a_tensor=problem["a"],
            b_tensor=problem["b"],
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            bias_tensor=problem["bias"],
            prob_tensor=problem["prob"],
            c_dtype=torch.bfloat16,
            d_dtype=torch.bfloat16,
            mma_tiler_mn=(128, 256),
            cluster_shape_mn=(1, 1),
            generate_c=True,
            use_dynamic_sched=True,
        )
        return result["c_tensor"], result["d_tensor"]

    c_tensor, d_tensor = launch()
    assert_grouped_gemm_close(c_tensor, expected_c)
    assert_grouped_gemm_close(d_tensor, expected_d)
    # Byte comparison needs a unit last stride; the outputs are (m, n, 1) with L outermost.
    assert_bitwise_runs(lambda: tuple(t[..., 0] for t in launch()), label="bf16 grouped GEMM, cluster (1, 1), dynamic scheduler")


def _wrapper_kwargs(problem):
    return dict(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        bias_tensor=problem["bias"],
        prob_tensor=problem["prob"],
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
    )


@pytest.mark.L0
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="2 GPUs are required")
def test_grouped_gemm_bf16_wrapper_operands_on_another_device():
    # Operands on GPU 1 while GPU 0 is current: the check, compile and launch must use GPU 1,
    # and the caller's current device must be unchanged afterwards.
    from cuda.bindings import driver as cuda

    from cudnn import grouped_gemm_wrapper_sm100

    with torch.cuda.device(1):
        problem = make_grouped_gemm_bf16_problem(enable_bias=True)
        expected_c, expected_d = grouped_gemm_bf16_reference(problem)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.device(0):
        explicit = grouped_gemm_wrapper_sm100(**_wrapper_kwargs(problem), current_stream=cuda.CUstream(stream.cuda_stream))
        assert torch.cuda.current_device() == 0
        stream.synchronize()
        default = grouped_gemm_wrapper_sm100(**_wrapper_kwargs(problem))
        assert torch.cuda.current_device() == 0
    torch.cuda.synchronize(1)
    for result in (explicit, default):
        assert_grouped_gemm_close(result["c_tensor"], expected_c)
        assert_grouped_gemm_close(result["d_tensor"], expected_d)


@pytest.mark.L0
def test_grouped_gemm_bf16_capability_check_uses_operand_device(monkeypatch):
    # Report SM80 for the current device and the real value for an explicit ordinal: only a query
    # for the operands' GPU passes, as when the current device is a different GPU model.
    import cudnn.gemm.cutedsl.grouped.unfused._bf16_api as bf16_api
    import cudnn.gemm.cutedsl.grouped.unfused.api as api

    real = api.get_compute_capability

    def per_device(device_index=None):
        return (8, 0) if device_index is None else real(device_index)

    for module in (api, bf16_api):
        monkeypatch.setattr(module, "get_compute_capability", per_device)
    monkeypatch.setattr(api, "_wrapper_memo", {})
    monkeypatch.setattr(api, "_cache_of_GroupedGemmSm100Objects", {})
    problem = make_grouped_gemm_bf16_problem(enable_bias=True)
    expected_c, expected_d = grouped_gemm_bf16_reference(problem)
    result = api.grouped_gemm_wrapper_sm100(**_wrapper_kwargs(problem))
    assert_grouped_gemm_close(result["c_tensor"], expected_c)
    assert_grouped_gemm_close(result["d_tensor"], expected_d)
