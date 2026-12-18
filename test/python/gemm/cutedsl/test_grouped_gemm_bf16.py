# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BF16 coverage for the unfused SM100 grouped GEMM wrapper and cudnn.ops.grouped_gemm_forward on SM100."""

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
@pytest.mark.parametrize("offsets_dtype", [torch.int32, torch.int64], ids=["offsets-int32", "offsets-int64"])
def test_grouped_gemm_bf16_wrapper(discrete, offsets_dtype):
    from cudnn import grouped_gemm_wrapper_sm100

    problem = make_grouped_gemm_bf16_problem(discrete=discrete, enable_bias=True)
    expected_c, expected_d = grouped_gemm_bf16_reference(problem)
    kwargs = dict(
        a_tensor=problem["a"],
        padded_offsets=problem["offsets"].to(offsets_dtype),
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
@pytest.mark.parametrize("discrete,dynamic", [(False, None), (True, True)], ids=["bf16-dense-static", "bf16-discrete-dynamic"])
def test_grouped_gemm_forward_matches_sm100_wrapper(discrete, dynamic):
    """On SM100, cudnn.ops.grouped_gemm_forward is grouped_gemm_wrapper_sm100: the same bytes for the same call.

    ``use_dynamic_sched=None`` (the default) selects the static scheduler there.
    """
    import cudnn

    problem = make_grouped_gemm_bf16_problem(discrete=discrete, enable_bias=True)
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

    forward = cudnn.ops.grouped_gemm_forward(**kwargs, **({} if dynamic is None else {"use_dynamic_sched": dynamic}))
    wrapper = cudnn.grouped_gemm_wrapper_sm100(**kwargs, use_dynamic_sched=bool(dynamic))
    torch.cuda.synchronize()
    expected_c, expected_d = grouped_gemm_bf16_reference(problem)
    assert_grouped_gemm_close(forward["c_tensor"], expected_c)
    assert_grouped_gemm_close(forward["d_tensor"], expected_d)
    for name in ("c_tensor", "d_tensor"):
        assert torch.equal(forward[name].view(torch.int16), wrapper[name].view(torch.int16)), name


# The module's autouse check reads the current GPU; this test builds no kernel, so any GPU runs it.
@pytest.mark.L0
@pytest.mark.parametrize("require_sm100", [pytest.param(None, id="validation-only")])
def test_grouped_gemm_bf16_rejects_negative_view_pointer_table():
    """A negative view of b_ptrs holds the opposite of the addresses it reads as: execute rejects it before the launch,
    which is a stub here."""
    from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import GroupedGemmBf16API

    problem = make_grouped_gemm_bf16_problem(discrete=True)
    a, b_ptrs = problem["a"], problem["b_ptrs"]
    c = torch.empty((a.shape[0], problem["n"], 1), dtype=torch.bfloat16, device="cuda")
    api = GroupedGemmBf16API(
        sample_a=a,
        sample_c=c,
        sample_d=c.clone(),
        sample_padded_offsets=problem["offsets"],
        sample_alpha=problem["alpha"],
        sample_prob=problem["prob"],
        num_experts=b_ptrs.numel(),
        b_shape=(problem["n"], a.shape[1]),
        b_dtype=torch.bfloat16,
        arch="sm100",
    )
    launches = []
    api._compiled_kernel = lambda *args, **kwargs: launches.append(args)
    operands = dict(a_tensor=a, c_tensor=c, d_tensor=c.clone(), padded_offsets=problem["offsets"], alpha_tensor=problem["alpha"], prob_tensor=problem["prob"])
    api.execute(b_ptrs=b_ptrs, **operands)
    assert len(launches) == 1
    with pytest.raises(ValueError, match="b_ptrs is a negative view"):
        api.execute(b_ptrs=torch._neg_view(b_ptrs), **operands)
    assert len(launches) == 1


@pytest.mark.L0
@pytest.mark.parametrize(
    "option, value",
    [
        ("streaming_signal_capacity", 4),
        ("streaming_signal_workspace", "workspace"),
        ("device_layout", True),
        ("use_pdl", True),
        ("launch_pdl_dependents_at_entry", True),
    ],
)
def test_grouped_gemm_forward_rejects_sm90_streaming_options(option, value):
    """The streaming input keywords of cudnn.ops.grouped_gemm_forward drive the SM90 kernel; on SM100, where the call
    runs grouped_gemm_wrapper_sm100, each raises ValueError naming it."""
    import cudnn

    problem = make_grouped_gemm_bf16_problem(discrete=False)
    if value == "workspace":
        value = torch.zeros(1024, device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError, match=option):
        cudnn.ops.grouped_gemm_forward(
            a_tensor=problem["a"],
            padded_offsets=problem["offsets"],
            alpha_tensor=problem["alpha"],
            b_tensor=problem["b"],
            prob_tensor=problem["prob"],
            **{option: value},
        )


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
