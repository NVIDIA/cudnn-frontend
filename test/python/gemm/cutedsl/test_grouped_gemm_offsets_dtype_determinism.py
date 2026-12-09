# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise determinism of the grouped GEMM wrappers with int64 offsets, and the class APIs' offsets dtype check.

The kernels narrow int64 ``padded_offsets`` / ``offsets_tensor`` to Int32 where they read them, so the tile schedule
and the math are those of int32 offsets. Every output of an int64 call must replay bitwise on fresh outputs and equal
the int32 call's raw bytes on the same operands.

Directions: fprop (BF16 and MXFP8 unfused and GLU, BF16 sReLU, MXFP8 quant) and bprop (BF16 and MXFP8 dGLU and wgrad, BF16 dSReLU). Outputs
accumulated with atomics (the BF16 dGLU dprob without ``deterministic``, the dGLU dbias) are compared numerically.
Batch invariance is that of the int32 path: the offsets dtype does not change which tiles run or how they reduce.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from gemm.cutedsl.test_grouped_gemm_bf16_canonical import dglu_call, gemm_call, glu_call, wgrad_call
from gemm.cutedsl.test_grouped_gemm_bf16_utils import make_grouped_gemm_bf16_problem
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import make_grouped_gemm_dglu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import make_grouped_gemm_glu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem
from gemm.cutedsl.test_grouped_gemm_wrapper_memo import offsets_dtype_case


@pytest.fixture(autouse=True)
def require_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("SM100 is required")


def require_bf16_device():
    """The BF16 tests' device check (test_grouped_gemm_bf16_canonical)."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 is required")


def srelu_bf16_problem():
    """Tanh-clamped BF16 sReLU operands with discrete weights and an empty expert."""
    from gemm.cutedsl.test_grouped_gemm_srelu_bf16_utils import make_prob, make_problem

    problem = make_problem([256, 0, 512], 512, 256, discrete=True, seed=31, a_scale=8.0)
    problem["prob"] = make_prob(problem["rows"], seed=32)
    return problem


def srelu_bf16_call(problem, layout):
    from cudnn import grouped_gemm_srelu_wrapper_sm100
    from gemm.cutedsl.test_grouped_gemm_srelu_bf16_utils import b_kwargs

    out = grouped_gemm_srelu_wrapper_sm100(
        a_tensor=problem["a"], padded_offsets=problem["offsets"], prob_tensor=problem["prob"], tanh_clamp_scale=16.0, **b_kwargs(problem)
    )
    return {"c_tensor": out["c_tensor"], "d_tensor": out["d_tensor"]}


def dsrelu_bf16_problem():
    """Tanh-clamped BF16 dSReLU operands with discrete N-major weights and an empty expert."""
    from gemm.cutedsl.test_grouped_gemm_srelu_bf16_utils import make_prob, make_problem, make_z

    problem = make_problem([256, 0, 512], 512, 256, discrete=True, b_major="n", seed=41)
    problem["z_save"] = make_z(problem["rows"], 512, seed=42)
    problem["prob"] = make_prob(problem["rows"], seed=43)
    return problem


def dsrelu_bf16_call(problem, layout):
    from cudnn import grouped_gemm_dsrelu_wrapper_sm100
    from gemm.cutedsl.test_grouped_gemm_srelu_bf16_utils import b_kwargs

    out = grouped_gemm_dsrelu_wrapper_sm100(
        a_tensor=problem["a"],
        c_tensor=problem["z_save"],
        padded_offsets=problem["offsets"],
        prob_tensor=problem["prob"],
        tanh_clamp_scale=16.0,
        deterministic=True,
        **b_kwargs(problem),
    )
    return {k: out[k] for k in ("d_row_tensor", "d_srelu_tensor", "dprob_tensor")}


#: BF16 wrappers: (problem, call(problem, "legacy")), outputs compared bitwise and numerically.
BF16 = {
    "fprop-bf16-unfused": (make_grouped_gemm_bf16_problem, gemm_call, ("c_tensor", "d_tensor"), ()),
    "fprop-bf16-glu": (make_grouped_gemm_glu_bf16_problem, lambda problem, layout: glu_call(problem, False), ("c_tensor", "d_tensor"), ()),
    "fprop-bf16-srelu": (srelu_bf16_problem, srelu_bf16_call, ("c_tensor", "d_tensor"), ()),
    "bprop-bf16-dsrelu": (dsrelu_bf16_problem, dsrelu_bf16_call, ("d_row_tensor", "d_srelu_tensor", "dprob_tensor"), ()),
    "bprop-bf16-dglu": (make_grouped_gemm_dglu_bf16_problem, dglu_call, ("d_row_tensor",), ("dprob_tensor",)),
    "bprop-bf16-wgrad": (make_grouped_gemm_wgrad_bf16_problem, wgrad_call, ("wgrad_tensor",), ()),
}
#: Block-scaled wrappers, by their case name in the wrapper memo tests.
MXFP8 = {"fprop-mxfp8-unfused": "unfused", "fprop-mxfp8-glu": "glu", "fprop-mxfp8-quant": "quant", "bprop-mxfp8-dglu": "dglu", "bprop-mxfp8-wgrad": "wgrad"}
ATOMIC = ("dbias_tensor",)


def case(name):
    """(inputs, offsets key, run(inputs) -> outputs compared bitwise, run(inputs) -> outputs compared numerically)."""
    if name in BF16:
        require_bf16_device()
        make_problem, call, exact, close = BF16[name]
        problem = make_problem()
        return (
            problem,
            "offsets",
            lambda p: {k: v for k, v in call(p, "legacy").items() if k in exact},
            lambda p: {k: v for k, v in call(p, "legacy").items() if k in close},
        )
    _, _, inputs, offsets_key, call, pick = offsets_dtype_case(MXFP8[name])

    def exact(p):
        # E8M0 scales as raw bytes: torch has no finiteness test for them.
        return {k: v.view(torch.uint8) if v.dtype == torch.float8_e8m0fnu else v for k, v in pick(call(p)).items() if k not in ATOMIC}

    return inputs, offsets_key, exact, lambda p: {k: v for k, v in pick(call(p)).items() if k in ATOMIC}


@pytest.mark.L0
@pytest.mark.parametrize("name", [*BF16, *MXFP8])
def test_int64_offsets_replay_int32_bytes(name):
    inputs, offsets_key, exact, close = case(name)
    int32 = snapshot(exact(inputs))
    int32_close = {k: v.clone() for k, v in close(inputs).items()}
    int64_inputs = dict(inputs, **{offsets_key: inputs[offsets_key].to(torch.int64)})
    int64 = assert_replays(lambda: exact(int64_inputs), repeats=3)
    assert_bitwise(int64, int32, "int64 vs int32 offsets")
    for k, v in close(int64_inputs).items():
        torch.testing.assert_close(v.float(), int32_close[k].float(), rtol=0.02, atol=int32_close[k].float().abs().max().item() * 0.02, msg=k)


def unfused_api(problem, offsets):
    """A compiled BF16 GroupedGemmSm100 for ``offsets`` and its execute arguments."""
    import cudnn

    m, n = problem["a"].shape[0], problem["n"]
    a, prob = problem["a"].squeeze(-1), problem["prob"].view(-1)
    c, d = (torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(2))
    api = cudnn.GroupedGemmSm100(
        sample_a=a,
        sample_c=c,
        sample_d=d,
        sample_padded_offsets=offsets,
        sample_alpha=problem["alpha"],
        sample_b=problem["b_storage"],
        sample_prob=prob,
    )
    assert api.check_support()
    api.compile()
    kwargs = dict(a_tensor=a, c_tensor=c, d_tensor=d, alpha_tensor=problem["alpha"], b_tensor=problem["b_storage"], prob_tensor=prob)
    return api, lambda offsets: api.execute(padded_offsets=offsets, **kwargs)


def wgrad_api(problem, offsets):
    """A compiled BF16 GroupedGemmWgradSm100 for ``offsets`` and its execute arguments."""
    import cudnn

    api = cudnn.GroupedGemmWgradSm100(
        sample_a=problem["a"],
        sample_b=problem["b"],
        sample_sfa=None,
        sample_sfb=None,
        sample_offsets=offsets,
        sample_wgrad=problem["output"],
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
    )
    assert api.check_support()
    api.compile()
    return api, lambda offsets: api.execute(problem["a"], problem["b"], None, None, offsets, problem["output"])


@pytest.mark.L0
@pytest.mark.parametrize(
    "make_problem, make_api, match",
    [
        (make_grouped_gemm_bf16_problem, unfused_api, "padded_offsets dtype mismatch"),
        (make_grouped_gemm_wgrad_bf16_problem, wgrad_api, "offsets_tensor must be a contiguous rank-1"),
    ],
    ids=["fprop-bf16-unfused", "bprop-bf16-wgrad"],
)
@pytest.mark.parametrize("sample_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_execute_rejects_other_offsets_dtype(make_problem, make_api, match, sample_dtype):
    """A class API compiled for one offsets dtype rejects the other at execute."""
    require_bf16_device()
    problem = make_problem()
    offsets = problem["offsets"].to(sample_dtype)
    _, execute = make_api(problem, offsets)
    execute(offsets)
    other = offsets.to(torch.int64 if sample_dtype == torch.int32 else torch.int32)
    with pytest.raises(ValueError, match=match):
        execute(other)
