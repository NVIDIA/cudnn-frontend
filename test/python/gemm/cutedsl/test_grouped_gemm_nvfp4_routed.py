# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch NVFP4 routed epilogues: independent math, layout equivalence and replay."""

import pytest
import torch

from determinism_utils import assert_bitwise
from gemm.cutedsl import test_grouped_gemm_glu_branch_layout as glu
from gemm.cutedsl import test_grouped_gemm_dglu_gate_then_up as dglu
from gemm.cutedsl import test_grouped_gemm_glu_hadamard_layout as amax
from gemm.cutedsl import test_grouped_gemm_glu_hadamard_quant_gate_then_up as quant


@pytest.fixture(autouse=True)
def require_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Requires SM100, SM103 or SM107")


ACTIVATIONS = {
    "clamped_swiglu": dict(act_func="geglu", geglu_alpha=1.0, linear_offset=0.0, glu_clamp_min=-10.0, glu_clamp_max=10.0),
    "geglu": dict(act_func="geglu", geglu_alpha=1.702, linear_offset=1.0, glu_clamp_min=-7.0, glu_clamp_max=7.0),
    "situ_default": dict(act_func="situglu", situ_beta1=4.0, situ_beta2=25.0),
}


def routed_problem(precision, activation, k=1088):
    problem = glu.make_problem(f=256, k=k, precision=precision)
    options, b, *_ = problem
    options.update(activation)
    options["prob_tensor"][::17] = 0
    # Fix individual gate/up coordinates at and beyond both bounds. Other rows still exercise the GEMM.
    for start, values in ((0, [12, -4, 7, 10, 1, 1]), (256, [1, 12, -7, 10, -12, 12])):
        b.view(torch.uint8)[:, start : start + len(values)].zero_()
        options["bias_tensor"][start : start + len(values)] = torch.tensor(values, device=b.device)[:, None]
    return problem


@pytest.mark.parametrize("precision", [pytest.param("nvfp4", marks=pytest.mark.L0), pytest.param("nvfp4_ue5m3", marks=pytest.mark.L1)])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("path", ["glu", "quant", "dglu"])
def test_routed_nvfp4(path, activation, discrete, precision):
    if precision == "nvfp4_ue5m3" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("UE5M3 requires SM107")
    if path == "dglu":
        # Includes endpoint derivatives, dprob, dbias and a decoded-input gradient reference.
        dglu.test_gate_then_up_blockscaled_activations(precision, activation, discrete, discrete_col_sfd=False)
        return

    params = ACTIVATIONS[activation]
    problem = routed_problem(precision, params)
    outputs = []
    for layout in ("gate_then_up", "interleaved_32"):
        if path == "glu":
            result = glu.call_problem(problem, layout=layout, discrete=discrete, tile_m=256)
            replay = glu.call_problem(problem, layout=layout, discrete=discrete, tile_m=256)
        else:
            from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

            kwargs, owners = quant.kwargs_for(problem, "col_fp4", discrete, layout, norm_const=1.0)
            result = call(**kwargs, **params)
            replay = call(**kwargs, **params)
            torch.cuda.synchronize()  # Discrete pointer owners must outlive the launch.
        assert_bitwise(quant.live_bits(result), quant.live_bits(replay), "fresh outputs")
        if layout == "interleaved_32":
            c = result["c_tensor"]
            result["c_tensor"] = glu.canonicalize_c(c.squeeze(-1)).reshape_as(c)
        outputs.append(result)
    assert_bitwise(quant.live_bits(outputs[0]), quant.live_bits(outputs[1]), "branch order")
    if path == "glu":
        glu.check_glu_reference(problem, outputs[0])
    else:
        quant.check_reference(problem, outputs[0], "col_fp4", norm_const=1.0)


@pytest.mark.L1
@pytest.mark.parametrize("discrete,tmem", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_routed_hadamard_amax(activation, discrete, tmem):
    problem = routed_problem("nvfp4", ACTIVATIONS[activation])
    args, owners = amax.prepare(problem, discrete=discrete, tmem=tmem)
    legacy_args, legacy_owners = amax.prepare(problem, layout="interleaved_32", discrete=discrete, tmem=tmem)
    actual = amax.invoke(args)
    assert_bitwise(actual, amax.invoke(args), "fresh outputs")
    legacy = amax.invoke(legacy_args)
    legacy["c_tensor"] = glu.canonicalize_c(legacy["c_tensor"])
    assert_bitwise(actual, legacy, "branch order")
    amax.reference(problem, actual)


@pytest.mark.L0
@pytest.mark.parametrize("path", ["amax", "quant"])
def test_routed_cache_and_graph(path):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as quantize

    problem = routed_problem("nvfp4", {}, k=576)
    if path == "amax":
        args, owners = amax.prepare(problem, discrete=True)
        call = amax.invoke
    else:
        args, owners = quant.kwargs_for(problem, "col_fp4", discrete=True, norm_const=1.0)

        def call(kwargs):
            return quantize(**kwargs)

    base = ACTIVATIONS["geglu"]
    for params in (base, dict(base, geglu_alpha=1.0), dict(base, linear_offset=0.0), dict(base, glu_clamp_max=4.0), ACTIVATIONS["situ_default"], base):
        options = {**problem[0], **params}
        reference = (options, *problem[1:])
        result = call({**args, **params})
        if path == "amax":
            amax.reference(reference, result)
        else:
            quant.check_reference(reference, result, "col_fp4", norm_const=1.0)

    args.update(base)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(args)
    args["a_tensor"].view(torch.uint8).bitwise_xor_(1)
    expected = {k: v.clone() for k, v in quant.live_bits(call(args)).items()}
    for _ in range(3):
        graph.replay()
        assert_bitwise(quant.live_bits(captured), expected, "changed A")


@pytest.mark.L0
@pytest.mark.parametrize(
    "params",
    [
        dict(act_func="geglu", glu_clamp_max=7.0, glu_limit=7.0),
        dict(act_func="geglu", geglu_alpha=float("inf")),
        dict(act_func="geglu", linear_offset=float("nan")),
        dict(act_func="situglu", situ_beta2=0.0),
        dict(act_func="situglu", glu_limit=7.0),
    ],
)
def test_routed_quant_rejects_invalid_parameters(params):
    from cudnn import grouped_gemm_glu_hadamard_quant_wrapper_sm100 as call

    args, owners = quant.kwargs_for(glu.make_problem(precision="nvfp4"), "col_fp4")
    with pytest.raises(ValueError, match="glu_limit|geglu_alpha|linear_offset|situ_beta"):
        call(**args, **params)
