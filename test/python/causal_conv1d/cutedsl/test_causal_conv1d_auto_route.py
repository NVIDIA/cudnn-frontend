# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route properties of ``cudnn.ops.causal_conv1d(backend="auto")``.

Inference prefers SE whenever SE admits the call; differentiable calls stay
native unless native declines. Every routed result is checked against an
independent reference, so a route change cannot hide a wrong answer.
"""

import importlib

import pytest
import torch
from causal_conv1d.cutedsl.causal_conv1d_reference import causal_conv1d_bulk_reference

pytestmark = [
    pytest.mark.L0,
    pytest.mark.gpu_exclusive,
    pytest.mark.xdist_group(name="gpu_exclusive"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]


def _semantic():
    return importlib.import_module("cudnn.ops.causal_conv1d")


def _se_admits(x, weight, bias=None, cu_seqlens=None, initial_states=None, activation="silu", return_final_states=False):
    semantic = _semantic()
    packed = semantic._se_packed_operands(x, cu_seqlens)
    return packed is not None and semantic._se_admits(packed[0], weight, bias, packed[1], initial_states, activation, return_final_states)


def _route():
    return _semantic()._get_causal_conv1d_last_route()


def _channel_last(batch, channels, tokens, dtype, generator):
    return (torch.randn((batch, tokens, channels), device="cuda", dtype=dtype, generator=generator) * 0.25).transpose(1, 2)


def _full_width(state):
    return None if state is None else torch.cat((torch.zeros_like(state[..., :1]), state), dim=-1)


def _reference(x, weight, bias, cu_seqlens, initial_states):
    """FP32 SiLU reference for public ``[B, D, T]`` operands and ``W - 1`` state."""

    output, final = causal_conv1d_bulk_reference(
        x.transpose(1, 2).float(),
        weight.float(),
        bias=None if bias is None else bias.float(),
        cu_seqlens=cu_seqlens,
        initial_state=_full_width(None if initial_states is None else initial_states.float()),
    )
    return output.transpose(1, 2), final[..., 1:]


@pytest.mark.parametrize("packed", [False, True], ids=["dense-channel-last", "packed"])
@pytest.mark.parametrize("stateful", [False, True], ids=["stateless", "stateful"])
def test_inference_runs_on_se_when_se_admits(packed, stateful):
    from cudnn.ops import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20261214)
    channels = 264
    if packed:
        x = _channel_last(1, channels, 300, torch.bfloat16, generator)
        cu_seqlens = torch.tensor((0, 0, 37, 37, 290, 300), device="cuda", dtype=torch.int32)
        sequences = 5
    else:
        x = _channel_last(3, channels, 70, torch.bfloat16, generator)
        cu_seqlens = None
        sequences = 3
    weight = torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    bias = torch.randn((channels,), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25
    initial = torch.randn((sequences, channels, 3), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25 if stateful else None
    if not _se_admits(x, weight, bias, cu_seqlens, initial, return_final_states=stateful):
        pytest.skip("SE does not admit this call on this GPU")

    with torch.no_grad():
        result = causal_conv1d(x, weight, bias, "silu", cu_seqlens=cu_seqlens, initial_states=initial, return_final_states=stateful)
    assert _route() == "se"
    output, final = result if stateful else (result, None)
    expected, expected_final = _reference(x, weight, bias, cu_seqlens, initial)
    assert output.shape == x.shape and output.stride() == x.stride()
    torch.testing.assert_close(output.float(), expected, atol=3e-2, rtol=3e-2)
    if stateful:
        torch.testing.assert_close(final.float(), expected_final, atol=0, rtol=0)


@pytest.mark.parametrize(
    "case",
    ["channels-not-multiple-of-eight", "fp32-weight", "dense-ncw"],
)
def test_inference_stays_native_when_se_declines(case):
    from cudnn.ops import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20261215)
    channels = 260 if case == "channels-not-multiple-of-eight" else 264
    x = _channel_last(2, channels, 40, torch.bfloat16, generator)
    if case == "dense-ncw":
        x = x.contiguous()
    weight_dtype = torch.float32 if case == "fp32-weight" else torch.bfloat16
    weight = torch.randn((channels, 4), device="cuda", dtype=weight_dtype, generator=generator) * 0.25
    assert not _se_admits(x, weight)

    with torch.no_grad():
        output = causal_conv1d(x, weight, None, "silu")
    assert _route() in ("native-inference", "generic-cudnn")
    expected, _ = _reference(x, weight, None, None, None)
    torch.testing.assert_close(output.float(), expected, atol=3e-2, rtol=3e-2)


def test_training_stays_native_where_native_admits():
    from cudnn.ops import causal_conv1d

    semantic = _semantic()
    generator = torch.Generator(device="cuda").manual_seed(20261216)
    channels = 264
    x = _channel_last(1, channels, 64, torch.bfloat16, generator).requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    cu_seqlens = torch.tensor((0, 20, 64), device="cuda", dtype=torch.int32)
    if not semantic._can_route_causal_conv1d_bulk(x, weight, None, cu_seqlens, "silu"):
        pytest.skip("the native route does not admit this call on this GPU")

    causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens).sum().backward()
    assert _route() == "native-autograd"


@pytest.mark.parametrize("case", ["fp16", "width-three", "deterministic-with-bias"])
def test_training_uses_se_only_where_native_declines(case):
    from cudnn.ops import causal_conv1d

    semantic = _semantic()
    generator = torch.Generator(device="cuda").manual_seed(20261217)
    channels, tokens = 264, 64
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    width = 3 if case == "width-three" else 4
    x = _channel_last(1, channels, tokens, dtype, generator).detach().requires_grad_()
    weight = (torch.randn((channels, width), device="cuda", dtype=dtype, generator=generator) * 0.25).requires_grad_()
    bias = (torch.randn((channels,), device="cuda", dtype=dtype, generator=generator) * 0.25).requires_grad_()
    cu_seqlens = torch.tensor((0, 20, 20, tokens), device="cuda", dtype=torch.int32)
    deterministic = case == "deterministic-with-bias"
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        assert semantic._native_declines_training(x, weight, bias, cu_seqlens, False, "silu")
        if not _se_admits(x, weight, bias, cu_seqlens):
            pytest.skip("SE does not admit this call on this GPU")
        output = causal_conv1d(x, weight, bias, "silu", cu_seqlens=cu_seqlens)
        assert _route() == "se"
        dy = torch.randn(output.shape, device="cuda", dtype=dtype, generator=generator) * 0.25
        output.backward(dy)
    finally:
        torch.use_deterministic_algorithms(previous)

    reference_x = x.detach().double().requires_grad_()
    reference_weight = weight.detach().double().requires_grad_()
    reference_bias = bias.detach().double().requires_grad_()
    pieces = []
    for begin, end in ((0, 20), (20, tokens)):
        segment = torch.nn.functional.conv1d(reference_x[..., begin:end], reference_weight.unsqueeze(1), reference_bias, padding=width - 1, groups=channels)
        pieces.append(torch.nn.functional.silu(segment[..., : end - begin]))
    expected = torch.cat(pieces, dim=-1)
    expected.backward(dy.double())
    torch.testing.assert_close(output.double(), expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x.grad.double(), reference_x.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.double(), reference_weight.grad, atol=2e-1, rtol=5e-2)
    torch.testing.assert_close(bias.grad.double(), reference_bias.grad, atol=2e-1, rtol=5e-2)
