# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route properties of ``cudnn.ops.causal_conv1d(backend="auto")``.

Dense calls without history prefer dense SE for inference and for
non-deterministic training, except where native's single-sequence streaming
backward applies. Other inference prefers SE whenever SE admits the
call. Other differentiable calls keep native's backward unless native declines;
without history their forward comes from SE when SE admits it. Every routed
result is checked against an independent reference, so a route change cannot
hide a wrong answer.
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


def _dsl_compiles_for(capability):
    """Whether the installed DSL meets the floor and compiles for this target, as both SE and native require."""

    buffers = importlib.import_module("cudnn.frost.buffers")
    arch = importlib.import_module("cudnn._causal_conv1d_arch")
    installed, version = buffers.cutedsl_state()
    return installed and not buffers.cutedsl_too_old(version) and arch.cutedsl_target_requirement_error(capability) is None


def _se_dense_qualified(x, weight, bias=None, activation="silu"):
    dense = importlib.import_module("cudnn.causal_conv1d_se.dense")
    runtime = importlib.import_module("cudnn.causal_conv1d_se.runtime")
    qualified = dense.DENSE_CAPABILITIES if dense._tuned(x, weight, bias, activation) else runtime.QUALIFIED_CAPABILITIES
    capability = torch.cuda.get_device_capability(x.device)
    return capability in qualified and _dsl_compiles_for(capability)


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


@pytest.mark.parametrize("case", ["packed-channels-not-multiple-of-eight", "dense-fp32-weight"])
def test_inference_stays_native_when_se_declines(case):
    from cudnn.ops import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20261215)
    packed = case.startswith("packed")
    channels = 260 if packed else 264
    x = _channel_last(1 if packed else 2, channels, 40, torch.bfloat16, generator)
    cu_seqlens = torch.tensor((0, 15, 40), device="cuda", dtype=torch.int32) if packed else None
    weight_dtype = torch.bfloat16 if packed else torch.float32
    weight = torch.randn((channels, 4), device="cuda", dtype=weight_dtype, generator=generator) * 0.25
    assert not _se_admits(x, weight, cu_seqlens=cu_seqlens)

    arch = importlib.import_module("cudnn._causal_conv1d_arch")
    capability = torch.cuda.get_device_capability()
    if not (arch.is_functional_arch(capability) and _dsl_compiles_for(capability)):
        # Without a native kernel these calls have no route at all.
        with pytest.raises(NotImplementedError), torch.no_grad():
            causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens)
        return
    with torch.no_grad():
        output = causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens)
    assert _route() in ("native-inference", "generic-cudnn")
    expected, _ = _reference(x, weight, None, cu_seqlens, None)
    torch.testing.assert_close(output.float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("backend", ["auto", "se"])
def test_malformed_initial_states_raise_the_public_error(backend):
    from cudnn.ops import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20261221)
    x = _channel_last(1, 8, 5, torch.bfloat16, generator)
    weight = torch.randn((8, 4), device="cuda", dtype=torch.bfloat16, generator=generator)
    initial_states = torch.randn((8, 3), device="cuda", dtype=torch.bfloat16, generator=generator)
    with pytest.raises(ValueError, match="initial_states"), torch.no_grad():
        causal_conv1d(x, weight, None, "silu", initial_states=initial_states, backend=backend)


class _LaunchSentinel(Exception):
    """Raised by a stubbed SE launch: reaching a kernel means a check was skipped."""


def _refuse_launch(*args, **kwargs):
    raise _LaunchSentinel


@pytest.mark.parametrize("bias_shape", ["short", "oversized", "rank-two"])
@pytest.mark.parametrize("layout", ["tuned-bf16-channel-last", "general-fp32-ncw"])
def test_dense_route_rejects_malformed_bias_before_launch(monkeypatch, layout, bias_shape):
    from cudnn.ops import causal_conv1d

    dense = importlib.import_module("cudnn.causal_conv1d_se.dense")
    monkeypatch.setattr(dense, "_launch", _refuse_launch)
    monkeypatch.setattr(dense, "launch", _refuse_launch)
    generator = torch.Generator(device="cuda").manual_seed(20261220)
    channels = 264
    if layout.startswith("tuned"):
        dtype = torch.bfloat16
        x = _channel_last(2, channels, 64, dtype, generator)
    else:
        dtype = torch.float32
        x = torch.randn((2, channels, 64), device="cuda", dtype=dtype, generator=generator)
    weight = torch.randn((channels, 4), device="cuda", dtype=dtype, generator=generator)
    shape = {"short": (8,), "oversized": (channels + 8,), "rank-two": (channels, 1)}[bias_shape]
    bias = torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    with pytest.raises(ValueError, match="bias"), torch.no_grad():
        causal_conv1d(x, weight, bias, "silu")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["tuned-bf16", "general-fp16"])
def test_dense_se_backward_realigns_an_offset_gradient(monkeypatch, dtype):
    from cudnn.ops import causal_conv1d

    dense = importlib.import_module("cudnn.causal_conv1d_se.dense")
    generator = torch.Generator(device="cuda").manual_seed(20261221)
    batch, channels, tokens = 1, 264, 96
    x = _channel_last(batch, channels, tokens, dtype, generator).detach().requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=dtype, generator=generator) * 0.25).requires_grad_()
    bias = (torch.randn((channels,), device="cuda", dtype=dtype, generator=generator) * 0.25).requires_grad_()
    if not _se_dense_qualified(x, weight, bias):
        pytest.skip("dense SE is not qualified on this GPU")
    # A contiguous channel-last gradient that starts one element past an aligned address.
    storage = torch.randn((batch * tokens * channels + 1,), device="cuda", dtype=dtype, generator=generator) * 0.25
    offset_dy = storage[1:].view(batch, tokens, channels).transpose(1, 2)
    aligned_dy = offset_dy.transpose(1, 2).clone().transpose(1, 2)
    assert offset_dy.data_ptr() % 16 and not aligned_dy.data_ptr() % 16

    addresses = []
    private_launch, public_launch = dense._launch, dense.launch

    def record(tensors):
        addresses.extend(t.data_ptr() % 16 for t in tensors if isinstance(t, torch.Tensor))

    def spy_private(kind, tensors):
        record(tensors)
        return private_launch(kind, tensors)

    def spy_public(entry, symbol, digest, tensors, constants):
        record(tensors)
        return public_launch(entry, symbol, digest, tensors, constants)

    monkeypatch.setattr(dense, "_launch", spy_private)
    monkeypatch.setattr(dense, "launch", spy_public)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    gradients = {}
    try:
        for name, dy in (("aligned", aligned_dy), ("offset", offset_dy)):
            for tensor in (x, weight, bias):
                tensor.grad = None
            output = causal_conv1d(x, weight, bias, "silu")
            assert _route() == "se"
            output.backward(dy)
            gradients[name] = [tensor.grad.clone() for tensor in (x, weight, bias)]
    finally:
        torch.use_deterministic_algorithms(previous)

    assert addresses and not any(addresses)
    torch.testing.assert_close(gradients["offset"][0], gradients["aligned"][0], atol=0, rtol=0)
    for offset, aligned in zip(gradients["offset"][1:], gradients["aligned"][1:]):
        torch.testing.assert_close(offset.float(), aligned.float(), atol=1e-2, rtol=1e-2)


def _dense_reference_gradients(x, weight, bias, dy):
    reference = [None if t is None else t.detach().double().requires_grad_() for t in (x, weight, bias)]
    width = weight.shape[1]
    output = torch.nn.functional.conv1d(reference[0], reference[1].unsqueeze(1), reference[2], padding=width - 1, groups=x.shape[1])
    output = torch.nn.functional.silu(output[..., : x.shape[2]])
    output.backward(dy.double())
    return output, [t.grad for t in reference if t is not None]


@pytest.mark.parametrize("case", ["bf16-channel-last", "fp16-channel-last", "bf16-ncw"])
def test_dense_training_runs_on_se_when_se_admits(case):
    from cudnn.ops import causal_conv1d

    generator = torch.Generator(device="cuda").manual_seed(20261218)
    channels, tokens = 264, 96
    dtype = torch.float16 if case.startswith("fp16") else torch.bfloat16
    x = _channel_last(2, channels, tokens, dtype, generator)
    if case.endswith("ncw"):
        x = x.contiguous()
    x = x.detach().requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=dtype, generator=generator) * 0.25).requires_grad_()
    bias = (torch.randn((channels,), device="cuda", dtype=dtype, generator=generator) * 0.25).requires_grad_()
    if not _se_dense_qualified(x, weight, bias):
        pytest.skip("dense SE is not qualified on this GPU")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        output = causal_conv1d(x, weight, bias, "silu")
        assert _route() == "se"
        dy = torch.randn(output.shape, device="cuda", dtype=dtype, generator=generator) * 0.25
        output.backward(dy)
    finally:
        torch.use_deterministic_algorithms(previous)

    expected, (dx, dweight, dbias) = _dense_reference_gradients(x, weight, bias, dy)
    assert output.shape == x.shape and output.stride() == x.stride()
    torch.testing.assert_close(output.double(), expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(x.grad.double(), dx, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(weight.grad.double(), dweight, atol=2e-1, rtol=5e-2)
    torch.testing.assert_close(bias.grad.double(), dbias, atol=2e-1, rtol=5e-2)


@pytest.mark.parametrize("case", ["one-long-sequence", "one-short-sequence", "one-long-sequence-with-bias", "two-long-sequences"])
def test_dense_training_keeps_native_backward_where_native_streams(case):
    """Native's single-sequence streaming backward outruns dense SE's; only those calls keep it, with SE's forward."""

    from cudnn.ops import causal_conv1d

    semantic = _semantic()
    generator = torch.Generator(device="cuda").manual_seed(20261220)
    channels = 512
    batch = 2 if case == "two-long-sequences" else 1
    tokens = 4096 if case == "one-short-sequence" else 8192
    x = _channel_last(batch, channels, tokens, torch.bfloat16, generator).detach().requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    bias = None
    if case.endswith("with-bias"):
        bias = (torch.randn((channels,), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy = _channel_last(batch, channels, tokens, torch.bfloat16, generator)
    if not semantic._can_route_causal_conv1d_bulk(x, weight, bias, None, "silu") or not _se_dense_qualified(x, weight, bias):
        pytest.skip("this property needs both the native route and dense SE on this GPU")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        output = causal_conv1d(x, weight, bias, "silu")
        route = _route()
        gradients = torch.autograd.grad(output, [t for t in (x, weight, bias) if t is not None], dy)
    finally:
        torch.use_deterministic_algorithms(previous)

    if case == "one-long-sequence":
        assert route == "se-forward-native-backward"
        backend = semantic._get_causal_conv1d_training_backend(x.transpose(1, 2), weight, bias, None, None, False, False)
        assert backend.backward_backend.schedule in ("v2-cpasync", "v4-stream")
    else:
        assert route == "se"
    expected, expected_gradients = _dense_reference_gradients(x, weight, bias, dy)
    torch.testing.assert_close(output.double(), expected, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(gradients[0].double(), expected_gradients[0], atol=5e-2, rtol=5e-2)
    for actual, reference in zip(gradients[1:], expected_gradients[1:]):
        torch.testing.assert_close(actual.double(), reference, atol=2e-1, rtol=5e-2)


def _same_bytes(actual, expected):
    """Bitwise equality: ``torch.equal`` on floats treats +0 and -0 as equal."""
    return actual.dtype == expected.dtype and torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _training_run(x, weight, cu_seqlens, dy):
    from cudnn.ops import causal_conv1d

    output = causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens)
    route = _route()
    return route, output.detach(), torch.autograd.grad(output, (x, weight), dy)


@pytest.mark.parametrize("case", ["packed", "dense-deterministic"])
def test_native_trained_calls_take_their_forward_from_se(monkeypatch, case):
    """Native's backward never reads the output, so the gradients are the bits of native's own forward."""

    semantic = _semantic()
    generator = torch.Generator(device="cuda").manual_seed(20261216)
    channels = 264
    packed = case == "packed"
    x = _channel_last(1 if packed else 2, channels, 64, torch.bfloat16, generator).detach().requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy = _channel_last(x.shape[0], channels, 64, torch.bfloat16, generator)
    cu_seqlens = torch.tensor((0, 20, 64), device="cuda", dtype=torch.int32) if packed else None
    if not semantic._can_route_causal_conv1d_bulk(x, weight, None, cu_seqlens, "silu"):
        pytest.skip("the native route does not admit this call on this GPU")
    if not (_se_admits(x, weight, cu_seqlens=cu_seqlens) or (not packed and _se_dense_qualified(x, weight))):
        pytest.skip("SE does not admit this forward on this GPU")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        route, output, gradients = _training_run(x, weight, cu_seqlens, dy)
        monkeypatch.setattr(semantic, "_se_forward_for_native_backward", lambda *args, **kwargs: None)
        native_route, _, native_gradients = _training_run(x, weight, cu_seqlens, dy)
    finally:
        torch.use_deterministic_algorithms(previous)

    assert route == "se-forward-native-backward"
    assert native_route == "native-autograd"
    for actual, expected in zip(gradients, native_gradients):
        assert _same_bytes(actual, expected)
    expected_output, _ = _reference(x.detach(), weight.detach(), None, cu_seqlens, None)
    torch.testing.assert_close(output.float(), expected_output, atol=3e-2, rtol=3e-2)


def test_se_forward_output_takes_an_in_place_residual():
    from cudnn.ops import causal_conv1d

    semantic = _semantic()
    generator = torch.Generator(device="cuda").manual_seed(20261218)
    channels = 264
    x = _channel_last(1, channels, 64, torch.bfloat16, generator).detach().requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    residual = _channel_last(1, channels, 64, torch.bfloat16, generator)
    dy = _channel_last(1, channels, 64, torch.bfloat16, generator)
    cu_seqlens = torch.tensor((0, 20, 64), device="cuda", dtype=torch.int32)
    if not semantic._can_route_causal_conv1d_bulk(x, weight, None, cu_seqlens, "silu"):
        pytest.skip("the native route does not admit this call on this GPU")
    if not _se_admits(x, weight, cu_seqlens=cu_seqlens):
        pytest.skip("SE does not admit this forward on this GPU")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        in_place = causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens)
        assert _route() == "se-forward-native-backward"
        in_place.add_(residual)
        in_place_gradients = torch.autograd.grad(in_place, (x, weight), dy)
        out_of_place = causal_conv1d(x, weight, None, "silu", cu_seqlens=cu_seqlens) + residual
        out_of_place_gradients = torch.autograd.grad(out_of_place, (x, weight), dy)
    finally:
        torch.use_deterministic_algorithms(previous)

    assert _same_bytes(in_place.detach(), out_of_place.detach())
    for actual, expected in zip(in_place_gradients, out_of_place_gradients):
        assert _same_bytes(actual, expected)


def test_native_trained_call_keeps_native_forward_when_se_declines():
    semantic = _semantic()
    generator = torch.Generator(device="cuda").manual_seed(20261217)
    channels = 260
    x = _channel_last(1, channels, 64, torch.bfloat16, generator).detach().requires_grad_()
    weight = (torch.randn((channels, 4), device="cuda", dtype=torch.bfloat16, generator=generator) * 0.25).requires_grad_()
    dy = _channel_last(1, channels, 64, torch.bfloat16, generator)
    cu_seqlens = torch.tensor((0, 20, 64), device="cuda", dtype=torch.int32)
    assert not _se_admits(x, weight, cu_seqlens=cu_seqlens)
    if not semantic._can_route_causal_conv1d_bulk(x, weight, None, cu_seqlens, "silu"):
        pytest.skip("the native route does not admit this call on this GPU")

    route, output, _ = _training_run(x, weight, cu_seqlens, dy)
    assert route == "native-autograd"
    expected_output, _ = _reference(x.detach(), weight.detach(), None, cu_seqlens, None)
    torch.testing.assert_close(output.float(), expected_output, atol=3e-2, rtol=3e-2)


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
