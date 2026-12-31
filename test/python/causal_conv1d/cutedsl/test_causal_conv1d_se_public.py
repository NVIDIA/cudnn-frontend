# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public ``backend="se"`` routes of the direct causal-convolution functions."""

import sys

import pytest
import torch

from causal_conv1d.cutedsl.test_causal_conv1d_se import _dsl, _reference

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]

TOLERANCE = {torch.bfloat16: (0.03, 0.02), torch.float16: (0.003, 0.002), torch.float32: (2e-5, 2e-5), torch.float64: (1e-12, 1e-12)}
DTYPES = list(TOLERANCE)


def _bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def _b2b_reference(x, weights_proj, weights_mixer, skip_bias):
    """Decomposed fused block: three projections, the gate, the mixer with skip, and the final gate."""
    batch, channels, tokens = x.shape
    projected = _reference(x, weights_proj, torch.zeros_like(weights_proj[:, 0]), False, False).reshape(batch, channels // 3, 3, tokens)
    p1, p2, pv = projected.unbind(2)
    product = p2 * pv
    return p1 * (_reference(product, weights_mixer, torch.zeros_like(skip_bias), False, False) + product * skip_bias[None, :, None])


def _dense_inputs(dtype, shape, width, channel_last, seed=20261204):
    """Public ``x[B, D, T]``, ``weight[D, W]`` and ``bias[D]`` in the requested physical storage."""
    torch.manual_seed(seed)
    batch, channels, tokens = shape
    x = torch.randn((batch, tokens, channels) if channel_last else shape, device="cuda", dtype=dtype)
    weight = torch.randn((channels, width), device="cuda", dtype=dtype) * (2.0 / width)
    bias = torch.randn(channels, device="cuda", dtype=dtype)
    return (x.transpose(1, 2) if channel_last else x), weight, bias


def _check_dense(dtype, shape, width, channel_last, silu, call):
    """Compare a public dense call and all three gradients with an independent FP64 reference."""
    x, weight, bias = _dense_inputs(dtype, shape, width, channel_last)
    leaves = [t.detach().requires_grad_() for t in (x, weight, bias)]
    y = call(*leaves)
    assert y.shape == x.shape and y.dtype == dtype
    assert y.transpose(1, 2).is_contiguous() == x.transpose(1, 2).is_contiguous()
    atol, rtol = TOLERANCE[dtype]
    torch.testing.assert_close(y, _reference(x, weight, bias, silu, False).to(dtype), atol=atol, rtol=rtol)

    dy = torch.randn_like(y)
    dx, dw, db = torch.autograd.grad(y, leaves, dy)
    xx, ww, bb = (t.double().requires_grad_() for t in (x, weight, bias))
    refs = torch.autograd.grad(_reference(xx, ww, bb, silu, False), (xx, ww, bb), dy.double())
    torch.testing.assert_close(dx, refs[0].to(dtype), atol=max(atol, 1e-4) if dtype != torch.float64 else atol, rtol=rtol)
    # Parameter gradients accumulate in FP32 (FP64 for FP64 input) and are then cast to the parameter dtype.
    p_atol, p_rtol = (1e-10, 1e-10) if dtype == torch.float64 else (max(atol, 2e-3), max(rtol, 2e-4))
    for out, ref in zip((dw, db), refs[1:]):
        assert out.dtype == dtype
        torch.testing.assert_close(out, ref.to(dtype), atol=p_atol * max(float(ref.abs().max()), 1.0), rtol=p_rtol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("channel_last", [False, True])
@pytest.mark.parametrize("silu", [False, True])
def test_dense_outputs_and_gradients(dtype, channel_last, silu):
    """Every dtype, both storage layouts and both activations reach the SE kernels through ``causal_conv1d``."""
    _dsl()
    from cudnn.ops import causal_conv1d

    module = sys.modules["cudnn.ops.causal_conv1d"]
    _check_dense(dtype, (3, 40, 136), 4, channel_last, silu, lambda x, w, b: causal_conv1d(x, w, b, "silu" if silu else None, backend="se"))
    assert module._get_causal_conv1d_last_route() == "se"


@pytest.mark.parametrize(
    "dtype,shape,width,channel_last,silu",
    [
        # Odd channel count and a token tail: scalar channel-last path and partial tiles.
        (torch.bfloat16, (2, 7, 65), 4, True, True),
        (torch.float64, (2, 7, 65), 7, True, True),
        # NCW with a token count that is not a multiple of eight.
        (torch.float32, (2, 7, 65), 2, False, False),
        # The widest filters each layout admits.
        (torch.bfloat16, (1, 16, 300), 128, True, False),
        (torch.float16, (1, 8, 300), 256, False, True),
        (torch.float32, (2, 24, 200), 33, True, True),
    ],
)
def test_dense_widths_and_partial_tiles(dtype, shape, width, channel_last, silu):
    _dsl()
    from cudnn.ops import causal_conv1d

    _check_dense(dtype, shape, width, channel_last, silu, lambda x, w, b: causal_conv1d(x, w, b, "silu" if silu else None, backend="se"))


def test_dense_strided_input_runs_on_a_contiguous_copy():
    """Storage that is neither contiguous nor channel-last is served like the library route: by copy."""
    _dsl()
    from cudnn.ops import causal_conv1d

    x, weight, bias = _dense_inputs(torch.float32, (2, 16, 128), 4, False)
    strided = x[:, ::2]
    assert not strided.is_contiguous() and not strided.transpose(1, 2).is_contiguous()
    y = causal_conv1d(strided, weight[::2], bias[::2], "silu", backend="se")
    expected = causal_conv1d(strided.contiguous(), weight[::2].contiguous(), bias[::2].contiguous(), "silu", backend="se")
    assert torch.equal(_bits(y), _bits(expected))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("projection_width,mixer_width", [(3, 8), (32, 256)])
def test_b2b_outputs_and_gradients(dtype, projection_width, mixer_width):
    """The fused block and its four gradients match the decomposed FP64 computation."""
    _dsl()
    from cudnn.ops import b2b_causal_conv1d

    torch.manual_seed(37)
    batch, features, tokens = 2, 8, 257
    x = torch.randn(batch, 3 * features, tokens, device="cuda", dtype=dtype) * 0.25
    wp = torch.randn(3 * features, projection_width, device="cuda", dtype=dtype) * 0.25
    wm = torch.randn(features, mixer_width, device="cuda", dtype=dtype) * 0.25
    skip = torch.randn(features, device="cuda", dtype=dtype) * 0.25
    leaves = [t.detach().requires_grad_() for t in (x, wp, wm, skip)]
    y_gated = b2b_causal_conv1d(*leaves, backend="se")
    assert y_gated.shape == (batch, features, tokens) and y_gated.dtype == dtype

    xx, wpp, wmm, ss = (t.double().requires_grad_() for t in (x, wp, wm, skip))
    reference = _b2b_reference(xx, wpp, wmm, ss)
    atol, rtol = TOLERANCE[dtype] if dtype != torch.float64 else (1e-11, 1e-11)
    torch.testing.assert_close(y_gated, reference.to(dtype), atol=atol, rtol=rtol)

    dy = torch.randn_like(y_gated)
    gradients = torch.autograd.grad(y_gated, leaves, dy)
    refs = torch.autograd.grad(reference, (xx, wpp, wmm, ss), dy.double())
    for out, ref in zip(gradients, refs):
        assert out.dtype == dtype
        scale = max(float(ref.abs().max()), 1.0)
        torch.testing.assert_close(
            out, ref.to(dtype), atol=(1e-10 if dtype == torch.float64 else max(atol, 2e-3)) * scale, rtol=1e-10 if dtype == torch.float64 else max(rtol, 2e-4)
        )


@pytest.mark.parametrize(
    "route,dtype,channel_last",
    [("tuned", torch.bfloat16, True), ("general", torch.float16, True), ("general", torch.float32, False), ("b2b", torch.float32, False)],
    ids=["tuned-bf16", "general-fp16-channel-last", "general-fp32-ncw", "b2b-fp32"],
)
def test_backward_copies_a_gradient_that_starts_off_a_16_byte_boundary(monkeypatch, route, dtype, channel_last):
    """A contiguous gradient view can start between 16-byte boundaries, where the kernels' 128-bit loads cannot read."""
    _dsl()
    from cudnn.causal_conv1d_se import b2b, dense
    from cudnn.ops import b2b_causal_conv1d, causal_conv1d

    torch.manual_seed(20261215)
    if route == "b2b":
        shapes = ((2, 24, 96), (24, 3), (8, 8), (8,))
        leaves = [(torch.randn(shape, device="cuda", dtype=dtype) * 0.25).requires_grad_() for shape in shapes]
        y = b2b_causal_conv1d(*leaves, backend="se")
    else:
        leaves = [t.detach().requires_grad_() for t in _dense_inputs(dtype, (2, 264, 96), 4, channel_last)]
        assert dense._tuned(*leaves, "silu") == (route == "tuned")
        y = causal_conv1d(*leaves, "silu", backend="se")
    batch, channels, tokens = y.shape
    # The kernels' own layout, one element past an aligned address.
    storage = torch.randn(y.numel() + 1, device="cuda", dtype=dtype)[1:]
    offset = storage.view(batch, tokens, channels).transpose(1, 2) if channel_last else storage.view(batch, channels, tokens)
    aligned = offset.clone()
    assert offset.data_ptr() % 16 and not aligned.data_ptr() % 16 and aligned.stride() == offset.stride()

    addresses = []

    def record(module, name, position):
        original = getattr(module, name)

        def spy(*args):
            addresses.extend(t.data_ptr() % 16 for t in args[position] if isinstance(t, torch.Tensor))
            return original(*args)

        monkeypatch.setattr(module, name, spy)

    record(dense, "_launch", 1)
    record(dense, "launch", 3)
    record(b2b, "launch", 3)
    got = torch.autograd.grad(y, leaves, offset, retain_graph=True)
    want = torch.autograd.grad(y, leaves, aligned)
    assert addresses and not any(addresses)
    assert torch.equal(_bits(got[0]), _bits(want[0]))
    # Parameter gradients are reduced with atomics, so their bits can change between launches.
    for out, ref in zip(got[1:], want[1:]):
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2 * max(float(ref.abs().max()), 1.0), rtol=1e-2)


def test_routes_compile_fullgraph():
    _dsl()
    from cudnn.ops import b2b_causal_conv1d, causal_conv1d

    x, weight, bias = _dense_inputs(torch.bfloat16, (2, 16, 64), 4, True)

    def dense(x, w, b):
        return causal_conv1d(x, w, b, activation="silu", backend="se")

    torch.manual_seed(3)
    bx = torch.randn(2, 12, 64, device="cuda", dtype=torch.float32) * 0.25
    wp, wm, skip = (torch.randn(shape, device="cuda", dtype=torch.float32) * 0.25 for shape in ((12, 3), (4, 8), (4,)))

    def fused(x, wp, wm, skip):
        return b2b_causal_conv1d(x, wp, wm, skip, backend="se")

    for call, args in ((dense, (x, weight, bias)), (fused, (bx, wp, wm, skip))):
        leaves = [t.detach().requires_grad_() for t in args]
        expected = call(*leaves)
        actual = torch.compile(call, backend="aot_eager", fullgraph=True, dynamic=True)(*leaves)
        assert torch.equal(_bits(actual), _bits(expected))
        dy = torch.randn_like(expected)
        got = torch.autograd.grad(actual, leaves, dy)
        want = torch.autograd.grad(expected, leaves, dy)
        # Data gradients repeat exactly; parameter gradients are reduced with atomics.
        assert torch.equal(_bits(got[0]), _bits(want[0]))
        for a, ref in zip(got[1:], want[1:]):
            torch.testing.assert_close(a, ref, atol=0.03, rtol=0.02)


def test_backward_declines_in_deterministic_mode():
    _dsl()
    from cudnn.ops import b2b_causal_conv1d, causal_conv1d

    x, weight, bias = (t.requires_grad_() for t in _dense_inputs(torch.float32, (2, 8, 64), 4, False))
    bx = (torch.randn(1, 6, 64, device="cuda") * 0.25).requires_grad_()
    wp, wm, skip = (torch.randn(shape, device="cuda") * 0.25 for shape in ((6, 3), (2, 8), (2,)))
    outputs = (causal_conv1d(x, weight, bias, "silu", backend="se"), b2b_causal_conv1d(bx, wp, wm, skip, backend="se"))
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        for output in outputs:
            torch.use_deterministic_algorithms(True)
            with pytest.raises(RuntimeError, match="atomic parameter reductions"):
                output.sum().backward(retain_graph=True)
            torch.use_deterministic_algorithms(True, warn_only=True)
            with pytest.warns(UserWarning, match="atomic parameter reductions"):
                output.sum().backward(retain_graph=True)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_unsupported_calls_decline_before_launch():
    _dsl()
    from cudnn.ops import b2b_causal_conv1d, causal_conv1d

    x, weight, bias = _dense_inputs(torch.bfloat16, (1, 8, 64), 4, True)
    with pytest.raises(NotImplementedError, match="initial/final history"):
        causal_conv1d(x, weight, bias, "silu", return_final_states=True, backend="se")
    with pytest.raises(NotImplementedError, match="activation dtype"):
        causal_conv1d(x, weight.float(), None, "silu", backend="se")
    with pytest.raises(NotImplementedError, match="widths 2 through 128"):
        causal_conv1d(x, torch.zeros(8, 129, device="cuda", dtype=x.dtype), bias, backend="se")
    with pytest.raises(NotImplementedError, match="widths 2 through 256"):
        causal_conv1d(x.contiguous(), torch.zeros(8, 257, device="cuda", dtype=x.dtype), bias, backend="se")
    # A view that starts two bytes into its allocation cannot feed the aligned vector loads.
    shifted = torch.zeros(1 * 64 * 8 + 1, device="cuda", dtype=x.dtype)[1:].view(1, 64, 8).transpose(1, 2)
    with pytest.raises(ValueError, match="16-byte aligned"):
        causal_conv1d(shifted, weight, bias, "silu", backend="se")
    for call in (
        lambda: causal_conv1d(x, weight, bias, backend="library"),
        lambda: b2b_causal_conv1d(
            torch.zeros(1, 6, 8, device="cuda"),
            torch.zeros(6, 2, device="cuda"),
            torch.zeros(2, 2, device="cuda"),
            torch.zeros(2, device="cuda"),
            backend="cake",
        ),
    ):
        with pytest.raises(ValueError, match="backend must be"):
            call()
    bx, skip = torch.zeros(1, 6, 8, device="cuda"), torch.zeros(2, device="cuda")
    with pytest.raises(NotImplementedError, match="projection widths 2 through 32"):
        b2b_causal_conv1d(bx, torch.zeros(6, 33, device="cuda"), torch.zeros(2, 2, device="cuda"), skip, backend="se")
    with pytest.raises(ValueError, match="Channel mismatch"):
        b2b_causal_conv1d(bx, torch.zeros(6, 2, device="cuda"), torch.zeros(3, 2, device="cuda"), skip, backend="se")
    with pytest.raises(TypeError, match="Dtype mismatch"):
        b2b_causal_conv1d(bx, torch.zeros(6, 2, device="cuda"), torch.zeros(2, 2, device="cuda"), skip.double(), backend="se")


def test_unqualified_gpu_declines(monkeypatch):
    """A GPU outside the set the kernels were compared with the library on is not admitted."""
    _dsl()
    from cudnn.ops import b2b_causal_conv1d, causal_conv1d

    x, weight, bias = _dense_inputs(torch.bfloat16, (1, 8, 64), 4, True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (11, 0))
    with pytest.raises(NotImplementedError, match="is qualified on"):
        causal_conv1d(x, weight, bias, "silu", backend="se")
    with pytest.raises(NotImplementedError, match="is qualified on"):
        b2b_causal_conv1d(
            torch.zeros(1, 6, 8, device="cuda"), torch.zeros(6, 2, device="cuda"), torch.zeros(2, 2, device="cuda"), torch.zeros(2, device="cuda"), backend="se"
        )
