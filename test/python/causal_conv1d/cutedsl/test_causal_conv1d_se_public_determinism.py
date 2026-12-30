# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Repeatability and batch invariance of the public dense and fused SE routes.

Outputs and input gradients are compared by bytes. Parameter gradients are reduced with atomics,
so they are checked against the reference only.
"""

import pytest
import torch

from causal_conv1d.cutedsl.test_causal_conv1d_se import _dsl, _reference
from causal_conv1d.cutedsl.test_causal_conv1d_se_public import TOLERANCE, _b2b_reference
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]

DTYPES = list(TOLERANCE)


def _name(dtype):
    return str(dtype).split(".")[-1]


def _compiler():
    from cutlass.base_dsl.version_info import CUDA_VERSION

    return f"cuda{CUDA_VERSION.major}_{CUDA_VERSION.minor}"


def _parameter_tolerance(dtype, reference):
    atol, rtol = TOLERANCE[dtype]
    scale = max(float(reference.abs().max()), 1.0)
    return (1e-10, 1e-10) if dtype == torch.float64 else (max(atol, 2e-3) * scale, max(rtol, 2e-4))


def _dense_inputs(dtype, sequences, width, channel_last):
    """``sequences`` is a list of ``[T, D]`` tensors; returns public ``x[B, D, T]`` in the requested storage."""
    x = torch.stack(sequences)
    return x.transpose(1, 2) if channel_last else x.transpose(1, 2).contiguous()


def _dense(x, weight, bias, dy, silu):
    from cudnn.ops import causal_conv1d

    xx, ww, bb = (t.detach().requires_grad_() for t in (x, weight, bias))
    y = causal_conv1d(xx, ww, bb, "silu" if silu else None, backend="se")
    dx, dw, db = torch.autograd.grad(y, (xx, ww, bb), dy)
    return dict(y=y, dx=dx, dw=dw, db=db)


def _dense_case(dtype, shape, width, channel_last, seed):
    torch.manual_seed(seed)
    batch, channels, tokens = shape
    sequences = [torch.randn(tokens, channels, device="cuda", dtype=dtype) for _ in range(batch)]
    gradients = [torch.randn(tokens, channels, device="cuda", dtype=dtype) for _ in range(batch)]
    weight = torch.randn(channels, width, device="cuda", dtype=dtype) * (2.0 / width)
    bias = torch.randn(channels, device="cuda", dtype=dtype)
    return sequences, gradients, weight, bias


def _check_dense_reference(actual, x, weight, bias, dy, silu):
    dtype = x.dtype
    atol, rtol = TOLERANCE[dtype]
    xx, ww, bb = (t.double().requires_grad_() for t in (x, weight, bias))
    y = _reference(xx, ww, bb, silu, False)
    dx, dw, db = torch.autograd.grad(y, (xx, ww, bb), dy.double())
    torch.testing.assert_close(actual["y"], y.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(actual["dx"], dx.to(dtype), atol=max(atol, 1e-4) if dtype != torch.float64 else atol, rtol=rtol)
    for name, reference in (("dw", dw), ("db", db)):
        p_atol, p_rtol = _parameter_tolerance(dtype, reference)
        torch.testing.assert_close(actual[name], reference.to(dtype), atol=p_atol, rtol=p_rtol)


def _replay_dense(dtype, shape, width, channel_last, silu, seed=1907):
    """Replay a dense call with fresh buffers, check it against FP64, and return its inputs and data outputs."""
    sequences, gradients, weight, bias = _dense_case(dtype, shape, width, channel_last, seed)
    x, dy = _dense_inputs(dtype, sequences, width, channel_last), _dense_inputs(dtype, gradients, width, channel_last)
    inputs = dict(x=x, weight=weight, bias=bias, dy=dy)
    fixed = snapshot(inputs)
    latest = {}

    def run():
        latest.update(_dense(x, weight, bias, dy, silu))
        return dict(y=latest["y"], dx=latest["dx"])

    actual = assert_replays(run)
    _check_dense_reference(latest, x, weight, bias, dy, silu)
    assert_bitwise(inputs, fixed, "inputs mutated")
    return inputs, actual


@pytest.mark.parametrize(
    "dtype,shape,width,channel_last,silu",
    [
        # Channel and token tails in both layouts; token counts with and without a multiple of eight.
        (torch.bfloat16, (3, 264, 304), 4, True, True),
        (torch.bfloat16, (3, 264, 304), 4, False, True),
        (torch.float16, (3, 264, 300), 7, True, False),
        (torch.float16, (3, 264, 300), 7, False, False),
        # More than 768 channels selects the four-wide channel vectors.
        (torch.float32, (2, 1032, 96), 2, True, True),
        (torch.float32, (2, 1032, 96), 2, False, True),
        (torch.float64, (3, 40, 136), 4, True, False),
        (torch.float64, (3, 40, 136), 4, False, True),
        # A wide filter runs the grouped channel-last kernels.
        (torch.bfloat16, (2, 24, 200), 33, True, False),
    ],
)
def test_dense_replay(dtype, shape, width, channel_last, silu):
    _dsl()
    _replay_dense(dtype, shape, width, channel_last, silu)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("channel_last", [False, True])
def test_dense_batch_invariance(dtype, channel_last):
    """A sequence's output and input gradient do not depend on batch size, order, or neighbors."""
    _dsl()
    width, silu = 4, True
    sequences, gradients, weight, bias = _dense_case(dtype, (4, 40, 136), width, channel_last, 319)

    def run(order):
        x = _dense_inputs(dtype, [sequences[s] for s in order], width, channel_last)
        dy = _dense_inputs(dtype, [gradients[s] for s in order], width, channel_last)
        return _dense(x, weight, bias, dy, silu)

    alone = run([0])
    expected = snapshot(dict(y=alone["y"][0], dx=alone["dx"][0]))
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 0, 1]):
        result = run(order)
        for position, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise(dict(y=result["y"][position], dx=result["dx"][position]), expected, f"order={order}, copy={position}")
    # Change neighboring values while preserving the target and its upstream gradient.
    sequences[3] = sequences[3] * 3
    gradients[3] = gradients[3] * 2
    result = run([0, 1, 2, 3])
    assert_bitwise(dict(y=result["y"][0], dx=result["dx"][0]), expected, "changed neighbors")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("channel_last", [False, True])
def test_dense_golden(dtype, channel_last):
    """Recorded bytes of a small dense case: one per storage layout and dtype."""
    _dsl()
    inputs, actual = _replay_dense(dtype, (2, 24, 72), 4, channel_last, True, seed=23)
    layout = "channel_last" if channel_last else "ncw"
    assert_golden(f"causal_conv1d_se_dense_{layout}_{_name(dtype)}_{_compiler()}", inputs, actual)


def _fused(x, weights_proj, weights_mixer, skip_bias, dy):
    from cudnn.ops import b2b_causal_conv1d

    leaves = [t.detach().requires_grad_() for t in (x, weights_proj, weights_mixer, skip_bias)]
    y_gated = b2b_causal_conv1d(*leaves, backend="se")
    dx, dwp, dwm, dskip = torch.autograd.grad(y_gated, leaves, dy)
    return dict(y_gated=y_gated, dx=dx, dwp=dwp, dwm=dwm, dskip=dskip)


def _fused_case(dtype, batch, features, tokens, projection_width, mixer_width, seed):
    torch.manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype) * 0.25

    sequences = [rand(3 * features, tokens) for _ in range(batch)]
    gradients = [torch.randn(features, tokens, device="cuda", dtype=dtype) for _ in range(batch)]
    return sequences, gradients, rand(3 * features, projection_width), rand(features, mixer_width), rand(features)


def _replay_fused(dtype, shape, projection_width, mixer_width, seed=37):
    sequences, gradients, wp, wm, skip = _fused_case(dtype, *shape, projection_width, mixer_width, seed)
    x, dy = torch.stack(sequences), torch.stack(gradients)
    inputs = dict(x=x, weights_proj=wp, weights_mixer=wm, skip_bias=skip, dy=dy)
    fixed = snapshot(inputs)
    latest = {}

    def run():
        latest.update(_fused(x, wp, wm, skip, dy))
        return dict(y_gated=latest["y_gated"], dx=latest["dx"])

    actual = assert_replays(run)
    leaves = [t.double().requires_grad_() for t in (x, wp, wm, skip)]
    reference = _b2b_reference(*leaves)
    atol, rtol = TOLERANCE[dtype] if dtype != torch.float64 else (1e-11, 1e-11)
    torch.testing.assert_close(latest["y_gated"], reference.to(dtype), atol=atol, rtol=rtol)
    for name, want in zip(("dx", "dwp", "dwm", "dskip"), torch.autograd.grad(reference, leaves, dy.double())):
        p_atol, p_rtol = _parameter_tolerance(dtype, want)
        torch.testing.assert_close(latest[name], want.to(dtype), atol=p_atol, rtol=p_rtol)
    assert_bitwise(inputs, fixed, "inputs mutated")
    return inputs, actual


@pytest.mark.parametrize(
    "dtype,projection_width,mixer_width",
    [(torch.bfloat16, 3, 8), (torch.float16, 3, 8), (torch.float32, 3, 8), (torch.float64, 3, 8), (torch.bfloat16, 32, 256)],
)
def test_b2b_replay(dtype, projection_width, mixer_width):
    _dsl()
    _replay_fused(dtype, (3, 8, 257), projection_width, mixer_width)


@pytest.mark.parametrize("dtype", DTYPES)
def test_b2b_batch_invariance(dtype):
    _dsl()
    sequences, gradients, wp, wm, skip = _fused_case(dtype, 4, 8, 136, 3, 8, 319)

    def run(order):
        return _fused(torch.stack([sequences[s] for s in order]), wp, wm, skip, torch.stack([gradients[s] for s in order]))

    alone = run([0])
    expected = snapshot(dict(y_gated=alone["y_gated"][0], dx=alone["dx"][0]))
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 0, 1]):
        result = run(order)
        for position, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise(dict(y_gated=result["y_gated"][position], dx=result["dx"][position]), expected, f"order={order}, copy={position}")
    sequences[3] = sequences[3] * 3
    gradients[3] = gradients[3] * 2
    result = run([0, 1, 2, 3])
    assert_bitwise(dict(y_gated=result["y_gated"][0], dx=result["dx"][0]), expected, "changed neighbors")


@pytest.mark.parametrize("dtype", DTYPES)
def test_b2b_golden(dtype):
    _dsl()
    inputs, actual = _replay_fused(dtype, (2, 8, 72), 3, 8, seed=23)
    assert_golden(f"b2b_causal_conv1d_se_{_name(dtype)}_{_compiler()}", inputs, actual)
