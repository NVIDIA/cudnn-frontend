# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native spatial/adaptive normalization against independent JAX references."""

import numpy as np
import pytest

from cudnn.norm._lazy import dsl_unavailable

if reason := dsl_unavailable("JAX spatial normalization tests"):
    pytest.skip(reason, allow_module_level=True)

jax = pytest.importorskip("jax", minversion="0.9.1")
import jax.numpy as jnp

from cudnn import ops

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


def reference(kind, x, weight, bias, *, adaptive=False, zero_centered_gamma=False):
    values = x.astype(jnp.float32)
    if kind == "group":
        values = values.reshape(x.shape[0], 2, -1)
        axes = (-1,)
    elif kind == "instance":
        axes = tuple(range(2, x.ndim))
    else:
        axes = (-1,)
    if kind != "rms":
        values = values - values.mean(axes, keepdims=True)
    values = values * jax.lax.rsqrt(jnp.mean(values * values, axes, keepdims=True) + 1e-4)
    values = values.reshape(x.shape)
    affine_shape = (x.shape[0] if adaptive else 1, x.shape[1], *([1] * (x.ndim - 2))) if kind in ("group", "instance") else weight.shape
    gamma = (weight.astype(jnp.float32) + 1).astype(weight.dtype) if zero_centered_gamma else weight
    if adaptive and kind in ("layer", "rms"):
        affine_shape = (x.shape[0], *([1] * (x.ndim - 2)), x.shape[-1])
    return (values * gamma.astype(jnp.float32).reshape(affine_shape) + bias.astype(jnp.float32).reshape(affine_shape)).astype(x.dtype)


def invoke(kind, args, *, adaptive=False, zero_centered_gamma=False):
    x, weight, bias = args
    if kind == "group":
        return ops.group_norm_forward_jax(x, 2, weight, bias, eps=1e-4)[0]
    if kind == "instance":
        return ops.instance_norm_forward_jax(x, weight, bias, eps=1e-4, adaptive=adaptive, zero_centered_gamma=zero_centered_gamma)[0]
    if kind == "rms":
        return ops.rms_norm_forward_jax(x, weight, eps=1e-4, adaptive=adaptive, zero_centered_gamma=zero_centered_gamma)[0]
    return ops.layer_norm_forward_jax(x, weight, bias, eps=1e-4, adaptive=adaptive, zero_centered_gamma=zero_centered_gamma)[0]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize(
    "kind,adaptive,zero_centered",
    [
        ("group", False, False),
        ("instance", False, False),
        ("instance", True, False),
        ("instance", False, True),
        ("layer", True, False),
        ("layer", False, True),
        ("rms", True, True),
    ],
)
def test_forward_and_gradients(kind, adaptive, zero_centered, dtype):
    rng = np.random.default_rng(42)
    shape = (3, 6, 17)
    affine = (shape[1] if kind in ("group", "instance") else shape[-1],)
    if adaptive:
        affine = (shape[0], *affine)
    args = tuple(jnp.asarray(rng.normal(size=s), dtype) for s in (shape, affine, affine))
    if kind == "rms":
        args = (*args[:2], jnp.zeros(affine, dtype))
    dy = jnp.asarray(rng.normal(size=shape), dtype)
    run = jax.jit(lambda args: invoke(kind, args, adaptive=adaptive, zero_centered_gamma=zero_centered))
    ref = lambda args: reference(kind, *args, adaptive=adaptive, zero_centered_gamma=zero_centered)
    output, pullback = jax.vjp(run, args)
    expected, ref_pullback = jax.vjp(ref, args)
    actual_grads, expected_grads = pullback(dy)[0], ref_pullback(dy)[0]
    # RMSNorm has no bias operand; the reference's synthetic bias is not differentiated.
    if kind == "rms":
        expected_grads = (*expected_grads[:2], jnp.zeros_like(args[2]))
    tolerance = 0.04 if dtype == jnp.bfloat16 else 0.005 if dtype == jnp.float16 else 5e-5
    for actual, wanted in zip((output, *actual_grads), (expected, *expected_grads)):
        np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(wanted, np.float32), rtol=tolerance, atol=tolerance)
    changed = tuple(a + jnp.asarray(0.1, a.dtype) for a in args)
    if kind == "rms":
        changed = (*changed[:2], args[2])
    np.testing.assert_allclose(np.asarray(run(changed), np.float32), np.asarray(ref(changed), np.float32), rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
def test_batchnorm_state_and_gradients(training, dtype):
    rng = np.random.default_rng(7)
    shape = (3, 4, 17)
    args = tuple(jnp.asarray(rng.normal(size=s), dtype) for s in (shape, (4,), (4,)))
    mean, var = jnp.arange(4, dtype=jnp.float32) / 10, jnp.ones(4, jnp.float32)
    originals = tuple(np.asarray(a).copy() for a in (*args, mean, var))
    axes = (0, 2)

    def reference(args):
        x, weight, bias = (a.astype(jnp.float32) for a in args)
        m = x.mean(axes) if training else mean
        v = x.var(axes) if training else var
        y = ((x - m[None, :, None]) * jax.lax.rsqrt(v[None, :, None] + 1e-4) * weight[None, :, None] + bias[None, :, None]).astype(dtype)
        return y, m, v

    run = jax.jit(lambda args, mean, var: ops.batch_norm_forward_jax(*args, running_mean=mean, running_var=var, training=training, eps=1e-4))
    result = run(args, mean, var)
    expected, m, v = reference(args)
    dy = jnp.asarray(rng.normal(size=shape), dtype)
    loss = lambda args: jnp.sum(run(args, mean, var)[0].astype(jnp.float32) * dy)
    ref_loss = lambda args: jnp.sum(reference(args)[0].astype(jnp.float32) * dy)
    gradients = jax.jit(jax.grad(loss))(args)
    ref_gradients = jax.grad(ref_loss)(args)
    tolerance = 0.04 if dtype == jnp.bfloat16 else 0.005 if dtype == jnp.float16 else 5e-5
    for actual, wanted in zip((result[0], *gradients), (expected, *ref_gradients)):
        np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(wanted, np.float32), rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(result[1], mean * 0.9 + m * 0.1 if training else mean, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(result[2], var * 0.9 + v * (0.1 * 51 / 50) if training else var, rtol=2e-5, atol=2e-6)
    for original, value in zip(originals, (*args, mean, var)):
        np.testing.assert_array_equal(np.asarray(value), original)
    if training:
        second = run(args, result[1], result[2])
        np.testing.assert_allclose(second[1], result[1] * 0.9 + m * 0.1, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("groups", [0, -1, 4, True, 1.5])
def test_invalid_groups(groups):
    with pytest.raises((TypeError, ValueError), match="num_groups"):
        ops.group_norm_forward_jax(jnp.ones((2, 6, 7)), groups)


def test_batchnorm_rejects_invalid_state():
    x = jnp.ones((2, 3, 7))
    with pytest.raises(ValueError, match="together"):
        ops.batch_norm_forward_jax(x, running_mean=jnp.zeros(3))
    with pytest.raises(ValueError, match="inference"):
        ops.batch_norm_forward_jax(x, training=False)
    with pytest.raises(ValueError, match="running_var"):
        ops.batch_norm_forward_jax(x, running_mean=jnp.zeros(3), running_var=jnp.ones(4))


@pytest.mark.parametrize("kind", ["group", "instance", "batch"])
@pytest.mark.parametrize("has_weight,has_bias", [(False, False), (True, False), (False, True)])
def test_optional_affine(kind, has_weight, has_bias):
    x = jnp.arange(2 * 6 * 17, dtype=jnp.float32).reshape(2, 6, 17) / 50
    weight = jnp.ones(6) if has_weight else None
    bias = jnp.ones(6) if has_bias else None

    def forward(x, weight, bias):
        if kind == "batch":
            return ops.batch_norm_forward_jax(x, weight, bias)[0]
        if kind == "group":
            return ops.group_norm_forward_jax(x, 2, weight, bias)[0]
        return ops.instance_norm_forward_jax(x, weight, bias)[0]

    out, pullback = jax.vjp(jax.jit(forward), x, weight, bias)
    gradients = pullback(jnp.ones_like(out))
    assert out.shape == x.shape and np.isfinite(np.asarray(out)).all()
    assert (gradients[1] is None) == (weight is None)
    assert (gradients[2] is None) == (bias is None)


def test_mixed_adaptive_affine_dtype():
    x = jnp.arange(2 * 3 * 17, dtype=jnp.bfloat16).reshape(2, 3, 17) / 50
    weight = jnp.ones((2, 17), jnp.float32)
    bias = jnp.zeros((2, 17), jnp.float32)
    args = (x, weight, bias)
    run = lambda args: invoke("layer", args, adaptive=True, zero_centered_gamma=True)
    expected = lambda args: reference("layer", *args, adaptive=True, zero_centered_gamma=True)
    out, pullback = jax.vjp(jax.jit(run), args)
    ref, ref_pullback = jax.vjp(expected, args)
    for actual, wanted in zip((out, *pullback(jnp.ones_like(out))[0]), (ref, *ref_pullback(jnp.ones_like(ref))[0])):
        np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(wanted, np.float32), rtol=0.04, atol=0.04)


def test_sm107_rejects_older_compiler_before_launch(monkeypatch):
    from types import SimpleNamespace
    from cutlass.base_dsl import version_info

    monkeypatch.setattr("cudnn.frost.device.compute_capability", lambda device: (10, 7))
    monkeypatch.setattr("cudnn.frost.buffers.cutedsl_arch_requirement_error", lambda capability: None)
    monkeypatch.setattr(version_info, "CUDA_VERSION", SimpleNamespace(major=13, minor=3))
    with pytest.raises(NotImplementedError, match="CUDA 13.4"):
        ops.instance_norm_forward_jax(jnp.ones((2, 3, 7)))
