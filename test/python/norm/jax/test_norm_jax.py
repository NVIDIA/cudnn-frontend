# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import numpy as np
import pytest

from cudnn.norm._lazy import dsl_unavailable

requirement_error = dsl_unavailable("JAX norm tests")
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

jax = pytest.importorskip("jax", minversion="0.9.1")
import jax.numpy as jnp

from cudnn.ops import layer_norm_forward_jax, rms_norm_forward_jax

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


def invoke(kind, args, normalized_shape=None, eps=1e-5):
    x, weight, bias = args
    if kind == "layer":
        result = layer_norm_forward_jax(x, weight, bias, normalized_shape=normalized_shape, eps=eps)
    else:
        result = rms_norm_forward_jax(x, weight, normalized_shape=normalized_shape, eps=eps)
    assert type(result) is tuple and len(result) == 1
    return result[0]


def reference(kind, args, normalized_shape, eps):
    x, weight, bias = args
    axes = tuple(range(x.ndim - len(normalized_shape), x.ndim))
    y = x.astype(jnp.float32)
    if kind == "layer":
        y = y - jnp.mean(y, axis=axes, keepdims=True)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=axes, keepdims=True) + eps)
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(x.dtype)


def assert_close(actual, expected, dtype):
    tolerance = {jnp.bfloat16: 0.025, jnp.float16: 0.003, jnp.float32: 3e-5}[dtype]
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float32), np.asarray(expected, dtype=np.float32), rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "kind,shape,dtype,normalized_shape,has_weight,has_bias",
    [
        ("layer", (31,), jnp.float32, None, True, True),
        ("layer", (3, 31), jnp.bfloat16, None, False, False),
        ("layer", (2, 3, 5, 8), jnp.float16, (5, 8), True, True),
        ("layer", (7, 128), jnp.float32, 128, False, True),
        ("layer", (128, 4096), jnp.float16, None, True, True),
        ("layer", (2, 32768), jnp.bfloat16, [32768], True, False),
        ("rms", (3, 31), jnp.float16, None, False, False),
        ("rms", (2, 3, 5, 8), jnp.bfloat16, (5, 8), True, False),
        ("rms", (8, 128), jnp.float32, 128, True, False),
        ("rms", (128, 4096), jnp.bfloat16, None, True, False),
        ("rms", (2, 16384), jnp.float32, [16384], True, False),
    ],
)
def test_forward_and_jitted_gradients(kind, shape, dtype, normalized_shape, has_weight, has_bias):
    normalized = (shape[-1],) if normalized_shape is None else (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    eps = 3e-4
    forward = jax.jit(lambda args: invoke(kind, args, normalized_shape, eps))

    def loss(args, cotangent, reference_mode=False):
        y = reference(kind, args, normalized, eps) if reference_mode else forward(args)
        return jnp.sum(y.astype(jnp.float32) * cotangent.astype(jnp.float32))

    gradients = jax.jit(jax.grad(loss))
    reference_gradients = jax.jit(jax.grad(lambda args, cotangent: loss(args, cotangent, True)))
    rng = np.random.default_rng(42)
    for iteration in range(2):
        args = (
            jnp.asarray(rng.normal(0.3 * iteration, 0.7, shape), dtype),
            jnp.asarray(rng.uniform(0.5, 1.5, normalized), dtype) if has_weight else None,
            jnp.asarray(rng.normal(0, 0.2, normalized), dtype) if has_bias else None,
        )
        cotangent = jnp.asarray(rng.normal(size=shape), dtype)
        output = forward(args)
        assert output.shape == shape and output.dtype == dtype
        assert_close(output, reference(kind, args, normalized, eps), dtype)
        actual, expected = gradients(args, cotangent), reference_gradients(args, cotangent)
        for primal, gradient, reference_gradient in zip(args, actual, expected):
            if primal is None:
                assert gradient is None and reference_gradient is None
            else:
                assert gradient.shape == primal.shape and gradient.dtype == primal.dtype
                assert_close(gradient, reference_gradient, dtype)
        if shape == (3, 31) and iteration == 0:
            assert_close(invoke(kind, args, normalized_shape, eps), output, dtype)


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_eager_multidimensional_inputs_reach_bridge_unchanged(kind, monkeypatch):
    from cudnn.norm import jax_api

    shape, normalized_shape = (2, 3, 5, 8), (5, 8)
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(size=shape), jnp.float32)
    weight = jnp.asarray(rng.uniform(0.5, 1.5, normalized_shape), jnp.float32)
    bias = jnp.asarray(rng.normal(size=normalized_shape), jnp.float32) if kind == "layer" else None
    dy = jnp.asarray(rng.normal(size=shape), jnp.float32)

    def check_inputs(factory, expected):
        def bind(config):
            run = factory(config)

            def checked(*arrays):
                for actual, original in zip(arrays, expected):
                    assert actual is original
                return run(*arrays)

            return checked

        return bind

    monkeypatch.setattr(jax_api, "_forward_call", check_inputs(jax_api._forward_call, (x, weight, weight if bias is None else bias)))
    monkeypatch.setattr(jax_api, "_backward_call", check_inputs(jax_api._backward_call, (dy, x, weight)))
    args = (x, weight, bias)
    y, backward = jax.vjp(lambda args: invoke(kind, args, normalized_shape), args)
    expected, reference_backward = jax.vjp(lambda args: reference(kind, args, normalized_shape, 1e-5), args)
    assert_close(y, expected, jnp.float32)
    actual_gradients = backward(dy)[0]
    expected_gradients = reference_backward(dy)[0]
    for actual, expected in zip(actual_gradients, expected_gradients):
        if expected is None:
            assert actual is None
        else:
            assert_close(actual, expected, jnp.float32)


@pytest.mark.parametrize("kind", ["layer", "rms"])
@pytest.mark.parametrize("eps", [0.0, -1e-5, float("nan"), float("inf"), 1e100, 1e-100])
def test_rejects_invalid_epsilon(kind, eps):
    x = jnp.ones((2, 8), jnp.float32)
    with pytest.raises((TypeError, ValueError), match="eps"):
        invoke(kind, (x, None, None), eps=eps)


@pytest.mark.parametrize("kind", ["layer", "rms"])
@pytest.mark.parametrize("normalized_shape", [(), (4, 2), (0,), (2, 2, 8)])
def test_rejects_invalid_normalized_shape(kind, normalized_shape):
    x = jnp.ones((2, 8), jnp.float32)
    with pytest.raises((TypeError, ValueError), match="shape|dimension|positive"):
        invoke(kind, (x, None, None), normalized_shape)


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_rejects_invalid_operands(kind):
    x = jnp.ones((2, 8), jnp.float32)
    with pytest.raises((TypeError, ValueError), match="dtype"):
        invoke(kind, (x.astype(jnp.int32), None, None))
    with pytest.raises((TypeError, ValueError), match="dtype"):
        invoke(kind, (x, jnp.ones((8,), jnp.float16), None))
    with pytest.raises((TypeError, ValueError), match="shape"):
        invoke(kind, (x, jnp.ones((1, 8), jnp.float32), None))
    with pytest.raises((TypeError, ValueError), match="shape|dimension|rank|positive"):
        invoke(kind, (jnp.ones((), jnp.float32), None, None))
    with pytest.raises((TypeError, ValueError), match="shape|dimension|positive"):
        invoke(kind, (jnp.ones((0, 8), jnp.float32), None, None))
    if kind == "layer":
        with pytest.raises((TypeError, ValueError), match="dtype"):
            invoke(kind, (x, None, jnp.ones((8,), jnp.float16)))
        with pytest.raises((TypeError, ValueError), match="shape"):
            invoke(kind, (x, None, jnp.ones((7,), jnp.float32)))


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_rejects_cpu_arrays(kind):
    x = jax.device_put(np.ones((2, 8), np.float32), jax.devices("cpu")[0])
    with pytest.raises((ValueError, NotImplementedError), match="GPU|gpu|CUDA|cuda"):
        invoke(kind, (x, None, None))


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_rejects_unsupported_gpu(kind, monkeypatch):
    monkeypatch.setattr("cudnn.frost.device.compute_capability", lambda device: (8, 0))
    x = jnp.ones((2, 8), jnp.float32)
    with pytest.raises(NotImplementedError, match="SM100"):
        invoke(kind, (x, None, None))


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_local_calls_allow_multiple_processes(kind, monkeypatch):
    monkeypatch.setattr(jax, "process_count", lambda: 8)
    args = (
        jnp.arange(16, dtype=jnp.float32).reshape(2, 8) / 8,
        jnp.linspace(0.5, 1.5, 8, dtype=jnp.float32),
        jnp.linspace(-0.2, 0.2, 8, dtype=jnp.float32) if kind == "layer" else None,
    )
    expected = reference(kind, args, (8,), 1e-5)
    assert_close(invoke(kind, args), expected, jnp.float32)
    run = jax.jit(jax.value_and_grad(lambda values: jnp.square(invoke(kind, values)).sum()))
    actual = run(args)
    expected = jax.value_and_grad(lambda values: jnp.square(reference(kind, values, (8,), 1e-5)).sum())(args)
    for result, desired in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_close(result, desired, jnp.float32)


@pytest.mark.parametrize("capability,target", [((10, 0), "sm_100a"), ((10, 3), "sm_103a")])
def test_tracing_ignores_unrelated_cuda_devices(monkeypatch, capability, target):
    from cudnn.frost import device
    from cudnn.norm import jax_api

    selected = jax.config.jax_default_device.local_hardware_id
    properties = {
        "compute_capability": (capability, (12, 0)),
        "multiprocessor_count": (device.multiprocessor_count(selected), 68),
        "shared_memory_per_block_optin": (device.shared_memory_per_block_optin(selected), 101376),
    }
    monkeypatch.setattr(device, "device_count", lambda: selected + 2)
    monkeypatch.setattr(device, "ambient_device", lambda: selected + 1)
    for name, values in properties.items():
        monkeypatch.setattr(device, name, lambda ordinal, values=values: values[ordinal != selected])
    options = []

    def bridge(launch, *, output_shape_dtype, compile_options, **kwargs):
        options.append(compile_options)
        return lambda *args: jax.tree.map(lambda spec: jnp.zeros(spec.shape, spec.dtype), output_shape_dtype)

    monkeypatch.setattr(jax_api, "call", bridge)
    monkeypatch.setattr(jax_api, "_forward_call", jax_api._forward_call.__wrapped__)
    monkeypatch.setattr(jax_api, "_backward_call", jax_api._backward_call.__wrapped__)
    weight = jnp.ones((8,), jnp.float32)
    jax.jit(jax.value_and_grad(lambda x: layer_norm_forward_jax(x, weight)[0].sum())).lower(jax.ShapeDtypeStruct((2, 8), jnp.float32))
    assert options == [f"--gpu-arch={target}"] * 2


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_multiple_gpus_preserve_placement_and_reuse_compilation(kind):
    capability = str(jax.config.jax_default_device.compute_capability)
    devices = [d for d in jax.local_devices() if d.platform == "gpu" and str(getattr(d, "compute_capability", "")) == capability]
    if len(devices) < 2:
        pytest.skip("needs two visible SM100 or SM103 GPUs with matching capabilities")
    shape = (8, 4096)
    forward = jax.jit(lambda args: invoke(kind, args))
    gradients = jax.grad(lambda args, cotangent: jnp.sum(invoke(kind, args) * cotangent))
    compiled_gradients = jax.jit(gradients)
    reference_gradients = jax.grad(lambda args, cotangent: jnp.sum(reference(kind, args, shape[-1:], 1e-5) * cotangent))
    rng = np.random.default_rng(42)
    for iteration, target in enumerate((devices[0], devices[1], devices[0], devices[1])):
        host_args = (
            rng.normal(0.3 * iteration, 0.7, shape).astype(np.float32),
            rng.uniform(0.5, 1.5, shape[-1:]).astype(np.float32),
            rng.normal(0, 0.2, shape[-1:]).astype(np.float32) if kind == "layer" else None,
        )
        args, cotangent = jax.device_put((host_args, rng.normal(size=shape).astype(np.float32)), target)
        with jax.default_device(target):
            expected = reference(kind, args, shape[-1:], 1e-5), reference_gradients(args, cotangent)
            results = [(forward(args), compiled_gradients(args, cotangent))]
            if iteration == 1:
                results.append((invoke(kind, args), gradients(args, cotangent)))
        for result in results:
            for actual, desired in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
                assert actual.devices() == {target}
                assert_close(actual, desired, jnp.float32)
        if iteration == 1:
            cache_sizes = forward._cache_size(), compiled_gradients._cache_size()
        elif iteration > 1:
            assert (forward._cache_size(), compiled_gradients._cache_size()) == cache_sizes
    with pytest.raises(ValueError, match="same GPU"):
        invoke(kind, (args[0], jax.device_put(args[1], devices[0]), args[2]))


def test_device_properties_follow_ambient_and_build_devices(monkeypatch):
    from cudnn.frost import device
    from cudnn.norm.utils import sm_count, smem_capacity

    counts = {0: 68, 1: 148}
    limits = {0: 101376, 1: 232448}
    monkeypatch.setattr(device, "multiprocessor_count", lambda ordinal: counts[ordinal])
    monkeypatch.setattr(device, "shared_memory_per_block_optin", lambda ordinal: limits[ordinal])
    monkeypatch.setattr(device, "ambient_device", lambda: 0)
    assert (sm_count(), smem_capacity()) == (68, 101376)
    with device.build_device(1):
        assert (sm_count(), smem_capacity()) == (148, 232448)
    assert (sm_count(), smem_capacity()) == (68, 101376)
    monkeypatch.setattr(device, "ambient_device", lambda: 1)
    assert (sm_count(), smem_capacity()) == (148, 232448)


def test_torch_free_forward_and_gradients():
    script = """
import sys
class RejectTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise RuntimeError("torch import attempted: " + fullname)
sys.meta_path.insert(0, RejectTorch())
import jax
import jax.numpy as jnp
from cudnn import ops
from cudnn.ops import layer_norm_forward_jax, rms_norm_forward_jax
target = next(device for device in jax.local_devices() if device.platform == "gpu" and str(getattr(device, "compute_capability", "")) in ("9.0", "10.0", "10.3", "10.7"))
with jax.default_device(target):
    for rows, cols in ((3, 31), (2, 16384)):
        x = jnp.arange(rows * cols, dtype=jnp.float32).reshape(rows, cols) / (rows * cols)
        weight = jnp.linspace(0.5, 1.5, cols, dtype=jnp.float32)
        bias = jnp.linspace(-0.2, 0.2, cols, dtype=jnp.float32)
        for op, args in ((layer_norm_forward_jax, (x, weight, bias)), (rms_norm_forward_jax, (x, weight))):
            run = jax.jit(jax.value_and_grad(lambda args: jnp.square(op(*args)[0]).sum()))
            value, gradients = jax.block_until_ready(run(args))
            assert jnp.isfinite(value) and all(jnp.all(jnp.isfinite(g)) for g in gradients)
    x = jnp.arange(2 * 6 * 17, dtype=jnp.float32).reshape(2, 6, 17) / 204
    args = (x, jnp.ones(6), jnp.zeros(6))
    for op in (lambda x, w, b: ops.group_norm_forward_jax(x, 2, w, b), ops.instance_norm_forward_jax, ops.batch_norm_forward_jax):
        value, gradients = jax.block_until_ready(jax.jit(jax.value_and_grad(lambda args: jnp.square(op(*args)[0]).sum()))(args))
        assert jnp.isfinite(value) and all(jnp.all(jnp.isfinite(g)) for g in gradients)
    adaptive = lambda args: layer_norm_forward_jax(*args, adaptive=True, zero_centered_gamma=True)[0]
    args = (x, jnp.ones((2, 17)), jnp.zeros((2, 17)))
    value, gradients = jax.block_until_ready(jax.jit(jax.value_and_grad(lambda args: jnp.square(adaptive(args)).sum()))(args))
    assert jnp.isfinite(value) and all(jnp.all(jnp.isfinite(g)) for g in gradients)
    if str(target.compute_capability) != "9.0":
        x = jnp.ones((2, 1024), jnp.float32)
        y, = jax.jit(lambda x: rms_norm_forward_jax(x, batch_invariant=True))(x)
        assert jnp.all(jnp.isfinite(y))
assert "torch" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        timeout=300,
    )
