# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functional normalization with native CuTeDSL reverse-mode derivatives."""

from dataclasses import dataclass, replace
from functools import lru_cache, partial
import math
from numbers import Integral, Real

from cudnn._jax import call, zeros_init

import jax
import jax.numpy as jnp

from ._lazy import dsl_unavailable

_requirement_error = dsl_unavailable("JAX normalization")
if _requirement_error:
    raise ImportError(_requirement_error)

from .config_sm100 import NormVariant, RowwiseSpec, rowwise_spec
from .jax_kernels import make_backward, make_forward


@dataclass(frozen=True)
class _Config:
    spec: RowwiseSpec
    dtype: str
    has_beta: bool
    epsilon: float
    device: int
    gpu_arch: str
    affine: tuple | None = None
    batch_invariant: bool = False


def _require_array(value, name):
    if not isinstance(value, (jax.Array, jax.core.Tracer)):
        raise TypeError(f"{name} must be a JAX array")


def _target_device(*arrays):
    from cudnn.frost.device import compute_capability

    placed = {device for x in arrays if isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer) for device in x.devices()}
    if len(placed) > 1:
        raise ValueError("JAX normalization arrays must be on the same GPU")
    # Tracers have no concrete placement. The default device supplies tuning
    # properties and the compiler target; XLA places execution.
    target = next(iter(placed)) if placed else (jax.config.jax_default_device or jax.local_devices()[0])
    if target.platform != "gpu":
        raise NotImplementedError(f"JAX normalization requires a CUDA GPU; got {target.platform}")
    device = target.local_hardware_id
    capability = compute_capability(device)
    if capability not in ((9, 0), (10, 0), (10, 3), (10, 7)):
        raise NotImplementedError(f"JAX normalization requires SM90, SM100, SM103 or SM107; got {capability}")
    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    if reason := cutedsl_arch_requirement_error(capability):
        raise NotImplementedError(reason)
    if capability == (10, 7):
        from cutlass.base_dsl.version_info import CUDA_VERSION

        compiler = (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
        if compiler < (13, 4):
            raise NotImplementedError(
                f"JAX normalization on SM107 requires a CuTe DSL compiler using CUDA 13.4 or later; found CUDA {compiler[0]}.{compiler[1]}. "
                "Install the nvidia-cutlass-dsl[cu13] toolchain under a CUDA 13 driver."
            )
    return device, f"sm_{capability[0]}{capability[1]}a"


def _configuration(x, weight, bias, normalized_shape, eps, variant, *, num_groups=None, adaptive=False, zero_centered_gamma=False):
    _require_array(x, "x")
    if not x.shape or any(not isinstance(dim, Integral) or dim <= 0 for dim in x.shape):
        raise ValueError("x must have a positive static shape with at least one dimension")
    dtypes = {jnp.dtype(jnp.bfloat16): "bf16", jnp.dtype(jnp.float16): "fp16", jnp.dtype(jnp.float32): "fp32"}
    if x.dtype not in dtypes:
        raise TypeError(f"x must have dtype bfloat16, float16, or float32; got {x.dtype}")
    spatial = variant in (NormVariant.INSTANCE_NORM, NormVariant.GROUP_NORM)
    if not isinstance(adaptive, bool) or not isinstance(zero_centered_gamma, bool):
        raise TypeError("adaptive and zero_centered_gamma must be static bools")
    if zero_centered_gamma and weight is None:
        raise ValueError("zero_centered_gamma requires weight")
    if spatial:
        if x.ndim < 2:
            raise ValueError("spatial normalization requires x shaped [N, C, *spatial]")
        if variant == NormVariant.GROUP_NORM:
            if not isinstance(num_groups, Integral) or isinstance(num_groups, bool) or num_groups <= 0 or x.shape[1] % num_groups:
                raise ValueError("num_groups must be a positive static divisor of the channel count")
        shape = (x.shape[1],)
    elif normalized_shape is None:
        shape = x.shape[-1:]
    elif isinstance(normalized_shape, Integral) and not isinstance(normalized_shape, bool):
        shape = (int(normalized_shape),)
    elif isinstance(normalized_shape, (tuple, list)):
        shape = tuple(normalized_shape)
    else:
        raise TypeError("normalized_shape must be a static integer or sequence of integers")
    if not shape or any(not isinstance(dim, Integral) or isinstance(dim, bool) or dim <= 0 for dim in shape):
        raise ValueError("normalized_shape must contain positive static dimensions")
    if not spatial and (len(shape) > x.ndim or tuple(x.shape[-len(shape) :]) != shape):
        raise ValueError(f"normalized_shape {shape} must match the trailing dimensions of x.shape {x.shape}")
    if adaptive:
        if weight is None or x.ndim <= len(shape):
            raise ValueError("adaptive normalization requires weight and a leading batch axis")
        shape = (x.shape[0], *shape)
    for name, value in (("weight", weight), ("bias", bias)):
        if value is None:
            continue
        _require_array(value, name)
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}; got {value.shape}")
        if value.dtype != x.dtype and not ((adaptive or zero_centered_gamma) and value.dtype == jnp.float32):
            raise TypeError(f"{name} dtype must match x dtype {x.dtype}; got {value.dtype}")
    if not isinstance(eps, Real) or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive static scalar")
    if not float(jnp.finfo(jnp.float32).smallest_subnormal) <= eps <= float(jnp.finfo(jnp.float32).max):
        raise ValueError("eps must be within the positive finite float32 range")
    normalized = shape[1:] if adaptive else shape
    spec = rowwise_spec(variant, x.shape, normalized_shape=normalized, num_groups=num_groups)
    affine = None
    if adaptive or zero_centered_gamma:
        from .dtypes import DTYPE_TO_CUTLASS

        batches = x.shape[0] if adaptive else 1
        per_row = variant == NormVariant.INSTANCE_NORM
        if per_row:
            batches = spec.R if adaptive else x.shape[1]
        affine = (batches, spec.R // batches, DTYPE_TO_CUTLASS[dtypes[weight.dtype]] if zero_centered_gamma else None, per_row)
        spec = replace(spec, gamma_len=math.prod(shape))
    if spec.R * spec.M >= 2**31:
        raise ValueError("JAX normalization requires the flattened tensor size to fit signed int32")
    device, gpu_arch = _target_device(x, weight, bias)
    return _Config(spec, dtypes[x.dtype], bias is not None, float(eps), device, gpu_arch, affine)


@lru_cache(maxsize=128)
def _forward_call(config):
    from cudnn.frost.device import build_device

    spec = config.spec
    with build_device(config.device):
        if config.batch_invariant:
            from .jax_spatial_kernels import make_batch_invariant

            launch = make_batch_invariant(spec, config.dtype, config.epsilon, config.device)
        elif config.affine is not None or spec.variant in (NormVariant.INSTANCE_NORM, NormVariant.GROUP_NORM):
            from .jax_spatial_kernels import make_rowwise

            launch = make_rowwise(spec, config.dtype, config.has_beta, config.epsilon, affine=config.affine)
        else:
            launch = make_forward(
                spec.R,
                spec.M,
                config.dtype,
                has_mean=spec.has_mean,
                has_beta=config.has_beta,
                epsilon=config.epsilon,
            )
    dtype = {"bf16": jnp.bfloat16, "fp16": jnp.float16, "fp32": jnp.float32}[config.dtype]
    stats = jax.ShapeDtypeStruct((spec.R,), jnp.float32)
    outputs = (jax.ShapeDtypeStruct((spec.R, spec.M), dtype), stats if spec.has_mean else None, stats)
    return call(launch, output_shape_dtype=outputs, use_static_tensors=True, compile_options=f"--gpu-arch={config.gpu_arch}")


@lru_cache(maxsize=128)
def _backward_call(config):
    from cudnn.frost.device import build_device, multiprocessor_count

    spec = config.spec
    with build_device(config.device):
        if config.affine is not None or spec.variant in (NormVariant.INSTANCE_NORM, NormVariant.GROUP_NORM):
            from .jax_spatial_kernels import make_spatial_backward

            launch, partial_shape = make_spatial_backward(
                spec, config.dtype, config.has_beta, config.epsilon, config.affine, multiprocessor_count(config.device)
            )
        else:
            launch, partial_shape = make_backward(
                spec.R,
                spec.M,
                config.dtype,
                has_mean=spec.has_mean,
                has_beta=config.has_beta,
                sm_count=multiprocessor_count(config.device),
            )
    dtype = {"bf16": jnp.bfloat16, "fp16": jnp.float16, "fp32": jnp.float32}[config.dtype]
    parameter = jax.ShapeDtypeStruct((spec.gamma_len,), jnp.float32)
    partials = jax.ShapeDtypeStruct(partial_shape, jnp.float32) if partial_shape is not None else None
    outputs = (
        jax.ShapeDtypeStruct((spec.R, spec.M), dtype),
        parameter,
        parameter if config.has_beta else None,
        partials,
        partials if config.has_beta else None,
    )
    initialized = {1: zeros_init}
    if config.has_beta:
        initialized[2] = zeros_init
    if partial_shape is not None and spec.variant in (NormVariant.INSTANCE_NORM, NormVariant.GROUP_NORM):
        initialized[3] = zeros_init
        if config.has_beta:
            initialized[4] = zeros_init
    return call(
        launch,
        output_shape_dtype=outputs,
        initialized_outputs=initialized,
        use_static_tensors=True,
        compile_options=f"--gpu-arch={config.gpu_arch}",
    )


def _forward(config, x, weight, bias):
    gamma = jnp.ones((config.spec.gamma_len,), dtype=x.dtype) if weight is None else weight
    beta = bias
    if bias is None and config.affine is None and config.spec.variant in (NormVariant.LAYER_NORM, NormVariant.RMS_NORM):
        beta = gamma
    y, mean, rstd = _forward_call(config)(x, gamma, beta)
    return y.reshape(x.shape), (x, weight, bias, gamma, mean, rstd)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def _normalize(config, x, weight, bias):
    return _forward(config, x, weight, bias)[0]


def _backward(config, residual, dy):
    x, weight, bias, gamma, mean, rstd = residual
    dx, dgamma, dbeta, *_ = _backward_call(config)(dy, x, gamma, mean, rstd)
    dweight = None if weight is None else dgamma.reshape(weight.shape).astype(weight.dtype)
    dbias = None if bias is None else dbeta.reshape(bias.shape).astype(bias.dtype)
    return dx.reshape(x.shape), dweight, dbias


_normalize.defvjp(_forward, _backward)


def layer_norm_forward_jax(x, weight=None, bias=None, *, normalized_shape=None, eps=1e-5, adaptive=False, zero_centered_gamma=False):
    """Normalize trailing dimensions with first-order x/weight/bias gradients.

    Inputs have matching BF16, FP16, or FP32 dtype. Affine parameters, when present,
    have exactly ``normalized_shape``; the default normalizes the last dimension.
    ``normalized_shape`` and positive ``eps`` are static under ``jax.jit``.
    Adaptive affine uses [N, *normalized_shape] parameters. Zero-centered gamma
    uses weight + 1 rounded to the weight dtype. Shared parameter gradients use
    FP32 atomic accumulation and need not be bitwise repeatable.
    Returns ``(y,)``; ``y`` has the same shape and dtype as ``x``.
    """
    config = _configuration(x, weight, bias, normalized_shape, eps, NormVariant.LAYER_NORM, adaptive=adaptive, zero_centered_gamma=zero_centered_gamma)
    return (_normalize(config, x, weight, bias),)


def rms_norm_forward_jax(x, weight=None, *, normalized_shape=None, eps=1e-5, adaptive=False, zero_centered_gamma=False, batch_invariant=False):
    """RMS-normalize trailing dimensions with first-order x/weight gradients.

    The dtype, shape, and static-argument contract matches :func:`layer_norm_forward_jax`.
    No bias is applied; omitted weight means one.
    Weight gradients use FP32 atomic accumulation and need not be bitwise repeatable.
    Returns ``(y,)``; ``y`` has the same shape and dtype as ``x``.
    """
    config = _configuration(x, weight, None, normalized_shape, eps, NormVariant.RMS_NORM, adaptive=adaptive, zero_centered_gamma=zero_centered_gamma)
    if not isinstance(batch_invariant, bool):
        raise TypeError("batch_invariant must be a static bool")
    if batch_invariant and (adaptive or zero_centered_gamma):
        raise ValueError("batch-invariant RMSNorm requires ordinary shared affine parameters")
    config = replace(config, batch_invariant=batch_invariant)
    return (_normalize(config, x, weight, None),)


def group_norm_forward_jax(x, num_groups, weight=None, bias=None, *, eps=1e-5):
    """Group-normalize [N, C, *spatial]; return (y,) with first-order gradients."""
    config = _configuration(x, weight, bias, None, eps, NormVariant.GROUP_NORM, num_groups=num_groups)
    return (_normalize(config, x, weight, bias),)


def instance_norm_forward_jax(x, weight=None, bias=None, *, eps=1e-5, adaptive=False, zero_centered_gamma=False):
    """Instance-normalize [N, C, *spatial]; optional adaptive affine is [N, C]."""
    config = _configuration(x, weight, bias, None, eps, NormVariant.INSTANCE_NORM, adaptive=adaptive, zero_centered_gamma=zero_centered_gamma)
    return (_normalize(config, x, weight, bias),)
