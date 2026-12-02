# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functional BatchNorm state and native forward/backward launchers for JAX."""

from dataclasses import dataclass
from functools import lru_cache, partial
from numbers import Real
import math

import jax
import jax.numpy as jnp

from cudnn._jax import call
from .config_sm100 import BatchNormSpec, NormVariant, batchnorm_spec
from .jax_api import _configuration, _require_array


@dataclass(frozen=True)
class _Config:
    spec: BatchNormSpec
    dtype: str
    has_beta: bool
    epsilon: float
    momentum: float
    training: bool
    update_running: bool
    device: int
    gpu_arch: str


@lru_cache(maxsize=128)
def _forward_call(config):
    from cudnn.frost.device import build_device
    from .jax_spatial_kernels import make_batchnorm

    spec = config.spec
    dtype = {"bf16": jnp.bfloat16, "fp16": jnp.float16, "fp32": jnp.float32}[config.dtype]
    stats = jax.ShapeDtypeStruct((spec.C,), jnp.float32)
    with build_device(config.device):
        launch = make_batchnorm(spec, config.has_beta, config.epsilon, config.momentum, config.training, config.update_running)
    outputs = (jax.ShapeDtypeStruct((spec.N, spec.C, spec.S), dtype), stats, stats)
    aliases = None
    if config.update_running:
        outputs += (stats, stats)
        aliases = {3: 3, 4: 4}
    return call(launch, output_shape_dtype=outputs, input_output_aliases=aliases, use_static_tensors=True, compile_options=f"--gpu-arch={config.gpu_arch}")


@lru_cache(maxsize=128)
def _backward_call(config):
    from cudnn.frost.device import build_device
    from .jax_spatial_kernels import make_batchnorm

    spec = config.spec
    dtype = {"bf16": jnp.bfloat16, "fp16": jnp.float16, "fp32": jnp.float32}[config.dtype]
    parameter = jax.ShapeDtypeStruct((spec.C,), jnp.float32)
    with build_device(config.device):
        launch = make_batchnorm(spec, config.has_beta, config.epsilon, config.momentum, config.training, False, backward=True)
    outputs = (jax.ShapeDtypeStruct((spec.N, spec.C, spec.S), dtype), parameter, parameter if config.has_beta else None)
    return call(launch, output_shape_dtype=outputs, use_static_tensors=True, compile_options=f"--gpu-arch={config.gpu_arch}")


def _forward(config, x, weight, bias, running_mean, running_var):
    gamma = jnp.ones((config.spec.C,), x.dtype) if weight is None else weight
    beta = gamma if bias is None else bias
    y, mean, rstd, *updated = _forward_call(config)(x, gamma, beta, running_mean, running_var)
    state = tuple(updated) if updated else (running_mean, running_var)
    outputs = (y.reshape(x.shape), *(None if s is None else jax.lax.stop_gradient(s) for s in state))
    return outputs, (x, weight, bias, gamma, mean, rstd)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def _normalize(config, x, weight, bias, running_mean, running_var):
    return _forward(config, x, weight, bias, running_mean, running_var)[0]


def _backward(config, residual, cotangents):
    x, weight, bias, gamma, mean, rstd = residual
    dx, dgamma, dbeta = _backward_call(config)(cotangents[0], x, gamma, mean, rstd)
    return dx.reshape(x.shape), None if weight is None else dgamma.astype(weight.dtype), None if bias is None else dbeta.astype(bias.dtype), None, None


_normalize.defvjp(_forward, _backward)


def batch_norm_forward_jax(x, weight=None, bias=None, *, running_mean=None, running_var=None, training=True, momentum=0.1, eps=1e-5):
    """Return (y, running_mean, running_var) without mutating the supplied state.

    X is [N, C, *spatial]. Optional affine vectors match X's dtype; running
    statistics are FP32 [C]. Training uses population variance for normalization
    and unbiased variance for the running update. State outputs are stop-gradient;
    only X and affine parameters have first-order derivatives.
    """
    if not isinstance(training, bool):
        raise TypeError("training must be a static bool")
    if not isinstance(momentum, Real) or isinstance(momentum, bool) or not math.isfinite(momentum) or not 0 <= momentum <= 1:
        raise ValueError("momentum must be a finite static scalar in [0, 1]")
    if (running_mean is None) != (running_var is None):
        raise ValueError("running_mean and running_var must be supplied together")
    if not training and running_mean is None:
        raise ValueError("inference requires running_mean and running_var")
    base = _configuration(x, weight, bias, None, eps, NormVariant.INSTANCE_NORM)
    spec = batchnorm_spec(x.shape)
    if training and spec.count <= 1:
        raise ValueError("BatchNorm training requires more than one value per channel")
    for name, value in (("running_mean", running_mean), ("running_var", running_var)):
        if value is not None:
            _require_array(value, name)
            if value.shape != (spec.C,) or value.dtype != jnp.float32:
                raise ValueError(f"{name} must be float32 with shape {(spec.C,)}")
    from .jax_api import _target_device

    device, arch = _target_device(x, weight, bias, running_mean, running_var)
    config = _Config(spec, base.dtype, bias is not None, base.epsilon, float(momentum), training, training and running_mean is not None, device, arch)
    return _normalize(config, x, weight, bias, running_mean, running_var)
