# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SE autograd adapter over the fused back-to-back kernels."""

import torch
from torch import Tensor

from .dense import _aligned_gradient
from .runtime import admit, launch, reject_atomic_reductions, require_aligned, source_digest

_WHAT = "SE b2b_causal_conv1d"
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
# Filter widths of the fused kernels, as in the cuDNN library.
MAX_PROJECTION_WIDTH, MAX_MIXER_WIDTH = 32, 256


def _digest():
    return source_digest("b2b.py", "b2b_kernel.py")


@torch.library.custom_op("cudnn::b2b_causal_conv1d_se_fwd", mutates_args=(), device_types="cuda")
def _forward(x: Tensor, weights_proj: Tensor, weights_mixer: Tensor, skip_bias: Tensor) -> tuple[Tensor, Tensor]:
    from .b2b_kernel import launch_b2b_fwd

    admit(_WHAT, x.device)
    require_aligned(_WHAT, x, weights_proj, weights_mixer, skip_bias)
    y = torch.empty((x.shape[0], x.shape[1] // 3, x.shape[2]), device=x.device, dtype=x.dtype)
    y_gated = torch.empty_like(y)
    constants = (weights_proj.shape[1], weights_mixer.shape[1])
    launch(launch_b2b_fwd, "b2b_causal_conv1d_se_forward", _digest(), (x, weights_proj, weights_mixer, skip_bias, y, y_gated), constants)
    return y, y_gated


@_forward.register_fake
def _forward_fake(x, weights_proj, weights_mixer, skip_bias):
    y = torch.empty((x.shape[0], x.shape[1] // 3, x.shape[2]), device=x.device, dtype=x.dtype)
    return y, torch.empty_like(y)


@torch.library.custom_op("cudnn::b2b_causal_conv1d_se_bwd", mutates_args=(), device_types="cuda")
def _backward(
    x: Tensor, weights_proj: Tensor, weights_mixer: Tensor, skip_bias: Tensor, y: Tensor, grad_y_gated: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    from .b2b_kernel import launch_b2b_bwd

    admit(_WHAT, x.device)
    reject_atomic_reductions(_WHAT)
    # Autograd may provide broadcast or offset gradients; materialize them at this allocating API boundary.
    grad_y_gated = _aligned_gradient(grad_y_gated)
    require_aligned(_WHAT, x, weights_proj, weights_mixer, skip_bias, y, grad_y_gated)
    # FP16 and BF16 parameter gradients accumulate in FP32; FP32 and FP64 in their own type.
    compute = torch.float64 if x.dtype == torch.float64 else torch.float32
    dx = torch.empty_like(x)
    dwp, dwm, ds = (torch.empty_like(t, dtype=compute) for t in (weights_proj, weights_mixer, skip_bias))
    constants = (weights_proj.shape[1], weights_mixer.shape[1])
    tensors = (x, weights_proj, weights_mixer, skip_bias, y, grad_y_gated, dx, dwp, dwm, ds)
    launch(launch_b2b_bwd, "b2b_causal_conv1d_se_backward", _digest(), tensors, constants)
    return dx, dwp.to(x.dtype), dwm.to(x.dtype), ds.to(x.dtype)


@_backward.register_fake
def _backward_fake(x, weights_proj, weights_mixer, skip_bias, y, grad_y_gated):
    return torch.empty_like(x), torch.empty_like(weights_proj), torch.empty_like(weights_mixer), torch.empty_like(skip_bias)


def _setup_context(ctx, inputs, output):
    # The discarded intermediate output then arrives in backward as None, not as zeros to inspect:
    # reading tensor values there cannot be traced by torch.compile.
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs, output[0])


def _autograd(ctx, grad_y, grad_y_gated):
    if grad_y is not None:
        raise RuntimeError("Gradient for the intermediate B2B output y is not supported; use cudnn.ops.b2b_causal_conv1d")
    return _backward(*ctx.saved_tensors, grad_y_gated)


_forward.register_autograd(_autograd, setup_context=_setup_context)


def b2b_causal_conv1d(x, weights_proj, weights_mixer, skip_bias):
    """Fused projection, gating and mixer for ``x[B, 3 * D, T]``; returns ``y_gated[B, D, T]``."""
    tensors = (x, weights_proj, weights_mixer, skip_bias)
    if x.dim() != 3 or weights_proj.dim() != 2 or weights_mixer.dim() != 2 or skip_bias.dim() != 1:
        raise ValueError(
            "Expected x(3D: batch, 3*dim, seq_len), weights_proj(2D: 3*dim, K_proj), weights_mixer(2D: dim, K_mixer), skip_bias(1D: dim); "
            f"got {tuple(x.shape)}, {tuple(weights_proj.shape)}, {tuple(weights_mixer.shape)}, {tuple(skip_bias.shape)}"
        )
    batch, channels, tokens = x.shape
    if channels % 3 or weights_proj.shape[0] != channels or weights_mixer.shape[0] * 3 != channels or skip_bias.shape[0] * 3 != channels:
        raise ValueError(
            f"Channel mismatch: x has 3*dim={channels} channels; weights_proj {tuple(weights_proj.shape)}, "
            f"weights_mixer {tuple(weights_mixer.shape)}, skip_bias {tuple(skip_bias.shape)}"
        )
    if not all(t.is_cuda for t in tensors) or any(t.device != x.device for t in tensors):
        raise ValueError("All tensors must be on the same CUDA device")
    if any(t.dtype != x.dtype for t in tensors):
        raise TypeError("Dtype mismatch: " + ", ".join(str(t.dtype) for t in tensors) + " (all must match)")
    if x.dtype not in _DTYPES:
        raise NotImplementedError(f"{_WHAT} requires FP16, BF16, FP32, or FP64 tensors")
    if min(batch, channels, tokens) <= 0:
        raise ValueError(f"{_WHAT} requires positive batch, channel, and token counts")
    if not 2 <= weights_proj.shape[1] <= MAX_PROJECTION_WIDTH or not 2 <= weights_mixer.shape[1] <= MAX_MIXER_WIDTH:
        raise NotImplementedError(
            f"{_WHAT} supports projection widths 2 through {MAX_PROJECTION_WIDTH} and mixer widths 2 through {MAX_MIXER_WIDTH}, "
            f"got {weights_proj.shape[1]} and {weights_mixer.shape[1]}"
        )
    # The kernels put batch or feature tiles in grid.y. Reject geometry CUDA cannot express before compiling.
    if batch > 65535 or channels // 3 > 65535:
        raise NotImplementedError(f"{_WHAT} exceeds its CUDA grid limits for this shape")
    return _forward(*(t.contiguous() for t in tensors))[1]
