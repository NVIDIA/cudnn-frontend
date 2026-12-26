# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense SE autograd adapters: the tuned BF16 width-four SiLU route and the general NCW and channel-last route."""

from functools import cache
from hashlib import sha256
from pathlib import Path
import warnings

import torch
from torch import Tensor

from .packed import _require_dsl
from .runtime import admit, launch, reject_atomic_reductions, require_aligned, require_arch, source_digest, stream_multiprocessors

# GPUs of the tuned BF16 width-four SiLU route. Its persistent backward stays on SM103/SM107.
DENSE_CAPABILITIES = ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (10, 7), (12, 0))


@cache
def _source_digest():
    here = Path(__file__).resolve().parent
    return sha256(
        b"".join(
            (here / name).read_bytes()
            for name in (
                "dense.py",
                "runtime.py",
                "kernel.py",
                "backward_kernel.py",
                "persistent_backward.py",
                "packed_kernel.py",
            )
        )
    ).hexdigest()


def _aligned_gradient(dy):
    """A contiguous gradient view can still start off a 16-byte boundary; the kernels copy it with 128-bit loads."""
    dy = dy.contiguous()
    return dy.clone() if dy.data_ptr() % 16 else dy


def _persistent_shape(shape, capability):
    batch, tokens, channels = shape
    return capability in ((10, 3), (10, 7)) and channels == 2048 and batch * tokens * channels >= 100_000_000 and 1 < tokens and batch * tokens <= 2**31 - 257


def _compiled(kind, tensors):
    _require_dsl()
    import cutlass
    from cutlass.cute.runtime import make_fake_tensor
    from cuda.bindings import driver as cuda
    from cudnn.frost.compiled_cache import compile_cached

    if kind == "forward":
        from .kernel import launch_fwd as entry

        extra = (4, True, True, 8, 8, False)
    elif kind == "backward":
        from .backward_kernel import launch_bwd as entry

        extra = (4, True, True, 32)
    else:
        from .persistent_backward import launch_supported_backward as entry

        extra = (4, True, True, True, True)
    dtypes = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32, torch.int32: cutlass.Int32}
    args, signature = [], []
    for t in tensors:
        if t is None:
            args.append(None)
            signature.append(None)
        else:
            args.append(make_fake_tensor(dtypes[t.dtype], tuple(t.shape), tuple(t.stride())))
            signature.append((str(t.dtype), tuple(t.shape), tuple(t.stride())))
    key = repr((_source_digest(), kind, signature))
    with torch.cuda.device(tensors[0].device):
        return compile_cached(entry, *args, cuda.CUstream(0), *extra, cache_key=key, symbol="causal_conv1d_se_dense_" + kind, options="--enable-tvm-ffi")


def _launch(kind, tensors):
    from cuda.bindings import driver as cuda

    from cudnn._device import execution_context

    with torch.cuda.device(tensors[0].device):
        stream = cuda.CUstream(torch.cuda.current_stream(tensors[0].device).cuda_stream)
        with execution_context(int(stream), torch.cuda.current_device()):
            fn = _compiled(kind, tensors)
            fn(*tensors, stream)


@torch.library.custom_op("cudnn::causal_conv1d_dense_se_fwd", mutates_args=(), device_types="cuda")
def _forward(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    _require_dsl()
    capability = torch.cuda.get_device_capability(x.device)
    require_arch(capability)
    if capability not in DENSE_CAPABILITIES:
        raise NotImplementedError("dense SE causal_conv1d is qualified on SM80/86/89/90/100/103/107/120")
    if any(t.data_ptr() % 16 for t in (x, weight, bias)):
        raise ValueError("dense SE tensors require 16-byte aligned storage")
    y = torch.empty_like(x)
    _launch("forward", (x, weight, bias, y))
    return y


@_forward.register_fake
def _forward_fake(x, weight, bias):
    return torch.empty_like(x)


@torch.library.custom_op("cudnn::causal_conv1d_dense_se_bwd", mutates_args=(), device_types="cuda")
def _backward(x: Tensor, weight: Tensor, bias: Tensor, dy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    with torch.cuda.device(x.device):
        capability = torch.cuda.get_device_capability(x.device)
        multiprocessors = stream_multiprocessors(x.device)
    persistent = _persistent_shape(x.shape, capability)
    if not persistent and torch.are_deterministic_algorithms_enabled():
        message = "dense SE tiled backward uses atomic parameter reductions; deterministic mode requires the large SM103/SM107 persistent route or packed SE"
        if not torch.is_deterministic_algorithms_warn_only_enabled():
            raise RuntimeError(message)
        warnings.warn(message, UserWarning, stacklevel=2)
    # Autograd may provide broadcast or offset gradients; materialize them at this allocating API boundary.
    dy = _aligned_gradient(dy)
    dx = torch.empty_like(x)
    dz = torch.empty_like(x, dtype=torch.float32)
    if persistent:
        batch, tokens, channels = x.shape
        cu = torch.arange(batch + 1, dtype=torch.int32, device=x.device) * tokens
        dw, db = torch.empty_like(weight), torch.empty_like(bias)
        partials = torch.empty((max(1, (2 * multiprocessors) // ((channels + 255) // 256)), 5, channels), device=x.device, dtype=torch.float32)
        args = (
            x.view(-1, channels),
            weight.T,
            bias,
            cu,
            None,
            dy.view(-1, channels),
            None,
            dz.view(-1, channels),
            dx.view(-1, channels),
            dw.T,
            db,
            None,
            partials,
        )
        _launch("persistent", args)
    else:
        dw = torch.empty_like(weight, dtype=torch.float32)
        db = torch.empty_like(bias, dtype=torch.float32)
        _launch("backward", (x, weight, bias, dy, dz, dx, dw, db))
        dw, db = dw.to(weight.dtype), db.to(bias.dtype)
    return dx, dw, db


@_backward.register_fake
def _backward_fake(x, weight, bias, dy):
    return torch.empty_like(x), torch.empty_like(weight), torch.empty_like(bias)


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _autograd(ctx, dy):
    return _backward(*ctx.saved_tensors, dy)


_forward.register_autograd(_autograd, setup_context=_setup_context)


def _forward_token_tile(elements, capability):
    """Token rows per block of the width-four SiLU schedule ``launch_fwd`` selects for this size and GPU."""
    if elements < 32_000_000 or capability[0] < 10:
        return 8
    if elements < 100_000_000:
        return 256 if capability == (10, 0) and elements < 48_000_000 else 512
    return 256


def _tuned(x, weight, bias, activation):
    """The configuration this adapter was tuned and timed for: BF16, width four, SiLU, channel-last storage."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == x.dtype
        and (bias is None or bias.dtype == x.dtype)
        and activation == "silu"
        and weight.shape[1] == 4
        and x.shape[1] > 0
        and x.shape[1] % 8 == 0
        and x.transpose(1, 2).is_contiguous()
    )


def _tuned_dense(x, weight, bias):
    if x.shape[0] <= 0 or x.shape[2] <= 0:
        raise ValueError("dense SE causal_conv1d requires positive batch and token counts; use packed offsets for empty inputs")
    # The K4 forward schedules put batch in grid.z and token tiles in grid.y.
    # Reject unsupported launch geometry before compiling.
    elements = x.shape[0] * x.shape[1] * x.shape[2]
    capability = torch.cuda.get_device_capability(x.device)
    tile = _forward_token_tile(elements, capability)
    differentiable = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, weight, bias))
    if differentiable and not _persistent_shape((x.shape[0], x.shape[2], x.shape[1]), capability):
        # The tiled backward puts its own, shorter token tiles in grid.y.
        tile = min(tile, backward_rows(True))
    if x.shape[0] > 65535 or (x.shape[2] + tile - 1) // tile > 65535 or x.shape[1] > 2**31 - 1024:
        raise NotImplementedError("dense SE causal_conv1d exceeds its CUDA grid limits; use packed offsets")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("dense SE weight and bias must be on the input device")
    x_btd = x.transpose(1, 2)
    # The existing dense SE kernels consume contiguous [K, C] filters.
    # Prepare once for forward and retain that same tensor for backward.
    weight_kc = weight.T.contiguous()
    bias = torch.zeros(x.shape[1], dtype=x.dtype, device=x.device) if bias is None else bias.contiguous()
    return _forward(x_btd, weight_kc, bias).transpose(1, 2)


# The general route: FP16, BF16, FP32 or FP64, identity or SiLU, NCW or channel-last storage.
_WHAT = "dense SE causal_conv1d"
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
# Filter widths of the NCW and channel-last kernels, as in the cuDNN library.
MAX_WIDTH = {False: 256, True: 128}


def forward_schedule(shape, dtype, width, channel_last, capability):
    """Tile, vector width and paired-FP32 arithmetic of ``launch_fwd``.

    ``shape`` is the kernel layout: ``[B, T, D]`` channel-last, ``[B, D, T]`` otherwise.
    These are the choices the kernels were compared with the cuDNN library under.
    """
    if not channel_last:
        return 8, (8 if shape[2] % 8 == 0 and dtype != torch.float64 else 1), False
    batch, tokens, channels = shape
    elements = batch * tokens * channels
    if dtype == torch.float64 or width >= 64:
        vector = 1
    elif channels % 4 == 0 and (channels > 768 or elements > 10_000_000):
        vector = 4
    else:
        vector = 2 if channels % 2 == 0 else 1
    if width >= 32:
        tile = 4
    elif dtype == torch.float32 and elements >= 8_000_000:
        tile = 16
    else:
        tile = 32 if elements >= 32_000_000 else 8
    return tile, vector, vector > 1 and capability[0] >= 10


def backward_rows(channel_last):
    """Token rows per block of ``launch_bwd``."""
    return 32 if channel_last else 4


def _ncw_backward_grid(batch, channels, tokens, dtype, width, silu, capability):
    """Grid of ``launch_bwd`` for NCW storage ``[B, D, T]``.

    Mirrors ``_ncw_warps``, ``_ncw_batch_group`` and the NCW branch of ``launch_bwd`` in
    backward_kernel.py, which read the same choices from the DSL target; keep them in step.
    """
    sm86 = capability == (8, 6)
    short = tokens <= 256
    half = dtype in (torch.float16, torch.bfloat16)
    rows = 16 if sm86 and tokens >= 1024 else backward_rows(False)
    if capability in ((10, 0), (10, 3)) and half and width == 32 and short:
        warps = 1
    else:
        warps = 1 if (width >= 64 and short) or (sm86 and half and tokens % 8 != 0) else 4
    group = 1
    if capability[0] == 8 and dtype == torch.float32 and short:
        if capability[1] == 9:
            group = 32 if silu else 16
        elif capability[1] == 6 and silu:
            group = 8
        if batch % group:
            group = 1
    token_tiles, channel_tiles = -(-tokens // (256 * rows)), -(-channels // warps)
    if group > 1:
        return token_tiles * group, channel_tiles, batch // group
    if sm86 and short and not (silu and dtype == torch.float32) and batch <= 65535:
        return token_tiles, channel_tiles, batch
    return token_tiles * channel_tiles * batch, 1, 1


def _width(weight, channel_last):
    return weight.shape[0] if channel_last else weight.shape[1]


def _compute_dtype(dtype):
    # FP16 and BF16 parameter gradients accumulate in FP32; FP32 and FP64 in their own type.
    return torch.float64 if dtype == torch.float64 else torch.float32


@torch.library.custom_op("cudnn::causal_conv1d_dense_se_general_fwd", mutates_args=(), device_types="cuda")
def _general_forward(x: Tensor, weight: Tensor, bias: Tensor, silu: bool, channel_last: bool) -> Tensor:
    from .kernel import launch_fwd

    capability = admit(_WHAT, x.device)
    require_aligned(_WHAT, x, weight, bias)
    y = torch.empty_like(x)
    width = _width(weight, channel_last)
    constants = (width, silu, channel_last, *forward_schedule(tuple(x.shape), x.dtype, width, channel_last, capability))
    launch(launch_fwd, "causal_conv1d_se_dense_forward", source_digest("dense.py", "kernel.py"), (x, weight, bias, y), constants)
    return y


@_general_forward.register_fake
def _general_forward_fake(x, weight, bias, silu, channel_last):
    return torch.empty_like(x)


@torch.library.custom_op("cudnn::causal_conv1d_dense_se_general_bwd", mutates_args=(), device_types="cuda")
def _general_backward(x: Tensor, weight: Tensor, bias: Tensor, dy: Tensor, silu: bool, channel_last: bool) -> tuple[Tensor, Tensor, Tensor]:
    from .backward_kernel import launch_bwd

    admit(_WHAT, x.device)
    reject_atomic_reductions(_WHAT)
    # Autograd may provide broadcast or offset gradients; materialize them at this allocating API boundary.
    dy = _aligned_gradient(dy)
    require_aligned(_WHAT, x, weight, bias, dy)
    compute = _compute_dtype(x.dtype)
    dx = torch.empty_like(x)
    dz = torch.empty_like(x, dtype=compute)
    dw = torch.empty_like(weight, dtype=compute)
    db = torch.empty_like(bias, dtype=compute)
    constants = (_width(weight, channel_last), silu, channel_last, backward_rows(channel_last))
    launch(launch_bwd, "causal_conv1d_se_dense_backward", source_digest("dense.py", "backward_kernel.py"), (x, weight, bias, dy, dz, dx, dw, db), constants)
    return dx, dw.to(weight.dtype), db.to(bias.dtype)


@_general_backward.register_fake
def _general_backward_fake(x, weight, bias, dy, silu, channel_last):
    return torch.empty_like(x), torch.empty_like(weight), torch.empty_like(bias)


def _general_setup_context(ctx, inputs, output):
    x, weight, bias, silu, channel_last = inputs
    ctx.save_for_backward(x, weight, bias)
    ctx.silu, ctx.channel_last = silu, channel_last


def _general_autograd(ctx, dy):
    return (*_general_backward(*ctx.saved_tensors, dy, ctx.silu, ctx.channel_last), None, None)


_general_forward.register_autograd(_general_autograd, setup_context=_general_setup_context)


def _general_check(x, weight, bias, batch, channels, tokens, width, channel_last, silu):
    if not x.is_cuda or x.dtype not in _DTYPES:
        raise NotImplementedError(f"{_WHAT} requires FP16, BF16, FP32, or FP64 CUDA activations")
    if weight.dtype != x.dtype or (bias is not None and bias.dtype != x.dtype):
        raise NotImplementedError(f"{_WHAT} requires the filter and bias to have the activation dtype")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError(f"{_WHAT} filter and bias must be on the input device")
    if min(batch, channels, tokens) <= 0:
        raise ValueError(f"{_WHAT} requires positive batch, channel, and token counts")
    if not 2 <= width <= MAX_WIDTH[channel_last]:
        raise NotImplementedError(f"{_WHAT} supports filter widths 2 through {MAX_WIDTH[channel_last]} for this storage layout, got {width}")
    # The kernels put batch in grid.z and token tiles in grid.y (channel-last), or fold all three
    # extents into grid.x (NCW). Reject launch geometry CUDA cannot express before compiling.
    if channel_last:
        tile = min(forward_schedule((batch, tokens, channels), x.dtype, width, True, (0, 0))[0], backward_rows(True))
        legal = batch <= 65535 and (tokens + tile - 1) // tile <= 65535 and channels <= 2**31 - 1024
    else:
        legal = ((tokens + 255) // 256) * ((channels + 3) // 4) * batch <= 2**31 - 1
        if legal and torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, weight, bias)):
            # The backward folds the same extents with its own rows and warps, into one to three grid dimensions.
            grid = _ncw_backward_grid(batch, channels, tokens, x.dtype, width, silu, torch.cuda.get_device_capability(x.device))
            legal = grid[0] <= 2**31 - 1 and grid[1] <= 65535 and grid[2] <= 65535
    if not legal:
        raise NotImplementedError(f"{_WHAT} exceeds its CUDA grid limits for this shape")


def _bias(bias, channels, like):
    return torch.zeros(channels, dtype=like.dtype, device=like.device) if bias is None else bias.contiguous()


def _general_dense(x, weight, bias, activation):
    """Every other dense configuration: the storage layout of ``x`` selects the kernel family.

    Channel-last storage (a transposed view of contiguous ``[B, T, D]``) runs the channel-last
    kernels without a copy. Any other storage runs the NCW kernels on a contiguous ``[B, D, T]``
    tensor, which is the input itself when it is already contiguous.
    """
    from cudnn.ops.causal_conv1d import _match_causal_conv1d_output_layout

    silu = activation == "silu"
    x_btd = x.transpose(1, 2)
    channel_last = x_btd.is_contiguous()
    _general_check(x, weight, bias, *x.shape, weight.shape[1], channel_last, silu)
    bias = _bias(bias, x.shape[1], x)
    if channel_last:
        # The channel-last kernels consume contiguous [W, D] filters.
        return _general_forward(x_btd, weight.T.contiguous(), bias, silu, True).transpose(1, 2)
    return _match_causal_conv1d_output_layout(_general_forward(x.contiguous(), weight.contiguous(), bias, silu, False), x)


def dense_causal_conv1d(x, weight, bias, activation):
    """Dense ``x[B, D, T]`` with ``weight[D, W]``: the tuned route where it applies, the general kernels otherwise."""
    if _tuned(x, weight, bias, activation):
        return _tuned_dense(x, weight, bias)
    return _general_dense(x, weight, bias, activation)
