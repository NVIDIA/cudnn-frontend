# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch entry point for hardware-oblivious, topology-independent uniform initialization.

:func:`oblivious_uniform` fills a contiguous CUDA floating-point tensor in place with
independent Philox4x32-10 uniform samples in ``[low, high)`` bound to
``(seed, param_id, offset + elem_index)`` rather than CUDA thread or grid topology.
The resulting bytes are bitwise identical across GPU architectures, SM counts, launch
grids, tensor shapes with equal element counts, and sharded ``offset`` slices.
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch

from cudnn._api import cudnn_api, kernel_range
from cudnn._torch_stream import as_torch_stream, caller_stream
from cudnn.frost import buffers as _frost_buffers

from .reference import param_id_to_signed_int64, resolve_bounds, seed_to_uint64, uint64_to_signed_int64

_OP_NAME = "oblivious_uniform"
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1
_MIN_MAJOR_CC = 8

_DTYPE_INFO = {
    torch.float32: ("float32", 4),
    torch.bfloat16: ("bfloat16", 2),
    torch.float16: ("float16", 2),
    torch.float64: ("float64", 8),
}

_Tensor = torch.Tensor
_is_grad_enabled = torch.is_grad_enabled
_inc_version = torch.autograd.graph.increment_version
_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

_CUDA_DRIVER: Any = None
_KERNEL_MODULE: Any = None
_VERIFIED_DSL_STATE: Any = object()
# (device_index, dtype) -> (launch_fn, takes_raw_stream, dtype_tag, elems_per_cta, cap_ctas, elem_size, keepalive)
_HOT_CACHE: dict[tuple[int, torch.dtype], tuple[Any, bool, str, int, int, int, Any]] = {}
_BOUNDS_CACHE: dict[tuple[str, Any, Any], tuple[float, float, float]] = {}
_PARAM_STR_CACHE: dict[str, int] = {}
_BOUNDS_CACHE_MAX = 256
_PARAM_STR_CACHE_MAX = 1024


@functools.cache
def _device_meta(device_index: int) -> tuple[tuple[int, int], int]:
    """Cache immutable compute capability and SM count for ``device_index``."""
    cc = tuple(torch.cuda.get_device_capability(device_index))
    sm_count = int(torch.cuda.get_device_properties(device_index).multi_processor_count)
    return cc, sm_count


def _require_cutedsl(cc: tuple[int, int]) -> None:
    """Decline a missing, sub-floor, or target-lacking CuTe DSL before importing kernels (Rule 7)."""
    error = _frost_buffers.cutedsl_requirement_error(_OP_NAME, floor=_frost_buffers.CUTEDSL_MIN_VERSION, require_installed=True)
    if error is None:
        error = _frost_buffers.cutedsl_arch_requirement_error(cc)
    if error is None:
        error = _frost_buffers.cutedsl_compiler_requirement_error(cc)
    if error is not None:
        raise ImportError(error)


def _runtime_modules() -> tuple[Any, Any]:
    global _CUDA_DRIVER, _KERNEL_MODULE
    if _CUDA_DRIVER is None or _KERNEL_MODULE is None:
        from cuda.bindings import driver as cuda_driver

        from . import kernel as kernel_mod

        _CUDA_DRIVER = cuda_driver
        _KERNEL_MODULE = kernel_mod
    return _CUDA_DRIVER, _KERNEL_MODULE


def _resolve_raw_stream(stream: Optional[Any], device_index: int) -> int:
    if stream is None:
        if _get_raw_stream is not None:
            return int(_get_raw_stream(device_index))
        return caller_stream(device_index)
    t = type(stream)
    if t is int:
        if stream < 0 or stream == 2:
            raise ValueError(f"{_OP_NAME}: invalid raw CUDA stream handle {stream}.")
        return stream
    if isinstance(stream, torch.cuda.Stream):
        return int(as_torch_stream(stream, device_index).cuda_stream)
    if _CUDA_DRIVER is not None and isinstance(stream, _CUDA_DRIVER.CUstream):
        raw = int(stream)
        if raw == 2:
            raise ValueError(f"{_OP_NAME}: cudaStreamPerThread sentinel (2) is not supported; pass a concrete stream.")
        return raw
    if isinstance(stream, int) and not isinstance(stream, bool):
        if stream < 0 or stream == 2:
            raise ValueError(f"{_OP_NAME}: invalid raw CUDA stream handle {stream}.")
        return int(stream)
    raise TypeError(f"{_OP_NAME}: stream must be None, torch.cuda.Stream, CUstream, or int; got {type(stream).__name__}.")


def _resolve_hot_entry(device_index: int, dtype: torch.dtype) -> tuple[Any, bool, str, int, int, int, Any]:
    global _VERIFIED_DSL_STATE
    info = _DTYPE_INFO.get(dtype)
    if info is None:
        raise TypeError(f"{_OP_NAME}: supports float32, bfloat16, float16, and float64; got {dtype}.")
    dtype_tag, elem_size = info
    cc, sm_count = _device_meta(device_index)
    if cc[0] < _MIN_MAJOR_CC:
        raise NotImplementedError(f"{_OP_NAME}: requires SM80 or newer; found SM{cc[0]}{cc[1]}.")

    _require_cutedsl(cc)
    _, kernel_mod = _runtime_modules()

    if _get_device() == device_index:
        spec = kernel_mod.get_oblivious_uniform_specialization(
            device_index,
            dtype_tag,
            is_capturing=torch.cuda.is_current_stream_capturing,
        )
    else:
        with torch.cuda.device(device_index):
            spec = kernel_mod.get_oblivious_uniform_specialization(
                device_index,
                dtype_tag,
                is_capturing=torch.cuda.is_current_stream_capturing,
            )

    takes_raw = spec.raw_launch is not None
    launch_fn = spec.raw_launch if takes_raw else spec.launch
    cap_ctas = max(1, sm_count * spec.max_ctas_per_sm)
    entry = (launch_fn, takes_raw, dtype_tag, spec.elems_per_cta, cap_ctas, elem_size, spec)
    _VERIFIED_DSL_STATE = _frost_buffers._DSL_STATE
    _HOT_CACHE[(device_index, dtype)] = entry
    return entry


@cudnn_api(stability="experimental", name="cudnn.utils.oblivious_uniform")
def oblivious_uniform(
    out: torch.Tensor,
    low: float = 0.0,
    high: float = 1.0,
    *,
    seed: int = 0,
    param_id: int | str = 0,
    offset: int = 0,
    stream: Optional[Any] = None,
    _grid_size: Optional[int] = None,
) -> torch.Tensor:
    """Fill ``out`` in place with uniform samples in ``[dtype(low), dtype(high))``.

    Unlike PyTorch's ``Tensor.uniform_()``, which binds Philox streams to CUDA thread
    indices and therefore embeds the GPU's SM count into the initial weights,
    ``oblivious_uniform`` derives every element's value solely from
    ``(seed, param_id, offset + elem_index, dtype, low, high)`` using Philox4x32-10.
    The resulting bytes are identical across GPU models, SM counts, launch grids,
    tensor reshapes, and sharded ``offset`` partitions.

    Requires SM80 or newer and a supported CuTe DSL. Warm up each device and
    dtype before CUDA graph capture. The write is asynchronous. Keep the buffer
    alive and order other uses on the selected stream. This initializer has no
    backward operation. Use ``torch.no_grad()`` for tensors that require gradients.

    Args:
        out: Contiguous CUDA tensor of dtype ``float32``, ``bfloat16``, ``float16``,
            or ``float64`` to fill in place. Any rank (including 0-D scalars and empty
            tensors) and element-aligned storage offsets are supported. Negative
            views are rejected.
        low: Inclusive lower bound of the uniform distribution (default ``0.0``).
        high: Exclusive upper bound of the uniform distribution (default ``1.0``).
            Bounds must be finite, ordered and representable within the output
            dtype's range. The span must be finite in the computation dtype.
            When ``dtype(low) == dtype(high)``, every element is set to ``dtype(low)``.
        seed: 64-bit integer seed (signed ``[-2^63, 2^63 - 1]`` or unsigned
            ``[0, 2^64 - 1]``, default ``0``).
        param_id: Stable parameter identifier — either a 64-bit integer or a string
            (e.g. a PyTorch ``named_parameters()`` key, hashed deterministically via
            SHA-256 to an unsigned 64-bit integer). Default ``0``.
        offset: Non-negative global logical element offset (default ``0``). Useful for
            sharded initialization (TP / FSDP / ZeRO) so each shard matches the
            corresponding slice of the unsharded tensor bit-for-bit.
            ``offset + out.numel()`` must fit in a signed 64-bit integer.
        stream: Optional CUDA stream (``torch.cuda.Stream``, ``cuda.CUstream``, or
            raw integer handle) on the output device. Defaults to
            ``torch.cuda.current_stream(out.device)``. The per-thread default
            stream sentinel (2) is unsupported.

    Returns:
        The input tensor ``out``, filled in place.
    """
    if type(out) is not _Tensor and not isinstance(out, _Tensor):
        raise TypeError(f"{_OP_NAME}: out must be a torch.Tensor, got {type(out).__name__}.")
    if not out.is_cuda:
        raise ValueError(f"{_OP_NAME}: out must be a CUDA tensor; got device {out.device}.")
    device_index = out.get_device()
    if device_index < 0:
        raise RuntimeError(f"{_OP_NAME}: CUDA tensor does not have a concrete device index.")
    if not out.is_contiguous():
        raise ValueError(f"{_OP_NAME}: out must be contiguous; got shape={tuple(out.shape)}, stride={tuple(out.stride())}.")
    if out.is_neg():
        raise ValueError(f"{_OP_NAME}: negative tensor views are not supported; pass a materialized buffer.")
    if out.requires_grad and _is_grad_enabled():
        raise RuntimeError(f"{_OP_NAME}: a tensor that requires grad cannot be filled in place while grad mode is enabled; wrap in torch.no_grad().")

    if type(offset) is not int or offset < 0:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"{_OP_NAME}: offset must be a non-negative int; got {offset!r}.")
        offset = int(offset)

    numel = out.numel()
    if offset + numel > _I64_MAX:
        raise ValueError(f"{_OP_NAME}: offset + numel ({offset + numel}) exceeds int64 limit ({_I64_MAX}).")

    dtype = out.dtype

    # Fast cache lookup (validated against _DSL_STATE identity so Rule 7 monkeypatches always re-check).
    entry = _HOT_CACHE.get((device_index, dtype)) if _frost_buffers._DSL_STATE is _VERIFIED_DSL_STATE else None
    if entry is None:
        # Validate dtype/bounds/seed/param_id before compiling so invalid calls never trigger JIT.
        info = _DTYPE_INFO.get(dtype)
        if info is None:
            raise TypeError(f"{_OP_NAME}: supports float32, bfloat16, float16, and float64; got {dtype}.")
        resolve_bounds(low, high, info[0])
        seed_to_uint64(seed)
        param_id_to_signed_int64(param_id)
        entry = _resolve_hot_entry(device_index, dtype)

    launch_fn, takes_raw, dtype_tag, elems_per_cta, cap_ctas, elem_size, _ = entry

    if (type(low) is float or type(low) is int) and (type(high) is float or type(high) is int):
        bkey = (dtype_tag, low, high)
        bounds = _BOUNDS_CACHE.get(bkey)
        if bounds is None:
            bounds = resolve_bounds(low, high, dtype_tag)
            if len(_BOUNDS_CACHE) >= _BOUNDS_CACHE_MAX:
                _BOUNDS_CACHE.clear()
            _BOUNDS_CACHE[bkey] = bounds
    else:
        bounds = resolve_bounds(low, high, dtype_tag)
    low_c, scale_c, max_val = bounds

    if type(seed) is int and _I64_MIN <= seed <= _I64_MAX:
        seed_i64 = seed
    else:
        seed_i64 = uint64_to_signed_int64(seed_to_uint64(seed))

    pt = type(param_id)
    if pt is str:
        param_i64 = _PARAM_STR_CACHE.get(param_id)
        if param_i64 is None:
            param_i64 = param_id_to_signed_int64(param_id)
            if len(_PARAM_STR_CACHE) >= _PARAM_STR_CACHE_MAX:
                _PARAM_STR_CACHE.clear()
            _PARAM_STR_CACHE[param_id] = param_i64
    elif pt is int and _I64_MIN <= param_id <= _I64_MAX:
        param_i64 = param_id
    else:
        param_i64 = param_id_to_signed_int64(param_id)

    if numel == 0:
        _resolve_raw_stream(stream, device_index)
        if not out.is_inference():
            _inc_version(out)
        return out

    raw_stream = _get_raw_stream(device_index) if (stream is None and _get_raw_stream is not None) else _resolve_raw_stream(stream, device_index)
    out_ptr = out.data_ptr()
    if out_ptr & (elem_size - 1):
        raise ValueError(f"{_OP_NAME}: out pointer 0x{out_ptr:x} is not aligned to element size ({elem_size} bytes).")

    if _grid_size is None:
        needed = (numel + elems_per_cta - 1) // elems_per_cta
        num_ctas = needed if needed < cap_ctas else cap_ctas
        if num_ctas < 1:
            num_ctas = 1
    else:
        if isinstance(_grid_size, bool) or not isinstance(_grid_size, int) or _grid_size < 1:
            raise ValueError(f"{_OP_NAME}: _grid_size must be a positive int; got {_grid_size!r}.")
        num_ctas = _grid_size

    stream_arg = raw_stream if takes_raw else _CUDA_DRIVER.CUstream(raw_stream)
    with kernel_range("oblivious_uniform"):
        if _get_device() == device_index:
            launch_fn(out_ptr, numel, offset, seed_i64, param_i64, low_c, scale_c, max_val, num_ctas, stream_arg)
        else:
            with torch.cuda.device(device_index):
                launch_fn(out_ptr, numel, offset, seed_i64, param_i64, low_c, scale_c, max_val, num_ctas, stream_arg)

    if not out.is_inference():
        _inc_version(out)
    return out


__all__ = ["oblivious_uniform"]
