# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch entry points for fused SM100+ NVFP4 training operations.

* :func:`rmsnorm_rht_nvfp4_quantize_forward` — fused RMSNorm (+ optional
  residual add and ``rstd`` save) + optional 16-point RHT + rowwise or dual
  NVFP4 quantization.
* :func:`swiglu_nvfp4_quantize_forward` — fused SwiGLU forward directly into
  rowwise (+ optional colwise) NVFP4 with optional RHT.
* :func:`swiglu_nvfp4_quantize_backward` — fused SwiGLU backward directly into
  rowwise (+ optional colwise) NVFP4 with optional hardware SR and RHT.
* :func:`nvfp4_adamw_step_forward` — single-pass fused FP32 AdamW update + 2D
  16x16 NVFP4 weight quantization emitting bitwise-consistent ``W`` and
  ``W^T`` plus optional ``next_amax`` for delayed scaling.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any

from cudnn._api import cudnn_api, kernel_range
from cudnn._torch_stream import _raw_current_stream, device_context, record_streams, stream_context
from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

_dsl_error = cutedsl_requirement_error("NVFP4 fused training operations", require_installed=True)
if _dsl_error is not None:
    raise ImportError(_dsl_error)

from .api import (  # noqa: E402
    _CUDA_GRID_YZ_MAX,
    _as_custream,
    _check_sm100_or_newer,
    _check_stochastic_rounding,
    _round_up,
    _torch,
    _validate_encode_scale,
    _view_packed_from_i64,
)

_FUSED_KERNELS_MOD: Any = None
_DSL_COMPILER_FLOORS: dict[tuple[int, int], tuple[int, int]] = {(10, 7): (13, 4)}
_DEVICE_COMPAT_CACHE: dict[tuple[Any, ...], tuple[int, int]] = {}
_DEFAULT_STREAM_CACHE: dict[int, Any] = {}


def _fast_record_streams(tensors, stream, device, torch) -> None:
    """Fast path for Rule R1 stream recording when stream is None (current torch stream).

    Caches the immutable default_stream(dev_idx) wrapper so calls on the default stream
    skip building fresh torch.cuda.Stream objects (~3.4-6.8 us) while still calling
    tensor.record_stream() on every active CUDA input tensor.
    """
    if stream is not None:
        record_streams(tensors, stream, device)
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    raw = _raw_current_stream(torch, dev_idx)
    if raw == 2:
        record_streams(tensors, stream, device)
        return
    if raw is not None and raw in (0, 1):
        consumer = _DEFAULT_STREAM_CACHE.get(dev_idx)
        if consumer is None:
            consumer = torch.cuda.default_stream(dev_idx)
            _DEFAULT_STREAM_CACHE[dev_idx] = consumer
    else:
        consumer = torch.cuda.current_stream(dev_idx)
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            tensor.record_stream(consumer)


def _fast_stream_ctx(stream, device):
    return nullcontext() if stream is None else stream_context(stream, device)


def _dsl_compiler_version() -> tuple[int, int] | None:
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - do not decline on an unreadable version field
        return None


def _check_fused_device_and_dsl(device, what: str = "NVFP4 fused training operations") -> tuple[int, int]:
    torch = _torch()
    if device.index is None:
        dev_idx = int(torch.cuda.current_device())
        resolved_device = torch.device("cuda", dev_idx)
    else:
        dev_idx = int(device.index)
        resolved_device = device
    compat_key = (dev_idx, _check_sm100_or_newer, cutedsl_requirement_error, cutedsl_arch_requirement_error, _dsl_compiler_version)
    cached = _DEVICE_COMPAT_CACHE.get(compat_key)
    if cached is not None:
        return cached
    cc = _check_sm100_or_newer(resolved_device)
    error = cutedsl_requirement_error(what, require_installed=True)
    if error is None:
        error = cutedsl_arch_requirement_error(cc)
    compiler_floor = _DSL_COMPILER_FLOORS.get(cc)
    compiler = _dsl_compiler_version() if error is None and compiler_floor is not None else None
    if compiler is not None and compiler < compiler_floor:
        error = (
            f"{what} on SM{cc[0]}{cc[1]} needs a CuTe DSL that compiles with CUDA "
            f"{compiler_floor[0]}.{compiler_floor[1]} or newer; the installed DSL compiles with "
            f"CUDA {compiler[0]}.{compiler[1]}."
        )
    if error is not None:
        raise RuntimeError(error)
    _DEVICE_COMPAT_CACHE[compat_key] = cc
    return cc


def _fused_kernels():
    global _FUSED_KERNELS_MOD
    if _FUSED_KERNELS_MOD is None:
        from . import fused_kernels as mod

        _FUSED_KERNELS_MOD = mod
    return _FUSED_KERNELS_MOD


def _supported_dtypes(torch):
    return (torch.bfloat16, torch.float16, torch.float32)


def _validate_cuda_2d(tensor, *, name: str, torch, device=None, dtype=None):
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
        raise TypeError(f"{name} must be a CUDA torch.Tensor")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on device {device}; got {tensor.device}")
    if dtype is not None:
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}; got {tensor.dtype}")
    elif tensor.dtype not in _supported_dtypes(torch):
        raise ValueError(f"{name} supports bf16/fp16/fp32; got {tensor.dtype}")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D; got shape {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be C-contiguous")
    if tensor.data_ptr() % 16 != 0:
        raise ValueError(f"{name} pointer must be 16-byte aligned; got 0x{tensor.data_ptr():x}")


def _validate_out_packed(buf, *, name: str, expected_shape: tuple[int, ...], device, torch):
    if not isinstance(buf, torch.Tensor) or buf.device != device:
        raise ValueError(f"{name} must be a torch.Tensor on {device}")
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    valid_dtypes = (torch.uint8, fp4_dtype) if fp4_dtype is not None else (torch.uint8,)
    if buf.dtype not in valid_dtypes:
        raise ValueError(f"{name} must have dtype uint8 or float4_e2m1fn_x2; got {buf.dtype}")
    if tuple(buf.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {tuple(buf.shape)}")
    if not buf.is_contiguous():
        raise ValueError(f"{name} must be C-contiguous")
    if buf.is_neg():
        raise ValueError(f"{name} must not be a lazy-negative view")
    if buf.data_ptr() % 8 != 0:
        raise ValueError(f"{name} pointer must be 8-byte aligned; got 0x{buf.data_ptr():x}")
    return buf.view(torch.int64).view(-1)


def _bump_version(tensor, torch) -> None:
    """Notify PyTorch autograd that a caller-owned tensor was mutated in place by a foreign kernel."""
    if tensor is not None and not tensor.is_inference():
        torch.autograd.graph.increment_version(tensor)


def _tensor_byte_range(tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _check_disjoint_outputs(inputs: list[tuple[str, Any]], outputs: list[tuple[str, Any]]) -> None:
    """Reject aliasing between active caller output buffers and any input or other output buffer."""
    out_ranges = [(name, *_tensor_byte_range(t)) for name, t in outputs if t is not None]
    for i_idx in range(len(out_ranges)):
        n1, s1, e1 = out_ranges[i_idx]
        for j_idx in range(i_idx + 1, len(out_ranges)):
            n2, s2, e2 = out_ranges[j_idx]
            if s1 < e2 and s2 < e1:
                raise ValueError(f"output buffers {n1} and {n2} must not alias or overlap")
    for in_name, in_t in inputs:
        if in_t is None:
            continue
        si, ei = _tensor_byte_range(in_t)
        for out_name, so, eo in out_ranges:
            if so < ei and si < eo:
                raise ValueError(f"output buffer {out_name} must not alias or overlap input {in_name}")


def _validate_finite_float(val, *, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number; got {val!r}")
    return float(val)


def _resolve_neg_on_stream(tensor, stream, device):
    if tensor.is_neg():
        record_streams((tensor,), stream, device)
        return tensor.resolve_neg()
    return tensor


def _validate_out_scales(buf, *, name: str, expected_shape: tuple[int, ...], device, torch):
    if not isinstance(buf, torch.Tensor) or buf.device != device:
        raise ValueError(f"{name} must be a torch.Tensor on {device}")
    if buf.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(f"{name} must have dtype float8_e4m3fn or uint8; got {buf.dtype}")
    if tuple(buf.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {tuple(buf.shape)}")
    if not buf.is_contiguous():
        raise ValueError(f"{name} must be C-contiguous")
    if buf.is_neg():
        raise ValueError(f"{name} must not be a lazy-negative view")
    return buf.view(torch.float8_e4m3fn).view(-1)


@cudnn_api(stability="experimental")
def rmsnorm_rht_nvfp4_quantize_forward(
    input_tensor,
    weight,
    encode_scale=None,
    *,
    eps: float = 1e-5,
    rht: bool = True,
    rht_sign_mask: int = 0xB4D2,
    stochastic_rounding: bool = False,
    rng_seed: int = 0,
    rng_offset: int = 0,
    swizzle_scales: bool = True,
    return_colwise: bool = False,
    return_rstd: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    residual=None,
    stream=None,
) -> TupleDict:
    """Fused SM100+ RMSNorm (+ optional residual add and ``rstd``) + optional 16-pt RHT + NVFP4 quantization.

    Eliminates intermediate unquantized HBM round-trips by computing RMSNorm (with optional
    pre-norm residual addition ``h = input_tensor + residual``), applying an optional 16-point
    Random Hadamard Transform, and writing NVFP4 payloads and block scales directly.

    Args:
        input_tensor: C-contiguous, 16-byte-aligned 2D CUDA tensor ``[M, K]`` with ``M > 0``,
            ``K > 0`` divisible by 16, and dtype ``bfloat16``, ``float16``, or ``float32``.
            Lazy-negative views are materialized on the launch stream.
        weight: C-contiguous, 16-byte-aligned 1D CUDA tensor ``[K]`` matching ``input_tensor``'s
            dtype and device.
        encode_scale: Optional 1-element FP32 CUDA global scale (for delayed scaling). When
            ``None``, defaults to ``1.0``.
        eps: Non-negative finite variance epsilon (default ``1e-5``).
        rht: Default enable flag for 16-point RHT (default ``True``); overridden per axis by
            ``rht_row`` / ``rht_col``.
        rht_sign_mask: 16-bit sign mask for the 16-point RHT (default ``0xB4D2``). Ignored and
            canonicalized in compile keys when RHT is inactive on all enabled outputs.
        stochastic_rounding: Enable hardware stochastic rounding on SM100, SM103 or SM107 (default
            ``False``). ``rng_seed`` and ``rng_offset`` are passed by value, so replaying an
            already-captured CUDA Graph reuses the captured draws; advancing a Python counter
            takes effect only on a new launch or graph capture.
        rng_seed: 32-bit Philox seed (default ``0``).
        rng_offset: 32-bit Philox offset (default ``0``).
        swizzle_scales: Emit SM100 ``F8_128x4`` padded/swizzled scales when ``True`` (default)
            or row-major linear scales when ``False``.
        return_colwise: Also emit transposed column-wise NVFP4 outputs (requires
            ``ceil(K / 64) <= 65535``; default ``False``).
        return_rstd: Also return FP32 reciprocal standard deviation ``[M]`` (default ``False``).
        rht_row: Optional override for row-wise RHT (defaults to ``rht``).
        rht_col: Optional override for column-wise RHT (defaults to ``rht``).
        residual: Optional C-contiguous, 16-byte-aligned 2D CUDA tensor ``[M, K]`` matching
            ``input_tensor``'s dtype and device; adds ``input_tensor + residual`` before RMSNorm
            and returns the sum as ``residual_output``.
        stream: Optional CUDA stream (``torch.cuda.Stream``, ``CUstream``, or integer handle;
            ``None`` uses the current PyTorch CUDA stream). Execution is zero-D2H-sync and
            CUDA-Graph capturable once compiled.

    Returns:
        ``TupleDict`` with keys (in order): ``packed_tensor`` (``[M, K // 2]``,
        ``float4_e2m1fn_x2`` or ``uint8``), ``scale_tensor`` (``[round_up(M, 128),
        round_up(K // 16, 4)]`` if swizzled else ``[M, K // 16]``, ``float8_e4m3fn``),
        ``encode_scale`` (``[1]``, ``float32``), ``decode_scale`` (``[1]``, ``float32``),
        plus ``colwise_packed_tensor`` (``[K, ceil(M / 16) * 8]``) and ``colwise_scale_tensor``
        (``[round_up(K, 128), round_up(ceil(M / 16), 4)]`` if swizzled else ``[K, ceil(M / 16)]``)
        when ``return_colwise=True``, ``rstd`` (``[M]``, ``float32``) when ``return_rstd=True``,
        and ``residual_output`` (``[M, K]``, input dtype) when ``residual`` is provided.

    Requires an SM100+ Blackwell GPU, ``nvidia-cutlass-dsl >= 4.8.0``, and CUDA >= 13.4 on SM107.
    """
    torch = _torch()
    _validate_cuda_2d(input_tensor, name="input_tensor", torch=torch)
    device = input_tensor.device
    m, k = input_tensor.shape
    if m <= 0 or k <= 0 or k % 16 != 0:
        raise ValueError(f"rmsnorm_rht_nvfp4_quantize_forward requires M > 0 and K > 0 divisible by 16; got {(m, k)}")
    eps_f = _validate_finite_float(eps, name="eps")
    if eps_f < 0.0:
        raise ValueError(f"eps must be finite and >= 0; got {eps!r}")
    tile_gy = (k + 63) // 64
    if return_colwise and tile_gy > _CUDA_GRID_YZ_MAX:
        raise ValueError(f"K={k} exceeds CUDA grid.y limit ({_CUDA_GRID_YZ_MAX * 64})")

    if not isinstance(weight, torch.Tensor) or weight.device != device or weight.dtype != input_tensor.dtype:
        raise ValueError(f"weight must be a {input_tensor.dtype} tensor on {device}")
    if weight.shape != (k,) or not weight.is_contiguous() or weight.data_ptr() % 16 != 0:
        raise ValueError(f"weight must be contiguous 16-byte-aligned shape ({k},); got {tuple(weight.shape)}")

    has_residual = residual is not None
    if has_residual:
        _validate_cuda_2d(residual, name="residual", torch=torch, device=device, dtype=input_tensor.dtype)
        if residual.shape != input_tensor.shape:
            raise ValueError(f"residual must match input shape {tuple(input_tensor.shape)}; got {tuple(residual.shape)}")

    arch = _check_fused_device_and_dsl(device, "rmsnorm_rht_nvfp4_quantize_forward")
    _check_stochastic_rounding(arch, stochastic_rounding)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_env = stream is None
    custream = None if use_env else _as_custream(stream)
    sign_mask = int(rht_sign_mask) & 0xFFFF
    seed_u32 = int(rng_seed) & 0xFFFFFFFF
    off_u32 = int(rng_offset) & 0xFFFFFFFF

    k_groups = k // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    sf_shape = (m_pad, k_groups_pad) if swizzle_scales else (m, k_groups)
    alloc_sf = torch.empty if (not swizzle_scales or (m_pad == m and k_groups_pad == k_groups)) else torch.zeros

    km = _fused_kernels()

    with device_context(device), _fast_stream_ctx(stream, device):
        enc_in = _validate_encode_scale(encode_scale, device) if encode_scale is not None else None
        has_enc = enc_in is not None
        if not return_colwise:
            use_rht = rht if rht_row is None else bool(rht_row)
            _owner, fn = km.compile_rmsnorm_rht_nvfp4(
                torch_dtype=input_tensor.dtype,
                rht=use_rht,
                rht_sign_mask=sign_mask,
                stochastic_rounding=stochastic_rounding,
                swizzle_scales=swizzle_scales,
                has_residual=has_residual,
                return_rstd=return_rstd,
                has_encode_scale=has_enc,
                use_env_stream=use_env,
                arch=arch,
                dev_idx=dev_idx,
            )
            _fast_record_streams((input_tensor, weight, residual, enc_in), stream, device, torch)
            input_tensor = _resolve_neg_on_stream(input_tensor, stream, device)
            weight = _resolve_neg_on_stream(weight, stream, device)
            if has_residual:
                residual = _resolve_neg_on_stream(residual, stream, device)
            enc = _resolve_neg_on_stream(enc_in, stream, device) if has_enc else torch.empty((1,), dtype=torch.float32, device=device)
            dec = torch.empty((1,), dtype=torch.float32, device=device)
            packed_i64 = torch.empty((m * k_groups,), device=device, dtype=torch.int64)
            scale_flat = alloc_sf((sf_shape[0] * sf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
            out_res = torch.empty_like(input_tensor) if has_residual else None
            rstd_out = torch.empty((m,), device=device, dtype=torch.float32) if return_rstd else None
            args = (
                input_tensor.view(-1),
                weight.view(-1),
                enc,
                dec,
                packed_i64,
                scale_flat,
                residual.view(-1) if has_residual else None,
                out_res.view(-1) if has_residual else None,
                rstd_out,
                m,
                k,
                k_groups_pad,
                eps_f,
                seed_u32,
                off_u32,
                min(4096, m),
            )
            with kernel_range("rmsnorm_rht_nvfp4_quantize_fwd"):
                fn(*args) if use_env else fn(*args, custream)
            out_fields: dict[str, Any] = {
                "packed_tensor": _view_packed_from_i64(packed_i64, (m, k // 2)),
                "scale_tensor": scale_flat.view(sf_shape),
                "encode_scale": enc,
                "decode_scale": dec,
            }
            if return_rstd:
                out_fields["rstd"] = rstd_out
            if has_residual:
                out_fields["residual_output"] = out_res
            return TupleDict(**out_fields)

        use_rht_row = rht if rht_row is None else bool(rht_row)
        use_rht_col = rht if rht_col is None else bool(rht_col)
        _owner, fn = km.compile_rmsnorm_dual_nvfp4(
            torch_dtype=input_tensor.dtype,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=sign_mask,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
            has_residual=has_residual,
            has_encode_scale=has_enc,
            use_env_stream=use_env,
            arch=arch,
            dev_idx=dev_idx,
        )
        _fast_record_streams((input_tensor, weight, residual, enc_in), stream, device, torch)
        input_tensor = _resolve_neg_on_stream(input_tensor, stream, device)
        weight = _resolve_neg_on_stream(weight, stream, device)
        if has_residual:
            residual = _resolve_neg_on_stream(residual, stream, device)
        enc = _resolve_neg_on_stream(enc_in, stream, device) if has_enc else torch.empty((1,), dtype=torch.float32, device=device)
        dec = torch.empty((1,), dtype=torch.float32, device=device)
        packed_i64 = torch.empty((m * k_groups,), device=device, dtype=torch.int64)
        scale_flat = alloc_sf((sf_shape[0] * sf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
        out_res = torch.empty_like(input_tensor) if has_residual else None
        rstd_out = torch.empty((m,), device=device, dtype=torch.float32) if return_rstd else None

        m_groups = (m + 15) // 16
        k_pad = _round_up(k, 128) if swizzle_scales else k
        m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
        csf_shape = (k_pad, m_groups_pad) if swizzle_scales else (k, m_groups)
        alloc_csf = torch.empty if (not swizzle_scales or (k_pad == k and m_groups_pad == m_groups)) else torch.zeros
        col_i64 = torch.empty((k * m_groups,), device=device, dtype=torch.int64)
        col_sf_flat = alloc_csf((csf_shape[0] * csf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
        rstd_buf = rstd_out if return_rstd else torch.empty((m,), device=device, dtype=torch.float32)
        args = (
            input_tensor.view(-1),
            weight.view(-1),
            enc,
            dec,
            packed_i64,
            scale_flat,
            col_i64,
            col_sf_flat,
            residual.view(-1) if has_residual else None,
            out_res.view(-1) if has_residual else None,
            rstd_buf,
            m,
            k,
            m_groups_pad,
            k_groups_pad,
            eps_f,
            seed_u32,
            off_u32,
            min(4096, m),
            (m + 63) // 64,
            tile_gy,
        )
        with kernel_range("rmsnorm_rht_nvfp4_dual_quantize_fwd"):
            fn(*args) if use_env else fn(*args, custream)

    out_fields = {
        "packed_tensor": _view_packed_from_i64(packed_i64, (m, k // 2)),
        "scale_tensor": scale_flat.view(sf_shape),
        "encode_scale": enc,
        "decode_scale": dec,
        "colwise_packed_tensor": _view_packed_from_i64(col_i64, (k, m_groups * 8)),
        "colwise_scale_tensor": col_sf_flat.view(csf_shape),
    }
    if return_rstd:
        out_fields["rstd"] = rstd_out
    if has_residual:
        out_fields["residual_output"] = out_res
    return TupleDict(**out_fields)


@cudnn_api(stability="experimental")
def swiglu_nvfp4_quantize_forward(
    gate_up,
    encode_scale=None,
    *,
    clamp_limit: float | None = None,
    rht: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    rht_sign_mask: int = 0xB4D2,
    return_colwise: bool = False,
    swizzle_scales: bool = True,
    stream=None,
) -> TupleDict:
    """Fused SM100+ SwiGLU forward ``[M, 2I] -> [M, I]`` directly into rowwise (+ optional colwise) NVFP4.

    Args:
        gate_up: C-contiguous, 16-byte-aligned 2D CUDA tensor ``[M, 2I]`` (first ``I`` columns
            gate, last ``I`` columns up) with ``M > 0``, ``2I > 0`` divisible by 32,
            ``ceil(I / 128) <= 65535``, and dtype ``bfloat16``, ``float16``, or ``float32``.
            Lazy-negative views are materialized on the launch stream.
        encode_scale: Optional 1-element FP32 CUDA global scale; defaults to ``1.0`` when ``None``.
        clamp_limit: Optional positive finite clamp limit ``L`` capping ``gate <= L`` and clamping
            ``up`` to ``[-L, +L]`` before ``silu(gate) * up``.
        rht: Default enable flag for 16-point RHT (default ``False``); overridden per axis by
            ``rht_row`` / ``rht_col``.
        rht_sign_mask: 16-bit RHT sign mask (default ``0xB4D2``); canonicalized when RHT is off.
        return_colwise: Also emit transposed column-wise NVFP4 outputs (default ``False``).
        swizzle_scales: Emit SM100 ``F8_128x4`` padded/swizzled scales when ``True`` (default)
            or linear scales when ``False``.
        rht_row: Optional override for row-wise RHT (defaults to ``rht``).
        rht_col: Optional override for column-wise RHT (defaults to ``rht``).
        stream: Optional CUDA stream (``None`` uses the current PyTorch CUDA stream). Zero D2H
            sync and CUDA-Graph capturable once compiled.

    Returns:
        ``TupleDict`` with keys (in order): ``packed_tensor`` (``[M, I // 2]``), ``scale_tensor``
        (``[round_up(M, 128), round_up(I // 16, 4)]`` if swizzled else ``[M, I // 16]``,
        ``float8_e4m3fn``), ``encode_scale`` (``[1]``, ``float32``), ``decode_scale`` (``[1]``,
        ``float32``), plus ``colwise_packed_tensor`` (``[I, ceil(M / 16) * 8]``) and
        ``colwise_scale_tensor`` (``[round_up(I, 128), round_up(ceil(M / 16), 4)]`` if swizzled
        else ``[I, ceil(M / 16)]``) when ``return_colwise=True``.

    Requires an SM100+ Blackwell GPU, ``nvidia-cutlass-dsl >= 4.8.0``, and CUDA >= 13.4 on SM107.
    """
    torch = _torch()
    _validate_cuda_2d(gate_up, name="gate_up", torch=torch)
    m, two_i = gate_up.shape
    if m <= 0 or two_i <= 0 or two_i % 32 != 0:
        raise ValueError(f"swiglu_nvfp4_quantize_forward requires M > 0 and 2I > 0 divisible by 32; got {(m, two_i)}")
    if clamp_limit is not None:
        clamp_f = _validate_finite_float(clamp_limit, name="clamp_limit")
        if clamp_f <= 0.0:
            raise ValueError(f"clamp_limit must be finite and > 0 when specified; got {clamp_limit!r}")
    else:
        clamp_f = 0.0

    inner = two_i // 2
    gy = (inner + 127) // 128
    if gy > _CUDA_GRID_YZ_MAX:
        raise ValueError(f"I={inner} exceeds CUDA grid.y limit ({_CUDA_GRID_YZ_MAX * 128})")

    device = gate_up.device
    arch = _check_fused_device_and_dsl(device, "swiglu_nvfp4_quantize_forward")
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_env = stream is None
    custream = None if use_env else _as_custream(stream)
    sign_mask = int(rht_sign_mask) & 0xFFFF
    has_clamp = clamp_limit is not None
    clamp_val = clamp_f

    i_groups = inner // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    i_groups_pad = _round_up(i_groups, 4) if swizzle_scales else i_groups
    sf_shape = (m_pad, i_groups_pad) if swizzle_scales else (m, i_groups)
    alloc_sf = torch.empty if (not swizzle_scales or (m_pad == m and i_groups_pad == i_groups)) else torch.zeros

    m_groups = (m + 15) // 16
    inner_pad = _round_up(inner, 128) if swizzle_scales else inner
    m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
    csf_shape = (inner_pad, m_groups_pad) if swizzle_scales else (inner, m_groups)
    alloc_csf = torch.empty if (not swizzle_scales or (inner_pad == inner and m_groups_pad == m_groups)) else torch.zeros

    use_rht_row = rht if rht_row is None else bool(rht_row)
    use_rht_col = rht if rht_col is None else bool(rht_col)
    km = _fused_kernels()

    with device_context(device), _fast_stream_ctx(stream, device):
        enc_in = _validate_encode_scale(encode_scale, device) if encode_scale is not None else None
        has_enc = enc_in is not None
        _owner, fn = km.compile_swiglu_nvfp4(
            torch_dtype=gate_up.dtype,
            has_clamp=has_clamp,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=sign_mask,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
            has_encode_scale=has_enc,
            use_env_stream=use_env,
            arch=arch,
            dev_idx=dev_idx,
        )
        _fast_record_streams((gate_up, enc_in), stream, device, torch)
        gate_up = _resolve_neg_on_stream(gate_up, stream, device)
        enc = _resolve_neg_on_stream(enc_in, stream, device) if has_enc else torch.empty((1,), dtype=torch.float32, device=device)
        dec = torch.empty((1,), dtype=torch.float32, device=device)
        row_i64 = torch.empty((m * i_groups,), device=device, dtype=torch.int64)
        row_sf_flat = alloc_sf((sf_shape[0] * sf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
        col_i64 = torch.empty((inner * m_groups,), device=device, dtype=torch.int64) if return_colwise else None
        col_sf_flat = alloc_csf((csf_shape[0] * csf_shape[1],), device=device, dtype=torch.float8_e4m3fn) if return_colwise else None

        args = (
            gate_up.view(-1),
            enc,
            dec,
            row_i64,
            row_sf_flat,
            col_i64,
            col_sf_flat,
            m,
            inner,
            m_groups_pad,
            i_groups_pad,
            clamp_val,
            (m + 63) // 64,
            gy,
        )
        with kernel_range("swiglu_nvfp4_quantize_fwd"):
            fn(*args) if use_env else fn(*args, custream)

    out_fields: dict[str, Any] = {
        "packed_tensor": _view_packed_from_i64(row_i64, (m, inner // 2)),
        "scale_tensor": row_sf_flat.view(sf_shape),
        "encode_scale": enc,
        "decode_scale": dec,
    }
    if return_colwise:
        out_fields["colwise_packed_tensor"] = _view_packed_from_i64(col_i64, (inner, m_groups * 8))
        out_fields["colwise_scale_tensor"] = col_sf_flat.view(csf_shape)
    return TupleDict(**out_fields)


@cudnn_api(stability="experimental")
def swiglu_nvfp4_quantize_backward(
    gate_up,
    grad_act,
    encode_scale=None,
    *,
    clamp_limit: float | None = None,
    stochastic_rounding: bool = False,
    rht: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    rht_sign_mask: int = 0xB4D2,
    return_colwise: bool = True,
    rng_seed: int = 0,
    rng_offset: int = 0,
    swizzle_scales: bool = True,
    stream=None,
) -> TupleDict:
    """Fused SM100+ SwiGLU backward ``([M, 2I], [M, I]) -> dGU [M, 2I]`` directly into NVFP4 with SR & RHT.

    Args:
        gate_up: C-contiguous, 16-byte-aligned 2D CUDA tensor ``[M, 2I]`` with ``M > 0``,
            ``2I > 0`` divisible by 32, ``ceil(I / 128) <= 65535``, and dtype ``bfloat16``,
            ``float16``, or ``float32``. Lazy-negative views are materialized on the launch stream.
        grad_act: C-contiguous, 16-byte-aligned 2D CUDA tensor ``[M, I]`` matching ``gate_up``'s
            dtype and device.
        encode_scale: Optional 1-element FP32 CUDA global scale; defaults to ``1.0`` when ``None``.
        clamp_limit: Optional positive finite clamp limit ``L`` matching forward; uses strict
            inequalities (``gate > L``, ``up > L``, ``up < -L``) so clamp endpoints remain active.
        stochastic_rounding: Enable hardware stochastic rounding on SM100, SM103 or SM107 (default
            ``False``). ``rng_seed`` and ``rng_offset`` are passed by value, so replaying an
            already-captured CUDA Graph reuses the captured draws; advancing a Python counter
            takes effect only on a new launch or graph capture.
        rht: Default enable flag for 16-point RHT (default ``False``); overridden per axis by
            ``rht_row`` / ``rht_col``.
        rht_row: Optional override for row-wise RHT (defaults to ``rht``).
        rht_col: Optional override for column-wise RHT (defaults to ``rht``).
        rht_sign_mask: 16-bit RHT sign mask (default ``0xB4D2``); canonicalized when RHT is off.
        return_colwise: Also emit transposed column-wise NVFP4 outputs for WGrad (default ``True``).
        rng_seed: 32-bit Philox seed (default ``0``).
        rng_offset: 32-bit Philox offset (default ``0``).
        swizzle_scales: Emit SM100 ``F8_128x4`` padded/swizzled scales when ``True`` (default)
            or linear scales when ``False``.
        stream: Optional CUDA stream (``None`` uses the current PyTorch CUDA stream). Zero D2H
            sync and CUDA-Graph capturable once compiled.

    Returns:
        ``TupleDict`` with keys (in order): ``packed_tensor`` (``[M, I]`` packed FP4 for
        ``[M, 2I]``), ``scale_tensor`` (``[round_up(M, 128), round_up(2I // 16, 4)]`` if swizzled
        else ``[M, 2I // 16]``, ``float8_e4m3fn``), ``encode_scale`` (``[1]``, ``float32``),
        ``decode_scale`` (``[1]``, ``float32``), plus ``colwise_packed_tensor``
        (``[2I, ceil(M / 16) * 8]``) and ``colwise_scale_tensor`` (``[round_up(2I, 128),
        round_up(ceil(M / 16), 4)]`` if swizzled else ``[2I, ceil(M / 16)]``) when
        ``return_colwise=True``.

    Requires an SM100+ Blackwell GPU, ``nvidia-cutlass-dsl >= 4.8.0``, and CUDA >= 13.4 on SM107.
    """
    torch = _torch()
    _validate_cuda_2d(gate_up, name="gate_up", torch=torch)
    m, two_i = gate_up.shape
    if m <= 0 or two_i <= 0 or two_i % 32 != 0:
        raise ValueError(f"swiglu_nvfp4_quantize_backward requires M > 0 and 2I > 0 divisible by 32; got {(m, two_i)}")
    inner = two_i // 2
    _validate_cuda_2d(grad_act, name="grad_act", torch=torch, device=gate_up.device, dtype=gate_up.dtype)
    if grad_act.shape != (m, inner):
        raise ValueError(f"grad_act must have shape ({m}, {inner}); got {tuple(grad_act.shape)}")
    if clamp_limit is not None:
        clamp_f = _validate_finite_float(clamp_limit, name="clamp_limit")
        if clamp_f <= 0.0:
            raise ValueError(f"clamp_limit must be finite and > 0 when specified; got {clamp_limit!r}")
    else:
        clamp_f = 0.0

    gy = (inner + 127) // 128
    if gy > _CUDA_GRID_YZ_MAX:
        raise ValueError(f"I={inner} exceeds CUDA grid.y limit ({_CUDA_GRID_YZ_MAX * 128})")

    device = gate_up.device
    arch = _check_fused_device_and_dsl(device, "swiglu_nvfp4_quantize_backward")
    _check_stochastic_rounding(arch, stochastic_rounding)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_env = stream is None
    custream = None if use_env else _as_custream(stream)
    sign_mask = int(rht_sign_mask) & 0xFFFF
    seed_u32 = int(rng_seed) & 0xFFFFFFFF
    off_u32 = int(rng_offset) & 0xFFFFFFFF
    has_clamp = clamp_limit is not None
    clamp_val = clamp_f

    dgu_groups = two_i // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    dgu_groups_pad = _round_up(dgu_groups, 4) if swizzle_scales else dgu_groups
    sf_shape = (m_pad, dgu_groups_pad) if swizzle_scales else (m, dgu_groups)
    alloc_sf = torch.empty if (not swizzle_scales or (m_pad == m and dgu_groups_pad == dgu_groups)) else torch.zeros

    m_groups = (m + 15) // 16
    two_i_pad = _round_up(two_i, 128) if swizzle_scales else two_i
    m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
    csf_shape = (two_i_pad, m_groups_pad) if swizzle_scales else (two_i, m_groups)
    alloc_csf = torch.empty if (not swizzle_scales or (two_i_pad == two_i and m_groups_pad == m_groups)) else torch.zeros

    use_rht_row = rht if rht_row is None else bool(rht_row)
    use_rht_col = rht if rht_col is None else bool(rht_col)
    km = _fused_kernels()

    with device_context(device), _fast_stream_ctx(stream, device):
        enc_in = _validate_encode_scale(encode_scale, device) if encode_scale is not None else None
        has_enc = enc_in is not None
        _owner, fn = km.compile_swiglu_bwd_nvfp4(
            torch_dtype=gate_up.dtype,
            has_clamp=has_clamp,
            stochastic_rounding=stochastic_rounding,
            rht_row=use_rht_row,
            rht_col=use_rht_col,
            rht_sign_mask=sign_mask,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
            has_encode_scale=has_enc,
            use_env_stream=use_env,
            arch=arch,
            dev_idx=dev_idx,
        )
        _fast_record_streams((gate_up, grad_act, enc_in), stream, device, torch)
        gate_up = _resolve_neg_on_stream(gate_up, stream, device)
        grad_act = _resolve_neg_on_stream(grad_act, stream, device)
        enc = _resolve_neg_on_stream(enc_in, stream, device) if has_enc else torch.empty((1,), dtype=torch.float32, device=device)
        dec = torch.empty((1,), dtype=torch.float32, device=device)
        row_i64 = torch.empty((m * dgu_groups,), device=device, dtype=torch.int64)
        row_sf_flat = alloc_sf((sf_shape[0] * sf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
        col_i64 = torch.empty((two_i * m_groups,), device=device, dtype=torch.int64) if return_colwise else None
        col_sf_flat = alloc_csf((csf_shape[0] * csf_shape[1],), device=device, dtype=torch.float8_e4m3fn) if return_colwise else None

        args = (
            gate_up.view(-1),
            grad_act.view(-1),
            enc,
            dec,
            row_i64,
            row_sf_flat,
            col_i64,
            col_sf_flat,
            m,
            inner,
            m_groups_pad,
            dgu_groups_pad,
            clamp_val,
            seed_u32,
            off_u32,
            (m + 63) // 64,
            gy,
        )
        with kernel_range("swiglu_nvfp4_quantize_bwd"):
            fn(*args) if use_env else fn(*args, custream)

    out_fields: dict[str, Any] = {
        "packed_tensor": _view_packed_from_i64(row_i64, (m, two_i // 2)),
        "scale_tensor": row_sf_flat.view(sf_shape),
        "encode_scale": enc,
        "decode_scale": dec,
    }
    if return_colwise:
        out_fields["colwise_packed_tensor"] = _view_packed_from_i64(col_i64, (two_i, m_groups * 8))
        out_fields["colwise_scale_tensor"] = col_sf_flat.view(csf_shape)
    return TupleDict(**out_fields)


@cudnn_api(stability="experimental")
def nvfp4_adamw_step_forward(
    weight,
    grad,
    exp_avg,
    exp_avg_sq,
    encode_scale,
    *,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    step: Any = 1,
    grad_scale: float = 1.0,
    return_transpose: bool = True,
    swizzle_scales: bool = True,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    collect_amax: bool = True,
    out_w_packed=None,
    out_w_scales=None,
    out_wt_packed=None,
    out_wt_scales=None,
    out_amax=None,
    stream=None,
) -> TupleDict:
    """Single-pass fused FP32 decoupled AdamW step + 2D 16x16 block-scaled NVFP4 weight quantization.

    Updates ``weight``, ``exp_avg``, and ``exp_avg_sq`` in place and quantizes the updated
    master weights directly into bitwise-consistent ``W`` and optional ``W^T`` NVFP4 buffers
    while optionally recording the updated weight ``next_amax`` for delayed scaling.

    Args:
        weight: C-contiguous, 16-byte-aligned non-negative-view FP32 CUDA tensor of shape
            ``[N, K]`` or ``[E, N, K]`` with ``E > 0``, ``N > 0``, ``K > 0`` divisible by 16
            (``N`` divisible by 32 when ``gate_up_interleave=True``), ``ceil(K / 64) <= 65535``,
            and ``E <= 65535``. Mutated in place.
        grad: C-contiguous CUDA tensor matching ``weight.shape`` and device, dtype ``float32``
            (16-byte aligned) or ``bfloat16``/``float16`` (8-byte aligned). Lazy-negative views
            are materialized on the launch stream.
        exp_avg: C-contiguous, 16-byte-aligned non-negative-view FP32 CUDA tensor matching
            ``weight``. Mutated in place.
        exp_avg_sq: C-contiguous, 16-byte-aligned non-negative-view FP32 CUDA tensor matching
            ``weight``. Mutated in place.
        encode_scale: 1-element FP32 CUDA global scale tensor.
        lr: Finite learning rate (default ``1e-4``; ``bool`` rejected).
        beta1: Finite first-moment decay in ``[0, 1)`` (default ``0.9``).
        beta2: Finite second-moment decay in ``[0, 1)`` (default ``0.999``).
        eps: Non-negative finite denominator epsilon (default ``1e-8``).
        weight_decay: Finite decoupled weight decay (default ``0.01``).
        step: Finite scalar ``>= 1`` (non-``bool``) or 1-element real numeric CUDA tensor
            (validated asynchronously — in-kernel for ``int32``/``int64`` step tensors and via
            ``torch._assert_async(isfinite(step) & (step >= 1))`` for other real dtypes — for
            CUDA-Graph replay with dynamic bias correction; default ``1``). Integer tensors
            use FP64 repeated squaring. Rounding can change the FP32 update and packed
            weights across step representations. Keep the representation fixed for byte replay.
        grad_scale: Finite gradient multiplier (default ``1.0``).
        return_transpose: Also emit ``W^T`` packed weights and scales (default ``True``).
        swizzle_scales: Emit SM100 ``F8_128x4`` padded/swizzled scales for ``W`` (default ``True``).
        swizzle_transpose_scales: Optional override for ``W^T`` scale swizzling (defaults to
            ``swizzle_scales``).
        gate_up_interleave: Interleave 16-row gate/up blocks along ``N`` (requires ``N % 32 == 0``;
            default ``False``).
        collect_amax: Record post-update ``max(|W|)`` into ``next_amax`` (default ``True``).
        out_w_packed: Optional caller-owned C-contiguous, 8-byte-aligned non-negative-view
            ``uint8``/``float4_e2m1fn_x2`` buffer of exact shape ``[N, K // 2]`` (or
            ``[E, N, K // 2]``).
        out_w_scales: Optional caller-owned C-contiguous non-negative-view ``float8_e4m3fn``/
            ``uint8`` buffer of exact shape ``[N_pad, K_groups_pad]`` (or ``[E, ...]``); swizzle
            padding is zero-filled on the launch stream before launch.
        out_wt_packed: Optional caller-owned ``W^T`` packed buffer (exact shape ``[K, N // 2]``
            or ``[E, K, N // 2]``); ignored without mutation when ``return_transpose=False``.
        out_wt_scales: Optional caller-owned ``W^T`` scale buffer; ignored when
            ``return_transpose=False``.
        out_amax: Optional caller-owned 1-element FP32 CUDA buffer for ``next_amax`` (zeroed
            before launch); ignored without mutation when ``collect_amax=False``.
        stream: Optional CUDA stream (``None`` uses the current PyTorch CUDA stream). Zero D2H
            sync and CUDA-Graph capturable once compiled.

    Aliasing & Mutation:
        All writable buffers (``weight``, ``exp_avg``, ``exp_avg_sq``, and active ``out_*``) must
        be pairwise non-overlapping and disjoint from read-only inputs (``grad``, ``encode_scale``,
        ``step``); rejected before compilation or mutation. Autograd tensor versions are bumped
        only for actually mutated buffers.

    Returns:
        ``TupleDict`` with keys (in order): ``packed_tensor``, ``scale_tensor``, ``encode_scale``,
        ``decode_scale``, plus ``transposed_packed_tensor`` and ``transposed_scale_tensor`` when
        ``return_transpose=True``, and ``next_amax`` (``[1]``, ``float32``) when
        ``collect_amax=True``.

    Requires an SM100+ Blackwell GPU, ``nvidia-cutlass-dsl >= 4.8.0``, and CUDA >= 13.4 on SM107.
    """
    torch = _torch()
    for name, t in (("weight", weight), ("exp_avg", exp_avg), ("exp_avg_sq", exp_avg_sq)):
        if not isinstance(t, torch.Tensor) or t.device.type != "cuda" or t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous FP32 CUDA tensor")
        if t.is_neg():
            raise ValueError(f"{name} must not be a lazy-negative view")
        if t.data_ptr() % 16 != 0:
            raise ValueError(f"{name} pointer must be 16-byte aligned; got 0x{t.data_ptr():x}")
    if weight.ndim not in (2, 3):
        raise ValueError(f"expected 2D [N,K] or 3D [E,N,K] weight; got shape {tuple(weight.shape)}")
    device = weight.device
    if exp_avg.device != device or exp_avg_sq.device != device:
        raise ValueError(f"exp_avg and exp_avg_sq must be on {device}")
    if exp_avg.shape != weight.shape or exp_avg_sq.shape != weight.shape:
        raise ValueError("exp_avg and exp_avg_sq must match weight shape")

    if not isinstance(grad, torch.Tensor) or grad.device != device or grad.shape != weight.shape:
        raise ValueError(f"grad must match weight shape {tuple(weight.shape)} on {device}")
    if grad.dtype not in _supported_dtypes(torch):
        raise ValueError(f"grad supports fp32/bf16/fp16; got {grad.dtype}")
    if not grad.is_contiguous():
        raise ValueError("grad must be C-contiguous")
    grad_align = 16 if grad.dtype == torch.float32 else 8
    if grad.data_ptr() % grad_align != 0:
        raise ValueError(f"grad pointer must be {grad_align}-byte aligned; got 0x{grad.data_ptr():x}")

    step_is_tensor = isinstance(step, torch.Tensor)
    if step_is_tensor:
        if step.device != device or step.numel() != 1:
            raise ValueError(f"step tensor must be a 1-element CUDA tensor on {device}; got {step.device}, shape {tuple(step.shape)}")
        if step.dtype.is_complex or step.dtype == torch.bool:
            raise ValueError(f"step tensor must have a real numeric dtype; got {step.dtype}")
    elif isinstance(step, bool) or not isinstance(step, (int, float)) or not (math.isfinite(float(step)) and step >= 1):
        raise ValueError(f"step must be a finite number >= 1; got {step!r}")
    lr_f = _validate_finite_float(lr, name="lr")
    beta1_f = _validate_finite_float(beta1, name="beta1")
    beta2_f = _validate_finite_float(beta2, name="beta2")
    eps_f = _validate_finite_float(eps, name="eps")
    weight_decay_f = _validate_finite_float(weight_decay, name="weight_decay")
    grad_scale_f = _validate_finite_float(grad_scale, name="grad_scale")
    if not (0.0 <= beta1_f < 1.0) or not (0.0 <= beta2_f < 1.0):
        raise ValueError(f"beta1 and beta2 must be in [0, 1); got beta1={beta1!r}, beta2={beta2!r}")
    if eps_f < 0.0:
        raise ValueError(f"eps must be finite and >= 0; got {eps!r}")

    is_2d = weight.ndim == 2
    if is_2d:
        e = 1
        n, k = weight.shape
    else:
        e, n, k = weight.shape
    if e <= 0 or n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0:
        raise ValueError(f"nvfp4_adamw_step_forward requires E > 0 and N, K divisible by 16; got {(e, n, k)}")
    if gate_up_interleave and n % 32 != 0:
        raise ValueError(f"gate_up_interleave=True requires N divisible by 32; got N={n}")

    gx, gy = (n + 63) // 64, (k + 63) // 64
    if gy > _CUDA_GRID_YZ_MAX or e > _CUDA_GRID_YZ_MAX:
        raise ValueError(f"weight shape {(e, n, k)} exceeds CUDA grid y/z limits ({_CUDA_GRID_YZ_MAX})")

    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    arch = _check_fused_device_and_dsl(device, "nvfp4_adamw_step_forward")
    use_env = stream is None
    custream = None if use_env else _as_custream(stream)

    n_groups = n // 16
    k_groups = k // 16
    n_pad = _round_up(n, 128) if swizzle_scales else n
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    k_pad = _round_up(k, 128) if swz_wt else k
    n_groups_pad = _round_up(n_groups, 4) if swz_wt else n_groups

    w_packed_shape = (n, k // 2) if is_2d else (e, n, k // 2)
    w_sf_shape = ((n_pad, k_groups_pad) if swizzle_scales else (n, k_groups)) if is_2d else ((e, n_pad, k_groups_pad) if swizzle_scales else (e, n, k_groups))
    wt_packed_shape = (k, n // 2) if is_2d else (e, k, n // 2)
    wt_sf_shape = ((k_pad, n_groups_pad) if swz_wt else (k, n_groups)) if is_2d else ((e, k_pad, n_groups_pad) if swz_wt else (e, k, n_groups))

    w_needs_zero = swizzle_scales and (n_pad != n or k_groups_pad != k_groups)
    wt_needs_zero = swz_wt and (k_pad != k or n_groups_pad != n_groups)
    w_sf_stride_e = (n_pad * k_groups_pad) if swizzle_scales else (n * k_groups)
    wt_sf_stride_e = ((k_pad * n_groups_pad) if swz_wt else (k * n_groups)) if return_transpose else 0

    if not step_is_tensor:
        bc1 = 1.0 - (beta1_f**step)
        bc2 = 1.0 - (beta2_f**step)
        step_size = lr_f / bc1
        bc2_inv = 1.0 / bc2
    else:
        step_size = lr_f
        bc2_inv = 1.0
    wd_factor = 1.0 - lr_f * weight_decay_f
    if not (math.isfinite(step_size) and math.isfinite(bc2_inv) and math.isfinite(wd_factor)):
        raise ValueError(f"AdamW scalar parameters produced a non-finite factor (lr={lr!r}, weight_decay={weight_decay!r}, step={step!r})")

    km = _fused_kernels()

    with device_context(device), _fast_stream_ctx(stream, device):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        enc = _validate_encode_scale(encode_scale, device)

        # Validate shapes/dtypes and check read/write aliasing BEFORE zeroing any caller-owned buffer.
        active_caller_outputs: list[tuple[str, Any]] = []
        if out_w_packed is not None:
            w_i64 = _validate_out_packed(out_w_packed, name="out_w_packed", expected_shape=w_packed_shape, device=device, torch=torch)
            active_caller_outputs.append(("out_w_packed", out_w_packed))
        if out_w_scales is not None:
            w_sf_flat = _validate_out_scales(out_w_scales, name="out_w_scales", expected_shape=w_sf_shape, device=device, torch=torch)
            active_caller_outputs.append(("out_w_scales", out_w_scales))
        if return_transpose:
            if out_wt_packed is not None:
                wt_i64 = _validate_out_packed(out_wt_packed, name="out_wt_packed", expected_shape=wt_packed_shape, device=device, torch=torch)
                active_caller_outputs.append(("out_wt_packed", out_wt_packed))
            if out_wt_scales is not None:
                wt_sf_flat = _validate_out_scales(out_wt_scales, name="out_wt_scales", expected_shape=wt_sf_shape, device=device, torch=torch)
                active_caller_outputs.append(("out_wt_scales", out_wt_scales))
        if collect_amax and out_amax is not None:
            if not isinstance(out_amax, torch.Tensor) or out_amax.device != device or out_amax.dtype != torch.float32:
                raise ValueError(f"out_amax must be a float32 CUDA tensor on {device}")
            if out_amax.numel() != 1 or not out_amax.is_contiguous():
                raise ValueError(f"out_amax must be a contiguous 1-element tensor; got shape {tuple(out_amax.shape)}")
            if out_amax.is_neg():
                raise ValueError("out_amax must not be a lazy-negative view")
            active_caller_outputs.append(("out_amax", out_amax))

        writable_buffers: list[tuple[str, Any]] = [
            ("weight", weight),
            ("exp_avg", exp_avg),
            ("exp_avg_sq", exp_avg_sq),
            *active_caller_outputs,
        ]
        _check_disjoint_outputs(
            [
                ("grad", grad),
                ("encode_scale", enc),
                ("step", step if step_is_tensor else None),
            ],
            writable_buffers,
        )
        if not step_is_tensor:
            step_mode = "scalar"
        elif step.dtype == torch.int64:
            step_mode = "i64"
        elif step.dtype == torch.int32:
            step_mode = "i32"
        else:
            step_mode = "factors"
        # Compile BEFORE recording or mutating any caller-owned buffers so a JIT /
        # cache-miss failure leaves caller buffers untouched and version-consistent.
        _owner, fn = km.compile_fused_adamw_weight_2d(
            grad_torch_dtype=grad.dtype,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_scales,
            swizzle_wt_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
            collect_amax=collect_amax,
            step_mode=step_mode,
            use_env_stream=use_env,
            arch=arch,
            dev_idx=dev_idx,
        )
        _fast_record_streams(
            (
                weight,
                grad,
                exp_avg,
                exp_avg_sq,
                enc,
                step if step_is_tensor else None,
                out_w_packed,
                out_w_scales,
                out_wt_packed if return_transpose else None,
                out_wt_scales if return_transpose else None,
                out_amax if collect_amax else None,
            ),
            stream,
            device,
            torch,
        )
        grad = _resolve_neg_on_stream(grad, stream, device)
        enc = _resolve_neg_on_stream(enc, stream, device)
        if step_is_tensor:
            step = _resolve_neg_on_stream(step, stream, device)

        dec = torch.empty((1,), dtype=torch.float32, device=device)

        step_buf = None
        if step_mode in ("i64", "i32"):
            step_buf = step.reshape(1)
        elif step_mode == "factors":
            s64 = step.reshape(1).to(torch.float64)
            torch._assert_async((torch.isfinite(s64) & (s64 >= 1.0)).all(), "nvfp4_adamw_step_forward requires finite step >= 1")
            bc1_t = (1.0 - torch.pow(beta1_f, s64)) if beta1_f > 0.0 else torch.ones_like(s64)
            bc2_t = (1.0 - torch.pow(beta2_f, s64)) if beta2_f > 0.0 else torch.ones_like(s64)
            step_buf = torch.cat(((lr_f / bc1_t).to(torch.float32), (1.0 / bc2_t).to(torch.float32)))

        if out_w_packed is None:
            w_i64 = torch.empty((e * n * k_groups,), device=device, dtype=torch.int64)
            w_packed_out = _view_packed_from_i64(w_i64, w_packed_shape)
        else:
            w_packed_out = out_w_packed

        if out_w_scales is None:
            alloc_w = torch.zeros if w_needs_zero else torch.empty
            w_sf_flat = alloc_w((e * w_sf_stride_e,), device=device, dtype=torch.float8_e4m3fn)
            w_scale_out = w_sf_flat.view(w_sf_shape)
        else:
            if w_needs_zero:
                w_sf_flat.zero_()
            w_scale_out = out_w_scales

        wt_i64_arg = None
        wt_sf_flat_arg = None
        wt_packed_out = None
        wt_scale_out = None
        if return_transpose:
            if out_wt_packed is None:
                wt_i64_arg = torch.empty((e * k * n_groups,), device=device, dtype=torch.int64)
                wt_packed_out = _view_packed_from_i64(wt_i64_arg, wt_packed_shape)
            else:
                wt_i64_arg = wt_i64
                wt_packed_out = out_wt_packed

            if out_wt_scales is None:
                alloc_wt = torch.zeros if wt_needs_zero else torch.empty
                wt_sf_flat_arg = alloc_wt((e * wt_sf_stride_e,), device=device, dtype=torch.float8_e4m3fn)
                wt_scale_out = wt_sf_flat_arg.view(wt_sf_shape)
            else:
                wt_sf_flat_arg = wt_sf_flat
                if wt_needs_zero:
                    wt_sf_flat_arg.zero_()
                wt_scale_out = out_wt_scales

        amax_buf = None
        if collect_amax:
            if out_amax is None:
                amax_buf = torch.zeros((1,), dtype=torch.float32, device=device)
            else:
                amax_buf = out_amax.view(1)
                amax_buf.zero_()

        args = (
            weight.view(-1),
            grad.view(-1),
            exp_avg.view(-1),
            exp_avg_sq.view(-1),
            enc,
            dec,
            w_i64,
            w_sf_flat,
            wt_i64_arg,
            wt_sf_flat_arg,
            amax_buf,
            step_buf,
            n,
            k,
            n_groups_pad,
            k_groups_pad,
            w_sf_stride_e,
            wt_sf_stride_e,
            beta1_f,
            1.0 - beta1_f,
            beta2_f,
            1.0 - beta2_f,
            float(step_size),
            float(bc2_inv),
            float(wd_factor),
            eps_f,
            grad_scale_f,
            lr_f,
            beta1_f,
            beta2_f,
            gx,
            gy,
            e,
        )
        with kernel_range("nvfp4_adamw_step_fwd"):
            fn(*args) if use_env else fn(*args, custream)

    mutated_tensors = [weight, exp_avg, exp_avg_sq, out_w_packed, out_w_scales]
    if return_transpose:
        mutated_tensors.extend((out_wt_packed, out_wt_scales))
    if collect_amax:
        mutated_tensors.append(out_amax)
    for mutated in mutated_tensors:
        _bump_version(mutated, torch)

    res_fields: dict[str, Any] = {
        "packed_tensor": w_packed_out,
        "scale_tensor": w_scale_out,
        "encode_scale": enc,
        "decode_scale": dec,
    }
    if return_transpose:
        res_fields["transposed_packed_tensor"] = wt_packed_out
        res_fields["transposed_scale_tensor"] = wt_scale_out
    if collect_amax:
        res_fields["next_amax"] = amax_buf
    return TupleDict(**res_fields)


__all__ = [
    "nvfp4_adamw_step_forward",
    "rmsnorm_rht_nvfp4_quantize_forward",
    "swiglu_nvfp4_quantize_backward",
    "swiglu_nvfp4_quantize_forward",
]
