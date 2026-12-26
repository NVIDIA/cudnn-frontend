# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch entry points for SM100+ NVFP4 training quantization.

* :func:`nvfp4_training_quantize_forward` — 1D rowwise or single-pass 128x128
  dual (rowwise + colwise transposed) NVFP4 activation quantization with
  optional single-kernel auto-amax, SM100 hardware stochastic rounding, and
  16-point Random Hadamard Transform (RHT).
* :func:`nvfp4_weight_2d_quantize_forward` — single-pass 128x128 2D 16x16
  block-scaled NVFP4 weight quantization for dense ``[N, K]`` and MoE
  ``[E, N, K]`` weights emitting bitwise-consistent ``W`` and ``W^T``.
"""

from __future__ import annotations

import threading
from typing import Any

from cuda.bindings import driver as cuda

from cudnn._torch_stream import device_context, record_streams, stream_context
from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error, cutedsl_requirement_error

_dsl_error = cutedsl_requirement_error("NVFP4 training quantization", require_installed=True)
if _dsl_error is not None:
    raise ImportError(_dsl_error)

_TORCH: Any = None
_FP4_DTYPE: Any = None
_SUPPORTED_DTYPES: tuple[Any, ...] = ()
_KERNELS_MOD: Any = None
_DEVICE_ARCHS: dict[int, tuple[int, int]] = {}
_AMAX_SCRATCH: dict[tuple[int, int], Any] = {}
_SCRATCH_LOCK = threading.Lock()
_CUDA_GRID_YZ_MAX = 65_535


def _torch():
    global _TORCH, _FP4_DTYPE, _SUPPORTED_DTYPES
    if _TORCH is None:
        import torch

        _TORCH = torch
        _FP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
        _SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
    return _TORCH


def _kernels():
    global _KERNELS_MOD
    if _KERNELS_MOD is None:
        from . import kernels as mod

        _KERNELS_MOD = mod
    return _KERNELS_MOD


def _check_sm100_or_newer(device) -> tuple[int, int]:
    dev_idx = device.index
    arch = _DEVICE_ARCHS.get(dev_idx)
    if arch is not None:
        return arch
    torch = _torch()
    major, minor = torch.cuda.get_device_capability(device)
    if major < 10:
        raise NotImplementedError(f"NVFP4 training quantization requires SM100+; found SM{major}{minor}")
    arch = (major, minor)
    error = cutedsl_arch_requirement_error(arch) or cutedsl_compiler_requirement_error(arch)
    if error:
        raise NotImplementedError(error)
    _DEVICE_ARCHS[dev_idx] = arch
    return arch


def _check_stochastic_rounding(arch: tuple[int, int], stochastic_rounding: bool) -> None:
    if stochastic_rounding and arch not in ((10, 0), (10, 3), (10, 7)):
        raise NotImplementedError("stochastic_rounding=True requires SM100, SM103 or SM107")


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _as_custream(stream: Any) -> cuda.CUstream:
    if isinstance(stream, cuda.CUstream):
        return stream
    if hasattr(stream, "cuda_stream"):
        stream = stream.cuda_stream
    return cuda.CUstream(int(stream))


def _get_amax_scratch(device, custream: cuda.CUstream | None):
    """Return a stream-private [amax_u32, arrived_ctas] buffer (never shared across concurrent streams or graph pools)."""
    torch = _TORCH
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros((2,), dtype=torch.int32, device=device)
    stream_id = int(custream) if custream is not None else torch.cuda.current_stream(device).cuda_stream
    skey = (device.index, stream_id)
    scratch = _AMAX_SCRATCH.get(skey)
    if scratch is None:
        with _SCRATCH_LOCK:
            scratch = _AMAX_SCRATCH.get(skey)
            if scratch is None:
                scratch = torch.zeros((2,), dtype=torch.int32, device=device)
                _AMAX_SCRATCH[skey] = scratch
    return scratch


def _validate_encode_scale(encode_scale, device):
    torch = _torch()
    if not isinstance(encode_scale, torch.Tensor):
        raise TypeError(f"encode_scale must be a CUDA float32 torch.Tensor; got {type(encode_scale).__name__}")
    if encode_scale.device != device:
        raise ValueError(f"encode_scale must be on device {device}; got {encode_scale.device}")
    if encode_scale.dtype != torch.float32:
        raise ValueError(f"encode_scale must have dtype torch.float32; got {encode_scale.dtype}")
    if encode_scale.numel() != 1 or not encode_scale.is_contiguous():
        raise ValueError(f"encode_scale must be a contiguous 1-element tensor; got shape {tuple(encode_scale.shape)}")
    return encode_scale.view(1)


def _view_packed_from_i64(buf_i64, shape):
    if _FP4_DTYPE is not None:
        return buf_i64.view(_FP4_DTYPE).view(shape)
    return buf_i64.view(_TORCH.uint8).view(shape)


def nvfp4_training_quantize_forward(
    input_tensor,
    encode_scale=None,
    *,
    stochastic_rounding: bool = False,
    rht: bool = False,
    rht_row: bool | None = None,
    rht_col: bool | None = None,
    rht_sign_mask: int = 0xB4D2,
    return_colwise: bool = False,
    rng_seed: int = 0,
    rng_offset: int = 0,
    swizzle_scales: bool = True,
    stream=None,
) -> TupleDict:
    """SM100+ NVFP4 training activation quantizer (BF16/FP16/FP32, arbitrary M, optional SR, RHT, dual row+col).

    Accepts contiguous 2D ``[M, K]`` or 3D ``[B, M, K]`` CUDA tensors with
    ``K % 16 == 0`` and 16-byte aligned base pointer. When ``encode_scale`` is
    ``None``, derives ``[encode_scale, decode_scale]`` in a fused single-kernel
    hardware BF16x2/FP16x2 amax pass (CUDA-graph capturable). When
    ``return_colwise=True`` (2D only), executes a single-pass 128x128
    XOR-swizzled SMEM kernel emitting both rowwise ``[M, K/2]`` and colwise
    transposed ``[K, ceil(M/16)*8]`` NVFP4 tensors.

    ``stochastic_rounding=True`` requires SM100, SM103 or SM107. Random bits are
    generated by Philox4x32-7 keyed by ``(group_index, rng_offset, rng_seed)``.
    Repeated calls (including repeated CUDA Graph replays) with unchanged tensor
    coordinates and ``(rng_seed, rng_offset)`` produce bitwise-identical rounding
    draws. Reordering a batch can change group indices. Advance ``rng_offset``
    (or ``rng_seed``) on a new launch or capture for fresh draws. Graph replay
    uses the values fixed at capture.
    """
    torch = _torch()

    if not isinstance(input_tensor, torch.Tensor) or input_tensor.device.type != "cuda":
        raise TypeError("nvfp4_training_quantize_forward requires a CUDA torch.Tensor")
    if input_tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"nvfp4_training_quantize_forward supports bf16/fp16/fp32; got {input_tensor.dtype}")
    if input_tensor.ndim not in (2, 3):
        raise ValueError(f"expected 2D [M,K] or 3D [B,M,K] tensor; got shape {tuple(input_tensor.shape)}")
    if not input_tensor.is_contiguous():
        raise ValueError("input_tensor must be C-contiguous")
    if input_tensor.data_ptr() % 16 != 0:
        raise ValueError(f"input_tensor pointer must be 16-byte aligned; got 0x{input_tensor.data_ptr():x}")

    orig_prefix = input_tensor.shape[:-1]
    k = input_tensor.shape[-1]
    if k <= 0 or k % 16 != 0:
        raise ValueError(f"nvfp4_training_quantize_forward requires K > 0 and divisible by 16; got shape {tuple(input_tensor.shape)}")
    m = input_tensor.numel() // k
    if m <= 0:
        raise ValueError(f"nvfp4_training_quantize_forward requires M > 0; got shape {tuple(input_tensor.shape)}")
    if return_colwise and input_tensor.ndim != 2:
        raise ValueError("return_colwise=True requires a 2D [M, K] tensor")

    device = input_tensor.device
    arch = _check_sm100_or_newer(device)
    _check_stochastic_rounding(arch, stochastic_rounding)
    enc_in = None if encode_scale is None else _validate_encode_scale(encode_scale, device)
    use_env = stream is None
    custream = None if use_env else _as_custream(stream)
    sign_mask = int(rht_sign_mask) & 0xFFFF

    k_groups = k // 16
    m_pad = _round_up(m, 128) if swizzle_scales else m
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    total_groups = m * k_groups

    sf_shape = (m_pad, k_groups_pad) if swizzle_scales else (*orig_prefix, k_groups)
    sf_numel = m_pad * k_groups_pad if swizzle_scales else total_groups
    alloc_sf = torch.empty if (not swizzle_scales or (m_pad == m and k_groups_pad == k_groups)) else torch.zeros

    seed_u32 = int(rng_seed) & 0xFFFFFFFF
    off_u32 = int(rng_offset) & 0xFFFFFFFF
    km = _kernels()

    with device_context(device), stream_context(stream, device):
        record_streams((input_tensor, enc_in), stream, device)
        input_tensor = input_tensor.resolve_neg()
        packed_i64 = torch.empty((total_groups,), device=device, dtype=torch.int64)
        scale_flat = alloc_sf((sf_numel,), device=device, dtype=torch.float8_e4m3fn)

        if not return_colwise:
            use_rht = rht if rht_row is None else bool(rht_row)
            grid_x = min(4096, max(1, (total_groups + 255) // 256))
            if enc_in is None:
                scratch = _get_amax_scratch(device, custream)
                scales_out = torch.empty((2,), dtype=torch.float32, device=device)
                amax_gx = min(640, max(1, (total_groups * 2 + 255) // 256))
                fn = km.compile_auto_rowwise_quant(
                    torch_dtype=input_tensor.dtype,
                    stochastic_rounding=stochastic_rounding,
                    rht=use_rht,
                    rht_sign_mask=sign_mask,
                    swizzle_scales=swizzle_scales,
                    use_env_stream=use_env,
                    arch=arch,
                )
                if use_env:
                    fn(
                        input_tensor.view(-1),
                        scratch,
                        scales_out,
                        packed_i64,
                        scale_flat,
                        total_groups,
                        amax_gx,
                        m,
                        k_groups,
                        k_groups_pad,
                        seed_u32,
                        off_u32,
                        grid_x,
                    )
                else:
                    fn(
                        input_tensor.view(-1),
                        scratch,
                        scales_out,
                        packed_i64,
                        scale_flat,
                        total_groups,
                        amax_gx,
                        m,
                        k_groups,
                        k_groups_pad,
                        seed_u32,
                        off_u32,
                        grid_x,
                        custream,
                    )
                enc, dec = scales_out[:1], scales_out[1:]
            else:
                enc = enc_in.resolve_neg()
                dec = enc.reciprocal()
                fn = km.compile_rowwise_quant(
                    torch_dtype=input_tensor.dtype,
                    stochastic_rounding=stochastic_rounding,
                    rht=use_rht,
                    rht_sign_mask=sign_mask,
                    swizzle_scales=swizzle_scales,
                    use_env_stream=use_env,
                    arch=arch,
                )
                if use_env:
                    fn(input_tensor.view(-1), enc, packed_i64, scale_flat, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x)
                else:
                    fn(input_tensor.view(-1), enc, packed_i64, scale_flat, m, k_groups, k_groups_pad, seed_u32, off_u32, grid_x, custream)
            return TupleDict(
                packed_tensor=_view_packed_from_i64(packed_i64, (*orig_prefix, k // 2)),
                scale_tensor=scale_flat.view(sf_shape),
                encode_scale=enc,
                decode_scale=dec,
            )

        use_rht_row = rht if rht_row is None else bool(rht_row)
        use_rht_col = rht if rht_col is None else bool(rht_col)
        m_groups = (m + 15) // 16
        k_pad = _round_up(k, 128) if swizzle_scales else k
        m_groups_pad = _round_up(m_groups, 4) if swizzle_scales else m_groups
        col_i64 = torch.empty((k * m_groups,), device=device, dtype=torch.int64)
        csf_shape = (k_pad, m_groups_pad) if swizzle_scales else (k, m_groups)
        alloc_csf = torch.empty if (not swizzle_scales or (k_pad == k and m_groups_pad == m_groups)) else torch.zeros
        col_sf_flat = alloc_csf((csf_shape[0] * csf_shape[1],), device=device, dtype=torch.float8_e4m3fn)
        gx, gy = (m + 127) // 128, (k + 127) // 128
        if gy > _CUDA_GRID_YZ_MAX:
            raise ValueError(f"K={k} exceeds CUDA grid.y limit ({_CUDA_GRID_YZ_MAX * 128})")

        if enc_in is None:
            scratch = _get_amax_scratch(device, custream)
            scales_out = torch.empty((2,), dtype=torch.float32, device=device)
            amax_gx = min(640, max(1, (total_groups * 2 + 255) // 256))
            fn = km.compile_auto_dual_quant(
                torch_dtype=input_tensor.dtype,
                stochastic_rounding=stochastic_rounding,
                rht_row=use_rht_row,
                rht_col=use_rht_col,
                rht_sign_mask=sign_mask,
                swizzle_scales=swizzle_scales,
                use_env_stream=use_env,
                arch=arch,
            )
            if use_env:
                fn(
                    input_tensor.view(-1),
                    scratch,
                    scales_out,
                    packed_i64,
                    scale_flat,
                    col_i64,
                    col_sf_flat,
                    total_groups,
                    amax_gx,
                    m,
                    k,
                    m_groups_pad,
                    k_groups_pad,
                    seed_u32,
                    off_u32,
                    gx,
                    gy,
                )
            else:
                fn(
                    input_tensor.view(-1),
                    scratch,
                    scales_out,
                    packed_i64,
                    scale_flat,
                    col_i64,
                    col_sf_flat,
                    total_groups,
                    amax_gx,
                    m,
                    k,
                    m_groups_pad,
                    k_groups_pad,
                    seed_u32,
                    off_u32,
                    gx,
                    gy,
                    custream,
                )
            enc, dec = scales_out[:1], scales_out[1:]
        else:
            enc = enc_in.resolve_neg()
            dec = enc.reciprocal()
            fn = km.compile_dual_quant(
                torch_dtype=input_tensor.dtype,
                stochastic_rounding=stochastic_rounding,
                rht_row=use_rht_row,
                rht_col=use_rht_col,
                rht_sign_mask=sign_mask,
                swizzle_scales=swizzle_scales,
                use_env_stream=use_env,
                arch=arch,
            )
            if use_env:
                fn(input_tensor.view(-1), enc, packed_i64, scale_flat, col_i64, col_sf_flat, m, k, m_groups_pad, k_groups_pad, seed_u32, off_u32, gx, gy)
            else:
                fn(
                    input_tensor.view(-1),
                    enc,
                    packed_i64,
                    scale_flat,
                    col_i64,
                    col_sf_flat,
                    m,
                    k,
                    m_groups_pad,
                    k_groups_pad,
                    seed_u32,
                    off_u32,
                    gx,
                    gy,
                    custream,
                )

    return TupleDict(
        packed_tensor=_view_packed_from_i64(packed_i64, (*orig_prefix, k // 2)),
        scale_tensor=scale_flat.view(sf_shape),
        colwise_packed_tensor=_view_packed_from_i64(col_i64, (k, m_groups * 8)),
        colwise_scale_tensor=col_sf_flat.view(csf_shape),
        encode_scale=enc,
        decode_scale=dec,
    )


def nvfp4_weight_2d_quantize_forward(
    weight,
    encode_scale=None,
    *,
    return_transpose: bool = True,
    swizzle_scales: bool = True,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    stream=None,
) -> TupleDict:
    """SM100+ 2D 16x16 block-scaled NVFP4 weight quantizer emitting bitwise-consistent W and W^T.

    Accepts contiguous 2D ``[N, K]`` or 3D ``[E, N, K]`` BF16/FP16/FP32 CUDA
    weights with ``N % 16 == 0``, ``K % 16 == 0``, and 16-byte aligned base
    pointer. Every 16x16 tile shares one E4M3 scale factor, guaranteeing
    ``dequant(W).transpose(-1, -2) == dequant(W^T)`` bitwise. When
    ``gate_up_interleave=True`` (requires ``N % 32 == 0``), forward ``W`` and
    its scales are emitted in 16-row interleaved gate/up layout while ``W^T``
    remains logical.
    """
    torch = _torch()

    if not isinstance(weight, torch.Tensor) or weight.device.type != "cuda":
        raise TypeError("nvfp4_weight_2d_quantize_forward requires a CUDA torch.Tensor")
    if weight.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"nvfp4_weight_2d_quantize_forward supports bf16/fp16/fp32; got {weight.dtype}")
    if weight.ndim not in (2, 3):
        raise ValueError(f"expected 2D [N,K] or 3D [E,N,K] weight; got shape {tuple(weight.shape)}")
    if not weight.is_contiguous():
        raise ValueError("weight must be C-contiguous")
    if weight.data_ptr() % 16 != 0:
        raise ValueError(f"weight pointer must be 16-byte aligned; got 0x{weight.data_ptr():x}")

    is_2d = weight.ndim == 2
    if is_2d:
        e = 1
        n, k = weight.shape
    else:
        e, n, k = weight.shape
    if e <= 0 or n <= 0 or k <= 0 or n % 16 != 0 or k % 16 != 0:
        raise ValueError(f"nvfp4_weight_2d_quantize_forward requires E > 0 and N, K divisible by 16; got {(e, n, k)}")
    if gate_up_interleave and n % 32 != 0:
        raise ValueError(f"gate_up_interleave=True requires N divisible by 32; got N={n}")

    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    device = weight.device
    arch = _check_sm100_or_newer(device)
    enc_in = None if encode_scale is None else _validate_encode_scale(encode_scale, device)
    use_env = stream is None
    custream = None if use_env else _as_custream(stream)

    n_groups = n // 16
    k_groups = k // 16
    n_pad = _round_up(n, 128) if swizzle_scales else n
    k_groups_pad = _round_up(k_groups, 4) if swizzle_scales else k_groups
    k_pad = _round_up(k, 128) if swz_wt else k
    n_groups_pad = _round_up(n_groups, 4) if swz_wt else n_groups
    total_groups = e * n * k_groups

    w_sf_stride_e = (n_pad * k_groups_pad) if swizzle_scales else (n * k_groups)
    wt_sf_stride_e = ((k_pad * n_groups_pad) if swz_wt else (k * n_groups)) if return_transpose else 0
    alloc_w = torch.empty if (not swizzle_scales or (n_pad == n and k_groups_pad == k_groups)) else torch.zeros
    alloc_wt = torch.empty if (not swz_wt or (k_pad == k and n_groups_pad == n_groups)) else torch.zeros

    gx, gy = (n + 127) // 128, (k + 127) // 128
    if gy > _CUDA_GRID_YZ_MAX or e > _CUDA_GRID_YZ_MAX:
        raise ValueError(f"weight shape {(e, n, k)} exceeds CUDA grid y/z limits ({_CUDA_GRID_YZ_MAX})")
    km = _kernels()

    with device_context(device), stream_context(stream, device):
        record_streams((weight, enc_in), stream, device)
        weight = weight.resolve_neg()
        w_i64 = torch.empty((total_groups,), device=device, dtype=torch.int64)
        w_sf_flat = alloc_w((e * w_sf_stride_e,), device=device, dtype=torch.float8_e4m3fn)
        wt_i64 = torch.empty((e * k * n_groups,), device=device, dtype=torch.int64) if return_transpose else None
        wt_sf_flat = alloc_wt((e * wt_sf_stride_e,), device=device, dtype=torch.float8_e4m3fn) if return_transpose else None

        if enc_in is None:
            scratch = _get_amax_scratch(device, custream)
            scales_out = torch.empty((2,), dtype=torch.float32, device=device)
            amax_gx = min(640, max(1, (total_groups * 2 + 255) // 256))
            fn = km.compile_auto_weight_2d_quant(
                torch_dtype=weight.dtype,
                return_transpose=return_transpose,
                swizzle_scales=swizzle_scales,
                swizzle_transpose_scales=swz_wt,
                gate_up_interleave=gate_up_interleave,
                use_env_stream=use_env,
                arch=arch,
            )
            if use_env:
                fn(
                    weight.view(-1),
                    scratch,
                    scales_out,
                    w_i64,
                    w_sf_flat,
                    wt_i64,
                    wt_sf_flat,
                    total_groups,
                    amax_gx,
                    n,
                    k,
                    n_groups_pad,
                    k_groups_pad,
                    w_sf_stride_e,
                    wt_sf_stride_e,
                    gx,
                    gy,
                    e,
                )
            else:
                fn(
                    weight.view(-1),
                    scratch,
                    scales_out,
                    w_i64,
                    w_sf_flat,
                    wt_i64,
                    wt_sf_flat,
                    total_groups,
                    amax_gx,
                    n,
                    k,
                    n_groups_pad,
                    k_groups_pad,
                    w_sf_stride_e,
                    wt_sf_stride_e,
                    gx,
                    gy,
                    e,
                    custream,
                )
            enc, dec = scales_out[:1], scales_out[1:]
        else:
            enc = enc_in.resolve_neg()
            dec = enc.reciprocal()
            fn = km.compile_weight_2d_quant(
                torch_dtype=weight.dtype,
                return_transpose=return_transpose,
                swizzle_scales=swizzle_scales,
                swizzle_transpose_scales=swz_wt,
                gate_up_interleave=gate_up_interleave,
                use_env_stream=use_env,
                arch=arch,
            )
            if use_env:
                fn(
                    weight.view(-1),
                    enc,
                    w_i64,
                    w_sf_flat,
                    wt_i64,
                    wt_sf_flat,
                    n,
                    k,
                    n_groups_pad,
                    k_groups_pad,
                    w_sf_stride_e,
                    wt_sf_stride_e,
                    gx,
                    gy,
                    e,
                )
            else:
                fn(
                    weight.view(-1),
                    enc,
                    w_i64,
                    w_sf_flat,
                    wt_i64,
                    wt_sf_flat,
                    n,
                    k,
                    n_groups_pad,
                    k_groups_pad,
                    w_sf_stride_e,
                    wt_sf_stride_e,
                    gx,
                    gy,
                    e,
                    custream,
                )

    w_sf_shape = ((n_pad, k_groups_pad) if swizzle_scales else (n, k_groups)) if is_2d else ((e, n_pad, k_groups_pad) if swizzle_scales else (e, n, k_groups))
    w_packed = _view_packed_from_i64(w_i64, (n, k // 2) if is_2d else (e, n, k // 2))
    w_scale = w_sf_flat.view(w_sf_shape)
    if return_transpose:
        wt_sf_shape = ((k_pad, n_groups_pad) if swz_wt else (k, n_groups)) if is_2d else ((e, k_pad, n_groups_pad) if swz_wt else (e, k, n_groups))
        return TupleDict(
            packed_tensor=w_packed,
            scale_tensor=w_scale,
            transposed_packed_tensor=_view_packed_from_i64(wt_i64, (k, n // 2) if is_2d else (e, k, n // 2)),
            transposed_scale_tensor=wt_sf_flat.view(wt_sf_shape),
            encode_scale=enc,
            decode_scale=dec,
        )
    return TupleDict(packed_tensor=w_packed, scale_tensor=w_scale, encode_scale=enc, decode_scale=dec)


__all__ = [
    "nvfp4_training_quantize_forward",
    "nvfp4_weight_2d_quantize_forward",
]
