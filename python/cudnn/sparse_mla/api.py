# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant sparse multi-head latent attention on packed query and cache rows."""

from __future__ import annotations

from numbers import Real

import torch

from cudnn._api import cudnn_api
from cudnn._tupledict import TupleDict
from cudnn.frost import buffers
from ._engine import LATENT_DIM, launch


def _check_device(device):
    cc = torch.cuda.get_device_capability(device)
    if cc not in ((10, 0), (10, 3), (10, 7)):
        raise ValueError(f"sparse_mla_forward requires SM100, SM103 or SM107, found {cc}")
    error = (
        buffers.cutedsl_requirement_error("sparse_mla_forward", require_installed=True)
        or buffers.cutedsl_arch_requirement_error(cc)
        or buffers.cutedsl_compiler_requirement_error(cc)
        or buffers.cutedsl_primitives_error("sparse_mla_forward")
    )
    if error:
        raise RuntimeError(error)


def _check_tensor(name, value, device, dtype, shape, alignment=4):
    if (
        not isinstance(value, torch.Tensor)
        or value.device != device
        or value.dtype != dtype
        or value.shape != shape
        or value.layout != torch.strided
        or not value.is_contiguous()
        or value.is_neg()
        or value.requires_grad
        or value.data_ptr() % alignment
    ):
        raise ValueError(
            f"{name} must be a contiguous {alignment}-byte aligned {dtype} tensor of shape {shape} on {device} without gradients or a negative view"
        )


def _scale(name, value, device):
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            value = value.view(1)
        _check_tensor(name, value, device, torch.float32, (1,))
        return value
    # Both the scale and its product with log2(e) must fit in positive FP32.
    if not isinstance(value, Real) or isinstance(value, bool) or not 1e-45 <= value <= 2.35e38:
        raise ValueError(f"{name} must be a positive finite scale in [1e-45, 2.35e38]")
    return float(value)


def _check_overlap(output, lse, *inputs):
    # The index matrix can be a slice of a wider table. Include the full
    # span between its first and last entry when excluding output aliases.
    for result, others in ((output, inputs), (lse, (*inputs, output))):
        start = result.data_ptr()
        end = start + result.nbytes
        for x in others:
            if not isinstance(x, torch.Tensor):
                continue
            low = x.data_ptr()
            span = (x.shape[0] - 1) * x.stride(0) + x.shape[1] if x.ndim == 2 else x.numel()
            if low < end and start < low + span * x.element_size():
                raise ValueError("output and lse must not overlap inputs or each other")


@cudnn_api(stability="experimental")
def sparse_mla_forward(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    *,
    batch_invariant: bool = False,
    softmax_scale: float | torch.Tensor,
    output_scale: float | torch.Tensor = 1.0,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> TupleDict:
    """Compute sparse MLA forward on the current PyTorch stream of the query device.

    Each query row attends to its ordered list of physical cache rows. The
    first 512 cache columns are also the values. Only batch_invariant=True is
    supported. Prefill and decode use the same unsplit reduction, with no
    backward pass. Requires SM100, SM103 or SM107 and CuTe DSL >= 4.8.0.

    Args:
        query: Contiguous BF16 or float8_e4m3fn [T, H, D], 1 <= H <= 128,
            D = 512 or 576 (64 extra RoPE columns). BF16 supports T <= 65535.
        kv_cache: Contiguous [S, D] of the same dtype, S > 0. Both inputs
            and the BF16 output must be 16-byte aligned.
        indices: int32 [T, K] with unit inner stride, K > 0. Pack live
            indices in [0, S) first and pad with -1. Preserve list order.
        lengths: Contiguous int32 [T] counts in [0, K]. A trailing -1
            suffix within a count is masked. The caller guarantees valid
            list contents and scales. Device values are never read on the host.
        batch_invariant: Set to True to request the fixed row reduction.
        softmax_scale: Multiplier on query-key dot products, a host number or
            a one-element FP32 device tensor in [1e-45, 2.35e38].
        output_scale: Multiplier on the weighted value sum, same scale rules.
        output: Optional contiguous BF16 [T, H, 512] destination.
        lse: Optional contiguous FP32 [T, H] destination.

    Returns:
        A TupleDict containing output and natural-log lse in that order.
        Empty lists give zero output and negative-infinite lse. All tensors
        must be on the same CUDA device without gradients or negative views.
        Destinations must be disjoint from all inputs and from each other.
        Warm up the compiled shape before CUDA graph capture.
    """
    if batch_invariant is not True:
        raise ValueError("sparse_mla_forward requires batch_invariant=True")
    if not isinstance(query, torch.Tensor) or not query.is_cuda or query.ndim != 3 or query.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError("query must be a CUDA BF16 or FP8 E4M3 tensor [T, H, D]")
    rows, heads, dim = query.shape
    device = query.device
    if not 1 <= heads <= 128 or dim not in (512, 576):
        raise ValueError("query requires 1 to 128 heads and D = 512 or 576")
    if rows > (65535 if query.dtype == torch.bfloat16 else 0x7FFFFFFF):
        raise ValueError("too many query rows, split the call into smaller batches")
    _check_tensor("query", query, device, query.dtype, (rows, heads, dim), 16)
    if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 2 or not 0 < kv_cache.shape[0] < 0x7FFFFFFF:
        raise ValueError("kv_cache must be a nonempty matrix [S, D]")
    _check_tensor("kv_cache", kv_cache, device, query.dtype, (kv_cache.shape[0], dim), 16)
    if (
        not isinstance(indices, torch.Tensor)
        or indices.device != device
        or indices.dtype != torch.int32
        or indices.ndim != 2
        or indices.shape[0] != rows
        or not 0 < indices.shape[1] <= 0x7FFFFFFF - 127
        or indices.layout != torch.strided
        or indices.stride(1) != 1
        or indices.is_neg()
        or indices.data_ptr() % 4
    ):
        raise ValueError("indices must be an int32 [T, K] table with K > 0 and unit last stride on the query device")
    _check_tensor("lengths", lengths, device, torch.int32, (rows,))
    softmax_scale = _scale("softmax_scale", softmax_scale, device)
    output_scale = _scale("output_scale", output_scale, device)
    if output is not None:
        _check_tensor("output", output, device, torch.bfloat16, (rows, heads, LATENT_DIM), 16)
    if lse is not None:
        _check_tensor("lse", lse, device, torch.float32, (rows, heads))
    with torch.cuda.device(device):
        _check_device(device)
        supplied = output is not None or lse is not None
        if output is None:
            output = torch.empty((rows, heads, LATENT_DIM), device=device, dtype=torch.bfloat16)
        if lse is None:
            lse = torch.empty((rows, heads), device=device, dtype=torch.float32)
        if rows and supplied:
            _check_overlap(output, lse, query, kv_cache, indices, lengths, softmax_scale, output_scale)
        launch(query, kv_cache, indices, lengths, output, lse, softmax_scale, output_scale)
        return TupleDict(output=output, lse=lse)
