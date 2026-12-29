# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper launch path of the public packed QSA selector."""

import numbers

import torch

from cudnn._device import device_info
from cudnn._torch_stream import record_streams, stream_context
from cudnn._tupledict import TupleDict

_SCORE_CTAS_PER_SM = 32
_WGMMA_MIN_Q = 16


def _score_grid_y(device, max_q, heads, batch):
    """Key-tile CTAs per token tile for the warp-MMA fallback."""
    token_tiles = -(-max_q // max(1, 16 // heads)) * min(batch, 65535)
    target = device_info(device.index if device.index is not None else torch.cuda.current_device()).sm_count * _SCORE_CTAS_PER_SM
    return max(1, -(-target // max(1, token_tiles)))


def _use_wgmma_score(max_q, batch, k):
    # WGMMA TMA requires 16-byte-aligned kbar, grid_y covers batch <= 65535, and short decode (max_q < 16) uses warp-MMA.
    return batch <= 65535 and max_q >= _WGMMA_MIN_Q and k.data_ptr() % 16 == 0


def _q_is_16b_aligned(q):
    eb = q.element_size()
    return (q.data_ptr() % 16 == 0) and ((q.stride(0) * eb) % 16 == 0) and ((q.stride(1) * eb) % 16 == 0)


def scaled_fp8_args(qi, kbar, q_scale, k_scale, block_size, *, w=None, cu_seqlens_q=None, q_pos0=None, list_per_sequence=False):
    packed = qi.ndim == 3
    heads = qi.shape[-2]
    if packed:
        if heads != 64:
            raise NotImplementedError("SM90 scaled FP8 prefill requires n_heads == 64")
        if block_size != 4:
            raise NotImplementedError("SM90 scaled FP8 prefill requires block_size == 4")
        for name, tensor in (("qi", qi), ("kbar", kbar), ("w", w), ("cu_seqlens_q", cu_seqlens_q), ("q_pos0", q_pos0)):
            if tensor is None:
                continue
            if not tensor.is_contiguous():
                if name in ("qi", "kbar", "w"):
                    raise NotImplementedError(f"SM90 scaled FP8 prefill requires contiguous {name}")
                raise ValueError(f"{name} must be contiguous")
            if tensor.numel() and tensor.data_ptr() % 16:
                raise ValueError(f"SM90 scaled FP8 prefill requires 16-byte aligned {name}")
    else:
        if heads not in (32, 64):
            raise NotImplementedError("SM90 scaled FP8 decode requires n_heads in (32, 64)")
        if qi.data_ptr() % 16 or kbar.data_ptr() % 16 or any(s % 16 for s in qi.stride()[:-1]):
            raise NotImplementedError("SM90 scaled FP8 decode requires 16-byte aligned qi and kbar rows for TMA")

    for name, tensor, shape in (("q_scale", q_scale, qi.shape[:-1]), ("k_scale", k_scale, kbar.shape[:-1])):
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != torch.float32 or tensor.device != qi.device:
            raise ValueError(f"SM90 scaled FP8 requires float32 per-token/head descales: {name} must have shape {tuple(shape)} on qi's device")
        if tensor.numel() and tensor.data_ptr() % 16:
            raise ValueError(f"SM90 {name} must be 16-byte aligned")
        if not tensor.is_contiguous():
            raise ValueError(f"SM90 {name} must be contiguous")
    if packed:
        k_scale = k_scale.view(-1, 1)
    else:
        k_scale = k_scale.unsqueeze(-1)
        if list_per_sequence:
            q_scale = q_scale[:, :1]
    return dict(precision="fp8", q_scale=q_scale, k_scale=k_scale)


def resolve_max_q(cu, total, blocks, ratio, max_q):
    batch = cu.numel() - 1
    if batch < 1:
        raise ValueError("kbar requires B >= 1")
    if max_q is None:
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("CUDA-graph capture requires max_seqlen_q")
        max_q = int((cu[1:] - cu[:-1]).max().item())
    if isinstance(max_q, bool) or not isinstance(max_q, numbers.Integral) or max_q < 0 or max_q // ratio > blocks:
        raise ValueError("max_seqlen_q must be a nonnegative integer covered by kbar at block_size")
    max_q = int(max_q)
    if total > 0 and max_q * batch < total:
        raise ValueError(f"max_seqlen_q = {max_q} cannot cover T = {total} across B = {batch} sequences")
    return max_q


def select(
    q,
    k,
    cu,
    *,
    topk,
    ratio,
    pos,
    max_q,
    scale,
    weights,
    deterministic,
    ids,
    scores,
    cand,
    offsets,
    stream,
    scores_only=False,
):
    import cutlass
    from cuda.bindings import driver as cuda
    from cudnn.deepseek_sparse_attention.indexer_forward._compressed_top_k_sm100 import (
        compress_topk_cand_buffer_size_thd,
    )
    from .kernels.select_sm90 import compile_score, compile_score_wgmma, compile_topk
    from .selection import _padded_cu_seqlens_k

    total, heads, _ = q.shape
    batch, blocks, _ = k.shape
    for name, value in (("cu_seqlens_q", cu), ("q_pos0", pos)):
        if value is not None and not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if weights is not None and weights.dtype == torch.float32 and weights.stride(-1) != 1:
        raise NotImplementedError("FP32 w requires unit last stride")
    with torch.cuda.device(q.device), stream_context(stream, q.device):
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and any(x is None for x in (max_q, cand, offsets, ids, scores)):
            raise ValueError("CUDA-graph capture requires max_seqlen_q, cand_buffer, cand_batch_offsets, block_ids_out and scores_out")
        max_q = resolve_max_q(cu, total, blocks, ratio, max_q)
        cu_k = _padded_cu_seqlens_k(batch, blocks, q.device)
        if offsets is None:
            offsets, size = compress_topk_cand_buffer_size_thd(cu, cu_k, ratio, pos)
        else:
            if offsets.shape != (batch + 1,) or offsets.dtype != torch.int64 or offsets.device != q.device or not offsets.is_contiguous():
                raise ValueError("cand_batch_offsets must be contiguous int64 [B + 1] on qi's device")
            # Avoid reading device-resident offsets back when the caller owns cand_buffer.
            size = cand.numel() if cand is not None else int(offsets[-1].item())
        if cand is None:
            cand = torch.empty(size, dtype=torch.float32, device=q.device)
        if cand.dtype != torch.float32 or cand.device != q.device or not cand.is_contiguous() or cand.data_ptr() % 16:
            raise ValueError("cand_buffer must be contiguous, 16-byte aligned float32 on qi's device")
        if cand.numel() < size:
            raise ValueError("cand_buffer is smaller than the compact candidate layout")
        cand = cand.view(-1)
        outputs = []
        for name, value, dtype in (
            ("block_ids_out", ids, torch.int32),
            ("scores_out", scores, torch.float32),
        ):
            if value is None:
                value = torch.empty((total, topk), dtype=dtype, device=q.device)
            if value.shape != (total, topk) or value.dtype != dtype or value.device != q.device or value.stride(-1) != 1:
                raise ValueError(f"{name} must have shape [T, top_k], dtype {dtype}, unit last stride and qi's device")
            outputs.append(value)
        ids, scores = outputs
        if total:
            dtype = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16, torch.float8_e4m3fn: cutlass.Float8E4M3FN}[q.dtype]
            wdtype = None if weights is None else (cutlass.BFloat16 if weights.dtype == torch.bfloat16 else cutlass.Float32)
            launch_stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
            if _use_wgmma_score(max_q, batch, k):
                compile_score_wgmma(heads, dtype, wdtype, pos is not None, _q_is_16b_aligned(q))(
                    q,
                    k,
                    weights,
                    cu,
                    pos,
                    offsets,
                    cand,
                    float(scale),
                    ratio,
                    max_q,
                    device_info(q.device.index).sm_count,
                    launch_stream,
                )
            else:
                compile_score(heads, dtype, wdtype, pos is not None, k.data_ptr() % 16 == 0)(
                    q,
                    k,
                    weights,
                    cu,
                    pos,
                    offsets,
                    cand,
                    float(scale),
                    ratio,
                    max_q,
                    _score_grid_y(q.device, max_q, heads, batch),
                    launch_stream,
                )
            if scores_only:
                record_streams((q, k, weights, cu, cu_k, pos, offsets, cand, ids, scores), stream, q.device)
                return TupleDict(block_ids=ids, scores=scores)
            compile_topk(topk, ratio, pos is not None, deterministic)(
                cand,
                ids.view(total, 1, topk),
                scores.view(total, 1, topk),
                max_q,
                blocks,
                launch_stream,
                cu,
                cu_k,
                offsets,
                pos,
                None,
                None,
            )
            record_streams((q, k, weights, cu, cu_k, pos, offsets, cand, ids, scores), stream, q.device)
        return TupleDict(block_ids=ids, scores=scores)
