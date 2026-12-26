# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch training API for simplified sparse attention."""

from contextlib import nullcontext

import torch

from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_requirement_error

from .cutedsl.backend import RowMetadata as SimplifiedSparseAttentionMetadata
from .cutedsl.phase1 import dense_indexer_kl_forward

__all__ = [
    "SimplifiedSparseAttentionMetadata",
    "dense_indexer_kl_forward",
    "simplified_sparse_attention_forward",
    "simplified_sparse_attention_reserve",
    "simplified_sparse_attention_selected_forward",
]


def _check_runtime(*, allow_capture=False):
    error = cutedsl_requirement_error("simplified_sparse_attention", floor=(4, 8, 0))
    if error:
        raise ImportError(error)
    if not allow_capture and torch.cuda.is_current_stream_capturing():
        raise NotImplementedError("simplified_sparse_attention_forward does not support external CUDA graph capture.")


def simplified_sparse_attention_forward(query, key, value, q_idx, k_idx, metadata, topk, *, loss_coeff=0.1, kv_ready_event=None):
    """Return BF16 ``output`` and FP32 ``indexer_loss``, with PyTorch autograd.

    Q is [Tq, Hq, 256], K/V are [Tk, 1, 256], and indexer Q/K are
    [Tq, 128]/[Tk, 128]. All inputs are BF16 on SM100, SM103 or SM107.
    Hq is 16, 32, or 96; topk is 512, 1024, or 2048. Metadata supplies
    per-query key bounds, valid rows, and the global loss denominator.
    The loss already includes ``loss_coeff`` and that denominator.

    The call allocates outputs and scratch on the input device's current
    stream. It does not support external CUDA graph capture or guarantee
    bitwise determinism. K/V may be produced on another stream: record
    ``kv_ready_event`` after production and retain their storage until both
    streams finish. Q, indexer inputs, and metadata must already be ready.
    """
    from .cutedsl.backend import sparse_attention

    with torch.cuda.device(query.device) if query.is_cuda else nullcontext():
        _check_runtime()
        output, loss = sparse_attention(query, key, value, q_idx, k_idx, metadata, topk, loss_coeff=loss_coeff, kv_ready_event=kv_ready_event)
    return TupleDict(output=output, indexer_loss=loss)


_selected_runtime_checked = False


def simplified_sparse_attention_selected_forward(query, key, value, indices, lengths, *, out=None, lse=None):
    """Return BF16 ``output`` and FP32 natural-log ``lse`` of attention over selected keys.

    Q is [R, Hq, 256]; K/V are [Tk, 1, 256] token rows with any token stride
    that is a multiple of 8 elements (a flattened paged cache works without a
    copy). ``indices`` is int32 [R, topk] of key rows and ``lengths`` int32 [R]
    the number of leading index slots each row attends to, in [1, topk]. Every
    index slot, used or not, must name a key row in [0, Tk). Hq is 16, 32, or
    96; topk is 512, 1024, or 2048; SM100, SM103 or SM107.

    Each row's output and LSE are bitwise independent of the other rows in the
    call (batch composition, order, and count). There is no indexer and no
    autograd. ``out`` and ``lse`` must not overlap any input. The call launches
    on the current stream and can be captured in a CUDA graph after a first
    eager call with the same Hq and topk on the same device.
    """
    from .cutedsl.backend import selected_forward

    global _selected_runtime_checked
    if not _selected_runtime_checked:
        _check_runtime(allow_capture=True)
        _selected_runtime_checked = True
    if query.is_cuda and query.device.index != torch.cuda.current_device():
        with torch.cuda.device(query.device):
            output, lse = selected_forward(query, key, value, indices, lengths, out=out, lse=lse)
    else:
        output, lse = selected_forward(query, key, value, indices, lengths, out=out, lse=lse)
    return TupleDict(output=output, lse=lse)


def simplified_sparse_attention_reserve(max_query_len, max_key_len, topk):
    """Warm filtered-indexer storage on the current device and stream.

    Call before training with the largest rectangular query/key extents.
    Calls within these extents reuse the reserved repair graph and storage.
    This does not enable external CUDA graph capture.
    """
    from .cutedsl.backend import reserve_indexer

    _check_runtime()
    reserve_indexer(max_query_len, max_key_len, topk)
