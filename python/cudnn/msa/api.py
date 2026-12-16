# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch API of MiniMax Sparse Attention (MSA), exported as ``cudnn.ops.msa``.

Segments, query positions and block numbering follow the contract in ``cudnn.msa.ops``.
"""

from typing import TYPE_CHECKING

import torch

from cudnn._torch_stream import caller_stream, device_context, stream_context
from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_requirement_error

from .ops import (
    BLOCK_SIZE,
    COMPUTE_CAPABILITIES,
    CUTEDSL_FLOOR,
    TOP_K,
    SparseAttentionMetadata,
    check_indexer_inputs,
    check_output,
    check_sparse_attention_inputs,
    check_top_k_inputs,
    resolve_metadata,
)

if TYPE_CHECKING:
    from cuda.bindings import driver

__all__ = ["indexer_forward", "sparse_attention_forward", "top_k_forward"]


def _check_runtime(op, device):
    """Decline a GPU or CuTe DSL that no MSA kernel supports, before any kernel module is imported."""
    capability = torch.cuda.get_device_capability(device)
    if capability not in COMPUTE_CAPABILITIES:
        supported = ", ".join(f"{major}.{minor}" for major, minor in COMPUTE_CAPABILITIES)
        raise NotImplementedError(f"cudnn.ops.msa.{op} supports compute capability {supported}; {device} is {capability[0]}.{capability[1]}")
    error = cutedsl_requirement_error(f"cudnn.ops.msa.{op}", floor=CUTEDSL_FLOOR)
    if error:
        raise ImportError(error)


def _launch_stream(stream, device):
    """The driver stream a call launches on: ``stream``, or torch's current stream on ``device`` when None.

    Call inside ``stream_context(stream, device)``, which also refuses the per-thread default-stream handle. Reads the
    raw handle: building ``torch.cuda.Stream`` objects would add microseconds to every call.
    """
    from cuda.bindings import driver

    if stream is None:
        return driver.CUstream(caller_stream(device.index))
    return driver.CUstream(stream.cuda_stream if isinstance(stream, torch.cuda.Stream) else int(stream))


def _output(given, shape, dtype, device):
    """``given`` after its checks, or a new buffer allocated on the launch stream (the caller's stream context)."""
    if given is not None:
        return given
    return torch.empty(shape, dtype=dtype, device=device)


def _segments(fragment_indices, cu_seqlens_q, device):
    """``fragment_indices``, or the identity mapping (every segment reads its own keys) when None."""
    if fragment_indices is not None:
        return fragment_indices
    return torch.arange(cu_seqlens_q.numel() - 1, dtype=torch.int32, device=device)


def sparse_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    fragment_indices: torch.Tensor | None = None,
    block_size: int = BLOCK_SIZE,
    softmax_scale: float | None = None,
    metadata: SparseAttentionMetadata | None = None,
    out: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    stream: "driver.CUstream | None" = None,
) -> TupleDict:
    """MSA forward: every query token and KV head attends to the keys of its selected blocks.

    Query ``l`` of a segment with ``q_len`` queries and ``kv_len`` keys sits at position ``pos = kv_len - q_len + l``
    of the segment's key range. Row ``(token, query head h)`` attends, with KV head ``h // G``, to the keys of the
    blocks listed in ``block_ids[h // G, token]`` at positions ``<= pos``.

    Args:
        q: bf16 ``[Tq, Hq, 128]`` queries of all segments, packed, contiguous.
        k: bf16 ``[Tk, Hkv, 128]`` keys of all segments, packed, contiguous. ``G = Hq / Hkv`` is 16.
        v: bf16 ``[Tk, Hkv, 128]`` values, laid out like ``k``.
        block_ids: int32 ``[Hkv, Tq, 16]``: the blocks each KV head and query token attends to, numbered from the
            start of the token's key range. ``-1`` marks an empty slot anywhere in a row; the order within a row is
            free; an id appears at most once per row; a row that is not all ``-1`` holds the token's own block
            ``pos // block_size`` (an all ``-1`` row attends to nothing). Each KV head's ``[Tq, 16]`` rows are dense;
            the KV-head stride is free.
        cu_seqlens_q: int32 ``[B + 1]`` offsets of each segment's queries in ``q``, from 0 to ``Tq``.
        cu_seqlens_k: int32 ``[B + 1]`` offsets of each segment's keys in ``k`` and ``v``.
        fragment_indices: optional int32 ``[B]``. Segment ``b`` reads keys
            ``k[cu_seqlens_k[fragment_indices[b]] : cu_seqlens_k[b + 1]]``, so the context-parallel fragments of a
            document share one copy of its keys by pointing at its first segment: ``fragment_indices[b]`` is ``b``, or
            ``fragment_indices[b - 1]`` for a segment that continues the previous segment's document. Different
            documents' key ranges do not overlap. Default: segment ``b`` reads ``k[cu_seqlens_k[b] :
            cu_seqlens_k[b + 1]]``.
        block_size: keys per block; 128.
        softmax_scale: scale of ``q @ k^T`` before the softmax; default ``128 ** -0.5``.
        metadata: a ``SparseAttentionMetadata`` built from these ``block_ids``, ``cu_seqlens_q``, ``cu_seqlens_k``,
            ``fragment_indices`` (the same tensor objects) and the same ``block_size``; reused
            instead of being rebuilt.
        out: optional contiguous ``[Tq, Hq, 128]`` buffer in ``q``'s dtype to write the output into; it may not share
            memory with an input.
        lse_out: optional contiguous fp32 ``[Tq, Hq]`` buffer to write the LSE into; it may not share memory with an
            input or ``out``.
        stream: the ``CUstream`` to launch on; default torch's current stream on ``q``'s device.

    Returns:
        ``TupleDict`` with, in order:

        - ``out``: ``[Tq, Hq, 128]`` attention output in ``q``'s dtype; 0 for a row without a visible key.
        - ``lse``: fp32 ``[Tq, Hq]`` natural-log softmax normalizer of the scaled scores; ``-inf`` for a row without a
          visible key.
        - ``metadata``: the ``SparseAttentionMetadata`` of this call.

    Raises:
        TypeError, ValueError: a malformed argument, or ``metadata`` built from other arguments.
        NotImplementedError: a configuration no kernel serves (dtype, head dim, ``G``, ``K``, block size, layout, GPU).
        ImportError: an installed CuTe DSL below 4.8.0.

    The call reads no device memory on the host and runs on ``stream``; buffers it allocates are allocated on that
    stream. After the first call compiles its kernel, calls can be captured in a CUDA graph. Device values (offsets,
    ids) are not validated; out-of-range values give undefined results. Outputs are deterministic, and a segment's
    outputs do not depend on the other segments in the pack.
    """
    metadata = resolve_metadata(
        metadata,
        block_ids,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices=fragment_indices,
        block_size=block_size,
    )
    scale = check_sparse_attention_inputs(q, k, v, metadata, softmax_scale)
    device = q.device
    tokens, num_q_heads, head_dim = q.shape
    inputs = (q, k, v, metadata.block_ids, metadata.cu_seqlens_q, metadata.cu_seqlens_k, metadata.fragment_indices)
    out = check_output("out", out, q.shape, q.dtype, device, inputs=inputs)
    lse_out = check_output("lse_out", lse_out, (tokens, num_q_heads), torch.float32, device, inputs=inputs + (out,))
    _check_runtime("sparse_attention_forward", device)
    from cudnn._device import device_info

    from .frost.sm100.attention import kernel as attention_kernel

    with device_context(device), stream_context(stream, device):
        cu_stream = _launch_stream(stream, device)
        out = _output(out, (tokens, num_q_heads, head_dim), q.dtype, device)
        lse = _output(lse_out, (tokens, num_q_heads), torch.float32, device)
        info = device_info(device.index)
        attention_kernel.launch(
            q,
            k,
            v,
            metadata.block_ids,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            _segments(metadata.fragment_indices, metadata.cu_seqlens_q, device),
            scale,
            out,
            lse,
            arch=info.sm_version,
            num_sms=info.sm_count,
            stream=cu_stream,
        )
    return TupleDict(out=out, lse=lse, metadata=metadata)


def indexer_forward(
    qi: torch.Tensor,
    ki: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    fragment_indices: torch.Tensor | None = None,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    softmax_scale: float | None = None,
    block_ids_out: torch.Tensor | None = None,
    lse_out: torch.Tensor | None = None,
    stream: "driver.CUstream | None" = None,
) -> TupleDict:
    """MSA block selection: score key blocks with the index heads and select the top ``top_k`` per query token.

    For query token ``i`` at position ``pos`` (as in ``sparse_attention_forward``) and index head ``r``, key ``j`` of
    the segment's key range scores ``qi[i, r] . ki[j, 0] * softmax_scale`` (fp32) for ``j <= pos``. A block scores the
    maximum over its visible keys. The own block ``pos // block_size`` is always selected; the other ``top_k - 1``
    slots take the highest-scoring earlier blocks, the lower block id first among equal scores. A token with fewer
    than ``top_k`` visible blocks selects all of them.

    Args:
        qi: bf16 ``[Tq, H, 128]`` index queries, contiguous; ``H`` is 1, 2, 4, 8 or 16.
        ki: bf16 ``[Tk, 1, 128]`` index keys, contiguous, shared by the index heads.
        cu_seqlens_q, cu_seqlens_k, fragment_indices: the segments, as in ``sparse_attention_forward``.
        top_k: selected blocks per token and index head; 16.
        block_size: keys per block; 128.
        softmax_scale: scale of the index scores, positive; default ``128 ** -0.5``.
        block_ids_out: optional contiguous int32 ``[H, Tq, top_k]`` buffer to write the selection into.
        lse_out: optional contiguous fp32 ``[Tq, H]`` buffer to write the LSE into.
        stream: the ``CUstream`` to launch on; default torch's current stream on ``qi``'s device.

    The output buffers may not share memory with an input or with each other.

    Returns:
        ``TupleDict`` with, in order:

        - ``block_ids``: int32 ``[H, Tq, top_k]``, the selected block ids in ascending order, then ``-1``. With
          ``H == Hkv`` it is the ``block_ids`` argument of ``sparse_attention_forward``.
        - ``lse``: fp32 ``[Tq, H]`` natural log of the summed ``exp(score)`` over the visible keys of the selected
          blocks; ``-inf`` for a token without a visible key.

    Raises:
        TypeError, ValueError: a malformed argument.
        NotImplementedError: a configuration no kernel serves (dtype, head dim, ``H``, ``top_k``, block size, layout,
            GPU).
        ImportError: an installed CuTe DSL below 4.8.0.

    Inputs and the scaled scores must be finite. Synchronization, CUDA-graph capture and determinism are as in
    ``sparse_attention_forward``.
    """
    scale = check_indexer_inputs(
        qi,
        ki,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        top_k=top_k,
        block_size=block_size,
        softmax_scale=softmax_scale,
    )
    device = qi.device
    tokens, num_heads, _ = qi.shape
    inputs = (qi, ki, cu_seqlens_q, cu_seqlens_k, fragment_indices)
    block_ids_out = check_output("block_ids_out", block_ids_out, (num_heads, tokens, top_k), torch.int32, device, inputs=inputs)
    lse_out = check_output("lse_out", lse_out, (tokens, num_heads), torch.float32, device, inputs=inputs + (block_ids_out,))
    _check_runtime("indexer_forward", device)
    from cudnn._device import device_info

    from .frost.sm100 import indexer

    with device_context(device), stream_context(stream, device):
        info = device_info(device.index)
        cu_stream = _launch_stream(stream, device)
        block_ids = _output(block_ids_out, (num_heads, tokens, top_k), torch.int32, device)
        lse = _output(lse_out, (tokens, num_heads), torch.float32, device)
        indexer.launch(
            qi,
            ki,
            cu_seqlens_q,
            cu_seqlens_k,
            _segments(fragment_indices, cu_seqlens_q, device),
            scale,
            block_ids,
            lse,
            arch=info.sm_version,
            num_sms=info.sm_count,
            stream=cu_stream,
        )
    return TupleDict(block_ids=block_ids, lse=lse)


def top_k_forward(
    block_scores: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    fragment_indices: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    block_ids_out: torch.Tensor | None = None,
    stream: "driver.CUstream | None" = None,
) -> TupleDict:
    """MSA block selection from caller-computed block scores.

    Selects as ``indexer_forward`` does, from ``block_scores[h, i, j]``, the score of block ``j`` for query token
    ``i`` and head ``h``. Scores of blocks past a token's own block are ignored.

    Args:
        block_scores: fp32 ``[H, Tq, N]`` block scores; ``N`` covers every segment's key range,
            ``N >= ceil(max_seqlen_k / block_size)``; the last dim is contiguous.
        cu_seqlens_q, cu_seqlens_k, fragment_indices: the segments, as in ``sparse_attention_forward``.
        max_seqlen_k: optional host int, at least every segment's key-range length; when given, ``N`` is checked
            against it. Without it a too-small ``N`` is not detected and gives undefined results.
        top_k: selected blocks per token and head; 16.
        block_size: keys per block; 128.
        block_ids_out: optional contiguous int32 ``[H, Tq, top_k]`` buffer to write the selection into; it may not
            share memory with an input.
        stream: the ``CUstream`` to launch on; default torch's current stream on ``block_scores``' device.

    Returns:
        ``TupleDict`` with ``block_ids``: int32 ``[H, Tq, top_k]``, the selected block ids in ascending order, then
        ``-1``.

    Raises:
        TypeError, ValueError: a malformed argument.
        NotImplementedError: a configuration no kernel serves (dtype, ``top_k``, block size, layout, GPU).
        ImportError: an installed CuTe DSL below 4.8.0.

    Synchronization, CUDA-graph capture and determinism are as in ``sparse_attention_forward``. A NaN score gives an
    undefined selection.
    """
    check_top_k_inputs(
        block_scores,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        max_seqlen_k=max_seqlen_k,
        top_k=top_k,
        block_size=block_size,
    )
    device = block_scores.device
    heads, tokens, _ = block_scores.shape
    inputs = (block_scores, cu_seqlens_q, cu_seqlens_k, fragment_indices)
    block_ids_out = check_output("block_ids_out", block_ids_out, (heads, tokens, top_k), torch.int32, device, inputs=inputs)
    _check_runtime("top_k_forward", device)
    from cudnn._device import device_info

    from .frost.sm100 import top_k as top_k_kernel

    with device_context(device), stream_context(stream, device):
        cu_stream = _launch_stream(stream, device)
        block_ids = _output(block_ids_out, (heads, tokens, top_k), torch.int32, device)
        top_k_kernel.launch(
            block_scores,
            cu_seqlens_q,
            cu_seqlens_k,
            _segments(fragment_indices, cu_seqlens_q, device),
            block_ids,
            arch=device_info(device.index).sm_version,
            stream=cu_stream,
        )
    return TupleDict(block_ids=block_ids)
