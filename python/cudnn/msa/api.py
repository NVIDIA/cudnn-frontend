# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch API of MiniMax Sparse Attention (MSA), exported as ``cudnn.ops.msa``.

Segments, query positions and block numbering follow the contract in ``cudnn.msa.ops``.
"""

import torch

from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_requirement_error

from .ops import (
    BLOCK_SIZE,
    COMPUTE_CAPABILITIES,
    CUTEDSL_FLOOR,
    TOP_K,
    check_indexer_inputs,
    check_sparse_attention_inputs,
    check_top_k_inputs,
    resolve_metadata,
)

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


def sparse_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    fragment_indices: torch.Tensor | None = None,
    block_size: int = BLOCK_SIZE,
    softmax_scale: float | None = None,
    metadata=None,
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
            free; an id appears at most once per row; the token's own block ``pos // block_size`` must be present.
            Each KV head's ``[Tq, 16]`` rows are dense; the KV-head stride is free.
        cu_seqlens_q: int32 ``[B + 1]`` offsets of each segment's queries in ``q``.
        cu_seqlens_k: int32 ``[B + 1]`` offsets of each segment's keys in ``k`` and ``v``.
        max_seqlen_q: host int, at least every segment's query count.
        max_seqlen_k: host int, at least every segment's key-range length.
        fragment_indices: optional int32 ``[B]``. Segment ``b`` reads keys
            ``k[cu_seqlens_k[fragment_indices[b]] : cu_seqlens_k[b + 1]]``, so the context-parallel fragments of a
            document share one copy of its keys by pointing at its first segment. Default: segment ``b`` reads
            ``k[cu_seqlens_k[b] : cu_seqlens_k[b + 1]]``.
        block_size: keys per block; 128.
        softmax_scale: scale of ``q @ k^T`` before the softmax; default ``128 ** -0.5``.
        metadata: a ``SparseAttentionMetadata`` built from these ``block_ids``, ``cu_seqlens_q``, ``cu_seqlens_k``,
            ``fragment_indices`` (the same tensor objects) and the same ``max_seqlen_*`` and ``block_size``; reused
            instead of being rebuilt.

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

    The call reads no device memory on the host and runs on the current stream of ``q``'s device; after the first
    call compiles its kernel, calls can be captured in a CUDA graph. Device values (offsets, ids) are not validated;
    out-of-range values give undefined results. Outputs are deterministic, and a segment's outputs do not depend on
    the other segments in the pack.
    """
    metadata = resolve_metadata(
        metadata,
        block_ids,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        fragment_indices=fragment_indices,
        block_size=block_size,
    )
    scale = check_sparse_attention_inputs(q, k, v, metadata, softmax_scale)
    _check_runtime("sparse_attention_forward", q.device)
    from cuda.bindings import driver

    from cudnn._device import device_info
    from cudnn.api_base import _raw_stream

    from .frost.sm100.attention import kernel as attention_kernel

    tokens, num_q_heads, head_dim = q.shape
    with torch.cuda.device(q.device):
        stream = driver.CUstream(_raw_stream(torch)(q.device.index))
        out = torch.empty((tokens, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
        lse = torch.empty((tokens, num_q_heads), dtype=torch.float32, device=q.device)
        frag = metadata.fragment_indices
        if frag is None:
            frag = torch.arange(metadata.cu_seqlens_q.numel() - 1, dtype=torch.int32, device=q.device)
        attention_kernel.launch(
            q,
            k,
            v,
            metadata.block_ids,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            frag,
            scale,
            out,
            lse,
            arch=device_info(q.device.index).sm_version,
            stream=stream,
        )
    return TupleDict(out=out, lse=lse, metadata=metadata)


def indexer_forward(
    qi: torch.Tensor,
    ki: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    fragment_indices: torch.Tensor | None = None,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    softmax_scale: float | None = None,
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
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, fragment_indices: the segments, as in
            ``sparse_attention_forward``.
        top_k: selected blocks per token and index head; 16.
        block_size: keys per block; 128.
        softmax_scale: scale of the index scores, positive; default ``128 ** -0.5``.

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

    Inputs must be finite. Synchronization, CUDA-graph capture and determinism are as in ``sparse_attention_forward``.
    """
    scale = check_indexer_inputs(
        qi,
        ki,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        top_k=top_k,
        block_size=block_size,
        softmax_scale=softmax_scale,
    )
    _check_runtime("indexer_forward", qi.device)
    from cuda.bindings import driver

    from cudnn._device import device_info
    from cudnn.api_base import _raw_stream

    from .frost.sm100 import indexer

    tokens, num_heads, _ = qi.shape
    with torch.cuda.device(qi.device):
        info = device_info(qi.device.index)
        stream = driver.CUstream(_raw_stream(torch)(qi.device.index))
        block_ids = torch.empty((num_heads, tokens, top_k), dtype=torch.int32, device=qi.device)
        lse = torch.empty((tokens, num_heads), dtype=torch.float32, device=qi.device)
        if fragment_indices is None:
            fragment_indices = torch.arange(cu_seqlens_q.numel() - 1, dtype=torch.int32, device=qi.device)
        indexer.launch(
            qi,
            ki,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            max_seqlen_k,
            scale,
            block_ids,
            lse,
            arch=info.sm_version,
            num_sms=info.sm_count,
            stream=stream,
        )
    return TupleDict(block_ids=block_ids, lse=lse)


def top_k_forward(
    block_scores: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int,
    fragment_indices: torch.Tensor | None = None,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
) -> TupleDict:
    """MSA block selection from caller-computed block scores.

    Selects as ``indexer_forward`` does, from ``block_scores[h, i, j]``, the score of block ``j`` for query token
    ``i`` and head ``h``. Scores of blocks past a token's own block are ignored.

    Args:
        block_scores: fp32 ``[H, Tq, N]`` block scores with ``N >= ceil(max_seqlen_k / block_size)``; the last dim
            is contiguous.
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, fragment_indices: the segments, as in
            ``sparse_attention_forward``.
        top_k: selected blocks per token and head; 16.
        block_size: keys per block; 128.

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
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        top_k=top_k,
        block_size=block_size,
    )
    _check_runtime("top_k_forward", block_scores.device)
    from cuda.bindings import driver

    from cudnn._device import device_info
    from cudnn.api_base import _raw_stream

    from .frost.sm100 import top_k as top_k_kernel

    heads, tokens, _ = block_scores.shape
    with torch.cuda.device(block_scores.device):
        stream = driver.CUstream(_raw_stream(torch)(block_scores.device.index))
        block_ids = torch.empty((heads, tokens, top_k), dtype=torch.int32, device=block_scores.device)
        if fragment_indices is None:
            fragment_indices = torch.arange(cu_seqlens_q.numel() - 1, dtype=torch.int32, device=block_scores.device)
        top_k_kernel.launch(
            block_scores, cu_seqlens_q, cu_seqlens_k, fragment_indices, block_ids, arch=device_info(block_scores.device.index).sm_version, stream=stream
        )
    return TupleDict(block_ids=block_ids)
