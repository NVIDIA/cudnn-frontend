# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend-independent contract of MiniMax Sparse Attention (MSA).

Tensors are packed (THD) over ``B`` variable-length segments:

- Segment ``b`` owns queries ``q[cu_seqlens_q[b] : cu_seqlens_q[b + 1]]`` and reads keys
  ``k[cu_seqlens_k[fragment_indices[b]] : cu_seqlens_k[b + 1]]``; without ``fragment_indices`` it reads
  ``k[cu_seqlens_k[b] : cu_seqlens_k[b + 1]]``. Context-parallel fragments of one document point ``fragment_indices``
  at the document's first segment, so they share one copy of its keys.
- Queries are bottom-right aligned in their key range: query ``l`` of a segment with ``q_len`` queries and ``kv_len``
  keys sits at position ``pos = kv_len - q_len + l`` and sees keys ``0 .. pos`` of the range. A query with ``pos < 0``
  sees no key.
- Keys form blocks of ``block_size``, numbered from the start of the segment's key range. A query's own block is
  ``pos // block_size``.

The checks read host metadata only (dtype, shape, strides, device). Values inside device tensors (offsets, block ids)
are the caller's contract and are never read on the host.
"""

import math
import numbers
from dataclasses import KW_ONLY, dataclass

import torch

HEAD_DIM = 128
INDEX_HEAD_DIM = 128
BLOCK_SIZE = 128
TOP_K = 16
MAX_TOP_K = 16
DTYPES = (torch.bfloat16,)
# Query heads per KV head that the attention kernel serves; other groups are declined.
GROUP_SIZES = (16,)
INDEX_HEADS = (1, 2, 4, 8, 16)
COMPUTE_CAPABILITIES = ((10, 0), (10, 3))
CUTEDSL_FLOOR = (4, 8, 0)

# Token and head strides of THD tensors are addressed in 16-byte units (TMA).
_ALIGN_BYTES = 16


def _require_tensor(name, value):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _require_cuda(name, tensor):
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got device {tensor.device}")


def _require_device(name, tensor, device):
    if tensor.device != device:
        raise ValueError(f"{name} is on {tensor.device}; expected {device}")


def _require_index(name, value, device, ndim):
    tensor = _require_tensor(name, value)
    if tensor.dtype != torch.int32:
        raise ValueError(f"{name} must be int32, got {tensor.dtype}")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {tuple(tensor.shape)}")
    _require_device(name, tensor, device)
    return tensor


def _host_int(name, value, minimum):
    # numbers.Integral excludes tensors, so a device scalar can never be read here.
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be a Python int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _check_block_size(block_size):
    block_size = _host_int("block_size", block_size, 1)
    if block_size != BLOCK_SIZE:
        raise NotImplementedError(f"block_size={block_size} is not supported; supported: {BLOCK_SIZE}")
    return block_size


def _check_top_k(top_k):
    top_k = _host_int("top_k", top_k, 1)
    if top_k != TOP_K:
        raise NotImplementedError(f"top_k={top_k} is not supported; supported: {TOP_K}")
    return top_k


def _resolve_scale(softmax_scale, head_dim):
    if softmax_scale is None:
        return head_dim**-0.5
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, numbers.Real):
        raise TypeError(f"softmax_scale must be a Python float, got {type(softmax_scale).__name__}")
    scale = float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError(f"softmax_scale must be finite, got {scale}")
    return scale


def _check_ragged(cu_seqlens_q, cu_seqlens_k, fragment_indices, device):
    """Validate the segment descriptors and return the segment count ``B``."""
    for name, value in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        tensor = _require_index(name, value, device, ndim=1)
        if tensor.numel() < 2:
            raise ValueError(f"{name} must hold B + 1 >= 2 offsets, got {tensor.numel()}")
        if tensor.stride(0) != 1:
            raise ValueError(f"{name} must be contiguous, got stride {tensor.stride(0)}")
    if cu_seqlens_k.numel() != cu_seqlens_q.numel():
        raise ValueError(f"cu_seqlens_k has {cu_seqlens_k.numel()} offsets; cu_seqlens_q has {cu_seqlens_q.numel()}")
    batch = cu_seqlens_q.numel() - 1
    if fragment_indices is not None:
        _require_index("fragment_indices", fragment_indices, device, ndim=1)
        if fragment_indices.numel() != batch:
            raise ValueError(f"fragment_indices must have B = {batch} entries, got {fragment_indices.numel()}")
        if batch > 1 and fragment_indices.stride(0) != 1:
            raise ValueError(f"fragment_indices must be contiguous, got stride {fragment_indices.stride(0)}")
    return batch


def _check_thd(name, tensor, device, dtype, head_dim):
    """Check a packed ``[tokens, heads, head_dim]`` operand against its dtype, head dim and native layout."""
    if tensor.ndim != 3:
        raise ValueError(f"{name} must be [tokens, heads, head_dim], got shape {tuple(tensor.shape)}")
    _require_device(name, tensor, device)
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.shape[2] != head_dim:
        raise ValueError(f"{name} has head dim {tensor.shape[2]}; expected {head_dim}")
    token_stride, head_stride, dim_stride = tensor.stride()
    element_size = tensor.element_size()
    native = (
        dim_stride == 1
        and all(stride > 0 and (stride * element_size) % _ALIGN_BYTES == 0 for stride in (token_stride, head_stride))
        and tensor.data_ptr() % _ALIGN_BYTES == 0
    )
    if not native:
        raise NotImplementedError(
            f"{name} strides {tensor.stride()} are not supported: the head dim must be contiguous, the token and head "
            f"strides positive multiples of {_ALIGN_BYTES} bytes and the base address {_ALIGN_BYTES}-byte aligned"
        )


def _check_dense(name, tensor):
    """The kernels read ``[tokens * heads, 128]`` rows: every dim must be packed, not only the head dim."""
    if not tensor.is_contiguous():
        raise NotImplementedError(f"{name} strides {tensor.stride()} are not supported: {name} must be contiguous")


def _check_primary(name, value, head_dim):
    """Check the operand that fixes the device and dtype of a call, and return its ``(device, dtype)``."""
    tensor = _require_tensor(name, value)
    _require_cuda(name, tensor)
    if tensor.ndim != 3:
        raise ValueError(f"{name} must be [tokens, heads, head_dim], got shape {tuple(tensor.shape)}")
    if tensor.dtype not in DTYPES:
        raise NotImplementedError(f"{name} dtype {tensor.dtype} is not supported; supported: {', '.join(map(str, DTYPES))}")
    if tensor.shape[2] != head_dim:
        raise NotImplementedError(f"{name} head dim {tensor.shape[2]} is not supported; supported: {head_dim}")
    return tensor.device, tensor.dtype


@dataclass(frozen=True, eq=False)
class SparseAttentionMetadata:
    """The block selection of a ``cudnn.ops.msa.sparse_attention_forward`` call.

    ``sparse_attention_forward`` returns it. It can also be built ahead of the call; passing it back as ``metadata=``
    together with the very tensors it was built from skips rebuilding. It holds the tensors by reference: do not
    modify them while the metadata is in use.

    Args:
        block_ids: int32 ``[Hkv, Tq, K]`` selected blocks per KV head and query token, ``K <= 16``; the last dim is
            contiguous (see ``sparse_attention_forward``).
        cu_seqlens_q: int32 ``[B + 1]`` offsets of each segment's queries.
        cu_seqlens_k: int32 ``[B + 1]`` offsets of each segment's keys.
        max_seqlen_q: host int, at least every segment's query count.
        max_seqlen_k: host int, at least every segment's key-range length
            ``cu_seqlens_k[b + 1] - cu_seqlens_k[fragment_indices[b]]``.
        fragment_indices: optional int32 ``[B]``; segment ``b`` reads keys from ``cu_seqlens_k[fragment_indices[b]]``.
        block_size: keys per block; 128.

    Raises:
        TypeError, ValueError: a malformed argument.
        NotImplementedError: ``K`` above 16, a non-contiguous last dim of ``block_ids``, or another block size.
    """

    block_ids: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    _: KW_ONLY
    max_seqlen_q: int
    max_seqlen_k: int
    fragment_indices: torch.Tensor | None = None
    block_size: int = BLOCK_SIZE

    def __post_init__(self):
        block_ids = _require_tensor("block_ids", self.block_ids)
        _require_cuda("block_ids", block_ids)
        _require_index("block_ids", block_ids, block_ids.device, ndim=3)
        top_k = block_ids.shape[2]
        if top_k < 1:
            raise ValueError(f"block_ids must have K >= 1 slots, got shape {tuple(block_ids.shape)}")
        if top_k > MAX_TOP_K:
            raise NotImplementedError(f"block_ids with K = {top_k} slots is not supported; supported: K <= {MAX_TOP_K}")
        if top_k > 1 and block_ids.stride(2) != 1:
            raise NotImplementedError(f"block_ids strides {block_ids.stride()} are not supported: the last dim must be contiguous")
        _check_ragged(self.cu_seqlens_q, self.cu_seqlens_k, self.fragment_indices, block_ids.device)
        object.__setattr__(self, "max_seqlen_q", _host_int("max_seqlen_q", self.max_seqlen_q, 0))
        object.__setattr__(self, "max_seqlen_k", _host_int("max_seqlen_k", self.max_seqlen_k, 0))
        object.__setattr__(self, "block_size", _check_block_size(self.block_size))

    @property
    def top_k(self) -> int:
        """Slots per row of ``block_ids``."""
        return self.block_ids.shape[2]


def resolve_metadata(metadata, block_ids, cu_seqlens_q, cu_seqlens_k, *, max_seqlen_q, max_seqlen_k, fragment_indices, block_size):
    """Build the metadata of a forward call, or check that a passed one was built from the same arguments."""
    if metadata is None:
        return SparseAttentionMetadata(
            block_ids,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            fragment_indices=fragment_indices,
            block_size=block_size,
        )
    if not isinstance(metadata, SparseAttentionMetadata):
        raise TypeError(f"metadata must be a SparseAttentionMetadata, got {type(metadata).__name__}")
    mismatched = [
        name
        for name, built, passed in (
            ("block_ids", metadata.block_ids, block_ids),
            ("cu_seqlens_q", metadata.cu_seqlens_q, cu_seqlens_q),
            ("cu_seqlens_k", metadata.cu_seqlens_k, cu_seqlens_k),
            ("fragment_indices", metadata.fragment_indices, fragment_indices),
        )
        if built is not passed
    ]
    mismatched += [
        name
        for name, built, passed in (
            ("max_seqlen_q", metadata.max_seqlen_q, _host_int("max_seqlen_q", max_seqlen_q, 0)),
            ("max_seqlen_k", metadata.max_seqlen_k, _host_int("max_seqlen_k", max_seqlen_k, 0)),
            ("block_size", metadata.block_size, _host_int("block_size", block_size, 1)),
        )
        if built != passed
    ]
    if mismatched:
        raise ValueError(f"metadata was built from other arguments: {', '.join(mismatched)}")
    return metadata


def check_sparse_attention_inputs(q, k, v, metadata, softmax_scale):
    """Check the operands of ``sparse_attention_forward`` against its metadata; return the resolved softmax scale."""
    device, dtype = _check_primary("q", q, HEAD_DIM)
    _check_thd("q", q, device, dtype, HEAD_DIM)
    for name, value in (("k", k), ("v", v)):
        _check_thd(name, _require_tensor(name, value), device, dtype, HEAD_DIM)
    if k.shape != v.shape:
        raise ValueError(f"k and v must have the same shape, got {tuple(k.shape)} and {tuple(v.shape)}")
    num_q_tokens, num_q_heads, num_kv_heads = q.shape[0], q.shape[1], k.shape[1]
    if num_kv_heads < 1 or num_q_heads % num_kv_heads:
        raise ValueError(f"q heads ({num_q_heads}) must be a multiple of k/v heads ({num_kv_heads})")
    group = num_q_heads // num_kv_heads
    if group not in GROUP_SIZES:
        raise NotImplementedError(f"q heads / k/v heads = {group} is not supported; supported: {GROUP_SIZES}")
    _require_device("block_ids", metadata.block_ids, device)
    if tuple(metadata.block_ids.shape[:2]) != (num_kv_heads, num_q_tokens):
        raise ValueError(f"block_ids must be [Hkv, Tq, K] = [{num_kv_heads}, {num_q_tokens}, K], got {tuple(metadata.block_ids.shape)}")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        _check_dense(name, tensor)
    if metadata.top_k != TOP_K:
        raise NotImplementedError(f"block_ids with K = {metadata.top_k} slots is not supported; supported: K = {TOP_K}")
    if num_q_tokens > 1 and metadata.block_ids.stride(1) != TOP_K:
        raise NotImplementedError(f"block_ids strides {metadata.block_ids.stride()} are not supported: each KV head's [Tq, {TOP_K}] rows must be dense")
    return _resolve_scale(softmax_scale, HEAD_DIM)


# The indexer indexes per-(token, head) pair statistics, 2 x 16 per row, with Int32.
_INDEXER_MAX_ROWS = 2**31 // (2 * TOP_K)


def check_indexer_inputs(qi, ki, cu_seqlens_q, cu_seqlens_k, fragment_indices, *, max_seqlen_q, max_seqlen_k, top_k, block_size, softmax_scale):
    """Check the arguments of ``indexer_forward``; return the resolved softmax scale."""
    device, dtype = _check_primary("qi", qi, INDEX_HEAD_DIM)
    _check_thd("qi", qi, device, dtype, INDEX_HEAD_DIM)
    if qi.shape[1] not in INDEX_HEADS:
        raise NotImplementedError(f"qi with {qi.shape[1]} index heads is not supported; supported: {INDEX_HEADS}")
    _check_thd("ki", _require_tensor("ki", ki), device, dtype, INDEX_HEAD_DIM)
    if ki.shape[1] != 1:
        raise NotImplementedError(f"ki with {ki.shape[1]} heads is not supported; the index keys have one head")
    _check_dense("qi", qi)
    _check_dense("ki", ki)
    if qi.shape[0] * qi.shape[1] >= _INDEXER_MAX_ROWS:
        raise NotImplementedError(f"qi with {qi.shape[0]} tokens x {qi.shape[1]} heads is not supported; supported: fewer than {_INDEXER_MAX_ROWS} rows")
    _check_ragged(cu_seqlens_q, cu_seqlens_k, fragment_indices, device)
    _host_int("max_seqlen_q", max_seqlen_q, 0)
    _host_int("max_seqlen_k", max_seqlen_k, 0)
    _check_top_k(top_k)
    _check_block_size(block_size)
    scale = _resolve_scale(softmax_scale, INDEX_HEAD_DIM)
    if scale <= 0:
        raise ValueError(f"softmax_scale must be positive for the indexer, got {scale}")
    return scale


def check_top_k_inputs(block_scores, cu_seqlens_q, cu_seqlens_k, fragment_indices, *, max_seqlen_q, max_seqlen_k, top_k, block_size):
    """Check the arguments of ``top_k_forward``."""
    scores = _require_tensor("block_scores", block_scores)
    _require_cuda("block_scores", scores)
    if scores.ndim != 3:
        raise ValueError(f"block_scores must be [H, Tq, N], got shape {tuple(scores.shape)}")
    if scores.dtype != torch.float32:
        raise NotImplementedError(f"block_scores dtype {scores.dtype} is not supported; supported: torch.float32")
    _check_ragged(cu_seqlens_q, cu_seqlens_k, fragment_indices, scores.device)
    _host_int("max_seqlen_q", max_seqlen_q, 0)
    max_seqlen_k = _host_int("max_seqlen_k", max_seqlen_k, 0)
    _check_top_k(top_k)
    block_size = _check_block_size(block_size)
    num_blocks = -(-max_seqlen_k // block_size)
    if scores.shape[2] < num_blocks:
        raise ValueError(f"block_scores must have N >= ceil(max_seqlen_k / block_size) = {num_blocks} blocks, got {scores.shape[2]}")
    if scores.shape[2] > 1 and scores.stride(2) != 1:
        raise NotImplementedError(f"block_scores strides {scores.stride()} are not supported: the last dim must be contiguous")
