# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JAX ops for the DSv4 indexer, top-k and sparse attention (``cudnn.ops.dsa``)."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

requirement_error = cutedsl_requirement_error("DSA JAX ops")
if requirement_error:
    raise ImportError(requirement_error)

import cutlass
import cutlass.cute as cute

from cudnn._jax import call, neg_inf_init, zeros_init
from cudnn.tensor_adapter import get_compute_capability
from .score_recompute.indexer_score_unified_sm100 import IndexerScoreUnifiedSm100
from .sparse_attention_forward.dsa_fwd_sm100_head64 import SparseAttentionForwardSm100Head64
from .sparse_attention_backward.dsa_bwd_sm100 import FlashAttentionDSABackwardSm100
from .indexer_backward.dense_indexer_backward_sm100 import DenseIndexerBackward2QGemmSm100, ScoreGradDense
from .indexer_backward.indexer_backward_sm100 import IndexerBackwardSm100, ScoreGradSm100
from .indexer_top_k.indexer_top_k_decode_varlen import IndexerTopKKernelVarlenDecode, _bucket_num_cols

_indexer_kernels: dict[tuple, Any] = {}
_sparse_fwd_kernels: dict[tuple, Any] = {}
_sparse_bwd_kernels: dict[tuple, Any] = {}
_dense_indexer_bwd_kernels: dict[tuple, Any] = {}
_indexer_top_k_kernels: dict[tuple, Any] = {}
_sparse_indexer_bwd_kernels: dict[tuple, Any] = {}


def check_sm100():
    major, minor = get_compute_capability()
    if major != 10:
        raise RuntimeError(f"DSA JAX ops require an SM100-family GPU, but found SM{major}{minor}")
    arch_error = cutedsl_arch_requirement_error((major, minor))
    if arch_error:
        raise RuntimeError(arch_error)


@cute.jit
def _indexer_adapter(stream, q, k, weights, *buffers, kernel, is_varlen, sm_scale, seqlen_q, seqlen_k):
    # The bridge passes arrays only, so BSHD calls have no sequence-prefix operands.
    if cutlass.const_expr(is_varlen):
        cu_q, cu_k, scores, denom = buffers
    else:
        scores, denom = buffers
        cu_q, cu_k = None, None
    kernel(
        q,
        k,
        weights,
        scores,
        denom,
        cutlass.Float32(sm_scale),
        cutlass.Int32(seqlen_q),
        cutlass.Int32(seqlen_k),
        cu_q,
        cu_k,
        None,
        stream,
    )


def indexer_forward_jax(
    q: Any,
    k: Any,
    weights: Any,
    *,
    ratio: int = 4,
    sm_scale: float = 1.0,
    return_lse: bool = False,
    cu_seqlens_q: Any = None,
    cu_seqlens_k: Any = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> Any:
    """Compute dense ratio-causal DSv4 indexer scores using CuTeDSL, for BSHD or packed THD inputs.

    BSHD: ``q (B, S_q, 64, 128)``, ``k (B, S_k, 1, 128)``, ``weights (B, S_q, 64)``; returns ``(B, S_q, S_k)`` scores.

    THD: ``q (T_q, 64, 128)``, ``k (T_k, 1, 128)``, ``weights (T_q, 64)``, matching int32 ``cu_seqlens_q`` /
    ``cu_seqlens_k`` prefixes and static ``max_seqlen_q`` / ``max_seqlen_k``. Each sequence's positions start at
    zero, and ``max_seqlen_k`` must cover ``ceil(max_seqlen_q / ratio)``. Returns ``(T_q, ceil4(max_seqlen_k))``
    scores indexed by sequence-local key position. Rows past ``cu_seqlens_q[-1]`` are not written.

    Invalid entries are ``-inf``. With ``return_lse=True`` returns ``(scores, lse)`` where ``lse`` (``(B, S_q)`` or
    ``(T_q,)``) is the FP32 log-sum-exp of each row's causally valid scores (``-inf`` for rows without a valid
    block), as consumed by :func:`dense_indexer_backward_jax`.
    """
    check_sm100()
    if q.ndim not in (3, 4):
        raise ValueError("q must use the BSHD or THD layout")
    is_varlen = q.ndim == 3
    heads, head_dim = q.shape[-2:]
    if head_dim != 128 or heads != 64 or ratio != 4:
        raise ValueError("DSv4 JAX indexer requires H=64, D=128, ratio=4")
    if q.dtype != jnp.bfloat16 or k.dtype != jnp.bfloat16 or weights.dtype != jnp.bfloat16:
        raise TypeError("q, k, and weights must be bfloat16")
    if is_varlen:
        if k.ndim != 3 or k.shape[1:] != (1, head_dim) or weights.shape != q.shape[:2]:
            raise ValueError(f"THD k/weights must have shapes (T_k, 1, {head_dim}) / {q.shape[:2]}, got {k.shape} / {weights.shape}")
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError("THD requires cu_seqlens_q and cu_seqlens_k")
        if cu_seqlens_q.ndim != 1 or cu_seqlens_q.size < 2 or cu_seqlens_k.shape != cu_seqlens_q.shape:
            raise ValueError("cu_seqlens_q and cu_seqlens_k must be matching 1-D arrays of at least two prefixes")
        if cu_seqlens_q.dtype != jnp.int32 or cu_seqlens_k.dtype != jnp.int32:
            raise TypeError("cu_seqlens_q and cu_seqlens_k must be int32")
        if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in (max_seqlen_q, max_seqlen_k)):
            raise ValueError("THD requires positive static int max_seqlen_q and max_seqlen_k")
        if max_seqlen_k < -(-max_seqlen_q // ratio):
            raise ValueError("max_seqlen_k must cover ceil(max_seqlen_q / ratio)")
        if q.shape[0] == 0 or k.shape[0] == 0:
            raise ValueError("THD requires nonempty q and k")
        seqlen_q, seqlen_k = max_seqlen_q, -(-max_seqlen_k // 4) * 4
        score_shape, lse_shape = (q.shape[0], seqlen_k), (q.shape[0],)
        operands = (q, k, weights, cu_seqlens_q, cu_seqlens_k)
    else:
        if any(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)):
            raise ValueError("cu_seqlens_* and max_seqlen_* are only accepted for THD inputs")
        batch, seqlen_q = q.shape[:2]
        if k.ndim != 4 or k.shape[0] != batch or k.shape[2:] != (1, head_dim):
            raise ValueError(f"k must have shape ({batch}, S_k, 1, {head_dim}), got {k.shape}")
        if weights.shape != (batch, seqlen_q, heads):
            raise ValueError(f"weights must have shape {(batch, seqlen_q, heads)}, got {weights.shape}")
        seqlen_k = k.shape[1]
        if seqlen_k % 4:
            raise ValueError("indexer K length must be a multiple of four for FP32 TMA stores")
        score_shape, lse_shape = (batch, seqlen_q, seqlen_k), (batch, seqlen_q)
        operands = (q, k, weights)

    key = (head_dim, heads, ratio, bool(return_lse), is_varlen)
    kernel = _indexer_kernels.get(key)
    if kernel is None:
        kernel = IndexerScoreUnifiedSm100(
            head_dim=head_dim,
            qhead_per_kvhead=heads,
            m_block_size=128,
            n_block_size=128,
            k_block_size=64,
            ratio=ratio,
            is_varlen=is_varlen,
            compute_lse=bool(return_lse),
            is_compressed_logits=False,
        )
        _indexer_kernels[key] = kernel

    scores, lse = call(
        _indexer_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(score_shape, jnp.float32),
            jax.ShapeDtypeStruct(lse_shape, jnp.float32),
        ),
        initialized_outputs={0: neg_inf_init, 1: zeros_init},
        kernel=kernel,
        is_varlen=is_varlen,
        sm_scale=float(sm_scale),
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
    )(*operands)
    return (scores, lse) if return_lse else scores


@cute.jit
def _sparse_fwd_adapter(stream, q, kv, indices, topk_length, attn_sink, out, max_logits, lse, lse_indexer, *, kernel, softmax_scale):
    kernel(
        q,
        kv,
        indices,
        out,
        max_logits,
        lse,
        lse_indexer,
        attn_sink,
        topk_length,
        cutlass.Float32(softmax_scale),
        stream,
    )


def sparse_attention_forward_jax(
    q: Any,
    kv: Any,
    topk_indices: Any,
    topk_length: Any,
    attn_sink: Any,
    *,
    softmax_scale: float | None = None,
    indexer_topk: int = 512,
) -> tuple[Any, Any, Any, Any]:
    """Run DSv4 sparse attention forward on flat global index lists."""
    check_sm100()
    if q.ndim != 3 or q.shape[1:] != (64, 512) or q.dtype != jnp.bfloat16:
        raise ValueError("q must have shape (Tq, 64, 512) and dtype bfloat16")
    if kv.ndim != 2 or kv.shape[1] != 512 or kv.dtype != q.dtype:
        raise ValueError("kv must have shape (Tkv, 512) with q's dtype")
    if topk_indices.ndim != 2 or topk_indices.shape[0] != q.shape[0] or topk_indices.dtype != jnp.int32:
        raise ValueError("topk_indices must be (Tq, K) int32")
    if topk_indices.shape[1] % 64:
        raise ValueError("physical sparse-attention K must be a multiple of 64")
    if topk_length.shape != (q.shape[0],) or topk_length.dtype != jnp.int32:
        raise ValueError("topk_length must be (Tq,) int32")
    if attn_sink.shape != (64,) or attn_sink.dtype != jnp.float32:
        raise ValueError("attn_sink must be (64,) float32")
    # indexer_topk=0 disables the indexer-prefix LSE (e.g. HCA, whose index list is
    # a fixed local window plus causal compressed blocks); lse_indexer is then unwritten.
    if indexer_topk not in (0, 512, 1024, 2048) or indexer_topk > topk_indices.shape[1]:
        raise ValueError("indexer_topk must be 0 or a supported prefix no wider than K")

    kernel_key = (512, int(indexer_topk))
    kernel = _sparse_fwd_kernels.get(kernel_key)
    if kernel is None:
        kernel = SparseAttentionForwardSm100Head64(head_dim=512, indexer_topk=indexer_topk)
        _sparse_fwd_kernels[kernel_key] = kernel
    scale = 1.0 / math.sqrt(512) if softmax_scale is None else float(softmax_scale)
    tq = q.shape[0]
    return call(
        _sparse_fwd_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((tq, 64, 512), q.dtype),
            jax.ShapeDtypeStruct((tq, 64), jnp.float32),
            jax.ShapeDtypeStruct((tq, 64), jnp.float32),
            jax.ShapeDtypeStruct((tq, 64), jnp.float32),
        ),
        kernel=kernel,
        softmax_scale=scale,
    )(q, kv, topk_indices, topk_length, attn_sink)


@cute.jit
def _sparse_bwd_adapter(
    stream,
    q,
    kv,
    out,
    dout,
    lse,
    attn_sink,
    indices,
    topk_length,
    dq,
    dkv,
    dsink,
    workspace_lse_odo,
    workspace_dkv,
    *,
    kernel,
    softmax_scale,
    total_q,
    total_kv,
):
    problem_shape = (
        cutlass.Int32(total_q),
        cutlass.Int32(total_kv),
        cutlass.Int32(512),
        (cutlass.Int32(64), cutlass.Int32(1)),
    )
    kernel(
        problem_shape,
        q,
        kv,
        out,
        dout,
        lse,
        attn_sink,
        indices,
        topk_length,
        dq,
        dkv,
        dsink,
        workspace_lse_odo,
        workspace_dkv,
        cutlass.Float32(softmax_scale),
        stream,
    )


def sparse_attention_backward_jax(
    q: Any,
    kv: Any,
    out: Any,
    dout: Any,
    lse: Any,
    attn_sink: Any,
    topk_indices: Any,
    topk_length: Any,
    *,
    softmax_scale: float | None = None,
) -> tuple[Any, Any, Any]:
    """Explicit JAX custom call for the generic H64/D512 sparse backward."""
    check_sm100()
    if q.shape[1:] != (64, 512) or q.dtype != jnp.bfloat16:
        raise ValueError("q must be (Tq, 64, 512) bfloat16")
    if kv.ndim != 2 or kv.shape[1] != 512 or kv.dtype != q.dtype:
        raise ValueError("kv must be (Tkv, 512) bfloat16")
    if out.shape != q.shape or dout.shape != q.shape or out.dtype != q.dtype or dout.dtype != q.dtype:
        raise ValueError("out and dout must match q")
    if lse.shape != q.shape[:2] or lse.dtype != jnp.float32:
        raise ValueError("lse must be (Tq, 64) float32")
    if attn_sink.shape != (64,) or attn_sink.dtype != jnp.float32:
        raise ValueError("attn_sink must be (64,) float32")
    if topk_indices.ndim != 2 or topk_indices.shape[0] != q.shape[0] or topk_indices.dtype != jnp.int32:
        raise ValueError("topk_indices must be (Tq, K) int32")
    if topk_length.shape != (q.shape[0],) or topk_length.dtype != jnp.int32:
        raise ValueError("topk_length must be (Tq,) int32")

    total_q, total_kv, max_topk = q.shape[0], kv.shape[0], topk_indices.shape[1]
    key = (max_topk,)
    kernel = _sparse_bwd_kernels.get(key)
    if kernel is None:
        kernel = FlashAttentionDSABackwardSm100(
            element_dtype=cutlass.BFloat16,
            head_dim=512,
            head_dim_v=512,
            block_tile=64,
            max_topk=max_topk,
        )
        _sparse_bwd_kernels[key] = kernel
    workspace_lse_shape = FlashAttentionDSABackwardSm100._get_workspace_size_LSE_OdO(total_q, 512, 64, 1, cutlass.Float32)
    workspace_dkv_shape = FlashAttentionDSABackwardSm100._get_workspace_size_dKV(total_kv, 512, 1, cutlass.Float32)
    # Outputs 1-4 (dKV, dsink, workspaces) are accumulated into; dQ (0) is fully written unless the kernel reduces into it.
    initialized_outputs = {i: zeros_init for i in range(0 if kernel.reduce_dq else 1, 5)}
    scale = 1.0 / math.sqrt(512) if softmax_scale is None else float(softmax_scale)
    results = call(
        _sparse_bwd_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(kv.shape, kv.dtype),
            jax.ShapeDtypeStruct((64,), jnp.float32),
            jax.ShapeDtypeStruct(workspace_lse_shape, jnp.uint8),
            jax.ShapeDtypeStruct(workspace_dkv_shape, jnp.uint8),
        ),
        initialized_outputs=initialized_outputs,
        kernel=kernel,
        softmax_scale=scale,
        total_q=total_q,
        total_kv=total_kv,
    )(q, kv, out, dout, lse, attn_sink, topk_indices, topk_length)
    return results[:3]


@cute.jit
def _dense_indexer_bwd_adapter(
    stream,
    q,
    weights,
    k,
    attn_score,
    attn_l1norm,
    index_score,
    index_lse,
    grad_loss,
    d_q,
    d_weights,
    d_k,
    *,
    score_grad,
    gemm,
    grad_scale,
    sm_scale,
    seqlen_q,
    seqlen_k,
):
    # Kernel 1 turns (index_score, attn_score) into the score gradient *in place* in index_score.
    score_grad(
        index_score,
        attn_score,
        index_lse,
        attn_l1norm,
        None,
        None,
        None,
        grad_loss,
        cutlass.Float32(grad_scale),
        cutlass.Int32(seqlen_q),
        cutlass.Int32(seqlen_k),
        stream,
    )
    # Kernel 2 consumes that gradient and reduce-adds dK (FP32, zero-initialized) across Q tokens.
    gemm(
        q,
        weights,
        k,
        d_q,
        d_weights,
        d_k,
        index_score,
        None,
        None,
        None,
        cutlass.Float32(sm_scale),
        cutlass.Int32(seqlen_q),
        cutlass.Int32(seqlen_k),
        stream,
    )


def dense_indexer_backward_jax(
    q: Any,
    k: Any,
    weights: Any,
    attn_score: Any,
    attn_l1norm: Any,
    index_score: Any,
    index_lse: Any,
    grad_loss: Any,
    *,
    ratio: int = 4,
    sm_scale: float = 1.0,
) -> tuple[Any, Any, Any]:
    """Dense full-KV indexer backward for the DSv4 KL indexer loss using CuTeDSL.

    Computes ``d_q``, ``d_weights`` and ``d_k`` of ``KL(target || softmax(index_score))`` where
    ``target = attn_score / attn_l1norm`` and ``index_score``/``index_lse`` come from
    ``indexer_forward_jax(..., return_lse=True)``. Scores are masked by the ratio-causal rule
    ``block < (query + 1) // ratio``. The per-token KL gradient is scaled by
    ``grad_loss / (B * S_q)``, so a mean-over-tokens loss uses ``grad_loss`` equal to its cotangent.

    ``attn_score`` is read-only here. ``index_score`` is consumed as scratch by the kernel, so XLA
    copies it unless the caller donates it. ``d_k`` is returned in FP32 (the kernel reduce-adds
    into it); ``d_q`` and ``d_weights`` are BF16.
    """
    check_sm100()
    if q.ndim != 4 or k.ndim != 4 or weights.ndim != 3:
        raise ValueError("q/k/weights must use BSHD/BSHD/BSH layouts")
    batch, seqlen_q, heads, head_dim = q.shape
    if k.shape[0] != batch or k.shape[2:] != (1, head_dim):
        raise ValueError(f"k must have shape ({batch}, S_k, 1, {head_dim}), got {k.shape}")
    seqlen_k = k.shape[1]
    if weights.shape != (batch, seqlen_q, heads):
        raise ValueError(f"weights must have shape {(batch, seqlen_q, heads)}, got {weights.shape}")
    if q.dtype != jnp.bfloat16 or k.dtype != jnp.bfloat16 or weights.dtype != jnp.bfloat16:
        raise TypeError("q, k, and weights must be bfloat16")
    if head_dim != 128 or heads != 64 or ratio != 4:
        raise ValueError("DSv4 JAX dense indexer backward requires H=64, D=128, ratio=4")
    score_shape = (batch, seqlen_q, seqlen_k)
    if attn_score.shape != score_shape or index_score.shape != score_shape:
        raise ValueError(f"attn_score/index_score must have shape {score_shape}")
    if attn_l1norm.shape != (batch, seqlen_q) or index_lse.shape != (batch, seqlen_q):
        raise ValueError(f"attn_l1norm/index_lse must have shape {(batch, seqlen_q)}")
    for name, tensor in (("attn_score", attn_score), ("attn_l1norm", attn_l1norm), ("index_score", index_score), ("index_lse", index_lse)):
        if tensor.dtype != jnp.float32:
            raise TypeError(f"{name} must be float32")
    if grad_loss.size != 1 or grad_loss.dtype != jnp.float32:
        raise ValueError("grad_loss must be a single float32 element")
    if seqlen_k % 4:
        raise ValueError("indexer K length must be a multiple of four for FP32 TMA stores")

    key = (head_dim, heads, ratio)
    kernels = _dense_indexer_bwd_kernels.get(key)
    if kernels is None:
        kernels = (
            ScoreGradDense(ratio=ratio, block_I=128),
            DenseIndexerBackward2QGemmSm100(head_dim=head_dim, heads=heads, block_I=128, ratio=ratio),
        )
        _dense_indexer_bwd_kernels[key] = kernels
    score_grad, gemm = kernels

    d_q, d_weights, d_k, _ = call(
        _dense_indexer_bwd_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(q.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(weights.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((batch, seqlen_k, head_dim), jnp.float32),
            jax.ShapeDtypeStruct(score_shape, jnp.float32),
        ),
        initialized_outputs={2: zeros_init},
        # index_score is overwritten in place with the score gradient; alias it to a (discarded) output
        # so XLA copies the buffer when the caller still needs the original.
        input_output_aliases={5: 3},
        score_grad=score_grad,
        gemm=gemm,
        grad_scale=1.0 / (batch * seqlen_q),
        sm_scale=float(sm_scale),
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
    )(q, weights, k.reshape(batch, seqlen_k, head_dim), attn_score, attn_l1norm, index_score, index_lse, grad_loss.reshape(1))
    return d_q, d_weights, d_k


@cute.jit
def _indexer_top_k_adapter(stream, scores, seq_lens, indices, scratch, *, kernel):
    kernel(scores, None, scratch, None, seq_lens, indices, None, stream)


def top_k_forward_jax(scores: Any, seq_lens: Any, *, top_k: int, tie_break: int = 1) -> Any:
    """Per-row top-``top_k`` column indices of ``scores`` using the CuTeDSL radix kernel.

    ``scores`` is ``(n_rows, num_cols)`` float32/float16/bfloat16 and ``seq_lens`` is ``(n_rows,)`` int32: row ``i``
    only considers its first ``seq_lens[i]`` columns (a prefix; the rest is never read). Returns ``(n_rows, top_k)``
    int32 column ids. The ids are **unsorted**. Rows with ``seq_lens[i] <= top_k`` list ``0..seq_lens[i]-1`` in
    ascending order and are padded with ``-1``. ``tie_break`` is 0 (arbitrary), 1 (smaller column id wins among
    equal scores, like ``jax.lax.top_k``) or 2 (larger).
    """
    check_sm100()
    if scores.ndim != 2 or seq_lens.shape != (scores.shape[0],):
        raise ValueError(f"scores must be (n_rows, num_cols) and seq_lens (n_rows,), got {scores.shape} and {seq_lens.shape}")
    if seq_lens.dtype != jnp.int32:
        raise TypeError("seq_lens must be int32")
    cutlass_dtypes = {jnp.dtype(jnp.float32): cutlass.Float32, jnp.dtype(jnp.float16): cutlass.Float16, jnp.dtype(jnp.bfloat16): cutlass.BFloat16}
    if scores.dtype not in cutlass_dtypes:
        raise TypeError("scores must be float32, float16 or bfloat16")
    if not 0 < top_k <= 2048:
        raise ValueError(f"top_k must be in (0, 2048], got {top_k}")
    if tie_break not in (0, 1, 2):
        raise ValueError("tie_break must be 0 (arbitrary), 1 (smaller index) or 2 (larger index)")
    n_rows, num_cols = scores.shape
    num_copy_bits = 256
    # The kernel issues 256-bit vector loads, so the row pitch must be a multiple of 32 bytes. The padding is
    # never read (it lies beyond every seq_len) as long as seq_lens <= num_cols, which the caller guarantees.
    vec = num_copy_bits // (8 * scores.dtype.itemsize)
    padded_cols = -(-num_cols // vec) * vec
    if padded_cols != num_cols:
        scores = jnp.pad(scores, ((0, 0), (0, padded_cols - num_cols)), constant_values=-jnp.inf)
    buffer_numbers = 2 if scores.dtype == jnp.float32 else 1
    if n_rows * buffer_numbers * padded_cols > (1 << 31) - 1:
        raise ValueError("n_rows * num_cols is too large for the kernel's int32 scratch indexing; split the rows")

    large_occupancy = n_rows > 148
    key = (scores.dtype, _bucket_num_cols(padded_cols), top_k, large_occupancy, num_copy_bits, tie_break)
    kernel = _indexer_top_k_kernels.get(key)
    if kernel is None:
        kernel = IndexerTopKKernelVarlenDecode(
            cutlass_dtypes[scores.dtype],
            key[1],
            top_k,
            1,
            num_copy_bits=num_copy_bits,
            return_val=False,
            large_occupancy=large_occupancy,
            tie_break=tie_break,
        )
        _indexer_top_k_kernels[key] = kernel

    indices, _ = call(
        _indexer_top_k_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_rows, top_k), jnp.int32),
            jax.ShapeDtypeStruct((n_rows, buffer_numbers, padded_cols), jnp.int32),  # radix scratch
        ),
        kernel=kernel,
    )(scores, seq_lens)
    return indices


@cute.jit
def _sparse_indexer_bwd_adapter(
    stream,
    q,
    weights,
    k,
    attn_score,
    index_score,
    topk_indices,
    grad_loss,
    d_q,
    d_weights,
    d_k,
    *,
    score_grad,
    gemm,
    grad_scale,
    sm_scale,
):
    # Kernel 1 turns (index_score, attn_score) into the score gradient *in place* in attn_score.
    score_grad(attn_score, index_score, grad_loss, d_k, cutlass.Float32(grad_scale), stream)
    # Kernel 2 consumes it (launched without PDL, so it starts after kernel 1 has finished) and reduce-adds dK.
    gemm(q, weights, k, d_q, d_weights, d_k, attn_score, topk_indices, cutlass.Float32(sm_scale), stream)


def indexer_backward_jax(
    q: Any,
    k: Any,
    weights: Any,
    attn_score: Any,
    index_score: Any,
    topk_indices: Any,
    grad_loss: Any,
    *,
    sm_scale: float = 1.0,
    clip_log: bool = True,
    cu_seqlens_q: Any = None,
    cu_seqlens_k: Any = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> tuple[Any, Any, Any]:
    """Sparse (top-k) indexer backward for the DSv4 KL indexer loss using CuTeDSL.

    Computes ``d_q``, ``d_weights`` and ``d_k`` of ``KL(target || softmax(logits))`` where the softmax runs over
    each query's ``topk`` selected compressed blocks only. Inputs (all per selected slot, ``[B, S_q, topk]``):

    * ``attn_score``: the teacher distribution over the selected slots (read as ``target``; clipped at ``e^-100``).
      It is consumed as scratch by the kernel, so XLA copies it unless the caller donates it.
    * ``index_score``: the student softmax **probabilities** over the selected slots (``0`` for invalid slots).
    * ``topk_indices``: int32 *local* block ids into this batch element's ``S_k`` blocks; ``< 0`` marks an invalid slot.

    The per-token KL gradient is scaled by ``grad_loss / (B * S_q)``. ``d_k`` is returned in FP32 (the kernel
    reduce-adds into it, zero-initialized here); ``d_q`` and ``d_weights`` are BF16. Requires H=64, D=128 and
    ``topk == 512``. ``clip_log=False`` preserves stable-log-softmax gradients, including non-unit teacher
    mass and student probabilities below ``exp(-100)``; the default retains clipped-log behavior.

    Packed THD accepts ``q (T_q, 64, 128)``, ``k (T_k, 1, 128)``, ``weights (T_q, 64)`` and selected-slot
    arrays ``(T_q, 512)``. Pass matching int32 ``cu_seqlens_q`` / ``cu_seqlens_k`` and positive static int
    ``max_seqlen_q`` / ``max_seqlen_k``, as in :func:`indexer_forward_jax`. Prefixes must start at zero,
    be nondecreasing, end within the token capacities, and have per-segment lengths within the maxima.
    These device-value preconditions are caller-owned, without a host read or synchronization.
    Selected IDs are segment-local compressed-key positions; negative or out-of-segment IDs are ignored.
    They must be unique within each row. Causal/selection masking is caller-owned; no ratio mask is added.
    Masked slots and Q/K capacity past the terminal prefixes contribute zero gradients, including empty
    segments and all-invalid rows. Teacher/student values in those slots may be arbitrary and are ignored.
    Active Q/K/weights must be finite. Teacher mass is preserved, without renormalization.

    THD returns ``(d_q (T_q, 64, 128), d_weights (T_q, 64), d_k (T_k, 128))`` in BF16/BF16/FP32 order.
    Its score gradient is ``(predict * sum(target) - target) * grad_loss / T_q`` with ``clip_log=False``;
    ``T_q`` is physical query capacity, not the valid prefix total or sum of sequence maxima. Multiply
    ``grad_loss`` by ``T_q`` for a summed loss before applying a caller's valid-token normalization.
    ``sm_scale`` is applied exactly once to every returned gradient. One packed native backward pipeline
    is used, with sparse device metadata preparation and no per-sequence dispatch or dense padding.
    """
    check_sm100()
    if q.ndim not in (3, 4):
        raise ValueError("q must use the BSHD or THD layout")
    is_varlen = q.ndim == 3
    heads, head_dim = q.shape[-2:]
    if is_varlen:
        if k.ndim != 3 or k.shape[1:] != (1, head_dim) or weights.shape != q.shape[:2]:
            raise ValueError(f"THD k/weights must have shapes (T_k, 1, {head_dim}) / {q.shape[:2]}, got {k.shape} / {weights.shape}")
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError("THD requires cu_seqlens_q and cu_seqlens_k")
        if cu_seqlens_q.ndim != 1 or cu_seqlens_q.size < 2 or cu_seqlens_k.shape != cu_seqlens_q.shape:
            raise ValueError("cu_seqlens_q and cu_seqlens_k must be matching 1-D arrays of at least two prefixes")
        if cu_seqlens_q.dtype != jnp.int32 or cu_seqlens_k.dtype != jnp.int32:
            raise TypeError("cu_seqlens_q and cu_seqlens_k must be int32")
        if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in (max_seqlen_q, max_seqlen_k)):
            raise ValueError("THD requires positive static int max_seqlen_q and max_seqlen_k")
        if q.shape[0] == 0 or k.shape[0] == 0:
            raise ValueError("THD requires nonempty q and k capacity")
        batch, seqlen_q, seqlen_k = 1, q.shape[0], k.shape[0]
        score_shape = (seqlen_q, topk_indices.shape[-1])
    else:
        if any(x is not None for x in (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)):
            raise ValueError("cu_seqlens_* and max_seqlen_* are only accepted for THD inputs")
        batch, seqlen_q = q.shape[:2]
        if k.ndim != 4 or k.shape[0] != batch or k.shape[2:] != (1, head_dim):
            raise ValueError(f"k must have shape ({batch}, S_k, 1, {head_dim}), got {k.shape}")
        seqlen_k = k.shape[1]
        if weights.shape != (batch, seqlen_q, heads):
            raise ValueError(f"weights must have shape {(batch, seqlen_q, heads)}, got {weights.shape}")
        score_shape = (batch, seqlen_q, topk_indices.shape[-1])
    if q.dtype != jnp.bfloat16 or k.dtype != jnp.bfloat16 or weights.dtype != jnp.bfloat16:
        raise TypeError("q, k, and weights must be bfloat16")
    if head_dim != 128 or heads != 64:
        raise ValueError("DSv4 JAX sparse indexer backward requires H=64, D=128")
    topk = topk_indices.shape[-1]
    if topk != 512:
        # Only the production top-k is validated here. At topk=128 the persistent GEMM kernel was observed to
        # stall (deadlock) on a 152-SM GB300 for some row counts (e.g. B=4, S=1024) while completing with a
        # smaller persistent grid, so shorter rows are not exposed until that is understood.
        raise ValueError(f"the JAX sparse indexer backward supports topk=512 only, got {topk}")
    if attn_score.shape != score_shape or index_score.shape != score_shape or topk_indices.shape != score_shape:
        raise ValueError(f"attn_score/index_score/topk_indices must have shape {score_shape}")
    if attn_score.dtype != jnp.float32 or index_score.dtype != jnp.float32:
        raise TypeError("attn_score and index_score must be float32")
    if topk_indices.dtype != jnp.int32:
        raise TypeError("topk_indices must be int32")
    if grad_loss.size != 1 or grad_loss.dtype != jnp.float32:
        raise ValueError("grad_loss must be a single float32 element")

    q_shape, weights_shape = q.shape, weights.shape
    if is_varlen:
        # The native GEMM already accepts packed B=1 views and flat K IDs. Translate only sparse slots;
        # side="right" skips empty segments at repeated prefixes without reading prefix values on the host.
        rows = jnp.arange(seqlen_q, dtype=jnp.int32)
        segment = jnp.minimum(jnp.searchsorted(cu_seqlens_q, rows, side="right") - 1, cu_seqlens_q.size - 2)
        k_start, k_end = cu_seqlens_k[segment], cu_seqlens_k[segment + 1]
        valid = (rows[:, None] < cu_seqlens_q[-1]) & (topk_indices >= 0) & (topk_indices < (k_end - k_start)[:, None])
        topk_indices = jnp.where(valid, topk_indices + k_start[:, None], -1)[None]
        attn_score = jnp.where(valid, attn_score, 0.0)[None]
        index_score = jnp.where(valid, index_score, 0.0)[None]
        # GEMM visits capacity rows even with no selected keys. Zero Q/W before its arithmetic so poisoned
        # unused capacity cannot turn a zero signal into NaN gradients through 0*NaN.
        active = jnp.any(valid, axis=-1)
        q = jnp.where(active[:, None, None], q, jnp.zeros((), q.dtype))[None]
        weights = jnp.where(active[:, None], weights, jnp.zeros((), weights.dtype))[None]

    sm_count = jax.devices()[0].core_count
    key = (head_dim, heads, topk, batch * seqlen_q, sm_count, clip_log)
    kernels = _sparse_indexer_bwd_kernels.get(key)
    if kernels is None:
        kernels = (
            ScoreGradSm100(topk=topk, zero_dk_f32=False, clip_log=clip_log),
            IndexerBackwardSm100(
                head_dim=head_dim,
                heads=heads,
                block_I=128,
                topk=topk,
                total_rows=batch * seqlen_q,
                persistent_grid_size=sm_count,
                topk_indices_global=False,
                enable_score_pdl=False,
            ),
        )
        _sparse_indexer_bwd_kernels[key] = kernels
    score_grad, gemm = kernels

    d_q, d_weights, d_k, _ = call(
        _sparse_indexer_bwd_adapter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(q.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(weights.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct((batch, seqlen_k, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((batch, seqlen_q, topk), jnp.float32),
        ),
        initialized_outputs={2: zeros_init},
        # attn_score is overwritten in place with the score gradient; alias it to a (discarded) output so XLA
        # copies the buffer when the caller still needs the original.
        input_output_aliases={3: 3},
        score_grad=score_grad,
        gemm=gemm,
        grad_scale=1.0 / (batch * seqlen_q),
        sm_scale=float(sm_scale),
    )(q, weights, k.reshape(batch, seqlen_k, head_dim), attn_score, index_score, topk_indices, grad_loss.reshape(1))
    d_k_shape = (seqlen_k, head_dim) if is_varlen else (batch, seqlen_k, head_dim)
    return d_q.reshape(q_shape), d_weights.reshape(weights_shape), d_k.reshape(d_k_shape)


__all__ = [
    "indexer_forward_jax",
    "dense_indexer_backward_jax",
    "top_k_forward_jax",
    "indexer_backward_jax",
    "sparse_attention_forward_jax",
    "sparse_attention_backward_jax",
]
