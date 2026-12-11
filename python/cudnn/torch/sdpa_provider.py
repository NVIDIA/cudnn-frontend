# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The "CUDNN" torch.nn.attention provider: torch.sdpa on the cuDNN Python API.

Routes PyTorch's cuDNN SDPA backend through the cudnn-frontend Python API
instead of the vendored C++ frontend. Overrides the CUDA dispatch-key kernels
of

    aten::_scaled_dot_product_cudnn_attention
    aten::_scaled_dot_product_cudnn_attention_backward

with Python implementations that call the cudnn-frontend Python API custom ops
(``torch.ops.cudnn.sdpa_fwd`` / ``sdpa_bwd`` from ``cudnn.sdpa.fwd.torch_op``).
The native Autograd wrapper of the aten op is untouched: it saves our forward's
outputs and routes grad through the (also overridden) aten backward, so vanilla

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        F.scaled_dot_product_attention(q, k, v, is_causal=True)

transparently runs on the Python API after ``install_sdpa_overrides()``.

Conveniently, aten's logsumexp convention for this op is (B, H, S, 1) float32
(keepdim) — bit-identical in layout to cuDNN's Stats tensor, so tensors cross
the boundary with no reshape or copy.

``torch_attn::_varlen_attn`` / ``_varlen_attn_out`` / ``_varlen_attn_backward`` are overridden the same way for
calls that selected cuDNN. Paged KV (``block_table`` + ``seqused_k``) is served forward-only, and a step with one
query per sequence runs as dense ``(B, H, 1, D)`` queries. A call carrying ``num_splits=1`` is served by
BATCH_INVARIANT plans or declined. ``SdpaOverrides.varlen_rejection_reasons`` answers eligibility with the predicate
the override serves by. Torch's public varlen selector does not consult it yet: its built-in cuDNN rules reject every
``num_splits``, so such a call reaches the provider only through a selector that asks it.

A dense query, key or value whose strides overlap (an ``.expand()`` view) is copied to a contiguous tensor first: a
graph tensor declares a non-overlapping layout.

An attn_bias runs on the Python API as well: a mask that is one value per key
goes in as the per-key ``kv_mask``, any other as the additive bias, in the
(B, 1|H, S_q, S_kv) broadcast form torch's own cuDNN path declares.

Hybrid fallback to the C++ worker ops (bit-exact with the shadowed native
kernel): dropout_p > 0, the padded dense backward (per-batch lengths), and an
attn_bias no Python-API plan serves. Dense and varlen backward both run on the
python API. The backward reads ``torch.are_deterministic_algorithms_enabled()``: the
Python API then plans a deterministic backward, and a fallback to the C++ worker,
which has no deterministic plan, raises (or warns under ``warn_only=True``).
A configuration the worker fails to build is sent to it once: a later call with
that configuration raises the recorded error (``_worker``).
"""

import math
import threading
import warnings
from typing import Optional

import torch

import cudnn

# Importing this module registers torch.ops.cudnn.sdpa_fwd / sdpa_bwd.
import cudnn.sdpa.fwd.torch_op as _cudnn_ops  # noqa: F401

_lib: Optional[torch.library.Library] = None

# Observability for tests: how many aten calls the bridge served on the
# python API vs fell back (cpp = C++ worker ops; fa2 = flash varlen kernels;
# torch = varlen calls passed to torch's own op body, see _honoring_backend).
calls = {"fwd": 0, "bwd": 0, "fwd_cpp": 0, "bwd_cpp": 0, "fwd_fa2": 0, "bwd_fa2": 0, "fwd_torch": 0, "bwd_torch": 0}

# The C++ worker keeps its graph caches per thread. It inserts a null entry before it builds the graph and keeps that
# entry when the build raises; the next call with the same cache key in that thread dereferences it. A build failure
# is recorded per thread, under a key that holds what the worker's key holds (never more), so that configuration
# does not reach the worker again from that thread. Any other error leaves the worker's cache as it was.
_worker_failures = threading.local()
_GRAPH_BUILD_FAILURES = ("cuDNN Frontend error", "cuDNN SDPA got attn_bias of unsupported dtype")


def _layout(t: Optional[torch.Tensor]):
    return None if t is None else (tuple(t.shape), tuple(t.stride()), t.dtype)


def _worker(name: str, config: tuple, call):
    """Run a C++ worker op; a configuration whose graph build raised in this thread raises the same message without
    entering the worker again.

    Only a graph-build error is recorded. An out-of-memory or execution error is raised as it is, and the next call
    with that configuration reaches the worker; so does a call from another thread.
    """
    failures = _worker_failures.__dict__
    key = (name, *config)
    message = failures.get(key)
    if message is not None:
        raise RuntimeError(message)
    try:
        return call()
    except RuntimeError as error:
        if str(error).startswith(_GRAPH_BUILD_FAILURES):
            failures[key] = str(error)
        raise


def _non_overlapping(operand: torch.Tensor) -> torch.Tensor:
    """The operand itself, or a contiguous copy when its strides overlap (an ``.expand()`` view): a graph tensor is a
    non-overlapping layout."""
    if any(extent > 1 and stride == 0 for extent, stride in zip(operand.shape, operand.stride())):
        return operand.contiguous()
    return operand


def _fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: Optional[float] = None,
):
    attn_scale = scale if scale is not None else 1.0 / math.sqrt(query.size(-1))
    query, key, value = _non_overlapping(query), _non_overlapping(key), _non_overlapping(value)
    served = None
    if dropout_p == 0.0 and not return_debug_mask:
        # Below-autograd call: runs the raw CUDA impl (graph-cached cuDNN execute).
        if attn_bias is None:
            served = torch.ops.cudnn.sdpa_fwd(query, key, value, attn_scale, is_causal=is_causal, return_lse=compute_log_sumexp)
        else:
            served = _fwd_masked(query, key, value, attn_bias, attn_scale, is_causal, compute_log_sumexp)
    if served is None:
        # Not served on the python path — fall back to the C++ implementation
        # through the (un-shadowed) worker op. Bit-exact with the native kernel.
        calls["fwd_cpp"] += 1
        config = (
            query.device.index,
            _layout(query),
            _layout(key),
            _layout(value),
            _layout(attn_bias),
            compute_log_sumexp,
            dropout_p,
            is_causal,
        )
        return _worker(
            "fwd",
            config,
            lambda: torch.ops.aten._cudnn_attention_forward(
                query, key, value, attn_bias, None, None,
                query.size(-2), key.size(-2), compute_log_sumexp,
                dropout_p, is_causal, return_debug_mask, scale=scale,
            ),
        )  # fmt: skip

    calls["fwd"] += 1
    o, stats = served

    # aten contract: (output, logsumexp(B,H,S,1) f32, cum_seq_q, cum_seq_k,
    #                 max_q, max_k, philox_seed, philox_offset, debug_attn_mask)
    philox_seed = torch.zeros((), dtype=torch.long, device=query.device)
    philox_offset = torch.zeros((), dtype=torch.long, device=query.device)
    return (o, stats, None, None, query.size(-2), key.size(-2), philox_seed, philox_offset, None)


def _dense_mask(attn_bias: torch.Tensor, query: torch.Tensor, key: torch.Tensor) -> Optional[torch.Tensor]:
    """torch's attn_bias as the (B, 1|H, S_q, S_kv) broadcast view its own cuDNN path declares, or None when it has
    no such view."""
    B, S_q, S_kv = query.size(0), query.size(-2), key.size(-2)
    heads = attn_bias.size(1) if attn_bias.dim() == 4 else 1
    try:
        return attn_bias.expand(B, heads, S_q, S_kv)
    except RuntimeError:
        return None


def _per_key(mask: torch.Tensor) -> Optional[torch.Tensor]:
    """The (1|B, 1, 1, S_kv) vector behind a mask that is broadcast over the heads and the query rows, else None."""
    if any(mask.size(dim) > 1 and mask.stride(dim) != 0 for dim in (1, 2)):
        return None
    vector = mask[:, :1, :1]
    return vector[:1] if mask.size(0) > 1 and mask.stride(0) == 0 else vector


def _fwd_masked(query, key, value, attn_bias, attn_scale, is_causal, compute_log_sumexp):
    """Forward with an attn_bias on the python path: (o, stats), or None when no plan serves it."""
    mask = _dense_mask(attn_bias, query, key)
    if mask is None:
        return None
    vector = _per_key(mask)
    for operand in ({"kv_mask": vector}, {"bias": mask}):
        if next(iter(operand.values())) is None:
            continue
        try:
            return torch.ops.cudnn.sdpa_fwd(query, key, value, attn_scale, is_causal=is_causal, return_lse=compute_log_sumexp, **operand)
        except (cudnn.cudnnGraphNotSupportedError, ValueError):
            continue
    return None


def _bwd(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    cum_seq_q: Optional[torch.Tensor],
    cum_seq_k: Optional[torch.Tensor],
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    *,
    scale: Optional[float] = None,
):
    # Anything cudnn::sdpa_bwd does not serve goes to the C++ worker op
    # (bit-exact with the shadowed native kernel): dropout, the padded dense
    # path (per-batch lengths) and an attention bias no plan serves. Everything
    # else runs on the python API, closing the last C++ hop in a dense
    # training step.
    served = None
    deterministic = torch.are_deterministic_algorithms_enabled()
    query, key, value = _non_overlapping(query), _non_overlapping(key), _non_overlapping(value)
    if dropout_p == 0.0 and cum_seq_q is None:
        attn_scale = scale if scale is not None else query.shape[-1] ** -0.5
        # aten hands us logsumexp as (B, H, S) fp32 — exactly the layout the dense
        # backward wants, modulo the trailing 1 the descriptor declares.
        lse = logsumexp if logsumexp.dim() == 4 else logsumexp.unsqueeze(-1)
        if attn_bias is None:
            served = torch.ops.cudnn.sdpa_bwd(grad_out, query, key, value, out, lse, attn_scale, is_causal=is_causal, is_deterministic=deterministic)
        else:
            mask = _dense_mask(attn_bias, query, key)
            try:
                if mask is not None:
                    served = torch.ops.cudnn.sdpa_bwd(
                        grad_out, query, key, value, out, lse, attn_scale,
                        is_causal=is_causal, is_deterministic=deterministic, bias=mask,
                    )  # fmt: skip
            except (cudnn.cudnnGraphNotSupportedError, ValueError):
                pass  # no Python-API plan serves this bias: the C++ worker below runs it
    if served is None:
        if deterministic:
            # The C++ worker never requests a deterministic cuDNN plan: raise under
            # torch.use_deterministic_algorithms(True), warn under warn_only=True.
            message = (
                "cuDNN SDPA backward with dropout, per-batch lengths or an attn_bias no deterministic plan serves "
                "does not have a deterministic implementation, but torch.use_deterministic_algorithms(True) is set"
            )
            if not torch.is_deterministic_algorithms_warn_only_enabled():
                raise RuntimeError(message)
            warnings.warn(message, stacklevel=2)
        calls["bwd_cpp"] += 1
        # Shapes only for O, dO and the lse: the worker may re-lay dO out to match O before it forms its key.
        config = (
            query.device.index, _layout(query), _layout(key), _layout(value), _layout(attn_bias),
            tuple(out.shape), tuple(grad_out.shape), tuple(logsumexp.shape),
            None if cum_seq_q is None else tuple(cum_seq_q.shape), None if cum_seq_k is None else tuple(cum_seq_k.shape),
            dropout_p, is_causal,
        )  # fmt: skip
        return _worker(
            "bwd",
            config,
            lambda: torch.ops.aten._cudnn_attention_backward(
                grad_out, query, key, value, out, logsumexp,
                philox_seed, philox_offset, attn_bias, cum_seq_q, cum_seq_k,
                max_q, max_k, dropout_p, is_causal, scale=scale,
            ),
        )  # fmt: skip

    calls["bwd"] += 1
    return served


def install() -> None:
    """Register the overrides (idempotent per process: last registration wins)."""
    global _lib
    if _lib is None:
        _lib = torch.library.Library("aten", "IMPL")
    _lib.impl("_scaled_dot_product_cudnn_attention", _fwd, "CUDA")
    _lib.impl("_scaled_dot_product_cudnn_attention_backward", _bwd, "CUDA")


# ---------------------------------------------------------------------------
# varlen_attn (THD) via the cuDNN python API
#
# torch.nn.attention.varlen.varlen_attn routes to flash kernels in 2.13 (its
# in-tree cuDNN branch is dead: `_should_use_cudnn` is hardcoded False, and
# its `_cudnn_attention_backward` call predates the 2.13 schema). We hook one
# level up instead: override the `torch_attn::_varlen_attn{,_backward}`
# custom ops at the CUDA key. Their autograd wiring is untouched; unlike the
# dead branch we also serve GQA and causal sliding windows.
#
# Later torch versions give these ops a `backend` argument (later still
# followed by return_lse / grad_lse): the backend varlen_attn selected from
# sdpa_kernel and the SDPA priority order.
# There the overrides honor it (_honoring_backend): a call runs here only if
# it selected cuDNN and _varlen_supported admits it. Every other call goes to
# the kernel the override replaced, torch's own op body, which runs flash or
# the C++ cuDNN path as selected.
# ---------------------------------------------------------------------------


def _norm_window(window_size):
    ws = list(window_size) if window_size is not None else [-1, -1]
    if len(ws) != 2:
        raise ValueError(f"window_size must have length 2, got {len(ws)}")
    return ws


def _fa_window_left_to_cudnn(w: int) -> int:
    """FA2 window_size=(w, 0) attends to [i-w, i] — w tokens back PLUS self.
    cuDNN's diagonal_band_left_bound=lb masks j <= i-lb, i.e. lb visible
    tokens including self. So lb = w + 1."""
    return w + 1 if w >= 0 else -1


def _fa_window_right_to_cudnn(is_causal: bool, w: int) -> tuple[bool, int]:
    """FA2 window_size=(_, r) attends up to column i+r; cuDNN's
    diagonal_band_right_bound=rb masks columns BEYOND i+rb, so rb = r with no
    offset (unlike the left bound, which is exclusive and needs the +1).

    r == 0 is exactly causal, and is folded into is_causal so the common case
    keeps hitting the same graph-cache entry it always did. r > 0 admits future
    columns, which contradicts is_causal -- the op rejects that pairing."""
    if w == 0:
        return True, -1
    if w > 0:
        return is_causal, w
    return is_causal, -1


def _anchored_at_the_end(causal: bool, window_left: int, window_right: int) -> bool:
    """Whether a varlen mask has a diagonal: Flash anchors it at the last query and the last key of each sequence."""
    return causal or window_right >= 0 or window_left >= 0


def _next_pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def _ones(n: int, device) -> torch.Tensor:
    """Per-sequence query lengths of a decode step (one token each). Made per call on the current stream: a cached
    tensor would need ordering against its fill on every other stream, and a fake-mode probe would cache a fake."""
    return torch.ones(n, dtype=torch.int32, device=device)


def _varlen_fwd_call(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal=False, scale=None, window_size=None, enable_gqa=False, seqused_k=None, block_table=None, num_splits=None, _materialize=True, **_):  # fmt: skip
    """The ``cudnn::sdpa_fwd`` call that serves a varlen forward, as ``(q, k, v, kwargs, dense_q)``, or a str saying
    why the python path declines it. Serving and eligibility both use this one predicate.

    ``num_splits=1`` requests batch invariance: the BATCH_INVARIANT note, whose plans may still split the KV range
    along absolute, batch-independent chunks. Other split counts are a kernel-specific instruction and are declined.
    A causal or windowed call anchors the diagonal at each sequence's end, as Flash does: the masks coincide with the
    top-left ones where a sequence has as many queries as keys and differ where it does not.
    A paged step with one query token per sequence runs as dense ``(B, H, 1, D)`` queries, the decode graph form.
    ``_materialize=False`` answers the serving question only: no device tensor is made (``seq_len_q`` is None).
    """
    ws = _norm_window(window_size)
    if num_splits is not None and num_splits != 1:
        return f"num_splits={num_splits}: only None or 1 (batch invariant) is served"
    if (seqused_k is None) != (block_table is None):
        return "seqused_k and block_table are served together (paged KV) or not at all"
    causal, window_right = _fa_window_right_to_cudnn(is_causal, ws[1])
    kwargs = dict(
        attn_scale=scale if scale is not None else query.shape[-1] ** -0.5,
        is_causal=causal, window_left=_fa_window_left_to_cudnn(ws[0]), window_right=window_right,
        return_lse=True, batch_invariant=num_splits == 1,
    )  # fmt: skip
    kwargs.update(causal_bottom_right=_anchored_at_the_end(causal, kwargs["window_left"], window_right))
    if block_table is None:
        kwargs.update(cu_seqlens_q=cu_seq_q, cu_seqlens_kv=cu_seq_k, max_seqlen_q=max_q, max_seqlen_kv=max_k)
        return query, key, value, kwargs, False
    if key.ndim != 4:
        return "paged K/V must be (num_pages, page_size, H_kv, D) pools"
    batch = cu_seq_q.numel() - 1
    # The KV extent declared is the table's capacity, so a decode loop with growing lengths reuses one graph.
    kwargs.update(seq_len_kv=seqused_k, block_table=block_table)
    if max_q == 1 and query.shape[0] == batch:
        heads, dim = query.shape[1], query.shape[2]
        q = query.view(batch, 1, heads, dim).transpose(1, 2)
        kwargs.update(seq_len_q=_ones(batch, query.device) if _materialize else None)
        return q, key, value, kwargs, True
    # Bucketed so prefill chunks of varying length share a graph per power of two; lengths stay exact on device.
    kwargs.update(cu_seqlens_q=cu_seq_q, max_seqlen_q=min(_next_pow2(max_q), query.shape[0]))
    return query, key, value, kwargs, False


def _varlen_supported(ws) -> bool:
    """Backward configs the cudnn python varlen path serves (every window; paged KV has no backward)."""
    return True


def _varlen_fwd_flash(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, scale, ws, seqused_k, block_table, num_splits):
    calls["fwd_fa2"] += 1
    output, softmax_lse, _rng, _, _ = torch.ops.aten._flash_attention_forward(
        query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, 0.0, is_causal,
        return_debug_mask=False, scale=scale,
        window_size_left=ws[0], window_size_right=ws[1],
        seqused_k=seqused_k, block_table=block_table, num_splits=num_splits,
    )  # fmt: skip
    rng_state = torch.zeros((2,), dtype=torch.uint64, device=query.device)
    return output, softmax_lse, rng_state


def _lse_h_t(stats: torch.Tensor) -> torch.Tensor:
    """cuDNN Stats -> the varlen ``(H, T)`` lse: ``(T, H, 1)`` for THD queries, ``(B, H, 1, 1)`` for dense decode."""
    return stats.reshape(stats.shape[0], stats.shape[1]).t().contiguous()


def _varlen_fwd(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal=False, scale=None, window_size=None, enable_gqa=False, seqused_k=None, block_table=None, num_splits=None, return_lse=False,):  # fmt: skip
    served = _varlen_fwd_call(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, scale, window_size, enable_gqa, seqused_k, block_table, num_splits)  # fmt: skip
    if isinstance(served, str):
        ws = _norm_window(window_size)
        return _varlen_fwd_flash(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, scale, ws, seqused_k, block_table, num_splits)
    q, k, v, kwargs, dense_q = served
    calls["fwd"] += 1
    o, stats = torch.ops.cudnn.sdpa_fwd(q, k, v, **kwargs)
    if dense_q:
        o = o.transpose(1, 2).reshape(query.shape[0], query.shape[1], o.shape[-1])
    rng_state = torch.zeros((2,), dtype=torch.uint64, device=query.device)
    return o, _lse_h_t(stats), rng_state


def _varlen_fwd_out(out, query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal=False, scale=None, window_size=None, enable_gqa=False, seqused_k=None, block_table=None, num_splits=None,):  # fmt: skip
    """torch_attn::_varlen_attn_out — same as fwd but writes into `out`; returns lse."""
    served = _varlen_fwd_call(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, scale, window_size, enable_gqa, seqused_k, block_table, num_splits)  # fmt: skip
    if isinstance(served, str):
        ws = _norm_window(window_size)
        calls["fwd_fa2"] += 1
        return torch.ops.aten._flash_attention_forward_no_dropout_inplace(
            out, query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, 0.0, is_causal,
            False, scale=scale, window_size_left=ws[0], window_size_right=ws[1],
            seqused_k=seqused_k, block_table=block_table, num_splits=num_splits,
        )  # fmt: skip
    q, k, v, kwargs, dense_q = served
    calls["fwd"] += 1
    o_view = out.unflatten(0, (q.shape[0], 1)).transpose(1, 2) if dense_q else out
    # Below the dispatcher: write O straight into the caller's `out` (no extra O copy).
    o, stats = _cudnn_ops._sdpa_fwd_impl(q, k, v, **kwargs, _out=o_view)
    if o.data_ptr() != out.data_ptr():  # `out` not declarable as-is (_out_bindable)
        o_view.copy_(o)
    return _lse_h_t(stats)


def _varlen_bwd(grad_out, query, key, value, out, lse, cu_seq_q, cu_seq_k, max_q, max_k, is_causal, rng_state, scale=None, window_size=None, grad_lse=None,):  # fmt: skip
    ws = _norm_window(window_size)
    if not _varlen_supported(ws):
        calls["bwd_fa2"] += 1  # fwd for this config ran flash too (same predicate)
        unused = torch.empty(0, device=query.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out, query, key, value, out, lse, cu_seq_q, cu_seq_k, max_q, max_k,
            0.0, is_causal, rng_state, unused, scale=scale,
            window_size_left=ws[0], window_size_right=ws[1],
        )  # fmt: skip
        return dq, dk, dv
    is_causal, window_right = _fa_window_right_to_cudnn(is_causal, ws[1])

    calls["bwd"] += 1
    attn_scale = scale if scale is not None else query.shape[-1] ** -0.5
    # (H, T) flash convention -> (T, H) packed; the bwd op declares it ragged
    # or repads it on device, whichever the backend reads on this GPU.
    window_left = _fa_window_left_to_cudnn(ws[0])
    dq, dk, dv = torch.ops.cudnn.sdpa_bwd(
        grad_out, query, key, value, out, lse.transpose(0, 1), attn_scale,
        is_causal=is_causal, window_left=window_left, window_right=window_right,
        causal_bottom_right=_anchored_at_the_end(is_causal, window_left, window_right),
        cu_seqlens_q=cu_seq_q, cu_seqlens_kv=cu_seq_k,
        max_seqlen_q=max_q, max_seqlen_kv=max_k,
        is_deterministic=torch.are_deterministic_algorithms_enabled(),
    )  # fmt: skip
    return dq, dk, dv


def _serves_varlen_fwd(call) -> bool:
    return not isinstance(_varlen_fwd_call(**call, _materialize=False), str)


def _serves_varlen_bwd(call) -> bool:
    # A gradient reaching the returned lse is Torch's to accept or reject (only FA4 consumes it).
    return call.get("grad_lse") is None and _varlen_supported(_norm_window(call.get("window_size")))


# (op, implementation, the calls it serves, counter for the calls it passes on)
_VARLEN_OVERRIDES = (
    ("_varlen_attn", _varlen_fwd, _serves_varlen_fwd, "fwd_torch"),
    ("_varlen_attn_out", _varlen_fwd_out, _serves_varlen_fwd, "fwd_torch"),
    ("_varlen_attn_backward", _varlen_bwd, _serves_varlen_bwd, "bwd_torch"),
)


def _has_backend_arg(op) -> bool:
    # Not necessarily the last argument: later schemas append return_lse / grad_lse after it.
    return any(a.name == "backend" for a in op._schema.arguments)


def _honoring_backend(op, serve, serves, counter):
    """Wrap ``serve`` so that it runs only for calls that selected cuDNN and
    that ``serves`` admits; every other call goes to the kernel being replaced.

    Call before registering the override: it captures the CUDA kernel in
    effect now (torch's own op body) as the one to pass calls on to.
    """
    names = [a.name for a in op._schema.arguments]
    default = next(a.default_value for a in op._schema.arguments if a.name == "backend")
    replaced = torch.library.get_kernel(op, "CUDA")
    cudnn_backend = torch.nn.attention.SDPBackend.CUDNN_ATTENTION.value

    def impl(keyset, *args, **kwargs):
        # The dispatcher leaves out trailing arguments that equal their
        # default, `backend` among them when flash is selected.
        call = dict(zip(names, args), **kwargs)
        if call.pop("backend", default) == cudnn_backend and serves(call):
            return serve(**call)
        calls[counter] += 1
        return replaced.call_boxed(keyset, *args, **kwargs)

    return impl


# ---------------------------------------------------------------------------
# Installing the overrides
#
# install_sdpa_overrides() is the entry point PyTorch calls from
# torch.nn.attention.enable_cudnn_sdp_python(True); it keeps the returned
# handle and calls remove() on disable. Each call installs a fresh set of
# Library registrations, so a handle owns exactly what it installed.
#
# On torch versions without that switch, importing this module instead
# registers "CUDNN" in torch.nn.attention's flash-impl registry (the
# mechanism FA3/FA4 use):
#
#     import cudnn.torch
#     torch.nn.attention.activate_flash_attention_impl("CUDNN")
#
# Where the switch exists, registering there too would give two switches with
# separate records of whether cuDNN is on, so the registry is left alone.
# ---------------------------------------------------------------------------


def _varlen_rejection_reasons(needs_backward: bool, call: dict) -> list:
    query = call["query"]
    if not query.is_cuda:
        return ["query must be on CUDA"]
    if query.dtype not in (torch.float16, torch.bfloat16):
        return ["query dtype must be float16 or bfloat16"]
    if needs_backward and (call.get("block_table") is not None or call.get("seqused_k") is not None):
        return ["seqused_k / block_table are inference-only"]
    served = _varlen_fwd_call(**call)
    if isinstance(served, str):
        return [served]
    if isinstance(query, torch._subclasses.FakeTensor):
        return []  # tracing: no plan can be probed; the traced call raises if none exists
    q, k, v, kwargs, _ = served
    try:
        _cudnn_ops._sdpa_fwd_impl(q, k, v, **kwargs, _probe=True)
    except (cudnn.cudnnGraphNotSupportedError, ValueError) as e:
        return [f"no cuDNN plan serves this call: {e}"]
    return []


class SdpaOverrides:
    """Handle to one installation of the overrides; ``remove()`` undoes it."""

    def __init__(self, *libs: torch.library.Library):
        self._libs = list(libs)

    def varlen_rejection_reasons(self, *, needs_backward: bool = False, **call) -> list:
        """Why this provider would not serve a varlen call that selects cuDNN; empty when it serves it.

        ``call`` holds ``torch_attn::_varlen_attn``'s arguments by name (``query`` ... ``num_splits``). It is the
        hook for a varlen selector that asks the provider in place of its built-in cuDNN rules; Torch's selector
        does not call it yet. The answer is the predicate the override serves by, and a positive answer means a plan
        was built (and cached) for the call.
        """
        return _varlen_rejection_reasons(needs_backward, call)

    def remove(self) -> None:
        """Deregister the overrides. Calling it again is a no-op."""
        for lib in self._libs:
            lib._destroy()
        self._libs = []


def install_sdpa_overrides() -> SdpaOverrides:
    """Serve PyTorch's cuDNN SDPA ops from the cuDNN Python API.

    Overrides the CUDA kernels of ``aten::_scaled_dot_product_cudnn_attention``
    and its backward, and of ``torch_attn::_varlen_attn``,
    ``_varlen_attn_out`` and ``_varlen_attn_backward``. Where the varlen ops
    take a ``backend`` argument, their overrides serve only calls that
    selected cuDNN. A transitional Flash-only out op stays with Torch even
    when the forward/backward ops already select a backend. This does not
    widen the public varlen selector's capability rules.
    Returns the handle that removes the installed overrides.
    """
    lib = torch.library.Library("aten", "IMPL")
    lib.impl("_scaled_dot_product_cudnn_attention", _fwd, "CUDA")
    lib.impl("_scaled_dot_product_cudnn_attention_backward", _bwd, "CUDA")
    vlib = torch.library.Library("torch_attn", "IMPL")
    from torch.nn.attention import varlen as _varlen_mod  # noqa: F401 — ensure torch_attn ops are defined

    selects_backend = _has_backend_arg(torch.ops.torch_attn._varlen_attn.default)
    for name, serve, serves, counter in _VARLEN_OVERRIDES:
        op = getattr(torch.ops.torch_attn, name).default
        if _has_backend_arg(op):
            vlib.impl(name, _honoring_backend(op, serve, serves, counter), "CUDA", with_keyset=True)
        elif name == "_varlen_attn_out" and selects_backend:
            # Transitional Torch versions select a backend for forward/backward
            # but their out API is still Flash-only. Keep its original body:
            # a legacy override here would steal an explicitly selected Flash call.
            continue
        else:
            vlib.impl(name, serve, "CUDA")
    return SdpaOverrides(lib, vlib)


def _register_with_torch() -> None:
    if hasattr(torch.nn.attention, "enable_cudnn_sdp_python"):
        return  # torch owns the switch; see above
    try:
        from torch.nn.attention import register_flash_attention_impl
    except ImportError:
        return  # torch < 2.13: use install() directly
    register_flash_attention_impl("CUDNN", register_fn=install_sdpa_overrides)


_register_with_torch()


def served_plan_names() -> list:
    """Which execution plan served each cached graph (debug/reporting)."""
    names = []
    for graph, _ws, _uids in _cudnn_ops._graph_cache.values():
        try:
            names.append(graph.get_plan_name_at_index(graph._plan_index))
        except Exception as e:  # noqa: BLE001
            names.append(f"<unavailable: {e}>")
    return names
