# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host side of the ``open_chunk`` slots of ``gated_delta_product(..., call_invariant=True)``: the buffer's size and the
checks of the slot operands that need no value from the device.  The row layout is ``frost/common/gdp_slot.py``'s; the
engine reads and writes the slots on the device (``frost/kernel/gdp_open_chunk_f16.py``, ``frost/kernel/gdp_step_f16.py``)."""

import math
import numbers
from typing import Optional

import torch

from cudnn._buffer_utils import check_buffers_disjoint, tensor_byte_span
from ..frost.common.gdp_slot import BLOCK_TOKENS, DTYPE_CODES, KEY_DIM, LONG_BYTES, LONG_FROM, MAX_ROW_PITCH, MAX_SEQUENCES, MAX_TOKENS, STEPS, VALUE_DIM
from ..frost.common.gdp_slot import WINDOW_LONG_ROWS, row_pitch_served, slot_tables
from ..frost.common.gdp_slot import window_limit as slot_window_limit

OPEN_PIECE_ROWS = LONG_BYTES // (4 * KEY_DIM)  # rows of K fp32 values per head in an open_piece row: x, h and m of the slot's long region


def open_chunk_size(num_heads: int, num_v_heads: Optional[int] = None, num_k_heads: Optional[int] = None, long_sequences: bool = False) -> int:
    """Bytes of one slot's row of the ``open_chunk`` buffer for ``num_heads`` query heads (``num_v_heads`` value heads and
    ``num_k_heads`` key heads, each ``num_heads`` when ``None``).  The buffer is ``torch.uint8`` ``[N_pool, size]``, one
    row per row of the state pool.  ``long_sequences``: the row that also keeps the open piece of a sequence past
    ``LONG_FROM`` tokens; a buffer of the other size holds sequences up to that many."""
    H = int(num_heads)
    HV = H if num_v_heads is None else int(num_v_heads)
    HK = H if num_k_heads is None else int(num_k_heads)
    if min(H, HV, HK) < 1 or HK not in (H, HV):
        raise ValueError(f"gated_delta_product: open_chunk needs positive head counts with the k heads equal to the q or v heads, got {H}, {HV}, {HK}")
    return slot_tables(HK, HV, max(H, HV), bool(long_sequences)).size


def byte_span(t):
    """The ``[lo, hi)`` byte range a tensor addresses."""
    lo = t.data_ptr()
    return (lo, lo + t.numel() * t.element_size()) if t.is_contiguous() else tensor_byte_span(t)


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


def check_open_chunk(
    open_chunk, positions, q, k, v, g, beta, initial_state, state_indices, num_householder, use_qk_l2norm_in_kernel=False, others=(), given=None
) -> None:
    """Validate the slot operands of a call from their shapes, dtypes, strides and addresses; ``positions`` is the device
    tensor of :func:`device_positions` and ``others`` the call's further ``(name, tensor)`` operands that the kernels read.
    ``given``: the caller's ``(k, v, beta)`` where the launch reads a copy of one (a zero-stride view): the overlap check
    holds the tensors as given."""
    name = "gated_delta_product"
    if positions is None:
        raise ValueError(f"{name}: open_chunk requires positions (the tokens each sequence has consumed)")
    if state_indices is None or initial_state is None:
        raise ValueError(f"{name}: open_chunk requires the state pool (initial_state with state_indices): a slot is a pool row and a row of open_chunk")
    K, V = q.shape[-1], v.shape[-1]
    if int(num_householder) != STEPS or K != KEY_DIM or V != VALUE_DIM:
        raise ValueError(f"{name}: open_chunk holds rows of num_householder = {STEPS}, K = {KEY_DIM}, V = {VALUE_DIM}; got {num_householder}, {K}, {V}")
    if use_qk_l2norm_in_kernel:
        raise ValueError(f"{name}: open_chunk holds the k rows as given and replays them: normalize q and k before the call (use_qk_l2norm_in_kernel=False)")
    for label, tensor in (("q", q), ("g", g), ("beta", beta)):
        if dtype_name(tensor.dtype) not in DTYPE_CODES:
            raise TypeError(f"{name}: open_chunk cannot hold {label} of dtype {tensor.dtype}")
    H, HK, HV = q.shape[1], k.shape[-2], v.shape[-2]
    sizes = open_chunk_size(H, HV, HK), open_chunk_size(H, HV, HK, True)
    if initial_state.shape[0] < 1:
        raise ValueError(f"{name}: open_chunk needs a state pool of at least one row; got initial_state {tuple(initial_state.shape)}")
    if open_chunk.dtype != torch.uint8 or open_chunk.dim() != 2 or open_chunk.shape[0] != initial_state.shape[0] or open_chunk.shape[1] not in sizes:
        raise ValueError(
            f"{name}: open_chunk must be uint8 [N_pool, open_chunk_size] = [{initial_state.shape[0]}, {sizes[0]}] "
            f"(one row per state pool row; {sizes[1]} with long_sequences), got {open_chunk.dtype} {tuple(open_chunk.shape)}"
        )
    size = int(open_chunk.shape[1])
    if size == sizes[1] and any(label == "num_accepted_tokens" and tensor is not None for label, tensor in others):
        raise ValueError(f"{name}: {WINDOW_LONG_ROWS}")
    if open_chunk.device != q.device:
        raise ValueError(f"{name}: open_chunk must be on q's device ({q.device}); got {open_chunk.device}")
    if open_chunk.stride(1) != 1 or not row_pitch_served(open_chunk.stride(0), size) or open_chunk.data_ptr() % 16 or open_chunk.storage_offset() % 16:
        raise ValueError(
            f"{name}: open_chunk needs unit-stride rows that are 16-byte aligned, do not overlap and lie less than {MAX_ROW_PITCH} bytes apart, "
            f"got strides {tuple(open_chunk.stride())}"
        )
    N = state_indices.shape[0]
    if positions.dtype not in (torch.int32, torch.int64) or positions.dim() != 1 or positions.shape[0] != N:
        raise ValueError(f"{name}: positions must be [N] = [{N}] non-negative int32 or int64 token counts, got {positions.dtype} {tuple(positions.shape)}")
    if not 1 <= N <= MAX_SEQUENCES:
        raise ValueError(f"{name}: open_chunk serves calls of 1 to {MAX_SEQUENCES} sequences, got {N}")
    written = [("open_chunk", open_chunk), ("initial_state", initial_state)]
    k, v, beta = given or (k, v, beta)
    read = [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("state_indices", state_indices), ("positions", positions), *others]
    spans = [byte_span(t) for _, t in written + read if t is not None]
    for i in (0, 1):
        lo, hi = spans[i]
        if any(lo < other_hi and other_lo < hi for other_lo, other_hi in spans[i + 1 :]):
            check_buffers_disjoint(written, read, what=f"the slot kernels of {name}")


def device_positions(positions, state_indices, cu_seqlens, total, device, long_sequences=False, long_rows=False) -> torch.Tensor:
    """``positions`` as an int32 or int64 ``[N]`` tensor on ``device``.  A CUDA tensor is passed through and checked on the
    device alone.  Host values (a sequence or a CPU tensor) are checked here against ``cu_seqlens``, which is read back
    (one synchronization), and copied.  ``long_sequences``: the plan serves sequences past the first piece (rows of the
    long size, ``long_rows``, and a plan of the one-token step)."""
    name = "gated_delta_product"
    if positions is None:
        raise ValueError(f"{name}: open_chunk requires positions (the tokens each sequence has consumed)")
    if isinstance(positions, torch.Tensor) and (positions.is_floating_point() or positions.dtype == torch.bool):
        raise TypeError(f"{name}: positions must be integers, got {positions.dtype}")
    if isinstance(positions, torch.Tensor) and positions.is_cuda:
        return positions
    host = torch.as_tensor(positions)
    if host.is_floating_point() or host.dtype == torch.bool:
        raise TypeError(f"{name}: positions must be integers, got {host.dtype}")
    host = host.to(torch.int64)
    N = state_indices.shape[0] if state_indices is not None else -1
    if host.dim() != 1 or host.shape[0] != N or (N and int(host.min()) < 0):
        raise ValueError(f"{name}: positions must be [N] = [{N}] non-negative token counts, got shape {tuple(host.shape)}")
    cu = cu_seqlens.to("cpu", torch.int64)
    if cu.shape[0] != N + 1 or int(cu[0]) != 0 or int(cu[-1]) != total or (N and int((cu[1:] - cu[:-1]).min()) < 0):
        raise ValueError(f"{name}: cu_seqlens must rise from 0 to the {total} tokens of q over {N} sequences")
    limit = MAX_TOKENS if long_sequences else LONG_FROM
    if N and int((host + cu[1:] - cu[:-1]).max()) > limit:
        raise ValueError(
            f"{name}: open_chunk serves sequences of at most {limit} tokens"
            + (
                ""
                if long_sequences
                else (
                    " for this call's dtypes, gate form and head counts"
                    if long_rows
                    else " in rows of this size (a longer one takes rows of gated_delta_product_open_chunk_size(..., long_sequences=True))"
                )
            )
            + f", got {int((host + cu[1:] - cu[:-1]).max())}"
        )
    return host.to(device)


def check_span(
    open_piece, positions, q, k, v, g, beta, initial_state, state_indices, num_sequences, num_householder, use_qk_l2norm_in_kernel=False, others=(), given=None
) -> None:
    """Validate the carry operands of a span call (``positions`` without ``open_chunk``) from their shapes, dtypes, strides
    and addresses; ``positions`` is the device tensor of :func:`span_positions` and ``others`` the call's further
    ``(name, tensor)`` operands that the kernels read.  ``given``: the caller's ``(k, v, beta)`` where the launch reads a
    copy of one (a zero-stride view): the alignment checks hold the launch's operands, the overlap check the tensors as given."""
    name = "gated_delta_product"
    if state_indices is not None:
        raise ValueError(f"{name}: a span call (positions without open_chunk) takes one initial_state row per sequence, not a pool with state_indices")
    if initial_state is None or open_piece is None:
        raise ValueError(
            f"{name}: a span call (positions without open_chunk) requires initial_state and open_piece: the carry each sequence starts from and leaves"
        )
    K, V = q.shape[-1], v.shape[-1]
    if int(num_householder) != STEPS or K != KEY_DIM or V != VALUE_DIM:
        raise ValueError(f"{name}: a span call runs rows of num_householder = {STEPS}, K = {KEY_DIM}, V = {VALUE_DIM}; got {num_householder}, {K}, {V}")
    if use_qk_l2norm_in_kernel:
        raise ValueError(f"{name}: a span call runs the rows as given: normalize q and k before the call (use_qk_l2norm_in_kernel=False)")
    N, HO = int(num_sequences), max(q.shape[1], v.shape[-2])
    if not 1 <= N <= MAX_SEQUENCES:
        raise ValueError(f"{name}: a span call serves 1 to {MAX_SEQUENCES} sequences, got {N}")
    for label, tensor, shape in (("initial_state", initial_state, (N, HO, V, K)), ("open_piece", open_piece, (N, HO, OPEN_PIECE_ROWS, K))):
        dense = tuple(math.prod(shape[axis + 1 :]) for axis in range(4))  # by stride: is_contiguous passes any stride of a one-row axis
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape or tuple(tensor.stride()) != dense or tensor.data_ptr() % 16:
            raise ValueError(
                f"{name}: {label} of a span call must be a contiguous, 16-byte aligned float32 {list(shape)} tensor, "
                f"got {tensor.dtype} {tuple(tensor.shape)} with strides {tuple(tensor.stride())}"
            )
        if tensor.device != q.device:
            raise ValueError(f"{name}: {label} must be on q's device ({q.device}); got {tensor.device}")
    if positions.dtype not in (torch.int32, torch.int64) or positions.dim() != 1 or positions.shape[0] != N:
        raise ValueError(f"{name}: positions must be [N] = [{N}] non-negative int32 or int64 token counts, got {positions.dtype} {tuple(positions.shape)}")
    for label, tensor in (("q", q), ("g", g), ("beta", beta)):  # the chain's launch takes them at this alignment
        if tensor.data_ptr() % 16:
            raise ValueError(f"{name}: {label} of a span call must start at a 16-byte aligned address, got data_ptr % 16 = {tensor.data_ptr() % 16}")
    written = [("open_piece", open_piece), ("initial_state", initial_state)]
    k, v, beta = given or (k, v, beta)
    read = [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("positions", positions), *others]
    spans = [byte_span(t) for _, t in written + read if t is not None]
    for i in (0, 1):
        lo, hi = spans[i]
        if any(lo < other_hi and other_lo < hi for other_lo, other_hi in spans[i + 1 :]):
            check_buffers_disjoint(written, read, what=f"the span kernels of {name}")


def span_positions(positions, cu_seqlens, total, device, long_sequences=False) -> torch.Tensor:
    """``positions`` of a span call as an int32 or int64 ``[N]`` tensor on ``device``.  A CUDA tensor is passed through
    and checked on the device alone.  Host values (a sequence or a CPU tensor) are checked here against ``cu_seqlens``,
    which is read back (one synchronization), and copied.  ``long_sequences``: the plan serves sequences past the
    first piece (a plan of the one-token step)."""
    name = "gated_delta_product"
    if isinstance(positions, torch.Tensor) and (positions.is_floating_point() or positions.dtype == torch.bool):
        raise TypeError(f"{name}: positions must be integers, got {positions.dtype}")
    if isinstance(positions, torch.Tensor) and positions.is_cuda:
        return positions
    host = torch.as_tensor(positions)
    if host.is_floating_point() or host.dtype == torch.bool:
        raise TypeError(f"{name}: positions must be integers, got {host.dtype}")
    host = host.to(torch.int64)
    N = cu_seqlens.shape[0] - 1
    if host.dim() != 1 or host.shape[0] != N or (N and (int(host.min()) < 0 or int((host % BLOCK_TOKENS).max()) != 0)):
        raise ValueError(f"{name}: positions of a span call must be [N] = [{N}] non-negative multiples of {BLOCK_TOKENS} (a span starts on a block boundary)")
    cu = cu_seqlens.to("cpu", torch.int64)
    if int(cu[0]) != 0 or int(cu[-1]) != total or (N and int((cu[1:] - cu[:-1]).min()) < 0):
        raise ValueError(f"{name}: cu_seqlens must rise from 0 to the {total} tokens of q over {N} sequences")
    limit = MAX_TOKENS if long_sequences else LONG_FROM
    if N and bool((host > limit - (cu[1:] - cu[:-1])).any()):  # no sum: a position near 2^63 would wrap
        raise ValueError(
            f"{name}: a span call serves sequences of at most {limit} tokens"
            + ("" if long_sequences else " for this call's dtypes, gate form and head counts")
            + f", got positions up to {int(host.max())}"
        )
    return host.to(device)


def check_accepted(num_accepted_tokens, open_chunk, state_indices) -> None:
    """Validate the accepted counts of a window call from their metadata: an int32 ``[N]`` tensor, contiguous, on the
    slots' device.  Their values are checked on the device, against each slot's header."""
    name = "gated_delta_product"
    if open_chunk is None or state_indices is None:
        raise ValueError(f"{name}: num_accepted_tokens are the counts of a window call on open_chunk slots, so open_chunk is required")
    if not isinstance(num_accepted_tokens, torch.Tensor):
        raise TypeError(f"{name}: num_accepted_tokens must be a torch.Tensor, got {type(num_accepted_tokens).__name__}")
    if num_accepted_tokens.dtype != torch.int32:
        raise TypeError(f"{name}: num_accepted_tokens must be torch.int32, got {num_accepted_tokens.dtype}")
    N = state_indices.shape[0]
    if num_accepted_tokens.dim() != 1 or num_accepted_tokens.shape[0] != N or not num_accepted_tokens.is_contiguous():
        raise ValueError(
            f"{name}: num_accepted_tokens must be a contiguous [N] = [{N}] tensor (one count per sequence), "
            f"got {tuple(num_accepted_tokens.shape)} with strides {tuple(num_accepted_tokens.stride())}"
        )
    if num_accepted_tokens.device != open_chunk.device:
        raise ValueError(f"{name}: num_accepted_tokens must be on the slots' device ({open_chunk.device}); got {num_accepted_tokens.device}")


def window_limit(positions):
    """``63 - positions % 64``, and 64 where that is 0 tokens behind a block's last token: see
    :func:`cudnn.linear_attention.gated_delta_product_window_limit`."""
    if isinstance(positions, torch.Tensor):
        if positions.is_floating_point() or positions.dtype == torch.bool:
            raise TypeError(f"gated_delta_product_window_limit: positions must be integers, got {positions.dtype}")
        held = positions % BLOCK_TOKENS
        return torch.where(held == BLOCK_TOKENS - 1, BLOCK_TOKENS, BLOCK_TOKENS - 1 - held).to(positions.dtype)
    if isinstance(positions, numbers.Integral) and not isinstance(positions, bool):
        return slot_window_limit(int(positions))
    if isinstance(positions, bool) or not hasattr(positions, "__iter__"):
        raise TypeError(f"gated_delta_product_window_limit: positions must be an int, a sequence of ints or an integer tensor, got {type(positions).__name__}")
    return [slot_window_limit(int(position)) for position in positions]
