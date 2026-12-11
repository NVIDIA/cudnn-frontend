# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The ``open_chunk`` buffer of ``gated_delta_product(..., call_invariant=True)``: the caller-owned half of a sequence's slot.

Under ``call_invariant`` a token's bytes do not depend on the call around it when the call starts at a 64-token block
boundary of the sequence.  A slot therefore keeps the fp32 state at the sequence's last block boundary (the caller's state
pool row) and, in one row of the uint8 ``open_chunk`` buffer, the inputs of the tokens behind that boundary (at most 63).
A call replays those tokens together with its own from the boundary state and returns the rows of its own tokens.

One row, for ``HK`` key heads, ``HV`` value heads and ``HO = max(H, HV)`` output heads (:func:`open_chunk_size` bytes)::

    int64 position   tokens the slot holds (a negative value: the slot is invalid)
    int64 format     head counts and dtypes of the rows below
    k     [64, 3, HK, 128]  io dtype
    v     [64, 3, HV, 64]   io dtype
    beta  [64, 3, HO]       4 bytes per value reserved; the call's beta dtype
    g     [64, HO]          4 bytes per value reserved; the call's g dtype

Token ``t`` of the open block is row ``t`` of each table; rows at and behind the open count are zero.
"""

import math
from typing import Callable, Optional

import torch

BLOCK_TOKENS = 64
STEPS, KEY_DIM, VALUE_DIM = 3, 128, 64
HEADER_BYTES = 16
GATE_BYTES = 4
INVALID_POSITION = -1
DTYPE_CODES = {torch.bfloat16: 1, torch.float16: 2, torch.float32: 3}


def open_chunk_size(num_heads: int, num_v_heads: Optional[int] = None, num_k_heads: Optional[int] = None) -> int:
    """Bytes of one slot's row of the ``open_chunk`` buffer for ``num_heads`` query heads (``num_v_heads`` value heads and
    ``num_k_heads`` key heads, each ``num_heads`` when ``None``).  The buffer is ``torch.uint8`` ``[N_pool, size]``, one
    row per row of the state pool."""
    H = int(num_heads)
    HV = H if num_v_heads is None else int(num_v_heads)
    HK = H if num_k_heads is None else int(num_k_heads)
    if min(H, HV, HK) < 1 or HK not in (H, HV):
        raise ValueError(f"gated_delta_product: open_chunk needs positive head counts with the k heads equal to the q or v heads, got {H}, {HV}, {HK}")
    HO = max(H, HV)
    token = STEPS * HK * KEY_DIM * 2 + STEPS * HV * VALUE_DIM * 2 + STEPS * HO * GATE_BYTES + HO * GATE_BYTES
    return HEADER_BYTES + BLOCK_TOKENS * token


def format_word(HK, HV, HO, io_dtype, g_dtype, beta_dtype) -> int:
    return HK | HV << 12 | HO << 24 | DTYPE_CODES[io_dtype] << 36 | DTYPE_CODES[g_dtype] << 40 | DTYPE_CODES[beta_dtype] << 44


def slot_tables(open_chunk, HK, HV, HO, io_dtype, g_dtype, beta_dtype):
    """``(header, (k, v, beta, g))``: typed views of the buffer, ``[N_pool, 2]`` int64 and ``[N_pool, 64, ...]`` each."""
    header = open_chunk[:, :HEADER_BYTES].view(torch.int64)
    tables = []
    start = HEADER_BYTES
    for shape, dtype, reserved in (
        ((STEPS, HK, KEY_DIM), io_dtype, 2),
        ((STEPS, HV, VALUE_DIM), io_dtype, 2),
        ((STEPS, HO), beta_dtype, GATE_BYTES),
        ((HO,), g_dtype, GATE_BYTES),
    ):
        values = BLOCK_TOKENS * math.prod(shape)
        used = values * torch.empty(0, dtype=dtype).element_size()
        tables.append(open_chunk[:, start : start + used].view(dtype).unflatten(1, (BLOCK_TOKENS, *shape)))
        start += values * reserved
    return header, tuple(tables)


def check_open_chunk(open_chunk, positions, q, k, v, g, beta, initial_state, state_indices, num_householder) -> torch.Tensor:
    """Validate the slot operands of a call and return ``positions`` as a CPU int64 ``[N]`` tensor."""
    name = "gated_delta_product"
    if positions is None:
        raise ValueError(f"{name}: open_chunk requires positions (the tokens each sequence has consumed)")
    if state_indices is None or initial_state is None:
        raise ValueError(f"{name}: open_chunk requires the state pool (initial_state with state_indices): a slot is a pool row and a row of open_chunk")
    K, V = q.shape[-1], v.shape[-1]
    if int(num_householder) != STEPS or K != KEY_DIM or V != VALUE_DIM:
        raise ValueError(f"{name}: open_chunk holds rows of num_householder = {STEPS}, K = {KEY_DIM}, V = {VALUE_DIM}; got {num_householder}, {K}, {V}")
    for label, tensor in (("q", q), ("g", g), ("beta", beta)):
        if tensor.dtype not in DTYPE_CODES:
            raise TypeError(f"{name}: open_chunk cannot hold {label} of dtype {tensor.dtype}")
    H, HK, HV = q.shape[1], k.shape[-2], v.shape[-2]
    size = open_chunk_size(H, HV, HK)
    if open_chunk.dtype != torch.uint8 or open_chunk.dim() != 2 or tuple(open_chunk.shape) != (initial_state.shape[0], size):
        raise ValueError(
            f"{name}: open_chunk must be uint8 [N_pool, open_chunk_size] = [{initial_state.shape[0]}, {size}] "
            f"(one row per state pool row), got {open_chunk.dtype} {tuple(open_chunk.shape)}"
        )
    if open_chunk.device != q.device:
        raise ValueError(f"{name}: open_chunk must be on q's device ({q.device}); got {open_chunk.device}")
    if open_chunk.stride(1) != 1 or open_chunk.stride(0) % 16 or open_chunk.stride(0) < size or open_chunk.data_ptr() % 16 or open_chunk.storage_offset() % 16:
        raise ValueError(f"{name}: open_chunk needs unit-stride rows that are 16-byte aligned and do not overlap, got strides {tuple(open_chunk.stride())}")
    if isinstance(positions, torch.Tensor) and (positions.is_floating_point() or positions.dtype == torch.bool):
        raise TypeError(f"{name}: positions must be integers, got {positions.dtype}")
    positions = torch.as_tensor(positions).to("cpu", torch.int64)
    N = state_indices.shape[0]
    if positions.dim() != 1 or positions.shape[0] != N or (N and int(positions.min()) < 0):
        raise ValueError(f"{name}: positions must be [N] = [{N}] non-negative token counts, got shape {tuple(positions.shape)}")
    return positions


def groups_within(sizes, limit):
    """Consecutive ``(first, last)`` index ranges of ``sizes`` whose sums stay within ``limit`` (one entry at least)."""
    out, first, held = [], 0, 0
    for index, size in enumerate(sizes):
        if index > first and held + size > limit:
            out.append((first, index))
            first, held = index, 0
        held += size
    if len(sizes) > first:
        out.append((first, len(sizes)))
    return out


def replay_open_chunk(
    run: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    open_chunk: torch.Tensor,
    positions: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    """The slot form of the forward; returns ``O`` for the call's tokens.

    Sequence ``i`` has ``positions[i]`` tokens behind it, ``positions[i] % 64`` of them open in row ``state_indices[i]``
    of ``open_chunk``, and its state at the block boundary in the same row of ``initial_state``.  The call's tokens run
    in up to three forwards from the pool, each starting at a block boundary: the tokens that close the open block
    (with the slot's rows in front of them), the further whole blocks, and the tokens left open, as one zero-padded
    block that does not write the pool.  The first two leave the pool row at the new last boundary; the tokens behind it
    are stored in the buffer.
    ``run(q, k, v, g, beta, cu_seqlens, state_indices, write_state)`` is the forward over the pool (token-major rows) and
    returns ``O``; a call of it, and a sequence, holds at most ``max_tokens`` tokens.  ``positions`` is
    :func:`check_open_chunk`'s.

    This version builds the replayed rows with gathers on the device (allocations per call) and reads ``cu_seqlens``
    back to the host (one synchronization per call).
    """
    name = "gated_delta_product"
    total, H, K = q.shape
    device = q.device
    HK, HV, HO = k.shape[-2], v.shape[-2], g.shape[-1]
    N = state_indices.shape[0]
    B = BLOCK_TOKENS
    k = k if k.dim() == 4 else k.unflatten(0, (total, STEPS))
    v = v if v.dim() == 4 else v.unflatten(0, (total, STEPS))
    beta = beta if beta.dim() == 3 else beta.unflatten(0, (total, STEPS))
    rows = (k, v, g, beta)
    header, (k_table, v_table, beta_table, g_table) = slot_tables(open_chunk, HK, HV, HO, q.dtype, g.dtype, beta.dtype)
    tables = (k_table, v_table, g_table, beta_table)
    word = format_word(HK, HV, HO, q.dtype, g.dtype, beta.dtype)

    cu = cu_seqlens.to("cpu", torch.int64)
    if cu.shape[0] != N + 1 or int(cu[0]) != 0 or int(cu[-1]) != total or (N and int((cu[1:] - cu[:-1]).min()) < 0):
        raise ValueError(f"{name}: cu_seqlens must rise from 0 to the {total} tokens of q over {N} sequences")
    first, length = cu[:-1], cu[1:] - cu[:-1]
    zero = torch.zeros_like(length)
    opened = positions % B
    blocks = (opened + length) // B
    close = torch.where((blocks > 0) & (opened > 0), B - opened, zero)
    whole = torch.where(blocks > 0, blocks * B - opened, zero) - close
    tail = length - close - whole
    restart = (blocks > 0) | (positions == 0)
    if N and int((positions + length).max()) > max_tokens:
        raise ValueError(
            f"{name}: open_chunk serves sequences of at most {max_tokens} tokens (a longer one runs a chain of pieces), got {int((positions + length).max())}"
        )

    host = []

    def stage(tensor):
        host.append(tensor.to(torch.int64).reshape(-1))
        return len(host) - 1

    def runs(counts, starts):
        """The tokens of each sequence's run of ``counts[i]`` tokens from ``starts[i]``: (sequence, token, rank in the run)."""
        sequence = torch.repeat_interleave(torch.arange(N), counts)
        rank = torch.arange(int(counts.sum())) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        return sequence, starts[sequence] + rank, rank

    plan_close = plan_whole = plan_tail = None
    closing = torch.nonzero(close).flatten()
    if closing.numel():
        sequence, token, rank = runs(close, first)
        member = (close > 0).cumsum(0) - 1
        plan_close = dict(members=stage(closing), token=stage(token), place=stage(member[sequence] * B + opened[sequence] + rank))
    running = torch.nonzero(whole).flatten()
    if running.numel():
        lengths = whole[running].tolist()
        groups = groups_within(lengths, max_tokens)
        bounds = torch.tensor([0, *lengths]).cumsum(0)
        token = runs(whole, first + close)[1]
        plan_whole = dict(
            members=stage(running),
            token=stage(token),
            span=(int(token[0]), int(token[-1]) + 1) if int(token[-1]) - int(token[0]) + 1 == token.numel() else None,
            groups=groups,
            bounds=bounds.tolist(),
            cu=[stage(bounds[a : b + 1] - bounds[a]) for a, b in groups],
        )
    restart_rows = torch.nonzero(restart).flatten()
    if int(tail.sum()):
        sequence, token, rank = runs(tail, first + close + whole)
        place = sequence * B + torch.where(restart, zero, opened)[sequence] + rank
        appended = ~restart[sequence]
        plan_tail = dict(
            token=stage(token),
            place=stage(place),
            appended_sequence=stage(sequence[appended]),
            appended_at=stage(place[appended] % B),
            appended_token=stage(token[appended]),
        )
    i_positions = stage(positions)
    i_next = stage(positions + length)
    i_sequence = stage(torch.repeat_interleave(torch.arange(N), length))
    i_restart = stage(restart_rows)
    staged = torch.cat(host).to(device)
    ends = torch.tensor([0, *(t.numel() for t in host)]).cumsum(0).tolist()

    def staged_at(index):
        return staged[ends[index] : ends[index + 1]]

    slots = state_indices.to(torch.int64)
    held = header.index_select(0, slots)
    seen = staged_at(i_positions)
    bad = (seen != 0) & ((held[:, 0] != seen) | (held[:, 1] != word))
    o = torch.empty(total, HO, VALUE_DIM, dtype=q.dtype, device=device)
    forwards = 0

    def forward(*operands):
        """``run``; behind the first one the call's slots are invalid until the call ends, so a call that fails later
        leaves them refusing every position but 0."""
        nonlocal forwards
        out = run(*operands)
        if not forwards:
            header.select(1, 0).index_fill_(0, slots, INVALID_POSITION)
        forwards += 1
        return out

    def run_blocks(member_slots, pool_rows, zero_rows, token, place, write_state):
        """One 64-token block per member: its slot's rows (zeros for ``zero_rows``, every member when ``None``) with the
        call's ``token`` rows at ``place``.  Writes their rows of ``O``; returns the blocks and the call's rows."""
        members = pool_rows.shape[0]
        block, picked = [], []
        for new, table in zip(rows, tables):
            if zero_rows is None:
                block.append(table.new_zeros(members, *table.shape[1:]))
            else:
                block.append(table.index_select(0, member_slots))
                if zero_rows.numel():
                    block[-1].index_fill_(0, zero_rows, 0)
            picked.append(new.index_select(0, token))
            block[-1].flatten(0, 1).index_copy_(0, place, picked[-1])
        block_q = q.new_zeros(members * B, H, K)
        block_q.index_copy_(0, place, q.index_select(0, token))
        pieces = []
        for a in range(0, members, max_tokens // B):
            b = min(a + max_tokens // B, members)
            cu_piece = torch.arange(b - a + 1, dtype=cu_seqlens.dtype, device=device) * B
            pieces.append(forward(block_q[a * B : b * B], *(t[a:b].flatten(0, 1) for t in block), cu_piece, pool_rows[a:b], write_state))
        o.index_copy_(0, token, (pieces[0] if len(pieces) == 1 else torch.cat(pieces)).index_select(0, place))
        return block, picked

    if plan_close is not None:
        members = staged_at(plan_close["members"])
        no_zero_rows = members[:0]
        token, place = staged_at(plan_close["token"]), staged_at(plan_close["place"])
        run_blocks(slots.index_select(0, members), state_indices.index_select(0, members), no_zero_rows, token, place, True)
    if plan_whole is not None:
        token = staged_at(plan_whole["token"])
        pool_rows = state_indices.index_select(0, staged_at(plan_whole["members"]))
        if plan_whole["span"] is None:
            whole_q, whole_rows = q.index_select(0, token), [new.index_select(0, token) for new in rows]
        else:
            lo, hi = plan_whole["span"]
            whole_q, whole_rows = q[lo:hi], [new[lo:hi] for new in rows]
        pieces = []
        for (a, b), cu_index in zip(plan_whole["groups"], plan_whole["cu"]):
            lo, hi = plan_whole["bounds"][a], plan_whole["bounds"][b]
            pieces.append(forward(whole_q[lo:hi], *(t[lo:hi] for t in whole_rows), staged_at(cu_index).to(cu_seqlens.dtype), pool_rows[a:b], True))
        o.index_copy_(0, token, pieces[0] if len(pieces) == 1 else torch.cat(pieces))

    restart_dev = staged_at(i_restart)
    restart_slots = slots.index_select(0, restart_dev)
    if plan_tail is not None:
        zero_rows = None if restart_rows.numel() == N else restart_dev
        block, picked = run_blocks(slots, state_indices, zero_rows, staged_at(plan_tail["token"]), staged_at(plan_tail["place"]), False)
        appended_token = staged_at(plan_tail["appended_token"])
        appended_slots = slots.index_select(0, staged_at(plan_tail["appended_sequence"]))
        appended_at = staged_at(plan_tail["appended_at"])
        for new, table, rows_b, rows_new in zip(rows, tables, block, picked):
            if restart_rows.numel() == N:
                table.index_copy_(0, restart_slots, rows_b)
            elif restart_rows.numel():
                table.index_copy_(0, restart_slots, rows_b.index_select(0, restart_dev))
                table.index_put_((appended_slots, appended_at), new.index_select(0, appended_token))
            else:
                table.index_put_((appended_slots, appended_at), rows_new)
    elif restart_rows.numel():
        for table in tables:
            table.index_fill_(0, restart_slots, 0)

    o.masked_fill_(bad.index_select(0, staged_at(i_sequence))[:, None, None], float("nan"))
    held = torch.stack([torch.where(bad, torch.full_like(seen, INVALID_POSITION), staged_at(i_next)), torch.full_like(seen, word)], dim=1)
    header.index_copy_(0, slots, held)
    return o
