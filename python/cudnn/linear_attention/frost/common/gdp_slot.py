# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layout of one row of the ``open_chunk`` buffer of ``gated_delta_product(..., call_invariant=True)``: the caller-owned
half of a sequence's slot.  Importable without a tensor framework and without the CuTe DSL.

Under ``call_invariant`` a token's bytes do not depend on the call around it when the call starts at a 64-token block
boundary of the sequence.  A slot therefore keeps the fp32 state at the sequence's last block boundary (the caller's state
pool row) and, in one row of the uint8 ``open_chunk`` buffer, the inputs of the tokens behind that boundary (at most 63)
and what a one-token call needs of the open 64-row chunk.  A call of several tokens replays the open tokens together with
its own from the boundary state; a call of one token per sequence continues the open chunk (``kernel/gdp_step_f16.py``).
A window call (``num_accepted_tokens``) starts ``num_accepted_tokens`` tokens behind the row's window word and drops
the tokens the slot holds behind that position (:func:`window_limit` bounds the drafts that stay droppable); a sequence
it brings no token keeps its slot as it is (at position 0 it restarts).

One row, for ``HK`` key heads, ``HV`` value heads and ``HO = max(H, HV)`` output heads (:func:`slot_tables`)::

    int64 position   tokens the slot holds (a negative value: the slot is invalid)
    int64 format     layout version, head counts and dtypes of the rows below, whether the step regions are kept
    k     [64, 3, HK, 128]  io dtype
    v     [64, 3, HV, 64]   io dtype
    beta  [64, 3, HO]       4 bytes per value reserved; the call's beta dtype
    g     [64, HO]          4 bytes per value reserved; the call's g dtype
    step  [HO, STEP_BYTES]  per head, the open chunk of the one-token step (``STEP_*`` offsets)
    int64 window     the first token of the slot's last window call: the next window call starts behind it by the
                     count of tokens it keeps
    int64 held       the count that call left the slot at; the window word counts while the slot still holds it (a
                     call without counts that brings tokens moves the slot on, and then a window call starts at the
                     count the slot holds, with a count of 1).  A call without counts that brings tokens to
                     position 0 writes the window word invalid, so the count it reaches cannot revive the pair
    48 bytes reserved (the tables in front keep the offsets and the row its alignment of layout version 2)

Token ``t`` of the open block is row ``t`` of each table.  A head's step region::

    int64 position   tokens this head's region holds (the header's count once a call is done)
    int64 claim      the sequence of the last one-token call that took the head (shows a second sequence on the slot)
    log   [64]       fp32 log2 gate of each open token
    beta  [192]      fp32 beta of each open row
    state_bf [16, 64, 8]  io dtype, the state at the start of the open chunk, rounded, by blocks of 8 columns
    state    [16, 64, 8]  fp32, the state at the start of the open chunk when that is not the block's (the pool row holds it)
    factor   [64, 64]   io dtype, the chunk factor's rows
    y        [64, 64]   io dtype
    u_bf     [64, 64]   io dtype

With ``o`` open tokens the open chunk is ``3 o // 64`` and holds ``3 o % 64`` rows.  Live are the tables' rows of the open
tokens, ``state_bf``, ``state`` behind the block's first chunk and the open chunk's rows of ``factor``, ``y`` and ``u_bf``;
what lies behind them is not specified and never read (:func:`live_bytes`).  The live bytes are those one call over the
sequence leaves, however it was cut into calls; the window word is not among them.
"""

from typing import NamedTuple

BLOCK_TOKENS = 64
STEPS, KEY_DIM, VALUE_DIM = 3, 128, 64
HEADER_BYTES = 16
TAIL_BYTES = 64  # the window and held words and reserved bytes behind the step regions
IO_BYTES = 2
GATE_BYTES = 4
INVALID_POSITION = -1
MAX_SEQUENCES = 4096  # sequences of one slot call
WINDOW_STEP_TOKENS = 8  # a window call of at most this many tokens per sequence, on average, steps them; a longer one replays
DTYPE_CODES = {"bfloat16": 1, "float16": 2, "float32": 3}
FORMAT_VERSION = 3
FORMAT_STEP = 1 << 52  # set by a plan that keeps the step regions
CHUNK_ROWS = 64
STEP_POSITION = 0
STEP_CLAIM = 8
STEP_LOG = 16
STEP_BETA = STEP_LOG + BLOCK_TOKENS * 4
STEP_STATE_BF = STEP_BETA + BLOCK_TOKENS * STEPS * 4
STEP_STATE = STEP_STATE_BF + VALUE_DIM * KEY_DIM * IO_BYTES
STEP_FACTOR = STEP_STATE + VALUE_DIM * KEY_DIM * 4
STEP_Y = STEP_FACTOR + CHUNK_ROWS * CHUNK_ROWS * IO_BYTES
STEP_U_BF = STEP_Y + CHUNK_ROWS * VALUE_DIM * IO_BYTES
STEP_BYTES = STEP_U_BF + CHUNK_ROWS * VALUE_DIM * IO_BYTES


class SlotTables(NamedTuple):
    """Byte offsets of the tables in a row, and the row's size."""

    k: int
    v: int
    beta: int
    g: int
    step: int
    window: int
    size: int


def slot_tables(heads_k: int, heads_v: int, heads_o: int) -> SlotTables:
    k = HEADER_BYTES
    v = k + BLOCK_TOKENS * STEPS * heads_k * KEY_DIM * IO_BYTES
    beta = v + BLOCK_TOKENS * STEPS * heads_v * VALUE_DIM * IO_BYTES
    g = beta + BLOCK_TOKENS * STEPS * heads_o * GATE_BYTES
    step = g + BLOCK_TOKENS * heads_o * GATE_BYTES
    window = step + heads_o * STEP_BYTES
    return SlotTables(k, v, beta, g, step, window, window + TAIL_BYTES)


def slot_operand_refusal(ports, sequences: int, heads_k: int, heads_v: int, heads_o: int):
    """Why the declared slot operands are not a slot call's of ``sequences`` sequences, or ``None``.  ``ports`` maps a
    port to its ``(dtype name, dims)``: the kernels index ``positions`` and ``num_accepted_tokens`` by sequence and write
    a row of ``open_chunk`` through its last byte for every row of the state pool."""
    size = slot_tables(heads_k, heads_v, heads_o).size
    pool = ports.get("initial_state")
    pool_rows = pool[1][0] if pool is not None and pool[1] else 0
    dtype, dims = ports.get("open_chunk", (None, ()))
    if dtype != "UINT8" or tuple(dims) != (pool_rows, size) or pool_rows < 1:
        return f"open_chunk must be uint8 [N_pool, open_chunk_size] = [{pool_rows}, {size}] (one row per state pool row), got {dtype} {list(dims)}"
    for port, wants in (("positions", ("INT32", "INT64")), ("state_indices", ("INT32", "INT64")), ("num_accepted_tokens", ("INT32",))):
        if port not in ports:
            continue
        dtype, dims = ports[port]
        if dtype not in wants or tuple(dims) != (sequences,):
            return f"{port} must be {' or '.join(w.lower() for w in wants)} [N] = [{sequences}] (one per sequence of cu_seqlens), got {dtype} {list(dims)}"
    return None


def slot_binding_refusal(open_chunk, address: int, pool, per_sequence, sequences: int, size: int):
    """Why the bound slot operands are not the ones the plan was built for, or ``None``: a buffer smaller than its
    declaration keeps its own extents, and rows closer than their size would share bytes."""
    shape, stride = open_chunk.shape, open_chunk.stride()
    rows = int(pool.shape[0])
    if len(shape) != 2 or int(shape[0]) != rows or int(shape[1]) != size or int(stride[1]) != 1 or int(stride[0]) < size or int(stride[0]) % 16 or address % 16:
        return (
            f"open_chunk must be bound as [N_pool, open_chunk_size] = [{rows}, {size}] rows of unit stride, 16-byte aligned and "
            f"not overlapping, got {[int(extent) for extent in shape]} with strides {[int(step) for step in stride]} at address % 16 = {address % 16}"
        )
    for port, buffer in per_sequence:
        if len(buffer.shape) != 1 or int(buffer.shape[0]) != sequences:
            return f"{port} must be bound as [N] = [{sequences}] (one per sequence), got {[int(extent) for extent in buffer.shape]}"
    return None


ITEM_BYTES = {"UINT8": 1, "INT8": 1, "HALF": 2, "BFLOAT16": 2, "INT32": 4, "FLOAT": 4, "INT64": 8}
DTYPE_BYTES = {"uint8": 1, "int8": 1, "bool": 1, "float16": 2, "bfloat16": 2, "int32": 4, "float32": 4, "int64": 8, "float64": 8}


def byte_span(address: int, buffer, item: int):
    """The ``[lo, hi)`` bytes a bound buffer of ``item``-byte elements addresses (strides in elements, none negative)."""
    reach = 0
    for extent, step in zip(buffer.shape, buffer.stride()):
        if int(extent) == 0:
            return address, address
        reach += (int(extent) - 1) * int(step)
    return address, address + (reach + 1) * item


def slot_overlap_refusal(written, read):
    """Why a slot call cannot run on these buffers, or ``None``: the kernels write the slot rows and the state pool
    while they read every other operand.  Entries are ``(port, (lo, hi))``."""
    for i, (name, (lo, hi)) in enumerate(written):
        for other, (other_lo, other_hi) in written[i + 1 :] + read:
            if lo < other_hi and other_lo < hi:
                return f"{name} is written by the slot kernels and must not share bytes with {other}"
    return None


SLOT_OVERRIDES = "a slot call takes each operand's extents from the buffer bound, so execute-time shape or stride overrides are not supported"


def slot_pack_refusal(pack, bindings, views, device: int):
    """Why a slot call cannot run on this variant pack, or ``None``.  ``bindings`` are the plan's ``(port, operand index,
    declared dims, declared dtype name)`` and ``views`` the operands as bound.  The kernels index every operand by its
    declared extents, so each must be bound with them, in the declared dtype, as CUDA storage of the plan's device that
    holds the bytes those extents reach (a buffer smaller than its declaration keeps its own extents)."""
    for (port, index, dims, dtype), view in zip(bindings, views):
        if tuple(pack.observed_device(index)) not in ((-1, -1), (2, device)):
            return f"{port} must be CUDA storage on cuda:{device}"
        shape = tuple(int(extent) for extent in view.shape)
        bound = str(view.dtype).split(".")[-1]
        if (dims and shape != dims) or (dtype is not None and bound != dtype):
            return f"{port} must be bound as {dtype or bound} {list(dims or shape)} (its declaration), got {bound} {list(shape)}"
        observed = pack.observed_bytes(index)
        if observed < 0 or not all(shape):
            continue
        steps = view.stride()
        span = (1 + sum((extent - 1) * int(step) for extent, step in zip(shape, steps))) * DTYPE_BYTES.get(bound, 1)
        if min(steps, default=0) < 0 or observed < span:
            return f"{port} is bound with extents {list(shape)} and strides {[int(step) for step in steps]} that reach {span} bytes of storage that holds {observed}"
    return None


def format_word(heads_k: int, heads_v: int, heads_o: int, io_dtype: str, g_dtype: str, beta_dtype: str) -> int:
    """The header's format word for these head counts and dtype names."""
    return (
        heads_k
        | heads_v << 12
        | heads_o << 24
        | DTYPE_CODES[io_dtype] << 36
        | DTYPE_CODES[g_dtype] << 40
        | DTYPE_CODES[beta_dtype] << 44
        | FORMAT_VERSION << 48
    )


def word_halves(word: int):
    """``(low, high)`` int32 halves of a format word for a launch: ``high * 2**32 + low`` is the word, with ``low`` signed."""
    low, high = word & 0xFFFFFFFF, word >> 32
    return (low - (1 << 32), high + 1) if low >= 1 << 31 else (low, high)


def live_bytes(position: int, heads_k: int, heads_v: int, heads_o: int, step: bool = True, g_bytes: int = GATE_BYTES, beta_bytes: int = GATE_BYTES):
    """The ``(offset, length)`` byte ranges of a row that are live at ``position`` tokens; ``step``: the step regions too."""
    tables = slot_tables(heads_k, heads_v, heads_o)
    held = position % BLOCK_TOKENS
    rows = held * STEPS
    spans = [(0, HEADER_BYTES)]  # the window word behind the tables tells of the last call, not of the sequence
    spans.append((tables.k, rows * heads_k * KEY_DIM * IO_BYTES))
    spans.append((tables.v, rows * heads_v * VALUE_DIM * IO_BYTES))
    spans.append((tables.beta, rows * heads_o * beta_bytes))
    spans.append((tables.g, held * heads_o * g_bytes))
    if step:
        fill = rows % CHUNK_ROWS
        for head in range(heads_o):
            base = tables.step + head * STEP_BYTES
            spans.append((base + STEP_POSITION, 8))
            spans.append((base + STEP_LOG, held * 4))
            spans.append((base + STEP_BETA, rows * 4))
            spans.append((base + STEP_STATE_BF, (STEP_FACTOR if rows >= CHUNK_ROWS else STEP_STATE) - STEP_STATE_BF))
            for offset, width in ((STEP_FACTOR, CHUNK_ROWS * IO_BYTES), (STEP_Y, VALUE_DIM * IO_BYTES), (STEP_U_BF, VALUE_DIM * IO_BYTES)):
                spans.append((base + offset, fill * width))
    return [span for span in spans if span[1]]


def window_limit(position: int) -> int:
    """The most tokens a window call at ``position`` may hold for every token behind its first to stay droppable: none of
    them may close the sequence's 64-token block (the first token is committed and may)."""
    held = position % BLOCK_TOKENS
    return BLOCK_TOKENS if held == BLOCK_TOKENS - 1 else BLOCK_TOKENS - 1 - held
