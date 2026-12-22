# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layout of one row of the ``open_chunk`` buffer of ``gated_delta_product(..., call_invariant=True)``: the caller-owned
half of a sequence's slot.  Importable without a tensor framework and without the CuTe DSL.

Under ``call_invariant`` a token's bytes do not depend on the call around it when the call starts at a 64-token block
boundary of the sequence.  A slot therefore keeps the fp32 state at the sequence's last block boundary (the caller's state
pool row) and, in one row of the uint8 ``open_chunk`` buffer, the inputs of the tokens behind that boundary (at most 63)
and what a one-token call needs of the open 64-row chunk.  A call of several tokens replays the open tokens together with
its own from the boundary state; a call of one token per sequence continues the open chunk (``kernel/gdp_step_f16.py``).

One row, for ``HK`` key heads, ``HV`` value heads and ``HO = max(H, HV)`` output heads (:func:`slot_tables`)::

    int64 position   tokens the slot holds (a negative value: the slot is invalid)
    int64 format     layout version, head counts and dtypes of the rows below, whether the step regions are kept
    k     [64, 3, HK, 128]  io dtype
    v     [64, 3, HV, 64]   io dtype
    beta  [64, 3, HO]       4 bytes per value reserved; the call's beta dtype
    g     [64, HO]          4 bytes per value reserved; the call's g dtype
    step  [HO, STEP_BYTES]  per head, the open chunk of the one-token step (``STEP_*`` offsets)
    long  [HO, LONG_BYTES]  per head, the open piece of a sequence past its first piece (``LONG_*`` offsets); a row of
                            the long size only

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
what lies behind them is not specified and never read (:func:`live_bytes`).

A row comes in two sizes (:func:`slot_tables`), and the size a call's buffer has says which the call serves.  A row
without the long region holds a sequence of up to ``LONG_FROM`` tokens.  A sequence past them is cut at the boundaries
of the anchored schedule (``common/piece_chain.py``), and the state behind a boundary is ``x @ m + h`` of the piece in
front of it: a row of the long size keeps that piece.  A head's long region, all fp32, holds the open piece at the
slot's last block boundary ``P``, live once ``P >= LONG_FROM``::

    x  [64, 128]   the state at the start of the open piece
    h  [64, 128]   the piece's state summary up to ``P`` (the recurrence from zero)
    m  [128, 128]  the piece's transition up to ``P`` (the recurrence without values from the identity)

On a boundary ``x`` is the pool row, ``h`` zero and ``m`` the identity.
"""

from typing import NamedTuple

BLOCK_TOKENS = 64
STEPS, KEY_DIM, VALUE_DIM = 3, 128, 64
HEADER_BYTES = 16
IO_BYTES = 2
GATE_BYTES = 4
INVALID_POSITION = -1
MAX_SEQUENCES = 4096  # sequences of one slot call
DTYPE_CODES = {"bfloat16": 1, "float16": 2, "float32": 3}
FORMAT_VERSION = 2
FORMAT_VERSION_LONG = 3  # a row with the long region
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
LONG_X = 0
LONG_H = LONG_X + VALUE_DIM * KEY_DIM * 4
LONG_M = LONG_H + VALUE_DIM * KEY_DIM * 4
LONG_BYTES = LONG_M + KEY_DIM * KEY_DIM * 4
LONG_FROM = 8192  # the anchored schedule's first boundary (piece_chain.ANCHOR_HI): the long region is live from there
MAX_TOKENS = (1 << 31) - 8192  # tokens a sequence over a slot holds: positions are int32 in the piece table


def block_start_rows(total_tokens: int, num_sequences: int) -> int:
    """Block starts a call of ``total_tokens`` tokens in ``num_sequences`` sequences can hold, however the tokens are
    split (a sequence of ``L`` tokens has ``ceil(L / 64)``): the rows of a ``train_states`` buffer."""
    return max(1, min(total_tokens, (total_tokens + (BLOCK_TOKENS - 1) * num_sequences) // BLOCK_TOKENS))


class SlotTables(NamedTuple):
    """Byte offsets of the tables in a row, and the row's size."""

    k: int
    v: int
    beta: int
    g: int
    step: int
    long: int
    size: int


def slot_tables(heads_k: int, heads_v: int, heads_o: int, long: bool = False) -> SlotTables:
    """The row's table offsets; ``long``: the row of the long size, with the heads' long regions at ``.long``."""
    k = HEADER_BYTES
    v = k + BLOCK_TOKENS * STEPS * heads_k * KEY_DIM * IO_BYTES
    beta = v + BLOCK_TOKENS * STEPS * heads_v * VALUE_DIM * IO_BYTES
    g = beta + BLOCK_TOKENS * STEPS * heads_o * GATE_BYTES
    step = g + BLOCK_TOKENS * heads_o * GATE_BYTES
    behind = step + heads_o * STEP_BYTES
    return SlotTables(k, v, beta, g, step, behind, behind + (heads_o * LONG_BYTES if long else 0))


MAX_ROW_PITCH = 1 << 33  # the long region is addressed in fp32 words of 31 bits


def row_pitch_served(pitch: int, size: int) -> bool:
    """Whether rows of ``size`` bytes may lie ``pitch`` bytes apart: 16-byte aligned, not overlapping, and near enough
    for the kernels' row strides."""
    return pitch % 16 == 0 and size <= pitch < MAX_ROW_PITCH


def format_word(heads_k: int, heads_v: int, heads_o: int, io_dtype: str, g_dtype: str, beta_dtype: str, long: bool = False) -> int:
    """The header's format word for these head counts and dtype names; ``long``: of a row of the long size."""
    return (
        heads_k
        | heads_v << 12
        | heads_o << 24
        | DTYPE_CODES[io_dtype] << 36
        | DTYPE_CODES[g_dtype] << 40
        | DTYPE_CODES[beta_dtype] << 44
        | (FORMAT_VERSION_LONG if long else FORMAT_VERSION) << 48
    )


def word_halves(word: int):
    """``(low, high)`` int32 halves of a format word for a launch: ``high * 2**32 + low`` is the word, with ``low`` signed."""
    low, high = word & 0xFFFFFFFF, word >> 32
    return (low - (1 << 32), high + 1) if low >= 1 << 31 else (low, high)


def live_bytes(
    position: int, heads_k: int, heads_v: int, heads_o: int, step: bool = True, g_bytes: int = GATE_BYTES, beta_bytes: int = GATE_BYTES, long: bool = False
):
    """The ``(offset, length)`` byte ranges of a row that are live at ``position`` tokens; ``step``: the step regions too;
    ``long``: a row of the long size."""
    tables = slot_tables(heads_k, heads_v, heads_o, long)
    held = position % BLOCK_TOKENS
    rows = held * STEPS
    spans = [(0, HEADER_BYTES)]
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
    if long and position - held >= LONG_FROM:
        spans.append((tables.long, heads_o * LONG_BYTES))
    return [span for span in spans if span[1]]
