# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layout of one row of the ``open_chunk`` buffer of ``gated_delta_product(..., call_invariant=True)``: the caller-owned
half of a sequence's slot.  Importable without a tensor framework and without the CuTe DSL.

Under ``call_invariant`` a token's bytes do not depend on the call around it when the call starts at a 64-token block
boundary of the sequence.  A slot therefore keeps the fp32 state at the sequence's last block boundary (the caller's state
pool row) and, in one row of the uint8 ``open_chunk`` buffer, the inputs of the tokens behind that boundary (at most 63).
A call replays those tokens together with its own from the boundary state and returns the rows of its own tokens.

One row, for ``HK`` key heads, ``HV`` value heads and ``HO = max(H, HV)`` output heads (:func:`slot_size` bytes)::

    int64 position   tokens the slot holds (a negative value: the slot is invalid)
    int64 format     head counts and dtypes of the rows below
    k     [64, 3, HK, 128]  io dtype
    v     [64, 3, HV, 64]   io dtype
    beta  [64, 3, HO]       4 bytes per value reserved; the call's beta dtype
    g     [64, HO]          4 bytes per value reserved; the call's g dtype

Token ``t`` of the open block is row ``t`` of each table; rows at and behind the open count are zero.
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


class SlotTables(NamedTuple):
    """Byte offsets of the tables in a row, and the row's size."""

    k: int
    v: int
    beta: int
    g: int
    size: int


def slot_tables(heads_k: int, heads_v: int, heads_o: int) -> SlotTables:
    k = HEADER_BYTES
    v = k + BLOCK_TOKENS * STEPS * heads_k * KEY_DIM * IO_BYTES
    beta = v + BLOCK_TOKENS * STEPS * heads_v * VALUE_DIM * IO_BYTES
    g = beta + BLOCK_TOKENS * STEPS * heads_o * GATE_BYTES
    return SlotTables(k, v, beta, g, g + BLOCK_TOKENS * heads_o * GATE_BYTES)


def format_word(heads_k: int, heads_v: int, heads_o: int, io_dtype: str, g_dtype: str, beta_dtype: str) -> int:
    """The header's format word for these head counts and dtype names."""
    return heads_k | heads_v << 12 | heads_o << 24 | DTYPE_CODES[io_dtype] << 36 | DTYPE_CODES[g_dtype] << 40 | DTYPE_CODES[beta_dtype] << 44
