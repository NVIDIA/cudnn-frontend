# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declaration-only workspace and pointer contracts for packed d128 backward."""

from .d128_contract import WORKSPACE_ALIGNMENT, WORKSPACE_SLACK, validate_accumulation_scale

ABI_VERSION = 1
IMPLEMENTATION = "accumulation_thd"
ORIGIN_PORTS = ("q", "k", "v", "o", "do", "dq", "dk", "dv", "stats")
RAGGED_ROLES = tuple("ragged_" + port for port in ORIGIN_PORTS)
Q_PORTS = frozenset({"q", "o", "do", "dq", "stats"})
KV_PORTS = frozenset({"k", "v", "dk", "dv"})
MAPS_PER_SEQUENCE = 7


def _align(value):
    return (value + WORKSPACE_ALIGNMENT - 1) // WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT


def workspace_offsets(batch, heads, t_q):
    """Byte offsets shared with the traced host; arithmetic also accepts Int64."""
    rounded = (t_q + 127) // 128 * 128
    delta = 4 * rounded * heads * 128
    meta = delta + 4 * rounded * heads
    origins = meta + _align(4 * (4 * batch + 4))
    maps = origins + _align(8 * len(ORIGIN_PORTS) * batch)
    total = maps + MAPS_PER_SEQUENCE * batch * 128
    return rounded, delta, meta, origins, maps, total


def workspace_layout(batch, heads, t_q):
    """Packed FP32 dQ/Delta, metadata, INT64 origins and per-sequence maps."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, t_q)):
        raise ValueError("d128 THD workspace dimensions must be positive integers")
    rounded, delta, meta, origins, maps, total = workspace_offsets(batch, heads, t_q)
    if total + WORKSPACE_SLACK > 2**63 - 1:
        raise ValueError("d128 THD workspace exceeds the signed pointer range")
    regions = (
        (0, (1, rounded, heads, 128), (rounded * heads * 128, heads * 128, 128, 1)),
        (delta, (1, heads, rounded), (heads * rounded, rounded, 1)),
        (meta, (4 * batch + 4,), (1,)),
        (origins, (len(ORIGIN_PORTS), batch), (batch, 1)),
        (maps, (MAPS_PER_SEQUENCE * batch * 16,), (1,)),
    )
    return regions, total + WORKSPACE_SLACK


def validate_stats_span(heads, row_capacity):
    """Match the full FP32 [T,H] or [1,H,pitch] prepared carrier span.

    Positive dimensions and packing are validated by the callers. HN pitch
    remains Int64; only the existing signed-pointer storage bound applies.
    """
    if heads * row_capacity * 4 > 2**63 - 1:
        raise ValueError("packed FP32 Stats span exceeds the signed pointer range")


def validate_launch(pointers, spans, workspace, workspace_bytes, scale, rows=None):
    """Validate all pointer relationships before setup can write any scratch.  ``rows`` (appended) gives per pointer an optional
    ``(pitch, width)`` in bytes for token-row views; a gradient whose extent meets another such view is accepted when their rows
    are disjoint."""
    validate_accumulation_scale(scale)
    if len(pointers) != 20 or len(spans) != 20:
        raise ValueError("d128 THD requires nine tensors, two lengths and nine optional offset slots")
    if workspace <= 0 or workspace % 16 or workspace + workspace_bytes > 2**63 - 1:
        raise ValueError("d128 THD requires aligned caller workspace within the signed pointer range")
    extents = []
    for pointer, span in zip(pointers, spans):
        if span == 0:
            if pointer is not None:
                raise ValueError("d128 THD received an operand absent from this specialization")
            extents.append(None)
            continue
        if pointer is None or pointer <= 0 or span <= 0 or pointer + span > 2**63 - 1:
            raise ValueError("d128 THD operand exceeds the signed pointer range")
        if pointer < workspace + workspace_bytes and workspace < pointer + span:
            raise ValueError("d128 THD caller workspace overlaps an operand")
        extents.append((pointer, pointer + span))
    rows = rows or ()
    for i in (6, 7, 8):
        lo, hi = extents[i]
        for j, extent in enumerate(extents):
            if i != j and extent is not None and lo < extent[1] and extent[0] < hi:
                if _rows_disjoint(pointers[i], pointers[j], rows[i] if i < len(rows) else None, rows[j] if j < len(rows) else None):
                    continue
                raise ValueError("d128 THD gradient output overlaps another operand or metadata")


def _rows_disjoint(a, b, row_a, row_b):
    """True when two token-row views share no byte: each ``(pitch, width)`` (bytes) covers ``width`` bytes every ``pitch``,
    so equal pitches with the start difference (mod pitch) clearing both widths never meet, e.g. the K and V halves of a
    ``[T, 2, H, D]`` record."""
    if row_a is None or row_b is None or row_a[0] != row_b[0]:
        return False
    pitch, wa, wb = row_a[0], row_a[1], row_b[1]
    if wa > pitch or wb > pitch:
        return False
    delta = (b - a) % pitch
    return wa <= delta and delta + wb <= pitch
