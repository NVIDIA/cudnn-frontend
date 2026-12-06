# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declaration-only workspace and pointer contracts for the packed SM100 backward bodies (d128 / d192 half, the FP8 pair)."""

from cudnn.frost.tile_dsl.constants import THD_WORK_META_WORDS

from .d128_contract import WORKSPACE_ALIGNMENT, WORKSPACE_SLACK, validate_accumulation_scale, validate_signed_scale

ABI_VERSION = 2
IMPLEMENTATION = "accumulation_thd"
ORIGIN_PORTS = ("q", "k", "v", "o", "do", "dq", "dk", "dv", "stats")
RAGGED_ROLES = tuple("ragged_" + port for port in ORIGIN_PORTS)
# The MXFP8 backward binds four more ragged payloads (the transposed quantizations and the bf16 dO): they extend the table as rows
# 9-12 on that row only, so the nine rows and every nine-row artifact keep their layout.
MXFP8_EXTRA_ORIGIN_PORTS = ("q_T", "k_T", "do_T", "do_f16")
ORIGIN_PORTS_MXFP8 = ORIGIN_PORTS + MXFP8_EXTRA_ORIGIN_PORTS
RAGGED_ROLES_MXFP8 = tuple("ragged_" + port for port in ORIGIN_PORTS_MXFP8)
Q_PORTS = frozenset({"q", "o", "do", "dq", "stats", "q_T", "do_T", "do_f16"})
KV_PORTS = frozenset({"k", "v", "dk", "dv", "k_T"})
MAPS_PER_SEQUENCE = 7


def _align(value):
    return (value + WORKSPACE_ALIGNMENT - 1) // WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT


def workspace_offsets(batch, heads, t_q, dq_width=128):
    """Byte offsets shared with the traced host; arithmetic also accepts Int64.  ``dq_width`` is the FP32 dQ accumulator's
    width (0: the body writes dQ in place and the carve starts at delta)."""
    rounded = (t_q + 127) // 128 * 128
    delta = 4 * rounded * heads * dq_width
    meta = delta + 4 * rounded * heads
    origins = meta + _align(4 * THD_WORK_META_WORDS(batch))
    maps = origins + _align(8 * len(ORIGIN_PORTS) * batch)
    total = maps + MAPS_PER_SEQUENCE * batch * 128
    return rounded, delta, meta, origins, maps, total


def workspace_layout(batch, heads, t_q, dq_width=128):
    """Packed FP32 dQ (``dq_width`` > 0) / Delta, metadata, INT64 origins and per-sequence maps."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, t_q)):
        raise ValueError("THD workspace dimensions must be positive integers")
    rounded, delta, meta, origins, maps, total = workspace_offsets(batch, heads, t_q, dq_width)
    if total + WORKSPACE_SLACK > 2**63 - 1:
        raise ValueError("THD workspace exceeds the signed pointer range")
    dq = ((0, (1, rounded, heads, dq_width), (rounded * heads * dq_width, heads * dq_width, dq_width, 1)),) if dq_width else ()
    regions = dq + (
        (delta, (1, heads, rounded), (heads * rounded, rounded, 1)),
        (meta, (THD_WORK_META_WORDS(batch),), (1,)),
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


def validate_bounds(batch, heads, max_sq, max_skv, t_q, t_kv, t_q_phys, t_kv_phys, width, dq_width):
    """Declaration bounds for the compact prefixes, the 3D launch and the TMA pitches of ``width``-element rows (``dq_width``:
    the FP32 dQ accumulator's, 0 = none)."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, max_sq, max_skv, t_q, t_kv, t_q_phys, t_kv_phys)):
        raise ValueError("THD requires positive integer dimensions and capacities")
    if max(max_sq, max_skv) > 2**31 - 128:
        raise ValueError("THD sequence envelope exceeds safe Int32 tile rounding")
    if batch > 65535 or heads > 65535 or batch * heads * ((max(max_sq, max_skv) + 127) // 128) > 2**31 - 1:
        raise ValueError("THD launch envelope exceeds the grid or Int32 work-id range")
    if max(t_q, t_kv) > 2**31 - 1:
        raise ValueError("THD compact packed capacity exceeds the Int32 prefix ABI")
    if ((t_kv + 127) // 128 + batch) * heads > 2**31 - 1:
        raise ValueError("THD launch units exceed the grid or Int32 work-id range")
    if max(t_q_phys, t_kv_phys) > 2**32 - 1:
        raise ValueError("THD physical token capacity exceeds the tensor-map dimension range")
    if max(t_q_phys, t_kv_phys) * heads * width * 2 >= 2**40:
        raise ValueError("THD physical BSHD byte stride exceeds the tensor-map stride range")
    if ((t_q + 127) // 128 * 128) * heads * dq_width * 4 >= 2**40:
        raise ValueError("THD FP32 dQ byte stride exceeds the tensor-map stride range")


def validate_launch(pointers, spans, workspace, workspace_bytes, scale, n_offsets=len(ORIGIN_PORTS), rows=None, *, signed_scale=False):
    """Validate the scale and all pointer relationships before setup can write any scratch.  ``n_offsets`` (appended) is the
    origin table's length: nine, or the MXFP8 row's thirteen.  ``rows`` (appended) gives per pointer an optional ``(pitch, width)``
    in bytes for token-row views; a gradient whose extent meets another such view is accepted when their rows are disjoint.
    ``signed_scale``: the body serves any finite attn_scale, zero and negative included."""
    (validate_signed_scale if signed_scale else validate_accumulation_scale)(scale)
    if len(pointers) != 11 + n_offsets or len(spans) != 11 + n_offsets:
        raise ValueError(f"THD requires nine tensors, two lengths and {n_offsets} optional offset slots")
    if workspace <= 0 or workspace % 16 or workspace + workspace_bytes > 2**63 - 1:
        raise ValueError("THD requires aligned caller workspace within the signed pointer range")
    extents = []
    for pointer, span in zip(pointers, spans):
        if span == 0:
            if pointer is not None:
                raise ValueError("THD received an operand absent from this specialization")
            extents.append(None)
            continue
        if pointer is None or pointer <= 0 or span <= 0 or pointer + span > 2**63 - 1:
            raise ValueError("THD operand exceeds the signed pointer range")
        if pointer < workspace + workspace_bytes and workspace < pointer + span:
            raise ValueError("THD caller workspace overlaps an operand")
        extents.append((pointer, pointer + span))
    rows = rows or ()
    for i in (6, 7, 8):
        lo, hi = extents[i]
        for j, extent in enumerate(extents):
            if i != j and extent is not None and lo < extent[1] and extent[0] < hi:
                if _rows_disjoint(pointers[i], pointers[j], rows[i] if i < len(rows) else None, rows[j] if j < len(rows) else None):
                    continue
                raise ValueError("THD gradient output overlaps another operand or metadata")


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
