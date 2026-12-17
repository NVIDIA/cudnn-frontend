# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Placement: how one rank moves and folds the bytes of a collective. Imports neither torch nor the CuTe DSL.

Select the arithmetic from the collective alone and the placement from the size. Every placement of a reducing
collective folds each element over the same N contributions in the same order, so a placement changes time and
workspace, never bits:

- ``one_shot`` all-reduce gathers every rank's whole input into the workspace and folds all of it: one collective call,
  ``(N - 1) * B`` bytes received per rank, ``N * B`` bytes of workspace.
- ``two_shot`` all-reduce exchanges slices (all-to-all), folds this rank's slice into the output and gathers the folded
  slices in place: two calls, ``2 * (N - 1) / N * B`` bytes received, ``B`` bytes of workspace.
- ``direct`` is the one way every other collective runs.
"""

from dataclasses import dataclass

ONE_SHOT = "one_shot"
TWO_SHOT = "two_shot"
DIRECT = "direct"

# The fold reads and writes 16-byte vectors when a row's bytes are a multiple of 16, else one element at a time.
VEC_BYTES = 16
# The fold indexes vectors with 32-bit integers.
MAX_FOLD_ELEMS = 2**30

# A latency-bandwidth estimate standing in for measurements: microseconds per collective call, and bytes per
# microsecond received by one rank and read by the fold. A poor estimate costs time only: the bits do not depend on it.
_CALL_US = 10.0
_RECEIVE_BYTES_PER_US = 100e3
_FOLD_BYTES_PER_US = 2e6


@dataclass(frozen=True)
class Geometry:
    """One rank's part of one collective.

    The fold adds ``fold_rows`` contributions of ``fold_count`` elements, ``fold_pitch`` bytes apart in the workspace
    in group-rank order, into the output at byte offset ``fold_offset``. ``fold_rows == 0``: no fold on this rank."""

    placement: str
    workspace_bytes: int
    fold_rows: int = 0
    fold_count: int = 0
    fold_pitch: int = 0
    fold_offset: int = 0
    vec: int = 1


def _cost_us(calls, received, folded):
    return calls * _CALL_US + received / _RECEIVE_BYTES_PER_US + folded / _FOLD_BYTES_PER_US


def two_shot_eligible(world, elems, elem_bytes):
    """Equal slices whose bytes are whole fold vectors: each rank folds its slice in place in the output."""
    return world > 1 and elems % world == 0 and (elems // world * elem_bytes) % VEC_BYTES == 0


def all_reduce_placement(world, elems, elem_bytes):
    """The placement with the lower estimated time; ``one_shot`` when ``two_shot`` is not eligible."""
    if not two_shot_eligible(world, elems, elem_bytes):
        return ONE_SHOT
    nbytes = elems * elem_bytes
    one = _cost_us(1, (world - 1) * nbytes, world * nbytes)
    two = _cost_us(2, 2 * (world - 1) * nbytes // world, nbytes)
    return TWO_SHOT if two < one else ONE_SHOT


def _fold(placement, rows, count, elem_bytes, offset=0):
    if count >= MAX_FOLD_ELEMS:
        raise NotImplementedError(f"a fold of {count} elements exceeds the kernel's limit of {MAX_FOLD_ELEMS - 1}")
    pitch = count * elem_bytes
    vec = VEC_BYTES // elem_bytes if pitch % VEC_BYTES == 0 else 1
    return Geometry(placement, rows * pitch, rows, count, pitch, offset, vec)


def geometry(kind, world, rank, root, in_elems, out_elems, elem_bytes, placement=None):
    """This rank's :class:`Geometry`. ``placement`` pins an all-reduce placement (ValueError when ineligible); the
    other collectives have only ``direct``."""
    if kind != "all_reduce" and placement not in (None, DIRECT):
        raise ValueError(f"{kind} has only the {DIRECT!r} placement, not {placement!r}")
    if kind == "all_reduce":
        placement = placement or all_reduce_placement(world, in_elems, elem_bytes)
        if placement == ONE_SHOT:
            return _fold(ONE_SHOT, world, in_elems, elem_bytes)
        if placement != TWO_SHOT:
            raise ValueError(f"all_reduce placement must be {ONE_SHOT!r} or {TWO_SHOT!r}, not {placement!r}")
        if not two_shot_eligible(world, in_elems, elem_bytes):
            raise ValueError(f"two_shot all_reduce needs {world} equal slices of whole {VEC_BYTES}-byte vectors; got {in_elems} elements")
        part = in_elems // world
        return _fold(TWO_SHOT, world, part, elem_bytes, rank * part * elem_bytes)
    if kind == "reduce_scatter":
        return _fold(DIRECT, world, out_elems, elem_bytes)
    if kind == "reduce" and rank == root:
        return _fold(DIRECT, world, in_elems, elem_bytes)
    return Geometry(DIRECT, 0)
