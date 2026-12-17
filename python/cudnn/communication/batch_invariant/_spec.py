# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The collectives, their operand shapes and the dtypes they add. Imports neither torch nor the CuTe DSL.

Shapes follow ``torch.distributed``: the leading dimension is the one split or concatenated, rank ``r`` owning rows
``[r * d, (r + 1) * d)``. ``root`` is a rank of the group, not a global rank.
"""

REDUCING = ("all_reduce", "reduce_scatter", "reduce")
COPYING = ("all_gather", "all_to_all", "broadcast", "gather", "scatter")
KINDS = REDUCING + COPYING
ROOTED = frozenset(("reduce", "broadcast", "gather", "scatter"))

# Element widths of the dtypes a reducing collective adds; the fold widens each to FP32 exactly.
REDUCE_BYTES = {"bf16": 2, "f16": 2, "f32": 4}


def output_dims(kind, dims, world):
    """Output dims for an input of ``dims`` on a group of ``world`` ranks. ValueError when the leading extent does not
    split into ``world`` equal parts where the collective splits it."""
    if kind not in KINDS:
        raise ValueError(f"unknown collective {kind!r}")
    dims = [int(d) for d in dims]
    if not dims:
        raise ValueError(f"{kind}: the input needs at least one dimension")
    lead = dims[0]
    if kind in ("reduce_scatter", "scatter", "all_to_all") and lead % world:
        raise ValueError(f"{kind}: the leading extent {lead} is not a multiple of the group size {world}")
    if kind in ("reduce_scatter", "scatter"):
        return [lead // world] + dims[1:]
    if kind in ("all_gather", "gather"):
        return [lead * world] + dims[1:]
    return dims


def writes_output(kind, rank, root):
    """Whether ``rank`` receives an output. reduce and gather deliver theirs to the root only."""
    return kind not in ("reduce", "gather") or rank == root


def reads_input(kind, rank, root):
    """Whether ``rank``'s input is read. broadcast and scatter read the root's only."""
    return kind not in ("broadcast", "scatter") or rank == root
