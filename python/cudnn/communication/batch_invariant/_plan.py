# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One rank's plan for one collective: the execute path shared by ``cudnn.ops`` and the graph engine.

A plan is built from host facts only (shape, dtype, group, root) and runs on device addresses: the input, the output
and a workspace of :attr:`CollectivePlan.workspace_bytes` bytes, 16-byte aligned. When the plan folds 16-byte vectors
(``geometry.vec > 1``) the output must be 16-byte aligned too.
"""

from dataclasses import dataclass
from typing import Any, Optional

from cudnn._torch_stream import device_context, stream_context

from . import _transport
from ._schedule import ONE_SHOT, TWO_SHOT, Geometry, geometry
from ._spec import REDUCE_BYTES, ROOTED, output_dims, reads_input, writes_output

NAME = "batch_invariant_collective"


def require_fold_dsl(device):
    """Raise ImportError naming the version when the CuTe DSL cannot compile the fold for ``device``."""
    from cudnn.quantize.batch_invariant.api import _require_cutedsl

    _require_cutedsl(NAME, device)


@dataclass(frozen=True)
class CollectivePlan:
    kind: str
    group: Any
    rank: int
    world: int
    root: int
    dtype: str  # a REDUCE_BYTES key for a reducing collective, "bytes" for a copying one
    in_bytes: int
    out_bytes: int
    geometry: Geometry
    fold: Optional[Any]
    device: int

    @property
    def workspace_bytes(self) -> int:
        return self.geometry.workspace_bytes

    @property
    def writes_output(self) -> bool:
        return writes_output(self.kind, self.rank, self.root)

    @property
    def reads_input(self) -> bool:
        return reads_input(self.kind, self.rank, self.root)

    def run(self, x: int, y: int, workspace: int, stream: int) -> None:
        """Run on ``stream``. ``x`` / ``y`` / ``workspace`` are device addresses; ``y`` is ignored on a rank that
        receives no output, ``workspace`` when the plan needs none."""
        if self.in_bytes == 0:
            return  # every rank holds the same (empty) shape, so every rank skips
        with device_context(self.device), stream_context(stream, self.device):
            self._run(x, y, workspace, stream)

    def _run(self, x, y, workspace, stream):
        kind, geo, group, device = self.kind, self.geometry, self.group, self.device
        view = _transport.view
        root = _transport.global_rank(group, self.root)
        if kind == "all_gather":
            _transport.all_gather(view(y, self.out_bytes, device), view(x, self.in_bytes, device), group)
        elif kind == "all_to_all":
            _transport.all_to_all(view(y, self.out_bytes, device), view(x, self.in_bytes, device), group)
        elif kind == "broadcast":
            out = view(y, self.out_bytes, device)
            if self.rank == self.root and x != y:
                out.copy_(view(x, self.in_bytes, device))
            _transport.broadcast(out, root, group)
        elif kind == "gather":
            outs = list(view(y, self.out_bytes, device).chunk(self.world)) if self.rank == self.root else None
            _transport.gather(view(x, self.in_bytes, device), outs, root, group)
        elif kind == "scatter":
            ins = list(view(x, self.in_bytes, device).chunk(self.world)) if self.rank == self.root else None
            _transport.scatter(view(y, self.out_bytes, device), ins, root, group)
        elif kind == "reduce":
            rows = list(view(workspace, geo.workspace_bytes, device).chunk(self.world)) if self.rank == self.root else None
            _transport.gather(view(x, self.in_bytes, device), rows, root, group)
            if rows is not None:
                self.fold(workspace, geo.fold_pitch, geo.fold_rows, y, geo.fold_count, stream)
        elif kind == "reduce_scatter":
            _transport.all_to_all(view(workspace, geo.workspace_bytes, device), view(x, self.in_bytes, device), group)
            self.fold(workspace, geo.fold_pitch, geo.fold_rows, y, geo.fold_count, stream)
        elif geo.placement == ONE_SHOT:
            _transport.all_gather(view(workspace, geo.workspace_bytes, device), view(x, self.in_bytes, device), group)
            self.fold(workspace, geo.fold_pitch, geo.fold_rows, y, geo.fold_count, stream)
        else:  # two-shot all-reduce: fold this rank's slice into the output, then gather the folded slices in place
            assert geo.placement == TWO_SHOT
            _transport.all_to_all(view(workspace, geo.workspace_bytes, device), view(x, self.in_bytes, device), group)
            self.fold(workspace, geo.fold_pitch, geo.fold_rows, y + geo.fold_offset, geo.fold_count, stream)
            out = view(y, self.out_bytes, device)
            _transport.all_gather(out, out[geo.fold_offset : geo.fold_offset + geo.fold_pitch], group)


def make_plan(kind, group, root, dtype, elem_bytes, in_dims, device, placement=None) -> CollectivePlan:
    """The plan for ``kind`` over ``group`` with an input of ``in_dims`` elements of ``elem_bytes`` bytes.

    ``dtype`` names the element type of a reducing collective (``bf16``, ``f16``, ``f32``); a copying collective moves
    bytes and ignores it. ``placement`` pins an all-reduce placement (tests); None lets the size choose it. Compiles the
    fold on first use, after checking the CuTe DSL; ImportError names the version when the DSL cannot."""
    rank, world = _transport.membership(group)
    if kind in ROOTED:
        if isinstance(root, bool) or not isinstance(root, int) or not 0 <= root < world:
            raise ValueError(f"{kind}: root must be a rank of the group, 0 <= root < {world}; got {root!r}")
    elif root not in (None, 0):
        raise ValueError(f"{kind} takes no root")
    root = root or 0
    out_dims = output_dims(kind, in_dims, world)
    in_elems = out_elems = 1
    for d in in_dims:
        in_elems *= int(d)
    for d in out_dims:
        out_elems *= int(d)
    reducing = kind in ("all_reduce", "reduce_scatter", "reduce")
    if reducing and REDUCE_BYTES.get(dtype) != elem_bytes:
        raise ValueError(f"{kind} adds bf16, f16 or f32 elements; got {dtype!r}")
    geo = geometry(kind, world, rank, root, in_elems, out_elems, elem_bytes, placement)
    fold = None
    if geo.fold_rows and in_elems:
        require_fold_dsl(device)
        from .kernel import build

        fold = build(dtype, geo.vec, device)
    return CollectivePlan(kind, group, rank, world, root, dtype if reducing else "bytes", in_elems * elem_bytes, out_elems * elem_bytes, geo, fold, device)
