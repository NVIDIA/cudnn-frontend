# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The batch-invariant attention class as the ``BATCH_INVARIANT`` engine of ``pygraph.sdpa`` on SM100 / SM103 / SM107.

A graph that selects the note gets this engine alone on these parts (the backend is barred, and the note admits no other
SDPA forward engine there). :func:`_match.match` decides which graphs the class serves; a graph it does not serve raises.
:class:`_BatchInvariantSdpaPlan` binds the graph's tensors by uid and runs ``launch.FixedGraphLaunch`` on the execute's
stream with the caller's workspace: no host reads, no allocations, no synchronization, so execute is CUDA-graph
capturable and a replay follows the lengths, offsets and page tables the captured buffers hold.
"""

from __future__ import annotations

from cudnn import behavior_note, numerical_note
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import device as devices

from ._match import ARCHS, NAME, ClassGraph, PortAxis, match


def _launch_for(cg: ClassGraph, device: int):
    from .launch import FixedGraphLaunch, LaunchShape

    dense_q = cg.q_axis.origin.offsets is None
    shape = LaunchShape(
        D=cg.D,
        Hq=cg.Hq,
        Hkv=cg.Hkv,
        batch=cg.B,
        max_rows=cg.max_rows,
        max_q_per_request=cg.max_q_per_request,
        decode_q_len=cg.S_q if dense_q and cg.seq_q is None else None,
        page=cg.page,
        ragged_kv=not cg.paged,
        max_kv=cg.max_kv,
        mask_mode=cg.mask_mode,
        sinks=cg.sink is not None,
        # the analyzer's SM count (the one the SDPA heuristics read): a placement input, never a bit
        sm_count=cg.sm_count or devices.multiprocessor_count(device),
        cc=devices.compute_capability(device),
    )
    return FixedGraphLaunch(
        shape,
        device,
        has_seq_q=cg.seq_q is not None,
        has_seq_kv=cg.seq_kv is not None,
        off64=cg.off64,
        c=cg.c,
        window_left=cg.window_left,
        lse_mode=cg.lse_mode,
    )


class _BatchInvariantSdpaPlan(CompiledPlan):
    takes_variant_pack = True

    def __init__(self, cg: ClassGraph, launch, device: int):
        self.cg, self.launch, self.device = cg, launch, device
        lse_offsets = cg.lse_axis.origin.offsets if cg.lse_axis is not None else None
        # (role, tensor, alignment in bytes): every port the launch reads or writes
        ports = (
            ("q", cg.q, 16),
            ("k", cg.k, 16),
            ("v", cg.v, 16),
            ("o", cg.o, 16),
            ("stats", cg.stats, 4),
            ("sink", cg.sink, 4),
            ("seq_q", cg.seq_q, 4),
            ("seq_kv", cg.seq_kv, 4),
            ("k_table", cg.k_table, 4),
            ("v_table", cg.v_table, 4),
            ("q_offsets", cg.q_axis.origin.offsets, 4),
            ("o_offsets", cg.o_axis.origin.offsets, 4),
            ("stats_offsets", lse_offsets, 4),
            ("kv_offsets", cg.kv_axis.origin.offsets, 4),
            ("v_offsets", cg.v_axis.origin.offsets, 4),
        )
        self.ports = tuple((role, t.get_uid(), align) for role, t, align in ports if t is not None)

    def get_workspace_size(self) -> int:
        return self.launch.workspace_bytes

    def _pointers(self, pack):
        out = {}
        for role, uid, align in self.ports:
            index = pack.index_of(uid)
            ptr = pack.native.pointer(index)
            if not ptr or ptr % align:
                raise ValueError(f"{NAME}: the {role} tensor (uid {uid}) needs a non-null {align}-byte aligned pointer")
            kind, ordinal = pack.observed_device(index)
            if kind >= 0 and (kind != 2 or ordinal != self.device):
                raise ValueError(f"{NAME}: the {role} tensor (uid {uid}) must be on CUDA device {self.device}")
            out[role] = (ptr, pack.observed_bytes(index))
        return out

    @staticmethod
    def _extent(axis: PortAxis, observed: int, heads: int, row_elems: int, elem_bytes: int) -> int:
        """A port's token extent. A dense port's is its declared one. A ragged port's offsets may place its sequences
        anywhere in the bound buffer (spare tokens between them included), so its extent is the tokens that buffer holds
        when its size is known (the last token's heads span ``(heads - 1) * head_stride + row_elems`` elements), else the
        declared bound, which the caller's offsets must then stay within."""
        if axis.origin.offsets is None or observed < 0:
            return axis.extent
        span = observed // elem_bytes - (heads - 1) * axis.head_stride - row_elems
        return max(0, min(2**31 - 1, span // axis.tok_stride + 1 if span >= 0 else 0))

    def execute(self, graph, pack, ctx) -> None:
        from .launch import Operands, Origin, Rows

        cg = self.cg
        if pack.overridden or ctx.context is not None:
            raise ValueError(f"{NAME} requires its declared tensor geometry and takes no context")
        if pack.device != self.device:
            raise ValueError(f"{NAME}: the plan was built for device {self.device}, executed on device {pack.device}")
        need = self.launch.workspace_bytes
        if not pack.workspace or (pack.workspace_bytes is not None and pack.workspace_bytes < need):
            raise ValueError(f"{NAME} needs a {need}-byte workspace; allocate graph.get_workspace_size() bytes and pass it to execute()")
        if pack.workspace % 256:
            raise ValueError(f"{NAME}: the workspace must be 256-byte aligned")
        stream = require_stream(ctx.stream, NAME)
        ptr = self._pointers(pack)

        def addr(role):
            return ptr[role][0] if role in ptr else 0

        def origin(axis: PortAxis, role: str) -> Origin:
            o = axis.origin
            return Origin(addr(role) if o.offsets is not None else 0, o.scale, o.div, o.batch_tokens)

        q_extent = self._extent(cg.q_axis, ptr["q"][1], cg.Hq, cg.D, 2)
        o_extent = self._extent(cg.o_axis, ptr["o"][1], cg.Hq, cg.D, 2)
        # a ragged K / V token axis: each port's own extent (its sequences sit at its own origins)
        k_extent = v_extent = cg.kv_axis.extent
        if not cg.paged:
            k_extent = self._extent(cg.kv_axis, ptr["k"][1], cg.Hkv, cg.D, 2)
            v_extent = self._extent(cg.v_axis, ptr["v"][1], cg.Hkv, cg.D, 2)
        lse_rows = None
        lse_origin = Origin()
        if cg.lse_axis is not None:
            lse_rows = Rows(cg.lse_axis.head_stride, cg.lse_axis.tok_stride, self._extent(cg.lse_axis, ptr["stats"][1], cg.Hq, 1, 4))
            lse_origin = origin(cg.lse_axis, "stats_offsets")

        def stride0(t):
            return int(t.get_stride()[0]) if t is not None else 0

        table_n = int(cg.k_table.get_dim()[0]) * int(cg.kv_axis.origin.batch_tokens or 1) if cg.paged else 1
        ops = Operands(
            q=addr("q"),
            q_head_stride=cg.q_axis.head_stride,
            q_tok_stride=cg.q_axis.tok_stride,
            total_q=q_extent,
            k=addr("k"),
            v=addr("v"),
            kv_tok_stride=cg.kv_axis.tok_stride,
            kv_head_stride=cg.kv_axis.head_stride,
            kv_page_stride=cg.kv_page_stride,
            k_tok=k_extent,
            v_tok=v_extent,
            num_pages=cg.num_pages,
            k_table=addr("k_table"),
            v_table=addr("v_table"),
            table_n=table_n,
            o=addr("o"),
            o_rows=Rows(cg.o_axis.head_stride, cg.o_axis.tok_stride, o_extent),
            lse=addr("stats"),
            lse_rows=lse_rows,
            sink=addr("sink"),
            seq_q=addr("seq_q"),
            seq_q_stride=stride0(cg.seq_q),
            seq_kv=addr("seq_kv"),
            seq_kv_stride=stride0(cg.seq_kv),
            S_q=cg.S_q,
            S_kv=cg.S_kv,
            q_origin=origin(cg.q_axis, "q_offsets"),
            o_origin=origin(cg.o_axis, "o_offsets"),
            lse_origin=lse_origin,
            kv_origin=origin(cg.kv_axis, "kv_offsets"),
            v_origin=origin(cg.v_axis, "v_offsets"),
            workspace=pack.workspace,
        )
        self.launch.execute(ops, stream)


class BatchInvariantSdpaEngine(BaseEngine):
    """The batch-invariant attention class (FlashInfer's ``attn-bf16-d<D>``) on SM100 / SM103 / SM107."""

    name = NAME
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)
    numerical_notes = (numerical_note.BATCH_INVARIANT,)

    def check_support(self, graph) -> None:
        self._operation(graph)

    def _operation(self, graph):
        from cudnn.sdpa.batch_invariant.dsl import cutedsl_error

        cg = graph._facts_for(match)
        device = devices.current_device()
        cc = devices.compute_capability(device)
        if cc not in ARCHS:
            raise NotImplementedError(f"{NAME} requires SM100, SM103 or SM107, got SM{cc[0]}{cc[1]}")
        reason = cutedsl_error(NAME, cc)
        if reason:
            raise NotImplementedError(reason)
        return cg, device

    def build_plan(self, graph, plan, ctx=None):
        if plan is not None and plan.knobs:
            raise NotImplementedError(f"{NAME} accepts no tuning knobs")
        cg, device = self._operation(graph)
        return _BatchInvariantSdpaPlan(cg, _launch_for(cg, device), device)
