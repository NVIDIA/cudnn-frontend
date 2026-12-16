# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

"""A prepared, exact state-only recompute on SM100.

The producer proposes the entry states of independent pieces. A second sweep
computes each piece from its proposed entry and checks that its terminal state
is bit-identical to the next entry. Agreement at every interior cut establishes
that the last piece returns the original ordered recurrence. The resident
recurrence accepts that result only if its per-head proof is already available
at the cut. After a miss it continues with the same pipeline and state.
"""

from cudnn.frost.capture import is_capturing
from cudnn.frost.device import compute_capability
from cudnn.frost.workspace import Workspace, WorkspaceLayout

from ..common.certified_recompute import PreparedRecomputeCapture
from ..common.host import tensormap_workspace_bytes
from ..common.split_k import WORK_ITEM_FIELDS
from . import gdn2_recompute_f16, gdn2_uncut_forward_f16 as dispatch


class CertifiedRecomputeWorkspace:
    """Caller-provided descriptor, work table, and state regions."""

    def __init__(self, offset_dtype):
        self.layout = WorkspaceLayout()
        self.offset_dtype = offset_dtype
        pieces = dispatch._CERTIFICATE_PIECES
        self.state_row_bytes = 16 * 128 * 128 * 4
        self.pieces = pieces
        self.states = self.layout.add((pieces + 2) * self.state_row_bytes)
        self.offset_bytes = 8 if offset_dtype == "int64" else 4
        self.offsets = self.layout.add((pieces + 1) * self.offset_bytes)
        self.dense_offsets = self.layout.add(2 * self.offset_bytes)
        self.item_rows = (pieces - 1) * 16
        self.item_table_bytes = self.item_rows * WORK_ITEM_FIELDS * 4
        self.items = self.layout.add(2 * self.item_table_bytes)
        self.counts = self.layout.add(2 * 4)
        self.descriptor_words = tensormap_workspace_bytes(gdn2_recompute_f16, 1) // 8
        self.descriptors = self.layout.add(self.descriptor_words * 8)

    @property
    def size(self):
        return self.layout.size

    def stages(self, workspace, device, buffers):
        ws = Workspace(workspace, self.size, "GDN2 certified recompute", device=device)
        pieces = self.pieces
        item_shape = (self.item_rows, WORK_ITEM_FIELDS)
        operands = {**buffers, "workspace": ws.view(self.descriptors, "int64", (self.descriptor_words,))}
        states = ws.view(self.states, "float32", (pieces - 1, 16, 128, 128))
        offsets = ws.view(self.dense_offsets, self.offset_dtype, (2,))
        common_proof = {**operands, "parent_offsets": offsets}
        return (
            dict(
                common_proof,
                cu_seqlens=ws.view(self.offsets, self.offset_dtype, (pieces,)),
                work_items=ws.view(self.items, "int32", item_shape),
                work_count=ws.view(self.counts, "int32", (1,)),
                state_out=states,
            ),
            dict(
                common_proof,
                cu_seqlens=ws.view(self.offsets + self.offset_bytes, self.offset_dtype, (pieces,)),
                work_items=ws.view(self.items + self.item_table_bytes, "int32", item_shape),
                work_count=ws.view(self.counts + 4, "int32", (1,)),
                state_in=states,
                state_out=ws.view(self.states + self.state_row_bytes, "float32", (pieces, 16, 128, 128)),
            ),
            dict(
                operands,
                cu_seqlens=offsets,
                state_out=ws.view(self.states + (pieces - 1) * self.state_row_bytes, "float32", (3, 16, 128, 128)),
                public_state=buffers["state_out"],
                live_piece_offsets=ws.view(self.offsets, self.offset_dtype, (pieces + 1,)),
                proof_items=ws.view(self.items, "int32", (2, *item_shape)),
                proof_counts=ws.view(self.counts, "int32", (2, 1)),
            ),
        )


def supports_certified_recompute(buffers, *, device, num_sm, b_t, log_gate, safe_gate, use_qk_l2norm, gate_lower_bound, **_):
    k, state = buffers["k"], buffers["state_out"]
    return (
        compute_capability(device) == (10, 0)
        and b_t == 16 and num_sm >= 9 * 16
        and log_gate and safe_gate and use_qk_l2norm and gate_lower_bound == -5.0
        and tuple(k.shape) == (4096, 16, 128)
        and tuple(state.shape) == (1, 16, 128, 128)
        and tuple(state.stride()) == (16 * 128 * 128, 128 * 128, 128, 1)
        and dispatch.dtype_name(state.dtype) == "float32"
        and tuple(buffers["cu_seqlens"].shape) == (2,)
        and buffers["state_in"] is None and buffers["transition"] is None
    )


class PreparedCertifiedRecompute(PreparedRecomputeCapture):
    """Use dedicated capture resources prepared alongside the compiled kernels.

    One locked host fork/join transaction protects the events. Concurrent
    captures use the original launch if a different graph holds the side
    stream. Independent replays then run with their own captured pointers.
    """

    @classmethod
    def prepare(cls, scratch, buffers, reference, *, stream, **compile_args):
        if not supports_certified_recompute(buffers, **compile_args) or is_capturing(stream):
            return None
        return cls(scratch, buffers, reference, stream=stream, **compile_args)

    def __init__(self, scratch, buffers, reference, *, stream, device, **compile_args):
        layout = CertifiedRecomputeWorkspace(dispatch.dtype_name(buffers["cu_seqlens"].dtype))
        super().__init__(scratch, buffers, reference, layout=layout, dispatch=dispatch, stream=stream, device=device, **compile_args)
