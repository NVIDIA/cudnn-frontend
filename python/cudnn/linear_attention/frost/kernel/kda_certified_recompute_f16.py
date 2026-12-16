# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

"""Prepare exact standalone recompute for the dense KDA geometry on SM100."""

from cudnn.frost.capture import is_capturing
from cudnn.frost.device import compute_capability
from cudnn.frost.workspace import Workspace, WorkspaceLayout

from ..common.certified_recompute import PreparedRecomputeCapture
from ..common.host import tensormap_workspace_bytes
from ..common.split_k import WORK_ITEM_FIELDS
from . import kda_recompute_f16, kda_uncut_forward_f16 as dispatch


class CertifiedRecomputeWorkspace:
    """Disjoint regions for live offsets, work tables, and proposed states."""

    def __init__(self, offset_dtype):
        self.layout = WorkspaceLayout()
        self.offset_dtype = offset_dtype
        self.heads = 24
        self.pieces = dispatch._CERTIFICATE_PIECES
        self.proposals = self.pieces - 2
        self.state_dims = (self.heads, 128, 128)
        self.state_bytes = self.heads * 128 * 128 * 4
        self.states = self.layout.add((self.proposals + 4) * self.state_bytes)
        self.offset_bytes = 8 if offset_dtype == "int64" else 4
        self.offsets = self.layout.add((self.pieces + 1) * self.offset_bytes)
        self.dense_offsets = self.layout.add(2 * self.offset_bytes)
        self.proof_rows = self.proposals * self.heads
        self.table_bytes = self.proof_rows * WORK_ITEM_FIELDS * 4
        self.proof_items = self.layout.add(2 * self.table_bytes)
        self.proof_counts = self.layout.add(2 * 4)
        self.ordered_items = self.layout.add(self.heads * WORK_ITEM_FIELDS * 4)
        self.ordered_count = self.layout.add(4)
        self.descriptor_words = tensormap_workspace_bytes(kda_recompute_f16, 1) // 8
        self.descriptors = self.layout.add(self.descriptor_words * 8)

    @property
    def size(self):
        return self.layout.size

    def stages(self, workspace, device, buffers):
        ws = Workspace(workspace, self.size, "KDA certified recompute", device=device)
        items = (self.proof_rows, WORK_ITEM_FIELDS)
        offsets = ws.view(self.dense_offsets, self.offset_dtype, (2,))
        states = ws.view(self.states, "float32", (self.proposals, *self.state_dims))
        certificate = ws.view(self.states + self.proposals * self.state_bytes, "float32", (4, *self.state_dims))
        operands = {**buffers, "workspace": ws.view(self.descriptors, "int64", (self.descriptor_words,))}
        proof = {**operands, "parent_offsets": offsets}
        return (
            dict(
                proof,
                cu_seqlens=ws.view(self.offsets + self.offset_bytes, self.offset_dtype, (self.proposals + 1,)),
                work_items=ws.view(self.proof_items, "int32", items),
                work_count=ws.view(self.proof_counts, "int32", (1,)),
                state_out=states,
                anchor_state=certificate,
            ),
            dict(
                proof,
                cu_seqlens=ws.view(self.offsets + 2 * self.offset_bytes, self.offset_dtype, (self.proposals + 1,)),
                work_items=ws.view(self.proof_items + self.table_bytes, "int32", items),
                work_count=ws.view(self.proof_counts + 4, "int32", (1,)),
                state_in=states,
                state_out=ws.view(self.states + self.state_bytes, "float32", (self.proposals + 1, *self.state_dims)),
            ),
            dict(
                operands,
                cu_seqlens=offsets,
                work_items=ws.view(self.ordered_items, "int32", (self.heads, WORK_ITEM_FIELDS)),
                work_count=ws.view(self.ordered_count, "int32", (1,)),
                state_out=certificate,
                public_state=buffers["state_out"],
                anchor_state=ws.view(self.states, "float32", (1, *self.state_dims)),
                proof_offsets=ws.view(self.offsets, self.offset_dtype, (self.pieces + 1,)),
                proof_items=ws.view(self.proof_items, "int32", (2, *items)),
                proof_counts=ws.view(self.proof_counts, "int32", (2, 1)),
            ),
        )


def supports_certified_recompute(buffers, *, device, num_sm, b_t, log_gate, safe_gate,
                                 use_qk_l2norm, gate_lower_bound, use_beta_sigmoid, allow_neg_eigval, **_):
    state = buffers["state_out"]
    return (
        compute_capability(device) == (10, 0)
        and b_t == 16 and num_sm >= (dispatch._CERTIFICATE_PIECES - 1) * 24
        and log_gate and safe_gate and use_qk_l2norm and use_beta_sigmoid and gate_lower_bound == -5.0
        and not allow_neg_eigval
        and all(buffers[name] is None for name in ("state_in", "transition", "a_log", "dt_bias"))
        and all(tuple(buffers[name].shape) == (4096, 24, 128) and dispatch.dtype_name(buffers[name].dtype) == "bfloat16"
                for name in ("k", "v", "gate"))
        and tuple(buffers["beta"].shape) == (4096, 24) and dispatch.dtype_name(buffers["beta"].dtype) == "bfloat16"
        and tuple(state.shape) == (1, 24, 128, 128)
        and tuple(state.stride()) == (24 * 128 * 128, 128 * 128, 128, 1)
        and dispatch.dtype_name(state.dtype) == "float32"
        and tuple(buffers["cu_seqlens"].shape) == (2,)
        and dispatch.dtype_name(buffers["cu_seqlens"].dtype) in ("int32", "int64")
    )


class PreparedCertifiedRecompute(PreparedRecomputeCapture):
    @classmethod
    def prepare(cls, scratch, buffers, reference, *, stream, **compile_args):
        if not supports_certified_recompute(buffers, **compile_args) or is_capturing(stream):
            return None
        layout = CertifiedRecomputeWorkspace(dispatch.dtype_name(buffers["cu_seqlens"].dtype))
        return cls(scratch, buffers, reference, layout=layout, dispatch=dispatch, stream=stream, **compile_args)
