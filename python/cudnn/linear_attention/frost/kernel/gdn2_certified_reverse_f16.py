# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

"""Capture an exact parallel proof alongside the ordered GDN-2 reverse summary."""

from functools import partial

from cudnn.frost.capture import is_capturing
from cudnn.frost.device import compute_capability
from cudnn.frost.workspace import Workspace, WorkspaceLayout

from ..common.certified_recompute import PreparedRecurrenceCapture
from ..common.host import tensormap_workspace_bytes
from ..common.split_k import WORK_ITEM_FIELDS
from . import gdn2_bprop_summary_f16, gdn2_uncut_backward_f16 as dispatch


HEADS = 16
PIECES = 9
RETIRE_CHUNKS = 86
STATE_SHAPE = (HEADS, 128, 128)


class CertifiedReverseWorkspace:
    """Carve both proof sweeps and their shared state from caller workspace."""

    def __init__(self, offset_dtype):
        self.layout = WorkspaceLayout()
        self.offset_dtype = offset_dtype
        self.offset_bytes = 8 if offset_dtype == "int64" else 4
        self.offsets = self.layout.add((PIECES + 1) * self.offset_bytes)
        state_bytes = HEADS * 128 * 128 * 4
        self.proposed = self.layout.add((PIECES - 1) * state_bytes)
        self.verified = self.layout.add(PIECES * state_bytes)
        self.item_shape = ((PIECES - 1) * HEADS, WORK_ITEM_FIELDS)
        self.descriptor_words = tensormap_workspace_bytes(gdn2_bprop_summary_f16, PIECES - 1) // 8
        self.tables = tuple(
            (
                self.layout.add(self.item_shape[0] * self.item_shape[1] * 4),
                self.layout.add(4),
                self.layout.add(8),
                self.layout.add(self.descriptor_words * 8),
            )
            for _ in range(2)
        )

    @property
    def size(self):
        return self.layout.size

    def stages(self, workspace, device, buffers):
        scratch = Workspace(workspace, self.size, "GDN-2 certified reverse summary", device=device)
        proposed = scratch.view(self.proposed, "float32", (PIECES - 1, *STATE_SHAPE))
        verified = scratch.view(self.verified, "float32", (PIECES - 1, *STATE_SHAPE))
        proof_state = scratch.view(self.verified, "float32", (PIECES, *STATE_SHAPE))
        proof_offsets = scratch.view(self.offsets, self.offset_dtype, (PIECES + 1,))

        def piece_buffers(sweep, state_in, state_out):
            items, count, counter, descriptors = self.tables[sweep]
            scheduler = scratch.view(counter, "int32", (2,))
            return dict(
                buffers,
                cu_seqlens=scratch.view(self.offsets + (1 - sweep) * self.offset_bytes, self.offset_dtype, (PIECES,)),
                dstate_in=state_in,
                dstate0=state_out,
                work_items=scratch.view(items, "int32", self.item_shape),
                work_count=scratch.view(count, "int32", (1,)),
                scheduler=scheduler,
                scheduler_all=scheduler,
                workspace=scratch.view(descriptors, "int64", (self.descriptor_words,)),
                dstate_scratch=proof_state,
            )

        return (
            piece_buffers(0, None, proposed),
            piece_buffers(1, proposed, verified),
            dict(buffers, proof_offsets=proof_offsets, dstate_scratch=proof_state),
        )


def supports_certified_reverse(buffers, *, device, num_sm, b_t, log_gate, safe_gate, use_qk_l2norm, gate_lower_bound, use_beta_sigmoid, beta_guard, **_):
    q, state = buffers["q"], buffers["dstate0"]
    return (
        compute_capability(device) == (10, 0)
        and b_t == 16
        and num_sm >= PIECES * HEADS
        and log_gate and safe_gate and use_qk_l2norm and use_beta_sigmoid and not beta_guard
        and gate_lower_bound == -5.0
        and dispatch.dtype_name(q.dtype) == "bfloat16"
        and tuple(q.shape) == (4096, HEADS, 128)
        and tuple(buffers["do"].shape) == (4096, HEADS, 128)
        and tuple(state.shape) == (1, *STATE_SHAPE)
        and tuple(state.stride()) == (HEADS * 128 * 128, 128 * 128, 128, 1)
        and dispatch.dtype_name(state.dtype) == "float32"
        and tuple(buffers["cu_seqlens"].shape) == (2,)
        and buffers["dstate_in"] is None
        and buffers["transition"] is None
        and buffers["transition_m"] is None
        and buffers.get("item_limit_word") is None
        and not buffers.get("tail_buffers")
    )


class PreparedCertifiedReverse(PreparedRecurrenceCapture):
    """Prepare the ordered fallback and its optional early exit before capture."""

    @classmethod
    def prepare(cls, scratch, buffers, reference, *, stream, **compile_args):
        if not supports_certified_reverse(buffers, **compile_args) or is_capturing(stream):
            return None
        return cls(scratch, buffers, reference, stream=stream, **compile_args)

    def __init__(self, scratch, buffers, reference, *, stream, device, scale, **compile_args):
        layout = CertifiedReverseWorkspace(dispatch.dtype_name(buffers["cu_seqlens"].dtype))
        propose, verify, resident = layout.stages(scratch, device, buffers)
        compile_stage = partial(
            dispatch.build_uncut_summary_backward, device=device, stream=stream, scale=scale, split_dstate_input=True, **compile_args
        )
        stages = (
            compile_stage(**propose),
            compile_stage(**verify, publish_reverse_certificate=True, publish_resident_certificate=True),
            compile_stage(**resident, proof_chunk=RETIRE_CHUNKS, proof_signal_slot=PIECES - 1),
        )
        super().__init__(
            buffers,
            reference,
            layout=layout,
            launch=partial(dispatch.run_uncut_summary_backward, scale=scale),
            stages=stages,
            phases=(dispatch.SUMMARY_BWD_PROLOGUE_ONLY, dispatch.SUMMARY_BWD_RECURRENCE_ONLY),
            device=device,
            resident_on_side=True,
        )
