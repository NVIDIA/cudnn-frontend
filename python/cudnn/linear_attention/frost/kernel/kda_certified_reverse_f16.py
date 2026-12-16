# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

"""Capture a KDA reverse summary with an exact, independent boundary proof."""

from functools import partial

from cudnn.frost.capture import is_capturing
from cudnn.frost.device import compute_capability
from cudnn.frost.workspace import Workspace, WorkspaceLayout

from ..common.certified_recompute import PreparedRecurrenceCapture
from ..common.host import tensormap_workspace_bytes
from ..common.split_k import WORK_ITEM_FIELDS
from . import kda_bprop_summary_f16, kda_uncut_backward_f16 as dispatch


HEADS = 24
TOKENS = 4096
STATE_SHAPE = (HEADS, 128, 128)
PROOF_PIECES = 5
PROPOSAL_CHUNKS = 8
RETIRE_CHUNKS = 84
RETAIN_RESIDENT_INPUTS = True


class CertifiedReverseWorkspace:
    """Keep the proof's snapshots, result, flags and live table in caller scratch."""

    def __init__(self, offset_dtype):
        self.layout = WorkspaceLayout()
        self.offset_dtype = offset_dtype
        self.pieces = PROOF_PIECES
        offset_bytes = 8 if offset_dtype == "int64" else 4
        self.offsets = self.layout.add((self.pieces + 1) * offset_bytes)
        state_bytes = HEADS * 128 * 128 * 4
        self.snapshots = self.layout.add(self.pieces * state_bytes)
        self.result = self.layout.add((self.pieces + 1) * state_bytes)
        self.item_shape = (self.pieces * HEADS, WORK_ITEM_FIELDS)
        self.items = self.layout.add(self.item_shape[0] * self.item_shape[1] * 4)
        self.count = self.layout.add(4)
        self.counter = self.layout.add(8)
        self.descriptor_words = tensormap_workspace_bytes(kda_bprop_summary_f16, self.pieces) // 8
        self.descriptors = self.layout.add(self.descriptor_words * 8)

    @property
    def size(self):
        return self.layout.size

    def stages(self, workspace, device, buffers):
        scratch = Workspace(workspace, self.size, "KDA certified reverse summary", device=device)
        offsets = scratch.view(self.offsets, self.offset_dtype, (self.pieces + 1,))
        snapshots = scratch.view(self.snapshots, "float32", (self.pieces, *STATE_SHAPE))
        result = scratch.view(self.result, "float32", (self.pieces + 1, *STATE_SHAPE))
        scheduler = scratch.view(self.counter, "int32", (2,))
        proof = dict(
            buffers,
            cu_seqlens=offsets,
            dstate0=result,
            dstate_scratch=snapshots,
            work_items=scratch.view(self.items, "int32", self.item_shape),
            work_count=scratch.view(self.count, "int32", (1,)),
            scheduler=scheduler,
            scheduler_all=scheduler,
            workspace=scratch.view(self.descriptors, "int64", (self.descriptor_words,)),
        )
        return proof, dict(buffers, proof_offsets=offsets, dstate_scratch=result)


def supports_certified_reverse(buffers, *, device, num_sm, b_t, log_gate, safe_gate, use_qk_l2norm, gate_lower_bound, use_beta_sigmoid,
                               allow_neg_eigval, **_):
    state = buffers["dstate0"]
    offsets = buffers["cu_seqlens"]
    beta = buffers["beta"]
    return (
        compute_capability(device) == (10, 0)
        and num_sm >= (PROOF_PIECES + 1) * HEADS
        and b_t == 16
        and log_gate and safe_gate and use_qk_l2norm and use_beta_sigmoid and not allow_neg_eigval
        and gate_lower_bound == -5.0
        and all(tuple(buffers[name].shape) == (TOKENS, HEADS, 128)
                and tuple(buffers[name].stride()) == (HEADS * 128, 128, 1)
                and dispatch.dtype_name(buffers[name].dtype) == "bfloat16"
                for name in ("q", "k", "do", "gate"))
        and tuple(beta.shape) == (TOKENS, HEADS)
        and tuple(beta.stride()) == (HEADS, 1)
        and dispatch.dtype_name(beta.dtype) == "bfloat16"
        and tuple(state.shape) == (1, *STATE_SHAPE)
        and tuple(state.stride()) == (HEADS * 128 * 128, 128 * 128, 128, 1)
        and dispatch.dtype_name(state.dtype) == "float32"
        and tuple(offsets.shape) == (2,)
        and dispatch.dtype_name(offsets.dtype) in ("int32", "int64")
        and not buffers.get("tail_buffers")
        and all(buffers.get(name) is None for name in ("a_log", "dt_bias", "dstate_in", "transition", "transition_m", "item_limit_word"))
    )


class PreparedCertifiedReverse(PreparedRecurrenceCapture):
    """Prepare the ordered continuation and its boundary proof before capture."""

    @classmethod
    def prepare(cls, scratch, buffers, reference, *, stream, **compile_args):
        if not supports_certified_reverse(buffers, **compile_args) or is_capturing(stream):
            return None
        return cls(scratch, buffers, reference, stream=stream, **compile_args)

    def __init__(self, scratch, buffers, reference, *, stream, device, scale, **compile_args):
        layout = CertifiedReverseWorkspace(dispatch.dtype_name(buffers["cu_seqlens"].dtype))
        proof, resident = layout.stages(scratch, device, buffers)
        compile_stage = partial(
            dispatch.build_uncut_summary_backward, device=device, stream=stream, scale=scale,
            prefetch_decay=True, contiguous_du=True, contiguous_dy=True, carry_read_ahead=True,
            carry_transfer_width=32, proof_signal_slot=PROOF_PIECES, **compile_args,
        )
        stages = (
            compile_stage(**proof, proof_one_wave=True, joined_proof_chunks=PROPOSAL_CHUNKS,
                          screen_proof_gates=True, finite_scan_blocks=96),
            compile_stage(**resident, proof_chunk=RETIRE_CHUNKS, proof_context_chunks=PROPOSAL_CHUNKS,
                          retain_resident_inputs=RETAIN_RESIDENT_INPUTS),
        )
        super().__init__(
            buffers, reference, layout=layout, launch=partial(dispatch.run_uncut_summary_backward, scale=scale),
            stages=stages, phases=(dispatch.SUMMARY_BWD_PROLOGUE_ONLY, dispatch.SUMMARY_BWD_RECURRENCE_ONLY),
            device=device, resident_on_side=True,
        )
