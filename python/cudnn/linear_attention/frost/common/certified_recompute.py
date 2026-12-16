# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

"""Capture resources for the prepared dense state-only recompute kernels."""

from functools import partial
from threading import Lock
from weakref import finalize

from cuda.bindings import driver as cuda

from cudnn.frost.capture import capture_state, relaxed_capture_check
from cudnn.frost.device import device_context


def _checked_cuda(call, *args):
    status, *values = call(*args)
    if int(status) != 0:
        raise RuntimeError(f"Certified recompute: {call.__name__} failed with {status}")
    return values[0] if values else None


def _release_resources(device, events, side):
    with device_context(device), relaxed_capture_check(required=False) as can_release:
        if can_release:
            for event in events:
                cuda.cuEventDestroy(event)
            cuda.cuStreamDestroy(side)


class PreparedRecurrenceCapture:
    """Capture a resident recurrence and its independent proof on two streams."""

    def __init__(self, buffers, reference, *, layout, launch, stages, phases, device, resident_on_side=False):
        self.device = device
        self.reference_offsets = buffers["cu_seqlens"]
        self.scratch_layout = layout
        self.reference = reference
        self.launch = launch
        self.stages = stages
        self.prologue_phase, self.recurrence_phase = phases
        self.resident_on_side = resident_on_side
        self.lock = Lock()
        events = []
        with device_context(device):
            self.side = _checked_cuda(cuda.cuStreamCreate, cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
            self._release = finalize(self, _release_resources, device, events, self.side)
            for _ in range(2):
                events.append(_checked_cuda(cuda.cuEventCreate, cuda.CUevent_flags.CU_EVENT_DISABLE_TIMING))
        self.fork, self.join = events

    def run(self, scratch, buffers, *, stream):
        if buffers["cu_seqlens"] is self.reference_offsets:
            with self.lock:
                active, graph = capture_state(stream)
                if active and graph is not None:
                    side_active, side_graph = capture_state(self.side)
                    if not side_active or side_graph == graph:
                        self._capture(scratch, buffers, stream)
                        return
        self.launch(self.reference, **buffers, stream=stream)

    def _capture(self, scratch, buffers, stream):
        *proof_stages, resident = self.scratch_layout.stages(scratch, self.device, buffers)
        bound = partial(self.launch, self.stages[-1], **resident)
        stream = cuda.CUstream(stream)
        bound(stream=stream, proof_phase=self.prologue_phase)
        _checked_cuda(cuda.cuEventRecord, self.fork, stream)
        _checked_cuda(cuda.cuStreamWaitEvent, self.side, self.fork, 0)
        resident_stream, proof_stream = (self.side, stream) if self.resident_on_side else (stream, self.side)
        bound(stream=resident_stream, proof_phase=self.recurrence_phase)
        for compiled, arguments in zip(self.stages[:-1], proof_stages, strict=True):
            self.launch(compiled, **arguments, stream=proof_stream)
        _checked_cuda(cuda.cuEventRecord, self.join, self.side)
        _checked_cuda(cuda.cuStreamWaitEvent, stream, self.join, 0)


class PreparedRecomputeCapture(PreparedRecurrenceCapture):
    """Compile the forward recompute's three bound stages."""

    def __init__(self, scratch, buffers, reference, *, layout, dispatch, stream, device, **compile_args):
        propose, verify, resident = layout.stages(scratch, device, buffers)
        compile_stage = partial(dispatch.build_uncut_summary, device=device, stream=stream, **compile_args)
        stages = (
            compile_stage(**propose),
            compile_stage(**verify),
            compile_stage(**resident, dense_tokens=int(buffers["k"].shape[0])),
        )
        super().__init__(
            buffers,
            reference,
            layout=layout,
            launch=dispatch.run_uncut_summary,
            stages=stages,
            phases=(dispatch.SUMMARY_PROLOGUE_ONLY, dispatch.SUMMARY_RECURRENCE_ONLY),
            device=device,
        )
