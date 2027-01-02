# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-controlled route windows using explicit, non-pool capture streams."""

from contextlib import contextmanager
from ctypes import c_uint64
import threading
from weakref import finalize

from cuda.bindings import driver as cuda
import torch

from cudnn._torch_stream import as_torch_stream


def _result(call):
    status, *values = call
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"MegaMoE route graph: {status.name}")
    return values


_SET_PREDICATE = b"""
.version 8.3
.target sm_80
.address_size 64
.extern .func cudaGraphSetConditional(.param .b64 h, .param .b32 v);
.visible .entry set_predicate(.param .u64 handle, .param .u64 pred) {
    .reg .b64 h, addr;
    .reg .b32 v;
    ld.param.u64 h, [handle];
    ld.param.u64 addr, [pred];
    ld.global.u8 v, [addr];
    { .param .b64 arg0; .param .b32 arg1;
      st.param.b64 [arg0], h; st.param.b32 [arg1], v;
      call.uni cudaGraphSetConditional, (arg0, arg1); }
    ret;
}
"""


_STREAM_LOCK = threading.Lock()
_NON_POOL_STREAMS: dict[int, list[cuda.CUstream]] = {}
_PREDICATE_MODULES: dict[int, tuple] = {}


def _canonical_device_index(device) -> int:
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    dev = torch.device(device)
    if dev.index is None:
        return int(torch.cuda.current_device())
    return int(dev.index)


def _release_non_pool_stream_by_index(dev_idx: int, raw_stream: cuda.CUstream) -> None:
    with _STREAM_LOCK:
        _NON_POOL_STREAMS.setdefault(dev_idx, []).append(raw_stream)


def acquire_non_pool_stream(device) -> tuple[cuda.CUstream, torch.cuda.Stream]:
    """Acquire a dedicated non-pool CUstream recycled across plan lifetimes.

    PyTorch's CUDACachingAllocator tracks raw stream handles across allocations
    and synchronizes them on ``torch.cuda.empty_cache()``. Recycling instead of
    calling ``cuStreamDestroy`` prevents dangling stream handles in the allocator.
    """
    dev_idx = _canonical_device_index(device)
    canonical_device = torch.device("cuda", dev_idx)
    with _STREAM_LOCK:
        free = _NON_POOL_STREAMS.get(dev_idx)
        if free:
            raw = free.pop()
            return raw, as_torch_stream(int(raw), canonical_device)
    with torch.cuda.device(canonical_device):
        (raw,) = _result(cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING))
    return raw, as_torch_stream(int(raw), canonical_device)


def release_non_pool_stream(device, raw_stream: cuda.CUstream) -> None:
    """Return a dedicated non-pool CUstream to the per-device free list."""
    _release_non_pool_stream_by_index(_canonical_device_index(device), raw_stream)


class CaptureDependencies:
    """Capture independent branches in a single graph or conditional body."""

    def __init__(self, device=None):
        stream = torch.cuda.current_stream() if device is None else torch.cuda.current_stream(device)
        self.stream = cuda.CUstream(stream.cuda_stream)

    def current(self):
        _, _, _, nodes, _, count = _result(cuda.cuStreamGetCaptureInfo(self.stream))
        return tuple(nodes) if count else ()

    def resume(self, dependencies):
        # Use full completion edges, including for a fork at the root of
        # a conditional body. No event can cross a capture graph boundary.
        flags = cuda.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
        _result(cuda.cuStreamUpdateCaptureDependencies(self.stream, list(dependencies) or None, None, len(dependencies), flags))


class RouteConditions:
    def __init__(self, device):
        dev_idx = _canonical_device_index(device)
        self.device = torch.device("cuda", dev_idx)
        with torch.cuda.device(self.device):
            (self.context,) = _result(cuda.cuCtxGetCurrent())
            ctx_key = int(self.context)
            with _STREAM_LOCK:
                cached = _PREDICATE_MODULES.get(ctx_key)
            if cached is None:
                (module,) = _result(cuda.cuModuleLoadData(_SET_PREDICATE))
                try:
                    (setter,) = _result(cuda.cuModuleGetFunction(module, b"set_predicate"))
                except Exception:
                    _result(cuda.cuModuleUnload(module))
                    raise
                with _STREAM_LOCK:
                    cached = _PREDICATE_MODULES.setdefault(ctx_key, (module, setter))
                if cached[0] is not module:
                    _result(cuda.cuModuleUnload(module))
            self.setter = cached[1]
            self.raw_stream, self.stream = acquire_non_pool_stream(self.device)
        self._release = finalize(self, _release_non_pool_stream_by_index, dev_idx, self.raw_stream)
        self._release.atexit = False

    @contextmanager
    def _conditional(self, predicate, cond_type):
        parent = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        _, _, graph, _, _, _ = _result(cuda.cuStreamGetCaptureInfo(parent))
        (handle,) = _result(cuda.cuGraphConditionalHandleCreate(graph, self.context, 0, 0))
        args = ((int(handle), predicate.data_ptr()), (c_uint64, c_uint64))

        def set_condition():
            stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
            _result(cuda.cuLaunchKernel(self.setter, 1, 1, 1, 1, 1, 1, 0, stream, args, 0))

        set_condition()
        _, _, _, deps, edges, count = _result(cuda.cuStreamGetCaptureInfo(parent))
        params = cuda.CUgraphNodeParams()
        params.type = cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
        params.conditional.ctx = self.context
        params.conditional.handle = handle
        params.conditional.type = cond_type
        params.conditional.size = 1
        (node,) = _result(cuda.cuGraphAddNode(graph, deps, edges, count, params))
        _result(
            cuda.cuStreamUpdateCaptureDependencies(parent, [node], None, 1, cuda.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES)
        )
        _result(
            cuda.cuStreamBeginCaptureToGraph(
                self.raw_stream, params.conditional.phGraph_out[0], None, None, 0, cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
            )
        )
        exc_raised = False
        try:
            with torch.cuda.stream(self.stream):
                yield set_condition
        except BaseException:
            exc_raised = True
            raise
        finally:
            status, *_ = cuda.cuStreamEndCapture(self.raw_stream)
            if status != cuda.CUresult.CUDA_SUCCESS and not exc_raised:
                raise RuntimeError(f"MegaMoE route graph: {status.name}")

    @contextmanager
    def while_true(self, predicate):
        with self._conditional(predicate, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE) as set_condition:
            yield set_condition

    @contextmanager
    def if_true(self, predicate):
        with self._conditional(predicate, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF):
            yield

    def close(self):
        self._release()
