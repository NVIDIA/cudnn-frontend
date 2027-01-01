# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-controlled route windows using explicit, non-pool capture streams."""

from contextlib import contextmanager
from ctypes import c_uint64
import threading
from weakref import finalize

import cutlass
from cutlass import cute
from cuda.bindings import driver as cuda
import torch

from cudnn._cutlass_compat import AddressSpace
from cudnn._torch_stream import as_torch_stream


def _result(call):
    status, *values = call
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"NVFP4 route graph: {status.name}")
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


def acquire_non_pool_stream(device) -> tuple[cuda.CUstream, torch.cuda.Stream]:
    """Acquire a dedicated non-pool CUstream recycled across plan lifetimes.

    PyTorch's CUDACachingAllocator tracks raw stream handles across allocations
    and synchronizes them on ``torch.cuda.empty_cache()``. Recycling instead of
    calling ``cuStreamDestroy`` prevents dangling stream handles in the allocator.
    """
    dev = torch.device(device)
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    with _STREAM_LOCK:
        free = _NON_POOL_STREAMS.get(dev_idx)
        if free:
            raw = free.pop()
            return raw, as_torch_stream(int(raw), device)
    with torch.cuda.device(device):
        (raw,) = _result(cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING))
    return raw, as_torch_stream(int(raw), device)


def release_non_pool_stream(device, raw_stream: cuda.CUstream) -> None:
    """Return a dedicated non-pool CUstream to the per-device free list."""
    dev = torch.device(device)
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    with _STREAM_LOCK:
        _NON_POOL_STREAMS.setdefault(dev_idx, []).append(raw_stream)


class RouteConditions:
    def __init__(self, device):
        with torch.cuda.device(device):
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
            self.raw_stream, self.stream = acquire_non_pool_stream(device)
        self._release = finalize(self, release_non_pool_stream, device, self.raw_stream)
        self._release.atexit = False

    @contextmanager
    def _conditional(self, predicate, cond_type):
        parent = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _, _, graph, _, _, _ = _result(cuda.cuStreamGetCaptureInfo(parent))
        (handle,) = _result(cuda.cuGraphConditionalHandleCreate(graph, self.context, 0, 0))
        args = ((int(handle), predicate.data_ptr()), (c_uint64, c_uint64))

        def set_condition():
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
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
        try:
            with torch.cuda.stream(self.stream):
                yield set_condition
        finally:
            _result(cuda.cuStreamEndCapture(self.raw_stream))

    @contextmanager
    def while_true(self, predicate):
        with self._conditional(predicate, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_WHILE) as set_condition:
            yield set_condition

    @contextmanager
    def if_true(self, predicate):
        with self._conditional(predicate, cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF) as set_condition:
            yield set_condition

    def close(self):
        self._release()


class WindowBindings:
    """Rebind caller buffers at each invocation of an address-stable eager graph."""

    def __init__(self, tensors, rows_per_tile, device, *, write):
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        self.names = tuple(tensors)
        self.write = write
        self.count = len(tensors)
        self.local = torch.tensor([t.data_ptr() for t in tensors.values()], dtype=torch.long, device=device)
        self.words = torch.tensor([(t.nbytes // t.shape[0]) * rows_per_tile // 8 for t in tensors.values()], dtype=torch.long, device=device)
        self.external = torch.empty_like(self.local)
        table = make_fake_compact_tensor(cutlass.Int64, (self.count,), stride_order=(0,), assumed_align=8)
        scalar = make_fake_compact_tensor(cutlass.Int64, (1,), stride_order=(0,), assumed_align=8)
        self.fn = cute.compile(
            self.transfer,
            table,
            table,
            table,
            scalar,
            cutlass.Int32(1),
            cutlass.Int32(self.count),
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    def bind(self, bundle):
        for i, name in enumerate(self.names):
            tensor = getattr(bundle, name)
            self.external[i].fill_(0 if tensor is None else tensor.data_ptr())

    @cute.kernel
    def copy_window(self, external, local, words, base, n, first_field: cutlass.Int32):
        cta, field, _ = cute.arch.block_idx()
        field = field + first_field
        ext_addr = external[field]
        if ext_addr != cutlass.Int64(0):
            size = words[field]
            count = size * n
            big = cute.make_ptr(cutlass.Int64, ext_addr, AddressSpace.gmem) + base[0] * size
            small = cute.make_ptr(cutlass.Int64, local[field], AddressSpace.gmem)
            large_view = cute.make_tensor(big, cute.make_layout(count))
            small_view = cute.make_tensor(small, cute.make_layout(count))
            at = cutlass.Int64(cta) * 256 + cute.arch.thread_idx()[0]
            while at < count:
                if cutlass.const_expr(self.write):
                    large_view[at] = small_view[at]
                else:
                    small_view[at] = large_view[at]
                at += 256 * cute.arch.grid_dim()[0]

    copy_window.set_name_prefix("cudnn")

    @cute.jit
    def transfer(
        self,
        external: cute.Tensor,
        local: cute.Tensor,
        words: cute.Tensor,
        base: cute.Tensor,
        n: cutlass.Int32,
        fields: cutlass.Int32,
        first_field: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.copy_window(external, local, words, base, n, first_field).launch(grid=(256, fields, 1), block=(256, 1, 1), stream=stream)

    def copy(self, base, n, fields=None, *, first_field=0):
        self.fn(
            self.external,
            self.local,
            self.words,
            base.view(1),
            n,
            self.count - first_field if fields is None else fields,
            first_field,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


class WindowRoutes:
    """Gather only live route records and populate private padding lanes."""

    def __init__(self, bindings):
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        def vector(length):
            return make_fake_compact_tensor(cutlass.Int64, (length,), stride_order=(0,), assumed_align=8)

        self.slot_field = bindings.names.index("route_slots")
        self.fn = cute.compile(
            self.launch,
            vector(bindings.count),
            vector(cute.sym_int()),
            vector(2),
            vector(cute.sym_int()),
            vector(cute.sym_int()),
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, pointers, owners, bounds, slots, experts):
        tile = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        absolute = bounds[0] + tile
        slot = cutlass.Int64(-1)
        expert = cutlass.Int64(0)
        if absolute < bounds[1]:
            src = cute.make_ptr(cutlass.Int64, pointers[self.slot_field], AddressSpace.gmem)
            slot = cute.arch.load(src + absolute * 256 + lane, cutlass.Int64)
            if lane == 0:
                expert = owners[absolute]
        slots[tile * 256 + lane] = slot
        if lane == 0:
            experts[tile] = expert

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def launch(
        self,
        pointers: cute.Tensor,
        owners: cute.Tensor,
        bounds: cute.Tensor,
        slots: cute.Tensor,
        experts: cute.Tensor,
        width: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(pointers, owners, bounds, slots, experts).launch(grid=(width, 1, 1), block=(256, 1, 1), stream=stream)
