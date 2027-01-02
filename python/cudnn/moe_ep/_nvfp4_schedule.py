# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-controlled route windows using explicit, non-pool capture streams."""

import cutlass
from cutlass import cute
from cuda.bindings import driver as cuda
import torch

from cudnn._cutlass_compat import AddressSpace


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
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    def bind(self, bundle):
        for i, name in enumerate(self.names):
            tensor = getattr(bundle, name)
            self.external[i].fill_(0 if tensor is None else tensor.data_ptr())

    @cute.kernel
    def copy_window(self, external, local, words, base, n):
        cta, field, _ = cute.arch.block_idx()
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
        self, external: cute.Tensor, local: cute.Tensor, words: cute.Tensor, base: cute.Tensor, n: cutlass.Int32, fields: cutlass.Int32, stream: cuda.CUstream
    ):
        self.copy_window(external, local, words, base, n).launch(grid=(256, fields, 1), block=(256, 1, 1), stream=stream)

    def copy(self, base, n, fields=None):
        self.fn(
            self.external,
            self.local,
            self.words,
            base.view(1),
            n,
            self.count if fields is None else fields,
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
