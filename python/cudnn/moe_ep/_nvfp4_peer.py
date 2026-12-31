# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-domain peer transport for 256-route dgrad tiles."""

import math
from contextlib import ExitStack
from weakref import finalize

import cutlass
from cutlass import cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cuda.bindings import driver as cuda
import torch

from cudnn._cutlass_compat import AddressSpace, SmemAllocator
from cudnn.frost.tile_dsl.pointwise import div_rn_f32
from ._nvfp4_schedule import _result


class PeerDgradStore:
    """Store a single-CTA MMA output subtile into BF16 source-order route slots."""

    def __init__(self, peer_count, slots_per_rank, hidden):
        self.peer_count = peer_count
        self.slots_per_rank = slots_per_rank
        self.hidden = hidden

    @cute.jit
    def store(self, shared, stage, thread, threads, tile, cta_shape, epi_tile, subtile, args):
        peers, slots, divisor = args
        m, n = cute.size(epi_tile[0]), cute.size(epi_tile[1])
        # Accumulator subtiles advance in M before N. Each vector is wholly
        # inside a row because the prepared path uses full 128-column CTA tiles.
        rows_per_column = cta_shape[0] // m
        row_base = tile[0] * cta_shape[0] + subtile % rows_per_column * m
        col_base = tile[1] * cta_shape[1] + subtile // rows_per_column * n
        div_val = divisor[0]
        has_div = div_val != 1.0
        vec = 8 if (n % 8 == 0 and (m * n) % (threads * 8) == 0) else 4
        for part in cutlass.range_constexpr(m * n // (threads * vec)):
            element = (part * threads + thread) * vec
            row, col = element // n, element % n
            slot = slots[row_base + row]
            if slot >= 0:
                dst = cute.make_ptr(cutlass.BFloat16, peers[slot // self.slots_per_rank], AddressSpace.gmem)
                offset = (slot % self.slots_per_rank) * self.hidden + col_base + col
                values = cute.make_rmem_tensor((vec,), cutlass.Float32)
                for j in cutlass.range_constexpr(vec):
                    values[j] = shared[row, col + j, stage]
                if has_div:
                    for j in cutlass.range_constexpr(vec):
                        values[j] = div_rn_f32(values[j], div_val)
                out_bf16 = cute.make_rmem_tensor((vec,), cutlass.BFloat16)
                out_bf16.store(values.load().to(cutlass.BFloat16))
                cute.autovec_copy(out_bf16, cute.make_tensor((dst + offset).align(vec * 2), cute.make_layout(vec)))


class PeerKernels:
    def __init__(self, tokens, h, k):
        self.tokens, self.h, self.k = tokens, h, k
        self.local_reduce = h >= 1024
        self.dx_dtype = torch.bfloat16 if self.local_reduce else torch.float32
        self.threads = 128
        self.chunk = 128
        if self.local_reduce:
            # Aim for two comparable transfers per row, aligned to 1024 features
            # so vectorized 8-BF16 (16-byte) reductions cover every chunk cleanly.
            self.chunk = min(4096, max(1024, ((h + 2047) // 2048) * 1024))
        self.chunks = (h + self.chunk - 1) // self.chunk
        # All offsets are in bytes relative to a peer's mapped allocation.
        self.prob = tokens * h * 2
        self.dx = (self.prob + tokens * k * 4 + 15) // 16 * 16
        self.dp = self.dx + tokens * k * h * self.dx_dtype.itemsize
        self.flags = self.dp + tokens * k * 4
        flag_count = 1 if self.local_reduce else tokens * self.chunks
        self.combined = (self.flags + flag_count * 4 + 15) // 16 * 16
        self.nbytes = self.combined + tokens * h * 2

    @cute.kernel
    def receive(self, base: cute.Tensor, slots: cute.Tensor, y: cute.Tensor, p: cute.Tensor):
        row, chunk, _ = cute.arch.block_idx()
        lane = cute.arch.thread_idx()[0]
        slot = slots[row]
        if cutlass.const_expr(self.local_reduce):
            # A 64-bit transaction moves four contiguous BF16 activations.
            dst = cute.recast_ptr(y.iterator, dtype=cutlass.Int64)
            for part in cutlass.range_constexpr(self.chunk // (4 * self.threads)):
                word = chunk * (self.chunk // 4) + part * self.threads + lane
                if word < self.h // 4:
                    value = cutlass.Int64(0)
                    if slot >= 0:
                        token = slot // self.k
                        src = cute.make_ptr(cutlass.Int64, base[token // self.tokens], AddressSpace.gmem)
                        value = cute.arch.load(src + (token % self.tokens) * (self.h // 4) + word, cutlass.Int64)
                    cute.arch.store(dst + row * (self.h // 4) + word, value)
        else:
            for part in cutlass.range_constexpr(self.chunk // self.threads):
                col = chunk * self.chunk + part * self.threads + lane
                if col < self.h:
                    val = cutlass.BFloat16(0.0)
                    if slot >= 0:
                        token = slot // self.k
                        ptr = cute.make_ptr(cutlass.BFloat16, base[token // self.tokens], AddressSpace.gmem)
                        val = cute.make_tensor(ptr, cute.make_layout(self.tokens * self.h))[(token % self.tokens) * self.h + col]
                    y[row, col] = val
        if chunk == 0 and lane == 0:
            prob = cutlass.Float32(0)
            if slot >= 0:
                ptr = cute.make_ptr(cutlass.Float32, base[slot // (self.tokens * self.k)] + self.prob, AddressSpace.gmem)
                prob = cute.arch.load(ptr + slot % (self.tokens * self.k), cutlass.Float32)
            p[row] = prob

    receive.set_name_prefix("cudnn")

    @cute.kernel
    def publish(self, base: cute.Tensor, slots: cute.Tensor, dx: cute.Tensor, dp: cute.Tensor, generation: cute.Tensor, divisor):
        row, chunk, _ = cute.arch.block_idx()
        last = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(1), byte_alignment=4)
        lane = cute.arch.thread_idx()[0]
        slot = slots[row]
        if slot >= 0:
            peer = base[slot // (self.tokens * self.k)]
            local = slot % (self.tokens * self.k)
            if cutlass.const_expr(self.local_reduce):
                dst_bf16 = cute.make_ptr(cutlass.BFloat16, peer + self.dx, AddressSpace.gmem)
                for part in cutlass.range_constexpr(self.chunk // (4 * self.threads)):
                    col = chunk * self.chunk + (part * self.threads + lane) * 4
                    if col < self.h:
                        vals = cute.make_rmem_tensor((4,), cutlass.Float32)
                        cute.autovec_copy(cute.make_tensor((dx.iterator + row * self.h + col).align(16), cute.make_layout(4)), vals)
                        if cutlass.const_expr(divisor is not None):
                            if divisor[0] != 1.0:
                                for j in cutlass.range_constexpr(4):
                                    vals[j] = div_rn_f32(vals[j], divisor[0])
                        out_bf16 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                        out_bf16.store(vals.load().to(cutlass.BFloat16))
                        cute.autovec_copy(out_bf16, cute.make_tensor((dst_bf16 + local * self.h + col).align(8), cute.make_layout(4)))
            else:
                ptr = cute.make_ptr(cutlass.Float32, peer + self.dx, AddressSpace.gmem)
                for part in cutlass.range_constexpr(self.chunk // self.threads):
                    col = chunk * self.chunk + part * self.threads + lane
                    if col < self.h:
                        value = dx[row, col]
                        if cutlass.const_expr(divisor is not None):
                            if divisor[0] != 1.0:
                                value = div_rn_f32(value, divisor[0])
                        cute.arch.store(ptr + local * self.h + col, value)
            if chunk == 0 and lane == 0:
                dprob = cute.make_ptr(cutlass.Float32, peer + self.dp, AddressSpace.gmem)
                cute.arch.store(dprob + local, dp[row])
            # When local_reduce is True, finish() synchronizes via handle.barrier()
            # and runs reduce_all directly, so per-chunk NVLink flag atomics are skipped.
            if cutlass.const_expr(not self.local_reduce):
                # Each route has exactly one writer per chunk. The CTA barrier
                # orders all lanes' payload stores before the lane-0 system RMW.
                # Its acquire/release chain joins the previous K-1 writers; the
                # second CTA barrier propagates that acquire to the reading lanes.
                cute.arch.sync_threads()
                token = local // self.k
                if lane == 0:
                    counts = cute.make_ptr(cutlass.Int32, peer + self.flags, AddressSpace.gmem)
                    prior = cute.arch.atomic_add(counts + token * self.chunks + chunk, cutlass.Int32(1), sem="acq_rel", scope="sys")
                    last[0] = (prior == generation[0] * self.k + (self.k - 1)).to(cutlass.Int32)
                cute.arch.sync_threads()
                if last[0] != 0:
                    for part in cutlass.range_constexpr(self.chunk // self.threads):
                        col = chunk * self.chunk + part * self.threads + lane
                        if col < self.h:
                            total = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(self.k):
                                total += cute.arch.load(ptr + (token * self.k + k) * self.h + col, cutlass.Float32)
                            combined = cute.make_ptr(cutlass.Uint16, peer + self.combined, AddressSpace.gmem)
                            cute.arch.store(combined + token * self.h + col, total.to(cutlass.BFloat16).bitcast(cutlass.Uint16))

    publish.set_name_prefix("cudnn")

    @cute.kernel
    def signal_return(self, base, slots, dp):
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        slot = slots[row]
        if slot >= 0:
            peer = base[slot // (self.tokens * self.k)]
            local = slot % (self.tokens * self.k)
            dprob = cute.make_ptr(cutlass.Float32, peer + self.dp, AddressSpace.gmem)
            cute.arch.store(dprob + local, dp[row])

    signal_return.set_name_prefix("cudnn")

    @cute.jit
    def notify(self, base: cute.Tensor, slots: cute.Tensor, dp: cute.Tensor, stream: cuda.CUstream):
        self.signal_return(base, slots, dp).launch(grid=(slots.shape[0] // 128, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def reduce_all(self, dx, combined, token_count: cutlass.Int32):
        """Post-barrier vectorized BF16 -> FP32 accumulate -> BF16 top-k combine (zero flags/atomics)."""
        tid = cute.arch.thread_idx()[0]
        entry = cute.arch.block_idx()[0]
        limit = token_count * self.chunks
        while entry < limit:
            token = entry // self.chunks
            chunk_id = entry % self.chunks
            if cutlass.const_expr(self.tokens * self.k * self.h > 2**31):
                token = token.to(cutlass.Int64)
            for part in cutlass.range_constexpr(self.chunk // (8 * self.threads)):
                col = chunk_id * self.chunk + (part * self.threads + tid) * 8
                if col < self.h:
                    total = cute.make_rmem_tensor((8,), cutlass.Float32)
                    total.fill(0.0)
                    for slot in cutlass.range_constexpr(self.k):
                        ptr = dx.iterator + (token * self.k + slot) * self.h + col
                        raw = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                        cute.autovec_copy(cute.make_tensor(ptr.align(16), cute.make_layout(8)), raw)
                        total.store(total.load() + raw.load().to(cutlass.Float32))
                    result = cute.make_rmem_tensor((8,), cutlass.BFloat16)
                    result.store(total.load().to(cutlass.BFloat16))
                    ptr = combined.iterator + token * self.h + col
                    cute.autovec_copy(result, cute.make_tensor(ptr.align(16), cute.make_layout(8)))
            entry += cute.arch.grid_dim()[0]

    reduce_all.set_name_prefix("cudnn")

    @cute.jit
    def combine_all(self, dx: cute.Tensor, combined: cute.Tensor, token_count: cutlass.Int32, stream: cuda.CUstream):
        self.reduce_all(dx, combined, token_count).launch(grid=(min(self.tokens * self.chunks, 2048), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def get(self, base: cute.Tensor, slots: cute.Tensor, y: cute.Tensor, p: cute.Tensor, stream: cuda.CUstream):
        self.receive(base, slots, y, p).launch(grid=(slots.shape[0], self.chunks, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def put(self, base: cute.Tensor, slots: cute.Tensor, dx: cute.Tensor, dp: cute.Tensor, gen: cute.Tensor, divisor, stream: cuda.CUstream):
        self.publish(base, slots, dx, dp, gen, divisor).launch(grid=(slots.shape[0], self.chunks, 1), block=(self.threads, 1, 1), stream=stream)


@cute.kernel
def _peer_amax_kernel(slots: cute.Tensor, result: cute.Tensor):
    maximum = cutlass.Float32(0.0)
    for rank in cutlass.range_constexpr(slots.shape[0]):
        ptr = cute.make_ptr(cutlass.Float32, slots[rank], AddressSpace.gmem)
        maximum = cute.arch.fmax(maximum, cute.arch.load(ptr, cutlass.Float32))
    result[0] = maximum


_peer_amax_kernel.set_name_prefix("cudnn")


@cute.jit
def _peer_amax(slots: cute.Tensor, result: cute.Tensor, stream: cuda.CUstream):
    _peer_amax_kernel(slots, result).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


class TileExchange:
    def __init__(self, state):
        t, h, k = state.max_tokens, state.h, state.k
        kernel = PeerKernels(t, h, k)
        self.handle = None
        need_amax = state.path.dy_norm is None or state.path.input_norm is None
        share_amax = state.topology.ep_size > 1 and need_amax
        if state.topology.ep_size == 1:
            self.heap = torch.empty((kernel.nbytes,), dtype=torch.uint8, device=state.device)
            peers = [self.heap.data_ptr()]
        else:
            from torch.distributed import _symmetric_memory as symm

            # Append the publication slot without changing any tile offsets.
            nbytes = kernel.nbytes + (torch.float32.itemsize if share_amax else 0)
            self.heap = symm.empty(nbytes, dtype=torch.uint8, device=state.device)
            self.handle = symm.rendezvous(self.heap, state.group)
            peers = [self.handle.get_buffer(r, (nbytes,), torch.uint8).data_ptr() for r in range(state.topology.ep_size)]
        self.heap.zero_()

        def view(start, shape, dtype):
            size = math.prod(shape) * dtype.itemsize
            return self.heap[start : start + size].view(dtype).reshape(shape)

        self.dy = view(0, (t, h), torch.bfloat16)
        self.prob = view(kernel.prob, (t, k), torch.float32)
        self.dx = view(kernel.dx, (t * k, h), kernel.dx_dtype)
        self.dp = view(kernel.dp, (t, k), torch.float32)
        self.flags = view(kernel.flags, (1 if kernel.local_reduce else t * kernel.chunks,), torch.int32)
        self.combined = view(kernel.combined, (t, h), torch.bfloat16)
        self.top_k = k
        self.gen = torch.zeros(1, device=state.device, dtype=torch.int32)
        self.ptrs = torch.tensor(peers, device=state.device)
        self.dy_amax = None
        self.peer_amax = None
        if need_amax:
            self.dy_amax = torch.empty(1, dtype=torch.float32, device=state.device)
            self.local_amax = view(kernel.nbytes, (1,), torch.float32) if share_amax else self.dy_amax
            self.dy_extrema = tuple(torch.empty((), dtype=torch.bfloat16, device=state.device) for _ in range(2))
        if share_amax:
            self.amax_ptrs = self.ptrs + kernel.nbytes
            self.peer_amax = cute.compile(
                _peer_amax,
                make_fake_compact_tensor(cutlass.Int64, (len(peers),), stride_order=(0,), assumed_align=8),
                make_fake_compact_tensor(cutlass.Float32, (1,), stride_order=(0,), assumed_align=4),
                make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )
        self.inputs = [
            (torch.empty((256, h), dtype=torch.bfloat16, device=state.device), torch.empty(256, dtype=torch.float32, device=state.device)) for _ in range(2)
        ]
        self.mma_ready = [torch.cuda.Event() for _ in range(state.rows // 256)]
        # Pooled handles can alias the caller's capture stream after pool
        # wraparound. The child graph needs two distinct, owned non-pool handles
        # that are recycled instead of destroyed so PyTorch's caching allocator
        # never synchronizes a destroyed ExternalStream.
        from ._nvfp4_schedule import acquire_non_pool_stream, release_non_pool_stream

        with torch.cuda.device(state.device), ExitStack() as cleanup:
            streams = []
            for _ in range(2):
                raw, ext = acquire_non_pool_stream(state.device)
                cleanup.callback(release_non_pool_stream, state.device, raw)
                streams.append(ext)
            self.get_stream, self.put_stream = streams
            self._release = finalize(self, cleanup.pop_all().close)
            self._release.atexit = False
        self.events = [[torch.cuda.Event() for _ in range(state.rows // 256)] for _ in range(3)]
        self.sent = [torch.cuda.Event() for _ in range(state.rows // 256)]
        self.start = torch.cuda.Event()
        self.end = torch.cuda.Event()

        self.combine_all = None
        if kernel.local_reduce:

            def flat(dtype, length, align=4):
                return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=align)

            self.combine_all = cute.compile(
                kernel.combine_all,
                flat(cutlass.BFloat16, self.dx.numel(), align=16),
                flat(cutlass.BFloat16, self.combined.numel(), align=16),
                cutlass.Int32(t),
                make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )
        self.get, self.put = self.compile_transfer(kernel, 256)

    def close(self):
        self._release()

    def compile_notification(self, kernel, rows):
        if not kernel.local_reduce:
            raise ValueError("direct_return notification requires PeerKernels.local_reduce=True")

        def vector(dtype, length):
            return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=dtype.width // 8)

        return cute.compile(
            kernel.notify,
            vector(cutlass.Int64, self.ptrs.numel()),
            vector(cutlass.Int64, rows),
            vector(cutlass.Float32, rows),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    def compile_transfer(self, kernel, rows, *, scale_dx=False):
        def fake(dtype, *shape):
            return make_fake_compact_tensor(dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=4)

        stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        base = fake(cutlass.Int64, self.ptrs.numel())
        slots = fake(cutlass.Int64, rows)
        gen = fake(cutlass.Int32, 1)
        return (
            cute.compile(kernel.get, base, slots, fake(cutlass.BFloat16, rows, kernel.h), fake(cutlass.Float32, rows), stream, options="--enable-tvm-ffi"),
            cute.compile(
                kernel.put,
                base,
                slots,
                fake(cutlass.Float32, rows, kernel.h),
                fake(cutlass.Float32, rows),
                gen,
                fake(cutlass.Float32, 1) if scale_dx else None,
                stream,
                options="--enable-tvm-ffi",
            ),
        )

    def begin(self, dy, prob, overlap):
        main = torch.cuda.current_stream()
        self.reader = self.get_stream if overlap else main
        self.writer = self.put_stream if overlap else main
        self.dy[: len(dy)].copy_(dy)
        self.prob[: len(prob)].copy_(prob)
        if self.combine_all is None:
            self.gen.add_(1)
            torch.mul(self.gen.expand_as(self.flags), self.top_k, out=self.flags)
        if self.dy_amax is not None:
            # An empty source can still host experts processing another rank's gradients.
            if dy.numel():
                lo, hi = torch.aminmax(dy, out=self.dy_extrema)
                torch.maximum(hi.view(1), lo.neg_().view(1), out=self.local_amax)
            else:
                self.local_amax.zero_()
        if self.handle is not None:
            self.handle.barrier()
        if self.peer_amax is not None:
            # The input barrier publishes every local maximum. Keep those slots
            # read-only until finish() so slower peers can still load them.
            self.peer_amax(self.amax_ptrs, self.dy_amax, cuda.CUstream(main.cuda_stream))
        self.start.record(main)

    def prefetch(self, tile, slots):
        received, consumed, _ = self.events
        if tile > 0:
            self.reader.wait_event(self.mma_ready[tile - 1])
        if tile >= 2:
            self.reader.wait_event(consumed[tile - 2])
        self.get(self.ptrs, slots, *self.inputs[tile % 2], cuda.CUstream(self.reader.cuda_stream))
        received[tile].record(self.reader)

    def take(self, tile):
        torch.cuda.current_stream().wait_event(self.events[0][tile])
        return self.inputs[tile % 2]

    def send(self, tile, slots, dx, dp, out, *, ready=None):
        if ready is None:
            ready = self.events[2][tile]
            ready.record(torch.cuda.current_stream())
        self.writer.wait_event(ready)
        stream = cuda.CUstream(self.writer.cuda_stream)
        self.put(self.ptrs, slots, dx, dp, self.gen, None, stream)
        self.sent[tile].record(self.writer)

    def combine_ready(self, stream):
        if self.combine_all is not None:
            dst = getattr(self, "_combine_dst", self.combined)
            count = getattr(self, "_combine_count", self.combined.shape[0])
            self.combine_all(self.dx.view(-1), dst.view(-1), count, cuda.CUstream(stream.cuda_stream))

    def finish(self, out, count):
        main = torch.cuda.current_stream()
        self.end.record(self.writer)
        main.wait_event(self.end)
        if self.handle is not None:
            self.handle.barrier()
        if self.combine_all is not None:
            dst = out.grad_activation
            direct = dst.is_contiguous() and dst.data_ptr() % 16 == 0 and dst.numel() == self.combined.numel()
            self._combine_dst = dst if direct else self.combined
            self._combine_count = count
            try:
                self.combine_ready(main)
            finally:
                self._combine_dst = self.combined
                self._combine_count = self.combined.shape[0]
            if not direct:
                dst[:count].copy_(self.combined[:count])
        else:
            self.combine_ready(main)
            out.grad_activation[:count].copy_(self.combined[:count])
        out.dprob[:count].copy_(self.dp[:count])
