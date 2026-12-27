# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic expert-grouped NVFP4 weight gradients over a ragged token K."""

import cutlass
from cutlass import cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cuda.bindings import driver as cuda
import torch

from cudnn._cutlass_compat import AddressSpace
from cudnn.gemm.cutedsl.grouped.wgrad._blockscaled_api import GroupedGemmWgradBlockScaledAPI


class WindowEnds:
    """Compute window-local ragged expert boundaries and tile base in a single CTA."""

    def __init__(self, experts: int, device):
        self.experts = experts
        ends_fake = make_fake_compact_tensor(cutlass.Int32, (experts,), stride_order=(0,), assumed_align=4)
        bounds_fake = make_fake_compact_tensor(cutlass.Int64, (2,), stride_order=(0,), assumed_align=8)
        base_fake = make_fake_compact_tensor(cutlass.Int64, (1,), stride_order=(0,), assumed_align=8)
        self.fn = cute.compile(
            self,
            ends_fake,
            bounds_fake,
            cutlass.Int32(0),
            cutlass.Int32(0),
            base_fake,
            ends_fake,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, global_ends, bounds, offset: cutlass.Int32, max_tiles: cutlass.Int32, slot_base, window_ends):
        tid = cute.arch.thread_idx()[0]
        base_tile = bounds[0] + offset.to(cutlass.Int64)
        if tid == 0:
            slot_base[0] = base_tile
        start_rows = base_tile * cutlass.Int64(256)
        cap_rows = max_tiles.to(cutlass.Int64) * cutlass.Int64(256)
        idx = tid
        while idx < self.experts:
            rel = global_ends[idx].to(cutlass.Int64) - start_rows
            if rel < cutlass.Int64(0):
                rel = cutlass.Int64(0)
            elif rel > cap_rows:
                rel = cap_rows
            window_ends[idx] = rel.to(cutlass.Int32)
            idx += 128

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        global_ends: cute.Tensor,
        bounds: cute.Tensor,
        offset: cutlass.Int32,
        max_tiles: cutlass.Int32,
        slot_base: cute.Tensor,
        window_ends: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(global_ends, bounds, offset, max_tiles, slot_base, window_ends).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    def run(self, global_ends, bounds, offset: int, max_tiles: int, slot_base, window_ends):
        self.fn(
            global_ends,
            bounds,
            offset,
            max_tiles,
            slot_base,
            window_ends,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


class GroupedOperand:
    def __init__(self, dim, rows, experts, device):
        self.dim = dim
        self.rows = rows
        self.padded = (dim + 127) // 128 * 128
        self.experts = experts
        self.data = torch.empty((dim, rows // 2), dtype=torch.uint8, device=device)
        self.sf = torch.empty((self.padded, rows // 16), dtype=torch.float8_e4m3fn, device=device)
        self._zero_base = torch.zeros((1,), dtype=torch.int64, device=device)
        self._src_ptrs = torch.zeros((2,), dtype=torch.int64, device=device)

        def flat(dtype, size, align=4):
            return make_fake_compact_tensor(dtype, (size,), stride_order=(0,), assumed_align=align)

        self.launch = cute.compile(
            self.reorder,
            flat(cutlass.Int64, 2, align=8),
            flat(cutlass.Int64, cute.sym_int(), align=8),
            flat(cutlass.Int32, experts, align=4),
            flat(cutlass.Int64, dim * rows // 16, align=16),
            flat(cutlass.Uint8, self.padded * rows // 16, align=16),
            flat(cutlass.Int64, 1, align=8),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, src_ptrs, experts, ends, ordered, blocked, tile_base):
        # One CTA copies one 128-feature fragment of a route tile. Iterate
        # only over the window-local compact prefix published in ``ends``.
        groups = (self.dim + 127) // 128
        job = cute.arch.block_idx()[0]
        base_tile = tile_base[0].to(cutlass.Int32)
        limit = ends[self.experts - 1] // 256 * groups
        data_ptr = cute.make_ptr(cutlass.Int64, src_ptrs[0], AddressSpace.gmem)
        sf_ptr = cute.make_ptr(cutlass.Uint8, src_ptrs[1], AddressSpace.gmem)
        while job < limit:
            local_tile = job // groups
            src_tile = base_tile + local_tile
            e = experts[src_tile].to(cutlass.Int32)
            start = cutlass.Int32(0)
            if e > 0:
                start = ends[e - 1] // 256
            blocks = ends[e] // 256 - start
            for part in cutlass.range_constexpr(2):
                tid = cute.arch.thread_idx()[0] + 256 * part
                row = job % groups * 128 + tid // 4
                gi = tid % 4 * 4
                if row < self.dim:
                    at = (cutlass.Int64(src_tile) * self.dim + row) * 16 + gi
                    col = (local_tile - start) * 16 + gi
                    dst = cutlass.Int64(start) * self.dim * 16 + cutlass.Int64(row) * blocks * 16 + col
                    # Four adjacent K scales stay adjacent in both the public
                    # format and the MMA scale atom. Move their payload together.
                    words = cute.make_rmem_tensor((4,), cutlass.Int64)
                    cute.autovec_copy(cute.make_tensor((data_ptr + at).align(16), cute.make_layout(4)), words)
                    cute.autovec_copy(words, cute.make_tensor((ordered.iterator + dst).align(16), cute.make_layout(4)))
                    sf_atom = cutlass.Int64(row // 128) * blocks * 4 + col // 4
                    swz = (row % 32) * 16 + (row % 128 // 32) * 4 + col % 4
                    index = cutlass.Int64(start) * self.padded * 16 + sf_atom * 512 + swz
                    source = cute.recast_ptr((sf_ptr + at).align(4), dtype=cutlass.Uint32)
                    dest = cute.recast_ptr((blocked.iterator + index).align(4), dtype=cutlass.Uint32)
                    cute.arch.store(dest, cute.arch.load(source, cutlass.Uint32))
            job += cute.arch.grid_dim()[0]

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def reorder(
        self,
        src_ptrs: cute.Tensor,
        experts: cute.Tensor,
        ends: cute.Tensor,
        ordered: cute.Tensor,
        blocked: cute.Tensor,
        tile_base: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(src_ptrs, experts, ends, ordered, blocked, tile_base).launch(grid=(512, 1, 1), block=(256, 1, 1), stream=stream)

    def bind_ptrs(self, data, sf):
        self._src_ptrs[0].fill_(data.data_ptr())
        self._src_ptrs[1].fill_(sf.data_ptr())

    def bind_bound(self, experts, ends, *, tile_base=None):
        self.launch(
            self._src_ptrs,
            experts,
            ends,
            self.data.view(torch.int64).view(-1),
            self.sf.view(torch.uint8).view(-1),
            self._zero_base if tile_base is None else tile_base.view(1),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    def bind(self, data, sf, experts, ends, *, tile_base=None):
        self.bind_ptrs(data, sf)
        self.bind_bound(experts, ends, tile_base=tile_base)


class GroupedWgrad:
    def __init__(self, m, n, rows, experts, ends, device, expected_routes, norm, *, windowed: bool = False):
        self.m, self.n, self.rows, self.experts, self.device = m, n, rows, experts, device
        self.windowed = windowed
        self.ends = ends
        self.a = GroupedOperand(m, rows, experts, device)
        self.b = GroupedOperand(n, rows, experts, device)
        self.lhs = self.a.data.view(torch.float4_e2m1fn_x2)
        self.rhs = self.b.data.view(torch.float4_e2m1fn_x2).T
        self.one = torch.ones(experts, dtype=torch.float32, device=device)
        # Fuse 1/norm directly into GroupedGemmWgradBlockScaledAPI's epilogue global_scale_a
        # (eliminates a full FP32 read+write pass of grad.div_() and makes TMA accumulation exact).
        # Always keep scale_a distinct from self.one so auto backward norms can update it in place.
        self.scale_a = torch.full((experts,), 1.0 / norm, dtype=torch.float32, device=device)
        # A 256-wide N tile reduces FP32 epilogue work for large matrices.
        # Overwrite uses (128, 256)/(1, 2) for short K and (256, 256)/(2, 1) for long K;
        # accumulate_on_output=True uses (256, 256)/(2, 1) since (1, 2) + accumulate fails on SM100+.
        self.tile, self.cluster = (128, 128), (1, 1)
        self.accum_tile, self.accum_cluster = (128, 128), (1, 1)
        if min(m, n) >= 1024 and m % 256 == 0 and n % 512 == 0:
            self.tile, self.cluster = ((256, 256), (2, 1)) if expected_routes >= 1024 else ((128, 256), (1, 2))
            self.accum_tile, self.accum_cluster = (256, 256), (2, 1)
        # Fast DENSE kernels compiled with a 0-byte meta sample tensor (eliminating the
        # multi-GiB compile-time VRAM spike while keeping peak DENSE TMA throughput
        # and avoiding DISCRETE mode's per-op single-expert placeholder allocation).
        self.op = self._build_op(accumulate=False)
        self.op_accum = self._build_op(accumulate=True) if windowed else None

    def _build_op(self, *, accumulate: bool):
        tile, cluster = (self.accum_tile, self.accum_cluster) if accumulate else (self.tile, self.cluster)
        op = GroupedGemmWgradBlockScaledAPI(
            self.lhs,
            self.rhs,
            self.a.sf,
            self.b.sf,
            self.ends,
            sample_wgrad=torch.empty((self.experts, self.m, self.n), dtype=torch.float32, device="meta"),
            sample_global_scale_a=self.scale_a,
            sample_global_scale_b=self.one,
            mma_tiler_mn=tile,
            cluster_shape_mn=cluster,
            accumulate_on_output=accumulate,
            input_order="tensor_ragged",
        )
        op.check_support()
        op.compile()
        return op

    def prepare_accumulate(self):
        if self.op_accum is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up accumulate_wgrad=True / accumulate=True once before CUDA Graph capture")
            self.op_accum = self._build_op(accumulate=True)

    def run(
        self,
        grad,
        a,
        sfa,
        experts,
        ends,
        *,
        accumulate: bool = False,
        skip_a_bind: bool = False,
        use_bound_a: bool = False,
        tile_base=None,
    ):
        if not skip_a_bind:
            if use_bound_a:
                self.a.bind_bound(experts, ends, tile_base=tile_base)
            else:
                self.a.bind(a, sfa, experts, ends, tile_base=tile_base)
        op = self.op_accum if accumulate else self.op
        if op is None:
            op = self.op_accum = self._build_op(accumulate=True)
        op.execute(self.lhs, self.rhs, self.a.sf, self.b.sf, ends, grad, global_scale_a=self.scale_a, global_scale_b=self.one)
