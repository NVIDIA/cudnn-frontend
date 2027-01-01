# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiled byte transpose for already quantized W4A8 training weights."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from ...._cutlass_compat import SmemAllocator


class W4A8PackKernel:
    """Transpose 128x128 bytes, optionally interleaving gate/up on either axis."""

    def __init__(self, mode: str):
        self.mode = mode

    @cute.jit
    def __call__(
        self, src: cute.Pointer, dst: cute.Pointer, src_sf: cute.Pointer, dst_sf: cute.Pointer, experts: Int32, rows: Int32, cols: Int32, stream: cuda.CUstream
    ):
        self._kernel(src, dst, src_sf, dst_sf, rows, cols).launch(grid=[cols // 128, rows // 128, experts], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def _kernel(self, src: cute.Pointer, dst: cute.Pointer, src_sf: cute.Pointer, dst_sf: cute.Pointer, rows: Int32, cols: Int32):
        bx, by, expert = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        lane, warp = tid % 32, tid // 32
        # Both operands are compact, word-addressed matrices. The host admits
        # whole tiles only. Use 64-bit offsets across the expert batch.
        base = Int64(expert) * rows * (cols // 4)
        smem = SmemAllocator()
        # Padding the transposed dimension by one word avoids bank
        # conflicts. Each CTA fills the tile once and never refills it.
        tile = smem.allocate_tensor(Int32, cute.make_layout((32, 32, 4), stride=(33, 1, 1056)), 16)
        for step in cutlass.range_constexpr(4):
            group = warp + 8 * step
            row = by * 128 + group * 4
            if cutlass.const_expr(self.mode == "backward"):
                # The destination holds 16-byte strips of packed gate and up.
                row = (row // 32) * 16 + ((row // 16) % 2) * (rows // 2) + row % 16
            for j in cutlass.range_constexpr(4):
                addr = base + Int64(row + j) * (cols // 4) + bx * 32 + lane
                tile[lane, group, j] = (src + addr).load()
        # Eight UE8M0 rows accompany the 128 packed rows. A thread gathers
        # four consecutive K scales for one channel into a blocked SF word.
        channel = bx * 128 + tid % 128
        block = by * 2 + tid // 128
        scale_base = Int64(expert) * (rows // 16) * cols
        word = Int32(0)
        for j in cutlass.range_constexpr(4):
            k = block * 4 + j
            if cutlass.const_expr(self.mode == "backward"):
                k = k // 2 + (k % 2) * (rows // 32)
            byte = (src_sf + scale_base + Int64(k) * cols + channel).load()
            # Widen the raw byte without sign extension into adjacent scales.
            word = word | ((Int32(byte) & 0xFF) << (8 * j))
        if cutlass.const_expr(self.mode == "forward"):
            up = Int32(channel >= cols // 2)
            channel = channel - up * (cols // 2)
            channel = (channel // 32) * 64 + up * 32 + channel % 32
        atom = Int64(channel // 128) * (rows // 64) + block
        index = atom * 128 + (channel % 32) * 4 + (channel % 128) // 32
        (dst_sf + scale_base // 4 + index).store(word)
        cute.arch.sync_threads()

        for step in cutlass.range_constexpr(4):
            group = warp + 8 * step
            row = bx * 128 + group * 4
            if cutlass.const_expr(self.mode == "forward"):
                # Forward interleaves 32 output channels at a time.
                up = Int32(row >= cols // 2)
                channel = row - up * (cols // 2)
                row = (channel // 32) * 64 + up * 32 + channel % 32
            a = tile[group, lane, 0]
            b = tile[group, lane, 1]
            c = tile[group, lane, 2]
            d = tile[group, lane, 3]
            # Each lane transposes a 4x4 byte patch in registers. Never
            # reinterpret the individual E2M1 nibbles as numeric values.
            for pair in cutlass.range_constexpr(2):
                ab = Int32(cute.arch.prmt(a, b, Int32(0x5140 + pair * 0x2222)))
                cd = Int32(cute.arch.prmt(c, d, Int32(0x5140 + pair * 0x2222)))
                for j in cutlass.range_constexpr(2):
                    word = Int32(cute.arch.prmt(ab, cd, Int32(0x5410 + j * 0x2222)))
                    addr = base + Int64(row + pair * 2 + j) * (rows // 4) + by * 32 + lane
                    (dst + addr).store(word)

    _kernel.set_name_prefix("cudnn")
