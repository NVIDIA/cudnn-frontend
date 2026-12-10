# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32


@cute.jit
def transpose_dkv_quad(values, lane, lane_stride: cutlass.Constexpr):
    # Transpose each four-lane, four-column register tile.
    for stage in cutlass.range_constexpr(2):
        bit = 1 << stage
        high = (lane & (lane_stride * bit)) != 0
        for pair in cutlass.range_constexpr(2):
            lo = (pair // bit) * (2 * bit) + pair % bit
            hi = lo + bit
            a, b = values[lo], values[hi]
            exchanged = cute.arch.shuffle_sync_bfly(a if high else b, offset=lane_stride * bit)
            values[lo] = exchanged if high else a
            values[hi] = b if high else exchanged


@cute.jit
def launch_convert_d576(acc, dkv, seqlen, stream):
    rows = 8
    convert_d576(acc, dkv, seqlen).launch(grid=[cute.ceil_div(seqlen, rows), 1, 1], block=[32, rows, 1], stream=stream)


@cute.kernel
def convert_d576(acc: cute.Tensor, dkv: cute.Tensor, seqlen: Int32):
    """Unpack four D128 panels and the D64 key tail in public column order."""
    lane, warp, _ = cute.arch.thread_idx()
    block, _, batch = cute.arch.block_idx()
    row = block * cute.arch.block_dim()[1] + warp
    if row < seqlen:
        src = acc[None, row, (0, batch)]
        dst = dkv[None, row, (0, batch)]
        for panel in cutlass.range_constexpr(4):
            offset = panel * 128
            quad = cute.make_rmem_tensor((4,), Float32)
            quad.store(cute.make_tensor(src.iterator + offset + lane * 4, cute.make_layout(4)).load())
            transpose_dkv_quad(quad, lane, 1)
            # Each quarter warp now owns a 32-column tile in output order.
            col = (lane // 8) * 32 + ((lane % 8) // 4) * 4 + (lane % 4) * 8
            output = quad.load().to(dkv.element_type)
            ptr = dst.iterator + offset + col
            # A contiguous output can start at a scalar-aligned storage offset.
            width = dkv.element_type.width // 8 * 4
            if (dkv.iterator.toint() & (width - 1)) == 0:
                aligned = cute.make_ptr(dkv.element_type, ptr.llvm_ptr, cute.AddressSpace.gmem, assumed_align=width)
                cute.make_tensor(aligned, cute.make_layout(4)).store(output)
            else:
                for i in cutlass.range_constexpr(4):
                    dst[offset + col + i] = dkv.element_type(quad[i])
        # The D64 tail was deposited in pairs instead of quads.
        for half in cutlass.range_constexpr(2):
            k = lane // 2 + half * 16
            dst[512 + (k // 8) * 16 + k % 8 + (lane % 2) * 8] = dkv.element_type(src[512 + half * 32 + lane])
