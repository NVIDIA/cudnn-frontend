# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The widened classes' converter warps: BF16 activation stages, landed by TMA, widened to the MMA's FP32 operand stages.

A BF16 value is exactly representable in FP32 and in TF32, so the widening changes no value: the MMA sees the activation the
caller passed. The converter follows the TMA ring stage by stage (the same tile order and k-tile count as the producer) and
fills an A ring of the same depth that the MMA warp consumes next to the weight stage."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32

#: elements each converter thread widens per row slab: one 8-byte BF16 load, one 16-byte FP32 store (one swizzle unit)
VEC = 4


@cute.jit
def widen_stage(sLand: cute.Tensor, sA: cute.Tensor, src_stage, dst_stage, rows: cutlass.Constexpr, a_rows: cutlass.Constexpr, bk: cutlass.Constexpr, tid):
    """Widen the first ``rows`` rows of landing stage ``src_stage`` into A stage ``dst_stage``. ``sLand`` is the unswizzled
    (rows, bk) BF16 ring; ``sA`` is the FP32 ring in the K-major 128-byte-swizzle layout: ``bk // 32`` atoms of one
    128-byte row per M row. The store address is swizzled by hand on the absolute shared address, as TMA and the MMA read it.
    Rows past ``rows`` keep whatever they hold and feed only output rows the store clips."""
    per_row = bk // VEC
    slab = 128 // per_row  # rows per pass of the 128 converter threads
    r = tid // per_row
    c = (tid % per_row) * VEC
    a_base = cutlass.Int64(sA.iterator.toint())
    for p in cutlass.range_constexpr(-(-rows // slab)):
        row = p * slab + r
        if cutlass.const_expr(rows % slab == 0) or row < rows:
            src = cute.make_tensor((sLand.iterator + (src_stage * (rows * bk) + row * bk + c)).align(8), cute.make_layout(VEC))
            # K-major A tiles its 128-byte atoms along M first: k-atom c // 32 starts a_rows rows past the previous one (the ring's rows per atom column)
            addr = a_base + (dst_stage * (a_rows * bk) + (c // 32) * (a_rows * 32) + row * 32 + c % 32) * 4
            addr = addr ^ (((addr >> 7) & 7) << 4)
            dst = cute.make_tensor(cute.make_ptr(Float32, addr, cutlass.AddressSpace.smem, assumed_align=16), cute.make_layout(VEC))
            dst.store(src.load().to(Float32))


@cute.jit
def widen_loop(
    k_tile_cnt: cutlass.Int32,
    tile_sched,
    ab_observer,
    a_producer,
    sLand: cute.Tensor,
    sA: cute.Tensor,
    rows: cutlass.Constexpr,
    a_rows: cutlass.Constexpr,
    bk: cutlass.Constexpr,
    tid,
    chunks=1,
):
    """``ab_observer`` waits on the TMA ring's full barriers without releasing them (the MMA warp releases the stage after it
    has consumed the widened copy, so the landing stage is not refilled while it is read). ``chunks``: the in-CTA chunk fold's
    count (1 otherwise)."""
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        for _ in cutlass.range(0, chunks * k_tile_cnt, 1, unroll=1):
            landed = ab_observer.wait_and_advance()
            handle = a_producer.acquire_and_advance()
            widen_stage(sLand, sA, landed.index, handle.index, rows, a_rows, bk, tid)
            cute.arch.fence_view_async_shared()  # the generic-proxy stores, visible to the MMA's async proxy
            handle.commit()
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    a_producer.tail()
