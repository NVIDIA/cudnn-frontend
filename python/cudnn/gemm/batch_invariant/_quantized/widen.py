# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The widened classes' converter warps: BF16 activation stages, landed by TMA, widened to the MMA's FP32 operand stages.

A BF16 value is exactly representable in FP32 and in TF32, so the widening changes no value: the MMA sees the activation the
caller passed. The converter follows the TMA ring stage by stage (the same tile order and k-tile count as the producer) and
fills the A ring consumed by the MMA warp. Very small batches instead load a chunk once, directly into shared memory."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def tcgen05_fence_before_thread_sync(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "tcgen05.fence::before_thread_sync;", "", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def tcgen05_fence_after_thread_sync(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "tcgen05.fence::after_thread_sync;", "", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def acquire_tmem_a(a_consumer):
    """The MMA side of the TMEM A hand-off: wait for the stage, then ``tcgen05.fence::after_thread_sync`` before the
    ``tcgen05.mma`` that reads it. Each converter thread has completed its ``tcgen05.st`` (``tcgen05.wait::st``) and fenced
    it before its arrive, so the stage is in tensor memory before the phase flips. The converter and the MMA share a CTA
    (the TMEM widen runs the 1-CTA instruction only), so the CTA-scoped arrive of ``PipelineAsyncUmma`` is the release."""
    handle = a_consumer.wait_and_advance()
    tcgen05_fence_after_thread_sync()
    return handle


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


@cute.jit
def widen_loop_tmem(
    k_tile_cnt: cutlass.Int32,
    tile_sched,
    land_consumer,
    a_producer,
    sLand: cute.Tensor,
    tA: cute.Tensor,
    thr_copy,
    tiled_copy,
    row,
):
    """The TMEM variant of ``widen_loop``: each landed BF16 stage is widened in registers and stored with ``tcgen05.st`` into
    the TMEM A stage ``a_producer`` hands out, which the MMA reads in place of an smem stage. ``tA``: the TMEM ring as
    (tile row, K element, stage). Each thread stores one row in K order."""
    bk = cute.size(sLand, mode=[1])
    # the register side of the store: this thread's row, its bk elements in K order (the TMEM side spans the whole warp)
    frag = thr_copy.partition_S(cute.make_identity_tensor((cute.size(tA, mode=[0]), bk))).shape
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        for _ in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            landed = land_consumer.wait_and_advance()
            handle = a_producer.acquire_and_advance()
            dst = thr_copy.partition_D(tA[(None, None, handle.index)])
            stage = sLand[(None, None, landed.index)]
            narrow = cute.make_rmem_tensor(frag, cutlass.BFloat16)
            # The swizzle XORs 16-byte vectors with row bits from the 64- or 128-byte landing layout.
            xor = row & 7 if cutlass.const_expr(bk == 64) else (row >> 1) & 3
            for j in cutlass.range_constexpr(bk // 8):
                src = cute.make_tensor((stage.iterator + row * bk + ((j ^ xor) * 8)).align(16), cute.make_layout(8))
                dst8 = cute.make_tensor(narrow.iterator + j * 8, cute.make_layout(8))
                cute.autovec_copy(src, dst8)
            wide = cute.make_rmem_tensor(frag, Float32)
            wide.store(narrow.load().to(Float32))
            tcgen05_fence_after_thread_sync()  # previous MMA released this TMEM slot
            cute.copy(tiled_copy, wide, dst)
            cute.arch.fence_view_async_tmem_store()  # the tcgen05.st complete before the MMA is signalled
            tcgen05_fence_before_thread_sync()
            # Only return the landing stage after the dependent TMEM store has consumed every shared load.
            landed.release()
            handle.commit()
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    a_producer.tail()


@cute.jit
def load_resident_a(a: cute.Tensor, sA: cute.Tensor, rows: cutlass.Constexpr, chunk, tid):
    """Widen one whole BF16 K chunk. Warp w loads stage w, eight rows per pass. No second tile can reuse this block.
    Both K and the chunk length are multiples of 32. The existing compressed K-major layout uses a 128-byte swizzle.
    """
    stage = tid // 32
    col = (tid % 4) * 8
    base = cutlass.Int64(sA.iterator.toint())
    for i in cutlass.range_constexpr(rows // 8):
        row = i * 8 + (tid % 32) // 4
        if stage * 32 < a.shape[1] and row < a.shape[0]:
            offset = cutlass.Int64(row) * a.stride[0] + cutlass.Int64(chunk) * a.stride[2] + stage * 32 + col
            src = cute.make_tensor((a.iterator + offset).align(16), cute.make_layout(8))
            frag = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            cute.autovec_copy(src, frag)
            wide = cute.make_rmem_tensor((8,), Float32)
            wide.store(frag.load().to(Float32))
            for j in cutlass.range_constexpr(2):
                addr = base + ((stage * rows + row) * 32 + col + j * 4) * 4
                addr = addr ^ (((addr >> 7) & 7) << 4)
                dst = cute.make_tensor(cute.make_ptr(Float32, addr, cutlass.AddressSpace.smem, assumed_align=16), cute.make_layout(4))
                cute.autovec_copy(cute.make_tensor(wide.iterator + j * 4, cute.make_layout(4)), dst)
    cute.arch.fence_view_async_shared()
