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
#: the widest tile whose TMEM converter widens two 32-wide stages per pass (``widen_loop_tmem``'s ``pair``): its MMA takes
#: half the 128-wide tile's time per k-tile, less than one pass of the converter (a 64-wide ``k_block`` stage holds two)
TMEM_WIDEN_PAIR_MAX_TN = 64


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
def _load_row(land_consumer, a_producer, sLand: cute.Tensor, row, narrow):
    """Take the next landed BF16 stage and the next TMEM A stage, and load this thread's row of the one into ``narrow``.
    Returns both handles and the participants it advanced (the DSL carries a loop's objects only through names the loop body
    stores)."""
    bk = cute.size(sLand, mode=[1])
    landed = land_consumer.wait_and_advance()
    handle = a_producer.acquire_and_advance()
    stage = sLand[(None, None, landed.index)]
    # the landing stage is swizzled by its row width (64 bytes for 32 elements, 128 for 64): 16-byte chunk j of a row sits
    # at chunk j ^ xor
    xor = row & 7 if cutlass.const_expr(bk == 64) else (row >> 1) & 3
    for j in cutlass.range_constexpr(bk // 8):
        src = cute.make_tensor((stage.iterator + row * bk + ((j ^ xor) * 8)).align(16), cute.make_layout(8))
        dst8 = cute.make_tensor(narrow.iterator + j * 8, cute.make_layout(8))
        cute.autovec_copy(src, dst8)
    return landed, handle, land_consumer, a_producer


@cute.jit
def _store_row(landed, handle, tA: cute.Tensor, thr_copy, tiled_copy, narrow, wide):
    """Widen the row ``_load_row`` loaded, issue its ``tcgen05.st`` into the A stage and give the landing stage back; the
    caller waits for the store and commits the A stage."""
    # A BF16 value's FP32 bits are its own 16 bits followed by 16 zeros: of each 32-bit word of two BF16 values, the low one
    # shifted up and the high one masked (two integer instructions per word, one fewer than the conversion op)
    nw = cute.recast_tensor(narrow, cutlass.Int32)
    ww = cute.recast_tensor(wide, cutlass.Int32)
    for i in cutlass.range_constexpr(cute.size(nw)):
        ww[2 * i] = nw[i] << 16
        ww[2 * i + 1] = nw[i] & cutlass.Int32(-65536)  # 0xffff0000
    tcgen05_fence_after_thread_sync()  # the MMA's reads of this TMEM stage (its release) before the store
    cute.copy(tiled_copy, wide, thr_copy.partition_D(tA[(None, None, handle.index)]))
    # Rule 11, the store-anchored form: the store's registers are computed from every word loaded from the landing stage, so
    # once it has issued no load of the stage is unread, and the arrive is issued after it (SASS: the LDS.128s, the
    # conversion, STTM, then the landing SYNCS.ARRIVE). consume_then_arrive would put its fold on this loop's serial path.
    landed.release()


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
    chunks=1,
    pair: cutlass.Constexpr = False,
):
    """The TMEM variant of ``widen_loop``: each landed BF16 stage is widened in registers and stored with ``tcgen05.st`` into
    the TMEM A stage ``a_producer`` hands out, which the MMA reads in place of an smem stage. ``tA``: the TMEM ring as
    (lane = tile row, column = K element, stage); a thread stores the lane its warp may address, tile row ``row``, its K elements in order.
    ``pair``: widen two stages per pass, both stores in flight before one ``tcgen05.wait::st`` (``TMEM_WIDEN_PAIR_MAX_TN``);
    a pass holds two landing stages and two TMEM A stages, so both rings need at least two."""
    bk = cute.size(sLand, mode=[1])
    # the register side of the store: this thread's row, its bk elements in K order (the TMEM side spans the warp's lanes)
    frag = thr_copy.partition_S(cute.make_identity_tensor((cute.size(tA, mode=[0]), bk))).shape
    narrow = cute.make_rmem_tensor(frag, cutlass.BFloat16)
    wide = cute.make_rmem_tensor(frag, Float32)
    narrow1 = wide1 = None
    if cutlass.const_expr(pair):
        narrow1 = cute.make_rmem_tensor(frag, cutlass.BFloat16)
        wide1 = cute.make_rmem_tensor(frag, Float32)  # the first stage's registers stay live until its store completes
    total = chunks * k_tile_cnt
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        singles = total
        if cutlass.const_expr(pair):
            for _ in cutlass.range(0, total // 2, 1, unroll=1):
                # both rows loaded before either store, so the two stages' loads and stores overlap
                landed, handle, land_consumer, a_producer = _load_row(land_consumer, a_producer, sLand, row, narrow)
                landed1, handle1, land_consumer, a_producer = _load_row(land_consumer, a_producer, sLand, row, narrow1)
                _store_row(landed, handle, tA, thr_copy, tiled_copy, narrow, wide)
                _store_row(landed1, handle1, tA, thr_copy, tiled_copy, narrow1, wide1)
                cute.arch.fence_view_async_tmem_store()  # both tcgen05.st complete before the MMA is signalled
                tcgen05_fence_before_thread_sync()
                handle.commit()
                handle1.commit()
            singles = total % 2
        for _ in cutlass.range(0, singles, 1, unroll=1):
            landed, handle, land_consumer, a_producer = _load_row(land_consumer, a_producer, sLand, row, narrow)
            _store_row(landed, handle, tA, thr_copy, tiled_copy, narrow, wide)
            cute.arch.fence_view_async_tmem_store()  # the tcgen05.st complete before the MMA is signalled
            tcgen05_fence_before_thread_sync()
            # CTA-scoped is enough only because the MMA runs in this CTA. A 2-CTA TMEM widen would need a cluster-scope
            # release here (on SM100 a GPU-scope membar per arrive, 1.8-3.5x on this loop); widen_tmem_ok excludes it.
            handle.commit()  # arrives on the leader CTA's barrier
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
