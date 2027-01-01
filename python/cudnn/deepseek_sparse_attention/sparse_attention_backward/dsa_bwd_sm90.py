# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# CLI reduction adapted from https://github.com/021ai/cudnn-frontend at
# b7dabce8ff4cce93f98470be608b5923defd291d (Apache-2.0, this source file).


import math
import operator
from functools import partial
from typing import Callable, Literal, Optional, Tuple, Type

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import arith, llvm, nvvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator
from ._dkv_writeback_sm100 import store_dkv_quad

from cudnn.deepseek_sparse_attention.utils.copy import (
    load_s2r,
    tiled_copy_1d,
    tiled_copy_2d,
    tma_get_copy_fn,
)
from cudnn.deepseek_sparse_attention.utils.sm90.mma import (
    gemm_w_idx,
    gemm_zero_init,
    make_smem_layout,
    mma_partition_fragment_AB,
)
from cudnn.deepseek_sparse_attention.utils.sm90.bwd_barriers import NamedBarrierBwd
from cudnn.deepseek_sparse_attention.utils.seqlen import SeqlenInfoQK
from cudnn.deepseek_sparse_attention.utils.sort import SORT_SENTINEL, sort_cap, sort_query_rows, sort_smem_bytes
from cudnn.deepseek_sparse_attention.utils.sm90.bwd_tile_scheduler import (
    ParamsBase,
    SingleTileHeadFastScheduler,
    SingleTileScheduler,
    TileSchedulerArguments,
)
from cudnn.deepseek_sparse_attention.utils.sm90.primitives import (
    atomic_add_fp32,
    convert_layout_acc_frgA,
    cvt_f16,
    get_smem_store_atom,
    make_acc_tensor_frgA_view,
    make_acc_tensor_mn_view,
    predicate_k,
    red_add_fp32x4,
    select,
    transpose_view,
    warp_reduce,
)
from ._sm90_relay import SM90_CONFLICT_RANK_PLANES, SM90_CONFLICT_RANK_TICKET_PHASES, SM90_DETERMINISTIC_RELAY_CLUSTER_SIZES

_RANK_PLANE_BITS = SM90_CONFLICT_RANK_PLANES.bit_length() - 1
_RANK_STORE_BIT = _RANK_PLANE_BITS + 1
_RANK_CHAIN_SHIFT = _RANK_STORE_BIT + 1
# A 128-query wave's selection bitmap is four 32-bit words. Striping KV rows over the planes by row % 4 lets each
# plane keep one word per KV row and wave.
_RANK_BITMAP_WORDS = 4


@dsl_user_op
def _partial_cta_sync(barrier_id: int, thread_count: int, *, loc=None, ip=None):
    """Synchronize the relay warpgroup without an aligned-CTA promise."""
    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(thread_count).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u32x2(source: cute.Pointer, *, loc=None, ip=None):
    """Load two aligned 32-bit unsigned words with one 64-bit global load."""
    source_i64 = source.toint(loc=loc, ip=ip).ir_value()
    result_type = llvm.StructType.get_literal([T.i32()] * 2)
    values = llvm.inline_asm(
        result_type,
        [source_i64],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), values, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), values, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_u32x4(source: cute.Pointer, *, loc=None, ip=None):
    """Load four aligned 32-bit unsigned words with one 128-bit global load."""
    source_i64 = source.toint(loc=loc, ip=ip).ir_value()
    result_type = llvm.StructType.get_literal([T.i32()] * 4)
    values = llvm.inline_asm(
        result_type,
        [source_i64],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), values, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), values, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), values, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), values, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _load_f32x4(source: cute.Pointer, *, loc=None, ip=None):
    """Load four aligned FP32 values with one 128-bit streaming global load."""
    source_i64 = source.toint(loc=loc, ip=ip).ir_value()
    result_type = llvm.StructType.get_literal([T.f32()] * 4)
    values = llvm.inline_asm(
        result_type,
        [source_i64],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), values, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), values, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), values, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), values, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _store_zero_f32x4(destination: cute.Pointer, *, loc=None, ip=None) -> None:
    """Zero four aligned 32-bit words with one 128-bit global store."""
    destination_i64 = destination.toint(loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [destination_i64],
        "st.global.v4.b32 [$0], {0, 0, 0, 0};",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _wait_lower_relay_ranks(mask_ptr, lower_rank_mask: Uint32):
    """Acquire every lower relay rank that owns the same KV row."""
    current = cute.arch.load(mask_ptr, Uint32, sem="relaxed", scope="gpu")
    loop = cutlass.while_generate([current], lambda value: (value & lower_rank_mask) != Uint32(0))
    with loop as [value]:
        value = cute.arch.load(mask_ptr, Uint32, sem="relaxed", scope="gpu")
        cutlass.yield_out([value])
    acquired = cute.arch.load(mask_ptr, Uint32, sem="acquire", scope="gpu")
    acquire_loop = cutlass.while_generate([acquired], lambda value: (value & lower_rank_mask) != Uint32(0))
    with acquire_loop as [value]:
        value = cute.arch.load(mask_ptr, Uint32, sem="acquire", scope="gpu")
        cutlass.yield_out([value])


@cute.jit
def _wait_lower_relay_ranks64(mask_ptr, lower_rank_mask: Uint64):
    """Acquire every lower logical relay rank from a 64-bit ownership word."""
    current = cute.arch.load(mask_ptr, Uint64, sem="relaxed", scope="gpu")
    loop = cutlass.while_generate([current], lambda value: (value & lower_rank_mask) != Uint64(0))
    with loop as [value]:
        value = cute.arch.load(mask_ptr, Uint64, sem="relaxed", scope="gpu")
        cutlass.yield_out([value])
    acquired = cute.arch.load(mask_ptr, Uint64, sem="acquire", scope="gpu")
    acquire_loop = cutlass.while_generate([acquired], lambda value: (value & lower_rank_mask) != Uint64(0))
    with acquire_loop as [value]:
        value = cute.arch.load(mask_ptr, Uint64, sem="acquire", scope="gpu")
        cutlass.yield_out([value])


@cute.jit
def _wait_relay_ticket(counter_ptr, ticket: Uint32):
    """Acquire a lower rank's column-phase ticket.

    Spin on acquire loads: a ticket that is already published then costs one L2 round trip on WG1's critical path.
    """
    current = cute.arch.load(counter_ptr, Uint32, sem="acquire", scope="gpu")
    loop = cutlass.while_generate([current], lambda value: value < ticket)
    with loop as [value]:
        value = cute.arch.load(counter_ptr, Uint32, sem="acquire", scope="gpu")
        cutlass.yield_out([value])


@cute.jit
def _rank_tail_ptr(plane: cute.Tensor, padded_seqlen_kv: Int32, padded_head_dim: int):
    """Address the conflict-rank words after one dense plane's KV rows.

    Plane ``p`` holds, for KV rows ``p (mod 4)``, the 128-bit query bitmap of every wave, then each wave's count of
    earlier-wave selectors and the total count. Every plane then holds one ticket per column phase and KV row for its
    rank chain, and plane 0 ends with the work claim counter.
    """
    return cute.recast_ptr(plane.iterator, dtype=Uint32) + padded_seqlen_kv * padded_head_dim


@cute.jit
def _rank_bitmap_ptr(tail, wave_idx: Int32, kv_row: Int32, padded_seqlen_kv: Int32):
    """Address the first of a KV row's bitmap words for one wave."""
    return tail + wave_idx * padded_seqlen_kv + (kv_row - kv_row % _RANK_BITMAP_WORDS)


@cute.jit
def _rank_count_ptr(tail, wave_idx: Int32, kv_row: Int32, num_waves: Int32, padded_seqlen_kv: Int32):
    """Address a KV row's count of selectors in waves before ``wave_idx``; ``num_waves`` addresses the total."""
    return tail + num_waves * padded_seqlen_kv + wave_idx * (padded_seqlen_kv // _RANK_BITMAP_WORDS) + kv_row // _RANK_BITMAP_WORDS


@cute.jit
def _rank_ticket_ptr(tail, kv_row: Int32, ticket_phase, num_waves: Int32, padded_seqlen_kv: Int32):
    """Address one column phase's ticket of a KV row's rank chain: the number of chain writers done."""
    tickets = _rank_count_ptr(tail, num_waves + 1, Int32(0), num_waves, padded_seqlen_kv)
    return tickets + kv_row * SM90_CONFLICT_RANK_TICKET_PHASES + ticket_phase


@cute.jit
def _load_f32_head_to_smem(
    src: cute.Tensor,
    dst: cute.Tensor,
    tile_m: cutlass.Constexpr[int],
    tidx: cutlass.Int32,
    num_threads: cutlass.Constexpr[int],
    total_rows: cutlass.Constexpr[int],
    head_tile: cutlass.Int32,
    fill_value: Float32,
):
    rows_per_thread = cute.ceil_div(tile_m, num_threads)
    for i in cutlass.range_constexpr(rows_per_thread):
        row = i * num_threads + tidx
        if row < tile_m:
            head = head_tile * tile_m + row
            if head < total_rows:
                dst[row] = src[head]
            else:
                dst[row] = fill_value


class _FlashAttentionDSABackwardPreprocessSm90:
    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int,
        arch: Literal[80, 90, 100],
        m_block_size: int = 128,
        num_threads: int = 128,
    ):
        self.dtype = dtype
        self.m_block_size = m_block_size
        self.arch = arch
        # padding head_dim to a multiple of 32 as k_block_size
        hdim_multiple_of = 32
        self.head_dim_padded = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        self.check_hdim_oob = head_dim != self.head_dim_padded
        self.num_threads = num_threads

    @staticmethod
    def can_implement(dtype, head_dim, m_block_size, num_threads) -> bool:
        if dtype not in [cutlass.Float16, cutlass.BFloat16]:
            return False
        if head_dim % 8 != 0:
            return False
        if num_threads % 32 != 0:
            return False
        if num_threads < m_block_size:  # For multiplying lse with log2
            return False
        return True

    def _setup_attributes(self):
        # kBlockKGmem must be power of 2 for warp-level summing
        gmem_k_block_size = (
            128 if self.head_dim_padded % 128 == 0 else (64 if self.head_dim_padded % 64 == 0 else (32 if self.head_dim_padded % 32 == 0 else 16))
        )
        self.gmem_tiled_copy_O = tiled_copy_2d(self.dtype, gmem_k_block_size, self.num_threads)
        universal_copy_bits = 128
        num_copy_elems_dQaccum = universal_copy_bits // Float32.width
        assert (self.m_block_size * self.head_dim_padded // num_copy_elems_dQaccum) % self.num_threads == 0
        self.gmem_tiled_copy_dQaccum = tiled_copy_1d(Float32, self.num_threads, num_copy_elems_dQaccum)

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mdPsum: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mLSElog2: Optional[cute.Tensor],
        mAttnSink: Optional[cute.Tensor],
        mdSink: Optional[cute.Tensor],
        mdQaccum: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        stream: cuda.CUstream,
    ):
        # Get the data type and check if it is fp16 or bf16
        if cutlass.const_expr(not (mO.element_type == mdO.element_type)):
            raise TypeError("All tensors must have the same data type")
        if cutlass.const_expr(mO.element_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("Only Float16 or BFloat16 is supported")
        if cutlass.const_expr(mdPsum.element_type not in [Float32]):
            raise TypeError("dPsum tensor must be Float32")
        if cutlass.const_expr(mdQaccum is not None):
            if cutlass.const_expr(mdQaccum.element_type not in [Float32]):
                raise TypeError("dQaccum tensor must be Float32")
        if cutlass.const_expr(mLSE is not None):
            assert mLSElog2 is not None, "If mLSE is provided, mLSElog2 must also be provided"
            if cutlass.const_expr(mLSE.element_type not in [Float32]):
                raise TypeError("LSE tensor must be Float32")
            if cutlass.const_expr(mLSElog2.element_type not in [Float32]):
                raise TypeError("LSElog2 tensor must be Float32")
        if cutlass.const_expr(mAttnSink is not None):
            if cutlass.const_expr(mAttnSink.element_type not in [Float32]):
                raise TypeError("attn_sink tensor must be Float32")
        if cutlass.const_expr(mdSink is not None):
            if cutlass.const_expr(mdSink.element_type not in [Float32]):
                raise TypeError("dSink tensor must be Float32")

        # Assume all strides are divisible by 128 bits except the last stride
        new_stride = lambda t: (
            *(cute.assume(s, divby=128 // t.element_type.width) for s in t.stride[:-1]),
            t.stride[-1],
        )
        mO, mdO, mdQaccum = [
            cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=new_stride(t))) if t is not None else None for t in (mO, mdO, mdQaccum)
        ]

        self._setup_attributes()

        TileScheduler = SingleTileScheduler
        num_head = mO.shape[2]
        num_batch = mO.shape[0]

        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(mO.shape[1], self.m_block_size),
            num_head=num_head,
            num_batch=num_batch,
            num_splits=1,
            seqlen_k=0,
            headdim=0,
            headdim_v=mO.shape[2],
            total_q=mO.shape[0],
            tile_shape_mn=(self.m_block_size, 1),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
        )

        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        self.kernel(
            mO,
            mdO,
            mdPsum,
            mLSE,
            mLSElog2,
            mAttnSink,
            mdSink,
            mdQaccum,
            mCuSeqlensQ,
            mSeqUsedQ,
            self.gmem_tiled_copy_O,
            self.gmem_tiled_copy_dQaccum,
            tile_sched_params,
            TileScheduler,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mdPsum: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mLSElog2: Optional[cute.Tensor],
        mAttnSink: Optional[cute.Tensor],
        mdSink: Optional[cute.Tensor],
        mdQaccum: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        gmem_tiled_copy_O: cute.TiledCopy,
        gmem_tiled_copy_dQaccum: cute.TiledCopy,
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
    ):
        # Thread index, block index
        tidx, _, _ = cute.arch.thread_idx()

        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        m_block, head_idx, batch_idx, _ = work_tile.tile_idx

        if work_tile.is_valid_tile:
            # ///////////////////////////////////////////////////////////////////////////////
            # Get the appropriate tiles for this thread block.
            # ///////////////////////////////////////////////////////////////////////////////
            seqlen = SeqlenInfoQK.create(
                batch_idx,
                mO.shape[1],
                0,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=None,
                mSeqUsedQ=mSeqUsedQ,
                mSeqUsedK=None,
            )

            if cutlass.const_expr(not seqlen.has_cu_seqlens_q):
                mO_cur = mO[batch_idx, None, head_idx, None]
                mdO_cur = mdO[batch_idx, None, head_idx, None]
                mdPsum_cur = mdPsum[batch_idx, None, head_idx]
                headdim_v = mO.shape[3]
            else:
                mO_cur = cute.domain_offset((seqlen.offset_q, 0), mO[None, head_idx, None])
                mdO_cur = cute.domain_offset((seqlen.offset_q, 0), mdO[None, head_idx, None])

                padded_offset_q = seqlen.offset_q + batch_idx * self.m_block_size
                if cutlass.const_expr(self.arch >= 90):
                    padded_offset_q = padded_offset_q // self.m_block_size * self.m_block_size
                mdPsum_cur = cute.domain_offset((padded_offset_q,), mdPsum[head_idx, None])
                headdim_v = mO.shape[2]

            blkOdO_shape = (self.m_block_size, self.head_dim_padded)
            # (m_block_size, head_dim)
            gO = cute.local_tile(mO_cur, blkOdO_shape, (m_block, 0))
            gdO = cute.local_tile(mdO_cur, blkOdO_shape, (m_block, 0))

            gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
            # (CPY_Atom, CPY_M, CPY_K)
            tOgO = gmem_thr_copy_O.partition_S(gO)
            tOgdO = gmem_thr_copy_O.partition_S(gdO)

            # ///////////////////////////////////////////////////////////////////////////////
            # Predicate: Mark indices that need to copy when problem_shape isn't a multiple
            # of tile_shape
            # ///////////////////////////////////////////////////////////////////////////////
            # Construct identity layout for KV
            cO = cute.make_identity_tensor((self.m_block_size, self.head_dim_padded))
            tOcO = gmem_thr_copy_O.partition_S(cO)
            t0OcO = gmem_thr_copy_O.get_slice(0).partition_S(cO)
            tOpO = predicate_k(tOcO, limit=headdim_v)
            tOpdO = predicate_k(tOcO, limit=headdim_v)

            seqlen_q = seqlen.seqlen_q
            seqlen_q_rounded = cute.round_up(seqlen_q, self.m_block_size)

            if cutlass.const_expr(mLSE is not None):
                if cutlass.const_expr(not seqlen.has_cu_seqlens_q):
                    mLSE_cur = mLSE[batch_idx, None, head_idx]
                else:
                    mLSE_cur = cute.domain_offset((seqlen.offset_q,), mLSE[head_idx, None])

                gLSE = cute.local_tile(mLSE_cur, (self.m_block_size,), (m_block,))
                lse = Float32.inf
                if tidx < seqlen_q - m_block * self.m_block_size:
                    lse = gLSE[tidx]

            tOrO = cute.make_rmem_tensor_like(tOgO)
            tOrdO = cute.make_rmem_tensor_like(tOgdO)
            assert cute.size(tOgO, mode=[0]) == cute.size(tOgdO, mode=[0])
            assert cute.size(tOgO, mode=[1]) == cute.size(tOgdO, mode=[1])
            assert cute.size(tOgO, mode=[2]) == cute.size(tOgdO, mode=[2])
            for m in cutlass.range(cute.size(tOrO.shape[1]), unroll_full=True):
                # Instead of using tOcO, we using t0OcO and subtract the offset from the limit
                # (seqlen_q - m_block * kBlockM). This is because the entries of t0OcO are known at compile time.
                if t0OcO[0, m, 0][0] < seqlen_q - m_block * self.m_block_size - tOcO[0][0]:
                    cute.copy(
                        gmem_thr_copy_O,
                        tOgO[None, m, None],
                        tOrO[None, m, None],
                        pred=tOpO[None, m, None] if cutlass.const_expr(self.check_hdim_oob) else None,
                    )
                    cute.copy(
                        gmem_thr_copy_O,
                        tOgdO[None, m, None],
                        tOrdO[None, m, None],
                        pred=tOpdO[None, m, None] if cutlass.const_expr(self.check_hdim_oob) else None,
                    )
            # Sum across the "k" dimension
            dpsum = (tOrO.load().to(Float32) * tOrdO.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=0.0, reduction_profile=(0, None, 1))
            threads_per_row = gmem_tiled_copy_O.layout_src_tv_tiled[0].shape[0]
            assert cute.arch.WARP_SIZE % threads_per_row == 0
            dpsum = warp_reduce(dpsum, operator.add, width=threads_per_row)
            dP_sum = cute.make_rmem_tensor(cute.size(tOrO, mode=[1]), Float32)
            dP_sum.store(dpsum)

            # Write dPsum from rmem -> gmem
            gdPsum = cute.local_tile(mdPsum_cur, (self.m_block_size,), (m_block,))
            # Only the thread corresponding to column 0 writes out the dPsum to gmem
            dsink_part = Float32(0.0)
            if tOcO[0, 0, 0][1] == 0:
                for m in cutlass.range(cute.size(dP_sum), unroll_full=True):
                    row = tOcO[0, m, 0][0]
                    row_valid = row < seqlen_q - m_block * self.m_block_size
                    gdPsum[row] = dP_sum[m] if row_valid else 0.0

                    if cutlass.const_expr(mdSink is not None):
                        lse_row = gLSE[row] if row_valid else Float32.inf
                        LOG2_E = math.log2(math.e)
                        lse_log2 = lse_row * LOG2_E
                        sink_log2 = mAttnSink[head_idx] * LOG2_E
                        # KV LSE +inf keeps the develop convention p_sink = 0.
                        p_sink = Float32(0.0)
                        if lse_row != Float32.inf:
                            p_sink = Float32(1.0) / (Float32(1.0) + cute.math.exp2(lse_log2 - sink_log2))
                            if lse_log2 == sink_log2:
                                p_sink = Float32(0.5)
                        if row_valid:
                            dsink_part = dsink_part + (-p_sink * dP_sum[m])
            if cutlass.const_expr(mdSink is not None):
                # One atomic per warp instead of one per row: concurrent CTAs share head_idx, so per-row atomics
                # serialize on one address. Every lane joins the butterfly; lanes without a column-0 row add 0.
                dsink_part = warp_reduce(dsink_part, operator.add)
                if cute.arch.lane_idx() == 0:
                    atomic_add_fp32(dsink_part, mdSink.iterator + head_idx)

            # Clear dQaccum
            if cutlass.const_expr(mdQaccum is not None):
                if cutlass.const_expr(not seqlen.has_cu_seqlens_q):
                    mdQaccum_cur = mdQaccum[batch_idx, head_idx, None]
                else:
                    mdQaccum_cur = cute.domain_offset((padded_offset_q * self.head_dim_padded,), mdQaccum[head_idx, None])

                    # Note: compiler doesn't seem to recognize that padding
                    # by padded_offset_q * self.head_dim_padded keeps alignment
                    # since statically divisible by 4

                    mdQaccum_cur_ptr = cute.make_ptr(
                        dtype=mdQaccum_cur.element_type,
                        value=mdQaccum_cur.iterator.toint(),
                        mem_space=mdQaccum_cur.iterator.memspace,
                        assumed_align=mdQaccum.iterator.alignment,
                    )
                    mdQaccum_cur = cute.make_tensor(mdQaccum_cur_ptr, mdQaccum_cur.layout)

                blkdQaccum_shape = (self.m_block_size * self.head_dim_padded,)
                gdQaccum = cute.local_tile(mdQaccum_cur, blkdQaccum_shape, (m_block,))
                gmem_thr_copy_dQaccum = gmem_tiled_copy_dQaccum.get_slice(tidx)
                tdQgdQaccum = gmem_thr_copy_dQaccum.partition_S(gdQaccum)
                zero = cute.make_rmem_tensor_like(tdQgdQaccum)
                zero.fill(0.0)
                cute.copy(gmem_tiled_copy_dQaccum, zero, tdQgdQaccum)

            if cutlass.const_expr(mLSE is not None):
                if cutlass.const_expr(not seqlen.has_cu_seqlens_q):
                    mLSElog2_cur = mLSElog2[batch_idx, None, head_idx]
                else:
                    mLSElog2_cur = cute.domain_offset((padded_offset_q,), mLSElog2[head_idx, None])

                gLSElog2 = cute.local_tile(mLSElog2_cur, (self.m_block_size,), (m_block,))
                LOG2_E = math.log2(math.e)
                if tidx < seqlen_q_rounded - m_block * self.m_block_size:
                    lse_log2 = lse * LOG2_E if lse != -Float32.inf else 0.0
                    if cutlass.const_expr(mAttnSink is not None):
                        sink_log2 = mAttnSink[head_idx] * LOG2_E
                        lse_max_log2 = cute.arch.fmax(lse_log2, sink_log2)
                        # Infinite max is already the logaddexp; shifting it is inf-inf.
                        if lse_max_log2 == Float32.inf or lse_max_log2 == -Float32.inf:
                            lse_log2 = lse_max_log2
                        else:
                            sum_exp2 = Float32(cute.math.exp2(lse_log2 - lse_max_log2) + cute.math.exp2(sink_log2 - lse_max_log2))
                            lse_log2 = lse_max_log2 + cute.math.log2(sum_exp2)
                    gLSElog2[tidx] = lse_log2

    kernel.set_name_prefix("cudnn")


@cute.jit
def _two_sum(a: Float32, b: Float32):
    """Return the FP32 sum and its rounding error for finite, non-overflowing inputs."""
    total = a + b
    b_rounded = total - a
    error = (a - (total - b_rounded)) + (b - b_rounded)
    return total, error


class _FlashAttentionDSABackwardDSinkSm90:
    """Deterministic fixed-order dSink reduction for Hopper DSA backward."""

    _NUM_THREADS = 256
    _NUM_WARPS = _NUM_THREADS // 32

    @cute.jit
    def __call__(
        self,
        mdPsum: cute.Tensor,
        mLSE: cute.Tensor,
        mAttnSink: cute.Tensor,
        mdSink: cute.Tensor,
        stream: cuda.CUstream,
    ):
        """Launch one multi-warp fixed-order reduction per batch and query head."""
        self.kernel(mdPsum, mLSE, mAttnSink, mdSink).launch(
            grid=[mLSE.shape[2], mLSE.shape[0], 1],
            block=[self._NUM_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mdPsum: cute.Tensor,
        mLSE: cute.Tensor,
        mAttnSink: cute.Tensor,
        mdSink: cute.Tensor,
    ):
        """Accumulate strided queries across 8 warps per head, then reduce in fixed warp order."""
        head_idx, batch_idx, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)
        smem = SmemAllocator()
        partials = smem.allocate_tensor(Float32, cute.make_layout((self._NUM_WARPS, 2)), byte_alignment=16)
        LOG2_E = math.log2(math.e)
        sink_log2 = mAttnSink[head_idx] * LOG2_E
        acc = Float32(0.0)
        correction = Float32(0.0)
        for q_idx in cutlass.range(tidx, mLSE.shape[1], self._NUM_THREADS):
            lse_row = mLSE[batch_idx, q_idx, head_idx]
            p_sink = Float32(0.0)
            if lse_row != Float32.inf:
                lse_log2 = lse_row * LOG2_E
                p_sink = Float32(1.0) / (Float32(1.0) + cute.math.exp2(lse_log2 - sink_log2))
                if lse_log2 == sink_log2:
                    p_sink = Float32(0.5)
            acc, error = _two_sum(acc, -p_sink * mdPsum[batch_idx, q_idx, head_idx])
            correction += error

        if mLSE.shape[1] <= cute.arch.WARP_SIZE:
            # Keep the original FP32 tree when all queries fit in a single warp.
            result = warp_reduce(acc, operator.add)
            if tidx == Int32(0):
                mdSink[head_idx] = result
        else:
            # Fixed lane pairs and ascending warp order make the sum repeatable.
            # Carry rounding errors separately until opposite warp sums cancel.
            for step in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_bfly(acc, offset=1 << step)
                other_correction = cute.arch.shuffle_sync_bfly(correction, offset=1 << step)
                acc, error = _two_sum(acc, other)
                correction = (correction + other_correction) + error
            if lane == Int32(0):
                partials[warp, 0] = acc
                partials[warp, 1] = correction
            cute.arch.sync_threads()
            if tidx == Int32(0):
                total = partials[0, 0]
                residual = partials[0, 1]
                for w in cutlass.range_constexpr(1, self._NUM_WARPS):
                    total, error = _two_sum(total, partials[w, 0])
                    residual += partials[w, 1] + error
                mdSink[head_idx] = total + residual

    kernel.set_name_prefix("cudnn")


@cute.jit
def _query_rank_code(
    tail,
    rows: cute.Tensor,
    slot: Int32,
    kv_row: Int32,
    wave_idx: Int32,
    ordinal: Int32,
    num_waves: Int32,
    padded_seqlen_kv: Int32,
    num_head_tiles: cutlass.Constexpr[int],
    first_writer_stores: cutlass.Constexpr[bool],
):
    """Pack a valid slot's query rank and identify the first copy of a duplicate first writer."""
    need_zero = Boolean(False)
    rank = Int32(0)
    if wave_idx > Int32(0):
        rank = Int32(cute.arch.load(_rank_count_ptr(tail, wave_idx, kv_row, num_waves, padded_seqlen_kv), Uint32))
    if ordinal > Int32(0):
        bitmap_ptr = _rank_bitmap_ptr(tail, wave_idx, kv_row, padded_seqlen_kv)
        if ordinal <= Int32(32):
            b0 = cute.arch.load(bitmap_ptr, Uint32)
            mask0 = Uint32(0xFFFFFFFF) >> Uint32(Int32(32) - ordinal)
            rank += Int32(cute.arch.popc(b0 & mask0))
        elif ordinal <= Int32(64):
            b0, b1 = _load_u32x2(bitmap_ptr)
            mask1 = Uint32(0xFFFFFFFF) >> Uint32(Int32(64) - ordinal)
            rank += Int32(cute.arch.popc(b0) + cute.arch.popc(b1 & mask1))
        else:
            b0, b1, b2, b3 = _load_u32x4(bitmap_ptr)
            rank += Int32(cute.arch.popc(b0) + cute.arch.popc(b1))
            if ordinal >= Int32(96):
                rank += Int32(cute.arch.popc(b2))
                if ordinal > Int32(96):
                    mask3 = Uint32(0xFFFFFFFF) >> Uint32(Int32(128) - ordinal)
                    rank += Int32(cute.arch.popc(b3 & mask3))
            else:
                mask2 = Uint32(0xFFFFFFFF) >> Uint32(Int32(96) - ordinal)
                rank += Int32(cute.arch.popc(b2 & mask2))
    total = Int32(cute.arch.load(_rank_count_ptr(tail, num_waves, kv_row, num_waves, padded_seqlen_kv), Uint32))
    plane = rank & (SM90_CONFLICT_RANK_PLANES - 1)
    q_chain = rank >> _RANK_PLANE_BITS
    continues = Boolean(False)
    if slot > Int32(0):
        continues = rows[slot - Int32(1)] == kv_row
    store_bit = Int32(0)
    if cutlass.const_expr(first_writer_stores):
        if q_chain == Int32(0) and not continues:
            repeated = Boolean(False)
            if slot + Int32(1) < rows.shape[0]:
                repeated = rows[slot + Int32(1)] == kv_row
            if not repeated:
                store_bit = Int32(1)
            else:
                need_zero = Boolean(True)
    has_next_q = Int32(1) if (rank + SM90_CONFLICT_RANK_PLANES < total) else Int32(0)
    if cutlass.const_expr(num_head_tiles == 1):
        has_succ = has_next_q if not continues else Int32(0)
        code = (q_chain << _RANK_CHAIN_SHIFT) | (store_bit << _RANK_STORE_BIT) | (plane << Int32(1)) | has_succ
    else:
        cont_bit = Int32(1) if continues else Int32(0)
        code = (q_chain << Int32(5)) | (cont_bit << Int32(4)) | (store_bit << _RANK_STORE_BIT) | (plane << Int32(1)) | has_next_q
    return code, need_zero, plane


class _FlashAttentionDSABackwardRelayMasksSm90:
    """Build packed per-wave row ownership masks for the SM90 dKV relay and sort each query's rows."""

    num_threads = 256

    def __init__(
        self,
        *,
        relay_cluster_size: int,
        q_wave_ctas: int,
        num_head_tiles: int,
        padded_head_dim: int,
        conflict_rank: bool = False,
        sorted_topk: int = 0,
    ):
        """Record the logical relay geometry and packed ownership-word layout.

        A positive ``sorted_topk`` (the top-k width) also writes each query's valid rows ascending, -1 after.
        """
        self.relay_cluster_size = relay_cluster_size
        self.sorted_topk = sorted_topk
        self.q_wave_ctas = q_wave_ctas
        self.num_head_tiles = num_head_tiles
        self.padded_head_dim = padded_head_dim
        self.conflict_rank = conflict_rank
        self.mask_dtype = Uint64 if relay_cluster_size == 64 else Uint32
        self.mask_word_bits = 64 if relay_cluster_size == 64 else 32
        self.mask_word_elements = self.mask_word_bits // 32
        self.mask_rows_per_word = self.mask_word_bits // relay_cluster_size
        assert padded_head_dim % self.mask_word_elements == 0, "relay masks require naturally aligned words"

    @cute.jit
    def __call__(
        self,
        mdKVaccum: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        mSortedIdxs: Optional[cute.Tensor],
        num_waves: Int32,
        seqlen_kv: Int32,
        padded_seqlen_kv: Int32,
        stream: cuda.CUstream,
        mRankCodes: Optional[cute.Tensor] = None,
    ):
        """Build relay masks and, for conflict ranks, count earlier writers and initialize duplicate rows.

        For conflict ranks, mRankCodes may be a separate contiguous int32 output matching mTopkIdxs.
        Codes follow mSortedIdxs when supplied, otherwise the original slot order. Keep this buffer
        live until the main kernel finishes on the same stream. Omitting it leaves rank lookup to the gather.
        """
        self.kernel(mdKVaccum, mTopkIdxs, mTopkLength, mSortedIdxs, num_waves, seqlen_kv, padded_seqlen_kv).launch(
            grid=[mTopkIdxs.shape[1], 1, mTopkIdxs.shape[0]],
            block=[self.num_threads, 1, 1],
            smem=sort_smem_bytes(self.sorted_topk, self.num_threads) if self.sorted_topk else 0,
            stream=stream,
        )
        if cutlass.const_expr(self.conflict_rank):
            self.count_kernel(mdKVaccum, num_waves, padded_seqlen_kv).launch(
                grid=[cute.ceil_div(padded_seqlen_kv, self.num_threads), 1, mTopkIdxs.shape[0]],
                block=[self.num_threads, 1, 1],
                stream=stream,
            )
            if cutlass.const_expr(mRankCodes is not None or mSortedIdxs is not None):
                self.code_kernel(mdKVaccum, mTopkIdxs, mTopkLength, mSortedIdxs, mRankCodes, num_waves, seqlen_kv, padded_seqlen_kv).launch(
                    grid=[mTopkIdxs.shape[1], 1, mTopkIdxs.shape[0]],
                    block=[self.num_threads, 1, 1],
                    stream=stream,
                )

    @cute.jit
    def _mask_word_ptr(
        self,
        mdKVaccum: cute.Tensor,
        query_idx: Int32,
        head_tile: Int32,
        kv_row: Int32,
        batch_idx: Int32,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
    ):
        """Address the packed ownership word for one query/head/KV row."""
        if cutlass.const_expr(self.conflict_rank):
            tail = _rank_tail_ptr(mdKVaccum[batch_idx, kv_row % _RANK_BITMAP_WORDS, None], padded_seqlen_kv, self.padded_head_dim)
            return _rank_bitmap_ptr(tail, query_idx // self.q_wave_ctas, kv_row, padded_seqlen_kv) + (query_idx % self.q_wave_ctas) // 32
        plane_idx = (query_idx % self.q_wave_ctas) // self.relay_cluster_size
        wave_idx = query_idx // self.q_wave_ctas
        phase_idx = head_tile * num_waves + wave_idx
        words_per_phase = padded_seqlen_kv // self.mask_rows_per_word
        word_offset = phase_idx * words_per_phase + kv_row // self.mask_rows_per_word
        data_plane_elems = padded_seqlen_kv * self.padded_head_dim
        plane = mdKVaccum[batch_idx, plane_idx, None]
        return cute.recast_ptr(plane.iterator, dtype=self.mask_dtype) + data_plane_elems // self.mask_word_elements + word_offset

    @cute.kernel
    def kernel(
        self,
        mdKVaccum: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        mSortedIdxs: Optional[cute.Tensor],
        num_waves: Int32,
        seqlen_kv: Int32,
        padded_seqlen_kv: Int32,
    ):
        """Set every logical relay rank that may update each sparse KV row."""
        query_idx, _, batch_idx = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        topk = mTopkIdxs.shape[2]
        if cutlass.const_expr(mTopkLength is not None):
            topk = mTopkLength[batch_idx, query_idx]
        topk = min(max(topk, Int32(0)), mTopkIdxs.shape[2])
        if cutlass.const_expr(self.sorted_topk > 0 and mSortedIdxs is not None):
            keys = sort_query_rows(
                mTopkIdxs[batch_idx, query_idx, None],
                topk,
                seqlen_kv,
                mSortedIdxs[batch_idx, query_idx, None],
                tidx,
                sort_cap(self.sorted_topk),
                self.num_threads,
            )
            rank = query_idx % self.relay_cluster_size
            mask_dtype = Uint32 if cutlass.const_expr(self.conflict_rank) else self.mask_dtype
            rank_bit = mask_dtype(1) << mask_dtype(query_idx % 32 if cutlass.const_expr(self.conflict_rank) else rank)
            for slot in cutlass.range(tidx, self.sorted_topk, self.num_threads):
                kv_row = keys[slot]
                if kv_row != Int32(SORT_SENTINEL):
                    is_first = Boolean(True)
                    if slot > Int32(0):
                        is_first = kv_row != keys[slot - Int32(1)]
                    if is_first:
                        row_shift = mask_dtype(0 if cutlass.const_expr(self.conflict_rank) else (kv_row % self.mask_rows_per_word) * self.relay_cluster_size)
                        bit = rank_bit << row_shift
                        for head_tile in cutlass.range_constexpr(1 if self.conflict_rank else self.num_head_tiles):
                            mask_ptr = self._mask_word_ptr(mdKVaccum, query_idx, head_tile, kv_row, batch_idx, num_waves, padded_seqlen_kv)
                            cute.arch.atomic_or(mask_ptr.llvm_ptr, bit, sem="relaxed", scope="gpu")
        else:
            rank = query_idx % self.relay_cluster_size
            mask_dtype = Uint32 if cutlass.const_expr(self.conflict_rank) else self.mask_dtype
            rank_bit = mask_dtype(1) << mask_dtype(query_idx % 32 if cutlass.const_expr(self.conflict_rank) else rank)
            for slot in cutlass.range(tidx, topk, self.num_threads):
                kv_row = mTopkIdxs[batch_idx, query_idx, slot]
                if kv_row >= 0 and kv_row < seqlen_kv:
                    row_shift = mask_dtype(0 if cutlass.const_expr(self.conflict_rank) else (kv_row % self.mask_rows_per_word) * self.relay_cluster_size)
                    bit = rank_bit << row_shift
                    for head_tile in cutlass.range_constexpr(1 if self.conflict_rank else self.num_head_tiles):
                        mask_ptr = self._mask_word_ptr(mdKVaccum, query_idx, head_tile, kv_row, batch_idx, num_waves, padded_seqlen_kv)
                        cute.arch.atomic_or(mask_ptr.llvm_ptr, bit, sem="relaxed", scope="gpu")

    kernel.set_name_prefix("cudnn")

    @cute.kernel
    def count_kernel(self, mdKVaccum: cute.Tensor, num_waves: Int32, padded_seqlen_kv: Int32):
        """Store, for each KV row and wave, how many queries of earlier waves select the row, then the total."""
        block_idx, _, batch_idx = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        # Group threads by plane (64 contiguous rows per plane per block) so every warp accesses one plane coalesced.
        rows_per_plane = self.num_threads // _RANK_BITMAP_WORDS
        plane = tidx // Int32(rows_per_plane)
        row_in_plane = block_idx * Int32(rows_per_plane) + (tidx % Int32(rows_per_plane))
        kv_row = row_in_plane * Int32(_RANK_BITMAP_WORDS) + plane
        if kv_row < padded_seqlen_kv:
            tail = _rank_tail_ptr(mdKVaccum[batch_idx, plane, None], padded_seqlen_kv, self.padded_head_dim)
            total = Uint32(0)
            for wave_idx in cutlass.range(num_waves, unroll=1):
                cute.arch.store(_rank_count_ptr(tail, wave_idx, kv_row, num_waves, padded_seqlen_kv), total)
                bitmap = _rank_bitmap_ptr(tail, wave_idx, kv_row, padded_seqlen_kv)
                b0, b1, b2, b3 = _load_u32x4(bitmap)
                total += Uint32(cute.arch.popc(b0) + cute.arch.popc(b1) + cute.arch.popc(b2) + cute.arch.popc(b3))
            cute.arch.store(_rank_count_ptr(tail, num_waves, kv_row, num_waves, padded_seqlen_kv), total)

    count_kernel.set_name_prefix("cudnn")

    @cute.kernel
    def code_kernel(
        self,
        mdKVaccum: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        mSortedIdxs: Optional[cute.Tensor],
        mRankCodes: Optional[cute.Tensor],
        num_waves: Int32,
        seqlen_kv: Int32,
        padded_seqlen_kv: Int32,
    ):
        """Precompute one packed 32-bit conflict-rank code per (query, slot) at high warp occupancy.

        For ``num_head_tiles == 1``, each entry already holds the exact main-kernel ``sRank`` code:
        ``(chain << 4) | (store << 3) | (plane << 1) | has_successor``.
        For ``num_head_tiles > 1``, each entry holds the head-independent query code:
        ``(q_chain << 5) | (continues << 4) | (store_h0 << 3) | (plane << 1) | has_next_q``,
        which the main kernel specializes per ``head_idx`` in registers with zero global metadata reads.
        """
        query_idx, _, batch_idx = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        wave_idx = query_idx // Int32(self.q_wave_ctas)
        ordinal = query_idx % Int32(self.q_wave_ctas)
        first_writer_stores = const_expr(mSortedIdxs is not None)
        src_idxs = mSortedIdxs if cutlass.const_expr(mSortedIdxs is not None) else mTopkIdxs
        max_slots = mTopkIdxs.shape[2]
        active_topk = max_slots
        if cutlass.const_expr(mSortedIdxs is None and mTopkLength is not None):
            active_topk = min(max(mTopkLength[batch_idx, query_idx], Int32(0)), max_slots)
        lane = tidx % Int32(32)
        quads_per_row = self.padded_head_dim // 4
        base = tidx - lane
        while base < max_slots:
            slot = base + lane
            code = Int32(0) if cutlass.const_expr(self.num_head_tiles == 1) else Int32(-1)
            need_zero = Boolean(False)
            zero_row = Int32(-1)
            zero_plane = Int32(0)
            if slot < active_topk:
                kv_row = src_idxs[batch_idx, query_idx, slot]
                if kv_row >= Int32(0) and kv_row < seqlen_kv:
                    tail = _rank_tail_ptr(mdKVaccum[batch_idx, kv_row % _RANK_BITMAP_WORDS, None], padded_seqlen_kv, self.padded_head_dim)
                    code, need_zero, zero_plane = _query_rank_code(
                        tail,
                        src_idxs[batch_idx, query_idx, None],
                        slot,
                        kv_row,
                        wave_idx,
                        ordinal,
                        num_waves,
                        padded_seqlen_kv,
                        self.num_head_tiles,
                        first_writer_stores,
                    )
                    zero_row = kv_row
            if cutlass.const_expr(mRankCodes is not None):
                if slot < max_slots:
                    mRankCodes[batch_idx, query_idx, slot] = code
            if cutlass.const_expr(first_writer_stores):
                pending = Uint32(cute.arch.vote_ballot_sync(need_zero))
                while pending != Uint32(0):
                    lowest = pending & (~pending + Uint32(1))
                    src_lane = Int32(cute.arch.popc(lowest - Uint32(1)))
                    target_row = cute.arch.shuffle_sync(zero_row, src_lane)
                    target_plane = cute.arch.shuffle_sync(zero_plane, src_lane)
                    plane_ptr = mdKVaccum[batch_idx, target_plane, None].iterator + Int64(target_row) * Int64(self.padded_head_dim)
                    for q_idx in cutlass.range(lane, quads_per_row, 32, unroll=1):
                        _store_zero_f32x4(plane_ptr + Int64(q_idx * Int32(4)))
                    pending = pending ^ lowest
            base += Int32(self.num_threads)

    code_kernel.set_name_prefix("cudnn")


class FlashAttentionDSABackwardSm90:
    arch = 90
    # TMA L2 cache hint (CUTLASS CacheHintSm90::EVICT_FIRST).
    L2_EVICT_FIRST = 0x12F0000000000000

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int,
        head_dim_v: Optional[int] = None,
        qhead_per_kvhead: int = 64,
        tile_m: int = 64,
        tile_n: int = 64,
        KV_stage: int = 1,
        PdS_stage: int = 1,
        SdP_swapAB: bool = False,
        dKV_swapAB: bool = False,
        dQ_swapAB: bool = False,
        num_threads: int = 384,
        have_topk_length: bool = True,
        max_topk: int = 0,
        deterministic: bool = False,
        conflict_rank: bool = False,
        num_dkv_shards: int = 1,
        relay_cluster_size: int = 1,
        q_wave_ctas: int = 1,
        padded_head_dim: int = 0,
        emit_cli_target: bool = False,
        physical_relay_cluster_size: Optional[int] = None,
        direct_dkv: bool = False,
    ):
        """Specialize the Hopper backward kernel and optional deterministic relay."""
        self.dtype = dtype
        hdim_multiple_of = 16
        self.tile_hdim = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        head_dim_v = head_dim_v if head_dim_v is not None else head_dim
        self.same_hdim_kv = head_dim == head_dim_v
        self.tile_hdimv = int(math.ceil(head_dim_v / hdim_multiple_of) * hdim_multiple_of)
        self.check_hdim_oob = head_dim != self.tile_hdim
        self.check_hdim_v_oob = head_dim_v != self.tile_hdimv
        assert qhead_per_kvhead > 1, "This version only supports MQA/GQA (qhead_per_kvhead > 1)"
        self.qhead_per_kvhead = qhead_per_kvhead
        self.is_causal = False
        self.is_local = False

        self.tile_m = tile_m
        self.qhead_tiles = (qhead_per_kvhead + tile_m - 1) // tile_m
        self.tile_n = tile_n
        self.num_threads = num_threads
        assert KV_stage in (1, 2), f"KV_stage must be 1 or 2, got {KV_stage}"
        assert KV_stage == 1 or dQ_swapAB, "KV_stage=2 double buffering requires dQ_swapAB=True"
        self.KV_stage = KV_stage
        self.rank_stages = 4 if KV_stage == 2 else 2
        self.PdS_stage = PdS_stage
        self.SdP_swapAB = SdP_swapAB
        self.dKV_swapAB = dKV_swapAB
        self.dQ_swapAB = dQ_swapAB
        self.have_topk_length = have_topk_length
        self.max_topk = max_topk
        self.emit_cli_target = emit_cli_target
        self.direct_dkv = direct_dkv
        # CLI targets keep slot order, so a repeated row cannot be found from its neighbors.
        self.first_writer_stores = conflict_rank and not emit_cli_target
        self.deterministic = deterministic
        self.conflict_rank = conflict_rank
        self.num_dkv_shards = num_dkv_shards
        self.relay_cluster_size = relay_cluster_size
        if conflict_rank:
            self.physical_relay_cluster_size = 1
            self.relay_phases = 1
        else:
            self.physical_relay_cluster_size = min(relay_cluster_size, 16) if physical_relay_cluster_size is None else physical_relay_cluster_size
            assert self.physical_relay_cluster_size in (1, 4, 8, 16)
            assert relay_cluster_size % self.physical_relay_cluster_size == 0
            self.relay_phases = relay_cluster_size // self.physical_relay_cluster_size
        self.q_wave_ctas = q_wave_ctas
        self.padded_head_dim = padded_head_dim
        self.mask_dtype = Uint64 if relay_cluster_size == 64 else Uint32
        self.mask_word_bits = 64 if relay_cluster_size == 64 else 32
        self.mask_word_elements = self.mask_word_bits // 32
        self.mask_rows_per_word = self.mask_word_bits // relay_cluster_size
        assert padded_head_dim % self.mask_word_elements == 0, "relay masks require naturally aligned words"
        assert (
            not deterministic
            or (conflict_rank and q_wave_ctas == 128 and num_dkv_shards == 4)
            or (relay_cluster_size in SM90_DETERMINISTIC_RELAY_CLUSTER_SIZES and q_wave_ctas == 128 and num_dkv_shards == q_wave_ctas // relay_cluster_size)
        )
        # wg0 is consumer and producer, wg1 is consumer
        self.num_mma_warp_groups = self.num_threads // 128

        self.hdim_chunk = min(64, self.tile_hdim)  # hdim chunking for dKV GEMM3/5
        self.N_hdim_chunks = self.tile_hdim // self.hdim_chunk
        # Short top-k walks leave little work between successive writers of a row.
        # Publishing columns in phases lets the next writer start sooner at the cost of extra handoffs.
        self.conflict_ticket_phases = min(SM90_CONFLICT_RANK_TICKET_PHASES, max(1, 1024 // max(max_topk, 1))) if conflict_rank else 1
        self.hdim_chunk_dq = min(128, self.tile_hdim)  # hdim chunking for dQ GEMM4 (each WG does 2 quarter GEMMs)
        self.N_dQ_chunks = self.tile_hdim // self.hdim_chunk_dq
        # WG0 always does 128+128 (same as V3.1, no extra register pressure).
        # WG1 absorbs the remainder: 128+128 for d=512, 128+192 for d=576.
        self.hdim_chunk_dq_wg0_1 = self.hdim_chunk_dq  # always 128
        self.hdim_chunk_dq_wg1_1 = self.tile_hdim - self.hdim_chunk_dq * 3 if not self.same_hdim_kv else self.hdim_chunk_dq

        # K=V or V=K[0:d_v] constraints
        assert self.tile_hdim >= self.tile_hdimv, "tile_hdim must be >= tile_hdimv"
        assert self.num_mma_warp_groups == 2, "WG-split mode requires 2 MMA warp groups"
        assert self.tile_hdim % self.hdim_chunk == 0

    @staticmethod
    def can_implement(dtype, head_dim, head_dim_v, tile_m, tile_n, KV_stage, num_threads) -> bool:
        if dtype not in [cutlass.Float16, cutlass.BFloat16]:
            return False
        if head_dim % 8 != 0 or head_dim_v % 8 != 0:
            return False
        if tile_n % 16 != 0 or num_threads % 32 != 0:
            return False
        return True

    def _check_type(self, mQ_type, mKV_type, mdO_type, mLSE_type, mdPsum_type, mdQ_type, mdKV_type):
        if const_expr(not (mQ_type == mKV_type == mdO_type)):
            raise TypeError("All tensors must have the same data type")
        if const_expr(mQ_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("Only Float16 or BFloat16 is supported")
        if const_expr(mLSE_type not in [Float32]):
            raise TypeError("LSE tensor must be Float32")
        if const_expr(mdPsum_type not in [Float32]):
            raise TypeError("dPsum tensor must be Float32")
        if const_expr(mdQ_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("mdQ tensor must be Float16 or BFloat16")
        if const_expr(mdKV_type != Float32):
            raise TypeError("mdKVaccum tensor must be Float32")
        assert mQ_type == self.dtype

    def _setup_attributes(self):
        # sQ/sdO single-stage, sKV single-buffer, sPdS for P/dS
        self.sQ_layout, self.sKV_layout, self.sdO_layout, self.sPdS_layout = [
            make_smem_layout(self.dtype, LayoutEnum.ROW_MAJOR, shape, stage)
            for shape, stage in [
                ((self.tile_m, self.tile_hdim), None),
                ((self.tile_n, self.tile_hdim), None),
                ((self.tile_m, self.tile_hdimv), None),
                ((self.tile_m, self.tile_n), self.PdS_stage),
            ]
        ]
        # Quarter-width layout for GEMM4 B operand (sKV columns split into quarters)
        self.sKV_quarter_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_n, self.hdim_chunk_dq),
            None,  # (tile_n, 128)
        )
        # 192-col layout for WG1 G4_half_3 B operand (576 config: sKV[384:576])
        self.sKV_192_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_n, self.hdim_chunk_dq_wg1_1),
            None,  # (tile_n, 192 or 128)
        )
        # V subview layout: (tile_n, tile_hdimv) for GEMM2 B operand (V = K[0:d_v])
        self.sV_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_n, self.tile_hdimv),
            None,  # (tile_n, 512)
        )
        # Half-width layout for epilogue TMA S2G (256 cols at a time)
        self.sQ_half_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_m, 256),
            None,
        )
        # 64-col layout for WG1 epilogue tail TMA write (d=576: cols 512:576)
        self.sQ_64_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_m, 64),
            None,
        )
        # Quarter-width layout for epilogue R2S target (each acc_dQ writes 128-col slice)
        self.sQ_quarter_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_m, self.hdim_chunk_dq),
            None,  # (tile_m, 128)
        )
        # 192-col (or 128-col for d=512) layout for WG1 epilogue R2S target (cols [384:tile_hdim])
        self.sQ_192_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_m, self.hdim_chunk_dq_wg1_1),
            None,  # (tile_m, 192 or 128)
        )
        # chunk layouts for GEMM3/5 B operands (64-col slices of sdO/sQ)
        self.sdO_chunk_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_m, self.hdim_chunk),
            None,
        )
        self.sQ_chunk_layout = make_smem_layout(
            self.dtype,
            LayoutEnum.ROW_MAJOR,
            (self.tile_m, self.hdim_chunk),
            None,
        )
        # dKV uses AtomicAdd float4
        # r2s_tiled_copy for gmem partitioning
        self.r2s_tiled_copy_dKVatomic = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128),
            cute.make_layout((self.num_threads_per_warp_group, 1)),
            cute.make_layout(128 // Float32.width),
        )

    def _get_tiled_mma(self):
        # All 4 tiled_mma use atom_layout_mnk=(1,1,1) — single WG each
        # SdP: S = Q @ KV^T, dP = dO @ KV^T (SS, WG0 only; swapped to KV @ Q^T when tile_m=32)
        tiled_mma_SdP = sm90_utils_basic.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(self.tile_m, self.tile_n) if not self.SdP_swapAB else (self.tile_n, self.tile_m),
        )
        # dKV: P^T @ dO_chunk + dS^T @ Q_chunk (SS, WG1)
        # tiler N = hdim_chunk (64), loops over 8 chunks
        tiled_mma_dKV = sm90_utils_basic.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(self.tile_n, self.hdim_chunk),
        )
        # dQ_wg0: dS_scaled(reg) @ KV^T_quarter (RS, WG0) or KV^T_quarter @ dS^T (SS, WG0 when dQ_swapAB)
        tiled_mma_dQ_wg0 = sm90_utils_basic.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K if not self.dQ_swapAB else cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN if not self.dQ_swapAB else cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(self.tile_m, self.hdim_chunk_dq) if not self.dQ_swapAB else (64, self.tile_m),
            a_source=warpgroup.OperandSource.RMEM if not self.dQ_swapAB else warpgroup.OperandSource.SMEM,
        )
        # dQ_wg1: sdS @ KV^T_quarter (SS, WG1) — G4_half_2 (128-col)
        tiled_mma_dQ_wg1 = sm90_utils_basic.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K if not self.dQ_swapAB else cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN if not self.dQ_swapAB else cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(self.tile_m, self.hdim_chunk_dq) if not self.dQ_swapAB else (64, self.tile_m),
        )
        # dQ_wg1_192: sdS @ KV^T_192 (SS, WG1) — G4_half_3 for 576 config (192-col)
        tiled_mma_dQ_wg1_192 = sm90_utils_basic.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K if not self.dQ_swapAB else cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN if not self.dQ_swapAB else cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=(1, 1, 1),
            tiler_mn=(self.tile_m, self.hdim_chunk_dq_wg1_1) if not self.dQ_swapAB else (64, self.tile_m),
        )
        return tiled_mma_SdP, tiled_mma_dKV, tiled_mma_dQ_wg0, tiled_mma_dQ_wg1, tiled_mma_dQ_wg1_192

    def _get_shared_storage_cls(self):
        sQ_alignment = sKV_alignment = sdO_alignment = 1024

        sQ_struct, sKV_struct, sdO_struct = [
            cute.struct.Align[cute.struct.MemRange[type, count], alignment]
            for (count, type, alignment) in [
                (cute.cosize(self.sQ_layout), self.dtype, sQ_alignment),
                (cute.cosize(self.sKV_layout) * self.KV_stage, self.dtype, sKV_alignment),
                (cute.cosize(self.sdO_layout), self.dtype, sdO_alignment),
            ]
        ]

        cosize_sPdS = cute.cosize(self.sPdS_layout)
        sP_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sPdS], 1024]
        sdS_struct = cute.struct.Align[cute.struct.MemRange[self.dtype, cosize_sPdS], 1024]

        sLSE_struct = cute.struct.Align[cute.struct.MemRange[Float32, cute.round_up(self.tile_m, 64)], 128]
        sdPsum_struct = cute.struct.Align[cute.struct.MemRange[Float32, cute.round_up(self.tile_m, 64)], 128]
        sValid_struct = cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, 16 * self.KV_stage], 16]
        sRank_struct = cute.struct.Align[cute.struct.MemRange[Int32, 2 * self.rank_stages * self.tile_n if self.conflict_rank else 4], 16]
        sCliTarget_struct = cute.struct.Align[cute.struct.MemRange[Float32, 4 * self.tile_n], 16]
        emit_cli_target = self.emit_cli_target
        conflict_rank = self.conflict_rank

        @cute.struct
        class SharedStorage:
            # mbar_QdO for TMA Q/dO sync (replaces pipeline_KV piggyback)
            mbar_QdO: cute.struct.MemRange[cutlass.Int64, 2]
            if conflict_rank:
                sClaim: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            sLSE: sLSE_struct
            sdPsum: sdPsum_struct
            sValid: sValid_struct
            sQ: sQ_struct
            sKV: sKV_struct
            sdO: sdO_struct
            sP: sP_struct
            sdS: sdS_struct
            if emit_cli_target:
                sCliTarget: sCliTarget_struct
            # After the 1024-aligned tiles, so a CLI-target D576 kernel still fits in 227 KiB.
            sRank: sRank_struct

        return SharedStorage

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mdQ: cute.Tensor,
        mdKV: cute.Tensor,
        mTopkIdxs: cute.Tensor,  # (batch, seqlen_q, topk_max) int32
        mTopkLength: cute.Tensor,  # (batch, seqlen_q) int32, per-q valid KV count
        mCliTarget: Optional[cute.Tensor],
        cli_target_head_count: Int32,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
        softmax_scale: Float32,
        stream: cuda.CUstream,
        mRankCodes: Optional[cute.Tensor] = None,
    ):
        """Prepare TMA descriptors and launch the SM90 DSA backward kernel.

        For conflict-rank execution, mRankCodes may supply one packed int32 per
        mTopkIdxs slot from the matching relay setup. Use the same slot
        order and a contiguous buffer distinct from the indices. Without it,
        derive the codes from the same bitmap and prefix counts during the gather.
        """
        self._check_type(*(t.element_type for t in (mQ, mKV, mdO, mLSE, mdPsum, mdQ, mdKV)))

        # Assume all strides are divisible by 128 bits except the last stride.
        # Skip cute.assume() for Python ints (e.g. stride=0 from broadcast dims).
        def _assume_strides(t):
            divby = 128 // t.element_type.width
            new_strides = []
            for s in t.stride[:-1]:
                if const_expr(isinstance(s, int)):
                    new_strides.append(s)
                else:
                    new_strides.append(cute.assume(s, divby=divby))
            new_strides.append(t.stride[-1])
            return cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=tuple(new_strides)))

        mQ = _assume_strides(mQ)
        mKV = _assume_strides(mKV)
        mdO = _assume_strides(mdO)
        mLSE = _assume_strides(mLSE)
        mdPsum = _assume_strides(mdPsum)
        mdQ = _assume_strides(mdQ)
        mdKV = _assume_strides(mdKV)

        layout_transpose = [1, 3, 2, 0]  # (b, s, n, h) --> (s, h, n, b)
        mQ, mKV, mdO, mdQ = [select(t, layout_transpose) for t in (mQ, mKV, mdO, mdQ)]
        accum_transpose = [2, 1, 0]  # (b, n_kv, s*h) -> (s*h, n_kv, b)
        mdKV = select(mdKV, accum_transpose)

        # Keep query position separate so TMA zero-fills the unused heads in a partial
        # M32 or M64 tile instead of reading heads from the next query with a different top-k row.
        qhpkv = self.qhead_per_kvhead
        num_head_kv = mKV.shape[2]
        mQ, mdO, mdQ = [
            cute.make_tensor(
                mT.iterator,
                cute.make_layout(
                    (qhpkv, mT.shape[1], num_head_kv, mT.shape[0], *mT.shape[3:]),
                    stride=(mT.stride[2], mT.stride[1], mT.stride[2] * qhpkv, mT.stride[0], *mT.stride[3:]),
                ),
            )
            for mT in (mQ, mdO, mdQ)
        ]
        mLSE, mdPsum = [
            cute.make_tensor(
                mT.iterator,
                cute.make_layout(
                    (qhpkv, num_head_kv, mT.shape[1], mT.shape[0]),
                    stride=(mT.stride[2], mT.stride[2] * qhpkv, mT.stride[1], mT.stride[0]),
                ),
            )
            for mT in (mLSE, mdPsum)
        ]

        tiled_mma_SdP, tiled_mma_dKV, tiled_mma_dQ_wg0, tiled_mma_dQ_wg1, tiled_mma_dQ_wg1_192 = self._get_tiled_mma()

        self.num_mma_threads = 128 * self.num_mma_warp_groups
        assert self.num_mma_threads == self.num_threads
        self.num_threads_per_warp_group = 128
        # reg allocation for wg0 and wg1
        self.num_mma_regs = 256

        self._setup_attributes()
        self.shared_storage = self._get_shared_storage_cls()

        self.tma_copy_bytes = {
            name: cute.size_in_bytes(mX.element_type, cute.select(layout, mode=[0, 1]))
            for name, mX, layout in [
                ("Q", mQ, self.sQ_layout),
                ("dO", mdO, self.sdO_layout),
            ]
        }

        tma_atom_Q, tma_tensor_Q = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mQ,
            self.sQ_layout,
            (self.tile_m, self.tile_hdim),
        )
        tma_atom_dO, tma_tensor_dO = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mdO,
            self.sdO_layout,
            (self.tile_m, self.tile_hdimv),
        )
        tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mdQ,
            self.sQ_half_layout,
            (self.tile_m, 256),
        )
        tma_atom_dQ_64, tma_tensor_dQ_64 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mdQ,
            self.sQ_64_layout,
            (self.tile_m, 64),
        )

        # One CTA per query/head tile; TMA predicates the final partial head tile.
        # The deterministic shard relay bounds the logical grid to one query
        # wave and serializes head tiles. A logical shard relay wider than the
        # device's widest launchable C16/C8/C4 cluster is split into ordered
        # physical launches that reuse the same FP32 plane. Conflict-rank
        # records run one launch whose CTAs claim (query, head tile) items in
        # order.
        LOG2_E = math.log2(math.e)
        softmax_scale_log2 = softmax_scale * LOG2_E
        total_q = cute.size(mQ.shape[3])
        total_head_tiles = cute.size(mQ.shape[2]) * self.qhead_tiles
        relay_waves = self.deterministic and not self.conflict_rank
        q_wave_size = self.q_wave_ctas if cutlass.const_expr(relay_waves) else total_q
        q_launch_size = q_wave_size // self.relay_phases
        head_tiles_per_launch = 1 if cutlass.const_expr(relay_waves) else total_head_tiles
        head_phases = total_head_tiles if cutlass.const_expr(relay_waves) else 1
        tile_sched_args = TileSchedulerArguments(
            q_launch_size,
            head_tiles_per_launch,
            cute.size(mQ.shape[4]),
            1,
            cute.size(mKV.shape[0]),
            mQ.shape[1],
            mKV.shape[1],
            total_q=total_q * cute.size(mQ.shape[4]),
            tile_shape_mn=(self.tile_m, self.tile_n),
            mCuSeqlensQ=None,
            mSeqUsedQ=None,
            element_size=self.dtype.width // 8,
        )
        self.tile_sched_params = SingleTileHeadFastScheduler.to_underlying_arguments(tile_sched_args)
        self.grid_dim = SingleTileHeadFastScheduler.get_grid_shape(self.tile_sched_params)
        for q_offset in cutlass.range(0, total_q, q_wave_size, unroll=1):
            for head_offset in cutlass.range(0, head_phases, unroll=1):
                for relay_phase in cutlass.range_constexpr(self.relay_phases):
                    self.kernel(
                        tma_tensor_Q,
                        mKV,
                        tma_tensor_dO,
                        tma_tensor_dQ,
                        tma_tensor_dQ_64,
                        mdKV,
                        mTopkIdxs,
                        mRankCodes,
                        mTopkLength,
                        mCliTarget,
                        cli_target_head_count,
                        tma_atom_Q,
                        tma_atom_dO,
                        tma_atom_dQ,
                        tma_atom_dQ_64,
                        mLSE,
                        mdPsum,
                        self.sQ_layout,
                        self.sKV_layout,
                        self.sPdS_layout,
                        self.sdO_layout,
                        self.sKV_quarter_layout,
                        self.sKV_192_layout,
                        self.sV_layout,
                        self.sQ_half_layout,
                        self.sQ_64_layout,
                        self.sQ_quarter_layout,
                        self.sQ_192_layout,
                        self.sdO_chunk_layout,
                        self.sQ_chunk_layout,
                        self.r2s_tiled_copy_dKVatomic,
                        tiled_mma_SdP,
                        tiled_mma_dKV,
                        tiled_mma_dQ_wg0,
                        tiled_mma_dQ_wg1,
                        tiled_mma_dQ_wg1_192,
                        softmax_scale_log2,
                        softmax_scale,
                        self.tile_sched_params,
                        q_offset,
                        head_offset,
                        relay_phase * self.physical_relay_cluster_size,
                        num_waves,
                        padded_seqlen_kv,
                        SingleTileHeadFastScheduler,
                        self.shared_storage,
                    ).launch(
                        grid=self.grid_dim,
                        block=[self.num_threads, 1, 1],
                        cluster=[self.physical_relay_cluster_size, 1, 1],
                        smem=self.shared_storage.size_in_bytes(),
                        stream=stream,
                        min_blocks_per_mp=1,
                    )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mdO: cute.Tensor,
        mdQ: cute.Tensor,
        mdQ_64: cute.Tensor,
        mdKV: cute.Tensor,
        mTopkIdxs: cute.Tensor,  # (batch, seqlen_q, topK_max) int32
        mRankCodes: Optional[cute.Tensor],
        mTopkLength: cute.Tensor,  # (batch, seqlen_q) int32, per-q valid KV count
        mCliTarget: Optional[cute.Tensor],
        cli_target_head_count: Int32,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        tma_atom_dQ: cute.CopyAtom,
        tma_atom_dQ_64: cute.CopyAtom,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        sPdS_layout: cute.ComposedLayout,
        sdO_layout: cute.ComposedLayout,
        sKV_quarter_layout: cute.ComposedLayout,
        sKV_192_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sQ_half_layout: cute.ComposedLayout,
        sQ_64_layout: cute.ComposedLayout,
        sQ_quarter_layout: cute.ComposedLayout,
        sQ_192_layout: cute.ComposedLayout,
        sdO_chunk_layout: cute.ComposedLayout,
        sQ_chunk_layout: cute.ComposedLayout,
        r2s_tiled_copy_dKVatomic: cute.TiledCopy,
        tiled_mma_SdP: cute.TiledMma,
        tiled_mma_dKV: cute.TiledMma,
        tiled_mma_dQ_wg0: cute.TiledMma,
        tiled_mma_dQ_wg1: cute.TiledMma,
        tiled_mma_dQ_wg1_192: cute.TiledMma,
        softmax_scale_log2,
        softmax_scale,
        tile_sched_params: ParamsBase,
        q_offset: Int32,
        head_offset: Int32,
        relay_rank_offset: Int32,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
        TileScheduler: cutlass.Constexpr[Callable],
        SharedStorage: cutlass.Constexpr[Callable],
    ):
        """Run one physical cluster phase of the SM90 DSA backward mainloop."""
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if cutlass.const_expr(self.deterministic and not self.conflict_rank):
            local_query = cute.arch.block_idx()[0]
            logical_group_idx = local_query // self.physical_relay_cluster_size
            physical_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            query_idx = q_offset + logical_group_idx * self.relay_cluster_size + relay_rank_offset + physical_rank
            if query_idx >= mQ.shape[3]:
                cute.arch.nvvm.exit()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_Q)
            cpasync.prefetch_descriptor(tma_atom_dO)
            cpasync.prefetch_descriptor(tma_atom_dQ)
            cpasync.prefetch_descriptor(tma_atom_dQ_64)

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)

        mbar_QdO_ptr = storage.mbar_QdO.data_ptr()
        if warp_idx == 0:
            cute.arch.mbarrier_init(mbar_QdO_ptr, 1)
        if cutlass.const_expr(self.conflict_rank):
            # A CTA claims work in (query, head tile) order, so every lower-ranked writer it can wait for is
            # already resident or done.
            sClaim = storage.sClaim.get_tensor(cute.make_layout((4,)))
            if cute.arch.thread_idx()[0] == 0:
                # The claim counter follows plane 0's last ticket.
                tail = _rank_tail_ptr(mdKV[None, 0, 0], padded_seqlen_kv, self.padded_head_dim)
                claim_ptr = cute.recast_ptr(_rank_ticket_ptr(tail, padded_seqlen_kv, 0, num_waves, padded_seqlen_kv), dtype=Int32)
                sClaim[0] = cute.arch.atomic_add(claim_ptr.llvm_ptr, Int32(1), sem="relaxed", scope="gpu")
        cute.arch.sync_threads()

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        if const_expr(self.KV_stage == 1):
            sKV = storage.sKV.get_tensor(sKV_layout.outer, swizzle=sKV_layout.inner)
            sValid = storage.sValid.get_tensor(cute.make_layout((4, 4)))
        else:
            kv_stage_elems = self.tile_n * self.tile_hdim
            sKV = storage.sKV.get_tensor(
                cute.make_layout((*sKV_layout.outer.shape, self.KV_stage), stride=(*sKV_layout.outer.stride, kv_stage_elems)),
                swizzle=sKV_layout.inner,
            )
            sValid = storage.sValid.get_tensor(cute.make_layout((4, 4, self.KV_stage)))
        sRank = storage.sRank.get_tensor(cute.make_layout((self.tile_n, self.rank_stages, 2)))
        sdO = storage.sdO.get_tensor(sdO_layout.outer, swizzle=sdO_layout.inner)
        sP = storage.sP.get_tensor(sPdS_layout.outer, swizzle=sPdS_layout.inner)
        sCliTarget = None
        if const_expr(self.emit_cli_target):
            sCliTarget = storage.sCliTarget.get_tensor(cute.make_layout((4, self.tile_n), stride=(self.tile_n, 1)))
        sdS = storage.sdS.get_tensor(sPdS_layout.outer, swizzle=sPdS_layout.inner)
        sLSE = storage.sLSE.get_tensor(cute.make_layout((self.tile_m,), stride=(1,)))
        sdPsum = storage.sdPsum.get_tensor(cute.make_layout((self.tile_m,), stride=(1,)))

        # sKV subviews for GEMM4 B operand:
        #   d=512: 128 + 128 + 128 + 128 = 512  (WG0: q0+q1, WG1: q2+q3)
        #   d=576: 128 + 128 + 128 + 192 = 576  (WG0: q0+q1, WG1: q2+q3_192)
        q_elems_128 = self.tile_n * self.hdim_chunk_dq
        if const_expr(self.KV_stage == 1):
            sKV_q0 = storage.sKV.get_tensor(sKV_quarter_layout.outer, swizzle=sKV_quarter_layout.inner)
            sKV_q1 = cute.make_tensor(sKV_q0.iterator + 1 * q_elems_128, sKV_quarter_layout.outer)
            sKV_q2 = cute.make_tensor(sKV_q0.iterator + 2 * q_elems_128, sKV_quarter_layout.outer)
            sKV_q3_192 = cute.make_tensor(sKV_q0.iterator + 3 * q_elems_128, sKV_192_layout.outer)
            # sV subview: sKV[0:tile_hdimv] = K[0:512] for GEMM2 (dP = dO @ V^T)
            sV = storage.sKV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        else:
            kv_stage_elems = self.tile_n * self.tile_hdim
            sKV_q_outer = cute.make_layout((*sKV_quarter_layout.outer.shape, self.KV_stage), stride=(*sKV_quarter_layout.outer.stride, kv_stage_elems))
            sKV_192_outer = cute.make_layout((*sKV_192_layout.outer.shape, self.KV_stage), stride=(*sKV_192_layout.outer.stride, kv_stage_elems))
            sV_outer = cute.make_layout((*sV_layout.outer.shape, self.KV_stage), stride=(*sV_layout.outer.stride, kv_stage_elems))
            sKV_q0 = storage.sKV.get_tensor(sKV_q_outer, swizzle=sKV_quarter_layout.inner)
            sKV_q1 = cute.make_tensor(sKV_q0.iterator + 1 * q_elems_128, sKV_q_outer)
            sKV_q2 = cute.make_tensor(sKV_q0.iterator + 2 * q_elems_128, sKV_q_outer)
            sKV_q3_192 = cute.make_tensor(sKV_q0.iterator + 3 * q_elems_128, sKV_192_outer)
            sV = storage.sKV.get_tensor(sV_outer, swizzle=sV_layout.inner)

        # WG0 always writes dQ[0:256], WG1 writes dQ[256:tile_hdim]
        # sQ half views for epilogue TMA S2G (both WGs use 256-col halves)
        sQ_half_first = storage.sQ.get_tensor(sQ_half_layout.outer, swizzle=sQ_half_layout.inner)
        sQ_half_second = cute.make_tensor(sQ_half_first.iterator + self.tile_m * 256, sQ_half_layout.outer)
        # sQ_64_epi: cols [512:576] for WG1 epilogue tail TMA (only used when d=576)
        sQ_64_epi = cute.make_tensor(sQ_half_first.iterator + self.tile_m * 512, sQ_64_layout.outer)

        # sQ quarter views for epilogue R2S
        sQ_q0 = storage.sQ.get_tensor(sQ_quarter_layout.outer, swizzle=sQ_quarter_layout.inner)
        sQ_q1 = cute.make_tensor(sQ_q0.iterator + self.tile_m * 128, sQ_quarter_layout.outer)
        sQ_q2 = cute.make_tensor(sQ_q0.iterator + self.tile_m * 256, sQ_quarter_layout.outer)
        sQ_q3 = cute.make_tensor(sQ_q0.iterator + self.tile_m * 384, sQ_quarter_layout.outer)
        # 192-col SMEM view for WG1 epilogue R2S of acc_dQ_3 (cols [384:576])
        sQ_192_epi = cute.make_tensor(sQ_q0.iterator + self.tile_m * 384, sQ_192_layout.outer)

        TileSchedulerCls = partial(TileScheduler.create, tile_sched_params)
        if cutlass.const_expr(self.conflict_rank):
            TileSchedulerCls = partial(TileScheduler, tile_sched_params, (sClaim[0], Int32(0), Int32(0)))

        tidx, _, _ = cute.arch.thread_idx()
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)

        if warp_group_idx == 0:
            cute.arch.setmaxregister_increase(self.num_mma_regs)
            self.mma_wg0(
                tiled_mma_SdP,
                tiled_mma_dQ_wg0,
                mQ,
                mKV,
                mdO,
                mLSE,
                mdPsum,
                mTopkIdxs,
                mRankCodes,
                mTopkLength,
                mCliTarget,
                cli_target_head_count,
                sCliTarget,
                mdQ,
                sQ,
                sKV,
                sValid,
                sV,
                sdO,
                sP,
                sdS,
                sLSE,
                sdPsum,
                sKV_q0,
                sKV_q1,  # GEMM4 B: 128 + 128 (same as V3.1)
                sQ_half_first,
                sQ_q0,
                sQ_q1,  # epilogue: TMA half + R2S quarters
                tma_atom_Q,
                tma_atom_dO,
                tma_atom_dQ,
                mbar_QdO_ptr,
                tidx,
                softmax_scale_log2,
                softmax_scale,
                q_offset,
                head_offset,
                relay_rank_offset,
                TileSchedulerCls,
                sRank,
                (mdKV, num_waves, padded_seqlen_kv) if const_expr(self.conflict_rank and mRankCodes is None) else None,
            )
        else:
            cute.arch.setmaxregister_increase(self.num_mma_regs)
            self.mma_wg1(
                tiled_mma_dKV,
                tiled_mma_dQ_wg1,
                tiled_mma_dQ_wg1_192,
                mdQ,
                mdQ_64,
                mdKV,
                sQ,
                sKV,
                sRank,
                sdO,
                sP,
                sdS,
                sKV_q2,
                sKV_q3_192,  # GEMM4 B: 128 + 192 (or 128+128 for d=512)
                sQ_half_second,
                sQ_64_epi,
                sQ_192_epi,  # epilogue SMEM views
                sQ_q2,
                sQ_q3,  # epilogue R2S: 128-col quarters
                sQ_64_layout,
                sdO_chunk_layout,
                sQ_chunk_layout,
                r2s_tiled_copy_dKVatomic,
                tma_atom_dQ,
                tma_atom_dQ_64,
                mTopkLength,
                mTopkIdxs,  # per-q length + scatter indices
                mKV.shape[0],
                tidx,
                q_offset,
                head_offset,
                relay_rank_offset,
                num_waves,
                padded_seqlen_kv,
                TileSchedulerCls,
            )

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def _relay_mask_word_ptr(
        self,
        mdKVaccum: cute.Tensor,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        kv_row: Int32,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
    ):
        """Address the packed ownership word shared by one logical relay."""
        plane_idx = (m_block % self.q_wave_ctas) // self.relay_cluster_size
        wave_idx = m_block // self.q_wave_ctas
        phase_idx = head_idx * num_waves + wave_idx
        words_per_phase = padded_seqlen_kv // self.mask_rows_per_word
        word_offset = phase_idx * words_per_phase + kv_row // self.mask_rows_per_word
        data_plane_elems = padded_seqlen_kv * self.padded_head_dim
        plane = mdKVaccum[None, plane_idx, batch_idx]
        return cute.recast_ptr(plane.iterator, dtype=self.mask_dtype) + data_plane_elems // self.mask_word_elements + word_offset

    @cute.jit
    def acquire_dkv_relay(
        self,
        mdKVaccum: cute.Tensor,
        mTopkIdxs_cur: cute.Tensor,
        n_block: Int32,
        topk: Int32,
        max_seqlen_kv: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        wg_tidx: Int32,
        sRank: cute.Tensor,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
    ):
        """Import lower-rank releases before this block's dKV adds."""
        if cutlass.const_expr(self.conflict_rank):
            self.rank_handoff(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, None, 0)
            return
        rank = m_block % self.relay_cluster_size
        mask_dtype = self.mask_dtype
        lower_rank_bits = (mask_dtype(1) << mask_dtype(rank)) - mask_dtype(1)
        if wg_tidx < self.tile_n and rank > 0:
            slot = n_block * self.tile_n + wg_tidx
            if slot < topk:
                kv_row = mTopkIdxs_cur[slot]
                if kv_row >= 0 and kv_row < max_seqlen_kv:
                    row_shift = mask_dtype((kv_row % self.mask_rows_per_word) * self.relay_cluster_size)
                    lower_rank_mask = lower_rank_bits << row_shift
                    mask_ptr = self._relay_mask_word_ptr(mdKVaccum, m_block, head_idx, batch_idx, kv_row, num_waves, padded_seqlen_kv)
                    if cutlass.const_expr(self.mask_word_bits == 64):
                        _wait_lower_relay_ranks64(mask_ptr, lower_rank_mask)
                    else:
                        _wait_lower_relay_ranks(mask_ptr, lower_rank_mask)
        if rank > 0:
            _partial_cta_sync(int(NamedBarrierBwd.DKVRelay), self.num_threads_per_warp_group)

    @cute.jit
    def _row_continues(self, mTopkIdxs_cur: cute.Tensor, slot: Int32, kv_row: Int32):
        """Return whether the slot before ``slot`` also holds ``kv_row``.

        Blocks run from last to first, so only the first copy of a duplicate run of sorted rows releases it, after
        the query's last contribution. Releasing earlier lets a successor add before that contribution, and a second
        ticket store can land after a successor's and move the ticket back. A query's copies of a row add identical
        values, so their order among themselves does not change the sum.
        """
        continues = cutlass.Boolean(False)
        if slot > 0:
            continues = mTopkIdxs_cur[slot - 1] == kv_row
        return continues

    @cute.jit
    def rank_handoff(
        self,
        mdKVaccum: cute.Tensor,
        n_block: Int32,
        batch_idx: Int32,
        wg_tidx: Int32,
        sRank: cute.Tensor,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
        release_phase: cutlass.Constexpr,
        acquire_phase: cutlass.Constexpr,
    ):
        """Publish one dKV column phase of this block, then wait until lower ranks have published the next one.

        Rank r adds to plane r % planes after rank r - planes, so each plane chains its share of the row's selectors.
        CLI-target rows keep slot order, so a query's copies of a row can each publish; a max keeps a late copy from
        moving the ticket back.
        """
        if cutlass.const_expr(release_phase is not None):
            _partial_cta_sync(int(NamedBarrierBwd.DKVRelay), self.num_threads_per_warp_group)
        if wg_tidx < self.tile_n:
            code = sRank[wg_tidx, n_block % self.rank_stages, 0]
            kv_row = sRank[wg_tidx, n_block % self.rank_stages, 1]
            plane = (code >> Int32(1)) & (SM90_CONFLICT_RANK_PLANES - 1)
            chain_position = code >> _RANK_CHAIN_SHIFT
            tail = _rank_tail_ptr(mdKVaccum[None, plane, batch_idx], padded_seqlen_kv, self.padded_head_dim)
            if cutlass.const_expr(release_phase is not None and acquire_phase is not None):
                # One fence releases this phase and acquires the early ticket read, so the drain of this phase's adds
                # overlaps the read's round trip instead of preceding it.
                acquire_ptr = _rank_ticket_ptr(tail, kv_row, acquire_phase, num_waves, padded_seqlen_kv)
                published = Uint32(0)
                if chain_position > Int32(0):
                    published = cute.arch.load(acquire_ptr, Uint32, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_gpu()
                if (code & Int32(1)) != Int32(0):
                    ticket_ptr = _rank_ticket_ptr(tail, kv_row, release_phase, num_waves, padded_seqlen_kv)
                    cute.arch.atomic_max(ticket_ptr, Uint32(chain_position + Int32(1)), sem="relaxed", scope="gpu")
                if published < Uint32(chain_position):
                    _wait_relay_ticket(acquire_ptr, Uint32(chain_position))
            elif cutlass.const_expr(release_phase is not None):
                if (code & Int32(1)) != Int32(0):
                    ticket_ptr = _rank_ticket_ptr(tail, kv_row, release_phase, num_waves, padded_seqlen_kv)
                    cute.arch.atomic_max(ticket_ptr, Uint32(chain_position + Int32(1)), sem="release", scope="gpu")
            else:
                if chain_position > Int32(0):
                    ticket_ptr = _rank_ticket_ptr(tail, kv_row, acquire_phase, num_waves, padded_seqlen_kv)
                    _wait_relay_ticket(ticket_ptr, Uint32(chain_position))
        if cutlass.const_expr(acquire_phase is not None):
            _partial_cta_sync(int(NamedBarrierBwd.DKVRelay), self.num_threads_per_warp_group)

    @cute.jit
    def _rank_phase_boundary(self, mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, chunk_idx: cutlass.Constexpr):
        """Hand off at the first chunk of every column phase after the first."""
        if cutlass.const_expr(self.conflict_rank and chunk_idx > 0):
            phase = chunk_idx * self.conflict_ticket_phases // self.N_hdim_chunks
            previous = (chunk_idx - 1) * self.conflict_ticket_phases // self.N_hdim_chunks
            if cutlass.const_expr(phase != previous):
                self.rank_handoff(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, previous, phase)

    @cute.jit
    def release_dkv_relay(
        self,
        mdKVaccum: cute.Tensor,
        mTopkIdxs_cur: cute.Tensor,
        n_block: Int32,
        topk: Int32,
        max_seqlen_kv: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        wg_tidx: Int32,
        sRank: cute.Tensor,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
    ):
        """Publish this block's dKV adds before a later relay rank acquires them."""
        if cutlass.const_expr(self.conflict_rank):
            self.rank_handoff(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, self.conflict_ticket_phases - 1, None)
            return
        rank = m_block % self.relay_cluster_size
        mask_dtype = self.mask_dtype
        slot = n_block * self.tile_n + wg_tidx
        kv_row = Int32(-1)
        # Read the indices before the barrier so their latency overlaps it.
        if wg_tidx < self.tile_n and rank < self.relay_cluster_size - 1 and slot < topk:
            kv_row = mTopkIdxs_cur[slot]
            if self._row_continues(mTopkIdxs_cur, slot, kv_row):
                kv_row = Int32(-1)
        if rank < self.relay_cluster_size - 1:
            _partial_cta_sync(int(NamedBarrierBwd.DKVRelay), self.num_threads_per_warp_group)
        if wg_tidx < self.tile_n and rank < self.relay_cluster_size - 1:
            if slot < topk:
                if kv_row >= 0 and kv_row < max_seqlen_kv:
                    row_shift = mask_dtype((kv_row % self.mask_rows_per_word) * self.relay_cluster_size)
                    bit_shift = row_shift + mask_dtype(rank)
                    mask_ptr = self._relay_mask_word_ptr(mdKVaccum, m_block, head_idx, batch_idx, kv_row, num_waves, padded_seqlen_kv)
                    word = cute.arch.load(mask_ptr, mask_dtype, sem="relaxed", scope="gpu")
                    row_mask = (word >> row_shift) & mask_dtype((1 << self.relay_cluster_size) - 1)
                    current_bit = mask_dtype(1) << mask_dtype(rank)
                    if (row_mask & ~current_bit) != mask_dtype(0):
                        keep_mask = ~(mask_dtype(1) << bit_shift)
                        cute.arch.atomic_and(mask_ptr.llvm_ptr, keep_mask, sem="release", scope="gpu")

    @cute.jit
    def mma_wg0(
        self,
        tiled_mma_SdP: cute.TiledMma,
        tiled_mma_dQ_wg0: cute.TiledMma,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mTopkIdxs: cute.Tensor,  # (batch, seqlen_q, topk_max) int32
        mRankCodes: Optional[cute.Tensor],
        mTopkLength: cute.Tensor,  # (batch, seqlen_q) int32, per-q valid KV count
        mCliTarget: Optional[cute.Tensor],
        cli_target_head_count: Int32,
        sCliTarget: Optional[cute.Tensor],
        mdQ: cute.Tensor,
        sQ: cute.Tensor,
        sKV: cute.Tensor,
        sValid: cute.Tensor,
        sV: cute.Tensor,
        sdO: cute.Tensor,
        sP: cute.Tensor,
        sdS: cute.Tensor,
        sLSE: cute.Tensor,
        sdPsum: cute.Tensor,
        sKV_q0: cute.Tensor,  # GEMM4 B operand: sKV[:, 0:128]
        sKV_q1: cute.Tensor,  # GEMM4 B operand: sKV[:, 128:256]
        sQ_half: cute.Tensor,  # epilogue TMA S2G: (tile_m, 256)
        sQ_q0: cute.Tensor,  # epilogue R2S: sQ[:, 0:128]
        sQ_q1: cute.Tensor,  # epilogue R2S: sQ[:, 128:256]
        tma_atom_Q: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        tma_atom_dQ: cute.CopyAtom,
        mbar_QdO_ptr,
        tidx: Int32,
        softmax_scale_log2: Float32,
        softmax_scale: Float32,
        q_offset: Int32,
        head_offset: Int32,
        relay_rank_offset: Int32,
        TileSchedulerCls: Callable,
        sRank: cute.Tensor,
        inline_rank_metadata,
    ):
        """WG0 mainloop: dQ[0:256] = 128+128 (RS for M64, SS for M32)."""
        wg_tidx = tidx % self.num_threads_per_warp_group  # 0..127

        # Partition fragments for SdP GEMMs (WG0 uses full tidx range 0..127)
        wg_mma_SdP = tiled_mma_SdP.get_slice(wg_tidx)
        thr_mma_SdP = tiled_mma_SdP.get_slice(wg_tidx)

        # KV-column coordinate of each S accumulator element, used to mask the
        # top-k tail. Loop invariant, so build it once per CTA.
        S_tile_shape = (self.tile_m, self.tile_n)
        cS = cute.make_identity_tensor(S_tile_shape if const_expr(not self.SdP_swapAB) else S_tile_shape[::-1])
        tScS_mn = make_acc_tensor_mn_view(thr_mma_SdP.partition_C(cS), transpose=self.SdP_swapAB)

        # GEMM1: S = Q @ KV^T (SS), K dim = tile_hdim (512 or 576)
        tSrQ, tSrKV = mma_partition_fragment_AB(wg_mma_SdP, sQ, sKV, self.SdP_swapAB)
        # GEMM2: dP = dO @ V^T (SS), K dim = tile_hdimv (512)
        tdPrdO, tdPrV = mma_partition_fragment_AB(wg_mma_SdP, sdO, sV, self.SdP_swapAB)

        # GEMM4_WG0: 2 quarter GEMMs — dQ[0:128] and dQ[128:256] (RS when !dQ_swapAB, SS when dQ_swapAB)
        wg_mma_dQ = tiled_mma_dQ_wg0.get_slice(wg_tidx)
        sKVt_q0 = transpose_view(sKV_q0)
        sKVt_q1 = transpose_view(sKV_q1)
        if const_expr(not self.dQ_swapAB):
            tdQrsdS_wg0 = None
            _, tdQrKVt_q0 = mma_partition_fragment_AB(wg_mma_dQ, None, sKVt_q0, False)
            _, tdQrKVt_q1 = mma_partition_fragment_AB(wg_mma_dQ, None, sKVt_q1, False)
        else:
            tdQrsdS_wg0, tdQrKVt_q0 = mma_partition_fragment_AB(wg_mma_dQ, sdS, sKVt_q0, True)
            _, tdQrKVt_q1 = mma_partition_fragment_AB(wg_mma_dQ, None, sKVt_q1, True)

        # P/dS R2S copy atom
        smem_copy_atom_PdS = get_smem_store_atom(self.arch, self.dtype, transpose=self.SdP_swapAB)
        smem_thr_copy_PdS = cute.make_tiled_copy_C(smem_copy_atom_PdS, tiled_mma_SdP).get_slice(wg_tidx)
        tPsP = smem_thr_copy_PdS.partition_D(sP if const_expr(not self.SdP_swapAB) else transpose_view(sP))
        tdSsdS = smem_thr_copy_PdS.partition_D(sdS if const_expr(not self.SdP_swapAB) else transpose_view(sdS))

        # LSE/dPsum: loaded to SMEM by all 128 threads, then S2R via partition_C
        sLSE_mma = cute.make_tensor(
            sLSE.iterator,
            cute.make_layout((self.tile_m, self.tile_n), stride=(1, 0)),
        )
        sdPsum_mma = cute.make_tensor(
            sdPsum.iterator,
            cute.make_layout((self.tile_m, self.tile_n), stride=(1, 0)),
        )
        if const_expr(self.SdP_swapAB):
            sLSE_mma = transpose_view(sLSE_mma)
            sdPsum_mma = transpose_view(sdPsum_mma)
        LSEslice = (None, 0) if const_expr(not self.SdP_swapAB) else (0, None)
        tLSEsLSE = make_acc_tensor_mn_view(thr_mma_SdP.partition_C(sLSE_mma))[LSEslice]
        tLSEsdPsum = make_acc_tensor_mn_view(thr_mma_SdP.partition_C(sdPsum_mma))[LSEslice]

        # acc_dQ for WG0 — G4_half_0: (tile_m,128), G4_half_1: (tile_m,128) (transposed when dQ_swapAB)
        dQ_shape_quarter = (self.tile_m, self.hdim_chunk_dq) if const_expr(not self.dQ_swapAB) else (self.hdim_chunk_dq, self.tile_m)
        acc_dQ_0 = cute.make_rmem_tensor(
            tiled_mma_dQ_wg0.partition_shape_C(dQ_shape_quarter),
            Float32,
        )
        acc_dQ_1 = cute.make_rmem_tensor(
            tiled_mma_dQ_wg0.partition_shape_C(dQ_shape_quarter),
            Float32,
        )

        mma_qkv_fn = partial(
            gemm_zero_init,
            tiled_mma_SdP,
            (self.tile_m, self.tile_n),
            tSrQ,
            tSrKV,
            swap_AB=self.SdP_swapAB,
        )
        mma_dov_fn = partial(
            gemm_zero_init,
            tiled_mma_SdP,
            (self.tile_m, self.tile_n),
            tdPrdO,
            tdPrV,
            swap_AB=self.SdP_swapAB,
        )
        if const_expr(not self.dQ_swapAB):
            mma_dsk_fn_0 = partial(
                gemm_w_idx,
                tiled_mma_dQ_wg0,
                acc_dQ_0,
                tCrB=tdQrKVt_q0,
            )
            mma_dsk_fn_1 = partial(
                gemm_w_idx,
                tiled_mma_dQ_wg0,
                acc_dQ_1,
                tCrB=tdQrKVt_q1,
            )
        else:
            mma_dsk_fn_0 = partial(
                gemm_w_idx,
                tiled_mma_dQ_wg0,
                acc_dQ_0,
                tdQrsdS_wg0,
                tdQrKVt_q0,
                swap_AB=True,
            )
            mma_dsk_fn_1 = partial(
                gemm_w_idx,
                tiled_mma_dQ_wg0,
                acc_dQ_1,
                tdQrsdS_wg0,
                tdQrKVt_q1,
                swap_AB=True,
            )

        # cp.async for KV gather
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4

        # cp.async copy atom: 128-bit = 16B = 8 bf16, bypass L1
        async_copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.dtype,
            num_bits_per_copy=128,
        )
        async_thr_copy = cute.make_tiled_copy_tv(
            async_copy_atom,
            cute.make_layout((1,)),
            cute.make_layout((8,)),
        ).get_slice(0)

        # thread organization for cp.async gather
        GROUP_SIZE = const_expr(8)
        idx_in_group = wg_tidx % GROUP_SIZE  # 0..7 dim dir
        group_idx = wg_tidx // GROUP_SIZE  # 0..15 token dir

        mbar_QdO_phase = Int32(0)

        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, _ = work_tile.tile_idx
            if cutlass.const_expr(self.deterministic):
                if cutlass.const_expr(self.conflict_rank):
                    m_block = q_offset + relay_rank_offset + m_block
                else:
                    logical_group_idx = m_block // self.physical_relay_cluster_size
                    physical_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                    m_block = q_offset + logical_group_idx * self.relay_cluster_size + relay_rank_offset + physical_rank
                head_idx += head_offset
            head_idx_kv = head_idx // self.qhead_tiles
            head_tile = head_idx - head_idx_kv * self.qhead_tiles

            # The scheduler maps one CTA to exactly one query.
            seq_idx = m_block

            if const_expr(self.have_topk_length):
                topK = mTopkLength[batch_idx, seq_idx]
            else:
                topK = self.max_topk

            # Both warpgroups must derive the same bounded tile count. Apart
            # from preventing top-k reads past the physical row, this keeps
            # every cross-warpgroup named barrier symmetric.
            if topK > Int32(self.max_topk):
                topK = Int32(self.max_topk)
            if topK < Int32(0):
                topK = Int32(0)

            mKV_cur = mKV[None, None, head_idx_kv, batch_idx]
            mTopkIdxs_cur = mTopkIdxs[batch_idx, seq_idx, None]
            mRankCodes_row_ptr = mRankCodes[batch_idx, seq_idx, None].iterator if const_expr(mRankCodes is not None) else None
            gather_kv_fn = partial(
                self._gather_kv_block,
                wg_tidx=wg_tidx,
                mKV_cur=mKV_cur,
                mTopkIdxs_cur=mTopkIdxs_cur,
                mRankCodes_row_ptr=mRankCodes_row_ptr,
                inline_rank_metadata=inline_rank_metadata,
                query_idx=seq_idx,
                batch_idx=batch_idx,
                head_idx=head_idx,
                sKV=sKV,
                sValid=sValid,
                sRank=sRank,
                async_copy_atom=async_copy_atom,
                async_thr_copy=async_thr_copy,
                idx_in_group=idx_in_group,
                group_idx=group_idx,
            )

            mQ_cur = mQ[None, None, head_idx_kv, seq_idx, batch_idx]
            gQ = cute.local_tile(mQ_cur, (self.tile_m, self.tile_hdim), (head_tile, 0))
            mdO_cur = mdO[None, None, head_idx_kv, seq_idx, batch_idx]
            gdO = cute.local_tile(mdO_cur, (self.tile_m, self.tile_hdimv), (head_tile, 0))

            load_Q, _, _ = tma_get_copy_fn(tma_atom_Q, 0, cute.make_layout(1), gQ, sQ, single_stage=True)
            load_dO, _, _ = tma_get_copy_fn(tma_atom_dO, 0, cute.make_layout(1), gdO, sdO, single_stage=True)

            # Skip the WG0 prologue together with WG1 for empty rows.
            # This avoids asymmetric 256-thread barriers and prevents the Q TMA
            # from racing with WG1's dQ epilogue in sQ.
            if topK > 0:
                n_block_max = (topK + self.tile_n - 1) // self.tile_n
                topk_tail_rows = topK - (n_block_max - 1) * self.tile_n
                if warp_idx_in_wg == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_QdO_ptr, self.tma_copy_bytes["Q"] + self.tma_copy_bytes["dO"])
                    # Q/dO are read once per CTA: EVICT_FIRST keeps them from displacing accumulator and KV lines.
                    load_Q(tma_bar_ptr=mbar_QdO_ptr, cache_policy=cutlass.Int64(self.L2_EVICT_FIRST))
                    load_dO(tma_bar_ptr=mbar_QdO_ptr, cache_policy=cutlass.Int64(self.L2_EVICT_FIRST))

                # Gather the tail immediately after Q/dO TMA issue instead of after its wait.
                # The cp.async copies overlap TMA and LSE/dPsum loads.
                gather_kv_fn(n_block_max - 1, num_valid_rows=topk_tail_rows)
                if const_expr(self.KV_stage == 2):
                    cute.arch.cp_async_commit_group()

                # All 128 threads load the query's head values. Rows beyond qhpkv
                # are neutralized for the 64-row MMA tile.
                mLSE_cur = mLSE[None, head_idx_kv, seq_idx, batch_idx]
                mdPsum_cur = mdPsum[None, head_idx_kv, seq_idx, batch_idx]
                _load_f32_head_to_smem(
                    mLSE_cur,
                    sLSE,
                    self.tile_m,
                    wg_tidx,
                    self.num_threads_per_warp_group,
                    self.qhead_per_kvhead,
                    head_tile,
                    Float32.inf,
                )
                _load_f32_head_to_smem(
                    mdPsum_cur,
                    sdPsum,
                    self.tile_m,
                    wg_tidx,
                    self.num_threads_per_warp_group,
                    self.qhead_per_kvhead,
                    head_tile,
                    Float32(0.0),
                )

                # Fence SMEM writes (LSE/dPsum stores) + barrier to ensure visibility
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.WG0_producer_sync),
                    number_of_threads=self.num_threads_per_warp_group,
                )

                # Wait for Q/dO TMA completion before computation.
                cute.arch.mbarrier_wait(mbar_QdO_ptr, mbar_QdO_phase)
                mbar_QdO_phase = mbar_QdO_phase ^ 1

                # S2R: LSE and dPsum (SMEM to registers, once per m_block)
                tLSErLSE = load_s2r(tLSEsLSE)
                tLSErdPsum = load_s2r(tLSEsdPsum)

                one_n_block_fn = partial(
                    self._wg0_one_n_block,
                    gather_kv_fn=gather_kv_fn,
                    sValid=sValid,
                    mma_qkv_fn=mma_qkv_fn,
                    mma_dov_fn=mma_dov_fn,
                    mma_dsk_fn_0=mma_dsk_fn_0,
                    mma_dsk_fn_1=mma_dsk_fn_1,
                    tLSErLSE=tLSErLSE,
                    tLSErdPsum=tLSErdPsum,
                    mCliTarget=mCliTarget,
                    cli_target_head_count=cli_target_head_count,
                    sCliTarget=sCliTarget,
                    batch_idx=batch_idx,
                    seq_idx=seq_idx,
                    topK=topK,
                    tPsP=tPsP,
                    tdSsdS=tdSsdS,
                    tScS_mn=tScS_mn,
                    smem_thr_copy_PdS=smem_thr_copy_PdS,
                    softmax_scale_log2=softmax_scale_log2,
                    softmax_scale=softmax_scale,
                    num_valid_rows=self.tile_n,
                )
                n_block = n_block_max - 1

                # Compute the peeled tail with gather=False to avoid issuing its copies twice.
                one_n_block_fn(n_block, dQ_accumulate=False, gather=False)
                n_block -= 1

                while n_block >= 0:
                    one_n_block_fn(n_block, dQ_accumulate=True)
                    n_block -= 1

                # Wait for WG1 to finish reading sQ (GEMM5 dS^T @ Q uses sQ),
                # before epilogue_dQ overwrites sQ with dQ output.
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.sdS_consumed),
                    number_of_threads=self.num_mma_threads,
                )
            else:
                # No GEMM4 ran; zero the dQ accumulators before the epilogue.
                acc_dQ_0.fill(0.0)
                acc_dQ_1.fill(0.0)

            # WG0 always writes dQ[0:256] — same as V3.1 for both d=512 and d=576
            self.epilogue_dQ(
                acc_dQ_0,
                acc_dQ_1,
                mdQ,
                sQ_half,
                sQ_q0,
                sQ_q1,
                tma_atom_dQ,
                tiled_mma_dQ_wg0,
                wg_tidx,
                0,
                m_block,
                head_idx,
                batch_idx,
            )

            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    # cp.async one valid gmem row → swizzled smem, or zero an invalid row
    @cute.jit
    def _copy_row(
        self,
        mKV_cur: cute.Tensor,  # (s_kv, headdim) gmem
        token_idx: Int32,
        row_is_valid: Boolean,
        sKV: cute.Tensor,  # (tile_n, headdim) swizzled smem
        row: Int32,  # smem row index
        idx_in_group: Int32,  # 0..7 dim dir
        copy_atom: cute.CopyAtom,
        thr_copy: cute.TiledCopy,
    ):
        gKV_row = mKV_cur[cutlass.Int64(token_idx), None]
        gKV_chunks = cute.flat_divide(gKV_row, (8,))
        sKV_row = sKV[row, None]
        sKV_row_chunks = cute.flat_divide(sKV_row, (8,))
        pred_sKV = sKV_row_chunks[None, idx_in_group]
        pred_tSsKV = thr_copy.partition_D(pred_sKV)
        load_pred = cute.make_fragment_like(pred_tSsKV[(0, None), None], Boolean)
        load_pred.fill(row_is_valid)
        for tile in cutlass.range_constexpr(self.tile_hdim // 64):
            chunk_idx = tile * 8 + idx_in_group
            g_chunk = gKV_chunks[None, chunk_idx]
            s_chunk = sKV_row_chunks[None, chunk_idx]
            tSg = thr_copy.partition_S(g_chunk)
            tSs = thr_copy.partition_D(s_chunk)
            cute.copy(copy_atom, tSg, tSs, pred=load_pred)

    @cute.jit
    def _topk_row_is_valid(self, sValid: cute.Tensor, col: Int32) -> Boolean:
        """Read one row predicate from four packed loader-warp ballots."""
        sValid_words = cute.make_tensor(
            cute.recast_ptr(sValid.iterator, dtype=cutlass.Uint32),
            cute.make_layout((4,)),
        )
        group_idx = col % 16
        bit = (group_idx // 4) * 8 + group_idx % 4
        return (sValid_words[col // 16] & (cutlass.Uint32(1) << bit)) != 0

    @cute.jit
    def _select_valid_probability(self, probability: Float32, is_valid: Boolean) -> Float32:
        zero = Float32(0.0)
        return Float32(arith.select(is_valid.ir_value(), probability.ir_value(), zero.ir_value()))

    # Scatter AtomicAdd — write dKV accumulator fragment to
    # interleaved scratch or directly to the caller's FP32 output.
    #
    # Interleaved scratch layout per row (hdim_chunk=64):
    #   Per N-tile group (4 ranks × 4 values = 16 f32):
    #     [rank0: 4 vals][rank1: 4 vals][rank2: 4 vals][rank3: 4 vals]
    #   Repeated for 4 N-tiles → 64 values per row.
    #
    # Lanes l and l ^ 4 hold fragment rows 2p and 2p + 1. For each 128-byte
    # line (two N-tiles) both lanes send their second N-tile: each lane then
    # writes its own row's first N-tile and the partner row's second N-tile.
    # RED instruction i of the pair covers both halves of row 2p + i, so a
    # warp's float4 atomic covers 4 rows × 128 B instead of 8 rows × 64 B.
    @cute.jit
    def scatter_dkv_atomic(
        self,
        acc: cute.Tensor,  # MMA accumulator fragment (register, f32)
        chunk_idx: cutlass.Constexpr[int],  # which hdim chunk (0..N_hdim_chunks-1)
        mTopkIdxs_cur: cute.Tensor,  # (topk,) int32 gmem
        mdKVaccum_cur: cute.Tensor,  # (seqlen_k_rounded * hdim_rounded,) f32 gmem
        mdKVaccum: cute.Tensor,
        sRank: cute.Tensor,
        batch_idx: Int32,
        n_block: Int32,  # current n_block (KV tile index in topk)
        topK: Int32,  # per-q valid KV count (runtime)
        max_seqlen_kv: Int32,  # logical KV row count
        thr_mma: cute.TiledMma,  # thread's MMA slice
        tidx: Int32,
    ):
        """Scatter to interleaved scratch or logical FP32 columns via topK_idx.

        Interleaved fake-col addressing:
          fake_pos = (c4 * 4_ranks + rank) * 4 + (c % 4)
                   = c4 * 16 + rank * 4 + (c % 4)
        where c4 = c // 4 (N-tile index), rank = tidx % 4.
        """
        # The lane pairing follows the SM90 accumulator layout of the (tile_n, 64) dKV tile.
        assert not self.dKV_swapAB, "full-line scatter pairs dKV rows across lanes l and l ^ 4"
        tile_shape = (self.tile_n, self.hdim_chunk)
        cDKV = cute.make_identity_tensor(tile_shape)
        tScDKV_mn = make_acc_tensor_mn_view(thr_mma.partition_C(cDKV))

        acc_mn = make_acc_tensor_mn_view(acc)
        nrow = const_expr(cute.size(acc_mn.shape[0]))
        ncol = const_expr(cute.size(acc_mn.shape[1]))
        assert nrow == 2 and ncol == 16

        rank = tidx % 4
        row_parity = tScDKV_mn[0, 0][0] % 2
        is_even_row = row_parity == 0
        # Flipping bit 4 selects the partner's N-tile half for either column order.
        if const_expr(self.direct_dkv):
            # Adjacent ranks own [0,1,8,9] and [2,3,10,11]. Exchange their middle
            # pairs to deposit contiguous quads at columns 0 and 8 (4 and 12 for ranks 2 and 3).
            lane_off = row_parity * 16 + (rank // 2) * 4 + (rank % 2) * 8
        else:
            lane_off = row_parity * 16 + rank * 4

        for r in cutlass.range_constexpr(nrow):
            # Pair (2p, 2p + 1) holding fragment row r: for row 2p + i this lane
            # writes the N-tile half (row_parity ^ i) of each 128-byte line.
            pair_ptr = []
            pair_is_valid = []
            pair_store = []
            for i in cutlass.range_constexpr(2):
                local_row = tScDKV_mn[r, 0][0] - row_parity + i
                if cutlass.const_expr(self.conflict_rank):
                    # The gather stages the row with its rank code and uses -1 for inactive tail slots.
                    global_kv_row = sRank[local_row, n_block % self.rank_stages, 1]
                    pair_is_valid.append(global_kv_row >= 0 and global_kv_row < max_seqlen_kv)
                else:
                    global_topk_row = n_block * self.tile_n + local_row
                    global_kv_row = Int32(-1)
                    if global_topk_row < topK:
                        global_kv_row = mTopkIdxs_cur[global_topk_row]
                    pair_is_valid.append(global_topk_row < topK and global_kv_row >= 0 and global_kv_row < max_seqlen_kv)
                # The row index fits Int32 even when its element offset exceeds 2**31. Widen before the multiply.
                row_base = cutlass.Int64(global_kv_row) * self.tile_hdim + chunk_idx * self.hdim_chunk
                row_pointer = mdKVaccum_cur.iterator
                if cutlass.const_expr(self.conflict_rank):
                    code = sRank[local_row, n_block % self.rank_stages, 0]
                    row_pointer = mdKVaccum[None, (code >> Int32(1)) & (SM90_CONFLICT_RANK_PLANES - 1), batch_idx].iterator
                    if cutlass.const_expr(self.first_writer_stores):
                        is_store = (code >> _RANK_STORE_BIT) & Int32(1) == Int32(1)
                        pair_store.append(pair_is_valid[i] and is_store)
                        pair_is_valid[i] = pair_is_valid[i] and not is_store
                pair_ptr.append(row_pointer + row_base + (lane_off if i == 0 else lane_off ^ 16))

            # One 128-byte line holds N-tiles c4 = 2 * line and 2 * line + 1.
            for line in cutlass.range_constexpr(ncol // 8):
                pair_vals = [[], []]
                for k in cutlass.range_constexpr(4):
                    lo = acc_mn[r, line * 8 + k]
                    hi = acc_mn[r, line * 8 + 4 + k]
                    # Every lane joins the swap, including lanes with invalid rows.
                    other = cute.arch.shuffle_sync_bfly(hi, offset=4)
                    pair_vals[0].append(lo if is_even_row else other)
                    pair_vals[1].append(other if is_even_row else lo)
                for i in cutlass.range_constexpr(2):
                    ptr = pair_ptr[i] + line * 32
                    if const_expr(self.direct_dkv):
                        # All lanes must exchange values before testing the destination row.
                        v = pair_vals[i]
                        even = rank % 2 == 0
                        a = cute.arch.shuffle_sync_bfly(v[2] if even else v[0], offset=1)
                        b = cute.arch.shuffle_sync_bfly(v[3] if even else v[1], offset=1)
                        quad = (v[0] if even else a, v[1] if even else b, a if even else v[2], b if even else v[3])
                        # A contiguous output can be rebound at a one-element storage offset.
                        if (mdKVaccum_cur.iterator.toint() & 15) == 0:
                            red_add_fp32x4(*quad, ptr, pair_is_valid[i], l2_cache_hint="evict_last")
                        elif pair_is_valid[i]:
                            for j in cutlass.range_constexpr(4):
                                atomic_add_fp32(quad[j], ptr + j)
                    else:
                        # Keep FP32 accumulator lines at evict_last relative to the gathered KV and Q/dO lines.
                        red_add_fp32x4(
                            *pair_vals[i],
                            ptr,
                            pair_is_valid[i],
                            l2_cache_hint="evict_last",
                            store=pair_store[i] if cutlass.const_expr(self.first_writer_stores) else None,
                        )

    @cute.jit
    def _gather_kv_block(
        self,
        n_block: Int32,
        wg_tidx: Int32,
        mKV_cur: cute.Tensor,  # (s_kv, headdim) gmem
        mTopkIdxs_cur: cute.Tensor,  # (topk,) gmem
        mRankCodes_row_ptr: Optional[cute.Pointer],  # (topk,) precomputed conflict-rank codes or None
        inline_rank_metadata,
        query_idx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        sKV: cute.Tensor,  # (tile_n, headdim) swizzled smem
        sValid: cute.Tensor,  # four packed row-validity words
        sRank: cute.Tensor,
        async_copy_atom: cute.CopyAtom,
        async_thr_copy: cute.TiledCopy,
        idx_in_group: Int32,
        group_idx: Int32,
        num_valid_rows: Int32,
        all_rows_active: Boolean = False,
    ):
        """Issue cp.async KV copies and stage row validity (and precomputed conflict-rank codes)."""
        NUM_GROUPS = const_expr(self.num_threads_per_warp_group // 8)  # 16
        ROWS_PER_GROUP = const_expr(self.tile_n // NUM_GROUPS)  # 4
        sKV_stage = sKV if const_expr(self.KV_stage == 1) else sKV[None, None, n_block % self.KV_stage]
        sValid_stage = sValid if const_expr(self.KV_stage == 1) else sValid[None, None, n_block % self.KV_stage]
        rank_stage = n_block % self.rank_stages
        for r in cutlass.range_constexpr(ROWS_PER_GROUP):
            row = r * NUM_GROUPS + group_idx
            global_topk_row = n_block * self.tile_n + row
            row_is_active = row < num_valid_rows or all_rows_active
            token_idx = Int32(-1)
            if row_is_active:
                token_idx = mTopkIdxs_cur[global_topk_row]
            if cutlass.const_expr(self.conflict_rank):
                if idx_in_group == Int32(0):
                    sRank[row, rank_stage, 1] = token_idx
            row_is_valid = row_is_active and token_idx >= 0 and token_idx < mKV_cur.shape[0]
            valid_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(row_is_valid))
            self._copy_row(
                mKV_cur,
                token_idx,
                row_is_valid,
                sKV_stage,
                row,
                idx_in_group,
                async_copy_atom,
                async_thr_copy,
            )

            if wg_tidx % 32 == 0:
                valid_nibble = (valid_bits & cutlass.Uint32(1)) | ((valid_bits >> 7) & cutlass.Uint32(2))
                valid_nibble = valid_nibble | ((valid_bits >> 14) & cutlass.Uint32(4))
                valid_nibble = valid_nibble | ((valid_bits >> 21) & cutlass.Uint32(8))
                sValid_stage[wg_tidx // 32, r] = cutlass.Uint8(valid_nibble)
        if cutlass.const_expr(self.conflict_rank):
            # Coalesced 64-thread load of precomputed rank codes runs while cp.async KV copies are in flight.
            if wg_tidx < self.tile_n:
                row_is_active = wg_tidx < num_valid_rows or all_rows_active
                code = Int32(0)
                if row_is_active:
                    slot = n_block * self.tile_n + wg_tidx
                    if const_expr(inline_rank_metadata is None):
                        q_code = cute.arch.load(mRankCodes_row_ptr + slot, Int32)
                    else:
                        accum, waves, padded_kv = inline_rank_metadata
                        q_code = Int32(0) if const_expr(self.qhead_tiles == 1) else Int32(-1)
                        kv_row = mTopkIdxs_cur[slot]
                        if kv_row >= Int32(0) and kv_row < mKV_cur.shape[0]:
                            tail = _rank_tail_ptr(accum[None, kv_row % _RANK_BITMAP_WORDS, batch_idx], padded_kv, self.padded_head_dim)
                            q_code, _, _ = _query_rank_code(
                                tail,
                                mTopkIdxs_cur,
                                slot,
                                kv_row,
                                query_idx // self.q_wave_ctas,
                                query_idx % self.q_wave_ctas,
                                waves,
                                padded_kv,
                                self.qhead_tiles,
                                self.first_writer_stores,
                            )
                    if cutlass.const_expr(self.qhead_tiles == 1):
                        code = q_code
                    elif q_code >= Int32(0):
                        q_chain = q_code >> Int32(5)
                        continues = (q_code >> Int32(4)) & Int32(1)
                        store_h0 = (q_code >> _RANK_STORE_BIT) & Int32(1)
                        plane = (q_code >> Int32(1)) & (SM90_CONFLICT_RANK_PLANES - 1)
                        has_next_q = q_code & Int32(1)
                        chain = q_chain * Int32(self.qhead_tiles) + head_idx
                        has_succ = Int32(1) if head_idx + Int32(1) < Int32(self.qhead_tiles) else has_next_q
                        has_succ = has_succ & (Int32(1) ^ continues)
                        store_bit = store_h0 if head_idx == Int32(0) else Int32(0)
                        code = (chain << _RANK_CHAIN_SHIFT) | (store_bit << _RANK_STORE_BIT) | (plane << Int32(1)) | has_succ
                sRank[wg_tidx, rank_stage, 0] = code

    @cute.jit
    def _wg0_one_n_block(
        self,
        n_block: Int32,
        gather_kv_fn: Callable,
        sValid: cute.Tensor,  # four packed row-validity words
        mma_qkv_fn: Callable,
        mma_dov_fn: Callable,
        mma_dsk_fn_0: Callable,  # G4_half_0: dQ[0:128] RS GEMM
        mma_dsk_fn_1: Callable,  # G4_half_1: dQ[128:256] RS GEMM
        tLSErLSE: cute.Tensor,
        tLSErdPsum: cute.Tensor,
        tPsP: cute.Tensor,
        tdSsdS: cute.Tensor,
        tScS_mn: cute.Tensor,
        smem_thr_copy_PdS: cute.TiledCopy,
        softmax_scale_log2: Float32,
        softmax_scale: Float32,
        mCliTarget: Optional[cute.Tensor],
        cli_target_head_count: Int32,
        batch_idx: Int32,
        seq_idx: Int32,
        topK: Int32,
        sCliTarget: Optional[cute.Tensor],
        dQ_accumulate: Boolean = False,
        num_valid_rows: Int32 = 64,
        gather: cutlass.Constexpr[bool] = True,
    ):
        """Gather if needed, wait for KV, then compute P/dS and WG0's dQ slices."""
        kv_stage = None if const_expr(self.KV_stage == 1) else (n_block % self.KV_stage)
        sValid_stage = sValid if const_expr(self.KV_stage == 1) else sValid[None, None, kv_stage]

        if const_expr(self.KV_stage == 1):
            if dQ_accumulate:
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.KV_empty),
                    number_of_threads=self.num_mma_threads,  # 256 = WG0(128) + WG1(128)
                )

            if const_expr(gather):
                # cp.async scatter-gather KV → sKV (all 128 WG0 threads)
                gather_kv_fn(n_block, num_valid_rows=num_valid_rows, all_rows_active=dQ_accumulate)

            cute.arch.cp_async_commit_group()

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(
            barrier_id=int(NamedBarrierBwd.WG0_producer_sync),
            number_of_threads=self.num_threads_per_warp_group,
        )

        smem_idx_PdS = 0

        # (1) GEMM1: S = Q @ KV^T
        acc_S = mma_qkv_fn(B_idx=kv_stage, wg_wait=-1)

        # (2) GEMM2: dP = dO @ KV^T
        acc_dP = mma_dov_fn(B_idx=kv_stage, wg_wait=1)

        # (3) Softmax: P = exp2(S * scale_log2 - LSE)
        #
        # Padded columns are zero-filled in sKV, so their score is 0 rather
        # than -inf. Force those lanes to probability zero.
        # Tail columns and every index outside the logical KV extent are
        # invalid in both compact and non-compact modes.
        acc_S_mn = make_acc_tensor_mn_view(acc_S, transpose=self.SdP_swapAB)
        COL = const_expr(1 if not self.SdP_swapAB else 0)
        for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
            for c in cutlass.range(cute.size(acc_S_mn, mode=[1]), unroll_full=True):
                col = tScS_mn[r, c][COL]
                row_is_valid = self._topk_row_is_valid(sValid_stage, col)
                p = cute.math.exp2(acc_S_mn[r, c] * softmax_scale_log2 - tLSErLSE[r], fastmath=True)
                acc_S_mn[r, c] = self._select_valid_probability(p, row_is_valid)

        if const_expr(mCliTarget is not None):
            # WGMMA's native C fragment has heads on M and Top-K slots on N.
            # A fixed N column spans stride-4 lanes within each warp, then
            # all four WG0 warps. Transposing the register view alone does
            # not change that thread ownership. Each warp writes a distinct
            # partial; one thread then combines them in a fixed order.
            tidx = cute.arch.thread_idx()[0] % self.num_threads_per_warp_group
            lane = tidx % 32
            warp = tidx // 32
            for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                partial = Float32(0.0)
                for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                    partial = partial + acc_S_mn[r, c]
                partial = partial + cute.arch.shuffle_sync_bfly(partial, offset=4)
                partial = partial + cute.arch.shuffle_sync_bfly(partial, offset=8)
                partial = partial + cute.arch.shuffle_sync_bfly(partial, offset=16)
                col = tScS_mn[0, c][COL]
                if lane < 4:
                    sCliTarget[warp, col] = partial
            cute.arch.barrier(
                barrier_id=int(NamedBarrierBwd.WG0_producer_sync),
                number_of_threads=self.num_threads_per_warp_group,
            )
            if tidx < self.tile_n:
                total = Float32(0.0)
                for w in cutlass.range_constexpr(4):
                    total = total + sCliTarget[w, tidx]
                pos = n_block * self.tile_n + tidx
                if pos < topK:
                    mCliTarget[batch_idx, seq_idx, pos] = total / Float32(cli_target_head_count)
            # No warp may overwrite the partials for the next tile before
            # the output threads have read the current tile's four values.
            cute.arch.barrier(
                barrier_id=int(NamedBarrierBwd.WG0_producer_sync),
                number_of_threads=self.num_threads_per_warp_group,
            )

        # Convert P f32 -> bf16
        tdKVrP = cvt_f16(make_acc_tensor_frgA_view(acc_S), self.dtype)

        # R2S P -> sP, then arrive(sP_ready) to notify WG1
        # Wait for sP consumed from previous iteration (PdS_stage==1)
        if dQ_accumulate:
            cute.arch.barrier(
                barrier_id=int(NamedBarrierBwd.sP_consumed),
                number_of_threads=self.num_mma_threads,
            )
        tPrP = smem_thr_copy_PdS.retile(tdKVrP)
        cute.copy(smem_thr_copy_PdS, tPrP, tPsP[None, None, None, smem_idx_PdS])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier_arrive(
            barrier_id=int(NamedBarrierBwd.sP_ready),
            number_of_threads=self.num_mma_threads,
        )

        # (5) dSoftmax: dS = P * (dP - dPsum)
        warpgroup.wait_group(0)  # GEMM2 done
        acc_dP_mn = make_acc_tensor_mn_view(acc_dP, transpose=self.SdP_swapAB)
        for r in cutlass.range_constexpr(cute.size(acc_dP_mn, mode=[0])):
            for c in cutlass.range(cute.size(acc_dP_mn, mode=[1]), unroll_full=True):
                acc_dP_mn[r, c] = acc_S_mn[r, c] * (acc_dP_mn[r, c] - tLSErdPsum[r]) * softmax_scale

        # Scale dS in f32 before the single conversion required by the 16-bit MMA operands.
        tdKVrdS_scaled = cvt_f16(make_acc_tensor_frgA_view(acc_dP), self.dtype)

        if const_expr(not self.dQ_swapAB):
            # (6) Prepare register A operand for GEMM4 RS GEMMs
            tdQrdS_scaled = cute.make_tensor(
                tdKVrdS_scaled.iterator,
                convert_layout_acc_frgA(acc_dP.layout),
            )

            # (6.5) G4_half_0: dQ[0:128] += dS_scaled(reg) @ sKVt_q0 (RS, immediate)
            # Fire before storing dS to shared mem — dS_scaled is still in registers, TC reads at issue time.
            mma_dsk_fn_0(tCrA=tdQrdS_scaled, B_idx=None, zero_init=not dQ_accumulate, wg_wait=-1)

            # (7) R2S dS_scaled -> sdS (after G4_half_0 issued, regs still valid)
            # Wait for sdS consumed from previous iteration (PdS_stage==1)
            if dQ_accumulate:
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.sdS_consumed),
                    number_of_threads=self.num_mma_threads,
                )
            tdSrdS = smem_thr_copy_PdS.retile(tdKVrdS_scaled)
            cute.copy(smem_thr_copy_PdS, tdSrdS, tdSsdS[None, None, None, smem_idx_PdS])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier_arrive(
                barrier_id=int(NamedBarrierBwd.sdS_ready),
                number_of_threads=self.num_mma_threads,
            )

            # (8) G4_half_1: dQ[128:256] += dS_scaled(reg) @ sKVt_q1 (RS)
            # Wait for WG1 to signal TC queue has room (after wg_wait(2) on C0)
            cute.arch.barrier(
                barrier_id=int(NamedBarrierBwd.G4_half_ready),
                number_of_threads=self.num_mma_threads,
            )
            mma_dsk_fn_1(tCrA=tdQrdS_scaled, B_idx=None, zero_init=not dQ_accumulate, wg_wait=-1)
        else:
            # (6) R2S dS_scaled -> sdS first so both WG0 and WG1 can run SS GEMM4 (K^T @ dS^T).
            if dQ_accumulate:
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.sdS_consumed),
                    number_of_threads=self.num_mma_threads,
                )
            tdSrdS = smem_thr_copy_PdS.retile(tdKVrdS_scaled)
            cute.copy(smem_thr_copy_PdS, tdSrdS, tdSsdS[None, None, None, smem_idx_PdS])
            cute.arch.fence_view_async_shared()
            cute.arch.barrier_arrive(
                barrier_id=int(NamedBarrierBwd.sdS_ready),
                number_of_threads=self.num_mma_threads,
            )
            # Ensure all 4 WG0 warps' sdS stores are visible before WG0's SS GEMM4 reads sdS.
            cute.arch.barrier(
                barrier_id=int(NamedBarrierBwd.WG0_producer_sync),
                number_of_threads=self.num_threads_per_warp_group,
            )

            # (7) G4_half_0: dQ[0:128]^T += sKVt_q0 @ sdS^T (SS)
            mma_dsk_fn_0(A_idx=smem_idx_PdS, B_idx=kv_stage, zero_init=not dQ_accumulate, wg_wait=-1)

            if const_expr(self.KV_stage == 2):
                # Prefetch n_block - 1 into the alternate sKV stage while G4_half_0 runs
                # and WG0 waits for G4_half_ready. For dQ_accumulate=True, barrier(sdS_consumed)
                # above already guarantees WG1 finished G4_half_3 on stage (n_block + 1) % 2 ==
                # (n_block - 1) % 2, and WG0 finished its own reads at wait_group(0) of n_block + 1.
                if n_block > Int32(0):
                    gather_kv_fn(n_block - Int32(1), num_valid_rows=self.tile_n, all_rows_active=Boolean(True))
                    cute.arch.cp_async_commit_group()

            # (8) G4_half_1: dQ[128:256]^T += sKVt_q1 @ sdS^T (SS)
            cute.arch.barrier(
                barrier_id=int(NamedBarrierBwd.G4_half_ready),
                number_of_threads=self.num_mma_threads,
            )
            mma_dsk_fn_1(A_idx=smem_idx_PdS, B_idx=kv_stage, zero_init=not dQ_accumulate, wg_wait=-1)

        # (9) Wait G4_half_0 + G4_half_1 done. WG0's KV usage is complete.
        # WG0 does NOT explicitly arrive KV_empty — the next iteration's
        # barrier_sync(KV_empty, 256) at the top serves as WG0's arrive + wait.
        warpgroup.wait_group(0)  # GEMM2 done

    @cute.jit
    def mma_wg1(
        self,
        tiled_mma_dKV: cute.TiledMma,
        tiled_mma_dQ_wg1: cute.TiledMma,
        tiled_mma_dQ_wg1_192: cute.TiledMma,
        mdQ: cute.Tensor,
        mdQ_64: cute.Tensor,
        mdKVaccum: cute.Tensor,
        sQ: cute.Tensor,
        sKV: cute.Tensor,
        sRank: cute.Tensor,
        sdO: cute.Tensor,
        sP: cute.Tensor,
        sdS: cute.Tensor,
        sKV_q2: cute.Tensor,  # GEMM4 B: sKV[:, 256:384] (128-col)
        sKV_q3_192: cute.Tensor,  # GEMM4 B: sKV[:, 384:576] (192-col for d=576, 128-col for d=512)
        sQ_half: cute.Tensor,  # epilogue TMA: (tile_m, 256) — cols [256:512]
        sQ_64_epi: cute.Tensor,  # epilogue TMA tail: (tile_m, 64) — cols [512:576]
        sQ_192_epi: cute.Tensor,  # epilogue R2S: (tile_m, 192) — cols [384:576]
        sQ_q0: cute.Tensor,  # epilogue R2S: sQ[:, 256:384] (128-col)
        sQ_q1: cute.Tensor,  # epilogue R2S: sQ[:, 384:512] (128-col)
        sQ_64_layout: cute.ComposedLayout,
        sdO_chunk_layout: cute.ComposedLayout,
        sQ_chunk_layout: cute.ComposedLayout,
        r2s_tiled_copy_dKVatomic: cute.TiledCopy,
        tma_atom_dQ: cute.CopyAtom,
        tma_atom_dQ_64: cute.CopyAtom,
        mTopkLength: cute.Tensor,  # (batch, seqlen_q) int32, per-q valid KV count
        mTopkIdxs: cute.Tensor,  # (batch, seqlen_q, topk_max) int32 for scatter
        max_seqlen_kv: Int32,
        tidx: Int32,
        q_offset: Int32,
        head_offset: Int32,
        relay_rank_offset: Int32,
        num_waves: Int32,
        padded_seqlen_kv: Int32,
        TileSchedulerCls: Callable,
    ):
        """WG1 mainloop: 9-chunk dKV pipeline + 2 G4_half (dQ) + AtomicAdd scatter."""
        wg_tidx = tidx % self.num_threads_per_warp_group  # 0..127

        # --- dKV GEMM A-operand partitions (same for all chunks) ---
        wg_mma_dKV = tiled_mma_dKV.get_slice(wg_tidx)
        # GEMM3 A: P^T (MN-major transpose view)
        sPt = transpose_view(sP)
        tdKVrPt, _ = mma_partition_fragment_AB(wg_mma_dKV, sPt, None, self.dKV_swapAB)
        # GEMM5 A: dS^T (MN-major transpose view)
        sdSt = transpose_view(sdS)
        tdKVrdSt, _ = mma_partition_fragment_AB(wg_mma_dKV, sdSt, None, self.dKV_swapAB)

        # 2-stage acc_dKV — two fragments alternating s0(even)/s1(odd)
        # to overlap AtomicAdd latency with TC computation via wg_wait(2).
        dKV_chunk_shape = (self.tile_n, self.hdim_chunk)
        acc_dKV_part_shape = tiled_mma_dKV.partition_shape_C(dKV_chunk_shape if not self.dKV_swapAB else dKV_chunk_shape[::-1])
        acc_dKV_s0 = cute.make_rmem_tensor(acc_dKV_part_shape, Float32)
        acc_dKV_s1 = cute.make_rmem_tensor(acc_dKV_part_shape, Float32)

        # --- dQ GEMM4_WG1 partitions: G4_half_2 (128-col) + G4_half_3 (192 or 128-col) ---
        wg_mma_dQ = tiled_mma_dQ_wg1.get_slice(wg_tidx)
        wg_mma_dQ_192 = tiled_mma_dQ_wg1_192.get_slice(wg_tidx)
        sKVt_q2 = transpose_view(sKV_q2)
        sKVt_q3_192 = transpose_view(sKV_q3_192)
        tdQrsdS, tdQrKVt_q2 = mma_partition_fragment_AB(wg_mma_dQ, sdS, sKVt_q2, self.dQ_swapAB)
        # G4_half_3: partition with 192-col tiled_mma (or 128-col for d=512, same layout)
        tdQrsdS_192, tdQrKVt_q3_192 = mma_partition_fragment_AB(wg_mma_dQ_192, sdS, sKVt_q3_192, self.dQ_swapAB)

        dQ_shape_quarter = (self.tile_m, self.hdim_chunk_dq) if const_expr(not self.dQ_swapAB) else (self.hdim_chunk_dq, self.tile_m)
        acc_dQ_2 = cute.make_rmem_tensor(
            tiled_mma_dQ_wg1.partition_shape_C(dQ_shape_quarter),
            Float32,
        )
        dQ_shape_wg1_1 = (self.tile_m, self.hdim_chunk_dq_wg1_1) if const_expr(not self.dQ_swapAB) else (self.hdim_chunk_dq_wg1_1, self.tile_m)
        acc_dQ_3 = cute.make_rmem_tensor(
            tiled_mma_dQ_wg1_192.partition_shape_C(dQ_shape_wg1_1),
            Float32,
        )

        mma_dQ_wg1_fn_2 = partial(
            gemm_w_idx,
            tiled_mma_dQ_wg1,
            acc_dQ_2,
            tdQrsdS,
            tdQrKVt_q2,
            swap_AB=self.dQ_swapAB,
        )
        mma_dQ_wg1_fn_3 = partial(
            gemm_w_idx,
            tiled_mma_dQ_wg1_192,
            acc_dQ_3,
            tdQrsdS_192,
            tdQrKVt_q3_192,
            swap_AB=self.dQ_swapAB,
        )

        # --- Scatter AtomicAdd setup ---
        thr_mma_dKV = tiled_mma_dKV.get_slice(wg_tidx)

        # Base pointers for chunk views (ptr offset pattern)
        chunk_elems = self.tile_m * self.hdim_chunk

        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, _ = work_tile.tile_idx
            if cutlass.const_expr(self.deterministic):
                if cutlass.const_expr(self.conflict_rank):
                    m_block = q_offset + relay_rank_offset + m_block
                else:
                    logical_group_idx = m_block // self.physical_relay_cluster_size
                    physical_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                    m_block = q_offset + logical_group_idx * self.relay_cluster_size + relay_rank_offset + physical_rank
                head_idx += head_offset
            head_idx_kv = head_idx // self.qhead_tiles

            seq_idx = m_block

            if const_expr(self.have_topk_length):
                topK = mTopkLength[batch_idx, seq_idx]
            else:
                topK = self.max_topk
            if topK > Int32(self.max_topk):
                topK = Int32(self.max_topk)
            if topK < Int32(0):
                topK = Int32(0)
            n_block_max = (topK + self.tile_n - 1) // self.tile_n

            # scatter AtomicAdd — flat gmem dKVaccum for per-row addressing
            accumulator_idx = (
                Int32(0)
                if cutlass.const_expr(self.conflict_rank)
                else (m_block % self.q_wave_ctas) // self.relay_cluster_size if cutlass.const_expr(self.deterministic) else head_idx_kv
            )
            mdKVaccum_cur = mdKVaccum[None, accumulator_idx, batch_idx]
            mTopkIdxs_cur = mTopkIdxs[batch_idx, seq_idx, None]

            n_block = n_block_max - 1
            first_iter = True
            while n_block >= 0:
                smem_idx_PdS = 0  # PdS_stage=1

                if cutlass.const_expr(self.deterministic and not self.conflict_rank):
                    self.acquire_dkv_relay(
                        mdKVaccum,
                        mTopkIdxs_cur,
                        n_block,
                        topK,
                        max_seqlen_kv,
                        m_block,
                        head_idx,
                        batch_idx,
                        wg_tidx,
                        sRank,
                        num_waves,
                        padded_seqlen_kv,
                    )

                # ===== 9-chunk 2-stage dKV pipeline (hdim_chunk=64, 576-dim) =====
                # c0-c7: GEMM3(P^T@dO) + GEMM5(dS^T@Q), dO has 8 chunks (512/64)
                # c8: GEMM5 only (dS^T@Q[512:576]), no GEMM3 (dO only 512 dim)
                # Pipeline: C0(s0) → [sdS_ready] → C0(s0) → C1(s1) → wg_wait(2) →
                # arrive(G4_half_ready) → AtomicAdd(C0) → C2(s0) → wg_wait(2) →
                # G4_half_2 → AtomicAdd(C1) → C3(s1) → wg_wait(2) → G4_half_3 →
                # AtomicAdd(C2) → C4(s0) → wg_wait(2) → KV_empty → AtomicAdd(C3) →
                # C5(s1) → wg_wait(2) → AtomicAdd(C4) → C6(s0) → wg_wait(2) →
                # AtomicAdd(C5) → C7(s1) → wg_wait(2) → AtomicAdd(C6) →
                # C8(s0, GEMM5 only) → wg_wait(1) → sP_consumed → AtomicAdd(C7) →
                # wg_wait(0) → sdS_consumed → AtomicAdd(C8)
                # --- Wait sP_ready ---
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.sP_ready),
                    number_of_threads=self.num_mma_threads,
                )

                # --- c0 (stage 0): dKV_s0 = P^T @ dO[0:64] + dS^T @ Q[0:64] ---
                sdO_c0 = cute.make_tensor(sdO.iterator + 0 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c0 = cute.make_tensor(sQ.iterator + 0 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c0 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c0), self.dKV_swapAB)
                _, tdKVrQt_c0 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c0), self.dKV_swapAB)

                # GEMM3_c0: sP already ready
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrPt, tdKVrdOt_c0, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # GEMM5_c0: wait sdS_ready
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwd.sdS_ready),
                    number_of_threads=self.num_mma_threads,
                )
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrdSt, tdKVrQt_c0, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- c1 (stage 1): dKV_s1 = P^T @ dO[64:128] + dS^T @ Q[64:128] ---
                sdO_c1 = cute.make_tensor(sdO.iterator + 1 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c1 = cute.make_tensor(sQ.iterator + 1 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c1 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c1), self.dKV_swapAB)
                _, tdKVrQt_c1 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c1), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrPt, tdKVrdOt_c1, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrdSt, tdKVrQt_c1, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c0 done (G3_C0 + G5_C0 consumed, C1 pending) ---
                warpgroup.wait_group(2)

                # Signal WG0 that TC queue has room for G4_half_1
                cute.arch.barrier_arrive(
                    barrier_id=int(NamedBarrierBwd.G4_half_ready),
                    number_of_threads=self.num_mma_threads,
                )

                # The block's sRank stage was written by WG0 before sP_ready. Waiting here overlaps the c0/c1 GEMMs.
                if cutlass.const_expr(self.conflict_rank):
                    self.acquire_dkv_relay(
                        mdKVaccum,
                        mTopkIdxs_cur,
                        n_block,
                        topK,
                        max_seqlen_kv,
                        m_block,
                        head_idx,
                        batch_idx,
                        wg_tidx,
                        sRank,
                        num_waves,
                        padded_seqlen_kv,
                    )

                # AtomicAdd C0 (s0)
                self.scatter_dkv_atomic(
                    acc_dKV_s0,
                    0,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                # --- c2 (stage 0, reuse s0): P^T @ dO[128:192] + dS^T @ Q[128:192] ---
                sdO_c2 = cute.make_tensor(sdO.iterator + 2 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c2 = cute.make_tensor(sQ.iterator + 2 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c2 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c2), self.dKV_swapAB)
                _, tdKVrQt_c2 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c2), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrPt, tdKVrdOt_c2, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrdSt, tdKVrQt_c2, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c1 done ---
                warpgroup.wait_group(2)

                # G4_half_2: dQ[320:448] += sdS @ sKVt_q2 (SS, fills TC gap)
                kv_stage = None if const_expr(self.KV_stage == 1) else (n_block % self.KV_stage)
                mma_dQ_wg1_fn_2(
                    A_idx=smem_idx_PdS,
                    B_idx=kv_stage,
                    zero_init=first_iter,
                    wg_wait=-1,
                )

                # AtomicAdd C1 (s1)
                self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 1)
                self.scatter_dkv_atomic(
                    acc_dKV_s1,
                    1,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                # --- c3 (stage 1, reuse s1): P^T @ dO[192:256] + dS^T @ Q[192:256] ---
                sdO_c3 = cute.make_tensor(sdO.iterator + 3 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c3 = cute.make_tensor(sQ.iterator + 3 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c3 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c3), self.dKV_swapAB)
                _, tdKVrQt_c3 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c3), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrPt, tdKVrdOt_c3, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrdSt, tdKVrQt_c3, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c2 + G4_half_2 done ---
                warpgroup.wait_group(2)

                # G4_half_3: dQ[384:576] += sdS @ sKVt_q3_192 (SS, 192-col for d=576)
                mma_dQ_wg1_fn_3(
                    A_idx=smem_idx_PdS,
                    B_idx=kv_stage,
                    zero_init=first_iter,
                    wg_wait=-1,
                )

                # AtomicAdd C2 (s0)
                self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 2)
                self.scatter_dkv_atomic(
                    acc_dKV_s0,
                    2,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                # --- c4 (stage 0, reuse s0): P^T @ dO[256:320] + dS^T @ Q[256:320] ---
                sdO_c4 = cute.make_tensor(sdO.iterator + 4 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c4 = cute.make_tensor(sQ.iterator + 4 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c4 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c4), self.dKV_swapAB)
                _, tdKVrQt_c4 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c4), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrPt, tdKVrdOt_c4, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrdSt, tdKVrQt_c4, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c3 + G4_half_3 done ---
                warpgroup.wait_group(2)

                # WG1 done reading sKV (G4_half_3 was last sKV user) — arrive KV_empty.
                # For KV_stage=2, WG0's barrier(sdS_consumed) orders reuse of the alternate sKV stage.
                if const_expr(self.KV_stage == 1):
                    cute.arch.barrier_arrive(
                        barrier_id=int(NamedBarrierBwd.KV_empty),
                        number_of_threads=self.num_mma_threads,  # 256
                    )

                # AtomicAdd C3 (s1)
                self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 3)
                self.scatter_dkv_atomic(
                    acc_dKV_s1,
                    3,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                # --- c5 (stage 1, reuse s1): P^T @ dO[320:384] + dS^T @ Q[320:384] ---
                sdO_c5 = cute.make_tensor(sdO.iterator + 5 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c5 = cute.make_tensor(sQ.iterator + 5 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c5 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c5), self.dKV_swapAB)
                _, tdKVrQt_c5 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c5), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrPt, tdKVrdOt_c5, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrdSt, tdKVrQt_c5, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c4 done ---
                warpgroup.wait_group(2)

                # AtomicAdd C4 (s0)
                self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 4)
                self.scatter_dkv_atomic(
                    acc_dKV_s0,
                    4,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                # --- c6 (stage 0, reuse s0): P^T @ dO[384:448] + dS^T @ Q[384:448] ---
                sdO_c6 = cute.make_tensor(sdO.iterator + 6 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c6 = cute.make_tensor(sQ.iterator + 6 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c6 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c6), self.dKV_swapAB)
                _, tdKVrQt_c6 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c6), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrPt, tdKVrdOt_c6, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrdSt, tdKVrQt_c6, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c5 done ---
                warpgroup.wait_group(2)

                # AtomicAdd C5 (s1)
                self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 5)
                self.scatter_dkv_atomic(
                    acc_dKV_s1,
                    5,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                # --- c7 (stage 1, reuse s1): P^T @ dO[448:512] + dS^T @ Q[448:512] ---
                sdO_c7 = cute.make_tensor(sdO.iterator + 7 * chunk_elems, sdO_chunk_layout.outer)
                sQ_c7 = cute.make_tensor(sQ.iterator + 7 * chunk_elems, sQ_chunk_layout.outer)
                _, tdKVrdOt_c7 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sdO_c7), self.dKV_swapAB)
                _, tdKVrQt_c7 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c7), self.dKV_swapAB)

                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrPt, tdKVrdOt_c7, A_idx=smem_idx_PdS, zero_init=True, wg_wait=-1, swap_AB=self.dKV_swapAB)
                gemm_w_idx(tiled_mma_dKV, acc_dKV_s1, tdKVrdSt, tdKVrQt_c7, A_idx=smem_idx_PdS, zero_init=False, wg_wait=-1, swap_AB=self.dKV_swapAB)

                # --- wg_wait(2): c6 done ---
                warpgroup.wait_group(2)

                # AtomicAdd C6 (s0)
                self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 6)
                self.scatter_dkv_atomic(
                    acc_dKV_s0,
                    6,
                    mTopkIdxs_cur,
                    mdKVaccum_cur,
                    mdKVaccum,
                    sRank,
                    batch_idx,
                    n_block,
                    topK,
                    max_seqlen_kv,
                    thr_mma_dKV,
                    tidx,
                )

                if const_expr(not self.same_hdim_kv):
                    # --- d=576: c8 (stage 0, reuse s0): GEMM5 only — dS^T @ Q[512:576] ---
                    sQ_c8 = cute.make_tensor(sQ.iterator + 8 * chunk_elems, sQ_chunk_layout.outer)
                    _, tdKVrQt_c8 = mma_partition_fragment_AB(wg_mma_dKV, None, transpose_view(sQ_c8), self.dKV_swapAB)

                    # Wait for c7 (2 groups) while keeping c8 (1 group) in flight during scatter(c7).
                    gemm_w_idx(tiled_mma_dKV, acc_dKV_s0, tdKVrdSt, tdKVrQt_c8, A_idx=smem_idx_PdS, zero_init=True, wg_wait=1, swap_AB=self.dKV_swapAB)

                    # Release sP early (c8 only reads sdS and sQ).
                    cute.arch.barrier_arrive(
                        barrier_id=int(NamedBarrierBwd.sP_consumed),
                        number_of_threads=self.num_mma_threads,
                    )

                    # AtomicAdd C7 (s1) overlapped with c8 WGMMA
                    self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 7)
                    self.scatter_dkv_atomic(
                        acc_dKV_s1,
                        7,
                        mTopkIdxs_cur,
                        mdKVaccum_cur,
                        mdKVaccum,
                        sRank,
                        batch_idx,
                        n_block,
                        topK,
                        max_seqlen_kv,
                        thr_mma_dKV,
                        tidx,
                    )

                    # Drain c8 and release sdS before AtomicAdd C8 (s0)
                    warpgroup.wait_group(0)
                    cute.arch.barrier_arrive(
                        barrier_id=int(NamedBarrierBwd.sdS_consumed),
                        number_of_threads=self.num_mma_threads,
                    )
                    self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 8)
                    self.scatter_dkv_atomic(
                        acc_dKV_s0,
                        8,
                        mTopkIdxs_cur,
                        mdKVaccum_cur,
                        mdKVaccum,
                        sRank,
                        batch_idx,
                        n_block,
                        topK,
                        max_seqlen_kv,
                        thr_mma_dKV,
                        tidx,
                    )
                else:
                    # --- d=512: original c7 drain (no c8) ---
                    warpgroup.wait_group(0)

                    # Release sP/sdS
                    cute.arch.barrier_arrive(
                        barrier_id=int(NamedBarrierBwd.sP_consumed),
                        number_of_threads=self.num_mma_threads,
                    )
                    cute.arch.barrier_arrive(
                        barrier_id=int(NamedBarrierBwd.sdS_consumed),
                        number_of_threads=self.num_mma_threads,
                    )

                    # AtomicAdd C7 (s1)
                    self._rank_phase_boundary(mdKVaccum, n_block, batch_idx, wg_tidx, sRank, num_waves, padded_seqlen_kv, 7)
                    self.scatter_dkv_atomic(
                        acc_dKV_s1,
                        7,
                        mTopkIdxs_cur,
                        mdKVaccum_cur,
                        mdKVaccum,
                        sRank,
                        batch_idx,
                        n_block,
                        topK,
                        max_seqlen_kv,
                        thr_mma_dKV,
                        tidx,
                    )

                if cutlass.const_expr(self.deterministic):
                    # At block end the release fence overlaps WG1's wait for the next block's sP_ready.
                    self.release_dkv_relay(
                        mdKVaccum,
                        mTopkIdxs_cur,
                        n_block,
                        topK,
                        max_seqlen_kv,
                        m_block,
                        head_idx,
                        batch_idx,
                        wg_tidx,
                        sRank,
                        num_waves,
                        padded_seqlen_kv,
                    )

                n_block -= 1
                first_iter = False

            # Empty top-k skipped the G4_half zero_init=first_iter pass.
            if topK <= 0:
                acc_dQ_2.fill(0.0)
                acc_dQ_3.fill(0.0)

            # epilogue: write dQ[256:tile_hdim] to gmem
            # WG1 writes dQ[256:tile_hdim]: 128+128 for d=512, 128+192 for d=576
            self.epilogue_dQ_wg1(
                acc_dQ_2,
                acc_dQ_3,
                mdQ,
                mdQ_64,
                sQ_half,
                sQ_64_epi,
                sQ_q0,
                sQ_192_epi,
                tma_atom_dQ,
                tma_atom_dQ_64,
                tiled_mma_dQ_wg1,
                tiled_mma_dQ_wg1_192,
                wg_tidx,
                m_block,
                head_idx,
                batch_idx,
            )

            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()

    @cute.jit
    def epilogue_dQ_wg1(
        self,
        acc_dQ_2: cute.Tensor,  # (tile_m, 128) accumulator
        acc_dQ_3: cute.Tensor,  # (tile_m, hdim_chunk_dq_wg1_1) accumulator (128 or 192)
        mdQ: cute.Tensor,
        mdQ_64: cute.Tensor,
        sQ_half: cute.Tensor,  # (tile_m, 256) for TMA S2G — cols [256:512]
        sQ_64_epi: cute.Tensor,  # (tile_m, 64) for tail TMA — cols [512:576]
        sQ_q2: cute.Tensor,  # (tile_m, 128) R2S target — cols [256:384]
        sQ_192_epi: cute.Tensor,  # (tile_m, wg1_1) R2S target — cols [384:512] or [384:576]
        tma_atom_dQ: cute.CopyAtom,
        tma_atom_dQ_64: cute.CopyAtom,
        tiled_mma_dQ_128: cute.TiledMma,
        tiled_mma_dQ_192: cute.TiledMma,
        wg_tidx: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
    ):
        """WG1 epilogue: write dQ[256:tile_hdim] to gmem.
        d=512: 128+128 R2S → 256-col TMA
        d=576: 128+192 R2S → 256-col TMA + 64-col tail TMA
        """
        # R2S acc_dQ_2(128) → sQ_q2 [256:384]
        smem_copy_atom_128 = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=self.dQ_swapAB, num_matrices=4),
            self.dtype,
        )
        smem_thr_copy_128 = cute.make_tiled_copy_C(smem_copy_atom_128, tiled_mma_dQ_128).get_slice(wg_tidx)

        rdQ2 = cute.make_rmem_tensor_like(acc_dQ_2, self.dtype)
        rdQ2.store(acc_dQ_2.load().to(self.dtype))
        taccdQ2rdQ2 = smem_thr_copy_128.retile(rdQ2)
        sdQ2 = sQ_q2 if const_expr(not self.dQ_swapAB) else transpose_view(sQ_q2)
        taccdQ2sdQ2 = smem_thr_copy_128.partition_D(sdQ2)
        cute.copy(smem_copy_atom_128, taccdQ2rdQ2, taccdQ2sdQ2)

        # R2S acc_dQ_3(wg1_1) → sQ_192_epi [384:384+wg1_1]
        smem_copy_atom_192 = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=self.dQ_swapAB, num_matrices=4),
            self.dtype,
        )
        smem_thr_copy_192 = cute.make_tiled_copy_C(smem_copy_atom_192, tiled_mma_dQ_192).get_slice(wg_tidx)

        rdQ3 = cute.make_rmem_tensor_like(acc_dQ_3, self.dtype)
        rdQ3.store(acc_dQ_3.load().to(self.dtype))
        taccdQ3rdQ3 = smem_thr_copy_192.retile(rdQ3)
        sdQ3_192 = sQ_192_epi if const_expr(not self.dQ_swapAB) else transpose_view(sQ_192_epi)
        taccdQ3sdQ3 = smem_thr_copy_192.partition_D(sdQ3_192)
        cute.copy(smem_copy_atom_192, taccdQ3rdQ3, taccdQ3sdQ3)

        # Fence + barrier
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(
            barrier_id=int(NamedBarrierBwd.Epilogue_WG1),
            number_of_threads=self.num_threads_per_warp_group,
        )

        # TMA S2G: sQ_half(256) → gdQ[:, 256:512]
        warp_idx_in_wg = wg_tidx // 32
        if warp_idx_in_wg == 0:
            head_idx_kv = head_idx // self.qhead_tiles
            head_tile = head_idx - head_idx_kv * self.qhead_tiles
            mdQ_cur = mdQ[None, None, head_idx_kv, m_block, batch_idx]
            gdQ_half = cute.local_tile(mdQ_cur, (self.tile_m, 256), (head_tile, 1))  # col_block=1 → offset 256
            with cute.arch.elect_one():
                store_dQ, _, _ = tma_get_copy_fn(tma_atom_dQ, 0, cute.make_layout(1), sQ_half, gdQ_half, single_stage=True)
                store_dQ()
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)

        # Tail TMA: sQ_64_epi(64) → gdQ[:, 512:576] (only for d=576)
        if const_expr(not self.same_hdim_kv):
            if warp_idx_in_wg == 0:
                head_idx_kv = head_idx // self.qhead_tiles
                head_tile = head_idx - head_idx_kv * self.qhead_tiles
                mdQ_64_cur = mdQ_64[None, None, head_idx_kv, m_block, batch_idx]
                gdQ_64 = cute.local_tile(mdQ_64_cur, (self.tile_m, 64), (head_tile, 8))  # col_block=8 → offset 512
                with cute.arch.elect_one():
                    store_dQ_64, _, _ = tma_get_copy_fn(tma_atom_dQ_64, 0, cute.make_layout(1), sQ_64_epi, gdQ_64, single_stage=True)
                    store_dQ_64()
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def epilogue_dQ(
        self,
        acc_dQ_0: cute.Tensor,
        acc_dQ_1: cute.Tensor,
        mdQ: cute.Tensor,
        sQ_half: cute.Tensor,
        sQ_q0: cute.Tensor,
        sQ_q1: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom,
        tiled_mma_dQ: cute.TiledMma,
        wg_tidx: Int32,
        wg_idx: Int32,
        m_block: Int32,
        head_idx: Int32,
        batch_idx: Int32,
    ):
        """Original epilogue for d=512: 2 quarter R2S → 1 TMA S2G (256-col).
        wg_idx: 0 → dQ[0:256], 1 → dQ[256:512]
        """
        smem_copy_atom_dQ = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=self.dQ_swapAB, num_matrices=4),
            self.dtype,
        )
        smem_thr_copy_dQ = cute.make_tiled_copy_C(smem_copy_atom_dQ, tiled_mma_dQ).get_slice(wg_tidx)

        rdQ0 = cute.make_rmem_tensor_like(acc_dQ_0, self.dtype)
        rdQ0.store(acc_dQ_0.load().to(self.dtype))
        taccdQ0rdQ0 = smem_thr_copy_dQ.retile(rdQ0)
        sdQ0 = sQ_q0 if const_expr(not self.dQ_swapAB) else transpose_view(sQ_q0)
        taccdQ0sdQ0 = smem_thr_copy_dQ.partition_D(sdQ0)
        cute.copy(smem_copy_atom_dQ, taccdQ0rdQ0, taccdQ0sdQ0)

        rdQ1 = cute.make_rmem_tensor_like(acc_dQ_1, self.dtype)
        rdQ1.store(acc_dQ_1.load().to(self.dtype))
        taccdQ1rdQ1 = smem_thr_copy_dQ.retile(rdQ1)
        sdQ1 = sQ_q1 if const_expr(not self.dQ_swapAB) else transpose_view(sQ_q1)
        taccdQ1sdQ1 = smem_thr_copy_dQ.partition_D(sdQ1)
        cute.copy(smem_copy_atom_dQ, taccdQ1rdQ1, taccdQ1sdQ1)

        cute.arch.fence_view_async_shared()
        epilogue_bar_id = int(NamedBarrierBwd.Epilogue_WG0) if wg_idx == 0 else int(NamedBarrierBwd.Epilogue_WG1)
        cute.arch.barrier(
            barrier_id=epilogue_bar_id,
            number_of_threads=self.num_threads_per_warp_group,
        )

        warp_idx_in_wg = wg_tidx // 32
        if warp_idx_in_wg == 0:
            head_idx_kv = head_idx // self.qhead_tiles
            head_tile = head_idx - head_idx_kv * self.qhead_tiles
            mdQ_cur = mdQ[None, None, head_idx_kv, m_block, batch_idx]
            gdQ_half = cute.local_tile(mdQ_cur, (self.tile_m, 256), (head_tile, wg_idx))
            with cute.arch.elect_one():
                store_dQ, _, _ = tma_get_copy_fn(tma_atom_dQ, 0, cute.make_layout(1), sQ_half, gdQ_half, single_stage=True)
                store_dQ()
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)


class _FlashAttentionDSABackwardPostprocessSm90:
    """Reduce the FP32 dKV planes and restore the public column order.

    The SM90 GMMA fragment layout interleaves columns in each plane. The
    reduction stays in FP32 until the final conversion to the requested
    output dtype (FP16, BF16 or FP32).

    Fake-col interleaving within each 16-element N-tile group:
      fake_col = nt*16 + rank*4 + k       (nt: N-tile idx, rank: 0-3, k: 0-3)
      real_col = nt*16 + rank*2 + (k//2)*8 + (k%2)
    """

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        hdim_chunk: int = 128,
        tile_n: int = 64,
        head_dim: int = 512,
        num_threads: int = 128,
        N_hdim_chunks: int = 4,
        num_dkv_shards: int = 1,
        conflict_rank: bool = False,
    ):
        """Configure the fixed-order shard reduction and output conversion.

        With ``conflict_rank``, a row sums only the planes its selectors reached: the others may hold stale data.
        """
        self.dtype = dtype
        self.conflict_rank = conflict_rank
        self.hdim_chunk = hdim_chunk
        self.tile_n = tile_n
        self.head_dim = head_dim
        self.num_threads = num_threads
        self.N_hdim_chunks = N_hdim_chunks
        self.num_dkv_shards = num_dkv_shards
        hdim_multiple_of = 32
        self.head_dim_rounded = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        assert hdim_chunk % 16 == 0, "hdim_chunk must be a multiple of 16"
        assert num_threads == hdim_chunk, "num_threads must equal hdim_chunk so each thread handles one fake-col"
        assert not conflict_rank or head_dim % 64 == 0, "conflict_rank postprocess requires head_dim to be a multiple of 64"

    _CONFLICT_ROWS_PER_BLOCK = 8

    @cute.jit
    def __call__(
        self,
        mdKVaccum: cute.Tensor,
        mdKV: cute.Tensor,
        seqlen_k: cutlass.Int32,
        num_waves: cutlass.Int32,
        padded_seqlen_kv: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """Reduce a full row for records or a tile of one head-dimension chunk for shards."""
        num_head_kv = mdKV.shape[2]
        num_batch = mdKVaccum.shape[0]
        if cutlass.const_expr(self.conflict_rank):
            num_blocks = cute.ceil_div(seqlen_k, self._CONFLICT_ROWS_PER_BLOCK)
            block_dims = [32, self._CONFLICT_ROWS_PER_BLOCK, 1]
            smem_bytes = 0
        else:
            num_blocks = cute.ceil_div(mdKV.shape[1], self.tile_n) * self.N_hdim_chunks
            block_dims = [self.num_threads, 1, 1]
            smem_bytes = self.tile_n * self.hdim_chunk * (self.dtype.width // 8)

        self.kernel(mdKVaccum, mdKV, seqlen_k, num_waves, padded_seqlen_kv).launch(
            grid=[num_blocks, num_head_kv, num_batch],
            block=block_dims,
            smem=smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mdKVaccum: cute.Tensor,
        mdKV: cute.Tensor,
        seqlen_k: cutlass.Int32,
        num_waves: cutlass.Int32,
        padded_seqlen_kv: cutlass.Int32,
    ):
        """Sum relay shards in index order, convert, and store one output tile."""
        tidx, warp_y, _ = cute.arch.thread_idx()
        m_block = cute.arch.block_idx()[0]
        head_idx = cute.arch.block_idx()[1]
        batch_idx = cute.arch.block_idx()[2]

        mdKV_cur = mdKV[batch_idx, None, head_idx, None]

        if cutlass.const_expr(self.conflict_rank):
            # One warp per KV row: outer plane loop issues all 128-col panels of each
            # reached plane concurrently with 128-bit streaming loads for high MLP, then
            # unpermutes each 16-col N-tile via one offset-1 butterfly shuffle and stores
            # 4 contiguous logical cols per lane.
            kv_row = m_block * Int32(self._CONFLICT_ROWS_PER_BLOCK) + warp_y
            if kv_row < seqlen_k:
                tail = _rank_tail_ptr(mdKVaccum[batch_idx, kv_row % _RANK_BITMAP_WORDS, None], padded_seqlen_kv, self.head_dim_rounded)
                planes_reached = Int32(cute.arch.load(_rank_count_ptr(tail, num_waves, kv_row, num_waves, padded_seqlen_kv), Uint32))
                row_base = Int64(kv_row) * Int64(self.head_dim_rounded)
                out_row = mdKV_cur[kv_row, None]
                nt = tidx // Int32(4)
                rank = tidx % Int32(4)
                even = (rank % Int32(2)) == Int32(0)
                real_col_base = nt * Int32(16) + (rank // Int32(2)) * Int32(4) + (rank % Int32(2)) * Int32(8)
                full_panels = self.head_dim // 128
                has_tail_64 = (self.head_dim % 128) == 64
                num_panels = full_panels + (1 if has_tail_64 else 0)
                acc = cute.make_rmem_tensor((num_panels, 4), Float32)
                acc.fill(0.0)
                lane_base = row_base + Int64(tidx * Int32(4))
                for plane in cutlass.range_constexpr(self.num_dkv_shards):
                    if Int32(plane) < planes_reached:
                        plane_ptr = mdKVaccum[batch_idx, plane, None].iterator + lane_base
                        for panel in cutlass.range_constexpr(full_panels):
                            v0, v1, v2, v3 = _load_f32x4(plane_ptr + Int64(panel * 128))
                            acc[panel, 0] = acc[panel, 0] + v0
                            acc[panel, 1] = acc[panel, 1] + v1
                            acc[panel, 2] = acc[panel, 2] + v2
                            acc[panel, 3] = acc[panel, 3] + v3
                        if cutlass.const_expr(has_tail_64):
                            if tidx < Int32(16):
                                v0, v1, v2, v3 = _load_f32x4(plane_ptr + Int64(full_panels * 128))
                                acc[full_panels, 0] = acc[full_panels, 0] + v0
                                acc[full_panels, 1] = acc[full_panels, 1] + v1
                                acc[full_panels, 2] = acc[full_panels, 2] + v2
                                acc[full_panels, 3] = acc[full_panels, 3] + v3
                for panel in cutlass.range_constexpr(full_panels):
                    a0 = acc[panel, 0]
                    a1 = acc[panel, 1]
                    a2 = acc[panel, 2]
                    a3 = acc[panel, 3]
                    s0 = cute.arch.shuffle_sync_bfly(a2 if even else a0, offset=1)
                    s1 = cute.arch.shuffle_sync_bfly(a3 if even else a1, offset=1)
                    quad = cute.make_rmem_tensor((4,), Float32)
                    quad[0] = a0 if even else s0
                    quad[1] = a1 if even else s1
                    quad[2] = s0 if even else a2
                    quad[3] = s1 if even else a3
                    store_dkv_quad(out_row, Int32(panel * 128) + real_col_base, quad)
                if cutlass.const_expr(has_tail_64):
                    a0 = acc[full_panels, 0]
                    a1 = acc[full_panels, 1]
                    a2 = acc[full_panels, 2]
                    a3 = acc[full_panels, 3]
                    s0 = cute.arch.shuffle_sync_bfly(a2 if even else a0, offset=1)
                    s1 = cute.arch.shuffle_sync_bfly(a3 if even else a1, offset=1)
                    if tidx < Int32(16):
                        quad = cute.make_rmem_tensor((4,), Float32)
                        quad[0] = a0 if even else s0
                        quad[1] = a1 if even else s1
                        quad[2] = s0 if even else a2
                        quad[3] = s1 if even else a3
                        store_dkv_quad(out_row, Int32(full_panels * 128) + real_col_base, quad)
        else:
            nt = tidx // 16
            rank = (tidx % 16) // 4
            k = tidx % 4
            real_col = nt * 16 + rank * 2 + (k // 2) * 8 + (k % 2)
            n_block = m_block // self.N_hdim_chunks
            chunk_k = m_block % self.N_hdim_chunks
            layout = cute.make_layout((self.tile_n, self.hdim_chunk), stride=(self.hdim_chunk, 1))
            sdKV = cute.make_tensor(cute.arch.get_dyn_smem(self.dtype), layout)
            self._fake_to_smem(mdKVaccum, sdKV, tidx, real_col, n_block, chunk_k, seqlen_k, batch_idx)
            cute.arch.sync_threads()
            self._smem_to_gmem(sdKV, mdKV_cur, tidx, n_block, chunk_k, seqlen_k)

    @cute.jit
    def _fake_to_smem(
        self,
        mdKVaccum: cute.Tensor,
        sdKV: cute.Tensor,
        fake_col: cutlass.Int32,
        real_col: cutlass.Int32,
        n_block: cutlass.Int32,
        chunk_k: cutlass.Int32,
        seqlen_k: cutlass.Int32,
        batch_idx: cutlass.Int32,
    ):
        """Each thread reduces one interleaved column and stores it in logical order."""
        for row in cutlass.range(self.tile_n, unroll_full=True):
            kv_row = n_block * self.tile_n + row
            if kv_row < seqlen_k:
                fake_addr = cutlass.Int64(kv_row) * self.head_dim_rounded + chunk_k * self.hdim_chunk + fake_col
                val_f32 = Float32(0.0)
                for shard_idx in cutlass.range_constexpr(self.num_dkv_shards):
                    val_f32 += mdKVaccum[batch_idx, shard_idx, fake_addr]
                sdKV[row, real_col] = self.dtype(val_f32)
            else:
                sdKV[row, real_col] = self.dtype(0)

    @cute.jit
    def _smem_to_gmem(
        self,
        sdKV: cute.Tensor,
        mdKV_cur: cute.Tensor,
        tidx: cutlass.Int32,
        n_block: cutlass.Int32,
        chunk_k: cutlass.Int32,
        seqlen_k: cutlass.Int32,
    ):
        """Write adjacent columns of each row to the caller's dKV buffer."""
        ELEMS_PER_THR = const_expr(self.tile_n * self.hdim_chunk // self.num_threads)

        for i in cutlass.range(ELEMS_PER_THR, unroll_full=True):
            flat_idx = tidx + i * self.num_threads
            local_row = flat_idx // self.hdim_chunk
            col = flat_idx % self.hdim_chunk
            kv_row = n_block * self.tile_n + local_row
            if kv_row < seqlen_k:
                val = sdKV[local_row, col]
                mdKV_cur[cutlass.Int64(kv_row), chunk_k * self.hdim_chunk + col] = val

    kernel.set_name_prefix("cudnn")


__all__ = [
    "FlashAttentionDSABackwardSm90",
]
