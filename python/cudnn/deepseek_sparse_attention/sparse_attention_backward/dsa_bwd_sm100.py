# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import math
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator, TmemAllocator

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op

from ._convert_d576 import launch_convert_d576
from ._rank_common_sm100 import (
    RANK_M64_FRESH_FLAG,
    _rank_flag_acquire,
    _rank_flag_release,
    _rank_red_f32x2,
    _rank_red_f32x4,
    _rank_store_f32x2,
    _rank_store_f32x4,
)


@dsl_user_op
def _partial_cta_sync(barrier_id: int, thread_count: int, *, loc=None, ip=None):
    """Synchronize a named-barrier subset without an aligned-CTA promise."""
    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(thread_count).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


class FlashAttentionDSABackwardSm100:
    """SM100 M64 DSA backward pipeline with overridable reduction policy."""

    arch = 100
    num_dkv_shards = 1
    q_wave_ctas = 0
    serialize_head_blocks = False
    initialize_dkv = True
    finalize_dkv = True
    run_sum_odo = True
    run_dsink = True
    run_bwd = True
    reduce_dq = False
    bwd_num_heads = 0
    workspace_num_heads = 0
    paired_q_view = False
    dkv_cluster_shape = (1, 1, 1)
    dkv_relay_cluster_size = 1
    dkv_relay_phases = 1
    rank_shard = False
    rank_bits_in_main = False
    rank_pair_heads = False
    rank_strided = False
    rank_split_slots = False
    # Chain-relay plans (``deterministic_dkv_mode="chain"``) set both: ``rank_chain`` selects the chain
    # relay paths below and ``pipelined_qk`` the MMA schedule that issues the next S = QK^T early.
    rank_chain = False
    pipelined_qk = False

    def __init__(
        self,
        element_dtype: Type[cutlass.Numeric],
        head_dim: int,
        head_dim_v: int,
        block_tile: int,
        max_topk: int = 0,
        pool_size: int = 0,
    ):
        """Configure SM100 backward tiling, warp roles, registers, and TMEM regions."""
        assert pool_size in (0, 4, 16), f"pool_size must be 0, 4 or 16, got {pool_size}"
        self.pool_size = pool_size
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        self.same_hdim_kv = head_dim == head_dim_v
        self.block_tile = block_tile
        self.max_topk = max_topk
        self.QK_mma_tiler = (block_tile, block_tile, head_dim)
        # head_dim_main: 128-aligned portion for the main 4 sub-tiles
        head_dim_main = (head_dim // 128) * 128
        self.head_dim_main = head_dim_main
        self.dOP_mma_tiler = (128, block_tile, block_tile)
        self.dOP_cta_tiler = (head_dim_v, block_tile, block_tile)
        self.dOV_mma_tiler = (block_tile, block_tile, head_dim_v)
        self.KdS_mma_tiler = (128, block_tile, block_tile)
        self.KdS_cta_tiler = (head_dim_main, block_tile, block_tile)
        self.QdS_mma_tiler = (128, block_tile, block_tile)
        self.QdS_cta_tiler = (head_dim_main, block_tile, block_tile)
        self.cluster_shape_mn = (1, 1)

        if element_dtype not in [cutlass.Float16, cutlass.BFloat16]:
            raise ValueError(f"Unsupported element dtype: {element_dtype}")
        self.element_dtype = element_dtype
        # dKV accumulation stays FP32; element_dtype controls element/output
        # storage.
        self.acc_dtype = Float32

        # =============== Sum OdO ================
        self.sum_OdO_max_threads_per_block = 128
        self.sum_OdO_block_q = 40 if max_topk == 1024 else 41
        self.sum_OdO_num_threads_d = 8
        self.sum_OdO_num_threads_q = self.sum_OdO_max_threads_per_block // self.sum_OdO_num_threads_d
        # Every plan sums O.dO over four-element chunks in the same order (chain-relay plans inside their wave
        # setup), so O.dO, and with it dQ, does not depend on the dKV storage a plan selects.
        self.sum_OdO_elem_per_load = 4
        self.dSink_block_q = 256
        self.dSink_num_threads = 32

        # =============== Bwd ====================
        self.load_KV_warp_id = (0, 1, 2, 3)
        self.compute_warp_id = (4, 5, 6, 7)
        self.reduce_warp_id = (8, 9, 10, 11, 12, 13, 14, 15)
        self.mma_warp_id = 16
        self.load_warp_id = 17
        self.empty_warp_id = 18

        self.num_load_KV_warps = 4
        self.num_compute_warps = 4
        self.num_reduce_warps = 8

        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * (self.num_load_KV_warps + self.num_compute_warps + self.num_reduce_warps + 4)

        # self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
        SM100_TMEM_CAPACITY_COLUMNS = 512
        self.num_tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp * (self.num_compute_warps + self.num_reduce_warps + 1),
        )
        self.compute_sync_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=self.num_compute_warps * self.threads_per_warp,
        )
        self.load_sync_barrier = pipeline.NamedBarrier(
            barrier_id=4,
            num_threads=self.threads_per_warp,
        )
        self.load_KV_sync_barrier = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=self.num_load_KV_warps * self.threads_per_warp,
        )
        self.reduce_sync_barrier = pipeline.NamedBarrier(
            barrier_id=6,
            num_threads=self.num_reduce_warps * self.threads_per_warp,
        )
        self.t2r_dKV01_done_barrier = pipeline.NamedBarrier(
            barrier_id=7,
            num_threads=(self.num_reduce_warps + 1) * self.threads_per_warp,
        )
        self.t2r_dKV4_done_barrier = pipeline.NamedBarrier(
            barrier_id=8,
            num_threads=(self.num_reduce_warps + 1) * self.threads_per_warp,
        )
        # TMEM dealloc (compute warp 0) must be ordered after the reduce
        # warps have drained their final dKV T2R reads (the reads that feed
        # store_dKV); deallocating the TMEM columns while those T2R loads
        # are still in flight would race them within the CTA. This is a
        # within-CTA read-before-dealloc ordering. Participants:
        # num_reduce_warps (arrive) + compute warp 0 (arrive_and_wait).
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=9,
            num_threads=(self.num_reduce_warps + 1) * self.threads_per_warp,
        )
        # Orders the reduce warps dKV2/dKV3 T2R reads before the MMA warp
        # overwrites those TMEM columns with the next iteration dKV0/dKV1
        # (dKV2 aliases dKV0, dKV3 aliases dKV1). barrier_id 9 is taken by
        # tmem_dealloc_barrier above, so this uses the next free slot.
        self.t2r_dKV23_done_barrier = pipeline.NamedBarrier(
            barrier_id=10,
            num_threads=(self.num_reduce_warps + 1) * self.threads_per_warp,
        )

        self.tmem_S_offset = 0
        self.tmem_dP_offset = 0
        self.tmem_dKV0_offset = self.tmem_dP_offset + block_tile
        self.tmem_dKV1_offset = self.tmem_dKV0_offset + block_tile
        self.tmem_dKV2_offset = self.tmem_dKV0_offset
        self.tmem_dKV3_offset = self.tmem_dKV1_offset
        self.tmem_dQ0_offset = self.tmem_dKV3_offset + block_tile
        self.tmem_dQ1_offset = self.tmem_dQ0_offset + block_tile
        self.tmem_dQ2_offset = self.tmem_dQ1_offset + block_tile
        self.tmem_dQ3_offset = self.tmem_dQ2_offset + block_tile
        self.tmem_dQ4_offset = self.tmem_dQ3_offset + block_tile
        # The 64-wide D576 tail reuses the S/dP columns after compute has
        # finished the current tile's T2R.  Keeping it disjoint from
        # dKV0/dKV2 removes the two in-tile alias waits; the loop-carried
        # t2r_dKV4_done barrier below orders these columns before S[t+1].
        # With the pipelined QK^T schedule the D576 dKV tail takes the upper 16-lane half of dQ4's columns,
        # so S(t+1) never waits for the tail's T2R.
        self.tmem_dKV4_offset = self.tmem_dQ4_offset + (16 << 16) if self.pipelined_qk else self.tmem_S_offset

        self.dQ4_mma_tiler = (64, block_tile, block_tile)
        self.dKV4_mma_tiler = (64, block_tile, block_tile)

        # CTA register pool: 128*load_KV + 128*compute + 256*reduce + 128*mma = 61440.
        if self.rank_shard:
            # Conflict-rank plans (records and chain relay) shift registers to the compute warps.
            self.num_regs_load_KV = 40
            self.num_regs_compute = 128 if self.same_hdim_kv else 136
            self.num_regs_reduce = 136
            self.num_regs_mma = 40 if self.same_hdim_kv else 32
        else:
            self.num_regs_load_KV = 40 if self.same_hdim_kv else 64
            self.num_regs_compute = 120 if self.same_hdim_kv else 128
            self.num_regs_reduce = 144 if self.same_hdim_kv else 128
            self.num_regs_mma = 32
        self.num_regs_empty = self.num_regs_mma
        self.num_regs_load = self.num_regs_mma

        self.buffer_align_bytes = 1024
        self.non_tma_align_bytes = 128

    def _setup_attributes(self):
        """Set operand pipeline depths and disjoint dQ TMA-store staging slots."""
        self.load_mma_QdO_stage = 1
        self.load_mma_K_stage = 1
        # self.load_mma_dO_stage = 1
        self.load_compute_LSE_stage = 1
        self.load_compute_sum_OdO_stage = 1
        self.load_compute_valid_stage = 1
        self.mma_compute_S_stage = 1
        self.mma_compute_dP_stage = 1
        self.mma_compute_dQ_stage = 1
        self.compute_mma_P_stage = 1
        self.compute_mma_dS_stage = 1
        self.mma_reduce_dKV_stage = 2
        self.reduce_store_dKV_stage = 1
        # One staging slot per 128-dim dQ sub-tile, so the stores do not
        # serialize on each other's SMEM reads.
        self.num_dq_blocks = self.head_dim_main // 128
        # D576 stages its 64-wide tail through a fifth, disjoint SMEM region
        # (sP).  Keep all five TMA stores in flight before waiting; a four-
        # stage fence needlessly waits for the first sK-backed store before
        # issuing this independent tail store.
        self.compute_tmastore_dQ_stage = self.num_dq_blocks + (0 if self.same_hdim_kv else 1)

    @staticmethod
    def _get_workspace_size_LSE_OdO(q: int, d: int, h: int, b: int, acc_dtype: Type[cutlass.Numeric]):
        """Return the byte-oriented workspace shape for paired LSE and OdO vectors."""
        # q is total seqlen, b=1
        d = (d + 7) // 8 * 8  # round up to 8
        q = (q + 7) // 8 * 8  # round up to 8
        workspace_bytes = 0
        # OdO vector
        workspace_bytes += acc_dtype.width // 8
        # scaled LSE vector
        workspace_bytes += acc_dtype.width // 8
        # Avoid single workspace bytes exceeds 32bit range
        return (b, h, q, workspace_bytes)

    @staticmethod
    def _get_workspace_size_dKV(k: int, d: int, b: int, acc_dtype: Type[cutlass.Numeric]):
        d = (d + 7) // 8 * 8  # round up to 8
        k = (k + 7) // 8 * 8  # round up to 8
        # FP32 versions of dKV
        workspace_bytes = d * acc_dtype.width // 8
        return (b, 1, k, workspace_bytes)

    def get_workspace_tensor(
        self,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        workspace_LSE_OdO: cute.Tensor,
        workspace_dKV: cute.Tensor,
        total_seqlen_Q: Int32,
        total_seqlen_KV: Int32,
        acc_dtype: Type[cutlass.Numeric],
    ) -> Tuple[cute.Tensor, cute.Tensor, cute.Tensor]:
        """Map caller scratch to the LSE, OdO, and dKV accumulator views."""
        H = cute.size(problem_shape[3][0])
        workspace_H = self.workspace_num_heads if cutlass.const_expr(self.workspace_num_heads > 0) else H
        D = cute.round_up(problem_shape[2], 8)
        if cutlass.const_expr(self.paired_q_view):
            view_total_q = total_seqlen_Q
            workspace_total_q = workspace_LSE_OdO.shape[2]
        else:
            workspace_total_q = cute.round_up(total_seqlen_Q, 8)
            view_total_q = workspace_total_q

        acc_bytes = acc_dtype.width // 8
        sum_OdO_bytes = cute.assume(workspace_H * workspace_total_q * acc_bytes, divby=acc_bytes * 64)

        sum_OdO_iter = workspace_LSE_OdO.iterator
        scaled_lse_iter = sum_OdO_iter + sum_OdO_bytes
        sum_OdO_iter = cute.recast_ptr(sum_OdO_iter, dtype=self.acc_dtype)
        scaled_lse_iter = cute.recast_ptr(scaled_lse_iter, dtype=self.acc_dtype)
        # FP32 pair copies require an 8-byte row stride; every supported H is even.
        aligned_H = cute.assume(H, divby=2)

        sum_OdO = cute.make_tensor(
            sum_OdO_iter,
            cute.make_layout((H, (view_total_q, 1)), stride=(1, (aligned_H, 0))),
        )
        scaled_lse = cute.make_tensor(
            scaled_lse_iter,
            cute.make_layout((H, (view_total_q, 1)), stride=(1, (aligned_H, 0))),
        )
        dKV_acc = self.make_dKV_accumulator(workspace_dKV, total_seqlen_KV, D)

        return sum_OdO, scaled_lse, dKV_acc

    @cute.jit
    def make_dKV_accumulator(self, workspace_dKV: cute.Tensor, total_seqlen_KV: Int32, head_dim: Int32):
        """View ordinary-mode scratch as one contiguous FP32 accumulator."""
        dkv_iter = cute.recast_ptr(workspace_dKV.iterator, dtype=self.acc_dtype)
        return cute.make_tensor(
            dkv_iter,
            cute.make_layout(
                (head_dim, total_seqlen_KV, (1, 1)),
                stride=(1, Int64(head_dim), (0, 0)),
            ),
        )

    @cute.kernel
    def clear_dKV_workspace(self, mdKV_acc: cute.Tensor, num_rows: Int32):
        """Clear caller-owned FP32 dKV scratch before atomic accumulation."""
        tidx, tidy, _ = cute.arch.thread_idx()
        row_block, _, _ = cute.arch.block_idx()
        rows_per_cta = 64
        for row_in_block in cutlass.range(tidy, rows_per_cta, 8, unroll_full=True):
            row_idx = row_block * rows_per_cta + row_in_block
            if row_idx < num_rows:
                for dim_idx in cutlass.range(tidx, self.head_dim, 32):
                    mdKV_acc[dim_idx, row_idx, (0, 0)] = Float32(0.0)

    @cute.jit
    def initialize_dKV_workspace(
        self,
        mdKV_acc: cute.Tensor,
        seqlen: Int32,
        stream: cuda.CUstream,
    ):
        """Initialize every shard without an execute-side Torch launch."""
        rows_per_cta = 64
        num_rows = seqlen * self.num_dkv_shards
        self.clear_dKV_workspace(mdKV_acc, num_rows).launch(
            grid=[cute.ceil_div(num_rows, rows_per_cta), 1, 1],
            block=[32, 8, 1],
            stream=stream,
        )

    @cute.jit
    def select_dKV_accumulator(
        self,
        mdKV_acc: cute.Tensor,
        max_seqlen_kv: Int32,
        token_idx: Int32,
    ) -> cute.Tensor:
        """Select the accumulator owned by one query CTA."""
        return mdKV_acc

    @cute.jit
    def prepare_dKV_relay(
        self,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        stream: cuda.CUstream,
    ):
        """Prepare optional deterministic relay metadata."""

    @cute.jit
    def prepare_dKV_wave(
        self,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        q_offset: Int32,
        stream: cuda.CUstream,
    ):
        """Prepare optional per-wave deterministic metadata before the wave's head blocks launch."""

    @cute.jit
    def finish_dKV_waves(
        self,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        stream: cuda.CUstream,
    ):
        """Finish optional per-wave deterministic metadata after the last wave."""

    @cute.jit
    def acquire_dKV_tile_relay(
        self,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        max_seqlen_kv: Int32,
        tile_index: Int32,
        topk: Int32,
        token_idx: Int32,
        head_block_idx: Int32,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
    ):
        """Acquire ordered ownership for one sparse dKV tile."""

    @cute.jit
    def release_dKV_tile_relay(
        self,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        max_seqlen_kv: Int32,
        tile_index: Int32,
        topk: Int32,
        token_idx: Int32,
        head_block_idx: Int32,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
    ):
        """Publish all dKV updates issued for one sparse tile."""

    @cute.jit
    def finalize_dKV(
        self,
        mdKV_acc: cute.Tensor,
        mdKV: cute.Tensor,
        seqlen: Int32,
        stream: cuda.CUstream,
    ):
        """Convert the ordinary FP32 accumulator to the output dtype."""
        if cutlass.const_expr(self.head_dim == 576):
            launch_convert_d576(mdKV_acc, mdKV, seqlen, stream)
        else:
            self.convert(mdKV_acc, mdKV, seqlen).launch(
                grid=[cute.ceil_div(seqlen, self.block_seq), 1, 1],
                block=[self.num_threads_D_convert, self.num_threads_seq, 1],
                stream=stream,
            )

    @cute.jit
    def finalize_dSink(self, sum_OdO, scaled_LSE, mAttnSink, mdSink, problem_shape, stream):
        """Reduce the per-query sink gradient for one logical problem."""
        self.sum_dSink(sum_OdO, scaled_LSE, mAttnSink, mdSink, problem_shape).launch(
            grid=(self.dSink_grid_q(problem_shape), problem_shape[3][0], problem_shape[3][1]),
            block=[self.dSink_num_threads, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    def dSink_grid_q(self, problem_shape):
        """Return the number of query blocks for the dSink reduction."""
        return cute.ceil_div(problem_shape[0], self.dSink_block_q)

    @staticmethod
    def _compute_sum_OdO_grid(
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        block_q: int,
    ) -> Tuple[int, int, int]:
        grid = (
            cute.ceil_div(cute.size(problem_shape[0]), block_q),
            cute.size(problem_shape[3][0]),  # H
            cute.size(problem_shape[3][1]),  # B
        )
        return grid

    @cute.jit
    def __call__(
        self,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mOut: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mAttnSink: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        mdQ: cute.Tensor,
        mdKV: cute.Tensor,
        mdSink: cute.Tensor,
        workspace_LSE_OdO: cute.Tensor,
        workspace_dKV: cute.Tensor,
        softmax_scale: Float32 | float,
        stream: cuda.CUstream,
        mPoolTarget: Optional[cute.Tensor] = None,
    ):
        """
        Forward pass for DeepSeek Sparse Attention.
        """

        # [M, H, D] -> [H, D, (M, 1)]
        mQ = cute.make_tensor(
            mQ.iterator, cute.make_layout((mQ.shape[1], mQ.shape[2], (mQ.shape[0], 1)), stride=(mQ.stride[1], mQ.stride[2], (mQ.stride[0], 0)))
        )

        # [N, D] -> [N, D, (1, 1)]
        mKV = cute.make_tensor(mKV.iterator, cute.make_layout((mKV.shape[0], mKV.shape[1], (1, 1)), stride=(mKV.stride[0], mKV.stride[1], (0, 0))))

        # [M, H, Dv] -> [H, Dv, (M, 1)]
        mOut = cute.make_tensor(
            mOut.iterator, cute.make_layout((mOut.shape[1], mOut.shape[2], (mOut.shape[0], 1)), stride=(mOut.stride[1], mOut.stride[2], (mOut.stride[0], 0)))
        )

        # [M, H, Dv] -> [H, Dv, (M, 1)]
        mdO = cute.make_tensor(
            mdO.iterator, cute.make_layout((mdO.shape[1], mdO.shape[2], (mdO.shape[0], 1)), stride=(mdO.stride[1], mdO.stride[2], (mdO.stride[0], 0)))
        )
        # [M, H, D] -> [D, H, (M, 1)]
        mdQ = cute.make_tensor(
            mdQ.iterator, cute.make_layout((mdQ.shape[2], mdQ.shape[1], (mdQ.shape[0], 1)), stride=(mdQ.stride[2], mdQ.stride[1], (mdQ.stride[0], 0)))
        )
        # [N, D] -> [D, N, (1, 1)]
        mdKV = cute.make_tensor(mdKV.iterator, cute.make_layout((mdKV.shape[1], mdKV.shape[0], (1, 1)), stride=(mdKV.stride[1], mdKV.stride[0], (0, 0))))

        # [M, H] -> [H, (M, 1)]
        mLSE = cute.make_tensor(mLSE.iterator, cute.make_layout((mLSE.shape[1], (mLSE.shape[0], 1)), stride=(mLSE.stride[1], (mLSE.stride[0], 0))))

        # [H] -> [H, (1, 1)]
        mdSink = cute.make_tensor(mdSink.iterator, cute.make_layout((mdSink.shape[0], (1, 1)), stride=(1, (0, 0))))
        mAttnSink = cute.make_tensor(mAttnSink.iterator, mdSink.layout)

        # [M, TopK] -> [TopK, (M, 1)]
        mTopkIdxs = cute.make_tensor(
            mTopkIdxs.iterator, cute.make_layout((mTopkIdxs.shape[1], (mTopkIdxs.shape[0], 1)), stride=(mTopkIdxs.stride[1], (mTopkIdxs.stride[0], 0)))
        )
        # [M] -> [M, (1, 1)] when provided; None means non-compact (use full topk, -1 entries in topk_idxs)
        if cutlass.const_expr(mTopkLength is not None):
            mTopkLength = cute.make_tensor(mTopkLength.iterator, cute.make_layout((mTopkLength.shape[0], (1, 1)), stride=(mTopkLength.stride[0], (0, 0))))

        # [M, K] -> [K, (M, 1)] pooled teacher output when requested
        if cutlass.const_expr(mPoolTarget is not None):
            mPoolTarget = cute.make_tensor(
                mPoolTarget.iterator,
                cute.make_layout((mPoolTarget.shape[1], (mPoolTarget.shape[0], 1)), stride=(mPoolTarget.stride[1], (mPoolTarget.stride[0], 0))),
            )
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE

        # S = Q @ KV
        QK_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, cta_group, self.QK_mma_tiler[:2]
        )

        # dP = dO @ KV
        dOV_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.K, OperandMajorMode.K, self.acc_dtype, cta_group, self.dOV_mma_tiler[:2]
        )

        # dKV = dO^T @ P
        dOP_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, cta_group, self.dOP_mma_tiler[:2]
        )
        # dKV = Q^T @ dS
        QdS_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, cta_group, self.QdS_mma_tiler[:2]
        )
        # dQ = KV @ dS^T
        KdS_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, cta_group, self.KdS_mma_tiler[:2]
        )

        if cutlass.const_expr(not self.same_hdim_kv):
            # dKV4: Q^T[512:575] @ dS -> (64, 64) output
            dKV4_tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.K, self.acc_dtype, cta_group, self.dKV4_mma_tiler[:2]
            )
            # dQ4: K[512:575] @ dS^T -> (64, 64) output
            dQ4_tiled_mma = sm100_utils.make_trivial_tiled_mma(
                self.element_dtype, self.element_dtype, OperandMajorMode.MN, OperandMajorMode.MN, self.acc_dtype, cta_group, self.dQ4_mma_tiler[:2]
            )
        else:
            dKV4_tiled_mma = None
            dQ4_tiled_mma = None

        self.cluster_layout_vmnk = cute.make_layout(((1), (1, 1, 1)), stride=((0), (0, 0, 0)))

        Q_smem_layout_staged = sm100_utils.make_smem_layout_a(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, self.load_mma_QdO_stage)
        K_smem_layout_staged = sm100_utils.make_smem_layout_b(QK_tiled_mma, self.QK_mma_tiler, self.element_dtype, self.load_mma_K_stage)
        dO_smem_layout_staged = sm100_utils.make_smem_layout_a(dOV_tiled_mma, self.dOV_mma_tiler, self.element_dtype, self.load_mma_QdO_stage)
        if cutlass.const_expr(not self.same_hdim_kv):
            V_smem_layout_staged = sm100_utils.make_smem_layout_b(dOV_tiled_mma, self.dOV_mma_tiler, self.element_dtype, self.load_mma_K_stage)
        else:
            V_smem_layout_staged = K_smem_layout_staged

        dOT_smem_layout_staged = sm100_utils.make_smem_layout_a(dOP_tiled_mma, self.dOP_cta_tiler, self.element_dtype, self.load_mma_QdO_stage)
        P_smem_layout_staged = sm100_utils.make_smem_layout_b(dOP_tiled_mma, self.dOP_mma_tiler, self.element_dtype, self.compute_mma_P_stage)
        P_smem_layout_store_staged = sm100_utils.make_smem_layout_epi(self.element_dtype, LayoutEnum.COL_MAJOR, self.QK_mma_tiler[:2], self.compute_mma_P_stage)
        K_smem_layout_staged_2 = sm100_utils.make_smem_layout_a(KdS_tiled_mma, self.KdS_cta_tiler, self.element_dtype, self.load_mma_K_stage)
        if cutlass.const_expr(not self.same_hdim_kv):
            # Tail view: partition sK with 64-wide blocks, giving head_dim/64 sub-tiles
            K_tail_smem_layout_staged = sm100_utils.make_smem_layout_a(
                dQ4_tiled_mma, (self.head_dim, self.block_tile, self.block_tile), self.element_dtype, self.load_mma_K_stage
            )
        else:
            K_tail_smem_layout_staged = None
        dST_smem_layout_staged = sm100_utils.make_smem_layout_b(KdS_tiled_mma, self.KdS_mma_tiler, self.element_dtype, self.compute_mma_dS_stage)
        QT_smem_layout_staged = sm100_utils.make_smem_layout_a(QdS_tiled_mma, self.QdS_cta_tiler, self.element_dtype, self.load_mma_QdO_stage)
        if cutlass.const_expr(not self.same_hdim_kv):
            # Tail view: partition sQ with 64-wide blocks
            QT_tail_smem_layout_staged = sm100_utils.make_smem_layout_a(
                dKV4_tiled_mma, (self.head_dim, self.block_tile, self.block_tile), self.element_dtype, self.load_mma_QdO_stage
            )
        else:
            QT_tail_smem_layout_staged = None
        dS_smem_layout_staged = sm100_utils.make_smem_layout_b(QdS_tiled_mma, self.QdS_mma_tiler, self.element_dtype, self.compute_mma_dS_stage)
        dS_smem_layout_store_staged = sm100_utils.make_smem_layout_epi(
            self.element_dtype, LayoutEnum.COL_MAJOR, self.dOV_mma_tiler[:2], self.compute_mma_dS_stage
        )

        dQ_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.element_dtype, LayoutEnum.from_tensor(mdQ), (self.KdS_mma_tiler[0], self.KdS_mma_tiler[1]), self.num_dq_blocks
        )
        assert cute.cosize(dQ_smem_layout_staged) <= cute.cosize(K_smem_layout_staged)

        dKV_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.acc_dtype, LayoutEnum.from_tensor(mdKV), (self.dOP_mma_tiler[0], self.dOP_mma_tiler[1] // 2), self.mma_reduce_dKV_stage
        )

        LSE_smem_layout = cute.make_layout((self.QK_mma_tiler[0], self.load_compute_LSE_stage))
        sum_OdO_smem_layout = cute.make_layout((self.QK_mma_tiler[0], self.load_compute_sum_OdO_stage))
        valid_smem_layout = cute.make_layout((self.num_load_KV_warps, self.load_compute_valid_stage))

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cpasync.CopyReduceBulkTensorTileS2GOp() if self.reduce_dq else cpasync.CopyBulkTensorTileS2GOp()

        Q_smem_layout = cute.select(Q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, mQ, Q_smem_layout, self.QK_mma_tiler, QK_tiled_mma, self.cluster_layout_vmnk.shape
        )

        dO_smem_layout = cute.select(dO_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, mdO, dO_smem_layout, self.dOV_mma_tiler, dOV_tiled_mma, self.cluster_layout_vmnk.shape
        )

        dQ_smem_layout = cute.select(dQ_smem_layout_staged, mode=[0, 1])
        tma_atom_dQ, tma_tensor_dQ = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            mdQ,
            dQ_smem_layout,
            (self.KdS_mma_tiler[0], self.KdS_mma_tiler[1]),
        )

        if cutlass.const_expr(not self.same_hdim_kv):
            dQ4_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.element_dtype, LayoutEnum.from_tensor(mdQ), (self.dQ4_mma_tiler[0], self.dQ4_mma_tiler[1]), self.mma_compute_dQ_stage
            )
            # dQ4 stages through the dead P buffer (see sdQ4); today an exact
            # fit, so catch any future stage bump here.
            assert cute.cosize(dQ4_smem_layout_staged) <= cute.cosize(P_smem_layout_staged)

            dQ4_smem_layout = cute.select(dQ4_smem_layout_staged, mode=[0, 1])
            tma_atom_dQ_64, tma_tensor_dQ_64 = cute.nvgpu.cpasync.make_tiled_tma_atom(
                tma_store_op,
                mdQ,
                dQ4_smem_layout,
                (self.dQ4_mma_tiler[0], self.dQ4_mma_tiler[1]),
            )
        else:
            dQ4_smem_layout_staged = None
            tma_atom_dQ_64 = None
            tma_tensor_dQ_64 = None

        self.tma_copy_Q_bytes = cute.size_in_bytes(self.element_dtype, Q_smem_layout)
        self.tma_copy_dO_bytes = cute.size_in_bytes(self.element_dtype, dO_smem_layout)
        self.tma_copy_QdO_bytes = self.tma_copy_Q_bytes + self.tma_copy_dO_bytes

        _max_smem_bytes = 227 * 1024

        if cutlass.const_expr(self.rank_chain):

            @cute.struct
            class SharedStorage:
                load_mma_QdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_mma_QdO_stage * 2]
                load_mma_K_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_mma_K_stage * 2]
                load_compute_LSE_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_LSE_stage * 2]
                load_compute_sum_OdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_sum_OdO_stage * 2]
                mma_compute_S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_S_stage * 2]
                mma_compute_dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_dP_stage * 2]
                mma_compute_dQ_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_dQ_stage * 2]
                compute_mma_P_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.compute_mma_P_stage * 2]
                compute_mma_dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.compute_mma_dS_stage * 2]
                mma_reduce_dKV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_reduce_dKV_stage * 2]
                tmem_holding_buf: cutlass.Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.element_dtype, cute.cosize(Q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_smem_layout_staged)], self.buffer_align_bytes]
                sdO: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dO_smem_layout_staged)], self.buffer_align_bytes]
                sP: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(P_smem_layout_staged)], self.non_tma_align_bytes]
                sdS: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dS_smem_layout_staged)], self.non_tma_align_bytes]
                sLSE: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(LSE_smem_layout)], self.non_tma_align_bytes]
                sSum_OdO: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(sum_OdO_smem_layout)], self.non_tma_align_bytes]
                sValid: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, cute.cosize(valid_smem_layout)], self.non_tma_align_bytes]
                # Chain-relay plans also keep the CTA's tile order and its claimed ticket.
                sTileOrder: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.rank_order_tiles()], 16]
                sTicket: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

        else:

            @cute.struct
            class SharedStorage:
                load_mma_QdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_mma_QdO_stage * 2]
                load_mma_K_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_mma_K_stage * 2]
                load_compute_LSE_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_LSE_stage * 2]
                load_compute_sum_OdO_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.load_compute_sum_OdO_stage * 2]
                mma_compute_S_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_S_stage * 2]
                mma_compute_dP_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_dP_stage * 2]
                mma_compute_dQ_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_compute_dQ_stage * 2]
                compute_mma_P_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.compute_mma_P_stage * 2]
                compute_mma_dS_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.compute_mma_dS_stage * 2]
                mma_reduce_dKV_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.mma_reduce_dKV_stage * 2]
                tmem_holding_buf: cutlass.Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.element_dtype, cute.cosize(Q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(K_smem_layout_staged)], self.buffer_align_bytes]
                sdO: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dO_smem_layout_staged)], self.buffer_align_bytes]
                sP: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(P_smem_layout_staged)], self.non_tma_align_bytes]
                sdS: cute.struct.Align[cute.struct.MemRange[self.element_dtype, cute.cosize(dS_smem_layout_staged)], self.non_tma_align_bytes]
                sLSE: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(LSE_smem_layout)], self.non_tma_align_bytes]
                sSum_OdO: cute.struct.Align[cute.struct.MemRange[self.acc_dtype, cute.cosize(sum_OdO_smem_layout)], self.non_tma_align_bytes]
                sValid: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, cute.cosize(valid_smem_layout)], self.non_tma_align_bytes]

        assert (
            SharedStorage.size_in_bytes() <= _max_smem_bytes
        ), f"SharedStorage ({SharedStorage.size_in_bytes()} bytes) exceeds {_max_smem_bytes} bytes (227KB)"
        self.shared_storage = SharedStorage

        sum_OdO, scaled_LSE, mdKV_acc = self.get_workspace_tensor(
            problem_shape,
            workspace_LSE_OdO,
            workspace_dKV,
            mQ.shape[2][0],
            mKV.shape[0],
            self.acc_dtype,
        )
        if cutlass.const_expr(self.initialize_dkv):
            self.initialize_dKV_workspace(mdKV_acc, mKV.shape[0], stream)
        self.prepare_dKV_relay(mdKV_acc, mTopkIdxs, mTopkLength, problem_shape, stream)

        # ============ Sum OdO ============
        sum_OdO_scale = Float32(-1.0)
        LSE_scale = Float32(-math.log2(math.e))

        if cutlass.const_expr(self.rank_chain):
            # Chain-relay wave setups compute O.dO and the scaled LSE themselves (no sum_OdO launch).
            odo = (mOut, mdO, sum_OdO, mLSE, mAttnSink, scaled_LSE)
        if cutlass.const_expr(self.run_sum_odo and not self.rank_chain):
            sum_OdO_grid = self._compute_sum_OdO_grid(problem_shape, self.sum_OdO_block_q)

            self.sum_OdO(
                mOut,
                mdO,
                sum_OdO,
                mLSE,
                mAttnSink,
                scaled_LSE,
                sum_OdO_scale,
                LSE_scale,
                problem_shape,
            ).launch(
                grid=sum_OdO_grid,
                block=[self.sum_OdO_num_threads_d, self.sum_OdO_num_threads_q, 1],
                cluster=[1, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.rank_shard,
            )

        if cutlass.const_expr(self.bwd_num_heads > 0):
            bwd_problem_shape = (problem_shape[0], problem_shape[1], problem_shape[2], (self.bwd_num_heads, problem_shape[3][1]))
        else:
            bwd_problem_shape = problem_shape

        self.block_seq = 4 if self.max_topk == 2048 else 32
        self.num_threads_D_convert = 32
        self.num_threads_seq = 4 if self.max_topk == 2048 else self.block_seq
        self.convert_elem_per_load = 4

        if cutlass.const_expr(not self.run_bwd):
            if cutlass.const_expr(self.finalize_dkv):
                self.finalize_dKV(mdKV_acc, mdKV, mKV.shape[0], stream)
            if cutlass.const_expr(self.run_dsink):
                self.finalize_dSink(sum_OdO, scaled_LSE, mAttnSink, mdSink, problem_shape, stream)
            return

        num_head_blocks = cute.ceil_div(bwd_problem_shape[3][0], self.block_tile)
        rank_geometry = ()
        if cutlass.const_expr(self.rank_chain):
            # The main kernel reuses the plane geometry computed here instead of recomputing it per CTA.
            rank_pitch, rank_planes = self.rank_geometry(mKV.shape[0])
            rank_geometry = (rank_pitch, rank_planes)
        q_wave_size = self.q_wave_ctas if cutlass.const_expr(self.q_wave_ctas > 0) else problem_shape[0]
        if cutlass.const_expr(self.q_wave_ctas > 0):
            assert self.q_wave_ctas % self.dkv_relay_phases == 0
            assert self.dkv_relay_cluster_size == self.dkv_cluster_shape[0] * self.dkv_relay_phases
        q_launch_size = q_wave_size // self.dkv_relay_phases
        if cutlass.const_expr(self.rank_chain):
            num_head_block_phases = 1
            head_blocks_per_launch = 1
        elif cutlass.const_expr(self.serialize_head_blocks):
            num_head_block_phases = num_head_blocks
            head_blocks_per_launch = 1
        else:
            num_head_block_phases = 1
            head_blocks_per_launch = num_head_blocks
        launch_grid = (q_launch_size, head_blocks_per_launch, bwd_problem_shape[3][1])
        launch_cluster = self.dkv_cluster_shape
        if cutlass.const_expr(self.rank_pair_heads or self.rank_split_slots):
            num_head_block_phases = 1
            launch_grid = (2 * q_wave_size, 1, bwd_problem_shape[3][1])
            launch_cluster = (2, 1, 1)
        if cutlass.const_expr(self.rank_chain):
            # One launch per wave runs every head block: CTAs claim (query, head block) tickets in order.
            launch_grid = (q_wave_size * num_head_blocks, head_blocks_per_launch, bwd_problem_shape[3][1])
        for q_offset in cutlass.range(0, problem_shape[0], q_wave_size, unroll=1):
            if cutlass.const_expr(self.rank_chain):
                self.prepare_dKV_wave(mdKV_acc, mTopkIdxs, mTopkLength, problem_shape, q_offset, stream, odo)
            elif cutlass.const_expr(self.rank_shard):
                self.prepare_dKV_wave(mdKV_acc, mTopkIdxs, mTopkLength, problem_shape, q_offset, stream)
            for head_block_offset in cutlass.range(0, num_head_block_phases, unroll=1):
                for relay_phase in cutlass.range_constexpr(self.dkv_relay_phases):
                    self.bwd(
                        bwd_problem_shape,
                        QK_tiled_mma,
                        dOV_tiled_mma,
                        dOP_tiled_mma,
                        QdS_tiled_mma,
                        KdS_tiled_mma,
                        dKV4_tiled_mma,
                        dQ4_tiled_mma,
                        tma_atom_Q,
                        tma_tensor_Q,
                        tma_atom_dO,
                        tma_tensor_dO,
                        tma_atom_dQ,
                        tma_tensor_dQ,
                        tma_atom_dQ_64,
                        tma_tensor_dQ_64,
                        mKV,
                        mdQ,
                        mdKV_acc,
                        q_offset,
                        head_block_offset,
                        relay_phase * self.dkv_cluster_shape[0],
                        mTopkIdxs,
                        mTopkLength,
                        scaled_LSE,
                        sum_OdO,
                        softmax_scale,
                        Q_smem_layout_staged,
                        K_smem_layout_staged,
                        dO_smem_layout_staged,
                        V_smem_layout_staged,
                        dOT_smem_layout_staged,
                        P_smem_layout_staged,
                        P_smem_layout_store_staged,
                        K_smem_layout_staged_2,
                        K_tail_smem_layout_staged,
                        dST_smem_layout_staged,
                        QT_smem_layout_staged,
                        QT_tail_smem_layout_staged,
                        dS_smem_layout_staged,
                        dS_smem_layout_store_staged,
                        dKV_smem_layout_staged,
                        dQ_smem_layout_staged,
                        dQ4_smem_layout_staged,
                        LSE_smem_layout,
                        sum_OdO_smem_layout,
                        valid_smem_layout,
                        mPoolTarget,
                        *rank_geometry,
                    ).launch(
                        grid=launch_grid,
                        block=[self.threads_per_cta, 1, 1],
                        cluster=launch_cluster,
                        smem=self.shared_storage.size_in_bytes(),
                        stream=stream,
                        min_blocks_per_mp=1,
                        use_pdl=self.rank_shard,
                    )
        if cutlass.const_expr(self.rank_chain):
            self.finish_dKV_waves(mdKV_acc, mTopkIdxs, mTopkLength, problem_shape, stream, odo)
        elif cutlass.const_expr(self.rank_shard):
            self.finish_dKV_waves(mdKV_acc, mTopkIdxs, mTopkLength, problem_shape, stream)

        if cutlass.const_expr(self.finalize_dkv):
            self.finalize_dKV(mdKV_acc, mdKV, mKV.shape[0], stream)

        if cutlass.const_expr(self.run_dsink):
            self.finalize_dSink(sum_OdO, scaled_LSE, mAttnSink, mdSink, problem_shape, stream)

    @cute.kernel
    def convert(
        self,
        mdKV_acc: cute.Tensor,
        mdKV: cute.Tensor,  # (D, N, (1, B))
        seqlen: Int32,
    ):
        tidx, tidy, _ = cute.arch.thread_idx()
        (
            seq_block_idx,
            _,
            batch_idx,
        ) = cute.arch.block_idx()

        seq_id = self.block_seq * seq_block_idx + tidy

        if seq_id < seqlen:
            cur_mdKV_acc_row = mdKV_acc[None, seq_id, (0, batch_idx)]
            cur_mdKV_row = mdKV[None, seq_id, (0, batch_idx)]
            tile_mdKV_acc_row = cute.flat_divide(cur_mdKV_acc_row, (64,))  # (64, D/64)
            tile_mdKV_acc_row = cute.flat_divide(tile_mdKV_acc_row, (32,))  # (32, 2, D/64)
            # Tiles from 128-wide store_dKV: layout = groups of 4 per lane
            num_128_tiles = self.head_dim_main // 64
            for i in cutlass.range(num_128_tiles, unroll_full=True):
                for j in cutlass.range(2, unroll_full=True):
                    cur_tile_mdKV_acc = tile_mdKV_acc_row[tidx, j, i]
                    dim_idx = tidx // 4 + tidx % 4 * 8 + j * 32 + i * 64
                    cur_mdKV_row[dim_idx] = mdKV.element_type(cur_tile_mdKV_acc)
            # Last tile from 64-wide store_dKV_64: layout = groups of 2 per lane
            # Layout F (M=64, 16dp): dp_idx//4=k → warp=k//8, lane=k%8
            # pos 2k holds M=warp*16+lane, pos 2k+1 holds M=warp*16+lane+8
            # Unscramble: p=tidx+j*32, k=p//2 → dim = base + (k//8)*16 + k%8 + (p%2)*8
            if cutlass.const_expr(not self.same_hdim_kv):
                for j in cutlass.range(2, unroll_full=True):
                    cur_tile_mdKV_acc = tile_mdKV_acc_row[tidx, j, num_128_tiles]
                    k = tidx // 2 + j * 16
                    dim_idx = self.head_dim_main + (k // 8) * 16 + k % 8 + (tidx % 2) * 8
                    cur_mdKV_row[dim_idx] = mdKV.element_type(cur_tile_mdKV_acc)

    @cute.kernel
    def sum_OdO(
        self,
        O: cute.Tensor,
        dO: cute.Tensor,
        sum_OdO: cute.Tensor,
        lse: cute.Tensor,
        attn_sink: cute.Tensor,
        scaled_lse: cute.Tensor,
        sum_OdO_scale: Float32,
        lse_scale: Float32,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Tuple[Int32, Int32], Int32]],
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, tidy, tidz = cute.arch.thread_idx()

        seqlen_q = problem_shape[0]
        offset = 0

        for idx_q_t in cutlass.range(tidy, self.sum_OdO_block_q, self.sum_OdO_num_threads_q, unroll_full=True):
            idx_q = idx_q_t + self.sum_OdO_block_q * bidx
            if idx_q < seqlen_q:
                O_bhq = O[bidy, None, (idx_q + offset, bidz)]
                O_bhq = cute.logical_divide(O_bhq, cute.make_layout(self.sum_OdO_elem_per_load))
                dO_bhq = dO[bidy, None, (idx_q + offset, bidz)]
                dO_bhq = cute.logical_divide(dO_bhq, cute.make_layout(self.sum_OdO_elem_per_load))

                idx_d_start = tidx
                idx_d_step = self.sum_OdO_num_threads_d
                acc = 0.0
                if cutlass.const_expr(self.rank_shard):
                    for i in cutlass.range_constexpr(self.head_dim_v // (self.sum_OdO_elem_per_load * self.sum_OdO_num_threads_d)):
                        O_frag = O_bhq[None, idx_d_start + i * idx_d_step].load().to(self.acc_dtype)
                        dO_frag = dO_bhq[None, idx_d_start + i * idx_d_step].load().to(self.acc_dtype)
                        prod_frag = O_frag * dO_frag
                        acc += prod_frag.reduce(cute.ReductionOp.ADD, 0.0, reduction_profile=0)
                else:
                    for idx_d in cutlass.range(idx_d_start, O.shape[1] // self.sum_OdO_elem_per_load, idx_d_step):
                        O_frag = O_bhq[None, idx_d].load().to(self.acc_dtype)
                        dO_frag = dO_bhq[None, idx_d].load().to(self.acc_dtype)
                        prod_frag = O_frag * dO_frag
                        acc += prod_frag.reduce(cute.ReductionOp.ADD, 0.0, reduction_profile=0)

                acc = cute.arch.warp_reduction_sum(acc, threads_in_group=self.sum_OdO_num_threads_d)

                if tidx == 0:
                    lse_bhq = lse[bidy, (idx_q + offset, bidz)]
                    sum_OdO_bhq = sum_OdO_scale * acc

                    # FlashMLA LSE excludes the sink for every head-dim
                    # specialization, so always fold it into the denominator.
                    attn_sink_bh = attn_sink[bidy, (0, bidz)]

                    log2_e = -lse_scale
                    lse_log2 = lse_bhq * log2_e
                    sink_log2 = attn_sink_bh * log2_e
                    lse_max_log2 = cute.arch.fmax(lse_log2, sink_log2)
                    sum_exp2 = Float32(cute.math.exp2(lse_log2 - lse_max_log2) + cute.math.exp2(sink_log2 - lse_max_log2))
                    lse_with_sink_log2 = lse_max_log2 + cute.math.log2(sum_exp2)
                    scaled_lse_bhq = -lse_with_sink_log2

                    # Avoid inf-inf in logaddexp.  An all-empty row has no KV
                    # or sink mass; the backward API defines its gradients as
                    # zero.  If either logit source is +inf, all finite logits
                    # have zero probability and therefore use a -inf inverse
                    # denominator as well.
                    if (
                        (lse_bhq == Float32(float("-inf")) and attn_sink_bh == Float32(float("-inf")))
                        or lse_bhq == Float32(float("inf"))
                        or attn_sink_bh == Float32(float("inf"))
                    ):
                        scaled_lse_bhq = Float32(float("-inf"))

                    sum_OdO[bidy, (idx_q + offset, bidz)] = sum_OdO_bhq
                    scaled_lse[bidy, (idx_q + offset, bidz)] = scaled_lse_bhq
        if cutlass.const_expr(self.rank_shard):
            # Records plans launch this as a programmatic dependent of rank_mark_first; it touches no dKV
            # workspace, so it runs beside rank_mark_first and rank_init. One CTA waits for rank_mark_first, so
            # this grid completes after it, and the first wave's ordinary rank_setup_a launch after both.
            if bidx + bidy + bidz == 0:
                cute.arch.griddepcontrol_wait()

    @cute.kernel
    def sum_dSink(
        self,
        sum_OdO: cute.Tensor,
        scaled_lse: cute.Tensor,
        attn_sink: cute.Tensor,
        dSink: cute.Tensor,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Tuple[Int32, Int32], Int32]],
    ):
        q_block_idx, head_idx, batch_idx = cute.arch.block_idx()
        tidx, _, batch_idx = cute.arch.thread_idx()

        seqlen_q = problem_shape[0]
        q_end = min(seqlen_q, (q_block_idx + 1) * self.dSink_block_q)
        q_idx = q_block_idx * self.dSink_block_q + tidx

        log2_e = Float32(math.log2(math.e))
        sink_log2 = attn_sink[head_idx, (0, batch_idx)] * log2_e
        acc = Float32(0.0)

        while q_idx < q_end:
            p_sink = Float32(0.0)
            if sink_log2 == Float32(float("inf")):
                p_sink = Float32(1.0)
            elif sink_log2 == Float32(float("-inf")):
                p_sink = Float32(0.0)
            else:
                p_sink = cute.math.exp2(sink_log2 + scaled_lse[head_idx, (q_idx, batch_idx)])
            acc += p_sink * sum_OdO[head_idx, (q_idx, batch_idx)]
            q_idx += self.dSink_num_threads

        acc = cute.arch.warp_reduction_sum(acc, threads_in_group=self.dSink_num_threads)

        if tidx == 0:
            dSink_ptr = dSink.iterator + cute.crd2idx((head_idx, (0, batch_idx)), dSink.layout)
            cute.arch.atomic_add(dSink_ptr.llvm_ptr, acc)

    @cute.kernel
    def bwd(
        self,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        dOP_tiled_mma: cute.TiledMma,
        QdS_tiled_mma: cute.TiledMma,
        KdS_tiled_mma: cute.TiledMma,
        dKV4_tiled_mma: Optional[cute.TiledMma],
        dQ4_tiled_mma: Optional[cute.TiledMma],
        tma_atom_Q: cute.CopyAtom,
        tma_tensor_Q: cute.Tensor,
        tma_atom_dO: cute.CopyAtom,
        tma_tensor_dO: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom,
        tma_tensor_dQ: cute.Tensor,
        tma_atom_dQ_64: Optional[cute.CopyAtom],
        tma_tensor_dQ_64: Optional[cute.Tensor],
        mKV: cute.Tensor,
        mdQ: cute.Tensor,
        mdKV_acc: cute.Tensor,
        q_offset: Int32,
        head_block_offset: Int32,
        relay_rank_offset: Int32,
        mTopkIdxs: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
        mLSE: cute.Tensor,
        mSum_OdO: cute.Tensor,
        scale_softmax: Float32 | float,
        Q_smem_layout_staged: cute.ComposedLayout,
        K_smem_layout_staged: cute.ComposedLayout,
        dO_smem_layout_staged: cute.ComposedLayout,
        V_smem_layout_staged: cute.ComposedLayout,
        dOT_smem_layout_staged: cute.ComposedLayout,
        P_smem_layout_staged: cute.ComposedLayout,
        P_smem_layout_store_staged: cute.ComposedLayout,
        K_smem_layout_staged_2: cute.ComposedLayout,
        K_tail_smem_layout_staged: Optional[cute.ComposedLayout],
        dST_smem_layout_staged: cute.ComposedLayout,
        QT_smem_layout_staged: cute.ComposedLayout,
        QT_tail_smem_layout_staged: Optional[cute.ComposedLayout],
        dS_smem_layout_staged: cute.ComposedLayout,
        dS_smem_layout_store_staged: cute.ComposedLayout,
        dKV_smem_layout_staged: cute.ComposedLayout,
        dQ_smem_layout_staged: cute.ComposedLayout,
        dQ4_smem_layout_staged: Optional[cute.ComposedLayout],
        LSE_smem_layout: cute.Layout,
        sum_OdO_smem_layout: cute.Layout,
        valid_smem_layout: cute.Layout,
        mPoolTarget: Optional[cute.Tensor],
        rank_pitch: Optional[Int64] = None,
        rank_planes: Optional[Int32] = None,
    ):
        """Execute one fused query-CTA backward pipeline.

        Chain-relay plans pass the host-computed plane geometry (``rank_pitch``, ``rank_planes``); the other
        plans leave both ``None``.
        """
        if cutlass.const_expr(self.rank_chain):
            chain_geometry = (rank_pitch, rank_planes)
        wave_idx, launch_head_block_idx, batch_idx = cute.arch.block_idx()
        head_block_idx = launch_head_block_idx
        token_idx = wave_idx
        if cutlass.const_expr(self.serialize_head_blocks):
            head_block_idx += head_block_offset
        if cutlass.const_expr(self.rank_pair_heads):
            head_block_idx = wave_idx % Int32(2)
            wave_idx = wave_idx // Int32(2)
            token_idx = wave_idx
        if cutlass.const_expr(self.rank_shard):
            split_rank = Int32(0)
        if cutlass.const_expr(self.rank_split_slots):
            split_rank = wave_idx % Int32(2)
            wave_idx = wave_idx // Int32(2)
            token_idx = wave_idx
        if cutlass.const_expr(self.q_wave_ctas > 0):
            if cutlass.const_expr(self.rank_shard):
                # Conflict-rank plans address their own waves (``rank_query`` for strided waves).
                token_idx += q_offset
                if cutlass.const_expr(self.rank_strided):
                    token_idx = self.rank_query(q_offset, wave_idx, problem_shape[0])
            else:
                physical_cluster_size = self.dkv_cluster_shape[0]
                logical_group_idx = wave_idx // physical_cluster_size
                physical_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
                token_idx = q_offset + logical_group_idx * self.dkv_relay_cluster_size + relay_rank_offset + physical_rank
        tidx, _, batch_idx = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        max_seqlen_q, max_seqlen_kv, head_dim, (num_heads, batch_size) = problem_shape
        if cutlass.const_expr(self.rank_chain):
            # Chain-relay CTAs claim a (wave position, head block) ticket in start order (one atomic per CTA,
            # broadcast through shared memory, so the storage is allocated before the early exits).
            wave_position = wave_idx
            head_blocks = cute.ceil_div(num_heads, self.block_tile)
            smem = SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            ticket = self.rank_claim_ordinal(mdKV_acc, chain_geometry, storage.sTicket.get_tensor(cute.make_layout((4,))), tidx)
            wave_position = ticket // head_blocks
            head_block_idx = ticket - wave_position * head_blocks
            token_idx = self.rank_wave_query(q_offset, wave_position, max_seqlen_q)
            # Before its wait a chain CTA touches only inputs (Q, dO, KV, top-k lengths), the tickets and this
            # wave's sorted rows (rank_setup_a, complete before rank_setup_b let any CTA of this grid launch) and
            # its own shared/tensor memory. The next wave's setup_a reads this wave's setup_b output before its own
            # wait: the load warp triggers only after its wait, every warp reading setup_b output waits first, and
            # no CTA exits before a wait.

        # Only deterministic waves pad the last launch. Compile this guard out
        # of the ordinary single-launch kernel, where every token is in range.
        if cutlass.const_expr(self.q_wave_ctas > 0):
            if token_idx >= max_seqlen_q:
                if cutlass.const_expr(self.rank_chain):
                    cute.arch.griddepcontrol_wait()
                cute.arch.nvvm.exit()
        if cutlass.const_expr(self.rank_shard and not self.rank_chain):
            # Records plans: the launch after a main kernel is an ordinary rank_setup_a launch (of the next wave,
            # or of the final step), so this trigger lets no grid start early. Chain-relay plans trigger from the
            # load warp after its wait (see load()).
            cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(mTopkLength is not None):
            topk = mTopkLength[token_idx]
            if cutlass.const_expr(self.rank_shard):
                if topk > Int32(mTopkIdxs.shape[0]):
                    topk = Int32(mTopkIdxs.shape[0])
        else:
            topk = mTopkIdxs.shape[0]
        if cutlass.const_expr(self.rank_shard):
            mTopkRows = mTopkIdxs
            slot_begin = Int32(0)
            peer_tiles = Int32(0)
        if cutlass.const_expr(self.rank_split_slots):
            topk = Int32(topk)
            total_tiles = (max(topk, Int32(0)) + Int32(self.block_tile - 1)) // Int32(self.block_tile)
            lead_tiles = (total_tiles + Int32(1)) // Int32(2)
            if split_rank == Int32(0):
                peer_tiles = total_tiles - lead_tiles
                topk = min(topk, lead_tiles * Int32(self.block_tile))
            else:
                slot_begin = lead_tiles * Int32(self.block_tile)
                topk = topk - slot_begin
            mTopkIdxs = cute.make_tensor(mTopkIdxs.iterator + slot_begin, mTopkIdxs.layout)

        # topk is CTA-uniform (one value per query token). Handle an empty
        # sparse row before initializing any async pipeline or allocating
        # TMEM. The row contributes nothing to dKV. An ordinary stage owns dQ
        # and clears its tile; a reduction stage must preserve the existing dQ.
        # Treat malformed negative lengths as empty as well so they cannot
        # enter the same zero-tile pipeline path.
        if topk <= 0:
            if cutlass.const_expr(self.rank_chain):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.reduce_dq):
                if cutlass.const_expr(self.rank_split_slots):
                    # Rank 1 of a split pair also ends here when its half of the tiles is empty; rank 0 owns dQ.
                    if split_rank == Int32(0):
                        for linear_idx in cutlass.range(tidx, self.head_dim * self.block_tile, self.threads_per_cta):
                            head_offset = linear_idx // self.head_dim
                            dim_idx = linear_idx % self.head_dim
                            head_idx = head_block_idx * self.block_tile + head_offset
                            if head_idx < num_heads:
                                mdQ[dim_idx, head_idx, (token_idx, batch_idx)] = mdQ.element_type(0.0)
                else:
                    for linear_idx in cutlass.range(tidx, self.head_dim * self.block_tile, self.threads_per_cta):
                        head_offset = linear_idx // self.head_dim
                        dim_idx = linear_idx % self.head_dim
                        head_idx = head_block_idx * self.block_tile + head_offset
                        if head_idx < num_heads:
                            mdQ[dim_idx, head_idx, (token_idx, batch_idx)] = mdQ.element_type(0.0)
            if cutlass.const_expr(self.rank_shard and self.rank_bits_in_main):
                if warp_idx == self.empty_warp_id and head_block_idx == Int32(0):
                    cute.arch.griddepcontrol_wait()
                    self.rank_mark_next_wave(mdKV_acc, mTopkRows, mTopkLength, max_seqlen_kv, max_seqlen_q, q_offset, wave_idx, tidx % Int32(32), split_rank)
            cute.arch.nvvm.exit()

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_Q)
            cpasync.prefetch_descriptor(tma_atom_dO)
            cpasync.prefetch_descriptor(tma_atom_dQ)

        if cutlass.const_expr(not self.rank_chain):
            smem = SmemAllocator()
            storage = smem.allocate(self.shared_storage)

        load_mma_QdO_pipeline = self.make_and_init_load_mma_QdO_pipeline(
            storage.load_mma_QdO_mbar_ptr.data_ptr(),
        )
        load_mma_K_pipeline = self.make_and_init_load_mma_K_pipeline(
            storage.load_mma_K_mbar_ptr.data_ptr(),
        )
        load_compute_LSE_pipeline = self.make_and_init_load_compute_LSE_pipeline(
            storage.load_compute_LSE_mbar_ptr.data_ptr(),
        )
        load_compute_sum_OdO_pipeline = self.make_and_init_load_compute_sum_OdO_pipeline(
            storage.load_compute_sum_OdO_mbar_ptr.data_ptr(),
        )
        mma_compute_S_pipeline = self.make_and_init_mma_compute_S_pipeline(
            storage.mma_compute_S_mbar_ptr.data_ptr(),
        )
        mma_compute_dP_pipeline = self.make_and_init_mma_compute_dP_pipeline(
            storage.mma_compute_dP_mbar_ptr.data_ptr(),
        )
        mma_compute_dQ_pipeline = self.make_and_init_mma_compute_dQ_pipeline(
            storage.mma_compute_dQ_mbar_ptr.data_ptr(),
        )
        compute_mma_P_pipeline = self.make_and_init_compute_mma_P_pipeline(
            storage.compute_mma_P_mbar_ptr.data_ptr(),
        )
        compute_mma_dS_pipeline = self.make_and_init_compute_mma_dS_pipeline(
            storage.compute_mma_dS_mbar_ptr.data_ptr(),
        )
        mma_reduce_dKV_pipeline = self.make_and_init_mma_reduce_dKV_pipeline(
            storage.mma_reduce_dKV_mbar_ptr.data_ptr(),
        )
        compute_tmastore_dQ_pipeline = self.make_and_init_compute_tmastore_dQ_pipeline()

        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.compute_warp_id[0],
        )

        pipeline.pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(Q_smem_layout_staged.outer, swizzle=Q_smem_layout_staged.inner)
        sK = storage.sK.get_tensor(K_smem_layout_staged.outer, swizzle=K_smem_layout_staged.inner)
        sV = storage.sK.get_tensor(V_smem_layout_staged.outer, swizzle=V_smem_layout_staged.inner)
        sP = storage.sP.get_tensor(P_smem_layout_staged.outer, swizzle=P_smem_layout_staged.inner)
        sP_store = storage.sP.get_tensor(P_smem_layout_store_staged.outer, swizzle=P_smem_layout_store_staged.inner)
        sdO = storage.sdO.get_tensor(dO_smem_layout_staged.outer, swizzle=dO_smem_layout_staged.inner)
        sdS = storage.sdS.get_tensor(dS_smem_layout_staged.outer, swizzle=dS_smem_layout_staged.inner)
        sdS_store = storage.sdS.get_tensor(dS_smem_layout_store_staged.outer, swizzle=dS_smem_layout_store_staged.inner)
        # reuse sK
        sdQ_ptr = cute.recast_ptr(sK.iterator, dQ_smem_layout_staged.inner)
        sdQ = cute.make_tensor(sdQ_ptr, dQ_smem_layout_staged.outer)

        sLSE = storage.sLSE.get_tensor(LSE_smem_layout)
        sSum_OdO = storage.sSum_OdO.get_tensor(sum_OdO_smem_layout)
        sValid = storage.sValid.get_tensor(valid_smem_layout)
        if cutlass.const_expr(self.rank_chain):
            sTileOrder = storage.sTileOrder.get_tensor(cute.make_layout((self.rank_order_tiles(),)))

        sdST_ptr = cute.recast_ptr(sdS.iterator, dST_smem_layout_staged.inner)
        sdST = cute.make_tensor(sdST_ptr, dST_smem_layout_staged.outer)

        sQT_ptr = cute.recast_ptr(sQ.iterator, QT_smem_layout_staged.inner)
        sQT = cute.make_tensor(sQT_ptr, QT_smem_layout_staged.outer)

        sdOT_ptr = cute.recast_ptr(sdO.iterator, dOT_smem_layout_staged.inner)
        sdOT = cute.make_tensor(sdOT_ptr, dOT_smem_layout_staged.outer)

        sK_2_ptr = cute.recast_ptr(sK.iterator, K_smem_layout_staged_2.inner)
        sK_2 = cute.make_tensor(sK_2_ptr, K_smem_layout_staged_2.outer)

        if cutlass.const_expr(not self.same_hdim_kv):
            # sK_tail: view sK storage with 64-wide partitioning, access block 8 (cols 512:575)
            # K_tail_smem_layout_staged partitions head_dim=576 into 64-wide blocks → 9 blocks
            sK_tail_ptr = cute.recast_ptr(sK.iterator, K_tail_smem_layout_staged.inner)
            sK_tail_full = cute.make_tensor(sK_tail_ptr, K_tail_smem_layout_staged.outer)
            sK_tail = sK_tail_full[None, 8, None, None]  # block 8 = cols 512:575

            # sQT_tail: view sQ storage with 64-wide partitioning, access block 8
            sQT_tail_ptr = cute.recast_ptr(sQ.iterator, QT_tail_smem_layout_staged.inner)
            sQT_tail_full = cute.make_tensor(sQT_tail_ptr, QT_tail_smem_layout_staged.outer)
            sQT_tail = sQT_tail_full[None, 8, None, None]  # block 8 = rows 512:575

            # sdQ4: stage the 64×64 dQ4 epilogue through the dead P buffer.
            # sK has spare room, but only at an offset past the four dQ
            # sub-tiles, which would need its own swizzle/TMA-box proof.
            sdQ4_ptr = cute.recast_ptr(sP.iterator, dQ4_smem_layout_staged.inner)
            sdQ4 = cute.make_tensor(sdQ4_ptr, dQ4_smem_layout_staged.outer)

        pipeline.pipeline_init_wait()

        tile_count = cute.ceil_div(topk, self.block_tile)

        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load(
                QK_tiled_mma,
                dOV_tiled_mma,
                tma_atom_Q,
                tma_tensor_Q,
                tma_atom_dO,
                tma_tensor_dO,
                mLSE,
                mSum_OdO,
                sQ,
                sdO,
                sLSE,
                sSum_OdO,
                token_idx,
                head_block_idx,
                (load_mma_QdO_pipeline, load_compute_LSE_pipeline, load_compute_sum_OdO_pipeline),
            )
            if cutlass.const_expr(self.rank_chain):
                self.rank_chain_release_warp(mdKV_acc, chain_geometry, wave_position, head_block_idx, head_blocks, tile_count, sTileOrder)

        elif warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            _partial_cta_sync(self.tmem_alloc_barrier.barrier_id, self.tmem_alloc_barrier.num_threads)
            tmem_ptr_base = tmem.retrieve_ptr(self.acc_dtype)

            tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdKVtdKV4, tdQtdQ4 = self.get_tmem_tensor(
                QK_tiled_mma, dOV_tiled_mma, QdS_tiled_mma, KdS_tiled_mma, dKV4_tiled_mma, dQ4_tiled_mma, tmem_ptr_base
            )

            # (MMA, MMA_M, MMA_K, STAGE)
            tSrQ = QK_tiled_mma.make_fragment_A(sQ)
            # (MMA, MMA_N, MMA_K, STAGE)
            tSrK = QK_tiled_mma.make_fragment_B(sK)

            tdKVrQT = QdS_tiled_mma.make_fragment_A(sQT)
            tdKVrdS = QdS_tiled_mma.make_fragment_B(sdS)
            # Inelegant, but I don't know how to handle the correct modes for cute.gemm
            tdKVrQT_shape = (tdKVrQT.shape[0], 1, tdKVrQT.shape[1], tdKVrQT.shape[2], tdKVrQT.shape[3])
            tdKVrQT_stride = (tdKVrQT.stride[0], 0, tdKVrQT.stride[1], tdKVrQT.stride[2], tdKVrQT.stride[3])
            tdKVrQT = cute.make_tensor(tdKVrQT.iterator, cute.make_layout(tdKVrQT_shape, stride=tdKVrQT_stride))

            tdPrdO = dOV_tiled_mma.make_fragment_A(sdO)
            tdPrV = dOV_tiled_mma.make_fragment_B(sV)

            tdQrK = KdS_tiled_mma.make_fragment_A(sK_2)
            tdQrdST = KdS_tiled_mma.make_fragment_B(sdST)

            tdQrK_shape = (tdQrK.shape[0], 1, tdQrK.shape[1], tdQrK.shape[2], tdQrK.shape[3])
            tdQrK_stride = (tdQrK.stride[0], 0, tdQrK.stride[1], tdQrK.stride[2], tdQrK.stride[3])
            tdQrK = cute.make_tensor(tdQrK.iterator, cute.make_layout(tdQrK_shape, stride=tdQrK_stride))

            tdKVrdOT = dOP_tiled_mma.make_fragment_A(sdOT)
            tdKVrP = dOP_tiled_mma.make_fragment_B(sP)
            tdKVrdOT_shape = (tdKVrdOT.shape[0], 1, tdKVrdOT.shape[1], tdKVrdOT.shape[2], tdKVrdOT.shape[3])
            tdKVrdOT_stride = (tdKVrdOT.stride[0], 0, tdKVrdOT.stride[1], tdKVrdOT.stride[2], tdKVrdOT.stride[3])
            tdKVrdOT = cute.make_tensor(tdKVrdOT.iterator, cute.make_layout(tdKVrdOT_shape, stride=tdKVrdOT_stride))

            if cutlass.const_expr(not self.same_hdim_kv):
                # dQ4 fragment: sK_tail (64-wide, single M-block) @ dS^T
                # sK_tail has 3 modes after slicing: (tile, K_blocks, stage)
                # make_fragment_A returns 3 modes: (MMA, MMA_K, STAGE)
                # Reshape to 5 modes: (MMA, 1_dummy, 1_M_block, MMA_K, STAGE)
                tdQrK_tail = dQ4_tiled_mma.make_fragment_A(sK_tail)
                tdQrK_tail_shape = (tdQrK_tail.shape[0], 1, 1, tdQrK_tail.shape[1], tdQrK_tail.shape[2])
                tdQrK_tail_stride = (tdQrK_tail.stride[0], 0, 0, tdQrK_tail.stride[1], tdQrK_tail.stride[2])
                tdQrK_tail = cute.make_tensor(tdQrK_tail.iterator, cute.make_layout(tdQrK_tail_shape, stride=tdQrK_tail_stride))

                # dKV4 fragment: sQT_tail (64-wide, single M-block) @ dS
                tdKVrQT_tail = dKV4_tiled_mma.make_fragment_A(sQT_tail)
                tdKVrQT_tail_shape = (tdKVrQT_tail.shape[0], 1, 1, tdKVrQT_tail.shape[1], tdKVrQT_tail.shape[2])
                tdKVrQT_tail_stride = (tdKVrQT_tail.stride[0], 0, 0, tdKVrQT_tail.stride[1], tdKVrQT_tail.stride[2])
                tdKVrQT_tail = cute.make_tensor(tdKVrQT_tail.iterator, cute.make_layout(tdKVrQT_tail_shape, stride=tdKVrQT_tail_stride))

                tdKVrdS_4 = dKV4_tiled_mma.make_fragment_B(sdS)
            else:
                tdQrK_tail = None
                tdKVrQT_tail = None
                tdKVrdS_4 = None

            self.mma(
                QK_tiled_mma,
                dOV_tiled_mma,
                dOP_tiled_mma,
                QdS_tiled_mma,
                KdS_tiled_mma,
                dKV4_tiled_mma,
                dQ4_tiled_mma,
                tSrQ,
                tSrK,
                tdPrdO,
                tdPrV,
                tdKVrdOT,
                tdKVrP,
                tdQrK,
                tdQrdST,
                tdKVrQT,
                tdKVrdS,
                tdQrK_tail,
                tdKVrQT_tail,
                tdKVrdS_4,
                tStS,
                tdPtdP,
                (tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdKVtdKV4),
                (tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdQtdQ4),
                tile_count,
                sdS,
                (
                    load_mma_QdO_pipeline,
                    load_mma_K_pipeline,
                    mma_compute_S_pipeline,
                    mma_compute_dP_pipeline,
                    mma_compute_dQ_pipeline,
                    compute_mma_P_pipeline,
                    compute_mma_dS_pipeline,
                    mma_reduce_dKV_pipeline,
                ),
            )

        elif warp_idx in self.compute_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            if warp_idx == self.compute_warp_id[0]:
                tmem.allocate(self.num_tmem_alloc_cols)
            _partial_cta_sync(self.tmem_alloc_barrier.barrier_id, self.tmem_alloc_barrier.num_threads)
            tmem_ptr_base = tmem.retrieve_ptr(self.acc_dtype)

            tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdKVtdKV4, tdQtdQ4 = self.get_tmem_tensor(
                QK_tiled_mma, dOV_tiled_mma, QdS_tiled_mma, KdS_tiled_mma, dKV4_tiled_mma, dQ4_tiled_mma, tmem_ptr_base
            )

            dq_exchange = None
            if cutlass.const_expr(self.rank_split_slots):
                dq_flag, dq_partial, dq_epoch = self.rank_split_dq(mdKV_acc, max_seqlen_kv, token_idx, max_seqlen_q, tidx % Int32(128))
                dq_exchange = (dq_flag, dq_partial, dq_epoch, split_rank, peer_tiles)
            self.compute(
                tma_atom_dQ,
                tma_tensor_dQ,
                tma_atom_dQ_64,
                tma_tensor_dQ_64,
                dQ4_tiled_mma,
                tStS,
                tdPtdP,
                (tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdQtdQ4),
                sLSE,
                sSum_OdO,
                sP_store,
                sdS,
                sdS_store,
                sdQ,
                sdQ4 if not self.same_hdim_kv else None,
                sValid,
                scale_softmax,
                tile_count,
                token_idx,
                head_block_idx,
                mPoolTarget,
                topk,
                (
                    mma_compute_S_pipeline,
                    mma_compute_dP_pipeline,
                    load_compute_LSE_pipeline,
                    load_compute_sum_OdO_pipeline,
                    compute_mma_P_pipeline,
                    compute_mma_dS_pipeline,
                    mma_compute_dQ_pipeline,
                    compute_tmastore_dQ_pipeline,
                ),
                dq_exchange,
            )

            if warp_idx == self.compute_warp_id[0]:
                # Wait until every reduce warp has finished (and fenced) its
                # final dKV T2R read before freeing the TMEM columns, so the
                # dealloc cannot race those in-flight reads within the CTA.
                _partial_cta_sync(self.tmem_dealloc_barrier.barrier_id, self.tmem_dealloc_barrier.num_threads)
                cute.arch.dealloc_tmem(tmem_ptr_base, self.num_tmem_alloc_cols)

        elif warp_idx in self.reduce_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_reduce)
            _partial_cta_sync(self.tmem_alloc_barrier.barrier_id, self.tmem_alloc_barrier.num_threads)
            tmem_ptr_base = tmem.retrieve_ptr(self.acc_dtype)

            tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdKVtdKV4, tdQtdQ4 = self.get_tmem_tensor(
                QK_tiled_mma, dOV_tiled_mma, QdS_tiled_mma, KdS_tiled_mma, dKV4_tiled_mma, dQ4_tiled_mma, tmem_ptr_base
            )

            if cutlass.const_expr(self.rank_chain):
                # Chain-relay reducers walk the wave's sorted rows in the published tile order.
                reduce_rows = self.rank_sorted_view(mdKV_acc, chain_geometry, self.rank_parity(q_offset))
                self.reduce_dKV_chain(
                    (tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdKVtdKV4),
                    mdKV_acc,
                    reduce_rows,
                    max_seqlen_kv,
                    tile_count,
                    topk,
                    wave_position,
                    head_block_idx,
                    problem_shape,
                    mma_reduce_dKV_pipeline,
                    sTileOrder,
                    chain_geometry,
                )
            elif cutlass.const_expr(self.rank_shard):
                self.reduce_dKV_records(
                    (tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdKVtdKV4),
                    mdKV_acc,
                    mTopkIdxs,
                    max_seqlen_kv,
                    tile_count,
                    topk,
                    token_idx,
                    head_block_idx,
                    problem_shape,
                    mma_reduce_dKV_pipeline,
                    slot_begin,
                )
            else:
                self.reduce_dKV(
                    (tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdKVtdKV4),
                    mdKV_acc,
                    mTopkIdxs,
                    max_seqlen_kv,
                    tile_count,
                    topk,
                    token_idx,
                    head_block_idx,
                    problem_shape,
                    mma_reduce_dKV_pipeline,
                )
            # All T2R reads issued by this warp are complete here (each T2R
            # generation fences before its pipeline release);
            # signal compute warp 0 that TMEM dealloc is now safe.
            # The arrival sits inside this warp-role branch, so use the
            # unaligned form required by PTX for divergent control flow.
            self.tmem_dealloc_barrier.arrive_unaligned()

        elif warp_idx in self.load_KV_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load_KV)
            if cutlass.const_expr(self.rank_chain):
                # Chain-relay CTAs gather their wave's sorted rows in the tile order the empty warp publishes.
                gather_rows = self.rank_sorted_view(mdKV_acc, chain_geometry, self.rank_parity(q_offset))
                self.load_KV_ordered(
                    mKV,
                    gather_rows,
                    sK,
                    tile_count,
                    topk,
                    wave_position,
                    load_mma_K_pipeline,
                    sValid,
                    mTopkLength,
                    sTileOrder,
                )
            else:
                self.load_KV(
                    mKV,
                    mTopkIdxs,
                    sK,
                    tile_count,
                    topk,
                    token_idx,
                    load_mma_K_pipeline,
                    sValid,
                    mTopkLength,
                )

        else:
            cute.arch.setmaxregister_decrease(self.num_regs_empty)
            if cutlass.const_expr(self.rank_chain):
                if warp_idx == self.empty_warp_id:
                    cute.arch.griddepcontrol_wait()
                    self.rank_tile_order(mdKV_acc, chain_geometry, wave_position, tile_count, sTileOrder, tidx % Int32(32), head_blocks)
                    self.rank_order_barrier.arrive_unaligned()
                    cute.arch.sync_warp()
                    self.rank_chain_acquire_warp(mdKV_acc, chain_geometry, wave_position, head_block_idx, head_blocks, tile_count, sTileOrder)
            if cutlass.const_expr(self.rank_shard and self.rank_bits_in_main):
                if warp_idx == self.empty_warp_id and head_block_idx == Int32(0):
                    cute.arch.griddepcontrol_wait()
                    self.rank_mark_next_wave(mdKV_acc, mTopkRows, mTopkLength, max_seqlen_kv, max_seqlen_q, q_offset, wave_idx, tidx % Int32(32), split_rank)

    @cute.jit
    def load(
        self,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        tma_tensor_Q: cute.Tensor,
        tma_atom_dO: cute.CopyAtom,
        tma_tensor_dO: cute.Tensor,
        mLSE: cute.Tensor,
        mSum_OdO: cute.Tensor,
        sQ: cute.Tensor,
        sdO: cute.Tensor,
        sLSE: cute.Tensor,
        sSum_OdO: cute.Tensor,
        token_idx: Int32,
        head_block_idx: Int32,
        pipelines,
    ):
        """Stage one query's Q, dO, LSE, and OdO values for computation."""
        tidx, _, _ = cute.arch.thread_idx()
        _, _, batch_idx = cute.arch.block_idx()
        local_tidx = tidx % self.threads_per_warp

        load_mma_QdO_pipeline, load_compute_LSE_pipeline, load_compute_sum_OdO_pipeline = pipelines
        load_mma_QdO_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_mma_QdO_stage)

        # (bM, bK, RestM, RestK, (M, B))
        gQ = cute.local_tile(tma_tensor_Q, cute.select(self.QK_mma_tiler, mode=[0, 2]), (None, None, (token_idx, batch_idx)))
        gdO = cute.local_tile(tma_tensor_dO, cute.select(self.dOV_mma_tiler, mode=[0, 2]), (None, None, (token_idx, batch_idx)))

        QK_thr_mma = QK_tiled_mma.get_slice(0)
        tSgQ = QK_thr_mma.partition_A(gQ)
        tQsQ, tQgQ_mkl = cpasync.tma_partition(tma_atom_Q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(tSgQ, 0, 3))

        dOV_thr_mma = dOV_tiled_mma.get_slice(0)
        tdPgdO = dOV_thr_mma.partition_A(gdO)
        tdPsdO, tdPgdO_mkl = cpasync.tma_partition(tma_atom_dO, 0, cute.make_layout(1), cute.group_modes(sdO, 0, 3), cute.group_modes(tdPgdO, 0, 3))

        # Load Q and dO
        load_mma_QdO_pipeline.producer_acquire(load_mma_QdO_producer_state)
        tma_barrier = load_mma_QdO_pipeline.producer_get_barrier(load_mma_QdO_producer_state)
        cute.copy(
            tma_atom_Q,
            tQgQ_mkl[None, head_block_idx, 0],
            tQsQ[None, load_mma_QdO_producer_state.index],
            tma_bar_ptr=tma_barrier,
        )

        # Load dO
        cute.copy(
            tma_atom_dO,
            tdPgdO_mkl[None, head_block_idx, 0],
            tdPsdO[None, load_mma_QdO_producer_state.index],
            tma_bar_ptr=tma_barrier,
        )
        load_mma_QdO_producer_state.advance()

        lse_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_compute_LSE_stage)
        sum_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_compute_sum_OdO_stage)
        async_copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
            self.acc_dtype,
            num_bits_per_copy=64,
        )
        async_tiled_copy = cute.make_tiled_copy_tv(
            async_copy_atom,
            cute.make_layout(32, stride=1),
            cute.make_layout(2, stride=1),
        )
        thr_async_copy = async_tiled_copy.get_slice(local_tidx)
        gLSE = cute.flat_divide(mLSE, (self.block_tile,))
        gSum_OdO = cute.flat_divide(mSum_OdO, (self.block_tile,))
        head_offset = local_tidx * 2
        valid_heads = mLSE.shape[0] - head_block_idx * self.block_tile
        if cutlass.const_expr(self.rank_chain):
            # Wait before triggering: the next wave's rank_setup_a then starts only after every CTA of this grid
            # observed rank_setup_b's completion, which its pre-wait accesses rely on (dsa_bwd_sm100_rank_chain_m64).
            # The scaled LSE and O.dO this warp loads are written by rank_setup_a, which completed before
            # rank_setup_b let this grid launch.
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        load_compute_LSE_pipeline.producer_acquire(lse_state)
        gLSE_copy = thr_async_copy.partition_S(gLSE[None, head_block_idx, (token_idx, batch_idx)])
        sLSE_copy = thr_async_copy.partition_D(sLSE)
        if head_offset < valid_heads:
            cute.copy(async_copy_atom, gLSE_copy[None, 0], sLSE_copy[None, 0, lse_state.index])
        else:
            sLSE[head_offset, lse_state.index] = Float32(float("-inf"))
            sLSE[head_offset + 1, lse_state.index] = Float32(float("-inf"))
        load_compute_LSE_pipeline.producer_commit(lse_state)

        load_compute_sum_OdO_pipeline.producer_acquire(sum_state)
        gSum_copy = thr_async_copy.partition_S(gSum_OdO[None, head_block_idx, (token_idx, batch_idx)])
        sSum_copy = thr_async_copy.partition_D(sSum_OdO)
        if head_offset < valid_heads:
            cute.copy(async_copy_atom, gSum_copy[None, 0], sSum_copy[None, 0, sum_state.index])
        else:
            sSum_OdO[head_offset, sum_state.index] = Float32(0.0)
            sSum_OdO[head_offset + 1, sum_state.index] = Float32(0.0)
        load_compute_sum_OdO_pipeline.producer_commit(sum_state)

    @cute.jit
    def _copy_kv_row(
        self,
        mKV: cute.Tensor,
        topk_idx: Int32,
        row_is_valid: cutlass.Boolean,
        batch_idx: Int32,
        tile_sK: cute.Tensor,
        local_tidx: Int32,
        async_copy_atom: cute.CopyAtom,
        async_thr_copy: cute.TiledCopy,
    ):
        """Issue predicated global-to-shared copies for one indexed KV row."""
        gK_row = mKV[topk_idx, None, (0, batch_idx)]
        tile_gK = cute.composition(gK_row, cute.make_layout(tile_sK.shape))
        pred_sK = tile_sK[None, local_tidx // 8]
        pred_tSsK = async_thr_copy.partition_D(pred_sK)
        load_pred = cute.make_fragment_like(pred_tSsK[(0, None), None], cutlass.Boolean)
        load_pred.fill(row_is_valid)
        if cutlass.const_expr(self.head_dim == 512):
            for j in cutlass.range_constexpr(2):
                group_idx = j * 4 + local_tidx // 8
                cur_gK = tile_gK[None, group_idx]
                cur_sK = tile_sK[None, group_idx]
                tSgK = async_thr_copy.partition_S(cur_gK)
                tSsK = async_thr_copy.partition_D(cur_sK)
                cute.copy(async_copy_atom, tSgK, tSsK, pred=load_pred)
        else:
            for j in cutlass.range_constexpr(2):
                group_idx = j * 4 + local_tidx // 8
                cur_gK = tile_gK[None, group_idx]
                cur_sK = tile_sK[None, group_idx]
                tSgK = async_thr_copy.partition_S(cur_gK)
                tSsK = async_thr_copy.partition_D(cur_sK)
                cute.copy(async_copy_atom, tSgK, tSsK, pred=load_pred)

            cur_gK = tile_gK[None, 8]
            cur_sK = tile_sK[None, 8]
            tSgK = async_thr_copy.partition_S(cur_gK)
            tSsK = async_thr_copy.partition_D(cur_sK)
            if local_tidx < 8:
                cute.copy(async_copy_atom, tSgK, tSsK, pred=load_pred)

    @cute.jit
    def _zero_kv_row(
        self,
        tile_sK: cute.Tensor,
        local_tidx: Int32,
    ):
        if cutlass.const_expr(self.head_dim == 512):
            for j in cutlass.range_constexpr(2):
                group_idx = j * 4 + local_tidx // 8
                cur_sK = tile_sK[None, group_idx]
                cur_sK = cute.flat_divide(cur_sK, (8,))  # (8, 8)
                cur_sK = cur_sK[None, local_tidx % 8]
                cur_sK.fill(0.0)
        else:
            for j in cutlass.range_constexpr(2):
                group_idx = j * 4 + local_tidx // 8
                cur_sK = tile_sK[None, group_idx]
                cur_sK = cute.flat_divide(cur_sK, (8,))  # (8, 8)
                cur_sK = cur_sK[None, local_tidx % 8]
                cur_sK.fill(0.0)

            cur_sK = tile_sK[None, 8]
            cur_sK = cute.flat_divide(cur_sK, (8,))  # (8, 8)
            cur_sK = cur_sK[None, local_tidx % 8]
            if local_tidx < 8:
                cur_sK.fill(0.0)

    @cute.jit
    def _load_tile_topk_idx(
        self,
        mTopkIdxs: cute.Tensor,
        tile_index: Int32,
        local_warp_idx: Int32,
        lane: Int32,
        token_idx: Int32,
        batch_idx: Int32,
        bound: Int32 = None,
    ) -> Int32:
        """Lane i (< rows_per_warp) holds the top-k index of this warp's i-th row; -1 otherwise (or at ``bound``)."""
        rows_per_warp = self.block_tile // self.num_load_KV_warps
        topk_idx = Int32(-1)
        if lane < rows_per_warp:
            global_idx = tile_index * self.block_tile + lane * self.num_load_KV_warps + local_warp_idx
            limit = self.max_topk
            if cutlass.const_expr(bound is not None):
                limit = bound
            if global_idx < limit:
                topk_idx = mTopkIdxs[global_idx, (token_idx, batch_idx)]
        return topk_idx

    @cute.jit
    def _load_kv_rows(
        self,
        mKV: cute.Tensor,
        sK_slice: cute.Tensor,
        sValid_slice: cute.Tensor,
        idx_reg: Int32,
        tile_index: Int32,
        topk: Int32,
        mTopkLength: Optional[cute.Tensor],
        is_first: bool,
        local_tidx: Int32,
        local_warp_idx: Int32,
        async_copy_atom: cute.CopyAtom,
        async_thr_copy: cute.TiledCopy,
        token_idx: Int32,
    ):
        """Load one tile of KV rows into sK_slice. Compile-time specialization via is_first."""
        _, _, batch_idx = cute.arch.block_idx()

        rows_per_warp = self.block_tile // self.num_load_KV_warps
        # Each of the first rows_per_warp lanes already owns one sparse row's
        # index.  Validate it once in its owning lane and use a ballot to pack
        # the per-row mask, rather than rebuilding the same predicate in every
        # lane for every iteration of the fully-unrolled copy loop.
        lane_idx = tile_index * self.block_tile + local_tidx * self.num_load_KV_warps + local_warp_idx
        if cutlass.const_expr(mTopkLength is not None and not is_first):
            lane_is_valid = idx_reg >= 0 and idx_reg < mKV.shape[0]
        else:
            lane_is_valid = lane_idx < topk and idx_reg >= 0 and idx_reg < mKV.shape[0]

        valid_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(lane_is_valid))
        for i in range(rows_per_warp):
            row = i * self.num_load_KV_warps + local_warp_idx
            row_idx = tile_index * self.block_tile + row
            tile_sK = sK_slice[row, (None, None)]
            topk_idx = cute.arch.shuffle_sync(idx_reg, i)
            if cutlass.const_expr(mTopkLength is not None and not is_first):
                row_is_valid = topk_idx >= 0 and topk_idx < mKV.shape[0]
            else:
                row_is_valid = row_idx < topk and topk_idx >= 0 and topk_idx < mKV.shape[0]

            self._copy_kv_row(mKV, topk_idx, row_is_valid, batch_idx, tile_sK, local_tidx, async_copy_atom, async_thr_copy)

        # Each load warp publishes one 16-bit mask for its interleaved rows.
        # Compute keeps the two masks it needs in registers for the fragment.
        if local_tidx == 0:
            sValid_slice[local_warp_idx] = valid_bits

    @cute.jit
    def load_KV(
        self,
        mKV: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        sK: cute.Tensor,
        tile_count: Int32,
        topk: Int32,
        token_idx: Int32,
        load_mma_K_pipeline,
        sValid: cute.Tensor,
        mTopkLength: Optional[cute.Tensor],
    ):
        """Gather one query's sparse KV rows into the staged K buffer."""
        tidx, _, _ = cute.arch.thread_idx()
        _, _, batch_idx = cute.arch.block_idx()
        local_tidx = tidx % self.threads_per_warp
        local_warp_idx = tidx // self.threads_per_warp

        async_copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.element_dtype,
            num_bits_per_copy=128,
        )
        thr_layout = cute.make_layout((8,))
        val_layout = cute.make_layout((8,))
        async_tiled_copy = cute.make_tiled_copy_tv(async_copy_atom, thr_layout, val_layout)
        async_thr_copy = async_tiled_copy.get_slice(local_tidx % 8)

        load_mma_K_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.load_mma_K_stage)
        tile_index = tile_count - 1
        full_tiles = (topk % self.block_tile) == 0
        bound = None
        if cutlass.const_expr(self.rank_split_slots):
            bound = topk
        idx_reg = self._load_tile_topk_idx(mTopkIdxs, tile_index, local_warp_idx, local_tidx, token_idx, batch_idx, bound)
        load_mma_K_pipeline.producer_acquire(load_mma_K_producer_state)
        sK_slice = sK[(None, None), 0, (None, None), load_mma_K_producer_state.index]
        sK_slice = cute.composition(sK_slice, cute.make_layout((self.block_tile, self.head_dim)))
        sValid_slice = sValid[None, 0]

        if full_tiles:
            self._load_kv_rows(
                mKV,
                sK_slice,
                sValid_slice,
                idx_reg,
                tile_index,
                topk,
                mTopkLength,
                is_first=False,
                local_tidx=local_tidx,
                local_warp_idx=local_warp_idx,
                async_copy_atom=async_copy_atom,
                async_thr_copy=async_thr_copy,
                token_idx=token_idx,
            )
        else:
            self._load_kv_rows(
                mKV,
                sK_slice,
                sValid_slice,
                idx_reg,
                tile_index,
                topk,
                mTopkLength,
                is_first=True,
                local_tidx=local_tidx,
                local_warp_idx=local_warp_idx,
                async_copy_atom=async_copy_atom,
                async_thr_copy=async_thr_copy,
                token_idx=token_idx,
            )

        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_view_async_shared()
        _partial_cta_sync(self.load_KV_sync_barrier.barrier_id, self.load_KV_sync_barrier.num_threads)
        load_mma_K_pipeline.producer_commit(load_mma_K_producer_state)
        load_mma_K_producer_state.advance()
        if tile_index > 0:
            idx_reg = self._load_tile_topk_idx(mTopkIdxs, tile_index - 1, local_warp_idx, local_tidx, token_idx, batch_idx, bound)
        tile_index -= 1

        while tile_index >= 0:
            load_mma_K_pipeline.producer_acquire(load_mma_K_producer_state)
            sK_slice = sK[(None, None), 0, (None, None), load_mma_K_producer_state.index]
            sK_slice = cute.composition(sK_slice, cute.make_layout((self.block_tile, self.head_dim)))
            sValid_slice = sValid[None, 0]

            self._load_kv_rows(
                mKV,
                sK_slice,
                sValid_slice,
                idx_reg,
                tile_index,
                topk,
                mTopkLength,
                is_first=False,
                local_tidx=local_tidx,
                local_warp_idx=local_warp_idx,
                async_copy_atom=async_copy_atom,
                async_thr_copy=async_thr_copy,
                token_idx=token_idx,
            )

            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_view_async_shared()
            _partial_cta_sync(self.load_KV_sync_barrier.barrier_id, self.load_KV_sync_barrier.num_threads)
            load_mma_K_pipeline.producer_commit(load_mma_K_producer_state)
            load_mma_K_producer_state.advance()
            if tile_index > 0:
                idx_reg = self._load_tile_topk_idx(mTopkIdxs, tile_index - 1, local_warp_idx, local_tidx, token_idx, batch_idx, bound)
            tile_index -= 1

    @cute.jit
    def mma(
        self,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        dOP_tiled_mma: cute.TiledMma,
        QdS_tiled_mma: cute.TiledMma,
        KdS_tiled_mma: cute.TiledMma,
        dKV4_tiled_mma: Optional[cute.TiledMma],
        dQ4_tiled_mma: Optional[cute.TiledMma],
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        tdPrdO: cute.Tensor,
        tdPrV: cute.Tensor,
        tdKVrdOT: cute.Tensor,
        tdKVrP: cute.Tensor,
        tdQrK: cute.Tensor,
        tdQrdST: cute.Tensor,
        tdKVrQT: cute.Tensor,
        tdKVrdS: cute.Tensor,
        tdQrK_tail: Optional[cute.Tensor],
        tdKVrQT_tail: Optional[cute.Tensor],
        tdKVrdS_4: Optional[cute.Tensor],
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        tdKVtdKV: Tuple,
        tdQtdQ: Tuple,
        tile_count: Int32,
        sdS: cute.Tensor,
        pipelines,
    ):
        """Issue backward GEMMs and order TMEM reuse while traversing KV tiles in reverse."""
        (
            load_mma_QdO_pipeline,
            load_mma_K_pipeline,
            mma_compute_S_pipeline,
            mma_compute_dP_pipeline,
            mma_compute_dQ_pipeline,
            compute_mma_P_pipeline,
            compute_mma_dS_pipeline,
            mma_reduce_dKV_pipeline,
        ) = pipelines
        tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdKVtdKV4 = tdKVtdKV
        tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdQtdQ4 = tdQtdQ

        load_mma_QdO_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_mma_QdO_stage)
        load_mma_K_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_mma_K_stage)
        mma_compute_S_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_compute_S_stage)
        mma_compute_dP_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_compute_dP_stage)
        mma_compute_dQ_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_compute_dQ_stage)
        compute_mma_P_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.compute_mma_P_stage)
        compute_mma_dS_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.compute_mma_dS_stage)
        mma_reduce_dKV_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.mma_reduce_dKV_stage)

        load_mma_QdO_pipeline.consumer_wait(load_mma_QdO_consumer_state)
        mma_compute_dQ_pipeline.producer_acquire(mma_compute_dQ_producer_state)

        tile_index = tile_count - 1
        is_first_mma = True
        # The first S = QK^T is issued before the loop; D576 always, D512 with the pipelined schedule.
        if cutlass.const_expr(self.pipelined_qk or not self.same_hdim_kv):
            load_mma_K_pipeline.consumer_wait(load_mma_K_consumer_state)
            mma_compute_S_pipeline.producer_acquire(mma_compute_S_producer_state)
            # Gemm S = Q @ K
            QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tSrQ, mode=[2]), unroll=4):
                cute.gemm(
                    QK_tiled_mma,
                    tStS,
                    tSrQ[None, None, k_block, load_mma_QdO_consumer_state.index],
                    tSrK[None, None, k_block, load_mma_K_consumer_state.index],
                    tStS,
                )
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            mma_compute_S_pipeline.producer_commit(mma_compute_S_producer_state)
            mma_compute_S_producer_state.advance()

        while tile_index >= 0:
            if cutlass.const_expr(self.same_hdim_kv and not self.pipelined_qk):
                load_mma_K_pipeline.consumer_wait(load_mma_K_consumer_state)
                mma_compute_S_pipeline.producer_acquire(mma_compute_S_producer_state)
                # Gemm S = Q @ K
                QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_block in cutlass.range(0, cute.size(tSrQ, mode=[2]), unroll=4):
                    cute.gemm(
                        QK_tiled_mma,
                        tStS,
                        tSrQ[None, None, k_block, load_mma_QdO_consumer_state.index],
                        tSrK[None, None, k_block, load_mma_K_consumer_state.index],
                        tStS,
                    )
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                mma_compute_S_pipeline.producer_commit(mma_compute_S_producer_state)
                mma_compute_S_producer_state.advance()

            # Gemm dP = dO @ V
            mma_compute_dP_pipeline.producer_acquire(mma_compute_dP_producer_state)
            dOV_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdPrdO, mode=[2]), unroll=4):
                cute.gemm(
                    dOV_tiled_mma,
                    tdPtdP,
                    tdPrdO[None, None, k_block, load_mma_QdO_consumer_state.index],
                    tdPrV[None, None, k_block, load_mma_K_consumer_state.index],
                    tdPtdP,
                )
                dOV_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            mma_compute_dP_pipeline.producer_commit(mma_compute_dP_producer_state)
            mma_compute_dP_producer_state.advance()

            # Gemm dKV = dO @ P part1
            compute_mma_P_pipeline.consumer_wait(compute_mma_P_consumer_state)
            mma_reduce_dKV_pipeline.producer_acquire(mma_reduce_dKV_producer_state)

            # dKV0
            # Wait for the reduce warps to finish the T2R of dKV2/dKV3 from
            # the previous iteration before overwriting their TMEM columns:
            # dKV0 aliases dKV2 and dKV1 aliases dKV3, and the producer_acquire
            # above only orders against the consumer_release from two
            # generations back (the dKV4 generation), not against the dKV2/dKV3
            # reads of the previous generation.
            if cutlass.const_expr(not self.same_hdim_kv):
                if not is_first_mma:
                    _partial_cta_sync(self.t2r_dKV23_done_barrier.barrier_id, self.t2r_dKV23_done_barrier.num_threads)
            if cutlass.const_expr(self.same_hdim_kv):
                if not is_first_mma:
                    _partial_cta_sync(self.t2r_dKV4_done_barrier.barrier_id, self.t2r_dKV4_done_barrier.num_threads)
            dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrP, mode=[2]), unroll=2):
                cute.gemm(
                    dOP_tiled_mma,
                    tdKVtdKV0,
                    tdKVrdOT[None, None, 0, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrP[None, None, k_block, compute_mma_P_consumer_state.index],
                    tdKVtdKV0,
                )
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # dKV1
            dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrP, mode=[2]), unroll=2):
                cute.gemm(
                    dOP_tiled_mma,
                    tdKVtdKV1,
                    tdKVrdOT[None, None, 1, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrP[None, None, k_block, compute_mma_P_consumer_state.index],
                    tdKVtdKV1,
                )
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            compute_mma_dS_pipeline.consumer_wait(compute_mma_dS_consumer_state)

            # Gemm dQ = K @ dS

            # dQ0
            KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
            for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                cute.gemm(
                    KdS_tiled_mma,
                    tdQtdQ0,
                    tdQrK[None, None, 0, k_block, load_mma_K_consumer_state.index],
                    tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdQtdQ0,
                )
                KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # dQ1
            KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
            for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                cute.gemm(
                    KdS_tiled_mma,
                    tdQtdQ1,
                    tdQrK[None, None, 1, k_block, load_mma_K_consumer_state.index],
                    tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdQtdQ1,
                )
                KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # dQ2
            KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
            for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                cute.gemm(
                    KdS_tiled_mma,
                    tdQtdQ2,
                    tdQrK[None, None, 2, k_block, load_mma_K_consumer_state.index],
                    tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdQtdQ2,
                )
                KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # dQ3
            KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
            for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                cute.gemm(
                    KdS_tiled_mma,
                    tdQtdQ3,
                    tdQrK[None, None, 3, k_block, load_mma_K_consumer_state.index],
                    tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdQtdQ3,
                )
                KdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # dQ4 (tail 64 cols: K[512:575] @ dS^T)
            if cutlass.const_expr(not self.same_hdim_kv):
                dQ4_tiled_mma.set(tcgen05.Field.ACCUMULATE, not is_first_mma)
                for k_block in cutlass.range(0, cute.size(tdQrdST, mode=[2]), unroll=2):
                    cute.gemm(
                        dQ4_tiled_mma,
                        tdQtdQ4,
                        tdQrK_tail[None, None, 0, k_block, load_mma_K_consumer_state.index],
                        tdQrdST[None, None, k_block, compute_mma_dS_consumer_state.index],
                        tdQtdQ4,
                    )
                    dQ4_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # KV is used
            load_mma_K_pipeline.consumer_release(load_mma_K_consumer_state)
            load_mma_K_consumer_state.advance()
            if cutlass.const_expr(self.pipelined_qk):
                # dQ is complete after the last tile's KdS MMAs: hand it to the compute warps early.
                if tile_index == 0:
                    mma_compute_dQ_pipeline.producer_commit(mma_compute_dQ_producer_state)

            # Q and dS are independent of K. Finish every K-consuming dQ
            # fragment first so the loader can fetch the next KV tile while
            # these UMMAs and the reducer continue.
            QdS_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            for k_block in cutlass.range(0, cute.size(tdKVrdS, mode=[2]), unroll=2):
                cute.gemm(
                    QdS_tiled_mma,
                    tdKVtdKV0,
                    tdKVrQT[None, None, 0, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrdS[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdKVtdKV0,
                )
            for k_block in cutlass.range(0, cute.size(tdKVrdS, mode=[2]), unroll=2):
                cute.gemm(
                    QdS_tiled_mma,
                    tdKVtdKV1,
                    tdKVrQT[None, None, 1, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrdS[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdKVtdKV1,
                )
            mma_reduce_dKV_pipeline.producer_commit(mma_reduce_dKV_producer_state)
            mma_reduce_dKV_producer_state.advance()

            # Gemm dKV4 = Q^T[512:575] @ dS (round 1.5, only GEMM5, no GEMM3)
            # dKV4 occupies the now-dead S/dP columns, disjoint from dKV0/1.
            # The P wait above proves compute has consumed S; the loop-carried
            # dKV4 T2R barrier orders these columns before the next S.
            if cutlass.const_expr(not self.same_hdim_kv):
                mma_reduce_dKV_pipeline.producer_acquire(mma_reduce_dKV_producer_state)
                dKV4_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_block in cutlass.range(0, cute.size(tdKVrdS_4, mode=[2]), unroll=2):
                    cute.gemm(
                        dKV4_tiled_mma,
                        tdKVtdKV4,
                        tdKVrQT_tail[None, None, 0, k_block, load_mma_QdO_consumer_state.index],
                        tdKVrdS_4[None, None, k_block, compute_mma_dS_consumer_state.index],
                        tdKVtdKV4,
                    )
                    dKV4_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                # Publish dKV4 to the reducer after acquiring its pipeline phase.
                mma_reduce_dKV_pipeline.producer_commit(mma_reduce_dKV_producer_state)
                mma_reduce_dKV_producer_state.advance()

            # Gemm dKV = dO @ P part2
            # dKV2/dKV3 alias dKV0/dKV1.  dKV4 is disjoint in the D576
            # specialization, so both paths wait for the dKV0/1 T2R here.
            _partial_cta_sync(self.t2r_dKV01_done_barrier.barrier_id, self.t2r_dKV01_done_barrier.num_threads)
            mma_reduce_dKV_pipeline.producer_acquire(mma_reduce_dKV_producer_state)
            # dKV2
            dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrP, mode=[2]), unroll=2):
                cute.gemm(
                    dOP_tiled_mma,
                    tdKVtdKV2,
                    tdKVrdOT[None, None, 2, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrP[None, None, k_block, compute_mma_P_consumer_state.index],
                    tdKVtdKV2,
                )
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # dKV3
            dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_block in cutlass.range(0, cute.size(tdKVrP, mode=[2]), unroll=2):
                cute.gemm(
                    dOP_tiled_mma,
                    tdKVtdKV3,
                    tdKVrdOT[None, None, 3, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrP[None, None, k_block, compute_mma_P_consumer_state.index],
                    tdKVtdKV3,
                )
                dOP_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # P is used
            compute_mma_P_pipeline.consumer_release(compute_mma_P_consumer_state)
            compute_mma_P_consumer_state.advance()

            # Issue the next tile's S = QK^T here (D576 always, D512 with the pipelined schedule). With the
            # pipelined schedule the D576 dKV tail does not share S's TMEM, so S(t+1) does not wait for its T2R.
            if cutlass.const_expr(self.pipelined_qk or not self.same_hdim_kv):
                if tile_index > 0:
                    if cutlass.const_expr(not self.pipelined_qk):
                        _partial_cta_sync(self.t2r_dKV4_done_barrier.barrier_id, self.t2r_dKV4_done_barrier.num_threads)
                    load_mma_K_pipeline.consumer_wait(load_mma_K_consumer_state)
                    mma_compute_S_pipeline.producer_acquire(mma_compute_S_producer_state)
                    # Gemm S = Q @ K
                    QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k_block in cutlass.range(0, cute.size(tSrQ, mode=[2]), unroll=4):
                        cute.gemm(
                            QK_tiled_mma,
                            tStS,
                            tSrQ[None, None, k_block, load_mma_QdO_consumer_state.index],
                            tSrK[None, None, k_block, load_mma_K_consumer_state.index],
                            tStS,
                        )
                        QK_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                    mma_compute_S_pipeline.producer_commit(mma_compute_S_producer_state)
                    mma_compute_S_producer_state.advance()

            # Gemm dKV = Q @ dS
            # dKV2
            for k_block in cutlass.range(0, cute.size(tdKVrdS, mode=[2]), unroll=2):
                cute.gemm(
                    QdS_tiled_mma,
                    tdKVtdKV2,
                    tdKVrQT[None, None, 2, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrdS[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdKVtdKV2,
                )
            # dKV3
            for k_block in cutlass.range(0, cute.size(tdKVrdS, mode=[2]), unroll=2):
                cute.gemm(
                    QdS_tiled_mma,
                    tdKVtdKV3,
                    tdKVrQT[None, None, 3, k_block, load_mma_QdO_consumer_state.index],
                    tdKVrdS[None, None, k_block, compute_mma_dS_consumer_state.index],
                    tdKVtdKV3,
                )

            mma_reduce_dKV_pipeline.producer_commit(mma_reduce_dKV_producer_state)
            mma_reduce_dKV_producer_state.advance()

            # dS is used
            compute_mma_dS_pipeline.consumer_release(compute_mma_dS_consumer_state)
            compute_mma_dS_consumer_state.advance()

            is_first_mma = False
            tile_index -= 1

        if cutlass.const_expr(self.pipelined_qk):
            # dQ was committed inside the loop; only the last T2R barrier of the dKV pipeline remains.
            if cutlass.const_expr(self.same_hdim_kv):
                _partial_cta_sync(self.t2r_dKV4_done_barrier.barrier_id, self.t2r_dKV4_done_barrier.num_threads)
            else:
                _partial_cta_sync(self.t2r_dKV23_done_barrier.barrier_id, self.t2r_dKV23_done_barrier.num_threads)
        else:
            # The final tile has no next S iteration to consume this arrival.
            _partial_cta_sync(self.t2r_dKV4_done_barrier.barrier_id, self.t2r_dKV4_done_barrier.num_threads)
            if cutlass.const_expr(not self.same_hdim_kv):
                # Balance the reduce warps' final t2r_dKV23_done arrive (the
                # in-loop wait is skipped on the first iteration).
                _partial_cta_sync(self.t2r_dKV23_done_barrier.barrier_id, self.t2r_dKV23_done_barrier.num_threads)

            mma_compute_dQ_pipeline.producer_commit(mma_compute_dQ_producer_state)
            mma_compute_dQ_producer_state.advance()

        # Q and dO is used
        load_mma_QdO_pipeline.consumer_release(load_mma_QdO_consumer_state)
        load_mma_QdO_consumer_state.advance()

    @cute.jit
    def compute(
        self,
        tma_atom_dQ: cute.CopyAtom,
        tma_tensor_dQ: cute.Tensor,
        tma_atom_dQ_64: Optional[cute.CopyAtom],
        tma_tensor_dQ_64: Optional[cute.Tensor],
        dQ4_tiled_mma: Optional[cute.TiledMma],
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        tdQtdQ: Tuple,
        sLSE: cute.Tensor,
        sSum_OdO: cute.Tensor,
        sP_store: cute.Tensor,
        sdS: cute.Tensor,
        sdS_store: cute.Tensor,
        sdQ: cute.Tensor,
        sdQ4: Optional[cute.Tensor],
        sValid: cute.Tensor,
        scale_softmax: Float32,
        tile_count: Int32,
        token_idx: Int32,
        head_block_idx: Int32,
        mPoolTarget: Optional[cute.Tensor],
        topk: Int32,
        pipelines,
        dq_exchange=None,
    ):
        """Consume staged tiles to form softmax gradients and dQ fragments (``dq_exchange``: split pairs, see ``_split_dq_exchange``)."""
        (
            mma_compute_S_pipeline,
            mma_compute_dP_pipeline,
            load_compute_LSE_pipeline,
            load_compute_sum_OdO_pipeline,
            compute_mma_P_pipeline,
            compute_mma_dS_pipeline,
            mma_compute_dQ_pipeline,
            compute_tmastore_dQ_pipeline,
        ) = pipelines

        tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdQtdQ4 = tdQtdQ

        tidx, _, _ = cute.arch.thread_idx()
        tidx_in_wg = tidx - self.compute_warp_id[0] * self.threads_per_warp
        tidx_in_warp = tidx % self.threads_per_warp

        _, _, batch_idx = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        mma_compute_S_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_compute_S_stage)
        mma_compute_dP_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_compute_dP_stage)
        mma_compute_dQ_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_compute_dQ_stage)
        compute_mma_P_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.compute_mma_P_stage)
        compute_mma_dS_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.compute_mma_dS_stage)
        load_compute_LSE_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_compute_LSE_stage)
        load_compute_sum_OdO_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.load_compute_sum_OdO_stage)
        compute_tmastore_dQ_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.compute_tmastore_dQ_stage)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)),
            self.acc_dtype,
        )

        # (((16,4),64), 1, 1):(((65536,2097152),1),0,0)
        tStS = tStS[(None, None), 0, 0]
        tdPtdP = tdPtdP[(None, None), 0, 0]

        dp_idx = tidx_in_wg % 128
        cS = cute.make_identity_tensor(cute.select(self.QK_mma_tiler, mode=[0, 1]))
        cS = cute.composition(cS, sP_store[None, None, compute_mma_P_producer_state.index].layout)
        cdP = cute.make_identity_tensor(cute.select(self.dOV_mma_tiler, mode=[0, 1]))
        cdP = cute.composition(cdP, sdS_store[None, None, compute_mma_dS_producer_state.index].layout)

        tiled_t2r_S = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
        tiled_t2r_dP = tcgen05.make_tmem_copy(tmem_load_atom, tdPtdP)
        thr_t2r_S = tiled_t2r_S.get_slice(tidx % 128)
        thr_t2r_dP = tiled_t2r_dP.get_slice(tidx % 128)

        tTR_cS = thr_t2r_S.partition_D(cS)
        tTR_sS = thr_t2r_S.partition_D(sP_store[None, None, 0])
        tTR_rS = cute.make_rmem_tensor(tTR_sS.shape, self.acc_dtype)

        tTR_tS = thr_t2r_S.partition_S(tStS)

        tTR_cdP = thr_t2r_dP.partition_D(cdP)
        tTR_sdP = thr_t2r_dP.partition_D(sdS_store[None, None, 0])
        tTR_rdP = cute.make_rmem_tensor(tTR_sdP.shape, self.acc_dtype)

        tTR_tdP = thr_t2r_dP.partition_S(tdPtdP)

        load_compute_LSE_pipeline.consumer_wait(load_compute_LSE_consumer_state)
        load_compute_sum_OdO_pipeline.consumer_wait(load_compute_sum_OdO_consumer_state)

        log2_e = Float32(math.log2(math.e))
        softmax_scale_log2_e = scale_softmax * log2_e

        smem_store_atom = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
            self.element_dtype,
        )
        smem_store_p = cute.make_tiled_copy_D(smem_store_atom, tiled_t2r_S)
        thr_smem_store_p = smem_store_p.get_slice(tidx % 128)
        # Keep the stage mode: the store slot must follow the producer state
        # when compute_mma_P_stage > 1 (slot selection happens at the copy).
        tRS_sP = thr_smem_store_p.partition_D(sP_store)
        tRS_rP = cute.make_rmem_tensor(tRS_sP[None, None, None, 0].shape, self.element_dtype)

        smem_store_ds = cute.make_tiled_copy_D(smem_store_atom, tiled_t2r_dP)
        thr_smem_store_ds = smem_store_ds.get_slice(tidx % 128)
        tRS_sdS = thr_smem_store_ds.partition_D(sdS_store)
        tRS_rdS = cute.make_rmem_tensor(tRS_sdS[None, None, None, 0].shape, self.element_dtype)

        tile_index = tile_count - 1
        while tile_index >= 0:
            mma_compute_S_pipeline.consumer_wait(mma_compute_S_consumer_state)
            compute_mma_P_pipeline.producer_acquire(compute_mma_P_producer_state)

            cute.copy(tiled_t2r_S, tTR_tS, tTR_rS)

            valid_mask0 = sValid[cute.get(tTR_cS[0], mode=[1]) % self.num_load_KV_warps, 0]
            valid_mask1 = sValid[cute.get(tTR_cS[1], mode=[1]) % self.num_load_KV_warps, 0]
            lane_half = (tidx_in_warp % 4) // 2
            valid_mask0 = valid_mask0 >> lane_half
            valid_mask1 = valid_mask1 >> lane_half

            # For this T2R layout, each group of four registers maps to the
            # same bit in two adjacent load-warp masks.  Align the masks once
            # per tile so the unrolled loop uses only constexpr bit positions.
            for i in cutlass.range_constexpr(0, cute.size(tTR_rS), 4):
                lse0 = (
                    sLSE[cute.get(tTR_cS[i], mode=[0]), load_compute_LSE_consumer_state.index],
                    sLSE[cute.get(tTR_cS[i + 1], mode=[0]), load_compute_LSE_consumer_state.index],
                )
                tTR_rS[i], tTR_rS[i + 1] = cute.arch.fma_packed_f32x2(
                    (tTR_rS[i], tTR_rS[i + 1]),
                    (softmax_scale_log2_e, softmax_scale_log2_e),
                    lse0,
                )

                lse1 = (
                    sLSE[cute.get(tTR_cS[i + 2], mode=[0]), load_compute_LSE_consumer_state.index],
                    sLSE[cute.get(tTR_cS[i + 3], mode=[0]), load_compute_LSE_consumer_state.index],
                )
                tTR_rS[i + 2], tTR_rS[i + 3] = cute.arch.fma_packed_f32x2(
                    (tTR_rS[i + 2], tTR_rS[i + 3]),
                    (softmax_scale_log2_e, softmax_scale_log2_e),
                    lse1,
                )

                row_bit = i // 2
                if (valid_mask0 & (cutlass.Uint32(1) << row_bit)) != 0:
                    tTR_rS[i] = cute.math.exp2(tTR_rS[i], fastmath=True)
                    tTR_rS[i + 2] = cute.math.exp2(tTR_rS[i + 2], fastmath=True)
                else:
                    tTR_rS[i] = Float32(0.0)
                    tTR_rS[i + 2] = Float32(0.0)

                if (valid_mask1 & (cutlass.Uint32(1) << row_bit)) != 0:
                    tTR_rS[i + 1] = cute.math.exp2(tTR_rS[i + 1], fastmath=True)
                    tTR_rS[i + 3] = cute.math.exp2(tTR_rS[i + 3], fastmath=True)
                else:
                    tTR_rS[i + 1] = Float32(0.0)
                    tTR_rS[i + 3] = Float32(0.0)

            tTR_rS_f16 = self.quantize(tTR_rS, 4)

            cute.arch.fence_view_async_tmem_load()
            # The fenced T2R above has fully consumed TMEM S and nothing below
            # reads it, so release here rather than after P is published. This
            # unbinds S's lifetime from P's publication, nothing more.
            mma_compute_S_pipeline.consumer_release(mma_compute_S_consumer_state)
            mma_compute_S_consumer_state.advance()
            _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

            # ======= stsm ============
            tRS_rP.store(smem_store_p.retile(tTR_rS_f16).load())
            if cutlass.const_expr(self.compute_mma_P_stage == 1):
                cute.copy(smem_store_p, tRS_rP, tRS_sP[None, None, None, 0])
                p_stage_written = Int32(0)
            else:
                cute.copy(smem_store_p, tRS_rP, tRS_sP[None, None, None, compute_mma_P_producer_state.index])
                p_stage_written = compute_mma_P_producer_state.index

            # Fence for shared memory
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            # Notify for P
            compute_mma_P_pipeline.producer_commit(compute_mma_P_producer_state)
            compute_mma_P_producer_state.advance()

            mma_compute_dP_pipeline.consumer_wait(mma_compute_dP_consumer_state)
            compute_mma_dS_pipeline.producer_acquire(compute_mma_dS_producer_state)

            cute.copy(tiled_t2r_dP, tTR_tdP, tTR_rdP)

            for i in cutlass.range(0, cute.size(tTR_rdP), 2, unroll_full=True):
                tTR_rdP[i], tTR_rdP[i + 1] = cute.arch.add_packed_f32x2(
                    (tTR_rdP[i], tTR_rdP[i + 1]),
                    (
                        sSum_OdO[
                            cute.get(tTR_cdP[i], mode=[0]),
                            load_compute_sum_OdO_consumer_state.index,
                        ],
                        sSum_OdO[
                            cute.get(tTR_cdP[i + 1], mode=[0]),
                            load_compute_sum_OdO_consumer_state.index,
                        ],
                    ),
                )

                tTR_rdP[i], tTR_rdP[i + 1] = cute.arch.mul_packed_f32x2((tTR_rdP[i], tTR_rdP[i + 1]), (tTR_rS[i], tTR_rS[i + 1]))

            tTR_rdP_f16 = self.quantize(tTR_rdP, 4, scale_softmax)

            cute.arch.fence_view_async_tmem_load()
            _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

            mma_compute_dP_pipeline.consumer_release(mma_compute_dP_consumer_state)
            mma_compute_dP_consumer_state.advance()

            tRS_rdS.store(smem_store_ds.retile(tTR_rdP_f16).load())
            if cutlass.const_expr(self.compute_mma_dS_stage == 1):
                cute.copy(smem_store_ds, tRS_rdS, tRS_sdS[None, None, None, 0])
            else:
                cute.copy(smem_store_ds, tRS_rdS, tRS_sdS[None, None, None, compute_mma_dS_producer_state.index])

            # Fence for shared memory
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )

            compute_mma_dS_pipeline.producer_commit(compute_mma_dS_producer_state)
            compute_mma_dS_producer_state.advance()
            if cutlass.const_expr(mPoolTarget is not None):
                sP_chunks = cute.zipped_divide(sP_store[None, None, p_stage_written], (8, 1))
                chunks_per_half = self.block_tile // 16
                slot = tidx_in_wg // 2
                chunk_base = (tidx_in_wg % 2) * chunks_per_half
                rP_chunk = cute.make_rmem_tensor(sP_chunks[None, (0, 0)].shape, self.element_dtype)
                pool_mass = Float32(0.0)
                for _k in cutlass.range_constexpr(chunks_per_half):
                    cute.autovec_copy(sP_chunks[None, (chunk_base + _k, slot)], rP_chunk)
                    for _e in cutlass.range_constexpr(8):
                        pool_mass = pool_mass + Float32(rP_chunk[_e])
                for _o in (1, 2, 4) if self.pool_size == 4 else (1, 2, 4, 8, 16):
                    pool_mass = pool_mass + cute.arch.shuffle_sync_bfly(pool_mass, offset=_o, mask=-1, mask_and_clamp=31)
                threads_per_pool = 2 * self.pool_size
                pool_index = tile_index * (self.block_tile // self.pool_size) + tidx_in_wg // threads_per_pool
                pooled_limit = topk - topk % self.pool_size
                if tidx_in_wg % threads_per_pool == 0 and pool_index < cute.size(mPoolTarget.shape[0]) and pool_index * self.pool_size < pooled_limit:
                    target_ptr = mPoolTarget.iterator + cute.crd2idx((pool_index, (token_idx, batch_idx)), mPoolTarget.layout)
                    cute.arch.atomic_add(target_ptr.llvm_ptr, pool_mass)

            tile_index -= 1

        load_compute_LSE_pipeline.consumer_release(load_compute_LSE_consumer_state)
        load_compute_sum_OdO_pipeline.consumer_release(load_compute_sum_OdO_consumer_state)

        # Store dQ
        tdQtdQ_blocks = (tdQtdQ0[(None, None), 0, 0], tdQtdQ1[(None, None), 0, 0], tdQtdQ2[(None, None), 0, 0], tdQtdQ3[(None, None), 0, 0])

        # (512, 64)
        gdQ = cute.local_tile(tma_tensor_dQ, cute.select(self.KdS_mma_tiler, mode=[0, 1]), (None, None, (token_idx, batch_idx)))

        dp_idx = tidx % 128
        wg_idx = (tidx % (self.num_compute_warps * self.threads_per_warp)) // 128

        if cutlass.const_expr(dq_exchange is not None):
            if dq_exchange[3] == Int32(0) and dq_exchange[4] > Int32(0):
                observed = _rank_flag_acquire(dq_exchange[0])
                while observed < dq_exchange[2]:
                    observed = _rank_flag_acquire(dq_exchange[0])
        mma_compute_dQ_pipeline.consumer_wait(mma_compute_dQ_consumer_state)

        # Each sub-tile stages through its own region of the (dead) K buffer,
        # so a store never waits on the previous store's SMEM read.
        for i in cutlass.range_constexpr(self.num_dq_blocks):
            # sdQ: ((64,2),(8,8),(1,1))
            sdQ_slice = sdQ[None, None, i]
            # (128, 64)
            gdQ_i = gdQ[None, None, i, head_block_idx]
            tdQsdQ, tdQgdQ_mkl = cpasync.tma_partition(
                tma_atom_dQ,
                0,
                cute.make_layout(1),
                cute.group_modes(sdQ_slice, 0, 2),
                cute.group_modes(gdQ_i, 0, 2),
            )
            if warp_idx == self.compute_warp_id[0]:
                compute_tmastore_dQ_pipeline.producer_acquire()
            # Wait in all threads for the acquire to complete
            _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

            self.store_dQ(
                tma_atom_dQ,
                sdQ_slice,
                tdQsdQ,
                tdQgdQ_mkl,
                tdQtdQ_blocks[i],
                dp_idx,
                warp_idx,
                dq_exchange,
                i * 16,
            )

            if warp_idx == self.compute_warp_id[0]:
                compute_tmastore_dQ_pipeline.producer_commit()
            _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)
            compute_tmastore_dQ_producer_state.advance()

        # Store dQ4 (tail 64 cols)
        if cutlass.const_expr(not self.same_hdim_kv):
            if cutlass.const_expr(self.pipelined_qk):
                # dQ4 stages through sP and dQ is committed early: wait until the last tile's dKV MMAs released P.
                compute_mma_P_pipeline.producer_acquire(compute_mma_P_producer_state)
            tdQtdQ4 = tdQtdQ4[(None, None), 0, 0]
            gdQ4 = cute.local_tile(tma_tensor_dQ_64, cute.select(self.dQ4_mma_tiler, mode=[0, 1]), (None, None, (token_idx, batch_idx)))
            gdQ4 = gdQ4[None, None, 8, head_block_idx]

            sdQ4_slice = sdQ4[None, None, 0]

            tdQsdQ4, tdQgdQ4_mkl = cpasync.tma_partition(
                tma_atom_dQ_64,
                0,
                cute.make_layout(1),
                cute.group_modes(sdQ4_slice, 0, 2),
                cute.group_modes(gdQ4, 0, 2),
            )

            if warp_idx == self.compute_warp_id[0]:
                compute_tmastore_dQ_pipeline.producer_acquire()
            _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

            self.store_dQ_64(
                tma_atom_dQ_64,
                sdQ4_slice,
                tdQsdQ4,
                tdQgdQ4_mkl,
                tdQtdQ4,
                dp_idx,
                wg_idx,
                warp_idx,
                dq_exchange,
                self.num_dq_blocks * 16,
            )

            if warp_idx == self.compute_warp_id[0]:
                compute_tmastore_dQ_pipeline.producer_commit()
            _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)
            compute_tmastore_dQ_producer_state.advance()

        if cutlass.const_expr(dq_exchange is not None):
            if dq_exchange[3] != Int32(0):
                _rank_flag_release(dq_exchange[0], dq_exchange[2])
        mma_compute_dQ_pipeline.consumer_release(mma_compute_dQ_consumer_state)
        mma_compute_dQ_consumer_state.advance()

        # Drain the staging reads before the CTA exits
        compute_tmastore_dQ_pipeline.producer_tail()
        _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

    @cute.jit
    def reduce_dKV(
        self,
        tdKVtdKV: Tuple,
        mdKV_acc: cute.Tensor,
        mTopkIdxs: cute.Tensor,
        max_seqlen_kv: Int32,
        tile_count: Int32,
        topk: Int32,
        token_idx: Int32,
        head_block_idx: Int32,
        problem_shape: Tuple[Int32, Int32, Int32, Tuple[Int32, Int32]],
        mma_reduce_dKV_pipeline,
    ):
        """Reduce dKV MMA fragments into the selected global accumulator."""
        tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdKVtdKV4 = tdKVtdKV

        tidx, _, _ = cute.arch.thread_idx()
        _, _, batch_idx = cute.arch.block_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128
        wg_idx = tidx_in_wg // (4 * self.threads_per_warp)

        num_warp_groups = self.num_reduce_warps // 4
        mdKV_acc_full = mdKV_acc
        mdKV_acc = self.select_dKV_accumulator(mdKV_acc_full, max_seqlen_kv, token_idx)

        tdKVtdKV0 = tdKVtdKV0[(None, None), 0, 0]
        tdKVtdKV1 = tdKVtdKV1[(None, None), 0, 0]
        tdKVtdKV2 = tdKVtdKV2[(None, None), 0, 0]
        tdKVtdKV3 = tdKVtdKV3[(None, None), 0, 0]
        if cutlass.const_expr(not self.same_hdim_kv):
            tdKVtdKV4 = tdKVtdKV4[(None, None), 0, 0]

        # Set up identity tensor partition once (all dKV sub-tiles share the same layout)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)),
            self.acc_dtype,
        )
        cdKV = cute.make_identity_tensor((self.dOP_mma_tiler[0], self.dOP_mma_tiler[1]))
        tiled_t2r_dKV = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV0)
        thr_t2r_dKV = tiled_t2r_dKV.get_slice(dp_idx)
        tTR_cdKV_p = thr_t2r_dKV.partition_D(cdKV)
        tTR_cdKV = self.split_wg(tTR_cdKV_p, num_warp_groups, wg_idx)

        mma_reduce_dKV_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.mma_reduce_dKV_stage)

        tile_index = tile_count - 1
        rTopkIdx = cute.make_rmem_tensor((8,), cutlass.Int32)
        full_tiles = (topk % self.block_tile) == 0
        while tile_index >= 0:
            # Preload the indices shared by every dKV fragment.
            for i in cutlass.range_constexpr(8):
                coord_base = i * 2 - i % 2
                local_row_idx = cute.get(tTR_cdKV[coord_base], mode=[1])
                global_row_idx = tile_index * self.block_tile + local_row_idx
                if full_tiles:
                    topk_idx = mTopkIdxs[global_row_idx, (token_idx, batch_idx)]
                    rTopkIdx[i] = topk_idx if topk_idx >= 0 and topk_idx < max_seqlen_kv else Int32(-1)
                else:
                    if global_row_idx < topk:
                        topk_idx = mTopkIdxs[global_row_idx, (token_idx, batch_idx)]
                        rTopkIdx[i] = topk_idx if topk_idx >= 0 and topk_idx < max_seqlen_kv else Int32(-1)
                    else:
                        rTopkIdx[i] = Int32(-1)

            self.acquire_dKV_tile_relay(
                mdKV_acc_full,
                mTopkIdxs,
                max_seqlen_kv,
                tile_index,
                topk,
                token_idx,
                head_block_idx,
                problem_shape,
            )

            mma_reduce_dKV_pipeline.consumer_wait(mma_reduce_dKV_consumer_state)

            # Split T2R and atomic_add: load dKV0/dKV1 from TMEM to registers,
            # then signal MMA warp that TMEM is free to overwrite.
            rdKV0 = self.t2r_dKV(tdKVtdKV0)
            rdKV1 = self.t2r_dKV(tdKVtdKV1)
            cute.arch.fence_view_async_tmem_load()
            _partial_cta_sync(self.t2r_dKV01_done_barrier.barrier_id, self.t2r_dKV01_done_barrier.num_threads)

            if cutlass.const_expr(self.same_hdim_kv):
                self.reduce_dKV_from_reg(mdKV_acc, rdKV0, rTopkIdx, 0)
                self.reduce_dKV_from_reg(mdKV_acc, rdKV1, rTopkIdx, 1)

            # Advance to dKV4 (D576) or dKV2/3 (D512).
            mma_reduce_dKV_pipeline.consumer_release(mma_reduce_dKV_consumer_state)
            mma_reduce_dKV_consumer_state.advance()

            # dKV4 (round 1.5): use the pipeline for notification and the
            # named barrier for T2R safety.
            if cutlass.const_expr(not self.same_hdim_kv):
                mma_reduce_dKV_pipeline.consumer_wait(mma_reduce_dKV_consumer_state)

                # T2R dKV4, then signal MMA that the score region is free for the next S.
                rdKV4 = self.t2r_dKV_64(tdKVtdKV4)
                cute.arch.fence_view_async_tmem_load()
                _partial_cta_sync(self.t2r_dKV4_done_barrier.barrier_id, self.t2r_dKV4_done_barrier.num_threads)

                mma_reduce_dKV_pipeline.consumer_release(mma_reduce_dKV_consumer_state)
                mma_reduce_dKV_consumer_state.advance()

                # The 128-wide and 64-wide T2R layouts share the same KV-row
                # coordinate (N=block_tile), so reuse the preloaded indices.
                # Issue dKV0, dKV1, then the short tail for each KV row.
                self.reduce_dKV_0_tail_1_from_reg(mdKV_acc, rdKV0, rdKV4, rdKV1, rTopkIdx)

            mma_reduce_dKV_pipeline.consumer_wait(mma_reduce_dKV_consumer_state)

            if cutlass.const_expr(self.same_hdim_kv):
                # Split T2R and atomic_add: load dKV2/dKV3 from TMEM to registers,
                # then signal MMA warp that TMEM is free for next tile's dKV0/dKV1.
                rdKV2 = self.t2r_dKV(tdKVtdKV2)
                rdKV3 = self.t2r_dKV(tdKVtdKV3)
                cute.arch.fence_view_async_tmem_load()
                _partial_cta_sync(self.t2r_dKV4_done_barrier.barrier_id, self.t2r_dKV4_done_barrier.num_threads)
            else:
                # T2R dKV2/dKV3 into registers, then signal the MMA warp that
                # the TMEM columns are free for the next iteration's dKV0/dKV1
                # before doing the (slow) global atomic reduction. Reading
                # them from TMEM inside store_dKV after this point would race
                # the next iteration's dKV0/dKV1 overwrites, which nothing
                # else orders against these reads.
                rdKV2 = self.t2r_dKV(tdKVtdKV2)
                rdKV3 = self.t2r_dKV(tdKVtdKV3)
                cute.arch.fence_view_async_tmem_load()
                _partial_cta_sync(self.t2r_dKV23_done_barrier.barrier_id, self.t2r_dKV23_done_barrier.num_threads)

            if cutlass.const_expr(self.same_hdim_kv):
                self.reduce_dKV_from_reg(mdKV_acc, rdKV2, rTopkIdx, 2)
                self.reduce_dKV_from_reg(mdKV_acc, rdKV3, rTopkIdx, 3)
            else:
                mma_reduce_dKV_pipeline.consumer_release(mma_reduce_dKV_consumer_state)
                mma_reduce_dKV_consumer_state.advance()
                self.reduce_dKV_pair_from_reg(mdKV_acc, rdKV2, rdKV3, rTopkIdx, 2, 3)

            if cutlass.const_expr(self.same_hdim_kv):
                mma_reduce_dKV_pipeline.consumer_release(mma_reduce_dKV_consumer_state)
                mma_reduce_dKV_consumer_state.advance()

            self.release_dKV_tile_relay(
                mdKV_acc_full,
                mTopkIdxs,
                max_seqlen_kv,
                tile_index,
                topk,
                token_idx,
                head_block_idx,
                problem_shape,
            )

            tile_index -= 1

    @cute.jit
    def t2r_dKV(self, tdKVtdKV: cute.Tensor):
        """T2R: load dKV from TMEM to registers. Caller must fence after all T2R calls."""
        tidx, _, _ = cute.arch.thread_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128
        wg_idx = tidx_in_wg // (4 * self.threads_per_warp)
        num_warp_groups = self.num_reduce_warps // 4

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)),
            self.acc_dtype,
        )
        tiled_t2r_dKV = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV)
        thr_t2r_dKV = tiled_t2r_dKV.get_slice(dp_idx)

        cdKV = cute.make_identity_tensor((self.dOP_mma_tiler[0], self.dOP_mma_tiler[1]))
        tTR_cdKV_p = thr_t2r_dKV.partition_D(cdKV)
        tTR_cdKV = self.split_wg(tTR_cdKV_p, num_warp_groups, wg_idx)
        tTR_rdKV = cute.make_rmem_tensor(tTR_cdKV.shape, self.acc_dtype)
        tTR_tdKV = thr_t2r_dKV.partition_S(tdKVtdKV)
        tTR_tdKV = self.split_wg(tTR_tdKV, num_warp_groups, wg_idx)

        cute.copy(tiled_t2r_dKV, tTR_tdKV, tTR_rdKV)
        return tTR_rdKV

    @cute.jit
    def reduce_dKV_from_reg(
        self,
        dKV_acc: cute.Tensor,
        tTR_rdKV: cute.Tensor,
        rTopkIdx: cute.Tensor,
        sub_tile_idx: int,
        demote: Int32 = None,
    ):
        """Reduce dKV from registers to global memory via atomic_add (plain stores for rows flagged fresh)."""
        tidx, _, _ = cute.arch.thread_idx()
        _, _, batch_idx = cute.arch.block_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128

        for i in cutlass.range_constexpr(8):
            coord_base = i * 2 - i % 2

            rdKV_frg = cute.make_rmem_tensor((4,), self.acc_dtype)
            rdKV_frg[0] = tTR_rdKV[coord_base]
            rdKV_frg[1] = tTR_rdKV[coord_base + 2]
            rdKV_frg[2] = tTR_rdKV[coord_base + 16]
            rdKV_frg[3] = tTR_rdKV[coord_base + 18]

            topk_idx = rTopkIdx[i]
            if topk_idx >= 0:
                row_idx = topk_idx
                if cutlass.const_expr(self.rank_shard):
                    row_idx = topk_idx & Int32(RANK_M64_FRESH_FLAG - 1)
                dKV_row = dKV_acc[None, row_idx, (0, batch_idx)]
                tile_dKV_row = cute.flat_divide(dKV_row, (128,))  # (128, 4)
                tile_dKV_row = tile_dKV_row[None, sub_tile_idx]
                tile_dKV_row = cute.flat_divide(tile_dKV_row, (4,))  # (4, 32)
                cur_dKV_frg = tile_dKV_row[None, dp_idx // 4]
                if cutlass.const_expr(self.rank_shard):
                    if topk_idx >= Int32(RANK_M64_FRESH_FLAG):
                        _rank_store_f32x4(cur_dKV_frg.iterator, rdKV_frg[0], rdKV_frg[1], rdKV_frg[2], rdKV_frg[3])
                    elif demote != Int32(0):
                        _rank_red_f32x4(cur_dKV_frg.iterator, rdKV_frg[0], rdKV_frg[1], rdKV_frg[2], rdKV_frg[3])
                    else:
                        cute.arch.atomic_add(cur_dKV_frg.iterator.llvm_ptr, rdKV_frg.load())
                else:
                    cute.arch.atomic_add(cur_dKV_frg.iterator.llvm_ptr, rdKV_frg.load())

        # Paired conflict-rank reducers are paced per thread by head block 0's completion words.
        if cutlass.const_expr(self.same_hdim_kv and not self.rank_pair_heads):
            _partial_cta_sync(self.reduce_sync_barrier.barrier_id, self.reduce_sync_barrier.num_threads)

    @cute.jit
    def reduce_dKV_pair_from_reg(
        self,
        dKV_acc: cute.Tensor,
        tTR_rdKV0: cute.Tensor,
        tTR_rdKV1: cute.Tensor,
        rTopkIdx: cute.Tensor,
        sub_tile_idx0: int,
        sub_tile_idx1: int,
        demote: Int32 = None,
    ):
        """Reduce two resident 128-wide fragments with one index/address loop."""
        tidx, _, _ = cute.arch.thread_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128

        for i in cutlass.range_constexpr(8):
            coord_base = i * 2 - i % 2

            rdKV_frg0 = cute.make_rmem_tensor((4,), self.acc_dtype)
            rdKV_frg0[0] = tTR_rdKV0[coord_base]
            rdKV_frg0[1] = tTR_rdKV0[coord_base + 2]
            rdKV_frg0[2] = tTR_rdKV0[coord_base + 16]
            rdKV_frg0[3] = tTR_rdKV0[coord_base + 18]

            rdKV_frg1 = cute.make_rmem_tensor((4,), self.acc_dtype)
            rdKV_frg1[0] = tTR_rdKV1[coord_base]
            rdKV_frg1[1] = tTR_rdKV1[coord_base + 2]
            rdKV_frg1[2] = tTR_rdKV1[coord_base + 16]
            rdKV_frg1[3] = tTR_rdKV1[coord_base + 18]

            topk_idx = rTopkIdx[i]
            if topk_idx >= 0:
                # The sparse index may address multi-million-token contexts,
                # so form its byte-independent element offset in Int64.
                row_idx = topk_idx
                if cutlass.const_expr(self.rank_shard):
                    row_idx = topk_idx & Int32(RANK_M64_FRESH_FLAG - 1)
                row_ptr = dKV_acc.iterator + Int64(row_idx) * Int64(self.head_dim)
                lane_offset = (dp_idx // 4) * 4
                ptr0 = row_ptr + sub_tile_idx0 * 128 + lane_offset
                ptr1 = row_ptr + sub_tile_idx1 * 128 + lane_offset
                if cutlass.const_expr(self.rank_shard):
                    if topk_idx >= Int32(RANK_M64_FRESH_FLAG):
                        _rank_store_f32x4(ptr0, rdKV_frg0[0], rdKV_frg0[1], rdKV_frg0[2], rdKV_frg0[3])
                        _rank_store_f32x4(ptr1, rdKV_frg1[0], rdKV_frg1[1], rdKV_frg1[2], rdKV_frg1[3])
                    elif demote != Int32(0):
                        _rank_red_f32x4(ptr0, rdKV_frg0[0], rdKV_frg0[1], rdKV_frg0[2], rdKV_frg0[3])
                        _rank_red_f32x4(ptr1, rdKV_frg1[0], rdKV_frg1[1], rdKV_frg1[2], rdKV_frg1[3])
                    else:
                        cute.arch.atomic_add(ptr0.llvm_ptr, rdKV_frg0.load())
                        cute.arch.atomic_add(ptr1.llvm_ptr, rdKV_frg1.load())
                else:
                    cute.arch.atomic_add(ptr0.llvm_ptr, rdKV_frg0.load())
                    cute.arch.atomic_add(ptr1.llvm_ptr, rdKV_frg1.load())

    @cute.jit
    def reduce_dKV_0_tail_1_from_reg(
        self,
        dKV_acc: cute.Tensor,
        tTR_rdKV0: cute.Tensor,
        tTR_rdKV4: cute.Tensor,
        tTR_rdKV1: cute.Tensor,
        rTopkIdx: cute.Tensor,
        demote: Int32 = None,
    ):
        """Reduce resident dKV0/dKV1/tail fragments, preparing one KV row before REDG."""
        tidx, _, _ = cute.arch.thread_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128

        for i0 in cutlass.range_constexpr(8):
            coord0 = i0 * 2 - i0 % 2

            frg00 = cute.make_rmem_tensor((4,), self.acc_dtype)
            frg00[0] = tTR_rdKV0[coord0]
            frg00[1] = tTR_rdKV0[coord0 + 2]
            frg00[2] = tTR_rdKV0[coord0 + 16]
            frg00[3] = tTR_rdKV0[coord0 + 18]
            frg40 = cute.make_rmem_tensor((2,), self.acc_dtype)
            frg40[0] = tTR_rdKV4[coord0]
            frg40[1] = tTR_rdKV4[coord0 + 2]
            frg10 = cute.make_rmem_tensor((4,), self.acc_dtype)
            frg10[0] = tTR_rdKV1[coord0]
            frg10[1] = tTR_rdKV1[coord0 + 2]
            frg10[2] = tTR_rdKV1[coord0 + 16]
            frg10[3] = tTR_rdKV1[coord0 + 18]

            lane_offset4 = (dp_idx // 4) * 4
            lane_offset2 = (dp_idx // 4) * 2
            topk0 = rTopkIdx[i0]
            if topk0 >= 0:
                row_idx0 = topk0
                if cutlass.const_expr(self.rank_shard):
                    row_idx0 = topk0 & Int32(RANK_M64_FRESH_FLAG - 1)
                row0 = dKV_acc.iterator + Int64(row_idx0) * Int64(self.head_dim)
                if cutlass.const_expr(self.rank_shard):
                    if topk0 >= Int32(RANK_M64_FRESH_FLAG):
                        _rank_store_f32x4(row0 + lane_offset4, frg00[0], frg00[1], frg00[2], frg00[3])
                        _rank_store_f32x4(row0 + 128 + lane_offset4, frg10[0], frg10[1], frg10[2], frg10[3])
                        _rank_store_f32x2(row0 + self.head_dim_main + lane_offset2, frg40[0], frg40[1])
                    elif demote != Int32(0):
                        _rank_red_f32x4(row0 + lane_offset4, frg00[0], frg00[1], frg00[2], frg00[3])
                        _rank_red_f32x4(row0 + 128 + lane_offset4, frg10[0], frg10[1], frg10[2], frg10[3])
                        _rank_red_f32x2(row0 + self.head_dim_main + lane_offset2, frg40[0], frg40[1])
                    else:
                        cute.arch.atomic_add((row0 + lane_offset4).llvm_ptr, frg00.load())
                        cute.arch.atomic_add((row0 + 128 + lane_offset4).llvm_ptr, frg10.load())
                        cute.arch.atomic_add((row0 + self.head_dim_main + lane_offset2).llvm_ptr, frg40.load())
                else:
                    cute.arch.atomic_add((row0 + lane_offset4).llvm_ptr, frg00.load())
                    cute.arch.atomic_add((row0 + 128 + lane_offset4).llvm_ptr, frg10.load())
                    cute.arch.atomic_add((row0 + self.head_dim_main + lane_offset2).llvm_ptr, frg40.load())

    @cute.jit
    def t2r_dKV_64(self, tdKVtdKV: cute.Tensor):
        """T2R: load 64-wide dKV from TMEM to registers. Caller must fence."""
        tidx, _, _ = cute.arch.thread_idx()
        tidx_in_wg = tidx - self.reduce_warp_id[0] * self.threads_per_warp
        dp_idx = tidx_in_wg % 128
        wg_idx = tidx_in_wg // (4 * self.threads_per_warp)
        num_warp_groups = self.num_reduce_warps // 4

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)),
            self.acc_dtype,
        )
        tiled_t2r_dKV = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV)
        thr_t2r_dKV = tiled_t2r_dKV.get_slice(dp_idx)

        cdKV = cute.make_identity_tensor((self.dKV4_mma_tiler[0], self.dKV4_mma_tiler[1]))
        tTR_cdKV_p = thr_t2r_dKV.partition_D(cdKV)
        tTR_cdKV = self.split_wg(tTR_cdKV_p, num_warp_groups, wg_idx)
        tTR_rdKV = cute.make_rmem_tensor(tTR_cdKV.shape, self.acc_dtype)
        tTR_tdKV = thr_t2r_dKV.partition_S(tdKVtdKV)
        tTR_tdKV = self.split_wg(tTR_tdKV, num_warp_groups, wg_idx)

        cute.copy(tiled_t2r_dKV, tTR_tdKV, tTR_rdKV)
        return tTR_rdKV

    @cute.jit
    def store_dQ(
        self,
        tma_atom_dQ: cute.CopyAtom,
        sdQ: cute.Tensor,
        tdQsdQ: cute.Tensor,
        tdQgdQ_mkl: cute.Tensor,
        tdQtdQ: cute.Tensor,
        dp_idx: Int32,
        warp_idx: Int32,
        dq_exchange=None,
        chunk_base: int = 0,
    ):
        """Store one 128-dim dQ sub-tile: T2R, quantize, StMatrix transpose to sdQ, TMA store."""
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(8)),
            self.acc_dtype,
        )
        tiled_t2r_dQ = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ)
        thr_t2r_dQ = tiled_t2r_dQ.get_slice(dp_idx)

        cdQ = cute.make_identity_tensor(cute.select(self.KdS_mma_tiler, mode=[0, 1]))
        tTR_cdQ = thr_t2r_dQ.partition_D(cdQ)
        tTR_rdQ = cute.make_rmem_tensor(tTR_cdQ.shape, self.acc_dtype)
        tTR_tdQ = thr_t2r_dQ.partition_S(tdQtdQ)
        cute.copy(tiled_t2r_dQ, tTR_tdQ, tTR_rdQ)
        if cutlass.const_expr(dq_exchange is not None):
            self._split_dq_exchange(tTR_rdQ, dq_exchange, chunk_base)

        tTR_rdQ_f16 = self.quantize(tTR_rdQ, 4)
        cute.arch.fence_view_async_tmem_load()

        smem_store_atom = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=True, num_matrices=4),
            self.element_dtype,
        )
        smem_store_dq = cute.make_tiled_copy_D(smem_store_atom, tiled_t2r_dQ)
        thr_smem_store_dq = smem_store_dq.get_slice(dp_idx)
        tRS_sdQ = thr_smem_store_dq.partition_D(sdQ)
        tRS_rdQ = cute.make_rmem_tensor(tRS_sdQ.shape, self.element_dtype)
        tRS_rdQ.store(smem_store_dq.retile(tTR_rdQ_f16).load())
        cute.copy(smem_store_dq, tRS_rdQ, tRS_sdQ)

        cute.arch.fence_proxy(
            "async.shared",
            space="cta",
        )
        _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

        if cutlass.const_expr(dq_exchange is None):
            if warp_idx == self.compute_warp_id[0]:
                cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ_mkl)
        else:
            if warp_idx == self.compute_warp_id[0] and dq_exchange[3] == Int32(0):
                cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ_mkl)

    @cute.jit
    def store_dQ_64(
        self,
        tma_atom_dQ: cute.CopyAtom,
        sdQ: cute.Tensor,
        tdQsdQ: cute.Tensor,
        tdQgdQ_mkl: cute.Tensor,
        tdQtdQ: cute.Tensor,
        dp_idx: Int32,
        wg_idx: Int32,
        warp_idx: Int32,
        dq_exchange=None,
        chunk_base: int = 0,
    ):
        # Use same Ld16x256bOp as store_dKV for the 64-wide TMEM tile
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(2)),
            self.acc_dtype,
        )
        num_warp_groups = self.num_compute_warps // 4

        cdQ = cute.make_identity_tensor(cute.select(self.dQ4_mma_tiler, mode=[0, 1]))

        tiled_t2r_dQ = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ)
        thr_t2r_dQ = tiled_t2r_dQ.get_slice(dp_idx)

        tTR_cdQ_p = thr_t2r_dQ.partition_D(cdQ)
        tTR_cdQ = self.split_wg(tTR_cdQ_p, num_warp_groups, wg_idx)
        tTR_rdQ = cute.make_rmem_tensor(tTR_cdQ.shape, self.acc_dtype)

        tTR_tdQ = thr_t2r_dQ.partition_S(tdQtdQ)
        tTR_tdQ = self.split_wg(tTR_tdQ, num_warp_groups, wg_idx)

        cute.copy(tiled_t2r_dQ, tTR_tdQ, tTR_rdQ)
        if cutlass.const_expr(dq_exchange is not None):
            self._split_dq_exchange(tTR_rdQ, dq_exchange, chunk_base)

        cute.arch.fence_view_async_tmem_load()

        # Write dQ4 to smem element-by-element using coord tensor
        for i in cutlass.range_constexpr(cute.size(tTR_rdQ)):
            row = cute.get(tTR_cdQ[i], mode=[0])
            col = cute.get(tTR_cdQ[i], mode=[1])
            sdQ[row, col] = self.element_dtype(tTR_rdQ[i])

        _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

        cute.arch.fence_proxy(
            "async.shared",
            space="cta",
        )

        _partial_cta_sync(self.compute_sync_barrier.barrier_id, self.compute_sync_barrier.num_threads)

        if cutlass.const_expr(dq_exchange is None):
            if warp_idx == self.compute_warp_id[0]:
                cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ_mkl)
        else:
            if warp_idx == self.compute_warp_id[0] and dq_exchange[3] == Int32(0):
                cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ_mkl)

    @cute.jit
    def quantize(
        self,
        input: cute.Tensor,
        frg_cnt: Int32,
        softmax_scale: Optional[Float32] = None,
    ):
        output = cute.make_rmem_tensor(input.shape, self.element_dtype)
        frg_tile = cute.size(input) // frg_cnt
        t_frg = cute.logical_divide(input, cute.make_layout(frg_cnt))
        output_frg = cute.make_tensor(output.iterator, t_frg.layout)
        for i in cutlass.range(frg_tile, unroll_full=True):
            frg_vec = t_frg[None, i].load()
            if cutlass.const_expr(softmax_scale is not None):
                frg_vec = frg_vec * softmax_scale
            output_frg[None, i].store(frg_vec.to(self.element_dtype))
        return output

    def split_wg(self, t: cute.Tensor, num_warp_groups: int, wg_idx: int):
        ret = None
        if cutlass.const_expr(cute.rank(t.layout) == 4):
            p = cute.composition(t, cute.make_layout((t.shape[0], t.shape[1], t.shape[2], (cute.size(t, mode=[3]) // num_warp_groups, num_warp_groups))))
            ret = p[None, None, None, (None, wg_idx)]
        if cutlass.const_expr(cute.rank(t.layout) == 3):
            p = cute.composition(t, cute.make_layout((t.shape[0], t.shape[1], (cute.size(t, mode=[2]) // num_warp_groups, num_warp_groups))))
            ret = p[None, None, (None, wg_idx)]
        if cutlass.const_expr(cute.rank(t.layout) == 2):
            p = cute.composition(t, cute.make_layout((t.shape[0], (cute.size(t, mode=[1]) // num_warp_groups, num_warp_groups))))
            ret = p[None, (None, wg_idx)]
        if cutlass.const_expr(cute.rank(t.layout) == 1):
            p = cute.composition(t, cute.make_layout((t.shape[0] // num_warp_groups, num_warp_groups)))
            ret = p[None, wg_idx]
        return ret

    def interleave_wg(self, t: cute.Tensor, num_warp_groups: int, wg_idx: int):
        """Interleave split on last mode across warp groups.
        For shape (16, 4) with 2 warp groups: last mode (4) → (2, 2),
        wg0 gets tiles 0,2 and wg1 gets tiles 1,3 → each wg gets (16, 2).
        """
        ret = None
        if cutlass.const_expr(cute.rank(t.layout) == 2):
            p = cute.composition(t, cute.make_layout((t.shape[0], (num_warp_groups, cute.size(t, mode=[1]) // num_warp_groups))))
            ret = p[None, (wg_idx, None)]
        if cutlass.const_expr(cute.rank(t.layout) == 3):
            p = cute.composition(t, cute.make_layout((t.shape[0], t.shape[1], (num_warp_groups, cute.size(t, mode=[2]) // num_warp_groups))))
            ret = p[None, None, (wg_idx, None)]
        return ret

    @cute.jit
    def get_tmem_tensor(
        self,
        QK_tiled_mma: cute.TiledMma,
        dOV_tiled_mma: cute.TiledMma,
        QdS_tiled_mma: cute.TiledMma,
        KdS_tiled_mma: cute.TiledMma,
        dKV4_tiled_mma: Optional[cute.TiledMma],
        dQ4_tiled_mma: Optional[cute.TiledMma],
        tmem_ptr_base: cute.Pointer,
    ):
        tStS_shape = QK_tiled_mma.partition_shape_C(cute.select(self.QK_mma_tiler, mode=[0, 1]))
        tStS = QK_tiled_mma.make_fragment_C(tStS_shape)
        tStS = cute.make_tensor(tmem_ptr_base + self.tmem_S_offset, tStS.layout)

        tdPtdP_shape = dOV_tiled_mma.partition_shape_C(cute.select(self.dOV_mma_tiler, mode=[0, 1]))
        tdPtdP = dOV_tiled_mma.make_fragment_C(tdPtdP_shape)
        lane_id = 16 << 16
        # lane_id = 0
        tdPtdP = cute.make_tensor(tmem_ptr_base + self.tmem_dP_offset + lane_id, tdPtdP.layout)

        tdKVtdKV_shape = QdS_tiled_mma.partition_shape_C(cute.select(self.QdS_mma_tiler, mode=[0, 1]))
        tdKVtdKV_base = QdS_tiled_mma.make_fragment_C(tdKVtdKV_shape)
        tdKVtdKV0 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV0_offset, tdKVtdKV_base.layout)
        tdKVtdKV1 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV1_offset, tdKVtdKV_base.layout)
        if cutlass.const_expr(self.same_hdim_kv):
            tdKVtdKV2 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ4_offset, tdKVtdKV_base.layout)
            tdKVtdKV3 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV1_offset, tdKVtdKV_base.layout)
        else:
            tdKVtdKV2 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV2_offset, tdKVtdKV_base.layout)
            tdKVtdKV3 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV3_offset, tdKVtdKV_base.layout)

        tdQtdQ_shape = KdS_tiled_mma.partition_shape_C(cute.select(self.KdS_mma_tiler, mode=[0, 1]))
        tdQtdQ_base = KdS_tiled_mma.make_fragment_C(tdQtdQ_shape)
        tdQtdQ0 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ0_offset, tdQtdQ_base.layout)
        tdQtdQ1 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ1_offset, tdQtdQ_base.layout)
        tdQtdQ2 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ2_offset, tdQtdQ_base.layout)
        tdQtdQ3 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ3_offset, tdQtdQ_base.layout)

        if cutlass.const_expr(not self.same_hdim_kv):
            tdKVtdKV4_shape = dKV4_tiled_mma.partition_shape_C(cute.select(self.dKV4_mma_tiler, mode=[0, 1]))
            tdKVtdKV4_base = dKV4_tiled_mma.make_fragment_C(tdKVtdKV4_shape)
            tdKVtdKV4 = cute.make_tensor(tmem_ptr_base + self.tmem_dKV4_offset, tdKVtdKV4_base.layout)

            tdQtdQ4_shape = dQ4_tiled_mma.partition_shape_C(cute.select(self.dQ4_mma_tiler, mode=[0, 1]))
            tdQtdQ4_base = dQ4_tiled_mma.make_fragment_C(tdQtdQ4_shape)
            tdQtdQ4 = cute.make_tensor(tmem_ptr_base + self.tmem_dQ4_offset, tdQtdQ4_base.layout)
        else:
            tdKVtdKV4 = None
            tdQtdQ4 = None

        return tStS, tdPtdP, tdKVtdKV0, tdKVtdKV1, tdKVtdKV2, tdKVtdKV3, tdQtdQ0, tdQtdQ1, tdQtdQ2, tdQtdQ3, tdKVtdKV4, tdQtdQ4

    def make_and_init_load_mma_QdO_pipeline(self, load_mma_QdO_mbar_ptr):
        load_mma_QdO_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.load_warp_id]))
        load_mma_QdO_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.mma_warp_id]))
        return pipeline.PipelineTmaUmma.create(
            barrier_storage=load_mma_QdO_mbar_ptr,
            num_stages=self.load_mma_QdO_stage,
            producer_group=load_mma_QdO_producer_group,
            consumer_group=load_mma_QdO_consumer_group,
            tx_count=self.tma_copy_QdO_bytes,
            defer_sync=True,
        )

    def make_and_init_load_mma_K_pipeline(self, load_mma_K_mbar_ptr):
        """Create the KV-loader-to-UMMA pipeline with deferred initialization synchronization."""
        load_mma_K_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_load_KV_warps)
        load_mma_K_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.mma_warp_id]))
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=load_mma_K_mbar_ptr,
            num_stages=self.load_mma_K_stage,
            producer_group=load_mma_K_producer_group,
            consumer_group=load_mma_K_consumer_group,
            defer_sync=True,
        )

    def make_and_init_load_compute_LSE_pipeline(self, load_compute_lse_mbar_ptr):
        """Create the asynchronous LSE-copy pipeline from the loader warp to compute warps."""
        return pipeline.PipelineCpAsync.create(
            barrier_storage=load_compute_lse_mbar_ptr,
            num_stages=self.load_compute_LSE_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_load_compute_sum_OdO_pipeline(self, load_compute_sum_OdO_mbar_ptr):
        """Create the asynchronous OdO-sum-copy pipeline from the loader warp to compute warps."""
        return pipeline.PipelineCpAsync.create(
            barrier_storage=load_compute_sum_OdO_mbar_ptr,
            num_stages=self.load_compute_sum_OdO_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * self.num_compute_warps),
            defer_sync=True,
        )

    def make_and_init_mma_compute_S_pipeline(self, mma_compute_S_mbar_ptr):
        mma_compute_S_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.mma_warp_id]))
        mma_compute_S_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * self.num_compute_warps,
        )
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mma_compute_S_mbar_ptr,
            num_stages=self.mma_compute_S_stage,
            producer_group=mma_compute_S_producer_group,
            consumer_group=mma_compute_S_consumer_group,
            defer_sync=True,
        )

    def make_and_init_mma_compute_dQ_pipeline(self, mma_compute_dQ_mbar_ptr):
        mma_compute_dQ_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.mma_warp_id]))
        mma_compute_dQ_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * self.num_compute_warps,
        )
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mma_compute_dQ_mbar_ptr,
            num_stages=self.mma_compute_dQ_stage,
            producer_group=mma_compute_dQ_producer_group,
            consumer_group=mma_compute_dQ_consumer_group,
            defer_sync=True,
        )

    def make_and_init_mma_compute_dP_pipeline(self, mma_compute_dP_mbar_ptr):
        mma_compute_dP_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.mma_warp_id]))
        mma_compute_dP_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * self.num_compute_warps,
        )
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mma_compute_dP_mbar_ptr,
            num_stages=self.mma_compute_dP_stage,
            producer_group=mma_compute_dP_producer_group,
            consumer_group=mma_compute_dP_consumer_group,
            defer_sync=True,
        )

    def make_and_init_compute_mma_P_pipeline(self, compute_mma_P_mbar_ptr):
        compute_mma_P_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_compute_warps * self.threads_per_warp,
        )
        compute_mma_P_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            len([self.mma_warp_id]),
        )
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=compute_mma_P_mbar_ptr,
            num_stages=self.compute_mma_P_stage,
            producer_group=compute_mma_P_producer_group,
            consumer_group=compute_mma_P_consumer_group,
            defer_sync=True,
        )

    def make_and_init_compute_mma_dS_pipeline(self, compute_mma_dS_mbar_ptr):
        compute_mma_dS_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_compute_warps * self.threads_per_warp,
        )
        compute_mma_dS_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            len([self.mma_warp_id]),
        )
        return pipeline.PipelineAsyncUmma.create(
            barrier_storage=compute_mma_dS_mbar_ptr,
            num_stages=self.compute_mma_dS_stage,
            producer_group=compute_mma_dS_producer_group,
            consumer_group=compute_mma_dS_consumer_group,
            defer_sync=True,
        )

    def make_and_init_mma_reduce_dKV_pipeline(self, mma_reduce_dKV_mbar_ptr):
        mma_reduce_dKV_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len([self.mma_warp_id]))
        mma_reduce_dKV_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * self.num_reduce_warps,
        )
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=mma_reduce_dKV_mbar_ptr,
            num_stages=self.mma_reduce_dKV_stage,
            producer_group=mma_reduce_dKV_producer_group,
            consumer_group=mma_reduce_dKV_consumer_group,
            defer_sync=True,
        )

    def make_and_init_compute_tmastore_dQ_pipeline(self):
        compute_tmastore_dQ_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.num_compute_warps * self.threads_per_warp,
        )
        return pipeline.PipelineTmaStore.create(
            num_stages=self.compute_tmastore_dQ_stage,
            producer_group=compute_tmastore_dQ_producer_group,
        )
