# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# SM100/SM103 blk128 forward with NVFP4 Q/K and Sage FP8 P/V.
#
# QK^T is a block-scaled tcgen05.mma (kind::mxf4nvf4): E2M1 Q/K with one E4M3 scale per 16
# head-dim elements. The scales travel with their operands: TMA brings them to SMEM on the
# Q and K barriers, and the MMA warp copies them to TMEM (tcgen05.cp) right before the QK MMA.
# Softmax, the fused rounded-P PV, correction and epilogue are inherited from the Sage FP8 blk128
# kernel and read unit Q/K Sage scales because block scales are applied inside the QK MMA.
from functools import partial
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as cutlass_pipeline
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float32, Int32, Int64, const_expr, pipeline
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from cudnn._cutlass_compat import LayoutEnum, OperandMajorMode, SmemAllocator, TmemAllocator
from cudnn.block_sparse_attention.csrc.fwd.sm100_blk64 import bsa_fwd_helpers as fp8_helpers
from cudnn.block_sparse_attention.csrc.fwd.sm100_blk64.bsa_fwd_sm100 import _SubsetNamedBarrier
from cudnn.block_sparse_attention.csrc.fwd.sm100_blk128.bsa_fwd_sm100_fp8 import BlockInfo, SeqlenInfoQK
from cudnn.block_sparse_attention.csrc.fwd.sm100_blk128.bsa_fwd_sm100_fp8_fused_pv import (
    BlockSparseAttnForwardFp8FusedPvSm100Blk128,
)
from cudnn.block_sparse_attention.csrc.utils import (
    copy_utils,
    kernel_utils as utils,
    layout_utils,
    pipeline as pipeline_custom,
)
from cudnn.block_sparse_attention.csrc.utils.block_sparse_tile_scheduler import (
    BlockSparsePersistentTileScheduler as TileScheduler,
    TileSchedulerProtocol,
)
from cudnn.block_sparse_attention.csrc.utils.cute_dsl_utils import ParamsBase, assume_tensor_aligned
from cudnn.block_sparse_attention.csrc.utils.named_barrier import NamedBarrierFwdSm100
from cudnn.block_sparse_attention.csrc.utils.tile_scheduler import SchedulingMode, TileSchedulerArguments


class BlockSparseAttnForwardNvfp4Sm100Blk128(BlockSparseAttnForwardFp8FusedPvSm100Blk128):
    """SM100/SM103 blk128 forward whose QK^T is a block-scaled NVFP4 MMA and PV is fused Sage FP8."""

    sf_vec_size = 16
    sf_dtype = cutlass.Float8E4M3FN

    def __init__(
        self,
        head_dim: int,
        head_dim_v: Optional[int] = None,
        allow_empty_block_nums: bool = False,
        has_block_sizes: bool = True,
        block_sizes_mode: int = 1,
        num_splits: int = 1,
    ):
        super().__init__(
            head_dim,
            head_dim_v,
            allow_empty_block_nums,
            has_block_sizes,
            block_sizes_mode,
            num_splits,
        )
        # Scale factors need 16 TMEM columns. Keeping two P slots leaves 480 + 16 = 496 <= 512
        # columns on both SM100 and SM103 with the matching two-P statistics protocol.
        self.double_buffer_stats = False
        self.triple_buffer_p = False
        self.p_stage = 2
        self.tmem_total = 480
        # Use narrow correction/epilogue tiles on both SM100 and SM103: wider tiles caused a
        # severe regression on SM103 under CuTe DSL 4.8.1 with identical numerical results.
        self.correction_tile_size = 16
        self.epilogue_tile_size = 16
        self.prefetch_all_v_scales = True
        # One K=64 MMA reads 4 columns of SFA and 4 of SFB; head dim 128 takes two MMAs.
        self.tmem_sfa_offset = self.tmem_total
        self.tmem_sfb_offset = self.tmem_sfa_offset + 8
        assert self.tmem_sfb_offset + 8 <= self.tmem_alloc_cols

    def _setup_attributes(self):
        smem_size_q = self.q_stage * self.m_block_size * self.head_dim_padded * self.q_dtype.width // 8
        smem_size_o = self.s_stage * self.m_block_size * self.head_dim_v_padded * self.o_dtype.width // 8
        smem_size_k = self.n_block_size * self.head_dim_padded * self.k_dtype.width // 8
        smem_size_v = self.n_block_size * self.head_dim_v_padded * self.v_dtype.width // 8
        # K (E2M1) and V (E4M3) alternate through the same shared-memory stages.
        self.kv_stage_bytes = max(smem_size_k, smem_size_v)
        # One 128-row BlockScaledBasicChunk (1 KB) per Q tile or K stage.
        self.sf_block_bytes = 128 * (self.head_dim_padded // self.sf_vec_size)
        fixed = smem_size_q + smem_size_o + 16384 + self.sf_block_bytes  # + sOnes + sSFA
        self.kv_stage = (224 * 1024 - fixed) // (self.kv_stage_bytes + self.sf_block_bytes)
        assert self.s_stage >= self.q_stage

    def _stage_strided(self, layout: cute.ComposedLayout, dtype) -> cute.ComposedLayout:
        """Give the stage mode the shared K/V stage stride, in elements of ``dtype``."""
        stage_stride = self.kv_stage_bytes * 8 // dtype.width
        return cute.make_composed_layout(
            layout.inner,
            0,
            cute.make_layout(
                (*layout.outer.shape[:-1], self.kv_stage),
                stride=(*layout.outer.stride[:-1], stage_stride),
            ),
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # (b, h, s_q, d / 2) packed E2M1 bytes, low nibble first
        mK: cute.Tensor,  # (b, h, s_k, d / 2) packed E2M1 bytes, low nibble first
        mV: cute.Tensor,  # (b, h, s_k, dv) E4M3
        mO: cute.Tensor,  # (b, h, s_q, dv)
        mLSE: Optional[cute.Tensor],
        mVScale: cute.Tensor,  # (h, dv)
        mQSF: cute.Tensor,  # Q block scales, BlockScaledBasicChunk order over (s_q, d, b * h)
        mKSF: cute.Tensor,  # K block scales, BlockScaledBasicChunk order over (s_k, d, b * h)
        softmax_scale: Float32,
        mBlockIndex: cute.Tensor,  # (batch, heads, num_q_blocks, max_kv_blocks), int32
        mBlockSizes: cute.Tensor,
        block_sparse_num: Int32,
        mBlockNums: Optional[cute.Tensor],
        stream: cuda.CUstream,
    ):
        assert (mLSE is not None) == (self.num_splits > 1), "Split producers require LSE"
        # Packed bytes -> E2M1 elements with a static head dimension.
        mQ, mK = [cute.recast_tensor(t, cutlass.Float4E2M1FN) for t in (mQ, mK)]
        mQ, mK = [
            cute.make_tensor(
                t.iterator,
                cute.make_layout((t.shape[0], t.shape[1], t.shape[2], self.head_dim_padded), stride=t.stride),
            )
            for t in (mQ, mK)
        ]
        self.q_dtype = mQ.element_type
        self.k_dtype = mK.element_type
        self.v_dtype = mV.element_type
        self.o_dtype = mO.element_type
        assert self.q_dtype == self.k_dtype == cutlass.Float4E2M1FN
        assert self.v_dtype == cutlass.Float8E4M3FN
        assert self.o_dtype == (Float32 if self.num_splits > 1 else cutlass.BFloat16)

        num_bh = mQ.shape[0] * mQ.shape[1]
        mQSF, mKSF = [
            cute.make_tensor(
                sf.iterator,
                blockscaled_utils.tile_atom_to_shape_SF((x.shape[2], self.head_dim_padded, num_bh), self.sf_vec_size),
            )
            for sf, x in ((mQSF, mQ), (mKSF, mK))
        ]

        mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
        # (b, h, s, d) -> (s, d, h, b); V -> (d, s, h, b)
        mQ, mK, mV, mO = [cute.make_tensor(t.iterator, cute.select(t.layout, mode=[2, 3, 1, 0])) for t in (mQ, mK, mV, mO)]
        mV = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[1, 0, 2, 3]))
        mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=[2, 1, 0])) if const_expr(mLSE is not None) else None
        num_splits = Int32(self.num_splits)

        self._setup_attributes()
        self.use_tma_O = True
        k_major = OperandMajorMode.K
        self.o_layout = LayoutEnum.from_tensor(mO)
        tiled_mma_qk = sm100_utils_basic.make_blockscaled_trivial_tiled_mma(
            self.q_dtype,
            k_major,
            k_major,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler_qk[:2],
        )
        # P comes from TMEM, K-major.
        tiled_mma_pv = sm100_utils_basic.make_trivial_tiled_mma(
            self.v_dtype,
            k_major,
            OperandMajorMode.MN,
            self.pv_acc_dtype,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler_pv[:2],
            tcgen05.OperandSource.TMEM,
        )

        self.epi_tile = (self.m_block_size, self.head_dim_v_padded)
        sQ_layout = sm100_utils_basic.make_smem_layout_a(tiled_mma_qk, self.mma_tiler_qk, self.q_dtype, self.q_stage)
        sK_layout = self._stage_strided(
            sm100_utils_basic.make_smem_layout_b(tiled_mma_qk, self.mma_tiler_qk, self.k_dtype, self.kv_stage),
            self.k_dtype,
        )
        tP_layout = sm100_utils_basic.make_smem_layout_a(tiled_mma_pv, self.mma_tiler_pv, self.v_dtype, self.s_stage)
        sV_layout = self._stage_strided(
            sm100_utils_basic.make_smem_layout_b(tiled_mma_pv, self.mma_tiler_pv, self.v_dtype, self.kv_stage),
            self.v_dtype,
        )
        sO_layout = sm100_utils_basic.make_smem_layout_epi(self.o_dtype, self.o_layout, self.epi_tile, self.s_stage)
        sSFA_layout = blockscaled_utils.make_smem_layout_sfa(tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size, self.q_stage)
        sSFB_layout = blockscaled_utils.make_smem_layout_sfb(tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size, self.kv_stage)
        sSFA_tile = cute.slice_(sSFA_layout, (None, None, None, 0))
        sSFB_tile = cute.slice_(sSFB_layout, (None, None, None, 0))

        # Q and K carry their scale factors on the same barrier; V stages expect the difference.
        self.tma_copy_bytes = {
            "Q": cute.size_in_bytes(self.q_dtype, cute.select(sQ_layout, mode=[0, 1, 2])) + cute.size_in_bytes(self.sf_dtype, sSFA_tile),
            "K": cute.size_in_bytes(self.k_dtype, cute.select(sK_layout, mode=[0, 1, 2])) + cute.size_in_bytes(self.sf_dtype, sSFB_tile),
            "V": cute.size_in_bytes(self.v_dtype, cute.select(sV_layout, mode=[0, 1, 2])),
        }
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_Q, mQ = cute.nvgpu.make_tiled_tma_atom_A(tma_load_op, mQ, cute.select(sQ_layout, mode=[0, 1, 2]), self.mma_tiler_qk, tiled_mma_qk)
        tma_atom_K, mK = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, mK, cute.select(sK_layout, mode=[0, 1, 2]), self.mma_tiler_qk, tiled_mma_qk)
        tma_atom_V, mV = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, mV, cute.select(sV_layout, mode=[0, 1, 2]), self.mma_tiler_pv, tiled_mma_pv)
        tma_atom_SFA, mQSF = cute.nvgpu.make_tiled_tma_atom_A(tma_load_op, mQSF, sSFA_tile, self.mma_tiler_qk, tiled_mma_qk, internal_type=cutlass.Int16)
        tma_atom_SFB, mKSF = cute.nvgpu.make_tiled_tma_atom_B(tma_load_op, mKSF, sSFB_tile, self.mma_tiler_qk, tiled_mma_qk, internal_type=cutlass.Int16)
        tma_atom_O, mO = cpasync.make_tiled_tma_atom(tma_store_op, mO, cute.select(sO_layout, mode=[0, 1]), self.epi_tile)

        tile_sched_args = TileSchedulerArguments(
            cute.ceil_div(cute.size(mQ.shape[0]), self.cta_tiler[0]),
            cute.size(mQ.shape[2]),
            cute.size(mQ.shape[3]),
            num_splits,
            cute.size(mK.shape[0]),
            mQ.shape[1],
            mV.shape[0],
            total_q=cute.size(mQ.shape[0]) * cute.size(mQ.shape[3]),
            tile_shape_mn=self.cta_tiler[:2],
            # E2M1 has no whole-byte width; V's one byte keeps the scheduler's footprint estimate.
            element_size=self.v_dtype.width // 8,
            is_persistent=True,
            is_split_kv=self.num_splits > 1,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args, scheduling_mode=SchedulingMode.CLC)
        self.tile_scheduler_cls = TileScheduler
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        sO_size = cute.cosize(sO_layout)
        sQ_bytes = cute.cosize(sQ_layout) * self.q_dtype.width // 8
        sKV_bytes = self.kv_stage * self.kv_stage_bytes
        clc_response_size = self.sched_stages * 4
        clc_mbar_size = self.sched_stages * 2

        @cute.struct
        class SharedStorage:
            mbar_load_Q: cute.struct.MemRange[Int64, self.q_stage * 2]
            mbar_load_KV: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mbar_S_full_P_full_O_rescaled: cute.struct.MemRange[Int64, self.s_stage * 2]
            mbar_P_ready: cute.struct.MemRange[Int64, self.p_stage * 2]
            mbar_O_full: cute.struct.MemRange[Int64, self.s_stage * 2]
            mbar_softmax_stats: cute.struct.MemRange[Int64, self.s_stage * 2]
            mbar_O_epi: cute.struct.MemRange[Int64, self.s_stage * 2]
            tmem_holding_buf: Int32
            sScale: cute.struct.MemRange[Float32, self.s_stage * self.m_block_size * 2]
            sKScale: cute.struct.Align[cute.struct.MemRange[Float32, self.s_stage * 2 * 8], 32]
            clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, clc_mbar_size]
            clc_response: cute.struct.Align[cute.struct.MemRange[Int32, clc_response_size], 16]
            # Scale factors precede sO so the V -> ones distance of the fused PV is unchanged.
            sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sSFA_layout)], 128]
            sSFB: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, cute.cosize(sSFB_layout)], 128]
            sO: cute.struct.Align[cute.struct.MemRange[self.o_dtype, sO_size], self.buffer_align_bytes]
            sQ: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, sQ_bytes], self.buffer_align_bytes]
            # K and V stages share bytes; sized by the larger (V) stage.
            sK: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, sKV_bytes], self.buffer_align_bytes]
            sOnes: cute.struct.Align[cute.struct.MemRange[Int32, 4096], 1024]

        self.shared_storage = SharedStorage

        softmax_scale_log2, softmax_scale = utils.compute_softmax_scale_log2(softmax_scale)

        self.kernel(
            mQ,
            mK,
            mV,
            mO,
            mLSE,
            mVScale,
            mQSF,
            mKSF,
            tma_atom_Q,
            tma_atom_K,
            tma_atom_V,
            tma_atom_O,
            tma_atom_SFA,
            tma_atom_SFB,
            softmax_scale_log2,
            softmax_scale,
            sQ_layout,
            sK_layout,
            tP_layout,
            sV_layout,
            sO_layout,
            sSFA_layout,
            sSFB_layout,
            tiled_mma_qk,
            tiled_mma_pv,
            tile_sched_params,
            mBlockIndex,
            mBlockSizes,
            block_sparse_num,
            mBlockNums,
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,  # (s_q, d, h, b)
        mK: cute.Tensor,  # (s_k, d, h_k, b_k)
        mV: cute.Tensor,  # (d, s_k, h_k, b_k)
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mVScale: cute.Tensor,
        mQSF: cute.Tensor,
        mKSF: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_V: cute.CopyAtom,
        tma_atom_O: cute.CopyAtom,
        tma_atom_SFA: cute.CopyAtom,
        tma_atom_SFB: cute.CopyAtom,
        softmax_scale_log2: Float32,
        softmax_scale: Float32 | None,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        tP_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        sSFA_layout: cute.Layout,
        sSFB_layout: cute.Layout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tile_sched_params: ParamsBase,
        mBlockIndex: cute.Tensor,
        mBlockSizes: cute.Tensor,
        block_sparse_num: Int32,
        mBlockNums: Optional[cute.Tensor],
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == 0:
            for tma_atom in (tma_atom_Q, tma_atom_K, tma_atom_V, tma_atom_O, tma_atom_SFA, tma_atom_SFB):
                cpasync.prefetch_descriptor(tma_atom)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sOnesPtr = storage.sOnes.data_ptr()
        sOnes = storage.sOnes.get_tensor(cute.make_layout(4096))
        thread = cute.arch.thread_idx()[0]
        for i in cutlass.range_constexpr(8):
            sOnes[thread + i * self.threads_per_cta] = Int32(0x38383838)
        # Block scales are applied by the QK MMA: every Sage Q/K scale slot the softmax reads is 1.
        sKScale = storage.sKScale.get_tensor(cute.make_layout(self.s_stage * 2 * 8))
        if thread < self.s_stage * 2 * 8:
            sKScale[thread] = Float32(1.0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()

        tmem_alloc_barrier = _SubsetNamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.TmemPtr),
            num_threads=cute.arch.WARP_SIZE
            * len(
                (
                    self.mma_warp_id,
                    *self.softmax0_warp_ids,
                    *self.softmax1_warp_ids,
                    *self.correction_warp_ids,
                )
            ),
        )
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
        )

        ThreadCooperativeGroup = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        mma_warp = ThreadCooperativeGroup(len([self.mma_warp_id]))
        tma_warp = ThreadCooperativeGroup(1)
        softmax_warps = ThreadCooperativeGroup(len(self.softmax0_warp_ids))
        softmax_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE * len(self.softmax0_warp_ids))
        correction_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE * len(self.correction_warp_ids))
        softmax_correction_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE * len(self.softmax0_warp_ids + self.correction_warp_ids))
        epilogue_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE * len(self.epilogue_warp_ids))

        pipeline_q = pipeline_custom.PipelineTmaUmma.create(
            barrier_storage=storage.mbar_load_Q.data_ptr(),
            num_stages=self.q_stage,
            producer_group=tma_warp,
            consumer_group=mma_warp,
            tx_count=self.tma_copy_bytes["Q"],
            defer_sync=True,
        )
        pipeline_kv = pipeline_custom.PipelineTmaUmma.create(
            barrier_storage=storage.mbar_load_KV.data_ptr(),
            num_stages=self.kv_stage,
            producer_group=tma_warp,
            consumer_group=mma_warp,
            tx_count=self.tma_copy_bytes["K"],
            defer_sync=True,
        )
        pipeline_s_p_o = pipeline_custom.PipelineUmmaAsync.create(
            barrier_storage=storage.mbar_S_full_P_full_O_rescaled.data_ptr(),
            num_stages=self.s_stage,
            producer_group=mma_warp,
            consumer_group=softmax_correction_threads,
            defer_sync=True,
        )
        pipeline_p_ready = pipeline_custom.PipelineAsyncUmma.create(
            barrier_storage=storage.mbar_P_ready.data_ptr(),
            num_stages=self.s_stage,
            producer_group=softmax_warps,
            consumer_group=mma_warp,
            defer_sync=True,
        )
        pipeline_o_acc = pipeline_custom.PipelineUmmaAsync.create(
            barrier_storage=storage.mbar_O_full.data_ptr(),
            num_stages=self.s_stage,
            producer_group=mma_warp,
            consumer_group=correction_threads,
            defer_sync=True,
        )
        pipeline_sm_stats = pipeline_custom.PipelineAsync.create(
            barrier_storage=storage.mbar_softmax_stats.data_ptr(),
            num_stages=self.s_stage,
            producer_group=softmax_threads,
            consumer_group=correction_threads,
            defer_sync=True,
        )
        sm_stats_barrier = _SubsetNamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.SoftmaxStatsW0),
            num_threads=cute.arch.WARP_SIZE * 2,
        )
        pipeline_o_epi = pipeline_custom.PipelineAsync.create(
            barrier_storage=storage.mbar_O_epi.data_ptr(),
            num_stages=self.s_stage,
            producer_group=correction_threads,
            consumer_group=epilogue_threads,
            defer_sync=True,
        )

        pipeline_init_arrive(is_relaxed=True)

        # (MMA, MMA_Q, MMA_D, PIPE)
        sQ = cute.make_tensor(
            cute.recast_ptr(storage.sQ.data_ptr(), sQ_layout.inner, dtype=self.q_dtype),
            sQ_layout.outer,
        )
        # K (E2M1) and V (E4M3) views of the same stages
        sK = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), sK_layout.inner, dtype=self.k_dtype),
            sK_layout.outer,
        )
        sV = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), sV_layout.inner, dtype=self.v_dtype),
            sV_layout.outer,
        )
        sO = storage.sO.get_tensor(sO_layout.outer, swizzle=sO_layout.inner)
        sSFA = cute.make_tensor(cute.recast_ptr(storage.sSFA.data_ptr(), dtype=self.sf_dtype), sSFA_layout)
        sSFB = cute.make_tensor(cute.recast_ptr(storage.sSFB.data_ptr(), dtype=self.sf_dtype), sSFB_layout)

        sScale = storage.sScale.get_tensor(cute.make_layout(self.s_stage * self.m_block_size * 2))
        # Broadcast unit Q scale from shared memory so no global ones buffer is needed.
        sQScaleOnes = cute.make_tensor(
            storage.sKScale.data_ptr(),
            cute.make_layout((mQ.shape[3], mQ.shape[2], mQ.shape[0]), stride=(0, 0, 0)),
        )

        thr_mma_qk = tiled_mma_qk.get_slice(0)
        thr_mma_pv = tiled_mma_pv.get_slice(0)

        qk_acc_shape = thr_mma_qk.partition_shape_C(self.mma_tiler_qk[:2])
        # TMEM starts at column 0: the kernel always allocates all 512 columns.
        tStS = thr_mma_qk.make_fragment_C(cute.append(qk_acc_shape, self.s_stage))
        pv_acc_shape = thr_mma_pv.partition_shape_C(self.mma_tiler_pv[:2])
        tOtO = thr_mma_pv.make_fragment_C(cute.append(pv_acc_shape, self.s_stage))
        tOtO = cute.make_tensor(
            tOtO.iterator + self.tmem_o_offset[0],
            cute.make_layout(tOtO.shape, stride=(*tOtO.layout.stride[:-1], 144)),
        )
        tP = cute.make_tensor(tStS.iterator, tP_layout.outer)
        tOrP = thr_mma_pv.make_fragment_A(tP)[None, None, None, 0]
        tP_width_ratio = Float32.width // self.v_dtype.width
        tP_stage_stride = (self.tmem_p_offset[1] - self.tmem_p_offset[0]) * tP_width_ratio
        tOrP = cute.make_tensor(
            tOrP.iterator + self.tmem_p_offset[0] * tP_width_ratio,
            cute.append(tOrP.layout, cute.make_layout((self.s_stage,), stride=(tP_stage_stride,))),
        )

        block_info = BlockInfo(self.cta_tiler[0], self.cta_tiler[1])
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=mQ.shape[0],
            seqlen_k_static=mK.shape[0],
        )

        clc_response_ptr = storage.clc_response.data_ptr()
        clc_mbar_ptr = storage.clc_mbar_ptr.data_ptr()
        clc_pipeline_producer_group = cutlass_pipeline.CooperativeGroup(cutlass_pipeline.Agent.Thread)
        clc_pipeline_consumer_group = cutlass_pipeline.CooperativeGroup(cutlass_pipeline.Agent.Thread, self.threads_per_cta)
        clc_pipeline = cutlass_pipeline.PipelineClcFetchAsync.create(
            barrier_storage=clc_mbar_ptr,
            num_stages=self.sched_stages,
            producer_group=clc_pipeline_producer_group,
            consumer_group=clc_pipeline_consumer_group,
            tx_count=16,
        )
        tile_scheduler = self.tile_scheduler_cls.create(tile_sched_params, clc_response_ptr=clc_response_ptr)
        clc_consumer_state = cutlass_pipeline.make_pipeline_state(cutlass_pipeline.PipelineUserType.Consumer, self.sched_stages)
        tile_scheduler.set_clc_pipeline(clc_pipeline, clc_consumer_state)

        pipeline_init_wait()

        # CLC SCHEDULER WARP
        if warp_idx == self.clc_scheduler_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.clc_scheduler_warp(clc_pipeline, tile_scheduler)

        # LOAD
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.load_nvfp4(
                thr_mma_qk,
                thr_mma_pv,
                mQ,
                mK,
                mV,
                mQSF,
                mKSF,
                sQ,
                sK,
                sV,
                sSFA,
                sSFB,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                tma_atom_SFA,
                tma_atom_SFB,
                pipeline_q,
                pipeline_kv,
                block_info,
                tile_scheduler,
                mBlockIndex,
                block_sparse_num,
                mBlockNums,
            )

        # MMA
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.allocate(cute.arch.get_max_tmem_alloc_cols("sm_100"))
            tmem_alloc_barrier.arrive_and_wait()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            self.mma_nvfp4(
                tiled_mma_qk,
                tiled_mma_pv,
                sQ,
                sK,
                sV,
                sSFA,
                sSFB,
                tStS[None, None, None, 0],
                tOrP,
                pipeline_q,
                pipeline_kv,
                pipeline_s_p_o,
                pipeline_p_ready,
                pipeline_o_acc,
                tile_scheduler,
                block_sparse_num,
                mBlockNums,
                block_info,
                mBlockIndex,
                sOnesPtr,
            )
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        # Epilogue
        if warp_idx >= self.epilogue_warp_ids[0] and warp_idx <= self.epilogue_warp_ids[-1]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.epilogue_s2g(
                mO,
                sO,
                tma_atom_O,
                pipeline_o_epi,
                tile_scheduler,
            )

        # Softmax
        if warp_idx <= self.softmax1_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            tmem_alloc_barrier.arrive_and_wait()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            softmax_loop = partial(
                self.softmax_loop,
                softmax_scale_log2=softmax_scale_log2,
                softmax_scale=softmax_scale,
                sScale=sScale,
                mLSE=mLSE,
                pipeline_s_p_o=pipeline_s_p_o,
                pipeline_p_ready=pipeline_p_ready,
                pipeline_o_acc=pipeline_o_acc,
                pipeline_sm_stats=pipeline_sm_stats,
                sm_stats_barrier=sm_stats_barrier,
                block_info=block_info,
                tile_scheduler=tile_scheduler,
                mBlockIndex=mBlockIndex,
                mBlockSizes=mBlockSizes,
                block_sparse_num=block_sparse_num,
                mBlockNums=mBlockNums,
                mQScale=sQScaleOnes,
                sKScale=sKScale,
                seqlen_q=mQ.shape[0],
                seqlen_k=mK.shape[0],
            )
            stage = Int32(0 if warp_idx < self.softmax1_warp_ids[0] else 1)
            softmax_loop(stage=stage)
            tmem_alloc_barrier.arrive()

        # Correction
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_correction)
            tmem_alloc_barrier.arrive_and_wait()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            self.correction_loop(
                thr_mma_pv,
                tOtO,
                sScale,
                mLSE,
                sO,
                pipeline_s_p_o,
                pipeline_o_acc,
                pipeline_sm_stats,
                sm_stats_barrier,
                pipeline_o_epi,
                Float32(1.0),
                SeqlenInfoCls,
                tile_scheduler,
                block_sparse_num,
                mBlockNums,
                mVScale,
            )
            tmem_alloc_barrier.arrive()

        return

    kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    @cute.jit
    def load_nvfp4(
        self,
        thr_mma_qk: cute.ThrMma,
        thr_mma_pv: cute.ThrMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mQSF: cute.Tensor,
        mKSF: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_V: cute.CopyAtom,
        tma_atom_SFA: cute.CopyAtom,
        tma_atom_SFB: cute.CopyAtom,
        pipeline_q: pipeline.PipelineAsync,
        pipeline_kv: pipeline.PipelineAsync,
        block_info: BlockInfo,
        tile_scheduler: TileSchedulerProtocol,
        mBlockIndex: cute.Tensor,
        block_sparse_num: Int32,
        mBlockNums: Optional[cute.Tensor],
    ):
        """Sage FP8 blk128 load order; Q and every K also bring their 128-row scale block."""
        q_producer_phase = Int32(1)
        kv_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.kv_stage)
        num_heads = mQ.shape[2]
        # ((atom_v, rest_v), STAGE) and ((atom_v, rest_v), RestMN, RestK, RestL)
        gSFA = cute.local_tile(mQSF, cute.slice_(self.mma_tiler_qk, (None, 0, None)), (None, None, None))
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_SFA,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma_qk.partition_A(gSFA), 0, 3),
        )
        tAsSFA, tAgSFA = cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)
        gSFB = cute.local_tile(mKSF, cute.slice_(self.mma_tiler_qk, (0, None, None)), (None, None, None))
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_SFB,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(thr_mma_qk.partition_B(gSFB), 0, 3),
        )
        tBsSFB, tBgSFB = cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            sf_idx = batch_idx * num_heads + head_idx
            mQ_cur = mQ[None, None, None, batch_idx][None, None, head_idx]
            tiler_gQ = ((self.mma_tiler_qk[0] * self.q_stage), self.head_dim_padded)
            gQ = cute.local_tile(mQ_cur, tiler_gQ, (m_block, 0))
            gQ = layout_utils.select(cute.flat_divide(gQ, (self.mma_tiler_qk[0],)), mode=[0, 2, 1])
            mK_cur, mV_cur = [t[None, None, head_idx, batch_idx] for t in (mK, mV)]
            gK = cute.local_tile(mK_cur, cute.select(self.mma_tiler_qk, mode=[1, 2]), (None, 0))
            gV = cute.local_tile(mV_cur, cute.select(self.mma_tiler_pv, mode=[1, 2]), (0, None))
            tSgQ = thr_mma_qk.partition_A(gQ)
            tSgK = thr_mma_qk.partition_B(gK)
            tOgV = thr_mma_pv.partition_B(gV)
            load_Q_fn, _, _ = copy_utils.tma_get_copy_fn(tma_atom_Q, 0, cute.make_layout(1), tSgQ, sQ)
            tKsK, tKgK = cpasync.tma_partition(
                tma_atom_K,
                0,
                cute.make_layout(1),
                cute.group_modes(sK, 0, 3),
                cute.group_modes(tSgK, 0, 3),
            )
            tVsV, tVgV = cpasync.tma_partition(
                tma_atom_V,
                0,
                cute.make_layout(1),
                cute.group_modes(sV, 0, 3),
                cute.group_modes(tOgV, 0, 3),
            )

            load_K = partial(
                self.load_K_with_sf,
                tma_atom_K,
                tKgK,
                tKsK,
                tma_atom_SFB,
                tBgSFB,
                tBsSFB,
                sf_idx,
                pipeline_kv=pipeline_kv,
            )
            load_V = partial(self.load_KV, tma_atom_V, tVgV, tVsV, pipeline_kv=pipeline_kv, K_or_V="V")

            if const_expr(self.num_splits > 1):
                split_begin, raw_block_count = self._split_block_range(mBlockNums, block_sparse_num, batch_idx, head_idx, m_block, split_idx)
                process_tile = raw_block_count > Int32(0)
                block_iter_count = (raw_block_count + 1) & ~1
                mBlockIndex_split = cute.make_tensor(mBlockIndex.iterator + split_begin, mBlockIndex.layout)
                n_block = partial(
                    block_info.get_n_block_idx,
                    mBlockIndex_split,
                    batch_idx,
                    head_idx,
                    m_block,
                    max_i=cutlass.max(raw_block_count - 1, Int32(0)),
                )
            elif const_expr(mBlockNums is not None):
                raw_block_count = mBlockNums[batch_idx, head_idx, m_block]
                process_tile = raw_block_count > Int32(0) if const_expr(self.allow_empty_block_nums) else True
                block_iter_count = (raw_block_count + 1) & ~1
                n_block = partial(
                    block_info.get_n_block_idx,
                    mBlockIndex,
                    batch_idx,
                    head_idx,
                    m_block,
                    max_i=cutlass.max(raw_block_count - 1, Int32(0)),
                )
            else:
                process_tile = True
                block_iter_count = (block_sparse_num + 1) & ~1
                n_block = partial(
                    block_info.get_n_block_idx,
                    mBlockIndex,
                    batch_idx,
                    head_idx,
                    m_block,
                    max_i=cutlass.max(block_sparse_num - 1, Int32(0)),
                )

            if process_tile:
                # Load order: K[N-1], Q, K[N-2], {V[N-1-i], K[N-3-i]} x (N-2), V[1], V[0]
                load_K(block=n_block(block_iter_count - 1), producer_state=kv_producer_state)
                pipeline_q.producer_acquire_w_index_phase(0, q_producer_phase)
                tma_bar_ptr = pipeline_q.sync_object_full.get_barrier(0)
                load_Q_fn(src_idx=0, dst_idx=0, tma_bar_ptr=tma_bar_ptr)
                cute.copy(
                    tma_atom_SFA,
                    tAgSFA[None, m_block, 0, sf_idx],
                    tAsSFA[None, 0],
                    tma_bar_ptr=tma_bar_ptr,
                )
                kv_producer_state.advance()
                q_producer_phase ^= 1
                load_K(block=n_block(block_iter_count - 2), producer_state=kv_producer_state)
                kv_producer_state.advance()
                for i in cutlass.range(block_iter_count - 2, unroll=1):
                    load_V(
                        block=n_block(block_iter_count - 1 - i),
                        producer_state=kv_producer_state,
                        page_idx=None,
                    )
                    kv_producer_state.advance()
                    load_K(block=n_block(block_iter_count - 3 - i), producer_state=kv_producer_state)
                    kv_producer_state.advance()
                load_V(block=n_block(1), producer_state=kv_producer_state, page_idx=None)
                kv_producer_state.advance()
                load_V(block=n_block(0), producer_state=kv_producer_state, page_idx=None)
                kv_producer_state.advance()

            tile_scheduler.prefetch_next_work()
            work_tile = tile_scheduler.consumer_advance()

        pipeline_kv.producer_tail(kv_producer_state)
        pipeline_q.producer_acquire_w_index_phase(self.q_stage - 1, q_producer_phase)

    @cute.jit
    def load_K_with_sf(
        self,
        tma_atom_K: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        tma_atom_SFB: cute.CopyAtom,
        tBgSFB: cute.Tensor,
        tBsSFB: cute.Tensor,
        sf_idx: Int32,
        block: Int32,
        pipeline_kv: pipeline.PipelineAsync,
        producer_state: pipeline.PipelineState,
    ):
        """One K stage: E2M1 K and its 128-row scale block on the same barrier."""
        stage = producer_state.index
        pipeline_kv.producer_acquire(producer_state)
        tma_bar_ptr = pipeline_kv.producer_get_barrier(producer_state)
        cute.copy(tma_atom_K, tKgK[None, block], tKsK[None, stage], tma_bar_ptr=tma_bar_ptr)
        cute.copy(tma_atom_SFB, tBgSFB[None, block, 0, sf_idx], tBsSFB[None, stage], tma_bar_ptr=tma_bar_ptr)

    def _s2t_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        """SMEM -> TMEM scale-factor copy (tcgen05.cp 4x32x128b), as in the CUTLASS block-scaled GEMM."""
        tSsSF = cute.filter_zeros(sSF)
        tStSF = cute.filter_zeros(tSF)
        copy_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), self.sf_dtype)
        tiled_copy = tcgen05.make_s2t_copy(copy_atom, tStSF)
        thr_copy = tiled_copy.get_slice(0)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tSsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(tSsSF))
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
        tStSF_s2t = thr_copy.partition_D(tStSF)
        return tiled_copy, tSsSF_s2t, tStSF_s2t

    @cute.jit
    def gemm_qk(
        self,
        tiled_mma_qk: cute.TiledMma,
        tStS: cute.Tensor,
        tSrQ: cute.Tensor,  # (MMA, MMA_M, MMA_K)
        tSrK: cute.Tensor,  # (MMA, MMA_N, MMA_K)
        tCtSFA: cute.Tensor,
        tCtSFB: cute.Tensor,
    ):
        """S = Q K^T with both K=64 instructions; every field is set before its instruction."""
        for kblock in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, kblock != 0)
            tiled_mma_qk.set(tcgen05.Field.SFA, tCtSFA[None, None, kblock].iterator)
            tiled_mma_qk.set(tcgen05.Field.SFB, tCtSFB[None, None, kblock].iterator)
            cute.gemm(tiled_mma_qk, tStS, tSrQ[None, None, kblock], tSrK[None, None, kblock], tStS)

    @cute.jit
    def gemm_S(
        self,
        tiled_mma_qk: cute.TiledMma,
        tStS: cute.Tensor,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,  # (MMA, MMA_N, MMA_K, STAGE)
        tCtSFA: cute.Tensor,
        tCtSFB: cute.Tensor,
        copy_sfb: cute.TiledCopy,
        tSsSFB: cute.Tensor,
        tStSFB: cute.Tensor,
        k_stage: Int32,
    ):
        # tcgen05.cp and the MMAs that read its columns issue in order from this thread.
        cute.copy(copy_sfb, tSsSFB[None, None, None, None, k_stage], tStSFB)
        self.gemm_qk(tiled_mma_qk, tStS, tSrQ, tSrK[None, None, None, k_stage], tCtSFA, tCtSFB)

    @cute.jit
    def mma_nvfp4(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        tStS: cute.Tensor,
        tOrP: cute.Tensor,
        pipeline_q: pipeline.PipelineAsync,
        pipeline_kv: pipeline.PipelineAsync,
        pipeline_s_p_o: pipeline.PipelineAsync,
        pipeline_p_ready: pipeline.PipelineAsync,
        pipeline_o_acc: pipeline.PipelineAsync,
        tile_scheduler: TileSchedulerProtocol,
        block_sparse_num: Int32,
        mBlockNums: Optional[cute.Tensor],
        block_info: BlockInfo,
        mBlockIndex: cute.Tensor,
        sOnesPtr: cutlass.Pointer,
    ):
        """Sage FP8 blk128 MMA schedule with the QK MMA replaced by its NVFP4 form.

        The Sage K scales are not published: softmax reads the unit slots initialized at launch.
        """
        tSrQ = tiled_mma_qk.make_fragment_A(sQ)[None, None, None, 0]
        tSrK = tiled_mma_qk.make_fragment_B(sK)
        tOrV = tiled_mma_pv.make_fragment_B(sV)
        # Scale factors live in TMEM past the two P slots.
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tStS.iterator + self.tmem_sfa_offset, dtype=self.sf_dtype),
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma_qk,
                self.mma_tiler_qk,
                self.sf_vec_size,
                cute.slice_(sSFA.layout, (None, None, None, 0)),
            ),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tStS.iterator + self.tmem_sfb_offset, dtype=self.sf_dtype),
            blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma_qk,
                self.mma_tiler_qk,
                self.sf_vec_size,
                cute.slice_(sSFB.layout, (None, None, None, 0)),
            ),
        )
        copy_sfa, tSsSFA, tStSFA = self._s2t_partition(sSFA, tCtSFA)
        copy_sfb, tSsSFB, tStSFB = self._s2t_partition(sSFB, tCtSFB)

        gemm_S = partial(self.gemm_S, tiled_mma_qk, tStS, tSrQ, tSrK, tCtSFA, tCtSFB, copy_sfb, tSsSFB, tStSFB)
        gemm_Pi = [
            partial(
                self.gemm_fused_pv,
                Int32(self.tmem_o_offset[stage]),
                Int32(self.tmem_p_offset[stage]),
                sOnesPtr,
            )
            for stage in range(self.s_stage)
        ]

        mma_q_consumer_phase = Int32(0)
        mma_kv_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.kv_stage)
        s_read_barrier = _SubsetNamedBarrier(barrier_id=12, num_threads=160)
        phase_s0 = Int32(0)
        phase_s1 = Int32(0)

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx

            # The MMA warp needs only the (even-rounded) block count; the loader resolves indices.
            if const_expr(self.num_splits > 1):
                _, raw_block_count = self._split_block_range(mBlockNums, block_sparse_num, batch_idx, head_idx, m_block, split_idx)
                process_tile = raw_block_count > Int32(0)
                block_iter_count = (raw_block_count + 1) & ~1
            elif const_expr(mBlockNums is not None):
                raw_block_count = mBlockNums[batch_idx, head_idx, m_block]
                process_tile = raw_block_count > Int32(0) if const_expr(self.allow_empty_block_nums) else True
                block_iter_count = (raw_block_count + 1) & ~1
            else:
                raw_block_count = block_sparse_num
                process_tile = True
                block_iter_count = (block_sparse_num + 1) & ~1

            if process_tile:
                # Pipeline KV order: K0, K1, V0, K2, V1, K3, V2, ...
                pipeline_q.consumer_wait_w_index_phase(0, mma_q_consumer_phase)
                mma_q_consumer_phase ^= 1
                cute.copy(copy_sfa, tSsSFA[None, None, None, None, 0], tStSFA)

                # S0 = Q @ K0
                pipeline_kv.consumer_wait(mma_kv_consumer_state)
                gemm_S(mma_kv_consumer_state.index)
                pipeline_s_p_o.producer_commit_w_index(0)
                pipeline_kv.consumer_release(mma_kv_consumer_state)
                mma_kv_consumer_state.advance()

                # S1 = Q @ K1, once softmax 0 has read S0 from the single S tile
                pipeline_kv.consumer_wait(mma_kv_consumer_state)
                s_read_barrier.arrive_and_wait_w_index(index=0)
                fp8_helpers.tcgen05_fence_after_thread_sync()
                gemm_S(mma_kv_consumer_state.index)
                pipeline_s_p_o.producer_commit_w_index(1)
                pipeline_kv.consumer_release(mma_kv_consumer_state)
                mma_kv_consumer_state.advance()

                O_acc_s0 = False
                O_acc_s1 = False
                Vi_index = mma_kv_consumer_state.index
                mma_kv_release_state = mma_kv_consumer_state.clone()
                tOrVi = tOrV[None, None, None, Vi_index]
                sV_cur = sV[None, None, None, Vi_index]

                pair_count = (block_iter_count - 2) // 2
                for i in cutlass.range(pair_count, unroll=1):
                    for stage in cutlass.range_constexpr(self.s_stage):
                        if const_expr(stage == 0):
                            phase_cur, O_acc_cur = phase_s0, O_acc_s0
                        else:
                            phase_cur, O_acc_cur = phase_s1, O_acc_s1
                        # V of the earlier block, then the next K
                        pipeline_kv.consumer_wait(mma_kv_consumer_state)
                        mma_kv_release_state = mma_kv_consumer_state.clone()
                        Vi_index = mma_kv_consumer_state.index
                        tOrVi = tOrV[None, None, None, Vi_index]
                        sV_cur = sV[None, None, None, Vi_index]
                        mma_kv_consumer_state.advance()
                        pipeline_kv.consumer_wait(mma_kv_consumer_state)
                        s_read_barrier.arrive_and_wait_w_index(index=0)
                        fp8_helpers.tcgen05_fence_after_thread_sync()
                        gemm_S(mma_kv_consumer_state.index)
                        pipeline_s_p_o.producer_commit_w_index(stage)
                        pipeline_s_p_o.producer_acquire_w_index_phase(stage, phase_cur)
                        gemm_Pi[stage](tCrB=tOrVi, sB=sV_cur, zero_init=not O_acc_cur)
                        pipeline_o_acc.producer_commit_w_index(stage)
                        if const_expr(stage == 0):
                            phase_s0 ^= 1
                            O_acc_s0 = True
                        else:
                            phase_s1 ^= 1
                            O_acc_s1 = True
                        pipeline_kv.consumer_release(mma_kv_release_state)
                        pipeline_kv.consumer_release(mma_kv_consumer_state)
                        mma_kv_consumer_state.advance()

                # Retire the final raw-score read credit before the next tile.
                s_read_barrier.arrive_and_wait_w_index(index=0)
                fp8_helpers.tcgen05_fence_after_thread_sync()
                pipeline_q.consumer_release_w_index(0)

                # Last two PV GEMMs: stage 0, then stage 1
                for epi_stage in cutlass.range_constexpr(2):
                    if const_expr(epi_stage == 0):
                        epi_p, epi_zi = phase_s0, not O_acc_s0
                    else:
                        epi_p, epi_zi = phase_s1, not O_acc_s1
                    pipeline_kv.consumer_wait(mma_kv_consumer_state)
                    Vi_index = mma_kv_consumer_state.index
                    pipeline_s_p_o.producer_acquire_w_index_phase(epi_stage, epi_p)
                    gemm_Pi[epi_stage](
                        tCrB=tOrV[None, None, None, Vi_index],
                        sB=sV[None, None, None, Vi_index],
                        zero_init=epi_zi,
                    )
                    pipeline_o_acc.producer_commit_w_index(epi_stage)
                    pipeline_kv.consumer_release(mma_kv_consumer_state)
                    mma_kv_consumer_state.advance()
                phase_s0 ^= 1
                phase_s1 ^= 1

            work_tile = tile_scheduler.consumer_advance()
