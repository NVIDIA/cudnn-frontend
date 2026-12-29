# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Dense GEMM for Rubin (sm_107) with the CLC dynamic tile scheduler or the counter scheduler. From NVIDIA/cutlass b2f249ac
examples/python/CuTeDSL/cute/rubin/kernel/dense_gemm/dense_gemm_persistent.py."""

from typing import Optional, Tuple, Type, Union, Literal

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as testing
import cutlass.utils as utils
from cutlass.utils import is_fp8_dtype
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.rubin_helpers as sm107_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import CollectorOp
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator, TmemAllocator, get_smem_capacity_in_bytes
from cudnn._cutlass_helpers.static_persistent_tile_scheduler import PersistentTileSchedulerParams, StaticPersistentTileScheduler, WorkTileInfo

from . import moe_dense_gemm_sm100
from .moe_dense_tile_claim import TileClaimRing, make_claim_storage_struct


class MoEDenseGemmBf16Kernel(moe_dense_gemm_sm100.MoEDenseGemmBf16Kernel):
    """Persistent dense GEMM kernel for Rubin: the sm100 CLC dynamic kernel with sm_107 limits, an explicit MMA
    instruction shape and keep/reuse (FP8, mma_tiler M = 2 x mma_inst_shape M). No cluster split-K."""

    @staticmethod
    def _is_breuse_requested(mma_tiler: Tuple[int, int, int], mma_inst_shape: Tuple[int, int, int]):
        return mma_tiler[0] == 2 * mma_inst_shape[0]

    @staticmethod
    def _is_breuse_supported(a_dtype, b_dtype):
        supported_dtype = (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
        return all(d in supported_dtype for d in (a_dtype, b_dtype))

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler: Tuple[int, int, int],
        mma_inst_shape: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        use_tma_store: bool,
        swizzle_size: int = 1,
        raster_along: Literal["m", "n"] = "m",
        scheduler_type: Type = utils.ClcDynamicPersistentTileScheduler,
        launch_dependents_at_entry: bool = False,
        use_pdl: bool = False,
        epilogue_activation: str = "none",
        store_preactivation: bool = False,
    ):
        """Initialize the Rubin persistent dense GEMM kernel; scheduler_type, base / tail and the epilogue (activation,
        H) as in sm100's."""
        super().__init__(
            acc_dtype,
            use_2cta_instrs,
            mma_inst_shape[0:2],
            cluster_shape_mn,
            use_tma_store,
            swizzle_size,
            raster_along,
            scheduler_type=scheduler_type,
            launch_dependents_at_entry=launch_dependents_at_entry,
            use_pdl=use_pdl,
            epilogue_activation=epilogue_activation,
            store_preactivation=store_preactivation,
        )
        self.arch = "sm_107"
        self.smem_capacity = get_smem_capacity_in_bytes(self.arch)
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.arch)
        self.mma_tiler = mma_tiler
        self.mma_inst_shape = mma_inst_shape
        # The keep/reuse accumulator pattern is controlled by mma_inst_shape and mma_tiler; its runtime data type limits are
        # enforced when __call__ is called
        self.enable_breuse = False

    def _get_mma_permutation_mnk(self):
        if cutlass.const_expr(self.use_2cta_instrs and self.enable_breuse):
            m_layout = cute.make_layout(
                shape=(self.mma_inst_shape[0] // 2, 2, 2),
                stride=(1, self.mma_inst_shape[0], self.mma_inst_shape[0] // 2),
            )
            return (m_layout, self.mma_inst_shape[1], self.mma_inst_shape[2])

        else:
            return (1, 1, 1)

    def _create_tiled_mma(self):
        return sm107_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_inst_shape,
            permutation_mnk=self._get_mma_permutation_mnk(),
        )

    def _create_tiled_mma_bkeep(self):
        """Create TiledMma for keep operation (with fill collector for B)."""
        return sm107_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_inst_shape,
            permutation_mnk=self._get_mma_permutation_mnk(),
            b_collector_op=CollectorOp.FILL,
        )

    def _create_tiled_mma_breuse(self):
        """Create TiledMma for reuse operation (with lastuse collector for B)."""
        return sm107_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_inst_shape,
            permutation_mnk=self._get_mma_permutation_mnk(),
            b_collector_op=CollectorOp.LASTUSE,
        )

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs"""
        # Configure tiled mma
        tiled_mma = self._create_tiled_mma()

        # Compute mma/cluster/tile shapes
        self.mma_inst_tile_k = self.mma_tiler[2] // self.mma_inst_shape[2]

        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Compute epilogue subtile
        if cutlass.const_expr(self.is_gated):
            # One gate or up block per subtile, as sm100's
            self.epi_tile = (self.cta_tile_shape_mnk[0], moe_dense_gemm_sm100.GLU_BLOCK_COLUMNS)
        else:
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.c_layout,
                self.c_dtype,
            )

        c_smem_layout = None
        if cutlass.const_expr(self.use_tma_store):
            c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory
        _, self.num_ab_stage, self.num_c_stage = moe_dense_gemm_sm100._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.c_dtype,
            self.smem_capacity - self.epilogue_smem_bytes(),
            self.occupancy,
            self.use_tma_store,
            c_smem_layout,
        )
        # Each acc stage occupies cta_tile_n TMEM columns; keep/reuse doubles this (keep + reuse accumulators),
        # e.g. CTA_N = 160/192/224/256 + b-reuse would all have 1 acc stage in TMEM
        cols_per_acc_stage = self.cta_tile_shape_mnk[1] * (2 if self.enable_breuse else 1)
        self.num_acc_stage = min(2, self.num_tmem_alloc_cols // cols_per_acc_stage)
        if self.num_acc_stage == 0:
            raise ValueError(
                f"No accumulator stages fit in TMEM: arch={self.arch}, "
                f"tmem_capacity={self.num_tmem_alloc_cols}, cols_per_acc_stage={cols_per_acc_stage} "
                f"(cta_tile_n={self.cta_tile_shape_mnk[1]}, enable_breuse={self.enable_breuse})"
            )

        # Setup clc stage by default
        self.num_clc_stage = 1
        assert self.num_clc_stage == 1, "Only single-stage CLC pipeline is supported"

        # Compute A/B/C shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage)
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage)
        self.c_smem_layout_staged = None
        if self.use_tma_store:
            self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage)

    # GPU device kernel
    @cute.jit
    def kernel_impl(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: Union[utils.ClcDynamicPersistentTileSchedulerParams, PersistentTileSchedulerParams],
        epilogue_op: cutlass.Constexpr,
        tiled_mma_bkeep: Optional[cute.TiledMma],
        tiled_mma_breuse: Optional[cute.TiledMma],
        cluster_shape_mn: Tuple[int, int],
        is_a_mcast: bool,
        is_b_mcast: bool,
        workspace_ptr: Optional[cute.Pointer] = None,
        tma_atom_h: Optional[cute.CopyAtom] = None,
        mH_mnl=None,
        release_zero_arg: Optional[cutlass.Int32] = None,
    ):
        """GPU device kernel implementation performing the Persistent batched GEMM computation."""
        if cutlass.const_expr(self.launch_dependents_at_entry):
            cute.arch.griddepcontrol_launch_dependents()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        # Prefetch tma desc
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(self.use_tma_store):
                cpasync.prefetch_descriptor(tma_atom_c)
            if cutlass.const_expr(self.store_preactivation):
                cpasync.prefetch_descriptor(tma_atom_h)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        # Setup cta/thread coordinates
        # Coords inside cluster
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_first_cta_in_cluster = cta_rank_in_cluster == 0
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
            clc_response_align_bytes = self.num_clc_response_bytes
            clc_response: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 4],
                clc_response_align_bytes,
            ]
            if cutlass.const_expr(self.use_claim_counter):
                claim: make_claim_storage_struct()

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)
        epilogue_smem = self.allocate_epilogue_smem(smem)

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Warp)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            enable_multicast_signaling=True,
            defer_sync=True,
        ).make_participants()

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Initialize clc_pipeline (barrier) and states
        clc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_clc_consumer_threads = 32 * (1 + cute.size(self.cluster_shape_mn) * (1 + len(self.epilogue_warp_id) + 1 + len(self.EPILOGUE_LOAD_WARPS)))
        clc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_clc_consumer_threads)
        clc_pipeline = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.clc_mbar_ptr.data_ptr(),
            num_stages=self.num_clc_stage,
            producer_group=clc_pipeline_producer_group,
            consumer_group=clc_pipeline_consumer_group,
            tx_count=self.num_clc_response_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem_dealloc_barrier = None
        if cutlass.const_expr(not self.use_tma_store):
            tmem_dealloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_dealloc_sync_bar_id,
                num_threads=32 * len(self.epilogue_warp_id),
            )
        claim_ring = None
        if cutlass.const_expr(self.use_claim_counter):
            claim_ring = TileClaimRing(
                storage.claim,
                workspace_ptr,
                self.cta_tile_shape_mnk,
                self.cluster_shape_mn,
                32 * len((self.tma_warp_id, self.mma_warp_id, *self.epilogue_warp_id, *self.EPILOGUE_LOAD_WARPS)),
                self.claim_sync_bar_id,
                release_zero_arg,
            )
        # Tensor memory dealloc barrier init
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            arch=self.arch,
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

        # Initial clc response pointer
        clc_response_ptr = storage.clc_response.data_ptr()

        clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_clc_stage)

        # Setup smem tensor A/B/C
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )

        # Compute multicast mask for A/B buffer full
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(is_a_mcast or is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)

        # Local_tile partition global tensors
        # (bM, bK, RestM, RestK, RestL)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        # (bN, bK, RestN, RestK, RestL)
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        # (bM, bN, RestM, RestN, RestL)
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.c_mma_tiler(), (None, None, 0)), (None, None, None))
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        # Partition global tensor for TiledMMA_A/B/C
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgC = thr_mma.partition_C(gC_mnl)
        tCgH = self.partition_epilogue_tensor(thr_mma, mH_mnl)

        # Partition global/shared tensor for TMA load A/B
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Cluster wait before tensor memory alloc
        pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

        # Construct the scheduler
        if cutlass.const_expr(self.use_claim_counter):
            # Upstream's static tile math on claimed indices; the consumer warps read their first claim below.
            tile_sched = claim_ring.scheduler(StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()))
            # An invalid tile that only gives work_tile its type before the warp branches.
            work_tile = WorkTileInfo((cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)), False)
        else:
            tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                tile_sched_params,
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
                clc_response_ptr,
            )
            work_tile = tile_sched.initial_work_tile_info()

        # Specialized TMA load warp

        if warp_idx == self.tma_warp_id:
            # Persistent tile scheduling loop

            if cutlass.const_expr(self.use_claim_counter):
                work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                # Slice to per mma tile index
                # ((atom_v, rest_v), RestK)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                # ((atom_v, rest_v), RestK)
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

                # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()

                # Tma load loop
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    # Conditionally wait for AB buffer empty
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)

                    # TMA load A/B
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, handle.count)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, handle.count)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_full_mcast_mask,
                    )

                    # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt + k_tile + 1
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = ab_producer.try_acquire()

                # Advance to next tile
                if cutlass.const_expr(self.use_claim_counter):
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                else:
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
            # Wait A/B buffer empty
            ab_producer.tail()

        # Sched warp (counter: the claim warp, in every CTA)
        if cutlass.const_expr(self.use_claim_counter):
            if warp_idx == self.sched_warp_id:
                claim_ring.produce(cute.size(tile_sched_params.problem_layout_ncluster_mnl))
        if cutlass.const_expr(not self.use_claim_counter):
            if warp_idx == self.sched_warp_id and is_first_cta_in_cluster:
                # Persistent tile scheduling loop
                clc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.ProducerConsumer, self.num_clc_stage)

                while work_tile.is_valid_tile:
                    # Advance to next tile
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbarrier_addr = clc_pipeline.producer_get_barrier(clc_producer_state)
                    tile_sched.advance_to_next_work(mbarrier_addr)
                    clc_producer_state.advance()

                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

        # Specialized MMA warp
        if warp_idx == self.mma_warp_id:
            # Retrieving tensor memory ptr and make accumulator tensor
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)

            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            # Persistent tile scheduling loop
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)

            if cutlass.const_expr(self.use_claim_counter):
                work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]

                # Peek (try_wait) AB buffer full for k_tile = 0
                ab_consumer.reset()
                peek_ab_full_status = cutlass.Boolean(1)
                if is_leader_cta:
                    peek_ab_full_status = ab_consumer.try_wait()

                # Wait for accumulator buffer empty
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                # Mma mainloop
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        handle = ab_consumer.wait_and_advance(peek_ab_full_status)

                        # tCtAcc += tCrA * tCrB
                        tile_crd = (None, None, None, handle.index)

                        # Get current stage tensors (3D)
                        # tCrA has shape (MMA, MMA_M, MMA_K, STAGE) -> (MMA, MMA_M, MMA_K)
                        tCrA_stage = tCrA[tile_crd]
                        # tCrB has shape (MMA, MMA_N, MMA_K, STAGE) -> (MMA, MMA_N, MMA_K)
                        tCrB_stage = tCrB[tile_crd]

                        # Check if we should use keep/reuse pattern
                        if cutlass.const_expr(self.enable_breuse):
                            # Slice accumulator once (shared across k_phase)
                            tCtAcc_keep = tCtAcc[(None, 0, 0)]
                            tCtAcc_reuse = tCtAcc[(None, 1, 0)]

                            for k_phase in range(self.mma_inst_tile_k):
                                # keep/reuse pattern

                                # B slice - select N=0 from (MMA, MMA_N, MMA_K) -> (MMA, MMA_K)
                                # C++ SliceOp(tcrb, coord(_, 0))
                                tCrB_slice = tCrB_stage[(None, 0, k_phase)]

                                # Keep operation - first A slice: select M=0 from (MMA, MMA_M, MMA_K) -> (MMA, MMA_K)
                                # C++ SliceOp(tcra, coord(_, 0))
                                tCrA_keep = tCrA_stage[(None, 0, k_phase)]

                                tiled_mma_bkeep.set(
                                    tcgen05.Field.ACCUMULATE,
                                    k_tile != 0 or k_phase != 0,
                                )
                                cute.gemm(
                                    tiled_mma_bkeep,
                                    tCtAcc_keep,
                                    tCrA_keep,
                                    tCrB_slice,
                                    tCtAcc_keep,
                                )

                                # Reuse operation - second A slice: select M=1 from (MMA, MMA_M, MMA_K) -> (MMA, MMA_K)
                                # C++ SliceOp(tcra, coord(_, 1))
                                tCrA_reuse = tCrA_stage[(None, 1, k_phase)]

                                tiled_mma_breuse.set(
                                    tcgen05.Field.ACCUMULATE,
                                    k_tile != 0 or k_phase != 0,
                                )
                                cute.gemm(
                                    tiled_mma_breuse,
                                    tCtAcc_reuse,
                                    tCrA_reuse,
                                    tCrB_slice,
                                    tCtAcc_reuse,
                                )
                        else:
                            # Regular kernel pattern
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA_stage,
                                tCrB_stage,
                                tCtAcc,
                            )

                        # Async arrive AB buffer empty
                        handle.release()

                        # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
                        peek_ab_full_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_full_status = ab_consumer.try_wait()

                # Async arrive accumulator buffer full
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                # Advance to next tile
                if cutlass.const_expr(self.use_claim_counter):
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                else:
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
            # Wait for accumulator buffer empty
            acc_pipeline.producer_tail(acc_producer_state)

        # Epilogue load warp: a gated epilogue's inputs, tile by tile in the epilogue's order
        if cutlass.const_expr(len(self.EPILOGUE_LOAD_WARPS) > 0):
            if warp_idx == self.EPILOGUE_LOAD_WARPS[0]:
                if cutlass.const_expr(self.use_claim_counter):
                    work_tile = tile_sched.initial_work_tile_info()
                tiles_loaded = cutlass.Int32(0)
                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    mma_tile_coord_mnl = (
                        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                        cur_tile_coord[1],
                        cur_tile_coord[2],
                    )
                    self.epilogue_load_tile(tCgH, epilogue_smem, epi_tile, mma_tile_coord_mnl, tiles_loaded)
                    tiles_loaded += cutlass.Int32(1)
                    if cutlass.const_expr(self.use_claim_counter):
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()
                    else:
                        clc_pipeline.consumer_wait(clc_consumer_state)
                        work_tile = tile_sched.get_current_work()
                        clc_pipeline.consumer_release(clc_consumer_state)
                        clc_consumer_state.advance()
                self.epilogue_load_tail(epilogue_smem, tiles_loaded)

        sC = None
        if cutlass.const_expr(self.use_tma_store):
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC = smem.allocate_tensor(
                element_type=self.c_dtype,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )

        # Specialized epilogue warps
        if warp_idx < self.mma_warp_id:
            # Alloc tensor memory buffer
            tmem.allocate(self.num_tmem_alloc_cols)

            # Retrieving tensor memory ptr and make accumulator tensor
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            # Persistent tile scheduling loop for epilogue
            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            if cutlass.const_expr(self.use_tma_store):
                assert tma_atom_c is not None and sC is not None
                c_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * len(self.epilogue_warp_id),
                )
                c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.num_c_stage, producer_group=c_producer_group)
            # CLC queries are issued only by the scheduler warp, so the epilogue warp's scheduler-local counter does
            # not advance: track completed tiles locally to rotate TMA-store SMEM stages correctly.
            num_tiles_executed = cutlass.Int32(0)

            if cutlass.const_expr(self.use_claim_counter):
                work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                if cutlass.const_expr(self.is_gated):
                    acc_consumer_state = self.gated_epilogue_tma_store(
                        tidx,
                        warp_idx,
                        tma_atom_c,
                        tCtAcc,
                        sC,
                        tCgC,
                        tma_atom_h,
                        tCgH,
                        epi_tile,
                        num_tiles_executed,
                        mma_tile_coord_mnl,
                        acc_consumer_state,
                        acc_pipeline,
                        c_pipeline,
                        epilogue_smem=epilogue_smem,
                    )
                elif cutlass.const_expr(self.use_tma_store):
                    acc_consumer_state = utils.gemm.sm100.epilogue_tma_store(
                        self,
                        tidx,
                        warp_idx,
                        tma_atom_c,
                        tCtAcc,
                        sC,
                        tCgC,
                        epi_tile,
                        num_tiles_executed,
                        epilogue_op,
                        mma_tile_coord_mnl,
                        acc_consumer_state,
                        acc_pipeline,
                        c_pipeline,
                    )
                else:
                    acc_consumer_state = utils.gemm.sm100.epilogue(
                        self,
                        tidx,
                        tCtAcc,
                        tCgC,
                        epi_tile,
                        epilogue_op,
                        mma_tile_coord_mnl,
                        acc_consumer_state,
                        acc_pipeline,
                    )
                num_tiles_executed += cutlass.Int32(1)
                # Advance to next tile
                if cutlass.const_expr(self.use_claim_counter):
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                else:
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    work_tile = tile_sched.get_current_work()
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()

            if cutlass.const_expr(self.use_tma_store):
                # Wait for C store complete
                c_pipeline.producer_tail()
            else:
                # Synchronize before TMEM dealloc (done by the caller)
                tmem_dealloc_barrier.arrive_and_wait()

            # Dealloc the tensor memory buffer
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # Counter: cluster-exit barrier from all threads; a peer's last claim release must not reach an exited leader.
        if cutlass.const_expr(self.use_claim_counter and cute.size(self.cluster_shape_mn) > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        if cutlass.const_expr(self.use_pdl):
            # Work behind the tail on the stream follows the base's grid too.
            cute.arch.griddepcontrol_wait()

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: Union[utils.ClcDynamicPersistentTileSchedulerParams, PersistentTileSchedulerParams],
        epilogue_op: cutlass.Constexpr,
        tiled_mma_bkeep: Optional[cute.TiledMma] = None,
        tiled_mma_breuse: Optional[cute.TiledMma] = None,
        workspace_ptr: Optional[cute.Pointer] = None,
        tma_atom_h: Optional[cute.CopyAtom] = None,
        mH_mnl=None,
        release_zero_arg: Optional[cutlass.Int32] = None,
    ):
        """GPU device kernel performing the Persistent batched GEMM computation."""
        self.kernel_impl(
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            tma_atom_c,
            mC_mnl,
            cluster_layout_vmnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            c_smem_layout_staged,
            epi_tile,
            tile_sched_params,
            epilogue_op,
            tiled_mma_bkeep,
            tiled_mma_breuse,
            self.cluster_shape_mn,
            self.is_a_mcast,
            self.is_b_mcast,
            workspace_ptr,
            tma_atom_h,
            mH_mnl,
            release_zero_arg,
        )

    kernel.set_name_prefix("cudnn")

    def check_supported_dtypes(self, a_dtype, b_dtype, c_dtype):
        """Validate data types for Rubin."""
        valid_ab_dtypes = {
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.TFloat32,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        }
        if a_dtype not in valid_ab_dtypes or b_dtype not in valid_ab_dtypes:
            raise testing.CantImplementError(
                f"Unsupported input types: {a_dtype} and {b_dtype}. " f"Supported: Float16, BFloat16, TFloat32, Float8E4M3FN, Float8E5M2"
            )
        if not is_fp8_dtype(a_dtype) and a_dtype != b_dtype:
            raise testing.CantImplementError(f"Float16/BFloat16/TFloat32 requires matching A and B types, got {a_dtype} and {b_dtype}")
        if self.acc_dtype not in {cutlass.Float32, cutlass.Float16}:
            raise testing.CantImplementError(f"This example only supports Float32 or Float16 accumulator, got {self.acc_dtype}")

        # Call parent to check additional constraints (acc/ab/c compatibility)
        return super().check_supported_dtypes(a_dtype, b_dtype, c_dtype)

    def check_mma_tiler_and_cluster_shape(
        self,
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
    ):
        """Validate the MMA tiler and cluster shape for Rubin."""
        # Check for F16/BF16/TF32 data types
        if a_dtype == cutlass.TFloat32 and b_dtype == cutlass.TFloat32:
            if self.mma_inst_shape[2] != 8:
                raise testing.CantImplementError(f"K=8 MMA instruction is expected with A = B = TFloat32, " f"got mma_inst_shape.k = {self.mma_inst_shape[2]}")
        if a_dtype in (cutlass.Float16, cutlass.BFloat16) and b_dtype == a_dtype:
            if self.mma_inst_shape[2] != 16:
                raise testing.CantImplementError(
                    f"K=16 MMA instruction is expected with A = B = Float16/BFloat16, " f"got mma_inst_shape.k = {self.mma_inst_shape[2]}"
                )

        # K=64 is only supported for FP8 input types on both A and B
        if self.mma_inst_shape[2] == 64:
            if not is_fp8_dtype(a_dtype) or not is_fp8_dtype(b_dtype):
                raise testing.CantImplementError(f"K=64 MMA instruction is only supported for FP8 input types, " f"got a_dtype={a_dtype}, b_dtype={b_dtype}")
            if not self.use_2cta_instrs and self.mma_inst_shape[0] != 128:
                raise testing.CantImplementError(f"For K=64 with use_2cta_instrs=False, mma_inst_shape M must be 128, got {self.mma_inst_shape[0]}")
            elif self.use_2cta_instrs and self.mma_inst_shape[0] != 256:
                raise testing.CantImplementError(f"For K=64 with use_2cta_instrs=True, mma_inst_shape M must be 256, got {self.mma_inst_shape[0]}")

        if self._is_breuse_requested(self.mma_tiler, self.mma_inst_shape) and not self._is_breuse_supported(a_dtype, b_dtype):
            raise testing.CantImplementError(f"B-reuse is requested for an unsupported data type in this example: a={a_dtype}, b={b_dtype}")

        if (self.mma_tiler[0] // self.mma_inst_shape[0] != 2 and self.mma_tiler[0] // self.mma_inst_shape[0] != 1) or self.mma_tiler[1] != self.mma_inst_shape[
            1
        ]:
            raise testing.CantImplementError(f"Invalid mma tiler: {self.mma_tiler} with mma_inst_shape: {self.mma_inst_shape}")
        # Call parent to check common constraints
        super().check_mma_tiler_and_cluster_shape()

    def can_implement(
        self,
        mnkl: Tuple[int, int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Determine if the given tensor configuration can be implemented by this kernel."""
        try:
            self.check_supported_dtypes(a_dtype, b_dtype, c_dtype)
            self.check_mma_tiler_and_cluster_shape(a_dtype, b_dtype)
            m, n, k, l = mnkl
            self.check_tensor_alignment(m, n, k, l, a_dtype, b_dtype, c_dtype, a_major, b_major, c_major)
            self.check_epilog_store_option(m, n)
            self.check_tile_coverage(m, n, l)
            self.check_epilogue_activation(n)
        except testing.CantImplementError:
            return False
        return True

    def check_epilog_store_option(self, m: int, n: int):
        """Validate epilogue store option for Rubin."""
        cta_tile_shape_mn = (
            self.mma_tiler[0] // (2 if self.use_2cta_instrs else 1),
            self.mma_tiler[1],
        )
        if not self.use_tma_store:
            if not (m % cta_tile_shape_mn[0] == 0 and n % cta_tile_shape_mn[1] == 0):
                raise testing.CantImplementError(f"Problem shape {m}, {n} must be divisible by cta tile shape " f"{cta_tile_shape_mn} for non TMA store")
            m_per_swizzle = (m // cta_tile_shape_mn[0]) // self.cluster_shape_mn[0]
            n_per_swizzle = (n // cta_tile_shape_mn[1]) // self.cluster_shape_mn[1]
            if m_per_swizzle == 0 or n_per_swizzle == 0:
                raise testing.CantImplementError(
                    f"Problem shape {m}, {n} does not have enough tiles for " f"cluster shape {self.cluster_shape_mn} with cta tile " f"{cta_tile_shape_mn}"
                )
            if (m_per_swizzle % self.swizzle_size != 0) or (n_per_swizzle % self.swizzle_size != 0):
                raise testing.CantImplementError(f"Problem shape {m}, {n} must be divisible by swizzle size " f"{self.swizzle_size} for non TMA store")

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        stream: cuda.CUstream,
        max_active_clusters: cutlass.Constexpr = None,
        workspace_ptr: Optional[cute.Pointer] = None,
        epilogue_op: cutlass.Constexpr = lambda x: x,
        preactivation=None,
    ):
        """Override parent __call__ to pass keep/reuse tiled_mma objects to kernel; max_active_clusters,
        workspace_ptr and (gated) c / preactivation as in sm100's __call__."""
        assert (workspace_ptr is not None) == self.use_claim_counter, "workspace_ptr: the counter scheduler's only"
        assert (max_active_clusters is not None) == self.use_claim_counter, "max_active_clusters: counter only (CLC)"
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.a_major_mode = LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = LayoutEnum.from_tensor(c)

        # The keep/reuse pattern is enabled if it is requested and data types are supported
        self.enable_breuse = self._is_breuse_requested(self.mma_tiler, self.mma_inst_shape) and self._is_breuse_supported(self.a_dtype, self.b_dtype)

        tiled_mma = self._create_tiled_mma()
        # Create keep/reuse tiled_mma variants if enabled
        tiled_mma_bkeep = None
        tiled_mma_breuse = None
        if cutlass.const_expr(self.enable_breuse):
            tiled_mma_bkeep = self._create_tiled_mma_bkeep()
            tiled_mma_breuse = self._create_tiled_mma_breuse()

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()

        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        # Setup TMA load for A
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.select(
            self.a_smem_layout_staged,
            mode=list(range(cute.rank(self.a_smem_layout_staged) - 1)),
        )

        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.TFloat32 if a.element_type is cutlass.Float32 else None),
        )

        # Setup TMA load for B
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.select(
            self.b_smem_layout_staged,
            mode=list(range(cute.rank(self.b_smem_layout_staged) - 1)),
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.TFloat32 if b.element_type is cutlass.Float32 else None),
        )

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size
        # Response size is 4B * 4 elements
        self.num_clc_response_bytes = 16

        # Setup TMA store for C
        tma_atom_c = None
        tma_tensor_c = None
        if cutlass.const_expr(self.use_tma_store):
            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile)
        tma_atom_h, tma_tensor_h = self.make_epilogue_tensor(preactivation, epi_smem_layout)

        # Compute grid size (gated: c's tiles are half as wide, one per MMA tile)
        self.tile_sched_params, grid = self._compute_grid(
            c,
            self.c_tile_shape_mnk(),
            self.cluster_shape_mn,
            self.swizzle_size,
            self.raster_along,
            max_active_clusters=max_active_clusters,
        )

        # Launch the kernel synchronously with keep/reuse parameters
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c if self.use_tma_store else c,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            epilogue_op,
            tiled_mma_bkeep,  # Pass Bkeep tiled_mma
            tiled_mma_breuse,  # Pass Breuse tiled_mma
            workspace_ptr,
            tma_atom_h,
            tma_tensor_h,
            cutlass.Int32(0) if self.use_claim_counter else None,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
