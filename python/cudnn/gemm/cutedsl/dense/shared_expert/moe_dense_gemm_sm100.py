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

"""BF16 dense GEMM with the CLC dynamic tile scheduler or a counter scheduler. From NVIDIA/cutlass b2f249ac
examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py."""

from typing import Optional, Tuple, Type, Union, Literal
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as testing
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator, TmemAllocator, get_num_tmem_alloc_cols, get_smem_capacity_in_bytes
from cudnn._cutlass_helpers.static_persistent_tile_scheduler import PersistentTileSchedulerParams, StaticPersistentTileScheduler, WorkTileInfo

from ...grouped.moe_kernel_helpers import EPILOGUE_ACTIVATIONS, GLU_BLOCK_COLUMNS, gated_activation
from .moe_dense_tile_claim import CLAIM_WORKSPACE_BYTES, ClaimedTileScheduler, TileClaimRing, make_claim_storage_struct


@cute.jit
def store_epilogue_subtile(
    values: cute.Tensor,
    c_dtype: cutlass.Constexpr,
    tiled_copy_r2s,
    tRS_rC,
    tRS_sC,
    tma_atom,
    bSG_sC,
    destination,
    buffer,
    is_leader_warp,
    c_pipeline,
    epilog_sync_barrier,
    cache_policy=None,
):
    """One FP32 register subtile as c_dtype through smem buffer ``buffer`` to ``destination`` by TMA (leader warp);
    cache_policy: the store's L2 hint (none: the default)."""
    tRS_rC.store(tiled_copy_r2s.retile(values).load().to(c_dtype))
    cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, buffer)])
    # Fence and barrier: the smem stores are visible to the TMA store
    cute.arch.fence_proxy("async.shared", space="cta")
    epilog_sync_barrier.arrive_and_wait()
    if is_leader_warp:
        if cutlass.const_expr(cache_policy is None):
            cute.copy(tma_atom, bSG_sC[(None, buffer)], destination)
        else:
            cute.copy(tma_atom, bSG_sC[(None, buffer)], destination, cache_policy=cache_policy)
        c_pipeline.producer_commit()
        c_pipeline.producer_acquire()
    epilog_sync_barrier.arrive_and_wait()


@cute.jit
def glu_store_tile(
    activation: cutlass.Constexpr,
    c_dtype: cutlass.Constexpr,
    tiled_copy_t2r,
    tTR_tAcc,
    tTR_rAcc_gate,
    tTR_rAcc_up,
    tTR_rAct,
    tiled_copy_r2s,
    tRS_rC,
    tRS_sC,
    tma_atom_c,
    bSG_sC,
    bSG_gC,
    tma_atom_h,
    bSG_gH,
    first_store,
    is_leader_warp,
    c_pipeline,
    epilog_sync_barrier,
    num_c_stage: cutlass.Constexpr,
    reverse_pairs=False,
    release_after_pair=None,
    acc_pipeline=None,
    acc_consumer_state=None,
):
    """A tile's gated epilogue: per gate / up subtile pair (2p, 2p + 1) of tTR_tAcc one act subtile p of C, and both
    to H (bSG_gH, when tma_atom_h is set); release_after_pair: the accumulator's early release (overlapping)."""
    pair_count = cute.size(tTR_tAcc.shape, mode=[3]) // 2
    stores_per_pair = 1 if tma_atom_h is None else 3
    for pair_idx in cutlass.range(pair_count, unroll_full=True):
        pair = pair_idx
        if cutlass.const_expr(reverse_pairs is not False):
            if reverse_pairs:
                pair = pair_count - 1 - pair_idx
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 2 * pair)], tTR_rAcc_gate)
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 2 * pair + 1)], tTR_rAcc_up)
        if cutlass.const_expr(release_after_pair is not None):
            if pair_idx == release_after_pair:
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
        store = first_store + pair_idx * stores_per_pair
        if cutlass.const_expr(tma_atom_h is not None):
            for half, values in enumerate((tTR_rAcc_gate, tTR_rAcc_up)):
                store_epilogue_subtile(
                    values,
                    c_dtype,
                    tiled_copy_r2s,
                    tRS_rC,
                    tRS_sC,
                    tma_atom_h,
                    bSG_sC,
                    bSG_gH[(None, 2 * pair + half)],
                    (store + half) % num_c_stage,
                    is_leader_warp,
                    c_pipeline,
                    epilog_sync_barrier,
                )
            store = store + 2
        for i in cutlass.range_constexpr(cute.size(tTR_rAct)):
            tTR_rAct[i] = gated_activation(activation, tTR_rAcc_gate[i], tTR_rAcc_up[i])
        store_epilogue_subtile(
            tTR_rAct,
            c_dtype,
            tiled_copy_r2s,
            tRS_rC,
            tRS_sC,
            tma_atom_c,
            bSG_sC,
            bSG_gC[(None, pair)],
            store % num_c_stage,
            is_leader_warp,
            c_pipeline,
            epilog_sync_barrier,
        )


@cute.jit
def glu_epilogue_tma_store(
    gemm_kernel,
    epi_tidx,
    warp_idx,
    tma_atom_c,
    tCtAcc_base,
    sC,
    tCgC_base,
    tma_atom_h,
    tCgH_base,
    epi_tile,
    num_tiles_executed,
    mma_tile_coord_mnl,
    acc_consumer_state,
    acc_pipeline,
    c_pipeline,
):
    """utils.gemm.sm100.epilogue_tma_store with a gated activation (glu_store_tile): C [M, N / 2] is the act, H the
    pre-activation [M, N] (tma_atom_h None: not stored)."""
    sm100_gemm = utils.gemm.sm100
    tCgC = sm100_gemm.transform_partitioned_tensor_layout(tCgC_base)
    tCtAcc = sm100_gemm.transform_partitioned_tensor_layout(tCtAcc_base)
    tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc_gate = sm100_gemm.epilogue_tmem_copy_and_partition(
        gemm_kernel, epi_tidx, tCtAcc, tCgC, epi_tile, gemm_kernel.use_2cta_instrs
    )
    tTR_rAcc_up = cute.make_rmem_tensor(tTR_rAcc_gate.shape, gemm_kernel.acc_dtype)
    tTR_rAct = cute.make_rmem_tensor(tTR_rAcc_gate.shape, gemm_kernel.acc_dtype)
    tTR_rC = cute.make_rmem_tensor(tTR_rAcc_gate.shape, gemm_kernel.c_dtype)
    tiled_copy_r2s, tRS_rC, tRS_sC = sm100_gemm.epilogue_smem_copy_and_partition(gemm_kernel, tiled_copy_t2r, tTR_rC, epi_tidx, sC)
    # ((ATOM_V, REST_V), EPI_M, EPI_N, RestM, RestN, RestL) of C, then of H on the same smem stages
    bSG_sC, bSG_gC = cpasync.tma_partition(
        tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(cute.flat_divide(tCgC, epi_tile), 0, 2)
    )
    bSG_gC = bSG_gC[(None, None, None, *mma_tile_coord_mnl)]
    bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
    bSG_gH = None
    if cutlass.const_expr(tma_atom_h is not None):
        tCgH = sm100_gemm.transform_partitioned_tensor_layout(tCgH_base)
        _, bSG_gH = cpasync.tma_partition(
            tma_atom_h, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(cute.flat_divide(tCgH, epi_tile), 0, 2)
        )
        bSG_gH = bSG_gH[(None, None, None, *mma_tile_coord_mnl)]
        bSG_gH = cute.group_modes(bSG_gH, 1, cute.rank(bSG_gH))
    epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=32 * len(gemm_kernel.epilogue_warp_id))
    # (T2R, T2R_M, T2R_N, EPI_M * EPI_N): EPI_M is 1 (epi_tile M is the CTA tile's)
    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
    acc_pipeline.consumer_wait(acc_consumer_state)
    stores_per_tile = cute.size(tTR_tAcc.shape, mode=[3]) // 2 * (1 if tma_atom_h is None else 3)
    glu_store_tile(
        gemm_kernel.epilogue_activation,
        gemm_kernel.c_dtype,
        tiled_copy_t2r,
        tTR_tAcc,
        tTR_rAcc_gate,
        tTR_rAcc_up,
        tTR_rAct,
        tiled_copy_r2s,
        tRS_rC,
        tRS_sC,
        tma_atom_c,
        bSG_sC,
        bSG_gC,
        tma_atom_h,
        bSG_gH,
        num_tiles_executed * stores_per_tile,
        warp_idx == gemm_kernel.epilogue_warp_id[0],
        c_pipeline,
        epilog_sync_barrier,
        gemm_kernel.num_c_stage,
    )
    # The accumulator's TMEM loads are complete before the stage is freed
    cute.arch.fence_view_async_tmem_load()
    epilog_sync_barrier.arrive_and_wait()
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
    return acc_consumer_state


def _compute_stages(
    tiled_mma: cute.TiledMma,
    mma_tiler_mnk: Tuple[int, int, int],
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    c_dtype: Type[cutlass.Numeric],
    smem_capacity: int,
    occupancy: int,
    use_tma_store: bool,
    c_smem_layout: Union[cute.Layout, None],
) -> Tuple[int, int, int]:
    """Computes the number of stages for A/B/C operands based on heuristics."""
    # Default ACC stages
    num_acc_stage = 2

    # Default C stages
    num_c_stage = 2 if use_tma_store else 0

    # Calculate smem layout and size for one stage of A, B, and C with 1-stage
    a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler_mnk, a_dtype, 1)
    b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler_mnk, b_dtype, 1)

    ab_bytes_per_stage = cute.size_in_bytes(a_dtype, a_smem_layout_stage_one) + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
    mbar_helpers_bytes = 1024

    c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout)
    c_bytes = c_bytes_per_stage * num_c_stage

    # A/B stages: total smem per CTA (capacity / occupancy) minus reserved bytes and initial C stages bytes, divided
    # by bytes needed per A/B stage
    num_ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)) // ab_bytes_per_stage

    # Refine epilogue stages: add the smem left after the A/B stages and reserved bytes to the epilogue
    if use_tma_store:
        num_c_stage += (smem_capacity - occupancy * ab_bytes_per_stage * num_ab_stage - occupancy * (mbar_helpers_bytes + c_bytes)) // (
            occupancy * c_bytes_per_stage
        )
    return num_acc_stage, num_ab_stage, num_c_stage


def clc_swizzle_drops_tiles(num_ctas_mnl, cluster_shape_mn, swizzle_size, raster_along_m):
    """CLC with swizzle > 1 launches the real cluster count but maps it through a layout padded to a swizzle
    multiple: True when that skips real tiles (swizzled cluster count not a multiple, other clusters x L > 1)."""
    clusters_m = -(-num_ctas_mnl[0] // cluster_shape_mn[0])
    clusters_n = -(-num_ctas_mnl[1] // cluster_shape_mn[1])
    swizzled_clusters, other_clusters = (clusters_n, clusters_m) if raster_along_m else (clusters_m, clusters_n)
    return swizzle_size > 1 and swizzled_clusters % swizzle_size != 0 and other_clusters * num_ctas_mnl[2] > 1


class MoEDenseGemmBf16Kernel:
    """This class implements batched matrix multiplication (C = A x B) with support for various data types and
    architectural features specific to Blackwell GPUs with persistent tile scheduling and warp specialization."""

    SCHEDULER_TYPES = (utils.ClcDynamicPersistentTileScheduler, ClaimedTileScheduler)
    #: epilogue_activation values; a subclass with its own gated epilogue (dGLU) replaces them.
    EPILOGUE_ACTIVATIONS = EPILOGUE_ACTIVATIONS
    #: Warps after the scheduler warp that load a gated epilogue's inputs per tile (epilogue_load_tile): none here.
    EPILOGUE_LOAD_WARPS = ()
    #: The tile count the epilogue passes for its first tile (Rubin's block-scaled kernel counts from 1).
    EPILOGUE_FIRST_TILE_COUNT = 0

    def get_workspace_bytes(self) -> int:
        """Bytes behind ``workspace_ptr``: the counter scheduler's claim counter, zero at the launch (or the base)."""
        return CLAIM_WORKSPACE_BYTES if self.use_claim_counter else 0

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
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
        """Blackwell dense GEMM; scheduler_type: SCHEDULER_TYPES; a counter base / tail: launch_dependents_at_entry /
        use_pdl. epilogue_activation: EPILOGUE_ACTIVATIONS; store_preactivation: also H [M, N] (gated only)."""

        self.acc_dtype: Type[cutlass.Numeric] = acc_dtype
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along = raster_along
        # K dimension is deferred in _setup_attributes
        self.mma_tiler_mn = mma_tiler_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.use_tma_store = use_tma_store
        self.arch = "sm_100"
        assert scheduler_type in self.SCHEDULER_TYPES, f"unsupported tile scheduler {scheduler_type}"
        # Counter: warp 6 of every CTA claims its cluster's tiles from a caller-zeroed counter (moe_dense_tile_claim)
        self.use_claim_counter = scheduler_type is ClaimedTileScheduler
        assert self.use_claim_counter or not (launch_dependents_at_entry or use_pdl), "base / tail: counter only"
        self.launch_dependents_at_entry = launch_dependents_at_entry
        self.use_pdl = use_pdl
        assert epilogue_activation in self.EPILOGUE_ACTIVATIONS, f"unknown epilogue activation {epilogue_activation}"
        self.epilogue_activation = epilogue_activation
        self.is_gated = epilogue_activation != "none"
        assert self.is_gated or not store_preactivation, "store_preactivation: a gated epilogue activation only"
        assert not self.is_gated or use_tma_store, "gated epilogue: TMA store"
        self.store_preactivation = store_preactivation

        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        # Set specialized warp ids
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.threads_per_cta = 32 * len(
            (
                self.mma_warp_id,
                self.tma_warp_id,
                self.sched_warp_id,
                *self.epilogue_warp_id,
                *self.EPILOGUE_LOAD_WARPS,
            )
        )
        # Set barrier id for cta sync, epilogue sync and tmem ptr sync
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.claim_sync_bar_id = 4

    def _create_tiled_mma(self):
        return sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs"""
        # Configure tiled mma
        tiled_mma = self._create_tiled_mma()

        # Compute mma/cluster/tile shapes
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        # Compute cluster layout (M,N only -- used for TMA multicast)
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
            # One gate or up block per subtile; C is the act (half the tile's columns), smem stages also stage H.
            self.epi_tile = (self.cta_tile_shape_mnk[0], GLU_BLOCK_COLUMNS)
        elif cutlass.const_expr(self.use_tma_store):
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.c_layout,
                self.c_dtype,
            )
        else:
            self.epi_tile = self.cta_tile_shape_mnk[:2]

        c_smem_layout = None
        if cutlass.const_expr(self.use_tma_store):
            c_smem_layout = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)

        self.smem_capacity = get_smem_capacity_in_bytes()

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = _compute_stages(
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

        # Setup clc stage by default
        self.num_clc_stage = 1
        assert self.num_clc_stage == 1, "Only single-stage CLC pipeline is supported"

        # Compute A/B/C shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage)
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage)

        self.c_smem_layout_staged = None
        if self.use_tma_store:
            self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage)

        # Compute the number of tensor memory allocation columns
        self.num_tmem_alloc_cols = self._compute_num_tmem_alloc_cols(tiled_mma, self.mma_tiler, self.num_acc_stage, self.arch)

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
        """Counter: max_active_clusters (base / tail: a split) and workspace_ptr, zeroed by the caller (a pair: once).
        Gated: c is the act [M, N / 2], preactivation H [M, N] (store_preactivation), both in W1's row order."""
        assert (workspace_ptr is not None) == self.use_claim_counter, "workspace_ptr: the counter scheduler's only"
        assert (max_active_clusters is not None) == self.use_claim_counter, "max_active_clusters: counter only (CLC)"
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.a_major_mode = LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = LayoutEnum.from_tensor(c)

        # Check if input data types are compatible with MMA instruction
        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")

        tiled_mma = self._create_tiled_mma()

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()

        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        # Setup TMA load for A
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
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
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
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
            max_active_clusters,
        )

        # Launch the kernel synchronously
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
        return

    # GPU device kernel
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
        workspace_ptr: Optional[cute.Pointer] = None,
        tma_atom_h: Optional[cute.CopyAtom] = None,
        mH_mnl=None,
        release_zero_arg: Optional[cutlass.Int32] = None,
    ):
        """GPU device kernel performing the Persistent batched GEMM computation."""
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
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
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
        full_cluster_size = cute.size(self.cluster_shape_mn)
        num_clc_consumer_threads = 32 * (1 + full_cluster_size * (1 + len(self.epilogue_warp_id) + 1 + len(self.EPILOGUE_LOAD_WARPS)))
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
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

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
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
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
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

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

                    # Peek (try_wait) AB buffer empty for next k_tile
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
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        tile_crd = (None, None, None, handle.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)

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
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            if cutlass.const_expr(self.use_tma_store):
                assert tma_atom_c is not None and sC is not None
                c_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * len(self.epilogue_warp_id),
                )
                c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.num_c_stage, producer_group=c_producer_group)

            # CLC queries are issued only by the scheduler warp, so the epilogue warp's scheduler-local counter does
            # not advance. Track completed tiles locally to rotate TMA-store SMEM stages correctly.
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
                        tCtAcc_base,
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
                        tCtAcc_base,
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
                        tCtAcc_base,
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

    kernel.set_name_prefix("cudnn")

    def make_epilogue_tensor(self, preactivation, epi_smem_layout):
        """(TMA store atom, its tensor) of the gated epilogue's second output H, or (None, None)."""
        assert (preactivation is not None) == self.store_preactivation, "preactivation: store_preactivation only"
        if cutlass.const_expr(self.store_preactivation):
            return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), preactivation, epi_smem_layout, self.epi_tile)
        return None, None

    def partition_epilogue_tensor(self, thr_mma, mH_mnl):
        """make_epilogue_tensor's tensor per MMA tile, partitioned as the accumulator (None without one)."""
        if cutlass.const_expr(self.store_preactivation):
            return thr_mma.partition_C(cute.local_tile(mH_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)))
        return None

    def gated_epilogue_tma_store(self, *arguments, epilogue_smem=None):
        """One tile's gated epilogue (glu_epilogue_tma_store's arguments after the kernel)."""
        return glu_epilogue_tma_store(self, *arguments)

    def epilogue_smem_bytes(self):
        """Shared memory a gated epilogue keeps for itself (allocate_epilogue_smem), off the A / B stages."""
        return 0

    def allocate_epilogue_smem(self, smem):
        """The gated epilogue's own shared memory from the kernel's allocator, before the barrier-init sync."""
        return None

    def c_mma_tiler(self):
        """C's tile per MMA tile (M, N, K): a gated epilogue's act has half the tile's columns."""
        if self.is_gated:
            return (self.mma_tiler[0], self.mma_tiler[1] // 2, self.mma_tiler[2])
        return self.mma_tiler

    def c_tile_shape_mnk(self):
        """C's tile per CTA (cta_tile_shape_mnk, half as wide when gated)."""
        if self.is_gated:
            return (self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1] // 2, self.cta_tile_shape_mnk[2])
        return self.cta_tile_shape_mnk

    @staticmethod
    def _compute_grid(
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        swizzle_size: int,
        raster_along: Literal["m", "n"],
        max_active_clusters: cutlass.Constexpr = None,
    ) -> Tuple[utils.ClcDynamicPersistentTileSchedulerParams, Tuple[int, int, int]]:
        """Use persistent tile scheduler to compute the grid size for the output tensor C; with max_active_clusters
        (counter), a persistent grid of that many clusters walking upstream's static (padded) tile layout."""
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        if max_active_clusters is not None:
            tile_sched_params = PersistentTileSchedulerParams(num_ctas_mnl, (*cluster_shape_mn, 1), swizzle_size, raster_along == "m")
            return tile_sched_params, StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        # Static shapes are checked here; dynamic ones only by can_implement before the launch.
        if all(isinstance(count, int) for count in num_ctas_mnl) and clc_swizzle_drops_tiles(num_ctas_mnl, cluster_shape_mn, swizzle_size, raster_along == "m"):
            raise ValueError(f"swizzle {swizzle_size} along {raster_along} skips tiles of {num_ctas_mnl} CTA tiles")

        tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along == "m")
        grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(tile_sched_params)

        return tile_sched_params, grid

    @staticmethod
    def _compute_num_tmem_alloc_cols(
        tiled_mma: cute.TiledMma,
        mma_tiler: Tuple[int, int, int],
        num_acc_stage: int,
        arch: str,
    ) -> int:
        """Compute the number of tensor memory allocation columns."""
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, num_acc_stage))
        num_tmem_alloc_cols = get_num_tmem_alloc_cols(tCtAcc_fake, arch=arch)

        return num_tmem_alloc_cols

    def check_supported_dtypes(
        self,
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
    ):
        """Check if the dtypes are valid"""
        valid_ab_dtypes = {
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.TFloat32,
            cutlass.Uint8,
            cutlass.Int8,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        }
        if a_dtype not in valid_ab_dtypes or b_dtype not in valid_ab_dtypes:
            raise testing.CantImplementError(f"Unsupported AB dtype: {a_dtype} and {b_dtype}")

        if self.acc_dtype not in {cutlass.Float32, cutlass.Float16, cutlass.Int32}:
            raise testing.CantImplementError(f"Unsupported accumulator dtype: {self.acc_dtype}")

        # Define compatibility mapping between accumulator type and AB type
        acc_ab_compatibility = {
            cutlass.Float32: {
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.TFloat32,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            },  # Float32 accumulator supports floating point AB types only
            cutlass.Float16: {
                cutlass.Float16,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            },
            cutlass.Int32: {cutlass.Uint8, cutlass.Int8},
        }
        # Check compatibility between accumulator type and AB type
        if a_dtype not in acc_ab_compatibility[self.acc_dtype] or b_dtype not in acc_ab_compatibility[self.acc_dtype]:
            raise testing.CantImplementError(f"Unsupported AB dtype: {a_dtype} and {b_dtype} for accumulator dtype: {self.acc_dtype}")

        # Define compatibility mapping between accumulator type and C type
        acc_c_compatibility = {
            cutlass.Float32: {
                cutlass.Float32,
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
                cutlass.Int32,
                cutlass.Int8,
                cutlass.Uint8,
            },
            cutlass.Float16: {
                cutlass.BFloat16,
                cutlass.Float16,
            },
            cutlass.Int32: {
                cutlass.BFloat16,
                cutlass.Float16,
                cutlass.Float32,
                cutlass.Int32,
                cutlass.Int8,
                cutlass.Uint8,
            },
        }
        # Check compatibility between accumulator type and C type
        if c_dtype not in acc_c_compatibility[self.acc_dtype]:
            raise testing.CantImplementError(f"Unsupported C dtype: {c_dtype} for accumulator dtype: {self.acc_dtype}")

    def check_mma_tiler_and_cluster_shape(self):
        """Check if the mma tiler and cluster shape are valid."""
        # Skip invalid mma tile shape
        if not ((not self.use_2cta_instrs and self.mma_tiler_mn[0] in [64, 128]) or (self.use_2cta_instrs and self.mma_tiler_mn[0] in [128, 256])):
            raise testing.CantImplementError(f"Invalid mma tiler & use_2cta_instrs: {self.mma_tiler_mn}, {self.use_2cta_instrs}")
        if self.mma_tiler_mn[1] not in range(32, 257, 32):
            raise testing.CantImplementError(f"Invalid mma tiler N: {self.mma_tiler_mn[1]}")
        # Skip illegal cluster shape
        if self.cluster_shape_mn[0] % (2 if self.use_2cta_instrs else 1) != 0:
            raise testing.CantImplementError(f"Invalid cluster shape M: {self.cluster_shape_mn[0]}")
        # Skip invalid cluster shape (total cluster must be <= 16)
        is_power_of_2 = lambda x: x > 0 and (x & (x - 1)) == 0
        total_cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        if (
            total_cluster_size > 16
            or self.cluster_shape_mn[0] <= 0
            or self.cluster_shape_mn[1] <= 0
            or not is_power_of_2(self.cluster_shape_mn[0])
            or not is_power_of_2(self.cluster_shape_mn[1])
        ):
            raise testing.CantImplementError(f"Invalid cluster shape: {self.cluster_shape_mn}")

    def check_tensor_alignment(
        self,
        m: int,
        n: int,
        k: int,
        l: int,
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ):
        """Check if the tensor alignment is valid"""

        def check_contiguous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0

        if (
            not check_contiguous_16B_alignment(a_dtype, a_major == "m", (m, k, l))
            or not check_contiguous_16B_alignment(b_dtype, b_major == "n", (n, k, l))
            or not check_contiguous_16B_alignment(c_dtype, c_major == "m", (m, n, l))
        ):
            raise testing.CantImplementError(f"Invalid tensor alignment: {m}, {n}, {k}, {l}, {a_dtype}, {b_dtype}, {c_dtype}, {a_major}, {b_major}, {c_major}")

    def check_epilog_store_option(self, m: int, n: int):
        """Check if the epilogue store option is valid"""

        # Non TMA store version does not have predication, can not support OOB tiles
        cta_tile_shape_mn = (
            self.mma_tiler_mn[0] // (2 if self.use_2cta_instrs else 1),
            self.mma_tiler_mn[1],
        )
        if not self.use_tma_store:
            if not (m % cta_tile_shape_mn[0] == 0 and n % cta_tile_shape_mn[1] == 0):
                raise testing.CantImplementError(f"Problem shape {m}, {n} must be divisible by cta tile shape {cta_tile_shape_mn} for non TMA store")
            # CTA swizzling improves the L2 cache utilization and reduces the number of cache misses.
            m_per_swizzle = (m // cta_tile_shape_mn[0]) // self.cluster_shape_mn[0]
            n_per_swizzle = (n // cta_tile_shape_mn[1]) // self.cluster_shape_mn[1]
            if (m_per_swizzle % self.swizzle_size != 0) or (n_per_swizzle % self.swizzle_size != 0):
                raise testing.CantImplementError(f"Problem shape {m}, {n} must be divisible by swizzle size {self.swizzle_size} for non TMA store")

    def gated_columns_fit(self, n: int):
        """Gated: N (the GEMM's, 2I) in whole gate / up block pairs, so C's I = N / 2 rows stay 16 B aligned."""
        return not self.is_gated or n % (2 * GLU_BLOCK_COLUMNS) == 0

    def check_epilogue_activation(self, n: int):
        """Gated: N (the GEMM's, 2I) in whole gate / up block pairs, so C's I = N / 2 rows stay 16 B aligned."""
        if not self.gated_columns_fit(n):
            raise testing.CantImplementError(f"{self.epilogue_activation}: N {n} not a multiple of {2 * GLU_BLOCK_COLUMNS}")

    def check_tile_coverage(self, m: int, n: int, l: int):
        """The CLC scheduler must reach every tile: reject swizzles that skip some (clc_swizzle_drops_tiles)."""
        if self.use_claim_counter:
            return
        cta_tile_shape_mn = (self.mma_tiler[0] // (2 if self.use_2cta_instrs else 1), self.mma_tiler[1])
        num_ctas_mnl = (-(-m // cta_tile_shape_mn[0]), -(-n // cta_tile_shape_mn[1]), l)
        if clc_swizzle_drops_tiles(num_ctas_mnl, self.cluster_shape_mn, self.swizzle_size, self.raster_along == "m"):
            raise testing.CantImplementError(f"Problem shape {m}, {n}: swizzle {self.swizzle_size} along {self.raster_along} skips tiles")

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
            # Skip unsupported types
            self.check_supported_dtypes(a_dtype, b_dtype, c_dtype)

            # Skip invalid mma tile shape and cluster shape
            self.check_mma_tiler_and_cluster_shape()

            m, n, k, l = mnkl
            self.check_tensor_alignment(m, n, k, l, a_dtype, b_dtype, c_dtype, a_major, b_major, c_major)
            self.check_epilog_store_option(m, n)
            self.check_tile_coverage(m, n, l)
            self.check_epilogue_activation(n)
        except testing.CantImplementError:
            return False
        return True
