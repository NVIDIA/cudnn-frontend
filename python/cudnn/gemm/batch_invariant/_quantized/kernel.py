# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted for cuDNN Frontend from FlashInfer's
# flashinfer/gemm/batch_invariant/blocks/kernel.py (e2d163fb3d46).
"""Persistent dense tensor-core GEMM, with optional per-tensor FP8 scales."""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline

from cutlass.cute.nvgpu import cpasync
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.tensor_utils import LayoutEnum

from cudnn.frost.tile_dsl.barrier import named_barrier_sync_unaligned

from .._knobs import Knobs
from .arithmetic import CuteF32, EpilogueChain, MainloopBlock
from .epilogue import cluster_epilogue_loop, epilogue_loop
from .mainloop import mma_loop
from .operands import (
    ACC_DTYPE,
    BAR_TMEM_ALLOC,
    EPILOGUE_WARPS,
    IN_DT,
    MMA_WARP,
    OUT_DT,
    THREADS,
    TMA_WARP,
    StaticPlan,
    TmaSetup,
)
from .producer import tma_producer_loop
from .scheduler import SchedParams, TileScheduler, build_grid


class BlockGemm:
    """``C[m, n, l] = cvt(sum_k A[m, k, l] B[n, k, l])`` for the knobs; M, N, K (and L) dynamic. ``cta_chunks``: the
    in-CTA chunk fold of the split class (A and B as the split class's ``(rows, Kc, C)`` views, C with ``L = 1``; the
    chunk partials folded in order through the TMEM running sum; the count C is the operands' batch extent, a runtime
    value). ``in_fmt`` is the operand format (``bf16`` / ``e4m3`` / ``e5m2``); the chain is the specification's object
    for the output format (unscaled and unbiased here; the subclasses set ``scaled`` / ``biased``). The persistent grid is bounded by the
    resident-cluster count. The scheduler visits tiles in the placement's raster order."""

    scaled = False
    biased = False

    def __init__(
        self,
        knobs: Knobs,
        in_fmt: str,
        out_fmt: str,
        cta_chunks: bool = False,
        enable_pdl: bool = False,
        a_box_rows: int = 0,
        b_prefetch_tiles: int = 0,
    ):
        """``a_box_rows``: load only the first ``a_box_rows`` rows of each A tile (a multiple of 8 below ``tile_m``; 1-CTA, no
        M cluster, one M tile). The unloaded smem rows feed only output rows past M, which the store clips, so the kept rows'
        bits are those of the full box.

        ``b_prefetch_tiles`` (PDL only): release the dependents at entry, and before the PDL wait prefetch the first
        ``b_prefetch_tiles`` k-tiles of the CTA's first B tile into L2. B must be the weight, which no grid ahead on the stream
        writes; A, the scales and the bias are read only after the wait. A prefetch moves no value into the CTA, so the bits are
        unchanged."""
        self.knobs = knobs
        self.enable_pdl = enable_pdl
        assert not b_prefetch_tiles or enable_pdl, "the B prefetch overlaps the PDL wait"
        self.b_prefetch_tiles = b_prefetch_tiles
        self.a_box_rows = a_box_rows
        if a_box_rows:
            assert a_box_rows % 8 == 0 and a_box_rows < knobs.tile_m, (a_box_rows, knobs)
            assert not knobs.use_2cta_instrs and knobs.cluster_shape_mn[0] == 1 and knobs.cluster_k == 1, knobs
        self.in_fmt = in_fmt
        assert not cta_chunks or knobs.cta_chunks, knobs
        self.cta_chunks = cta_chunks
        self.cluster_shape_mn = knobs.cluster_shape_mn
        self.out_fmt = out_fmt
        # the chain is the spec's object; the epilogue block applies it (the fp32 ops, then the vector cvt)
        self.chain = EpilogueChain.for_class(out_fmt, self.scaled, self.biased)
        assert self.chain.scaled == self.scaled and self.chain.out_fmt == out_fmt
        assert self.chain.biased == self.biased

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self._launch(a, b, c, max_active_clusters, stream, None, None, None)

    # host side (trace time)
    def _launch(
        self,
        a,
        b,
        c,
        max_active_clusters,
        stream,
        a_scale,
        b_scale,
        bias,
    ):
        if cutlass.const_expr(a.element_type != b.element_type):
            raise TypeError(f"A and B must have one type: {a.element_type} != {b.element_type}")
        st = StaticPlan(
            self.knobs,
            a.element_type,
            b.element_type,
            c.element_type,
            LayoutEnum.from_tensor(a).mma_major_mode(),
            LayoutEnum.from_tensor(b).mma_major_mode(),
            LayoutEnum.from_tensor(c),
            cta_chunks=self.cta_chunks,
            in_fmt=self.in_fmt,
        )
        self.st = st
        assert OUT_DT[self.out_fmt] is c.element_type, (self.out_fmt, c.element_type)
        assert a.element_type is IN_DT[self.in_fmt], (self.in_fmt, a.element_type)
        # the generator's mainloop block for this format: its lowering is what mma_loop executes, and one smem stage holds
        # exactly one block of it
        self.block = MainloopBlock(self.in_fmt)
        self.lowering = self.block.lowering()
        assert st.mma_tiler[2] == self.block.k_block, (st.mma_tiler, self.block.k_block)
        tma = TmaSetup(st, a, b, c, a_rows=self.a_box_rows)
        self.num_tma_load_bytes = tma.tx_bytes
        params, grid = build_grid(st, c, max_active_clusters)
        cluster = (*self.cluster_shape_mn, 1)
        if cutlass.const_expr(st.cluster_k > 1):
            # one tile per cluster: the physical cluster is the K group, CTA r folding chunk r of the split views
            params, grid1 = build_grid(st, c, 1 << 24)
            grid, cluster = (st.cluster_k, 1, grid1[2]), (st.cluster_k, 1, 1)
        # the in-CTA chunk fold's count: the operands' batch extent (dynamic)
        n_chunks = a.shape[2] if self.cta_chunks else None
        self.kernel(
            st.tiled_mma,
            tma.atom_a,
            tma.tensor_a,
            tma.atom_b,
            tma.tensor_b,
            tma.atom_c,
            tma.tensor_c,
            st.cluster_layout_vmnk,
            st.a_smem_layout_staged,
            st.b_smem_layout_staged,
            st.c_smem_layout_staged,
            st.epi_tile,
            params,
            a_scale,
            b_scale,
            bias,
            n_chunks,
        ).launch(
            grid=grid,
            block=[THREADS, 1, 1],
            cluster=cluster,
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    # device side
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged,
        epi_tile: cute.Tile,
        tile_sched_params: SchedParams,
        a_scale: Optional[cute.Tensor],
        b_scale: Optional[cute.Tensor],
        mBias: Optional[cute.Tensor],
        n_chunks,
    ):
        st = self.st
        cc = st.cta_chunks  # the in-CTA chunk fold (static); its count is the operands' batch extent
        chunk_count = n_chunks if cc else 1
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(self.b_prefetch_tiles > 0):
            # the dependents launch now, so their weight prefetch overlaps this grid; they still wait for its completion
            cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        use_2cta_instrs = atom_thr_size == 2
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % atom_thr_size
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        # --- scaffolding: barriers, pipelines, TMEM allocator; the in-cluster split adds its mailbox
        C = st.cluster_k
        smem = cutlass.memory.SmemAllocator()
        if cutlass.const_expr(C > 1):

            @cute.struct
            class SharedStorageCluster:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                reduce_mbar: cute.struct.MemRange[cutlass.Int64, st.num_subtiles]
                reduce_mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, st.mailbox_elems], 16]

            storage = smem.allocate(SharedStorageCluster)
        else:

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32

            storage = smem.allocate(SharedStorage)
        rank = cta_rank_in_cluster  # the K chunk of this CTA when C > 1
        mailbox = None
        reduce_mbar = None
        sync_shape = self.cluster_shape_mn  # the physical cluster: barrier inits must be visible cluster-wide
        if cutlass.const_expr(C > 1):
            reduce_mbar = storage.reduce_mbar.data_ptr()
            mailbox = storage.reduce_mailbox.get_tensor(cute.make_layout((st.mailbox_elems,)))
            if warp_idx == TMA_WARP:
                with cute.arch.elect_one():
                    for s in cutlass.range_constexpr(st.num_subtiles):
                        cute.arch.mbarrier_init(reduce_mbar + s, 1)
            sync_shape = (C, 1)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=st.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            enable_multicast_signaling=True,
            defer_sync=True,
        ).make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=st.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                len(EPILOGUE_WARPS) * (2 if use_2cta_instrs else 1),
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=BAR_TMEM_ALLOC, num_threads=32 * (len(EPILOGUE_WARPS) + 1))
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=EPILOGUE_WARPS[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=sync_shape, is_relaxed=True)

        # --- operand staging: smem rings, multicast masks, global tiles and partitions
        sA = smem.allocate_tensor(
            element_type=st.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=st.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(st.is_a_mcast or st.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(st.mma_tiler, (None, 0, None)), (None, None, None))  # (bM, bK, RestM, RestK, RestL)
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(st.mma_tiler, (0, None, None)), (None, None, None))  # (bN, bK, RestN, RestK, RestL)
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(st.mma_tiler, (None, None, 0)), (None, None, None))  # (bM, bN, RestM, RestN, RestL)
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        tCcC = None
        if cutlass.const_expr(self.biased or C > 1):
            # the output coordinates, tiled and partitioned exactly like C: the epilogue reads the bias of each
            # element's column through them (and skips the columns of a partial tile that the store clips); the
            # in-cluster split sends only the rows the store keeps
            cC_mnl = cute.local_tile(
                cute.make_identity_tensor(mC_mnl.shape),
                cute.slice_(st.mma_tiler, (None, None, 0)),
                (None, None, None),
            )
            tCcC = thr_mma.partition_C(cC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        if cutlass.const_expr(self.a_box_rows > 0):
            # the first a_box_rows rows of each stage: whole 8-row swizzle atoms, so the stage's own swizzle applies unchanged;
            # each CTA loads its own (a few KiB), so A is not multicast
            r, bk = self.a_box_rows, st.mma_tiler[2]
            sA_box = cute.make_tensor(
                sA.iterator,
                cute.make_layout(((8, r // 8), bk, cute.size(sA, mode=[cute.rank(sA) - 1])), stride=((bk, 8 * bk), 1, st.mma_tiler[0] * bk)),
            )
            gA_box = cute.local_tile(mA_mkl, (r, bk), (None, None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA_box, 0, 2), cute.group_modes(gA_box, 0, 2))
            a_full_mcast_mask = None
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)  # (MMA, MMA_M, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)  # (MMA, MMA_N, MMA_K, STAGE)
        acc_shape = tiled_mma.partition_shape_C(st.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, st.num_tmem_stages))  # + the running sum of the in-CTA chunk fold
        # the scheduler (its first tile decoded here) before the barrier init completes: the decode overlaps the wait
        sched_bidx, sched_grid = cute.arch.block_idx(), cute.arch.grid_dim()
        if cutlass.const_expr(C > 1):
            # the K group folded out of the block index: the C ranks share the tile sequence, one tile per cluster
            sched_bidx = (cutlass.Int32(0), cutlass.Int32(0), sched_bidx[2])
            sched_grid = (cutlass.Int32(1), cutlass.Int32(1), sched_grid[2])
        tile_sched = TileScheduler.create(tile_sched_params, sched_bidx, sched_grid)
        if cutlass.const_expr(self.b_prefetch_tiles > 0):
            if warp_idx == TMA_WARP:
                first = tile_sched.initial_work_tile_info()
                if first.is_valid_tile:
                    coord = first.tile_idx
                    chunk = coord[2]  # the producer's first chunk: the tile's own, the split's rank, or the in-CTA fold's first
                    if cutlass.const_expr(C > 1):
                        chunk = rank
                    if cutlass.const_expr(cc):
                        chunk = cutlass.Int32(0)
                    with cute.arch.elect_one():
                        for kk in cutlass.range_constexpr(self.b_prefetch_tiles):
                            if kk < k_tile_cnt:
                                cute.prefetch(tma_atom_b, tBgB[(None, coord[1], kk, chunk)])
        if cutlass.const_expr(self.enable_pdl):
            # the preceding grid's writes (the operands, the scales, the output's last readers) are complete and visible;
            # everything above is address arithmetic, barrier setup and the weight's L2 prefetch
            cute.arch.griddepcontrol_wait()
        alpha = None
        if cutlass.const_expr(self.scaled):
            alpha = CuteF32.mul(a_scale[0], b_scale[0])  # the chain's alpha: one .rn multiply per CTA on the device
        pipeline_init_wait(cluster_shape_mn=sync_shape)
        tmem.allocate(st.num_tmem_alloc_cols)
        # Only MMA and epilogue warps consume TMEM. The TMA warp can start its first transfer during allocation.
        if warp_idx < TMA_WARP:
            named_barrier_sync_unaligned(BAR_TMEM_ALLOC, tmem_alloc_barrier.num_threads)

        # --- roles
        producer_chunk = None
        if cutlass.const_expr(C > 1):
            producer_chunk = rank
        if warp_idx == TMA_WARP:
            tma_producer_loop(
                atom_thr_size,
                k_tile_cnt,
                tile_sched,
                ab_producer,
                tma_atom_a,
                tma_atom_b,
                tAgA,
                tBgB,
                tAsA,
                tBsB,
                a_full_mcast_mask,
                b_full_mcast_mask,
                chunks=chunk_count,
                cc=cc,
                chunk=producer_chunk,
            )
        if warp_idx == MMA_WARP:
            tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(ACC_DTYPE), tCtAcc_fake.layout)
            mma_loop(
                self.lowering,
                st.num_acc_stage,
                k_tile_cnt,
                is_leader_cta,
                tile_sched,
                tiled_mma,
                ab_consumer,
                acc_pipeline,
                tCrA,
                tCrB,
                tCtAcc_base,
                chunks=chunk_count,
                cc=cc,
            )
        sC = smem.allocate_tensor(
            element_type=st.c_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )
        if cutlass.const_expr(C > 1):
            if warp_idx < MMA_WARP:
                cluster_epilogue_loop(
                    st,
                    self.chain,
                    tidx,
                    warp_idx,
                    tile_sched,
                    tma_atom_c,
                    cute.make_tensor(tmem.retrieve_ptr(ACC_DTYPE), tCtAcc_fake.layout),
                    sC,
                    tCgC,
                    epi_tile,
                    acc_pipeline,
                    alpha,
                    rank,
                    mailbox,
                    reduce_mbar,
                    mBias,
                    tCcC,
                    mC_mnl.shape[0],
                )
        else:
            if warp_idx < MMA_WARP:
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(ACC_DTYPE), tCtAcc_fake.layout)
                epilogue_loop(
                    st,
                    self.chain,
                    atom_thr_size,
                    tidx,
                    warp_idx,
                    tile_sched,
                    tma_atom_c,
                    tCtAcc_base,
                    sC,
                    tCgC,
                    epi_tile,
                    acc_pipeline,
                    alpha,
                    chunks=chunk_count,
                    mBias=mBias,
                    tCcC_base=tCcC,
                    cc=cc,
                )

        cute.arch.sync_threads()
        if cutlass.const_expr(self.enable_pdl and self.b_prefetch_tiles == 0):
            cute.arch.griddepcontrol_launch_dependents()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem.retrieve_ptr(ACC_DTYPE))
        if cutlass.const_expr(C > 1):
            cute.arch.cluster_arrive()  # no CTA leaves while a peer may still address its smem
            cute.arch.cluster_wait()

    kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


class ScaledBlockGemm(BlockGemm):
    """``C = cvt(mul.rn(sum_k A B, mul.rn(a_scale, b_scale)))``: the fp8 classes' body; the scales are 1-element fp32
    tensors."""

    scaled = True

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        a_scale: cute.Tensor,
        b_scale: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            a,
            b,
            c,
            max_active_clusters,
            stream,
            a_scale,
            b_scale,
            None,
        )


class BiasedBlockGemm(BlockGemm):
    """Add the column bias to the completed FP32 sum before the output conversion."""

    biased = True
