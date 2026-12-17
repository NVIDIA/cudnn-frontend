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

from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.tensor_utils import LayoutEnum

from cudnn.frost.tile_dsl.barrier import named_barrier_sync_unaligned

from .._formats import MMA_K_OF, TF32_FMTS
from .._knobs import Knobs
from .arithmetic import CuteF32, EpilogueChain, MainloopBlock
from .epilogue import cluster_epilogue_loop, epilogue_loop
from .mainloop import mma_loop
from .operands import (
    ACC_DTYPE,
    BAR_TMEM_ALLOC,
    CONVERT_WARPS,
    EPILOGUE_WARPS,
    IN_DT,
    MMA_WARP,
    OUT_DT,
    THREADS,
    THREADS_WIDENED,
    TMA_WARP,
    StaticPlan,
    TmaSetup,
)
from .producer import tma_producer_loop
from .scheduler import SchedParams, TileScheduler, build_grid
from .widen import TMEM_WIDEN_PAIR_MAX_TN, widen_loop, widen_loop_tmem


def _rows_staged(layout, tile_m: int, rows: int):
    """The widened A ring with ``rows`` rows per 128-byte swizzle atom column instead of ``tile_m``: the K-major layout's
    k-atom and stage strides (the strides of at least ``tile_m * 32`` elements) scale by ``rows / tile_m``, the in-atom
    strides stay. The MMA still reads ``tile_m`` rows from each atom start; the rows past ``rows`` belong to the next
    atom, stage or buffer and feed only output rows past M, which the store clips."""
    if rows == tile_m:
        return layout
    assert rows % 8 == 0 and tile_m % rows == 0, (rows, tile_m)

    def scale(t):
        return tuple(scale(x) for x in t) if isinstance(t, tuple) else (t * rows // tile_m if t >= tile_m * 32 else t)

    o = layout.outer
    return cute.make_composed_layout(layout.inner, 0, cute.make_layout(o.shape, stride=scale(o.stride)))


def _land_atom():
    """The TMEM widen's landing atom: 64-byte rows (32 BF16), 64-byte swizzle."""
    return tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, cutlass.BFloat16)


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
        widen_a: bool = False,
        b_prefetch_tiles: int = 0,
        widen_tmem: bool = False,
    ):
        """``a_box_rows``: load only the first ``a_box_rows`` rows of each A tile (a multiple of 8 below ``tile_m``; 1-CTA, no
        M cluster, one M tile). The unloaded smem rows feed only output rows past M, which the store clips, so the kept rows'
        bits are those of the full box. ``widen_a`` (tf32 only): A is BF16; it lands in a ring (the first ``a_box_rows``
        rows, else the CTA's rows of the tile) and the converter warps widen it, exactly, into the MMA's FP32 stage in shared or
        tensor memory (``widen_tmem``).

        ``b_prefetch_tiles`` (PDL only): release the dependents at entry, and once the PDL wait returns prefetch the first
        ``b_prefetch_tiles`` k-tiles of the CTA's first B tile into L2, ahead of the barrier and TMEM setup. A prefetch moves no
        value into the CTA, so the bits are unchanged."""
        assert not widen_a or in_fmt in TF32_FMTS, in_fmt
        assert not (widen_a and b_prefetch_tiles), "the weight prefetch is the bf16 decode path's"
        self.knobs = knobs
        self.enable_pdl = enable_pdl
        assert not b_prefetch_tiles or enable_pdl, "the early release needs the PDL wait"
        self.b_prefetch_tiles = b_prefetch_tiles
        self.a_box_rows = a_box_rows
        if a_box_rows:
            assert a_box_rows % 8 == 0 and a_box_rows < knobs.tile_m, (a_box_rows, knobs)
            assert not knobs.use_2cta_instrs and knobs.cluster_shape_mn[0] == 1 and (knobs.cluster_k == 1 or widen_a), knobs
        self.in_fmt = in_fmt
        self.widened = widen_a
        # widen_tmem: the converter stores the widened A into a TMEM ring the MMA reads (no FP32 smem stage)
        self.a_tmem = widen_tmem
        group = 2 if knobs.use_2cta_instrs else 1
        if widen_tmem:
            # 1-CTA only: the converter's CTA-scoped arrive must reach an MMA in the same CTA (see widen_tmem_ok)
            assert widen_a and not knobs.use_2cta_instrs and knobs.tile_m == 128 and knobs.cluster_shape_mn == (1, 1) and knobs.cluster_k == 1, knobs
        self.landing_rows = (a_box_rows or knobs.tile_m // group) if self.widened else 0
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
        landing = None
        if cutlass.const_expr(self.widened):
            if cutlass.const_expr(a.element_type is not cutlass.BFloat16 or b.element_type is not IN_DT[self.in_fmt]):
                raise TypeError(f"the widened class takes a BF16 A and an FP32 B: {a.element_type}, {b.element_type}")
            bk = self.knobs.k_block or 1024 // 32  # K per stage: whole 128-byte swizzle atoms of FP32 per row
            landing = cute.make_layout((self.landing_rows, bk), stride=(bk, 1))
            if cutlass.const_expr(self.a_tmem):
                # 64-byte swizzle: a converter thread reads one whole row, so unswizzled 64-byte rows put a warp on 2 of 8 bank groups
                landing = cute.tile_to_shape(_land_atom(), (self.landing_rows, bk), (0, 1))
            # per stage: the landing stage, the widened ring's barrier pair, and the A rows past the box given back
            extra = cute.size_in_bytes(cutlass.BFloat16, landing) + 16 - (self.knobs.tile_m - self.landing_rows) * bk * 4
            if cutlass.const_expr(self.a_tmem):
                extra = cute.size_in_bytes(cutlass.BFloat16, landing) + 32 - self.landing_rows * bk * 4  # no A stage; landing + A barriers
        elif cutlass.const_expr(a.element_type != b.element_type):
            raise TypeError(f"A and B must have one type: {a.element_type} != {b.element_type}")
        st = StaticPlan(
            self.knobs,
            IN_DT[self.in_fmt] if self.widened else a.element_type,
            b.element_type,
            c.element_type,
            LayoutEnum.from_tensor(a).mma_major_mode(),
            LayoutEnum.from_tensor(b).mma_major_mode(),
            LayoutEnum.from_tensor(c),
            cta_chunks=self.cta_chunks,
            in_fmt=self.in_fmt,
            # the shrunk ring's last atom still spans tile_m rows (its overrun past the last stage) and the landing ring's alignment
            **(
                {
                    "stage_extra_bytes": extra,
                    "k_blocks": bk // MMA_K_OF[self.in_fmt],
                    "reserve_smem_bytes": 1024 if self.a_tmem else (self.knobs.tile_m - self.landing_rows) * 128 + 128,
                    "a_in_tmem": self.a_tmem,
                }
                if self.widened
                else {}
            ),
        )
        self.st = st
        assert OUT_DT[self.out_fmt] is c.element_type, (self.out_fmt, c.element_type)
        assert self.widened or a.element_type is IN_DT[self.in_fmt], (self.in_fmt, a.element_type)
        # the generator's mainloop block for this format: its lowering is what mma_loop executes, and one smem stage holds
        # exactly one block of it
        self.block = MainloopBlock(self.in_fmt, k_block_override=self.knobs.k_block if self.widened else 0)
        self.lowering = self.block.lowering()
        assert st.mma_tiler[2] == self.block.k_block, (st.mma_tiler, self.block.k_block)
        a_smem_layout_staged = st.a_smem_layout_staged
        if cutlass.const_expr(self.widened):
            assert (
                st.mma_tiler[2] == bk and cute.cosize(cute.select(st.a_smem_layout_staged.outer, mode=[0, 1, 2])) == st.mma_tiler[0] // st.atom_thr_size * bk
            ), st.mma_tiler
            a_smem_layout_staged = _rows_staged(a_smem_layout_staged, st.mma_tiler[0] // st.atom_thr_size, self.landing_rows)
            tma = TmaSetup(st, a, b, c, a_landing=landing)
            if cutlass.const_expr(self.a_tmem):
                a_smem_layout_staged = st.a_tmem_layout_staged  # A has no smem ring: the slot carries the TMEM ring's layout
        else:
            tma = TmaSetup(st, a, b, c, a_rows=self.a_box_rows)
        self.num_tma_load_bytes = tma.tx_bytes
        self.land_tx_bytes = 0
        if cutlass.const_expr(self.a_tmem):
            # A lands on its own per-CTA ring; the shared ring carries the weight only
            self.land_tx_bytes = cute.size_in_bytes(cutlass.BFloat16, landing)
            self.num_tma_load_bytes = tma.tx_bytes - self.land_tx_bytes * st.atom_thr_size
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
            a_smem_layout_staged,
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
            block=[THREADS_WIDENED if self.widened else THREADS, 1, 1],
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
            # the dependents launch now, so their setup overlaps this grid; they still wait for its completion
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
        if cutlass.const_expr(C > 1 and self.widened):

            @cute.struct
            class SharedStorageClusterWidened:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                reduce_mbar: cute.struct.MemRange[cutlass.Int64, st.num_subtiles]
                reduce_mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, st.mailbox_elems], 16]
                a32_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]

            storage = smem.allocate(SharedStorageClusterWidened)
        elif cutlass.const_expr(C > 1):

            @cute.struct
            class SharedStorageCluster:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                reduce_mbar: cute.struct.MemRange[cutlass.Int64, st.num_subtiles]
                reduce_mailbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, st.mailbox_elems], 16]

            storage = smem.allocate(SharedStorageCluster)
        elif cutlass.const_expr(self.a_tmem):

            @cute.struct
            class SharedStorageWidenedTmem:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                a32_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                land_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]

            storage = smem.allocate(SharedStorageWidenedTmem)
        elif cutlass.const_expr(self.widened):

            @cute.struct
            class SharedStorageWidened:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                a32_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_ab_stage * 2]

            storage = smem.allocate(SharedStorageWidened)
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
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=st.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipeline.make_participants()
        ab_observer = a32_producer = a32_consumer = land_producer = land_consumer = None
        if cutlass.const_expr(self.a_tmem):
            # this CTA's A rows: TMA -> converter, local barriers
            land_producer, land_consumer = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.land_mbar_ptr.data_ptr(),
                num_stages=st.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                # one arrive per warp: PipelineTmaAsync signals the empty barrier from lane 0 only
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(CONVERT_WARPS)),
                tx_count=self.land_tx_bytes,
                defer_sync=True,
            ).make_participants()
        elif cutlass.const_expr(self.widened):
            # the converter observes the TMA ring (it never releases it) and produces the widened ring the MMA consumes
            ab_observer = ab_pipeline.make_consumer()
        if cutlass.const_expr(self.widened):
            a32_producer, a32_consumer = pipeline.PipelineAsyncUmma.create(
                barrier_storage=storage.a32_mbar_ptr.data_ptr(),
                num_stages=st.a_tmem_stages if self.a_tmem else st.num_ab_stage,
                # every converter thread arrives on the full barrier (1-CTA: widen_ok and widen_tmem_ok exclude the 2-CTA instruction)
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(CONVERT_WARPS) * atom_thr_size),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                cta_layout_vmnk=cluster_layout_vmnk,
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
        # the TMEM consumers: epilogue + MMA warps, and the converter warps when A lives in TMEM
        tmem_users = len(EPILOGUE_WARPS) + 1 + (len(CONVERT_WARPS) if self.a_tmem else 0)
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=BAR_TMEM_ALLOC, num_threads=32 * tmem_users)
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=EPILOGUE_WARPS[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=sync_shape, is_relaxed=True)
        if cutlass.const_expr(self.enable_pdl):
            # the preceding grid's writes (the operands, the scales, the output's last readers) are complete and visible
            cute.arch.griddepcontrol_wait()
        alpha = None
        if cutlass.const_expr(self.scaled):
            alpha = CuteF32.mul(a_scale[0], b_scale[0])  # the chain's alpha: one .rn multiply per CTA on the device

        # --- operand staging: smem rings, multicast masks, global tiles and partitions
        sA = None
        if cutlass.const_expr(not self.a_tmem):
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
        tAsA = tAgA = None
        if cutlass.const_expr(not self.a_tmem):
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
        sLand = None
        if cutlass.const_expr(self.widened):
            # the BF16 landing ring: (rows, bk) stages, unicast; 64-byte swizzled for the tensor-memory widen. A stage goes back
            # to the TMA with the MMA's release of its AB stage (shared-memory widen), or with the converter's arrive behind
            # the tcgen05.st of the values widened from it (tensor-memory widen; Rule 11's store-anchored form, ``widen._store_row``)
            r, bk = self.landing_rows, st.mma_tiler[2]
            sLand = smem.allocate_tensor(
                element_type=cutlass.BFloat16,
                layout=cute.make_layout((r, bk, st.num_ab_stage), stride=(bk, 1, r * bk)),
                byte_alignment=1024 if self.a_tmem else 128,
            )
            sLand_tma = sLand
            if cutlass.const_expr(self.a_tmem):
                # the TMA writes the swizzled view; the converter reads sLand with the same XOR
                sLand_tma = cute.make_tensor(sLand.iterator, cute.tile_to_shape(_land_atom(), (r, bk, st.num_ab_stage), (0, 1, 2)))
            gA_land = cute.local_tile(mA_mkl, (r, bk), (None, None, None))
            tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sLand_tma, 0, 2), cute.group_modes(gA_land, 0, 2))
            a_full_mcast_mask = None
        elif cutlass.const_expr(self.a_box_rows > 0):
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
        tCrA = None
        if cutlass.const_expr(not self.a_tmem):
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
        pipeline_init_wait(cluster_shape_mn=sync_shape)
        tmem.allocate(st.num_tmem_alloc_cols)
        # Only MMA and epilogue warps consume TMEM. The TMA warp can start its first transfer during allocation.
        if warp_idx < TMA_WARP or (self.a_tmem and warp_idx >= CONVERT_WARPS[0]):
            named_barrier_sync_unaligned(BAR_TMEM_ALLOC, tmem_alloc_barrier.num_threads)
        tA_tmem = None
        if cutlass.const_expr(self.a_tmem):
            # the TMEM A ring (TF32 view of the widened FP32), past the accumulator columns
            a_ptr = cute.recast_ptr(tmem.retrieve_ptr(ACC_DTYPE) + st.a_tmem_col, dtype=st.a_dtype)
            # make_fragment_A gives the TMEM fragment's layout only: the ring's base column is attached again here
            a_frag = tiled_mma.make_fragment_A(cute.make_tensor(a_ptr, a_smem_layout_staged.outer))  # (MMA, MMA_M, MMA_K, STAGE)
            tA_tmem = cute.make_tensor(cute.recast_ptr(a_ptr, dtype=a_frag.element_type), a_frag.layout)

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
                land_producer=land_producer,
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
                tA_tmem if self.a_tmem else tCrA,
                tCrB,
                tCtAcc_base,
                chunks=chunk_count,
                cc=cc,
                a_consumer=a32_consumer,
                a_tmem=self.a_tmem,
            )
        if cutlass.const_expr(self.a_tmem):
            if warp_idx >= CONVERT_WARPS[0]:
                bk = st.mma_tiler[2]
                # FP32 stores: TF32 is the MMA's view of FP32 storage, and the widened values are exact in both. One
                # tcgen05.st per stage: a thread's whole row of the k-tile (narrower stores leave the converter behind the MMA)
                store_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(bk), tcgen05.Unpack.NONE), cutlass.Float32)
                # the ring as (lane = row, column = K element, stage), the strides of the MMA's fragment
                ring = cute.make_tensor(
                    cute.recast_ptr(tA_tmem.iterator, dtype=cutlass.Float32),
                    cute.make_layout((self.landing_rows, bk, st.a_tmem_stages), stride=(1 << 16, 1, bk)),
                )
                tiled_store = tcgen05.make_tmem_copy(store_atom, ring[(None, None, 0)])
                widen_loop_tmem(
                    k_tile_cnt,
                    tile_sched,
                    land_consumer,
                    a32_producer,
                    sLand,
                    ring,
                    tiled_store.get_slice(tidx % 128),  # a warp addresses the TMEM lanes of its rank in the warpgroup
                    tiled_store,
                    tidx % 128,
                    chunks=chunk_count,
                    pair=self.knobs.tile_n <= TMEM_WIDEN_PAIR_MAX_TN,
                )
        elif cutlass.const_expr(self.widened):
            if warp_idx >= CONVERT_WARPS[0]:
                widen_loop(
                    k_tile_cnt,
                    tile_sched,
                    ab_observer,
                    a32_producer,
                    sLand,
                    sA,
                    self.landing_rows,
                    self.landing_rows,
                    st.mma_tiler[2],
                    tidx - 32 * CONVERT_WARPS[0],
                    chunks=chunk_count,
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

    kernel.set_name_prefix("cudnn")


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
