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

"""Dense dGLU on Blackwell: the shared expert's FC1 backward through SwiGLU. d_act = dY W2 [M, I] (the dense GEMMs'
mainloops, BF16 or block-scaled), then dH [M, 2I] = (d_act up silu'(gate), d_act silu(gate)) from the forward's H."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync
from cudnn._cutlass_compat import LayoutEnum

from ...grouped.moe_kernel_helpers import DGLU_ACTIVATIONS, GLU_BLOCK_COLUMNS, dswiglu, ring_state
from .moe_blockscaled_dense_gemm_sm100 import BlockScaledMoEDenseGemmKernel
from .moe_dense_gemm_sm100 import MoEDenseGemmBf16Kernel, store_epilogue_subtile

#: The TMA L2 hint EVICT_FIRST (CUTLASS's CacheHintSm90): H and dH stream once, the operands' tiles stay in L2.
EVICT_FIRST = 0x12F0000000000000


@cute.jit
def subtile_at(index: cutlass.Constexpr, subtile_count: cutlass.Constexpr, reverse_subtiles):
    """The accumulator subtile walked at step ``index``: the last first when reverse_subtiles (overlapping)."""
    subtile = index
    if cutlass.const_expr(reverse_subtiles is not False):
        subtile = cutlass.Int32(index)
        if reverse_subtiles:
            subtile = cutlass.Int32(subtile_count - 1 - index)
    return subtile


@cute.jit
def dglu_store_tile(
    c_dtype: cutlass.Constexpr,
    tiled_copy_t2r,
    tTR_tAcc,
    tTR_rAcc,
    h_pipeline,
    first_h_stage,
    tRS_sH_halves,
    tiled_copy_r2s,
    tRS_rC,
    tRS_sC,
    tma_atom_c,
    bSG_sC,
    bSG_gC,
    tma_atom_act,
    bSG_gAct,
    first_store,
    is_leader_warp,
    c_pipeline,
    epilog_sync_barrier,
    num_c_stage: cutlass.Constexpr,
    reverse_subtiles=False,
    release_after_subtile=None,
    acc_pipeline=None,
    acc_consumer_state=None,
):
    """A tile's dGLU: per accumulator subtile s, H's gate | up blocks 2s, 2s + 1 (one stage of the load warp's ring,
    from position first_h_stage) -> dH subtiles 2s, 2s + 1 and, with tma_atom_act, the act to subtile s of bSG_gAct."""
    subtile_count = cute.size(tTR_tAcc.shape, mode=[3])
    stores_per_subtile = 2 if tma_atom_act is None else 3
    assert num_c_stage >= stores_per_subtile, f"dGLU: {num_c_stage} C buffers, fewer than a subtile's stores"
    gate = cute.make_rmem_tensor(tTR_rAcc.shape, c_dtype)
    up = cute.make_rmem_tensor(tTR_rAcc.shape, c_dtype)
    d_gate = cute.make_rmem_tensor(tTR_rAcc.shape, tTR_rAcc.element_type)
    act = cute.make_rmem_tensor(tTR_rAcc.shape, tTR_rAcc.element_type)
    h_state = ring_state(h_pipeline.num_stages, first_h_stage, False)
    for index in cutlass.range(subtile_count, unroll=1):
        subtile = subtile_at(index, subtile_count, reverse_subtiles)
        store = first_store + index * stores_per_subtile
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile)], tTR_rAcc)
        # Overlapping accumulator: released once the subtiles up to release_after_subtile are in registers
        if cutlass.const_expr(release_after_subtile is not None):
            if index == release_after_subtile:
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
        # The r2s partitions of the stage's halves: the same elements, in tiled_copy_r2s.retile's order, as tTR_rAcc
        h_pipeline.consumer_wait(h_state)
        for half, values in enumerate((gate, up)):
            cute.autovec_copy(tRS_sH_halves[half][(None, None, None, h_state.index)], tiled_copy_r2s.retile(values))
        cute.arch.fence_proxy("async.shared", space="cta")
        h_pipeline.consumer_release(h_state)
        h_state.advance()
        for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
            d_gate[i], tTR_rAcc[i], act[i] = dswiglu(tTR_rAcc[i], gate[i].to(cutlass.Float32), up[i].to(cutlass.Float32))
        outputs = [(d_gate, tma_atom_c, bSG_gC[(None, 2 * subtile)]), (tTR_rAcc, tma_atom_c, bSG_gC[(None, 2 * subtile + 1)])]
        if cutlass.const_expr(tma_atom_act is not None):
            outputs.append((act, tma_atom_act, bSG_gAct[(None, subtile)]))
        for position, (values, tma_atom, destination) in enumerate(outputs):
            store_epilogue_subtile(
                values,
                c_dtype,
                tiled_copy_r2s,
                tRS_rC,
                tRS_sC,
                tma_atom,
                bSG_sC,
                destination,
                (store + position) % num_c_stage,
                is_leader_warp,
                c_pipeline,
                epilog_sync_barrier,
                cache_policy=cutlass.Int64(EVICT_FIRST),
            )


def tile_slice(partitioned, mma_tile_coord_mnl):
    """A TMA partition's (None, EPI_M, EPI_N, tile) at one MMA tile, as (None, subtile)."""
    tile = partitioned[(None, None, None, *mma_tile_coord_mnl)]
    return cute.group_modes(tile, 1, cute.rank(tile))


def h_halves(sH, epi_tile):
    """H's stages (rows, gate | up, stage) as their gate and up halves, each (rows, epi_tile's columns, stage)."""
    halves = cute.flat_divide(sH, epi_tile)
    return [halves[(None, None, 0, half, None)] for half in range(2)]


def tma_partition(tma_atom, sC, tCg_base, epi_tile):
    """(smem, gmem) TMA partitions of an epilogue-tiled MMA partition over smem stages shaped as sC's."""
    tCg = utils.gemm.sm100.transform_partitioned_tensor_layout(tCg_base)
    return cpasync.tma_partition(tma_atom, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(cute.flat_divide(tCg, epi_tile), 0, 2))


@cute.jit
def dglu_epilogue_tma_store(
    gemm_kernel,
    epi_tidx,
    warp_idx,
    tma_atom_c,
    tCtAcc_base,
    sC,
    tCgC_base,
    tma_atom_act,
    epilogue_tensors,
    epi_tile,
    num_tiles_executed,
    mma_tile_coord_mnl,
    acc_consumer_state,
    acc_pipeline,
    c_pipeline,
    epilogue_smem,
):
    """moe_dense_gemm_sm100.glu_epilogue_tma_store for dGLU (dglu_store_tile): C is dH [M, 2I]; epilogue_tensors:
    DenseDgluEpilogue.partition_epilogue_tensor's; epilogue_smem: H's ring (allocate_epilogue_smem)."""
    sm100_gemm = utils.gemm.sm100
    tCgC = sm100_gemm.transform_partitioned_tensor_layout(tCgC_base)
    tCtAcc = sm100_gemm.transform_partitioned_tensor_layout(tCtAcc_base)
    tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = sm100_gemm.epilogue_tmem_copy_and_partition(
        gemm_kernel, epi_tidx, tCtAcc, tCgC, epi_tile, gemm_kernel.use_2cta_instrs
    )
    tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, gemm_kernel.c_dtype)
    tiled_copy_r2s, tRS_rC, tRS_sC = sm100_gemm.epilogue_smem_copy_and_partition(gemm_kernel, tiled_copy_t2r, tTR_rC, epi_tidx, sC)
    h_pipeline, sH = epilogue_smem
    tRS_sH_halves = [sm100_gemm.epilogue_smem_copy_and_partition(gemm_kernel, tiled_copy_t2r, tTR_rC, epi_tidx, half)[2] for half in h_halves(sH, epi_tile)]
    bSG_sC, bSG_gC = tma_partition(tma_atom_c, sC, tCgC_base, epi_tile)
    bSG_gAct = None
    if cutlass.const_expr(tma_atom_act is not None):
        bSG_gAct = tile_slice(tma_partition(tma_atom_act, sC, epilogue_tensors[0], epi_tile)[1], mma_tile_coord_mnl)
    epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=gemm_kernel.epilog_sync_bar_id, num_threads=32 * len(gemm_kernel.epilogue_warp_id))
    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
    subtile_count = cute.size(tTR_tAcc.shape, mode=[3])
    acc_pipeline.consumer_wait(acc_consumer_state)
    dglu_store_tile(
        gemm_kernel.c_dtype,
        tiled_copy_t2r,
        tTR_tAcc,
        tTR_rAcc,
        h_pipeline,
        (num_tiles_executed - gemm_kernel.EPILOGUE_FIRST_TILE_COUNT) * subtile_count,
        tRS_sH_halves,
        tiled_copy_r2s,
        tRS_rC,
        tRS_sC,
        tma_atom_c,
        bSG_sC,
        tile_slice(bSG_gC, mma_tile_coord_mnl),
        tma_atom_act,
        bSG_gAct,
        num_tiles_executed * gemm_kernel.gated_stores_per_tile(subtile_count),
        warp_idx == gemm_kernel.epilogue_warp_id[0],
        c_pipeline,
        epilog_sync_barrier,
        gemm_kernel.num_c_stage,
    )
    epilog_sync_barrier.arrive_and_wait()
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
    return acc_consumer_state


class DenseDgluEpilogue:
    """The dGLU epilogue over a dense GEMM kernel class (listed first among the bases): C is dH [M, 2I], twice the
    accumulator's columns; the base's preactivation slot carries (act [M, I] to store or None, H [M, 2I] to read).
    store_preactivation: store the act (FC2 wgrad's operand, recomputed). A load warp TMA-loads H into its own ring."""

    EPILOGUE_ACTIVATIONS = DGLU_ACTIVATIONS
    #: H's load warp (after the scheduler warp) and its ring (a subtile's gate | up per stage) ahead of the epilogue.
    EPILOGUE_LOAD_WARPS = (7,)
    NUM_H_STAGES = 2

    def c_mma_tiler(self):
        """dH's tile per MMA tile: twice the accumulator's columns."""
        return (self.mma_tiler[0], 2 * self.mma_tiler[1], self.mma_tiler[2])

    def c_tile_shape_mnk(self):
        return (self.cta_tile_shape_mnk[0], 2 * self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2])

    def gated_columns_fit(self, n: int):
        """N = I in whole gate / up blocks."""
        return n % GLU_BLOCK_COLUMNS == 0

    def h_tile(self):
        """H's tile per accumulator subtile: its gate and up blocks, adjacent in H."""
        return (self.epi_tile[0], 2 * self.epi_tile[1])

    def h_stage_layout(self, stages):
        return sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.h_tile(), stages)

    def epilogue_smem_bytes(self):
        """H's ring (an accumulator subtile's gate | up per stage, 1024-byte aligned) and its full / empty barriers."""
        ring_bytes = cute.size_in_bytes(self.c_dtype, self.h_stage_layout(self.NUM_H_STAGES))
        return ring_bytes + 1024 + 16 * self.NUM_H_STAGES

    def allocate_epilogue_smem(self, smem):
        """(H's pipeline: the load warp produces, the epilogue warps consume; its smem stages), before the kernel's
        barrier-init sync."""
        epilogue_warps = getattr(self, "epilogue_warp_id", None) or self.epilog_warp_id
        h_layout = self.h_stage_layout(self.NUM_H_STAGES)
        h_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=smem.allocate_array(cutlass.Int64, num_elems=2 * self.NUM_H_STAGES),
            num_stages=self.NUM_H_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(epilogue_warps)),
            tx_count=cute.size_in_bytes(self.c_dtype, self.h_stage_layout(1)),
            defer_sync=True,
        )
        sH = smem.allocate_tensor(element_type=self.c_dtype, layout=h_layout.outer, byte_alignment=1024, swizzle=h_layout.inner)
        return h_pipeline, sH

    @cute.jit
    def epilogue_load_tile(self, epilogue_tensors, epilogue_smem, epi_tile, mma_tile_coord_mnl, tiles_loaded):
        """The load warp: a tile's H, a gate | up stage per accumulator subtile, in the epilogue's order."""
        h_pipeline, sH = epilogue_smem
        bGS_sH, bGS_gH = tma_partition(epilogue_tensors[2], sH, epilogue_tensors[1], self.h_tile())
        bGS_gH = tile_slice(bGS_gH, mma_tile_coord_mnl)
        subtile_count = cute.size(bGS_gH.shape, mode=[1])
        reverse_subtiles = False
        if cutlass.const_expr(getattr(self, "overlapping_accum", False)):
            reverse_subtiles = tiles_loaded % 2 == 0
        h_state = ring_state(self.NUM_H_STAGES, tiles_loaded * subtile_count, True)
        for index in cutlass.range_constexpr(subtile_count):
            h_pipeline.producer_acquire(h_state)
            cute.copy(
                epilogue_tensors[2],
                bGS_gH[(None, subtile_at(index, subtile_count, reverse_subtiles))],
                bGS_sH[(None, h_state.index)],
                tma_bar_ptr=h_pipeline.producer_get_barrier(h_state),
                cache_policy=cutlass.Int64(EVICT_FIRST),
            )
            h_state.advance()

    @cute.jit
    def epilogue_load_tail(self, epilogue_smem, tiles_loaded):
        """The load warp, after its last tile: every H stage read before the CTA exits."""
        subtiles_per_tile = self.cta_tile_shape_mnk[1] // self.epi_tile[1]
        epilogue_smem[0].producer_tail(ring_state(self.NUM_H_STAGES, tiles_loaded * subtiles_per_tile, True))

    def make_epilogue_tensor(self, tensors, epi_smem_layout):
        """(the act's TMA store atom or None, (its tensor or None, H's TMA load tensor and atom (H's stage layout)))
        from (act or None, H)."""
        activation, preactivation = tensors
        assert (activation is not None) == self.store_preactivation, "dGLU: the act exactly when stored"
        assert preactivation.element_type == self.c_dtype, "dGLU: H in dH's type"
        tma_atom_act, tma_tensor_act = None, None
        if cutlass.const_expr(self.store_preactivation):
            tma_atom_act, tma_tensor_act = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), activation, epi_smem_layout, self.epi_tile)
        tma_atom_h, tma_tensor_h = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), preactivation, cute.slice_(self.h_stage_layout(1), (None, None, 0)), self.h_tile()
        )
        return tma_atom_act, (tma_tensor_act, tma_tensor_h, tma_atom_h)

    def partition_epilogue_tensor(self, thr_mma, tensors):
        """(act, H's TMA tensor, its atom), tensors per MMA tile as the accumulator."""
        tma_tensor_act, tma_tensor_h, tma_atom_h = tensors
        tile = lambda tensor, tiler: thr_mma.partition_C(cute.local_tile(tensor, cute.slice_(tiler, (None, None, 0)), (None, None, None)))
        tCgAct = None
        if cutlass.const_expr(self.store_preactivation):
            tCgAct = tile(tma_tensor_act, self.mma_tiler)
        return tCgAct, tile(tma_tensor_h, self.c_mma_tiler()), tma_atom_h

    def gated_epilogue_tma_store(self, *arguments, epilogue_smem=None):
        return dglu_epilogue_tma_store(self, *arguments, epilogue_smem)

    def gated_stores_per_tile(self, subtile_cnt):
        """dH stores per tile: gate and up per accumulator subtile, and the act's when stored."""
        return subtile_cnt * (3 if self.store_preactivation else 2)

    # The block-scaled kernel's epilogue loop (pointers, overlapping accumulator)

    def gated_epilogue_tensors(self, pointers, c_layout, m, n, l):
        """((act or None, H), dH's layout [M, 2N]) from (act pointer or None, H pointer); c_layout: the act's."""
        activation_ptr, preactivation_ptr = pointers
        assert self.c_layout == LayoutEnum.ROW_MAJOR, "dGLU: row-major dH"
        wide_layout = cute.make_ordered_layout((m, cute.assume(2 * n, 2 * GLU_BLOCK_COLUMNS), l), order=(1, 0, 2))
        activation = None if activation_ptr is None else cute.make_tensor(activation_ptr, c_layout)
        return (activation, cute.make_tensor(preactivation_ptr, wide_layout)), wide_layout

    def gated_epilogue_state(self, epi_tidx, tma_atom_act, epilogue_tensors, epi_tile, sC, tiled_copy_t2r, tTR_rAcc, epilogue_smem):
        """(the act's TMA partition or None, H's pipeline, H's r2s partition)."""
        bSG_gAct = None
        if cutlass.const_expr(self.store_preactivation):
            bSG_gAct = tma_partition(tma_atom_act, sC, epilogue_tensors[0], epi_tile)[1]
        h_pipeline, sH = epilogue_smem
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        return bSG_gAct, h_pipeline, [self.epilog_smem_copy_and_partition(tiled_copy_t2r, tTR_rC, epi_tidx, half)[2] for half in h_halves(sH, epi_tile)]

    def gated_store_tile(
        self,
        gated_state,
        mma_tile_coord_mnl,
        tiled_copy_t2r,
        tTR_tAcc,
        tTR_rAcc,
        tiled_copy_r2s,
        tRS_rC,
        tRS_sC,
        tma_atom_c,
        bSG_sC,
        bSG_gC,
        tma_atom_act,
        first_store,
        is_leader_warp,
        c_pipeline,
        reverse_subtile,
        acc_pipeline,
        acc_consumer_state,
    ):
        bSG_gAct, h_pipeline, tRS_sH_halves = gated_state
        if cutlass.const_expr(self.store_preactivation):
            bSG_gAct = tile_slice(bSG_gAct, mma_tile_coord_mnl)
        dglu_store_tile(
            self.c_dtype,
            tiled_copy_t2r,
            tTR_tAcc,
            tTR_rAcc,
            h_pipeline,
            first_store // (3 if self.store_preactivation else 2),
            tRS_sH_halves,
            tiled_copy_r2s,
            tRS_rC,
            tRS_sC,
            tma_atom_c,
            bSG_sC,
            bSG_gC,
            tma_atom_act,
            bSG_gAct,
            first_store,
            is_leader_warp,
            c_pipeline,
            self.epilog_sync_barrier,
            self.num_c_stage,
            reverse_subtiles=reverse_subtile,
            release_after_subtile=self.iter_acc_early_release_in_epilogue if self.overlapping_accum else None,
            acc_pipeline=acc_pipeline,
            acc_consumer_state=acc_consumer_state,
        )


class MoEDenseGemmDgluBf16Kernel(DenseDgluEpilogue, MoEDenseGemmBf16Kernel):
    """BF16 dense dGLU (epilogue_activation="dswiglu"): a = dY [M, H], b = W2 as [I, H], c = dH [M, 2I],
    preactivation = (act [M, I] or None, H [M, 2I])."""


class BlockScaledMoEDenseGemmDgluKernel(DenseDgluEpilogue, BlockScaledMoEDenseGemmKernel):
    """Block-scaled (MXFP8) dense dGLU (epilogue_activation="dswiglu"): c_ptr = dH [M, 2N], preactivation_ptr =
    (act pointer or None, H pointer)."""
