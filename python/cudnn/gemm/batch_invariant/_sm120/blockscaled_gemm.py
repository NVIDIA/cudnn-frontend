# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT AND BSD-3-Clause
# Modifications Copyright (c) 2026 batch-invariance-sm120 authors. All rights reserved.
# Modifications are licensed under Apache-2.0. Pre-existing code retains
# its MIT and BSD-3-Clause terms; see LICENSING.md, LICENSE-MIT.txt and THIRD_PARTY_LICENSES.txt.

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

# Adapted from NVIDIA/cutlass examples/python/CuTeDSL/cute/blackwell_geforce/kernel/
# blockscaled_gemm/dense_blockscaled_gemm_persistent_pingpong.py (revision not recorded),
# through the Phase-0 fold seed and phase-1 fold/pipeline, and from the cuDNN Frontend
# FROST SM120 template python/cudnn/gemm/frost/sm120/kernel_templates/sm120_block_scale_matmul.py.
# Local changes: persistent TileScheduler from .._quantized.scheduler in place of the
# example scheduler; stage release through consume_then_arrive; direct register
# epilogue with optional fp32 alpha and fp32 workspace partials; runtime dims with
# TMA zero-fill past the logical extent.
"""NVFP4 block-scaled GEMM on SM120: warp-scoped mma.sync with a five-warp TMA ring."""

import cutlass
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import cute, pipeline
from cutlass.cute.math import RoundingMode
from cutlass.cute.nvgpu import cpasync

from cudnn._cutlass_compat import LayoutEnum, SmemAllocator
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero

from .._quantized.scheduler import SchedParams, TileScheduler
from .schedule import PIPE_DMA_WARP_ID, SF_VEC, STEP_K, THREADS, TILE_M, TILE_N

ATOM_LAYOUT_MNK = (2, 2, 1)


def make_mma_op():
    return cute.nvgpu.warp.MmaMXF4NVF4Op(cutlass.Float4E2M1FN, cutlass.Float32, cutlass.Float8E4M3FN)


def make_fold_tiled_mma() -> cute.TiledMma:
    perm = sm120_utils.get_permutation_mnk((TILE_M, TILE_N, STEP_K), SF_VEC, False)
    return cute.make_tiled_mma(make_mma_op(), ATOM_LAYOUT_MNK, permutation_mnk=perm)


def sf_smem_layouts(tiled_mma: cute.TiledMma, ab_stage: int) -> tuple:
    sfa = blockscaled_utils.sm120_make_smem_layout_sfa(tiled_mma, (TILE_M, TILE_N, STEP_K), SF_VEC, ab_stage)
    sfb = blockscaled_utils.sm120_make_smem_layout_sfb(tiled_mma, (TILE_M, TILE_N, STEP_K), SF_VEC, ab_stage)
    return sfa, sfb


def ab_smem_layouts(a_layout: LayoutEnum, b_layout: LayoutEnum, ab_stage: int) -> tuple:
    a_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(a_layout, cutlass.Float4E2M1FN, STEP_K),
        cutlass.Float4E2M1FN,
    )
    a_staged = cute.tile_to_shape(a_atom, (TILE_M, STEP_K, ab_stage), order=(0, 1, 2))
    b_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(b_layout, cutlass.Float4E2M1FN, STEP_K),
        cutlass.Float4E2M1FN,
    )
    b_staged = cute.tile_to_shape(b_atom, (TILE_N, STEP_K, ab_stage), order=(0, 1, 2))
    return a_staged, b_staged


def load_atoms(
    a: cute.Tensor,
    b: cute.Tensor,
    sfa: cute.Tensor,
    sfb: cute.Tensor,
    a_staged,
    b_staged,
    sfa_staged,
    sfb_staged,
) -> tuple:
    op = cpasync.CopyBulkTensorTileG2SOp()
    a_atom, a_tma = cpasync.make_tiled_tma_atom(op, a, a_staged, (TILE_M, STEP_K), num_multicast=1)
    b_atom, b_tma = cpasync.make_tiled_tma_atom(op, b, b_staged, (TILE_N, STEP_K), num_multicast=1)
    sfa_atom, sfa_tma = cpasync.make_tiled_tma_atom(op, sfa, sfa_staged, (TILE_M, STEP_K), num_multicast=1, internal_type=cutlass.Int16)
    sfb_atom, sfb_tma = cpasync.make_tiled_tma_atom(op, sfb, sfb_staged, (TILE_N, STEP_K), num_multicast=1, internal_type=cutlass.Int16)
    return a_atom, a_tma, b_atom, b_tma, sfa_atom, sfa_tma, sfb_atom, sfb_tma


def _tx_count(a_staged, b_staged, sfa_staged, sfb_staged) -> int:
    return (
        cute.size_in_bytes(cutlass.Float4E2M1FN, cute.slice_(a_staged, (None, None, 0)))
        + cute.size_in_bytes(cutlass.Float4E2M1FN, cute.slice_(b_staged, (None, None, 0)))
        + cute.size_in_bytes(cutlass.Float8E4M3FN, cute.slice_(sfa_staged, (None, None, 0)))
        + cute.size_in_bytes(cutlass.Float8E4M3FN, cute.slice_(sfb_staged, (None, None, 0)))
    )


def _mma_fragments(tiled_mma, sA, sB, sSFA, sSFB, tidx):
    thr_mma = tiled_mma.get_slice(tidx)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA)[None, None, None, 0])
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB)[None, None, None, 0])

    atom_ldsm = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
        cutlass.Float4E2M1FN,
    )
    tiled_copy_a = cute.make_tiled_copy_A(atom_ldsm, tiled_mma)
    tiled_copy_b = cute.make_tiled_copy_B(atom_ldsm, tiled_mma)
    thr_copy_a = tiled_copy_a.get_slice(tidx)
    thr_copy_b = tiled_copy_b.get_slice(tidx)
    tCsA = thr_copy_a.partition_S(sA)
    tCrA_view = thr_copy_a.retile(tCrA)
    tCsB = thr_copy_b.partition_S(sB)
    tCrB_view = thr_copy_b.retile(tCrB)

    tCrSFA = sm120_utils.partition_fragment_SFA(sSFA[(None, None, 0)], thr_mma, tidx)
    tCrSFB = sm120_utils.partition_fragment_SFB(sSFB[(None, None, 0)], thr_mma, tidx)

    atom_sf = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float8E4M3FN)
    tiled_copy_sfa = cute.make_tiled_copy(
        atom_sf,
        sm120_utils.get_layoutSFA_TV(tiled_mma),
        (
            cute.size(tiled_mma.permutation_mnk[0]),
            cute.size(tiled_mma.permutation_mnk[2]),
        ),
    )
    tiled_copy_sfb = cute.make_tiled_copy(
        atom_sf,
        sm120_utils.get_layoutSFB_TV(tiled_mma),
        (
            cute.size(tiled_mma.permutation_mnk[1]),
            cute.size(tiled_mma.permutation_mnk[2]),
        ),
    )
    thr_copy_sfa = tiled_copy_sfa.get_slice(tidx)
    thr_copy_sfb = tiled_copy_sfb.get_slice(tidx)
    tCsSFA = thr_copy_sfa.partition_S(sSFA)
    tCrSFA_view = cute.filter_zeros(thr_copy_sfa.retile(tCrSFA))
    tCsSFB = thr_copy_sfb.partition_S(sSFB)
    tCrSFB_view = cute.filter_zeros(thr_copy_sfb.retile(tCrSFB))

    return (
        thr_mma,
        tCrA,
        tCrB,
        tCrSFA,
        tCrSFB,
        tiled_copy_a,
        tiled_copy_b,
        tCsA,
        tCrA_view,
        tCsB,
        tCrB_view,
        tiled_copy_sfa,
        tiled_copy_sfb,
        tCsSFA,
        tCrSFA_view,
        tCsSFB,
        tCrSFB_view,
    )


def _step_gemm(
    tiled_mma,
    part,
    tCrA,
    tCrB,
    tCrSFA,
    tCrSFB,
):
    cute.gemm(
        tiled_mma,
        part,
        [tCrA[None, None, 0], tCrSFA[None, None, 0]],
        [tCrB[None, None, 0], tCrSFB[None, None, 0]],
        part,
    )


def _copy_step_operands(
    stage_index,
    tiled_copy_a,
    tCsA,
    tCrA_view,
    tiled_copy_b,
    tCsB,
    tCrB_view,
    tiled_copy_sfa,
    tCsSFA,
    tCrSFA_view,
    tiled_copy_sfb,
    tCsSFB,
    tCrSFB_view,
):
    cute.copy(tiled_copy_a, tCsA[None, None, None, stage_index], tCrA_view)
    cute.copy(tiled_copy_b, tCsB[None, None, None, stage_index], tCrB_view)
    cute.copy(
        tiled_copy_sfa,
        cute.filter_zeros(tCsSFA[(None, None, None, stage_index)])[None, None, 0],
        tCrSFA_view[None, None, 0],
    )
    cute.copy(
        tiled_copy_sfb,
        cute.filter_zeros(tCsSFB[(None, None, None, stage_index)])[None, None, 0],
        tCrSFB_view[None, None, 0],
    )


def _issue_step(
    mainloop,
    producer_state,
    tAgA,
    tBgB,
    tAgSFA,
    tBgSFB,
    tAsA,
    tBsB,
    tAsSFA,
    tBsSFB,
    tma_atom_a,
    tma_atom_b,
    tma_atom_sfa,
    tma_atom_sfb,
    tm,
    tn,
    k_step,
):
    mainloop.producer_acquire(producer_state)
    tAgA_k = tAgA[(None, tm, None)][(None, k_step)]
    tAsA_pipe = tAsA[(None, producer_state.index)]
    tBgB_k = tBgB[(None, tn, None)][(None, k_step)]
    tBsB_pipe = tBsB[(None, producer_state.index)]
    tAgSFA_k = tAgSFA[(None, tm, None, 0)][(None, k_step)]
    tAsSFA_pipe = tAsSFA[(None, producer_state.index)]
    tBgSFB_k = tBgSFB[(None, tn, None, 0)][(None, k_step)]
    tBsSFB_pipe = tBsSFB[(None, producer_state.index)]

    cute.copy(
        tma_atom_a,
        tAgA_k,
        tAsA_pipe,
        tma_bar_ptr=mainloop.producer_get_barrier(producer_state),
    )
    cute.copy(
        tma_atom_b,
        tBgB_k,
        tBsB_pipe,
        tma_bar_ptr=mainloop.producer_get_barrier(producer_state),
    )
    cute.copy(
        tma_atom_sfa,
        tAgSFA_k,
        tAsSFA_pipe,
        tma_bar_ptr=mainloop.producer_get_barrier(producer_state),
    )
    cute.copy(
        tma_atom_sfb,
        tBgSFB_k,
        tBsSFB_pipe,
        tma_bar_ptr=mainloop.producer_get_barrier(producer_state),
    )
    mainloop.producer_commit(producer_state)


@cute.kernel
def _nvfp4_sm120_kernel(
    tma_atom_a: cute.CopyAtom,
    tma_tensor_a: cute.Tensor,
    tma_atom_b: cute.CopyAtom,
    tma_tensor_b: cute.Tensor,
    tma_atom_sfa: cute.CopyAtom,
    tma_tensor_sfa: cute.Tensor,
    tma_atom_sfb: cute.CopyAtom,
    tma_tensor_sfb: cute.Tensor,
    mOut: cute.Tensor,
    mWs: cute.Tensor,
    mAlpha: cute.Tensor,
    tiled_mma: cute.TiledMma,
    a_smem_layout_staged: cute.ComposedLayout,
    b_smem_layout_staged: cute.ComposedLayout,
    sfa_smem_layout_staged: cute.Layout,
    sfb_smem_layout_staged: cute.Layout,
    sched_params: SchedParams,
    rows_a: cutlass.Int32,
    rows_b: cutlass.Int32,
    k: cutlass.Int32,
    chunks: cutlass.Constexpr[int],
    workspace: cutlass.Constexpr[bool],
    has_alpha: cutlass.Constexpr[bool],
    out_dtype: cutlass.Constexpr,
    ab_stage: cutlass.Constexpr[int],
    pdl: cutlass.Constexpr[bool],
    release_mask: cutlass.Int32,
):
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
    rz = release_zero(release_mask)
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    if warp_idx == 0:
        cpasync.prefetch_descriptor(tma_atom_a)
        cpasync.prefetch_descriptor(tma_atom_b)
        cpasync.prefetch_descriptor(tma_atom_sfa)
        cpasync.prefetch_descriptor(tma_atom_sfb)

    @cute.struct
    class SharedStorage:
        ab_mbar: cute.struct.MemRange[cutlass.Int64, ab_stage * 2]
        sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(a_smem_layout_staged)], 1024]
        sB: cute.struct.Align[cute.struct.MemRange[cutlass.Float4E2M1FN, cute.cosize(b_smem_layout_staged)], 1024]
        sSFA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sfa_smem_layout_staged)], 1024]
        sSFB: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sfb_smem_layout_staged)], 1024]

    smem = SmemAllocator()
    storage = smem.allocate(SharedStorage)

    producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
    consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, THREADS)
    mainloop = pipeline.PipelineTmaAsync.create(
        num_stages=ab_stage,
        producer_group=producer_group,
        consumer_group=consumer_group,
        tx_count=_tx_count(
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
        ),
        barrier_storage=storage.ab_mbar.data_ptr(),
        cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
    )

    sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
    sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
    sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
    sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

    gA = cute.local_tile(tma_tensor_a, (TILE_M, STEP_K), (None, None))
    gB = cute.local_tile(tma_tensor_b, (TILE_N, STEP_K), (None, None))
    gSFA = cute.local_tile(tma_tensor_sfa, (TILE_M, STEP_K), (None, None, None))
    gSFB = cute.local_tile(tma_tensor_sfb, (TILE_N, STEP_K), (None, None, None))

    tAsA, tAgA = cpasync.tma_partition(
        tma_atom_a,
        0,
        cute.make_layout(1),
        cute.group_modes(sA, 0, 2),
        cute.group_modes(gA, 0, 2),
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_atom_b,
        0,
        cute.make_layout(1),
        cute.group_modes(sB, 0, 2),
        cute.group_modes(gB, 0, 2),
    )
    tAsSFA, tAgSFA = cpasync.tma_partition(
        tma_atom_sfa,
        0,
        cute.make_layout(1),
        cute.group_modes(sSFA, 0, 2),
        cute.group_modes(gSFA, 0, 2),
    )
    tAsSFA = cute.filter_zeros(tAsSFA)
    tAgSFA = cute.filter_zeros(tAgSFA)
    tBsSFB, tBgSFB = cpasync.tma_partition(
        tma_atom_sfb,
        0,
        cute.make_layout(1),
        cute.group_modes(sSFB, 0, 2),
        cute.group_modes(gSFB, 0, 2),
    )
    tBsSFB = cute.filter_zeros(tBsSFB)
    tBgSFB = cute.filter_zeros(tBgSFB)

    chunk_steps = ((k + STEP_K - 1) // STEP_K) // chunks

    producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, ab_stage)
    consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, ab_stage)

    if warp_idx == PIPE_DMA_WARP_ID:
        tile_sched = TileScheduler.create(sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            tm, tn, tile_l = work_tile.tile_idx
            if cutlass.const_expr(workspace):
                chunk_first = tile_l
            else:
                chunk_first = 0
            for s in cutlass.range(0, chunk_steps, 1, unroll=1):
                _issue_step(
                    mainloop,
                    producer_state,
                    tAgA,
                    tBgB,
                    tAgSFA,
                    tBgSFB,
                    tAsA,
                    tBsB,
                    tAsSFA,
                    tBsSFB,
                    tma_atom_a,
                    tma_atom_b,
                    tma_atom_sfa,
                    tma_atom_sfb,
                    tm,
                    tn,
                    chunk_first * chunk_steps + s,
                )
                producer_state.advance()
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        mainloop.producer_tail(producer_state)
    else:
        (
            thr_mma,
            tCrA,
            tCrB,
            tCrSFA,
            tCrSFB,
            tiled_copy_a,
            tiled_copy_b,
            tCsA,
            tCrA_view,
            tCsB,
            tCrB_view,
            tiled_copy_sfa,
            tiled_copy_sfb,
            tCsSFA,
            tCrSFA_view,
            tCsSFB,
            tCrSFB_view,
        ) = _mma_fragments(tiled_mma, sA, sB, sSFA, sSFB, tidx)

        cC = cute.make_identity_tensor((TILE_M, TILE_N))
        tCcC = thr_mma.partition_C(cC)
        acc_shape = tCcC.shape[:3]
        part = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        if cutlass.const_expr(not workspace):
            rD = cute.make_rmem_tensor(acc_shape, out_dtype)
        if cutlass.const_expr(not workspace and has_alpha):
            alpha = mAlpha[0]

        tile_sched = TileScheduler.create(sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            tm, tn, tile_l = work_tile.tile_idx
            if cutlass.const_expr(workspace):
                chunk_first = tile_l
            else:
                chunk_first = 0
            part.fill(0.0)
            for s in cutlass.range(0, chunk_steps, 1, unroll=1):
                mainloop.consumer_wait(consumer_state)
                _copy_step_operands(
                    consumer_state.index,
                    tiled_copy_a,
                    tCsA,
                    tCrA_view,
                    tiled_copy_b,
                    tCsB,
                    tCrB_view,
                    tiled_copy_sfa,
                    tCsSFA,
                    tCrSFA_view,
                    tiled_copy_sfb,
                    tCsSFB,
                    tCrSFB_view,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                consume_then_arrive(
                    mainloop.consumer_get_barrier(consumer_state),
                    (
                        cute.recast_tensor(tCrA, cutlass.Uint32).load().ir_value(),
                        cute.recast_tensor(tCrB, cutlass.Uint32).load().ir_value(),
                        cute.recast_tensor(tCrSFA, cutlass.Uint32).load().ir_value(),
                        cute.recast_tensor(tCrSFB, cutlass.Uint32).load().ir_value(),
                    ),
                    rz,
                )
                _step_gemm(tiled_mma, part, tCrA, tCrB, tCrSFA, tCrSFB)
                consumer_state.advance()
            if cutlass.const_expr(workspace):
                for i in cutlass.range(cute.size(part), unroll_full=True):
                    gm = tm * TILE_M + tCcC[i][0]
                    gn = tn * TILE_N + tCcC[i][1]
                    if (gm < rows_a) & (gn < rows_b):
                        mWs[(gm, gn, chunk_first)] = part[i]
            elif cutlass.const_expr(has_alpha):
                for i in cutlass.range(cute.size(part), unroll_full=True):
                    rD[i] = cute.math.mul(part[i], alpha, rounding=RoundingMode.NEAREST_EVEN).to(out_dtype)
                    gm = tm * TILE_M + tCcC[i][0]
                    gn = tn * TILE_N + tCcC[i][1]
                    if (gm < rows_a) & (gn < rows_b):
                        mOut[(gm, gn)] = rD[i]
            else:
                for i in cutlass.range(cute.size(part), unroll_full=True):
                    rD[i] = part[i].to(out_dtype)
                    gm = tm * TILE_M + tCcC[i][0]
                    gn = tn * TILE_N + tCcC[i][1]
                    if (gm < rows_a) & (gn < rows_b):
                        mOut[(gm, gn)] = rD[i]
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

    if cutlass.const_expr(pdl):
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


_nvfp4_sm120_kernel.set_name_prefix("cudnn")
