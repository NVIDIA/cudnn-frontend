# SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modifications are licensed under Apache-2.0. Pre-existing code retains its
# MIT terms; see LICENSING.md and THIRD_PARTY_LICENSES.txt.

"""Persistent full-tile SM100 MXFP8 indexer scorer in CuTeDSL.

Source provenance:
  DeepGEMM commit 559d79fb6994a58b8a15b4b93bf13ccc16edf247
  deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh
  deep_gemm/include/deep_gemm/layout/mqa_logits.cuh
  deep_gemm/include/deep_gemm/scheduler/sm100_mqa_logits.cuh

The implementation intentionally keeps the original execution topology:
three Q stages, five logical KV stages of 256 rows, three TMEM accumulator
stages, one specialized warpgroup, and two 128-thread math warpgroups.  It is
an internal fixed-shape scorer specialization, not a generic GEMM API.
"""

from __future__ import annotations

from functools import partial

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
from cutlass.experimental import primitives as nvvm
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineTmaAsync,
    PipelineTmaUmma,
    pipeline_init_arrive,
    pipeline_init_wait,
)
from cutlass.utils.blackwell_helpers import (
    make_smem_layout_a as _make_smem_layout_a,
    make_smem_layout_b as _make_smem_layout_b,
    make_trivial_tiled_mma as _make_trivial_tiled_mma,
)

from cudnn._cutlass_compat import LayoutEnum, SmemAllocator
from cudnn.deepseek_sparse_attention.utils import copy as copy_utils
from cudnn.frost.tile_dsl.barrier import MBarrier
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile
from cudnn.frost.tile_dsl.mma import mma_ss
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc

add_packed_f32x2 = partial(cute.arch.add_packed_f32x2, rnd="rn")
fma_packed_f32x2 = partial(cute.arch.fma_packed_f32x2, rnd="rn")


class IndexerScorePersistentSm100Mxfp8:
    """Persistent H32/D128 MXFP8 scorer with specialized loader and math warpgroups."""

    HEADS = 32
    HEAD_DIM = 128
    BLOCK_Q = 4
    Q_ROWS = HEADS * BLOCK_Q
    SPLIT_KV = 256
    MMA_M = 128
    MMA_N = 128
    Q_STAGES = 3
    KV_STAGES = 5
    TMEM_STAGES = 3
    THREADS = 384
    WARPGROUP_SIZE = 128
    SPECIAL_REGS = 56
    MATH_REGS = 224
    TMEM_SF_Q = Q_ROWS * TMEM_STAGES
    TMEM_SF_K = TMEM_SF_Q + 4
    TMEM_COLS = 512
    SMEM_LAYOUT_128B = 2
    SF_LEADING_BYTES = 16
    SF_STRIDE_BYTES = 128
    QK_STRIDE_BYTES = 8 * 128

    def __init__(self, num_sms: int):
        if num_sms <= 0:
            raise ValueError(f"num_sms must be positive, got {num_sms}")
        self.num_sms = int(num_sms)
        self.mma_tiler = (self.MMA_M, self.MMA_N, self.HEAD_DIM)
        self.cluster_shape_mnk = (1, 1, 1)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mQScale: cute.Tensor,
        mK: cute.Tensor,
        mKScale: cute.Tensor,
        mWeights: cute.Tensor,
        mOut: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.q_dtype = mQ.element_type
        self.k_dtype = mK.element_type
        self.weight_dtype = mWeights.element_type
        if const_expr(self.q_dtype != cutlass.Float8E4M3FN or self.k_dtype != cutlass.Float8E4M3FN):
            raise TypeError("persistent MXFP8 scorer requires E4M3 Q and K")
        if const_expr(mQScale.element_type != cutlass.Int32 or mKScale.element_type != cutlass.Int32):
            raise TypeError("persistent MXFP8 scorer requires packed int32 E8M0 scales")
        if const_expr(self.weight_dtype != cutlass.Float32):
            raise TypeError("persistent MXFP8 scorer requires FP32 weights")

        num_q_tokens = cute.size(mQ.shape[0])
        num_kv_tokens = cute.size(mK.shape[0])
        mQ = cute.make_tensor(
            mQ.iterator,
            cute.make_layout(
                (num_q_tokens * self.HEADS, self.HEAD_DIM),
                stride=(self.HEAD_DIM, 1),
            ),
        )
        mQScale = cute.make_tensor(
            mQScale.iterator,
            cute.make_layout((num_q_tokens * self.HEADS,), stride=(1,)),
        )
        mWeights = cute.make_tensor(
            mWeights.iterator,
            cute.make_layout((num_q_tokens * self.HEADS,), stride=(1,)),
        )

        q_major = LayoutEnum.from_tensor(mQ).mma_major_mode()
        k_major = LayoutEnum.from_tensor(mK).mma_major_mode()
        tiled_mma = _make_trivial_tiled_mma(
            self.k_dtype,
            self.q_dtype,
            k_major,
            q_major,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma.thr_id.shape,),
        )

        sQ_layout = _make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.q_dtype,
            self.Q_STAGES,
        )
        sK_layout = _make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.k_dtype,
            self.KV_STAGES * 2,
        )
        sQScale_layout = cute.make_layout(
            (self.Q_ROWS, self.Q_STAGES),
            stride=(1, self.Q_ROWS),
        )
        sKScale_layout = cute.make_layout(
            (self.SPLIT_KV, self.KV_STAGES),
            stride=(1, self.SPLIT_KV),
        )
        sWeights_layout = cute.make_layout(
            (self.Q_ROWS, self.Q_STAGES),
            stride=(1, self.Q_ROWS),
        )

        load_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_atom_Q, mQ = cute.nvgpu.make_tiled_tma_atom_B(
            load_op,
            mQ,
            cute.select(sQ_layout, mode=[0, 1, 2]),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_K, mK = cute.nvgpu.make_tiled_tma_atom_A(
            load_op,
            mK,
            cute.select(sK_layout, mode=[0, 1, 2]),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_QScale, mQScale = cpasync.make_tiled_tma_atom(
            load_op,
            mQScale,
            cute.slice_(sQScale_layout, (None, 0)),
            (self.Q_ROWS,),
        )
        tma_atom_KScale, mKScale = cpasync.make_tiled_tma_atom(
            load_op,
            mKScale,
            cute.slice_(sKScale_layout, (None, 0)),
            (self.SPLIT_KV,),
        )
        tma_atom_Weights, mWeights = cpasync.make_tiled_tma_atom(
            load_op,
            mWeights,
            cute.slice_(sWeights_layout, (None, 0)),
            (self.Q_ROWS,),
        )

        q_bytes = cute.size_in_bytes(self.q_dtype, cute.select(sQ_layout, mode=[0, 1, 2]))
        k_bytes = 2 * cute.size_in_bytes(self.k_dtype, cute.select(sK_layout, mode=[0, 1, 2]))
        q_sf_bytes = self.Q_ROWS * 4
        k_sf_bytes = self.SPLIT_KV * 4
        weight_bytes = self.Q_ROWS * 4
        self.tma_copy_bytes = {
            "Q": q_bytes + q_sf_bytes + weight_bytes,
            "K": k_bytes + k_sf_bytes,
        }

        num_q_blocks = cute.ceil_div(num_q_tokens, self.BLOCK_Q)
        grid = (
            cutlass.min(num_q_blocks, Int32(self.num_sms)),
            Int32(1),
            Int32(1),
        )
        self.kernel(
            mQ,
            mQScale,
            mK,
            mKScale,
            mWeights,
            mOut,
            tma_atom_Q,
            tma_atom_QScale,
            tma_atom_K,
            tma_atom_KScale,
            tma_atom_Weights,
            tiled_mma,
            sQ_layout,
            sK_layout,
            sQScale_layout,
            sKScale_layout,
            sWeights_layout,
            Int32(num_q_tokens),
            Int32(num_kv_tokens),
        ).launch(
            grid=grid,
            block=[self.THREADS, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ,
        mQScale,
        mK,
        mKScale,
        mWeights,
        mOut,
        tma_atom_Q,
        tma_atom_QScale,
        tma_atom_K,
        tma_atom_KScale,
        tma_atom_Weights,
        tiled_mma,
        sQ_layout,
        sK_layout,
        sQScale_layout,
        sKScale_layout,
        sWeights_layout,
        num_q_tokens: Int32,
        num_kv_tokens: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx = cute.arch.thread_idx()[0]
        lane_idx = tidx % 32
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.WARPGROUP_SIZE)
        block_idx = cute.arch.make_warp_uniform(Int32(cute.arch.block_idx()[0]))
        grid_stride = cute.arch.make_warp_uniform(Int32(cute.arch.grid_dim()[0]))
        num_q_blocks = cute.ceil_div(num_q_tokens, self.BLOCK_Q)
        num_kv_splits = cute.ceil_div(num_kv_tokens, self.SPLIT_KV)

        sQ_size = cute.cosize(sQ_layout)
        sK_size = cute.cosize(sK_layout)
        sQScale_size = cute.cosize(sQScale_layout)
        sKScale_size = cute.cosize(sKScale_layout)
        sWeights_size = cute.cosize(sWeights_layout)

        @cute.struct
        class SharedStorage:
            Q_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.Q_STAGES]
            K_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.KV_STAGES]
            S_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.TMEM_STAGES]
            tmem_dealloc: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding: Int32
            sQScale: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, sQScale_size],
                128,
            ]
            sKScale: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, sKScale_size],
                128,
            ]
            sWeights: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, sWeights_size],
                128,
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, sQ_size],
                1024,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, sK_size],
                1024,
            ]

        storage = SmemAllocator().allocate(SharedStorage)
        q_mbar_ptr = storage.Q_mbar.data_ptr()
        k_mbar_ptr = storage.K_mbar.data_ptr()
        s_mbar_ptr = storage.S_mbar.data_ptr()
        tmem_dealloc_ptr = storage.tmem_dealloc.data_ptr()
        tmem_holding_ptr = storage.tmem_holding.ptr
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sQScale = storage.sQScale.get_tensor(sQScale_layout)
        sKScale = storage.sKScale.get_tensor(sKScale_layout)
        sWeights = storage.sWeights.get_tensor(sWeights_layout)
        sQ_raw = cutlass.Array(storage.sQ.data_ptr(), sQ_size, dtype=self.q_dtype)
        sK_raw = cutlass.Array(storage.sK.data_ptr(), sK_size, dtype=self.k_dtype)
        sQScale_array = cutlass.Array(storage.sQScale.data_ptr(), sQScale_size, dtype=cutlass.Int32)
        sKScale_array = cutlass.Array(storage.sKScale.data_ptr(), sKScale_size, dtype=cutlass.Int32)
        sQScale_raw = cute.make_tensor(
            storage.sQScale.data_ptr(),
            cute.make_layout((sQScale_size,), stride=(1,)),
        )
        sKScale_raw = cute.make_tensor(
            storage.sKScale.data_ptr(),
            cute.make_layout((sKScale_size,), stride=(1,)),
        )

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma.thr_id.shape,),
        )
        # Q, scales, and weights remain live until one MMA warp and eight math
        # warps finish the tile.  PipelineTmaAsync contributes one empty-arrive
        # per consumer warp; PipelineTmaUmma would contribute tcgen05 commits
        # and cannot represent the eight ordinary math-warp consumers.
        pipeline_Q = PipelineTmaAsync.create(
            barrier_storage=q_mbar_ptr,
            num_stages=self.Q_STAGES,
            producer_group=CooperativeGroup(Agent.Thread, 1),
            consumer_group=CooperativeGroup(Agent.Thread, 9),
            tx_count=self.tma_copy_bytes["Q"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_K = PipelineTmaUmma.create(
            barrier_storage=k_mbar_ptr,
            num_stages=self.KV_STAGES,
            producer_group=CooperativeGroup(Agent.Thread, 1),
            consumer_group=CooperativeGroup(Agent.Thread, 1),
            tx_count=self.tma_copy_bytes["K"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_Q)
            cpasync.prefetch_descriptor(tma_atom_QScale)
            cpasync.prefetch_descriptor(tma_atom_K)
            cpasync.prefetch_descriptor(tma_atom_KScale)
            cpasync.prefetch_descriptor(tma_atom_Weights)
            for stage in cutlass.range_constexpr(self.TMEM_STAGES):
                cute.arch.mbarrier_init(s_mbar_ptr + 2 * stage, 1)
                cute.arch.mbarrier_init(s_mbar_ptr + 2 * stage + 1, self.WARPGROUP_SIZE)
            cute.arch.mbarrier_init(tmem_dealloc_ptr, 2)

        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
        cute.arch.sync_threads()
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == 2:
            tmem_alloc(tmem_holding_ptr, self.TMEM_COLS, nvvm.CTAGroup.CTA_1)
        cute.arch.sync_threads()

        q_producer, q_consumer = pipeline_Q.make_participants()
        k_producer, k_consumer = pipeline_K.make_participants()

        sQ_tile = SmemTile(
            base=sQ_raw,
            elems_per_stage=self.Q_ROWS * self.HEAD_DIM,
            stages=self.Q_STAGES,
            leading_byte_offset=0,
            stride_byte_offset=self.QK_STRIDE_BYTES,
            layout=self.SMEM_LAYOUT_128B,
        )
        sK_tile = SmemTile(
            base=sK_raw,
            elems_per_stage=self.SPLIT_KV * self.HEAD_DIM,
            stages=self.KV_STAGES,
            leading_byte_offset=0,
            stride_byte_offset=self.QK_STRIDE_BYTES,
            layout=self.SMEM_LAYOUT_128B,
        )
        sQSF_tile = SmemTile(
            base=sQScale_array,
            elems_per_stage=self.Q_ROWS,
            stages=self.Q_STAGES,
            leading_byte_offset=self.SF_LEADING_BYTES,
            stride_byte_offset=self.SF_STRIDE_BYTES,
            layout=0,
        )
        sKSF_tile = SmemTile(
            base=sKScale_array,
            elems_per_stage=self.SPLIT_KV,
            stages=self.KV_STAGES,
            leading_byte_offset=self.SF_LEADING_BYTES,
            stride_byte_offset=self.SF_STRIDE_BYTES,
            layout=0,
        )

        if warp_group_idx == 0:
            cute.arch.setmaxregister_decrease(self.SPECIAL_REGS)

            if warp_idx == 0:
                q_block = block_idx
                while q_block < num_q_blocks:
                    q_handle = q_producer.acquire_and_advance()
                    gQ = cute.local_tile(mQ, (self.Q_ROWS, self.HEAD_DIM), (q_block, 0))
                    sQ_stage = sQ[None, None, None, q_handle.index]
                    load_Q, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_Q,
                        0,
                        cute.make_layout(1),
                        gQ,
                        sQ_stage,
                        single_stage=True,
                    )
                    load_Q(tma_bar_ptr=q_handle.barrier)

                    gQScale = cute.local_tile(mQScale, (self.Q_ROWS,), (q_block,))
                    sQScale_stage = sQScale[None, q_handle.index]
                    load_QScale, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_QScale,
                        0,
                        cute.make_layout(1),
                        gQScale,
                        sQScale_stage,
                        single_stage=True,
                    )
                    load_QScale(tma_bar_ptr=q_handle.barrier)

                    gWeights = cute.local_tile(mWeights, (self.Q_ROWS,), (q_block,))
                    sWeights_stage = sWeights[None, q_handle.index]
                    load_Weights, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_Weights,
                        0,
                        cute.make_layout(1),
                        gWeights,
                        sWeights_stage,
                        single_stage=True,
                    )
                    load_Weights(tma_bar_ptr=q_handle.barrier)
                    q_block = q_block + grid_stride
                q_producer.tail()

            elif warp_idx == 1:
                q_block = block_idx
                while q_block < num_q_blocks:
                    kv_split = Int32(0)
                    while kv_split < num_kv_splits:
                        k_handle = k_producer.acquire_and_advance()
                        for lane in cutlass.range_constexpr(2):
                            k_block = kv_split * 2 + lane
                            gK = cute.local_tile(mK, (self.MMA_M, self.HEAD_DIM), (k_block, 0))
                            sK_stage = sK[None, None, None, k_handle.index * 2 + lane]
                            load_K, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_K,
                                0,
                                cute.make_layout(1),
                                gK,
                                sK_stage,
                                single_stage=True,
                            )
                            load_K(tma_bar_ptr=k_handle.barrier)

                        gKScale = cute.local_tile(mKScale, (self.SPLIT_KV,), (kv_split,))
                        sKScale_stage = sKScale[None, k_handle.index]
                        load_KScale, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_KScale,
                            0,
                            cute.make_layout(1),
                            gKScale,
                            sKScale_stage,
                            single_stage=True,
                        )
                        load_KScale(tma_bar_ptr=k_handle.barrier)
                        kv_split = kv_split + Int32(1)
                    q_block = q_block + grid_stride
                k_producer.tail()

            elif warp_idx == 2:
                tmem_raw = nvvm.make_tmem_ptr(tmem_holding_ptr.load(), cutlass.Int8)
                idesc = nvvm.Tcgen05MxInstrDesc.build(
                    a_dtype=self.k_dtype,
                    b_dtype=self.q_dtype,
                    n_dim=self.MMA_N,
                    m_dim=self.MMA_M,
                    k_dim=0,
                )
                mma_desc = MmaDesc(
                    M=self.MMA_M,
                    N=self.MMA_N,
                    K=self.HEAD_DIM,
                    bpe_a=1,
                    bpe_b=1,
                    tile_k_hw=32,
                    btranspose=False,
                    cta_group=1,
                    idesc=idesc,
                    kind=nvvm.MMABlockScaleKind.MXF8F6F4,
                    is_block_scale=True,
                    sf_blocks_per_step=1,
                    scale_vec_size=nvvm.Tcgen05MMAScaleVecSize.BLOCK32,
                )
                q_block = block_idx
                tmem_stage = Int32(0)
                tmem_phase = Int32(0)
                while q_block < num_q_blocks:
                    q_handle = q_consumer.wait_and_advance()
                    q_sf_base = q_handle.index * self.Q_ROWS
                    q_sf_values = [sQScale_raw[q_sf_base + i * 32 + lane_idx] for i in range(4)]
                    cute.arch.sync_warp()
                    for i in cutlass.range_constexpr(4):
                        sQScale_raw[q_sf_base + lane_idx * 4 + i] = q_sf_values[i]
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    q_sf_desc = sQSF_tile[q_handle.index].desc()
                    if nvvm.elect_sync():
                        nvvm.tcgen05_cp(
                            nvvm.Tcgen05CpShape.SHAPE_32X128B,
                            tmem_raw.subview(self.TMEM_SF_Q),
                            q_sf_desc,
                            group=nvvm.CTAGroup.CTA_1,
                            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                        )

                    kv_split = Int32(0)
                    while kv_split < num_kv_splits:
                        k_handle = k_consumer.wait_and_advance()
                        k_sf_base = k_handle.index * self.SPLIT_KV
                        for atom in cutlass.range_constexpr(2):
                            atom_base = k_sf_base + atom * 128
                            k_sf_values = [sKScale_raw[atom_base + i * 32 + lane_idx] for i in range(4)]
                            cute.arch.sync_warp()
                            for i in cutlass.range_constexpr(4):
                                sKScale_raw[atom_base + lane_idx * 4 + i] = k_sf_values[i]
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()

                        for lane in cutlass.range_constexpr(2):
                            cute.arch.mbarrier_wait(
                                s_mbar_ptr + 2 * tmem_stage + 1,
                                tmem_phase ^ Int32(1),
                            )
                            if nvvm.elect_sync():
                                nvvm.tcgen05_cp(
                                    nvvm.Tcgen05CpShape.SHAPE_32X128B,
                                    tmem_raw.subview(self.TMEM_SF_K + lane * 4),
                                    sKSF_tile[k_handle.index].shifted(lane * 128).desc(),
                                    group=nvvm.CTAGroup.CTA_1,
                                    multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                                )
                            mma_ss(
                                mma_desc,
                                sK_tile[k_handle.index].shifted(lane * self.MMA_M * self.HEAD_DIM).desc(),
                                sQ_tile[q_handle.index].desc(),
                                tmem_raw.subview(tmem_stage * self.MMA_N),
                                tmem_sf_a=tmem_raw.subview(self.TMEM_SF_K + lane * 4),
                                tmem_sf_b=tmem_raw.subview(self.TMEM_SF_Q),
                                elect_once=True,
                            )
                            if nvvm.elect_sync():
                                nvvm.tcgen05_commit(
                                    s_mbar_ptr + 2 * tmem_stage,
                                    group=nvvm.CTAGroup.CTA_1,
                                )
                            tmem_stage = tmem_stage + Int32(1)
                            if tmem_stage >= Int32(self.TMEM_STAGES):
                                tmem_stage = tmem_stage - Int32(self.TMEM_STAGES)
                                tmem_phase = tmem_phase ^ Int32(1)
                        k_handle.release()
                        kv_split = kv_split + Int32(1)
                    q_handle.release()
                    q_block = q_block + grid_stride

                MBarrier(tmem_dealloc_ptr, stages=1, init_count=2).wait(Int32(0))
                tmem_dealloc(tmem_holding_ptr, self.TMEM_COLS, nvvm.CTAGroup.CTA_1)

        else:
            cute.arch.setmaxregister_increase(self.MATH_REGS)
            math_wg = warp_group_idx - Int32(1)
            tidx_wg = tidx % self.WARPGROUP_SIZE
            q_block = block_idx
            tmem_stage = math_wg
            tmem_phase = Int32(0)

            thr_mma = tiled_mma.get_slice(tidx_wg)
            cS = cute.make_identity_tensor(self.mma_tiler[:2])
            full_tmem_ptr = cute.make_ptr(
                Float32,
                0,
                mem_space=cute.AddressSpace.tmem,
                assumed_align=16,
            )
            full_fragment = thr_mma.make_fragment_C(thr_mma.partition_shape_C(self.mma_tiler[:2]))
            full_tmem_ref = cute.make_tensor(full_tmem_ptr, full_fragment.layout)
            q_tmem_ref = cute.make_tensor(
                full_tmem_ref.iterator,
                cute.make_layout(
                    ((self.MMA_M, self.HEADS), 1, 1),
                    stride=full_tmem_ref.layout.stride,
                ),
            )
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)),
                Float32,
            )
            thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, q_tmem_ref).get_slice(tidx_wg)
            tScS = thr_tmem_load.partition_D(thr_mma.partition_C(cS))
            tSrS_shape = thr_tmem_load.partition_D(cute.make_identity_tensor(q_tmem_ref.shape)).shape
            tSrS = cute.make_rmem_tensor(tSrS_shape, Float32)
            rWeights = cute.make_rmem_tensor((self.Q_ROWS,), Float32)

            while q_block < num_q_blocks:
                q_handle = q_consumer.wait_and_advance()
                sWeights_stage = cute.make_tensor(
                    sWeights.iterator + q_handle.index * self.Q_ROWS,
                    cute.make_layout((self.Q_ROWS,)),
                )
                cute.autovec_copy(sWeights_stage, rWeights)

                kv_split = Int32(0)
                while kv_split < num_kv_splits:
                    cute.arch.mbarrier_wait(
                        s_mbar_ptr + 2 * tmem_stage,
                        tmem_phase,
                    )
                    kv_offset = tScS[0][0]
                    pos = kv_split * self.SPLIT_KV + math_wg * self.MMA_M + kv_offset
                    for qi in cutlass.range_constexpr(self.BLOCK_Q):
                        tmem_ptr_cur = cute.make_ptr(
                            Float32,
                            tmem_stage * self.MMA_N + qi * self.HEADS,
                            mem_space=cute.AddressSpace.tmem,
                            assumed_align=16,
                        )
                        tStS_cur = cute.make_tensor(tmem_ptr_cur, q_tmem_ref.layout)
                        cute.copy(
                            thr_tmem_load,
                            thr_tmem_load.partition_S(tStS_cur),
                            tSrS,
                        )
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(qi == self.BLOCK_Q - 1):
                            cute.arch.mbarrier_arrive(s_mbar_ptr + 2 * tmem_stage + 1)

                        q_token = q_block * self.BLOCK_Q + qi
                        sum0 = (Float32(0.0), Float32(0.0))
                        sum1 = (Float32(0.0), Float32(0.0))
                        for hj in cutlass.range_constexpr(self.HEADS // 4):
                            idx0 = hj * 4
                            idx1 = idx0 + 1
                            idx2 = idx0 + 2
                            idx3 = idx0 + 3
                            w0 = qi * self.HEADS + idx0
                            w1 = w0 + 1
                            w2 = w0 + 2
                            w3 = w0 + 3
                            a0 = tSrS[idx0]
                            a1 = tSrS[idx1]
                            a2 = tSrS[idx2]
                            a3 = tSrS[idx3]
                            relu2_01 = add_packed_f32x2(
                                (a0, a1),
                                (cute.math.abs(a0), cute.math.abs(a1)),
                            )
                            relu2_23 = add_packed_f32x2(
                                (a2, a3),
                                (cute.math.abs(a2), cute.math.abs(a3)),
                            )
                            sum0 = fma_packed_f32x2(
                                relu2_01,
                                (rWeights[w0], rWeights[w1]),
                                sum0,
                            )
                            sum1 = fma_packed_f32x2(
                                relu2_23,
                                (rWeights[w2], rWeights[w3]),
                                sum1,
                            )
                        reduced = add_packed_f32x2(sum0, sum1)
                        mOut[q_token, pos] = (reduced[0] + reduced[1]) * Float32(0.5)

                    tmem_stage = tmem_stage + Int32(2)
                    if tmem_stage >= Int32(self.TMEM_STAGES):
                        tmem_stage = tmem_stage - Int32(self.TMEM_STAGES)
                        tmem_phase = tmem_phase ^ Int32(1)
                    kv_split = kv_split + Int32(1)

                q_handle.release()
                q_block = q_block + grid_stride

            if warp_idx % 4 == 3:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tmem_dealloc_ptr)


IndexerScorePersistentSm100Mxfp8.kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)
