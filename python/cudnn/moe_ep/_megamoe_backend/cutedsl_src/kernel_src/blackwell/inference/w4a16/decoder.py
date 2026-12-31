# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""NVFP4 weight decoding into the BF16 operand-A TMEM ring for MegaMoE."""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.mixed_input_helpers as mixed_input_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.utils.mixed_input_helpers import TransformMode

from .decoder_nvfp4 import decode_nvfp4_fragment_to_bf16

_HAS_DIRECT_FP4_TO_BF16_CVT = cutlass.CUDA_VERSION.major > 13 or (
    cutlass.CUDA_VERSION.major == 13 and cutlass.CUDA_VERSION.minor >= 2
)
_NVFP4_SCALE_GRANULARITY_K = 16


class Sm100W4A16GroupedGemmKernel:
    """Mixed-input layouts and decoder shared by the FC1 and FC2 mainloops.

    The MegaMoE subclass chooses the raw and decoded stage counts and owns
    the trace hooks and the transfer of each stage to the MMA pipeline.
    """

    def __init__(
        self,
        acc_dtype: type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mnk: tuple[int, int, int],
        cluster_shape_mn: tuple[int, int],
        transform_fragment_size: int,
    ):
        if not _HAS_DIRECT_FP4_TO_BF16_CVT:
            raise ValueError("W4A16 requires direct BF16 weight decoding (CUDA 13.2+)")
        self.acc_dtype = acc_dtype
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = mma_tiler_mnk
        self.transform_fragment_size = transform_fragment_size
        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE

    def _setup_attributes(self):
        """Derive static MMA, pipeline, and storage layouts from operand types."""
        self.transform_a_source = mixed_input_utils.get_transform_a_source(self.a_major_mode)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.mma_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
            self.transform_a_source,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )

        (
            self.num_load2trans_stage,
            self.num_trans2mma_stage,
            _,
            _,
            _,
            self.num_acc_tmem_cols,
            _,
        ) = self._compute_stages_and_tmem_cols(
            tiled_mma,
            self.mma_tiler,
            self.cta_tile_shape_mnk,
            epi_tile,
            self.a_dtype,
            self.b_dtype,
            self.c_dtype,
            self.c_layout,
            self.transform_a_source,
            smem_buffer_align_bytes=1024,
            use_fused_finalize=False,
            use_dynamic_scheduler=False,
        )
        (
            self.smem_layout_a,
            self.smem_layout_a_transform,
            self.smem_layout_b,
        ) = mixed_input_utils.compute_smem_layout(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.num_load2trans_stage,
            self.num_trans2mma_stage,
        )
        scale_tile_shape = (
            self.cta_tile_shape_mnk[0],
            self.mma_tiler[2],
        )
        # The transform and TMA partitions use different logical views of the
        # same block-scaled shared-memory storage.
        scale_smem_layout = blockscaled_utils.make_smem_layout_sf(
            scale_tile_shape,
            _NVFP4_SCALE_GRANULARITY_K,
            self.num_load2trans_stage,
        )
        scale_smem_layout_per_stage = cute.slice_(scale_smem_layout, (None, None, 0))
        trivial_swizzle = cute.make_swizzle(0, 4, 3)
        self.smem_layout_scale_per_stage = cute.make_composed_layout(trivial_swizzle, 0, scale_smem_layout_per_stage)
        self.smem_layout_scale = cute.make_composed_layout(trivial_swizzle, 0, scale_smem_layout)
        self.smem_layout_scale_tma = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            _NVFP4_SCALE_GRANULARITY_K,
            self.num_load2trans_stage,
        )

    @cute.jit
    def _setup_transform_partitions(
        self,
        tiled_mma: cute.TiledMma,
        copy_atom_a_input: cute.CopyAtom,
        copy_atom_a_transform: cute.CopyAtom,
        sA_transform_input: cute.Tensor,
        a_smem_layout_transform: cute.ComposedLayout,
        sA_transform: cute.Tensor,
        tCsS: cute.Tensor,
        accumulators: cute.Tensor,
        transform_tidx: cutlass.Int32,
        transform_group_idx: cutlass.Int32,
    ):
        # The decoded A ring starts immediately after both accumulator stages.
        tmem_ptr_transform = cute.recast_ptr(
            accumulators.iterator + self.num_acc_tmem_cols,
            dtype=self.mma_dtype,
        )
        transform_destination = cute.make_tensor(
            tmem_ptr_transform,
            tiled_mma.make_fragment_A(a_smem_layout_transform.outer).layout,
        )

        src_copy_a, dst_copy_a, tAsA_input, tAsA_transform = mixed_input_utils.transform_partition(
            self.transform_a_source,
            TransformMode.ConvertScale,
            copy_atom_a_input,
            copy_atom_a_transform,
            sA_transform_input,
            transform_destination,
            transform_tidx,
        )
        num_transform_blocks = cute.size(tAsA_input, mode=[3])
        assert num_transform_blocks % self.num_transform_warpgroups == 0, (
            "A blocks must divide evenly across transform warpgroups"
        )
        blocks_per_transform_group = num_transform_blocks // self.num_transform_warpgroups
        transform_group_tiler = (
            None,
            None,
            None,
            blocks_per_transform_group,
            None,
        )
        transform_group_coord = (
            None,
            None,
            None,
            (None, transform_group_idx),
            None,
        )
        tAsA_input = cute.logical_divide(tAsA_input, transform_group_tiler)[transform_group_coord]
        tAsA_transform = cute.logical_divide(tAsA_transform, transform_group_tiler)[transform_group_coord]

        a_stage_coord = (None,) * (cute.rank(tAsA_input) - 1) + (0,)
        tArA = cute.make_rmem_tensor(
            tAsA_input[a_stage_coord].shape,
            tAsA_input.element_type,
        )
        tArA_transform = cute.make_rmem_tensor(
            tAsA_input[a_stage_coord].shape,
            self.mma_dtype,
        )

        smem_thr_copy_S = src_copy_a.get_slice(transform_tidx)
        tSsS_trans = smem_thr_copy_S.partition_S(tCsS)
        tSsS_trans = cute.logical_divide(tSsS_trans, transform_group_tiler)[transform_group_coord]
        scale_stage_coord = (None,) * (cute.rank(tSsS_trans) - 1) + (0,)
        tSsS_layout_per_stage = tSsS_trans[scale_stage_coord].layout
        tSrS_copy = cute.make_rmem_tensor(
            cute.filter_zeros(tSsS_layout_per_stage).shape,
            self.a_scale_dtype,
        )
        tSrS = cute.make_tensor(
            tSrS_copy.iterator,
            cute.make_layout(
                tSsS_layout_per_stage.shape,
                stride=tSrS_copy.layout.stride,
            ),
        )
        assert cute.size(tSrS, mode=[0]) == cute.size(tArA, mode=[0]), "tSrS and tArA have different leading dimension"
        assert cute.size(tSrS) == cute.size(tArA), "tSrS and tArA have different shape"

        transform_tiler_size = min(
            cute.size(cute.coalesce(tAsA_input.layout), mode=[0]),
            self.transform_fragment_size,
        )
        assert transform_tiler_size % _NVFP4_SCALE_GRANULARITY_K == 0, (
            "transform fragment must cover whole NVFP4 scale blocks"
        )
        transform_tiler = cute.make_layout(transform_tiler_size)
        tArA_load = cute.flat_divide(tArA, transform_tiler)
        tArA_load = cute.group_modes(tArA_load, 1, cute.rank(tArA_load))
        scale_tiler = cute.make_layout(transform_tiler_size // _NVFP4_SCALE_GRANULARITY_K)
        tSrS_load = cute.flat_divide(tSrS_copy, scale_tiler)
        tSrS_load = cute.group_modes(tSrS_load, 1, cute.rank(tSrS_load))
        tArA_transform_store = cute.flat_divide(tArA_transform, transform_tiler)
        tArA_transform_store = cute.group_modes(
            tArA_transform_store,
            1,
            cute.rank(tArA_transform_store),
        )
        return (
            dst_copy_a,
            tAsA_input,
            tAsA_transform,
            tSsS_trans,
            tSrS_copy,
            tSrS_load,
            tArA_load,
            tArA_transform,
            tArA_transform_store,
            transform_tiler,
        )

    @cute.jit
    def _transform_tile(
        self,
        a_load2trans_pipeline: pipeline.PipelineTmaAsync,
        trans2mma_pipeline: pipeline.PipelineAsyncUmma,
        a_load2trans_consumer_state: pipeline.PipelineState,
        trans2mma_producer_state: pipeline.PipelineState,
        dst_copy_a: cute.CopyAtom,
        tAsA_input: cute.Tensor,
        tAsA_transform: cute.Tensor,
        tSsS_trans: cute.Tensor,
        tSrS_copy: cute.Tensor,
        tSrS_load: cute.Tensor,
        tArA_load: cute.Tensor,
        tArA_transform: cute.Tensor,
        tArA_transform_store: cute.Tensor,
        transform_tiler: cute.Layout,
        consumed_k: cutlass.Constexpr[int],
        transform_group_idx: cutlass.Int32,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
        # The caller passes the padded K extent. Both transform groups decode
        # every stage, including the final zero-padded MMA columns.
        num_stages = consumed_k // self.mma_tiler[2]
        a_load2trans_consumer_state.reset_count()
        peek_load2trans_full_status = cutlass.Boolean(1)
        if a_load2trans_consumer_state.count < num_stages:
            peek_load2trans_full_status = a_load2trans_pipeline.consumer_try_wait(a_load2trans_consumer_state)
        trans2mma_producer_state.reset_count()
        peek_trans2mma_empty_status = cutlass.Boolean(1)
        if trans2mma_producer_state.count < num_stages:
            peek_trans2mma_empty_status = trans2mma_pipeline.producer_try_acquire(trans2mma_producer_state)

        for _k_tile in cutlass.range(0, num_stages, 1, unroll=1):
            self._trace_transform_push("transform_wait_raw_tma_ready", _k_tile)
            a_load2trans_pipeline.consumer_wait(
                a_load2trans_consumer_state,
                peek_load2trans_full_status,
            )
            self._trace_transform_pop()
            a_stage_coord = (None,) * (cute.rank(tAsA_input) - 1) + (a_load2trans_consumer_state.index,)
            tAsA_input_slice = tAsA_input[a_stage_coord]
            tAsA_input_slice = cute.flat_divide(tAsA_input_slice, transform_tiler)
            tAsA_input_slice = cute.group_modes(
                tAsA_input_slice,
                1,
                cute.rank(tAsA_input_slice),
            )
            self._trace_transform_push("transform_wait_tmem_slot_free", _k_tile)
            trans2mma_pipeline.producer_acquire(
                trans2mma_producer_state,
                peek_trans2mma_empty_status,
            )
            self._trace_transform_pop()
            self._trace_transform_push("transform_load_decode_nvfp4", _k_tile)
            cur_a_load2trans_consumer_state = a_load2trans_consumer_state.clone()
            scale_stage_coord = (None,) * (cute.rank(tSsS_trans) - 1) + (a_load2trans_consumer_state.index,)
            tSsS_slice = tSsS_trans[scale_stage_coord]
            tSsS_slice_filtered = cute.make_tensor(
                tSsS_slice.iterator,
                cute.filter_zeros(tSsS_slice.layout),
            )
            cute.autovec_copy(tSsS_slice_filtered, tSrS_copy)
            for idx in cutlass.range_constexpr(cute.size(tArA_load, mode=[1])):
                cute.autovec_copy(
                    tAsA_input_slice[(None, idx)],
                    tArA_load[(None, idx)],
                )
                if cutlass.const_expr(idx == cute.size(tArA_load, mode=[1]) - 1):
                    a_load2trans_consumer_state.advance()
                    if a_load2trans_consumer_state.count < num_stages:
                        peek_load2trans_full_status = a_load2trans_pipeline.consumer_try_wait(
                            a_load2trans_consumer_state
                        )
                packed_fragment = cute.recast_tensor(tArA_load[(None, idx)], cutlass.Uint8).load()
                scale_slice = tSrS_load[(None, idx)]
                scale_slice_compact = cute.make_tensor(
                    scale_slice.iterator,
                    cute.filter_zeros(scale_slice.layout),
                )
                scale_fragment = cute.recast_tensor(scale_slice_compact, cutlass.Uint8).load()
                tensor_transformed = decode_nvfp4_fragment_to_bf16(
                    packed_fragment,
                    scale_fragment,
                )
                tArA_transform_store[(None, idx)].store(tensor_transformed)
            self._trace_transform_pop()

            self._trace_transform_push("transform_store_commit_bf16", _k_tile)
            a_transform_stage_coord = (None,) * (cute.rank(tAsA_transform) - 1) + (trans2mma_producer_state.index,)
            mixed_input_utils.store_transformed_a(
                tArA_transform,
                tAsA_transform[a_transform_stage_coord],
                dst_copy_a,
            )
            self._finish_transform_stage(
                a_load2trans_pipeline,
                trans2mma_pipeline,
                cur_a_load2trans_consumer_state,
                trans2mma_producer_state,
            )
            self._trace_transform_pop()
            trans2mma_producer_state.advance()
            if trans2mma_producer_state.count < num_stages:
                peek_trans2mma_empty_status = trans2mma_pipeline.producer_try_acquire(trans2mma_producer_state)

        return a_load2trans_consumer_state, trans2mma_producer_state
