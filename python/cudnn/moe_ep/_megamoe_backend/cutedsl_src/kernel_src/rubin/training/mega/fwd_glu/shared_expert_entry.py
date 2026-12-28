# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""TVM-FFI entry for fixed-capacity Rubin routed and shared training forward."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64

from ......api import KernelClass
from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost
from ......helpers.utils import ceil_div, round_up
from .glu_mxfp8_cta_sp_kernel import Sm107MegaSharedMoEMxfp8GluCtaSpKernel
from .glu_mxfp8_three_stage_kernel import Sm107GluThreeStageKernel, ThreeStageRoles


class _FixedCapacityStage(Sm107GluThreeStageKernel):
    runtime_shared_tokens = True


class RubinTrainingSharedExpertFwd(KernelClass):
    """Run three CTA-Sp roles over one workspace with runtime local token count."""

    mapper_offset_count = 32

    @classmethod
    def problem_desc_require(cls):
        return {}

    @classmethod
    def impl_desc_require(cls):
        return {}

    def __init__(self, *, comm_clusters, comm_warps, data_token_capacity, **config):
        self.world = config["world_size"]
        if not 1 <= self.world <= self.mapper_offset_count:
            raise ValueError("The shared-forward mapper ABI requires 1 to 32 EP ranks.")
        self.forward = Sm107MegaSharedMoEMxfp8GluCtaSpKernel(
            [
                _FixedCapacityStage.from_kwargs(
                    three_stage_role=role,
                    comm_clusters=comm_clusters,
                    comm_warps=comm_warps,
                    data_token_capacity=data_token_capacity,
                    drop_on_overflow=True,
                    **config,
                )
                for role in ThreeStageRoles
            ]
        )
        self.routed = self.forward.stages[1]
        if self.routed.token_back_mode != "standalone_warps" or not self.routed.enable_col_quant or not self.routed.generate_c:
            raise ValueError("Shared training forward requires standalone token-back and all saved outputs.")
        if self.routed.combine_format.act_dtype is not cutlass.BFloat16:
            raise NotImplementedError("The initial shared training ABI uses BF16 combine.")
        layout = self._workspace_layout(self.routed)
        if any(self._workspace_layout(stage) != layout for stage in self.forward.stages):
            raise ValueError("CTA-Sp stages disagree on workspace layout or initialization.")
        self.workspace_layout = layout
        workspace = self.routed._mega_device_workspace
        landing = self.routed.token_comm.pre_reduced_activation_region
        self._landing_offset = workspace.offset(landing)
        landing_bytes = workspace.nbytes(landing)
        if self._landing_offset % 4 or landing_bytes % 4:
            raise ValueError("BF16 routed landing region must have 32-bit alignment and size.")
        self._landing_words = landing_bytes // 4
        self._token_count_offset = workspace.offset(self.routed.shared_token_count_region)

    @staticmethod
    def _workspace_layout(stage):
        workspace = stage._mega_device_workspace
        return tuple(
            (
                workspace.total_bytes(space),
                workspace.base_alignment(space),
                workspace.zero_on_allocate_bytes(space),
                workspace.tail_reset_bytes(space),
                tuple(
                    (
                        region.name, region.dtype, region.shape, workspace.stride(region.name),
                        workspace.offset(region.name), workspace.nbytes(region.name),
                        workspace.byte_alignment(region.name), region.reset,
                    )
                    for region in workspace.regions(space)
                ),
                tuple((region.name, target) for region, target in workspace.aliases() if region.buffer_space == space),
            )
            for space in ("local", "shared")
        )

    def name(self):
        return self.forward.name()

    def get_aux_output_shapes(self):
        stage = self.routed
        shared_rows = round_up(stage.max_tokens_per_rank, stage.token_padding_block)
        sf_rows = round_up(stage.max_tokens_per_rank, stage.sf_padding_block)
        return {
            **stage.get_aux_output_shapes(),
            "shared_fc1_c": (shared_rows, stage.intermediate_gateup),
            "shared_col_quant_data": (shared_rows, stage.hidden),
            "shared_col_quant_sf": (sf_rows * (stage.hidden // stage.sf_vec_size),),
        }

    def aot_compile(self, *signature, **bindings):
        return cute.compile[cute.EnableTVMFFI(True)](self, *signature, **bindings)

    @cute.jit
    def __call__(
        self, activation: cute.Tensor, activation_sf: cute.Tensor,
        topk_indices: cute.Tensor, topk_scores: cute.Tensor,
        fc1_weight: cute.Tensor, fc1_weight_sf: cute.Tensor,
        fc2_weight: cute.Tensor, fc2_weight_sf: cute.Tensor,
        shared_activation: cute.Tensor, shared_activation_sf: cute.Tensor,
        shared_fc1_weight: cute.Tensor, shared_fc1_weight_sf: cute.Tensor,
        shared_fc2_weight: cute.Tensor, shared_fc2_weight_sf: cute.Tensor,
        output_activation: cute.Tensor, shared_output: cute.Tensor,
        fc1_c: cute.Tensor, shared_fc1_c: cute.Tensor,
        col_quant_data: cute.Tensor, col_quant_sf: cute.Tensor,
        shared_col_quant_data: cute.Tensor, shared_col_quant_sf: cute.Tensor,
        overflow_flag: cute.Tensor, local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer, tokens: Int32,
        base: Int64, offset0: Int64, offset1: Int64, offset2: Int64, offset3: Int64,
        offset4: Int64, offset5: Int64, offset6: Int64, offset7: Int64,
        offset8: Int64, offset9: Int64, offset10: Int64, offset11: Int64,
        offset12: Int64, offset13: Int64, offset14: Int64, offset15: Int64,
        offset16: Int64, offset17: Int64, offset18: Int64, offset19: Int64,
        offset20: Int64, offset21: Int64, offset22: Int64, offset23: Int64,
        offset24: Int64, offset25: Int64, offset26: Int64, offset27: Int64,
        offset28: Int64, offset29: Int64, offset30: Int64, offset31: Int64,
        rank: Int32, stream: cuda.CUstream,
    ) -> None:
        offsets = (
            offset0, offset1, offset2, offset3, offset4, offset5, offset6, offset7,
            offset8, offset9, offset10, offset11, offset12, offset13, offset14, offset15,
            offset16, offset17, offset18, offset19, offset20, offset21, offset22, offset23,
            offset24, offset25, offset26, offset27, offset28, offset29, offset30, offset31,
        )
        mapper = SymmetricBufferHost(base, offsets[:self.world], rank, self.world)
        # Launch before the router's peer exchange. All ranks clear their own
        # landing buffer before any rank can begin returning routed results.
        landing = cute.recast_ptr(shared_workspace + self._landing_offset, dtype=cutlass.Uint32)
        count = cute.recast_ptr(local_workspace + self._token_count_offset, dtype=Int32)
        self._initialize(landing, count, tokens).launch(
            grid=(ceil_div(self._landing_words, 256), 1, 1), block=(256, 1, 1), stream=stream,
        )
        self.forward(
            activation, activation_sf, topk_indices, topk_scores,
            fc1_weight, fc1_weight_sf, fc2_weight, fc2_weight_sf,
            shared_activation, shared_activation_sf, shared_fc1_weight, shared_fc1_weight_sf,
            shared_fc2_weight, shared_fc2_weight_sf, output_activation, shared_output, None,
            fc1_c, shared_fc1_c, col_quant_data, col_quant_sf, shared_col_quant_data, shared_col_quant_sf,
            overflow_flag, local_workspace, shared_workspace, mapper, stream,
        )

    @cute.kernel
    def _initialize(self, landing: cute.Pointer, count: cute.Pointer, tokens: Int32):
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        # The full BF16 landing plane can exceed 2**31 words even with a capped receive pool.
        idx = Int64(block) * Int64(256) + Int64(thread)
        if idx < Int64(self._landing_words):
            cute.arch.store(landing + idx, cutlass.Uint32(0))
        if idx == Int64(0):
            cute.arch.store(count, tokens)
