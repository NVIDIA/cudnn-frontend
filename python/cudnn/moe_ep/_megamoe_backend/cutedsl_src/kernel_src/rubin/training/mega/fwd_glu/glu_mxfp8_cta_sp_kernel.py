# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-launch CTA-specialized GLU MegaMoE forward with a shared expert on SM107.

Every CTA runs three stages in one ``@cute.kernel`` launch, back to back:

* S1 ``dispatch_shared_fc1``: the dense shared-expert FC1.
* S2 ``routed``: routed FC1+FC2; the dedicated comm CTAs (``comm_clusters``, required) pull
  the routed tokens (token_in) and push routed FC2 back (token_back) while the GEMM CTAs
  compute. The launch is mixed CGA (required).
* S3 ``combine_shared_fc2``: the dense shared-expert FC2; then the TokenComm tail.

Each stage is the matching ``Sm107GluThreeStageKernel`` role. Its ``__call__`` prepares the
stage arguments, which the role hands back through ``cta_sp_capture`` instead of launching.
The kernel allocates SMEM once (scheduler, token-comm, A/B/SFA/SFB rings and epilogue scratch
are each sized for the largest stage and reused; mbarriers are per stage) and one TMEM
allocation that S1 takes and S3 frees, then runs each role's ``_run_stage`` over it.

The compute warps leave S2 as soon as their own work is done (decoupled S2 -> S3), and the
shared stages claim tiles atomically, so CTAs may be in different stages at the same time.
The Router launches before the kernel; the top-k reduce and col-quant launch after it.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils

from .glu_mxfp8_three_stage_kernel import (
    CTA_SP_TRACE_REGION,
    Sm107GluThreeStageKernel,
    ThreeStageRoles,
    cta_sp_trace_enabled,
)


def _bytes_of(dtype, layout) -> int:
    return cute.cosize(layout) * dtype.width // 8


class Sm107MegaSharedMoEMxfp8GluCtaSpKernel:
    """Run the three ``Sm107GluThreeStageKernel`` roles in one launch."""

    # SMEM kept free besides the stage overheads: the other stages' mbarriers and alignment.
    _EXTRA_RESERVE_BYTES = 4096

    def __init__(self, stage_kernels) -> None:
        roles = tuple(k.three_stage_role for k in stage_kernels)
        if roles != ThreeStageRoles:
            raise ValueError(f"CTA-Sp needs the roles {ThreeStageRoles} in order, got {roles}.")
        self.stages = tuple(stage_kernels)
        routed = self.stages[1]
        for name in ("threads_per_cta", "cluster_shape_mn", "occupancy", "num_tmem_alloc_cols"):
            values = {repr(getattr(k, name)) for k in self.stages}
            if len(values) != 1:
                raise ValueError(f"CTA-Sp stages disagree on {name}: {values}")
        if routed.use_pdl:
            raise NotImplementedError("CTA-Sp stage kernels must not use PDL waits.")
        for name in ("is_mixed_cga", "resolved_fallback_cluster_shape_mn"):
            values = {repr(getattr(k, name, None)) for k in self.stages}
            if len(values) != 1:
                raise ValueError(f"CTA-Sp stages disagree on {name}: {values}")
        sched_max = max(k._sched_smem_bytes for k in self.stages)
        tc_max = max(k._token_comm_smem_bytes for k in self.stages)
        for k in self.stages:
            # Every stage leaves room for the largest scheduler / token-comm region plus the others'
            # mbarriers, so the A/B rings of each stage fit beside the shared overhead.
            k.cta_sp_extra_smem_bytes = (
                (sched_max - k._sched_smem_bytes) + (tc_max - k._token_comm_smem_bytes) + self._EXTRA_RESERVE_BYTES
            )
            k.cta_sp_capture = []
            k.cta_sp_trace = cta_sp_trace_enabled()
            # The stage workspaces were laid out at stage construction; CTA_SP_TRACE must not change in between.
            has_region = any(r.name == CTA_SP_TRACE_REGION for r in k._mega_device_workspace.regions("local"))
            if k.cta_sp_trace != has_region:
                raise ValueError("CTA_SP_TRACE changed between building the stage kernels and the CTA-Sp kernel.")

    def name(self) -> str:
        return "cta_sp_" + self.stages[1].name()

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,  # routed source tokens, (max_tokens_per_rank, hidden), symmetric
        activation_sf: cute.Tensor,
        topk_indices: cute.Tensor,
        topk_scores: cute.Tensor,
        fc1_weight,  # routed weights
        fc1_weight_sf,
        fc2_weight,
        fc2_weight_sf,
        shared_activation: cute.Tensor,  # (tokens, hidden) local; its rows are the shared token count
        shared_activation_sf: cute.Tensor,
        shared_fc1_weight: cute.Tensor,  # single-expert weights
        shared_fc1_weight_sf: cute.Tensor,
        shared_fc2_weight: cute.Tensor,
        shared_fc2_weight_sf: cute.Tensor,
        output_activation: cute.Tensor,  # (max_tokens_per_rank, hidden) reduced routed output
        shared_output: cute.Tensor,  # shared expert FC2 output
        shared_output_sf: Optional[cute.Tensor],
        fc1_c: Optional[cute.Tensor],  # routed fc1_c (pool rows) when generate_c
        shared_fc1_c: Optional[cute.Tensor],
        col_quant_data: Optional[cute.Tensor],
        col_quant_sf: Optional[cute.Tensor],
        shared_col_quant_data: Optional[cute.Tensor],
        shared_col_quant_sf: Optional[cute.Tensor],
        overflow_flag: cute.Tensor,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
    ) -> None:
        """Same argument order as Sm100CTASpMegaSharedMoEMxfp8PtwFwdKernel: inputs, outputs,
        col-quant outputs (None when col-quant is off), then the communication context."""
        kwargs = dict(
            activation=activation,
            activation_sf=activation_sf,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            fc1_weight=fc1_weight,
            fc1_weight_sf=fc1_weight_sf,
            fc2_weight=fc2_weight,
            fc2_weight_sf=fc2_weight_sf,
            output_activation=output_activation,
            fc1_c=fc1_c,
            shared_activation=shared_activation,
            shared_activation_sf=shared_activation_sf,
            shared_fc1_weight=shared_fc1_weight,
            shared_fc1_weight_sf=shared_fc1_weight_sf,
            shared_fc2_weight=shared_fc2_weight,
            shared_fc2_weight_sf=shared_fc2_weight_sf,
            shared_fc1_c=shared_fc1_c,
            shared_output=shared_output,
            shared_output_sf=shared_output_sf,
            overflow_flag=overflow_flag,
            local_workspace=local_workspace,
            shared_workspace=shared_workspace,
            peer_rank_ptr_mapper_host=peer_rank_ptr_mapper_host,
            stream=stream,
        )
        for k in self.stages:
            k.cta_sp_capture.clear()
        for k in self.stages:
            k(**kwargs)
        captured = [k.cta_sp_capture[0] for k in self.stages]
        grid = captured[1][1]
        routed = self.stages[1]
        # Resolve the reduce inputs now: tracing the kernel rebinds the workspaces to kernel values.
        combine = self.stages[2]
        dw = combine._mega_device_workspace
        pre_reduced = combine.token_comm.pre_reduced_activation_tensor(dw)
        pre_reduced_sf = combine.token_comm.pre_reduced_activation_sf_tensor(dw)
        tail_ready = None
        if cutlass.const_expr(combine.cta_sp_tail_async):
            # The TopK waits until every rank has finished this step (async tail): every entry
            # reaches this rank's own entry, which counts the steps this rank finished.
            ready_flags = combine.token_comm.tail_ready_flags_tensor(dw)
            own_steps = cute.make_tensor(ready_flags.iterator + peer_rank_ptr_mapper_host.rank, cute.make_layout((1,)))
            tail_ready = (ready_flags, own_steps)
        # Comm split: the GEMM CTAs requant the shared input x after S3, inside the kernel.
        scq_extra = (None,) * 9
        if cutlass.const_expr(combine.inkernel_shared_col_quant):
            scq_extra = combine._inkernel_shared_col_quant_args(
                shared_activation, shared_activation_sf, shared_col_quant_data, shared_col_quant_sf
            )
        self.kernel(
            *captured[0][0], *captured[1][0], *captured[2][0], *scq_extra,
        ).launch(
            grid=grid,
            block=[routed.threads_per_cta, 1, 1],
            cluster=(*routed.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=routed.occupancy,
            # Programmatic dependent of the Router: S1 (shared FC1, which needs no Router output)
            # overlaps it; later stages poll the Router's ready flags anyway.
            use_pdl=True,
            **(
                dict(fallback_cluster=(*routed.resolved_fallback_cluster_shape_mn, 1))
                if routed.is_mixed_cga
                else {}
            ),
        )
        combine._launch_tail_kernels(
            pre_reduced, pre_reduced_sf, output_activation, local_workspace, col_quant_data, col_quant_sf,
            stream, tail_ready=tail_ready,
        )

    @cute.kernel
    def kernel(
        self,
        s1_tiled_mma,
        s1_tiled_mma_sfb,
        s1_tma_atom_fc1_activation_1,
        s1_tma_tensor_fc1_activation_1,
        s1_tma_atom_weight,
        s1_tma_tensor_weight,
        s1_tma_atom_fc1_activation_1_sf,
        s1_tma_tensor_fc1_activation_1_sf,
        s1_tma_atom_fc1_weight_sf,
        s1_tma_tensor_fc1_weight_sf,
        s1_tma_atom_fc1_output,
        s1_tma_tensor_fc1_output,
        s1_tma_atom_fc2_activation,
        s1_tma_tensor_fc2_activation,
        s1_tma_atom_fc2_weight,
        s1_tma_tensor_fc2_weight,
        s1_tma_atom_fc2_activation_sf,
        s1_tma_tensor_fc2_activation_sf,
        s1_tma_atom_fc2_weight_sf,
        s1_tma_tensor_fc2_weight_sf,
        s1_activation_gemm,
        s1_fc1_weight_gemm,
        s1_fc1_output_gemm,
        s1_activation_sf_gemm,
        s1_fc1_weight_sf_gemm,
        s1_fc1_output_sf_gemm,
        s1_fc2_weight_gemm,
        s1_fc2_output_gemm,
        s1_fc2_weight_sf_gemm,
        s1_fc1_output_sf_gemm_for_fc2_load,
        s1_topk_scores,
        s1_fc1_done_counter,
        s1_load_balance_counter,
        s1_offs,
        s1_expert_token_sizes,
        s1_cluster_layout_vmnk,
        s1_cluster_layout_sfb_vmnk,
        s1_fallback_cluster_layout_vmnk,
        s1_fallback_cluster_layout_sfb_vmnk,
        s1_a_smem_layout_staged,
        s1_b_smem_layout_staged,
        s1_sfa_smem_layout_staged,
        s1_sfb_smem_layout_staged,
        s1_d_smem_layout_staged,
        s1_c_smem_layout_staged,
        s1_tma_atom_c,
        s1_tma_tensor_c,
        s1_overflow_flag,
        s1_token_comm_args,
        s1_fc2_output_sf,
        s1_mega_peer_rank_ptr_mapper,
        s1_mega_local_rank,
        s1_mega_local_workspace,
        s1_mega_shared_workspace,
        s1_mega_activation,
        s1_mega_activation_sf,
        s1_mega_pre_reduced_activation,
        s1_mega_pre_reduced_activation_sf,
        s1_tma_atom_fc2_output,
        s1_fc2_tma_output,
        s1_tma_atom_weight_fallback,
        s1_tma_atom_fc1_weight_sf_fallback,
        s1_tma_atom_fc2_weight_fallback,
        s1_tma_atom_fc2_weight_sf_fallback,
        s1_weight_descriptor_workspace,
        s2_tiled_mma,
        s2_tiled_mma_sfb,
        s2_tma_atom_fc1_activation_1,
        s2_tma_tensor_fc1_activation_1,
        s2_tma_atom_weight,
        s2_tma_tensor_weight,
        s2_tma_atom_fc1_activation_1_sf,
        s2_tma_tensor_fc1_activation_1_sf,
        s2_tma_atom_fc1_weight_sf,
        s2_tma_tensor_fc1_weight_sf,
        s2_tma_atom_fc1_output,
        s2_tma_tensor_fc1_output,
        s2_tma_atom_fc2_activation,
        s2_tma_tensor_fc2_activation,
        s2_tma_atom_fc2_weight,
        s2_tma_tensor_fc2_weight,
        s2_tma_atom_fc2_activation_sf,
        s2_tma_tensor_fc2_activation_sf,
        s2_tma_atom_fc2_weight_sf,
        s2_tma_tensor_fc2_weight_sf,
        s2_activation_gemm,
        s2_fc1_weight_gemm,
        s2_fc1_output_gemm,
        s2_activation_sf_gemm,
        s2_fc1_weight_sf_gemm,
        s2_fc1_output_sf_gemm,
        s2_fc2_weight_gemm,
        s2_fc2_output_gemm,
        s2_fc2_weight_sf_gemm,
        s2_fc1_output_sf_gemm_for_fc2_load,
        s2_topk_scores,
        s2_fc1_done_counter,
        s2_load_balance_counter,
        s2_offs,
        s2_expert_token_sizes,
        s2_cluster_layout_vmnk,
        s2_cluster_layout_sfb_vmnk,
        s2_fallback_cluster_layout_vmnk,
        s2_fallback_cluster_layout_sfb_vmnk,
        s2_a_smem_layout_staged,
        s2_b_smem_layout_staged,
        s2_sfa_smem_layout_staged,
        s2_sfb_smem_layout_staged,
        s2_d_smem_layout_staged,
        s2_c_smem_layout_staged,
        s2_tma_atom_c,
        s2_tma_tensor_c,
        s2_overflow_flag,
        s2_token_comm_args,
        s2_fc2_output_sf,
        s2_mega_peer_rank_ptr_mapper,
        s2_mega_local_rank,
        s2_mega_local_workspace,
        s2_mega_shared_workspace,
        s2_mega_activation,
        s2_mega_activation_sf,
        s2_mega_pre_reduced_activation,
        s2_mega_pre_reduced_activation_sf,
        s2_tma_atom_fc2_output,
        s2_fc2_tma_output,
        s2_tma_atom_weight_fallback,
        s2_tma_atom_fc1_weight_sf_fallback,
        s2_tma_atom_fc2_weight_fallback,
        s2_tma_atom_fc2_weight_sf_fallback,
        s2_weight_descriptor_workspace,
        s3_tiled_mma,
        s3_tiled_mma_sfb,
        s3_tma_atom_fc1_activation_1,
        s3_tma_tensor_fc1_activation_1,
        s3_tma_atom_weight,
        s3_tma_tensor_weight,
        s3_tma_atom_fc1_activation_1_sf,
        s3_tma_tensor_fc1_activation_1_sf,
        s3_tma_atom_fc1_weight_sf,
        s3_tma_tensor_fc1_weight_sf,
        s3_tma_atom_fc1_output,
        s3_tma_tensor_fc1_output,
        s3_tma_atom_fc2_activation,
        s3_tma_tensor_fc2_activation,
        s3_tma_atom_fc2_weight,
        s3_tma_tensor_fc2_weight,
        s3_tma_atom_fc2_activation_sf,
        s3_tma_tensor_fc2_activation_sf,
        s3_tma_atom_fc2_weight_sf,
        s3_tma_tensor_fc2_weight_sf,
        s3_activation_gemm,
        s3_fc1_weight_gemm,
        s3_fc1_output_gemm,
        s3_activation_sf_gemm,
        s3_fc1_weight_sf_gemm,
        s3_fc1_output_sf_gemm,
        s3_fc2_weight_gemm,
        s3_fc2_output_gemm,
        s3_fc2_weight_sf_gemm,
        s3_fc1_output_sf_gemm_for_fc2_load,
        s3_topk_scores,
        s3_fc1_done_counter,
        s3_load_balance_counter,
        s3_offs,
        s3_expert_token_sizes,
        s3_cluster_layout_vmnk,
        s3_cluster_layout_sfb_vmnk,
        s3_fallback_cluster_layout_vmnk,
        s3_fallback_cluster_layout_sfb_vmnk,
        s3_a_smem_layout_staged,
        s3_b_smem_layout_staged,
        s3_sfa_smem_layout_staged,
        s3_sfb_smem_layout_staged,
        s3_d_smem_layout_staged,
        s3_c_smem_layout_staged,
        s3_tma_atom_c,
        s3_tma_tensor_c,
        s3_overflow_flag,
        s3_token_comm_args,
        s3_fc2_output_sf,
        s3_mega_peer_rank_ptr_mapper,
        s3_mega_local_rank,
        s3_mega_local_workspace,
        s3_mega_shared_workspace,
        s3_mega_activation,
        s3_mega_activation_sf,
        s3_mega_pre_reduced_activation,
        s3_mega_pre_reduced_activation_sf,
        s3_tma_atom_fc2_output,
        s3_fc2_tma_output,
        s3_tma_atom_weight_fallback,
        s3_tma_atom_fc1_weight_sf_fallback,
        s3_tma_atom_fc2_weight_fallback,
        s3_tma_atom_fc2_weight_sf_fallback,
        s3_weight_descriptor_workspace,
        scq_src_data,
        scq_src_sf_u8,
        scq_sizes,
        scq_dst_data,
        scq_dst_sf_u8,
        scq_tma_atom,
        scq_tma_tensor,
        scq_tma_atom_st,
        scq_tma_tensor_st,
    ):
        """One CTA runs S1, S2 and S3 back to back over one SMEM / TMEM allocation."""
        stage_args = (
            dict(
                tiled_mma=s1_tiled_mma,
                tiled_mma_sfb=s1_tiled_mma_sfb,
                tma_atom_fc1_activation_1=s1_tma_atom_fc1_activation_1,
                tma_tensor_fc1_activation_1=s1_tma_tensor_fc1_activation_1,
                tma_atom_weight=s1_tma_atom_weight,
                tma_tensor_weight=s1_tma_tensor_weight,
                tma_atom_fc1_activation_1_sf=s1_tma_atom_fc1_activation_1_sf,
                tma_tensor_fc1_activation_1_sf=s1_tma_tensor_fc1_activation_1_sf,
                tma_atom_fc1_weight_sf=s1_tma_atom_fc1_weight_sf,
                tma_tensor_fc1_weight_sf=s1_tma_tensor_fc1_weight_sf,
                tma_atom_fc1_output=s1_tma_atom_fc1_output,
                tma_tensor_fc1_output=s1_tma_tensor_fc1_output,
                tma_atom_fc2_activation=s1_tma_atom_fc2_activation,
                tma_tensor_fc2_activation=s1_tma_tensor_fc2_activation,
                tma_atom_fc2_weight=s1_tma_atom_fc2_weight,
                tma_tensor_fc2_weight=s1_tma_tensor_fc2_weight,
                tma_atom_fc2_activation_sf=s1_tma_atom_fc2_activation_sf,
                tma_tensor_fc2_activation_sf=s1_tma_tensor_fc2_activation_sf,
                tma_atom_fc2_weight_sf=s1_tma_atom_fc2_weight_sf,
                tma_tensor_fc2_weight_sf=s1_tma_tensor_fc2_weight_sf,
                activation_gemm=s1_activation_gemm,
                fc1_weight_gemm=s1_fc1_weight_gemm,
                fc1_output_gemm=s1_fc1_output_gemm,
                activation_sf_gemm=s1_activation_sf_gemm,
                fc1_weight_sf_gemm=s1_fc1_weight_sf_gemm,
                fc1_output_sf_gemm=s1_fc1_output_sf_gemm,
                fc2_weight_gemm=s1_fc2_weight_gemm,
                fc2_output_gemm=s1_fc2_output_gemm,
                fc2_weight_sf_gemm=s1_fc2_weight_sf_gemm,
                fc1_output_sf_gemm_for_fc2_load=s1_fc1_output_sf_gemm_for_fc2_load,
                topk_scores=s1_topk_scores,
                fc1_done_counter=s1_fc1_done_counter,
                load_balance_counter=s1_load_balance_counter,
                offs=s1_offs,
                expert_token_sizes=s1_expert_token_sizes,
                cluster_layout_vmnk=s1_cluster_layout_vmnk,
                cluster_layout_sfb_vmnk=s1_cluster_layout_sfb_vmnk,
                fallback_cluster_layout_vmnk=s1_fallback_cluster_layout_vmnk,
                fallback_cluster_layout_sfb_vmnk=s1_fallback_cluster_layout_sfb_vmnk,
                a_smem_layout_staged=s1_a_smem_layout_staged,
                b_smem_layout_staged=s1_b_smem_layout_staged,
                sfa_smem_layout_staged=s1_sfa_smem_layout_staged,
                sfb_smem_layout_staged=s1_sfb_smem_layout_staged,
                d_smem_layout_staged=s1_d_smem_layout_staged,
                c_smem_layout_staged=s1_c_smem_layout_staged,
                tma_atom_c=s1_tma_atom_c,
                tma_tensor_c=s1_tma_tensor_c,
                overflow_flag=s1_overflow_flag,
                token_comm_args=s1_token_comm_args,
                fc2_output_sf=s1_fc2_output_sf,
                mega_peer_rank_ptr_mapper=s1_mega_peer_rank_ptr_mapper,
                mega_local_rank=s1_mega_local_rank,
                mega_local_workspace=s1_mega_local_workspace,
                mega_shared_workspace=s1_mega_shared_workspace,
                mega_activation=s1_mega_activation,
                mega_activation_sf=s1_mega_activation_sf,
                mega_pre_reduced_activation=s1_mega_pre_reduced_activation,
                mega_pre_reduced_activation_sf=s1_mega_pre_reduced_activation_sf,
                tma_atom_fc2_output=s1_tma_atom_fc2_output,
                fc2_tma_output=s1_fc2_tma_output,
                tma_atom_weight_fallback=s1_tma_atom_weight_fallback,
                tma_atom_fc1_weight_sf_fallback=s1_tma_atom_fc1_weight_sf_fallback,
                tma_atom_fc2_weight_fallback=s1_tma_atom_fc2_weight_fallback,
                tma_atom_fc2_weight_sf_fallback=s1_tma_atom_fc2_weight_sf_fallback,
                weight_descriptor_workspace=s1_weight_descriptor_workspace,
            ),
            dict(
                tiled_mma=s2_tiled_mma,
                tiled_mma_sfb=s2_tiled_mma_sfb,
                tma_atom_fc1_activation_1=s2_tma_atom_fc1_activation_1,
                tma_tensor_fc1_activation_1=s2_tma_tensor_fc1_activation_1,
                tma_atom_weight=s2_tma_atom_weight,
                tma_tensor_weight=s2_tma_tensor_weight,
                tma_atom_fc1_activation_1_sf=s2_tma_atom_fc1_activation_1_sf,
                tma_tensor_fc1_activation_1_sf=s2_tma_tensor_fc1_activation_1_sf,
                tma_atom_fc1_weight_sf=s2_tma_atom_fc1_weight_sf,
                tma_tensor_fc1_weight_sf=s2_tma_tensor_fc1_weight_sf,
                tma_atom_fc1_output=s2_tma_atom_fc1_output,
                tma_tensor_fc1_output=s2_tma_tensor_fc1_output,
                tma_atom_fc2_activation=s2_tma_atom_fc2_activation,
                tma_tensor_fc2_activation=s2_tma_tensor_fc2_activation,
                tma_atom_fc2_weight=s2_tma_atom_fc2_weight,
                tma_tensor_fc2_weight=s2_tma_tensor_fc2_weight,
                tma_atom_fc2_activation_sf=s2_tma_atom_fc2_activation_sf,
                tma_tensor_fc2_activation_sf=s2_tma_tensor_fc2_activation_sf,
                tma_atom_fc2_weight_sf=s2_tma_atom_fc2_weight_sf,
                tma_tensor_fc2_weight_sf=s2_tma_tensor_fc2_weight_sf,
                activation_gemm=s2_activation_gemm,
                fc1_weight_gemm=s2_fc1_weight_gemm,
                fc1_output_gemm=s2_fc1_output_gemm,
                activation_sf_gemm=s2_activation_sf_gemm,
                fc1_weight_sf_gemm=s2_fc1_weight_sf_gemm,
                fc1_output_sf_gemm=s2_fc1_output_sf_gemm,
                fc2_weight_gemm=s2_fc2_weight_gemm,
                fc2_output_gemm=s2_fc2_output_gemm,
                fc2_weight_sf_gemm=s2_fc2_weight_sf_gemm,
                fc1_output_sf_gemm_for_fc2_load=s2_fc1_output_sf_gemm_for_fc2_load,
                topk_scores=s2_topk_scores,
                fc1_done_counter=s2_fc1_done_counter,
                load_balance_counter=s2_load_balance_counter,
                offs=s2_offs,
                expert_token_sizes=s2_expert_token_sizes,
                cluster_layout_vmnk=s2_cluster_layout_vmnk,
                cluster_layout_sfb_vmnk=s2_cluster_layout_sfb_vmnk,
                fallback_cluster_layout_vmnk=s2_fallback_cluster_layout_vmnk,
                fallback_cluster_layout_sfb_vmnk=s2_fallback_cluster_layout_sfb_vmnk,
                a_smem_layout_staged=s2_a_smem_layout_staged,
                b_smem_layout_staged=s2_b_smem_layout_staged,
                sfa_smem_layout_staged=s2_sfa_smem_layout_staged,
                sfb_smem_layout_staged=s2_sfb_smem_layout_staged,
                d_smem_layout_staged=s2_d_smem_layout_staged,
                c_smem_layout_staged=s2_c_smem_layout_staged,
                tma_atom_c=s2_tma_atom_c,
                tma_tensor_c=s2_tma_tensor_c,
                overflow_flag=s2_overflow_flag,
                token_comm_args=s2_token_comm_args,
                fc2_output_sf=s2_fc2_output_sf,
                mega_peer_rank_ptr_mapper=s2_mega_peer_rank_ptr_mapper,
                mega_local_rank=s2_mega_local_rank,
                mega_local_workspace=s2_mega_local_workspace,
                mega_shared_workspace=s2_mega_shared_workspace,
                mega_activation=s2_mega_activation,
                mega_activation_sf=s2_mega_activation_sf,
                mega_pre_reduced_activation=s2_mega_pre_reduced_activation,
                mega_pre_reduced_activation_sf=s2_mega_pre_reduced_activation_sf,
                tma_atom_fc2_output=s2_tma_atom_fc2_output,
                fc2_tma_output=s2_fc2_tma_output,
                tma_atom_weight_fallback=s2_tma_atom_weight_fallback,
                tma_atom_fc1_weight_sf_fallback=s2_tma_atom_fc1_weight_sf_fallback,
                tma_atom_fc2_weight_fallback=s2_tma_atom_fc2_weight_fallback,
                tma_atom_fc2_weight_sf_fallback=s2_tma_atom_fc2_weight_sf_fallback,
                weight_descriptor_workspace=s2_weight_descriptor_workspace,
            ),
            dict(
                tiled_mma=s3_tiled_mma,
                tiled_mma_sfb=s3_tiled_mma_sfb,
                tma_atom_fc1_activation_1=s3_tma_atom_fc1_activation_1,
                tma_tensor_fc1_activation_1=s3_tma_tensor_fc1_activation_1,
                tma_atom_weight=s3_tma_atom_weight,
                tma_tensor_weight=s3_tma_tensor_weight,
                tma_atom_fc1_activation_1_sf=s3_tma_atom_fc1_activation_1_sf,
                tma_tensor_fc1_activation_1_sf=s3_tma_tensor_fc1_activation_1_sf,
                tma_atom_fc1_weight_sf=s3_tma_atom_fc1_weight_sf,
                tma_tensor_fc1_weight_sf=s3_tma_tensor_fc1_weight_sf,
                tma_atom_fc1_output=s3_tma_atom_fc1_output,
                tma_tensor_fc1_output=s3_tma_tensor_fc1_output,
                tma_atom_fc2_activation=s3_tma_atom_fc2_activation,
                tma_tensor_fc2_activation=s3_tma_tensor_fc2_activation,
                tma_atom_fc2_weight=s3_tma_atom_fc2_weight,
                tma_tensor_fc2_weight=s3_tma_tensor_fc2_weight,
                tma_atom_fc2_activation_sf=s3_tma_atom_fc2_activation_sf,
                tma_tensor_fc2_activation_sf=s3_tma_tensor_fc2_activation_sf,
                tma_atom_fc2_weight_sf=s3_tma_atom_fc2_weight_sf,
                tma_tensor_fc2_weight_sf=s3_tma_tensor_fc2_weight_sf,
                activation_gemm=s3_activation_gemm,
                fc1_weight_gemm=s3_fc1_weight_gemm,
                fc1_output_gemm=s3_fc1_output_gemm,
                activation_sf_gemm=s3_activation_sf_gemm,
                fc1_weight_sf_gemm=s3_fc1_weight_sf_gemm,
                fc1_output_sf_gemm=s3_fc1_output_sf_gemm,
                fc2_weight_gemm=s3_fc2_weight_gemm,
                fc2_output_gemm=s3_fc2_output_gemm,
                fc2_weight_sf_gemm=s3_fc2_weight_sf_gemm,
                fc1_output_sf_gemm_for_fc2_load=s3_fc1_output_sf_gemm_for_fc2_load,
                topk_scores=s3_topk_scores,
                fc1_done_counter=s3_fc1_done_counter,
                load_balance_counter=s3_load_balance_counter,
                offs=s3_offs,
                expert_token_sizes=s3_expert_token_sizes,
                cluster_layout_vmnk=s3_cluster_layout_vmnk,
                cluster_layout_sfb_vmnk=s3_cluster_layout_sfb_vmnk,
                fallback_cluster_layout_vmnk=s3_fallback_cluster_layout_vmnk,
                fallback_cluster_layout_sfb_vmnk=s3_fallback_cluster_layout_sfb_vmnk,
                a_smem_layout_staged=s3_a_smem_layout_staged,
                b_smem_layout_staged=s3_b_smem_layout_staged,
                sfa_smem_layout_staged=s3_sfa_smem_layout_staged,
                sfb_smem_layout_staged=s3_sfb_smem_layout_staged,
                d_smem_layout_staged=s3_d_smem_layout_staged,
                c_smem_layout_staged=s3_c_smem_layout_staged,
                tma_atom_c=s3_tma_atom_c,
                tma_tensor_c=s3_tma_tensor_c,
                overflow_flag=s3_overflow_flag,
                token_comm_args=s3_token_comm_args,
                fc2_output_sf=s3_fc2_output_sf,
                mega_peer_rank_ptr_mapper=s3_mega_peer_rank_ptr_mapper,
                mega_local_rank=s3_mega_local_rank,
                mega_local_workspace=s3_mega_local_workspace,
                mega_shared_workspace=s3_mega_shared_workspace,
                mega_activation=s3_mega_activation,
                mega_activation_sf=s3_mega_activation_sf,
                mega_pre_reduced_activation=s3_mega_pre_reduced_activation,
                mega_pre_reduced_activation_sf=s3_mega_pre_reduced_activation_sf,
                tma_atom_fc2_output=s3_tma_atom_fc2_output,
                fc2_tma_output=s3_fc2_tma_output,
                tma_atom_weight_fallback=s3_tma_atom_weight_fallback,
                tma_atom_fc1_weight_sf_fallback=s3_tma_atom_fc1_weight_sf_fallback,
                tma_atom_fc2_weight_fallback=s3_tma_atom_fc2_weight_fallback,
                tma_atom_fc2_weight_sf_fallback=s3_tma_atom_fc2_weight_sf_fallback,
                weight_descriptor_workspace=s3_weight_descriptor_workspace,
            ),
        )
        self._run_all_stages(
            stage_args,
            (scq_src_data, scq_src_sf_u8, scq_sizes, scq_dst_data, scq_dst_sf_u8,
             scq_tma_atom, scq_tma_tensor, scq_tma_atom_st, scq_tma_tensor_st),
        )

    def _bind_trace_workspace(self, local_workspace) -> None:
        # Plain Python (kept out of the kernel body so the DSL does not stage the loop).
        for k in self.stages:
            k._cta_sp_local_workspace = local_workspace

    @cute.jit
    def _run_all_stages(self, stage_args, scq=None) -> None:
        s1, s2, s3 = self.stages
        smem = utils.SmemAllocator()

        @cute.struct
        class CtaSpStorage:
            s1_a_mbar: cute.struct.MemRange[cutlass.Int64, s1.num_a_stage * 2]
            s1_b_mbar: cute.struct.MemRange[cutlass.Int64, s1.num_b_stage * 2]
            s1_acc_mbar: cute.struct.MemRange[cutlass.Int64, s1.num_acc_pipeline_stages * 2]
            s2_a_mbar: cute.struct.MemRange[cutlass.Int64, s2.num_a_stage * 2]
            s2_b_mbar: cute.struct.MemRange[cutlass.Int64, s2.num_b_stage * 2]
            s2_acc_mbar: cute.struct.MemRange[cutlass.Int64, s2.num_acc_pipeline_stages * 2]
            s3_a_mbar: cute.struct.MemRange[cutlass.Int64, s3.num_a_stage * 2]
            s3_b_mbar: cute.struct.MemRange[cutlass.Int64, s3.num_b_stage * 2]
            s3_acc_mbar: cute.struct.MemRange[cutlass.Int64, s3.num_acc_pipeline_stages * 2]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            scq_mbar_full: cute.struct.MemRange[cutlass.Int64, 4]
            scq_mbar_empty: cute.struct.MemRange[cutlass.Int64, 4]
            epi_scratch: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, max(k.epilogue.scratch_bytes for k in self.stages)],
                max(k.epilogue.scratch_alignment for k in self.stages),
            ]

        storage = smem.allocate(CtaSpStorage)
        lw = stage_args[0]["mega_local_workspace"]
        if cutlass.const_expr(s1.cta_sp_trace):
            self._bind_trace_workspace(lw)
            s1.cta_sp_trace_stamp(lw, 0)
        sched_base = smem.allocate(max(k._sched_smem_bytes for k in self.stages), 128)
        tc_owner = max(self.stages, key=lambda k: k._token_comm_smem_bytes)
        tc_storage_class = tc_owner.token_comm_extra_smem_storage_class()
        # With dedicated comm CTAs the GEMM CTAs carry no token_comm SMEM.
        token_comm_storage = smem.allocate(tc_storage_class) if tc_storage_class is not None else None
        # Layouts come from the kernel arguments: the stages' host-side attributes live in the
        # host function's IR region and cannot be used inside the kernel.
        pairs = tuple(zip(self.stages, stage_args))
        a_ring_bytes = max(_bytes_of(k.a_dtype, a["a_smem_layout_staged"].outer) for k, a in pairs)
        b_ring_bytes = max(_bytes_of(k.b_dtype, a["b_smem_layout_staged"].outer) for k, a in pairs)
        sfa_ring_bytes = max(_bytes_of(k.sf_dtype, a["sfa_smem_layout_staged"]) for k, a in pairs)
        sfb_ring_bytes = max(_bytes_of(k.sf_dtype, a["sfb_smem_layout_staged"]) for k, a in pairs)
        # 1024-aligned: the in-kernel shared col-quant reuses the rings from here after S3.
        a_base = smem.allocate(a_ring_bytes, 1024)
        b_base = smem.allocate(b_ring_bytes, 128)
        sfa_base = smem.allocate(sfa_ring_bytes, 128)
        sfb_base = smem.allocate(sfb_ring_bytes, 128)
        # Comm CTAs lay their workspace over the allocation from its first field; the A/B rings
        # alone (which they never touch) must already cover it.
        ring_bytes = a_ring_bytes + b_ring_bytes + sfa_ring_bytes + sfb_ring_bytes
        if cutlass.const_expr(s2._comm_smem_workspace.total_bytes > ring_bytes):
            raise ValueError(
                f"comm-CTA SMEM ({s2._comm_smem_workspace.total_bytes} B) exceeds the CTA-Sp A/B rings "
                f"({ring_bytes} B); lower comm_stage_depths."
            )

        if cutlass.const_expr(scq is not None and scq[5] is not None):
            ring_total = a_ring_bytes + b_ring_bytes + sfa_ring_bytes + sfb_ring_bytes
            if cutlass.const_expr(s3.shared_col_quant.smem_bytes > ring_total):
                raise ValueError(
                    f"in-kernel shared col-quant needs {s3.shared_col_quant.smem_bytes} B of SMEM, "
                    f"the CTA-Sp rings hold {ring_total} B."
                )
            s3._inkernel_scq = dict(
                src=scq[0], src_sf=scq[1], sizes=scq[2], dst=scq[3], dst_sf=scq[4], tma_atom=scq[5],
                tma_tensor=scq[6], tma_atom_st=scq[7], tma_tensor_st=scq[8],
                mbar_full=storage.scq_mbar_full.data_ptr(), mbar_empty=storage.scq_mbar_empty.data_ptr(),
                smem_base=a_base,
            )
        use_2cta_instrs = s2.use_2cta_instrs
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=s2.tmem_alloc_sync_bar_id,
                num_threads=32 * len((s2.mma_warp_id, *s2.epilogue_warp_id)),
            ),
            allocator_warp_id=s2.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
            arch=s2.arch,
        )
        common = dict(
            smem=smem,
            storage=storage,
            preallocated_sched_smem_base=sched_base,
            preallocated_token_comm_storage=token_comm_storage,
            preallocated_epi_scratch_ptr=storage.epi_scratch.data_ptr(),
            preallocated_tmem=tmem,
        )
        self._run_one_stage(
            s1, stage_args[0], a_base, b_base, sfa_base, sfb_base,
            storage.s1_a_mbar.data_ptr(), storage.s1_b_mbar.data_ptr(), storage.s1_acc_mbar.data_ptr(),
            allocate_tmem=True, free_tmem=False, **common,
        )
        if cutlass.const_expr(s1.cta_sp_trace):
            self._stamp_all_warps(lw, 8)
        # From S2 on, comm CTAs and GEMM CTAs take separate paths that meet only at the kernel end.
        # If the comm CTAs' mainloop (S2) rejoined the GEMM CTAs' code before S3, compiler could no
        # longer prove S3's warps converged and would move its TMA / MMA loop state off the
        # uniform datapath.
        _, _, cluster_idx = cute.arch.block_idx()
        if s2._is_dispatch_cta(cluster_idx):
            self._run_s2_s3(stage_args, a_base, b_base, sfa_base, sfb_base, common, "comm")
        else:
            self._run_s2_s3(stage_args, a_base, b_base, sfa_base, sfb_base, common, "gemm")

    @cute.jit
    def _run_s2_s3(self, stage_args, a_base, b_base, sfa_base, sfb_base, common, cta_path) -> None:
        """S2 and S3 for one CTA kind (``cta_path``: ``"comm"`` or ``"gemm"``)."""
        s1, s2, s3 = self.stages
        storage = common["storage"]
        lw = stage_args[0]["mega_local_workspace"]
        self._run_one_stage(
            s2, stage_args[1], a_base, b_base, sfa_base, sfb_base,
            storage.s2_a_mbar.data_ptr(), storage.s2_b_mbar.data_ptr(), storage.s2_acc_mbar.data_ptr(),
            allocate_tmem=False, free_tmem=False, cta_path=cta_path, **common,
        )
        if cutlass.const_expr(s1.cta_sp_trace):
            self._stamp_all_warps(lw, 24)
        self._run_one_stage(
            s3, stage_args[2], a_base, b_base, sfa_base, sfb_base,
            storage.s3_a_mbar.data_ptr(), storage.s3_b_mbar.data_ptr(), storage.s3_acc_mbar.data_ptr(),
            allocate_tmem=False, free_tmem=True, cta_path=cta_path, **common,
        )
        if cutlass.const_expr(s1.cta_sp_trace):
            self._stamp_all_warps(lw, 40)

    @cute.jit
    def _stamp_all_warps(self, local_workspace, base_slot: int) -> None:
        """Lane 0 of every warp stamps slot ``base_slot + warp``."""
        s1 = self.stages[0]
        for w in cutlass.range_constexpr(s1.threads_per_cta // 32):
            s1.cta_sp_trace_stamp(local_workspace, base_slot + w, w * 32)

    @cute.jit
    def _run_one_stage(
        self, stage, args, a_base, b_base, sfa_base, sfb_base, a_mbar, b_mbar, acc_mbar,
        *, smem, storage, allocate_tmem, free_tmem, **common,
    ) -> None:
        a_layout = args["a_smem_layout_staged"]
        b_layout = args["b_smem_layout_staged"]
        stage._run_stage(
            args,
            smem=smem,
            storage=storage,
            preallocated_sA=cute.make_tensor(
                cute.recast_ptr(a_base, a_layout.inner, dtype=stage.a_dtype), a_layout.outer
            ),
            preallocated_sB=cute.make_tensor(
                cute.recast_ptr(b_base, b_layout.inner, dtype=stage.b_dtype), b_layout.outer
            ),
            preallocated_sSFA=cute.make_tensor(
                cute.recast_ptr(sfa_base, dtype=stage.sf_dtype), args["sfa_smem_layout_staged"]
            ),
            preallocated_sSFB=cute.make_tensor(
                cute.recast_ptr(sfb_base, dtype=stage.sf_dtype), args["sfb_smem_layout_staged"]
            ),
            preallocated_a_mbar_ptr=a_mbar,
            preallocated_b_mbar_ptr=b_mbar,
            preallocated_acc_mbar_ptr=acc_mbar,
            allocate_tmem=allocate_tmem,
            free_tmem=free_tmem,
            **common,
        )


__all__ = ["Sm107MegaSharedMoEMxfp8GluCtaSpKernel"]
