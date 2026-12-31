# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Mainloop component for the BF16 swap-AB FC12 kernel."""

from typing import ClassVar, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import Boolean, Int32

from ......api import ImplDesc, KernelComponent, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ......helpers.cute_py_helpers import Tcgen05MmaInstruction, make_smem_layouts
from ......helpers.dsl_helpers import spin_wait, tma_multicast_mask
from ......helpers.iket_compat import iket
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.utils import ceil_div
from .....schedulers.base import SchedulerConsumer
from .....schedulers.fc12_mapping import BlockPhase
from ....custom_mix_cga_helpers import (
    PipelineTmaUmmaMixedCga,
    TmaAtomOrPair,
    bind_executable_tma_load_fields,
    make_executable_tma_atom,
)
from . import dynamic_mainloop
from .swap_ab_fc12_bf16_extension import SwapAbFc12Bf16Extension


@cute.jit
def _make_executable_tma_atom_for_cluster(atom_or_pair: TmaAtomOrPair, is_fallback_cluster: Boolean) -> cute.CopyAtom:
    """CuTeDSL < 4.7 WAR: materialize exec atoms inside the selecting scf.if branches."""
    if cutlass.const_expr(isinstance(atom_or_pair, tuple)):
        executable_atom = make_executable_tma_atom(atom_or_pair[0])
        if is_fallback_cluster:
            executable_atom = make_executable_tma_atom(atom_or_pair[1])
        else:
            executable_atom = make_executable_tma_atom(atom_or_pair[0])
        return executable_atom
    return make_executable_tma_atom(atom_or_pair)


class SwapAbFc12Bf16Mainloop(KernelComponent):
    """Own all load, MMA, pipeline, SMEM, and TMEM mainloop state."""

    ab_pipeline_mbarriers_region: ClassVar[str] = "blackwell.swap_ab_fc12.mainloop.ab_pipeline_mbarriers"
    token_pipeline_mbarriers_region: ClassVar[str] = "blackwell.swap_ab_fc12.mainloop.token_pipeline_mbarriers"
    a_smem_tensor_region: ClassVar[str] = "blackwell.swap_ab_fc12.mainloop.a_smem_tensor"
    b_smem_tensor_region: ClassVar[str] = "blackwell.swap_ab_fc12.mainloop.b_smem_tensor"
    acc_pipeline_mbarriers_region: ClassVar[str] = "blackwell.swap_ab_fc12.mainloop.acc_pipeline_mbarriers"
    tmem_holding_buffer_region: ClassVar[str] = "blackwell.swap_ab_fc12.mainloop.tmem_holding_buffer"
    tmem_deallocation_mbarrier_region: ClassVar[str] = (
        "blackwell.swap_ab_fc12.mainloop.tmem_deallocation_mbarrier"
    )
    tmem_allocation_barrier_id: ClassVar[int] = 2
    instruction_k: ClassVar[int] = 16

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "a_major_mode": OperandMajorMode,
            "b_major_mode": OperandMajorMode,
            "hidden_size": StaticOrRuntimeIntegerType,
            "intermediate_gateup_size": StaticOrRuntimeIntegerType,
            "gate_up_interleave": OptionalRequirement(int),
            "shared_expert": OptionalRequirement(bool),
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "mma_tiler_mnk": tuple,
            "cluster_shape_mn": tuple,
            "fallback_cluster_shape_mn": OptionalRequirement(Optional[tuple]),
            "use_2cta_instrs": bool,
            "architecture": OptionalRequirement(str),
            "mainloop_smem_budget_bytes": int,
            "num_accumulator_consumer_warps_per_cta": int,
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc, *, fc1_projections: int = 2) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.a_dtype = cutlass.BFloat16
        self.b_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        self.a_major_mode = problem_desc["a_major_mode"]
        self.b_major_mode = problem_desc["b_major_mode"]
        self.hidden_size = problem_desc["hidden_size"]
        self.intermediate_gateup_size = problem_desc["intermediate_gateup_size"]
        self.gate_up_interleave = problem_desc.get("gate_up_interleave", 16)
        self.fc1_projections = fc1_projections
        self.shared_expert = bool(problem_desc.get("shared_expert", False))
        self.mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        self.cluster_shape_mn = impl_desc["cluster_shape_mn"]
        self.fallback_cluster_shape_mn = impl_desc.get("fallback_cluster_shape_mn")
        self.use_2cta_instrs = impl_desc["use_2cta_instrs"]
        self.mainloop_smem_budget_bytes = impl_desc["mainloop_smem_budget_bytes"]
        self.num_accumulator_consumer_warps_per_cta = impl_desc["num_accumulator_consumer_warps_per_cta"]

        self._validate_configuration()
        self.architecture = impl_desc.get("architecture", "sm_100")
        self.mma_cta_count = 2 if self.use_2cta_instrs else 1
        self.cta_tile_m = self.mma_tiler_mnk[0] // self.mma_cta_count
        self.cta_tile_n = self.mma_tiler_mnk[1]
        self.mma_tile_k = self.mma_tiler_mnk[2]
        tmem_plan = impl_desc["tmem_plan"]
        self.num_tmem_alloc_cols = tmem_plan.allocation_columns
        self.num_accumulator_stages = tmem_plan.accumulator_stage_count
        self.num_accumulator_pipeline_stages = tmem_plan.accumulator_pipeline_stages
        self.num_accumulator_tmem_cols = tmem_plan.accumulator_columns
        self.accumulator_shape = (self.cta_tile_m, self.cta_tile_n, tmem_plan.accumulator_stage_count)
        self.accumulator_stride = (1 << 16, 1, tmem_plan.accumulator_stage_stride_columns)
        if self.gate_up_interleave == 0 and self.num_accumulator_pipeline_stages < 2:
            raise ValueError(
                "gate_up_interleave 0 (gate and up stored apart) holds two accumulator stages per FC1 work tile, "
                f"got {self.num_accumulator_pipeline_stages}."
            )

        self.mma_instruction = Tcgen05MmaInstruction(
            a_type=self.a_dtype,
            b_type=self.b_dtype,
            acc_type=self.acc_dtype,
            instruction_mnk=(self.mma_tiler_mnk[0], self.mma_tiler_mnk[1], self.instruction_k),
            participates=self.mma_cta_count,
        )
        self.cluster_layout_shape_vmnk = (
            (self.mma_cta_count,),
            self.cluster_shape_mn[0] // self.mma_cta_count,
            self.cluster_shape_mn[1],
            1,
        )
        self.resolved_fallback_cluster_shape_mn = (
            self.cluster_shape_mn if self.fallback_cluster_shape_mn is None else self.fallback_cluster_shape_mn
        )
        self.fallback_cluster_layout_shape_vmnk = (
            (self.mma_cta_count,),
            self.resolved_fallback_cluster_shape_mn[0] // self.mma_cta_count,
            self.resolved_fallback_cluster_shape_mn[1],
            1,
        )
        self.is_mixed_cga = self.resolved_fallback_cluster_shape_mn != self.cluster_shape_mn
        self.num_mcast_ctas_a = self.cluster_layout_shape_vmnk[2]
        self.num_mcast_ctas_b = self.cluster_layout_shape_vmnk[1]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self._select_ab_stage_plan()
        self.num_tma_load_bytes = self.ab_stage_tma_bytes * self.mma_cta_count
        # A split pipeline has one producer, which expects exactly the bytes it issues.
        self.weight_pipeline_tx_count = self.a_stage_tma_bytes * self.mma_cta_count
        self.token_pipeline_tx_count = self.b_stage_tma_bytes * self.mma_cta_count

    def _validate_configuration(self) -> None:
        if self.fc1_projections == 1 and self.shared_expert:
            raise ValueError("Pointwise BF16 activation does not support shared_expert fusion.")
        if self.a_major_mode != OperandMajorMode.K or self.b_major_mode != OperandMajorMode.K:
            raise ValueError(
                "The dynamic BF16 MMA descriptor currently supports only K-major A and B operands; "
                f"got {self.a_major_mode} and {self.b_major_mode}."
            )
        if len(self.mma_tiler_mnk) != 3:
            raise ValueError("mma_tiler_mnk must contain three dimensions.")
        if len(self.cluster_shape_mn) != 2:
            raise ValueError("cluster_shape_mn must contain two dimensions.")
        if any(dimension <= 0 for dimension in self.mma_tiler_mnk):
            raise ValueError("mma_tiler_mnk dimensions must be positive.")
        if any(dimension <= 0 for dimension in self.cluster_shape_mn):
            raise ValueError("cluster_shape_mn dimensions must be positive.")
        if self.mma_tiler_mnk[1] not in (64, 128, 256):
            raise ValueError(f"The component supports mma_tiler N in (64, 128, 256); got {self.mma_tiler_mnk[1]}.")
        if self.mma_tiler_mnk[2] % self.instruction_k != 0:
            raise ValueError(f"mma_tiler K must be a multiple of {self.instruction_k}, got {self.mma_tiler_mnk[2]}.")
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        expected_mma_m = 256 if self.use_2cta_instrs else 128
        if self.mma_tiler_mnk[0] != expected_mma_m:
            raise ValueError(f"mma_tiler M must be {expected_mma_m}, got {self.mma_tiler_mnk[0]}.")
        if self.cluster_shape_mn[0] % mma_cta_count != 0:
            raise ValueError("cluster M must be divisible by the MMA CTA count.")
        if self.fallback_cluster_shape_mn is not None:
            if len(self.fallback_cluster_shape_mn) != 2:
                raise ValueError("fallback_cluster_shape_mn must contain two dimensions.")
            if not all(
                isinstance(dimension, int) and not isinstance(dimension, bool)
                for dimension in self.fallback_cluster_shape_mn
            ):
                raise TypeError("fallback_cluster_shape_mn dimensions must be Python integers.")
            if any(dimension <= 0 for dimension in self.fallback_cluster_shape_mn):
                raise ValueError("fallback_cluster_shape_mn dimensions must be positive.")
            if self.fallback_cluster_shape_mn[0] % mma_cta_count != 0:
                raise ValueError("fallback cluster M must be divisible by the MMA CTA count.")
            if any(
                preferred_dimension % fallback_dimension != 0
                for preferred_dimension, fallback_dimension in zip(
                    self.cluster_shape_mn, self.fallback_cluster_shape_mn
                )
            ):
                raise ValueError("Preferred cluster dimensions must be divisible by fallback dimensions.")
        if self.mainloop_smem_budget_bytes <= 0:
            raise ValueError("mainloop_smem_budget_bytes must be positive.")
        if self.num_accumulator_consumer_warps_per_cta <= 0:
            raise ValueError("num_accumulator_consumer_warps_per_cta must be positive.")
        if isinstance(self.hidden_size, int) and self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if isinstance(self.intermediate_gateup_size, int):
            if self.intermediate_gateup_size <= 0:
                raise ValueError("intermediate_gateup_size must be positive.")
            if self.intermediate_gateup_size % self.fc1_projections != 0:
                raise ValueError("intermediate_gateup_size must be divisible by the number of FC1 projections.")

    def register_smem_regions(self, smem_workspace: SmemWorkspace) -> None:
        """Register the selected mainloop SMEM plan."""
        smem_workspace.register_mbarrier(self.ab_pipeline_mbarriers_region, self.num_ab_pipeline_stages * 2)
        if self.gate_up_interleave == 0:
            smem_workspace.register_mbarrier(self.token_pipeline_mbarriers_region, self.num_token_pipeline_stages * 2)
        smem_workspace.register_tensor(
            self.a_smem_tensor_region,
            self.a_smem_region.dtype,
            self.a_smem_region.shape,
            stride=self.a_smem_region.stride,
            swizzle=self.a_smem_region.swizzle,
            byte_alignment=self.a_smem_region.byte_alignment,
        )
        smem_workspace.register_tensor(
            self.b_smem_tensor_region,
            self.b_smem_region.dtype,
            self.b_smem_region.shape,
            stride=self.b_smem_region.stride,
            swizzle=self.b_smem_region.swizzle,
            byte_alignment=self.b_smem_region.byte_alignment,
        )
        smem_workspace.register_mbarrier(self.acc_pipeline_mbarriers_region, self.num_accumulator_pipeline_stages * 2)
        smem_workspace.register_mbarrier(self.tmem_deallocation_mbarrier_region, 1)
        smem_workspace.register_tensor(self.tmem_holding_buffer_region, cutlass.Int32, (1,), byte_alignment=8)

    def _select_ab_stage_plan(self) -> None:
        stage_one_regions = make_smem_layouts(
            self.mma_instruction, self.mma_tiler_mnk, 1, (self.a_major_mode, self.b_major_mode), self.architecture
        )
        a_region, b_region = stage_one_regions

        self.ab_stage_payload_bytes = sum(region.nbytes for region in stage_one_regions)
        self.ab_stage_tma_bytes = a_region.nbytes + b_region.nbytes
        self.a_stage_tma_bytes = a_region.nbytes
        self.b_stage_tma_bytes = b_region.nbytes
        mbarrier_bytes = int(cutlass.Int64.width) // 8
        ab_stage_cost_bytes = self.ab_stage_payload_bytes + 2 * mbarrier_bytes
        if self.gate_up_interleave == 0:
            # Split pipelines: the weight stage and the token stage have a full and an empty barrier each.
            ab_stage_cost_bytes += 2 * mbarrier_bytes
        plan_tail_bytes = (2 * self.num_accumulator_pipeline_stages + 2) * mbarrier_bytes
        self.num_ab_pipeline_stages = (self.mainloop_smem_budget_bytes - plan_tail_bytes) // ab_stage_cost_bytes
        if self.num_ab_pipeline_stages < 1:
            raise ValueError(
                "One AB pipeline stage needs "
                f"{ab_stage_cost_bytes + plan_tail_bytes} bytes, exceeding the "
                f"{self.mainloop_smem_budget_bytes}-byte mainloop budget."
            )
        # Token stage count.  num_ab_pipeline_stages is the weight stage count; the two differ only on the split
        # pipelines, where an FC1 K step takes two weight stages for one token stage: the SMEM that whole
        # weight + token stages leave over goes to weight stages alone.
        self.num_token_pipeline_stages = self.num_ab_pipeline_stages
        if self.gate_up_interleave == 0:
            left_over_bytes = (
                self.mainloop_smem_budget_bytes - plan_tail_bytes - self.num_ab_pipeline_stages * ab_stage_cost_bytes
            )
            self.num_ab_pipeline_stages += left_over_bytes // (a_region.nbytes + 2 * mbarrier_bytes)
        (self.a_smem_region, self.b_smem_region) = make_smem_layouts(
            self.mma_instruction,
            self.mma_tiler_mnk,
            self.num_ab_pipeline_stages,
            (self.a_major_mode, self.b_major_mode),
            self.architecture,
        )
        if self.num_token_pipeline_stages != self.num_ab_pipeline_stages:
            (_, self.b_smem_region) = make_smem_layouts(
                self.mma_instruction,
                self.mma_tiler_mnk,
                self.num_token_pipeline_stages,
                (self.a_major_mode, self.b_major_mode),
                self.architecture,
            )
        self.selected_smem_bytes = sum(region.nbytes for region in (self.a_smem_region, self.b_smem_region))

    def materialize_codegen_members(self) -> None:
        """Materialize IR-backed MMA and layout objects from the host plan."""
        cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            cta_group,
            self.mma_tiler_mnk[:2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.fallback_cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.resolved_fallback_cluster_shape_mn, 1)), (self.tiled_mma.thr_id.shape,)
        )
        if self.cluster_layout_vmnk.shape != self.cluster_layout_shape_vmnk:
            raise ValueError(
                f"Main cluster layout mismatch: Python {self.cluster_layout_shape_vmnk}, "
                f"CuTe {self.cluster_layout_vmnk.shape}."
            )
        if self.fallback_cluster_layout_vmnk.shape != self.fallback_cluster_layout_shape_vmnk:
            raise ValueError(
                f"Fallback cluster layout mismatch: Python {self.fallback_cluster_layout_shape_vmnk}, "
                f"CuTe {self.fallback_cluster_layout_vmnk.shape}."
            )

        a_composed_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler_mnk, self.a_dtype, self.num_ab_pipeline_stages
        )
        b_composed_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler_mnk, self.b_dtype, self.num_token_pipeline_stages
        )
        self.a_smem_composed_layout_staged = a_composed_layout
        self.b_smem_composed_layout_staged = b_composed_layout
        self.a_smem_layout_staged = a_composed_layout.outer
        self.b_smem_layout_staged = b_composed_layout.outer
        for tensor_name, materialized_layout, planned_region in (
            ("A", self.a_smem_layout_staged, self.a_smem_region),
            ("B", self.b_smem_layout_staged, self.b_smem_region),
        ):
            if materialized_layout.shape != planned_region.shape:
                raise ValueError(
                    f"{tensor_name} SMEM plan mismatch: Python "
                    f"{planned_region.shape}:{planned_region.stride}, CuTe "
                    f"{materialized_layout.shape}:{materialized_layout.stride}."
                )

    def prepare_tma_load_params(
        self,
        *,
        fc1_a: cute.Tensor,
        fc1_b: cute.Tensor,
        fc2_a: cute.Tensor,
        fc2_b: cute.Tensor,
    ) -> Tuple:
        """Return TMA tensor/atom pairs ordered for run_tma_a then run_tma_b."""
        a_stage_layout = cute.slice_(self.a_smem_composed_layout_staged, (None, None, None, 0))
        b_stage_layout = cute.slice_(self.b_smem_composed_layout_staged, (None, None, None, 0))

        a_operation = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, self.tiled_mma.thr_id)
        b_operation = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, self.tiled_mma.thr_id)

        def make_tma_maybe_pair(
            make_atom,
            operation,
            gmem_tensor,
            smem_layout,
            mma_tiler,
            tiled_mma,
            preferred_cluster_layout,
            fallback_cluster_layout,
        ):
            """Build distinct preferred/fallback descriptors for mixed-CGA multicast."""
            preferred_atom, preferred_tensor = make_atom(
                operation,
                gmem_tensor,
                smem_layout,
                mma_tiler,
                tiled_mma,
                preferred_cluster_layout.shape,
            )
            if self.is_mixed_cga:
                fallback_atom, _ = make_atom(
                    operation,
                    gmem_tensor,
                    smem_layout,
                    mma_tiler,
                    tiled_mma,
                    fallback_cluster_layout.shape,
                )
                return preferred_tensor, (preferred_atom, fallback_atom)
            return preferred_tensor, preferred_atom

        fc1_a_atom, fc1_a_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            a_operation,
            fc1_a,
            a_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        fc1_b_tensor, fc1_b_atom_or_pair = make_tma_maybe_pair(
            cute.nvgpu.make_tiled_tma_atom_B,
            b_operation,
            fc1_b,
            b_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk,
            self.fallback_cluster_layout_vmnk,
        )
        fc2_a_atom, fc2_a_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            a_operation,
            fc2_a,
            a_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        fc2_b_tensor, fc2_b_atom_or_pair = make_tma_maybe_pair(
            cute.nvgpu.make_tiled_tma_atom_B,
            b_operation,
            fc2_b,
            b_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk,
            self.fallback_cluster_layout_vmnk,
        )
        return (
            fc1_a_tensor,
            fc1_a_atom,
            fc2_a_tensor,
            fc2_a_atom,
            fc1_b_tensor,
            fc1_b_atom_or_pair,
            fc2_b_tensor,
            fc2_b_atom_or_pair,
        )

    @cute.jit
    def assign_device_members(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        cta_coord_in_cluster: cute.Coord,
        is_fallback_cluster: Boolean,
        hidden_size,
        intermediate_gateup_size,
    ) -> None:
        """Root device-side SMEM tensors and CTA coordinates."""
        self.a_smem_tensor = smem_workspace.tensor(self.a_smem_tensor_region, smem_base)
        self.b_smem_tensor = smem_workspace.tensor(self.b_smem_tensor_region, smem_base)
        self.cta_coord_in_cluster = cta_coord_in_cluster
        self.is_fallback_cluster = is_fallback_cluster
        self.is_preferred_cluster = is_fallback_cluster == Boolean(False)
        self.mma_cta_index = cta_coord_in_cluster[0] % self.mma_cta_count
        self.is_leader_cta = self.mma_cta_index == 0
        self.main_vmnk_coord = (
            self.mma_cta_index,
            cta_coord_in_cluster[0] // self.mma_cta_count,
            cta_coord_in_cluster[1],
            cta_coord_in_cluster[2],
        )
        bound_hidden_size = self.hidden_size if isinstance(self.hidden_size, int) else hidden_size
        bound_intermediate_gateup_size = (
            self.intermediate_gateup_size
            if isinstance(self.intermediate_gateup_size, int)
            else intermediate_gateup_size
        )
        self.fc1_k_tile_count = ceil_div(bound_hidden_size, self.mma_tile_k)
        fc2_k = bound_intermediate_gateup_size // self.fc1_projections
        self.fc2_k_tile_count = ceil_div(fc2_k, self.mma_tile_k)
        # Gate and up stored apart: the up row of a down-projection row sits this far down W1's gateup axis.
        self.fc1_up_row_offset = fc2_k

    @cute.jit
    def create_ab_pipeline(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> pipeline.PipelineAsync:
        """Create the shared two-producer TMA-to-UMMA pipeline."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2)
        return PipelineTmaUmmaMixedCga.create(
            barrier_storage=smem_workspace.ptr(self.ab_pipeline_mbarriers_region, smem_base),
            num_stages=self.num_ab_pipeline_stages,
            producer_group=producer_group,
            num_mma_consumer_warps=1,
            tx_count=self.num_tma_load_bytes // 2,
            preferred_cta_layout_vmnk=self.cluster_layout_vmnk,
            fallback_cta_layout_vmnk=self.fallback_cluster_layout_vmnk,
            cta_coord_vmnk=self.main_vmnk_coord,
            is_fallback_cluster=self.is_fallback_cluster,
            mcast_mode_mn=(1, 1),
            defer_sync=True,
        )

    @cute.jit
    def create_weight_pipeline(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> pipeline.PipelineAsync:
        """Create the weight half of the split TMA-to-UMMA pipeline: one producer, TMA-A."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        return PipelineTmaUmmaMixedCga.create(
            barrier_storage=smem_workspace.ptr(self.ab_pipeline_mbarriers_region, smem_base),
            num_stages=self.num_ab_pipeline_stages,
            producer_group=producer_group,
            num_mma_consumer_warps=1,
            tx_count=self.weight_pipeline_tx_count,
            preferred_cta_layout_vmnk=self.cluster_layout_vmnk,
            fallback_cta_layout_vmnk=self.fallback_cluster_layout_vmnk,
            cta_coord_vmnk=self.main_vmnk_coord,
            is_fallback_cluster=self.is_fallback_cluster,
            mcast_mode_mn=(1, 0),
            defer_sync=True,
        )

    @cute.jit
    def create_token_pipeline(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> pipeline.PipelineAsync:
        """Create the token half of the split TMA-to-UMMA pipeline: one producer, TMA-B."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        return PipelineTmaUmmaMixedCga.create(
            barrier_storage=smem_workspace.ptr(self.token_pipeline_mbarriers_region, smem_base),
            num_stages=self.num_token_pipeline_stages,
            producer_group=producer_group,
            num_mma_consumer_warps=1,
            tx_count=self.token_pipeline_tx_count,
            preferred_cta_layout_vmnk=self.cluster_layout_vmnk,
            fallback_cta_layout_vmnk=self.fallback_cluster_layout_vmnk,
            cta_coord_vmnk=self.main_vmnk_coord,
            is_fallback_cluster=self.is_fallback_cluster,
            mcast_mode_mn=(0, 1),
            defer_sync=True,
        )

    @cute.jit
    def create_acc_pipeline(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer):
        """Create the UMMA-to-epilogue accumulator pipeline."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        consumer_thread_count = self.num_accumulator_consumer_warps_per_cta * 32 * self.mma_cta_count
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_thread_count)
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=smem_workspace.ptr(self.acc_pipeline_mbarriers_region, smem_base),
            num_stages=self.num_accumulator_pipeline_stages,
            producer_group=producer_group,
            consumer_group=consumer_group,
            cta_layout_vmnk=self.cluster_layout_vmnk,
            defer_sync=True,
        )

    @cute.jit
    def create_tmem_allocator(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, *, allocator_warp_id: int):
        """Bind the TMEM allocator to finalized SMEM regions."""
        allocation_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_allocation_barrier_id,
            num_threads=32 * (1 + self.num_accumulator_consumer_warps_per_cta),
        )
        return utils.TmemAllocator(
            smem_workspace.ptr(self.tmem_holding_buffer_region, smem_base),
            barrier_for_retrieve=allocation_barrier,
            allocator_warp_id=allocator_warp_id,
            is_two_cta=self.use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=smem_workspace.ptr(self.tmem_deallocation_mbarrier_region, smem_base),
            arch=self.architecture,
        )

    @cute.jit
    def run_tma_a(
        self,
        *,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        sched_consumer: SchedulerConsumer,
        kernel_extension: SwapAbFc12Bf16Extension,
        shared_fc1_tma_a_tensor: Optional[cute.Tensor] = None,
        shared_fc1_tma_a_atom: Optional[cute.CopyAtom] = None,
        shared_fc2_tma_a_tensor: Optional[cute.Tensor] = None,
        shared_fc2_tma_a_atom: Optional[cute.CopyAtom] = None,
    ) -> None:
        """Run the TMA-A warp that loads the fc1/fc2 weights (the shared expert's for its tiles)."""
        multicast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.use_2cta_instrs):
            multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn, None, self.cta_coord_in_cluster, None, self.use_2cta_instrs, "a"
            )

        a_cta_layout = cute.make_layout(cute.slice_(self.cluster_layout_vmnk, (0, 0, None, 0)).shape)
        thread_mma = self.tiled_mma.get_slice(self.mma_cta_index)
        a_load = dict(
            ab_pipeline=ab_pipeline,
            kernel_extension=kernel_extension,
            thread_mma=thread_mma,
            a_cta_layout=a_cta_layout,
            multicast_mask=multicast_mask,
        )

        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            if cutlass.const_expr(shared_fc1_tma_a_atom is None):
                ab_pipeline_state = self._load_weight_tile(
                    work_tile,
                    ab_pipeline_state,
                    work_tile.phase == Int32(BlockPhase.Linear1),
                    fc1_tma_a_tensor,
                    fc1_tma_a_atom,
                    fc2_tma_a_tensor,
                    fc2_tma_a_atom,
                    **a_load,
                )
            else:
                if work_tile.phase >= Int32(BlockPhase.SharedLinear1):
                    ab_pipeline_state = self._load_weight_tile(
                        work_tile,
                        ab_pipeline_state,
                        work_tile.phase == Int32(BlockPhase.SharedLinear1),
                        shared_fc1_tma_a_tensor,
                        shared_fc1_tma_a_atom,
                        shared_fc2_tma_a_tensor,
                        shared_fc2_tma_a_atom,
                        **a_load,
                    )
                else:
                    ab_pipeline_state = self._load_weight_tile(
                        work_tile,
                        ab_pipeline_state,
                        work_tile.phase == Int32(BlockPhase.Linear1),
                        fc1_tma_a_tensor,
                        fc1_tma_a_atom,
                        fc2_tma_a_tensor,
                        fc2_tma_a_atom,
                        **a_load,
                    )
            work_tile = sched_consumer.consume_work()

        ab_pipeline.producer_tail(ab_pipeline_state)

    @cute.jit
    def _load_weight_tile(
        self,
        work_tile,
        ab_pipeline_state: pipeline.PipelineState,
        is_fc1,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        *,
        ab_pipeline: pipeline.PipelineAsync,
        kernel_extension: SwapAbFc12Bf16Extension,
        thread_mma,
        a_cta_layout,
        multicast_mask,
    ) -> pipeline.PipelineState:
        """Issue the weight loads of one fc1 / fc2 work tile; returns the advanced weight pipeline state."""
        if is_fc1:
            iket.range_push("tma_weight_fc1")
            k_tile_count = self.fc1_k_tile_count
            real_a, a_descriptor_ptr = kernel_extension.get_gmem_tensor("fc1_weight", fc1_tma_a_tensor, work_tile)

            if cutlass.const_expr(self.gate_up_interleave != 0):
                global_a = cute.local_tile(
                    real_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                partitioned_global_a = thread_mma.partition_A(global_a)

                partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                    fc1_tma_a_atom,
                    self.main_vmnk_coord[2],
                    a_cta_layout,
                    cute.group_modes(self.a_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_a, 0, 3),
                )

                mma_tile_m = work_tile.tile_m_idx // self.mma_cta_count
                global_a_slice = partitioned_global_a[(None, mma_tile_m, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if k_tile_idx + 1 < k_tile_count:
                        empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    cute.copy(
                        fc1_tma_a_atom,
                        global_a_slice[(None, k_tile_idx)],
                        partitioned_smem_a[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=a_descriptor_ptr,
                        mcast_mask=multicast_mask,
                    )
            else:
                # Gate and up stored apart: a K step loads the gate rows of the tile, then the up rows of the
                # same down-projection rows, a weight stage each.
                gate_up_a_slices = []
                for part in cutlass.range_constexpr(2):
                    part_a = real_a
                    if cutlass.const_expr(part == 1):
                        part_a = cute.domain_offset((self.fc1_up_row_offset, 0, 0), real_a)
                    global_a = cute.local_tile(
                        part_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                    )
                    partitioned_global_a = thread_mma.partition_A(global_a)
                    partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                        fc1_tma_a_atom,
                        self.main_vmnk_coord[2],
                        a_cta_layout,
                        cute.group_modes(self.a_smem_tensor, 0, 3),
                        cute.group_modes(partitioned_global_a, 0, 3),
                    )
                    gate_up_a_slices.append(
                        partitioned_global_a[(None, work_tile.tile_m_idx // self.mma_cta_count, None, 0)]
                    )

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    for part in cutlass.range_constexpr(2):
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                        tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                        stage_index = ab_pipeline_state.index
                        ab_pipeline_state.advance()
                        if cutlass.const_expr(part == 0):
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                        else:
                            if k_tile_idx + 1 < k_tile_count:
                                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                        cute.copy(
                            fc1_tma_a_atom,
                            gate_up_a_slices[part][(None, k_tile_idx)],
                            partitioned_smem_a[(None, stage_index)],
                            tma_bar_ptr=tma_barrier,
                            tma_desc_ptr=a_descriptor_ptr,
                            mcast_mask=multicast_mask,
                        )
        else:
            iket.range_push("tma_weight_fc2")
            k_tile_count = self.fc2_k_tile_count
            real_a, a_descriptor_ptr = kernel_extension.get_gmem_tensor("fc2_weight", fc2_tma_a_tensor, work_tile)

            global_a = cute.local_tile(real_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None))
            partitioned_global_a = thread_mma.partition_A(global_a)

            partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                fc2_tma_a_atom,
                self.main_vmnk_coord[2],
                a_cta_layout,
                cute.group_modes(self.a_smem_tensor, 0, 3),
                cute.group_modes(partitioned_global_a, 0, 3),
            )

            mma_tile_m = work_tile.tile_m_idx // self.mma_cta_count
            global_a_slice = partitioned_global_a[(None, mma_tile_m, None, 0)]

            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
            for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                stage_index = ab_pipeline_state.index
                ab_pipeline_state.advance()
                if k_tile_idx + 1 < k_tile_count:
                    empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                cute.copy(
                    fc2_tma_a_atom,
                    global_a_slice[(None, k_tile_idx)],
                    partitioned_smem_a[(None, stage_index)],
                    tma_bar_ptr=tma_barrier,
                    tma_desc_ptr=a_descriptor_ptr,
                    mcast_mask=multicast_mask,
                )

        iket.range_pop()
        return ab_pipeline_state

    @cute.jit
    def run_tma_b(
        self,
        *,
        fc1_tma_b_tensor: cute.Tensor,
        fc1_tma_b_atom_or_pair: TmaAtomOrPair,
        fc2_tma_b_tensor: cute.Tensor,
        fc2_tma_b_atom_or_pair: TmaAtomOrPair,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        sched_consumer: SchedulerConsumer,
        kernel_extension: SwapAbFc12Bf16Extension,
        fc1_done_counter_pointer: cute.Pointer,
        fc2_spin_threshold: Int32,
        shared_fc1_tma_b_tensor: Optional[cute.Tensor] = None,
        shared_fc1_tma_b_atom_or_pair: Optional[TmaAtomOrPair] = None,
        shared_fc2_tma_b_tensor: Optional[cute.Tensor] = None,
        shared_fc2_tma_b_atom_or_pair: Optional[TmaAtomOrPair] = None,
        shared_fc1_done_counter_pointer: Optional[cute.Pointer] = None,
    ) -> None:
        """Run the TMA-B warp that loads the fc1/fc2 token-side operands.

        Shared-expert tiles (``shared_*`` descriptors given) load this rank's own tokens and the shared fc1 output:
        shared fc1 never waits, shared fc2 waits on the shared fc1-done counter.
        """
        b_multicast_mask = None
        if cutlass.const_expr(self.is_b_mcast or self.use_2cta_instrs):
            b_multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn,
                self.resolved_fallback_cluster_shape_mn if self.is_mixed_cga else None,
                self.cta_coord_in_cluster,
                self.is_preferred_cluster if self.is_mixed_cga else None,
                self.use_2cta_instrs,
                "b",
            )

        b_cta_layout = cute.make_layout(cute.slice_(self.cluster_layout_vmnk, (0, None, 0, 0)).shape)
        # Rescale fallback CTA coordinates into the preferred tile partition.
        b_partition_coord = self.main_vmnk_coord[1]
        if cutlass.const_expr(self.is_mixed_cga):
            if self.is_fallback_cluster:
                split_factor = self.cluster_shape_mn[0] // self.resolved_fallback_cluster_shape_mn[0]
                b_partition_coord = b_partition_coord * Int32(split_factor)
        thread_mma = self.tiled_mma.get_slice(self.mma_cta_index)

        b_load = dict(
            ab_pipeline=ab_pipeline,
            kernel_extension=kernel_extension,
            thread_mma=thread_mma,
            b_cta_layout=b_cta_layout,
            b_partition_coord=b_partition_coord,
            b_multicast_mask=b_multicast_mask,
            fc2_spin_threshold=fc2_spin_threshold,
        )

        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            if cutlass.const_expr(shared_fc1_tma_b_atom_or_pair is None):
                ab_pipeline_state = self._load_token_tile(
                    work_tile,
                    ab_pipeline_state,
                    work_tile.phase == Int32(BlockPhase.Linear1),
                    fc1_tma_b_tensor,
                    fc1_tma_b_atom_or_pair,
                    fc2_tma_b_tensor,
                    fc2_tma_b_atom_or_pair,
                    fc1_done_counter_pointer,
                    True,
                    **b_load,
                )
            else:
                if work_tile.phase >= Int32(BlockPhase.SharedLinear1):
                    ab_pipeline_state = self._load_token_tile(
                        work_tile,
                        ab_pipeline_state,
                        work_tile.phase == Int32(BlockPhase.SharedLinear1),
                        shared_fc1_tma_b_tensor,
                        shared_fc1_tma_b_atom_or_pair,
                        shared_fc2_tma_b_tensor,
                        shared_fc2_tma_b_atom_or_pair,
                        shared_fc1_done_counter_pointer,
                        False,
                        **b_load,
                    )
                else:
                    ab_pipeline_state = self._load_token_tile(
                        work_tile,
                        ab_pipeline_state,
                        work_tile.phase == Int32(BlockPhase.Linear1),
                        fc1_tma_b_tensor,
                        fc1_tma_b_atom_or_pair,
                        fc2_tma_b_tensor,
                        fc2_tma_b_atom_or_pair,
                        fc1_done_counter_pointer,
                        True,
                        **b_load,
                    )
            work_tile = sched_consumer.consume_work()

        ab_pipeline.producer_tail(ab_pipeline_state)

    @cute.jit
    def _load_token_tile(
        self,
        work_tile,
        ab_pipeline_state: pipeline.PipelineState,
        is_fc1,
        fc1_tma_b_tensor: cute.Tensor,
        fc1_tma_b_atom_or_pair: TmaAtomOrPair,
        fc2_tma_b_tensor: cute.Tensor,
        fc2_tma_b_atom_or_pair: TmaAtomOrPair,
        fc1_done_counter_pointer: cute.Pointer,
        wait_for_dispatch: bool,
        *,
        ab_pipeline: pipeline.PipelineAsync,
        kernel_extension: SwapAbFc12Bf16Extension,
        thread_mma,
        b_cta_layout,
        b_partition_coord,
        b_multicast_mask,
        fc2_spin_threshold: Int32,
    ) -> pipeline.PipelineState:
        """Issue the token-side loads of one fc1 / fc2 work tile; returns the advanced token pipeline state.

        ``wait_for_dispatch``: an fc1 tile first waits for its dispatched rows (the routed tiles).  An fc2 tile
        waits until every fc1 tile of its token block has published into ``fc1_done_counter_pointer``.
        """
        # Partition with preferred tiling; select the active descriptor when issuing the copy.
        fc1_tma_b_partition_atom = fc1_tma_b_atom_or_pair
        fc2_tma_b_partition_atom = fc2_tma_b_atom_or_pair
        if cutlass.const_expr(isinstance(fc1_tma_b_atom_or_pair, tuple)):
            fc1_tma_b_partition_atom = fc1_tma_b_atom_or_pair[0]
            fc2_tma_b_partition_atom = fc2_tma_b_atom_or_pair[0]

        fc1_tma_b_exec_atom = _make_executable_tma_atom_for_cluster(fc1_tma_b_atom_or_pair, self.is_fallback_cluster)
        fc2_tma_b_exec_atom = _make_executable_tma_atom_for_cluster(fc2_tma_b_atom_or_pair, self.is_fallback_cluster)

        if is_fc1:
            iket.range_push("tma_token_fc1")
            if cutlass.const_expr(wait_for_dispatch):
                iket.range_push("tma_token_fc1_wait")
                kernel_extension.wait_for_input(work_tile)
                iket.range_pop()
            k_tile_count = self.fc1_k_tile_count
            real_b, b_descriptor_ptr = kernel_extension.get_gmem_tensor(
                "fc1_activation", fc1_tma_b_tensor, work_tile
            )

            if cutlass.const_expr(self.use_2cta_instrs):
                if not self.is_leader_cta:
                    load_shift = dynamic_mainloop.compute_non_leader_cta_load_shift(
                        valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile, mma_tiler_n=self.mma_tiler_mnk[1]
                    )
                    real_b = cute.domain_offset((load_shift, 0, 0), real_b)

            global_b = cute.local_tile(real_b, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None))
            partitioned_global_b = thread_mma.partition_B(global_b)

            partitioned_smem_b, partitioned_global_b = cpasync.tma_partition(
                fc1_tma_b_partition_atom,
                b_partition_coord,
                b_cta_layout,
                cute.group_modes(self.b_smem_tensor, 0, 3),
                cute.group_modes(partitioned_global_b, 0, 3),
            )

            global_b_slice = partitioned_global_b[(None, work_tile.tile_n_idx, None, 0)]

            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
            for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                stage_index = ab_pipeline_state.index
                ab_pipeline_state.advance()
                if k_tile_idx + 1 < k_tile_count:
                    empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                b_issue_atom = bind_executable_tma_load_fields(
                    fc1_tma_b_exec_atom,
                    tma_bar_ptr=tma_barrier,
                    tma_desc_ptr=b_descriptor_ptr,
                    mcast_mask=b_multicast_mask,
                )
                cute.copy(b_issue_atom, global_b_slice[(None, k_tile_idx)], partitioned_smem_b[(None, stage_index)])
        else:
            iket.range_push("tma_token_fc2")
            counter_slot = work_tile.cumulative_token_block_count + work_tile.tile_n_idx
            counter_pointer = fc1_done_counter_pointer + counter_slot
            iket.range_push("tma_token_fc2_wait")
            spin_wait(
                counter_pointer,
                lambda value: value >= fc2_spin_threshold,
                sleep_cycles=500,
                peek_status=work_tile.peek_ready,
            )
            cute.arch.fence_proxy("async.global")
            iket.range_pop()

            k_tile_count = self.fc2_k_tile_count
            real_b, b_descriptor_ptr = kernel_extension.get_gmem_tensor(
                "fc2_activation", fc2_tma_b_tensor, work_tile
            )

            if cutlass.const_expr(self.use_2cta_instrs):
                if not self.is_leader_cta:
                    load_shift = dynamic_mainloop.compute_non_leader_cta_load_shift(
                        valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile, mma_tiler_n=self.mma_tiler_mnk[1]
                    )
                    real_b = cute.domain_offset((load_shift, 0, 0), real_b)

            global_b = cute.local_tile(real_b, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None))
            partitioned_global_b = thread_mma.partition_B(global_b)

            partitioned_smem_b, partitioned_global_b = cpasync.tma_partition(
                fc2_tma_b_partition_atom,
                b_partition_coord,
                b_cta_layout,
                cute.group_modes(self.b_smem_tensor, 0, 3),
                cute.group_modes(partitioned_global_b, 0, 3),
            )

            global_b_slice = partitioned_global_b[(None, work_tile.tile_n_idx, None, 0)]

            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
            for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                stage_index = ab_pipeline_state.index
                ab_pipeline_state.advance()
                if k_tile_idx + 1 < k_tile_count:
                    empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                b_issue_atom = bind_executable_tma_load_fields(
                    fc2_tma_b_exec_atom,
                    tma_bar_ptr=tma_barrier,
                    tma_desc_ptr=b_descriptor_ptr,
                    mcast_mask=b_multicast_mask,
                )
                cute.copy(b_issue_atom, global_b_slice[(None, k_tile_idx)], partitioned_smem_b[(None, stage_index)])

        iket.range_pop()
        return ab_pipeline_state

    @cute.jit
    def run_mma(
        self,
        *,
        tmem_allocator,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        sched_consumer: SchedulerConsumer,
    ) -> None:
        """Run the MMA warp over both FC1 and FC2 work tiles."""
        fragment_a = self.tiled_mma.make_fragment_A(self.a_smem_tensor)
        fragment_b = self.tiled_mma.make_fragment_B(self.b_smem_tensor)

        tmem_allocator.wait_for_alloc()
        accumulator_pointer = tmem_allocator.retrieve_ptr(self.acc_dtype)
        accumulator_layout = cute.make_layout(self.accumulator_shape, stride=self.accumulator_stride)
        accumulator_base = cute.make_tensor(accumulator_pointer, accumulator_layout)

        acc_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_accumulator_pipeline_stages
        )
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            if cutlass.const_expr(self.shared_expert):
                is_fc1 = is_fc1 | (work_tile.phase == Int32(BlockPhase.SharedLinear1))
            k_tile_count = Int32(0)
            if is_fc1:
                k_tile_count = self.fc1_k_tile_count
            else:
                k_tile_count = self.fc2_k_tile_count

            acc_stage_index = acc_producer_state.index

            if self.is_leader_cta:
                accumulator = accumulator_base[(None, None, acc_stage_index)]
                accumulator = cute.tiled_divide(accumulator, accumulator.shape)
                next_ab_pipeline_state = ab_pipeline_state.clone()
                next_ab_pipeline_state.advance()
                full_status = ab_pipeline.consumer_try_wait(ab_pipeline_state)
                acc_pipeline.producer_acquire(acc_producer_state)

                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    ab_pipeline.consumer_wait(ab_pipeline_state, full_status)
                    next_full_status = cutlass.Boolean(1)
                    if k_tile_idx + 1 < k_tile_count:
                        next_full_status = ab_pipeline.consumer_try_wait(next_ab_pipeline_state)

                    stage_coord = (None, None, None, ab_pipeline_state.index)
                    dynamic_mainloop.issue_dynamic_dense_mma_tile(
                        acc_tensor=accumulator,
                        a_frag_tile=fragment_a[stage_coord],
                        b_frag_tile=fragment_b[stage_coord],
                        k_tile_idx=k_tile_idx,
                        valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                        mma_tiler_mnk=self.mma_tiler_mnk,
                    )
                    ab_pipeline.consumer_release(ab_pipeline_state)
                    ab_pipeline_state.advance()
                    next_ab_pipeline_state.advance()
                    full_status = next_full_status

                acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            work_tile = sched_consumer.consume_work()

        acc_pipeline.producer_tail(acc_producer_state)

    @cute.jit
    def run_mma_split(
        self,
        *,
        tmem_allocator,
        weight_pipeline: pipeline.PipelineAsync,
        weight_pipeline_state: pipeline.PipelineState,
        token_pipeline: pipeline.PipelineAsync,
        token_pipeline_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        sched_consumer: SchedulerConsumer,
    ) -> None:
        """``run_mma`` on the split pipelines (gate and up stored apart).

        A weight stage is released after its own MMA, a token stage after the last MMA that reads it.  An FC1 work
        tile takes two consecutive accumulator stages: per K step the gate MMA into the first and the up MMA into
        the second, both on the token stage of that K step.
        """
        fragment_a = self.tiled_mma.make_fragment_A(self.a_smem_tensor)
        fragment_b = self.tiled_mma.make_fragment_B(self.b_smem_tensor)

        tmem_allocator.wait_for_alloc()
        accumulator_pointer = tmem_allocator.retrieve_ptr(self.acc_dtype)
        accumulator_layout = cute.make_layout(self.accumulator_shape, stride=self.accumulator_stride)
        accumulator_base = cute.make_tensor(accumulator_pointer, accumulator_layout)

        acc_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_accumulator_pipeline_stages
        )
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            if cutlass.const_expr(self.shared_expert):
                is_fc1 = is_fc1 | (work_tile.phase == Int32(BlockPhase.SharedLinear1))
            k_tile_count = Int32(0)
            if is_fc1:
                k_tile_count = self.fc1_k_tile_count
            else:
                k_tile_count = self.fc2_k_tile_count

            if is_fc1:
                gate_acc_producer_state = acc_producer_state.clone()
                acc_producer_state.advance()
                if self.is_leader_cta:
                    gate_accumulator = accumulator_base[(None, None, gate_acc_producer_state.index)]
                    gate_accumulator = cute.tiled_divide(gate_accumulator, gate_accumulator.shape)
                    up_accumulator = accumulator_base[(None, None, acc_producer_state.index)]
                    up_accumulator = cute.tiled_divide(up_accumulator, up_accumulator.shape)
                    next_weight_pipeline_state = weight_pipeline_state.clone()
                    next_weight_pipeline_state.advance()
                    next_token_pipeline_state = token_pipeline_state.clone()
                    next_token_pipeline_state.advance()
                    weight_full_status = weight_pipeline.consumer_try_wait(weight_pipeline_state)
                    token_full_status = token_pipeline.consumer_try_wait(token_pipeline_state)
                    acc_pipeline.producer_acquire(gate_acc_producer_state)
                    acc_pipeline.producer_acquire(acc_producer_state)

                    for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                        weight_pipeline.consumer_wait(weight_pipeline_state, weight_full_status)
                        token_pipeline.consumer_wait(token_pipeline_state, token_full_status)
                        up_weight_full_status = weight_pipeline.consumer_try_wait(next_weight_pipeline_state)
                        token_stage_coord = (None, None, None, token_pipeline_state.index)
                        dynamic_mainloop.issue_dynamic_dense_mma_tile(
                            acc_tensor=gate_accumulator,
                            a_frag_tile=fragment_a[(None, None, None, weight_pipeline_state.index)],
                            b_frag_tile=fragment_b[token_stage_coord],
                            k_tile_idx=k_tile_idx,
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_tiler_mnk=self.mma_tiler_mnk,
                        )
                        weight_pipeline.consumer_release(weight_pipeline_state)
                        weight_pipeline_state.advance()
                        next_weight_pipeline_state.advance()

                        weight_pipeline.consumer_wait(weight_pipeline_state, up_weight_full_status)
                        next_weight_full_status = cutlass.Boolean(1)
                        next_token_full_status = cutlass.Boolean(1)
                        if k_tile_idx + 1 < k_tile_count:
                            next_weight_full_status = weight_pipeline.consumer_try_wait(next_weight_pipeline_state)
                            next_token_full_status = token_pipeline.consumer_try_wait(next_token_pipeline_state)
                        dynamic_mainloop.issue_dynamic_dense_mma_tile(
                            acc_tensor=up_accumulator,
                            a_frag_tile=fragment_a[(None, None, None, weight_pipeline_state.index)],
                            b_frag_tile=fragment_b[token_stage_coord],
                            k_tile_idx=k_tile_idx,
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_tiler_mnk=self.mma_tiler_mnk,
                        )
                        weight_pipeline.consumer_release(weight_pipeline_state)
                        token_pipeline.consumer_release(token_pipeline_state)
                        weight_pipeline_state.advance()
                        next_weight_pipeline_state.advance()
                        token_pipeline_state.advance()
                        next_token_pipeline_state.advance()
                        weight_full_status = next_weight_full_status
                        token_full_status = next_token_full_status

                    acc_pipeline.producer_commit(gate_acc_producer_state)
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
            else:
                if self.is_leader_cta:
                    accumulator = accumulator_base[(None, None, acc_producer_state.index)]
                    accumulator = cute.tiled_divide(accumulator, accumulator.shape)
                    next_weight_pipeline_state = weight_pipeline_state.clone()
                    next_weight_pipeline_state.advance()
                    next_token_pipeline_state = token_pipeline_state.clone()
                    next_token_pipeline_state.advance()
                    weight_full_status = weight_pipeline.consumer_try_wait(weight_pipeline_state)
                    token_full_status = token_pipeline.consumer_try_wait(token_pipeline_state)
                    acc_pipeline.producer_acquire(acc_producer_state)

                    for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                        weight_pipeline.consumer_wait(weight_pipeline_state, weight_full_status)
                        token_pipeline.consumer_wait(token_pipeline_state, token_full_status)
                        next_weight_full_status = cutlass.Boolean(1)
                        next_token_full_status = cutlass.Boolean(1)
                        if k_tile_idx + 1 < k_tile_count:
                            next_weight_full_status = weight_pipeline.consumer_try_wait(next_weight_pipeline_state)
                            next_token_full_status = token_pipeline.consumer_try_wait(next_token_pipeline_state)
                        dynamic_mainloop.issue_dynamic_dense_mma_tile(
                            acc_tensor=accumulator,
                            a_frag_tile=fragment_a[(None, None, None, weight_pipeline_state.index)],
                            b_frag_tile=fragment_b[(None, None, None, token_pipeline_state.index)],
                            k_tile_idx=k_tile_idx,
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_tiler_mnk=self.mma_tiler_mnk,
                        )
                        weight_pipeline.consumer_release(weight_pipeline_state)
                        token_pipeline.consumer_release(token_pipeline_state)
                        weight_pipeline_state.advance()
                        next_weight_pipeline_state.advance()
                        token_pipeline_state.advance()
                        next_token_pipeline_state.advance()
                        weight_full_status = next_weight_full_status
                        token_full_status = next_token_full_status

                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
            work_tile = sched_consumer.consume_work()

        acc_pipeline.producer_tail(acc_producer_state)


__all__ = ["SwapAbFc12Bf16Mainloop"]
