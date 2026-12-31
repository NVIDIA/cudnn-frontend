# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused pull-dispatch BF16 MegaMoE kernel for Blackwell and Rubin."""

import math
import struct
from typing import ClassVar, Optional, Tuple

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Boolean, CuTeDSL, Int32

from ......api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ......communication.nvlink_domain.token_comm import TokenCommArgs, TokenCommNonDeterministic, check_bi_token_rows
from ......communication.nvlink_domain.token_comm_deterministic import TokenCommDeterministic
from ......communication.nvlink_domain.token_comm_deterministic_dedup import TokenCommDeterministicDedup
from ......communication.token_protocol import TokenSrcMetadata
from ......helpers.bf16_pointwise import PTW_IMPL_REQUIREMENTS, validate_pointwise
from ......helpers.cute_py_helpers import Tcgen05MmaInstruction, check_tensor_shape, make_tcgen05_tmem_plan
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.iket_compat import iket
from ......helpers.route_reset import ClearInvalidRoutes
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.topk_reduce import REDUCE_OPERAND_ALIGN_BYTES, TopkReduce, check_reduce_operand_alignment
from ......helpers.topk_reduce_dedup import TopkReduceDedup
from ......helpers.utils import ceil_div, round_up
from ......quant_def import CombineFormat
from .....schedulers.base import WorkIdAcquisitionMode
from .....schedulers.fc12_scheduler import (
    BlackwellFusedFc12Scheduler,
    PhaseInterleavedFc12Scheduler,
    minimum_phase_interleave_hint,
)
from .....schedulers.non_clc_mixed_cga import NonClcMixedCgaConfig
from .....schedulers.wgrad_scheduler import GROUPED_RASTER_L2_FRACTION, _current_device_l2_bytes
from ....custom_mix_cga_helpers import TmaAtomOrPair, pipeline_init_arrive_mixed_cga, pipeline_init_wait_mixed_cga
from .shared_expert_helper import (
    SharedExpertKernelMixin,
    SharedExpertTmaParams,
    shared_kernel_impl_requirements,
    shared_kernel_problem_requirements,
)
from .swap_ab_fc12_bf16_epilogue import SupportedGateUpInterleaves, SwapABGatedActBF16Epilogue
from .swap_ab_fc12_bf16_extension import SwapAbFc12Bf16Extension
from .swap_ab_fc12_bf16_mainloop import SwapAbFc12Bf16Mainloop

# Tile order inside an expert, per GEMM (fc1_raster_order / fc2_raster_order); the FC12 scheduler's raster_group_n of
# that phase is 0, 1 or the L2-budget band width (see _resolve_raster_group_n).
SupportedRasterOrders = ("token_major", "output_major", "grouped")


_aot_symbol_prefix = "blackwell_mega_moe_bf16_aot"


class SwapAbMegaMoeBf16Kernel(SharedExpertKernelMixin, KernelClass):
    """Compose pull dispatch, persistent BF16 FC12, token-back, and reduction."""

    fc1_output_region: ClassVar[str] = "blackwell.mega_moe_bf16.fc1_output"
    fc1_done_counter_region: ClassVar[str] = "blackwell.mega_moe_bf16.fc1_done_counter"
    shared_fc1_output_region: ClassVar[str] = "blackwell.mega_moe_bf16.shared_fc1_output"
    shared_fc1_done_counter_region: ClassVar[str] = "blackwell.mega_moe_bf16.shared_fc1_done_counter"
    epilogue_warp_ids: ClassVar[Tuple[int, int, int, int]] = (0, 1, 2, 3)
    mma_warp_id: ClassVar[int] = 4
    tma_a_warp_id: ClassVar[int] = 5
    tma_b_warp_id: ClassVar[int] = 6
    scheduler_warp_id: ClassVar[int] = 7
    transfer_warp_idx_start: ClassVar[int] = 8
    token_in_end_warp_idx: ClassVar[int] = 12
    scheduler_consumer_thread_count: ClassVar[int] = 7 * 32
    epilogue_register_count: ClassVar[int] = 256
    scheduler_register_count: ClassVar[int] = 72
    GateUpInterleave: ClassVar[int] = 16
    fc1_projections: ClassVar[int] = 2

    @classmethod
    def problem_desc_require(cls) -> dict[str, object]:
        return {
            "expert_count": StaticOrRuntimeIntegerType,
            "intermediate_gateup_size": StaticOrRuntimeIntegerType,
            "hidden_size": StaticOrRuntimeIntegerType,
            "a_major_mode": OperandMajorMode,
            "b_major_mode": OperandMajorMode,
            "combine_format": CombineFormat,
            "gate_up_clamp": Optional[float] if cls.fc1_projections == 2 else OptionalRequirement(Optional[float]),
            "gate_up_interleave": OptionalRequirement(int),
            "output_dtype": OptionalRequirement(type),
            "swiglu_alpha": OptionalRequirement(Optional[float]),
            "swiglu_beta": OptionalRequirement(Optional[float]),
            "situ_beta": OptionalRequirement(Optional[float]),
            "situ_linear_beta": OptionalRequirement(Optional[float]),
            "world_size": int,
            "topk": int,
            "topk_index_dtype": type,
            "max_tokens_per_rank": int,
            "apply_topk_at_fc1": bool,
            "batch_invariant": OptionalRequirement(bool),
            **shared_kernel_problem_requirements(),
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            **(PTW_IMPL_REQUIREMENTS if cls.fc1_projections == 1 else {}),
            "mma_tiler_mnk": tuple,
            "cluster_shape_mn": tuple,
            "use_2cta_instrs": bool,
            "schedule_policy": tuple,
            "token_padding_block": int,
            "sf_padding_block": int,
            "work_id_mode": str,
            "fc2_use_bulk": bool,
            "use_stg_fc1": OptionalRequirement(Optional[bool]),
            "epi_flag_batches": tuple,
            "launch_cluster_count": int,
            "fallback_cluster_shape_mn": OptionalRequirement(Optional[tuple]),
            "preferred_cluster_count": OptionalRequirement(Optional[int]),
            "fallback_cluster_count": OptionalRequirement(Optional[int]),
            "token_in_flag_batch": int,
            "token_back_mode": str,
            "reduce_topk_in_kernel": bool,
            "skip_topk_reduce": OptionalRequirement(bool),
            "deterministic_comm": OptionalRequirement(Optional[bool]),
            "generate_c": OptionalRequirement(Optional[bool]),
            "token_in_stage_split": OptionalRequirement(bool),
            "external_dispatch_pool": OptionalRequirement(Optional[bool]),
            "fc1_raster_order": OptionalRequirement(Optional[str]),
            "fc2_raster_order": OptionalRequirement(Optional[str]),
            "input_dedup_mode": OptionalRequirement(str),
            # Combine-side token dedup: one pushed row per (token, destination rank).
            "combine_dedup": OptionalRequirement(bool),
            "dedup_copies_per_fill": OptionalRequirement(int),
            "dedup_poll_max_sleep_ns": OptionalRequirement(int),
            **shared_kernel_impl_requirements(),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc, *, is_inference: bool = False) -> None:
        """`is_inference=True` disables the saved FC1 preactivation and routed input."""
        self._validate_desc_inputs(problem_desc, impl_desc)
        self.batch_invariant = problem_desc.get("batch_invariant", False)
        self.act_func = impl_desc.get("act_func")
        self.intermediate_gateup_size = problem_desc["intermediate_gateup_size"]
        self.output_dtype = problem_desc.get("output_dtype", cutlass.BFloat16)
        self.check_output_dtype = self.batch_invariant or self.fc1_projections == 1 or "output_dtype" in problem_desc
        self.tanh_clamp_scale = validate_pointwise(problem_desc, impl_desc, gated=self.fc1_projections == 2)
        if self.output_dtype not in (cutlass.BFloat16, cutlass.Float32):
            raise ValueError("BF16 MegaMoE requires BFloat16 or Float32 output_dtype.")
        if self.batch_invariant:
            self._validate_batch_invariant(problem_desc, impl_desc)
            impl_desc = ImplDesc({**impl_desc, "deterministic_comm": True})
        if is_inference:
            impl_desc = ImplDesc({**impl_desc, "generate_c": False, "external_dispatch_pool": False})

        self.expert_count = problem_desc["expert_count"]
        self.hidden_size = problem_desc["hidden_size"]
        self.a_dtype = cutlass.BFloat16
        self.b_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        self.a_major_mode = problem_desc["a_major_mode"]
        self.b_major_mode = problem_desc["b_major_mode"]
        self.combine_format = problem_desc["combine_format"]
        self.gate_up_clamp = problem_desc.get("gate_up_clamp")
        self.gate_up_interleave = problem_desc.get("gate_up_interleave", self.GateUpInterleave)
        self.situ_beta = problem_desc.get("situ_beta")
        self.situ_linear_beta = problem_desc.get("situ_linear_beta")
        self.world_size = problem_desc["world_size"]
        self.topk = problem_desc["topk"]
        self.topk_index_dtype = problem_desc["topk_index_dtype"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]
        # Deterministic routing caps its pool at the theoretical maximum, which makes router
        # overflow impossible; expose a receive cap together with the drop feature when adopted.
        self.max_recv_size_per_rank = self.world_size * self.max_tokens_per_rank * self.topk

        self.mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        self.cluster_shape_mn = impl_desc["cluster_shape_mn"]
        self.use_2cta_instrs = impl_desc["use_2cta_instrs"]
        self.schedule_policy = impl_desc["schedule_policy"]
        if len(self.schedule_policy) != 2:
            raise ValueError("schedule_policy must contain a mode and hint.")
        self.schedule_mode, self.hint = self.schedule_policy
        self.token_padding_block = impl_desc["token_padding_block"]
        self.sf_padding_block = impl_desc["sf_padding_block"]
        self.work_id_mode: WorkIdAcquisitionMode = impl_desc["work_id_mode"]
        self.fc2_use_bulk = impl_desc["fc2_use_bulk"]
        self.use_stg_fc1 = impl_desc.get("use_stg_fc1", False) or False
        self.epi_flag_batches = impl_desc["epi_flag_batches"]
        self.launch_cluster_count = impl_desc["launch_cluster_count"]
        self.token_in_flag_batch = impl_desc["token_in_flag_batch"]
        self.token_back_mode = impl_desc["token_back_mode"]
        self.reduce_topk_in_kernel = impl_desc["reduce_topk_in_kernel"]
        self.skip_topk_reduce = impl_desc.get("skip_topk_reduce", False)
        if self.skip_topk_reduce and not self.batch_invariant:
            raise ValueError("BF16 skip_topk_reduce requires batch_invariant=True.")
        self.deterministic_comm = impl_desc.get("deterministic_comm", False) or False
        self.generate_c = impl_desc.get("generate_c", False) or False
        self.token_in_stage_split = impl_desc.get("token_in_stage_split", False)
        self.external_dispatch_pool = impl_desc.get("external_dispatch_pool", False) or False
        self.fc1_raster_order = impl_desc.get("fc1_raster_order") or "token_major"
        self.fc2_raster_order = impl_desc.get("fc2_raster_order") or "token_major"
        self.input_dedup_mode = impl_desc.get("input_dedup_mode", "off")
        self.combine_dedup = bool(impl_desc.get("combine_dedup", False))
        if self.external_dispatch_pool and not self.deterministic_comm:
            raise ValueError(
                "external_dispatch_pool requires deterministic_comm: only TokenCommDeterministic dispatches "
                "into a caller-owned pool."
            )

        self.occupancy = 1
        self.architecture = "sm_100"
        if self.batch_invariant or self.fc1_projections == 1:
            target = CuTeDSL._get_dsl().get_arch_enum()
            self.architecture = f"sm_{target.major}{target.minor}"
            if self.architecture not in ("sm_100", "sm_103", "sm_107"):
                raise ValueError("BF16 pointwise and batch_invariant kernels require SM100, SM103 or SM107.")
        self.local_expert_count = self.expert_count // self.world_size
        self.threads_per_cta = 16 * 32 if self.token_back_mode == "standalone_warps" else 12 * 32
        self.other_warp_register_count = 64 if self.token_back_mode == "standalone_warps" else 72

        self.mixed_cga_config = NonClcMixedCgaConfig(
            preferred_cluster_shape=self.cluster_shape_mn,
            fallback_cluster_shape=impl_desc.get("fallback_cluster_shape_mn"),
            launch_cluster_count=self.launch_cluster_count,
            preferred_cluster_count=impl_desc.get("preferred_cluster_count"),
            fallback_cluster_count=impl_desc.get("fallback_cluster_count"),
        )
        self.fallback_cluster_shape_mn = self.mixed_cga_config.fallback_cluster_shape
        self.preferred_cluster_count = self.mixed_cga_config.preferred_cluster_count
        self.fallback_cluster_count = self.mixed_cga_config.fallback_cluster_count
        self.resolved_fallback_cluster_shape_mn = (
            self.cluster_shape_mn if self.fallback_cluster_shape_mn is None else self.fallback_cluster_shape_mn
        )
        if self.launch_cluster_count != self.mixed_cga_config.launch_cluster_cnt_merge_as_preferred:
            raise ValueError(
                "launch_cluster_count must equal the canonical preferred-cluster slot count resolved from "
                "preferred_cluster_count and fallback_cluster_count."
            )

        self._resolve_shared_expert(problem_desc, impl_desc)
        self._validate_geometry()
        self._resolve_schedule_hint()
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        # fc1: M = the gateup rows (W1), K = hidden; fc2: M = hidden (W2), K = the down-projection width.  With gate
        # and up stored apart an fc1 output block holds its gate rows and its up rows.
        self.fc1_raster_group_n = self._resolve_raster_group_n(
            self.fc1_raster_order,
            self.fc1_feature_extent,
            self.hidden_size * (2 if self.gate_up_interleave == 0 else 1),
        )
        self.fc2_raster_group_n = self._resolve_raster_group_n(
            self.fc2_raster_order, self.hidden_size, self.fc2_k
        )
        mma_instruction = Tcgen05MmaInstruction(
            a_type=self.a_dtype,
            b_type=self.b_dtype,
            acc_type=self.acc_dtype,
            instruction_mnk=(self.mma_tiler_mnk[0], self.mma_tiler_mnk[1], SwapAbFc12Bf16Mainloop.instruction_k),
            participates=mma_cta_count,
        )
        tmem_plan = make_tcgen05_tmem_plan(mma_instruction, self.architecture, self.mma_tiler_mnk)
        tokens_per_fc1_ready_slot = self.mma_tiler_mnk[1] * self.cluster_shape_mn[1]
        hidden_per_fc2_cluster_tile = self.mma_tiler_mnk[0] // mma_cta_count * self.cluster_shape_mn[0]
        fc2_done_signals_per_token_tile = (
            ceil_div(self.hidden_size, hidden_per_fc2_cluster_tile)
            * self.cluster_shape_mn[0]
            * self.cluster_shape_mn[1]
        )
        token_comm_problem_desc = ProblemDesc(
            {**problem_desc, "quant_kind": "bf16", "max_recv_size_per_rank": self.max_recv_size_per_rank}
        )
        token_comm_impl_desc = ImplDesc(
            {
                **impl_desc,
                "fallback_cluster_shape_mn": self.fallback_cluster_shape_mn,
                "preferred_cluster_count": self.preferred_cluster_count,
                "fallback_cluster_count": self.fallback_cluster_count,
                "tokens_per_fc1_ready_slot": tokens_per_fc1_ready_slot,
                "fc2_done_signals_per_token_tile": fc2_done_signals_per_token_tile,
                "promised_launchable_sm_count": self.mixed_cga_config.total_cta_cnt,
                "token_back_schedule_mode": ("atomic_counter" if self.work_id_mode == "atomic_counter" else "static"),
                "drop_on_overflow": False,
                "external_dispatch_pool": self.external_dispatch_pool,
            }
        )
        token_comm_class = TokenCommDeterministic if self.deterministic_comm else TokenCommNonDeterministic
        if self.combine_dedup:
            token_comm_class = TokenCommDeterministicDedup
        self.token_comm = token_comm_class(token_comm_problem_desc, token_comm_impl_desc)
        self.max_tokens = self.token_comm.worst_case_token_count

        fc12_problem_desc = ProblemDesc(
            {**problem_desc, "expert_count": self.local_expert_count, "gate_up_interleave": self.gate_up_interleave}
        )
        # The scheduler tiles FC1 over the rows its work tiles cover (the shared tiles alike).
        scheduler_problem_desc = ProblemDesc(
            {
                **fc12_problem_desc,
                "intermediate_gateup_size": self.fc1_feature_extent,
                **({"shared_intermediate_gateup_size": self.fc1_feature_extent} if self.shared_expert else {}),
            }
        )
        resolved_impl_desc = ImplDesc(
            {
                **impl_desc,
                "tanh_clamp_scale": self.tanh_clamp_scale,
                "fallback_cluster_shape_mn": self.fallback_cluster_shape_mn,
                "preferred_cluster_count": self.preferred_cluster_count,
                "fallback_cluster_count": self.fallback_cluster_count,
                "hint": self.hint,
                "tmem_plan": tmem_plan,
                "architecture": self.architecture,
                "is_swap_ab": True,
                "max_tokens": self.max_tokens,
                "num_scheduler_consumer_threads": self.scheduler_consumer_thread_count,
                "num_accumulator_consumer_warps_per_cta": len(self.epilogue_warp_ids),
                "communication_enabled": True,
                "token_back_push_data": self.token_comm.token_back_push_data,
                "fc1_epi_flag_batch": self.epi_flag_batches[0],
                "fc2_epi_flag_batch": self.epi_flag_batches[1],
                # The scheduler owns the shared tile stream and, with it, the wait for the expert sizes.
                **self._shared_scheduler_impl_fields(self._forward_shared_l2_position()),
                **(
                    {
                        "expert_sizes_ready_region": self.token_comm.sizes_ready_region,
                        "expert_sizes_ready_target": self.token_comm.sizes_ready_target,
                        # The deterministic Router publishes the sizes on this GPU; with the other router the
                        # peers publish them.
                        "expert_sizes_ready_scope": "gpu" if self.deterministic_comm else "sys",
                    }
                    if self.shared_expert
                    else {}
                ),
            }
        )
        scheduler_type = (
            BlackwellFusedFc12Scheduler if self.schedule_mode == "grouped" else PhaseInterleavedFc12Scheduler
        )
        self.scheduler = scheduler_type(scheduler_problem_desc, resolved_impl_desc)
        if self.schedule_mode == "grouped":
            self.scheduler.raster_group_n = (self.fc1_raster_group_n, self.fc2_raster_group_n)
        self.epilogue = SwapABGatedActBF16Epilogue(
            fc12_problem_desc, resolved_impl_desc, fc1_projections=self.fc1_projections
        )
        if self.epilogue.fc1_output_dtype is not self.b_dtype:
            raise ValueError("Epilogue FC1 output dtype must match the Mainloop B dtype.")
        self._make_shared_epilogue(fc12_problem_desc, resolved_impl_desc)
        self._device_workspace = self._build_device_workspace()
        self._mainloop, self._smem_workspace = self._build_mainloop_and_smem(fc12_problem_desc, resolved_impl_desc)
        if self.skip_topk_reduce:
            self._route_reset = ClearInvalidRoutes(
                self.max_tokens_per_rank, self.topk, self.expert_count, self.hidden_size * 2
            )
            self._topk_reduce = None
        elif self.batch_invariant:
            self._topk_reduce = TopkReduce(
                self.hidden_size, self.topk, self.combine_format, num_experts=self.expert_count, batch_invariant=True
            )
        elif self.reduce_topk_in_kernel:
            self._topk_reduce = None
        elif self.combine_dedup:
            # The weights are folded at FC1: sum the rank slots named by the valid-rank mask.
            self._topk_reduce = TopkReduceDedup(self.hidden_size, self.world_size, self.combine_format)
        else:
            self._topk_reduce = TopkReduce(
                self.hidden_size, self.topk, self.combine_format, shared_term=self.reduce_shared_output
            )

    def _validate_batch_invariant(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        # Nested components also consume the descriptors. Admit only the audited
        # options so an extra router or scheduler knob cannot change the contract.
        extra = (problem_desc.keys() - self.problem_desc_require().keys() - {"quant_kind"}) | (
            impl_desc.keys() - self.impl_desc_require().keys() - {"fc2_tma_stages"}
        )
        if extra:
            raise ValueError(f"Unsupported batch_invariant descriptor fields: {sorted(extra)}.")
        if self.fc1_projections == 1 and not problem_desc["apply_topk_at_fc1"]:
            raise ValueError("Pointwise BF16 batch_invariant requires apply_topk_at_fc1=True.")
        if self.fc1_projections == 2 and self.output_dtype is not cutlass.BFloat16:
            raise ValueError("Gated BF16 batch_invariant requires BF16 output_dtype.")
        if problem_desc.get("quant_kind", "bf16") != "bf16" or problem_desc["combine_format"].name != "bf16":
            raise ValueError("batch_invariant requires BF16 operands and BF16 combine.")
        if problem_desc["a_major_mode"] != OperandMajorMode.K or problem_desc["b_major_mode"] != OperandMajorMode.K:
            raise ValueError("batch_invariant requires K-major operands.")
        if problem_desc.get("gate_up_interleave", self.GateUpInterleave) != self.GateUpInterleave:
            raise ValueError(f"batch_invariant requires gate_up_interleave={self.GateUpInterleave}.")
        if any(problem_desc.get(key) for key in shared_kernel_problem_requirements()):
            raise ValueError("batch_invariant does not support shared_expert fusion.")
        if any(impl_desc.get(key) is not None for key in shared_kernel_impl_requirements()):
            raise ValueError("batch_invariant does not support shared_expert impl options.")
        if not 1 <= problem_desc["world_size"] <= TokenSrcMetadata.MAX_RANKS or not 1 <= problem_desc["topk"] <= 32:
            raise ValueError(f"batch_invariant requires world_size in [1, {TokenSrcMetadata.MAX_RANKS}] and topk in [1, 32].")
        hidden = problem_desc["hidden_size"]
        if hidden % 32 or self.intermediate_gateup_size % (64 * self.fc1_projections):
            raise ValueError("batch_invariant requires hidden and intermediate sizes divisible by 32 and 64 respectively.")
        tile = impl_desc["mma_tiler_mnk"]
        if len(tile) != 3 or tile[0] not in (128, 256) or tile[1] not in (128, 256) or tile[2] not in (64, 128, 256):
            raise ValueError("batch_invariant requires M and N in (128, 256) and K in (64, 128, 256).")
        # Each layer folds K16 instructions through the final K64 padding block.
        # A larger stage may regroup those instructions but must not add another block.
        if any(round_up(extent, 64) % tile[2] for extent in (hidden, self.fc2_k)):
            raise ValueError("batch_invariant requires tile K to divide the K64-padded hidden and intermediate sizes.")
        if impl_desc["token_back_mode"] not in ("epi_warps", "standalone_warps", "reuse_dispatch_warps"):
            raise ValueError("Unsupported batch_invariant token_back_mode.")
        if impl_desc["work_id_mode"] not in ("grid_stride", "atomic_counter"):
            raise ValueError("Unsupported batch_invariant work_id_mode.")
        if impl_desc["schedule_policy"] not in (("grouped", None), ("grouped", impl_desc["launch_cluster_count"])):
            raise ValueError("batch_invariant requires grouped scheduling with the launch cluster count as its hint.")
        fixed = {
            "cluster_shape_mn": (tile[0] // 128, 1),
            "use_2cta_instrs": tile[0] == 256,
            "token_padding_block": 128,
            "sf_padding_block": 128,
            "epi_flag_batches": (1, 1),
            "token_in_flag_batch": 1,
            "reduce_topk_in_kernel": False,
            "fc2_use_bulk": False,
            "fc2_tma_stages": None,
            "use_stg_fc1": False,
            "token_in_stage_split": False,
            "fallback_cluster_shape_mn": None,
            "input_dedup_mode": "off",
            "combine_dedup": False,
            "dedup_copies_per_fill": None,
            "dedup_poll_max_sleep_ns": None,
        }
        for key, value in fixed.items():
            if impl_desc.get(key, value) != value:
                raise ValueError(f"batch_invariant requires {key}={value!r}, got {impl_desc[key]!r}.")
        for key in ("fc1_raster_order", "fc2_raster_order"):
            if (impl_desc.get(key) or "token_major") != "token_major":
                raise ValueError(f"batch_invariant requires {key}='token_major', got {impl_desc[key]!r}.")

    def _validate_geometry(self) -> None:
        static_expert_dimensions = (
            isinstance(self.expert_count, int),
            isinstance(self.intermediate_gateup_size, int),
            isinstance(self.hidden_size, int),
        )
        if any(static_expert_dimensions) and not all(static_expert_dimensions):
            raise ValueError("MegaMoE expert dimensions must be either all static or all runtime.")
        if not all(static_expert_dimensions):
            raise NotImplementedError("The MegaMoE Kernel currently requires static expert dimensions.")
        if self.expert_count <= 0 or self.intermediate_gateup_size <= 0 or self.hidden_size <= 0:
            raise ValueError("MegaMoE expert dimensions must be positive.")
        if self.world_size <= 0 or self.expert_count % self.world_size != 0:
            raise ValueError("expert_count must be divisible by a positive world_size.")
        if self.topk <= 0 or self.topk > self.expert_count:
            raise ValueError("topk must be positive and no greater than expert_count.")
        if self.topk_index_dtype not in (cutlass.Int32, cutlass.Int64):
            raise ValueError(f"topk_index_dtype must be Int32 or Int64, got {self.topk_index_dtype}.")
        if self.reduce_topk_in_kernel and not self.apply_topk_at_fc1:
            raise ValueError("In-kernel top-k reduction requires apply_topk_at_fc1=True.")
        if self.output_dtype is cutlass.Float32 and (self.reduce_topk_in_kernel or self.combine_dedup):
            raise ValueError("Float32 output_dtype requires separate top-k reduction without combine_dedup.")
        if self.fc1_projections == 1 and self.shared_expert:
            raise ValueError("Pointwise BF16 activation does not support shared_expert fusion.")
        if self.fc1_projections == 2 and self.intermediate_gateup_size % (2 * self.GateUpInterleave) != 0:
            raise ValueError(
                f"The SwiGLU intermediate dimension must cover whole gate/up interleave pairs "
                f"(intermediate_gateup % {2 * self.GateUpInterleave} == 0), got {self.intermediate_gateup_size}."
            )
        if self.gate_up_interleave not in SupportedGateUpInterleaves:
            raise ValueError(
                f"gate_up_interleave must be one of {SupportedGateUpInterleaves}, got {self.gate_up_interleave}."
            )
        if self.max_tokens_per_rank <= 0:
            raise ValueError("max_tokens_per_rank must be positive.")
        if self.token_padding_block <= 0:
            raise ValueError("token_padding_block must be positive.")
        if self.token_padding_block % 64 != 0:
            raise ValueError("token_padding_block must be a multiple of 64.")
        if self.launch_cluster_count <= 0:
            raise ValueError("launch_cluster_count must be positive.")
        if self.schedule_mode not in ("grouped", "phase_interleave"):
            raise ValueError(
                f"schedule_policy mode must be 'grouped' or 'phase_interleave', got {self.schedule_mode!r}."
            )
        if self.hint is not None and (isinstance(self.hint, bool) or not isinstance(self.hint, int) or self.hint <= 0):
            raise ValueError(f"schedule_policy hint must be a positive Python int, got {self.hint!r}.")
        if self.schedule_mode == "phase_interleave" and self.work_id_mode != "atomic_counter":
            raise ValueError("phase_interleave currently requires work_id_mode='atomic_counter'.")
        if self.input_dedup_mode not in ("off", "rank"):
            raise ValueError(f"input_dedup_mode must be 'off' or 'rank', got {self.input_dedup_mode!r}.")
        if self.input_dedup_mode != "off":
            if not self.deterministic_comm:
                raise ValueError("input_dedup_mode='rank' requires deterministic_comm: only TokenCommDeterministic dedups.")
            if not self.apply_topk_at_fc1:
                raise ValueError("input_dedup_mode='rank' requires apply_topk_at_fc1=True (the scores ride the dispatch).")
        if self.combine_dedup:
            if self.input_dedup_mode != "rank":
                raise ValueError("combine_dedup requires input_dedup_mode='rank' (its routes name a token's copies).")
            if self.token_back_mode not in ("standalone_warps", "reuse_dispatch_warps"):
                raise ValueError(
                    "combine_dedup pushes the reduced rows from the combine warps; use standalone_warps or "
                    "reuse_dispatch_warps."
                )
            if self.reduce_topk_in_kernel:
                raise ValueError("combine_dedup has its own rank-slot reduce; reduce_topk_in_kernel must be off.")
        for name in ("fc1_raster_order", "fc2_raster_order"):
            value = getattr(self, name)
            if value not in SupportedRasterOrders:
                raise ValueError(f"{name} must be one of {SupportedRasterOrders}, got {value!r}.")
            if value != "token_major" and self.schedule_mode != "grouped":
                raise ValueError(f"{name}={value!r} is implemented only for the grouped schedule.")
        if len(self.epi_flag_batches) != 2:
            raise ValueError("epi_flag_batches must contain FC1 and FC2 batch sizes.")
        if any(batch < 1 or batch > 32 for batch in self.epi_flag_batches):
            raise ValueError("epi_flag_batches values must be in [1, 32].")
        mma_m, mma_n, mma_k = self.mma_tiler_mnk
        cluster_m, cluster_n = self.cluster_shape_mn
        expected_mma_m = 256 if self.use_2cta_instrs else 128
        if mma_m != expected_mma_m:
            raise ValueError(f"mma_tiler M must be {expected_mma_m}, got {mma_m}.")
        if mma_n not in (64, 128, 256):
            raise ValueError(f"mma_tiler N must be 64, 128, or 256, got {mma_n}.")
        if mma_k % SwapAbFc12Bf16Mainloop.instruction_k != 0:
            raise ValueError(
                f"mma_tiler K must be a multiple of {SwapAbFc12Bf16Mainloop.instruction_k}, got {mma_k}."
            )
        if cluster_n != 1:
            raise ValueError(f"The swap-AB FC12 path requires cluster N=1, got {cluster_n}.")
        if cluster_m <= 0 or cluster_m > 16 or cluster_m & (cluster_m - 1):
            raise ValueError("cluster M must be a power of two no greater than 16.")
        if self.use_2cta_instrs and cluster_m % 2 != 0:
            raise ValueError("Two-CTA MMA requires an even cluster M.")
        if self.fallback_cluster_shape_mn is not None:
            fallback_cluster_m, fallback_cluster_n = self.fallback_cluster_shape_mn
            if fallback_cluster_n != 1:
                raise ValueError(f"The swap-AB FC12 fallback path requires cluster N=1, got {fallback_cluster_n}.")
            if fallback_cluster_m <= 0 or fallback_cluster_m > 16 or fallback_cluster_m & (fallback_cluster_m - 1):
                raise ValueError("fallback cluster M must be a power of two no greater than 16.")
            if self.use_2cta_instrs and fallback_cluster_m % 2 != 0:
                raise ValueError("Two-CTA MMA requires an even fallback cluster M.")

    @property
    def fc2_k(self) -> int:
        """Width of the BF16 handoff and reduction dimension of W2."""
        return self.intermediate_gateup_size // self.fc1_projections

    @property
    def fc1_feature_extent(self) -> int:
        """FC1 rows (M axis) that the work tiles of one token block cover.

        Use all physical W1 rows for pointwise and interleaved activations.
        Separate gate/up processes both projections in one work tile.
        """
        if self.gate_up_interleave != 0:
            return self.intermediate_gateup_size
        return self.fc2_k

    def _forward_shared_l2_position(self):
        """``auto``: shared FC2 early on epi_warps launches of 8192+ tokens per rank, else the scheduler decides."""
        request = self._shared_l2_position_request
        if (
            self.shared_expert
            and request in (None, "auto")
            and self.token_back_mode == "epi_warps"
            and self.max_tokens_per_rank >= 8192
        ):
            return "early"
        return request

    def _resolve_schedule_hint(self) -> None:
        """Resolve a concrete grouped budget or safe phase-interleave prologue."""
        canonical_cluster_count = self.mixed_cga_config.launch_cluster_cnt_merge_as_preferred
        if self.schedule_mode != "phase_interleave":
            if self.hint is None:
                self.hint = canonical_cluster_count
            return

        mma_cta_count = 2 if self.use_2cta_instrs else 1
        cluster_feature_tile = self.mma_tiler_mnk[0] // mma_cta_count * self.cluster_shape_mn[0]
        raw_minimum_hint = minimum_phase_interleave_hint(
            blocks_fc1=ceil_div(self.fc1_feature_extent, cluster_feature_tile),
            blocks_fc2=ceil_div(self.hidden_size, cluster_feature_tile),
            launch_cluster_cnt_merge_as_preferred=canonical_cluster_count,
        )
        # A safe prologue must end on an FC1 completion-batch boundary.
        minimum_safe_hint = round_up(raw_minimum_hint, self.epi_flag_batches[0])
        if self.hint is None:
            self.hint = minimum_safe_hint
        elif self.hint < minimum_safe_hint:
            raise ValueError(
                f"phase_interleave hint {self.hint} is unsafe with "
                f"fc1_epi_flag_batch={self.epi_flag_batches[0]}; "
                f"minimum legal hint is {minimum_safe_hint}."
            )

    def _resolve_raster_group_n(self, raster_order: str, output_size: int, k_size: int) -> int:
        """The FC12 scheduler's raster_group_n of one GEMM: 0 token-major, 1 output-major, G > 1 grouped bands.

        "grouped": the band's weight slices (band x cluster M tile x K) get 1 / GROUPED_RASTER_L2_FRACTION of the
        device L2, the WGrad grouped-raster budget: G_max = budget // slice bytes (at least 1, at most the output
        blocks); G = the largest divisor of the output block count not above G_max (equal bands), unless that divisor
        is below G_max / 2 (few divisors), then G_max with a narrower last band.  A band covering every output block
        is the token-major order, so it resolves to 0.
        """
        if raster_order == "token_major":
            return 0
        if raster_order == "output_major":
            return 1
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        block_m = self.cluster_shape_mn[0] * self.mma_tiler_mnk[0] // mma_cta_count
        output_blocks = ceil_div(output_size, block_m)
        slice_bytes = block_m * k_size * self.a_dtype.width // 8
        band_max = _current_device_l2_bytes() // GROUPED_RASTER_L2_FRACTION // slice_bytes
        band_max = max(1, min(output_blocks, band_max))
        band = max(d for d in range(1, band_max + 1) if output_blocks % d == 0)
        if band * 2 < band_max:
            band = band_max
        return 0 if band >= output_blocks else band

    def _build_device_workspace(self) -> DeviceWorkspace:
        intermediate_downproj = self.fc2_k
        counter_slot_count = self.token_comm.max_fc1_ready_slot_count

        device_workspace = DeviceWorkspace()
        device_workspace.register(
            self.fc1_output_region,
            self.epilogue.fc1_output_dtype,
            (self.max_tokens, intermediate_downproj),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        device_workspace.register(
            self.fc1_done_counter_region,
            cutlass.Int32,
            (counter_slot_count,),
            buffer_space="local",
            byte_alignment=16,
            reset="tail_reset",
        )
        self._register_shared_workspace(device_workspace)
        self.scheduler.register_device_workspace(device_workspace)
        self.token_comm.register_device_workspace(device_workspace)
        device_workspace.finalize()
        return device_workspace

    def get_aux_output_shapes(self) -> dict:
        """Caller-allocated pool-domain tensors, row-major.

        ``fc1_c`` is the 16-byte-aligned raw FC1 pool, width I for pointwise or 2I for gated.
        ``fc1_activation`` is the routed-activation dispatch pool the caller owns under
        ``external_dispatch_pool``; its base must be 128-byte aligned like the workspace region it
        replaces, and it outlives the workspace so a later WGrad can read it in place.
        ``shared_fc1_c`` is the shared expert's raw gate+up tensor (token order), consumed under ``generate_c``
        with a shared expert; its rows are the tokens in whole 64-token subtiles.
        """
        shapes = {
            "fc1_c": (self.max_tokens, self.intermediate_gateup_size),
            "fc1_activation": (self.max_tokens, self.hidden_size),
        }
        if self.shared_expert:
            shapes["shared_fc1_c"] = (self.shared_token_rows, self.intermediate_gateup_size)
        return shapes

    def get_workspace_sizes(self) -> Tuple[int, int]:
        """Return required local and shared workspace bytes."""
        return self._device_workspace.local_and_shared_bytes

    def topk_reduce_input_region(self) -> dict:
        """Describe the BF16 slot buffer. Ignore masked slots and apply late scores when reducing it."""
        if not self.skip_topk_reduce:
            raise RuntimeError("skip_topk_reduce mode is not enabled")
        name = self.token_comm.pre_reduced_activation_region
        workspace = self._device_workspace
        return {
            "name": name,
            "byte_offset": workspace.offset(name),
            "nbytes": workspace.nbytes(name),
            "shape": workspace.region(name).shape,
            "stride": workspace.stride(name),
            "dtype": "bfloat16",
            "alignment": workspace.byte_alignment(name),
            "apply_routing_weights": not self.apply_topk_at_fc1,
        }

    @property
    def require_zero_workspace_leading_bytes(self) -> Tuple[int, int]:
        return self._device_workspace.require_zero_workspace_leading_bytes

    def name(self) -> str:
        """Canonical encoding of every constexpr: the compiled-kernel cache key.

        Two candidates that differ in any construction knob must produce different names, otherwise a tuning sweep
        silently collapses to whichever one compiled first.
        """

        def dtype_name(dtype: type) -> str:
            return getattr(dtype, "__name__", str(dtype)).lower()

        tile = "x".join(str(dimension) for dimension in self.mma_tiler_mnk)
        cluster = "x".join(str(dimension) for dimension in self.cluster_shape_mn)
        fallback_cluster = (
            "none"
            if self.fallback_cluster_shape_mn is None
            else "x".join(str(dimension) for dimension in self.fallback_cluster_shape_mn)
        )
        epi_flags = "x".join(str(batch) for batch in self.epi_flag_batches)
        output_suffix = "_outf32" if self.output_dtype is cutlass.Float32 else ""
        if self.fc1_projections == 1:
            output_suffix = f"_{self.act_func}_out{dtype_name(self.output_dtype)}"
            if self.tanh_clamp_scale is not None:
                output_suffix += "_" + struct.pack(">f", self.tanh_clamp_scale).hex()
        return (
            f"{'sm107' if self.architecture == 'sm_107' else 'sm100'}_swap_ab_mega_moe_bf16_"
            f"{dtype_name(self.a_dtype)}_{dtype_name(self.b_dtype)}_{dtype_name(self.acc_dtype)}_"
            f"a{self.a_major_mode.name.lower()}_b{self.b_major_mode.name.lower()}_"
            f"e{self.expert_count}_ep{self.world_size}_topk{self.topk}_"
            f"topkidx{dtype_name(self.topk_index_dtype)}_"
            f"h{self.hidden_size}_i{self.intermediate_gateup_size}_gu{self.gate_up_interleave}_"
            f"maxtoken{self.max_tokens_per_rank}_"
            f"tile{tile}_cluster{cluster}_{'2cta' if self.use_2cta_instrs else '1cta'}_"
            f"fallback{fallback_cluster}_prefclusters{self.preferred_cluster_count}_"
            f"fallbackclusters{self.fallback_cluster_count}_"
            f"sched{self.schedule_mode}_hint{self.hint}_pad{self.token_padding_block}x{self.sf_padding_block}_"
            f"work{self.work_id_mode}_"
            f"fc1store{'stg' if self.use_stg_fc1 else 'tma'}_"
            f"fc2store{'tma' if self.epilogue.fc2_use_tma else 'ublk' if self.epilogue.fc2_use_ublk else 'stg'}_"
            f"fc2tmastages{self.epilogue.fc2_tma_stages}_"
            f"epiflag{epi_flags}_clusters{self.launch_cluster_count}_ctas{self.mixed_cga_config.total_cta_cnt}_"
            f"tokeninflag{self.token_in_flag_batch}_tokenback{self.token_back_mode}_"
            f"tokeninsplit{int(self.token_in_stage_split)}_"
            f"comm{'det' if self.deterministic_comm else 'nondet'}_"
            f"genc{int(self.generate_c)}_extpool{int(self.external_dispatch_pool)}_"
            f"combine{self.combine_format.name}_clamp{self.gate_up_clamp}_"
            # The SiTU betas are codegen-time constants, so they must key the compiled kernel.
            f"situ{self.situ_beta}x{self.situ_linear_beta}_"
            f"{'apply_topk_fc1' if self.apply_topk_at_fc1 else 'apply_topk_fc2'}_"
            f"{'inkernel_redg' if self.reduce_topk_in_kernel else 'separate_reduce'}"
            # Suffixes only when enabled, so default kernels keep their name.
            f"{'_bi_v1' if self.batch_invariant else ''}"
            f"{self.epilogue.activation_suffix}"
            f"{output_suffix}"
            f"{'_skiptopk' if self.skip_topk_reduce else ''}"
            f"{'_inputdedup_rank' if self.input_dedup_mode != 'off' else ''}"
            f"{f'_combinededup_cpf{self.token_comm.token_back_copies_per_fill}' if self.combine_dedup else ''}"
            f"{f'_poll{self.token_comm.fc2_done_wait_sleep_max_ns}' if self.combine_dedup else ''}"
            f"{'_fc1om' if self.fc1_raster_group_n == 1 else ''}"
            f"{'_fc2om' if self.fc2_raster_group_n == 1 else ''}"
            f"{f'_fc1g{self.fc1_raster_group_n}' if self.fc1_raster_group_n > 1 else ''}"
            f"{f'_fc2g{self.fc2_raster_group_n}' if self.fc2_raster_group_n > 1 else ''}"
            f"{self._shared_name_suffix()}"
        )

    def aot_compile(self, out_path: Optional[str] = None, **_compile_kwargs):
        """Compile against fake (metadata-only) inputs; ``out_path=None`` returns the in-memory callable.

        Ordinary launches take the full token capacity. BI launches share one live row count across all
        token operands. ``stride_order`` follows the input generator's ``memory_order``, where 0 is the innermost
        axis. Occupancy is a construction-time knob (``launch_cluster_count``), so this entry accepts no occupancy
        argument and tolerates leftover caller kwargs.
        """
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
        from cutlass.cute.typing import AddressSpace, sym_int64
        from cutlass.cutlass_dsl import Int64

        from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost

        def fake_tensor(dtype, shape, stride_order, dynamic_axes, alignment):
            extents = tuple(
                sym_int64(divisibility=math.gcd(int(extent), 128)) if axis in dynamic_axes else extent
                for axis, extent in enumerate(shape)
            )
            return make_fake_compact_tensor(dtype, extents, stride_order=stride_order, assumed_align=alignment)

        tokens = sym_int64() if self.batch_invariant else self.max_tokens_per_rank
        hidden = self.hidden_size
        intermediate_gateup = self.intermediate_gateup_size
        intermediate_downproj = self.fc2_k
        experts = self.local_expert_count
        # A single-projection expert has a fixed weight ABI. Keep the extents
        # static so TVM FFI rejects a packed gate/up bank on this path.
        weight_dynamic_axes = set() if self.fc1_projections == 1 else {0, 2}

        fake_arguments = dict(
            # Swap-AB puts the weights on the MMA A operand, so the token wire dtype is TokenComm's.
            activation=fake_tensor(self.token_comm.activation_dtype, (tokens, hidden), (1, 0), set(), 16),
            topk_indices=fake_tensor(self.topk_index_dtype, (tokens, self.topk), (1, 0), set(), 16),
            topk_scores=fake_tensor(cutlass.Float32, (tokens, self.topk), (1, 0), set(), 4),
            fc1_weight=fake_tensor(
                self.a_dtype, (experts, hidden, intermediate_gateup), (2, 0, 1), weight_dynamic_axes, 16
            ),
            fc2_weight=fake_tensor(
                self.a_dtype, (experts, intermediate_downproj, hidden), (2, 0, 1), weight_dynamic_axes, 16
            ),
            # TopkReduce and the in-kernel REDG both take their output dtype from this tensor.
            output_activation=fake_tensor(
                self.output_dtype,
                (tokens, hidden),
                (1, 0),
                set(),
                REDUCE_OPERAND_ALIGN_BYTES if self.combine_dedup else 16,
            ),
            # Opaque byte workspaces: a bare base pointer, like to_cute_ptr. The 128-byte promise matches the
            # alignment the registered regions assume, so the caller must hand over 128-byte-aligned bases.
            local_workspace=make_ptr(cutlass.Uint8, 0, AddressSpace.gmem, assumed_align=128),
            shared_workspace=make_ptr(cutlass.Uint8, 0, AddressSpace.gmem, assumed_align=128),
            # Placeholder field values: they marshal as runtime scalars. Only max_ranks is constexpr.
            peer_rank_ptr_mapper_host=SymmetricBufferHost(
                base_address=Int64(0),
                offsets=tuple(Int64(0) for _ in range(self.world_size)),
                rank=Int32(0),
                max_ranks=self.world_size,
            ),
            stream=make_fake_stream(),
        )
        if self.deterministic_comm:
            fake_arguments["overflow_flag"] = fake_tensor(cutlass.Int32, (1,), (0,), set(), 4)
        if self.generate_c:
            fake_arguments["fc1_c"] = fake_tensor(
                cutlass.BFloat16, self.get_aux_output_shapes()["fc1_c"], (1, 0), set(), 16
            )
        if self.external_dispatch_pool:
            fake_arguments["fc1_activation"] = fake_tensor(
                self.token_comm.activation_dtype, self.get_aux_output_shapes()["fc1_activation"], (1, 0), set(), 128
            )
        fake_arguments.update(self._shared_fake_arguments(fake_tensor, tokens))

        compiled = cute.compile[cute.EnableTVMFFI(True)](self, **fake_arguments)
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=_aot_symbol_prefix, export_only_tvm_ffi_symbols=True)
        return out_path

    @staticmethod
    def load_compiled(path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[_aot_symbol_prefix]

    def _build_mainloop_and_smem(
        self, problem_desc: ProblemDesc, resolved_impl_desc: ImplDesc
    ) -> Tuple[SwapAbFc12Bf16Mainloop, SmemWorkspace]:
        smem_limit = utils.get_smem_capacity_in_bytes() // self.occupancy
        smem_workspace = SmemWorkspace()
        self.token_comm.register_smem_regions(smem_workspace)
        self.scheduler.register_smem_regions(smem_workspace)
        self.epilogue.register_smem_regions(smem_workspace, **self._shared_smem_kwargs())
        fixed_component_bytes = smem_workspace.estimate_total_bytes()
        alignment_shift_bytes = max(region.byte_alignment for region in smem_workspace.regions())
        mainloop_smem_budget_bytes = smem_limit - fixed_component_bytes - alignment_shift_bytes
        if mainloop_smem_budget_bytes <= 0:
            raise ValueError("Fixed kernel components leave no SMEM budget for the Mainloop.")

        mainloop_impl_desc = ImplDesc({**resolved_impl_desc, "mainloop_smem_budget_bytes": mainloop_smem_budget_bytes})
        mainloop = SwapAbFc12Bf16Mainloop(
            problem_desc, mainloop_impl_desc, fc1_projections=self.fc1_projections
        )

        mainloop.register_smem_regions(smem_workspace)
        smem_workspace.finalize(max_bytes=smem_limit)
        return mainloop, smem_workspace

    def _validate_fixed_pool_tensor(self, tensor: cute.Tensor, dtype, expected_shape) -> None:
        """Pool tensors must cover the configured capacity even for a short live prefix."""
        if cutlass.const_expr(tensor.element_type is not dtype):
            raise TypeError("pool-domain tensor has an unexpected element type.")
        check_tensor_shape("pool-domain tensor", tensor, expected_shape)
        if cutlass.const_expr(isinstance(tensor.stride[1], int) and tensor.stride[1] != 1):
            raise ValueError("pool-domain tensor must be row-major (unit stride on the feature axis).")
        if cutlass.const_expr(isinstance(tensor.stride[0], int) and tensor.stride[0] != expected_shape[1]):
            raise ValueError("pool-domain tensor must be compact (row stride == feature width).")

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,  # (tokens, hidden)
        topk_indices: cute.Tensor,  # (tokens, topk)
        topk_scores: cute.Tensor,  # (tokens, topk)
        fc1_weight: cute.Tensor,  # (local_experts, hidden, intermediate_gateup)
        fc2_weight: cute.Tensor,  # (local_experts, intermediate_downproj, hidden)
        output_activation: cute.Tensor,  # (tokens, hidden)
        local_workspace: cute.Pointer,  # local GMEM byte workspace
        shared_workspace: cute.Pointer,  # symmetric GMEM byte workspace
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
        overflow_flag: Optional[cute.Tensor] = None,  # (1,) Int32; deterministic router output
        fc1_c: Optional[cute.Tensor] = None,  # (pool_token_capacity, physical W1 width) raw FC1
        fc1_activation: Optional[cute.Tensor] = None,  # (pool_token_capacity, hidden) caller-owned dispatch pool
        shared_activation: Optional[cute.Tensor] = None,  # (max_tokens_per_rank, hidden) the shared expert's input
        shared_fc1_weight: Optional[cute.Tensor] = None,  # (1, hidden, intermediate_gateup)
        shared_fc2_weight: Optional[cute.Tensor] = None,  # (1, intermediate_downproj, hidden)
        shared_output: Optional[cute.Tensor] = None,  # (max_tokens_per_rank, hidden) BF16 out, local
        shared_fc1_c: Optional[cute.Tensor] = None,  # (shared token rows, intermediate_gateup) raw gate+up out
    ) -> None:
        """Launch router, fused BF16 MegaMoE compute, and optional TopK reduce."""

        if cutlass.const_expr(self.reduce_shared_output):
            check_reduce_operand_alignment(output_activation=output_activation, shared_output=shared_output)
        elif cutlass.const_expr(self.combine_dedup):
            check_reduce_operand_alignment(output_activation=output_activation)
        self._check_shared_operands(
            dict(
                shared_activation=shared_activation,
                shared_fc1_weight=shared_fc1_weight,
                shared_fc2_weight=shared_fc2_weight,
                shared_output=shared_output,
                shared_fc1_c=shared_fc1_c,
            )
        )

        def rewrite_tensor_shape(tensor: cute.Tensor, shape: Tuple) -> cute.Tensor:
            return cute.make_tensor(tensor.iterator, cute.make_layout(shape, stride=tensor.stride))

        if cutlass.const_expr(topk_indices.element_type is not self.topk_index_dtype):
            raise TypeError(f"topk_indices must be the declared {self.topk_index_dtype}, got {topk_indices.dtype}.")
        if cutlass.const_expr(self.check_output_dtype and output_activation.element_type is not self.output_dtype):
            raise TypeError(f"Expected {self.output_dtype} output_activation.")
        if cutlass.const_expr(self.batch_invariant and topk_scores.element_type is not cutlass.Float32):
            raise TypeError("batch_invariant requires Float32 topk_scores.")
        rows = None if cutlass.const_expr(self.batch_invariant) else self.max_tokens_per_rank
        check_tensor_shape("activation", activation, (rows, self.hidden_size))
        check_tensor_shape("topk_indices", topk_indices, (rows, self.topk))
        check_tensor_shape("topk_scores", topk_scores, (rows, self.topk))
        check_tensor_shape("output_activation", output_activation, (rows, self.hidden_size))
        if cutlass.const_expr(self.batch_invariant):
            check_bi_token_rows(self.max_tokens_per_rank, activation, topk_indices, topk_scores, output_activation)
        for operand_name, operand in (
            ("activation", activation),
            ("fc1_weight", fc1_weight),
            ("fc2_weight", fc2_weight),
        ):
            if cutlass.const_expr(operand.element_type is not cutlass.BFloat16):
                raise TypeError(f"{operand_name} must be BFloat16, got {operand.element_type}.")

        if cutlass.const_expr(self.deterministic_comm and overflow_flag is None):
            raise ValueError("The deterministic router requires a caller-provided overflow_flag tensor.")
        if cutlass.const_expr(not self.deterministic_comm and overflow_flag is not None):
            raise ValueError("overflow_flag is a deterministic-router output; pass None otherwise.")
        if cutlass.const_expr(self.generate_c and fc1_c is None):
            raise ValueError("generate_c requires a caller-provided fc1_c tensor (see get_aux_output_shapes).")
        if cutlass.const_expr(not self.generate_c and fc1_c is not None):
            raise ValueError("fc1_c is only consumed under generate_c; pass None otherwise.")
        if cutlass.const_expr(self.external_dispatch_pool and fc1_activation is None):
            raise ValueError(
                "external_dispatch_pool requires a caller-provided fc1_activation tensor (see get_aux_output_shapes)."
            )
        if cutlass.const_expr(not self.external_dispatch_pool and fc1_activation is not None):
            raise ValueError("fc1_activation is only consumed under external_dispatch_pool; pass None otherwise.")
        if cutlass.const_expr(fc1_c is not None):
            self._validate_fixed_pool_tensor(fc1_c, cutlass.BFloat16, self.get_aux_output_shapes()["fc1_c"])
        if cutlass.const_expr(fc1_activation is not None):
            self._validate_fixed_pool_tensor(
                fc1_activation, self.token_comm.activation_dtype, self.get_aux_output_shapes()["fc1_activation"]
            )

        experts = self.local_expert_count
        hidden = self.hidden_size
        intermediate_gateup = self.intermediate_gateup_size
        intermediate_downproj = self.fc2_k
        check_tensor_shape("fc1_weight", fc1_weight, (experts, hidden, intermediate_gateup))
        check_tensor_shape("fc2_weight", fc2_weight, (experts, intermediate_downproj, hidden))

        router_topk_scores = topk_scores if cutlass.const_expr(self.apply_topk_at_fc1) else None
        local_rank = peer_rank_ptr_mapper_host.rank
        if cutlass.const_expr(self.deterministic_comm):
            self.token_comm.launch_router(
                topk_indices,
                router_topk_scores,
                overflow_flag,
                local_rank,
                local_workspace,
                shared_workspace,
                peer_rank_ptr_mapper_host,
                self._device_workspace,
                stream,
            )
        else:
            self.token_comm.launch_router(
                topk_indices,
                router_topk_scores,
                local_rank,
                local_workspace,
                shared_workspace,
                peer_rank_ptr_mapper_host,
                self._device_workspace,
                stream,
            )

        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_object()
        self._device_workspace.assign_device_members(local_workspace, shared_workspace)
        if cutlass.const_expr(self.external_dispatch_pool):
            activation_pool = fc1_activation
        else:
            activation_pool = self.token_comm.fc1_activation_tensor(self._device_workspace)
        fc1_output = self._device_workspace.tensor(self.fc1_output_region)

        fc1_weight = rewrite_tensor_shape(fc1_weight, (experts, hidden, intermediate_gateup))
        fc2_weight = rewrite_tensor_shape(fc2_weight, (experts, intermediate_downproj, hidden))

        singleton = cutlass.Int32(1)
        token_rows = self.max_tokens

        fc1_a = cute.make_tensor(
            fc1_weight.iterator,
            cute.make_layout(
                (cutlass.Int32(intermediate_gateup), cutlass.Int32(hidden), experts),
                stride=(fc1_weight.stride[2], fc1_weight.stride[1], fc1_weight.stride[0]),
            ),
        )
        fc1_b = cute.make_tensor(
            activation_pool.iterator,
            cute.make_layout(
                (token_rows, cutlass.Int32(hidden), singleton),
                stride=(activation_pool.stride[0], activation_pool.stride[1], 0),
            ),
        )
        fc1_output_gemm = cute.make_tensor(
            fc1_output.iterator,
            cute.make_layout(
                (token_rows, cutlass.Int32(intermediate_downproj), singleton),
                stride=(fc1_output.stride[0], fc1_output.stride[1], 0),
            ),
        )

        experts_fc2, intermediate_fc2, hidden_fc2 = fc2_weight.shape
        fc2_a = cute.make_tensor(
            fc2_weight.iterator,
            cute.make_layout(
                (cutlass.Int32(hidden_fc2), cutlass.Int32(intermediate_fc2), experts_fc2),
                stride=(fc2_weight.stride[2], fc2_weight.stride[1], fc2_weight.stride[0]),
            ),
        )
        fc2_b = fc1_output_gemm
        if cutlass.const_expr(self.generate_c):
            fc1_c_gemm = cute.make_tensor(
                fc1_c.iterator,
                cute.make_layout(
                    (token_rows, cutlass.Int32(intermediate_gateup), singleton),
                    stride=(fc1_c.stride[0], fc1_c.stride[1], 0),
                ),
            )
        else:
            fc1_c_gemm = None
        if cutlass.const_expr(self.reduce_topk_in_kernel):
            pre_reduced_activation = cute.make_tensor(
                output_activation.iterator,
                cute.make_layout(
                    (self.max_tokens_per_rank, 1, hidden),
                    stride=(output_activation.stride[0], output_activation.stride[0], output_activation.stride[1]),
                ),
            )
            pre_reduced_activation_sf = None
        else:
            pre_reduced_activation = self.token_comm.pre_reduced_activation_tensor(self._device_workspace)
            pre_reduced_activation_sf = self.token_comm.pre_reduced_activation_sf_tensor(self._device_workspace)
        if cutlass.const_expr(self.skip_topk_reduce):
            self._route_reset(topk_indices, pre_reduced_activation, None, stream)
        valid_rank_mask = None
        if cutlass.const_expr(self.combine_dedup):
            valid_rank_mask = self.token_comm.valid_rank_mask_tensor(self._device_workspace)

        if cutlass.const_expr(self.token_comm.token_back_push_data):
            fc2_output = self.token_comm.fc2_activation_tensor(self._device_workspace)
        else:
            fc2_output = rewrite_tensor_shape(
                pre_reduced_activation, (pre_reduced_activation.shape[0], pre_reduced_activation.shape[1], hidden)
            )

        self._mainloop.materialize_codegen_members()
        (
            fc1_tma_a_tensor,
            fc1_tma_a_atom,
            fc2_tma_a_tensor,
            fc2_tma_a_atom,
            fc1_tma_b_tensor,
            fc1_tma_b_atom_or_pair,
            fc2_tma_b_tensor,
            fc2_tma_b_atom_or_pair,
        ) = self._mainloop.prepare_tma_load_params(
            fc1_a=fc1_a,
            fc1_b=fc1_b,
            fc2_a=fc2_a,
            fc2_b=fc2_b,
        )

        (fc1_output_tma_atom, fc1_output_tma_tensor, fc2_output_tma_atom, fc2_output_tma_tensor) = (
            self.epilogue.prepare_tma_store_params(fc1_output_gemm, fc2_output)
        )

        # STG hands the epilogue the real GMEM tensor; TMA hands it the fake TMA-domain template.
        if cutlass.const_expr(self.use_stg_fc1):
            fc1_epilogue_output = fc1_output_gemm
        else:
            fc1_epilogue_output = fc1_output_tma_tensor

        # The shared expert runs the same GEMMs on this rank's own tokens, with one expert's weights.
        shared_kernel_args = self._prepare_shared_operands(
            shared_activation, shared_fc1_weight, shared_fc2_weight, shared_output, shared_fc1_c
        )

        grid = self.scheduler.get_grid_shape(max_active_clusters=self.launch_cluster_count)
        self._device_workspace.remove_device_members()
        kernel = self._kernel(
            fc1_tma_a_tensor,
            fc1_tma_a_atom,
            fc2_tma_a_tensor,
            fc2_tma_a_atom,
            fc1_tma_b_tensor,
            fc1_tma_b_atom_or_pair,
            fc2_tma_b_tensor,
            fc2_tma_b_atom_or_pair,
            fc1_output_tma_atom,
            fc1_epilogue_output,
            fc2_output_tma_atom,
            fc2_output_tma_tensor,
            fc2_output,
            (experts, intermediate_gateup, hidden),
            activation,
            pre_reduced_activation,
            pre_reduced_activation_sf,
            peer_rank_ptr_mapper,
            local_rank,
            local_workspace,
            shared_workspace,
            fc1_c_gemm,
            fc1_activation,
            **shared_kernel_args,
        )
        if cutlass.const_expr(self.mixed_cga_config.is_mixed):
            kernel.launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                fallback_cluster=(*self.resolved_fallback_cluster_shape_mn, 1),
                stream=stream,
                min_blocks_per_mp=self.occupancy,
                use_pdl=True,
            )
        else:
            kernel.launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
                min_blocks_per_mp=self.occupancy,
                use_pdl=True,
            )
        if cutlass.const_expr(self.batch_invariant and not self.skip_topk_reduce):
            if output_activation.shape[0] > 0:
                self._topk_reduce(
                    pre_reduced_activation, pre_reduced_activation_sf, output_activation,
                    None if cutlass.const_expr(self.apply_topk_at_fc1) else topk_scores,
                    stream, topk_indices=topk_indices,
                )
        elif cutlass.const_expr(self.combine_dedup):
            reduce_shared = {"shared_term": shared_output} if self.reduce_shared_output else {}
            self._topk_reduce(pre_reduced_activation, valid_rank_mask, output_activation, stream, **reduce_shared)
        elif cutlass.const_expr(not self.reduce_topk_in_kernel and not self.skip_topk_reduce):
            reduce_scores = None if cutlass.const_expr(self.apply_topk_at_fc1) else topk_scores
            reduce_shared = {"shared_term": shared_output} if self.reduce_shared_output else {}
            self._topk_reduce(
                pre_reduced_activation,
                pre_reduced_activation_sf,
                output_activation,
                reduce_scores,
                stream,
                **reduce_shared,
            )

    @cute.kernel
    def _kernel(
        self,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        fc1_tma_b_tensor: cute.Tensor,
        fc1_tma_b_atom_or_pair: TmaAtomOrPair,
        fc2_tma_b_tensor: cute.Tensor,
        fc2_tma_b_atom_or_pair: TmaAtomOrPair,
        fc1_output_tma_atom: Optional[cute.CopyAtom],
        fc1_output_tma_tensor: cute.Tensor,
        fc2_output_tma_atom: Optional[cute.CopyAtom],
        fc2_output_tma_tensor: Optional[cute.Tensor],
        fc2_output: cute.Tensor,
        actual_expert_shape: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        activation: cute.Tensor,
        pre_reduced_activation: cute.Tensor,
        pre_reduced_activation_sf: Optional[cute.Tensor],
        peer_rank_ptr_mapper,
        local_rank: cutlass.Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        fc1_c: Optional[cute.Tensor],
        fc1_activation_pool: Optional[cute.Tensor],
        # Shared expert only (see __call__): TMA load descriptors, store atoms and GEMM-domain outputs.
        shared_tma: Optional[SharedExpertTmaParams] = None,
        shared_fc1_output_tma_atom: Optional[cute.CopyAtom] = None,
        shared_fc1_output: Optional[cute.Tensor] = None,
        shared_fc2_output_tma_atom: Optional[cute.CopyAtom] = None,
        shared_fc2_output_tma_tensor: Optional[cute.Tensor] = None,
        shared_fc2_output: Optional[cute.Tensor] = None,
        shared_fc1_c: Optional[cute.Tensor] = None,
    ):
        """Compose TokenComm, Scheduler, Mainloop, and Epilogue."""
        self._mainloop.materialize_codegen_members()
        storage_type = self._smem_workspace.storage_class()
        smem_allocator = utils.SmemAllocator()
        storage = smem_allocator.allocate(storage_type)
        smem_base = storage.buffer.data_ptr()
        self._device_workspace.assign_device_members(local_workspace, shared_workspace)
        fc1_done_counter = self._device_workspace.tensor(self.fc1_done_counter_region)
        if cutlass.const_expr(isinstance(self.hidden_size, int)):
            hidden = self.hidden_size
        else:
            hidden = actual_expert_shape[2]
        if cutlass.const_expr(isinstance(self.intermediate_gateup_size, int)):
            intermediate_gateup = self.intermediate_gateup_size
        else:
            intermediate_gateup = actual_expert_shape[1]

        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = thread_idx // 32
        block_idx = cute.arch.block_idx()
        active_cluster_m = Int32(self.cluster_shape_mn[0])
        is_fallback_cluster = Boolean(False)
        if cutlass.const_expr(self.mixed_cga_config.is_mixed):
            active_cluster_m, _, _ = cute.arch.block_in_cluster_dim()
            is_fallback_cluster = active_cluster_m == Int32(self.resolved_fallback_cluster_shape_mn[0])
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        cta_coord_in_cluster = (cta_rank_in_cluster, Int32(0), Int32(0))
        linear_cta_idx = block_idx[0] + block_idx[2] * Int32(self.cluster_shape_mn[0])
        token_comm_args = TokenCommArgs(
            activation=activation,
            activation_sf=None,
            pre_reduced_activation=pre_reduced_activation,
            pre_reduced_activation_sf=pre_reduced_activation_sf,
            peer_rank_ptr_mapper=peer_rank_ptr_mapper,
            fc1_activation_pool=fc1_activation_pool,
        )
        self.token_comm.assign_device_members(
            device_workspace=self._device_workspace,
            token_comm_args=token_comm_args,
            local_rank=local_rank,
            linear_cta_idx=linear_cta_idx,
        )
        expert_token_sizes = self.token_comm.local_expert_sizes(self._device_workspace, local_rank)
        token_src_metadata = self.token_comm.token_src_metadata_tensor(self._device_workspace)
        fc2_done_counter = self.token_comm.fc2_done_counter_tensor(self._device_workspace)
        pool_topk_scores = self.token_comm.fc1_topk_scores_tensor(self._device_workspace)

        # Bind the active cluster before deriving the AB pipeline arrival count.
        self._mainloop.assign_device_members(
            self._smem_workspace, smem_base, cta_coord_in_cluster, is_fallback_cluster, hidden, intermediate_gateup
        )
        if cutlass.const_expr(self.gate_up_interleave != 0):
            ab_pipeline = self._mainloop.create_ab_pipeline(self._smem_workspace, smem_base)
            token_pipeline = ab_pipeline
        else:
            ab_pipeline = self._mainloop.create_weight_pipeline(self._smem_workspace, smem_base)
            token_pipeline = self._mainloop.create_token_pipeline(self._smem_workspace, smem_base)
        tma_a_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self._mainloop.num_ab_pipeline_stages
        )
        tma_b_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self._mainloop.num_token_pipeline_stages
        )
        mma_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self._mainloop.num_ab_pipeline_stages
        )
        mma_token_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self._mainloop.num_token_pipeline_stages
        )
        acc_pipeline = self._mainloop.create_acc_pipeline(self._smem_workspace, smem_base)
        tmem_allocator = self._mainloop.create_tmem_allocator(
            self._smem_workspace, smem_base, allocator_warp_id=self.epilogue_warp_ids[0]
        )
        self.scheduler.assign_device_members(
            expert_token_sizes=expert_token_sizes,
            expert_token_prefix_sum=None,
            actual_expert_shape=actual_expert_shape,
            block_idx=block_idx,
            smem_workspace=self._smem_workspace,
            smem_base=smem_base,
            device_workspace=self._device_workspace,
            is_fallback_cluster=is_fallback_cluster,
        )
        scheduler = self.scheduler

        if cutlass.const_expr(self.gate_up_interleave != 0):
            fc1_feature_extent = intermediate_gateup
        else:
            fc1_feature_extent = intermediate_gateup // 2
        fc2_spin_threshold = (fc1_feature_extent + self._mainloop.cta_tile_m - 1) // self._mainloop.cta_tile_m
        kernel_extension = SwapAbFc12Bf16Extension(
            fc1_done_counter_pointer=fc1_done_counter.iterator,
            fc2_spin_threshold=fc2_spin_threshold,
            fc1_ready_counter_pointer=self.token_comm.fc1_ready_counter_pointer(self._device_workspace),
            shared_fc1_done_counter_pointer=self._shared_counter_bindings(),
        )
        shared_tma_a_args, shared_tma_b_args, shared_epilogue_args = self._shared_device_bindings(
            shared_tma,
            shared_fc1_output_tma_atom,
            shared_fc1_output,
            shared_fc2_output_tma_atom,
            shared_fc2_output_tma_tensor,
            shared_fc2_output,
            shared_fc1_c,
        )

        pipeline_init_arrive_mixed_cga(
            self.cluster_shape_mn, self.resolved_fallback_cluster_shape_mn, is_fallback_cluster, is_relaxed=True
        )
        pipeline_init_wait_mixed_cga(
            self.cluster_shape_mn, self.resolved_fallback_cluster_shape_mn, is_fallback_cluster
        )
        finalize_barrier_thread_count = 12 * 32 if self.token_back_mode == "standalone_warps" else 8 * 32
        finalize_barrier = pipeline.NamedBarrier(barrier_id=13, num_threads=finalize_barrier_thread_count)

        if warp_idx == self.scheduler_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.scheduler_register_count)
            iket.range_push("mega.scheduler")
            iket.range_push("scheduler.register_group")
            scheduler.initialize_fallback_group()
            iket.range_pop()
            if cutlass.const_expr(not self.shared_expert):
                # With a shared expert the scheduler takes this wait before its first routed claim instead.
                iket.range_push("scheduler.wait_sizes_ready")
                self.token_comm.wait_for_sizes_ready(self._device_workspace)
                iket.range_pop()
            iket.range_push("scheduler.gen_work")
            work_tile = scheduler.gen_next_work()
            iket.range_pop()
            while work_tile.is_valid_tile:
                iket.range_push("scheduler.publish_work")
                scheduler.publish_work(kernel_extension.prepare_work_tile(work_tile))
                iket.range_pop()
                iket.range_push("scheduler.gen_work")
                work_tile = scheduler.gen_next_work()
                iket.range_pop()
            iket.range_push("scheduler.publish_tail")
            scheduler.publish_work(work_tile)
            scheduler.produce_tail()
            iket.range_pop()
            iket.range_pop()

        if warp_idx == self.tma_a_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            iket.range_push("mega.tma_a")
            sched_consumer = scheduler.make_consumer()
            self._mainloop.run_tma_a(
                fc1_tma_a_tensor=fc1_tma_a_tensor,
                fc1_tma_a_atom=fc1_tma_a_atom,
                fc2_tma_a_tensor=fc2_tma_a_tensor,
                fc2_tma_a_atom=fc2_tma_a_atom,
                ab_pipeline=ab_pipeline,
                ab_pipeline_state=tma_a_pipeline_state,
                sched_consumer=sched_consumer,
                kernel_extension=kernel_extension,
                **shared_tma_a_args,
            )
            iket.range_pop()

        if warp_idx == self.tma_b_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            iket.range_push("mega.tma_b")
            sched_consumer = scheduler.make_consumer()
            self._mainloop.run_tma_b(
                fc1_tma_b_tensor=fc1_tma_b_tensor,
                fc1_tma_b_atom_or_pair=fc1_tma_b_atom_or_pair,
                fc2_tma_b_tensor=fc2_tma_b_tensor,
                fc2_tma_b_atom_or_pair=fc2_tma_b_atom_or_pair,
                ab_pipeline=token_pipeline,
                ab_pipeline_state=tma_b_pipeline_state,
                sched_consumer=sched_consumer,
                kernel_extension=kernel_extension,
                fc1_done_counter_pointer=fc1_done_counter.iterator,
                fc2_spin_threshold=fc2_spin_threshold,
                **shared_tma_b_args,
            )
            iket.range_pop()

        if warp_idx == self.mma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            iket.range_push("mega.mma")
            sched_consumer = scheduler.make_consumer()
            if cutlass.const_expr(self.gate_up_interleave != 0):
                self._mainloop.run_mma(
                    tmem_allocator=tmem_allocator,
                    ab_pipeline=ab_pipeline,
                    ab_pipeline_state=mma_pipeline_state,
                    acc_pipeline=acc_pipeline,
                    sched_consumer=sched_consumer,
                )
            else:
                self._mainloop.run_mma_split(
                    tmem_allocator=tmem_allocator,
                    weight_pipeline=ab_pipeline,
                    weight_pipeline_state=mma_pipeline_state,
                    token_pipeline=token_pipeline,
                    token_pipeline_state=mma_token_pipeline_state,
                    acc_pipeline=acc_pipeline,
                    sched_consumer=sched_consumer,
                )
            iket.range_pop()

        if warp_idx < len(self.epilogue_warp_ids):
            cute.arch.warpgroup_reg_alloc(self.epilogue_register_count)
            iket.range_push("mega.epilogue")
            sched_consumer = scheduler.make_consumer()
            tmem_allocator.allocate(self._mainloop.num_tmem_alloc_cols)
            tmem_allocator.wait_for_alloc()
            tmem_pointer = tmem_allocator.retrieve_ptr(self.acc_dtype)
            self.epilogue.run(
                self._smem_workspace,
                smem_base,
                tmem_pointer,
                acc_pipeline,
                sched_consumer,
                kernel_extension,
                fc1_output_tma_atom,
                fc1_output_tma_tensor,
                fc2_output_tma_atom,
                fc2_output_tma_tensor,
                fc2_output,
                fc1_done_counter,
                thread_idx,
                topk_scores=pool_topk_scores,
                token_src_metadata=token_src_metadata,
                fc2_done_counter=fc2_done_counter,
                peer_rank_ptr_mapper=peer_rank_ptr_mapper,
                fc1_c=fc1_c,
                combine_output=pre_reduced_activation if self.combine_dedup else None,
                local_rank=local_rank if self.combine_dedup else None,
                **shared_epilogue_args,
            )
            tmem_allocator.relinquish_alloc_permit()
            tmem_allocator.free(tmem_allocator.retrieve_ptr(self.acc_dtype), self._mainloop.num_tmem_alloc_cols)
            iket.range_pop()
            finalize_barrier.arrive_unaligned()

        if warp_idx >= Int32(self.transfer_warp_idx_start):
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            if warp_idx < Int32(self.token_in_end_warp_idx):
                iket.range_push("mega.token_in")
                self.token_comm.token_in(self._smem_workspace, smem_base)
                iket.range_pop()
                if cutlass.const_expr(
                    self.token_comm.token_back_enabled and self.token_back_mode != "standalone_warps"
                ):
                    iket.range_push("mega.token_back")
                    self.token_comm.token_back(self._smem_workspace, smem_base)
                    iket.range_pop()
                finalize_barrier.arrive_and_wait()
                iket.range_push("mega.tail_reset")
                self.token_comm.reset_tail()
                iket.range_pop()
            elif cutlass.const_expr(self.token_back_mode == "standalone_warps"):
                iket.range_push("mega.token_back_standalone")
                self.token_comm.token_back(self._smem_workspace, smem_base)
                iket.range_pop()
                finalize_barrier.arrive_unaligned()
        self.token_comm.remove_device_members()
        self._device_workspace.remove_device_members()


class SwapAbMegaMoeBf16PtwKernel(SwapAbMegaMoeBf16Kernel):
    """BF16 single-projection forward with the MXFP8 PTW activation descriptor."""

    fc1_projections = 1

    @classmethod
    def from_kwargs(
        cls, *, static_expert_shape: Tuple[int, int, int], world_size: int, local_rank: int,
        num_topk: int, max_tokens_per_rank: int, max_recv_size_per_rank: int, hidden: int,
        launch_cluster_count: int, act_func: str = "srelu", tanh_clamp_scale: Optional[float] = None,
        mma_tiler_mnk: tuple = (256, 128, 64), cluster_shape_mnk: tuple = (2, 1, 1),
        use_2cta_instrs: bool = True, group_hint: Optional[int] = None, schedule_policy: str = "grouped",
        load_balance_mode: str = "static", token_padding_block: int = 128, sf_padding_block: int = 128,
        token_back_mode: str = "epi_warps", epi_flag_batches: tuple = (1, 1), token_in_flag_batch: int = 1,
        generate_c: bool = True, use_stg_fc1: bool = False, fc2_use_bulk: bool = False,
        combine_format: Optional[CombineFormat] = None, topk_index_dtype: type = cutlass.Int32,
        apply_topk_at_fc1: bool = True, output_dtype: type = cutlass.BFloat16,
        batch_invariant: bool = False, is_inference: bool = False,
    ) -> "SwapAbMegaMoeBf16PtwKernel":
        """Use the PTW shape (local experts, I, H) and BF16 scheduling defaults."""
        local_experts, intermediate, width = static_expert_shape
        if hidden != width:
            raise ValueError("hidden must equal static_expert_shape[2].")
        # The BF16 launcher gets its rank from the peer mapper and reserves every route.
        if not 0 <= local_rank < world_size:
            raise ValueError("local_rank must be in [0, world_size).")
        if max_recv_size_per_rank != world_size * max_tokens_per_rank * num_topk:
            raise ValueError("BF16 max_recv_size_per_rank must cover every route without truncation.")
        if len(cluster_shape_mnk) != 3 or cluster_shape_mnk[2] != 1:
            raise ValueError("cluster_shape_mnk must have K=1.")
        if load_balance_mode not in ("static", "atomic_counter"):
            raise ValueError("load_balance_mode must be 'static' or 'atomic_counter'.")
        problem = ProblemDesc(dict(
            expert_count=world_size * local_experts, intermediate_gateup_size=intermediate, hidden_size=hidden,
            a_major_mode=OperandMajorMode.K, b_major_mode=OperandMajorMode.K,
            combine_format=CombineFormat.parse("bf16") if combine_format is None else combine_format,
            world_size=world_size, topk=num_topk, topk_index_dtype=topk_index_dtype,
            max_tokens_per_rank=max_tokens_per_rank, apply_topk_at_fc1=apply_topk_at_fc1,
            output_dtype=output_dtype, batch_invariant=batch_invariant,
        ))
        impl = ImplDesc(dict(
            act_func=act_func, tanh_clamp_scale=tanh_clamp_scale, mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mn=cluster_shape_mnk[:2], use_2cta_instrs=use_2cta_instrs,
            schedule_policy=(schedule_policy, group_hint), launch_cluster_count=launch_cluster_count,
            work_id_mode="grid_stride" if load_balance_mode == "static" else "atomic_counter",
            token_padding_block=token_padding_block, sf_padding_block=sf_padding_block,
            token_back_mode=token_back_mode, epi_flag_batches=epi_flag_batches, token_in_flag_batch=token_in_flag_batch,
            generate_c=generate_c, external_dispatch_pool=batch_invariant,
            use_stg_fc1=use_stg_fc1, fc2_use_bulk=fc2_use_bulk, reduce_topk_in_kernel=False,
        ))
        return cls(problem, impl, is_inference=is_inference)


__all__ = ["SwapAbMegaMoeBf16Kernel", "SwapAbMegaMoeBf16PtwKernel"]
