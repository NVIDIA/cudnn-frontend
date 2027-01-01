# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Full MegaMoE (multi-rank) mxfp8 GLU training-forward kernel."""

from typing import Any, Literal, Optional, Tuple, Type

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64

from ......api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.mxfp8_col_requant import Mxfp8ColRequant
from ......helpers.route_reset import ClearInvalidRoutes
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.ptx_helpers import nanosleep
from ......helpers.topk_reduce import TopkReduce
from ......helpers.training_dispatch import training_rank_mode
from ......helpers.training_fwd_batch_invariant import (
    StaticTrainingFwd,
    activation_suffix,
    training_fwd_activation,
    validate_training_fwd_batch_invariant,
)
from ......helpers.utils import ceil_div, round_up
from ......quant_def import CombineFormat, QuantKind
from ......communication.nvlink_domain.token_comm_deterministic import TokenCommDeterministic, resolve_receive_limit
from ......helpers.discrete_weight import (
    WeightStorageMode,
    discrete_weight_descriptor_workspace_alignment,
    discrete_weight_descriptor_workspace_size,
)
from .glu_mxfp8_fc12_kernel import Sm100Mxfp8GluFc12Kernel
from .x_columns import issue_column_slice, save_column_tile


_AB_DTYPE_TO_QUANT_KIND = {cutlass.Float8E4M3FN: QuantKind.mxfp8_e4m3, cutlass.Float8E5M2: QuantKind.mxfp8_e5m2}
_QUANT_KIND_TO_DTYPES = {
    str(QuantKind.mxfp8_e4m3): (cutlass.Float8E4M3FN, cutlass.Float8E4M3FN),
    str(QuantKind.mxfp8_e5m2): (cutlass.Float8E5M2, cutlass.Float8E5M2),
    str(QuantKind.mxfp4_mxfp8): (cutlass.Float8E4M3FN, cutlass.Float4E2M1FN),
}

# TVM-FFI export symbol for the AOT-compiled callable (consumed by ``tester.compiler``).
_aot_symbol_prefix = "blackwell_mega_moe_glu_mxfp8_aot"


class Sm100MegaMoEMxfp8GluKernel(Sm100Mxfp8GluFc12Kernel, KernelClass):
    """Multi-rank MegaMoE wrapper around the lean mxfp8 GLU FC12 kernel."""

    topk_reduce_counter_region = "blackwell.glu_mxfp8.mega.topk_reduce_counters"
    backward_state_region = "blackwell.glu_mxfp8.mega.backward_state"
    fc1_output_region = "blackwell.glu_mxfp8.mega.fc1_output"
    fc1_output_sf_region = "blackwell.glu_mxfp8.mega.fc1_output_sf"
    fc1_done_counter_region = "blackwell.glu_mxfp8.mega.fc1_done_counter"
    sched_work_id_region = "blackwell.glu_mxfp8.mega.sched_work_id"
    col_quant_sizes_region = "blackwell.glu_mxfp8.mega.col_quant_expert_token_sizes"
    dispatch_complete_region = "blackwell.glu_mxfp8.mega.column_dispatch_complete"
    col_quant_previous_sizes_region = "blackwell.glu_mxfp8.mega.col_quant_previous_expert_token_sizes"
    weight_descriptor_region = "blackwell.glu_mxfp8.mega.weight_descriptors"

    # Reserved on top of the exact token_comm/sched SMEM to cover smem.allocate inter-allocation
    # alignment padding that _compute_stages does not model (see _smem_misc_budget_bytes).
    _SMEM_ALLOC_MARGIN = 2048

    @classmethod
    def problem_desc_require(cls):
        return {
            "expert_count": StaticOrRuntimeIntegerType,
            "intermediate_gateup_size": StaticOrRuntimeIntegerType,
            "hidden_size": StaticOrRuntimeIntegerType,
            "quant_kind": str,
            "dispatch_dtype": OptionalRequirement(str),
            "combine_format": CombineFormat,
            "world_size": int,
            "local_rank": int,
            "topk": int,
            "max_tokens_per_rank": int,
            # Logical route limit L (legacy mode); optional once data_token_capacity is given.
            "max_recv_size_per_rank": OptionalRequirement(int),
            # Physical receive-pool rows P; selects the physical capacity mode.
            "data_token_capacity": OptionalRequirement(Optional[int]),
            "gate_up_clamp": Optional[float],
            "bf16_swiglu_io": OptionalRequirement(bool),
            "rank_bf16": OptionalRequirement(bool),
            "batch_invariant": OptionalRequirement(bool),
            "apply_topk_at_fc1": OptionalRequirement(bool),
            "legacy_activation": OptionalRequirement(bool),
            "swiglu_alpha": OptionalRequirement(Optional[float]),
            "swiglu_beta": OptionalRequirement(Optional[float]),
            "situ_beta": OptionalRequirement(Optional[float]),
            "situ_linear_beta": OptionalRequirement(Optional[float]),
        }

    @classmethod
    def impl_desc_require(cls):
        return {
            "mma_tiler_mnk": tuple,
            "cluster_shape_mnk": tuple,
            "use_2cta_instrs": bool,
            "group_hint": int,
            "schedule_mode": OptionalRequirement(str),
            "token_padding_block": int,
            "sf_padding_block": int,
            "load_balance_mode": str,
            "force_static_sched": bool,
            "clc_bundle_size": Optional[int],
            "num_sched_stages": Optional[int],
            "acc_dtype": type,
            "sf_vec_size": int,
            "launch_cluster_count": int,
            "drop_on_overflow": bool,
            "fc2_in_kernel_topk_reduce": bool,
            "topk_reduce_persistent": OptionalRequirement(bool),
            "skip_topk_reduce": OptionalRequirement(bool),
            "token_back_mode": str,
            "epi_flag_batch": tuple,
            "flag_batch": int,
            "generate_c": bool,
            "use_stg_fc1": bool,
            "use_stg_fc1_c": OptionalRequirement(bool),
            "gate_up_interleaved": OptionalRequirement(bool),
            "act_func": str,
            "fc2_use_bulk": bool,
            "fc2_share_epilogue_smem": OptionalRequirement(bool),
            "raster_group_n": OptionalRequirement(tuple),
            "fc2_tma_stages": OptionalRequirement(int),
            "fc1_c_stages": OptionalRequirement(int),
            "fc2_bulk_ring": OptionalRequirement(int),
            "fc2_row_skew_bytes": OptionalRequirement(int),
            "ab_direct_wait": OptionalRequirement(bool),
            "rotate_scale_tmem": OptionalRequirement(bool),
            "cache_weight_last": OptionalRequirement(bool),
            "cache_activation_first": OptionalRequirement(bool),
            "early_weight_scale": OptionalRequirement(bool),
            "separate_scale_barrier": OptionalRequirement(bool),
            "dedicated_scale_warp": OptionalRequirement(bool),
            "mma_k_unroll": OptionalRequirement(int),
            "evict_saved_gate_up": OptionalRequirement(bool),
            "warp_output_tma": OptionalRequirement(bool),
            "compact_output_tma": OptionalRequirement(bool),
            "warp_gate_tma": OptionalRequirement(bool),
            "fc1_unroll": OptionalRequirement(bool),
            "defer_fc2_remote": OptionalRequirement(bool),
            "enable_col_quant": OptionalRequirement(bool),
            "dispatch_quant_stages": OptionalRequirement(int),
            "x_column_tile_width": OptionalRequirement(int),
            "x_column_stages": OptionalRequirement(int),
            "dispatch_rows_per_warp": OptionalRequirement(int),
            "dispatch_tile_quant": OptionalRequirement(bool),
            "dispatch_prefix_parts": OptionalRequirement(int),
            "combine_vector_bytes": OptionalRequirement(int),
            "epilogue_registers": OptionalRequirement(int),
            "fc2_prefetch_peer": OptionalRequirement(bool),
            "fc2_wait_at_reuse": OptionalRequirement(bool),
            "fc2_unroll": OptionalRequirement(int),
            "expert_splits": OptionalRequirement(int),
            "router_push_stripes": OptionalRequirement(int),
            "router_warp_prefix": OptionalRequirement(bool),
            "dedup_parallel_scales": OptionalRequirement(bool),
            "packed_row_cvt": OptionalRequirement(bool),
            "packed_col_cvt": OptionalRequirement(bool),
            "dedup_inplace": OptionalRequirement(bool),
            "dedup_defer_writes": OptionalRequirement(bool),
            "dedup_prefetch_next": OptionalRequirement(bool),
            "dedup_save_first": OptionalRequirement(bool),
            "dedup_refill_before_fanout": OptionalRequirement(bool),
            "pair_stage_trace": OptionalRequirement(bool),
            "dedup_single_store": OptionalRequirement(bool),
            "dispatch_register_pull": OptionalRequirement(bool),
            "column_warps": OptionalRequirement(int),
            "retired_gemm_columns": OptionalRequirement(str),
            "retired_gemm_trace": OptionalRequirement(bool),
            "receive_row_trace": OptionalRequirement(bool),
            "retired_gemm_warps": OptionalRequirement(int),
            "retired_gemm_smem": OptionalRequirement(bool),
            "retired_gemm_io": OptionalRequirement(str),
            "pdl_columns": OptionalRequirement(bool),
            "pdl_tile_columns": OptionalRequirement(bool),
            "fc1_fuse_columns": OptionalRequirement(bool),
            "fc1_column_redux": OptionalRequirement(bool),
            "async_ready": OptionalRequirement(tuple),
            "token_back_chunk_bytes": OptionalRequirement(int),
            "token_back_pacing": OptionalRequirement(bool),
            "token_back_after_dispatch_percent": OptionalRequirement(int),
            "dispatch_warps": OptionalRequirement(int),
            "input_dedup_mode": OptionalRequirement(str),
            "dispatch_quant_chunk_elements": OptionalRequirement(int),
            "col_quant_num_ctas": OptionalRequirement(int),
            "weight_storage_mode": OptionalRequirement(str),
            "phase_interleave_prologue_tiles": OptionalRequirement(Optional[int]),
            "phase_interleave_defer_consumers_until_full": OptionalRequirement(bool),
            "phase_interleave_fuse_ready_probe_and_producer_claim": OptionalRequirement(bool),
            "fc2_m_group": OptionalRequirement(int),
            "token_in_async_flags": OptionalRequirement(bool),
            "epi_reg_cnt": OptionalRequirement(Optional[int]),
            "task_reg_cnt": OptionalRequirement(int),
            "backward_state_bytes": OptionalRequirement(int),
            "ring_slots": OptionalRequirement(int),
            "fc1_pass": OptionalRequirement(str),
        }

    def name(self) -> str:
        return (
            f"sm100_megamoe_glu_{self.quant_kind}_m{self.mma_tiler_mnk[0]}n{self.mma_tiler_mnk[1]}"
            f"k{self.mma_tiler_mnk[2]}_e{self.expert_count}_ep{self.world_size}_topk{self.topk}_"
            f"h{self.hidden_size}_i{self.intermediate_gateup_size}_combine{self.combine_format}_"
            f"clamp{self.gate_up_clamp}_"
            f"tokenback{self.token_back_mode}_hint{self.group_hint}_"
            f"epi{self.epi_flag_batch[0]}x{self.epi_flag_batch[1]}_tif{self.flag_batch}_"
            f"deterministic_mtpr{self.max_tokens_per_rank}_mrpr{self.max_recv_size_per_rank}_"
            f"drop{int(self.drop_on_overflow)}_lc{self.launch_cluster_count}_"
            f"genc{int(self.generate_c)}_topkfc1{int(self.apply_topk_in_fc1)}_"
            f"fc2bulk{int(self.fc2_use_bulk)}x{self.fc2_tma_stages}_"
            f"redtopk{int(self.reduce_topk_in_kernel)}_"
            f"weight{self.weight_storage_mode}"
            + ("_cluster2x2" if self.cluster_shape_mn == (2, 2) else "")
            + (f"_bf16dispatch{self.token_comm.dispatch_quant_stages}x{self.token_comm.dispatch_quant_chunk_elements}"
               if self.token_comm.bf16_dispatch else "")
            + (f"_pushring{self.fc2_bulk_ring}" if self.fc2_bulk_ring > 1 else "")
            + ("_shareepi" if self.fc2_share_epilogue_smem else "")
            + (f"_fc2skew{self.fc2_row_skew_bytes}" if self.fc2_row_skew_bytes else "")
            + ("_abwait" if self.ab_direct_wait else "")
            + ("_sfrotate" if self.rotate_scale_tmem else "")
            + ("_keepb" if self.cache_weight_last else "")
            + ("_streama" if self.cache_activation_first else "")
            + ("_sfearly" if self.early_weight_scale else "")
            + ("_sfring" if self.separate_scale_barrier else "")
            + ("_sfwarp" if self.dedicated_scale_warp else "")
            + ("_evictc" if self.evict_saved_gate_up else "")
            + ("_warpd" if self.warp_output_tma else "")
            + ("_compactd" if self.compact_output_tma else "")
            + ("_warpc" if self.warp_gate_tma else "")
            + ("_fc1unroll" if self.fc1_unroll else "")
            + ("_fc2drain" if self.defer_fc2_remote else "")
            + (f"_cstages{self.fc1_c_stages}" if self.fc1_c_stages > 1 else "")
            + (f"_kunroll{self.mma_k_unroll}" if self.mma_k_unroll != 1 else "")
            + (f"_raster{self.raster_group_n[0]}x{self.raster_group_n[1]}" if self.raster_group_n != (0, 0) else "")
            + ("_atomicwork" if self.load_balance_mode == "atomic_counter" else "")
            + (f"_pullrows{self.token_comm.dispatch_rows_per_warp}" if self.token_comm.dispatch_rows_per_warp > 1 else "")
            + ("_regpull" if self.token_comm.dispatch_register_pull else "")
            + (f"_dispatchwarps{len(self.dispatch_warp_id)}" if len(self.dispatch_warp_id) != 4 else "")
            + (f"_expertsplits{self.expert_splits}" if self.expert_splits != 1 else "")
            + (f"_routerstripes{self.token_comm._router.router_push_stripes}" if self.token_comm._router.router_push_stripes != 1 else "")
            + ("_routerwarpprefix" if self.token_comm._router.router_warp_prefix else "")
            + ("_tileq" if self.token_comm.dispatch_tile_quant else "")
            + (f"_prefix{self.dispatch_prefix_parts}" if self.dispatch_prefix_parts else "")
            + (f"_redvec{self.combine_vector_bytes}" if self.combine_vector_bytes != 16 else "")
            + (f"_epiregs{self.epilogue_registers}" if self.epilogue_registers else "")
            + ("_fc2peer" if self.fc2_prefetch_peer else "")
            + ("_fc2reusewait" if self.fc2_wait_at_reuse else "")
            + (f"_fc2unr{self.fc2_unroll}" if self.fc2_unroll != 1 else "")
            + ("_parallelscales" if self.token_comm.dedup_parallel_scales else "")
            + ("_packrow" if self.token_comm.packed_row_cvt else "")
            + ("_packcol" if self.packed_col_cvt else "")
            + ("_inplacefp8" if self.token_comm.dedup_inplace else "")
            + ("_deferunique" if self.token_comm.dedup_defer_writes else "")
            + ("_nextunique" if self.token_comm.dedup_prefetch_next else "")
            + ("_savefirst" if self.token_comm.dedup_save_first else "")
            + ("_earlyrefill" if self.token_comm.dedup_refill_before_fanout else "")
            + ("_pairtrace" if self.token_comm.pair_stage_trace else "")
            + ("_singleout" if self.token_comm.dedup_single_store else "")
            + (f"_xcol{self.x_column_tile_width}s{self.x_column_stages}" if self.x_column_tile_width or self.x_column_stages else "")
            + (f"_colwarps{self.column_warps}" if self.column_warps else "")
            + (f"_gemmcols{self.retired_gemm_columns}{self.retired_gemm_warps}" if self.retired_gemm_columns != "off" else "")
            + ("_operandtrace" if self.retired_gemm_trace else "")
            + ("_rxrowtrace" if self.token_comm.receive_row_trace else "")
            + ("_retiredldm" if self.retired_gemm_smem else "")
            + (f"_retired{self.retired_gemm_io}" if self.retired_gemm_io != "warp" else "")
            + ("_pdl_columns" if self.pdl_columns else "")
            + ("_pdltile" if self.pdl_tile_columns else "")
            + ("_fc1colredux" if self.fc1_column_redux else "")
            + (f"_async{int(self.async_ready[0])}{int(self.async_ready[1])}" if any(self.async_ready) else "")
            + ("_fc1cols" if self.fc1_fuse_columns else "")
            + (f"_pushbytes{self.token_comm.token_back_chunk_bytes}" if self.token_comm.token_back_chunk_bytes else "")
            + ("_unpaced" if not self.token_comm.token_back_pacing else "")
            + (f"_rxgate{self.token_comm.token_back_after_dispatch_percent}" if self.token_comm.token_back_after_dispatch_percent else "")
            + (f"_ordered{self.token_comm.dispatch_quant_stages}x{self.token_comm.dispatch_quant_chunk_elements}"
               if self.token_comm.input_dedup_mode == "unique_list" and not self.token_comm.bf16_dispatch else "")
            + (f"_inputdedup_{self.token_comm.input_dedup_mode}" if self.token_comm.input_dedup_mode != "off" else "")
            + activation_suffix(self.activation_variant)
            + ("_persistent" if self.topk_reduce_persistent else "")
            + ("_bf16swiglu" if self.bf16_swiglu_io else "")
            + ("_rankbf16" if self.rank_bf16 else "")
            + (f"_{self.fc1_pass}" if self.fc1_pass != "save" else "")
            + (f"_ring{self.ring_slots}" if self.ring_slots else "")
            + (f"_bwdstate{self.backward_state_bytes}" if self.backward_state_bytes else "")
            + ("_stgfc11" if self.use_stg_fc1 else "")
            + ("_stgfc1c1" if self.use_stg_fc1_c else "")
            + ("" if self.gate_up_interleaved else "_gusplit")
            + ("_bi_v1_mxq2" if self.batch_invariant else "")
            + (f"_cqctas{self._col_quant_num_ctas}" if self.batch_invariant and self.enable_col_quant and self._col_quant_num_ctas > 0 else "")
            + (f"_pool{self.pool_token_capacity}" if self.token_comm.physical_capacity_mode else "")
            + ("_skiptopk" if self.skip_topk_reduce else "")
            + ("_clearcoltail1" if self.enable_col_quant else "")
            + (f"_lb{self.load_balance_mode}" if self.load_balance_mode != "static" else "")
            + (
                f"_sched{self.schedule_mode}"
                f"_pro{self.phase_interleave_prologue_tiles}"
                f"_defer{int(self.phase_interleave_defer_consumers_until_full)}"
                f"_fuse{int(self.phase_interleave_fuse_ready_probe_and_producer_claim)}"
                f"_mgrp{self.fc2_m_group}"
                if self.schedule_mode != "grouped"
                else ""
            )
            + ("_asyncflag" if self.token_in_async_flags else "")
            + (f"_reg{self.epi_reg_cnt}x{self.task_reg_cnt}" if self.epi_reg_cnt is not None else "")
        )

    def aot_compile(self, out_path: Optional[str] = None, **_compile_kwargs):
        """Compile against fake (metadata-only) inputs; ``out_path=None`` returns the in-memory callable."""
        import math

        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
        from cutlass.cute.typing import AddressSpace, sym_int64

        from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost

        def fake_tensor(dtype, shape, stride_order, dynamic_axes, alignment):
            extents = tuple(
                sym_int64(divisibility=math.gcd(int(extent), 128)) if axis in dynamic_axes else int(extent)
                for axis, extent in enumerate(shape)
            )
            return make_fake_compact_tensor(dtype, extents, stride_order=stride_order, assumed_align=alignment)

        tokens = 1 if self.batch_invariant else self.max_tokens_per_rank
        aux_shapes = self.get_aux_output_shapes()
        hidden = self.hidden_size
        intermediate_gateup = self.intermediate_gateup_size
        intermediate_downproj = intermediate_gateup // 2
        experts = self.num_experts_per_rank
        sf_vec_size = self.sf_vec_size
        fc1_weight_sf_columns = round_up(intermediate_gateup, 128) * round_up(hidden // sf_vec_size, 4)
        fc2_weight_sf_columns = round_up(hidden, 128) * round_up(intermediate_downproj // sf_vec_size, 4)
        output_dtype = cutlass.BFloat16
        # Weight SF and activation SF share the E8M0 block-scale dtype for mxfp8.
        weight_sf_dtype = self.token_comm.activation_sf_dtype
        if self.weight_storage_mode == "discrete":
            fc1_weight_arg = make_ptr(
                Int64, 0, AddressSpace.gmem, assumed_align=8
            )
            fc1_weight_sf_arg = make_ptr(
                Int64, 0, AddressSpace.gmem, assumed_align=8
            )
            fc2_weight_arg = make_ptr(
                Int64, 0, AddressSpace.gmem, assumed_align=8
            )
            fc2_weight_sf_arg = make_ptr(
                Int64, 0, AddressSpace.gmem, assumed_align=8
            )
        else:
            if self.is_w4a8:
                fc1_weight_arg = fake_tensor(
                    cutlass.Uint8,
                    (experts, intermediate_gateup, hidden // 2),
                    (2, 1, 0),
                    {0, 1},
                    16,
                )
            else:
                fc1_weight_arg = fake_tensor(
                    self.ab_dtype,
                    (experts, hidden, intermediate_gateup),
                    (2, 0, 1),
                    {0, 2},
                    16,
                )
            fc1_weight_sf_arg = fake_tensor(
                weight_sf_dtype,
                (experts, fc1_weight_sf_columns),
                (1, 0),
                {0},
                16,
            )
            if self.is_w4a8:
                fc2_weight_arg = fake_tensor(
                    cutlass.Uint8,
                    (experts, hidden, intermediate_downproj // 2),
                    (2, 1, 0),
                    {0, 1},
                    16,
                )
            else:
                fc2_weight_arg = fake_tensor(
                    self.ab_dtype,
                    (experts, intermediate_downproj, hidden),
                    (2, 0, 1),
                    {0, 2},
                    16,
                )
            fc2_weight_sf_arg = fake_tensor(
                weight_sf_dtype,
                (experts, fc2_weight_sf_columns),
                (1, 0),
                {0},
                16,
            )

        fake_arguments = dict(
            activation=fake_tensor(self.token_comm.wire_dtype, (tokens, hidden), (1, 0), {0}, 16),
            activation_sf=None if self.token_comm.bf16_dispatch else fake_tensor(
                self.token_comm.activation_sf_dtype,
                (tokens, self.token_comm.activation_sf_hidden_padded),
                (1, 0),
                {0},
                16,
            ),
            topk_indices=fake_tensor(cutlass.Int32, (tokens, self.topk), (1, 0), {0}, 16),
            topk_scores=fake_tensor(cutlass.Float32, (tokens, self.topk), (1, 0), {0}, 4),
            fc1_weight=fc1_weight_arg,
            fc1_weight_sf=fc1_weight_sf_arg,
            fc2_weight=fc2_weight_arg,
            fc2_weight_sf=fc2_weight_sf_arg,
            output_activation=fake_tensor(output_dtype, (tokens, hidden), (1, 0), {0}, 16),
            overflow_flag=fake_tensor(cutlass.Int32, (1,), (0,), set(), 4),
            local_workspace=make_ptr(cutlass.Uint8, 0, AddressSpace.gmem, assumed_align=128),
            shared_workspace=make_ptr(cutlass.Uint8, 0, AddressSpace.gmem, assumed_align=128),
            peer_rank_ptr_mapper_host=SymmetricBufferHost(
                base_address=Int64(0),
                offsets=tuple(Int64(0) for _ in range(self.world_size)),
                rank=Int32(0),
                max_ranks=self.world_size,
            ),
            stream=make_fake_stream(),
        )
        if self.generate_c:
            fake_arguments["fc1_c"] = fake_tensor(output_dtype, aux_shapes["fc1_c"], (1, 0), set(), 16)
        else:
            fake_arguments["fc1_c"] = None

        if self.enable_col_quant and self.fc1_pass != "checkpoint":
            # Local integration ABI: col_quant_data is contiguous (token, hidden);
            # col_quant_sf is flat concat_e [hidden_atom][token_atom] E8M0 bytes.
            fake_arguments["col_quant_data"] = fake_tensor(
                self.ab_dtype, aux_shapes["col_quant_data"], (1, 0), set(), 16
            )
            fake_arguments["col_quant_sf"] = fake_tensor(
                cutlass.Uint8, aux_shapes["col_quant_sf"], (0,), set(), 16
            )
        else:
            fake_arguments["col_quant_data"] = None
            fake_arguments["col_quant_sf"] = None

        if self.topk_reduce_persistent:
            fake_arguments["num_valid_tokens"] = fake_tensor(cutlass.Int32, (1,), (0,), set(), 4)
        entry = self if self.topk_reduce_persistent else StaticTrainingFwd(self)
        if self.fc1_fuse_columns:
            fake_arguments["post_act_data"] = fake_tensor(
                self.ab_dtype, aux_shapes["post_act_data"], (1, 0), set(), 16)
            fake_arguments["post_act_sf"] = fake_tensor(
                cutlass.Uint8, aux_shapes["post_act_sf"], (0,), set(), 16)
            # Static column-saving and persistent launches have distinct TVM-FFI signatures.
            entry = self._forward if self.topk_reduce_persistent else self.forward_with_fc2_columns
        compiled = cute.compile[cute.EnableTVMFFI(True)](entry, **fake_arguments)
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=_aot_symbol_prefix, export_only_tvm_ffi_symbols=True)
        return out_path

    @staticmethod
    def load_compiled(path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[_aot_symbol_prefix]

    @classmethod
    def from_kwargs(
        cls,
        # Base-class (lean FC12) kwargs.
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        load_balance_mode: str = "static",
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        force_static_sched: bool = True,
        clc_bundle_size: Optional[int] = None,
        num_sched_stages: Optional[int] = None,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        ab_dtype: Type[cutlass.Numeric] = cutlass.Float8E4M3FN,
        sf_vec_size: int = 32,
        *,
        world_size: int,
        local_rank: int,
        num_topk: int,
        max_tokens_per_rank: int,
        max_recv_size_per_rank: Optional[int] = None,
        data_token_capacity: Optional[int] = None,
        hidden: int,
        launch_cluster_count: int,
        drop_on_overflow: bool,
        fc2_in_kernel_topk_reduce: bool = False,
        topk_reduce_persistent: bool = False,
        schedule_mode: Literal["grouped", "phase_interleave"] = "grouped",
        skip_topk_reduce: bool = False,
        token_back_mode: Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"] = "epi_warps",
        epi_flag_batch: Optional[Tuple[int, int]] = (4, 2),
        flag_batch: int = 1,
        gate_up_clamp: Optional[float] = None,
        generate_c: bool = False,
        use_stg_fc1: bool = False,
        combine_format: Optional[CombineFormat] = None,
        act_func: str = "swiglu",
        fc2_use_bulk: bool = False,
        fc2_tma_stages: Optional[int] = None,
        enable_col_quant: bool = False,
        # -1 = let Mxfp8ColRequant derive the grid from the resident-CTA quantum.
        # A hardcoded CTA count is not generally a multiple of that quantum, which
        # leaves a fractional resident wave.
        col_quant_num_ctas: int = -1,
        weight_storage_mode: WeightStorageMode = "contiguous",
        use_stg_fc1_c: bool = False,
        gate_up_interleaved: bool = True,
        batch_invariant: bool = False,
        is_inference: bool = False,
        dispatch_dtype: Literal["mxfp8", "bf16"] = "mxfp8",
        dispatch_quant_chunk_elements: int = 1280,
        dispatch_quant_stages: Optional[int] = None,
        x_column_tile_width: int = 0,
        x_column_stages: int = 0,
        dispatch_rows_per_warp: int = 1,
        dispatch_tile_quant: bool = False,
        dispatch_prefix_parts: int = 0,
        combine_vector_bytes: int = 16,
        epilogue_registers: int = 0,
        fc2_prefetch_peer: bool = False,
        fc2_wait_at_reuse: bool = False,
        fc2_unroll: int = 1,
        expert_splits: int = 1,
        router_push_stripes: int = 1,
        router_warp_prefix: bool = False,
        dedup_parallel_scales: bool = False,
        packed_row_cvt: bool = False,
        packed_col_cvt: bool = False,
        dedup_inplace: bool = False,
        dedup_defer_writes: bool = False,
        dedup_prefetch_next: bool = False,
        dedup_save_first: bool = False,
        dedup_refill_before_fanout: bool = False,
        pair_stage_trace: bool = False,
        dedup_single_store: bool = False,
        dispatch_warps: int = 4,
        input_dedup_mode: str = "off",
        token_back_chunk_bytes: int = 0,
        token_back_pacing: bool = True,
        token_back_after_dispatch_percent: int = 0,
        fc2_share_epilogue_smem: bool = False,
        fc2_bulk_ring: int = 1,
        fc2_row_skew_bytes: int = 0,
        ab_direct_wait: bool = False,
        rotate_scale_tmem: bool = False,
        cache_weight_last: bool = False,
        cache_activation_first: bool = False,
        early_weight_scale: bool = False,
        separate_scale_barrier: bool = False,
        dedicated_scale_warp: bool = False,
        mma_k_unroll: int = 1,
        evict_saved_gate_up: bool = False,
        warp_output_tma: bool = False,
        compact_output_tma: bool = False,
        warp_gate_tma: bool = False,
        fc1_unroll: bool = False,
        defer_fc2_remote: bool = False,
        fc1_c_stages: int = 1,
        dispatch_register_pull: bool = False,
        column_warps: int = 0,
        retired_gemm_columns: str = "off",
        retired_gemm_trace: bool = False,
        receive_row_trace: bool = False,
        retired_gemm_warps: int = 8,
        retired_gemm_smem: bool = False,
        retired_gemm_io: str = "warp",
        pdl_columns: bool = False,
        pdl_tile_columns: bool = False,
        fc1_fuse_columns: bool = False,
        fc1_column_redux: bool = False,
        async_ready: tuple[bool, bool] = (False, False),
        raster_group_n: tuple = (0, 0),
        apply_topk_at_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
        weight_dtype: Optional[Type[cutlass.Numeric]] = None,
        phase_interleave_prologue_tiles: Optional[int] = None,
        phase_interleave_defer_consumers_until_full: bool = False,
        phase_interleave_fuse_ready_probe_and_producer_claim: bool = False,
        fc2_m_group: int = 1,
        token_in_async_flags: bool = False,
        epi_reg_cnt: Optional[int] = None,
        task_reg_cnt: int = 72,
        backward_state_bytes: int = 0,
        ring_slots: int = 0,
        fc1_pass: str = "save",
        bf16_swiglu_io: bool = False,
        rank_bf16: bool = False,
    ) -> "Sm100MegaMoEMxfp8GluKernel":
        """Build the ``(ProblemDesc, ImplDesc)`` pair from the legacy flat signature.

        ``is_inference=True`` disables ``generate_c`` and ``enable_col_quant``.
        """
        if is_inference:
            generate_c = False
            use_stg_fc1_c = False
            enable_col_quant = False
        if static_expert_shape is None:
            raise NotImplementedError("Sm100MegaMoEMxfp8GluKernel requires a static_expert_shape.")
        if hidden != static_expert_shape[2]:
            raise ValueError(f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]}).")
        resolved_weight_dtype = ab_dtype if weight_dtype is None else weight_dtype
        if resolved_weight_dtype is cutlass.Float4E2M1FN:
            if ab_dtype is not cutlass.Float8E4M3FN:
                raise ValueError(f"W4A8 forward requires ab_dtype=Float8E4M3FN, got {ab_dtype}.")
            quant_kind = QuantKind.mxfp4_mxfp8
        elif resolved_weight_dtype is ab_dtype and ab_dtype in _AB_DTYPE_TO_QUANT_KIND:
            quant_kind = _AB_DTYPE_TO_QUANT_KIND[ab_dtype]
        else:
            raise ValueError(f"Unsupported (ab_dtype={ab_dtype}, weight_dtype={resolved_weight_dtype}) pairing.")
        num_experts_per_rank, intermediate_gateup, _hidden = static_expert_shape
        combine_format = CombineFormat.parse("bf16" if combine_format is None else str(combine_format))
        problem_desc = ProblemDesc(
            {
                "expert_count": world_size * num_experts_per_rank,
                "intermediate_gateup_size": intermediate_gateup,
                "hidden_size": hidden,
                "quant_kind": str(quant_kind),
                "combine_format": combine_format,
                "world_size": world_size,
                "local_rank": local_rank,
                "topk": num_topk,
                "max_tokens_per_rank": max_tokens_per_rank,
                # Present only when given (absent == physical capacity mode needs no L).
                **(
                    {"max_recv_size_per_rank": max_recv_size_per_rank}
                    if max_recv_size_per_rank is not None
                    else {}
                ),
                # Present only for the physical capacity mode (absent == legacy logical limit).
                **({"data_token_capacity": data_token_capacity} if data_token_capacity is not None else {}),
                "gate_up_clamp": gate_up_clamp,
                "dispatch_dtype": dispatch_dtype,
                "bf16_swiglu_io": bf16_swiglu_io,
                "rank_bf16": rank_bf16,
                "batch_invariant": batch_invariant,
                "apply_topk_at_fc1": apply_topk_at_fc1,
                "swiglu_alpha": swiglu_alpha,
                "swiglu_beta": swiglu_beta,
                "situ_beta": situ_beta,
                "situ_linear_beta": situ_linear_beta,
            }
        )
        impl_desc = ImplDesc(
            {
                "mma_tiler_mnk": tuple(mma_tiler_mnk),
                "cluster_shape_mnk": tuple(cluster_shape_mnk),
                "use_2cta_instrs": use_2cta_instrs,
                "group_hint": group_hint,
                "schedule_mode": schedule_mode,
                "token_padding_block": token_padding_block,
                "sf_padding_block": sf_padding_block,
                "load_balance_mode": load_balance_mode,
                "force_static_sched": force_static_sched,
                "clc_bundle_size": clc_bundle_size,
                "num_sched_stages": num_sched_stages,
                "acc_dtype": acc_dtype,
                "sf_vec_size": sf_vec_size,
                "launch_cluster_count": launch_cluster_count,
                "drop_on_overflow": drop_on_overflow,
                "fc2_in_kernel_topk_reduce": fc2_in_kernel_topk_reduce,
                "topk_reduce_persistent": topk_reduce_persistent,
                "token_back_mode": token_back_mode,
                "epi_flag_batch": tuple(epi_flag_batch) if epi_flag_batch is not None else (1, 1),
                "flag_batch": flag_batch,
                "dispatch_quant_chunk_elements": dispatch_quant_chunk_elements,
                "x_column_tile_width": x_column_tile_width,
                "x_column_stages": x_column_stages,
                "dispatch_rows_per_warp": dispatch_rows_per_warp,
                "dispatch_tile_quant": dispatch_tile_quant,
                "dispatch_prefix_parts": dispatch_prefix_parts,
                "combine_vector_bytes": combine_vector_bytes,
                "epilogue_registers": epilogue_registers,
                "fc2_prefetch_peer": fc2_prefetch_peer,
                "fc2_wait_at_reuse": fc2_wait_at_reuse,
                "fc2_unroll": fc2_unroll,
                "expert_splits": expert_splits,
                "router_push_stripes": router_push_stripes,
                "router_warp_prefix": router_warp_prefix,
                "dedup_parallel_scales": dedup_parallel_scales,
                "packed_row_cvt": packed_row_cvt,
                "packed_col_cvt": packed_col_cvt,
                "dedup_inplace": dedup_inplace,
                "dedup_defer_writes": dedup_defer_writes,
                "dedup_prefetch_next": dedup_prefetch_next,
                "dedup_save_first": dedup_save_first,
                "dedup_refill_before_fanout": dedup_refill_before_fanout,
                "pair_stage_trace": pair_stage_trace,
                "dedup_single_store": dedup_single_store,
                "dispatch_register_pull": dispatch_register_pull,
                "column_warps": column_warps,
                "retired_gemm_columns": retired_gemm_columns,
                "retired_gemm_trace": retired_gemm_trace,
                "receive_row_trace": receive_row_trace,
                "retired_gemm_warps": retired_gemm_warps,
                "retired_gemm_smem": retired_gemm_smem,
                "retired_gemm_io": retired_gemm_io,
                "pdl_columns": pdl_columns,
                "pdl_tile_columns": pdl_tile_columns,
                "fc1_fuse_columns": fc1_fuse_columns,
                "fc1_column_redux": fc1_column_redux,
                "async_ready": async_ready,
                "token_back_chunk_bytes": token_back_chunk_bytes,
                "token_back_pacing": token_back_pacing,
                "token_back_after_dispatch_percent": token_back_after_dispatch_percent,
                "dispatch_warps": dispatch_warps,
                "input_dedup_mode": input_dedup_mode,
                **({"dispatch_quant_stages": dispatch_quant_stages} if dispatch_quant_stages is not None else {}),
                "generate_c": generate_c,
                "use_stg_fc1": use_stg_fc1,
                "use_stg_fc1_c": use_stg_fc1_c,
                "act_func": act_func,
                "fc2_use_bulk": fc2_use_bulk,
                "fc2_share_epilogue_smem": fc2_share_epilogue_smem,
                "fc2_bulk_ring": fc2_bulk_ring,
                "fc2_row_skew_bytes": fc2_row_skew_bytes,
                "ab_direct_wait": ab_direct_wait,
                "rotate_scale_tmem": rotate_scale_tmem,
                "cache_weight_last": cache_weight_last,
                "cache_activation_first": cache_activation_first,
                "early_weight_scale": early_weight_scale,
                "separate_scale_barrier": separate_scale_barrier,
                "dedicated_scale_warp": dedicated_scale_warp,
                "mma_k_unroll": mma_k_unroll,
                "evict_saved_gate_up": evict_saved_gate_up,
                "warp_output_tma": warp_output_tma,
                "compact_output_tma": compact_output_tma,
                "warp_gate_tma": warp_gate_tma,
                "fc1_unroll": fc1_unroll,
                "defer_fc2_remote": defer_fc2_remote,
                "fc1_c_stages": fc1_c_stages,
                "raster_group_n": raster_group_n,
                "weight_storage_mode": weight_storage_mode,
                # OptionalRequirement: present only when set (absent == None).
                **({"fc2_tma_stages": fc2_tma_stages} if fc2_tma_stages is not None else {}),
                **({"skip_topk_reduce": True} if skip_topk_reduce else {}),
                # Present only for the non-interleaved fc1 weight layout (absent == interleaved).
                **({"gate_up_interleaved": False} if not gate_up_interleaved else {}),
                # Col-quant keys present only when enabled
                **(
                    {
                        "enable_col_quant": True,
                        "col_quant_num_ctas": col_quant_num_ctas,
                    }
                    if enable_col_quant
                    else {}
                ),
                **(
                    {"phase_interleave_prologue_tiles": phase_interleave_prologue_tiles}
                    if phase_interleave_prologue_tiles is not None
                    else {}
                ),
                **(
                    {"phase_interleave_defer_consumers_until_full": True}
                    if phase_interleave_defer_consumers_until_full
                    else {}
                ),
                **(
                    {"phase_interleave_fuse_ready_probe_and_producer_claim": True}
                    if phase_interleave_fuse_ready_probe_and_producer_claim
                    else {}
                ),
                **({"fc2_m_group": fc2_m_group} if fc2_m_group != 1 else {}),
                **({"token_in_async_flags": True} if token_in_async_flags else {}),
                "ring_slots": ring_slots,
                "fc1_pass": fc1_pass,
                **({"backward_state_bytes": backward_state_bytes} if backward_state_bytes else {}),
                **({"epi_reg_cnt": epi_reg_cnt, "task_reg_cnt": task_reg_cnt} if epi_reg_cnt is not None else {}),
            }
        )
        return cls(problem_desc, impl_desc)

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)
        self.batch_invariant = problem_desc.get("batch_invariant", False)
        if self.batch_invariant:
            validate_training_fwd_batch_invariant(problem_desc, impl_desc)
        self.activation_variant = training_fwd_activation(problem_desc, "next100")
        self.apply_topk_at_fc1 = problem_desc.get("apply_topk_at_fc1", True)
        self.topk_reduce_persistent = impl_desc.get("topk_reduce_persistent", False)
        if self.topk_reduce_persistent and (not self.batch_invariant or impl_desc.get("skip_topk_reduce", False)):
            raise ValueError("Persistent MXFP8 reduction requires batch_invariant=True and finalized output.")

        # -- Extract descriptors into locals matching the legacy param names so the body below
        #    is unchanged; derive the base-class flat inputs (static_expert_shape, ab_dtype). --
        world_size = problem_desc["world_size"]
        local_rank = problem_desc["local_rank"]
        num_topk = problem_desc["topk"]
        max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        max_recv_size_per_rank, data_token_capacity = resolve_receive_limit(
            problem_desc, raw_route_count=world_size * max_tokens_per_rank * num_topk
        )
        hidden = problem_desc["hidden_size"]
        gate_up_clamp = problem_desc["gate_up_clamp"]
        combine_format = problem_desc["combine_format"]
        _quant_kind = problem_desc["quant_kind"]
        if _quant_kind not in _QUANT_KIND_TO_DTYPES:
            raise ValueError(f"Unsupported quant_kind {_quant_kind!r} for Blackwell GLU.")
        ab_dtype, weight_dtype = _QUANT_KIND_TO_DTYPES[_quant_kind]
        static_expert_shape = (
            problem_desc["expert_count"] // world_size,
            problem_desc["intermediate_gateup_size"],
            hidden,
        )

        mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        cluster_shape_mnk = impl_desc["cluster_shape_mnk"]
        use_2cta_instrs = impl_desc["use_2cta_instrs"]
        group_hint = impl_desc["group_hint"]
        schedule_mode = impl_desc.get("schedule_mode") or "grouped"
        self.schedule_mode = schedule_mode
        token_padding_block = impl_desc["token_padding_block"]
        sf_padding_block = impl_desc["sf_padding_block"]
        load_balance_mode = impl_desc["load_balance_mode"]
        force_static_sched = impl_desc["force_static_sched"]
        clc_bundle_size = impl_desc["clc_bundle_size"]
        num_sched_stages = impl_desc["num_sched_stages"]
        acc_dtype = impl_desc["acc_dtype"]
        sf_vec_size = impl_desc["sf_vec_size"]
        launch_cluster_count = impl_desc["launch_cluster_count"]
        drop_on_overflow = impl_desc["drop_on_overflow"]
        fc2_in_kernel_topk_reduce = impl_desc["fc2_in_kernel_topk_reduce"]
        token_back_mode = impl_desc["token_back_mode"]
        epi_flag_batch = impl_desc["epi_flag_batch"]
        flag_batch = impl_desc["flag_batch"]
        self.fc1_pass = impl_desc.get("fc1_pass") or "save"
        if self.fc1_pass != "save" and (self.fc1_pass not in ("checkpoint", "recompute") or impl_desc.get("schedule_mode") != "phase_interleave"):
            raise ValueError("FC1 checkpointing requires phase_interleave")
        generate_c = impl_desc["generate_c"] and self.fc1_pass != "checkpoint"
        use_stg_fc1 = impl_desc["use_stg_fc1"]
        use_stg_fc1_c = generate_c and bool(impl_desc.get("use_stg_fc1_c") or False)
        act_func = impl_desc["act_func"]
        fc2_use_bulk = impl_desc["fc2_use_bulk"]
        self.fc2_share_epilogue_smem = impl_desc.get("fc2_share_epilogue_smem", False)
        if self.fc2_share_epilogue_smem and not fc2_use_bulk:
            raise ValueError("Sharing FC1/FC2 epilogue staging requires bulk combine.")
        fc2_tma_stages = impl_desc.get("fc2_tma_stages")
        weight_storage_mode = impl_desc.get("weight_storage_mode") or "contiguous"
        skip_topk_reduce = bool(impl_desc.get("skip_topk_reduce") or False)
        self.enable_col_quant = bool(impl_desc.get("enable_col_quant") or False)
        self.column_warps = impl_desc.get("column_warps", 0)
        self.packed_col_cvt = impl_desc.get("packed_col_cvt", False)
        self.retired_gemm_columns = impl_desc.get("retired_gemm_columns", "off")
        self.retired_gemm_warps = impl_desc.get("retired_gemm_warps", 8)
        self.retired_x_columns = self.retired_gemm_columns in ("x", "both")
        self.retired_dw2_columns = self.retired_gemm_columns in ("dw2", "both")
        self.retired_gemm_smem = impl_desc.get("retired_gemm_smem", False)
        self.retired_gemm_io = impl_desc.get("retired_gemm_io", "warp")
        if self.retired_gemm_io not in ("warp", "warp_prefetch", "warp_prefetch_epi"):
            raise ValueError("retired_gemm_io must be warp, warp_prefetch or warp_prefetch_epi.")
        if self.retired_gemm_io != "warp" and (
            self.retired_gemm_columns != "x" or not self.retired_gemm_smem or token_padding_block != 128
        ):
            raise ValueError("Retired GEMM prefetch requires X-only columns, shared staging and 128-row token padding.")
        if self.retired_gemm_smem and not self.retired_x_columns:
            raise ValueError("Borrowing GEMM staging requires X column work.")
        self.retired_gemm_trace = impl_desc.get("retired_gemm_trace", False)
        if self.retired_gemm_trace and (self.retired_gemm_columns == "off" or token_back_mode != "reuse_dispatch_warps"):
            raise ValueError("Operand/return stamps require retired compute warps and dispatch-warp returns.")
        if self.retired_gemm_columns not in ("off", "x", "dw2", "both") or self.retired_gemm_warps not in (4, 8):
            raise ValueError("Expected retired GEMM columns off/x/dw2/both and 4 or 8 warp workers.")
        if self.retired_gemm_columns != "off" and problem_desc.get("dispatch_dtype") != "bf16":
            raise ValueError('retired_gemm_columns requires BF16 dispatch. Use "off" with native MXFP8 dispatch.')
        if self.retired_gemm_columns != "off" and (
            not self.enable_col_quant
            or self.column_warps or sf_padding_block != 128
            or impl_desc.get("expert_splits", 1) != 1
            or (self.retired_dw2_columns and not impl_desc.get("fc1_fuse_columns", False))
        ):
            raise ValueError("Retired GEMM warps require in-grid BF16 training, FC1 column outputs for dW2, and compatible shared memory for X.")
        if self.column_warps not in (0, 1, 2, 4) or (self.column_warps and (
            not self.enable_col_quant or problem_desc.get("dispatch_dtype", "mxfp8") != "bf16"
            or token_back_mode != "epi_warps"
        )):
            raise ValueError("Dedicated X column warps require saved BF16 inputs and epilogue writeback.")
        self.in_kernel_x_columns = self.retired_x_columns or bool(self.column_warps)
        self.pdl_columns = impl_desc.get("pdl_columns", False)
        self.pdl_tile_columns = impl_desc.get("pdl_tile_columns", False)
        if self.pdl_tile_columns and (not self.pdl_columns or token_padding_block != 128 or mma_tiler_mnk[0] != 256):
            raise ValueError("Tile-ready columns require PDL, 128-row padding and two 128-row CTA halves.")
        if self.pdl_columns and (not self.enable_col_quant or self.in_kernel_x_columns
                or problem_desc.get("dispatch_dtype", "mxfp8") != "bf16"):
            raise ValueError("Concurrent column quantization requires mixed-CTA BF16 dispatch and saved X.")
        self.fc1_fuse_columns = impl_desc.get("fc1_fuse_columns", False)
        self.fc1_column_redux = impl_desc.get("fc1_column_redux", False)
        self.async_ready = impl_desc.get("async_ready", (False, False))
        if len(self.async_ready) != 2 or any(type(flag) is not bool for flag in self.async_ready):
            raise ValueError("async_ready must contain separate FC1 and FC2 boolean flags")
        if any(flag and batch != 1 for flag, batch in zip(self.async_ready, epi_flag_batch)):
            raise ValueError("Asynchronous ready publication requires a flag batch of one")
        if self.async_ready[1] and token_back_mode != "reuse_dispatch_warps":
            raise ValueError("Asynchronous FC2 ready publication requires reused dispatch warps")
        if self.fc1_column_redux and not self.fc1_fuse_columns:
            raise ValueError("Warp-reduced dW2 scales require FC1 column output.")
        if self.fc1_fuse_columns and not self.enable_col_quant:
            raise ValueError("FC1 column output requires the column-quantized training path.")
        self.x_column_tile_width = impl_desc.get("x_column_tile_width", 0)
        self.x_column_stages = impl_desc.get("x_column_stages", 0)
        self._col_quant_num_ctas = int(impl_desc.get("col_quant_num_ctas") or -1)
        phase_interleave_prologue_tiles = impl_desc.get("phase_interleave_prologue_tiles")
        phase_interleave_defer_consumers_until_full = bool(
            impl_desc.get("phase_interleave_defer_consumers_until_full") or False
        )
        phase_interleave_fuse_ready_probe_and_producer_claim = bool(
            impl_desc.get("phase_interleave_fuse_ready_probe_and_producer_claim") or False
        )
        fc2_m_group = int(impl_desc.get("fc2_m_group") or 1)
        input_dedup_mode = training_rank_mode(impl_desc.get("input_dedup_mode") or "off")
        token_in_async_flags = bool(impl_desc.get("token_in_async_flags") or False)
        epi_reg_cnt = impl_desc.get("epi_reg_cnt")
        task_reg_cnt = 72 if impl_desc.get("task_reg_cnt") is None else int(impl_desc["task_reg_cnt"])

        if static_expert_shape is None:
            raise NotImplementedError("Sm100MegaMoEMxfp8GluKernel requires a static_expert_shape.")
        if hidden != static_expert_shape[2]:
            raise ValueError(f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]}).")
        token_back_by_dispatch = token_back_mode != "epi_warps"
        if schedule_mode == "phase_interleave" and token_back_mode != "epi_warps":
            raise ValueError("MegaMoE phase_interleave is validated only with token_back_mode='epi_warps'.")
        if token_in_async_flags and flag_batch != 1:
            raise ValueError("asynchronous token-in flags require flag_batch=1.")
        self.input_dedup_mode = input_dedup_mode
        self.token_in_async_flags = token_in_async_flags

        combine_format = CombineFormat.parse("bf16" if combine_format is None else str(combine_format))
        if fc2_in_kernel_topk_reduce and (token_back_by_dispatch or combine_format.is_quantized):
            raise ValueError("fc2_in_kernel_topk_reduce requires epi_warps + non-quantized (bf16) combine.")
        if skip_topk_reduce and (fc2_in_kernel_topk_reduce or combine_format.is_quantized):
            raise ValueError("skip_topk_reduce requires fc2_in_kernel_topk_reduce=False and a bf16 combine format.")
        if token_back_mode not in ("epi_warps", "standalone_warps", "reuse_dispatch_warps"):
            raise ValueError(f"unsupported token_back_mode={token_back_mode!r}.")
        if ab_dtype not in _AB_DTYPE_TO_QUANT_KIND:
            raise ValueError(f"ab_dtype {ab_dtype} has no mxfp8 QuantKind.")
        # FC2 bulk store
        if fc2_use_bulk and not combine_format.is_quantized and (
            token_back_by_dispatch or fc2_in_kernel_topk_reduce or hidden % mma_tiler_mnk[1]
        ):
            raise ValueError("BF16 bulk combine requires direct per-route writes and complete N tiles.")
        if fc2_tma_stages is not None and not fc2_use_bulk:
            raise ValueError("fc2_tma_stages requires fc2_use_bulk=True.")

        super().__init__(
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mnk=cluster_shape_mnk,
            use_2cta_instrs=use_2cta_instrs,
            group_hint=group_hint,
            token_padding_block=token_padding_block,
            sf_padding_block=sf_padding_block,
            load_balance_mode=load_balance_mode,
            static_expert_shape=static_expert_shape,
            force_static_sched=force_static_sched,
            clc_bundle_size=clc_bundle_size,
            num_sched_stages=num_sched_stages,
            acc_dtype=acc_dtype,
            ab_dtype=ab_dtype,
            sf_vec_size=sf_vec_size,
            fc2_in_kernel_topk_reduce=fc2_in_kernel_topk_reduce,
            token_back_by_dispatch=token_back_by_dispatch,
            epi_flag_batch=epi_flag_batch,
            gate_up_clamp=gate_up_clamp,
            bf16_swiglu_io=bool(problem_desc.get("bf16_swiglu_io")),
            apply_topk_in_fc1=self.apply_topk_at_fc1,
            generate_c=generate_c,
            use_stg_fc1=use_stg_fc1,
            use_stg_fc1_c=use_stg_fc1_c,
            gate_up_interleaved=impl_desc.get("gate_up_interleaved") is not False,
            allow_extended_geometry=self.batch_invariant or problem_desc.get("dispatch_dtype", "mxfp8") == "bf16",
            act_func=act_func,
            fc2_use_bulk=fc2_use_bulk,
            fc2_tma_stages=fc2_tma_stages,
            fc2_bulk_ring=impl_desc.get("fc2_bulk_ring", 1),
            fc2_row_skew_bytes=impl_desc.get("fc2_row_skew_bytes", 0),
            weight_storage_mode=weight_storage_mode,
            weight_dtype=weight_dtype,
            schedule_mode=schedule_mode,
            phase_interleave_prologue_tiles=phase_interleave_prologue_tiles,
            phase_interleave_defer_consumers_until_full=phase_interleave_defer_consumers_until_full,
            phase_interleave_fuse_ready_probe_and_producer_claim=phase_interleave_fuse_ready_probe_and_producer_claim,
            fc2_m_group=fc2_m_group,
            ring_slots=impl_desc.get("ring_slots") or 0,
            fc1_only=self.fc1_pass == "recompute",
            epi_reg_cnt=epi_reg_cnt,
            task_reg_cnt=task_reg_cnt,
        )

        # --- Warp topology: expand to 12 warps (or 16 for standalone token-back). ---
        self.enable_token_comm = True
        self.ab_direct_wait = impl_desc.get("ab_direct_wait", False)
        self.rotate_scale_tmem = impl_desc.get("rotate_scale_tmem", False)
        self.cache_weight_last = impl_desc.get("cache_weight_last", False)
        self.cache_activation_first = impl_desc.get("cache_activation_first", False)
        self.early_weight_scale = impl_desc.get("early_weight_scale", False)
        self.separate_scale_barrier = impl_desc.get("separate_scale_barrier", False)
        self.dedicated_scale_warp = impl_desc.get("dedicated_scale_warp", False)
        self.fc2_prefetch_peer = impl_desc.get("fc2_prefetch_peer", False)
        self.fc2_wait_at_reuse = impl_desc.get("fc2_wait_at_reuse", False)
        self.fc2_unroll = impl_desc.get("fc2_unroll", 1)
        if self.fc2_unroll not in (1, 2, 4, 8):
            raise ValueError("fc2_unroll must be 1, 2, 4, or 8.")
        if (self.fc2_prefetch_peer or self.fc2_wait_at_reuse) and (
            not fc2_use_bulk or token_back_by_dispatch or combine_format.is_quantized or fc2_in_kernel_topk_reduce
        ):
            raise ValueError("FC2 peer staging options require BF16 bulk epilogue writeback.")
        self.dispatch_prefix_parts = impl_desc.get("dispatch_prefix_parts", 0)
        if self.dispatch_prefix_parts and (
            self.dispatch_prefix_parts not in (2, 4, 8)
            or problem_desc.get("dispatch_dtype") != "bf16"
            or not impl_desc.get("dispatch_tile_quant", False)
            or impl_desc.get("dispatch_quant_chunk_elements") != 128
            or mma_tiler_mnk[2] != 128 or hidden < 256
            or self.dedicated_scale_warp or self.pdl_columns
        ):
            raise ValueError("Partial FC1 input requires in-grid K128 BF16 tile dispatch with a joint A/SFA producer.")
        self.fc1_prefix_tiles = max(1, hidden // (128 * self.dispatch_prefix_parts)) if self.dispatch_prefix_parts else 0
        if self.dedicated_scale_warp and not self.separate_scale_barrier:
            raise ValueError("A scale-only TMA warp requires independent matrix and scale rings.")
        self.evict_saved_gate_up = impl_desc.get("evict_saved_gate_up", False)
        self.warp_output_tma = impl_desc.get("warp_output_tma", False)
        self.compact_output_tma = impl_desc.get("compact_output_tma", False)
        self.warp_gate_tma = impl_desc.get("warp_gate_tma", False)
        self.fc1_unroll = impl_desc.get("fc1_unroll", False)
        self.defer_fc2_remote = impl_desc.get("defer_fc2_remote", False)
        self.fc1_c_stages = impl_desc.get("fc1_c_stages", 1)
        if self.fc1_c_stages not in (1, 2, 4) or (self.fc1_c_stages != 1 and use_stg_fc1_c):
            raise ValueError("fc1_c_stages must be 1, 2 or 4, and multiple stages require TMA stores.")
        self.mma_k_unroll = impl_desc.get("mma_k_unroll", 1)
        if self.mma_k_unroll not in (1, 2, 4):
            raise ValueError("mma_k_unroll must be 1, 2 or 4.")
        dispatch_warps = impl_desc.get("dispatch_warps", 4)
        if dispatch_warps not in (1, 2, 4, 8):
            raise ValueError("dispatch_warps must be 1, 2, 4 or 8.")
        self.dispatch_warp_id = tuple(range(8, 8 + dispatch_warps))
        self.token_back_mode = token_back_mode
        self.token_back_standalone = token_back_by_dispatch and token_back_mode == "standalone_warps"
        self.token_back_warp_id = (
            tuple(range(8 + dispatch_warps, 8 + 2 * dispatch_warps)) if self.token_back_standalone else None
        )
        num_token_back_warps = len(self.token_back_warp_id) if self.token_back_standalone else 0
        self.threads_per_cta = 32 * (len(self.epilogue_warp_id) + 4 + len(self.dispatch_warp_id) + num_token_back_warps + self.column_warps)

        self.epilogue_registers = impl_desc.get("epilogue_registers", 0)
        if self.epilogue_registers and (self.epilogue_registers not in (208, 232)
                or self.threads_per_cta != 320 or dispatch_warps != 2):
            raise ValueError("Epilogue register redistribution requires a 320-thread CTA with two receive warps.")

        # --- MegaMoE constants. ---
        self.world_size = world_size
        self.local_rank = local_rank
        self.num_topk = num_topk
        self.max_tokens_per_rank = max_tokens_per_rank
        self.max_recv_size_per_rank = max_recv_size_per_rank
        self.hidden = hidden
        self.launch_cluster_count = launch_cluster_count
        self.drop_on_overflow = drop_on_overflow
        self.combine_format = combine_format
        self.num_experts_per_rank = static_expert_shape[0]
        self.intermediate_gateup = static_expert_shape[1]
        self.intermediate_downproj = self.intermediate_gateup // 2
        self.num_total_experts = world_size * self.num_experts_per_rank
        self.rank_bf16 = bool(problem_desc.get("rank_bf16"))
        self.reduce_topk_in_kernel = fc2_in_kernel_topk_reduce
        self.token_back_schedule_mode = load_balance_mode if load_balance_mode == "atomic_counter" else "static"

        # --- next Router-push token communication component. ---
        mma_cta_count = 2 if use_2cta_instrs else 1
        cta_tile_m = mma_tiler_mnk[0] // mma_cta_count
        cluster_m, cluster_n = self.cluster_shape_mn
        tokens_per_fc1_ready_slot = cta_tile_m * cluster_m
        hidden_per_fc2_cluster_tile = mma_tiler_mnk[1] * cluster_n
        fc2_done_signals_per_token_tile = ceil_div(hidden, hidden_per_fc2_cluster_tile) * cluster_m * cluster_n
        promised_launchable_sm_count = launch_cluster_count * cluster_m * cluster_n
        quant_kind = QuantKind(_quant_kind)
        dispatch_dtype = problem_desc.get("dispatch_dtype", "mxfp8")
        if dispatch_dtype not in ("mxfp8", "bf16"):
            raise ValueError(f"Unsupported MXFP8 dispatch dtype {dispatch_dtype!r}.")
        rank_dispatch = self.input_dedup_mode == "rank"
        tc_input_dedup_mode = (
            ("rank" if quant_kind is QuantKind.mxfp4_mxfp8 else "unique_list")
            if rank_dispatch
            else "off"
        )
        tc_problem_desc = ProblemDesc(
            {
                "world_size": world_size,
                "expert_count": self.num_total_experts,
                "topk": num_topk,
                "max_tokens_per_rank": max_tokens_per_rank,
                "max_recv_size_per_rank": max_recv_size_per_rank,
                **({"data_token_capacity": data_token_capacity} if data_token_capacity is not None else {}),
                "hidden_size": hidden,
                "quant_kind": str(quant_kind),
                "combine_format": combine_format,
                "apply_topk_at_fc1": self.apply_topk_at_fc1,
                "bf16_dispatch": dispatch_dtype == "bf16",
                "batch_invariant": self.batch_invariant,
            }
        )
        tc_impl_desc = ImplDesc(
            {
                "token_padding_block": token_padding_block,
                "sf_padding_block": sf_padding_block,
                "tokens_per_fc1_ready_slot": tokens_per_fc1_ready_slot,
                "fc2_done_signals_per_token_tile": fc2_done_signals_per_token_tile,
                "promised_launchable_sm_count": promised_launchable_sm_count,
                "drop_on_overflow": drop_on_overflow,
                "token_in_flag_batch": flag_batch,
                "token_in_async_flags": self.token_in_async_flags,
                "token_in_transfer_warp_count": len(self.dispatch_warp_id),
                "dispatch_rows_per_warp": impl_desc.get("dispatch_rows_per_warp", 1),
                "dispatch_tile_quant": impl_desc.get("dispatch_tile_quant", False),
                "fc1_prefix_tiles": self.fc1_prefix_tiles,
                "router_push_stripes": impl_desc.get("router_push_stripes", 1),
                "router_warp_prefix": impl_desc.get("router_warp_prefix", False),
                "dedup_parallel_scales": impl_desc.get("dedup_parallel_scales", False),
                "packed_row_cvt": impl_desc.get("packed_row_cvt", False),
                "dedup_inplace": impl_desc.get("dedup_inplace", False),
                "dedup_defer_writes": impl_desc.get("dedup_defer_writes", False),
                "dedup_prefetch_next": impl_desc.get("dedup_prefetch_next", False),
                "dedup_save_first": impl_desc.get("dedup_save_first", False),
                "dedup_refill_before_fanout": impl_desc.get("dedup_refill_before_fanout", False),
                "pair_stage_trace": impl_desc.get("pair_stage_trace", False),
                "dedup_single_store": impl_desc.get("dedup_single_store", False),
                "dispatch_register_pull": impl_desc.get("dispatch_register_pull", False),
                "token_back_chunk_bytes": impl_desc.get("token_back_chunk_bytes", 0),
                "token_back_pacing": impl_desc.get("token_back_pacing", True),
                "token_back_after_dispatch_percent": impl_desc.get("token_back_after_dispatch_percent", 0),
                "retired_gemm_trace": self.retired_gemm_trace,
                "receive_row_trace": impl_desc.get("receive_row_trace", False),
                "dispatch_quant_chunk_elements": impl_desc.get("dispatch_quant_chunk_elements", 1280),
                "dispatch_quant_stages": impl_desc.get("dispatch_quant_stages", 2 if dispatch_dtype == "bf16" or tc_input_dedup_mode == "unique_list" else 1),
                "save_dispatch_bf16": dispatch_dtype == "bf16" and self.enable_col_quant,
                "interleave_source_ranks": True,
                "input_dedup_mode": tc_input_dedup_mode,
                "token_back_mode": token_back_mode,
                "token_back_schedule_mode": self.token_back_schedule_mode,
                "reduce_topk_in_kernel": fc2_in_kernel_topk_reduce,
            }
        )
        self.token_comm = TokenCommDeterministic(tc_problem_desc, tc_impl_desc)
        self.pool_token_capacity = self.token_comm.worst_case_token_count

        # --- SMEM sub-buffer for the token_comm transport (allocated in the device kernel). ---
        tc_smem_ws = SmemWorkspace()
        self.token_comm.register_smem_regions(tc_smem_ws)
        tc_smem_ws.finalize(max_bytes=self.smem_capacity)
        self.tc_smem_ws = tc_smem_ws
        self._token_comm_smem_bytes = tc_smem_ws.total_bytes

        self.expert_splits = impl_desc.get("expert_splits", 1)
        if self.expert_splits not in (1, 2, 4, 8):
            raise ValueError("expert_splits must be 1, 2, 4 or 8.")
        if self.expert_splits != 1:
            cluster_rows = (mma_tiler_mnk[0] // (2 if use_2cta_instrs else 1)) * self.cluster_shape_mn[0]
            if cluster_rows % token_padding_block or cluster_rows % sf_padding_block or self.batch_invariant:
                raise ValueError("Virtual expert chunks require cluster-aligned padded row and scale layouts.")
        self.raster_group_n = impl_desc.get("raster_group_n", (0, 0))
        if len(self.raster_group_n) != 2 or any(type(n) is not int or n < 0 for n in self.raster_group_n):
            raise ValueError("raster_group_n must hold nonnegative FC1 and FC2 tile band widths.")
        # Build the scheduler
        _ec, _ig, _hd = static_expert_shape
        self._build_scheduler(
            expert_cnt=_ec, intermediate_gateup=_ig, hidden_dim=_hd, launch_cluster_count=launch_cluster_count
        )
        self._sched_smem_bytes = self.sched_smem_ws.total_bytes
        sched_local_bytes, sched_shared_bytes = self.sched_device_ws.local_and_shared_bytes
        assert sched_local_bytes <= 16 and sched_shared_bytes == 0

        if self.rank_bf16 and (fc2_in_kernel_topk_reduce or skip_topk_reduce):
            raise ValueError("rank_bf16 requires the external TopkReduce kernel (incompatible with in-kernel or skipped topk reduce)")
        # --- Post-kernel top-k reduction (skipped under in-kernel REDG reduce). ---
        self.combine_vector_bytes = impl_desc.get("combine_vector_bytes", 16)
        self._topk_reduce = (
            None
            if fc2_in_kernel_topk_reduce or skip_topk_reduce
            else TopkReduce(
                hidden, num_topk, combine_format,
                num_experts=self.num_total_experts if self.batch_invariant or self.rank_bf16 else None,
                experts_per_rank=self.num_experts_per_rank if self.rank_bf16 else None,
                vector_bytes=self.combine_vector_bytes,
                batch_invariant=self.batch_invariant,
                persistent=self.topk_reduce_persistent,
                num_sms=promised_launchable_sm_count,
            )
        )

        # --- Device workspace (next model): fc1 pool/output + token_comm regions. ---
        self.backward_state_bytes = impl_desc.get("backward_state_bytes", 0)
        if self.backward_state_bytes < 0:
            raise ValueError("backward_state_bytes must be nonnegative")
        self._mega_device_workspace = self._build_megamoe_device_workspace()

        self.expert_count = self.num_total_experts
        self.intermediate_gateup_size = self.intermediate_gateup
        self.hidden_size = hidden
        self.quant_kind = _quant_kind
        self.topk = num_topk
        self.cluster_shape_mnk = tuple(cluster_shape_mnk)
        self.mma_tiler_mnk = tuple(mma_tiler_mnk)
        self.group_hint = group_hint
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.load_balance_mode = load_balance_mode
        self.force_static_sched = force_static_sched
        self.clc_bundle_size = clc_bundle_size
        self.num_sched_stages = num_sched_stages
        self.acc_dtype = acc_dtype
        self.sf_vec_size = sf_vec_size
        self.fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self.skip_topk_reduce = skip_topk_reduce
        if self.batch_invariant and skip_topk_reduce:
            self._route_reset = ClearInvalidRoutes(max_tokens_per_rank, num_topk, self.num_total_experts, hidden * 2)
        self.epi_flag_batch = tuple(epi_flag_batch)
        self.flag_batch = flag_batch
        self.generate_c = generate_c
        self.use_stg_fc1 = use_stg_fc1
        self.act_func = act_func
        self.use_2cta_instrs = use_2cta_instrs
        self.gate_up_clamp = gate_up_clamp

        # Optional standalone token-axis (column) MXFP8 requantization.
        if self.enable_col_quant:
            # Keep the Blackwell caller's existing 128-row SF padding contract.
            if self.sf_padding_block != Mxfp8ColRequant.SfAtomNonK:
                raise ValueError(
                    f"sf_padding_block must be {Mxfp8ColRequant.SfAtomNonK} "
                    f"for the 32x4x4 atom layout, got {self.sf_padding_block}."
                )
            col_quant_type = "mxfp8_e4m3" if ab_dtype is cutlass.Float8E4M3FN else "mxfp8_e5m2"
            self.col_quant = Mxfp8ColRequant(
                hidden=self.hidden,
                num_experts=self.num_experts_per_rank,
                max_total_tokens=(
                    self.world_size
                    * self.max_tokens_per_rank
                    * min(self.num_topk, self.num_experts_per_rank)
                ),
                quant_type=col_quant_type,
                num_persistent_ctas=self._col_quant_num_ctas,
                token_padding_block=self.token_padding_block,
                sf_padding_block=self.sf_padding_block,
                scaled_cvt=False,
                # Local integration ABI consumed by MoeEP WGrad operands.
                dst_k_major=False,
                source_bf16=self.token_comm.bf16_dispatch,
                bf16_tile_width=self.x_column_tile_width,
                bf16_stages=self.x_column_stages,
            )

    def get_aux_output_shapes(self) -> dict:
        """Return receiver-domain auxiliary output shapes."""
        shapes = {
            "fc1_c": (self.pool_token_capacity, self.intermediate_gateup),
            "col_quant_data": (self.pool_token_capacity, self.hidden),
            "col_quant_sf": (
                self.token_comm.worst_case_sf_token_count
                * (self.hidden // self.sf_vec_size),
            ),
        }
        if self.fc1_fuse_columns:
            shapes["post_act_data"] = (self.pool_token_capacity, self.intermediate_downproj)
            shapes["post_act_sf"] = (
                self.token_comm.worst_case_sf_token_count * (self.intermediate_downproj // self.sf_vec_size),
            )
        return shapes

    @cute.jit
    def _validate_fixed_matrix(
        self, tensor: cute.Tensor, dtype, expected_shape, expected_stride=None
    ) -> None:
        if cutlass.const_expr(tensor.element_type is not dtype):
            raise TypeError("pool-domain matrix has an unexpected element type.")
        if cutlass.const_expr(cute.rank(tensor.layout) != 2):
            raise ValueError("pool-domain matrix must be rank 2.")
        if cutlass.const_expr(
            not isinstance(tensor.shape[0], int)
            or not isinstance(tensor.shape[1], int)
            or tensor.shape[0] != expected_shape[0]
            or tensor.shape[1] != expected_shape[1]
        ):
            raise ValueError(f"pool-domain matrix must have static shape {expected_shape}.")
        stride = (expected_shape[1], 1) if expected_stride is None else expected_stride
        if cutlass.const_expr(tensor.stride[0] != stride[0] or tensor.stride[1] != stride[1]):
            raise ValueError("pool-domain matrix has an unexpected stride.")

    @cute.jit
    def _validate_fixed_vector(self, tensor: cute.Tensor, dtype, expected_size: int) -> None:
        if cutlass.const_expr(tensor.element_type is not dtype):
            raise TypeError("pool-domain vector has an unexpected element type.")
        if cutlass.const_expr(cute.rank(tensor.layout) != 1):
            raise ValueError("pool-domain vector must be rank 1.")
        if cutlass.const_expr(
            not isinstance(tensor.shape[0], int) or tensor.shape[0] != expected_size
        ):
            raise ValueError(f"pool-domain vector must have static size {expected_size}.")
        if cutlass.const_expr(tensor.stride[0] != 1):
            raise ValueError("pool-domain vector must be contiguous.")

    def _smem_misc_budget_bytes(self) -> int:
        """Reserve the token_comm transport SMEM on top of the base misc budget."""
        _sched = getattr(self, "_sched_smem_bytes", 0)
        return super()._smem_misc_budget_bytes() + self._token_comm_smem_bytes + _sched + self._SMEM_ALLOC_MARGIN

    def _build_megamoe_device_workspace(self) -> DeviceWorkspace:
        """Register the FC1 output/pool + fc1_done_counter + all token_comm regions."""
        sf_dtype = cutlass.Float8E8M0FNU
        sf_column_count = round_up(ceil_div(self.intermediate_downproj, self.sf_vec_size), 4)
        max_sf_rows = self.token_comm.worst_case_sf_token_count
        counter_slot_count = self.token_comm.max_fc1_ready_slot_count
        output_rows = self.pool_token_capacity
        if self.ring_slots:
            output_rows = max_sf_rows = self.ring_slots * self.mma_tiler[0]

        device_workspace = DeviceWorkspace()
        if self.backward_state_bytes:
            # DeviceWorkspace places persistent regions first, then data in
            # registration order. Leave the first data slot untouched so dGLU
            # can keep its own counters here while both launches reuse the rest.
            device_workspace.register(
                self.backward_state_region,
                cutlass.Uint8,
                (self.backward_state_bytes,),
                buffer_space="local",
                byte_alignment=256,
            )
        device_workspace.register(
            self.fc1_output_region,
            self.ab_dtype,
            (output_rows, self.intermediate_downproj),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        device_workspace.register(
            self.fc1_output_sf_region,
            sf_dtype,
            (max_sf_rows, sf_column_count),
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
        if self.pdl_columns:
            column_flags = 1 + (ceil_div(self.pool_token_capacity, 128) if self.pdl_tile_columns else 0)
            device_workspace.register(self.dispatch_complete_region, cutlass.Int32, (column_flags,), buffer_space="local", byte_alignment=16)
        if self.enable_col_quant:
            # Persistent per-expert token-count snapshot for the post-kernel col-quant launch.
            device_workspace.register(
                self.col_quant_sizes_region,
                cutlass.Int32,
                (self.num_experts_per_rank,),
                buffer_space="local",
                byte_alignment=16,
                reset="zero_on_first_allocate",
            )
            device_workspace.register(
                self.col_quant_previous_sizes_region,
                cutlass.Int32,
                (self.num_experts_per_rank,),
                buffer_space="local",
                byte_alignment=16,
                reset="zero_on_first_allocate",
            )
        if self.weight_storage_mode == "discrete":
            device_workspace.register(
                self.weight_descriptor_region,
                cutlass.Uint8,
                (discrete_weight_descriptor_workspace_size(self.num_experts_per_rank),),
                buffer_space="local",
                byte_alignment=discrete_weight_descriptor_workspace_alignment(),
            )
        if self.sched_device_ws.local_and_shared_bytes[0]:
            # Embed the scheduler counter in the Mega workspace so graph replay
            # resets it alongside the other per-launch counters.
            device_workspace.register(
                self.sched_work_id_region, cutlass.Int32, (4,),
                buffer_space="local", byte_alignment=16, reset="tail_reset",
            )
        if self.topk_reduce_persistent:
            # The main kernel resets the cursor before each reduction, including graph replays.
            device_workspace.register(
                self.topk_reduce_counter_region, cutlass.Int32, (1,),
                buffer_space="local", byte_alignment=16, reset="tail_reset",
            )
        self.token_comm.register_device_workspace(device_workspace)
        device_workspace.finalize()
        return device_workspace

    def get_workspace_sizes(self) -> Tuple[int, int]:
        """Return required (local, shared/symmetric) workspace bytes."""
        return self._mega_device_workspace.local_and_shared_bytes

    def topk_reduce_input_region(self) -> dict:
        """Describe the BF16 pre-reduce staging region left unreduced by skip_topk_reduce."""
        if not self.skip_topk_reduce:
            raise RuntimeError("skip_topk_reduce mode is not enabled")
        name = self.token_comm.pre_reduced_activation_region
        dw = self._mega_device_workspace
        region = dw.region(name)
        return {
            "name": name,
            "byte_offset": dw.offset(name),
            "nbytes": dw.nbytes(name),
            "shape": region.shape,
            "stride": dw.stride(name),
            "dtype": "bfloat16",
            "alignment": dw.byte_alignment(name),
            **({"apply_routing_weights": not self.apply_topk_at_fc1} if self.batch_invariant else {}),
        }

    @property
    def require_zero_workspace_leading_bytes(self) -> Tuple[int, int]:
        return self._mega_device_workspace.require_zero_workspace_leading_bytes

    # =========================================================================
    # token_comm_hook_* -- the lean device method's integration seams, here
    # filled with next's Router-push TokenCommDeterministic calls.
    # =========================================================================

    def token_comm_extra_smem_storage_class(self) -> type:
        """SMEM struct for the token_comm transport overlay (allocated in the device kernel)."""
        return self.tc_smem_ws.storage_class()

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        """Pointer the FC1 scheduler/extension spins on; token_in increments it per ready slot."""
        return self.token_comm.fc1_ready_counter_pointer(self._mega_device_workspace)

    def sched_ext_fc1_peek_threshold(self) -> int:  # noqa: D401 - lean hook override point
        return super().sched_ext_fc1_peek_threshold()

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args):
        """The scheduler warp must wait for the Router to publish per-expert sizes."""
        self.token_comm.wait_for_sizes_ready(self._mega_device_workspace)

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(self, token_comm_args, work_tile_info):
        """Publish each physical 128-row slab after the FC1 input acquire."""
        if cutlass.const_expr(self.pdl_tile_columns):
            lane = cute.arch.lane_idx()
            if lane == cutlass.Int32(0) and work_tile_info.tile_n_idx == cutlass.Int32(0) and work_tile_info.valid_tokens_in_cta_tile > cutlass.Int32(0):
                dw = self._mega_device_workspace
                slot = work_tile_info.cumulative_token_block_count + work_tile_info.tile_m_idx // cutlass.Int32(2)
                ready = self.token_comm.fc1_ready_counter_pointer(dw)
                cute.arch.load(ready + slot, cutlass.Int32, sem="acquire", scope="gpu")
                row_tile = work_tile_info.cumulative_data_physical_row // cutlass.Int32(128) + work_tile_info.tile_m_idx
                cute.arch.store(dw.ptr(self.dispatch_complete_region) + cutlass.Int32(1) + row_tile,
                                cutlass.Int32(1), sem="release", scope="gpu")

    @cute.jit
    def token_comm_hook_dispatch_warp_body(self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx):
        """Transfer warps (8-11): pull activation from peers into the local FC1 pool."""
        if cutlass.const_expr(self.pdl_tile_columns):
            self.token_comm.wait_for_sizes_ready(self._mega_device_workspace)
            self._publish_received_rows(warp_idx, lane_idx)
        self.token_comm.token_in(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())
        if cutlass.const_expr(self.pdl_columns and not self.pdl_tile_columns):
            self._publish_received_rows(warp_idx, lane_idx)
        # A replay emits no FC2 tiles. In particular there is no FC2 scale
        # plane to send and no FC2-ready signal for MXFP8 combine.
        if cutlass.const_expr(self.token_comm.token_back_enabled and not self.token_back_standalone and not self.fc1_only):
            self.token_comm.token_back(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())

    @cute.jit
    def token_comm_hook_token_back_warp_body(self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx):
        """Standalone token-back warps (12-15): push FC2 output back to source ranks."""
        self.token_comm.token_back(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())

    @cute.jit
    def token_comm_hook_tail_reset_shared_counters(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        """Absorbed into reset_tail (kernel_tail hook)."""
        pass

    @cute.jit
    def save_x_columns(self, data, scales, cta, worker_ctas: cutlass.Constexpr,
                       worker_warps: cutlass.Constexpr, first_warp: cutlass.Constexpr,
                       retired_slab=None, retired_barriers=None, retired_stages: cutlass.Constexpr = 1,
                       retired_b_slab=None, retired_a_slices: cutlass.Constexpr = 0,
                       width: cutlass.Constexpr = 128, private_slab: cutlass.Constexpr = False):
        """Quantize saved expert rows for dW1 on retired GEMM or dedicated column warps."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - Int32(first_warp)
        group = cta * Int32(worker_warps) + warp
        workers = cutlass.const_expr(worker_ctas * worker_warps)
        comm = self.token_comm
        dw = self._mega_device_workspace
        sizes = comm.local_expert_sizes(dw, comm._local_rank)
        bases = comm._router.pool_expert_base_tensor(dw)
        ready = dw.ptr(comm.fc1_ready_region)
        saved = dw.ptr(comm.bf16_source_region)
        group_base, slot_base, sf_base = Int32(0), Int32(0), Int32(0)
        if cutlass.const_expr(self.retired_gemm_trace):
            trace_group = Int32(0)
        if cutlass.const_expr(retired_slab is not None):
            slab = retired_slab
            if cutlass.const_expr(not private_slab):
                slab = retired_slab + warp * Int32(retired_stages * 32 * width)
            if cutlass.const_expr(retired_b_slab is not None):
                if warp >= Int32(retired_a_slices):
                    slab = retired_b_slab + (warp - Int32(retired_a_slices)) * Int32(32 * width)
            barrier = retired_barriers + warp * Int32(retired_stages)
            if lane == Int32(0):
                for stage in cutlass.range_constexpr(retired_stages):
                    cute.arch.mbarrier_init(barrier + stage, 1)
                if cutlass.const_expr(retired_stages == 2):
                    cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            phase = Int32(0)
        exp = cutlass.const_expr(8 if comm.quant_kind == "mxfp8_e4m3" else 15)
        for expert in cutlass.range(self.num_experts_per_rank, unroll=1):
            count = sizes[expert]
            end = group_base + (count + Int32(31)) // Int32(32)
            while group < end:
                first = (group - group_base) * Int32(32)
                slot = first // Int32(comm.tokens_per_fc1_ready_slot)
                goal = cutlass.min(count - slot * Int32(comm.tokens_per_fc1_ready_slot), Int32(comm.tokens_per_fc1_ready_slot))
                if lane == Int32(0):
                    ptr = ready + slot_base + slot
                    while cute.arch.load(ptr, Int32, sem="acquire", scope="gpu") < goal:
                        nanosleep(Int32(64))
                cute.arch.sync_warp()
                pool_row = bases[expert] + first
                row_ptr = saved + Int64(pool_row) * Int64(self.hidden)
                if cutlass.const_expr(self.retired_gemm_trace):
                    if warp == Int32(0):
                        comm.stamp_operand_event(0, trace_group, 1)
                    trace_group += Int32(1)
                if cutlass.const_expr(retired_stages == 2):
                    # Phase counts full slices across all groups owned by this warp.
                    # A masked tail bypasses the ring and leaves both barrier parities intact.
                    if count - first >= Int32(32):
                        cute.arch.fence_proxy("async.global")
                        stage = phase & Int32(1)
                        issue_column_slice(slab + stage * Int32(32 * width), barrier + stage, row_ptr, Int32(0), lane, self.hidden, width)
                for block in cutlass.range(self.hidden // width, unroll=1):
                    column = block * Int32(width)
                    if cutlass.const_expr(retired_slab is not None):
                        valid = cutlass.min(Int32(32), count - first)
                        if valid == Int32(32):
                            current = slab
                            if cutlass.const_expr(retired_stages == 2):
                                stage = phase & Int32(1)
                                next_stage = stage ^ Int32(1)
                                if block + Int32(1) < Int32(self.hidden // width):
                                    issue_column_slice(
                                        slab + next_stage * Int32(32 * width), barrier + next_stage,
                                        row_ptr, column + Int32(width), lane, self.hidden, width,
                                    )
                                cute.arch.mbarrier_wait(barrier + stage, (phase >> Int32(1)) & Int32(1))
                                current = slab + stage * Int32(32 * width)
                                phase += Int32(1)
                            else:
                                cute.arch.fence_proxy("async.global")
                                issue_column_slice(slab, barrier, row_ptr, column, lane, self.hidden, width)
                                cute.arch.mbarrier_wait(barrier, phase)
                                phase ^= Int32(1)
                            save_column_tile(current, data,
                                             scales, pool_row, column, valid, first,
                                             sf_base, (count + Int32(127)) // Int32(128), lane, width,
                                             self.hidden, comm.activation_dtype, exp, transpose_load=True,
                                             packed_cvt=self.packed_col_cvt)
                            cute.arch.sync_warp()
                        else:
                            save_column_tile(row_ptr + column, data,
                                             scales, pool_row, column,
                                             cutlass.min(Int32(32), count - first), first, sf_base,
                                             (count + Int32(127)) // Int32(128), lane, width, self.hidden,
                                             comm.activation_dtype, exp, row_stride=self.hidden)
                    else:
                        save_column_tile(row_ptr + column, data,
                                         scales, pool_row, column,
                                         cutlass.min(Int32(32), count - first), first, sf_base,
                                         (count + Int32(127)) // Int32(128), lane, width, self.hidden,
                                         comm.activation_dtype, exp, row_stride=self.hidden)
                group += Int32(workers)
            sf_base += ((count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)) * Int32(self.sf_padding_block)
            slot_base += (count + Int32(comm.tokens_per_fc1_ready_slot - 1)) // Int32(comm.tokens_per_fc1_ready_slot)
            group_base = end

    @cute.jit
    def save_retired_fc2_columns(self, worker, workers: cutlass.Constexpr, rows, row_sf,
                                 ready, threshold, columns):
        """Requantize the saved FC2 input after this warp has finished GEMM."""
        data, sf, sizes = columns
        lane = cute.arch.lane_idx()
        width = cutlass.const_expr(self.intermediate_downproj)
        pad = cutlass.const_expr(self.token_padding_block)
        block_rows = cutlass.const_expr(self.token_comm.tokens_per_fc1_ready_slot)
        bases = self.token_comm._router.pool_expert_base_tensor(self._mega_device_workspace)
        sf_base, slot_base, task_base = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.retired_gemm_trace):
            trace_tile = cutlass.Int32(0)
        for expert in cutlass.range(self.num_experts_per_rank, unroll=1):
            count = sizes[expert]
            sf_rows = (count + cutlass.Int32(127)) // cutlass.Int32(128) * cutlass.Int32(128)
            padded = (count + cutlass.Int32(pad - 1)) // cutlass.Int32(pad) * cutlass.Int32(pad)
            task_end = task_base + cutlass.max(sf_rows, padded) // cutlass.Int32(32) * cutlass.Int32(width // 32)
            while worker < task_end:
                group = (worker - task_base) // cutlass.Int32(width // 32)
                col = ((worker - task_base) % cutlass.Int32(width // 32)) * cutlass.Int32(32)
                first = group * cutlass.Int32(32)
                row = first + lane
                raw = cutlass.Int32(0)
                words = cute.make_rmem_tensor((8,), cutlass.Int32)
                words.fill(0)
                if first < count:
                    if lane == cutlass.Int32(0):
                        ptr = ready.iterator + slot_base + first // cutlass.Int32(block_rows)
                        while cute.arch.load(ptr, cutlass.Int32, sem="acquire", scope="gpu") < threshold:
                            nanosleep(64)
                    cute.arch.sync_warp()
                    if row < count:
                        addr = rows.iterator + cutlass.Int64(bases[expert] + row) * cutlass.Int64(width) + col
                        src = cute.make_ptr(cutlass.Int32, addr.toint(), AddressSpace.gmem, assumed_align=16)
                        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)
                        cute.copy(atom, cute.make_tensor(src, cute.make_layout((8,))), words)
                        loc = cute.local_tile(row_sf, (1, 1, 1), (sf_base + row, col, cutlass.Int32(0)))
                        scale = cute.make_ptr(cutlass.Uint8, loc.iterator.toint(), AddressSpace.gmem, assumed_align=1)
                        raw = cutlass.Int32(cute.arch.load(scale, cutlass.Uint8))
                if cutlass.const_expr(self.retired_gemm_trace):
                    if cute.arch.warp_idx() == cutlass.Int32(8 - self.retired_gemm_warps):
                        self.token_comm.stamp_operand_event(1, trace_tile, 16)
                    trace_tile += cutlass.Int32(1)
                self.epilogue._store_fc2_column_group(words, raw, data, sf, row, count, col, lane, bases[expert], sf_base)
                worker += cutlass.Int32(workers)
            task_base = task_end
            slot_base += (count + cutlass.Int32(block_rows - 1)) // cutlass.Int32(block_rows)
            sf_base += sf_rows

    @cute.jit
    def token_comm_hook_kernel_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        """Cross-rank drain + workspace tail reset, performed by the transfer warps.

        The whole-CTA barrier is REQUIRED (mirrors inference's mainloop kernel-tail
        sync_threads): it forces every compute warp (scheduler / tma / mma / epilogue) to
        finish its consume loop -- including any ``ext.wait_for_input`` spin on ``fc1_ready``
        -- before the transfer warps run ``reset_tail``.  ``reset_tail`` tail-resets the
        (local, GPU-wide) ``fc1_ready`` / ``fc2_done`` counters; without this barrier a fast
        CTA's transfer warps can zero a counter that a slower compute warp is still spinning
        on, which non-deterministically deadlocks (~1/5 runs).
        """
        # Preserve the per-expert dispatch token counts before reset_tail zeros the
        # shared sizes_region.
        if cutlass.const_expr(self.enable_col_quant and not self.pdl_columns):
            self._snapshot_col_quant_expert_sizes(tidx)
        cute.arch.sync_threads()
        # reset_tail must run on EXACTLY the 4 transfer/token_in warps (8-11).  For
        # standalone_warps (16 warps) the token_back warps (12-15) must be EXCLUDED: their
        # thread_idx aliases (thread_idx % transfer_thread_count) back onto transfer warps 0-3,
        # so including them double-counts the reset_tail NVLink grid barrier -> deadlock.
        if (warp_idx >= self.dispatch_warp_id[0]) & (warp_idx <= self.dispatch_warp_id[-1]):
            self.token_comm.reset_tail()
        self.token_comm.remove_device_members()

    @cute.kernel
    def _reset_column_flag(self, flag: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        width, _, _ = cute.arch.block_dim()
        index = block * width + tid
        if index < cutlass.Int32(flag.shape[0]):
            flag[index] = cutlass.Int32(0)

    @cute.jit
    def _publish_received_rows(self, warp, lane):
        from ......helpers.ptx_helpers import red_add_release_gpu_s32
        dw = self._mega_device_workspace
        if self.token_comm._linear_cta_idx == cutlass.Int32(0) and warp == cutlass.Int32(self.dispatch_warp_id[0]):
            sizes = self.token_comm.local_expert_sizes(dw, self.token_comm._local_rank)
            previous = dw.tensor(self.col_quant_previous_sizes_region)
            snapshot = dw.tensor(self.col_quant_sizes_region)
            for block in cutlass.range_constexpr(ceil_div(self.num_experts_per_rank, 32)):
                index = lane + cutlass.Int32(32 * block)
                if index < cutlass.Int32(self.num_experts_per_rank):
                    previous[index] = snapshot[index]
                    snapshot[index] = sizes[index]
        cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_warp()
        if lane == cutlass.Int32(0):
            red_add_release_gpu_s32(dw.ptr(self.dispatch_complete_region), cutlass.Int32(1))
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _snapshot_col_quant_expert_sizes(self, tidx) -> None:
        """CTA 0 copies this rank's per-expert token counts into the persistent
        col-quant region before token_comm's tail_reset zeros ``sizes_region``."""
        dw = self._mega_device_workspace
        if self.token_comm._linear_cta_idx == Int32(0):
            sizes = self.token_comm.local_expert_sizes(dw, self.token_comm._local_rank)
            snapshot = dw.tensor(self.col_quant_sizes_region)
            previous = dw.tensor(self.col_quant_previous_sizes_region)
            block_dim_x, _, _ = cute.arch.block_dim()
            expert_idx = tidx
            while expert_idx < Int32(self.num_experts_per_rank):
                previous[expert_idx] = Int32(snapshot[expert_idx])
                snapshot[expert_idx] = Int32(sizes[expert_idx])
                expert_idx = expert_idx + block_dim_x

    # =========================================================================
    # Host launch: Router kernel -> fused MegaMoE main kernel -> top-k reduction.
    # =========================================================================

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,  # (max_tokens_per_rank, hidden) raw per-rank, symmetric heap
        activation_sf: Optional[cute.Tensor],  # source scale rows for prequantized inputs
        topk_indices: cute.Tensor,  # (max_tokens_per_rank, topk)
        topk_scores: cute.Tensor,  # (max_tokens_per_rank, topk) Float32
        fc1_weight,  # Contiguous tensor or device Int64 pointer array
        fc1_weight_sf,
        fc2_weight,  # Contiguous tensor or device Int64 pointer array
        fc2_weight_sf,
        output_activation: cute.Tensor,  # (max_tokens_per_rank, topk, hidden) final combined output
        fc1_c: Optional[cute.Tensor],  # (pool_token_capacity, intermediate_gateup) when generate_c=True
        col_quant_data: Optional[cute.Tensor],  # dispatch-pool-strided fp8 segments
        col_quant_sf: Optional[cute.Tensor],  # flat concat_e [hidden_atom][token_atom] E8M0 bytes
        overflow_flag: cute.Tensor,  # (1,) Int32, group-wide router overflow bit stored per rank
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,  # symmetric (NVLink) heap base
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
        num_valid_tokens: Optional[cute.Tensor] = None,
    ) -> None:
        self._forward(
            activation, activation_sf, topk_indices, topk_scores, fc1_weight, fc1_weight_sf,
            fc2_weight, fc2_weight_sf, output_activation, fc1_c, col_quant_data, col_quant_sf,
            overflow_flag, local_workspace, shared_workspace, peer_rank_ptr_mapper_host, stream, None, None, num_valid_tokens,
        )

    @cute.jit
    def forward_with_fc2_columns(
        self,
        activation: cute.Tensor,  # (max_tokens_per_rank, hidden) raw per-rank, symmetric heap
        activation_sf: Optional[cute.Tensor],  # source scale rows for prequantized inputs
        topk_indices: cute.Tensor,  # (max_tokens_per_rank, topk)
        topk_scores: cute.Tensor,  # (max_tokens_per_rank, topk) Float32
        fc1_weight,  # Contiguous tensor or device Int64 pointer array
        fc1_weight_sf,
        fc2_weight,  # Contiguous tensor or device Int64 pointer array
        fc2_weight_sf,
        output_activation: cute.Tensor,  # (max_tokens_per_rank, topk, hidden) final combined output
        fc1_c: Optional[cute.Tensor],  # (pool_token_capacity, intermediate_gateup) when generate_c=True
        col_quant_data: Optional[cute.Tensor],  # dispatch-pool-strided fp8 segments
        col_quant_sf: Optional[cute.Tensor],  # flat concat_e [hidden_atom][token_atom] E8M0 bytes
        overflow_flag: cute.Tensor,  # (1,) Int32, group-wide router overflow bit stored per rank
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,  # symmetric (NVLink) heap base
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
        post_act_data: Optional[cute.Tensor] = None,
        post_act_sf: Optional[cute.Tensor] = None,
    ) -> None:
        self._forward(
            activation, activation_sf, topk_indices, topk_scores, fc1_weight, fc1_weight_sf,
            fc2_weight, fc2_weight_sf, output_activation, fc1_c, col_quant_data, col_quant_sf,
            overflow_flag, local_workspace, shared_workspace, peer_rank_ptr_mapper_host, stream,
            post_act_data, post_act_sf, None,
        )

    @cute.jit
    def _forward(
        self,
        activation: cute.Tensor,  # (max_tokens_per_rank, hidden) raw per-rank, symmetric heap
        activation_sf: Optional[cute.Tensor],  # source scale rows for prequantized inputs
        topk_indices: cute.Tensor,  # (max_tokens_per_rank, topk)
        topk_scores: cute.Tensor,  # (max_tokens_per_rank, topk) Float32
        fc1_weight,  # Contiguous tensor or device Int64 pointer array
        fc1_weight_sf,
        fc2_weight,  # Contiguous tensor or device Int64 pointer array
        fc2_weight_sf,
        output_activation: cute.Tensor,  # (max_tokens_per_rank, topk, hidden) final combined output
        fc1_c: Optional[cute.Tensor],  # (pool_token_capacity, intermediate_gateup) when generate_c=True
        col_quant_data: Optional[cute.Tensor],  # dispatch-pool-strided fp8 segments
        col_quant_sf: Optional[cute.Tensor],  # flat concat_e [hidden_atom][token_atom] E8M0 bytes
        overflow_flag: cute.Tensor,  # (1,) Int32, group-wide router overflow bit stored per rank
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,  # symmetric (NVLink) heap base
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
        post_act_data: Optional[cute.Tensor],
        post_act_sf: Optional[cute.Tensor],
        num_valid_tokens: Optional[cute.Tensor],
    ) -> None:
        """Launch the Router, then the fused main kernel, then (optionally) the top-k reduce."""
        from cutlass.cutlass_dsl import Int64

        dw = self._mega_device_workspace
        local_rank = peer_rank_ptr_mapper_host.rank
        aux_shapes = self.get_aux_output_shapes()
        if cutlass.const_expr(activation.element_type is not self.token_comm.wire_dtype):
            raise TypeError("activation dtype must match the dispatch wire format.")
        if cutlass.const_expr((activation_sf is None) != self.token_comm.bf16_dispatch):
            raise ValueError("BF16 dispatch takes no activation_sf; MXFP8 dispatch requires activation_sf.")
        if cutlass.const_expr(self.generate_c):
            if cutlass.const_expr(fc1_c is None):
                raise ValueError("generate_c=True requires a receiver-domain fc1_c tensor.")
            self._validate_fixed_matrix(
                fc1_c, cutlass.BFloat16, aux_shapes["fc1_c"]
            )
        if cutlass.const_expr(self.enable_col_quant and self.fc1_pass != "checkpoint"):
            if cutlass.const_expr(col_quant_data is None or col_quant_sf is None):
                raise ValueError("enable_col_quant=True requires data and scale outputs.")
            self._validate_fixed_matrix(
                col_quant_data,
                self.ab_dtype,
                aux_shapes["col_quant_data"],
            )
            self._validate_fixed_vector(
                col_quant_sf, cutlass.Uint8, aux_shapes["col_quant_sf"][0]
            )
        self.token_comm.launch_router(
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            local_rank=local_rank,
            local_workspace=local_workspace,
            shared_workspace=shared_workspace,
            peer_rank_ptr_mapper_host=peer_rank_ptr_mapper_host,
            device_workspace=dw,
            overflow_flag=overflow_flag,
            stream=stream,
        )
        peer_mapper = peer_rank_ptr_mapper_host.make_device_object()
        dw.assign_device_members(local_workspace, shared_workspace)
        if cutlass.const_expr(self.pdl_columns):
            # Keep the host-side base independent of DeviceWorkspace's temporary
            # kernel-region bindings, which are rebuilt while tracing the megakernel.
            columns_flag_ptr = cute.make_ptr(cutlass.Int32,
                                             local_workspace.toint() + Int64(dw.offset(self.dispatch_complete_region)),
                                             AddressSpace.gmem, assumed_align=16)
            column_flags = 1 + (ceil_div(self.pool_token_capacity, 128) if cutlass.const_expr(self.pdl_tile_columns) else 0)
            flags = cute.make_tensor(columns_flag_ptr, cute.make_layout((column_flags,)))
            self._reset_column_flag(flags).launch(grid=[ceil_div(flags.shape[0], 128), 1, 1],
                                                  block=[128, 1, 1], stream=stream)

        activation_pool = self.token_comm.fc1_activation_tensor(dw)
        _sf_pool_atom = self.token_comm.fc1_activation_sf_tensor(dw)
        activation_sf_pool = cute.make_tensor(
            _sf_pool_atom.iterator,
            cute.make_layout(
                (self.token_comm.worst_case_sf_token_count, self.hidden // self.sf_vec_size),
                stride=(self.token_comm.activation_sf_hidden_padded, 1),
            ),
        )
        fc1_output = dw.tensor(self.fc1_output_region)
        counters = (
            dw.tensor(self.topk_reduce_counter_region) if cutlass.const_expr(self.topk_reduce_persistent) else None
        )
        fc1_output_sf = dw.tensor(self.fc1_output_sf_region)
        fc1_done_counter = dw.tensor(self.fc1_done_counter_region)
        pool_topk_scores = self.token_comm.fc1_topk_scores_tensor(dw)

        if cutlass.const_expr(self.reduce_topk_in_kernel):
            # In-kernel top-k reduce (epi_warps + bf16 combine)
            pre_reduced = cute.make_tensor(
                output_activation.iterator,
                cute.make_layout(
                    (output_activation.shape[0], 1, output_activation.shape[1]),
                    stride=(output_activation.stride[0], output_activation.stride[0], output_activation.stride[1]),
                ),
            )
            pre_reduced_sf = None
        else:
            pre_reduced = self.token_comm.pre_reduced_activation_tensor(dw)
            pre_reduced_sf = self.token_comm.pre_reduced_activation_sf_tensor(dw)
        if cutlass.const_expr(self.batch_invariant and self.skip_topk_reduce):
            self._route_reset(topk_indices, pre_reduced, None, stream)

        if cutlass.const_expr(self.token_comm.token_back_push_data):
            # token_back-by-dispatch (standalone_warps / reuse_dispatch_warps)
            fc2_output = self.token_comm.fc2_activation_tensor(dw)
        else:
            # epi_warps: the epilogue peer-writes FC2 directly.
            _combine_hidden = pre_reduced.shape[2]
            fc2_output = cute.make_tensor(
                pre_reduced.iterator,
                cute.make_layout(
                    (pre_reduced.shape[0] * pre_reduced.shape[1], _combine_hidden), stride=(_combine_hidden, 1)
                ),
            )

        weight_descriptor_workspace = None
        if cutlass.const_expr(self.weight_storage_mode == "discrete"):
            weight_descriptor_workspace = dw.ptr(self.weight_descriptor_region)

        post_act_columns = None
        if cutlass.const_expr(self.fc1_fuse_columns):
            if cutlass.const_expr(post_act_data is None or post_act_sf is None):
                raise ValueError("FC1 column quantization requires DATA and SF destination buffers.")
            self._validate_fixed_matrix(post_act_data, self.ab_dtype, aux_shapes["post_act_data"])
            self._validate_fixed_vector(post_act_sf, cutlass.Uint8, aux_shapes["post_act_sf"][0])
            post_act_columns = (post_act_data, post_act_sf, self.token_comm.local_expert_sizes(dw, local_rank))

        super().__call__(
            activation_pool,
            fc1_weight,
            activation_sf_pool,
            fc1_weight_sf,
            fc1_output,
            fc1_output_sf,
            fc2_weight,
            fc2_weight_sf,
            fc2_output,
            pool_topk_scores,
            fc1_done_counter,
            offs=None,
            max_active_clusters=self.launch_cluster_count,
            stream=stream,
            fc1_c=fc1_c,
            overflow_flag=overflow_flag,
            mega_peer_rank_ptr_mapper=peer_mapper,
            mega_local_rank=local_rank,
            mega_local_workspace=local_workspace,
            mega_shared_workspace=shared_workspace,
            mega_activation=activation,
            mega_activation_sf=activation_sf,
            mega_pre_reduced_activation=pre_reduced,
            mega_pre_reduced_activation_sf=pre_reduced_sf,
            weight_descriptor_workspace=weight_descriptor_workspace,
            x_col_data=col_quant_data if cutlass.const_expr(self.in_kernel_x_columns) else None,
            x_col_sf=col_quant_sf if cutlass.const_expr(self.in_kernel_x_columns) else None,
            post_act_columns=post_act_columns,
        )

        # With PDL, launch the column kernel immediately after its producer, then reduce.
        run_reduce = cutlass.const_expr(not self.reduce_topk_in_kernel and not self.skip_topk_reduce and not self.fc1_only)
        if cutlass.const_expr(run_reduce):
            # Masked slots have no FC2 writer and can contain a previous call's data.
            indices = topk_indices if cutlass.const_expr(self.batch_invariant or self.rank_bf16) else None
            scores = None if cutlass.const_expr(self.apply_topk_at_fc1) else topk_scores
            if cutlass.const_expr(self.topk_reduce_persistent != (num_valid_tokens is not None)):
                raise ValueError("num_valid_tokens is required exactly when topk_reduce_persistent=True.")
            if cutlass.const_expr(not self.pdl_columns):
                self._topk_reduce(
                    pre_reduced, pre_reduced_sf, output_activation, scores, stream,
                    counters=counters, num_tokens_dev=num_valid_tokens, topk_indices=indices,
                )

        if cutlass.const_expr(self.enable_col_quant and self.fc1_pass != "checkpoint"):
            # Requantize the received X pool using the snapshotted per-expert counts.
            lw = local_workspace
            data_offset = dw.offset(
                self.token_comm.bf16_source_region if self.token_comm.bf16_dispatch else self.token_comm.fc1_activation_region
            )
            sf_offset = dw.offset(self.token_comm.fc1_activation_sf_region)
            sizes_offset = dw.offset(self.col_quant_sizes_region)
            sf_pool_bytes = self.token_comm.worst_case_sf_token_count * (self.hidden // self.sf_vec_size)
            src_data = cute.make_tensor(
                cute.make_ptr(
                    self.token_comm.wire_dtype, lw.toint() + Int64(data_offset), AddressSpace.gmem, assumed_align=128
                ),
                cute.make_layout(
                    (self.token_comm.worst_case_token_count, self.hidden), stride=(self.hidden, 1)
                ),
            )
            src_sf_u8 = None
            if cutlass.const_expr(not self.token_comm.bf16_dispatch):
                src_sf_u8 = cute.make_tensor(
                    cute.make_ptr(cutlass.Uint8, lw.toint() + Int64(sf_offset), AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((sf_pool_bytes,)),
                )
            expert_sizes = cute.make_tensor(
                cute.make_ptr(cutlass.Int32, lw.toint() + Int64(sizes_offset), AddressSpace.gmem, assumed_align=16),
                cute.make_layout((self.num_experts_per_rank,)),
            )
            previous_expert_sizes = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Int32,
                    lw.toint() + Int64(dw.offset(self.col_quant_previous_sizes_region)),
                    AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout((self.num_experts_per_rank,)),
            )
            if cutlass.const_expr(self.in_kernel_x_columns):
                self.col_quant.finish_fused_columns(expert_sizes, previous_expert_sizes, col_quant_data,
                                                    col_quant_sf).launch(grid=[self.num_experts_per_rank, 1, 1],
                                                    block=[self.col_quant.ThreadsPerCta, 1, 1], stream=stream)
            elif cutlass.const_expr(self.pdl_columns):
                self.col_quant(src_data, src_sf_u8, expert_sizes, col_quant_data, col_quant_sf, stream,
                               previous_expert_token_sizes=previous_expert_sizes,
                               dispatch_ready=flags,
                               wait_for_tiles=self.pdl_tile_columns,
                               required_warps=self.launch_cluster_count * self.cluster_shape_mn[0]
                                              * self.cluster_shape_mn[1] * len(self.dispatch_warp_id))
            else:
                # Row-major output leaves retired rows unspecified. Clearing requires K-major.
                self.col_quant(src_data, src_sf_u8, expert_sizes, col_quant_data, col_quant_sf, stream)
