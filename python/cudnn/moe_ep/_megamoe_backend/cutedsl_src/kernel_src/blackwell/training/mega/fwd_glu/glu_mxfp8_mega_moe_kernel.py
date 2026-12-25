# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Full MegaMoE (multi-rank) mxfp8 GLU training-forward kernel."""

from typing import Any, Literal, Optional, Tuple, Type

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace

from ......api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.mxfp8_col_requant import Mxfp8ColRequant
from ......helpers.route_reset import ClearInvalidRoutes
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.topk_reduce import TopkReduce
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


_AB_DTYPE_TO_QUANT_KIND = {cutlass.Float8E4M3FN: QuantKind.mxfp8_e4m3, cutlass.Float8E5M2: QuantKind.mxfp8_e5m2}
_QUANT_KIND_TO_AB_DTYPE = {str(k): d for d, k in _AB_DTYPE_TO_QUANT_KIND.items()}

# TVM-FFI export symbol for the AOT-compiled callable (consumed by ``tester.compiler``).
_aot_symbol_prefix = "blackwell_mega_moe_glu_mxfp8_aot"


class Sm100MegaMoEMxfp8GluKernel(Sm100Mxfp8GluFc12Kernel, KernelClass):
    """Multi-rank MegaMoE wrapper around the lean mxfp8 GLU FC12 kernel."""

    topk_reduce_counter_region = "blackwell.glu_mxfp8.mega.topk_reduce_counters"
    fc1_output_region = "blackwell.glu_mxfp8.mega.fc1_output"
    fc1_output_sf_region = "blackwell.glu_mxfp8.mega.fc1_output_sf"
    fc1_done_counter_region = "blackwell.glu_mxfp8.mega.fc1_done_counter"
    sched_work_id_region = "blackwell.glu_mxfp8.mega.sched_work_id"
    col_quant_sizes_region = "blackwell.glu_mxfp8.mega.col_quant_expert_token_sizes"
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
            "fc2_tma_stages": OptionalRequirement(int),
            "enable_col_quant": OptionalRequirement(bool),
            "col_quant_num_ctas": OptionalRequirement(int),
            "weight_storage_mode": OptionalRequirement(str),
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
            + activation_suffix(self.activation_variant)
            + ("_persistent" if self.topk_reduce_persistent else "")
            + ("_phase" if self.schedule_mode == "phase_interleave" else "")
            + ("_stgfc11" if self.use_stg_fc1 else "")
            + ("_stgfc1c1" if self.use_stg_fc1_c else "")
            + ("" if self.gate_up_interleaved else "_gusplit")
            + ("_bi_v1_mxq2" if self.batch_invariant else "")
            + (f"_cqctas{self._col_quant_num_ctas}" if self.batch_invariant and self.enable_col_quant and self._col_quant_num_ctas > 0 else "")
            + (f"_pool{self.pool_token_capacity}" if self.token_comm.physical_capacity_mode else "")
            + ("_skiptopk" if self.skip_topk_reduce else "")
            + ("_clearcoltail1" if self.enable_col_quant else "")
            + (f"_lb{self.load_balance_mode}" if self.load_balance_mode != "static" else "")
        )

    def aot_compile(self, out_path: Optional[str] = None, **_compile_kwargs):
        """Compile against fake (metadata-only) inputs; ``out_path=None`` returns the in-memory callable."""
        import math

        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
        from cutlass.cute.typing import AddressSpace, sym_int64
        from cutlass.cutlass_dsl import Int32, Int64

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
            activation=fake_tensor(self.token_comm.activation_dtype, (tokens, hidden), (1, 0), {0}, 16),
            activation_sf=fake_tensor(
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

        if self.enable_col_quant:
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
        apply_topk_at_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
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
        if ab_dtype not in _AB_DTYPE_TO_QUANT_KIND:
            raise ValueError(f"ab_dtype {ab_dtype} has no mxfp8 QuantKind.")
        num_experts_per_rank, intermediate_gateup, _hidden = static_expert_shape
        combine_format = CombineFormat.parse("bf16" if combine_format is None else str(combine_format))
        problem_desc = ProblemDesc(
            {
                "expert_count": world_size * num_experts_per_rank,
                "intermediate_gateup_size": intermediate_gateup,
                "hidden_size": hidden,
                "quant_kind": str(_AB_DTYPE_TO_QUANT_KIND[ab_dtype]),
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
                "generate_c": generate_c,
                "use_stg_fc1": use_stg_fc1,
                "use_stg_fc1_c": use_stg_fc1_c,
                "act_func": act_func,
                "fc2_use_bulk": fc2_use_bulk,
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
        ab_dtype = _QUANT_KIND_TO_AB_DTYPE[_quant_kind]
        static_expert_shape = (
            problem_desc["expert_count"] // world_size,
            problem_desc["intermediate_gateup_size"],
            hidden,
        )

        mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        cluster_shape_mnk = impl_desc["cluster_shape_mnk"]
        use_2cta_instrs = impl_desc["use_2cta_instrs"]
        group_hint = impl_desc["group_hint"]
        self.schedule_mode = impl_desc.get("schedule_mode", "grouped")
        if not self.batch_invariant and self.schedule_mode != "grouped":
            raise ValueError("Blackwell MXFP8 phase_interleave requires batch_invariant=True.")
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
        generate_c = impl_desc["generate_c"]
        use_stg_fc1 = impl_desc["use_stg_fc1"]
        use_stg_fc1_c = bool(impl_desc.get("use_stg_fc1_c") or False)
        act_func = impl_desc["act_func"]
        fc2_use_bulk = impl_desc["fc2_use_bulk"]
        fc2_tma_stages = impl_desc.get("fc2_tma_stages")
        weight_storage_mode = impl_desc.get("weight_storage_mode") or "contiguous"
        skip_topk_reduce = bool(impl_desc.get("skip_topk_reduce") or False)
        self.enable_col_quant = bool(impl_desc.get("enable_col_quant") or False)
        self._col_quant_num_ctas = int(impl_desc.get("col_quant_num_ctas") or -1)

        if static_expert_shape is None:
            raise NotImplementedError("Sm100MegaMoEMxfp8GluKernel requires a static_expert_shape.")
        if hidden != static_expert_shape[2]:
            raise ValueError(f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]}).")
        token_back_by_dispatch = token_back_mode != "epi_warps"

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
        if fc2_use_bulk and not combine_format.is_quantized:
            raise ValueError("fc2_use_bulk currently supports only a quantized (mxfp8) combine format.")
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
            apply_topk_in_fc1=self.apply_topk_at_fc1,
            generate_c=generate_c,
            use_stg_fc1=use_stg_fc1,
            use_stg_fc1_c=use_stg_fc1_c,
            gate_up_interleaved=impl_desc.get("gate_up_interleaved") is not False,
            act_func=act_func,
            fc2_use_bulk=fc2_use_bulk,
            fc2_tma_stages=fc2_tma_stages,
            weight_storage_mode=weight_storage_mode,
        )

        # --- Warp topology: expand to 12 warps (or 16 for standalone token-back). ---
        self.enable_token_comm = True
        self.dispatch_warp_id = (8, 9, 10, 11)
        self.token_back_mode = token_back_mode
        self.token_back_standalone = token_back_by_dispatch and token_back_mode == "standalone_warps"
        self.token_back_warp_id = (12, 13, 14, 15) if self.token_back_standalone else None
        num_token_back_warps = len(self.token_back_warp_id) if self.token_back_standalone else 0
        self.threads_per_cta = 32 * (len(self.epilogue_warp_id) + 4 + len(self.dispatch_warp_id) + num_token_back_warps)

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
        self.reduce_topk_in_kernel = fc2_in_kernel_topk_reduce
        self.token_back_schedule_mode = load_balance_mode if load_balance_mode == "atomic_counter" else "static"

        # --- next Router-push token communication component. ---
        mma_cta_count = 2 if use_2cta_instrs else 1
        cta_tile_m = mma_tiler_mnk[0] // mma_cta_count
        cluster_m, cluster_n = self.cluster_shape_mn
        tokens_per_fc1_ready_slot = cta_tile_m * cluster_m
        hidden_per_fc2_cluster_tile = cta_tile_m * cluster_m
        fc2_done_signals_per_token_tile = ceil_div(hidden, hidden_per_fc2_cluster_tile) * cluster_m * cluster_n
        promised_launchable_sm_count = launch_cluster_count * cluster_m * cluster_n
        quant_kind = _AB_DTYPE_TO_QUANT_KIND[ab_dtype]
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
                "interleave_source_ranks": True,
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

        # Build the scheduler
        _ec, _ig, _hd = static_expert_shape
        self._build_scheduler(
            expert_cnt=_ec, intermediate_gateup=_ig, hidden_dim=_hd, launch_cluster_count=launch_cluster_count
        )
        self._sched_smem_bytes = self.sched_smem_ws.total_bytes
        sched_local_bytes, sched_shared_bytes = self.sched_device_ws.local_and_shared_bytes
        assert sched_local_bytes <= 16 and sched_shared_bytes == 0

        # --- Post-kernel top-k reduction (skipped under in-kernel REDG reduce). ---
        self._topk_reduce = (
            None
            if fc2_in_kernel_topk_reduce or skip_topk_reduce
            else TopkReduce(
                hidden, num_topk, combine_format,
                num_experts=self.num_total_experts if self.batch_invariant else None,
                batch_invariant=self.batch_invariant,
                persistent=self.topk_reduce_persistent,
                num_sms=promised_launchable_sm_count,
            )
        )

        # --- Device workspace (next model): fc1 pool/output + token_comm regions. ---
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
            )

    def get_aux_output_shapes(self) -> dict:
        """Return receiver-domain auxiliary output shapes."""
        return {
            "fc1_c": (self.pool_token_capacity, self.intermediate_gateup),
            "col_quant_data": (self.pool_token_capacity, self.hidden),
            "col_quant_sf": (
                self.token_comm.worst_case_sf_token_count
                * (self.hidden // self.sf_vec_size),
            ),
        }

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

        device_workspace = DeviceWorkspace()
        device_workspace.register(
            self.fc1_output_region,
            self.ab_dtype,
            (self.pool_token_capacity, self.intermediate_downproj),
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
        """No-op: FC1 input readiness is enforced by the scheduler extension's fc1_ready spin."""
        pass

    @cute.jit
    def token_comm_hook_dispatch_warp_body(self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx):
        """Transfer warps (8-11): pull activation from peers into the local FC1 pool."""
        self.token_comm.token_in(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())
        if cutlass.const_expr(self.token_comm.token_back_enabled and not self.token_back_standalone):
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
        if cutlass.const_expr(self.enable_col_quant):
            self._snapshot_col_quant_expert_sizes(tidx)
        cute.arch.sync_threads()
        # reset_tail must run on EXACTLY the 4 transfer/token_in warps (8-11).  For
        # standalone_warps (16 warps) the token_back warps (12-15) must be EXCLUDED: their
        # thread_idx aliases (thread_idx % transfer_thread_count) back onto transfer warps 0-3,
        # so including them double-counts the reset_tail NVLink grid barrier -> deadlock.
        if (warp_idx >= self.dispatch_warp_id[0]) & (warp_idx <= self.dispatch_warp_id[-1]):
            self.token_comm.reset_tail()
        self.token_comm.remove_device_members()

    @cute.jit
    def _snapshot_col_quant_expert_sizes(self, tidx) -> None:
        from cutlass.cutlass_dsl import Int32, Int64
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
        activation_sf: cute.Tensor,  # (max_tokens_per_rank, hidden // sf_vec_size), symmetric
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
        """Launch the Router, then the fused main kernel, then (optionally) the top-k reduce."""
        from cutlass.cutlass_dsl import Int64

        dw = self._mega_device_workspace
        local_rank = peer_rank_ptr_mapper_host.rank
        aux_shapes = self.get_aux_output_shapes()
        if cutlass.const_expr(self.generate_c):
            if cutlass.const_expr(fc1_c is None):
                raise ValueError("generate_c=True requires a receiver-domain fc1_c tensor.")
            self._validate_fixed_matrix(
                fc1_c, cutlass.BFloat16, aux_shapes["fc1_c"]
            )
        if cutlass.const_expr(self.enable_col_quant):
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
        )

        # Late routing folds the scores into the post-kernel reduction.
        if cutlass.const_expr(not self.reduce_topk_in_kernel and not self.skip_topk_reduce):
            # Masked slots have no FC2 writer and can contain a previous call's data.
            indices = topk_indices if cutlass.const_expr(self.batch_invariant) else None
            scores = None if cutlass.const_expr(self.apply_topk_at_fc1) else topk_scores
            if cutlass.const_expr(self.topk_reduce_persistent != (num_valid_tokens is not None)):
                raise ValueError("num_valid_tokens is required exactly when topk_reduce_persistent=True.")
            self._topk_reduce(
                pre_reduced, pre_reduced_sf, output_activation, scores, stream,
                counters=counters, num_tokens_dev=num_valid_tokens, topk_indices=indices,
            )

        # Post-kernel token-axis MXFP8 requantization of the preserved dispatch-local
        # FC1 activation pool, stored by the tail snapshot of per-expert token counts.
        if cutlass.const_expr(self.enable_col_quant):
            lw = local_workspace
            data_offset = dw.offset(self.token_comm.fc1_activation_region)
            sf_offset = dw.offset(self.token_comm.fc1_activation_sf_region)
            sizes_offset = dw.offset(self.col_quant_sizes_region)
            sf_pool_bytes = self.token_comm.worst_case_sf_token_count * (self.hidden // self.sf_vec_size)
            src_data = cute.make_tensor(
                cute.make_ptr(
                    self.ab_dtype, lw.toint() + Int64(data_offset), AddressSpace.gmem, assumed_align=128
                ),
                cute.make_layout(
                    (self.token_comm.worst_case_token_count, self.hidden), stride=(self.hidden, 1)
                ),
            )
            src_sf_u8 = cute.make_tensor(
                cute.make_ptr(cutlass.Uint8, lw.toint() + Int64(sf_offset), AddressSpace.gmem, assumed_align=16),
                cute.make_layout((sf_pool_bytes,)),
            )
            expert_sizes = cute.make_tensor(
                cute.make_ptr(cutlass.Int32, lw.toint() + Int64(sizes_offset), AddressSpace.gmem, assumed_align=16),
                cute.make_layout((self.num_experts_per_rank,)),
            )
            # Local integration ABI: retired-row clearing requires K-major output, and
            # MoeEP leaves the row-major capacity tail unspecified.
            self.col_quant(
                src_data,
                src_sf_u8,
                expert_sizes,
                col_quant_data,
                col_quant_sf,
                stream,
            )
