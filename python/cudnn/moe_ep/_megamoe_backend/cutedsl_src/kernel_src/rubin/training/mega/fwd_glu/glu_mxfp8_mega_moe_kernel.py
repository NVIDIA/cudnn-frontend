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
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.topk_reduce import TopkReduce
from ......helpers.utils import ceil_div, round_up
from ......quant_def import CombineFormat, QuantKind
from ......communication.nvlink_domain.token_comm_deterministic import (
    CtaSpTokenCommDeterministic,
    resolve_receive_limit,
)
from ......helpers.training_fwd_batch_invariant import (
    StaticTrainingFwd,
    activation_suffix,
    training_fwd_activation,
    validate_training_fwd_batch_invariant,
)
from .....schedulers.fc12_scheduler import minimum_phase_interleave_hint, minimum_phase_interleave_ring_token_blocks

_UNSPECIFIED = object()
from .....schedulers.non_clc_mixed_cga import NonClcMixedCgaConfig
from ......helpers.discrete_weight import (
    WeightStorageMode,
    discrete_weight_descriptor_workspace_alignment,
    discrete_weight_descriptor_workspace_size,
)
from .glu_mxfp8_fc12_kernel import Sm107Mxfp8GluFc12Kernel
from .glu_mxfp8_fused_col_quant import FusedColQuant
from ..helpers.constants import SupportedMmaTileM


_AB_DTYPE_TO_QUANT_KIND = {cutlass.Float8E4M3FN: QuantKind.mxfp8_e4m3, cutlass.Float8E5M2: QuantKind.mxfp8_e5m2}
_QUANT_KIND_TO_AB_DTYPE = {str(k): d for d, k in _AB_DTYPE_TO_QUANT_KIND.items()}

# TVM-FFI export symbol for the AOT-compiled callable (consumed by ``tester.compiler``).
_aot_symbol_prefix = "rubin_mega_moe_glu_mxfp8_aot"


class Sm107MegaMoEMxfp8GluKernel(Sm107Mxfp8GluFc12Kernel, KernelClass):
    """Multi-rank MegaMoE wrapper around the lean mxfp8 GLU FC12 kernel.

    Fused path: the GEMM CTAs' transfer warps run token_in / token_back. Dedicated comm
    clusters exist only in the CTA-Sp stages (``Sm107GluThreeStageKernel`` overrides the
    ``_init_comm_ctas`` / ``_token_comm_impl_extra`` / ``_build_token_comm_smem`` hooks).
    """

    comm_clusters = 0

    topk_reduce_counter_region = "rubin.glu_mxfp8.mega.topk_reduce_counters"
    fc1_output_region = "rubin.glu_mxfp8.mega.fc1_output"
    fc1_output_sf_region = "rubin.glu_mxfp8.mega.fc1_output_sf"
    fc1_done_counter_region = "rubin.glu_mxfp8.mega.fc1_done_counter"
    sched_work_id_region = "rubin.glu_mxfp8.mega.sched_work_id"
    col_quant_sizes_region = "rubin.glu_mxfp8.mega.col_quant_expert_token_sizes"
    weight_descriptor_region = "rubin.glu_mxfp8.mega.weight_descriptors"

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
            "schedule_mode": str,
            "token_padding_block": int,
            "sf_padding_block": int,
            "load_balance_mode": str,
            "fc2_done_per_token_tile": OptionalRequirement(bool),
            "token_in_prefetch_metadata": OptionalRequirement(bool),
            "token_in_async_flags": OptionalRequirement(bool),
            "router_max_cta_capacity": OptionalRequirement(int),
            "tail_pdl": OptionalRequirement(bool),
            "force_static_sched": bool,
            "clc_bundle_size": Optional[int],
            "num_sched_stages": Optional[int],
            "acc_dtype": type,
            "sf_vec_size": int,
            "launch_cluster_count": int,
            "fallback_cluster_shape_mn": OptionalRequirement(Optional[tuple]),
            "preferred_cluster_count": OptionalRequirement(Optional[int]),
            "fallback_cluster_count": OptionalRequirement(Optional[int]),
            "drop_on_overflow": bool,
            "fc2_in_kernel_topk_reduce": bool,
            "topk_reduce_persistent": OptionalRequirement(bool),
            "token_back_mode": str,
            "epi_flag_batch": tuple,
            "flag_batch": int,
            "generate_c": bool,
            "use_stg_fc1": bool,
            "act_func": str,
            "fc2_use_bulk": bool,
            "fc2_tma_stages": OptionalRequirement(int),
            "fc2_ublk_bytes": OptionalRequirement(int),
            "epi_defer_bulk_drain": OptionalRequirement(bool),
            "enable_col_quant": OptionalRequirement(bool),
            "fuse_routed_col_quant": OptionalRequirement(bool),
            "weight_storage_mode": OptionalRequirement(str),
            "gate_up_interleaved": OptionalRequirement(bool),
            "dispatch_prologue_experts": OptionalRequirement(int),
            "dispatch_streaming_clusters": OptionalRequirement(int),
            "epi_async_flags": OptionalRequirement(bool),
            "interleave_source_ranks": OptionalRequirement(bool),
            # Ring workspace: token blocks requested for the dispatch pool and FC1 output (None or 0: off).
            "ring_token_blocks": OptionalRequirement(Optional[int]),
        }

    def name(self) -> str:
        return (
            f"sm107_megamoe_glu_{self.quant_kind}_m{self.mma_tiler_mnk[0]}n{self.mma_tiler_mnk[1]}"
            f"k{self.mma_tiler_mnk[2]}_e{self.expert_count}_ep{self.world_size}_topk{self.topk}_"
            f"cluster{self.cluster_shape_mnk}_"
            f"h{self.hidden_size}_i{self.intermediate_gateup_size}_combine{self.combine_format}_"
            f"clamp{self.gate_up_clamp}_"
            f"tokenback{self.token_back_mode}_hint{self.group_hint}_"
            f"epi{self.epi_flag_batch[0]}x{self.epi_flag_batch[1]}_tif{self.flag_batch}_"
            f"sched{self.schedule_mode}_work{self.load_balance_mode}_"
            f"deterministic_mtpr{self.max_tokens_per_rank}_mrpr{self.max_recv_size_per_rank}_"
            f"drop{int(self.drop_on_overflow)}_lc{self.launch_cluster_count}_"
            f"fallback{self.fallback_cluster_shape_mn}_prefc{self.preferred_cluster_count}_"
            f"fallbackc{self.fallback_cluster_count}_"
            f"genc{int(self.generate_c)}_stgfc1{int(self.use_stg_fc1)}_topkfc1{int(self.apply_topk_in_fc1)}_"
            f"fc2bulk{int(self.fc2_use_bulk)}x{self.fc2_tma_stages}_"
            f"redtopk{int(self.reduce_topk_in_kernel)}_"
            f"weight{self.weight_storage_mode}"
            + activation_suffix(self.activation_variant)
            + ("_persistent" if self.topk_reduce_persistent else "")
            + ("" if self.gate_up_interleaved else "_gusplit")
            + (
                f"_dpro{self._dispatch_prologue_experts}x{self._dispatch_streaming_clusters}"
                if self._dispatch_prologue_experts is not None
                else ""
            )
            + ("_fc2tile" if self.fc2_done_per_token_tile else "")
            + ("_tinpf" if self._token_in_prefetch_metadata else "")
            + ("_tinaf" if self._token_in_async_flags else "")
            + (f"_rcap{self._router_max_cta_capacity}" if self._router_max_cta_capacity else "")
            + ("_tailpdl" if self._tail_pdl else "")
            + ("_epiasync" if self.epi_async_flags else "")
            + (f"_ublk{self.fc2_ublk_bytes}" if self.fc2_ublk_bytes != 128 else "")
            + ("_epidefer" if self.epi_defer_bulk_drain else "")
            + (f"_bi_v1_mxq2_colq{int(self.enable_col_quant)}" if self.batch_invariant else "")
            + (f"_pool{self.pool_token_capacity}" if self.token_comm.physical_capacity_mode else "")
            + ("_fusercq" if self.fuse_routed_col_quant else "")
            + ("_ilv1" if self.token_comm.interleave_source_ranks else "")
            + (f"_rtb{self.ring_token_blocks}" if self.ring_token_blocks else "")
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

        # These fake extents determine the dynamic axes' divisibility. The BI router also
        # accepts a shorter dense input, including a single token in a larger workspace.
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

    @staticmethod
    def resolve_routed_defaults(
        *,
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        intermediate_gateup: int,
        hidden: int,
        launch_cluster_count: int,
        max_tokens_per_rank: int,
        num_topk: int,
        token_padding_block: int,
        sf_padding_block: int,
        token_back_mode: str,
        enable_col_quant: bool,
        fc2_in_kernel_topk_reduce: bool = False,
        dispatch_prologue_experts: Optional[int] = None,
        dispatch_streaming_clusters: Optional[int] = None,
        schedule_mode=_UNSPECIFIED,
        load_balance_mode=_UNSPECIFIED,
        group_hint=_UNSPECIFIED,
        epi_flag_batch=_UNSPECIFIED,
        flag_batch: int = 1,
        use_stg_fc1=_UNSPECIFIED,
        fc2_use_bulk=_UNSPECIFIED,
        fc2_tma_stages: Optional[int] = None,
        fc2_ublk_bytes=_UNSPECIFIED,
        epi_defer_bulk_drain=_UNSPECIFIED,
        epi_async_flags=_UNSPECIFIED,
        fc2_done_per_token_tile=_UNSPECIFIED,
        token_in_prefetch_metadata=_UNSPECIFIED,
        token_in_async_flags=_UNSPECIFIED,
        router_max_cta_capacity=_UNSPECIFIED,
        tail_pdl=_UNSPECIFIED,
        fuse_routed_col_quant=_UNSPECIFIED,
        promised_sm_override: Optional[int] = None,
    ) -> dict:
        """Single source of truth for routed-only Pure Mega fast defaults while honoring explicit overrides."""
        def _unset(val):
            return val is _UNSPECIFIED or val is None

        cluster_m, cluster_n = tuple(cluster_shape_mnk)[:2]
        per_cta_m = mma_tiler_mnk[0] // (2 if use_2cta_instrs else 1)
        eff_epi_batch = (1, 1) if _unset(epi_flag_batch) else tuple(epi_flag_batch)
        blocks_fc1 = ceil_div(intermediate_gateup, mma_tiler_mnk[1] * cluster_n)
        blocks_fc2 = ceil_div(hidden, mma_tiler_mnk[1] * cluster_n)
        safe_pi_hint = ceil_div(
            minimum_phase_interleave_hint(
                blocks_fc1=blocks_fc1,
                blocks_fc2=blocks_fc2,
                launch_cluster_cnt_merge_as_preferred=launch_cluster_count,
            ),
            eff_epi_batch[0],
        ) * eff_epi_batch[0]
        pi_fits = (
            tuple(mma_tiler_mnk) == (256, 256, 128)
            and cluster_n == 1
            and intermediate_gateup % 256 == 0
            and hidden % 256 == 0
            and dispatch_prologue_experts is None
            and dispatch_streaming_clusters is None
            and load_balance_mode != "static"
            and (_unset(group_hint) or group_hint >= safe_pi_hint)
        )
        if _unset(schedule_mode):
            schedule_mode = "phase_interleave" if pi_fits else "grouped"
        if _unset(load_balance_mode):
            load_balance_mode = "atomic_counter" if schedule_mode == "phase_interleave" else "static"
        epi_flag_batch = eff_epi_batch
        if _unset(group_hint):
            group_hint = max(2, safe_pi_hint) if schedule_mode == "phase_interleave" else launch_cluster_count
        if _unset(use_stg_fc1):
            use_stg_fc1 = True
        if _unset(fc2_use_bulk):
            fc2_use_bulk = bool(
                token_back_mode == "epi_warps"
                and hidden % mma_tiler_mnk[1] == 0
                and fc2_tma_stages is None
            )
        if _unset(fc2_ublk_bytes):
            fc2_ublk_bytes = (
                256
                if (fc2_use_bulk and token_back_mode == "epi_warps" and fc2_tma_stages in (None, 1))
                else 128
            )
        if _unset(epi_defer_bulk_drain):
            epi_defer_bulk_drain = True
        if _unset(epi_async_flags):
            epi_async_flags = bool(max(epi_flag_batch) <= 4)
        if _unset(fc2_done_per_token_tile):
            fc2_done_per_token_tile = bool(
                load_balance_mode == "atomic_counter" or token_back_mode == "epi_warps"
            )
        if _unset(token_in_prefetch_metadata):
            token_in_prefetch_metadata = True
        if _unset(token_in_async_flags):
            token_in_async_flags = bool(flag_batch == 1)
        if router_max_cta_capacity is _UNSPECIFIED:
            routed_tokens = max_tokens_per_rank * num_topk
            promised_sms = (
                promised_sm_override
                if promised_sm_override is not None
                else launch_cluster_count * cluster_m * cluster_n
            )
            if (
                4096 <= routed_tokens <= 4096 * 128
                and ceil_div(routed_tokens, 4096) + 1 <= promised_sms
            ):
                router_max_cta_capacity = 4096
            else:
                router_max_cta_capacity = None
        if _unset(tail_pdl):
            tail_pdl = True
        if _unset(fuse_routed_col_quant):
            is_breuse = per_cta_m == 256
            fc2_is_tma = fc2_use_bulk and token_back_mode != "epi_warps"
            fuse_routed_col_quant = bool(
                enable_col_quant
                and not is_breuse
                and use_stg_fc1
                and not fc2_is_tma
                and not fc2_in_kernel_topk_reduce
                and (not fc2_use_bulk or fc2_tma_stages in (None, 1))
                and token_padding_block == 128
                and sf_padding_block == 128
                and mma_tiler_mnk[1] == 256
                and hidden % 256 == 0
            )
        return dict(
            schedule_mode=schedule_mode,
            load_balance_mode=load_balance_mode,
            group_hint=group_hint,
            epi_flag_batch=epi_flag_batch,
            use_stg_fc1=use_stg_fc1,
            fc2_use_bulk=fc2_use_bulk,
            fc2_ublk_bytes=fc2_ublk_bytes,
            epi_defer_bulk_drain=epi_defer_bulk_drain,
            epi_async_flags=epi_async_flags,
            fc2_done_per_token_tile=fc2_done_per_token_tile,
            token_in_prefetch_metadata=token_in_prefetch_metadata,
            token_in_async_flags=token_in_async_flags,
            router_max_cta_capacity=router_max_cta_capacity,
            tail_pdl=tail_pdl,
            fuse_routed_col_quant=fuse_routed_col_quant,
        )

    @classmethod
    def from_kwargs(
        cls,
        # Base-class (lean FC12) kwargs.
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        group_hint: Any = _UNSPECIFIED,
        token_padding_block: int = 128,
        sf_padding_block: int = 128,
        schedule_mode: Any = _UNSPECIFIED,
        load_balance_mode: Any = _UNSPECIFIED,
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
        fallback_cluster_shape_mn: Optional[Tuple[int, int]] = None,
        preferred_cluster_count: Optional[int] = None,
        fallback_cluster_count: Optional[int] = None,
        drop_on_overflow: bool,
        fc2_in_kernel_topk_reduce: bool = False,
        topk_reduce_persistent: bool = False,
        token_back_mode: Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"] = "epi_warps",
        epi_flag_batch: Any = _UNSPECIFIED,
        flag_batch: int = 1,
        gate_up_clamp: Optional[float] = None,
        generate_c: bool = False,
        use_stg_fc1: Any = _UNSPECIFIED,
        combine_format: Optional[CombineFormat] = None,
        act_func: str = "swiglu",
        fc2_use_bulk: Any = _UNSPECIFIED,
        fc2_tma_stages: Optional[int] = None,
        enable_col_quant: bool = False,
        weight_storage_mode: WeightStorageMode = "contiguous",
        gate_up_interleaved: bool = True,
        # All dispatch CTAs pull the first ``dispatch_prologue_experts`` experts; only the first
        # ``dispatch_streaming_clusters`` clusters pull the rest (CTA-Sp stage-1 split).
        dispatch_prologue_experts: Optional[int] = None,
        dispatch_streaming_clusters: Optional[int] = None,
        fc2_done_per_token_tile: Any = _UNSPECIFIED,
        token_in_prefetch_metadata: Any = _UNSPECIFIED,
        token_in_async_flags: Any = _UNSPECIFIED,
        router_max_cta_capacity: Any = _UNSPECIFIED,
        tail_pdl: Any = _UNSPECIFIED,
        epi_async_flags: Any = _UNSPECIFIED,
        fc2_ublk_bytes: Any = _UNSPECIFIED,
        epi_defer_bulk_drain: Any = _UNSPECIFIED,
        batch_invariant: bool = False,
        is_inference: bool = False,
        fuse_routed_col_quant: Any = _UNSPECIFIED,
        interleave_source_ranks: Optional[bool] = None,
        ring_token_blocks: Optional[int] = None,
        apply_topk_at_fc1: bool = True,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
    ) -> "Sm107MegaMoEMxfp8GluKernel":
        """Build the ``(ProblemDesc, ImplDesc)`` pair from the legacy flat signature.

        ``is_inference=True`` disables ``generate_c`` and ``enable_col_quant``.
        On the routed-only Pure Mega kernel (``batch_invariant=False``), omitted tuning
        parameters resolve to the tuned fast-path configuration by default.
        """
        if is_inference:
            generate_c = False
            enable_col_quant = False
        if static_expert_shape is None:
            raise NotImplementedError("Sm107MegaMoEMxfp8GluKernel requires a static_expert_shape.")
        if hidden != static_expert_shape[2]:
            raise ValueError(f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]}).")
        if ab_dtype not in _AB_DTYPE_TO_QUANT_KIND:
            raise ValueError(f"ab_dtype {ab_dtype} has no mxfp8 QuantKind.")
        num_experts_per_rank, intermediate_gateup, _hidden = static_expert_shape
        combine_format = CombineFormat.parse("bf16" if combine_format is None else str(combine_format))

        use_fast_defaults = bool(
            getattr(cls, "_enable_pure_mega_fast_path", False)
            and (not batch_invariant)
        )
        if not use_fast_defaults:
            if schedule_mode is _UNSPECIFIED:
                schedule_mode = "grouped"
            if load_balance_mode is _UNSPECIFIED:
                load_balance_mode = "static"
            if group_hint in (_UNSPECIFIED, None):
                group_hint = launch_cluster_count
            if epi_flag_batch in (_UNSPECIFIED, None):
                epi_flag_batch = (4, 2)
            if use_stg_fc1 is _UNSPECIFIED:
                use_stg_fc1 = False
            if fc2_use_bulk is _UNSPECIFIED:
                fc2_use_bulk = False
            if fc2_ublk_bytes is _UNSPECIFIED:
                fc2_ublk_bytes = 128
            if epi_defer_bulk_drain is _UNSPECIFIED:
                epi_defer_bulk_drain = False
            if epi_async_flags is _UNSPECIFIED:
                epi_async_flags = False
            if fc2_done_per_token_tile is _UNSPECIFIED:
                fc2_done_per_token_tile = False
            if token_in_prefetch_metadata is _UNSPECIFIED:
                token_in_prefetch_metadata = False
            if token_in_async_flags is _UNSPECIFIED:
                token_in_async_flags = False
            if router_max_cta_capacity is _UNSPECIFIED:
                router_max_cta_capacity = None
            if tail_pdl is _UNSPECIFIED:
                tail_pdl = False
            if fuse_routed_col_quant is _UNSPECIFIED:
                fuse_routed_col_quant = False
        else:
            resolved = Sm107MegaMoEMxfp8GluKernel.resolve_routed_defaults(
                mma_tiler_mnk=mma_tiler_mnk,
                cluster_shape_mnk=cluster_shape_mnk,
                use_2cta_instrs=use_2cta_instrs,
                intermediate_gateup=intermediate_gateup,
                hidden=hidden,
                launch_cluster_count=launch_cluster_count,
                max_tokens_per_rank=max_tokens_per_rank,
                num_topk=num_topk,
                token_padding_block=token_padding_block,
                sf_padding_block=sf_padding_block,
                token_back_mode=token_back_mode,
                enable_col_quant=enable_col_quant,
                fc2_in_kernel_topk_reduce=fc2_in_kernel_topk_reduce,
                dispatch_prologue_experts=dispatch_prologue_experts,
                dispatch_streaming_clusters=dispatch_streaming_clusters,
                schedule_mode=schedule_mode,
                load_balance_mode=load_balance_mode,
                group_hint=group_hint,
                epi_flag_batch=epi_flag_batch,
                flag_batch=flag_batch,
                use_stg_fc1=use_stg_fc1,
                fc2_use_bulk=fc2_use_bulk,
                fc2_tma_stages=fc2_tma_stages,
                fc2_ublk_bytes=fc2_ublk_bytes,
                epi_defer_bulk_drain=epi_defer_bulk_drain,
                epi_async_flags=epi_async_flags,
                fc2_done_per_token_tile=fc2_done_per_token_tile,
                token_in_prefetch_metadata=token_in_prefetch_metadata,
                token_in_async_flags=token_in_async_flags,
                router_max_cta_capacity=router_max_cta_capacity,
                tail_pdl=tail_pdl,
                fuse_routed_col_quant=fuse_routed_col_quant,
            )
            schedule_mode = resolved["schedule_mode"]
            load_balance_mode = resolved["load_balance_mode"]
            group_hint = resolved["group_hint"]
            epi_flag_batch = resolved["epi_flag_batch"]
            use_stg_fc1 = resolved["use_stg_fc1"]
            fc2_use_bulk = resolved["fc2_use_bulk"]
            fc2_ublk_bytes = resolved["fc2_ublk_bytes"]
            epi_defer_bulk_drain = resolved["epi_defer_bulk_drain"]
            epi_async_flags = resolved["epi_async_flags"]
            fc2_done_per_token_tile = resolved["fc2_done_per_token_tile"]
            token_in_prefetch_metadata = resolved["token_in_prefetch_metadata"]
            token_in_async_flags = resolved["token_in_async_flags"]
            router_max_cta_capacity = resolved["router_max_cta_capacity"]
            tail_pdl = resolved["tail_pdl"]
            fuse_routed_col_quant = resolved["fuse_routed_col_quant"]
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
                **(
                    {
                        "fallback_cluster_shape_mn": tuple(fallback_cluster_shape_mn),
                        "preferred_cluster_count": preferred_cluster_count,
                        "fallback_cluster_count": fallback_cluster_count,
                    }
                    if fallback_cluster_shape_mn is not None
                    else {}
                ),
                "drop_on_overflow": drop_on_overflow,
                "fc2_in_kernel_topk_reduce": fc2_in_kernel_topk_reduce,
                "topk_reduce_persistent": topk_reduce_persistent,
                "token_back_mode": token_back_mode,
                "epi_flag_batch": tuple(epi_flag_batch) if epi_flag_batch is not None else (1, 1),
                "flag_batch": flag_batch,
                "generate_c": generate_c,
                "use_stg_fc1": use_stg_fc1,
                "act_func": act_func,
                "fc2_use_bulk": fc2_use_bulk,
                "weight_storage_mode": weight_storage_mode,
                # OptionalRequirement: present only when set (absent == None).
                **({"fc2_tma_stages": fc2_tma_stages} if fc2_tma_stages is not None else {}),
                **(
                    {
                        "dispatch_prologue_experts": dispatch_prologue_experts,
                        "dispatch_streaming_clusters": dispatch_streaming_clusters,
                    }
                    if dispatch_prologue_experts is not None
                    else {}
                ),
                # Independent of the dispatch prologue (the comm-split kernels have none).
                **({"fc2_done_per_token_tile": True} if fc2_done_per_token_tile else {}),
                **({"token_in_prefetch_metadata": True} if token_in_prefetch_metadata else {}),
                **({"token_in_async_flags": True} if token_in_async_flags else {}),
                **(
                    {"router_max_cta_capacity": router_max_cta_capacity}
                    if router_max_cta_capacity is not None
                    else {}
                ),
                **({"tail_pdl": True} if tail_pdl else {}),
                **({"epi_async_flags": True} if epi_async_flags else {}),
                **({"fc2_ublk_bytes": int(fc2_ublk_bytes)} if fc2_ublk_bytes != 128 else {}),
                **({"epi_defer_bulk_drain": True} if epi_defer_bulk_drain else {}),
                **(
                    {"interleave_source_ranks": bool(interleave_source_ranks)}
                    if interleave_source_ranks is not None
                    else {}
                ),
                # Col-quant keys present only when enabled
                **({"enable_col_quant": True} if enable_col_quant else {}),
                **({"fuse_routed_col_quant": True} if fuse_routed_col_quant else {}),
                # Present only when given (absent == None: no ring requested).
                **({"ring_token_blocks": ring_token_blocks} if ring_token_blocks is not None else {}),
                # Present only for the non-interleaved fc1 weight layout (absent == interleaved).
                **({"gate_up_interleaved": False} if not gate_up_interleaved else {}),
            }
        )
        return cls(problem_desc, impl_desc)

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)
        self.batch_invariant = problem_desc.get("batch_invariant", False)
        if self.batch_invariant:
            validate_training_fwd_batch_invariant(problem_desc, impl_desc)
        self.activation_variant = training_fwd_activation(problem_desc, "next107")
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
        # Reject standalone-only features up front, before the base class is built.
        if mma_tiler_mnk[0] not in SupportedMmaTileM:
            raise NotImplementedError(
                f"mma_tiler M {mma_tiler_mnk[0]} is not supported on the MegaMoE path "
                f"(supported: {SupportedMmaTileM}); the B-reuse tiler (M 512) is "
                "supported only on the standalone fc12 path."
            )
        use_2cta_instrs = impl_desc["use_2cta_instrs"]
        group_hint = impl_desc["group_hint"]
        schedule_mode = impl_desc["schedule_mode"]
        token_padding_block = impl_desc["token_padding_block"]
        sf_padding_block = impl_desc["sf_padding_block"]
        load_balance_mode = impl_desc["load_balance_mode"]
        if load_balance_mode == "cluster_launch_control":
            raise NotImplementedError(
                "cluster_launch_control is not supported on the MegaMoE path: token_comm derives "
                "linear_cta_idx and promised_launchable_sm_count from the persistent launch grid, "
                "which a full-ticket CLC grid does not satisfy."
            )
        force_static_sched = impl_desc["force_static_sched"]
        clc_bundle_size = impl_desc["clc_bundle_size"]
        num_sched_stages = impl_desc["num_sched_stages"]
        acc_dtype = impl_desc["acc_dtype"]
        sf_vec_size = impl_desc["sf_vec_size"]
        launch_cluster_count = impl_desc["launch_cluster_count"]
        fallback_cluster_shape_mn = impl_desc.get("fallback_cluster_shape_mn")
        preferred_cluster_count = impl_desc.get("preferred_cluster_count")
        fallback_cluster_count = impl_desc.get("fallback_cluster_count")
        drop_on_overflow = impl_desc["drop_on_overflow"]
        fc2_in_kernel_topk_reduce = impl_desc["fc2_in_kernel_topk_reduce"]
        token_back_mode = impl_desc["token_back_mode"]
        epi_flag_batch = impl_desc["epi_flag_batch"]
        flag_batch = impl_desc["flag_batch"]
        generate_c = impl_desc["generate_c"]
        use_stg_fc1 = impl_desc["use_stg_fc1"]
        act_func = impl_desc["act_func"]
        fc2_use_bulk = impl_desc["fc2_use_bulk"]
        fc2_tma_stages = impl_desc.get("fc2_tma_stages")
        weight_storage_mode = impl_desc.get("weight_storage_mode") or "contiguous"
        # fc2_done per cluster token tile: token_back pushes a token once its own token tile's FC2
        # is done, instead of waiting for the whole expert.
        self.fc2_done_per_token_tile = bool(impl_desc.get("fc2_done_per_token_tile") or False)
        self._token_in_prefetch_metadata = bool(impl_desc.get("token_in_prefetch_metadata") or False)
        self._token_in_async_flags = bool(impl_desc.get("token_in_async_flags") or False)
        # Router per-CTA routed-token capacity; smaller spreads the Router over more CTAs.
        # (Private name: the impl-desc type check reads public attributes named like requirements.)
        self._router_max_cta_capacity = impl_desc.get("router_max_cta_capacity")
        # Launch the post-kernel TopK reduce and col-quant as PDL dependents (hides launch gaps).
        self._tail_pdl = bool(impl_desc.get("tail_pdl") or False)
        if self._router_max_cta_capacity is not None and self._router_max_cta_capacity < 2048:
            # 1024 faults (CUDA 700) in the multi-CTA Router at DS3 t4096; unvalidated below 2048.
            raise ValueError(f"router_max_cta_capacity must be >= 2048, got {self._router_max_cta_capacity}.")
        self._dispatch_prologue_experts = impl_desc.get("dispatch_prologue_experts")
        self._dispatch_streaming_clusters = impl_desc.get("dispatch_streaming_clusters")
        if (self._dispatch_prologue_experts is None) != (self._dispatch_streaming_clusters is None):
            raise ValueError("dispatch_prologue_experts and dispatch_streaming_clusters go together.")
        self.enable_col_quant = bool(impl_desc.get("enable_col_quant") or False)
        self.fuse_routed_col_quant = bool(impl_desc.get("fuse_routed_col_quant") or False)
        # Requested ring size (None or 0: off); resolved active size is self.ring_token_blocks.
        self.requested_ring_token_blocks = impl_desc.get("ring_token_blocks")

        if static_expert_shape is None:
            raise NotImplementedError("Sm107MegaMoEMxfp8GluKernel requires a static_expert_shape.")
        if hidden != static_expert_shape[2]:
            raise ValueError(f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]}).")
        token_back_by_dispatch = token_back_mode != "epi_warps"

        combine_format = CombineFormat.parse("bf16" if combine_format is None else str(combine_format))
        if fc2_in_kernel_topk_reduce:
            raise ValueError(
                "fc2_in_kernel_topk_reduce is unsupported in training GLU: "
                "the in-kernel reduction is not deterministic."
            )
        if token_back_mode not in ("epi_warps", "standalone_warps", "reuse_dispatch_warps"):
            raise ValueError(f"unsupported token_back_mode={token_back_mode!r}.")
        if ab_dtype not in _AB_DTYPE_TO_QUANT_KIND:
            raise ValueError(f"ab_dtype {ab_dtype} has no mxfp8 QuantKind.")
        fc2_cta_token_tile = mma_tiler_mnk[0] // (2 if use_2cta_instrs else 1)
        if (
            fc2_use_bulk
            and token_back_by_dispatch
            and token_padding_block % fc2_cta_token_tile != 0
        ):
            raise ValueError(
                "Dispatch FC2 TMA store requires token_padding_block to be divisible "
                f"by the per-CTA token tile ({fc2_cta_token_tile})."
            )
        if fc2_tma_stages is not None and not fc2_use_bulk:
            raise ValueError("fc2_tma_stages requires fc2_use_bulk=True.")

        preferred_cluster_shape_mn = tuple(cluster_shape_mnk[:2])
        self.mixed_cga_config = NonClcMixedCgaConfig(
            preferred_cluster_shape=preferred_cluster_shape_mn,
            fallback_cluster_shape=fallback_cluster_shape_mn,
            launch_cluster_count=launch_cluster_count,
            preferred_cluster_count=preferred_cluster_count,
            fallback_cluster_count=fallback_cluster_count,
        )
        if launch_cluster_count != self.mixed_cga_config.launch_cluster_cnt_merge_as_preferred:
            raise ValueError(
                "launch_cluster_count must equal the canonical preferred-cluster slot count "
                "resolved from preferred_cluster_count and fallback_cluster_count."
            )
        self.fallback_cluster_shape_mn = self.mixed_cga_config.fallback_cluster_shape
        self.preferred_cluster_count = self.mixed_cga_config.preferred_cluster_count
        self.fallback_cluster_count = self.mixed_cga_config.fallback_cluster_count
        self.pure_mega_fast = bool(
            self._enable_pure_mega_fast_path
            and (not self.batch_invariant)
        )
        self.fc1_weight_prewarm_experts = 2 if self.pure_mega_fast else 0
        self.hoist_fc2_router = self.pure_mega_fast
        self.early_fc2_acc_release = self.pure_mega_fast
        self.defer_fc2_ublk_read_wait = self.pure_mega_fast
        self.elide_unit_norm_mul = self.pure_mega_fast
        self.fc1_overlapped_col_quant = self.pure_mega_fast
        self.single_thread_epi_sys_fence = self.pure_mega_fast
        self._explicit_interleave_source_ranks = impl_desc.get("interleave_source_ranks")

        super().__init__(
            use_pdl=self.pure_mega_fast,
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mnk=cluster_shape_mnk,
            fallback_cluster_shape_mn=self.fallback_cluster_shape_mn,
            preferred_cluster_count=self.preferred_cluster_count,
            fallback_cluster_count=self.fallback_cluster_count,
            use_2cta_instrs=use_2cta_instrs,
            group_hint=group_hint,
            token_padding_block=token_padding_block,
            sf_padding_block=sf_padding_block,
            schedule_mode=schedule_mode,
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
            act_func=act_func,
            combine_format=combine_format,
            fc2_use_bulk=fc2_use_bulk,
            fc2_tma_stages=fc2_tma_stages,
            weight_storage_mode=weight_storage_mode,
            gate_up_interleaved=impl_desc.get("gate_up_interleaved") is not False,
            epi_async_flags=bool(impl_desc.get("epi_async_flags") or False),
            fc2_ublk_bytes=int(impl_desc.get("fc2_ublk_bytes") or 128),
            epi_defer_bulk_drain=bool(impl_desc.get("epi_defer_bulk_drain") or False),
        )

        # --- Warp topology: append transfer warps after the compute warps. ---
        self.enable_token_comm = True
        dispatch_warp_base = self.sched_warp_id + 1
        self.dispatch_warp_id = tuple(range(dispatch_warp_base, dispatch_warp_base + 4))
        self.token_back_mode = token_back_mode
        self.token_back_standalone = token_back_by_dispatch and token_back_mode == "standalone_warps"
        self.token_back_warp_id = (
            tuple(range(dispatch_warp_base + 4, dispatch_warp_base + 8))
            if self.token_back_standalone
            else None
        )
        num_token_back_warps = len(self.token_back_warp_id) if self.token_back_standalone else 0
        self.threads_per_cta = 32 * (len(self.epilogue_warp_id) + 4 + len(self.dispatch_warp_id) + num_token_back_warps)
        self._init_comm_ctas(
            impl_desc,
            launch_cluster_count=launch_cluster_count,
            token_back_mode=token_back_mode,
            load_balance_mode=load_balance_mode,
        )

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

        # --- next Router-push token communication component. ---
        mma_cta_count = 2 if use_2cta_instrs else 1
        cta_tile_m = mma_tiler_mnk[0] // mma_cta_count
        cluster_m, cluster_n = self.cluster_shape_mn
        tokens_per_fc1_ready_slot = cta_tile_m * cluster_m
        hidden_per_fc2_cluster_tile = mma_tiler_mnk[1] * cluster_n
        fc2_done_signals_per_token_tile = ceil_div(hidden, hidden_per_fc2_cluster_tile) * cluster_m * cluster_n
        promised_launchable_sm_count = self.mixed_cga_config.total_cta_cnt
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
                "token_back_mode": token_back_mode,
                "token_back_schedule_mode": self.token_back_schedule_mode,
                "reduce_topk_in_kernel": fc2_in_kernel_topk_reduce,
                "fc2_done_per_token_tile": self.fc2_done_per_token_tile,
                "token_in_prefetch_metadata": self._token_in_prefetch_metadata,
                "token_in_async_flags": self._token_in_async_flags,
                # Several warps push one expert's metadata in parallel.
                "push_split_router": True,
                **(
                    {"router_max_cta_capacity": int(self._router_max_cta_capacity)}
                    if self._router_max_cta_capacity
                    else {}
                ),
                **self._token_comm_impl_extra(),
            }
        )
        self.token_comm = CtaSpTokenCommDeterministic(tc_problem_desc, tc_impl_desc)
        self.pool_token_capacity = self.token_comm.worst_case_token_count

        # --- SMEM sub-buffer for the token_comm transport (allocated in the device kernel). ---
        self._build_token_comm_smem()

        # Build the scheduler
        _ec, _ig, _hd = static_expert_shape
        self._build_scheduler(
            expert_cnt=_ec, intermediate_gateup=_ig, hidden_dim=_hd, launch_cluster_count=launch_cluster_count
        )
        self._sched_smem_bytes = self.sched_smem_ws.total_bytes

        # --- Post-kernel top-k reduction (skipped under in-kernel REDG reduce). ---
        _pdl_next_router = bool(
            self.pure_mega_fast
            and self._tail_pdl
            and not (self.enable_col_quant and not self.fuse_routed_col_quant)
        )
        self._topk_reduce = TopkReduce(
            hidden,
            num_topk,
            combine_format,
            num_experts=self.num_total_experts if self.batch_invariant else None,
            batch_invariant=self.batch_invariant,
            persistent=self.topk_reduce_persistent,
            num_sms=promised_launchable_sm_count,
            use_scaled_mxfp8_cvt=self.pure_mega_fast,
            pdl_trigger_after_wait=_pdl_next_router,
        )
        if self._topk_reduce is not None and self._tail_pdl:
            self._topk_reduce.pdl = True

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
        self.schedule_mode = schedule_mode
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.load_balance_mode = load_balance_mode
        self.force_static_sched = force_static_sched
        self.clc_bundle_size = clc_bundle_size
        self.num_sched_stages = num_sched_stages
        self.acc_dtype = acc_dtype
        self.sf_vec_size = sf_vec_size
        self.fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self.epi_flag_batch = tuple(epi_flag_batch)
        self.flag_batch = flag_batch
        self.generate_c = generate_c
        self.use_stg_fc1 = use_stg_fc1
        self.act_func = act_func
        self.use_2cta_instrs = use_2cta_instrs
        self.gate_up_clamp = gate_up_clamp

        # Optional standalone token-axis (column) MXFP8 requantization.
        if self.enable_col_quant:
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
                token_padding_block=self.token_padding_block,
                sf_padding_block=self.sf_padding_block,
                # Local integration ABI consumed by MoeEP WGrad operands.
                dst_k_major=False,
            )
            self.col_quant.pdl = self._tail_pdl
        self._check_fused_col_quant()
        self._validate_ring_workspace()
        if self.ring_token_blocks:
            # Publish FC1 and FC2 completions tile by tile so a held count never deadlocks a slot lease.
            # The caller's group_hint was already validated against the caller's FC1 batch in _build_scheduler.
            self.epi_flag_batch = (1, 1)

    @property
    def ring_token_blocks(self) -> int:
        """Active ring workspace size in token blocks; 0 when off or not in effect."""
        return self.token_comm.ring_token_blocks

    def _ring_schedule(self) -> dict:
        """Phase-interleave schedule parameters used to bound the smallest legal ring."""
        _, intermediate_gateup, hidden_dim = self.static_expert_shape
        mapping_cluster_tile_n = self.mma_tiler[1] * self.cluster_shape_mn[1]
        return dict(
            blocks_fc1=ceil_div(intermediate_gateup, mapping_cluster_tile_n),
            blocks_fc2=ceil_div(hidden_dim, mapping_cluster_tile_n),
            launch_cluster_cnt_merge_as_preferred=self.launch_cluster_count,
            hint=self.group_hint,
        )

    def minimum_ring_token_blocks(self) -> int:
        """Smallest ring_token_blocks accepted for this phase-interleave schedule."""
        if self.schedule_mode != "phase_interleave":
            raise ValueError("The ring workspace requires schedule_mode='phase_interleave'.")
        return minimum_phase_interleave_ring_token_blocks(**self._ring_schedule())

    def _validate_ring_workspace(self) -> None:
        """Validate a requested ring whatever the problem size (in effect or not)."""
        requested = self.requested_ring_token_blocks
        if not requested:
            return
        if self.schedule_mode != "phase_interleave":
            raise ValueError("The ring workspace requires schedule_mode='phase_interleave'.")
        if self.enable_col_quant and not self.fuse_routed_col_quant:
            raise ValueError(
                "The ring workspace cannot run with the post-kernel col-quant launch: "
                "pass --fuse_routed_col_quant or disable enable_col_quant."
            )
        if self.is_mixed_cga and not (
            tuple(self.cluster_shape_mn) == (4, 1) and tuple(self.resolved_fallback_cluster_shape_mn) == (2, 1)
        ):
            raise NotImplementedError(
                "The ring workspace with mixed-CGA supports only (4, 1) preferred with (2, 1) fallback clusters."
            )
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        if self.cluster_shape_mn[1] != 1 or self.cluster_shape_mn[0] % mma_cta_count != 0:
            raise ValueError(
                "The ring workspace requires cluster_shape_mn == (k * mma CTA count, 1); "
                f"got {tuple(self.cluster_shape_mn)}."
            )
        if self.token_back_mode == "standalone_warps":
            raise NotImplementedError(
                "The ring workspace on the routed-only kernel does not support token_back_mode='standalone_warps'."
            )
        if not self.use_stg_fc1:
            raise NotImplementedError("The ring workspace on the routed-only kernel requires use_stg_fc1=True.")
        if self._dispatch_prologue_experts is not None:
            raise NotImplementedError(
                "The ring workspace on the routed-only kernel does not support "
                "dispatch_prologue_experts / dispatch_streaming_clusters."
            )
        minimum = self.minimum_ring_token_blocks()
        if requested < minimum:
            raise ValueError(
                f"ring_token_blocks {requested} cannot hold the FC1 lead of this schedule "
                f"(hint {self.group_hint}, {self.launch_cluster_count} clusters); the minimum is {minimum}."
            )

    def _fc1_ring_geometry(self) -> Optional[dict]:
        if not self.ring_token_blocks:
            return None
        block_rows = self.token_comm.tokens_per_fc1_ready_slot
        slots = self.ring_token_blocks
        return {
            "slots": slots,
            "block_rows": block_rows,
            "rows": slots * block_rows,
            "fc2_read_target": 0,
            "dispatch_pool_in_ring": True,
        }

    def _fc1_ring_stage_geometry(self) -> Optional[dict]:
        return self._fc1_ring_geometry()

    def _check_fused_col_quant(self) -> None:
        """Refuse the configurations in which the FC2 epilogue cannot requantise the routed pool."""
        if not self.fuse_routed_col_quant:
            return
        if not self.enable_col_quant:
            raise ValueError("fuse_routed_col_quant requires enable_col_quant.")
        if self.enable_breuse:
            raise ValueError("Fused routed col-quant is not supported on the B-reuse epilogue.")
        # A CTA tile is one rectangle's rows only when the experts are padded to it; with a larger padding the
        # launch also writes tiles and scale atoms without a token, and with unequal paddings it clears scale
        # atoms. The epilogue does neither.
        tile_rows = FusedColQuant.TileRows
        if self.token_padding_block != tile_rows or self.sf_padding_block != tile_rows:
            raise ValueError(
                f"Fused routed col-quant needs {tile_rows} token/SF padding, got "
                f"token_padding_block={self.token_padding_block} and sf_padding_block={self.sf_padding_block}."
            )
        fc2_tile_cols = FusedColQuant.Slots * FusedColQuant.TileCols
        if self.mma_tiler_mnk[1] != fc2_tile_cols or self.hidden % fc2_tile_cols != 0:
            raise ValueError(
                "Fused routed col-quant needs FC2 tiles that cover two whole "
                f"{FusedColQuant.TileCols}-column scale atoms: mma_tiler N {fc2_tile_cols} and hidden a multiple of "
                f"it, got N={self.mma_tiler_mnk[1]} and hidden={self.hidden}."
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

    # --- token-comm hooks (fused path; the CTA-Sp stages override them for comm clusters). ---

    def _init_comm_ctas(self, impl_desc, *, launch_cluster_count, token_back_mode, load_balance_mode) -> None:
        """The GEMM CTAs' transfer warps run token_back in the work-id order."""
        self.token_back_schedule_mode = "atomic_counter" if load_balance_mode == "atomic_counter" else "static"

    def _token_comm_impl_extra(self) -> dict:
        """Extra TokenComm ``ImplDesc`` fields."""
        extra = {}
        if self.requested_ring_token_blocks is not None:
            extra["ring_token_blocks"] = self.requested_ring_token_blocks
        if self._explicit_interleave_source_ranks is not None:
            extra["interleave_source_ranks"] = bool(self._explicit_interleave_source_ranks)
        if self.pure_mega_fast:
            extra["router_spin_cycles"] = 32
            extra["router_wait_spin_cycles"] = 64
            extra["tail_async"] = True
            if self._tail_pdl and not (self.enable_col_quant and not self.fuse_routed_col_quant):
                extra["router_use_pdl"] = True
            if self._dispatch_prologue_experts is None and self.token_back_mode != "reuse_dispatch_warps":
                extra["token_in_active_warps"] = 3
        return extra

    def _build_token_comm_smem(self) -> None:
        """The token_comm transport SMEM sub-buffer of every CTA (allocated in the device kernel)."""
        self._comm_smem_workspace = None
        tc_smem_ws = SmemWorkspace()
        self.token_comm.register_smem_regions(tc_smem_ws)
        tc_smem_ws.finalize(max_bytes=self.smem_capacity)
        self.tc_smem_ws = tc_smem_ws
        self._token_comm_smem_bytes = tc_smem_ws.total_bytes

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
        fc1_output_rows = self.pool_token_capacity
        ring = self._fc1_ring_geometry()

        device_workspace = DeviceWorkspace()
        if ring is not None:
            # Ring workspace: the FC1 output and its scales hold only `slots` cluster token blocks.
            # fc2_read_done is registered only when the GEMM side enforces its own FC1-output ring wait.
            fc1_output_rows = ring["rows"]
            max_sf_rows = ring["rows"]
            if ring["fc2_read_target"] > 0:
                device_workspace.register(
                    self.fc2_read_done_region,
                    cutlass.Int32,
                    (counter_slot_count,),
                    buffer_space="local",
                    byte_alignment=16,
                    reset="tail_reset",
                )
        device_workspace.register(
            self.fc1_output_region,
            self.ab_dtype,
            (fc1_output_rows, self.intermediate_downproj),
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
        # Embed the scheduler's complete local workspace.
        if self._embeds_sched_region:
            device_workspace.register(
                self.sched_work_id_region,
                cutlass.Uint8,
                (self._sched_region_bytes(),),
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
            )
        if self.weight_storage_mode == "discrete":
            device_workspace.register(
                self.weight_descriptor_region,
                cutlass.Uint8,
                (discrete_weight_descriptor_workspace_size(
                    self.num_experts_per_rank,
                    self.is_mixed_cga,
                ),),
                buffer_space="local",
                byte_alignment=discrete_weight_descriptor_workspace_alignment(),
            )
        self._register_extra_device_regions(device_workspace)
        if self.topk_reduce_persistent:
            # The main kernel resets the cursor before each reduction, including graph replays.
            device_workspace.register(
                self.topk_reduce_counter_region, cutlass.Int32, (1,),
                buffer_space="local", byte_alignment=16, reset="tail_reset",
            )
        self.token_comm.register_device_workspace(device_workspace)
        device_workspace.finalize()
        return device_workspace

    # False when a subclass registers the scheduler region(s) itself (_register_extra_device_regions).
    _embeds_sched_region = True
    _enable_pure_mega_fast_path = True

    def _sched_region_bytes(self) -> int:
        """Bytes of the embedded scheduler device workspace region."""
        return max(16, self.sched_device_ws.total_bytes("local"))

    def _register_extra_device_regions(self, device_workspace: DeviceWorkspace) -> None:
        """Hook for subclasses to add their own device-workspace regions."""

    @cute.jit
    def _routed_col_quant_tensors(self, local_workspace):
        """The dispatch pool (data, SF bytes) and the per-expert token counts the kernel tail
        snapshotted, as the routed col-quant reads them. Uses only host-side workspace offsets."""
        from cutlass.cutlass_dsl import Int64

        dw = self._mega_device_workspace
        pool_base = local_workspace
        data_offset = dw.offset(self.token_comm.fc1_activation_region)
        sf_offset = dw.offset(self.token_comm.fc1_activation_sf_region)
        sizes_offset = dw.offset(self.col_quant_sizes_region)
        sf_pool_bytes = self.token_comm.worst_case_sf_token_count * (self.hidden // self.sf_vec_size)
        src_data = cute.make_tensor(
            cute.make_ptr(
                self.ab_dtype, pool_base.toint() + Int64(data_offset), AddressSpace.gmem, assumed_align=128
            ),
            cute.make_layout(
                (self.token_comm.worst_case_token_count, self.hidden), stride=(self.hidden, 1)
            ),
        )
        src_sf_u8 = cute.make_tensor(
            cute.make_ptr(cutlass.Uint8, pool_base.toint() + Int64(sf_offset), AddressSpace.gmem, assumed_align=16),
            cute.make_layout((sf_pool_bytes,)),
        )
        expert_sizes = cute.make_tensor(
            cute.make_ptr(cutlass.Int32, local_workspace.toint() + Int64(sizes_offset), AddressSpace.gmem, assumed_align=16),
            cute.make_layout((self.num_experts_per_rank,)),
        )
        return src_data, src_sf_u8, expert_sizes

    @cute.jit
    def _launch_col_quant(self, local_workspace, col_quant_data, col_quant_sf, stream) -> None:
        """Token-axis MXFP8 requant of the dispatch pool, by the per-expert token counts the
        kernel tail snapshotted. Reads only host-side workspace offsets, so it can follow any
        kernel launch."""
        src_data, src_sf_u8, expert_sizes = self._routed_col_quant_tensors(local_workspace)
        self.col_quant(
            src_data,
            src_sf_u8,
            expert_sizes,
            col_quant_data,
            col_quant_sf,
            stream,
        )

    def get_workspace_sizes(self) -> Tuple[int, int]:
        """Return required (local, shared/symmetric) workspace bytes."""
        return self._mega_device_workspace.local_and_shared_bytes

    @property
    def require_zero_workspace_leading_bytes(self) -> Tuple[int, int]:
        return self._mega_device_workspace.require_zero_workspace_leading_bytes

    # =========================================================================
    # token_comm_hook_* -- the lean device method's integration seams, here
    # filled with next's Router-push TokenCommDeterministic calls.
    # =========================================================================

    def token_comm_extra_smem_storage_class(self) -> type:
        """SMEM struct for the token_comm transport overlay (allocated in the device kernel)."""
        return None if self.tc_smem_ws is None else self.tc_smem_ws.storage_class()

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
        if cutlass.const_expr(self._dispatch_prologue_experts is not None):
            self.token_comm.token_in(
                self.tc_smem_ws,
                token_comm_storage.buffer.data_ptr(),
                prologue_experts=self._dispatch_prologue_experts,
                streaming_cta_count=self._dispatch_streaming_clusters
                * self.cluster_shape_mn[0]
                * self.cluster_shape_mn[1],
            )
        else:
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
        if cutlass.const_expr(self.token_comm.tail_async):
            if warp_idx == cutlass.Int32(0):
                self.token_comm.async_tail(
                    lane_idx, cutlass.Int32(self.token_comm.promised_launchable_sm_count)
                )
        else:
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
            block_dim_x, _, _ = cute.arch.block_dim()
            expert_idx = tidx
            while expert_idx < Int32(self.num_experts_per_rank):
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
        overflow_flag: cute.Tensor,  # (1,) Int32, per-rank router receive-overflow output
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
                (self.token_comm.fc1_pool_sf_token_count, self.hidden // self.sf_vec_size),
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

        ready_flags = None
        own_steps = None
        if cutlass.const_expr(not self.reduce_topk_in_kernel and self.token_comm.tail_async):
            ready_flags = self.token_comm.tail_ready_flags_tensor(dw)
            own_steps = cute.make_tensor(
                ready_flags.iterator + local_rank, cute.make_layout((1,))
            )

        # The fused routed col-quant stores the two col-quant outputs from the main kernel's FC2 epilogue.
        fused_col_quant_outputs = {}
        if cutlass.const_expr(self.fuse_routed_col_quant):
            fused_col_quant_outputs = dict(col_quant_data=col_quant_data, col_quant_sf=col_quant_sf)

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
            **fused_col_quant_outputs,
        )

        # Late routing folds the scores into the post-kernel reduction.
        if cutlass.const_expr(not self.reduce_topk_in_kernel):
            # A masked slot has no FC2 writer. Its staging row may still contain a previous call's value.
            indices = topk_indices if cutlass.const_expr(self.batch_invariant) else None
            scores = None if cutlass.const_expr(self.apply_topk_at_fc1) else topk_scores
            if cutlass.const_expr(self.topk_reduce_persistent != (num_valid_tokens is not None)):
                raise ValueError("num_valid_tokens is required exactly when topk_reduce_persistent=True.")
            if cutlass.const_expr(self.token_comm.tail_async):
                self._topk_reduce(
                    pre_reduced,
                    pre_reduced_sf,
                    output_activation,
                    scores,
                    stream,
                    topk_indices=indices,
                    ready_flags=ready_flags,
                    ready_target=own_steps,
                )
            else:
                self._topk_reduce(
                    pre_reduced,
                    pre_reduced_sf,
                    output_activation,
                    scores,
                    stream,
                    counters=counters,
                    num_tokens_dev=num_valid_tokens,
                    topk_indices=indices,
                )

        # Post-kernel token-axis MXFP8 requantization of the preserved dispatch-local
        # FC1 activation pool, stored by the tail snapshot of per-expert token counts.
        # Not launched when the main kernel's FC2 epilogue requantised the pool.
        if cutlass.const_expr(self.enable_col_quant and not self.fuse_routed_col_quant):
            self._launch_col_quant(local_workspace, col_quant_data, col_quant_sf, stream)
