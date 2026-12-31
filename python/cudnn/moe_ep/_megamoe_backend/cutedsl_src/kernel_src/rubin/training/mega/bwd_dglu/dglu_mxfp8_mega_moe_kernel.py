# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Full MegaMoE (multi-rank) mxfp8 dGLU training-backward kernel."""

from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal, Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64

from ......api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.mxfp8_col_requant import Mxfp8ColRequant
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.topk_reduce import TopkReduce
from ......helpers.utils import ceil_div, round_up
from ......quant_def import CombineFormat, QuantKind
from ......communication.nvlink_domain.token_comm_deterministic import TokenCommDeterministic, resolve_receive_limit
from ......communication.nvlink_domain.sm_dispatch.plan import SmDispatchRolePlan
from ......communication.nvlink_domain.sm_dispatch.ring import OperandUnitRing
from ......communication.nvlink_domain.sm_dispatch.role import TokenCommDeterministicSmSpecialized
from ......helpers.discrete_weight import (
    WeightStorageMode,
    discrete_weight_descriptor_workspace_alignment,
    discrete_weight_descriptor_workspace_size,
)
from .dglu_mxfp8_fc12_epilogue_dual_wg import DgluMxfp8DualWgEpilogue
from .dglu_mxfp8_fc12_kernel import Sm107Mxfp8DgluDfc21Kernel
from .dglu_mxfp8_schedule import phase_interleave_fits


class _Unspecified(Enum):
    VALUE = "unspecified"


# Omission must remain distinct from explicit False or None when switches expand.
_UNSPECIFIED = _Unspecified.VALUE


_AB_DTYPE_TO_QUANT_KIND = {cutlass.Float8E4M3FN: QuantKind.mxfp8_e4m3, cutlass.Float8E5M2: QuantKind.mxfp8_e5m2}
_QUANT_KIND_TO_AB_DTYPE = {str(k): d for d, k in _AB_DTYPE_TO_QUANT_KIND.items()}

# TVM-FFI export symbol for the AOT-compiled callable.
_aot_symbol_prefix = "rubin_mega_moe_dglu_mxfp8_aot"


class Sm107MegaMoEMxfp8DgluKernel(Sm107Mxfp8DgluDfc21Kernel, KernelClass):
    """Multi-rank MegaMoE wrapper around the lean mxfp8 dGLU kernel."""

    _DISPATCH_MODES = ("warp_specialized", "sm_specialized")
    _SM_EPILOGUE_WARPS = 8
    _SM_TRANSFER_WARPS = 3
    _SM_TASK_REG_CNT = 56
    _SM_D_PIPE_STAGES = 2
    _SM_MMA_TILER_MNK = (256, 256, 128)
    _SM_CLUSTER_SHAPE_MNK = (2, 1, 1)
    _UNIT_RING_MAX_UNITS = 18
    _UNIT_RING_DFC2_UNITS = 2 * 7
    _UNIT_RING_SF_UNIT_BYTES = 1024
    _PARTITION_REGS_PER_LANE = 512

    # grad_y1 (dfc2 output), its SF, cross-phase counter, and internal dGLU pools.
    fc1_output_region = "rubin.dglu_mxfp8.mega.fc1_output"
    fc1_output_sf_region = "rubin.dglu_mxfp8.mega.fc1_output_sf"
    fc1_done_counter_region = "rubin.dglu_mxfp8.mega.fc1_done_counter"
    load_balance_counter_region = "rubin.dglu_mxfp8.mega.load_balance_counter"
    sched_work_id_region = "rubin.dglu_mxfp8.mega.sched_work_id"
    # Host-side local mirror of the token_comm shared token_src_metadata, so the
    # legacy dfc2_recompute / dfc2_col_output validation (which reads it from the
    # LOCAL workspace) works with the next's shared-heap metadata layout.
    token_src_metadata_local_region = "rubin.dglu_mxfp8.mega.token_src_metadata_local"
    fc1_preact_region = "rubin.dglu_mxfp8.mega.fc1_preact"
    grad_y2_sizes_region = "rubin.dglu_mxfp8.mega.grad_y2_expert_token_sizes"
    # token_back_mode None: the local grad_x row pool (CombinePush.row_layout)
    combine_row_pool_region = "rubin.dglu_mxfp8.mega.combine_row_pool"
    grad_y2_previous_sizes_region = "rubin.dglu_mxfp8.mega.grad_y2_previous_expert_token_sizes"
    weight_descriptor_region = "rubin.dglu_mxfp8.mega.weight_descriptors"

    # Reserved on top of the exact token_comm/sched SMEM to cover smem.allocate
    # inter-allocation alignment padding that _compute_stages does not model.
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
        }

    @classmethod
    def impl_desc_require(cls):
        return {
            "mma_tiler_mnk": tuple,
            "cluster_shape_mnk": tuple,
            "use_2cta_instrs": bool,
            "group_hint": int,
            "token_padding_block": int,
            "sf_padding_block": int,
            "load_balance_mode": str,
            "acc_dtype": type,
            "sf_vec_size": int,
            "launch_cluster_count": int,
            "drop_on_overflow": bool,
            # None: no combine in this kernel
            "token_back_mode": Optional[str],
            "epi_flag_batch": tuple,
            "flag_batch": int,
            "token_in_async_flags": OptionalRequirement(bool),
            "token_in_transfer_warp_count": OptionalRequirement(int),
            "act_func": str,
            "dfc2_recompute": bool,
            "dfc2_col_output": bool,
            # Optional scheduler fields keep old hand-built ImplDesc objects
            # source-compatible while exposing the validated dgrad schedule.
            "schedule_mode": OptionalRequirement(str),
            "dfc2_subtile_publish": OptionalRequirement(bool),
            "dfc2_c_pipe_stages": OptionalRequirement(int),
            "dfc2_d_pipe_stages": OptionalRequirement(int),
            "dfc2_acc_early_release": OptionalRequirement(bool),
            "phase_interleave_prologue_tiles": OptionalRequirement(Optional[int]),
            "phase_interleave_defer_consumers_until_full": OptionalRequirement(bool),
            "phase_interleave_fuse_ready_probe_and_producer_claim": OptionalRequirement(bool),
            "enable_grad_y2_col_quant": bool,
            # Execution scheme for grad_y2 MXFP8 col_quant: "standalone" (separate Mxfp8ColRequant
            # launch, default) or "fusion" (fused post-epilogue reusing sA on sm_specialized).
            "grad_y2_col_quant_mode": OptionalRequirement(str),
            "weight_storage_mode": OptionalRequirement(str),
            "input_dedup_mode": OptionalRequirement(str),
            "dfc1_m_group": OptionalRequirement(int),
            "gate_up_interleaved": OptionalRequirement(bool),
            # SM-specialized dispatch: tunable dFC2-role cluster count K, clamped into [ceil(N / 3), N - 1]
            # Tune per model, EP size and deduplication mode. None selects the default split.
            "dfc2_role_clusters": OptionalRequirement(Optional[int]),
            # The dgrad's dispatch (``Sm107MegaMoEMxfp8DgluKernel._DISPATCH_MODES``; absent == "warp_specialized"). "sm_specialized" needs
            # token_back_mode None.
            "dispatch_mode": OptionalRequirement(str),
        }

    def name(self) -> str:
        return (
            f"sm107_megamoe_dglu_{self.quant_kind}_m{self.mma_tiler_mnk[0]}n{self.mma_tiler_mnk[1]}"
            f"k{self.mma_tiler_mnk[2]}_e{self.expert_count}_ep{self.world_size}_topk{self.topk}_"
            f"h{self.hidden_size}_i{self.intermediate_gateup_size}_combine{self.combine_format}_"
            f"clamp{self.gate_up_clamp}_"
            f"tokenback{self.token_back_mode}_hint{self.group_hint}_"
            f"epi{self.epi_flag_batch[0]}x{self.epi_flag_batch[1]}_tif{self.flag_batch}_"
            f"tiw{self.token_in_transfer_warp_count}_"
            f"{'' if self.token_in_async_flags else 'syncflag_'}"
            f"deterministic_mtpr{self.max_tokens_per_rank}_mrpr{self.max_recv_size_per_rank}_"
            f"drop{int(self.drop_on_overflow)}_lc{self.launch_cluster_count}_"
            f"recompute{int(self.dfc2_recompute)}x{int(self.dfc2_col_output)}_"
            f"sched{self.schedule_mode}_lb{self.load_balance_mode}_"
            f"sub{int(self.dfc2_subtile_publish)}_"
            f"cpipe{self.dfc2_c_pipe_stages}_dpipe{self.dfc2_d_pipe_stages}_"
            f"early{int(self.dfc2_acc_early_release)}_"
            f"pro{self.phase_interleave_prologue_tiles}_"
            f"defer{int(self.phase_interleave_defer_consumers_until_full)}_"
            f"fuse{int(self.phase_interleave_fuse_ready_probe_and_producer_claim)}_"
            f"preactarg1_"
            f"weight{self.weight_storage_mode}"
            + ("" if self.gate_up_interleaved else "_gusplit")
            + (f"_pool{self.pool_token_capacity}" if self.token_comm.physical_capacity_mode else "")
            + ("_cleary2tail1" if self.clear_grad_y2_stale_tail else "")
            + f"_grad_y2_{self.grad_y2_col_quant_mode}_col_quant"
            + (f"_dfc1mg{self.dfc1_m_group}" if self.dfc1_m_group != 1 else "")
            + ("_inputdedup_rank_batched_rows" if self.token_comm.input_dedup_mode != "off" else "")
            + (f"_tpad{self.token_padding_block}_sfpad{self.sf_padding_block}"
               if (self.token_padding_block, self.sf_padding_block) != (128, 128) else "")
            + (f"_cluster{self.cluster_shape_mn[0]}x{self.cluster_shape_mn[1]}"
               if tuple(self.cluster_shape_mn) != (2, 1) else "")
            + ("_notb" if self.token_back_mode is None else "")
            + (f"_smdispatch{self.sm_dfc2_role_clusters}" if self.sm_specialized_dispatch else "")
            + ("p" if self.sm_specialized_dispatch and self.sm_dfc2_role_mask is not None else "")
            + ("nd" if self.sm_specialized_dispatch and self.token_comm.dispatch_pull_every_route else "")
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

        tokens = self.max_tokens_per_rank
        hidden = self.hidden
        inter_half = self.intermediate_downproj  # dfc2 weight N
        gate_up = self.intermediate_gateup  # grad_y1 width / dfc1 K = 2 * inter_half
        experts = self.num_experts_per_rank
        vec = self.sf_vec_size
        activation_dtype = self.token_comm.activation_dtype  # grad_out fp8
        sf_dtype = self.token_comm.activation_sf_dtype  # E8M0
        # Atom-swizzled weight SF extents (to_blocked pads rows->128, cols->4).
        fc1_weight_sf_columns = round_up(inter_half, 128) * round_up(hidden // vec, 4)
        fc2_weight_sf_columns = round_up(hidden, 128) * round_up(gate_up // vec, 4)
        aux_shapes = self.get_aux_output_shapes()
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
                (experts, hidden, inter_half),
                (2, 0, 1),
                {0, 2},
                16,
            )
            fc1_weight_sf_arg = fake_tensor(
                sf_dtype,
                (experts, fc1_weight_sf_columns),
                (1, 0),
                {0},
                16,
            )
            fc2_weight_arg = fake_tensor(
                self.ab_dtype,
                (experts, gate_up, hidden),
                (2, 0, 1),
                {0, 2},
                16,
            )
            fc2_weight_sf_arg = fake_tensor(
                sf_dtype,
                (experts, fc2_weight_sf_columns),
                (1, 0),
                {0},
                16,
            )

        fake_arguments = dict(
            grad_out=fake_tensor(activation_dtype, (tokens, hidden), (1, 0), {0}, 16),
            grad_out_sf=fake_tensor(sf_dtype, (tokens, self.token_comm.activation_sf_hidden_padded), (1, 0), {0}, 16),
            topk_idx=fake_tensor(cutlass.Int32, (tokens, self.num_topk), (1, 0), {0}, 16),
            topk_weights=fake_tensor(cutlass.Float32, (tokens, self.num_topk), (1, 0), {0}, 4),
            fc1_weight=fc1_weight_arg,
            fc1_weight_sf=fc1_weight_sf_arg,
            fc2_weight=fc2_weight_arg,
            fc2_weight_sf=fc2_weight_sf_arg,
            beta=fake_tensor(cutlass.Float32, (experts,), (0,), {0}, 4),
            fc1_preact=fake_tensor(cutlass.BFloat16, self.get_fc1_preact_shape(), (1, 0), set(), 128),
            output_activation=fake_tensor(cutlass.BFloat16, (tokens, hidden), (1, 0), {0}, 16),
            overflow_flag=fake_tensor(cutlass.Int32, (1,), (0,), set(), 4),
            dprob=fake_tensor(cutlass.Float32, aux_shapes["dprob"], (1, 0), {0}, 16),
            fc1_recompute=fake_tensor(self.ab_dtype, aux_shapes["fc1_recompute"], (1, 0), set(), 128),
            fc1_recompute_sf=fake_tensor(sf_dtype, aux_shapes["fc1_recompute_sf"], (1, 0), set(), 128),
            fc1_col_output=fake_tensor(self.ab_dtype, aux_shapes["fc1_col_output"], (1, 0), set(), 128),
            fc1_col_output_sf=fake_tensor(sf_dtype, aux_shapes["fc1_col_output_sf"], (1, 0), set(), 128),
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
        fake_arguments["grad_y2"] = fake_tensor(
            self.ab_dtype, aux_shapes["grad_y2"], (0, 1), set(), 128
        )
        fake_arguments["grad_y2_sf"] = fake_tensor(
            cutlass.Uint8, aux_shapes["grad_y2_sf"], (0,), set(), 16
        )

        compiled = cute.compile[cute.EnableTVMFFI(True)](self, **fake_arguments)
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=_aot_symbol_prefix, export_only_tvm_ffi_symbols=True)
        return out_path

    @staticmethod
    def load_compiled(path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[_aot_symbol_prefix]

    @classmethod
    def resolve_schedule(cls, fields: Mapping, *, intermediate: int, mma_tiler_mnk, use_2cta_instrs: bool,
                         streaming_admission: bool = True) -> dict:
        """Resolve the schedule fields of ``fields``; omitted or "auto" ones take defaults.

        schedule_mode "auto" picks phase_interleave when the shape fits it (N256 tiles, N a
        multiple of 128 with a possibly partial last tile, one ready bit per CTA and N tile in
        a positive Int32) and load balancing is not pinned to static, else
        grouped. With phase interleaving,
        partial few-chunk shapes stream dFC1 unless ``streaming_admission`` is False.
        """
        grouped = dict(
            load_balance_mode="static",
            dfc2_subtile_publish=False,
            dfc2_c_pipe_stages=1,
            dfc2_acc_early_release=False,
            phase_interleave_prologue_tiles=None,
            phase_interleave_defer_consumers_until_full=False,
            phase_interleave_fuse_ready_probe_and_producer_claim=False,
            dfc1_m_group=1,
        )
        phase_interleave = dict(
            load_balance_mode="atomic_counter",
            dfc2_subtile_publish=True,
            dfc2_c_pipe_stages=2,
            dfc2_acc_early_release=True,
            phase_interleave_prologue_tiles=0,
            phase_interleave_defer_consumers_until_full=True,
            phase_interleave_fuse_ready_probe_and_producer_claim=True,
            dfc1_m_group=16,
        )
        # Partial last dFC2 N tile with few chunks per token block (e.g. I=640: 3): admitting
        # dFC1 tiles only once a block is fully ready serializes the short dFC2 phase in front
        # of every block, so stream dFC1 behind the per-chunk ready frontier instead (minimum
        # prologue, row-major dFC1 traversal). Full-tile shapes keep the tuned schedule. Applies
        # only when none of the admission fields is chosen explicitly.
        streaming = dict(
            phase_interleave,
            phase_interleave_prologue_tiles=None,
            phase_interleave_defer_consumers_until_full=False,
            phase_interleave_fuse_ready_probe_and_producer_claim=False,
            dfc1_m_group=1,
        )
        explicit = {k: fields[k] for k in ("schedule_mode", *grouped)
                    if k in fields and fields[k] is not _UNSPECIFIED and fields[k] != "auto"}
        mode = explicit.get("schedule_mode")
        if mode is None:
            fits = phase_interleave_fits(intermediate, mma_tiler_mnk, use_2cta_instrs)
            mode = "phase_interleave" if fits and explicit.get("load_balance_mode") != "static" else "grouped"
        defaults = phase_interleave if mode == "phase_interleave" else grouped
        streaming_max_chunks = 4
        admission_fields = (
            "phase_interleave_prologue_tiles",
            "phase_interleave_defer_consumers_until_full",
            "phase_interleave_fuse_ready_probe_and_producer_claim",
            "dfc1_m_group",
        )
        if (
            streaming_admission
            and mode == "phase_interleave"
            and 0 < intermediate
            and intermediate % mma_tiler_mnk[1] != 0
            and -(-intermediate // mma_tiler_mnk[1]) <= streaming_max_chunks
            and not any(k in explicit for k in admission_fields)
        ):
            defaults = streaming
        return {**defaults, **explicit, "schedule_mode": mode}

    @classmethod
    def _resolve_tuning(cls, problem: Mapping, implementation: Mapping) -> dict:
        """Fill defaults for omitted knobs and validate the combination."""
        return cls._resolve_tuning_with_plan(problem, implementation)[0]

    @classmethod
    def _resolve_tuning_with_plan(cls, problem: Mapping, implementation: Mapping):
        """Fill defaults for omitted knobs, validate the combination, and build ``SmDispatchRolePlan`` once.

        Both from_kwargs and descriptor callers use this host-only step. The schedule
        follows resolve_schedule (phase_interleave with its tuned fields where the shape
        fits, else grouped); transport fields default to the plain values.
        dispatch_mode "sm_specialized" (token_back_mode None only) sets the SM-specialized
        dispatch's tile and rolling schedule instead; the default "warp_specialized" keeps the
        caller's, with or without a combine. A field that is not one of this kernel's knobs is
        an error.
        """
        unknown = sorted(set(implementation) - cls.impl_desc_require().keys())
        if unknown:
            raise TypeError(f"{cls.__name__}: unknown implementation field(s) {unknown}")
        explicit = {k: v for k, v in implementation.items() if v is not _UNSPECIFIED}

        resolved = dict(
            token_back_mode="epi_warps",
            dispatch_mode="warp_specialized",
            grad_y2_col_quant_mode="standalone",
            epi_flag_batch=(1, 1),
            flag_batch=1,
            token_in_async_flags=False,
            token_in_transfer_warp_count=4,
            dfc2_d_pipe_stages=1,
            input_dedup_mode="auto",  # rank dedup when the transport supports it, else off
        )
        # None is the explicit spelling of the hardware-resident group count.
        hint_from_count = explicit.get("group_hint", _UNSPECIFIED) is None
        if hint_from_count:
            explicit["group_hint"] = explicit["launch_cluster_count"]
        resolved.update(explicit)
        # Validate all caller-supplied knob types and ranges up front before any SM-specialized fixed-knob
        # normalization so illegal values are always rejected rather than silently overwritten.
        if type(resolved["token_in_async_flags"]) is not bool:
            raise TypeError("token_in_async_flags must be bool")
        if type(resolved["token_in_transfer_warp_count"]) is not int or not 1 <= resolved["token_in_transfer_warp_count"] <= 32:
            raise ValueError("token_in_transfer_warp_count must be an integer in [1, 32]")
        if type(resolved["dfc2_d_pipe_stages"]) is not int or resolved["dfc2_d_pipe_stages"] not in (1, 2):
            raise ValueError("dfc2_d_pipe_stages must be 1 or 2")
        if type(resolved["flag_batch"]) is not int or resolved["flag_batch"] < 1:
            raise ValueError("flag_batch must be a positive integer")
        if "schedule_mode" in explicit and explicit["schedule_mode"] not in ("auto", "grouped", "phase_interleave"):
            raise ValueError(f"unknown schedule_mode {explicit['schedule_mode']!r}")
        if "load_balance_mode" in explicit and explicit["load_balance_mode"] not in ("auto", "static", "atomic_counter"):
            raise ValueError(f"unknown load_balance_mode {explicit['load_balance_mode']!r}")
        if "dfc2_c_pipe_stages" in explicit and explicit["dfc2_c_pipe_stages"] != "auto":
            _cs = explicit["dfc2_c_pipe_stages"]
            if type(_cs) is not int or _cs not in (1, 2):
                raise ValueError("dfc2_c_pipe_stages must be 1 or 2")
        if "dfc1_m_group" in explicit and explicit["dfc1_m_group"] != "auto":
            _mg = explicit["dfc1_m_group"]
            if type(_mg) is not int or _mg not in (1, 16):
                raise ValueError("dfc1_m_group must be 1 or 16")
        if "phase_interleave_prologue_tiles" in explicit and explicit["phase_interleave_prologue_tiles"] not in (None, "auto"):
            _pr = explicit["phase_interleave_prologue_tiles"]
            if type(_pr) is not int or _pr < 0:
                raise ValueError("phase_interleave_prologue_tiles must be a non-negative int or None")
        for _bool_key in (
            "dfc2_acc_early_release",
            "dfc2_subtile_publish",
            "phase_interleave_defer_consumers_until_full",
            "phase_interleave_fuse_ready_probe_and_producer_claim",
        ):
            if _bool_key in explicit and explicit[_bool_key] != "auto" and type(explicit[_bool_key]) is not bool:
                raise TypeError(f"{_bool_key} must be bool")
        if "group_hint" in resolved and resolved["group_hint"] is not None:
            _gh = resolved["group_hint"]
            if type(_gh) is not int or _gh <= 0:
                raise ValueError(f"group_hint must be a positive int or None, got {_gh!r}")
        if resolved["dispatch_mode"] not in Sm107MegaMoEMxfp8DgluKernel._DISPATCH_MODES:
            raise ValueError(f"dispatch_mode must be one of {Sm107MegaMoEMxfp8DgluKernel._DISPATCH_MODES}, got {resolved['dispatch_mode']!r}")
        if resolved["grad_y2_col_quant_mode"] not in ("standalone", "fusion"):
            raise ValueError(
                f"grad_y2_col_quant_mode must be one of ('standalone', 'fusion'), "
                f"got {resolved['grad_y2_col_quant_mode']!r}"
            )
        sm_path = resolved["dispatch_mode"] == "sm_specialized"
        if not sm_path and resolved.get("dfc2_role_clusters") is not None:
            raise ValueError(
                "dfc2_role_clusters applies to dispatch_mode='sm_specialized' only; "
                f"got dispatch_mode={resolved['dispatch_mode']!r}"
            )
        if sm_path and resolved["token_back_mode"] is not None:
            raise ValueError("dispatch_mode='sm_specialized' needs token_back_mode None (the dgrad without a combine); "
                             f"got token_back_mode={resolved['token_back_mode']!r}")
        if sm_path:
            # The SM-specialized dispatch runs on its one tile. The caller's
            # launch_cluster_count counts clusters of the caller's shape: keep the SM count it promises
            # (launch_cluster_count * cluster M * cluster N) in clusters of the tile's shape.
            caller_m, caller_n = tuple(resolved.get("cluster_shape_mnk", Sm107MegaMoEMxfp8DgluKernel._SM_CLUSTER_SHAPE_MNK))[:2]
            sm_m, sm_n = Sm107MegaMoEMxfp8DgluKernel._SM_CLUSTER_SHAPE_MNK[:2]
            if "launch_cluster_count" in resolved and (caller_m, caller_n) != (sm_m, sm_n):
                launch_sms = resolved["launch_cluster_count"] * caller_m * caller_n
                resolved["launch_cluster_count"] = launch_sms // (sm_m * sm_n)
                if hint_from_count:
                    resolved["group_hint"] = resolved["launch_cluster_count"]
            resolved.update(mma_tiler_mnk=Sm107MegaMoEMxfp8DgluKernel._SM_MMA_TILER_MNK, use_2cta_instrs=True, cluster_shape_mnk=Sm107MegaMoEMxfp8DgluKernel._SM_CLUSTER_SHAPE_MNK)
        schedule_args = dict(
            intermediate=problem["intermediate_gateup_size"],
            mma_tiler_mnk=resolved["mma_tiler_mnk"],
            use_2cta_instrs=resolved["use_2cta_instrs"],
        )
        # Build the SM-specialized dispatch plan once via ``_sm_specialized_dispatch_plan`` (single source of truth).
        sm_role_plan, sm_fallback = cls._sm_specialized_dispatch_plan(resolved)
        sm_dispatch = sm_role_plan is not None or (sm_path and "launch_cluster_count" not in resolved)
        if sm_dispatch:
            # Normalize all SM-specialized fixed knobs here so resolved_dgrad_config matches actual execution
            # (and explicit bwd_token_in_async_flags=True never conflicts with a caller's default flag_batch).
            # SM-specialized always runs its role-split schedule (ignoring grouped scheduler's group_hint), so
            # normalize group_hint to launch_cluster_count to prevent duplicate kernel names / compilations.
            resolved["token_in_transfer_warp_count"] = Sm107MegaMoEMxfp8DgluKernel._SM_TRANSFER_WARPS
            resolved["dfc2_d_pipe_stages"] = Sm107MegaMoEMxfp8DgluKernel._SM_D_PIPE_STAGES
            resolved["token_in_async_flags"] = True
            resolved["flag_batch"] = 1
            if sm_role_plan is not None:
                resolved["group_hint"] = resolved["launch_cluster_count"]
                resolved["dfc2_role_clusters"] = sm_role_plan.dfc2_role_clusters
        if sm_dispatch or (sm_path and phase_interleave_fits(**schedule_args)):
            # Its cluster roles run the rolling schedule with the deferred, fused admission (the tuned
            # phase-interleaved defaults; the dFC2-role clusters run the short dFC2 phase of a partial few-chunk shape
            # spatially, so no streaming admission). Its dFC2 tasks count into the ready word, so every dFC2 N fits.
            schedule = cls.resolve_schedule({"schedule_mode": "phase_interleave"}, **schedule_args,
                                            streaming_admission=False)
        else:
            schedule = cls.resolve_schedule(explicit, **schedule_args)
        resolved.update(schedule)
        epi = resolved["epi_flag_batch"]
        if resolved["token_back_mode"] is None:
            if sm_dispatch:
                # DualWG epilogue publishes counted ready words directly (no GpuReleaseFlagBatchTracker), so
                # normalize epi_flag_batch to (1, None) to prevent duplicate kernel names / compilations.
                resolved["epi_flag_batch"] = (1, None)
            else:
                # warp_specialized without token-back: only the fc1 batch applies
                fc1 = 1 if epi is None else epi if isinstance(epi, int) else tuple(epi)[0]
                resolved["epi_flag_batch"] = (fc1, None)
        else:
            resolved["epi_flag_batch"] = tuple(epi) if epi is not None else (1, 1)

        if type(resolved["token_in_async_flags"]) is not bool:
            raise TypeError("token_in_async_flags must be bool")
        if resolved["token_in_async_flags"] and resolved["flag_batch"] != 1:
            raise ValueError("asynchronous token-in flags require flag_batch=1")
        transfer_warps = resolved["token_in_transfer_warp_count"]
        if type(transfer_warps) is not int or not 1 <= transfer_warps <= 32:
            raise ValueError("token_in_transfer_warp_count must be an integer in [1, 32]")

        rolling = resolved["schedule_mode"] == "phase_interleave"
        if rolling and resolved["load_balance_mode"] != "atomic_counter":
            raise ValueError("phase_interleave requires atomic_counter")
        if not rolling and (resolved["phase_interleave_prologue_tiles"] is not None
                            or resolved["phase_interleave_defer_consumers_until_full"]
                            or resolved["phase_interleave_fuse_ready_probe_and_producer_claim"]):
            raise ValueError("phase-interleave options require schedule_mode='phase_interleave'")
        if resolved["dfc1_m_group"] not in (1, 16) or type(resolved["dfc1_m_group"]) is not int:
            raise ValueError("dfc1_m_group must be 1 or 16")
        if resolved["dfc1_m_group"] != 1 and not rolling:
            raise ValueError("M16 traversal requires phase_interleave")
        if resolved["input_dedup_mode"] not in ("auto", "off", "rank"):
            raise ValueError("input_dedup_mode must be 'auto', 'off' or 'rank'")
        if resolved["dfc2_subtile_publish"] and not sm_dispatch:
            if not phase_interleave_fits(
                problem["intermediate_gateup_size"], resolved["mma_tiler_mnk"], resolved["use_2cta_instrs"]
            ):
                raise ValueError("dfc2_subtile_publish requires aligned N and at most 30 ready-mask bits")
        return resolved, sm_role_plan, sm_fallback

    @classmethod
    def from_kwargs(
        cls,
        # Base-class (lean dfc2+dfc1) kwargs.
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        load_balance_mode: str = _UNSPECIFIED,
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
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
        token_back_mode: Optional[Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]] = "epi_warps",
        epi_flag_batch: Union[int, Tuple[int, Optional[int]], None] = _UNSPECIFIED,
        flag_batch: int = 1,
        token_in_transfer_warp_count: int = 4,
        combine_format: Optional[CombineFormat] = None,
        act_func: str = "swiglu",
        gate_up_clamp: Optional[float] = None,
        dfc2_recompute: bool = False,
        dfc2_col_output: bool = False,
        enable_grad_y2_col_quant: bool = False,
        grad_y2_col_quant_mode: Literal["standalone", "fusion"] = "standalone",
        schedule_mode: Literal["auto", "grouped", "phase_interleave"] = _UNSPECIFIED,
        dfc2_subtile_publish: bool = _UNSPECIFIED,
        dfc2_c_pipe_stages: int = _UNSPECIFIED,
        dfc2_d_pipe_stages: int = 1,
        dfc2_acc_early_release: bool = _UNSPECIFIED,
        phase_interleave_prologue_tiles: Optional[int] = _UNSPECIFIED,
        phase_interleave_defer_consumers_until_full: bool = _UNSPECIFIED,
        phase_interleave_fuse_ready_probe_and_producer_claim: bool = _UNSPECIFIED,
        weight_storage_mode: WeightStorageMode = "contiguous",
        input_dedup_mode: str = _UNSPECIFIED,
        dfc1_m_group: int = _UNSPECIFIED,
        token_in_async_flags: bool = _UNSPECIFIED,
        gate_up_interleaved: bool = True,
        dfc2_role_clusters: Optional[int] = None,
        dispatch_mode: Literal["warp_specialized", "sm_specialized"] = "warp_specialized",
    ) -> "Sm107MegaMoEMxfp8DgluKernel":
        """Build the ``(ProblemDesc, ImplDesc)`` pair from the legacy flat signature."""
        if static_expert_shape is None:
            raise NotImplementedError("Sm107MegaMoEMxfp8DgluKernel requires a static_expert_shape.")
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
            }
        )
        impl_desc = ImplDesc(
            {
                "mma_tiler_mnk": tuple(mma_tiler_mnk),
                "cluster_shape_mnk": tuple(cluster_shape_mnk),
                "use_2cta_instrs": use_2cta_instrs,
                "group_hint": group_hint,
                "token_padding_block": token_padding_block,
                "sf_padding_block": sf_padding_block,
                "load_balance_mode": load_balance_mode,
                "acc_dtype": acc_dtype,
                "sf_vec_size": sf_vec_size,
                "launch_cluster_count": launch_cluster_count,
                "drop_on_overflow": drop_on_overflow,
                "token_back_mode": token_back_mode,
                "dispatch_mode": dispatch_mode,
                "epi_flag_batch": epi_flag_batch,
                "flag_batch": flag_batch,
                "token_in_async_flags": token_in_async_flags,
                "token_in_transfer_warp_count": token_in_transfer_warp_count,
                "act_func": act_func,
                "dfc2_recompute": dfc2_recompute,
                "dfc2_col_output": dfc2_col_output,
                "schedule_mode": schedule_mode,
                "dfc2_subtile_publish": dfc2_subtile_publish,
                "dfc2_c_pipe_stages": dfc2_c_pipe_stages,
                "dfc2_d_pipe_stages": dfc2_d_pipe_stages,
                "dfc2_acc_early_release": dfc2_acc_early_release,
                "phase_interleave_prologue_tiles": phase_interleave_prologue_tiles,
                "phase_interleave_defer_consumers_until_full": phase_interleave_defer_consumers_until_full,
                "phase_interleave_fuse_ready_probe_and_producer_claim": (
                    phase_interleave_fuse_ready_probe_and_producer_claim
                ),
                "enable_grad_y2_col_quant": enable_grad_y2_col_quant,
                "grad_y2_col_quant_mode": grad_y2_col_quant_mode,
                "weight_storage_mode": weight_storage_mode,
                "input_dedup_mode": input_dedup_mode,
                "dfc1_m_group": dfc1_m_group,
                # Present only for the non-interleaved gate/up layout (absent == interleaved).
                **({"gate_up_interleaved": False} if not gate_up_interleaved else {}),
                # Present only when given (absent == the N // 2 fallback; dfc2_role_clusters is a tunable knob).
                **({"dfc2_role_clusters": dfc2_role_clusters} if dfc2_role_clusters is not None else {}),
            }
        )
        return cls(problem_desc, impl_desc)

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        resolved, sm_role_plan, sm_fallback = self._resolve_tuning_with_plan(problem_desc, impl_desc)
        self.resolved_dgrad_config = MappingProxyType(resolved)
        self.input_dedup_mode = resolved["input_dedup_mode"]
        impl_desc = ImplDesc(resolved)
        self._validate_desc_inputs(problem_desc, impl_desc)

        # -- Extract descriptors into locals matching the legacy param names. --
        world_size = problem_desc["world_size"]
        local_rank = problem_desc["local_rank"]
        num_topk = problem_desc["topk"]
        max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        max_recv_size_per_rank, data_token_capacity = resolve_receive_limit(
            problem_desc, raw_route_count=world_size * max_tokens_per_rank * num_topk
        )
        hidden = problem_desc["hidden_size"]
        combine_format = problem_desc["combine_format"]
        gate_up_clamp = problem_desc["gate_up_clamp"]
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
        token_padding_block = impl_desc["token_padding_block"]
        sf_padding_block = impl_desc["sf_padding_block"]
        load_balance_mode = impl_desc["load_balance_mode"]
        acc_dtype = impl_desc["acc_dtype"]
        sf_vec_size = impl_desc["sf_vec_size"]
        launch_cluster_count = impl_desc["launch_cluster_count"]
        drop_on_overflow = impl_desc["drop_on_overflow"]
        token_back_mode = impl_desc["token_back_mode"]
        epi_flag_batch = impl_desc["epi_flag_batch"]
        flag_batch = impl_desc["flag_batch"]
        token_in_transfer_warp_count = impl_desc["token_in_transfer_warp_count"]
        act_func = impl_desc["act_func"]
        dfc2_recompute = impl_desc["dfc2_recompute"]
        dfc2_col_output = impl_desc["dfc2_col_output"]
        schedule_mode = impl_desc["schedule_mode"]
        dfc2_subtile_publish = impl_desc["dfc2_subtile_publish"]
        dfc2_c_pipe_stages = impl_desc["dfc2_c_pipe_stages"]
        dfc2_d_pipe_stages = impl_desc["dfc2_d_pipe_stages"]
        dfc2_acc_early_release = impl_desc["dfc2_acc_early_release"]
        phase_interleave_prologue_tiles = impl_desc["phase_interleave_prologue_tiles"]
        phase_interleave_defer_consumers_until_full = impl_desc["phase_interleave_defer_consumers_until_full"]
        phase_interleave_fuse_ready_probe_and_producer_claim = impl_desc["phase_interleave_fuse_ready_probe_and_producer_claim"]
        self.enable_grad_y2_col_quant = impl_desc["enable_grad_y2_col_quant"]
        # Retired rows must be cleared when a captured graph receives fewer tokens.
        self.clear_grad_y2_stale_tail = self.enable_grad_y2_col_quant
        # token_back_mode None: rows go to combine_row_pool_region; no token-back warps, landing or TopkReduce
        weight_storage_mode = impl_desc.get("weight_storage_mode") or "contiguous"

        if hidden != static_expert_shape[2]:
            raise ValueError(f"hidden ({hidden}) must equal static_expert_shape[2] ({static_expert_shape[2]}).")
        token_back_by_dispatch = token_back_mode in ("standalone_warps", "reuse_dispatch_warps")
        combine_format = CombineFormat.parse("bf16" if combine_format is None else str(combine_format))
        if token_back_mode not in ("epi_warps", "standalone_warps", "reuse_dispatch_warps", None):
            raise ValueError(f"unsupported token_back_mode={token_back_mode!r}.")
        if type(token_in_transfer_warp_count) is not int or not 1 <= token_in_transfer_warp_count <= 32:
            raise ValueError("token_in_transfer_warp_count must be an integer in [1, 32]")
        if ab_dtype not in _AB_DTYPE_TO_QUANT_KIND:
            raise ValueError(f"ab_dtype {ab_dtype} has no mxfp8 QuantKind.")

        # The SM-specialized dispatch plan was already built once in ``_resolve_tuning_with_plan`` (keeping the
        # single SmDispatchRolePlan instance with requested/resolved K, source, and role mask).
        sm_dispatch_role_clusters = sm_role_mask = None
        if sm_role_plan is not None:
            sm_dispatch_role_clusters = sm_role_plan.dfc2_role_clusters
            sm_role_source = sm_role_plan.source
            sm_role_mask = sm_role_plan.role_mask
        if token_back_mode is None:
            self.resolved_dgrad_config = MappingProxyType({
                **self.resolved_dgrad_config,
                "dgrad_dispatch": (f"sm_specialized (dfc2_role_clusters={sm_dispatch_role_clusters} "
                                   f"[{sm_role_source}], roles "
                                   f"{'locality-domain parity' if sm_role_mask is not None else 'stride'}, "
                                   f"{Sm107MegaMoEMxfp8DgluKernel._SM_TRANSFER_WARPS} transfer warps, dfc2_d_pipe_stages={Sm107MegaMoEMxfp8DgluKernel._SM_D_PIPE_STAGES}, "
                                   f"async token-in flags"
                                   + (", no input dedup: every route row pulled"
                                      if impl_desc["input_dedup_mode"] == "off" else "") + ")"
                                   if sm_dispatch_role_clusters is not None else f"warp_specialized ({sm_fallback})"),
            })

        # Derived internally from the dispatch plan before base __init__ computes dfc2_ready_full_mask.
        self._use_counted_dfc2_ready = sm_role_plan is not None
        super().__init__(
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mnk=cluster_shape_mnk,
            use_2cta_instrs=use_2cta_instrs,
            group_hint=group_hint,
            token_padding_block=token_padding_block,
            sf_padding_block=sf_padding_block,
            load_balance_mode=load_balance_mode,
            static_expert_shape=static_expert_shape,
            acc_dtype=acc_dtype,
            ab_dtype=ab_dtype,
            sf_vec_size=sf_vec_size,
            epi_flag_batch=epi_flag_batch,
            dfc2_recompute=dfc2_recompute,
            dfc2_col_output=dfc2_col_output,
            schedule_mode=schedule_mode,
            dfc2_subtile_publish=dfc2_subtile_publish,
            dfc2_c_pipe_stages=dfc2_c_pipe_stages,
            dfc2_d_pipe_stages=dfc2_d_pipe_stages,
            dfc2_acc_early_release=dfc2_acc_early_release,
            phase_interleave_prologue_tiles=phase_interleave_prologue_tiles,
            phase_interleave_defer_consumers_until_full=(
                phase_interleave_defer_consumers_until_full
            ),
            phase_interleave_fuse_ready_probe_and_producer_claim=(
                phase_interleave_fuse_ready_probe_and_producer_claim
            ),
            act_func=act_func,
            gate_up_clamp=gate_up_clamp,
            weight_storage_mode=weight_storage_mode,
            gate_up_interleaved=impl_desc.get("gate_up_interleaved") is not False,
        )

        # Set after the base constructor (it initializes both for the lean kernel).
        self.sm_specialized_dispatch = sm_dispatch_role_clusters is not None
        self.sm_dfc2_role_clusters = sm_dispatch_role_clusters
        self.sm_dfc2_role_mask = sm_role_mask
        grad_y2_col_quant_mode = impl_desc["grad_y2_col_quant_mode"]
        if grad_y2_col_quant_mode == "fusion":
            if not self.enable_grad_y2_col_quant:
                raise ValueError(
                    "grad_y2_col_quant_mode='fusion' requires enable_grad_y2_col_quant=True."
                )
            if not self.sm_specialized_dispatch:
                raise ValueError(
                    "grad_y2_col_quant_mode='fusion' requires dispatch_mode='sm_specialized' "
                    f"(fallback reason: {sm_fallback})."
                )
            if token_padding_block != sf_padding_block:
                raise ValueError(
                    "grad_y2_col_quant_mode='fusion' requires "
                    f"token_padding_block == sf_padding_block, got "
                    f"token_padding_block={token_padding_block} and sf_padding_block={sf_padding_block}."
                )
        self.grad_y2_col_quant_mode = grad_y2_col_quant_mode
        self._grad_y2_col_quant_work_id_region = "rubin.dglu_mxfp8.mega.grad_y2_col_quant_work_id"

        # --- Warp topology (realigned for next's TokenCommDeterministic). ---
        # Dispatch owns a contiguous block beginning at warp 8.  TokenComm derives
        # the local transfer index with ``thread_idx % transfer_thread_count``;
        # any contiguous transfer block gives a permutation of its local warp
        # indices, preserving per-warp stages and barrier participants. The dGLU
        # c_load warp sits immediately above the communication warps.
        self.enable_token_comm = True
        self.token_comm_supports_dfc2_subtile_publish = True
        self.token_in_transfer_warp_count = token_in_transfer_warp_count
        self.dispatch_warp_id = tuple(
            range(8, 8 + self.token_in_transfer_warp_count)
        )
        self.token_back_mode = token_back_mode
        # read by the epilogue: token-back warps wait on its fc2_done counter
        self.token_back_standalone = token_back_by_dispatch and token_back_mode == "standalone_warps"
        self.token_back_warp_id = (
            tuple(
                range(
                    self.dispatch_warp_id[-1] + 1,
                    self.dispatch_warp_id[-1]
                    + 1
                    + self.token_in_transfer_warp_count,
                )
            )
            if self.token_back_standalone
            else None
        )
        num_token_back_warps = len(self.token_back_warp_id) if self.token_back_standalone else 0
        self.c_load_warp_id = (
            self.token_back_warp_id[-1] + 1
            if self.token_back_standalone
            else self.dispatch_warp_id[-1] + 1
        )

        self.threads_per_cta = 32 * (
            len(self.epilogue_warp_id)  # warps 0-3
            + 4  # MMA, TMA-A, TMA-B, scheduler
            + len(self.dispatch_warp_id)
            + num_token_back_warps
            + 1  # c_load
        )
        if self.threads_per_cta > 1024:
            raise ValueError("communication warp topology exceeds 1024 threads per CTA")

        # Register allocation is limited by the fullest of four SM subpartitions.
        # Each has 16K registers, or 512 registers per lane across its warps.
        # Round the launch allowance down to the setmaxnreg granularity. Only
        # actual CTA warps contribute to its register pool; an incomplete final
        # warpgroup does not donate registers from its absent warps.
        num_warps = self.threads_per_cta // 32
        max_warps_per_partition = (num_warps + 3) // 4
        entry_regs = min(256, (512 // max_warps_per_partition // 8) * 8)
        if entry_regs < self.task_reg_cnt:
            raise ValueError(
                "communication warp topology leaves only "
                f"{entry_regs} launch registers per thread; task warps need "
                f"{self.task_reg_cnt}"
            )
        # One epilogue warp occupies each partition. Budget against the least
        # populated partition, whose task warps donate the fewest registers.
        # Preserve the existing 200/168 targets whenever this pool permits them.
        min_warps_per_partition = num_warps // 4
        epi_register_limit = (
            entry_regs + (min_warps_per_partition - 1)
            * (entry_regs - self.task_reg_cnt)
        )
        preferred_epi_regs = 168 if self.token_back_standalone else 200
        self.epi_reg_cnt = min(preferred_epi_regs, epi_register_limit // 8 * 8)
        if self.sm_specialized_dispatch:
            self._apply_sm_specialized_topology()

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
        self.intermediate_downproj = static_expert_shape[1]
        self.intermediate_gateup = self.intermediate_downproj * 2
        self.num_total_experts = world_size * self.num_experts_per_rank
        # Training always reduces top-k in the separate deterministic TopkReduce kernel;
        # the attribute is part of the kernel interface.
        self.reduce_topk_in_kernel = False
        # token-back row claiming follows the dgrad's load balancing; None without token-back
        self.token_back_schedule_mode = (
            None if self.token_back_mode is None
            else load_balance_mode if load_balance_mode == "atomic_counter" else "static"
        )

        # --- next Router-push token communication component. ---
        tc_problem_desc, tc_impl_desc = self._token_comm_descriptors(
            problem_desc, impl_desc, self.token_in_transfer_warp_count,
            receive_limit=(max_recv_size_per_rank, data_token_capacity),
        )
        if self.sm_specialized_dispatch:
            try:
                self.token_comm = TokenCommDeterministicSmSpecialized(
                    tc_problem_desc,
                    self._sm_token_comm_impl(tc_impl_desc, self.sm_dfc2_role_clusters, self.input_dedup_mode == "off",
                                             self.sm_dfc2_role_mask),
                )
            except ValueError as exc:
                if data_token_capacity is not None and "Input dedup cannot truncate routes" in str(exc):
                    raise ValueError(
                        "dispatch_mode='sm_specialized' uses rank-dedup route words internally (including with "
                        "input_dedup_mode='off') and does not support a truncated data_token_capacity physical pool "
                        f"({exc}). Use dispatch_mode='warp_specialized' for truncated physical pools."
                    ) from exc
                raise
            # The dispatch slots fill the operand units the dFC1 unit ring lends (_plan_unit_ring).
            unit_bytes = self._sm_unit_bytes(ab_dtype)
            self.unit_ring_lend_units = self._sm_lend_units(self.token_comm.dispatch_row_slot_bytes, unit_bytes)
            self.token_comm.set_staging(self.unit_ring_lend_units * unit_bytes)
        else:
            self.token_comm = self._build_token_comm(tc_problem_desc, tc_impl_desc, self.input_dedup_mode)
        # The mode actually built: "auto" resolves to "rank" or "off" here. The SM-specialized dispatch without dedup
        # keeps "off" (every route row is pulled; only its router runs in rank mode for the route table).
        if not (self.sm_specialized_dispatch and self.token_comm.dispatch_pull_every_route):
            self.input_dedup_mode = self.token_comm.input_dedup_mode
        if self.token_back_mode is None:
            from ......communication.nvlink_domain.combine_push.kernel import CombinePush

            _, _, self.combine_row_bytes = CombinePush.row_layout(hidden, combine_format)
        self.dfc1_m_group = impl_desc["dfc1_m_group"]
        if self.dfc1_m_group not in (1, 16):
            raise ValueError("dfc1_m_group must be 1 or 16")
        if self.dfc1_m_group != 1 and self.schedule_mode != "phase_interleave":
            raise ValueError("M16 traversal requires the opt-in phase-interleave schedule")
        self.pool_token_capacity = self.token_comm.worst_case_token_count

        # --- SMEM sub-buffer for the token_comm transport. ---
        tc_smem_ws = SmemWorkspace()
        self.token_comm.register_smem_regions(tc_smem_ws)
        tc_smem_ws.finalize(max_bytes=self.smem_capacity)
        self.tc_smem_ws = tc_smem_ws
        self._token_comm_smem_bytes = tc_smem_ws.total_bytes

        # Build the scheduler NOW (launch_cluster_count known at construction) so its
        # separately-allocated SMEM is reservable by ``_smem_misc_budget_bytes``.
        _ec, _ig, _hd = static_expert_shape
        self._build_scheduler(
            expert_cnt=_ec, intermediate_gateup=_ig, hidden_dim=_hd, launch_cluster_count=launch_cluster_count
        )
        self._sched_smem_bytes = self.sched_smem_ws.total_bytes
        sched_local_bytes, sched_shared_bytes = self.sched_device_ws.local_and_shared_bytes
        if sched_local_bytes > 16 or sched_shared_bytes != 0:
            raise ValueError(
                "MegaMoE reserves 16 local bytes and no shared bytes for the "
                "dgrad scheduler workspace; got "
                f"local={sched_local_bytes}, shared={sched_shared_bytes}."
            )

        # --- Post-kernel top-k reduction (none without a combine). ---
        self._topk_reduce = None if self.token_back_mode is None else TopkReduce(hidden, num_topk, combine_format)

        # --- Device workspace (next model): dGLU pools + token_comm regions. ---
        if self.grad_y2_col_quant_mode == "fusion":
            self.token_comm.publish_dispatch_done = True
        self._mega_device_workspace = self._build_megamoe_device_workspace()

        # --- Bind every KernelClass schema field under its schema name. ---
        self.expert_count = self.num_total_experts
        self.intermediate_gateup_size = self.intermediate_downproj
        self.hidden_size = hidden
        self.quant_kind = _quant_kind
        self.topk = num_topk
        self.cluster_shape_mnk = tuple(cluster_shape_mnk)
        self.mma_tiler_mnk = tuple(mma_tiler_mnk)
        self.group_hint = group_hint
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.load_balance_mode = load_balance_mode
        self.acc_dtype = acc_dtype
        self.sf_vec_size = sf_vec_size
        self.epi_flag_batch = tuple(epi_flag_batch)
        self.flag_batch = flag_batch
        self.token_in_async_flags = impl_desc["token_in_async_flags"]
        self.act_func = act_func
        self.dfc2_recompute = dfc2_recompute
        self.dfc2_col_output = dfc2_col_output
        self.use_2cta_instrs = use_2cta_instrs

        # Optional token-axis MXFP8 requantization of the routed grad_out pool
        # consumed as the dfc2 input: standalone launch or fused post-epilogue tail.
        if self.enable_grad_y2_col_quant:
            col_quant_type = "mxfp8_e4m3" if ab_dtype is cutlass.Float8E4M3FN else "mxfp8_e5m2"
            self.grad_y2_col_quant = Mxfp8ColRequant(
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
                dst_k_major=True,
            )

    @staticmethod
    def _token_comm_descriptors(
        problem_desc: ProblemDesc,
        impl_desc: ImplDesc,
        transfer_warp_count: int,
        receive_limit: Optional[Tuple[int, Optional[int]]] = None,
    ):
        """(ProblemDesc, ImplDesc) of the token-comm transport for a resolved kernel descriptor pair.

        dGLU dispatches raw grad_out tokens + the per-token routing prob (topk score) into the pool; the dfc2
        epilogue folds the prob into d_gate/d_up. So the router ALWAYS pushes scores into the pool ->
        apply_topk_at_fc1=True.
        """
        world_size = problem_desc["world_size"]
        num_topk = problem_desc["topk"]
        max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        hidden = problem_desc["hidden_size"]
        combine_format = problem_desc["combine_format"]
        mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        mma_cta_count = 2 if impl_desc["use_2cta_instrs"] else 1
        cta_tile_m = mma_tiler_mnk[0] // mma_cta_count
        cluster_m, cluster_n = tuple(impl_desc["cluster_shape_mnk"])[:2]
        load_balance_mode = impl_desc["load_balance_mode"]
        if receive_limit is None:
            max_recv_size_per_rank, data_token_capacity = resolve_receive_limit(
                problem_desc, raw_route_count=world_size * max_tokens_per_rank * num_topk
            )
        else:
            max_recv_size_per_rank, data_token_capacity = receive_limit
        tc_problem_desc = ProblemDesc(
            {
                "world_size": world_size,
                "expert_count": world_size * (problem_desc["expert_count"] // world_size),
                "topk": num_topk,
                "max_tokens_per_rank": max_tokens_per_rank,
                "max_recv_size_per_rank": max_recv_size_per_rank,
                **({"data_token_capacity": data_token_capacity} if data_token_capacity is not None else {}),
                "hidden_size": hidden,
                "quant_kind": str(_AB_DTYPE_TO_QUANT_KIND[_QUANT_KIND_TO_AB_DTYPE[problem_desc["quant_kind"]]]),
                "combine_format": CombineFormat.parse("bf16" if combine_format is None else str(combine_format)),
                "apply_topk_at_fc1": True,
            }
        )
        tc_impl_desc = ImplDesc(
            {
                "token_padding_block": impl_desc["token_padding_block"],
                "sf_padding_block": impl_desc["sf_padding_block"],
                "tokens_per_fc1_ready_slot": cta_tile_m * cluster_m,
                "fc2_done_signals_per_token_tile": ceil_div(hidden, cta_tile_m * cluster_m) * cluster_m * cluster_n,
                "promised_launchable_sm_count": impl_desc["launch_cluster_count"] * cluster_m * cluster_n,
                "token_in_transfer_warp_count": transfer_warp_count,
                "drop_on_overflow": impl_desc["drop_on_overflow"],
                "token_in_flag_batch": impl_desc["flag_batch"],
                "token_in_async_flags": impl_desc["token_in_async_flags"],
                "token_back_mode": impl_desc["token_back_mode"],
                # token-back row claiming follows the dgrad's load balancing; None without token-back
                "token_back_schedule_mode": (
                    None if impl_desc["token_back_mode"] is None
                    else load_balance_mode if load_balance_mode == "atomic_counter" else "static"
                ),
                "reduce_topk_in_kernel": False,
            }
        )
        return tc_problem_desc, tc_impl_desc

    @staticmethod
    def _sm_token_comm_impl(tc_impl_desc: ImplDesc, role_clusters: int, pull_every_route: bool,
                            role_mask=None) -> ImplDesc:
        return ImplDesc({**tc_impl_desc, "input_dedup_mode": "rank", "dispatch_dfc2_role_clusters": role_clusters,
                         "dispatch_pull_every_route": pull_every_route, "dispatch_dfc2_role_mask": role_mask})

    @staticmethod
    def _sm_unit_bytes(ab_dtype) -> int:
        """One operand unit of the unit ring: the per-CTA A (or B) K-block tile of the 2-CTA tile (128 x K)."""
        return Sm107MegaMoEMxfp8DgluKernel._SM_MMA_TILER_MNK[0] // 2 * Sm107MegaMoEMxfp8DgluKernel._SM_MMA_TILER_MNK[2] * ab_dtype.width // 8

    @staticmethod
    def _sm_lend_units(row_slot_bytes: int, unit_bytes: int) -> int:
        """Operand units a dFC1-role CTA lends to the dispatch slots: room for two whole rows (with scales) per
        transfer warp, clamped to [2, 3] so pulls stay pipelined without starving the dFC1 ring."""
        return min(3, max(2, ceil_div(2 * Sm107MegaMoEMxfp8DgluKernel._SM_TRANSFER_WARPS * row_slot_bytes, unit_bytes)))

    @staticmethod
    def _dual_wg_register_split(num_warps: int, epi_warps: int, task_reg_cnt: int) -> Tuple[int, int]:
        """``(launch_regs, epilogue_regs)`` for epilogue warps ``0 .. epi_warps - 1`` and task warps above.

        Every warp launches with ``floor8(512 / max_p n_warps(p))`` registers (512 per lane per SM sub-partition,
        warps ``w % 4 == p``); ``setmaxnreg`` only redistributes what a sub-partition was given, so the epilogue gets
        ``min_p floor8((n_warps(p) * launch - n_task(p) * task_reg_cnt) / n_epi(p))``.
        """
        max_per_partition = (num_warps + 3) // 4
        entry_regs = min(256, Sm107MegaMoEMxfp8DgluKernel._PARTITION_REGS_PER_LANE // max_per_partition // 8 * 8)
        epi = 256
        for partition in range(4):
            n_epi = sum(1 for w in range(epi_warps) if w % 4 == partition)
            n_task = sum(1 for w in range(epi_warps, num_warps) if w % 4 == partition)
            budget = (n_epi + n_task) * entry_regs
            epi = min(epi, (budget - n_task * task_reg_cnt) // n_epi // 8 * 8)
        return entry_regs, epi

    @classmethod
    def _sm_specialized_dispatch_plan(cls, impl_desc: Mapping):
        """``(SmDispatchRolePlan, None)`` when the kernel runs the SM-specialized dispatch with the dFC1 B-reuse unit
        ring, else ``(None, reason)``. ``dispatch_mode="sm_specialized"`` (which needs ``token_back_mode=None``) runs
        on every problem shape except a single-cluster launch (which falls back to warp-specialized). ``K`` is the
        tunable ``dfc2_role_clusters`` knob clamped into ``[ceil(N / 3), N - 1]``, defaulting to ``N // 2``."""
        if impl_desc["token_back_mode"] is not None:
            return None, "combine in the kernel"
        if impl_desc.get("dispatch_mode", "warp_specialized") != "sm_specialized":
            return None, "dispatch_mode warp_specialized"
        if "launch_cluster_count" not in impl_desc:
            return None, "launch_cluster_count omitted"
        launch_clusters = impl_desc["launch_cluster_count"]
        if launch_clusters < 2:
            return None, "needs at least two clusters"
        return SmDispatchRolePlan.build(launch_clusters, requested=impl_desc.get("dfc2_role_clusters")), None

    def _apply_sm_specialized_topology(self) -> None:
        """Renumber the CTA for the SM-specialized dispatch (see ``Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS``).

        The kernel body selects epilogue warps by ``warp_idx < mma_warp_id`` and every other role by equality, and
        sizes the accumulator pipeline, TMEM-alloc barrier and scheduler consumers from ``epilogue_warp_id``, so
        renumbering before ``_setup_attributes`` is enough. The transfer block stays contiguous (TokenComm uses
        ``thread_idx % transfer_thread_count``).
        """
        transfer_warps = len(self.dispatch_warp_id)
        self.epilogue_warp_id = tuple(range(Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS))
        self.mma_warp_id = Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS
        self.tma_a_warp_id = Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS + 1
        self.tma_b_warp_id = Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS + 2
        self.sched_warp_id = Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS + 3
        self.dispatch_warp_id = tuple(range(Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS + 4, Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS + 4 + transfer_warps))
        self.c_load_warp_id = self.dispatch_warp_id[-1] + 1
        num_warps = self.c_load_warp_id + 1
        self.threads_per_cta = 32 * num_warps
        _, self.epi_reg_cnt = self._dual_wg_register_split(num_warps, Sm107MegaMoEMxfp8DgluKernel._SM_EPILOGUE_WARPS, Sm107MegaMoEMxfp8DgluKernel._SM_TASK_REG_CNT)
        self.task_reg_cnt = Sm107MegaMoEMxfp8DgluKernel._SM_TASK_REG_CNT
        self.dgrad_epilogue_class = DgluMxfp8DualWgEpilogue

    def _setup_attributes(self) -> None:
        super()._setup_attributes()
        if self.sm_specialized_dispatch:
            self._plan_unit_ring()

    def _plan_unit_ring(self) -> None:
        """SM-specialized dispatch: the dFC1 B-reuse unit ring (fc12 kernel ``dfc1_unit_ring``). Recorded in
        resolved_dgrad_config["dgrad_dispatch"] (planned when the kernel is compiled).

        Plan, per CTA: ``[U operand units][pad][SF ring of U x 1 KB]`` (+ the misc SMEM). sA and sB alias the unit pool
        (the per-CTA A and B K-block tiles share one layout), one full / empty barrier pair per unit:
        * dFC2-role CTAs cycle through the first ``Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_DFC2_UNITS`` units (7 plain K blocks); sPre / sD alias
          the units after them (spilling into the pad);
        * dFC1-role CTAs run the dFC1 ring on ``U - L`` units while the dispatch slots occupy the last ``L`` units
          (``_sm_lend_units``), then grow to ``U`` once the pull of both CTAs is drained.
        ``U`` = the largest unit count up to ``Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_MAX_UNITS`` that fits. A dFC1 pair takes the second SFA
        image of the TMEM SF block and two accumulator stages."""
        import cutlass.utils.blackwell_helpers as sm100_utils
        import cutlass.utils.blockscaled_layout as blockscaled_utils

        tiled_mma = self._create_tiled_mmas()[0]
        unit = self._sm_unit_bytes(self.a_dtype)
        lend = self.unit_ring_lend_units
        budget = self.smem_capacity // self.occupancy - self._smem_misc_budget_bytes()
        for units in range(Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_MAX_UNITS, lend + 2, -1):
            u2 = min(Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_DFC2_UNITS, units)
            pad = max(0, u2 * unit + self.c_bytes_total + self.d_bytes_total - units * unit)
            if units * (unit + Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_SF_UNIT_BYTES) + pad <= budget:
                break
        segments = self.token_comm.dispatch_segments
        dispatch = self.resolved_dgrad_config["dgrad_dispatch"].split(", dFC1 B-reuse")[0]
        self.resolved_dgrad_config = MappingProxyType({
            **self.resolved_dgrad_config,
            "dgrad_dispatch": (f"{dispatch}, dFC1 B-reuse unit ring of {units} "
                               f"units, {lend} lent to the dispatch until it drains (rows pulled "
                               + (f"in {segments} segments" if segments > 1 else "whole")
                               + f", {self.token_comm.dispatch_slots} slots per transfer warp"
                               + f"), dFC2 role {u2} units"),
        })
        self.dfc1_unit_ring = True
        self._unit_ring = OperandUnitRing(full_stages=units, pair=self.use_2cta_instrs)
        _misc = self._smem_misc_budget_bytes()
        _ring_used = units * (unit + Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_SF_UNIT_BYTES) + pad + _misc
        _per_cta = self.smem_capacity // self.occupancy
        import logging
        logging.getLogger(__name__).debug(
            "[smem] capacity=%dB (%dKB)  occupancy=%d  per-CTA budget=%dB (%dKB)\n"
            "  unit ring: %d x (%dB + %dB SF) + pad=%dB  [dFC1+pull: %d->%du (%d lent=%dKB)"
            " | dFC2: %du + sPre=%dKB + sD=%dKB]\n"
            "  fixed: misc=%dB  used=%dB (%.1fKB)  free=%dB (%.1fKB)",
            self.smem_capacity, self.smem_capacity // 1024, self.occupancy, _per_cta, _per_cta // 1024,
            units, unit, Sm107MegaMoEMxfp8DgluKernel._UNIT_RING_SF_UNIT_BYTES, pad,
            units - lend, units, lend, lend * unit // 1024,
            u2, self.c_bytes_total // 1024, self.d_bytes_total // 1024,
            _misc, _ring_used, _ring_used / 1024, _per_cta - _ring_used, (_per_cta - _ring_used) / 1024,
        )
        self.unit_ring_units = units
        self.unit_ring_dfc2_units = u2
        self.unit_ring_lend_units = lend
        self.unit_ring_unit_bytes = unit
        self.unit_ring_pad_bytes = pad
        if self.grad_y2_col_quant_mode == "fusion":
            self.grad_y2_col_quant.configure_fused_tail(
                units * unit,
                threads_per_cta=self.threads_per_cta,
                total_ctas=self.token_comm.promised_launchable_sm_count,
                producer_warp_id=self.mma_warp_id,
                consumer_reg_cnt=self.epi_reg_cnt,
                clear_retired_tail=self.clear_grad_y2_stale_tail,
            )
        self.unit_ring_pre_offset = u2 * unit
        self.unit_ring_d_offset = u2 * unit + self.c_bytes_total
        self.num_ab_stage = self.num_a_stage = self.num_b_stage = units
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, units)
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, units)
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 2 * units)
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, units)
        self.scheduler.dfc1_pairs = True

    @staticmethod
    def _build_token_comm(problem_desc: ProblemDesc, impl_desc: ImplDesc, dedup_mode: str):
        """Build the transport; ``auto`` takes rank dedup unless the transport rejects it.

        Rank dedup needs backward routing, a quantized activation, uncapped receive capacity
        and route-word bounds (see ``_MetadataPushRouter``). If that construction fails, the
        dedup-free transport is built; an error that is not dedup specific fails there too.
        """
        def build(mode):
            return TokenCommDeterministic(problem_desc, ImplDesc({**impl_desc, "input_dedup_mode": mode}))

        if dedup_mode != "auto":
            return build(dedup_mode)
        try:
            return build("rank")
        except ValueError:
            return build("off")

    def _smem_misc_budget_bytes(self) -> int:
        """Reserve the token_comm transport + scheduler SMEM on top of the base misc budget."""
        _sched = getattr(self, "_sched_smem_bytes", 0)
        _col_sf = 768 if getattr(self, "sm_specialized_dispatch", False) else 0
        return super()._smem_misc_budget_bytes() + self._token_comm_smem_bytes + _sched + _col_sf + self._SMEM_ALLOC_MARGIN

    def get_aux_output_shapes(self) -> dict:
        """Shapes of the fixed-ABI dFC2 auxiliary outputs.

        Data planes are compact token-major matrices. Column-quantized scale
        planes retain the WGrad 128x4 atom layout.
        """
        data_token_capacity = self.token_comm.worst_case_token_count
        sf_token_capacity = self.token_comm.worst_case_sf_token_count
        column_sf_row_count = sf_token_capacity // self.sf_vec_size
        return {
            "dprob": (self.max_tokens_per_rank, self.num_topk),
            "fc1_recompute": (data_token_capacity, self.intermediate_downproj),
            "fc1_recompute_sf": (round_up(self.intermediate_downproj, 128), column_sf_row_count),
            "fc1_col_output": (data_token_capacity, self.intermediate_gateup),
            "fc1_col_output_sf": (round_up(self.intermediate_gateup, 128), column_sf_row_count),
            "grad_y2": (data_token_capacity, self.hidden),
            "grad_y2_sf": (sf_token_capacity * (self.hidden // self.sf_vec_size),),
        }

    def get_fc1_preact_shape(self) -> Tuple[int, int]:
        """Shape of the externally supplied, pool-indexed gate||up pre-activations."""
        return (self.token_comm.worst_case_token_count, self.intermediate_gateup)

    @cute.jit
    def _validate_fixed_pool_tensor(self, tensor: cute.Tensor, dtype, expected_shape, expected_stride=None) -> None:
        if cutlass.const_expr(tensor.element_type is not dtype):
            raise TypeError("pool-domain tensor has an unexpected element type.")
        if cutlass.const_expr(cute.rank(tensor.layout) != 2):
            raise ValueError("pool-domain tensor must be rank 2.")
        if cutlass.const_expr(
            not isinstance(tensor.shape[0], int)
            or not isinstance(tensor.shape[1], int)
            or tensor.shape[0] != expected_shape[0]
            or tensor.shape[1] != expected_shape[1]
        ):
            raise ValueError(f"pool-domain tensor must have static shape {expected_shape}.")
        stride = (expected_shape[1], 1) if expected_stride is None else expected_stride
        if cutlass.const_expr(tensor.stride[0] != stride[0] or tensor.stride[1] != stride[1]):
            raise ValueError("pool-domain tensor has an unexpected stride.")

    def _build_megamoe_device_workspace(self) -> DeviceWorkspace:
        """Register internal dGLU pools, counters, and token-comm regions."""
        sf_dtype = cutlass.Float8E8M0FNU
        sf_vec_size = self.sf_vec_size
        data_token_capacity = self.token_comm.worst_case_token_count
        sf_token_capacity = self.token_comm.worst_case_sf_token_count
        inter_gateup = self.intermediate_gateup  # grad_y1 width (DOUBLED)

        # grad_y1 SF: row-quant, DOUBLED N columns.
        sf_block_cols_back = round_up(ceil_div(inter_gateup, sf_vec_size), 4)
        counter_slot_count = self.token_comm.max_fc1_ready_slot_count

        dw = DeviceWorkspace()
        # grad_y1 (dfc2 output), consumed as the dfc1 (fc2) GEMM-B.
        dw.register(
            self.fc1_output_region,
            self.ab_dtype,
            (data_token_capacity, inter_gateup),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        dw.register(
            self.fc1_output_sf_region,
            sf_dtype,
            (sf_token_capacity, sf_block_cols_back),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        # cross-phase fc1->fc2 done counter.
        dw.register(
            self.fc1_done_counter_region,
            cutlass.Int32,
            (counter_slot_count,),
            buffer_space="local",
            byte_alignment=16,
            reset="tail_reset",
        )
        # Dynamic load-balance atomic counter (scheduler claims work by atomic-inc).
        # Always registered (cheap 1-int); the base kernel only reads it in
        # atomic_counter mode, but it must be zeroed between back-to-back launches.
        dw.register(
            self.load_balance_counter_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            byte_alignment=16,
            reset="tail_reset",
        )
        # Reserve a slot for the scheduler's atomic work-id counter (persistent-grid
        # dynamic work distribution in atomic_counter mode).
        dw.register(
            self.sched_work_id_region, cutlass.Int32, (4,), buffer_space="local", byte_alignment=16, reset="tail_reset"
        )
        # Local mirror of the shared token_src_metadata (Int64 per pool slot), filled
        # host-side after the launch so the recompute/col-output validation can read it.
        dw.register(
            self.token_src_metadata_local_region,
            cutlass.Int64,
            (data_token_capacity,),
            buffer_space="local",
            byte_alignment=16,
        )
        if self.enable_grad_y2_col_quant:
            dw.register(
                self.grad_y2_sizes_region,
                cutlass.Int32,
                (self.num_experts_per_rank,),
                buffer_space="local",
                byte_alignment=16,
                reset="zero_on_first_allocate" if self.clear_grad_y2_stale_tail else "data",
            )
            if self.clear_grad_y2_stale_tail and self.grad_y2_col_quant_mode == "standalone":
                dw.register(
                    self.grad_y2_previous_sizes_region, cutlass.Int32,
                    (self.num_experts_per_rank,), buffer_space="local",
                    byte_alignment=16, reset="zero_on_first_allocate",
                )
            if self.grad_y2_col_quant_mode == "fusion":
                dw.register(
                    self._grad_y2_col_quant_work_id_region,
                    cutlass.Int32,
                    (1,),
                    buffer_space="local",
                    byte_alignment=16,
                    reset="tail_reset",
                )
        if self.weight_storage_mode == "discrete":
            dw.register(
                self.weight_descriptor_region,
                cutlass.Uint8,
                (discrete_weight_descriptor_workspace_size(self.num_experts_per_rank),),
                buffer_space="local",
                byte_alignment=discrete_weight_descriptor_workspace_alignment(),
            )
        if self.token_back_mode is None:
            dw.register(
                self.combine_row_pool_region,
                cutlass.Uint8,
                (data_token_capacity, self.combine_row_bytes),
                buffer_space="local",
                mem_order=(1, 0),
                byte_alignment=128,
            )
        self.token_comm.register_device_workspace(dw)
        dw.finalize()
        return dw

    @property
    def _local_offsets(self) -> dict:
        """Legacy-name -> byte-offset map for inherited tester pool reads."""
        dw = self._mega_device_workspace
        return {
            "fc1_output": dw.offset(self.fc1_output_region),
            "fc1_output_sf": dw.offset(self.fc1_output_sf_region),
            "fc1_done_counter": dw.offset(self.fc1_done_counter_region),
            # For the legacy dfc2_recompute / dfc2_col_output validation:
            "l1_token_buffer": dw.offset(self.token_comm.fc1_activation_region),
            "token_src_metadata": dw.offset(self.token_src_metadata_local_region),
        }

    @property
    def _shared_metadata_offset(self) -> int:
        """Byte offset of the token_comm shared token_src_metadata (for the host mirror copy)."""
        return self._mega_device_workspace.offset(self.token_comm._router.token_src_metadata_region)

    @property
    def _local_region_by_name(self) -> dict:
        """Legacy-name -> object exposing ``.nbytes`` for the inherited tester's pool reads."""
        dw = self._mega_device_workspace
        name_to_region = {
            "fc1_output": self.fc1_output_region,
            "fc1_output_sf": self.fc1_output_sf_region,
            "fc1_done_counter": self.fc1_done_counter_region,
            "l1_token_buffer": self.token_comm.fc1_activation_region,
            "token_src_metadata": self.token_src_metadata_local_region,
        }
        return {name: SimpleNamespace(nbytes=dw.nbytes(region)) for name, region in name_to_region.items()}

    def get_workspace_sizes(self) -> Tuple[int, int]:
        """Return required (local, shared/symmetric) workspace bytes."""
        return self._mega_device_workspace.local_and_shared_bytes

    @property
    def require_zero_workspace_leading_bytes(self) -> Tuple[int, int]:
        return self._mega_device_workspace.require_zero_workspace_leading_bytes

    # =========================================================================
    # token_comm_hook_* -- filled with next's Router-push TokenCommDeterministic calls.
    # =========================================================================

    def token_comm_extra_smem_storage_class(self) -> type:
        return self.tc_smem_ws.storage_class()

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        return self.token_comm.fc1_ready_counter_pointer(self._mega_device_workspace)

    def sched_ext_fc1_peek_threshold(self) -> int:  # noqa: D401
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
        """Configured transfer warps pull grad_out from peers into the local FC1 pool."""
        self.token_comm.token_in(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())
        if cutlass.const_expr(self.token_comm.token_back_enabled and not self.token_back_standalone):
            self.token_comm.token_back(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())

    @cute.jit
    def token_comm_hook_token_back_warp_body(self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx):
        """Standalone token-back warps (12-15): push grad_x back to source ranks."""
        self.token_comm.token_back(self.tc_smem_ws, token_comm_storage.buffer.data_ptr())

    @cute.jit
    def token_comm_hook_kernel_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        """Cross-rank drain + workspace tail reset, performed by the transfer warps."""
        if cutlass.const_expr(self.enable_grad_y2_col_quant):
            self._snapshot_grad_y2_expert_sizes(tidx)
        cute.arch.sync_threads()
        if (warp_idx >= self.dispatch_warp_id[0]) & (warp_idx <= self.dispatch_warp_id[-1]):
            self.token_comm.reset_tail()
        self.token_comm.remove_device_members()

    @cute.jit
    def token_comm_hook_kernel_tail_fused_y2(
        self,
        token_comm_args,
        token_comm_storage,
        *,
        sA_base_smem,
        grad_y2,
        grad_y2_sf,
        tma_atom_y2_ld,
        tma_tensor_y2_ld,
        tma_atom_y2_st,
        tma_tensor_y2_st,
        tidx,
    ):
        """Post-epilogue 2D-TMA grad_y2 col_quant reusing sA, followed by grid tail reset."""
        dw = self._mega_device_workspace
        post_warp_idx = cute.arch.make_warp_uniform(tidx // Int32(32))
        smem_base = token_comm_storage.buffer.data_ptr()
        owned_sizes = self.tc_smem_ws.tensor(self.token_comm.expert_sizes_smem_region, smem_base)
        cute.arch.sync_threads()
        self.grad_y2_col_quant.run_device_fused_tail(
            smem_base_1024=sA_base_smem,
            owned_sizes=owned_sizes,
            src_sf_base=dw.ptr(self.token_comm.fc1_activation_sf_region).toint(),
            dispatch_done_ptr=dw.ptr(self.token_comm.tail_dispatch_done_region),
            work_counter_ptr=dw.ptr(self._grad_y2_col_quant_work_id_region),
            previous_expert_sizes=dw.tensor(self.grad_y2_sizes_region),
            dst_data=grad_y2,
            dst_sf_u8=grad_y2_sf,
            tma_atom_ld=tma_atom_y2_ld,
            tma_tensor_ld=tma_tensor_y2_ld,
            tma_atom_st=tma_atom_y2_st,
            tma_tensor_st=tma_tensor_y2_st,
            tidx=tidx,
            warp_idx=post_warp_idx,
            lane_idx=self.token_comm._lane_idx,
            linear_cta_idx=self.token_comm._linear_cta_idx,
        )
        cute.arch.sync_threads()
        if (post_warp_idx >= self.dispatch_warp_id[0]) & (post_warp_idx <= self.dispatch_warp_id[-1]):
            self.token_comm.reset_tail()
            if self.token_comm._linear_cta_idx == Int32(0):
                snapshot = dw.tensor(self.grad_y2_sizes_region)
                expert_idx = (
                    self.token_comm._transfer_warp_idx * Int32(32) + self.token_comm._lane_idx
                )
                while expert_idx < Int32(self.num_experts_per_rank):
                    snapshot[expert_idx] = Int32(owned_sizes[expert_idx])
                    expert_idx = expert_idx + Int32(self.token_comm.transfer_thread_count)
        self.token_comm.remove_device_members()

    @cute.jit
    def _snapshot_grad_y2_expert_sizes(self, tidx) -> None:
        """Preserve local expert counts before token_comm tail reset."""
        dw = self._mega_device_workspace
        if self.token_comm._linear_cta_idx == Int32(0):
            sizes = self.token_comm.local_expert_sizes(dw, self.token_comm._local_rank)
            snapshot = dw.tensor(self.grad_y2_sizes_region)
            if cutlass.const_expr(self.clear_grad_y2_stale_tail):
                previous = dw.tensor(self.grad_y2_previous_sizes_region)
            block_dim_x, _, _ = cute.arch.block_dim()
            expert_idx = tidx
            while expert_idx < Int32(self.num_experts_per_rank):
                if cutlass.const_expr(self.clear_grad_y2_stale_tail):
                    previous[expert_idx] = Int32(snapshot[expert_idx])
                snapshot[expert_idx] = Int32(sizes[expert_idx])
                expert_idx = expert_idx + block_dim_x

    # =========================================================================
    # Host launch: Router kernel -> fused MegaMoE backward kernel -> top-k reduction.
    # =========================================================================

    @cute.jit
    def __call__(
        self,
        grad_out: cute.Tensor,  # (max_tokens_per_rank, hidden) fp8
        grad_out_sf: cute.Tensor,  # (max_tokens_per_rank, activation_sf_hidden_padded) E8M0
        topk_idx: cute.Tensor,  # (max_tokens_per_rank, num_topk)
        topk_weights: cute.Tensor,  # (max_tokens_per_rank, num_topk) Float32 (prob)
        fc1_weight,  # Contiguous tensor or device Int64 pointer array
        fc1_weight_sf,
        fc2_weight,  # Contiguous tensor or device Int64 pointer array
        fc2_weight_sf,
        beta: cute.Tensor,  # (experts_per_rank,) Float32
        fc1_preact: cute.Tensor,  # (pool_token_capacity, intermediate_gateup) BFloat16
        output_activation: cute.Tensor,  # (max_tokens_per_rank, hidden) BF16
        overflow_flag: cute.Tensor,  # (1,) Int32, group-wide router overflow bit stored per rank
        dprob: cute.Tensor,  # (max_tokens_per_rank, topk) Float32; symmetric, pre-zeroed
        fc1_recompute: cute.Tensor,  # (pool_token_capacity, inter_downproj)
        fc1_recompute_sf: cute.Tensor,  # (inter_padded, col_sf_rows)
        fc1_col_output: cute.Tensor,  # (pool_token_capacity, gateup)
        fc1_col_output_sf: cute.Tensor,  # (gateup_padded, col_sf_rows)
        grad_y2: cute.Tensor,  # (pool_token_capacity, hidden) token-axis MXFP8
        grad_y2_sf: cute.Tensor,  # flat MN-major E8M0 bytes
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,  # symmetric (NVLink) heap base
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
    ) -> None:
        """Launch the Router, then the fused backward main kernel, then (optionally) the top-k reduce."""

        dw = self._mega_device_workspace
        local_rank = peer_rank_ptr_mapper_host.rank
        aux_shapes = self.get_aux_output_shapes()
        self._validate_fixed_pool_tensor(
            fc1_preact, cutlass.BFloat16, self.get_fc1_preact_shape()
        )
        self._validate_fixed_pool_tensor(
            fc1_recompute, self.ab_dtype, aux_shapes["fc1_recompute"]
        )
        self._validate_fixed_pool_tensor(
            fc1_recompute_sf,
            self.token_comm.activation_sf_dtype,
            aux_shapes["fc1_recompute_sf"],
        )
        self._validate_fixed_pool_tensor(
            fc1_col_output,
            self.ab_dtype,
            aux_shapes["fc1_col_output"],
        )
        self._validate_fixed_pool_tensor(
            fc1_col_output_sf,
            self.token_comm.activation_sf_dtype,
            aux_shapes["fc1_col_output_sf"],
        )
        self._validate_fixed_pool_tensor(
            grad_y2,
            self.ab_dtype,
            aux_shapes["grad_y2"],
            (1, aux_shapes["grad_y2"][0]),
        )
        if cutlass.const_expr(
            grad_y2_sf.element_type is not cutlass.Uint8
            or cute.rank(grad_y2_sf.layout) != 1
            or grad_y2_sf.shape[0] != aux_shapes["grad_y2_sf"][0]
        ):
            raise ValueError("grad_y2_sf must be the fixed-size flat Uint8 carrier.")
        self.token_comm.launch_router(
            topk_indices=topk_idx,
            topk_scores=topk_weights,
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
        fc1_output_sf = dw.tensor(self.fc1_output_sf_region)
        fc1_done_counter = dw.tensor(self.fc1_done_counter_region)
        load_balance_counter = (
            dw.tensor(self.load_balance_counter_region) if self.load_balance_mode == "atomic_counter" else None
        )
        pool_topk_scores = self.token_comm.fc1_topk_scores_tensor(dw)

        pre_reduced = self.token_comm.pre_reduced_activation_tensor(dw)
        pre_reduced_sf = self.token_comm.pre_reduced_activation_sf_tensor(dw)
        combine_row_pool = None
        if cutlass.const_expr(self.token_back_mode is None):
            combine_row_pool = dw.tensor(self.combine_row_pool_region)
            fc2_output = cute.make_tensor(
                cute.recast_ptr(combine_row_pool.iterator, dtype=self.token_comm.combine_format.act_dtype),
                cute.make_layout(
                    (combine_row_pool.shape[0], self.hidden),
                    stride=(self.combine_row_bytes * 8 // int(self.token_comm.combine_format.act_dtype.width), 1),
                ),
            )
        elif cutlass.const_expr(self.token_comm.token_back_push_data):
            # token_back-by-dispatch: the epilogue writes grad_x to the LOCAL fc2_activation
            # pool (same pool token_back reads), in its native (tokens, 1, hidden) shape.
            fc2_output = self.token_comm.fc2_activation_tensor(dw)
        else:
            # epi_warps: the epilogue peer-writes grad_x directly (combine_output = pre_reduced),
            _combine_hidden = pre_reduced.shape[2]
            fc2_output = cute.make_tensor(
                pre_reduced.iterator,
                cute.make_layout(
                    (pre_reduced.shape[0] * pre_reduced.shape[1], _combine_hidden), stride=(_combine_hidden, 1)
                ),
            )

        # dprob is a source-domain combine plane. Add a singleton value mode so
        # the epilogue can reuse Fc2OutputDest's (token, topk, value) resolver.
        dprob_combine = cute.make_tensor(
            dprob.iterator,
            cute.make_layout(
                (dprob.shape[0], dprob.shape[1], 1),
                stride=(dprob.stride[0], dprob.stride[1], 0),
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
            fc1_recompute,
            fc1_recompute_sf,
            fc1_col_output,
            fc1_col_output_sf,
            fc2_weight,
            fc2_weight_sf,
            fc2_output,
            fc1_preact,
            pool_topk_scores,
            beta,
            dprob_combine,
            fc1_done_counter,
            offs=None,
            load_balance_counter=load_balance_counter,
            max_active_clusters=self.launch_cluster_count,
            stream=stream,
            overflow_flag=overflow_flag,
            mega_peer_rank_ptr_mapper=peer_mapper,
            mega_local_rank=local_rank,
            mega_local_workspace=local_workspace,
            mega_shared_workspace=shared_workspace,
            mega_activation=grad_out,
            mega_activation_sf=grad_out_sf,
            mega_pre_reduced_activation=pre_reduced,
            mega_pre_reduced_activation_sf=pre_reduced_sf,
            mega_combine_row_pool=combine_row_pool,
            weight_descriptor_workspace=weight_descriptor_workspace,
            mega_grad_y2=grad_y2 if cutlass.const_expr(self.grad_y2_col_quant_mode == "fusion") else None,
            mega_grad_y2_sf=grad_y2_sf if cutlass.const_expr(self.grad_y2_col_quant_mode == "fusion") else None,
        )

        # Post-kernel top-k reduction: dequant + K-sum into the final output.
        if cutlass.const_expr(self.token_back_mode is not None):
            self._topk_reduce(pre_reduced, pre_reduced_sf, output_activation, None, stream)

        # Export the routed dfc2 input in token-axis MXFP8 form. On SM-specialized
        # dispatch with grad_y2_col_quant_mode="fusion" this runs fused
        # inside the main kernel above; "standalone" launches Mxfp8ColRequant here.
        if cutlass.const_expr(
            self.enable_grad_y2_col_quant and self.grad_y2_col_quant_mode == "standalone"
        ):
            lw = local_workspace
            data_offset = dw.offset(self.token_comm.fc1_activation_region)
            sf_offset = dw.offset(self.token_comm.fc1_activation_sf_region)
            sizes_offset = dw.offset(self.grad_y2_sizes_region)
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
            previous_expert_sizes = None
            if cutlass.const_expr(self.clear_grad_y2_stale_tail):
                previous_expert_sizes = cute.make_tensor(
                    cute.make_ptr(cutlass.Int32, lw.toint() + Int64(dw.offset(self.grad_y2_previous_sizes_region)), AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((self.num_experts_per_rank,)),
                )
            self.grad_y2_col_quant(
                src_data,
                src_sf_u8,
                expert_sizes,
                grad_y2,
                grad_y2_sf,
                stream,
                previous_expert_token_sizes=previous_expert_sizes,
            )
