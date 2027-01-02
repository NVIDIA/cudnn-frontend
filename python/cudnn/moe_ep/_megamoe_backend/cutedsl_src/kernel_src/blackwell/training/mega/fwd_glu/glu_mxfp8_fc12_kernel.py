# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""
Fused fc1+fc2 GLU MXFP8 MegaMoE kernel for SM100.
"""

import dataclasses
from typing import Any, Literal, Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils


from ..helpers.constants import SupportedMmaTileM, SupportedMmaTileN
from ......helpers.iket_compat import iket
from ......api import ImplDesc, KernelClass, ProblemDesc, StaticOrRuntimeIntegerType
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.dsl_helpers import nanosleep, spin_wait
from ......quant_def import CombineFormat, QuantKind
from ......communication.nvlink_domain.token_comm import TokenCommArgs
from .....schedulers.fc12_mapping import BlockPhase
from .....schedulers.base import WorkIdAcquisitionMode
from .....schedulers.fc12_scheduler import (
    BlackwellFusedFc12Scheduler,
    PhaseInterleavedFc12Scheduler,
    minimum_phase_interleave_hint,
    minimum_phase_interleave_ring_token_blocks,
)
from .glu_mxfp8_fc12_epilogue import Fc1CTMAStages, GluMxfp8Epilogue
from .glu_mxfp8_fc12_extension import GluMxFp8Fc12SchedExtension
from ......helpers.discrete_weight import (
    WeightStorageMode,
    discrete_weight_descriptor_workspace_alignment,
    discrete_weight_descriptor_workspace_size,
    initialize_discrete_weight_descriptors,
)


@dataclasses.dataclass(frozen=True)
class _EpilogueCommView:
    """The exact fields the GLU epilogue reads for cross-rank FC2 routing.

    Built inside the device kernel (so it carries no MLIR-marshaled scalars -- its fields
    are already-traced device views) and passed to ``epilogue.run(token_comm_args=...)`` on
    the MegaMoE path. Bridges next's Router-push component (``token_src_metadata`` /
    ``fc2_done_counter`` come from ``TokenComm`` accessors; ``combine_output`` is the symmetric
    ``pre_reduced_activation``) to the epilogue's ``Fc2OutputDest`` peer-store expectations.
    """

    token_src_metadata: Any
    combine_output: Any
    peer_rank_ptr_mapper: Any
    fc2_output_sf: Any = None
    fc2_done_counter: Any = None
    fc2_output_workspace: Any = None


# =============================================================================
# Sm100Mxfp8GluFc12Kernel
# =============================================================================

# L2 TMA cache policy descriptors (PTX 8.0+ / Hopper+ / Blackwell):
# EVICT_LAST encourages L2 retention for expert weights reused across M token tiles.
_TMA_L2_EVICT_LAST = 0x14F0000000000000


class Sm100Mxfp8GluFc12Kernel:

    # SMEM budget for all "non-problem-tensor" buffers (mbarriers, sched
    # work-tile buffer, TMEM allocator state).  Reserved at host side in
    # ``_compute_stages``.  Bump if ``SharedStorage`` over-allocates SMEM.
    _SmemMiscBudget = 1024

    # Supported (ab_dtype, sf_vec_size) pairings.
    # MXFP8 → Float8E4M3FN / Float8E5M2 + sf_vec_size=32  (FP8-E8M0 scales, MmaMXF8Op)
    VALID_AB_DTYPE_SF_SIZE: dict = {
        32: (cutlass.Float8E4M3FN, cutlass.Float8E5M2,),
    }

    # Interleave granularity for gate and up in SwiGLU / GeGlu
    GateUpInterleave: int = 32

    def __init__(
        self,
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        use_2cta_instrs: bool,
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        load_balance_mode: Literal["static", "atomic_counter"] = "static",
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        force_static_sched: bool = True,
        clc_bundle_size: Optional[int] = None,
        num_sched_stages: Optional[int] = None,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        sf_vec_size: int = 32,
        ab_dtype: Type[cutlass.Numeric] = cutlass.Float4E2M1FN,
        fc2_in_kernel_topk_reduce: bool = False,
        token_back_by_dispatch: bool = False,
        epi_flag_batch: Tuple[int, int] = (1, 1),
        gate_up_clamp: Optional[float] = None,
        apply_topk_in_fc1: bool = False,
        generate_c: bool = False,
        use_stg_fc1: bool = False,
        act_func: str = "swiglu",
        combine_format: Optional[Any] = None,
        fc2_use_bulk: bool = False,
        fc2_tma_stages: Optional[int] = None,
        fc2_bulk_ring: int = 1,
        fc2_row_skew_bytes: int = 0,
        weight_storage_mode: WeightStorageMode = "contiguous",
        use_stg_fc1_c: bool = False,
        gate_up_interleaved: bool = True,
        allow_extended_geometry: bool = False,
        weight_dtype: Optional[Type[cutlass.Numeric]] = None,
        schedule_mode: Literal["grouped", "phase_interleave"] = "grouped",
        phase_interleave_prologue_tiles: Optional[int] = None,
        phase_interleave_defer_consumers_until_full: bool = False,
        phase_interleave_fuse_ready_probe_and_producer_claim: bool = False,
        fc2_m_group: int = 1,
        epi_reg_cnt: Optional[int] = None,
        task_reg_cnt: int = 72,
        ring_slots: int = 0,
        fc1_only: bool = False,
        bf16_swiglu_io: bool = False,
    ) -> None:
        # Non-interleaved fc1 weight: rows [0, I) are gate and rows [I, 2I) are up.
        if not gate_up_interleaved and (
            static_expert_shape is None or static_expert_shape[1] % mma_tiler_mnk[1] != 0
        ):
            raise ValueError(
                "gate_up_interleaved=False requires static_expert_shape with "
                f"intermediate_gateup a multiple of {mma_tiler_mnk[1]}; got {static_expert_shape!r}."
            )
        self.gate_up_interleaved = gate_up_interleaved
        # Discrete TensorMaps, bulk stores, and top-k reduction use the shared
        # training ABI.  Keep the SM100 MMA/overlapping-accumulator geometry;
        # those memory and communication choices do not change its TMEM plan.
        native_tile = mma_tiler_mnk == (256, 256, 128) and cluster_shape_mnk == (2, 1, 1)
        extended_tile = (allow_extended_geometry and mma_tiler_mnk[:2] in ((256, 128), (256, 256))
                         and mma_tiler_mnk[2] in (128, 256) and cluster_shape_mnk in ((2, 1, 1), (2, 2, 1)))
        single_cta_tile = (allow_extended_geometry and not use_2cta_instrs
                           and mma_tiler_mnk in ((128, 128, 128), (128, 256, 128))
                           and cluster_shape_mnk == (1, 1, 1))
        if not (native_tile or extended_tile or single_cta_tile):
            raise NotImplementedError(
                f"Unsupported Blackwell training tile {mma_tiler_mnk} and cluster {cluster_shape_mnk}."
            )
        if not force_static_sched:
            raise NotImplementedError(
                "v1 only implements force_static_sched=True (lean 7-warp). "
                "Dynamic CLC (force_static_sched=False) is future work."
            )

        # Validate (ab_dtype, sf_vec_size) pairing.
        if sf_vec_size in self.VALID_AB_DTYPE_SF_SIZE:
            valid_ab = self.VALID_AB_DTYPE_SF_SIZE[sf_vec_size]
            if ab_dtype not in valid_ab:
                raise ValueError(
                    f"ab_dtype={ab_dtype.__name__} is not valid for "
                    f"sf_vec_size={sf_vec_size}. "
                    f"Expected one of: {[t.__name__ for t in valid_ab]}."
                )
        else:
            valid_sf_vec_sizes = tuple(self.VALID_AB_DTYPE_SF_SIZE)
            raise NotImplementedError(
                f"sf_vec_size must be one of {valid_sf_vec_sizes} (MXFP8); got {sf_vec_size}."
            )


        if load_balance_mode not in ("static", "atomic_counter"):
            raise ValueError(
                f"load_balance_mode must be 'static' or 'atomic_counter'; "
                f"got {load_balance_mode!r}."
            )
        if schedule_mode not in ("grouped", "phase_interleave"):
            raise ValueError(
                f"schedule_mode must be 'grouped' or 'phase_interleave'; got {schedule_mode!r}."
            )
        if schedule_mode == "phase_interleave" and load_balance_mode != "atomic_counter":
            raise ValueError(
                "phase_interleave requires load_balance_mode='atomic_counter'."
            )
        if schedule_mode != "phase_interleave" and (
            phase_interleave_prologue_tiles is not None
            or phase_interleave_defer_consumers_until_full
            or phase_interleave_fuse_ready_probe_and_producer_claim
            or fc2_m_group != 1
        ):
            raise ValueError(
                "phase_interleave options and fc2_m_group != 1 require schedule_mode='phase_interleave'."
            )
        if phase_interleave_fuse_ready_probe_and_producer_claim and not phase_interleave_defer_consumers_until_full:
            raise ValueError(
                "phase_interleave_fuse_ready_probe_and_producer_claim requires phase_interleave_defer_consumers_until_full=True."
            )
        if fc2_m_group not in (1, 16) or type(fc2_m_group) is not int:
            raise ValueError(f"fc2_m_group must be 1 or 16, got {fc2_m_group!r}.")
        if epi_reg_cnt is not None:
            for _rname, _rval in (("epi_reg_cnt", epi_reg_cnt), ("task_reg_cnt", task_reg_cnt)):
                if isinstance(_rval, bool) or not isinstance(_rval, int) or _rval < 24 or _rval > 256 or _rval % 8 != 0:
                    raise ValueError(f"{_rname} must be a multiple of 8 in [24, 256], got {_rval!r}.")
        if weight_storage_mode not in ("contiguous", "discrete"):
            raise ValueError(
                "weight_storage_mode must be 'contiguous' or 'discrete'; "
                f"got {weight_storage_mode!r}."
            )
        if weight_storage_mode == "discrete" and static_expert_shape is None:
            raise ValueError(
                "Discrete weights require static_expert_shape so descriptor "
                "shapes can be constructed without contiguous weight tensors."
            )
        if act_func not in ("swiglu", "geglu"):
            raise ValueError(
                f"act_func must be 'swiglu' or 'geglu'; got {act_func!r}."
            )
        if act_func != "swiglu":
            raise NotImplementedError(
                f"act_func={act_func!r} is not yet implemented; only "
                "'swiglu' is currently supported (geglu support is planned)."
            )

        # Each CTA owns 128 token rows in either MMA group.
        m, n, _k = mma_tiler_mnk
        if m != (256 if use_2cta_instrs else 128) or n not in (128, 256):
            raise ValueError(
                "Sm100Mxfp8GluFc12Kernel only supports mma_tiler (M, N) = "
                "(128, 128/256) for one CTA or (256, 128/256) for two CTAs; "
                f"got mma_tiler_mnk={mma_tiler_mnk}, use_2cta_instrs={use_2cta_instrs}."
            )

        # Store ab_dtype (activation dtype) and weight_dtype so workspace-size
        # and mixed-width W4A8 helpers can use them without tensors.
        resolved_weight_dtype = ab_dtype if weight_dtype is None else weight_dtype
        if resolved_weight_dtype is cutlass.Float4E2M1FN:
            if ab_dtype is not cutlass.Float8E4M3FN or sf_vec_size != 32:
                raise ValueError(
                    "W4A8 (Float4E2M1FN weight) requires ab_dtype=Float8E4M3FN and sf_vec_size=32; "
                    f"got ab_dtype={ab_dtype.__name__}, sf_vec_size={sf_vec_size}."
                )
        elif resolved_weight_dtype is not ab_dtype:
            raise ValueError(
                f"Unsupported (ab_dtype={ab_dtype.__name__}, weight_dtype={resolved_weight_dtype.__name__}) pairing."
            )
        self.ab_dtype = ab_dtype
        self.weight_dtype = resolved_weight_dtype
        self.is_w4a8 = self.weight_dtype is cutlass.Float4E2M1FN
        # Blackwell mixed-width mxf8f6f4 consumes E2M1 weights unpacked into an 8-bit SMEM container via U4_UNPACK_U8 TMA.
        self.b_smem_dtype = cutlass.Int8 if self.is_w4a8 else self.weight_dtype
        self.b_tma_internal = cutlass.Int8 if self.is_w4a8 else None
        self.c_dtype = cutlass.BFloat16
        self.act_func = act_func
        self.bf16_swiglu_io = bf16_swiglu_io
        self.combine_format = combine_format

        self.fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self.token_back_by_dispatch = token_back_by_dispatch
        self.epi_flag_batch = epi_flag_batch
        self.apply_topk_in_fc1 = apply_topk_in_fc1
        self.generate_c = generate_c
        self.use_stg_fc1 = use_stg_fc1
        if use_stg_fc1_c and not (use_stg_fc1 and generate_c):
            raise ValueError("use_stg_fc1_c requires use_stg_fc1=True and generate_c=True.")
        self.use_stg_fc1_c = use_stg_fc1_c
        self.fc2_use_bulk = fc2_use_bulk
        self.weight_storage_mode = weight_storage_mode
        self.fc2_bulk_ring = fc2_bulk_ring
        self.fc2_row_skew_bytes = fc2_row_skew_bytes
        self.ab_direct_wait = False
        self.rotate_scale_tmem = False
        self.cache_weight_last = False
        self.cache_activation_first = False
        self.dedicated_scale_warp = False
        self.fc1_prefix_tiles = 0
        self.epilogue_registers = 0
        self.separate_scale_barrier = False
        self.early_weight_scale = False
        self.mma_k_unroll = 1
        self.evict_saved_gate_up = False
        self.warp_output_tma = False
        self.compact_output_tma = False
        self.warp_gate_tma = False
        self.fc1_unroll = False
        self.fc2_prefetch_peer = False
        self.fc2_wait_at_reuse = False
        self.fc2_unroll = 1
        self.defer_fc2_remote = False
        self.fc1_c_stages = Fc1CTMAStages
        self._fc2_tma_stages_arg = fc2_tma_stages
        self.fc2_tma_stages = fc2_tma_stages if fc2_tma_stages is not None else 0
        self.gate_up_clamp = (
            abs(gate_up_clamp) if gate_up_clamp is not None else None
        )

        self.acc_dtype = acc_dtype
        self.mma_tiler_mnk = mma_tiler_mnk
        self.cluster_shape_mn = (cluster_shape_mnk[0], cluster_shape_mnk[1])
        self.use_2cta_instrs = use_2cta_instrs
        self.force_static_sched = force_static_sched
        self.static_expert_shape = static_expert_shape
        self.clc_bundle_size = clc_bundle_size
        self.num_sched_stages = num_sched_stages

        # Fused fc12 sched-side knobs
        self.group_hint = group_hint
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.load_balance_mode = load_balance_mode
        self.schedule_mode = schedule_mode
        self.phase_interleave_prologue_tiles = phase_interleave_prologue_tiles
        self.phase_interleave_defer_consumers_until_full = phase_interleave_defer_consumers_until_full
        self.phase_interleave_fuse_ready_probe_and_producer_claim = (
            phase_interleave_fuse_ready_probe_and_producer_claim
        )
        self.fc1_only = fc1_only
        if fc1_only and schedule_mode != "phase_interleave":
            raise ValueError("fc1_only requires schedule_mode='phase_interleave'")
        self.ring_slots = ring_slots
        if ring_slots and (
            schedule_mode != "phase_interleave"
            or (phase_interleave_defer_consumers_until_full and not phase_interleave_fuse_ready_probe_and_producer_claim)
            or (fc2_m_group != 1 and not phase_interleave_defer_consumers_until_full)
            or not use_2cta_instrs or tuple(cluster_shape_mnk[:2]) != (2, 1)
            or mma_tiler_mnk[0] % 128 or not use_stg_fc1
        ):
            raise ValueError("FC1 ring requires ordered or ring-bounded phase interleave, direct stores and one two-CTA cluster per token tile")
        self.fc2_m_group = fc2_m_group
        self.epi_reg_cnt = epi_reg_cnt
        self.task_reg_cnt = task_reg_cnt

        self.sf_vec_size = sf_vec_size
        self.arch = "sm_100"

        self._validate_mma_tiler_and_cluster_shape()
        self.mma_tiler = mma_tiler_mnk

        self.cta_group = (
            tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE
        )

        # Warp specialization (lean 8-warp / 256 thread)
        self.occupancy = 1
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_a_warp_id = 5
        self.tma_b_warp_id = 6
        self.sched_warp_id = 7
        self.threads_per_cta = 32 * len(
            (
                self.mma_warp_id,
                self.tma_a_warp_id,
                self.tma_b_warp_id,
                self.sched_warp_id,
                *self.epilogue_warp_id,
            )
        )

        # NamedBarrier IDs.
        #
        # Per-subtile rotated-leader scheme lives inside the epilogue; this
        # kernel only owns the four reserved IDs and forwards
        # them via ``self.epilog_sync_bar_id`` to the epilogue ctor.
        # IDs 8 and 9 are reserved for MXFP8 warp-pair absmax exchange.
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.epi_subtile_bar_ids = (4, 5, 6, 7)

        self.enable_token_comm: bool = False
        self.dispatch_warp_id: Optional[Tuple[int, ...]] = None
        self.token_back_warp_id: Optional[Tuple[int, int, int, int]] = None
        self.token_back_standalone: bool = False

        self.smem_capacity = utils.get_smem_capacity_in_bytes()
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(
            self.arch
        )

    def _validate_mma_tiler_and_cluster_shape(self) -> None:
        """Validate user-provided geometry against v1 fused-fc12 constraints.

        ``mma_tiler_n`` is restricted to {128, 256}.  Short-N is handled by
        the swap-AB scheduler via subtile-level early-exit.
        """
        m, n, k = self.mma_tiler_mnk
        cm, cn = self.cluster_shape_mn

        if m not in SupportedMmaTileM:
            raise ValueError(
                f"mma_tiler M ({m}) must be one of {SupportedMmaTileM}"
            )

        per_cta_m = m // (2 if self.use_2cta_instrs else 1)
        if per_cta_m != 128:
            raise ValueError(
                f"per-CTA mma_tiler M must be 128, got {per_cta_m} "
                f"(mma_tiler_m={m}, use_2cta_instrs={self.use_2cta_instrs})"
            )

        if n not in SupportedMmaTileN:
            raise ValueError(
                f"mma_tiler N ({n}) must be one of {SupportedMmaTileN} in fused fc12 "
                f"(N=64 SFB special case is dropped; swap-AB sched handles short-N "
                f"via subtile early-exit)."
            )

        sf_k_granularity = self.sf_vec_size * 4
        if k % sf_k_granularity != 0:
            raise ValueError(
                f"mma_tiler K ({k}) must be a multiple of "
                f"sf_vec_size * 4 = {sf_k_granularity}"
            )

        if cm % (2 if self.use_2cta_instrs else 1) != 0:
            raise ValueError(
                f"cluster_shape M ({cm}) must be even when use_2cta_instrs=True"
            )

        is_pow2 = lambda x: x > 0 and (x & (x - 1)) == 0
        if cm * cn > 16 or not is_pow2(cm) or not is_pow2(cn) or cm > 4 or cn > 4:
            raise ValueError(
                f"Invalid cluster_shape ({cm}, {cn}): each dim must be "
                f"a power of 2 and <= 4, product must be <= 16"
            )

        if cn > 2:
            raise NotImplementedError(
                f"cluster_n={cn} is not supported yet (deadlocks in the "
                f"mainloop, likely the 4-way scale-factor multicast).  "
                f"cluster_n in {{1, 2}} is supported and verified."
            )

        if cm > 2:
            raise NotImplementedError(
                f"cluster_m={cm} is not supported yet (residual fc1->fc2 race "
                f"gives ~3-4% mismatch).  cluster_m in {{1, 2}} is supported "
                f"and verified."
            )

        if cn > 1 and self.static_expert_shape is not None:
            cta_tile_n = n  # N is not split across the 2-CTA (M) pair
            cluster_tile_n = cta_tile_n * cn
            _experts, intermediate_gateup, hidden = self.static_expert_shape
            if intermediate_gateup % cluster_tile_n != 0:
                raise ValueError(
                    f"cluster_n={cn}: fc1 intermediate_gateup "
                    f"({intermediate_gateup}) must be a multiple of "
                    f"cta_tile_n * cluster_n (= {cta_tile_n} * {cn} = "
                    f"{cluster_tile_n}) to avoid ragged N-peers.  Ragged-N "
                    f"(per-peer N-store predication) is not yet supported."
                )
            if hidden % cluster_tile_n != 0:
                raise ValueError(
                    f"cluster_n={cn}: fc2 hidden ({hidden}) must be a multiple "
                    f"of cta_tile_n * cluster_n (= {cta_tile_n} * {cn} = "
                    f"{cluster_tile_n}) to avoid ragged N-peers.  Ragged-N "
                    f"(per-peer N-store predication) is not yet supported."
                )

    def _create_tiled_mmas(self) -> Tuple[cute.TiledMma, cute.TiledMma]:
        common = (
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
        )
        # SM100 retains its block-scaled MMA instruction and SF TMEM copies.
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            *common, self.cta_group, self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            *common, tcgen05.CtaGroup.ONE, self.mma_inst_shape_mn_sfb,
        )
        return tiled_mma, tiled_mma_sfb

    def _build_scheduler(
        self, *, expert_cnt, intermediate_gateup, hidden_dim, launch_cluster_count
    ) -> None:
        """Construct FC12 scheduler and its SMEM/device workspaces."""
        work_id_mode = "grid_stride" if self.load_balance_mode == "static" else "atomic_counter"
        # Consumer group = every warp that calls ``consume_work`` (tma_a, tma_b, mma, epilogue).
        num_scheduler_consumer_threads = 32 * (len(self.epilogue_warp_id) + 3)
        if self.static_expert_shape is not None:
            expert_cnt, intermediate_gateup, hidden_dim = self.static_expert_shape
        problem_desc = ProblemDesc(
            {
                "expert_count": expert_cnt,
                "intermediate_gateup_size": intermediate_gateup,
                "hidden_size": hidden_dim,
            }
        )
        impl_desc_dict = {
            "num_scheduler_consumer_threads": num_scheduler_consumer_threads,
            "mma_tiler_mnk": self.mma_tiler,
            "cluster_shape_mn": self.cluster_shape_mn,
            "use_2cta_instrs": self.use_2cta_instrs,
            "hint": self.group_hint,
            "token_padding_block": self.token_padding_block,
            "sf_padding_block": self.sf_padding_block,
            "work_id_mode": work_id_mode,
            "is_swap_ab": False,
            "launch_cluster_count": launch_cluster_count,
        }
        if self.fc2_m_group != 1:
            impl_desc_dict["dfc1_m_group"] = self.fc2_m_group
        scheduler_type = BlackwellFusedFc12Scheduler
        if getattr(self, "schedule_mode", "grouped") == "phase_interleave":
            cluster_tile_n = self.mma_tiler[1] * self.cluster_shape_mn[1]
            blocks_fc1 = (intermediate_gateup + cluster_tile_n - 1) // cluster_tile_n
            blocks_fc2 = (hidden_dim + cluster_tile_n - 1) // cluster_tile_n
            minimum_prologue = minimum_phase_interleave_hint(
                blocks_fc1=blocks_fc1,
                blocks_fc2=blocks_fc2,
                launch_cluster_cnt_merge_as_preferred=launch_cluster_count,
            )
            prologue = self.phase_interleave_prologue_tiles
            if prologue is None:
                prologue = minimum_prologue
            elif prologue < minimum_prologue and not (
                prologue == 0 and self.phase_interleave_defer_consumers_until_full
            ):
                raise ValueError(
                    "phase_interleave_prologue_tiles is too small for the launch: "
                    f"got {prologue}, minimum is {minimum_prologue}."
                )
            if self.ring_slots:
                min_ring = minimum_phase_interleave_ring_token_blocks(
                    blocks_fc1=blocks_fc1, blocks_fc2=blocks_fc2,
                    launch_cluster_cnt_merge_as_preferred=launch_cluster_count, hint=prologue,
                    fc2_m_group=self.fc2_m_group,
                )
                if self.ring_slots < min_ring:
                    raise ValueError("FC1 ring cannot accommodate the scheduler producer lead")
            self.resolved_phase_interleave_prologue_tiles = prologue
            impl_desc_dict.update(
                hint=prologue,
                defer_consumer_until_full_ready=self.phase_interleave_defer_consumers_until_full,
                fuse_ready_probe_and_linear1_claim=self.phase_interleave_fuse_ready_probe_and_producer_claim,
                ring_slots=self.ring_slots,
            )
            scheduler_type = PhaseInterleavedFc12Scheduler
        self.scheduler = scheduler_type(problem_desc, ImplDesc(impl_desc_dict))
        self.scheduler.raster_group_n = getattr(self, "raster_group_n", 0)
        if getattr(self, "expert_splits", 1) != 1:
            self.scheduler.expert_split_factor = self.expert_splits
            self.scheduler.expert_split_chunk_tokens = -1

        sched_smem_ws = SmemWorkspace()
        self.scheduler.register_smem_regions(sched_smem_ws)
        sched_smem_ws.finalize(max_bytes=self.smem_capacity)
        self.sched_smem_ws = sched_smem_ws

        sched_device_ws = DeviceWorkspace()
        self.scheduler.register_device_workspace(sched_device_ws)
        sched_device_ws.finalize()
        self.sched_device_ws = sched_device_ws

    def _setup_attributes(self) -> None:
        """Set up MMA / cluster / tile shapes, SMEM layouts, stage counts.

        The fc12 path shares ``mma_tiler_mnk`` and SMEM layouts across phases.
        """
        if self.enable_token_comm:
            if self.dispatch_warp_id is None:
                self.dispatch_warp_id = (8, 9, 10, 11)
            num_token_back_warps = (
                len(self.token_back_warp_id) if self.token_back_standalone else 0
            )
            self.threads_per_cta = 32 * (
                len(self.epilogue_warp_id)
                + 1  # mma
                + 1  # tma_a
                + 1  # tma_b
                + 1  # sched
                + len(self.dispatch_warp_id)
                + num_token_back_warps
                + getattr(self, "column_warps", 0)
            )
        if self.epi_reg_cnt is not None:
            num_warpgroups = self.threads_per_cta // 128
            total_regs = (self.epi_reg_cnt + (num_warpgroups - 1) * self.task_reg_cnt) * 128
            if total_regs > 65536:
                raise ValueError(
                    f"Warpgroup register budget exceeds SM limit (65536): "
                    f"epi_reg_cnt={self.epi_reg_cnt}, task_reg_cnt={self.task_reg_cnt}, "
                    f"warpgroups={num_warpgroups} (total={total_regs})."
                )

        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )

        tiled_mma, tiled_mma_sfb = self._create_tiled_mmas()

        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        assert self.mma_tiler[2] % mma_inst_shape_k == 0, (
            f"mma_tiler K ({self.mma_tiler[2]}) must be a multiple of "
            f"MMA instruction K ({mma_inst_shape_k})"
        )

        # SFB-specific tiler: rounded-up MN; same K as main tiler.
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )

        # Multicast CTA counts
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        # Epilogue owns all epi-side decisions (acc stages, subtile dispatch,
        # TMA commit/drain, and piggyback red.add).
        _epi_common = dict(
            bf16_swiglu_io=self.bf16_swiglu_io,
            mma_tiler_mnk=self.mma_tiler,
            cluster_shape_mn=self.cluster_shape_mn,
            use_2cta_instrs=self.use_2cta_instrs,
            sf_vec_size=self.sf_vec_size,
            fc1_output_dtype=self.fc1_output_dtype,
            fc1_output_layout=self.fc1_output_layout,
            acc_dtype=self.acc_dtype,
            epilog_sync_bar_id=self.epilog_sync_bar_id,
            epilogue_warp_ids=self.epilogue_warp_id,
            static_expert_shape=self.static_expert_shape,
            fc2_in_kernel_topk_reduce=self.fc2_in_kernel_topk_reduce,
            token_back_by_dispatch=self.token_back_by_dispatch,
            epi_flag_batch=self.epi_flag_batch,
            glu_clamp=self.gate_up_clamp,
            activation_variant=getattr(self, "activation_variant", None),
            batch_invariant=getattr(self, "batch_invariant", False),
            apply_topk_in_fc1=self.apply_topk_in_fc1,
            generate_c=self.generate_c,
            use_stg_fc1=self.use_stg_fc1,
            use_stg_fc1_c=self.use_stg_fc1_c,
            gate_up_interleaved=self.gate_up_interleaved,
            combine_format=getattr(self, "combine_format", None),
            act_func=self.act_func,
            fc2_use_bulk=self.fc2_use_bulk,
            fc2_tma_stages=self._fc2_tma_stages_arg,
            fc2_bulk_ring=self.fc2_bulk_ring,
            fc2_row_skew_bytes=self.fc2_row_skew_bytes,
            fc1_immediate_publish=self.phase_interleave_defer_consumers_until_full or bool(self.ring_slots),
            ring_enabled=bool(self.ring_slots),
            fc1_only=self.fc1_only,
            enable_token_comm=self.enable_token_comm,
        )
        self.epilogue = GluMxfp8Epilogue(**_epi_common)

        if self.num_sched_stages is None:
            self.num_sched_stages = 2

        self.epilogue.evict_saved_gate_up = self.evict_saved_gate_up
        self.epilogue.warp_output_tma = self.warp_output_tma
        self.epilogue.compact_output_tma = self.compact_output_tma
        self.epilogue.warp_gate_tma = self.warp_gate_tma
        self.epilogue.fc1_unroll = self.fc1_unroll
        self.epilogue.fc2_prefetch_peer = self.fc2_prefetch_peer
        self.epilogue.fc2_wait_at_reuse = self.fc2_wait_at_reuse
        self.epilogue.fc2_unroll = self.fc2_unroll
        self.epilogue.defer_fc2_remote = self.defer_fc2_remote
        if self.compact_output_tma:
            if self.use_stg_fc1 or self.epilogue.subtile_cnt != 4:
                raise ValueError("Compact FC1 output requires a 256-column FC1 tile and TMA output.")
            self.epilogue._epi_tile = (32, 64)
        if self.warp_gate_tma:
            if self.use_stg_fc1_c:
                raise ValueError("Warp gate TMA requires the raw-context TMA store path.")
            self.epilogue._epi_tile_c = (32, self.epilogue.epi_tile_c[1])
        self.epilogue.fc1_c_stages = self.fc1_c_stages
        self.epilogue.async_ready = getattr(self, "async_ready", (False, False))
        self.epilogue.fc1_column_redux = getattr(self, "fc1_column_redux", False)
        self.epilogue.post_act_token_padding = getattr(self, "token_padding_block", 128)
        # Each epilogue warp stores one token slice, irrespective of the N tile.
        self.num_d_stage = len(self.epilogue_warp_id)
        # Direct FC1 stores bypass this staging buffer. Reclaim its SMEM for
        # the A/B pipeline. Raw gate/up has its own selectable store path.
        d_bytes_total = (
            0 if self.use_stg_fc1
            else self.epilogue.bytes_per_stage * self.num_d_stage
        )
        # Raw gate+up SMEM (BF16, ping-pong) — only when generate_c=True.
        c_bytes_total = 0
        if self.generate_c and not self.use_stg_fc1_c:
            self.num_c_raw_stage = self.fc1_c_stages
            c_bytes_total += self.epilogue.c_bytes_per_stage * self.num_c_raw_stage
        else:
            self.num_c_raw_stage = 0

        # FC2 TMASTG staging SMEM
        fc2_tma_bytes_total = (
            self.epilogue.fc2_tma_staging_bytes + self.epilogue.fc2_reduce_staging_bytes
        )
        self.share_epi_staging = getattr(self, "fc2_share_epilogue_smem", False)
        self.fc1_d_bytes = d_bytes_total
        self.epi_storage_bytes = c_bytes_total + d_bytes_total + fc2_tma_bytes_total
        if self.share_epi_staging:
            if not self.epilogue._bf16_bulk_combine:
                raise ValueError("Sharing FC1/FC2 staging is enabled for BF16 bulk combine only.")
            self.epi_storage_bytes = max(c_bytes_total + d_bytes_total, fc2_tma_bytes_total)

        (
            self.num_acc_stage,
            self.num_a_stage,
            self.num_b_stage,
            self.num_sched_stages,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_smem_dtype,
            self.sf_dtype,
            self.sf_vec_size,
            self.epi_storage_bytes,
            self.smem_capacity,
            self.occupancy,
            self.num_sched_stages,
        )

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_a_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_smem_dtype,
            self.num_b_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_a_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_b_stage,
        )
        self.d_smem_layout_staged = self.epilogue.staged_smem_layout(
            self.num_d_stage,
        )
        # Raw gate+up SMEM layout (only meaningful when generate_c=True; pass as
        # dummy to kernel when False).
        if self.generate_c and not self.use_stg_fc1_c:
            self.c_smem_layout_staged = self.epilogue.staged_c_smem_layout(
                self.num_c_raw_stage
            )
        else:
            self.c_smem_layout_staged = None

        # Read epilogue's accumulator and scale-factor sizing decisions.
        self.num_acc_pipeline_stages = self.epilogue.num_acc_pipeline_stages
        self.num_acc_stage = self.epilogue.num_acc_stage
        self.num_sfa_tmem_cols = self.epilogue.num_sfa_tmem_cols
        self.num_sfb_tmem_cols = self.epilogue.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.epilogue.num_accumulator_tmem_cols
        self.overlapping_accum = self.epilogue.overlapping_accum
        self.num_sf_tmem_cols = self.epilogue.num_sf_tmem_cols
        if self.rotate_scale_tmem and 2 * (self.num_sfa_tmem_cols + self.num_sfb_tmem_cols) > self.num_sf_tmem_cols:
            raise ValueError("Two scale slots exceed the TMEM space reserved by this epilogue.")

        # TMA load bytes per stage (A + B + SFA + SFB).
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        self.atom_thr_size = atom_thr_size  # store as Python int for use in @cute.kernel
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_a_bytes = (a_copy_size + sfa_copy_size) * atom_thr_size
        self.num_tma_load_b_bytes = (b_copy_size + sfb_copy_size) * atom_thr_size
        if self.separate_scale_barrier:
            if self.cluster_shape_mn != (2, 1) or self.num_a_stage != self.num_b_stage:
                raise ValueError("Separate scale readiness requires matching rings and a 2x1 cluster.")
            self.num_tma_load_a_bytes = (a_copy_size + b_copy_size) * atom_thr_size
            self.num_tma_load_b_bytes = (sfa_copy_size + sfb_copy_size) * atom_thr_size

    def _smem_misc_budget_bytes(self) -> int:
        """Per-CTA SMEM reserved outside the ABC-stage pipeline."""
        return self._SmemMiscBudget

    def _compute_stages(
        self,
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        c_bytes_total: int,
        smem_capacity: int,
        occupancy: int,
        num_sched_stages: int,
    ) -> Tuple[int, int, int, int]:
        """Compute stage counts for ACC, AB+SF, and scheduler."""
        num_acc_stage = 2

        a_smem_layout_staged_one = sm100_utils.make_smem_layout_a(
            tiled_mma, mma_tiler_mnk, a_dtype, 1,
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma, mma_tiler_mnk, b_dtype, 1,
        )
        sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, mma_tiler_mnk, sf_vec_size, 1,
        )
        sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, mma_tiler_mnk, sf_vec_size, 1,
        )

        ab_bytes_per_stage = (
            cute.size_in_bytes(a_dtype, a_smem_layout_staged_one)
            + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        )
        b_bytes_per_stage = (
            cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        )

        fixed_overhead = (
            self._smem_misc_budget_bytes() + c_bytes_total
        )

        if getattr(self, "retired_gemm_io", "warp") in ("warp_prefetch", "warp_prefetch_epi"):
            fixed_overhead += 128  # Retirement mbarrier and alignment to the next allocation.

        num_ab_stage = (
            smem_capacity // occupancy - fixed_overhead
        ) // ab_bytes_per_stage
        if num_ab_stage < 1:
            raise ValueError(
                "Insufficient SM100 shared memory for one A/B pipeline stage: "
                f"fixed_bytes={fixed_overhead}, "
                f"ab_bytes_per_stage={ab_bytes_per_stage}, "
                f"bytes_per_cta={smem_capacity // occupancy}. "
                "Reduce FC2 staging or the enabled auxiliary outputs."
            )
        num_a_stage = num_ab_stage
        num_b_stage = num_ab_stage

        smem_per_cta = smem_capacity // occupancy
        unused_smem = smem_per_cta - fixed_overhead - num_ab_stage * ab_bytes_per_stage
        if unused_smem > b_bytes_per_stage and not self.separate_scale_barrier:
            num_b_stage = num_b_stage + 1
            unused_smem = unused_smem - b_bytes_per_stage
        print(
            f"[fc12 stages] num_ab_stage={num_a_stage, num_b_stage} "
            f"ab_bytes_per_stage={ab_bytes_per_stage} "
            f"num_acc_stage={num_acc_stage} "
            f"misc_budget={self._smem_misc_budget_bytes()} "
            f"c_bytes_total={c_bytes_total} "
            f"smem_cap={smem_capacity} "
            f"unused_smem={unused_smem}"
        )

        return num_acc_stage, num_a_stage, num_b_stage, num_sched_stages

    def get_workspace_size_in_bytes(
        self,
        fc1_activation_tensor,
        fc1_weight_tensor,
    ) -> int:
        """Compute opaque workspace size, including discrete TensorMaps."""
        _, total_bytes = self._get_workspace_layout_in_bytes(
            fc1_activation_tensor, fc1_weight_tensor
        )
        return total_bytes

    def get_weight_descriptor_workspace_size_in_bytes(self) -> int:
        """Return zero for contiguous mode or the discrete TensorMap region size."""
        if self.weight_storage_mode == "contiguous":
            return 0
        return discrete_weight_descriptor_workspace_size(
            self.static_expert_shape[0]
        )

    def get_weight_descriptor_workspace_offset_in_bytes(
        self,
        fc1_activation_tensor,
        fc1_weight_tensor,
    ) -> int:
        """Return the descriptor region offset in the opaque lean workspace."""
        if self.weight_storage_mode != "discrete":
            raise ValueError(
                "Contiguous weights do not allocate a descriptor workspace."
            )
        descriptor_offset, _ = self._get_workspace_layout_in_bytes(
            fc1_activation_tensor, fc1_weight_tensor
        )
        return descriptor_offset

    @cute.jit
    def make_weight_descriptor_workspace_pointer(
        self,
        workspace_ptr: cute.Pointer,
        fc1_activation_tensor,
        fc1_weight_tensor,
    ) -> cute.Pointer:
        """Derive the discrete TensorMap pointer from the opaque workspace."""
        byte_offset = self.get_weight_descriptor_workspace_offset_in_bytes(
            fc1_activation_tensor, fc1_weight_tensor
        )
        return cute.make_ptr(
            cutlass.Uint8,
            workspace_ptr.toint() + cutlass.Int64(byte_offset),
            cute.AddressSpace.gmem,
            assumed_align=discrete_weight_descriptor_workspace_alignment(),
        )

    def _get_workspace_layout_in_bytes(
        self,
        fc1_activation_tensor,
        fc1_weight_tensor,
    ) -> Tuple[Optional[int], int]:
        sf_padding_block = self.sf_padding_block
        sf_vec_size = self.sf_vec_size

        mma_tiler_n = self.mma_tiler_mnk[1]

        data_total_rows, _hidden = fc1_activation_tensor.shape
        if self.weight_storage_mode == "contiguous":
            if self.is_w4a8:
                experts, intermediate_gateup, _hidden_half = fc1_weight_tensor.shape
            else:
                experts, _hidden_w, intermediate_gateup = fc1_weight_tensor.shape
        else:
            experts, intermediate_gateup, _hidden_w = self.static_expert_shape
        intermediate_downproj = intermediate_gateup // 2

        # Conservative upper bound for sf_total_rows.
        sf_total_rows_upper = data_total_rows + experts * sf_padding_block

        fc1_output_bytes = (
            data_total_rows * intermediate_downproj * self.ab_dtype.width // 8
        )

        # fc1_output_sf sf_vec_size matches the kernel's sf_vec_size.
        fc1_out_sf_vec_size = self.sf_vec_size
        sf_block_cols = (
            (intermediate_downproj // fc1_out_sf_vec_size) + 3
        ) // 4 * 4
        fc1_output_sf_bytes = sf_total_rows_upper * sf_block_cols

        # fc1_done_counter: one Int32 per global token block, plus expert slack.
        counter_slots_upper = (
            (data_total_rows + mma_tiler_n - 1) // mma_tiler_n
            + experts
        )
        fc1_done_counter_bytes = counter_slots_upper * 4

        # load_balance_counter: Int32 scalar (grouped) or 2-element pair (phase_interleave).
        if self.load_balance_mode == "atomic_counter":
            load_balance_counter_bytes = 8 if self.schedule_mode == "phase_interleave" else 4
        else:
            load_balance_counter_bytes = 0

        scratch_bytes = (
            fc1_output_bytes
            + fc1_output_sf_bytes
            + fc1_done_counter_bytes
            + load_balance_counter_bytes
        )

        # Keep the legacy scratch layout unchanged, then append aligned TensorMaps.
        alignment = discrete_weight_descriptor_workspace_alignment()
        scratch_bytes = (
            (scratch_bytes + alignment - 1) // alignment
        ) * alignment
        if self.weight_storage_mode == "contiguous":
            return None, scratch_bytes

        descriptor_offset = scratch_bytes
        total_bytes = (
            descriptor_offset
            + discrete_weight_descriptor_workspace_size(experts)
        )
        return descriptor_offset, total_bytes

    def mainloop_s2t_copy_and_partition(
        self,
        sSF: cute.Tensor,
        tSF: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """SMEM → TMEM tiled copy + partition for SFA / SFB."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)

        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)

        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_
        )
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)

        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    def token_comm_extra_smem_storage_class(self) -> type:
        """Return a ``@cute.struct`` for dispatch-warp SMEM, or None."""
        return None

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        """Return dispatch->fc1 release counter pointer, or None (lean: disabled)."""
        return None

    def sched_ext_fc1_peek_threshold(self) -> int:
        """Return the fc1 ready-counter peek threshold for GluMxFp8Fc12SchedExtension.

        Must match the spin threshold in ``token_comm_hook_fc1_tma_b_predispatch_spin``
        so that an early peek hit does not skip the spin and expose stale pool rows.
        Default 0 → use ``valid_tokens_in_tile`` (no cluster, base class behaviour).
        MegaMoE overrides to return ``cluster_tile_tokens`` to match the cluster spin.
        """
        return 0

    def sched_ext_fc1_counter_cumul_scale(self) -> int:
        """Return the scale factor for the fc1 ready-counter slot formula.

        Slot = scale * (cumul + fc1_counter_index) + tile_m_idx % scale.
        Default 1 = cluster-level granularity (slot = cumul + cluster_token_block_idx).
        A MegaMoE subclass can override to cluster_m for per-CTA granularity.
        """
        return 1

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args):
        """Sched warp: wait for dispatch barrier before reading sizes.  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_fc1_tma_b_predispatch_spin(self, token_comm_args, work_tile_info):
        """TMA warp: spin until dispatch-pulled tokens are resident.  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_dispatch_warp_body(
        self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx,
    ):
        """Body for dispatch warps 8-11 (MegaMoE-only).  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_token_back_warp_body(
        self, token_comm_args, token_comm_storage, *, warp_idx, lane_idx, tidx,
    ):
        """Body for standalone token-back warps 12-15 (MegaMoE-only).  No-op base."""
        pass

    @cute.jit
    def token_comm_hook_kernel_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        """All-warp kernel tail (NVLink release, etc.).  No-op base."""
        pass

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,           # (token_sum_padded, hidden)
        fc1_weight,                        # Contiguous tensor or device Int64 pointer array
        activation_sf: cute.Tensor,        # (token_sum_padded_sf, hidden / sf_vec_size)
        fc1_weight_sf,                     # Contiguous tensor or device Int64 pointer array
        fc1_output: cute.Tensor,           # (token_sum_padded, intermediate_downproj)
        fc1_output_sf: cute.Tensor,        # (token_sum_padded_sf, intermediate_downproj / sf_vec_size)
        fc2_weight,                        # Contiguous tensor or device Int64 pointer array
        fc2_weight_sf,                     # Contiguous tensor or device Int64 pointer array
        fc2_output: cute.Tensor,           # (token_sum_padded, hidden) BFloat16, hidden stride-1
        topk_scores: cute.Tensor,          # (token_sum_padded,) Float32
        fc1_done_counter: cute.Tensor,     # (max_token_block_per_rank,) Int32
        offs: Optional[cute.Tensor] = None,  # (experts,) Int32 cumulative end offsets
        max_active_clusters: cutlass.Constexpr = None,
        stream: cuda.CUstream = None,
        norm_const_tensor: Optional[cute.Tensor] = None,
        global_activation_sf: Optional[cute.Tensor] = None,
        global_fc1_weight_sf: Optional[cute.Tensor] = None,
        load_balance_counter: Optional[cute.Tensor] = None,
        expert_token_sizes: Optional[cute.Tensor] = None,
        token_comm_args=None,
        fc1_c: Optional[cute.Tensor] = None,
        # ── Per-rank FC12 overflow output ────────────────────────────────
        overflow_flag: cute.Tensor = None,
        fc2_output_sf: Optional[cute.Tensor] = None,
        mega_peer_rank_ptr_mapper=None,
        mega_local_rank: Optional[cutlass.Int32] = None,
        mega_local_workspace: Optional[cute.Pointer] = None,
        mega_shared_workspace: Optional[cute.Pointer] = None,
        mega_activation: Optional[cute.Tensor] = None,
        mega_activation_sf: Optional[cute.Tensor] = None,
        mega_pre_reduced_activation: Optional[cute.Tensor] = None,
        mega_pre_reduced_activation_sf: Optional[cute.Tensor] = None,
        # Discrete-only region derived from the opaque lean workspace via
        # make_weight_descriptor_workspace_pointer(); MegaMoE supplies its
        # registered DeviceWorkspace region directly.
        weight_descriptor_workspace: Optional[cute.Pointer] = None,
        x_col_data: Optional[cute.Tensor] = None,
        x_col_sf: Optional[cute.Tensor] = None,
        post_act_columns=None,
    ) -> None:
        """Launch the fused fc1+fc2 GLU MXFP8 kernel."""

        if cutlass.const_expr(
            self.weight_storage_mode == "discrete"
            and weight_descriptor_workspace is None
        ):
            raise ValueError(
                "Discrete weights require weight_descriptor_workspace."
            )

        if cutlass.const_expr(self.static_expert_shape is not None):
            (
                experts_static,
                intermediate_gateup_static,
                hidden_static,
            ) = self.static_expert_shape
            intermediate_downproj_static = intermediate_gateup_static // 2

            if cutlass.const_expr(self.weight_storage_mode == "contiguous"):
                if cutlass.const_expr(self.is_w4a8):
                    fc1_weight = (
                        cute.recast_tensor(fc1_weight, self.weight_dtype)
                        if cutlass.const_expr(fc1_weight.element_type is not self.weight_dtype)
                        else fc1_weight
                    )
                    fc2_weight = (
                        cute.recast_tensor(fc2_weight, self.weight_dtype)
                        if cutlass.const_expr(fc2_weight.element_type is not self.weight_dtype)
                        else fc2_weight
                    )
                    fc1_weight = cute.make_tensor(
                        fc1_weight.iterator,
                        cute.make_layout(
                            (experts_static, intermediate_gateup_static, hidden_static),
                            stride=fc1_weight.stride,
                        ),
                    )
                    fc2_weight = cute.make_tensor(
                        fc2_weight.iterator,
                        cute.make_layout(
                            (experts_static, hidden_static, intermediate_downproj_static),
                            stride=fc2_weight.stride,
                        ),
                    )
                else:
                    fc1_weight = cute.make_tensor(
                        fc1_weight.iterator,
                        cute.make_layout(
                            (experts_static, hidden_static, intermediate_gateup_static),
                            stride=fc1_weight.stride,
                        ),
                    )
                    fc2_weight = cute.make_tensor(
                        fc2_weight.iterator,
                        cute.make_layout(
                            (experts_static, intermediate_downproj_static, hidden_static),
                            stride=fc2_weight.stride,
                        ),
                    )
            activation = cute.make_tensor(
                activation.iterator,
                cute.make_layout(
                    (activation.shape[0], hidden_static),
                    stride=activation.stride,
                ),
            )
            fc1_output = cute.make_tensor(
                fc1_output.iterator,
                cute.make_layout(
                    (fc1_output.shape[0], intermediate_downproj_static),
                    stride=fc1_output.stride,
                ),
            )
            # fc2_output is 2D (tokens, hidden) on the lean path and 3D
            # (max_tokens, topk, hidden) on the MegaMoE path.
            if cutlass.const_expr(len(fc2_output.shape) == 3):
                fc2_output = cute.make_tensor(
                    fc2_output.iterator,
                    cute.make_layout(
                        (fc2_output.shape[0], fc2_output.shape[1], hidden_static),
                        stride=fc2_output.stride,
                    ),
                )
            else:
                fc2_output = cute.make_tensor(
                    fc2_output.iterator,
                    cute.make_layout(
                        (fc2_output.shape[0], hidden_static),
                        stride=fc2_output.stride,
                    ),
                )

        # GEMM-domain transform for fc1 phase
        c1 = cutlass.Int32(1)
        c0 = cutlass.Int32(0)

        # A_gemm (fc1 activations): (tokens_sum, hidden) -> (M=tokens, K=hidden, L=1).
        tokens_sum, hidden = activation.shape
        activation_gemm = cute.make_tensor(
            activation.iterator,
            cute.make_layout(
                (tokens_sum, hidden, 1),
                stride=(activation.stride[0], activation.stride[1], 0),
            ),
        )

        # B_gemm (fc1 weights):
        #   MXFP8: (experts, hidden, intermediate_gateup) with hidden stride-1 (K-major)
        #   W4A8:  packed uint8 (experts, intermediate_gateup, hidden // 2) contiguous -> recast to Float4E2M1FN (K-major)
        # -> (N=intermediate_gateup, K=hidden, L=experts).
        if cutlass.const_expr(self.weight_storage_mode == "contiguous"):
            if cutlass.const_expr(self.is_w4a8):
                fc1_weight_fp4 = (
                    cute.recast_tensor(fc1_weight, self.weight_dtype)
                    if cutlass.const_expr(fc1_weight.element_type is not self.weight_dtype)
                    else fc1_weight
                )
                experts, intermediate_gateup, hidden_b = fc1_weight_fp4.shape
                fc1_weight_gemm = cute.make_tensor(
                    fc1_weight_fp4.iterator,
                    cute.make_layout(
                        (intermediate_gateup, hidden_b, experts),
                        stride=(
                            fc1_weight_fp4.stride[1],
                            fc1_weight_fp4.stride[2],
                            fc1_weight_fp4.stride[0],
                        ),
                    ),
                )
            else:
                experts, hidden_b, intermediate_gateup = fc1_weight.shape
                fc1_weight_gemm = cute.make_tensor(
                    fc1_weight.iterator,
                    cute.make_layout(
                        (intermediate_gateup, hidden_b, experts),
                        stride=(
                            fc1_weight.stride[2],
                            fc1_weight.stride[1],
                            fc1_weight.stride[0],
                        ),
                    ),
                )
        else:
            experts, intermediate_gateup, hidden_b = self.static_expert_shape
            fc1_weight_n = cutlass.Int32(intermediate_gateup)
            fc1_weight_k = cutlass.Int32(hidden_b)
            # One expert per descriptor: keep the singleton/zero-stride mode
            # static so TMA coordinates do not retain a dynamic broadcast axis.
            fc1_weight_gemm = cute.make_tensor(
                cute.make_ptr(
                    self.weight_dtype,
                    fc1_weight.toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout(
                    (fc1_weight_n, fc1_weight_k, 1),
                    stride=(
                        cutlass.Int64(hidden_b),
                        cutlass.Int64(1),
                        0,
                    ),
                ),
            )

        # D_gemm is a user-view output tensor; epilogue owns its store path.
        intermediate_downproj = fc1_output.shape[1]
        fc1_output_gemm = cute.make_tensor(
            fc1_output.iterator,
            cute.make_layout(
                (fc1_output.shape[0], intermediate_downproj, 1),
                stride=(fc1_output.stride[0], fc1_output.stride[1], 0),
            ),
        )

        # SFA / SFB scale tensors (atom-tiled) — fc1 phase.
        #   SFA (mma M-side) = activation_sf (activation scales, A-side)
        #   SFB (mma N-side) = fc1_weight_sf (weight scales, B-side)
        tokens_sum_padded = activation_sf.shape[0]
        hidden_padded = activation_sf.shape[1] * self.sf_vec_size
        activation_sf_gemm = cute.make_tensor(
            activation_sf.iterator,
            blockscaled_utils.tile_atom_to_shape_SF(
                (tokens_sum_padded, hidden_padded, 1), self.sf_vec_size
            ),
        )
        if cutlass.const_expr(self.weight_storage_mode == "contiguous"):
            intermediate_gateup_padded_mul_hidden_padded = fc1_weight_sf.shape[1]
            intermediate_gateup_padded = (
                intermediate_gateup_padded_mul_hidden_padded * self.sf_vec_size
            ) // hidden_padded
            fc1_weight_sf_iterator = fc1_weight_sf.iterator
            fc1_weight_sf_shape = (
                intermediate_gateup_padded,
                hidden_padded,
                experts,
            )
        else:
            fc1_weight_sf_iterator = cute.make_ptr(
                activation_sf.element_type,
                fc1_weight_sf.toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            fc1_weight_sf_shape = (
                fc1_weight_n,
                fc1_weight_k,
                1,
            )
        fc1_weight_sf_gemm = cute.make_tensor(
            fc1_weight_sf_iterator,
            blockscaled_utils.tile_atom_to_shape_SF(
                fc1_weight_sf_shape,
                self.sf_vec_size,
            ),
        )

        # ── GEMM-domain transform for fc2 phase ──
        #
        # fc2 roles: M=hidden, N=tokens_sum, K=intermediate_downproj.

        # A_gemm (fc2 weights):
        #   MXFP8: (experts, intermediate_downproj, hidden) with intermediate_downproj stride-1 (K-major)
        #   W4A8:  packed uint8 (experts, hidden, intermediate_downproj // 2) contiguous -> recast to Float4E2M1FN (K-major)
        # -> (M=hidden, K=intermediate_downproj, L=experts).
        if cutlass.const_expr(self.weight_storage_mode == "contiguous"):
            if cutlass.const_expr(self.is_w4a8):
                fc2_weight_fp4 = (
                    cute.recast_tensor(fc2_weight, self.weight_dtype)
                    if cutlass.const_expr(fc2_weight.element_type is not self.weight_dtype)
                    else fc2_weight
                )
                experts2, hidden_b2, intermediate_downproj_b2 = fc2_weight_fp4.shape
                fc2_weight_gemm = cute.make_tensor(
                    fc2_weight_fp4.iterator,
                    cute.make_layout(
                        (hidden_b2, intermediate_downproj_b2, experts2),
                        stride=(
                            fc2_weight_fp4.stride[1],
                            fc2_weight_fp4.stride[2],
                            fc2_weight_fp4.stride[0],
                        ),
                    ),
                )
            else:
                experts2, intermediate_downproj_b2, hidden_b2 = fc2_weight.shape
                fc2_weight_gemm = cute.make_tensor(
                    fc2_weight.iterator,
                    cute.make_layout(
                        (hidden_b2, intermediate_downproj_b2, experts2),
                        stride=(
                            fc2_weight.stride[2],
                            fc2_weight.stride[1],
                            fc2_weight.stride[0],
                        ),
                    ),
                )
        else:
            experts2 = experts
            intermediate_downproj_b2 = intermediate_gateup // 2
            hidden_b2 = hidden_b
            fc2_weight_n = cutlass.Int32(hidden_b2)
            fc2_weight_k = cutlass.Int32(intermediate_downproj_b2)
            fc2_weight_gemm = cute.make_tensor(
                cute.make_ptr(
                    self.weight_dtype,
                    fc2_weight.toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout(
                    (fc2_weight_n, fc2_weight_k, 1),
                    stride=(
                        cutlass.Int64(intermediate_downproj_b2),
                        cutlass.Int64(1),
                        0,
                    ),
                ),
            )

        if cutlass.const_expr(len(fc2_output.shape) == 3):
            fc2_hidden_out = fc2_output.shape[2]
            fc2_output_gemm = cute.make_tensor(
                fc2_output.iterator,
                cute.make_layout(
                    (fc2_output.shape[0], fc2_hidden_out, c1),
                    stride=(fc2_output.stride[0], fc2_output.stride[2], c0),
                ),
            )
        else:
            fc2_hidden_out = fc2_output.shape[1]
            fc2_output_gemm = cute.make_tensor(
                fc2_output.iterator,
                cute.make_layout(
                    (tokens_sum, fc2_hidden_out, c1),
                    stride=(fc2_output.stride[0], fc2_output.stride[1], c0),
                ),
            )

        # SFA / SFB for fc2:
        #   SFA (mma M-side) = fc2_weight_sf (fc2 weight scales, sf_vec_size)
        #   SFB (mma N-side) = fc1_output_sf (fc1 epilogue SFs, uses sf_vec_size)
        # Both paths produce SFs with self.sf_vec_size:
        fc1_out_sf_vec_size = self.sf_vec_size
        tokens_sum_padded_sf = fc1_output_sf.shape[0]
        intermediate_downproj_padded = fc1_output_sf.shape[1] * fc1_out_sf_vec_size
        fc1_output_sf_gemm_for_fc2_load = cute.make_tensor(
            fc1_output_sf.iterator,
            blockscaled_utils.tile_atom_to_shape_SF(
                (tokens_sum_padded_sf, intermediate_downproj_padded, 1),
                fc1_out_sf_vec_size,
            ),
        )

        if cutlass.const_expr(self.weight_storage_mode == "contiguous"):
            hidden_padded_fc2_mul_intermediate_downproj_padded = (
                fc2_weight_sf.shape[1]
            )
            hidden_padded_fc2 = (
                hidden_padded_fc2_mul_intermediate_downproj_padded
                * self.sf_vec_size
            ) // intermediate_downproj_padded
            fc2_weight_sf_iterator = fc2_weight_sf.iterator
            fc2_weight_sf_shape = (
                hidden_padded_fc2,
                intermediate_downproj_padded,
                experts2,
            )
        else:
            fc2_weight_sf_iterator = cute.make_ptr(
                activation_sf.element_type,
                fc2_weight_sf.toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            fc2_weight_sf_shape = (
                fc2_weight_n,
                fc2_weight_k,
                1,
            )
        fc2_weight_sf_gemm = cute.make_tensor(
            fc2_weight_sf_iterator,
            blockscaled_utils.tile_atom_to_shape_SF(
                fc2_weight_sf_shape,
                self.sf_vec_size,
            ),
        )

        expert_cnt = experts
        hidden_dim = hidden

        # ── Infer dtypes and major modes ──
        self.a_dtype: Type[cutlass.Numeric] = activation_gemm.element_type
        self.b_dtype: Type[cutlass.Numeric] = fc1_weight_gemm.element_type
        self.fc1_output_dtype: Type[cutlass.Numeric] = fc1_output_gemm.element_type
        self.sf_dtype: Type[cutlass.Numeric] = activation_sf_gemm.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(activation_gemm).mma_major_mode()
        if cutlass.const_expr(self.weight_storage_mode == "contiguous"):
            self.b_major_mode = utils.LayoutEnum.from_tensor(
                fc1_weight_gemm
            ).mma_major_mode()
        else:
            self.b_major_mode = OperandMajorMode.K
        self.fc1_output_layout = utils.LayoutEnum.from_tensor(fc1_output_gemm)

        self._setup_attributes()
        tiled_mma, tiled_mma_sfb = self._create_tiled_mmas()

        # ── fc1 TMA atoms ──

        # TMA load A1
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_fc1_activation, tma_tensor_fc1_activation = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            activation_gemm,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # TMA load B1
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_fc1_weight, tma_tensor_fc1_weight = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            fc1_weight_gemm,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=self.b_tma_internal,
        )

        # TMA load SFA1
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_fc1_activation_sf, tma_tensor_fc1_activation_sf = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            activation_sf_gemm,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Uint64,
        )

        # TMA load SFB1
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_fc1_weight_sf, tma_tensor_fc1_weight_sf = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            fc1_weight_sf_gemm,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Uint64,
        )

        # TMA store for fc1 MXFP8 output.
        fc1_output_tma_op = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_fc1_output, tma_tensor_fc1_output = cpasync.make_tiled_tma_atom(
            fc1_output_tma_op,
            fc1_output_gemm,
            self.epilogue.smem_layout_one_stage,
            self.epilogue.epi_tile,
        )

        # TMA store for raw fc1 accumulator
        if cutlass.const_expr(self.generate_c):
            c_gemm = cute.make_tensor(
                fc1_c.iterator,
                cute.make_layout(
                    (tokens_sum, intermediate_gateup, 1),
                    stride=(fc1_c.stride[0], fc1_c.stride[1], 0),
                ),
            )
            if cutlass.const_expr(self.use_stg_fc1_c):
                tma_atom_c = None
                tma_tensor_c = c_gemm
            else:
                tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    c_gemm,
                    self.epilogue.c_smem_layout_one_stage,
                    self.epilogue.epi_tile_c,
                )
        else:
            tma_atom_c = tma_atom_fc1_output
            tma_tensor_c = tma_tensor_fc1_output

        # fc1 SFC GMEM tensor (= fc1_output_sf user view).
        fc1_output_sf_gemm = cute.make_tensor(
            fc1_output_sf.iterator,
            blockscaled_utils.tile_atom_to_shape_SF(
                (tokens_sum_padded_sf, intermediate_downproj, 1),
                self.sf_vec_size,
            ),
        )

        # ── fc2 TMA atoms: fc1_output → A-side (M=tokens), fc2_weight → B-side (N=hidden) ──
        tma_atom_fc2_activation, tma_tensor_fc2_activation = (
            cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                fc1_output_gemm,
                a_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
        )
        tma_atom_fc2_weight, tma_tensor_fc2_weight = (
            cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                fc2_weight_gemm,
                b_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
                internal_type=self.b_tma_internal,
            )
        )
        tma_atom_fc2_activation_sf, tma_tensor_fc2_activation_sf = (
            cute.nvgpu.make_tiled_tma_atom_A(
                sfa_op,
                fc1_output_sf_gemm_for_fc2_load,
                sfa_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
                internal_type=cutlass.Uint64,
            )
        )
        tma_atom_fc2_weight_sf, tma_tensor_fc2_weight_sf = (
            cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op,
                fc2_weight_sf_gemm,
                sfb_smem_layout,
                self.mma_tiler_sfb,
                tiled_mma_sfb,
                self.cluster_layout_sfb_vmnk.shape,
                internal_type=cutlass.Uint64,
            )
        )

        if cutlass.const_expr(self.weight_storage_mode == "discrete"):
            # Rebuild all four TensorMaps on every launch, before the fused
            # kernel on this stream. Pointer-array contents may change while
            # reusing the same aligned descriptor workspace or CUDA graph.
            initialize_discrete_weight_descriptors(
                fc1_weight,
                fc1_weight_sf,
                fc2_weight,
                fc2_weight_sf,
                intermediate_gateup,
                hidden_b,
                hidden_b,
                hidden_b2,
                intermediate_downproj_b2,
                intermediate_downproj_b2,
                weight_descriptor_workspace,
                tiled_mma,
                tiled_mma_sfb,
                b_smem_layout,
                sfb_smem_layout,
                self.cluster_layout_vmnk.shape,
                self.cluster_layout_sfb_vmnk.shape,
                self.weight_dtype,
                self.sf_dtype,
                self.sf_vec_size,
                self.cluster_shape_mn,
                self.mma_tiler,
                self.mma_tiler_sfb,
                self.static_expert_shape,
                b_tma_internal=self.b_tma_internal,
            ).launch(
                grid=(expert_cnt, 1, 1),
                block=(1, 1, 1),
                stream=stream,
            )

        # ── Scheduler params + grid + launch ──
        if cutlass.const_expr(self.load_balance_mode == "atomic_counter" and not self.enable_token_comm):
            if cutlass.const_expr(load_balance_counter is None):
                raise ValueError(
                    "load_balance_counter must be provided when "
                    "load_balance_mode == 'atomic_counter'"
                )
            if cutlass.const_expr(
                self.schedule_mode == "phase_interleave"
                and isinstance(load_balance_counter.shape[0], int)
                and load_balance_counter.shape[0] < 2
            ):
                raise ValueError(
                    "load_balance_counter requires at least 2 Int32 elements when "
                    "schedule_mode == 'phase_interleave'."
                )
            load_balance_counter_ptr = load_balance_counter.iterator
        else:
            load_balance_counter_ptr = None

        # On the MegaMoE path the per-expert sizes come from the Router (device-side), so the
        # caller supplies neither offs nor expert_token_sizes.
        if cutlass.const_expr(not self.enable_token_comm):
            if cutlass.const_expr((offs is None) == (expert_token_sizes is None)):
                raise ValueError(
                    "Exactly one of `offs` / `expert_token_sizes` must be "
                    "provided; got "
                    f"offs={'set' if offs is not None else 'None'}, "
                    f"expert_token_sizes="
                    f"{'set' if expert_token_sizes is not None else 'None'}."
                )

        self._build_scheduler(
            expert_cnt=expert_cnt,
            intermediate_gateup=intermediate_gateup,
            hidden_dim=hidden_dim,
            launch_cluster_count=max_active_clusters,
        )
        grid = self.scheduler.get_grid_shape(max_active_clusters=max_active_clusters)

        # FC2 TMASTG (fc2_use_bulk) store atom (host-side)
        if cutlass.const_expr(self.enable_token_comm and self.epilogue.fc2_use_tma):
            self._mega_device_workspace.assign_device_members(
                mega_local_workspace, mega_shared_workspace
            )
            _fc2_pool3d = self.token_comm.fc2_activation_tensor(self._mega_device_workspace)
            _fc2_pool2d = cute.make_tensor(
                _fc2_pool3d.iterator,
                cute.make_layout(
                    (_fc2_pool3d.shape[0], _fc2_pool3d.shape[2]),
                    stride=(_fc2_pool3d.stride[0], _fc2_pool3d.stride[2]),
                ),
            )
            tma_atom_fc2_output, fc2_tma_output = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                _fc2_pool2d,
                self.epilogue.fc2_tma_smem_layout_one_stage,
                self.epilogue.fc2_tma_tile,
            )
        else:
            tma_atom_fc2_output = None
            fc2_tma_output = None

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            # fc1 TMA atoms / tensors (A=activations, B=weights)
            tma_atom_fc1_activation,
            tma_tensor_fc1_activation,
            tma_atom_fc1_weight,
            tma_tensor_fc1_weight,
            tma_atom_fc1_activation_sf,
            tma_tensor_fc1_activation_sf,
            tma_atom_fc1_weight_sf,
            tma_tensor_fc1_weight_sf,
            tma_atom_fc1_output,
            tma_tensor_fc1_output,
            # fc2 TMA atoms / tensors (fc1_output→A, fc2_weight→B)
            tma_atom_fc2_activation,
            tma_tensor_fc2_activation,
            tma_atom_fc2_weight,
            tma_tensor_fc2_weight,
            tma_atom_fc2_activation_sf,
            tma_tensor_fc2_activation_sf,
            tma_atom_fc2_weight_sf,
            tma_tensor_fc2_weight_sf,
            # GEMM-domain tensors (fc1)
            activation_gemm,
            fc1_weight_gemm,
            fc1_output_gemm,
            activation_sf_gemm,
            fc1_weight_sf_gemm,
            fc1_output_sf_gemm,
            # GEMM-domain tensors (fc2)
            fc2_weight_gemm,
            fc2_output_gemm,
            fc2_weight_sf_gemm,
            fc1_output_sf_gemm_for_fc2_load,
            # topk + cross-phase sync workspace
            topk_scores,
            fc1_done_counter,
            # Scheduling
            offs,
            expert_token_sizes,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            # SMEM layouts
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.d_smem_layout_staged,
            self.c_smem_layout_staged,
            tma_atom_c,
            tma_tensor_c,
            overflow_flag,
            token_comm_args,
            fc2_output_sf,
            mega_peer_rank_ptr_mapper,
            mega_local_rank,
            mega_local_workspace,
            mega_shared_workspace,
            mega_activation,
            mega_activation_sf,
            mega_pre_reduced_activation,
            mega_pre_reduced_activation_sf,
            tma_atom_fc2_output,
            fc2_tma_output,
            weight_descriptor_workspace,
            x_col_data,
            x_col_sf,
            post_act_columns,
            load_balance_counter_ptr,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=self.occupancy,
            use_pdl=False,
        )


    @cute.jit
    def _load_pair_tile(
        self, scales: cutlass.Constexpr, fc1: cutlass.Constexpr, tile, ext, producer, k_tiles,
        a_atom, a_tensor, a_smem, a_coord, a_layout, a_mask, a_mma,
        b_atom, b_tensor, b_smem, b_coord, b_layout, b_mask, b_mma, b_shape,
        mma_coord, mma_ctas, a_cache_options, b_cache_options,
    ):
        """Stream A and B of the same kind into one transaction-counted ring."""
        a_name = cutlass.const_expr(("fc1_activation_sf" if scales else "fc1_activation") if fc1
                                    else ("fc2_activation_sf" if scales else "fc2_activation"))
        b_name = cutlass.const_expr(("fc1_weight_sf" if scales else "fc1_weight") if fc1
                                    else ("fc2_weight_sf" if scales else "fc2_weight"))
        ga, desc_a = ext.get_gmem_tensor(a_name, a_tensor, tile)
        gb, desc_b = ext.get_gmem_tensor(b_name, b_tensor, tile)
        n = tile.tile_n_idx
        if cutlass.const_expr(fc1 and not self.gate_up_interleaved):
            half_tile = cutlass.const_expr(self.mma_tiler[1] // 2)
            half_expert = cutlass.const_expr(self.static_expert_shape[1] // 2)
            upper = mma_coord
            if cutlass.const_expr(scales):
                upper = b_coord // cutlass.Int32(self.cluster_shape_mn[0] // 2)
            gb = cute.domain_offset((upper * cutlass.Int32(half_expert - half_tile)
                                     + (n & cutlass.Int32(1)) * cutlass.Int32(half_tile), 0, 0), gb)
            n = n // cutlass.Int32(2)
        ta = a_mma.partition_A(cute.local_tile(ga, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)))
        tb = b_mma.partition_B(cute.local_tile(gb, cute.slice_(b_shape, (0, None, None)), (None, None, None)))
        sa, ga_part = cpasync.tma_partition(a_atom, a_coord, a_layout, cute.group_modes(a_smem, 0, 3), cute.group_modes(ta, 0, 3))
        sb, gb_part = cpasync.tma_partition(b_atom, b_coord, b_layout, cute.group_modes(b_smem, 0, 3), cute.group_modes(tb, 0, 3))
        if cutlass.const_expr(scales):
            sa, ga_part = cute.filter_zeros(sa), cute.filter_zeros(ga_part)
            sb, gb_part = cute.filter_zeros(sb), cute.filter_zeros(gb_part)
        m = tile.tile_m_idx // mma_ctas
        a_slice, b_slice = ga_part[(None, m, None, 0)], gb_part[(None, n, None, 0)]
        producer.reset()
        for k in cutlass.range(k_tiles, unroll=self.mma_k_unroll):
            handle = producer.acquire_and_advance()
            cute.copy(a_atom, a_slice[(None, k)], sa[(None, handle.index)], tma_bar_ptr=handle.barrier,
                      tma_desc_ptr=desc_a, mcast_mask=a_mask, **a_cache_options)
            cute.copy(b_atom, b_slice[(None, k)], sb[(None, handle.index)], tma_bar_ptr=handle.barrier,
                      tma_desc_ptr=desc_b, mcast_mask=b_mask, **b_cache_options)
        return producer

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        # fc1 TMA atoms / tensors
        tma_atom_fc1_activation_1: cute.CopyAtom,
        tma_tensor_fc1_activation_1: cute.Tensor,
        tma_atom_weight: cute.CopyAtom,
        tma_tensor_weight: cute.Tensor,
        tma_atom_fc1_activation_1_sf: cute.CopyAtom,
        tma_tensor_fc1_activation_1_sf: cute.Tensor,
        tma_atom_fc1_weight_sf: cute.CopyAtom,
        tma_tensor_fc1_weight_sf: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        tma_tensor_fc1_output: cute.Tensor,
        # fc2 TMA atoms / tensors (fc1_output→A, fc2_weight→B)
        tma_atom_fc2_activation: cute.CopyAtom,
        tma_tensor_fc2_activation: cute.Tensor,
        tma_atom_fc2_weight: cute.CopyAtom,
        tma_tensor_fc2_weight: cute.Tensor,
        tma_atom_fc2_activation_sf: cute.CopyAtom,
        tma_tensor_fc2_activation_sf: cute.Tensor,
        tma_atom_fc2_weight_sf: cute.CopyAtom,
        tma_tensor_fc2_weight_sf: cute.Tensor,
        # GEMM-domain tensors (fc1)
        activation_gemm: cute.Tensor,
        fc1_weight_gemm: cute.Tensor,
        fc1_output_gemm: cute.Tensor,
        activation_sf_gemm: cute.Tensor,
        fc1_weight_sf_gemm: cute.Tensor,
        fc1_output_sf_gemm: cute.Tensor,
        # GEMM-domain tensors (fc2)
        fc2_weight_gemm: cute.Tensor,
        fc2_output_gemm: cute.Tensor,
        fc2_weight_sf_gemm: cute.Tensor,
        fc1_output_sf_gemm_for_fc2_load: cute.Tensor,
        # topk + cross-phase sync workspace
        topk_scores: cute.Tensor,
        fc1_done_counter: cute.Tensor,
        # debug: (total_tokens, intermediate_half*3) fp32 for swiglu comparison
        # Scheduling
        offs: Optional[cute.Tensor],
        expert_token_sizes: Optional[cute.Tensor],
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        # SMEM layouts
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        d_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout],
        c_smem_layout_staged:  Optional[Union[cute.Layout, cute.ComposedLayout]] = None,
        tma_atom_c: Optional[cute.CopyAtom] = None,
        tma_tensor_c: Optional[cute.Tensor] = None,
        overflow_flag: cute.Tensor = None,
        token_comm_args=None,
        fc2_output_sf: Optional[cute.Tensor] = None,
        # MegaMoE push-model token-comm inputs
        mega_peer_rank_ptr_mapper=None,
        mega_local_rank: Optional[cutlass.Int32] = None,
        mega_local_workspace: Optional[cute.Pointer] = None,
        mega_shared_workspace: Optional[cute.Pointer] = None,
        mega_activation: Optional[cute.Tensor] = None,
        mega_activation_sf: Optional[cute.Tensor] = None,
        mega_pre_reduced_activation: Optional[cute.Tensor] = None,
        mega_pre_reduced_activation_sf: Optional[cute.Tensor] = None,
        # FC2 TMASTG (fc2_use_bulk): store atom + token-major pool view (None off-path)
        tma_atom_fc2_output: Optional[cute.CopyAtom] = None,
        fc2_tma_output: Optional[cute.Tensor] = None,
        weight_descriptor_workspace: Optional[cute.Pointer] = None,
        x_col_data: Optional[cute.Tensor] = None,
        x_col_sf: Optional[cute.Tensor] = None,
        post_act_columns=None,
        load_balance_counter_ptr: Optional[cute.Pointer] = None,
    ):
        """Device kernel for fused fc1+fc2 swap-AB GLU MXFP8 grouped GEMM."""
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))

        # MegaMoE (push model)
        if cutlass.const_expr(self.enable_token_comm):
            self._mega_device_workspace.assign_device_members(
                mega_local_workspace, mega_shared_workspace
            )

        # fc2 waits for all fc1 intermediate N-tiles in the same token block.
        # Each N-tile is processed by atom_thr_size CTAs (both CTA0 and CTA1 increment
        # the counter), so the threshold must account for both CTAs' contributions.
        ext_fc2_spin_threshold = (
            fc1_weight_gemm.shape[0] + self.cta_tile_shape_mnk[1] - 1
        ) // self.cta_tile_shape_mnk[1] * self.epilogue._atom_thr_size

        ext = GluMxFp8Fc12SchedExtension(
            sf_vec_size=self.sf_vec_size,
            fc1_done_counter_pointer=fc1_done_counter.iterator,
            fc2_spin_threshold=ext_fc2_spin_threshold,
            fc1_ready_counter_pointer=self.token_comm_hook_fc1_ready_counter_ptr(
                token_comm_args
            ),
            cluster_m=self.epilogue._atom_thr_size,
            ring_slots=self.ring_slots,
            ring_rows=self.mma_tiler[0],
            ring_readers=(
                ((fc2_weight_gemm.shape[0] + self.cta_tile_shape_mnk[1] - 1) // self.cta_tile_shape_mnk[1])
                * self.epilogue._atom_thr_size
                if cutlass.const_expr(self.ring_slots > 0)
                else 0
            ),
            weight_storage_mode=self.weight_storage_mode,
            weight_descriptor_workspace=weight_descriptor_workspace,
        )

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if cutlass.const_expr(self.epilogue_registers):
            # Only full warpgroups redistribute. The two communication warps
            # keep their entry allocation throughout dispatch and tail reset.
            if warp_idx >= cutlass.Int32(4) and warp_idx < cutlass.Int32(8):
                cute.arch.setmaxregister_decrease(80)
            if warp_idx < cutlass.Int32(4):
                cute.arch.setmaxregister_increase(self.epilogue_registers)
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()

        # MegaMoE (push model): bind token-comm device members (transfer-warp state + the
        # NVLink barrier's peer mapper) before any token_in / token_back / size-wait runs.
        if cutlass.const_expr(self.enable_token_comm):
            _mega_token_comm_args = TokenCommArgs(
                mega_activation,
                mega_activation_sf,
                mega_pre_reduced_activation,
                mega_pre_reduced_activation_sf,
                mega_peer_rank_ptr_mapper,
            )
            _mega_cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
            _, _, _mega_cluster_idx = cute.arch.block_idx()
            _mega_linear_cta_idx = cta_rank_in_cluster + _mega_cluster_idx * _mega_cluster_size
            self.token_comm.assign_device_members(
                device_workspace=self._mega_device_workspace,
                token_comm_args=_mega_token_comm_args,
                local_rank=mega_local_rank,
                linear_cta_idx=_mega_linear_cta_idx,
            )

        # SharedStorage (mainloop + epilogue SMEM). next's scheduler owns its own
        # SMEM workspace, allocated separately below.
        @cute.struct
        class SharedStorage:
            a_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_a_stage * 2]
            b_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_b_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_acc_pipeline_stages * 2
            ]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mixed_prefetch = cutlass.const_expr(getattr(self, "retired_gemm_io", "warp") in ("warp_prefetch", "warp_prefetch_epi"))
        if cutlass.const_expr(mixed_prefetch):
            retire_bar = cute.recast_ptr(smem.allocate(8, byte_alignment=8), dtype=cutlass.Int64)
            if tidx == 0:
                cute.arch.mbarrier_init(retire_bar, _mega_cluster_size)
                cute.arch.mbarrier_init_fence()

        # next scheduler SMEM: a self-contained workspace carved from the same
        # allocator; its transport regions resolve against ``sched_smem_base``.
        sched_storage = smem.allocate(self.sched_smem_ws.storage_class())
        sched_smem_base = sched_storage.buffer.data_ptr()

        # MegaMoE-only dispatch-warp SMEM (pull_buffer, mbarriers, etc.).
        # Kept out of ``SharedStorage`` so the lean path never allocates it.
        TokenCommStorageCls = self.token_comm_extra_smem_storage_class()
        if cutlass.const_expr(TokenCommStorageCls is not None):
            token_comm_storage = smem.allocate(TokenCommStorageCls)
        else:
            token_comm_storage = None

        # ── Pipelines: separate producer/consumer groups for A and B. ──

        a_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 1
        )
        a_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_mcast_ctas_a
        )
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_full_mbar_ptr.data_ptr(),
            num_stages=self.num_a_stage,
            producer_group=a_pipeline_producer_group,
            consumer_group=a_pipeline_consumer_group,
            tx_count=self.num_tma_load_a_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            mcast_mode_mn=(1, 0),
            defer_sync=True,
        ).make_participants()
        b_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, 1
        )
        b_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_mcast_ctas_b
        )
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_full_mbar_ptr.data_ptr(),
            num_stages=self.num_b_stage,
            producer_group=b_pipeline_producer_group,
            consumer_group=b_pipeline_consumer_group,
            tx_count=self.num_tma_load_b_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            mcast_mode_mn=(0, 1),
            defer_sync=True,
        ).make_participants()

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = (
            len(self.epilogue_warp_id) * 32 * (2 if use_2cta_instrs else 1)
        )
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_pipeline_stages,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # TMEM allocator
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
            arch=self.arch,
        )

        scheduler = self.scheduler
        if cutlass.const_expr(self.enable_token_comm):
            _sched_expert_sizes = self.token_comm.local_expert_sizes(
                self._mega_device_workspace, mega_local_rank
            )
            _sched_prefix_sum = None
            if cutlass.const_expr(self.sched_device_ws.local_and_shared_bytes[0] > 0):
                self.sched_device_ws.assign_device_members(
                    cute.make_ptr(
                        cutlass.Uint8,
                        mega_local_workspace.toint()
                        + self._mega_device_workspace.offset(self.sched_work_id_region),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    mega_shared_workspace,
                )
        else:
            _sched_expert_sizes = expert_token_sizes
            _sched_prefix_sum = offs
            if cutlass.const_expr(self.load_balance_mode == "atomic_counter"):
                self.sched_device_ws.assign_device_members(
                    load_balance_counter_ptr
                )
        scheduler.assign_device_members(
            expert_token_sizes=_sched_expert_sizes,
            expert_token_prefix_sum=_sched_prefix_sum,
            actual_expert_shape=None,
            block_idx=cute.arch.block_idx(),
            smem_workspace=self.sched_smem_ws,
            smem_base=sched_smem_base,
            device_workspace=self.sched_device_ws,
        )
        sched_consumer = scheduler.make_consumer()

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        # ── SMEM tensors A / B / SFA / SFB (shared by fc1 / fc2) ──
        retired_width = cutlass.const_expr(128)
        epi_slices = cutlass.const_expr(getattr(self, "retired_gemm_io", "warp") == "warp_prefetch_epi")
        if cutlass.const_expr(mixed_prefetch):
            a_bytes = cutlass.const_expr(cute.cosize(a_smem_layout_staged.outer) * self.a_dtype.width // 8)
            b_bytes = cutlass.const_expr(cute.cosize(b_smem_layout_staged.outer) * self.b_smem_dtype.width // 8)
            b_offset = cutlass.const_expr((a_bytes + 127) // 128 * 128)
            arena_bytes = cutlass.const_expr(b_offset + b_bytes)
            # The ingress staging remains live. Fit the private double buffers in
            # the drained GEMM rings, using SFA for their per-stage barriers.
            ab_workers = cutlass.const_expr(arena_bytes // 16384)
            extra_workers = cutlass.const_expr(0)
            if cutlass.const_expr(epi_slices):
                if cutlass.const_expr(not self.generate_c or self.use_stg_fc1_c or self.use_stg_fc1):
                    raise ValueError("Borrowing epilogue scratch requires staged C and D outputs.")
                d_workers = cutlass.const_expr(cute.cosize(d_smem_layout_staged.outer) * self.fc1_output_dtype.width // 8 // 16384)
                c_workers = cutlass.const_expr(cute.cosize(c_smem_layout_staged.outer) * self.epilogue._c_dtype.width // 8 // 16384)
                extra_workers = cutlass.const_expr(d_workers + c_workers)
            if cutlass.const_expr(ab_workers + extra_workers < self.retired_gemm_warps):
                retired_width = cutlass.const_expr(64)
            if cutlass.const_expr((retired_width == 64 and arena_bytes < self.retired_gemm_warps * 8192)
                                  or cute.cosize(sfa_smem_layout_staged) * self.sf_dtype.width // 8 < self.retired_gemm_warps * 16):
                raise ValueError("Double-buffered X slices do not fit in the drained mixed CTA operand rings.")
            operand_arena = smem.allocate(arena_bytes, byte_alignment=128)
            sA = cute.make_tensor(cute.recast_ptr(operand_arena, a_smem_layout_staged.inner, dtype=self.a_dtype),
                                  a_smem_layout_staged.outer)
            b_base = cute.recast_ptr(operand_arena, dtype=cutlass.Uint8) + b_offset
            sB = cute.make_tensor(cute.recast_ptr(b_base, b_smem_layout_staged.inner, dtype=self.b_smem_dtype),
                                  b_smem_layout_staged.outer)
        else:
            sA = smem.allocate_tensor(
                element_type=self.a_dtype,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=self.b_smem_dtype,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype,
            layout=sfa_smem_layout_staged,
            byte_alignment=128,
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype,
            layout=sfb_smem_layout_staged,
            byte_alignment=128,
        )

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

        # acc_fake layout: (MMA, MMA_M, MMA_N, STAGE).
        acc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )
        if cutlass.const_expr(self.overlapping_accum):
            acc_fake = cute.make_tensor(
                acc_fake.iterator,
                cute.make_layout(
                    acc_fake.shape,
                    stride=(
                        acc_fake.stride[0],
                        acc_fake.stride[1],
                        acc_fake.stride[2],
                        (self.mma_tiler[1] - self.num_sf_tmem_cols) * acc_fake.stride[0][1],
                    ),
                ),
            )

        # Cluster wait before TMEM alloc.
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        mma_tiler_k = self.mma_tiler[2]
        k_tile_cnt_fc1 = (fc1_weight_gemm.shape[1] + mma_tiler_k - 1) // mma_tiler_k
        k_tile_cnt_fc2 = (fc2_weight_gemm.shape[1] + mma_tiler_k - 1) // mma_tiler_k

        cluster_n = self.cluster_shape_mn[1]
        _fc1_n_cluster_tile = self.cta_tile_shape_mnk[1] * cluster_n
        fc2_spin_threshold = (
            (
                (fc1_weight_gemm.shape[0] + _fc1_n_cluster_tile - 1)
                // _fc1_n_cluster_tile
            )
            * cluster_n
            * self.epilogue._atom_thr_size
        )



        # ════════════════════════════════════════════════════════════════════
        # Scheduler warp (warp 7) — lean path
        # ════════════════════════════════════════════════════════════════════
        if warp_idx == self.sched_warp_id:
            if cutlass.const_expr(self.epi_reg_cnt is not None):
                cute.arch.setmaxregister_decrease(self.task_reg_cnt)
            # MegaMoE: block until the Router has published this rank's per-expert sizes
            # (cross-rank), so the lazy size walk in ``gen_next_work`` reads valid counts.
            # No-op on the lean path.
            self.token_comm_hook_sched_warp_pre_init_wait(token_comm_args)
            if cutlass.const_expr(self.fc1_only):
                work_tile = scheduler.claim_linear1()
            else:
                work_tile = scheduler.gen_next_work()
            while work_tile.is_valid_tile:
                if cutlass.const_expr(self.phase_interleave_defer_consumers_until_full):
                    if work_tile.phase == cutlass.Int32(BlockPhase.Linear2):
                        consumer_counter_slot = ext.fc2_readiness_counter_slot(work_tile)
                        consumer_counter_pointer = ext.fc2_readiness_counter_pointer_for_slot(
                            consumer_counter_slot
                        )
                        if cutlass.const_expr(
                            self.phase_interleave_fuse_ready_probe_and_producer_claim
                        ):
                            consumer_ready = cutlass.Boolean(False)
                        else:
                            consumer_ready = scheduler.cluster_uniform_counter_ready(
                                consumer_counter_pointer,
                                ext.fc2_spin_threshold,
                                ready_is_mask=False,
                            )
                        while not consumer_ready:
                            _consumer_block = consumer_counter_slot if cutlass.const_expr(self.ring_slots > 0) else None
                            if cutlass.const_expr(
                                self.phase_interleave_fuse_ready_probe_and_producer_claim
                            ):
                                consumer_ready, producer_tile = (
                                    scheduler.gen_next_linear1_work_unless_counter_ready(
                                        consumer_counter_pointer,
                                        ext.fc2_spin_threshold,
                                        ready_is_mask=False,
                                        consumer_block=_consumer_block,
                                    )
                                )
                            else:
                                producer_tile = scheduler.gen_next_linear1_work(
                                    consumer_block=_consumer_block
                                )
                            if not consumer_ready:
                                if producer_tile.is_valid_tile:
                                    scheduler.publish_work(ext.prepare_work_tile(producer_tile))
                                    if cutlass.const_expr(
                                        self.phase_interleave_fuse_ready_probe_and_producer_claim
                                    ):
                                        producer_tile = scheduler.gen_next_linear1_work(
                                            consumer_block=_consumer_block
                                        )
                                        if producer_tile.is_valid_tile:
                                            scheduler.publish_work(
                                                ext.prepare_work_tile(producer_tile)
                                            )
                                else:
                                    nanosleep(500)
                            if cutlass.const_expr(
                                not self.phase_interleave_fuse_ready_probe_and_producer_claim
                            ):
                                consumer_ready = scheduler.cluster_uniform_counter_ready(
                                    consumer_counter_pointer,
                                    ext.fc2_spin_threshold,
                                    ready_is_mask=False,
                                )
                scheduler.publish_work(ext.prepare_work_tile(work_tile))
                if cutlass.const_expr(self.fc1_only):
                    work_tile = scheduler.claim_linear1()
                else:
                    work_tile = scheduler.gen_next_work()
            # Sentinel publish (the tile is already invalid here).
            scheduler.publish_work(work_tile)
            scheduler.produce_tail()

        # ════════════════════════════════════════════════════════════════════
        # TMA load warps (warps 5 / 6)
        # ════════════════════════════════════════════════════════════════════
        #
        # TMA-A loads activations/SFA into the A pipeline.
        # TMA-B loads weights/SFB into the B pipeline and waits for
        # fc1 workspace readiness in the fc2 phase.

        a_cache_options = {}
        b_cache_options = {}
        if cutlass.const_expr(self.cache_activation_first):
            a_cache_options["cache_policy"] = cutlass.Int64(0x12F0000000000000)
        if cutlass.const_expr(self.cache_weight_last):
            b_cache_options["cache_policy"] = cutlass.Int64(0x14F0000000000000)

        if cutlass.const_expr(self.dedicated_scale_warp):
            for role in cutlass.range_constexpr(2):
                if (warp_idx == self.tma_a_warp_id + role):
                    # Both issuers read an activation operand. Acquire the dispatch or FC1
                    # publication on both warps before either TMA engine sees the buffer.
                    if cutlass.const_expr(role == 0):
                        ring, shared_a, shared_b = a_producer.clone(), sA, sB
                        b_layout_all, b_coord_all = cluster_layout_vmnk, block_in_cluster_coord_vmnk
                        b_mma, b_shape = tiled_mma.get_slice(mma_tile_coord_v), self.mma_tiler
                        atom_a1, tensor_a1 = tma_atom_fc1_activation_1, tma_tensor_fc1_activation_1
                        atom_a2, tensor_a2 = tma_atom_fc2_activation, tma_tensor_fc2_activation
                        atom_b1, tensor_b1 = tma_atom_weight, tma_tensor_weight
                        atom_b2, tensor_b2 = tma_atom_fc2_weight, tma_tensor_fc2_weight
                    else:
                        ring, shared_a, shared_b = b_producer.clone(), sSFA, sSFB
                        b_layout_all, b_coord_all = cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk
                        b_mma, b_shape = tiled_mma_sfb.get_slice(mma_tile_coord_v), self.mma_tiler_sfb
                        atom_a1, tensor_a1 = tma_atom_fc1_activation_1_sf, tma_tensor_fc1_activation_1_sf
                        atom_a2, tensor_a2 = tma_atom_fc2_activation_sf, tma_tensor_fc2_activation_sf
                        atom_b1, tensor_b1 = tma_atom_fc1_weight_sf, tma_tensor_fc1_weight_sf
                        atom_b2, tensor_b2 = tma_atom_fc2_weight_sf, tma_tensor_fc2_weight_sf
                    a_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
                    b_mask = cpasync.create_tma_multicast_mask(b_layout_all, b_coord_all, mcast_mode=1)
                    a_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
                    b_layout = cute.make_layout(cute.slice_(b_layout_all, (0, None, 0, 0)).shape)
                    a_mma = tiled_mma.get_slice(mma_tile_coord_v)
                    role_consumer = scheduler.make_consumer()
                    tile = role_consumer.consume_work()
                    while tile.is_valid_tile:
                        if tile.phase == cutlass.Int32(BlockPhase.Linear1):
                            ext.wait_for_input(tile)
                            if cutlass.const_expr(role == 0):
                                self.token_comm_hook_fc1_tma_b_predispatch_spin(token_comm_args, tile)
                            ring = self._load_pair_tile(
                                role == 1, True, tile, ext, ring, k_tile_cnt_fc1,
                                atom_a1, tensor_a1, shared_a, block_in_cluster_coord_vmnk[2], a_layout, a_mask, a_mma,
                                atom_b1, tensor_b1, shared_b, b_coord_all[1], b_layout, b_mask, b_mma, b_shape,
                                mma_tile_coord_v, cute.size(tiled_mma.thr_id.shape), a_cache_options, b_cache_options,
                            )
                        else:
                            slot = tile.cumulative_token_block_count + tile.tile_m_idx // cutlass.Int32(self.epilogue._atom_thr_size)
                            ptr = fc1_done_counter.iterator + slot
                            spin_wait(ptr, lambda v: v >= fc2_spin_threshold, sleep_cycles=20)
                            cute.arch.load(ptr, ptr.dtype, sem="acquire", scope="gpu")
                            cute.arch.fence_proxy("async")
                            cute.arch.fence_proxy("async.global")
                            ring = self._load_pair_tile(
                                role == 1, False, tile, ext, ring, k_tile_cnt_fc2,
                                atom_a2, tensor_a2, shared_a, block_in_cluster_coord_vmnk[2], a_layout, a_mask, a_mma,
                                atom_b2, tensor_b2, shared_b, b_coord_all[1], b_layout, b_mask, b_mma, b_shape,
                                mma_tile_coord_v, cute.size(tiled_mma.thr_id.shape), a_cache_options, b_cache_options,
                            )
                        tile = role_consumer.consume_work()
                    ring.tail()

        # ── TMA-A warp (warp 5) ─────────────────────────────────────────────
        if cutlass.const_expr(not self.dedicated_scale_warp) and (warp_idx == self.tma_a_warp_id):
            if cutlass.const_expr(self.epi_reg_cnt is not None):
                cute.arch.setmaxregister_decrease(self.task_reg_cnt)
            _iket_active = (tidx == cutlass.Int32(160))
            a_full_mcast_mask = None
            sfa_full_mcast_mask = None
            if cutlass.const_expr(self.is_a_mcast or use_2cta_instrs):
                a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
                )
                sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
                )

            b_full_mcast_mask = None
            if cutlass.const_expr(self.is_b_mcast or use_2cta_instrs):
                b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
                )
            b_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
            )

            a_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            sfa_cta_layout = a_cta_layout

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)

            work_tile_info = sched_consumer.consume_work()

            while work_tile_info.is_valid_tile:
                is_phase_linear1 = (
                    work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
                )
                if is_phase_linear1:
                    # fc1 phase A-side
                    if _iket_active:
                        iket.range_push("tma_token_fc1")
                    if cutlass.const_expr(self.fc1_prefix_tiles):
                        prefix = self._mega_device_workspace.ptr(self.token_comm.fc1_prefix_ready_region)
                        prefix = prefix + ext._counter_slot(work_tile_info)
                        spin_wait(prefix, lambda value: value >= work_tile_info.valid_tokens_in_cluster_tile)
                        cute.arch.fence_proxy("async.global")
                    else:
                        ext.wait_for_input(work_tile_info)
                    self.token_comm_hook_fc1_tma_b_predispatch_spin(
                        token_comm_args, work_tile_info,
                    )

                    k_tile_cnt = k_tile_cnt_fc1
                    real_a, desc_ptr_a = ext.get_gmem_tensor(
                        "fc1_activation", tma_tensor_fc1_activation_1, work_tile_info,
                    )
                    real_sfa, desc_ptr_sfa = ext.get_gmem_tensor(
                        "fc1_activation_sf", tma_tensor_fc1_activation_1_sf, work_tile_info,
                    )

                    gA_mkl = cute.local_tile(
                        real_a,
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    gSFA_mkl = cute.local_tile(
                        real_sfa,
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    tCgA = thr_mma.partition_A(gA_mkl)
                    tCgSFA = thr_mma.partition_A(gSFA_mkl)

                    tAsA, tAgA = cpasync.tma_partition(
                        tma_atom_fc1_activation_1,
                        block_in_cluster_coord_vmnk[2],
                        a_cta_layout,
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(tCgA, 0, 3),
                    )
                    tAsSFA, tAgSFA = cpasync.tma_partition(
                        tma_atom_fc1_activation_1_sf,
                        block_in_cluster_coord_vmnk[2],
                        sfa_cta_layout,
                        cute.group_modes(sSFA, 0, 3),
                        cute.group_modes(tCgSFA, 0, 3),
                    )
                    tAsSFA = cute.filter_zeros(tAsSFA)
                    tAgSFA = cute.filter_zeros(tAgSFA)

                    mma_tile_m = work_tile_info.tile_m_idx // cute.size(
                        tiled_mma.thr_id.shape
                    )
                    tAgA_slice = tAgA[(None, mma_tile_m, None, 0)]
                    tAgSFA_slice = tAgSFA[(None, mma_tile_m, None, 0)]

                    a_producer.reset()
                    peek_a_empty_status = cutlass.Boolean(0)
                    if cutlass.const_expr(not self.ab_direct_wait):
                        peek_a_empty_status = a_producer.try_acquire()

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=self.mma_k_unroll):
                        if cutlass.const_expr(self.fc1_prefix_tiles):
                            if k_tile == cutlass.Int32(self.fc1_prefix_tiles):
                                full = ext.fc1_ready_counter_pointer + ext._counter_slot(work_tile_info)
                                spin_wait(full, lambda value: value >= work_tile_info.valid_tokens_in_cluster_tile)
                                cute.arch.fence_proxy("async.global")
                        # Producer-side backpressure: TMA-A blocked waiting for the
                        # MMA to free an A SMEM slot. First k-tile only (later tiles
                        # overlap via peek-ahead). Complements mma_ab_operand_wait.
                        if _iket_active:
                            iket.range_push("tma_a_buf_acquire_wait")
                        handle = a_producer.acquire_and_advance(
                            peek_a_empty_status
                        )
                        if _iket_active:
                            iket.range_pop()  # tma_a_buf_acquire_wait
                        peek_a_empty_status = cutlass.Boolean(not self.ab_direct_wait)
                        if cutlass.const_expr(not self.ab_direct_wait):
                            if handle.count + 1 < k_tile_cnt:
                                peek_a_empty_status = a_producer.try_acquire()
                        matrix_barrier = handle.barrier
                        scale_barrier = handle.barrier
                        if cutlass.const_expr(self.separate_scale_barrier):
                            scale_barrier = storage.b_full_mbar_ptr.data_ptr() + handle.index
                        cute.copy(
                            tma_atom_fc1_activation_1,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=matrix_barrier,
                            tma_desc_ptr=desc_ptr_a,
                            mcast_mask=a_full_mcast_mask,
                            **a_cache_options,
                        )
                        cute.copy(
                            tma_atom_fc1_activation_1_sf,
                            tAgSFA_slice[(None, handle.count)],
                            tAsSFA[(None, handle.index)],
                            tma_bar_ptr=scale_barrier,
                            tma_desc_ptr=desc_ptr_sfa,
                            mcast_mask=sfa_full_mcast_mask,
                            **a_cache_options,
                        )
                else:
                    # fc2 phase A-side: load fc1_output (M=tokens) + wait for fc1 done
                    if _iket_active:
                        iket.range_push("tma_token_fc2")
                    counter_slot = (
                        work_tile_info.cumulative_token_block_count
                        + work_tile_info.tile_m_idx // cutlass.Int32(self.epilogue._atom_thr_size)
                    )
                    counter_ptr = fc1_done_counter.iterator + counter_slot
                    if _iket_active:
                        iket.range_push("tma_token_fc2_a_wait")
                    spin_wait(
                        counter_ptr,
                        lambda v: v >= fc2_spin_threshold,
                        peek_status=work_tile_info.peek_ready,
                        sleep_cycles=20,
                    )
                    if _iket_active:
                        iket.range_pop()
                    cute.arch.load(counter_ptr, counter_ptr.dtype, sem="acquire", scope="gpu")
                    cute.arch.fence_proxy("async")
                    cute.arch.fence_proxy("async.global")

                    k_tile_cnt = k_tile_cnt_fc2
                    real_a, desc_ptr_a = ext.get_gmem_tensor(
                        "fc2_activation", tma_tensor_fc2_activation, work_tile_info,
                    )
                    real_sfa, desc_ptr_sfa = ext.get_gmem_tensor(
                        "fc2_activation_sf", tma_tensor_fc2_activation_sf, work_tile_info,
                    )

                    gA_mkl = cute.local_tile(
                        real_a,
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    gSFA_mkl = cute.local_tile(
                        real_sfa,
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    tCgA = thr_mma.partition_A(gA_mkl)
                    tCgSFA = thr_mma.partition_A(gSFA_mkl)

                    tAsA, tAgA = cpasync.tma_partition(
                        tma_atom_fc2_activation,
                        block_in_cluster_coord_vmnk[2],
                        a_cta_layout,
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(tCgA, 0, 3),
                    )
                    tAsSFA, tAgSFA = cpasync.tma_partition(
                        tma_atom_fc2_activation_sf,
                        block_in_cluster_coord_vmnk[2],
                        sfa_cta_layout,
                        cute.group_modes(sSFA, 0, 3),
                        cute.group_modes(tCgSFA, 0, 3),
                    )
                    tAsSFA = cute.filter_zeros(tAsSFA)
                    tAgSFA = cute.filter_zeros(tAgSFA)

                    # Ring views already start at the current MMA tile.
                    mma_tile_m = cutlass.Int32(0)
                    if cutlass.const_expr(not self.ring_slots):
                        mma_tile_m = work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape)
                    tAgA_slice = tAgA[(None, mma_tile_m, None, 0)]
                    tAgSFA_slice = tAgSFA[(None, mma_tile_m, None, 0)]

                    a_producer.reset()
                    peek_a_empty_status = cutlass.Boolean(0)
                    if cutlass.const_expr(not self.ab_direct_wait):
                        peek_a_empty_status = a_producer.try_acquire()

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=self.mma_k_unroll):
                        # Producer-side backpressure: TMA-A blocked waiting for the
                        # MMA to free an A SMEM slot. First k-tile only (later tiles
                        # overlap via peek-ahead). Complements mma_ab_operand_wait.
                        if _iket_active:
                            iket.range_push("tma_a_buf_acquire_wait")
                        handle = a_producer.acquire_and_advance(
                            peek_a_empty_status
                        )
                        if _iket_active:
                            iket.range_pop()  # tma_a_buf_acquire_wait
                        peek_a_empty_status = cutlass.Boolean(not self.ab_direct_wait)
                        if cutlass.const_expr(not self.ab_direct_wait):
                            if handle.count + 1 < k_tile_cnt:
                                peek_a_empty_status = a_producer.try_acquire()
                        matrix_barrier = handle.barrier
                        scale_barrier = handle.barrier
                        if cutlass.const_expr(self.separate_scale_barrier):
                            scale_barrier = storage.b_full_mbar_ptr.data_ptr() + handle.index
                        cute.copy(
                            tma_atom_fc2_activation,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=matrix_barrier,
                            tma_desc_ptr=desc_ptr_a,
                            mcast_mask=a_full_mcast_mask,
                            **a_cache_options,
                        )
                        cute.copy(
                            tma_atom_fc2_activation_sf,
                            tAgSFA_slice[(None, handle.count)],
                            tAsSFA[(None, handle.index)],
                            tma_bar_ptr=scale_barrier,
                            tma_desc_ptr=desc_ptr_sfa,
                            mcast_mask=sfa_full_mcast_mask,
                            **a_cache_options,
                        )

                if _iket_active:
                    iket.range_pop()
                work_tile_info = sched_consumer.consume_work()

            a_producer.tail()

        # ── TMA-B warp (warp 6) ─────────────────────────────────────────────
        if cutlass.const_expr(not self.dedicated_scale_warp) and (warp_idx == self.tma_b_warp_id):
            if cutlass.const_expr(self.epi_reg_cnt is not None):
                cute.arch.setmaxregister_decrease(self.task_reg_cnt)
            _iket_active = (tidx == cutlass.Int32(192))
            b_full_mcast_mask = None
            sfb_full_mcast_mask = None
            if cutlass.const_expr(self.is_b_mcast or use_2cta_instrs):
                b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
                )
                sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_sfb_vmnk,
                    block_in_cluster_coord_sfb_vmnk,
                    mcast_mode=1,
                )

            b_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
            )
            sfb_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
            )

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)

            work_tile_info = sched_consumer.consume_work()

            while work_tile_info.is_valid_tile:
                is_phase_linear1 = (
                    work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
                )

                if is_phase_linear1:
                    # fc1 phase B-side (fc1_weight, N-side GEMM-B)
                    if _iket_active:
                        iket.range_push("tma_weight_fc1")

                    k_tile_cnt = k_tile_cnt_fc1
                    real_b, desc_ptr_b = ext.get_gmem_tensor(
                        "fc1_weight", tma_tensor_weight, work_tile_info,
                    )
                    real_sfb, desc_ptr_sfb = ext.get_gmem_tensor(
                        "fc1_weight_sf", tma_tensor_fc1_weight_sf, work_tile_info,
                    )

                    fc1_b_slice_n = work_tile_info.tile_n_idx
                    if cutlass.const_expr(not self.gate_up_interleaved):
                        # Tile t pairs gate rows [t*N/2, +N/2) (V=0 CTA) with up rows [I + t*N/2, +N/2) (V=1 CTA).
                        half_tile_n = self.mma_tiler[1] // 2
                        gate_up_half_n = self.static_expert_shape[1] // 2
                        fc1_tile_odd_rows = (
                            work_tile_info.tile_n_idx % cutlass.Int32(2)
                        ) * cutlass.Int32(half_tile_n)
                        fc1_b_slice_n = work_tile_info.tile_n_idx // cutlass.Int32(2)
                        real_b = cute.domain_offset(
                            (
                                mma_tile_coord_v * cutlass.Int32(gate_up_half_n - half_tile_n)
                                + fc1_tile_odd_rows,
                                0,
                                0,
                            ),
                            real_b,
                        )
                        # SFB is multicast: the CTAs in the upper half of the cluster M load the up rows.
                        sfb_is_up_half = block_in_cluster_coord_sfb_vmnk[1] // cutlass.Int32(
                            self.cluster_shape_mn[0] // 2
                        )
                        real_sfb = cute.domain_offset(
                            (
                                sfb_is_up_half * cutlass.Int32(gate_up_half_n - half_tile_n)
                                + fc1_tile_odd_rows,
                                0,
                                0,
                            ),
                            real_sfb,
                        )

                    # N-K tiling for N-side weight (N=intermediate, K=hidden).
                    gB_nkl = cute.local_tile(
                        real_b,
                        cute.slice_(self.mma_tiler, (0, None, None)),
                        (None, None, None),
                    )
                    gSFB_nkl = cute.local_tile(
                        real_sfb,
                        cute.slice_(self.mma_tiler_sfb, (0, None, None)),
                        (None, None, None),
                    )

                    tCgB = thr_mma.partition_B(gB_nkl)
                    tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

                    tBsB, tBgB = cpasync.tma_partition(
                        tma_atom_weight,
                        block_in_cluster_coord_vmnk[1],
                        b_cta_layout,
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(tCgB, 0, 3),
                    )
                    tBsSFB, tBgSFB = cpasync.tma_partition(
                        tma_atom_fc1_weight_sf,
                        block_in_cluster_coord_sfb_vmnk[1],
                        sfb_cta_layout,
                        cute.group_modes(sSFB, 0, 3),
                        cute.group_modes(tCgSFB, 0, 3),
                    )
                    tBsSFB = cute.filter_zeros(tBsSFB)
                    tBgSFB = cute.filter_zeros(tBgSFB)

                    # Use tile_n_idx for N-side weight: invariant across token blocks.
                    tBgB_slice = tBgB[(None, fc1_b_slice_n, None, 0)]
                    tBgSFB_slice = tBgSFB[(None, fc1_b_slice_n, None, 0)]

                    b_producer.reset()
                    peek_b_empty_status = cutlass.Boolean(0)
                    if cutlass.const_expr(not self.ab_direct_wait):
                        peek_b_empty_status = b_producer.try_acquire()

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=self.mma_k_unroll):
                        # Producer-side backpressure: TMA-B blocked waiting for the
                        # MMA to free a B SMEM slot. First k-tile only (later tiles
                        # overlap via peek-ahead). Complements mma_ab_operand_wait.
                        if _iket_active:
                            iket.range_push("tma_b_buf_acquire_wait")
                        handle = b_producer.acquire_and_advance(
                            peek_b_empty_status
                        )
                        if _iket_active:
                            iket.range_pop()  # tma_b_buf_acquire_wait
                        peek_b_empty_status = cutlass.Boolean(not self.ab_direct_wait)
                        if cutlass.const_expr(not self.ab_direct_wait):
                            if handle.count + 1 < k_tile_cnt:
                                peek_b_empty_status = b_producer.try_acquire()
                        matrix_barrier = handle.barrier
                        scale_barrier = handle.barrier
                        if cutlass.const_expr(self.separate_scale_barrier):
                            matrix_barrier = storage.a_full_mbar_ptr.data_ptr() + handle.index
                        cute.copy(
                            tma_atom_weight,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=matrix_barrier,
                            tma_desc_ptr=desc_ptr_b,
                            mcast_mask=b_full_mcast_mask,
                            **(b_cache_options if b_cache_options else {"cache_policy": cutlass.Int64(_TMA_L2_EVICT_LAST)}),
                        )
                        cute.copy(
                            tma_atom_fc1_weight_sf,
                            tBgSFB_slice[(None, handle.count)],
                            tBsSFB[(None, handle.index)],
                            tma_bar_ptr=scale_barrier,
                            tma_desc_ptr=desc_ptr_sfb,
                            mcast_mask=sfb_full_mcast_mask,
                            **(b_cache_options if b_cache_options else {"cache_policy": cutlass.Int64(_TMA_L2_EVICT_LAST)}),
                        )
                else:
                    # fc2 phase B-side: load fc2_weight (N=hidden)
                    if _iket_active:
                        iket.range_push("tma_weight_fc2")
                    k_tile_cnt = k_tile_cnt_fc2
                    real_b, desc_ptr_b = ext.get_gmem_tensor(
                        "fc2_weight", tma_tensor_fc2_weight, work_tile_info,
                    )
                    real_sfb, desc_ptr_sfb = ext.get_gmem_tensor(
                        "fc2_weight_sf", tma_tensor_fc2_weight_sf, work_tile_info,
                    )

                    gB_nkl = cute.local_tile(
                        real_b,
                        cute.slice_(self.mma_tiler, (0, None, None)),
                        (None, None, None),
                    )
                    gSFB_nkl = cute.local_tile(
                        real_sfb,
                        cute.slice_(self.mma_tiler_sfb, (0, None, None)),
                        (None, None, None),
                    )
                    tCgB = thr_mma.partition_B(gB_nkl)
                    tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

                    tBsB, tBgB = cpasync.tma_partition(
                        tma_atom_fc2_weight,
                        block_in_cluster_coord_vmnk[1],
                        b_cta_layout,
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(tCgB, 0, 3),
                    )
                    tBsSFB, tBgSFB = cpasync.tma_partition(
                        tma_atom_fc2_weight_sf,
                        block_in_cluster_coord_sfb_vmnk[1],
                        sfb_cta_layout,
                        cute.group_modes(sSFB, 0, 3),
                        cute.group_modes(tCgSFB, 0, 3),
                    )
                    tBsSFB = cute.filter_zeros(tBsSFB)
                    tBgSFB = cute.filter_zeros(tBgSFB)

                    # fc2 B-side = fc2_weight (N=hidden)
                    fc2_b_hidden_tile = work_tile_info.tile_n_idx
                    tBgB_slice = tBgB[(None, fc2_b_hidden_tile, None, 0)]
                    tBgSFB_slice = tBgSFB[(None, fc2_b_hidden_tile, None, 0)]

                    b_producer.reset()
                    peek_b_empty_status = cutlass.Boolean(0)
                    if cutlass.const_expr(not self.ab_direct_wait):
                        peek_b_empty_status = b_producer.try_acquire()

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=self.mma_k_unroll):
                        # Producer-side backpressure: TMA-B blocked waiting for the
                        # MMA to free a B SMEM slot. First k-tile only (later tiles
                        # overlap via peek-ahead). Complements mma_ab_operand_wait.
                        if _iket_active:
                            if k_tile == 0:
                                iket.range_push("tma_b_buf_acquire_wait")
                        handle = b_producer.acquire_and_advance(
                            peek_b_empty_status
                        )
                        if _iket_active:
                            if k_tile == 0:
                                iket.range_pop()  # tma_b_buf_acquire_wait
                        peek_b_empty_status = cutlass.Boolean(not self.ab_direct_wait)
                        if cutlass.const_expr(not self.ab_direct_wait):
                            if handle.count + 1 < k_tile_cnt:
                                peek_b_empty_status = b_producer.try_acquire()
                        matrix_barrier = handle.barrier
                        scale_barrier = handle.barrier
                        if cutlass.const_expr(self.separate_scale_barrier):
                            matrix_barrier = storage.a_full_mbar_ptr.data_ptr() + handle.index
                        cute.copy(
                            tma_atom_fc2_weight,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=matrix_barrier,
                            tma_desc_ptr=desc_ptr_b,
                            mcast_mask=b_full_mcast_mask,
                            **(b_cache_options if b_cache_options else {"cache_policy": cutlass.Int64(_TMA_L2_EVICT_LAST)}),
                        )
                        cute.copy(
                            tma_atom_fc2_weight_sf,
                            tBgSFB_slice[(None, handle.count)],
                            tBsSFB[(None, handle.index)],
                            tma_bar_ptr=scale_barrier,
                            tma_desc_ptr=desc_ptr_sfb,
                            mcast_mask=sfb_full_mcast_mask,
                            **(b_cache_options if b_cache_options else {"cache_policy": cutlass.Int64(_TMA_L2_EVICT_LAST)}),
                        )
                if _iket_active:
                    iket.range_pop()
                work_tile_info = sched_consumer.consume_work()

            b_producer.tail()

        # ════════════════════════════════════════════════════════════════════
        # MMA warp (warp 4)
        # ════════════════════════════════════════════════════════════════════
        #
        # Both phases share tiled_mma and TMEM; only K-tile count differs.
        if warp_idx == self.mma_warp_id:
            if cutlass.const_expr(self.epi_reg_cnt is not None):
                cute.arch.setmaxregister_decrease(self.task_reg_cnt)
            _iket_active = (tidx == cutlass.Int32(128))

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)

            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_base = cute.make_tensor(acc_tmem_ptr, acc_fake.layout)

            # SFA TMEM tensor (placed after the acc cols).
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # SFB TMEM tensor (after acc + SFA cols).
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            (
                tiled_copy_s2t_sfa,
                tCsSFA_compact_s2t,
                tCtSFA_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            (
                tiled_copy_s2t_sfb,
                tCsSFB_compact_s2t,
                tCtSFB_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_pipeline_stages
            )

            work_tile_info = sched_consumer.consume_work()

            while work_tile_info.is_valid_tile:
                is_phase_linear1 = (
                    work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
                )
                # Prebind k_tile_cnt due to DSL AST.
                k_tile_cnt = cutlass.Int32(0)
                if is_phase_linear1:
                    k_tile_cnt = k_tile_cnt_fc1
                    if _iket_active:
                        iket.range_push("mma_fc1")
                else:
                    k_tile_cnt = k_tile_cnt_fc2
                    if _iket_active:
                        iket.range_push("mma_fc2")

                acc_stage_index = acc_producer_state.phase ^ 1
                if cutlass.const_expr(not self.overlapping_accum):
                    acc_stage_index = acc_producer_state.index

                if is_leader_cta:
                    tCtAcc = acc_base[(None, None, None, acc_stage_index)]

                    if _iket_active:
                        iket.range_push("mma_acc_acquire")
                    a_consumer.reset()
                    b_consumer.reset()
                    peek_a_full_status = cutlass.Boolean(not self.ab_direct_wait)
                    peek_b_full_status = cutlass.Boolean(not self.ab_direct_wait)
                    if k_tile_cnt > 0:
                        if cutlass.const_expr(not self.ab_direct_wait):
                            peek_a_full_status = a_consumer.try_wait()
                            peek_b_full_status = b_consumer.try_wait()
                        acc_pipeline.producer_acquire(acc_producer_state)
                    if _iket_active:
                        iket.range_pop()

                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=self.mma_k_unroll):
                        # Isolate the real AB-operand stall: the initial k-tile wait
                        # for A/B to arrive from the TMA warps. Later k-tiles overlap
                        # with MMA compute via the peek-ahead pipeline, so only the
                        # first tile's wait reflects true operand-arrival latency.
                        if _iket_active:
                            iket.range_push("mma_ab_operand_wait")
                        scale_a, scale_b = tCtSFA, tCtSFB
                        copy_a, copy_b = tCtSFA_compact_s2t, tCtSFB_compact_s2t
                        if cutlass.const_expr(self.rotate_scale_tmem):
                            # The 32 reserved TMEM columns hold two disjoint 4+8-column scale slots.
                            offset = (k_tile & cutlass.Int32(1)) * cutlass.Int32(self.num_sfa_tmem_cols + self.num_sfb_tmem_cols)
                            ptr_a = acc_tmem_ptr + self.num_accumulator_tmem_cols + offset
                            ptr_b = ptr_a + self.num_sfa_tmem_cols
                            scale_a = cute.make_tensor(cute.recast_ptr(ptr_a, dtype=self.sf_dtype), tCtSFA_layout)
                            scale_b = cute.make_tensor(cute.recast_ptr(ptr_b, dtype=self.sf_dtype), tCtSFB_layout)
                            copy_a = cute.make_tensor(cute.recast_ptr(ptr_a, dtype=copy_a.element_type), copy_a.layout)
                            copy_b = cute.make_tensor(cute.recast_ptr(ptr_b, dtype=copy_b.element_type), copy_b.layout)
                        if cutlass.const_expr(self.separate_scale_barrier):
                            handle_b = b_consumer.wait_and_advance(peek_b_full_status)
                            cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t[(None, None, None, None, handle_b.index)], copy_a)
                            cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[(None, None, None, None, handle_b.index)], copy_b)
                            if cutlass.const_expr(self.dedicated_scale_warp):
                                handle_b.release()
                            handle_a = a_consumer.wait_and_advance(peek_a_full_status)
                        elif cutlass.const_expr(self.early_weight_scale):
                            handle_b = b_consumer.wait_and_advance(peek_b_full_status)
                            cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[(None, None, None, None, handle_b.index)], copy_b)
                            handle_a = a_consumer.wait_and_advance(peek_a_full_status)
                        else:
                            handle_a = a_consumer.wait_and_advance(peek_a_full_status)
                            handle_b = b_consumer.wait_and_advance(peek_b_full_status)
                        if _iket_active:
                            iket.range_pop()  # mma_ab_operand_wait
                        peek_a_full_status = cutlass.Boolean(not self.ab_direct_wait)
                        peek_b_full_status = cutlass.Boolean(not self.ab_direct_wait)
                        if cutlass.const_expr(not self.ab_direct_wait):
                            if handle_a.count + 1 < k_tile_cnt:
                                peek_a_full_status = a_consumer.try_wait()
                                peek_b_full_status = b_consumer.try_wait()

                        if cutlass.const_expr(not self.separate_scale_barrier):
                            cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t[(None, None, None, None, handle_a.index)], copy_a)
                        if cutlass.const_expr(not self.early_weight_scale and not self.separate_scale_barrier):
                            cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[(None, None, None, None, handle_b.index)], copy_b)

                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            [tCrA[(None, None, None, handle_a.index)], scale_a],
                            [tCrB[(None, None, None, handle_b.index)], scale_b],
                            tCtAcc,
                        )
                        handle_a.release()
                        if cutlass.const_expr(not self.dedicated_scale_warp):
                            handle_b.release()

                    if k_tile_cnt > 0:
                        acc_pipeline.producer_commit(acc_producer_state)
                if k_tile_cnt > 0:
                    acc_producer_state.advance()

                if _iket_active:
                    iket.range_pop()

                work_tile_info = sched_consumer.consume_work()

            acc_pipeline.producer_tail(acc_producer_state)

        # Each epilogue warp drains its bulk writes and participates in
        # task_tile_boundary_bar before changing FC1/FC2 roles.
        if cutlass.const_expr(self.share_epi_staging):
            epi_arena = smem.allocate(self.epi_storage_bytes, byte_alignment=128)
        sD = None
        if cutlass.const_expr(not self.use_stg_fc1):
            if cutlass.const_expr(self.share_epi_staging):
                sD = cute.make_tensor(cute.recast_ptr(epi_arena, d_smem_layout_staged.inner, dtype=self.fc1_output_dtype),
                                      d_smem_layout_staged.outer)
            else:
                sD = smem.allocate_tensor(element_type=self.fc1_output_dtype, layout=d_smem_layout_staged.outer,
                                          byte_alignment=128, swizzle=d_smem_layout_staged.inner)

        # ── sC SMEM for TMA stores of raw gate/up training outputs ──
        sC = None
        if cutlass.const_expr(self.generate_c and not self.use_stg_fc1_c):
            if cutlass.const_expr(self.share_epi_staging):
                c_base = cute.recast_ptr(epi_arena, dtype=cutlass.Uint8) + self.fc1_d_bytes
                sC = cute.make_tensor(cute.recast_ptr(c_base, c_smem_layout_staged.inner, dtype=self.epilogue._c_dtype),
                                      c_smem_layout_staged.outer)
            else:
                sC = smem.allocate_tensor(element_type=self.epilogue._c_dtype, layout=c_smem_layout_staged.outer,
                                          byte_alignment=128, swizzle=c_smem_layout_staged.inner)

        # ── sFC2 SMEM (FC2 bulk-store staging; fc2_use_bulk only) ──
        if cutlass.const_expr(self.epilogue.fc2_needs_staging):
            fc2_layout = self.epilogue.fc2_tma_staged_smem_layout(self.epilogue.fc2_tma_stages)
            if cutlass.const_expr(self.share_epi_staging):
                sFC2 = cute.make_tensor(cute.recast_ptr(epi_arena, dtype=self.epilogue._fc2_wire_dtype), fc2_layout)
            else:
                sFC2 = smem.allocate_tensor(element_type=self.epilogue._fc2_wire_dtype, layout=fc2_layout,
                                            byte_alignment=128)

        # ── sRED SMEM (in-kernel reduce OR warp-coalesced peer-write transpose) ──
        if cutlass.const_expr(self.epilogue.fc2_reduce_coalesce or self.epilogue.fc2_peer_coalesce):
            sRED = smem.allocate_tensor(
                element_type=cutlass.BFloat16,
                layout=self.epilogue.fc2_reduce_smem_layout(),
                byte_alignment=128,
            )

        # ════════════════════════════════════════════════════════════════════
        # Epilogue warps (warps 0-3)
        # ════════════════════════════════════════════════════════════════════
        #
        # Fully delegated to ``self.epilogue.run(...)`` -- the epilogue owns
        # the entire 2-phase task-tile loop.
        if warp_idx < self.mma_warp_id:
            if cutlass.const_expr(self.epi_reg_cnt is not None):
                cute.arch.setmaxregister_increase(self.epi_reg_cnt)
            epi_warp_idx = warp_idx

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_tensor = cute.make_tensor(acc_tmem_ptr, acc_fake.layout)

            #acc_tensor = cute.make_tensor(
            #    acc_tmem_ptr,
            #    cute.make_layout(
            #        (((128, self.cta_tile_shape_mnk[1]), 1),),
            #        stride=(((1 << 16, 1), 0),),
            #    ),
            #)

            # Build common kwargs shared by both epilogue flavours.
            if cutlass.const_expr(self.generate_c):
                _smem_c_raw_arg = sC
                _tma_atom_c_arg = tma_atom_c
                _gmem_c_arg = tma_tensor_c
            else:
                _smem_c_raw_arg = None
                _tma_atom_c_arg = None
                _gmem_c_arg = None
            if cutlass.const_expr(self.use_stg_fc1):
                _gmem_fc1_output_arg = fc1_output_gemm
            else:
                _gmem_fc1_output_arg = tma_tensor_fc1_output
            _run_kwargs = dict(
                tmem_acc_tensor=acc_tensor,
                acc_pipeline=acc_pipeline,
                sched_consumer=sched_consumer,
                sched_ext=ext,
                smem_fc1_output_buffer=sD,
                tma_atom_fc1_output=tma_atom_fc1_output,
                gmem_fc1_output=_gmem_fc1_output_arg,
                gmem_fc1_output_sf=fc1_output_sf_gemm,
                gmem_topk_scores=topk_scores,
                gmem_fc2_output=fc2_output_gemm,
                gmem_fc1_done_counter=fc1_done_counter,
                smem_c_buffer=_smem_c_raw_arg,
                tma_atom_c=_tma_atom_c_arg,
                gmem_c=_gmem_c_arg,
                warp_idx=epi_warp_idx,
                tidx=tidx,
                alpha=cutlass.Float32(1.0),
                norm_const=cutlass.Float32(1.0),
            )

            _run_extra = {}
            if cutlass.const_expr(post_act_columns is not None and not getattr(self, "retired_dw2_columns", False)):
                _run_extra["post_act_columns"] = post_act_columns
            if cutlass.const_expr(fc2_output_sf is not None):
                _run_extra["gmem_fc2_output_sf"] = fc2_output_sf
            if cutlass.const_expr(self.epilogue.fc2_needs_staging):
                # Both bulk paths stage into sFC2; only the dispatch TMASTG path
                # also needs the TMA atom + local-pool tensor (UBLK peer-writes).
                _run_extra["smem_fc2_tma_buffer"] = sFC2
            if cutlass.const_expr(self.epilogue.fc2_use_tma):
                _run_extra["tma_atom_fc2_output"] = tma_atom_fc2_output
                _run_extra["gmem_fc2_tma_output"] = fc2_tma_output
            if cutlass.const_expr(self.epilogue.fc2_reduce_coalesce or self.epilogue.fc2_peer_coalesce):
                _run_extra["smem_fc2_reduce_buffer"] = sRED
            if cutlass.const_expr(self.enable_token_comm):
                # MegaMoE (push model): bridge next's TokenComm accessors + peer mapper into
                # the epilogue's Fc2OutputDest peer-store expectations.
                _epi_comm = _EpilogueCommView(
                    token_src_metadata=self.token_comm.token_src_metadata_tensor(
                        self._mega_device_workspace
                    ),
                    combine_output=mega_pre_reduced_activation,
                    peer_rank_ptr_mapper=mega_peer_rank_ptr_mapper,
                    fc2_output_sf=self.token_comm.fc2_activation_sf_tensor(self._mega_device_workspace),
                    fc2_done_counter=self.token_comm.fc2_done_counter_tensor(self._mega_device_workspace),
                    fc2_output_workspace=self.token_comm.fc2_activation_tensor(self._mega_device_workspace),
                )
                self.epilogue.run(**_run_kwargs, **_run_extra, token_comm_args=_epi_comm)
            elif cutlass.const_expr(token_comm_args is not None):
                self.epilogue.run(
                    **_run_kwargs, **_run_extra, token_comm_args=token_comm_args
                )
            else:
                self.epilogue.run(**_run_kwargs, **_run_extra)

            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)
            if cutlass.const_expr(self.enable_token_comm):
                cute.arch.fence_acq_rel_sys()

        # ════════════════════════════════════════════════════════════════════
        # Dispatch warps hook (warps 8-11; MegaMoE-only)
        # ════════════════════════════════════════════════════════════════════
        #
        # ``enable_token_comm=False`` → warps 8-11 don't exist (threads_per_cta
        # = 256), so the guard is const_expr-eliminated in the lean path.
        if cutlass.const_expr(self.enable_token_comm):
            if cutlass.const_expr(getattr(self, "retired_gemm_columns", "off") != "off"):
                worker_warps = cutlass.const_expr(self.retired_gemm_warps)
                first_warp = cutlass.const_expr(8 - worker_warps)
                worker_ctas = cutlass.const_expr(self.launch_cluster_count * _mega_cluster_size)
                retired_slab, retired_barriers = None, None
                retired_b_slab, retired_a_slices = None, 0
                if cutlass.const_expr(self.retired_gemm_smem):
                    if cutlass.const_expr(mixed_prefetch):
                        if warp_idx < 8:
                            cute.arch.barrier(barrier_id=13, number_of_threads=256)
                            if tidx == 0:
                                for peer in cutlass.range_constexpr(_mega_cluster_size):
                                    cute.arch.mbarrier_arrive(retire_bar, peer)
                            cute.arch.mbarrier_wait(retire_bar, 0)
                        retired_slab = cute.make_ptr(cutlass.BFloat16, operand_arena.toint(), cute.AddressSpace.smem, assumed_align=128)
                        retired_barriers = cute.make_ptr(cutlass.Int64, sSFA.iterator.toint(), cute.AddressSpace.smem, assumed_align=8)
                    else:
                        # Keep the B-ring prefix for mbarriers. Its remaining
                        # bytes can hold worker slices that do not fit in A.
                        retired_a_slices = cutlass.const_expr(cute.cosize(a_smem_layout_staged.outer) * self.a_dtype.width // 8 // 8192)
                        if cutlass.const_expr(retired_a_slices < worker_warps):
                            retired_b_bytes = cutlass.const_expr(cute.cosize(b_smem_layout_staged.outer) * self.b_smem_dtype.width // 8)
                            if cutlass.const_expr(128 + (worker_warps - retired_a_slices) * 8192 > retired_b_bytes):
                                raise ValueError("The drained A and B rings cannot hold the X worker slices and barriers.")
                            retired_b_slab = cute.make_ptr(cutlass.BFloat16, sB.iterator.toint() + 128,
                                                          cute.AddressSpace.smem, assumed_align=128)
                        if (warp_idx < 8):
                            # The scheduler and every GEMM producer/consumer must drain
                            # before replacing the A/B rings. Dispatch warps use their own staging.
                            cute.arch.barrier(barrier_id=13, number_of_threads=256)
                        retired_slab = cute.make_ptr(cutlass.BFloat16, sA.iterator.toint(), cute.AddressSpace.smem, assumed_align=128)
                        retired_barriers = cute.make_ptr(cutlass.Int64, sB.iterator.toint(), cute.AddressSpace.smem, assumed_align=8)
                if (warp_idx >= first_warp) & (warp_idx < 8):
                    if cutlass.const_expr(self.retired_x_columns):
                        if cutlass.const_expr(self.retired_gemm_trace):
                            self.token_comm.stamp_operand_event(3, warp_idx * cutlass.Int32(2), 1)
                        if cutlass.const_expr(epi_slices):
                            # Each of these buffers is distinct and its stores have
                            # drained at the epilogue tile boundary before retirement.
                            worker = warp_idx - cutlass.Int32(first_warp)
                            private_address = retired_slab.toint() + worker * cutlass.Int32(2 * 32 * retired_width * 2)
                            if cutlass.const_expr(retired_width == 128 and ab_workers < worker_warps):
                                if worker >= cutlass.Int32(ab_workers):
                                    index = worker - cutlass.Int32(ab_workers)
                                    private_address = sD.iterator.toint() + index * cutlass.Int32(16384)
                                if cutlass.const_expr(ab_workers + d_workers < worker_warps):
                                    if worker >= cutlass.Int32(ab_workers + d_workers):
                                        index = worker - cutlass.Int32(ab_workers + d_workers)
                                        private_address = sC.iterator.toint() + index * cutlass.Int32(16384)
                            retired_slab = cute.make_ptr(cutlass.BFloat16, private_address, cute.AddressSpace.smem, assumed_align=128)
                        self.save_x_columns(
                            x_col_data, x_col_sf, _mega_linear_cta_idx, worker_ctas, worker_warps, first_warp,
                            retired_slab=retired_slab, retired_barriers=retired_barriers,
                            retired_stages=2 if cutlass.const_expr(mixed_prefetch) else 1,
                            retired_b_slab=retired_b_slab, retired_a_slices=retired_a_slices, width=retired_width, private_slab=epi_slices,
                        )
                        if cutlass.const_expr(self.retired_gemm_trace):
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.sync_warp()
                            self.token_comm.stamp_operand_event(3, warp_idx * cutlass.Int32(2) + cutlass.Int32(1), 1)
                    if cutlass.const_expr(self.retired_dw2_columns):
                        worker = _mega_linear_cta_idx * cutlass.Int32(worker_warps) + warp_idx - cutlass.Int32(first_warp)
                        self.save_retired_fc2_columns(
                            worker, worker_ctas * worker_warps, fc1_output_gemm, fc1_output_sf_gemm,
                            fc1_done_counter, fc2_spin_threshold, post_act_columns,
                        )
            if cutlass.const_expr(getattr(self, "column_warps", 0)):
                if warp_idx > self.dispatch_warp_id[-1]:
                    self.token_comm.wait_for_sizes_ready(self._mega_device_workspace)
                    self.save_x_columns(
                        x_col_data, x_col_sf, _mega_linear_cta_idx, self.launch_cluster_count * _mega_cluster_size,
                        self.column_warps, self.dispatch_warp_id[-1] + 1,
                    )
            if (warp_idx >= self.dispatch_warp_id[0]) & (warp_idx < self.threads_per_cta // 32 - getattr(self, "column_warps", 0)):
                if cutlass.const_expr(self.epi_reg_cnt is not None):
                    cute.arch.setmaxregister_decrease(self.task_reg_cnt)
                lane_idx_for_dispatch = cute.arch.lane_idx()
                if cutlass.const_expr(self.token_back_standalone):
                    if warp_idx < self.token_back_warp_id[0]:
                        self.token_comm_hook_dispatch_warp_body(
                            token_comm_args,
                            token_comm_storage,
                            warp_idx=warp_idx,
                            lane_idx=lane_idx_for_dispatch,
                            tidx=tidx,
                        )
                    else:
                        self.token_comm_hook_token_back_warp_body(
                            token_comm_args,
                            token_comm_storage,
                            warp_idx=warp_idx,
                            lane_idx=lane_idx_for_dispatch,
                            tidx=tidx,
                        )
                else:
                    self.token_comm_hook_dispatch_warp_body(
                        token_comm_args,
                        token_comm_storage,
                        warp_idx=warp_idx,
                        lane_idx=lane_idx_for_dispatch,
                        tidx=tidx,
                    )

            # ════════════════════════════════════════════════════════════════════
            # Kernel tail hook (MegaMoE-only; lean base = no-op)
            # ════════════════════════════════════════════════════════════════════
            lane_idx = cute.arch.lane_idx()
            self.token_comm_hook_kernel_tail(
                token_comm_args,
                warp_idx=warp_idx,
                lane_idx=lane_idx,
                tidx=tidx,
            )
