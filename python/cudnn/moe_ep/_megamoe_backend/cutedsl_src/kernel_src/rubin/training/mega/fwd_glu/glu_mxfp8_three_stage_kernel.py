# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stage kernels of the single-launch CTA-Sp shared/routed GLU MegaMoE forward on SM107.

One class, three roles over one shared workspace. ``Sm107MegaSharedMoEMxfp8GluCtaSpKernel`` captures the three
stages' kernel arguments and runs them back to back inside one kernel:

* ``dispatch_shared_fc1`` (S1): Router launch (before the CTA-Sp kernel), then the dense
  shared-expert FC1.
* ``routed`` (S2): the routed FC1+FC2; the dedicated comm CTAs (``comm_clusters``) pull every
  routed token (token_in) and push routed FC2 back (token_back). The compute warps leave S2 as
  soon as their own work is done (decoupled S2 -> S3).

The launch is mixed CGA (preferred + fallback clusters) with dedicated comm clusters; both are
required.
* ``combine_shared_fc2`` (S3): the dense shared-expert FC2, then the TokenComm tail and the
  top-k reduce / col-quant launches after the kernel.
"""

import os
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cutlass_dsl import Int32

from ......api import ImplDesc, OptionalRequirement
from ......communication.nvlink_domain.token_comm_deterministic import CtaSpTokenCommDeterministic
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.mxfp8_col_requant import Mxfp8ColRequant
from ......helpers.ptx_helpers import read_globaltimer_ns
from ......helpers.smem_workspace import SmemWorkspace
from ......helpers.utils import ceil_div, round_up
from .....schedulers.contiguous_fc1_scheduler import ContiguousFc1Scheduler
from .....schedulers.fc12_scheduler import BlackwellFusedExtFc12Scheduler
from .glu_mxfp8_fc12_kernel import Sm107Mxfp8GluFc12Kernel
from ..helpers.mega_cta_specialization import MegaCtaSpecializationMixin
from .glu_mxfp8_mega_moe_kernel import Sm107MegaMoEMxfp8GluKernel

ThreeStageRoles = ("dispatch_shared_fc1", "routed", "combine_shared_fc2")

# Per-CTA stage timestamps (CTA_SP_TRACE=1): %globaltimer ns per CTA and slot.
CTA_SP_TRACE_REGION = "rubin.glu_mxfp8.three_stage.cta_sp_trace"
CTA_SP_TRACE_MAX_CTAS = 512
CTA_SP_TRACE_SLOTS = 128
# slot 0 start; 8+w / 24+w / 40+w: warp w leaves S1 / S2 / S3;
# 64+16*stage+w: warp w reaches the stage-end barrier (its own work done).


def cta_sp_trace_enabled() -> bool:
    """CTA_SP_TRACE=1: stamp per-CTA stage times. Off (default): no trace code and no trace region."""
    return os.environ.get("CTA_SP_TRACE", "0") == "1"


class Sm107GluThreeStageKernel(MegaCtaSpecializationMixin, Sm107MegaMoEMxfp8GluKernel):
    """One stage of the dispatch+shared-FC1 / routed FC12 / combine+shared-FC2 pipeline.

    The shared expert has the routed expert's hidden and intermediate sizes and
    covers this rank's tokens. Its weights are passed as single-expert tensors.
    """

    # Bytes of each stage's scheduler device-workspace region (atomic work-id counters).
    _SCHED_REGION_BYTES = 1024
    # Named barrier of the compute warps (warps below the transfer warps) at a decoupled stage end.
    _CTA_SP_COMPUTE_BARRIER_ID = 15
    _embeds_sched_region = False
    runtime_shared_tokens = False

    @classmethod
    def impl_desc_require(cls):
        return {
            **super().impl_desc_require(),
            "three_stage_role": str,
            # Workspace shrinking: routed FC1 output in a ring of cluster token blocks.
            "fc1_ring_chunk_blocks": OptionalRequirement(int),
            # Asynchronous TokenComm tail: no cross-rank drain / publish barriers; the last CTA to
            # finish resets the tail space and raises per-rank readiness counters the TopK waits on.
            "cta_sp_tail_async": OptionalRequirement(bool),
        }

    @classmethod
    def from_kwargs(
        cls,
        *,
        three_stage_role: str,
        comm_clusters: int,
        comm_warps: Tuple[int, int],
        comm_stage_depths: Optional[Tuple[int, int]] = None,
        comm_prefer_fallback: bool = False,
        fc1_ring_chunk_blocks: int = 0,
        cta_sp_tail_async: bool = False,
        **kwargs,
    ) -> "Sm107GluThreeStageKernel":
        problem_desc, impl_desc = Sm107MegaMoEMxfp8GluKernel.from_kwargs.__func__(
            lambda problem, impl: (problem, impl), **kwargs
        )
        return cls(
            problem_desc,
            ImplDesc(
                {
                    **impl_desc,
                    **cls.comm_impl_desc_fields(
                        comm_clusters, comm_warps, comm_stage_depths, comm_prefer_fallback
                    ),
                    "three_stage_role": three_stage_role,
                    "fc1_ring_chunk_blocks": int(fc1_ring_chunk_blocks),
                    "cta_sp_tail_async": bool(cta_sp_tail_async),
                }
            ),
        )

    def __init__(self, problem_desc, impl_desc) -> None:
        role = impl_desc["three_stage_role"]
        if role not in ThreeStageRoles:
            raise ValueError(f"three_stage_role must be one of {ThreeStageRoles}, got {role!r}.")
        self.three_stage_role = role
        # Read before the base init, which builds the TokenComm impl_desc from it.
        self.cta_sp_tail_async = bool(impl_desc.get("cta_sp_tail_async") or False)
        self.is_shared_stage = role != "routed"
        # Decoupled S2 -> S3: the compute warps leave the routed stage as soon as their own
        # work is done and run S3 while the transfer warps finish token_back.
        self.cta_sp_transfer_pre_arrive = role == "routed"
        self.cta_sp_transfer_skip_arrive = role == "combine_shared_fc2"
        # One launch runs all stages: each needs its own work-id counters.
        self.sched_work_id_region = f"rubin.glu_mxfp8.three_stage.sched_work_id.{role}"
        if role == "routed":
            self.grouped_scheduler_type = BlackwellFusedExtFc12Scheduler
        # FC1-output ring: read before the base init, which sizes the workspace with it. Every
        # role lays out the same (routed) ring so the stages share one workspace.
        self.fc1_ring_chunk_blocks = int(impl_desc.get("fc1_ring_chunk_blocks") or 0)
        super().__init__(problem_desc, impl_desc)
        # Dedicated communication CTAs (comm_clusters, validated by the mixin): they run the routed
        # token_in/token_back for the whole launch (in the routed stage only); every other CTA runs
        # the three GEMM stages with no remote traffic, and the shared expert reads local x.
        if not self.is_mixed_cga:
            raise NotImplementedError(
                "CTA-Sp requires a mixed-CGA launch (cluster_shape_mnk + fallback_cluster_shape_mnk)."
            )
        if self._dispatch_prologue_experts is not None:
            # The comm CTAs pull every expert; the prologue / streaming split is a GEMM-CTA dispatch knob.
            raise ValueError("CTA-Sp does not support dispatch_prologue_experts / dispatch_streaming_clusters.")
        self.comm_mainloop_in_stage = role == "routed"
        # The shared expert has no routing score: only the routed stage scales FC1 by top-k (the
        # epilogue is built at __call__ time, so overriding the base's True here takes effect).
        self.apply_topk_in_fc1 = not self.is_shared_stage
        if self.reduce_topk_in_kernel:
            raise NotImplementedError("The three-stage pipeline does not support in-kernel top-k reduce.")
        if self.weight_storage_mode != "contiguous":
            # The stages never build a weight-descriptor workspace (compile failed with "Discrete
            # weights require weight_descriptor_workspace", 2026-11-27).
            raise NotImplementedError("CTA-Sp supports only weight_storage_mode='contiguous'.")
        if self.fc2_use_bulk:
            # The bulk FC2 store targets the routed token pool; the shared S3 stage would write its
            # dense FC2 output through it (shared FC2 output entirely wrong, verified 2026-11-26).
            raise NotImplementedError("CTA-Sp does not support fc2_use_bulk.")
        if self.enable_col_quant:
            # The routed pool uses the base col-quant; the shared expert's input gets its own
            # one-expert requant (its weight-gradient GEMM needs token-major x).
            self.shared_col_quant = Mxfp8ColRequant(
                hidden=self.hidden,
                num_experts=1,
                max_total_tokens=self.max_tokens_per_rank,
                quant_type="mxfp8_e4m3" if self.ab_dtype is cutlass.Float8E4M3FN else "mxfp8_e5m2",
                token_padding_block=self.token_padding_block,
                sf_padding_block=self.sf_padding_block,
                dst_k_major=True,
            )
        # With col-quant, the shared col-quant runs inside the CTA-Sp kernel (GEMM CTAs after S3),
        # and the routed col-quant and TopK reduce after the kernel co-run as one PDL chain.
        self.tail_overlap_active = bool(self.enable_col_quant)
        self.inkernel_shared_col_quant = bool(self.enable_col_quant)
        if self.tail_overlap_active:
            # Routed col-quant waits for the kernel and lets TopK co-run; TopK waits for it at exit.
            self.col_quant.pdl, self.col_quant.pdl_wait_start = True, True
            self.col_quant.pdl_trigger, self.col_quant.pdl_wait_end = True, False
            self._topk_reduce.pdl, self._topk_reduce.pdl_wait_start = True, False
            self._topk_reduce.pdl_trigger, self._topk_reduce.pdl_wait_end = False, True
        if self.schedule_mode != "grouped" or self.load_balance_mode == "cluster_launch_control":
            raise NotImplementedError(
                "The three-stage pipeline requires grouped scheduling, single-shape clusters and "
                "static or atomic_counter work ids."
            )

    fc2_read_done_region = "rubin.glu_mxfp8.three_stage.fc2_read_done"

    def _fc1_ring_geometry(self) -> Optional[dict]:
        """Routed FC1-output ring layout, or None when the full token pool backs it.

        Experts are scheduled as chunks of at most ``chunk_blocks`` cluster token blocks, so one
        scheduler group spans at most ``chunk_blocks + (group_hint - 1) // blocks_fc1`` blocks. An
        FC1 tile reuses the slot of the block ``slots`` earlier, whose FC2 tiles then sit in an
        earlier group and hold smaller work ids; that ordering keeps the slot wait deadlock-free.
        A block is one scheduler cluster token tile for every supported shape (2x1, 4x1, mixed CGA
        with an M-only fallback), so a work tile always fills exactly one slot (no wrap split).
        """
        chunk_blocks = getattr(self, "fc1_ring_chunk_blocks", 0)
        if not chunk_blocks:
            return None
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        # The ring block is one scheduler cluster token tile (cta_tile_m x preferred cluster_m rows),
        # the unit of cumulative_token_block_count, of the fc1_ready / fc1_done slots and of
        # _counter_slot. Mixed-CGA fallback clusters map their CTAs into the preferred cluster's tile
        # coordinates, so one logical tile still fills exactly one slot, and it is run by
        # cluster_m x cluster_n CTAs (one preferred cluster or a group of fallback clusters), each of
        # which counts itself once per FC2 tile into fc2_read_done (fc2_read_target below).
        fallback_n = tuple(self.resolved_fallback_cluster_shape_mn)[1] if self.is_mixed_cga else 1
        if self.cluster_shape_mn[1] != 1 or fallback_n != 1 or self.cluster_shape_mn[0] % mma_cta_count != 0:
            raise ValueError(
                "FC1 ring requires cluster_shape_mn == (k * mma CTA count, 1) (and an M-only fallback); "
                f"got {tuple(self.cluster_shape_mn)}."
            )
        cta_tile_m = self.mma_tiler_mnk[0] // mma_cta_count
        block_rows = cta_tile_m * self.cluster_shape_mn[0]
        cluster_tile_n = self.mma_tiler_mnk[1] * self.cluster_shape_mn[1]
        blocks_fc1 = -(-self.static_expert_shape[1] // cluster_tile_n)
        blocks_fc2 = -(-self.static_expert_shape[2] // cluster_tile_n)
        min_slots = chunk_blocks + (int(self.group_hint) - 1) // blocks_fc1
        slots = min_slots + chunk_blocks
        chunk_tokens = chunk_blocks * block_rows
        max_expert_tokens = min(int(self.pool_token_capacity), int(self.world_size) * int(self.max_tokens_per_rank))
        return {
            "chunk_blocks": chunk_blocks,
            "slots": slots,
            "block_rows": block_rows,
            "rows": slots * block_rows,
            "split_factor": max(1, -(-max_expert_tokens // chunk_tokens)),
            # Every CTA of the cluster counts each FC2 tile it finishes.
            "fc2_read_target": blocks_fc2 * self.cluster_shape_mn[0] * self.cluster_shape_mn[1],
        }

    def _fc1_ring_stage_geometry(self) -> Optional[dict]:
        return self._fc1_ring_geometry() if self.three_stage_role == "routed" else None

    def name(self) -> str:
        knobs = "ctasp_"
        if self.fc1_ring_chunk_blocks:
            knobs += f"ring{self.fc1_ring_chunk_blocks}_"
        if self.cta_sp_tail_async:
            knobs += "tailasync_"

        return f"three_stage_{self.three_stage_role}_{knobs}" + super().name() + self._cta_split_name_suffix()

    _token_comm_class = CtaSpTokenCommDeterministic

    def _token_comm_impl_extra(self) -> dict:
        return {
            **super()._token_comm_impl_extra(),
            "fc2_done_per_token_tile": self.fc2_done_per_token_tile,
            "token_in_prefetch_metadata": self._token_in_prefetch_metadata,
            "token_in_async_flags": self._token_in_async_flags,
            "push_split_router": True,
            **({"router_max_cta_capacity": self._router_max_cta_capacity} if self._router_max_cta_capacity else {}),
            **({"tail_async": True} if self.cta_sp_tail_async else {}),
        }

    def _sched_region_bytes(self) -> int:
        own = super()._sched_region_bytes()
        if own > self._SCHED_REGION_BYTES:
            raise ValueError(f"scheduler workspace {own} B exceeds the per-stage region {self._SCHED_REGION_BYTES} B")
        return self._SCHED_REGION_BYTES

    shared_fc1_done_counter_region = "rubin.glu_mxfp8.three_stage.shared_fc1_done_counter"
    shared_fc1_output_region = "rubin.glu_mxfp8.three_stage.shared_fc1_output"
    # The shared expert's token count: the rows of the shared activation, published in-kernel for
    # the shared stages' scheduler and the in-kernel shared col-quant (as the PTW kernels do).
    shared_token_count_region = "rubin.glu_mxfp8.three_stage.shared_token_count"
    shared_fc1_output_sf_region = "rubin.glu_mxfp8.three_stage.shared_fc1_output_sf"

    @cute.jit
    def cta_sp_trace_stamp(self, local_workspace, slot: int, thread: int = 0) -> None:
        """Thread ``thread`` writes %globaltimer into this CTA's trace ``slot``."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        gdx, gdy, _ = cute.arch.grid_dim()
        cta = bidx + bidy * gdx + bidz * gdx * gdy
        trace = cute.make_tensor(
            cute.make_ptr(
                cutlass.Uint64,
                local_workspace.toint() + self._mega_device_workspace.offset(CTA_SP_TRACE_REGION),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout(CTA_SP_TRACE_MAX_CTAS * CTA_SP_TRACE_SLOTS),
        )
        if tidx == thread:
            trace[cta * CTA_SP_TRACE_SLOTS + slot] = read_globaltimer_ns()

    @cute.jit
    def cta_sp_trace_stamp_warp(self, local_workspace, base_slot: int, warp_idx, lane_idx) -> None:
        """Lane 0 of the calling warp stamps slot ``base_slot + warp_idx``."""
        bidx, bidy, bidz = cute.arch.block_idx()
        gdx, gdy, _ = cute.arch.grid_dim()
        cta = bidx + bidy * gdx + bidz * gdx * gdy
        trace = cute.make_tensor(
            cute.make_ptr(
                cutlass.Uint64,
                local_workspace.toint() + self._mega_device_workspace.offset(CTA_SP_TRACE_REGION),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout(CTA_SP_TRACE_MAX_CTAS * CTA_SP_TRACE_SLOTS),
        )
        if lane_idx == 0:
            trace[cta * CTA_SP_TRACE_SLOTS + base_slot + warp_idx] = read_globaltimer_ns()

    def _register_extra_device_regions(self, device_workspace: DeviceWorkspace) -> None:
        # Trace region only when tracing (512 KiB/rank otherwise unused).
        if cta_sp_trace_enabled():
            device_workspace.register(
                CTA_SP_TRACE_REGION, cutlass.Uint64, (CTA_SP_TRACE_MAX_CTAS * CTA_SP_TRACE_SLOTS,),
                buffer_space="local", byte_alignment=16,
            )
        # Every role lays out the same workspace: all stages' scheduler regions, in role order.
        self._sched_region_bytes()  # size check of this stage's scheduler workspace
        for other in ThreeStageRoles:
            device_workspace.register(
                f"rubin.glu_mxfp8.three_stage.sched_work_id.{other}", cutlass.Uint8,
                (self._SCHED_REGION_BYTES,), buffer_space="local", byte_alignment=16, reset="tail_reset",
            )
        # Shared FC1 -> FC2 readiness. Reset by the combine stage's TokenComm tail, so a
        # single-launch pipeline can wait on it every launch.
        shared_rows = -(-self.max_tokens_per_rank // self.token_padding_block) * self.token_padding_block
        device_workspace.register(
            self.shared_token_count_region, cutlass.Int32, (1,), buffer_space="local", byte_alignment=16
        )
        # Shared FC1 output (the shared FC2 A operand) and its E8M0 scales: kernel-internal, like
        # the routed FC1 output (the backward takes the pre-activation C, shared_fc1_c).
        device_workspace.register(
            self.shared_fc1_output_region,
            self.ab_dtype,
            (shared_rows, self.intermediate_downproj),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        device_workspace.register(
            self.shared_fc1_output_sf_region,
            cutlass.Float8E8M0FNU,
            (shared_rows + self.sf_padding_block, round_up(ceil_div(self.intermediate_downproj, self.sf_vec_size), 4)),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        device_workspace.register(
            self.shared_fc1_done_counter_region,
            cutlass.Int32,
            (self.fc1_done_counter_slots(shared_rows, 1),),
            buffer_space="local",
            byte_alignment=16,
            reset="tail_reset",
        )

    # Set by Sm107MegaSharedMoEMxfp8GluCtaSpKernel: stamp per-CTA stage times (CTA_SP_TRACE=1) into the workspace.
    cta_sp_trace = False
    _cta_sp_local_workspace = None

    # -- single-launch CTA-Sp support -----------------------------------------------
    # The three roles run inside one launch, so stages may overlap across CTAs; the routed stage
    # waits on fc1_ready and the combine stage on shared fc1_done.
    # Extra SMEM to keep out of the A/B rings so all three stages fit one allocation.
    cta_sp_extra_smem_bytes = 0
    # Set by Sm107MegaSharedMoEMxfp8GluCtaSpKernel to a list: ``__call__`` records (kernel_args, grid) there
    # instead of launching.
    cta_sp_capture = None

    def _smem_misc_budget_bytes(self) -> int:
        return super()._smem_misc_budget_bytes() + self.cta_sp_extra_smem_bytes

    @cute.jit
    def _launch_main_kernel(self, kernel_args, grid, stream) -> None:
        if cutlass.const_expr(self.cta_sp_capture is None):
            raise ValueError("Stage kernels run only inside Sm107MegaSharedMoEMxfp8GluCtaSpKernel.")
        self.cta_sp_capture.append((kernel_args, grid))

    @property
    def sched_sizes_from_router(self) -> bool:
        return not self.is_shared_stage

    @property
    def fc2_epilogue_to_token_pool(self) -> bool:
        return not self.is_shared_stage

    def _check_schedule_inputs(self, offs, expert_token_sizes) -> None:
        if self.is_shared_stage and expert_token_sizes is None:
            raise ValueError("Shared stages need the workspace token-count tensor as `expert_token_sizes`.")

    def _build_scheduler(self, *, expert_cnt, intermediate_gateup, hidden_dim, launch_cluster_count) -> None:
        if not self.is_shared_stage:
            super()._build_scheduler(
                expert_cnt=expert_cnt,
                intermediate_gateup=intermediate_gateup,
                hidden_dim=hidden_dim,
                launch_cluster_count=launch_cluster_count,
            )
            ring = self._fc1_ring_geometry()
            if ring is not None:
                # The routed scheduler walks each expert as chunks of at most chunk_blocks blocks,
                # which bounds the blocks one group spans (the ring's deadlock-freedom). Set on
                # every (re)build: __call__ rebuilds the scheduler at compile time.
                self.scheduler.expert_split_factor = ring["split_factor"]
                self.scheduler.expert_split_chunk_tokens = ring["chunk_blocks"] * ring["block_rows"]
            return
        _, intermediate_gateup, hidden_dim = self.static_expert_shape
        problem_desc = {
            "expert_count": 1,
            "intermediate_gateup_size": intermediate_gateup,
            "hidden_size": hidden_dim,
        }
        impl_desc = {
            "num_scheduler_consumer_threads": 32 * (len(self.epilogue_warp_id) + 3),
            "mma_tiler_mnk": self.mma_tiler,
            "cluster_shape_mn": self.cluster_shape_mn,
            "use_2cta_instrs": self.use_2cta_instrs,
            "hint": self.group_hint,
            "token_padding_block": self.token_padding_block,
            "sf_padding_block": self.sf_padding_block,
            # Decoupled CTA-Sp: CTAs enter S3 up to ~50 us apart (and S1 late on SMs a PDL-overlapped
            # Router still holds), so the shared stages claim tiles dynamically even when the
            # routed stage keeps static work ids.
            "work_id_mode": "atomic_counter",
            **(
                {
                    "fallback_cluster_shape_mn": tuple(self.resolved_fallback_cluster_shape_mn),
                    "preferred_cluster_count": self.preferred_cluster_count,
                    "fallback_cluster_count": self.fallback_cluster_count,
                }
                if self.is_mixed_cga
                else {}
            ),
            "launch_cluster_count": launch_cluster_count,
            "enable_fc1": self.three_stage_role == "dispatch_shared_fc1",
            "enable_fc2": self.three_stage_role == "combine_shared_fc2",
        }
        from ......api import ProblemDesc

        self.scheduler = ContiguousFc1Scheduler(ProblemDesc(problem_desc), ImplDesc(impl_desc))
        sched_smem_ws = SmemWorkspace()
        self.scheduler.register_smem_regions(sched_smem_ws)
        sched_smem_ws.finalize(max_bytes=self.smem_capacity)
        self.sched_smem_ws = sched_smem_ws
        sched_device_ws = DeviceWorkspace()
        self.scheduler.register_device_workspace(sched_device_ws)
        sched_device_ws.finalize()
        self.sched_device_ws = sched_device_ws

    @cute.jit
    def _assign_scheduler(
        self,
        *,
        scheduler,
        expert_token_sizes,
        expert_token_prefix_sum,
        block_idx,
        smem_base,
        is_fallback_cluster,
        activation_token_count=None,
    ) -> None:
        if cutlass.const_expr(not self.is_shared_stage):
            Sm107Mxfp8GluFc12Kernel._assign_scheduler(
                self,
                scheduler=scheduler,
                expert_token_sizes=expert_token_sizes,
                expert_token_prefix_sum=expert_token_prefix_sum,
                block_idx=block_idx,
                smem_base=smem_base,
                is_fallback_cluster=is_fallback_cluster,
            )
        else:
            if cutlass.const_expr(not self.runtime_shared_tokens):
                tidx, _, _ = cute.arch.thread_idx()
                if tidx == Int32(0):
                    expert_token_sizes[0] = Int32(activation_token_count)
                    cute.arch.fence_acq_rel_gpu()
                cute.arch.sync_threads()
            scheduler.assign_device_members(
                expert_token_sizes=expert_token_sizes,
                actual_expert_shape=None,
                block_idx=block_idx,
                grid_dim=cute.arch.grid_dim(),
                smem_workspace=self.sched_smem_ws,
                smem_base=smem_base,
                device_workspace=self.sched_device_ws,
                is_fallback_cluster=is_fallback_cluster if self.is_mixed_cga else None,
            )

    # -- token_comm hooks ----------------------------------------------------

    def token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args):
        # Shared FC1 reads local tokens; routed FC1 waits on token_in.
        if not self.is_shared_stage:
            return Sm107MegaMoEMxfp8GluKernel.token_comm_hook_fc1_ready_counter_ptr(self, token_comm_args)
        return None

    @cute.jit
    def token_comm_hook_sched_warp_pre_init_wait(self, token_comm_args):
        if cutlass.const_expr(not self.is_shared_stage):
            self.token_comm.wait_for_sizes_ready(self._mega_device_workspace)

    @cute.jit
    def token_comm_hook_kernel_tail(self, token_comm_args, *, warp_idx, lane_idx, tidx):
        if cutlass.const_expr(self.cta_sp_trace):
            self.cta_sp_trace_stamp_warp(
                self._cta_sp_local_workspace, 64 + 16 * ThreeStageRoles.index(self.three_stage_role), warp_idx, lane_idx
            )
        if cutlass.const_expr(self.three_stage_role == "combine_shared_fc2" and self.cta_sp_tail_async):
            # Asynchronous tail: arrive, and the last CTA resets + raises readiness (async_tail).
            if cutlass.const_expr(self.enable_col_quant):
                self._snapshot_col_quant_expert_sizes(tidx)
            cute.arch.sync_threads()
            if warp_idx == Int32(0):
                self.token_comm.async_tail(lane_idx, Int32(self.token_comm.promised_launchable_sm_count))
            self.token_comm.remove_device_members()
        elif cutlass.const_expr(self.three_stage_role == "combine_shared_fc2"):
            Sm107MegaMoEMxfp8GluKernel.token_comm_hook_kernel_tail(
                self, token_comm_args, warp_idx=warp_idx, lane_idx=lane_idx, tidx=tidx
            )
        elif cutlass.const_expr(self.cta_sp_transfer_pre_arrive):
            # Only the compute warps change stage here; the transfer warps run ahead (into
            # token_back) and meet them again at a later barrier.
            if warp_idx < self.dispatch_warp_id[0]:
                pipeline.NamedBarrier(
                    barrier_id=self._CTA_SP_COMPUTE_BARRIER_ID, num_threads=self.dispatch_warp_id[0] * 32
                ).arrive_and_wait()
            self.token_comm.remove_device_members()
        else:
            # Keep Router sizes, fc1_ready and fc2_done for the next launch.
            cute.arch.sync_threads()
            self.token_comm.remove_device_members()

    # -- host launch -----------------------------------------------------------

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
        output_activation: cute.Tensor,  # (max_tokens_per_rank, hidden) reduced routed output
        fc1_c: Optional[cute.Tensor],  # routed fc1_c (pool rows) when generate_c
        shared_activation: cute.Tensor,  # (tokens, hidden) local
        shared_activation_sf: cute.Tensor,
        shared_fc1_weight: cute.Tensor,  # single-expert weights
        shared_fc1_weight_sf: cute.Tensor,
        shared_fc2_weight: cute.Tensor,
        shared_fc2_weight_sf: cute.Tensor,
        shared_fc1_c: Optional[cute.Tensor],
        shared_output: cute.Tensor,
        shared_output_sf: Optional[cute.Tensor],
        overflow_flag: cute.Tensor,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
    ) -> None:
        dw = self._mega_device_workspace
        local_rank = peer_rank_ptr_mapper_host.rank
        if cutlass.const_expr(self.three_stage_role == "dispatch_shared_fc1"):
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
        pre_reduced = self.token_comm.pre_reduced_activation_tensor(dw)
        pre_reduced_sf = self.token_comm.pre_reduced_activation_sf_tensor(dw)
        mega_kwargs = dict(
            max_active_clusters=self.launch_cluster_count,
            stream=stream,
            overflow_flag=overflow_flag,
            mega_peer_rank_ptr_mapper=peer_mapper,
            mega_local_rank=local_rank,
            mega_local_workspace=local_workspace,
            mega_shared_workspace=shared_workspace,
            mega_activation=activation,
            mega_activation_sf=activation_sf,
            mega_pre_reduced_activation=pre_reduced,
            mega_pre_reduced_activation_sf=pre_reduced_sf,
        )

        if cutlass.const_expr(self.three_stage_role == "routed"):
            activation_pool = self.token_comm.fc1_activation_tensor(dw)
            _sf_pool_atom = self.token_comm.fc1_activation_sf_tensor(dw)
            activation_sf_pool = cute.make_tensor(
                _sf_pool_atom.iterator,
                cute.make_layout(
                    (self.token_comm.worst_case_sf_token_count, self.hidden // self.sf_vec_size),
                    stride=(self.token_comm.activation_sf_hidden_padded, 1),
                ),
            )
            Sm107Mxfp8GluFc12Kernel.__call__(
                self,
                activation_pool,
                fc1_weight,
                activation_sf_pool,
                fc1_weight_sf,
                dw.tensor(self.fc1_output_region),
                dw.tensor(self.fc1_output_sf_region),
                fc2_weight,
                fc2_weight_sf,
                self.token_comm.fc2_activation_tensor(dw),
                self.token_comm.fc1_topk_scores_tensor(dw),
                dw.tensor(self.fc1_done_counter_region),
                offs=None,
                fc1_c=fc1_c,
                **mega_kwargs,
            )
        else:
            Sm107Mxfp8GluFc12Kernel.__call__(
                self,
                shared_activation,
                shared_fc1_weight,
                shared_activation_sf,
                shared_fc1_weight_sf,
                dw.tensor(self.shared_fc1_output_region),
                dw.tensor(self.shared_fc1_output_sf_region),
                shared_fc2_weight,
                shared_fc2_weight_sf,
                shared_output,
                # Placeholder only: apply_topk_in_fc1 is off for the shared stages.
                self.token_comm.fc1_topk_scores_tensor(dw),
                dw.tensor(self.shared_fc1_done_counter_region),
                offs=None,
                expert_token_sizes=dw.tensor(self.shared_token_count_region),
                fc1_c=shared_fc1_c,
                fc2_output_sf=shared_output_sf,
                **mega_kwargs,
            )


    @cute.jit
    def _launch_tail_kernels(
        self, pre_reduced, pre_reduced_sf, output_activation, local_workspace, col_quant_data, col_quant_sf,
        stream, tail_ready=None,
    ) -> None:
        """Launches after the CTA-Sp kernel: the top-k reduce and the routed col-quant (with col-quant
        on: routed col-quant, then a co-running top-k reduce; the shared col-quant ran in-kernel)."""
        if cutlass.const_expr(not self.tail_overlap_active):
            if cutlass.const_expr(tail_ready is None):
                self._topk_reduce(pre_reduced, pre_reduced_sf, output_activation, None, stream)
            else:
                self._topk_reduce(
                    pre_reduced, pre_reduced_sf, output_activation, None, stream,
                    ready_flags=tail_ready[0], ready_target=tail_ready[1],
                )
        if cutlass.const_expr(self.enable_col_quant):
            if cutlass.const_expr(None in (col_quant_data, col_quant_sf)):
                raise ValueError("enable_col_quant=True requires the routed col-quant outputs.")
            self._launch_col_quant(local_workspace, col_quant_data, col_quant_sf, stream)
        if cutlass.const_expr(self.tail_overlap_active):
            if cutlass.const_expr(tail_ready is None):
                self._topk_reduce(pre_reduced, pre_reduced_sf, output_activation, None, stream)
            else:
                self._topk_reduce(
                    pre_reduced, pre_reduced_sf, output_activation, None, stream,
                    ready_flags=tail_ready[0], ready_target=tail_ready[1],
                )

    @cute.jit
    def _inkernel_shared_col_quant_args(self, shared_activation, shared_activation_sf, dst, dst_sf):
        """Shared col-quant tensors and TMA atoms for the in-kernel requant (as the tail launch builds them)."""
        shared_sf_bytes = (
            -(-self.max_tokens_per_rank // self.sf_padding_block) * self.sf_padding_block
            * (self.hidden // self.sf_vec_size)
        )
        src_sf_u8 = cute.make_tensor(
            cute.recast_ptr(shared_activation_sf.iterator, dtype=cutlass.Uint8),
            cute.make_layout((shared_sf_bytes,)),
        )
        # Token count published in-kernel by the shared stages (see _assign_scheduler).
        token_count = self._mega_device_workspace.tensor(self.shared_token_count_region)
        args = self.shared_col_quant._prepare_kernel_args(shared_activation, src_sf_u8, token_count, dst, dst_sf)
        return args[:9]


__all__ = ["Sm107GluThreeStageKernel", "ThreeStageRoles"]
