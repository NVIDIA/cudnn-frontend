# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host construction of the grouped and rolling dgrad schedules."""

from ......api import ImplDesc, ProblemDesc
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.smem_workspace import SmemWorkspace
from .....schedulers.fc12_scheduler import (
    BlackwellFusedFc12Scheduler,
    PhaseInterleavedFc12Scheduler,
    SmRolePhaseInterleavedFc12Scheduler,
    minimum_phase_interleave_hint,
)

# dFC2 N granule of the phase-interleaved schedule.  A dFC2 N extent that is a
# multiple of this but not of the 256-wide tile ends in a partial last N tile,
# whose K chunk for dFC1 (2 * partial columns) is still whole K128 tiles.
DFC2_PARTIAL_N_GRANULE = 128
# Ready bits live in a positive Int32 per token block.
DFC2_READY_MASK_MAX_BITS = 30


def phase_interleave_fits(intermediate, mma_tiler_mnk, use_2cta_instrs: bool) -> bool:
    """Whether the dFC2 N extent ``intermediate`` fits the rolling ready mask of the warp-specialized dispatch.

    N256 tiles; ``intermediate`` a positive multiple of 128 (the last N tile may be
    partial); ceil(intermediate / 256) chunks, one ready bit per MMA CTA each. The
    SM-specialized dispatch (``dispatch_mode`` "sm_specialized") counts the dFC2 tasks
    instead (``dfc2_ready_count``), so every N runs the rolling schedule there.
    """
    tile_n = mma_tiler_mnk[1]
    if tile_n != 256 or intermediate <= 0 or intermediate % DFC2_PARTIAL_N_GRANULE:
        return False
    bits = 2 if use_2cta_instrs else 1
    return (intermediate + tile_n - 1) // tile_n * bits <= DFC2_READY_MASK_MAX_BITS


def build_dgrad_scheduler(
    kernel, *, expert_cnt, intermediate_gateup, hidden_dim, launch_cluster_count
):
    """Bind one scheduler and its workspaces without changing the launch ABI."""
    work_id_mode = "grid_stride" if kernel.load_balance_mode == "static" else "atomic_counter"
    if kernel.static_expert_shape is not None:
        expert_cnt, intermediate_gateup, hidden_dim = kernel.static_expert_shape
    problem_desc = ProblemDesc({
        "expert_count": expert_cnt,
        "intermediate_gateup_size": intermediate_gateup,
        "hidden_size": hidden_dim,
    })
    impl = {
        "num_scheduler_consumer_threads": 32 * (len(kernel.epilogue_warp_id) + 4),
        "mma_tiler_mnk": kernel.mma_tiler,
        "cluster_shape_mn": kernel.cluster_shape_mn,
        "use_2cta_instrs": kernel.use_2cta_instrs,
        "hint": kernel.group_hint,
        "token_padding_block": kernel.token_padding_block,
        "sf_padding_block": kernel.sf_padding_block,
        "work_id_mode": work_id_mode,
        "is_swap_ab": False,
        "launch_cluster_count": launch_cluster_count,
    }
    dfc1_m_group = getattr(kernel, "dfc1_m_group", 1)
    if dfc1_m_group != 1:
        impl["dfc1_m_group"] = dfc1_m_group
    scheduler_type = BlackwellFusedFc12Scheduler
    if kernel.schedule_mode == "phase_interleave":
        cluster_tile_n = kernel.mma_tiler[1] * kernel.cluster_shape_mn[1]
        blocks_dfc2 = (intermediate_gateup + cluster_tile_n - 1) // cluster_tile_n
        blocks_dfc1 = (hidden_dim + cluster_tile_n - 1) // cluster_tile_n
        minimum_prologue = minimum_phase_interleave_hint(
            blocks_fc1=blocks_dfc2,
            blocks_fc2=blocks_dfc1,
            launch_cluster_cnt_merge_as_preferred=launch_cluster_count,
        )
        prologue = kernel.phase_interleave_prologue_tiles
        if prologue is None:
            prologue = minimum_prologue
        elif prologue < minimum_prologue and not (
            prologue == 0 and kernel.phase_interleave_defer_consumers_until_full
        ):
            raise ValueError(
                "phase_interleave_prologue_tiles is too small for the launch: "
                f"got {prologue}, minimum is {minimum_prologue}."
            )
        kernel.resolved_phase_interleave_prologue_tiles = prologue
        impl.update(
            hint=prologue,
            defer_consumer_until_full_ready=kernel.phase_interleave_defer_consumers_until_full,
            fuse_ready_probe_and_linear1_claim=kernel.phase_interleave_fuse_ready_probe_and_producer_claim,
        )
        scheduler_type = PhaseInterleavedFc12Scheduler
        # SM-specialized dispatch: dFC2-role / dFC1-role persistent clusters.
        dfc2_role_clusters = getattr(kernel, "sm_dfc2_role_clusters", None)
        if dfc2_role_clusters is not None:
            impl["dfc2_role_clusters"] = dfc2_role_clusters
            impl["dfc2_role_mask"] = getattr(kernel, "sm_dfc2_role_mask", None)
            scheduler_type = SmRolePhaseInterleavedFc12Scheduler
    kernel.scheduler = scheduler_type(problem_desc, ImplDesc(impl))
    if scheduler_type is SmRolePhaseInterleavedFc12Scheduler:
        # dFC1 B-reuse pairs with the unit ring (decided by the kernel's SMEM plan; the scheduler is rebuilt for the
        # launch after that plan).
        kernel.scheduler.dfc1_pairs = getattr(kernel, "dfc1_unit_ring", False)

    smem = SmemWorkspace()
    kernel.scheduler.register_smem_regions(smem)
    smem.finalize(max_bytes=kernel.smem_capacity)
    kernel.sched_smem_ws = smem
    device = DeviceWorkspace()
    kernel.scheduler.register_device_workspace(device)
    device.finalize()
    kernel.sched_device_ws = device
