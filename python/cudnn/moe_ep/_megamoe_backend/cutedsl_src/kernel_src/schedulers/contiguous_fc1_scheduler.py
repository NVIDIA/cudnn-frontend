# Copyright (c) 2026 NVIDIA CORPORATION \& AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Contiguous FC1 scheduler for Dispatch+FC1 using the non-swap-AB ABI.

Composes the package's existing ``work_id_claim`` implementation
(grid-stride / atomic-counter) with the contiguous FC1 mapping below: FC1-only tiles
in token-outer order over per-expert ``ceil(raw_size / mapping_cluster_tile_m)``
blocks, experts located with a warp ballot on the token-block prefix, over the per-expert
token counts (``expert_token_sizes``; pool row bases are those counts padded to
``token_padding_block`` / ``sf_padding_block``). Used by the Blackwell PTW shared-expert
stages and the Rubin GLU CTA-Sp shared stages; a mixed-CGA launch (preferred +
fallback clusters, atomic claims) claims through ``NonClcMixedCgaSchedulerWorker``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir import ir
from cutlass.cutlass_dsl import (
    Boolean,
    Int32,
    Integer,
    extract_mlir_values,
    new_from_mlir_values,
)

from ...api import ImplDesc, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.smem_workspace import SmemWorkspace
from ...helpers.utils import ceil_div
from .base import SchedulerBase, SchedulerWorkTileBase, WorkIdAcquisitionMode
from .fc12_mapping import BlockPhase, NonSwapAbFc12WorkTileInfo, make_fc12_done_tile
from .non_clc_mixed_cga import NonClcMixedCgaConfig, NonClcMixedCgaSchedulerWorker
from .work_id_claim import AtomicCounterWorkIdState, GridStrideWorkIdState, claim_work_id, early_exit_max_work_id


# ---------------------------------------------------------------------------
# Work-ID -> work-tile mapping
# ---------------------------------------------------------------------------

class ContiguousFc1MappingState:
    """Runtime state for contiguous FC1 work-ID to tile mapping."""

    def __init__(
        self,
        *,
        expert_count: int,
        intermediate_gateup_size: int,
        mapping_cta_tile_shape_mnk: Tuple[int, int, int],
        mapping_cluster_shape_mn: Tuple[int, int],
        sf_padding_block: int,
        token_padding_block: int,
        expert_token_sizes: cute.Tensor,
        cta_id_in_mapping_cluster: Tuple[Int32, Int32, Int32],
        num_output_blocks: int,
        num_output_blocks_fc2: int,
        enable_fc1: bool,
        mapping_cluster_tile_m: int,
        mapping_cluster_tile_n: int,
        total_works: Int32,
        prev_expert_idx: Int32,
        prev_expert_end: Int32,
        raster_group_n: int = 0,
    ) -> None:
        self.expert_count = expert_count
        self.intermediate_gateup_size = intermediate_gateup_size
        self.mapping_cta_tile_shape_mnk = mapping_cta_tile_shape_mnk
        self.mapping_cluster_shape_mn = mapping_cluster_shape_mn
        self.sf_padding_block = sf_padding_block
        self.token_padding_block = token_padding_block
        self.expert_token_sizes = expert_token_sizes
        self.cta_id_in_mapping_cluster = cta_id_in_mapping_cluster
        self.num_output_blocks = num_output_blocks
        # >0 enables the FC2 phase: work IDs [0, fc1_works) are FC1 tiles and
        # [fc1_works, total_works) are FC2 tiles over the hidden axis.  0 keeps
        # the historical FC1-only ID space.
        self.num_output_blocks_fc2 = num_output_blocks_fc2
        # False emits only Linear2 tiles.  The FC1 output is expected to be
        # already resident and ``fc1_done_counter``
        self.enable_fc1 = enable_fc1
        self.mapping_cluster_tile_m = mapping_cluster_tile_m
        self.mapping_cluster_tile_n = mapping_cluster_tile_n
        self.total_works = total_works
        self.prev_expert_idx = prev_expert_idx
        self.prev_expert_end = prev_expert_end
        # Output-block band width for the tile raster. <=0 keeps the historical
        # output-major order (one token block sweeps every output block, so the
        # CTAs in flight span the whole weight matrix). G>0 confines the sweep
        # to G output blocks at a time, bounding the concurrent weight
        # footprint at the cost of re-reading activations once per band.
        self.raster_group_n = raster_group_n

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        for field in (
            self.expert_token_sizes,
            self.cta_id_in_mapping_cluster[0],
            self.cta_id_in_mapping_cluster[1],
            self.cta_id_in_mapping_cluster[2],
            self.total_works,
            self.prev_expert_idx,
            self.prev_expert_end,
        ):
            values.extend(extract_mlir_values(field))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "ContiguousFc1MappingState":
        value_index = 0

        def rebuild(field):
            nonlocal value_index
            count = len(extract_mlir_values(field))
            rebuilt = new_from_mlir_values(field, values[value_index : value_index + count])
            value_index += count
            return rebuilt

        result = ContiguousFc1MappingState(
            expert_count=self.expert_count,
            intermediate_gateup_size=self.intermediate_gateup_size,
            mapping_cta_tile_shape_mnk=self.mapping_cta_tile_shape_mnk,
            mapping_cluster_shape_mn=self.mapping_cluster_shape_mn,
            sf_padding_block=self.sf_padding_block,
            token_padding_block=self.token_padding_block,
            expert_token_sizes=rebuild(self.expert_token_sizes),
            cta_id_in_mapping_cluster=(
                rebuild(self.cta_id_in_mapping_cluster[0]),
                rebuild(self.cta_id_in_mapping_cluster[1]),
                rebuild(self.cta_id_in_mapping_cluster[2]),
            ),
            num_output_blocks=self.num_output_blocks,
            num_output_blocks_fc2=self.num_output_blocks_fc2,
            enable_fc1=self.enable_fc1,
            mapping_cluster_tile_m=self.mapping_cluster_tile_m,
            mapping_cluster_tile_n=self.mapping_cluster_tile_n,
            total_works=rebuild(self.total_works),
            prev_expert_idx=rebuild(self.prev_expert_idx),
            prev_expert_end=rebuild(self.prev_expert_end),
            raster_group_n=self.raster_group_n,
        )
        if value_index != len(values):
            raise ValueError(
                f"ContiguousFc1MappingState MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )
        return result


def create_contiguous_fc1_mapping_state(
    *,
    expert_count: int,
    intermediate_gateup_size: int,
    mapping_cta_tile_shape_mnk: Tuple[int, int, int],
    mapping_cluster_shape_mn: Tuple[int, int],
    sf_padding_block: int,
    token_padding_block: int,
    expert_token_sizes: cute.Tensor,
    cta_id_in_mapping_cluster: Tuple[Int32, Int32, Int32],
    raster_group_n: int = 0,
    hidden_size: Optional[int] = None,
    enable_fc1: bool = True,
) -> ContiguousFc1MappingState:
    """Build mapping state; ``total_works`` is filled on device in ``assign``."""
    if mapping_cluster_shape_mn[1] != 1:
        raise ValueError(
            "Contiguous FC1 mapping requires mapping cluster N=1, "
            f"got {mapping_cluster_shape_mn}."
        )
    mapping_cluster_tile_m = mapping_cluster_shape_mn[0] * mapping_cta_tile_shape_mnk[0]
    mapping_cluster_tile_n = mapping_cluster_shape_mn[1] * mapping_cta_tile_shape_mnk[1]
    num_output_blocks = ceil_div(intermediate_gateup_size, mapping_cluster_tile_n)
    num_output_blocks_fc2 = (
        0 if hidden_size is None else ceil_div(hidden_size, mapping_cluster_tile_n)
    )
    return ContiguousFc1MappingState(
        expert_count=expert_count,
        intermediate_gateup_size=intermediate_gateup_size,
        mapping_cta_tile_shape_mnk=mapping_cta_tile_shape_mnk,
        mapping_cluster_shape_mn=mapping_cluster_shape_mn,
        sf_padding_block=sf_padding_block,
        token_padding_block=token_padding_block,
        expert_token_sizes=expert_token_sizes,
        cta_id_in_mapping_cluster=cta_id_in_mapping_cluster,
        num_output_blocks=num_output_blocks,
        num_output_blocks_fc2=num_output_blocks_fc2,
        enable_fc1=enable_fc1,
        mapping_cluster_tile_m=mapping_cluster_tile_m,
        mapping_cluster_tile_n=mapping_cluster_tile_n,
        total_works=Int32(0),
        prev_expert_idx=Int32(-1),
        prev_expert_end=Int32(0),
        raster_group_n=raster_group_n,
    )


@cute.jit
def search_expert_idx_full(
    token_block_ends_in_lanes: cute.Tensor,
    tile_m_start: Int32,
    num_offsets_per_thread,
) -> Int32:
    """Full warp search: first expert whose inclusive token-block end exceeds ``tile_m_start``."""
    expert_idx = Int32(-1)
    round_idx = Int32(0)
    not_found = Boolean(True)

    while not_found and round_idx < Int32(num_offsets_per_thread):
        is_greater = token_block_ends_in_lanes[round_idx] > tile_m_start
        mask = cute.arch.vote_ballot_sync(is_greater)
        any_found = cute.arch.vote_any_sync(is_greater)
        if any_found:
            lowbit = mask & (-mask)
            first_lane = cute.arch.popc(lowbit - Int32(1))
            expert_idx = round_idx * Int32(32) + first_lane
            not_found = Boolean(False)
        round_idx = round_idx + Int32(1)

    return expert_idx


@cute.jit
def search_expert_idx_incremental(
    token_block_ends_in_lanes: cute.Tensor,
    tile_m_start: Int32,
    num_offsets_per_thread,
    prev_expert_idx: Int32,
    prev_expert_end: Int32,
) -> Tuple[Int32, Int32, Int32]:
    """Incremental expert search exploiting non-decreasing M under token-outer raster."""
    expert_idx = Int32(-1)
    new_prev_expert_idx = prev_expert_idx
    new_prev_expert_end = prev_expert_end

    if tile_m_start < prev_expert_end:
        expert_idx = prev_expert_idx
    else:
        start_idx = prev_expert_idx + Int32(1)
        start_round = start_idx // Int32(32)
        start_lane_offset = start_idx % Int32(32)

        round_idx = start_round
        not_found = Boolean(True)

        while not_found and round_idx < Int32(num_offsets_per_thread):
            is_greater = token_block_ends_in_lanes[round_idx] > tile_m_start
            mask = cute.arch.vote_ballot_sync(is_greater)
            if round_idx == start_round:
                clear_mask = (Int32(1) << start_lane_offset) - Int32(1)
                mask = mask & (~clear_mask)
            if mask != Int32(0):
                lowbit = mask & (-mask)
                first_lane = cute.arch.popc(lowbit - Int32(1))
                expert_idx = round_idx * Int32(32) + first_lane
                not_found = Boolean(False)
            round_idx = round_idx + Int32(1)

        new_prev_expert_idx = expert_idx
        expert_round = expert_idx // Int32(32)
        expert_lane = expert_idx % Int32(32)
        new_prev_expert_end = cute.arch.shuffle_sync(
            token_block_ends_in_lanes[expert_round],
            offset=expert_lane,
            mask=0xFFFFFFFF,
            mask_and_clamp=31,
        )

    return expert_idx, new_prev_expert_idx, new_prev_expert_end


@cute.jit
def _load_token_block_ends_in_lanes(
    expert_token_sizes: cute.Tensor,
    expert_count,
    mapping_cluster_tile_m,
    num_offsets_per_thread,
) -> cute.Tensor:
    """Stage inclusive ``ceil(raw_size / tile_m)`` prefix ends for warp expert search.

    Matches FC12 slot accounting: one token block per
    ``ceil(raw/tile)``, independent of ``token_padding`` packing in the data pool.
    """
    ends_in_lanes = cute.make_rmem_tensor((num_offsets_per_thread,), cutlass.Int32)
    thread_idx, _, _ = cute.arch.thread_idx()
    lane_idx = thread_idx % Int32(32)
    tile = Int32(mapping_cluster_tile_m)

    running_prefix = Int32(0)
    for round_idx in cutlass.range_constexpr(num_offsets_per_thread):
        expert = lane_idx + Int32(round_idx * 32)
        blocks = Int32(0)
        if expert < Int32(expert_count):
            raw = expert_token_sizes[expert]
            blocks = (raw + tile - Int32(1)) // tile
        inclusive = blocks
        for step_log in cutlass.range_constexpr(5):
            step = Int32(1 << step_log)
            previous = Int32(cute.arch.shuffle_sync(inclusive, lane_idx - step))
            if lane_idx >= step:
                inclusive = inclusive + previous
        ends_in_lanes[round_idx] = running_prefix + inclusive
        round_total = Int32(cute.arch.shuffle_sync(inclusive, Int32(31)))
        running_prefix = running_prefix + round_total
    return ends_in_lanes


@cute.jit
def _padded_cumulative_before_expert(
    expert_token_sizes: cute.Tensor,
    expert_idx: Int32,
    padding_block: int,
) -> Int32:
    """Sum ``round_up(raw_size, padding_block)`` over experts ``[0, expert_idx)``: the pool row
    where ``expert_idx`` starts (data pool: ``token_padding_block``; SF pool: ``sf_padding_block``)."""
    running = Int32(0)
    e = Int32(0)
    pad = Int32(padding_block)
    while e < expert_idx:
        raw = expert_token_sizes[e]
        running = running + ((raw + pad - Int32(1)) // pad) * pad
        e = e + Int32(1)
    return running


@cute.jit
def map_contiguous_fc1_work_id(
    work_id: Int32,
    state: ContiguousFc1MappingState,
) -> Tuple[NonSwapAbFc12WorkTileInfo, ContiguousFc1MappingState]:
    """Map one claimed work ID to a non-swap-AB FC1 tile (or a done tile)."""
    result = make_fc12_done_tile(is_swap_ab=False)
    if work_id < state.total_works:
        # ── Split the ID space: FC1 tiles occupy the prefix, FC2 the suffix. ──
        # Both phases share the same token-block axis, so the per-phase output
        # block count is the only thing that changes.  The FC2 tiles spin on
        # ``fc1_done_counter`` for their token block, so ordering them after the
        # whole FC1 prefix keeps the dependency satisfiable under grid-stride
        # claiming.
        is_fc1_phase = Boolean(True)
        phase_work_id = work_id
        phase_output_blocks = Int32(state.num_output_blocks)
        if cutlass.const_expr(not state.enable_fc1):
            is_fc1_phase = Boolean(False)
            phase_output_blocks = Int32(state.num_output_blocks_fc2)
            token_block_total = state.total_works // phase_output_blocks
        elif cutlass.const_expr(state.num_output_blocks_fc2 > 0):
            # FC1 occupies the whole ID prefix and FC2 the suffix.  FC2 tiles spin
            # on ``fc1_done_counter`` for their token block, so draining FC1 first
            # keeps that wait short.  A token-block-major interleave was measured
            # to be worse (2.08 ms vs 1.64 ms): FC2 tiles get claimed while their
            # own token block's FC1 tiles are still in flight on other CTAs.
            token_block_total = state.total_works // Int32(
                state.num_output_blocks + state.num_output_blocks_fc2
            )
            fc1_total_works = token_block_total * Int32(state.num_output_blocks)
            if work_id >= fc1_total_works:
                is_fc1_phase = Boolean(False)
                phase_work_id = work_id - fc1_total_works
                phase_output_blocks = Int32(state.num_output_blocks_fc2)
        else:
            token_block_total = state.total_works // Int32(state.num_output_blocks)

        cluster_token_idx = Int32(0)
        cluster_output_idx = Int32(0)
        if cutlass.const_expr(state.raster_group_n > 0):
            # Banded raster: sweep every token block inside a band of G output
            # blocks before moving to the next band.
            band_width = Int32(state.raster_group_n)
            works_per_band = token_block_total * band_width
            band_idx = phase_work_id // works_per_band
            id_in_band = phase_work_id - band_idx * works_per_band
            first_output_idx = band_idx * band_width
            # The final band is narrower when G does not divide the block count.
            active_width = cutlass.min(band_width, phase_output_blocks - first_output_idx)
            cluster_token_idx = id_in_band // active_width
            cluster_output_idx = first_output_idx + id_in_band - cluster_token_idx * active_width
        else:
            cluster_token_idx = phase_work_id // phase_output_blocks
            cluster_output_idx = phase_work_id - cluster_token_idx * phase_output_blocks

        num_offsets_per_thread = ceil_div(state.expert_count, 32)
        token_block_ends_in_lanes = _load_token_block_ends_in_lanes(
            state.expert_token_sizes,
            state.expert_count,
            state.mapping_cluster_tile_m,
            num_offsets_per_thread,
        )

        # Search first expert whose inclusive token-block end > cluster_token_idx.
        # ``prev_expert_end`` caches that inclusive end (block units, not padded rows).
        expert_idx = Int32(-1)
        if cutlass.const_expr(state.raster_group_n > 0):
            # Every band restart walks token blocks backwards, so the
            # forward-only incremental search would latch the wrong expert.
            expert_idx = search_expert_idx_full(
                token_block_ends_in_lanes,
                cluster_token_idx,
                num_offsets_per_thread,
            )
        elif state.prev_expert_idx < Int32(0):
            expert_idx = search_expert_idx_full(
                token_block_ends_in_lanes,
                cluster_token_idx,
                num_offsets_per_thread,
            )
            if expert_idx >= Int32(0):
                expert_round = expert_idx // Int32(32)
                expert_lane = expert_idx % Int32(32)
                expert_end = cute.arch.shuffle_sync(
                    token_block_ends_in_lanes[expert_round],
                    offset=expert_lane,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )
                state.prev_expert_idx = expert_idx
                state.prev_expert_end = expert_end
        else:
            expert_idx, state.prev_expert_idx, state.prev_expert_end = search_expert_idx_incremental(
                token_block_ends_in_lanes,
                cluster_token_idx,
                num_offsets_per_thread,
                state.prev_expert_idx,
                state.prev_expert_end,
            )

        if expert_idx >= Int32(0):
            cta_tile_m = Int32(state.mapping_cta_tile_shape_mnk[0])
            cumulative_token_block_count = Int32(0)
            if expert_idx > Int32(0):
                prev_round = (expert_idx - Int32(1)) // Int32(32)
                prev_lane = (expert_idx - Int32(1)) % Int32(32)
                cumulative_token_block_count = cute.arch.shuffle_sync(
                    token_block_ends_in_lanes[prev_round],
                    offset=prev_lane,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )

            within_expert_cluster_token = cluster_token_idx - cumulative_token_block_count
            cta_token_block_idx = (
                within_expert_cluster_token * Int32(state.mapping_cluster_shape_mn[0])
                + state.cta_id_in_mapping_cluster[0]
            )
            cta_output_block_idx = (
                cluster_output_idx * Int32(state.mapping_cluster_shape_mn[1])
                + state.cta_id_in_mapping_cluster[1]
            )

            raw_size = state.expert_token_sizes[expert_idx]
            token_start_in_expert = cta_token_block_idx * cta_tile_m
            remaining = cutlass.max(raw_size - token_start_in_expert, Int32(0))
            valid_cta = cutlass.min(remaining, cta_tile_m)

            cluster_token_start = within_expert_cluster_token * Int32(state.mapping_cluster_tile_m)
            remaining_cluster = cutlass.max(raw_size - cluster_token_start, Int32(0))
            valid_cluster = cutlass.min(remaining_cluster, Int32(state.mapping_cluster_tile_m))
            packed_valid = (valid_cta << Int32(16)) | valid_cluster

            expert_start = _padded_cumulative_before_expert(
                state.expert_token_sizes,
                expert_idx,
                state.token_padding_block,
            )
            sf_cumulative = _padded_cumulative_before_expert(
                state.expert_token_sizes,
                expert_idx,
                state.sf_padding_block,
            )

            tile_phase = Int32(BlockPhase.Linear2)
            if is_fc1_phase:
                tile_phase = Int32(BlockPhase.Linear1)
            result = NonSwapAbFc12WorkTileInfo(
                expert_idx=expert_idx,
                tile_m_idx=cta_token_block_idx,
                tile_n_idx=cta_output_block_idx,
                cumulative_data_physical_row=expert_start,
                cumulative_sf_physical_row=sf_cumulative,
                cumulative_token_block_count=cumulative_token_block_count,
                valid_tokens_in_cta_cluster_tile=packed_valid,
                phase_and_flags=tile_phase,
            )

    return result, state


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class ContiguousFc1Scheduler(SchedulerBase):
    """FC1-only contiguous scheduler producing non-swap-AB work tiles."""

    pipeline_mbarriers_region = "contiguous.fc1.scheduler.pipeline_mbarriers"
    work_tiles_region = "contiguous.fc1.scheduler.work_tiles"
    cluster_pipeline_mbarriers_region = "contiguous.fc1.scheduler.cluster_pipeline_mbarriers"
    cluster_broadcast_region = "contiguous.fc1.scheduler.cluster_broadcast"
    work_id_counter_region = "contiguous.fc1.scheduler.work_id_counter"

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "expert_count": StaticOrRuntimeIntegerType,
            "intermediate_gateup_size": StaticOrRuntimeIntegerType,
            "hidden_size": StaticOrRuntimeIntegerType,
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            **super().impl_desc_require(),
            "mma_tiler_mnk": tuple,
            "cluster_shape_mn": tuple,
            "use_2cta_instrs": bool,
            "token_padding_block": int,
            "sf_padding_block": int,
            "work_id_mode": str,
            "launch_cluster_count": int,
            # Mixed CGA (preferred + fallback clusters): atomic claims go through the fixed-group
            # fallback registration of NonClcMixedCgaSchedulerWorker.
            "fallback_cluster_shape_mn": OptionalRequirement(Optional[tuple]),
            "preferred_cluster_count": OptionalRequirement(Optional[int]),
            "fallback_cluster_count": OptionalRequirement(Optional[int]),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        super().__init__(problem_desc, impl_desc)

        self.expert_count = problem_desc["expert_count"]
        self.intermediate_gateup_size = problem_desc["intermediate_gateup_size"]
        self.hidden_size = problem_desc["hidden_size"]
        # Which phases occupy the work-ID space.
        self.enable_fc1 = bool(impl_desc.get("enable_fc1", True))
        self.enable_fc2 = bool(impl_desc.get("enable_fc2", False))
        self.mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        self.cluster_shape_mn = impl_desc["cluster_shape_mn"]
        self.use_2cta_instrs = impl_desc["use_2cta_instrs"]
        self.token_padding_block = impl_desc["token_padding_block"]
        self.sf_padding_block = impl_desc["sf_padding_block"]
        self.work_id_mode: WorkIdAcquisitionMode = impl_desc["work_id_mode"]
        self.work_id_counter_region = impl_desc.get(
            "work_id_counter_region", self.work_id_counter_region
        )
        self.work_id_counter_reset_mode = impl_desc.get(
            "work_id_counter_reset_mode", "tail_reset"
        )
        self.launch_cluster_count = impl_desc["launch_cluster_count"]
        # Optional tile-raster band width; absent/<=0 keeps the output-major order.
        self.raster_group_n = int(impl_desc.get("raster_group_n", 0) or 0)
        self.is_swap_ab = False
        self.work_tile_type = NonSwapAbFc12WorkTileInfo
        self.work_id_offset = int(impl_desc.get("work_id_offset", 0) or 0)
        self.early_exit_cluster_start = impl_desc.get("early_exit_cluster_start", None)
        self.early_exit_work_id_limit = impl_desc.get("early_exit_work_id_limit", None)
        # Optional hint accepted for ABI parity with FC12 impl_desc dumps.
        self.hint = impl_desc.get("hint", None)
        self.group_hint = self.hint

        self._validate_configuration()
        self._mixed_worker = None
        fallback_cluster_shape_mn = impl_desc.get("fallback_cluster_shape_mn")
        if fallback_cluster_shape_mn is not None and self.work_id_mode == "atomic_counter":
            mixed_config = NonClcMixedCgaConfig(
                preferred_cluster_shape=tuple(self.cluster_shape_mn),
                fallback_cluster_shape=tuple(fallback_cluster_shape_mn),
                launch_cluster_count=self.launch_cluster_count,
                preferred_cluster_count=impl_desc.get("preferred_cluster_count"),
                fallback_cluster_count=impl_desc.get("fallback_cluster_count"),
            )
            if mixed_config.is_mixed:
                self._mixed_worker = NonClcMixedCgaSchedulerWorker(
                    config=mixed_config,
                    work_id_mode="atomic_counter",
                    stream_count=1,
                    early_exit_cluster_start=self.early_exit_cluster_start,
                    early_exit_work_id_limit=self.early_exit_work_id_limit,
                )
        # The kernel's scheduler warp must call initialize_fallback_group() before the first claim.
        self.needs_fallback_registration = self._mixed_worker is not None
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        # Non-swap-AB mapping geometry: M=tokens, N=intermediate.
        self.mapping_cta_tile_shape_mnk = (
            self.mma_tiler_mnk[0] // mma_cta_count,
            self.mma_tiler_mnk[1],
            self.mma_tiler_mnk[2],
        )
        self.mapping_cluster_shape_mn = self.cluster_shape_mn
        if self.work_id_mode == "cluster_launch_control":
            raise NotImplementedError("cluster_launch_control is not implemented for ContiguousFc1Scheduler.")
        if not isinstance(self.expert_count, int):
            raise NotImplementedError("ContiguousFc1Scheduler currently requires static expert_count.")
        if not isinstance(self.intermediate_gateup_size, int):
            raise NotImplementedError("ContiguousFc1Scheduler currently requires static intermediate_gateup_size.")

    def _validate_configuration(self) -> None:
        if len(self.mma_tiler_mnk) != 3:
            raise ValueError("mma_tiler_mnk must contain three dimensions.")
        if len(self.cluster_shape_mn) != 2:
            raise ValueError("cluster_shape_mn must contain two dimensions.")
        if any(dimension <= 0 for dimension in self.mma_tiler_mnk):
            raise ValueError("mma_tiler_mnk dimensions must be positive.")
        if any(dimension <= 0 for dimension in self.cluster_shape_mn):
            raise ValueError("cluster_shape_mn dimensions must be positive.")
        mma_cta_count = 2 if self.use_2cta_instrs else 1
        if self.mma_tiler_mnk[0] % mma_cta_count != 0:
            raise ValueError("mma_tiler M must be divisible by the MMA CTA count.")
        if self.token_padding_block <= 0 or self.sf_padding_block <= 0:
            raise ValueError("token_padding_block and sf_padding_block must be positive.")
        if self.launch_cluster_count <= 0:
            raise ValueError("launch_cluster_count must be positive.")
        if self.work_id_mode not in ("grid_stride", "atomic_counter", "cluster_launch_control"):
            raise ValueError(f"Unsupported work_id_mode: {self.work_id_mode!r}.")
        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        if self.work_id_mode == "atomic_counter" and cluster_size > 32:
            raise ValueError("The atomic broadcast protocol supports at most 32 CTAs per cluster.")
        if self.cluster_shape_mn[1] != 1:
            raise ValueError(
                f"Non-swap ContiguousFc1Scheduler requires cluster N=1, got {self.cluster_shape_mn[1]}."
            )
        if not self.enable_fc1 and not self.enable_fc2:
            raise ValueError(
                "ContiguousFc1Scheduler requires enable_fc1 or enable_fc2."
            )

    def register_smem_regions(self, smem_workspace: SmemWorkspace) -> None:
        super().register_smem_regions(smem_workspace)
        if self._mixed_worker is not None:
            self._mixed_worker.register_smem_regions(smem_workspace)
        elif self.work_id_mode == "atomic_counter":
            smem_workspace.register_mbarrier(self.cluster_pipeline_mbarriers_region, 2)
            smem_workspace.register_tensor(self.cluster_broadcast_region, cutlass.Int32, (1,))

    def register_device_workspace(self, device_workspace: DeviceWorkspace) -> None:
        if self._mixed_worker is not None:
            self._mixed_worker.register_device_workspace(device_workspace)
        elif self.work_id_mode == "atomic_counter":
            counter_elements = (
                2
                if self.work_id_counter_reset_mode == "zero_on_first_allocate"
                else 1
            )
            device_workspace.register(
                self.work_id_counter_region,
                cutlass.Int32,
                (counter_elements,),
                buffer_space="local",
                byte_alignment=8,
                reset=self.work_id_counter_reset_mode,
            )

    @cute.jit
    def create_scheduler_pipelines(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        super().create_scheduler_pipelines(smem_workspace, smem_base)
        self._cluster_pipeline = None
        if cutlass.const_expr(self.work_id_mode == "atomic_counter" and self._mixed_worker is None):
            cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
            self._cluster_pipeline = pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * cluster_size),
                barrier_storage=smem_workspace.ptr(self.cluster_pipeline_mbarriers_region, smem_base),
                defer_sync=True,
            )

    def get_grid_shape(
        self,
        *,
        max_active_clusters: Optional[int] = None,
        problem_desc=None,
    ) -> Tuple[int, int, int]:
        if max_active_clusters is not None and max_active_clusters < self.launch_cluster_count:
            raise ValueError(
                f"max_active_clusters ({max_active_clusters}) must be at least launch_cluster_count "
                f"({self.launch_cluster_count})."
            )
        return (self.cluster_shape_mn[0], self.cluster_shape_mn[1], self.launch_cluster_count)

    @cute.jit
    def assign_device_members(
        self,
        *,
        expert_token_sizes: cute.Tensor,
        actual_expert_shape: Optional[Tuple],
        block_idx: Tuple[Integer, Integer, Integer],
        grid_dim: Tuple[Integer, Integer, Integer],
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        device_workspace: DeviceWorkspace,
        is_fallback_cluster=None,
    ) -> None:
        """Bind claim and contiguous mapping state for one CTA lifetime.

        ``expert_token_sizes`` must be valid (published) before the first claim.
        """
        _ = actual_expert_shape
        expert_count = self.expert_count
        intermediate_gateup_size = self.intermediate_gateup_size

        block_x, block_y, block_z = block_idx
        cta_id_in_mapping_cluster = (
            Int32(block_x % self.mapping_cluster_shape_mn[0]),
            Int32(block_y % self.mapping_cluster_shape_mn[1]),
            Int32(0),
        )
        num_persistent_clusters = Int32(cute.size(grid_dim) // cute.size(self.cluster_shape_mn))
        self.create_scheduler_pipelines(smem_workspace, smem_base)

        if cutlass.const_expr(self._mixed_worker is not None):
            # The worker copied the early-exit cutoff at construction; one set afterwards
            # (as the PTW kernels do on the plain path) would be silently ignored here.
            if cutlass.const_expr(
                (self._mixed_worker.early_exit_cluster_start, self._mixed_worker.early_exit_work_id_limit)
                != (self.early_exit_cluster_start, self.early_exit_work_id_limit)
            ):
                raise ValueError(
                    "Mixed-CGA ContiguousFc1Scheduler takes its early-exit cutoff at construction "
                    "(impl_desc early_exit_cluster_start / early_exit_work_id_limit), not afterwards."
                )
            # Mixed CGA: the worker owns the claim channel; the mapping coordinate is the CTA's
            # position in its logical preferred cluster (fixed by initialize_fallback_group).
            worker = self._mixed_worker
            worker.assign_device_members(
                is_fallback_cluster=is_fallback_cluster,
                block_idx=block_idx,
                smem_workspace=smem_workspace,
                smem_base=smem_base,
                device_workspace=device_workspace,
            )
            cta_id_in_mapping_cluster = worker.cta_coord_in_preferred_cluster
            work_id_state = worker
        elif cutlass.const_expr(self.work_id_mode == "atomic_counter"):
            cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
            max_work_id = None
            if cutlass.const_expr(
                self.early_exit_cluster_start is not None
                and self.early_exit_work_id_limit is not None
            ):
                max_work_id = early_exit_max_work_id(
                    Int32(block_z), self.early_exit_cluster_start, self.early_exit_work_id_limit
                )
            work_id_state = AtomicCounterWorkIdState(
                counter_pointer=device_workspace.ptr(self.work_id_counter_region),
                counter_count=1,
                broadcast_pointer=smem_workspace.ptr(self.cluster_broadcast_region, smem_base),
                is_leader_cta=(
                    cta_id_in_mapping_cluster[0]
                    + cta_id_in_mapping_cluster[1]
                    + cta_id_in_mapping_cluster[2]
                )
                == Int32(0),
                cluster_pipeline=self._cluster_pipeline,
                producer_state=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1),
                consumer_state=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1),
                cluster_size=cluster_size,
                max_work_id=max_work_id,
            )
        else:
            work_id_state = GridStrideWorkIdState(
                next_work_id=Int32(block_z),
                work_id_stride=num_persistent_clusters,
            )

        mapping_state = create_contiguous_fc1_mapping_state(
            expert_count=expert_count,
            intermediate_gateup_size=intermediate_gateup_size,
            mapping_cta_tile_shape_mnk=self.mapping_cta_tile_shape_mnk,
            mapping_cluster_shape_mn=self.mapping_cluster_shape_mn,
            sf_padding_block=self.sf_padding_block,
            token_padding_block=self.token_padding_block,
            expert_token_sizes=expert_token_sizes,
            cta_id_in_mapping_cluster=cta_id_in_mapping_cluster,
            raster_group_n=self.raster_group_n,
            hidden_size=self.hidden_size if self.enable_fc2 else None,
            enable_fc1=self.enable_fc1,
        )
        # FC12-compatible work count: sum_e ceil(raw_size_e / cluster_tile_m).
        # Do not derive this from padded pool length: token padding may be
        # smaller than CTA tile M and would under-schedule experts.
        cluster_tile_m = Int32(mapping_state.mapping_cluster_tile_m)
        total_token_blocks = Int32(0)
        expert_i = Int32(0)
        while expert_i < Int32(expert_count):
            raw = expert_token_sizes[expert_i]
            total_token_blocks = total_token_blocks + (raw + cluster_tile_m - Int32(1)) // cluster_tile_m
            expert_i = expert_i + Int32(1)
        if cutlass.const_expr(not self.enable_fc1):
            mapping_state.total_works = total_token_blocks * Int32(
                mapping_state.num_output_blocks_fc2
            )
        else:
            mapping_state.total_works = total_token_blocks * Int32(
                mapping_state.num_output_blocks + mapping_state.num_output_blocks_fc2
            )

        self._work_id_state = work_id_state
        self._mapping_state = mapping_state

    @cute.jit
    def initialize_fallback_group(self) -> None:
        """Mixed CGA: register this physical fallback cluster in its fixed logical group."""
        if cutlass.const_expr(self._mixed_worker is not None):
            self._work_id_state.initialize_fallback_group()
            self._mapping_state.cta_id_in_mapping_cluster = self._work_id_state.cta_coord_in_preferred_cluster

    @cute.jit
    def gen_next_work(self) -> SchedulerWorkTileBase:
        if cutlass.const_expr(self._mixed_worker is not None):
            work_id = self._work_id_state.claim_next_work()
        else:
            work_id, self._work_id_state = claim_work_id(self._work_id_state)
        if cutlass.const_expr(self.work_id_offset != 0):
            work_id = work_id + Int32(self.work_id_offset)
        work_tile, self._mapping_state = map_contiguous_fc1_work_id(work_id, self._mapping_state)
        return work_tile

    def __extract_mlir_values__(self) -> list:
        values = super().__extract_mlir_values__()
        for state in (self._work_id_state, self._mapping_state):
            values.extend(extract_mlir_values(state))
        return values

    def __new_from_mlir_values__(self, values: list) -> "ContiguousFc1Scheduler":
        base_value_count = len(super().__extract_mlir_values__())
        if len(values) < base_value_count:
            raise ValueError(
                "ContiguousFc1Scheduler MLIR value count is smaller than "
                f"its base state: expected at least {base_value_count}, got {len(values)}."
            )
        result = super().__new_from_mlir_values__(values[:base_value_count])
        value_index = base_value_count

        def rebuild(state):
            nonlocal value_index
            state_value_count = len(extract_mlir_values(state))
            rebuilt_state = new_from_mlir_values(
                state,
                values[value_index : value_index + state_value_count],
            )
            value_index += state_value_count
            return rebuilt_state

        result._work_id_state = rebuild(self._work_id_state)
        result._mapping_state = rebuild(self._mapping_state)
        if value_index != len(values):
            raise ValueError(
                f"ContiguousFc1Scheduler MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )

        for field_name in (
            "expert_count",
            "intermediate_gateup_size",
            "hidden_size",
            "enable_fc1",
            "enable_fc2",
            "mma_tiler_mnk",
            "cluster_shape_mn",
            "use_2cta_instrs",
            "token_padding_block",
            "sf_padding_block",
            "work_id_mode",
            "work_id_counter_region",
            "work_id_counter_reset_mode",
            "is_swap_ab",
            "launch_cluster_count",
            "mapping_cta_tile_shape_mnk",
            "mapping_cluster_shape_mn",
            "hint",
            "group_hint",
            "raster_group_n",
            "work_id_offset",
            "early_exit_cluster_start",
            "early_exit_work_id_limit",
            "_mixed_worker",
            "needs_fallback_registration",
        ):
            setattr(result, field_name, getattr(self, field_name))
        result.work_tile_type = self.work_tile_type
        result._cluster_pipeline = self._cluster_pipeline
        return result


__all__ = ["ContiguousFc1Scheduler"]
