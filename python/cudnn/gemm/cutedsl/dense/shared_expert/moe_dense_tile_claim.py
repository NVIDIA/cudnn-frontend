# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Counter tile scheduler of the dense GEMMs: a claim warp per CTA takes its cluster's next tile from a caller-zeroed
int32 counter (the grouped MoE scheduler's cluster claim) and hands it to the CTA's warps through a ring."""

import copy

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import extract_mlir_values, new_from_mlir_values

from cudnn._cutlass_helpers.static_persistent_tile_scheduler import StaticPersistentTileScheduler
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from ...grouped.moe_persistent_scheduler import MoEPersistentTileScheduler, MoESchedulerParams, MoEWorkTileInfo

#: The claim warp's ring: the load warp may read a tile ahead of the MMA warps.
NUM_CLAIM_STAGES = 2
#: Bytes behind workspace_ptr: the claim counter, which the caller zeroes once before the launch (or the base).
CLAIM_WORKSPACE_BYTES = 4


class ClaimedTileScheduler(StaticPersistentTileScheduler):
    """Static scheduler's work list and tile math, but each next linear index is the claim warp's, read from its ring in
    order: read n sits at stage n % stages, so the executed-tile count is the only added state. Each read frees its
    slot through consume_then_arrive, so the slot is read before the claim warp may refill it (zero: the release-zero)."""

    def __init__(self, static_scheduler, claim_pipeline, claims, zero, num_stages=NUM_CLAIM_STAGES):
        super().__init__(
            static_scheduler.params,
            static_scheduler.num_persistent_clusters,
            static_scheduler._current_work_linear_idx,
            static_scheduler.cta_id_in_cluster,
            static_scheduler._num_tiles_executed,
        )
        self._claim_pipeline = claim_pipeline
        self._claims = claims
        self._zero = zero
        self._num_stages = num_stages

    def __new_from_mlir_values__(self, values):
        return ClaimedTileScheduler(super().__new_from_mlir_values__(values), self._claim_pipeline, self._claims, self._zero, self._num_stages)

    def _read_claim(self):
        claims_read = self._num_tiles_executed
        stage = claims_read % self._num_stages
        phase = (claims_read // self._num_stages) % 2
        state = pipeline.PipelineState(self._num_stages, cutlass.Int32(0), stage, phase)
        self._claim_pipeline.consumer_wait(state)
        claim = self._claims[(0, stage)]
        self._current_work_linear_idx = claim
        cute.arch.fence_proxy("async.shared", space="cta")
        # The slot's empty barrier, as consumer_release arrives on it (every consumer thread once).
        consume_then_arrive(self._claim_pipeline.sync_object_empty.get_barrier(stage), claim, self._zero)

    def initial_work_tile_info(self):
        self._read_claim()
        return self.get_current_work()

    def advance_to_next_work(self, *, advance_count=1):
        self._num_tiles_executed += advance_count
        self._read_claim()


def make_claim_storage_struct():
    """The ring and the cluster broadcast, for the kernel's SharedStorage (a field named by the caller)."""
    return MoEPersistentTileScheduler.make_storage_struct(NUM_CLAIM_STAGES, True)


class TileClaimRing:
    """Built by every thread before the cluster's barrier-init sync: the ring (consumers: num_consumer_threads of this
    CTA) and the grouped kernels' cluster claim on the counter at workspace_ptr. release_zero_arg: the kernel's release-zero
    argument (the host passes the literal 0); its only use is the release_zero() call here."""

    def __init__(self, claim_storage, workspace_ptr, cta_tile_shape_mnk, cluster_shape_mn, num_consumer_threads, claim_barrier_id, release_zero_arg):
        self.zero = release_zero(release_zero_arg)
        self.claims = claim_storage.sInfo.get_tensor(cute.make_layout((4, NUM_CLAIM_STAGES), stride=(1, 4)))
        self.pipeline = pipeline.PipelineAsync.create(
            barrier_storage=claim_storage.tile_info_mbar.data_ptr(),
            num_stages=NUM_CLAIM_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_consumer_threads),
            defer_sync=True,
        )
        # Only the claim part of the grouped scheduler runs: its expert offsets (here the counter word) are never read.
        counter_ptr = cute.make_ptr(cutlass.Int32, workspace_ptr.toint(), AddressSpace.gmem, assumed_align=4)
        self.cluster_claim = MoEPersistentTileScheduler.create(
            MoESchedulerParams("2Dx3D", (1, 0, 0), cta_tile_shape_mnk, cluster_shape_mn, use_dynamic_sched=True),
            cute.make_tensor(counter_ptr, cute.make_layout(1)),
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            counter_ptr=counter_ptr,
            sched_storage=claim_storage,
        )
        self.cluster_claim.internal_init()
        self.sync_barrier = pipeline.NamedBarrier(barrier_id=claim_barrier_id, num_threads=32)

    def __extract_mlir_values__(self):
        return extract_mlir_values(self.cluster_claim)

    def __new_from_mlir_values__(self, values):
        ring = copy.copy(self)
        ring.cluster_claim = new_from_mlir_values(self.cluster_claim, values)
        return ring

    def scheduler(self, static_scheduler):
        """A consumer warp's scheduler: static_scheduler's tile math on the claimed indices."""
        return ClaimedTileScheduler(static_scheduler, self.pipeline, self.claims, self.zero, NUM_CLAIM_STAGES)

    @cute.jit
    def produce(self, total_tiles: cutlass.Int32):
        """The claim warp: every claim published, the first past the end included (it ends the consumers' loops)."""
        scheduler = self.cluster_claim
        claims = self.claims
        claim_pipeline = self.pipeline
        claim_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_CLAIM_STAGES)
        claim = cutlass.Int32(0)
        while claim < total_tiles:
            # Acquire first: a tile is claimed only when the ring can hold it.
            claim_pipeline.producer_acquire(claim_producer_state)
            claim = scheduler._fetch_next_cluster_idx()
            scheduler._release_cluster_idx()
            with cute.arch.elect_one():
                claims[(0, claim_producer_state.index)] = claim
            cute.arch.fence_proxy("async.shared", space="cta")
            self.sync_barrier.arrive_and_wait()
            claim_pipeline.producer_commit(claim_producer_state)
            claim_producer_state.advance()
        # Hold the cluster leader until every peer has released the last claim, as the grouped scheduler does.
        no_tile = MoEWorkTileInfo(expert_idx=cutlass.Int32(-1), tile_m_idx=cutlass.Int32(0), tile_n_idx=cutlass.Int32(0), k_tile_cnt=cutlass.Int32(0))
        scheduler._wait_last_cluster_release(no_tile)
        claim_pipeline.producer_tail(claim_producer_state)
