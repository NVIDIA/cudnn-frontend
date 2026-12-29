# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM-specialized token_in for the Rubin dgrad megakernel without a combine (``token_back_mode`` None).

Roles. The ``K`` dFC2-role persistent clusters (``plan.py``) do not dispatch: their transfer
warps only run the size / metadata prologue and the kernel tail. The transfer warps of the other clusters (dFC1 role:
they never run dFC2, see ``SmRolePhaseInterleavedFc12Scheduler``; stride-spread over the grid, so the pull is spread
over the GPCs) pull the whole rank's dispatch, in the dFC2 demand order (expert-major dense rows, static striding over
the dFC1-role warps in role-index order):

* locate: rounds of 32 dense rows per warp, one lane each (source metadata + the token's route words in parallel);
  a row is an *owner* when it is the smallest local destination of its source token (rank input dedup);
* pull: every owner's row is TMA-pulled in segments (a segment of the row + its scale segment per slot) into the
  SMEM slots of its warp (as many as its share of the staging holds), so that many segment pulls are in flight per
  warp; the oldest slot is drained once the ring is full;
* store: each staged segment is written to every local route row (bulk S2G) with its scale segment; after the full
  bulk wait of the row's last segment each route's ready counter is released.

Without input dedup (``input_dedup_mode="off"``, ``dispatch_pull_every_route``) the router still builds the rank-dedup
route table, but every valid pool row is its own owner with only its own route: each route row is pulled, written and
released on its own (the remote traffic of a dispatch without dedup, through the same path).

Staging. The slots live in the last operand units of the dFC1-role CTA's unit pool (the dFC1 B-reuse unit ring,
``_plan_unit_ring`` of the MegaMoE kernel): the dFC1 ring runs on the other units while the dispatch holds them, and
once the CTA's pull is drained they are granted back to the ring (stream release, ``ring.py``). The staging size is
fixed by the plan; the segment size follows from it (``set_staging``), so any hidden size runs through the same slots.

Ready publish: after the bulk writes of a row's last segment completed, lane ``l`` releases the ready counters of
routes ``l``, ``l + 32``, ... with an asynchronous GPU-scope release add, all lanes at once (one instruction per 32
routes instead of a per-route elected loop on the transfer warp's critical path).

The kernel tail and the router's sizes copy it needs are in ``sync.py``.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Boolean, Int32, Int64

from ....api import ImplDesc, OptionalRequirement, ProblemDesc
from ....helpers.device_workspace import DeviceWorkspace
from ....helpers.iket_compat import iket
from ....helpers.ptx_helpers import cp_async_bulk_s2g, red_async_add_release_gpu_s32, tma_load_1d
from ....helpers.smem_workspace import SmemWorkspace
from ....helpers.utils import ceil_div
from ...token_protocol import TokenSrcMetadata
from ..token_comm_deterministic import TokenCommDeterministic, _copy_atom, _mark_alignment
from .plan import SmDispatchRolePlan
from .ring import OperandUnitRing
from .sync import EarlySizesRouter, EarlyTail

class TokenCommDeterministicSmSpecialized(EarlyTail, TokenCommDeterministic):
    """Deterministic token comm with the SM-specialized token_in and the early kernel tail (module docstring)."""

    # Widest pulled segment (elements) of a row that is not staged whole: such a row is pulled in ceil(hidden / this)
    # equal segments, and every transfer warp gets as many slots of one segment as its share of the staging holds.
    _LANES = 32
    _SEGMENT_GRANULE = 512
    DISPATCH_SEGMENT_ELEMENTS = 4096
    # The router with the sizes copy of the early tail (sync.py).
    router_class = EarlySizesRouter
    token_in_record_smem_region = "nvlink.token_comm.main_smem.sm_specialized.route_records"
    ab_ring_mailbox_region = "nvlink.token_comm.main_smem.sm_specialized.ab_ring_mailbox"

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            **super().impl_desc_require(),
            # Persistent clusters of the dFC2 role (they do not dispatch).
            "dispatch_dfc2_role_clusters": int,
            # No input dedup: pull every route row (the router still runs in rank-dedup mode for its route table).
            "dispatch_pull_every_route": bool,
            # Compile-time role mask of the locality-domain parity map (None: stride map; plan.py).
            "dispatch_dfc2_role_mask": OptionalRequirement(Optional[tuple]),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        super().__init__(problem_desc, impl_desc)
        self.dispatch_dfc2_role_clusters = impl_desc["dispatch_dfc2_role_clusters"]
        self.dispatch_pull_every_route = impl_desc["dispatch_pull_every_route"]
        self.dispatch_dfc2_role_mask = impl_desc.get("dispatch_dfc2_role_mask")
        self._unit_ring = OperandUnitRing()

    @property
    def role_plan(self) -> SmDispatchRolePlan:
        return SmDispatchRolePlan(
            launch_clusters=self.promised_launchable_sm_count // 2,
            dfc2_role_clusters=self.dispatch_dfc2_role_clusters,
            role_mask=self.dispatch_dfc2_role_mask,
        )

    # ------------------------------------------------------------------------------------------------ host side
    @property
    def worst_case_sf_token_count(self) -> int:
        # Every SF row a route word can address (route_sf_row_bound; a capped receive capacity keeps the rows of the
        # truncated sizes, whose SF offsets come from the untruncated ones).
        return max(super().worst_case_sf_token_count, self._router.route_sf_row_bound)

    @property
    def max_fc1_ready_slot_count(self) -> int:
        return max(super().max_fc1_ready_slot_count, self._router.route_ready_slot_bound)

    @property
    def route_words(self) -> int:
        """Route words per lane: lane ``l`` holds routes ``l``, ``l + 32``, ..."""
        return (self.topk + self._LANES - 1) // self._LANES

    @property
    def dispatch_row_slot_bytes(self) -> int:
        """A whole row and its scale row, 128-byte aligned."""
        sf_bytes = self.activation_sf_hidden_padded * int(self.activation_sf_dtype.width) // 8
        return ceil_div(self.bytes_per_token + sf_bytes, 128) * 128

    def set_staging(self, staging_bytes: int) -> None:
        """Size the slots for ``staging_bytes`` of staging SMEM per CTA (``staging_bytes / transfer_warp_count`` per
        transfer warp).

        A slot holds a segment of a row and its scale segment (128-byte aligned). Whole rows when two fit a warp's
        share; else ``dispatch_segments`` equal segments of ``dispatch_segment_elements`` (a multiple of 512, at most
        ``DISPATCH_SEGMENT_ELEMENTS``; the last one may be shorter). Each warp gets ``dispatch_slots`` slots (all its
        share holds)."""
        data_width, sf_width = int(self.activation_dtype.width), int(self.activation_sf_dtype.width)
        warp_bytes = staging_bytes // self.transfer_warp_count
        if 2 * self.dispatch_row_slot_bytes <= warp_bytes:
            segment, segments = self.hidden_size, 1
            self.dispatch_slot_bytes = self.dispatch_row_slot_bytes
        else:
            segments = ceil_div(self.hidden_size, self.DISPATCH_SEGMENT_ELEMENTS)
            segment = ceil_div(ceil_div(self.hidden_size, segments), self._SEGMENT_GRANULE) * self._SEGMENT_GRANULE
            segments = ceil_div(self.hidden_size, segment)
            segment_sf = segment // self.activation_sf_vector_size
            self.dispatch_slot_bytes = ceil_div(segment * data_width // 8 + segment_sf * sf_width // 8, 128) * 128
        self.dispatch_segment_elements = segment
        self.dispatch_segments = segments
        self.dispatch_slots = warp_bytes // self.dispatch_slot_bytes

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        super().register_device_workspace(workspace)
        self.register_early_tail(workspace)

    def register_smem_regions(self, workspace: SmemWorkspace) -> None:
        slots = self.transfer_warp_count * self.dispatch_slots
        workspace.register_mbarrier(self.token_in_mbarrier_region, slots)
        workspace.register_tensor(
            self.expert_sizes_smem_region, cutlass.Int32, (self.experts_per_rank,), byte_alignment=16
        )
        # Per slot: owner route words (route s at column s) and segment index, stashed at pull issue.
        workspace.register_tensor(
            self.token_in_record_smem_region, cutlass.Int64, (slots, self.topk + 1), byte_alignment=16
        )
        # The AB ring's grow mailbox (ring.py).
        workspace.register_tensor(
            self.ab_ring_mailbox_region, cutlass.Int32, (OperandUnitRing.MAILBOX_BYTES // 4,), byte_alignment=16
        )

    # ------------------------------------------------------------------------------------------------ token_in
    @cute.jit
    def token_in_staged(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, staging, ab_ring) -> None:
        """Transfer warps: prologue, dFC1-role ring pull (slots from SMEM address ``staging``), stream release, then
        early-tail arrive.

        ``ab_ring`` is ``(ab_empty_mbar, base, total, mailbox, pair)``: the staging region is AB units
        ``[base, total)`` (ring.py), and once this CTA's pull is drained those units go back to the dFC1 ring."""
        self._token_in_prologue(smem_workspace, smem_base)
        self._token_in_ring(smem_workspace, smem_base, staging)
        self._stream_release(ab_ring)
        self._tail_early_arrive()

    @cute.jit
    def _stream_release(self, ab_ring) -> None:
        """dFC1-role CTA, pull drained (every slot read by its bulk stores, which completed): order the slots' generic
        reads before the async-proxy TMA writes of the dFC1 ring, then one lane grants the lent AB units (one
        empty credit each) and raises this CTA's flag in both CTAs of the pair (the leader's MMA posts the grow)."""
        ab_empty_mbar, base, total, mailbox, pair = ab_ring
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        pipeline.NamedBarrier(
            barrier_id=self.token_in_size_barrier_id, num_threads=self.transfer_thread_count
        ).arrive_and_wait()
        if self.is_dispatch_cta():
            if (self._transfer_warp_idx == Int32(0)) & (self._lane_idx == Int32(0)):
                self._unit_ring.grant(ab_empty_mbar, base, total)
                self._unit_ring.raise_flag(mailbox, pair)
        cute.arch.sync_warp()

    @cute.jit
    def _token_in_prologue(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """The prologue of ``TokenCommDeterministic.token_in``: sizes / metadata waits, size staging into SMEM and
        the transfer warps' size barrier."""
        transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        sizes = self._router.sizes_tensor(self._device_workspace)
        iket.range_push("token_in.wait_sizes_ready")
        self._router.wait_for_sizes_ready(self._device_workspace)
        iket.range_pop()
        iket.range_push("token_in.stage_sizes")
        owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        owner_expert_begin = self._local_rank * Int32(self.experts_per_rank)
        source_sizes = cute.make_tensor(sizes.iterator + owner_expert_begin, cute.make_layout((self.experts_per_rank,)))
        copy_elements = 4 if self.experts_per_rank % 4 == 0 else 1
        source_size_vectors = cute.zipped_divide(
            (_mark_alignment(source_sizes, 16) if cutlass.const_expr(copy_elements == 4) else source_sizes),
            (copy_elements,),
        )
        destination_size_vectors = cute.zipped_divide(owned_sizes, (copy_elements,))
        size_vector_count = cute.size(destination_size_vectors, mode=[1])
        size_copy_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(
                cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL if copy_elements == 4 else cute.nvgpu.LoadCacheMode.ALWAYS
            ),
            cutlass.Int32,
            num_bits_per_copy=copy_elements * 32,
        )
        size_copy_rounds = ceil_div(size_vector_count, self.transfer_thread_count)
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
        for size_copy_round in cutlass.range_constexpr(size_copy_rounds):
            vector_idx = Int32(size_copy_round * self.transfer_thread_count) + transfer_thread_idx
            if vector_idx < Int32(size_vector_count):
                cute.copy(
                    size_copy_atom, source_size_vectors[None, vector_idx], destination_size_vectors[None, vector_idx]
                )
        cute.arch.cp_async_commit_group()
        iket.range_pop()
        iket.range_push("token_in.wait_metadata_ready")
        self._router.wait_for_metadata_ready(self._device_workspace)
        # The peers' rows this flag publishes were written with generic stores; token_in pulls them with TMA (async
        # proxy), so the acquire is followed by a proxy fence.
        cute.arch.fence_proxy("async.global")
        iket.range_pop()
        cute.arch.cp_async_wait_group(0)
        iket.range_push("token_in.size_barrier")
        pipeline.NamedBarrier(
            barrier_id=self.token_in_size_barrier_id, num_threads=self.transfer_thread_count
        ).arrive_and_wait()
        iket.range_pop()

    @cute.jit
    def _slot(self, staging, slot_row):
        """Segment and scale segment (``(sf_vector, segment scales):(0, 1)``) views of staging slot ``slot_row``."""
        segment_bytes = self.dispatch_segment_elements * int(self.activation_dtype.width) // 8
        address = staging + slot_row * Int32(self.dispatch_slot_bytes)
        row = cute.make_tensor(cute.make_ptr(self.activation_dtype, address, AddressSpace.smem, assumed_align=128),
                               cute.make_layout((self.dispatch_segment_elements,)))
        sf = cute.make_tensor(
            cute.make_ptr(self.activation_sf_dtype, address + Int32(segment_bytes), AddressSpace.smem,
                          assumed_align=128),
            cute.make_layout((self.activation_sf_vector_size, self.activation_sf_hidden_padded), stride=(0, 1)))
        return row, sf

    @cute.jit
    def _token_in_ring(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, staging) -> None:
        iket.range_push("token_in.sm_specialized_pull")
        stages = self.dispatch_slots
        lane_idx = self._lane_idx
        transfer_warp_idx = self._transfer_warp_idx
        # dFC1-role CTAs (role index >= 2K) pull; dFC2-role CTAs (role index < 2K) do not.
        skip_ctas = self.role_plan.role_count_device() * Int32(2)
        role_cta_idx = self._role_cta_idx()
        global_warp_idx = (role_cta_idx - skip_ctas) * Int32(self.transfer_warp_count) + transfer_warp_idx
        global_warp_count = (Int32(self.promised_launchable_sm_count) - skip_ctas) * Int32(self.transfer_warp_count)
        routes = self._device_workspace.ptr(self._router.input_dedup_routes_region)
        sf_atom = _copy_atom(self.activation_sf_dtype, 4 * int(self.activation_sf_dtype.width))
        destination_sf = self.fc1_activation_sf_tensor(self._device_workspace)
        destination_data = self._device_workspace.ptr(self.fc1_activation_region)
        ready = self._device_workspace.ptr(self.fc1_ready_region)
        records = smem_workspace.tensor(self.token_in_record_smem_region, smem_base)
        slot_base = transfer_warp_idx * Int32(stages)
        mbar_base = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base) + slot_base
        if lane_idx == Int32(0):
            for stage in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(mbar_base + Int32(stage), 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        pool_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        work_limit = Int32(0)
        for expert_sum in cutlass.range_constexpr(self.experts_per_rank):
            work_limit = work_limit + owned_sizes[Int32(expert_sum)]
        chunk_first = global_warp_idx
        if role_cta_idx < skip_ctas:
            chunk_first = work_limit
        # Locate cursor (expert-major walk of the dense valid rows); every lane of a round starts from it.
        current_expert = Int32(0)
        expert_valid_begin = Int32(0)
        expert_valid_end = owned_sizes[Int32(0)]
        # The segments of each owner are issued into the ring as the owner is found and the oldest issued segment is
        # stored once the ring is full, so the pull pipeline runs across owners and locate rounds. ``issued`` counts
        # issued segments, ``stored`` stored ones.
        issued = Int32(0)
        stored = Int32(0)
        while chunk_first < work_limit:
            owner_mask, owner_source, owner_words, current_expert, expert_valid_begin, expert_valid_end = (
                self._locate_round(chunk_first, global_warp_count, work_limit, current_expert, expert_valid_begin,
                                   expert_valid_end, owned_sizes, pool_bases, metadata_pointer, routes))
            for owner_lane in cutlass.range(32, unroll=1):
                if ((owner_mask >> owner_lane) & Int32(1)) != Int32(0):
                    record, source_global_token = self._gather_owner(owner_lane, owner_source, owner_words)
                    for segment in cutlass.range(self.dispatch_segments, unroll=1):
                        if issued - stored == Int32(stages):
                            drain_slot = stored % Int32(stages)
                            self._store(slot_base + drain_slot, mbar_base + drain_slot,
                                        (stored // Int32(stages)) & Int32(1), records, staging, sf_atom,
                                        destination_data, destination_sf, ready)
                            stored = stored + Int32(1)
                        issue_slot = issued % Int32(stages)
                        self._issue(record, source_global_token, segment, slot_base + issue_slot,
                                    mbar_base + issue_slot, records, staging)
                        issued = issued + Int32(1)
            chunk_first = chunk_first + Int32(32) * global_warp_count
        while stored < issued:
            drain_slot = stored % Int32(stages)
            self._store(slot_base + drain_slot, mbar_base + drain_slot, (stored // Int32(stages)) & Int32(1),
                        records, staging, sf_atom, destination_data, destination_sf, ready)
            stored = stored + Int32(1)
        cute.arch.sync_warp()
        iket.range_pop()

    def is_dispatch_cta(self):
        """This CTA has the dFC1 role (it pulls; its AB ring can grow)."""
        return self._role_cta_idx() >= self.role_plan.role_count_device() * Int32(2)

    def _role_cta_idx(self):
        """Linear CTA index in role order: dFC1 role iff >= 2K."""
        cluster_role = self.role_plan.role_index_device(self._linear_cta_idx // Int32(2))
        return cluster_role * Int32(2) + self._linear_cta_idx % Int32(2)

    @cute.jit
    def _locate_round(self, chunk_first, stride, work_limit, current_expert, expert_valid_begin, expert_valid_end,
                      owned_sizes, pool_bases, metadata_pointer, routes):
        """Lane ``l`` takes item ``chunk_first + l * stride``: it walks its own expert cursor from the warp cursor,
        loads its row's source metadata and the token's ``topk`` route words, and decides ownership (this pool row is
        the smallest local destination of the token; with ``dispatch_pull_every_route`` every valid row owns and keeps
        only its own route word). Returns the owner ballot, each lane's source token and route
        words (one list entry per route slot) and the warp cursor after the last valid lane. Lanes past the work
        limit are clamped to a valid row and never own."""
        lane_idx = self._lane_idx
        work = chunk_first + lane_idx * stride
        valid = work < work_limit
        if not valid:
            work = work_limit - Int32(1)
        lane_expert = current_expert
        lane_begin = expert_valid_begin
        lane_end = expert_valid_end
        while work >= lane_end:
            lane_begin = lane_end
            lane_expert = lane_expert + Int32(1)
            lane_end = lane_end + owned_sizes[lane_expert]
        pool_row = pool_bases[lane_expert] + work - lane_begin
        metadata = TokenSrcMetadata.load(metadata_pointer.toint() + Int64(pool_row) * Int64(TokenSrcMetadata.nbytes))
        source_global_token = metadata.src_rank * Int32(self.max_tokens_per_rank) + metadata.src_token
        words = []
        owner = valid
        for slot in cutlass.range_constexpr(self.topk):
            word = cute.arch.load(routes + source_global_token * Int32(self.topk) + Int32(slot), Int64)
            route_row = self._router.route_row(word)
            if cutlass.const_expr(self.dispatch_pull_every_route):
                if route_row != pool_row + Int32(1):
                    word = Int64(0)
            else:
                if (route_row != Int32(0)) & (route_row < pool_row + Int32(1)):
                    owner = Boolean(False)
            words.append(word)
        owner_mask = cute.arch.vote_ballot_sync(owner)
        valid_count = cute.arch.popc(cute.arch.vote_ballot_sync(valid))
        last_lane = Int32(valid_count) - Int32(1)
        current_expert = Int32(cute.arch.shuffle_sync(lane_expert, last_lane))
        expert_valid_begin = Int32(cute.arch.shuffle_sync(lane_begin, last_lane))
        expert_valid_end = Int32(cute.arch.shuffle_sync(lane_end, last_lane))
        return owner_mask, source_global_token, words, current_expert, expert_valid_begin, expert_valid_end

    @cute.jit
    def _gather_owner(self, owner_lane, source_global_token, words):
        """Owner ``owner_lane``'s route words laid out one route per lane (lane ``l`` word ``w`` = route ``32 w + l``),
        and its source token (broadcast)."""
        lane_idx = self._lane_idx
        record = []
        for word in cutlass.range_constexpr(self.route_words):
            lane_record = Int64(0)
            for slot in cutlass.range_constexpr(word * self._LANES, min(self.topk, (word + 1) * self._LANES)):
                lo = cute.arch.shuffle_sync(Int32(words[slot] & Int64(0xFFFFFFFF)), owner_lane)
                hi = cute.arch.shuffle_sync(Int32(words[slot] >> Int64(32)), owner_lane)
                if lane_idx == Int32(slot - word * self._LANES):
                    lane_record = (Int64(hi) << Int64(32)) | (Int64(lo) & Int64(0xFFFFFFFF))
            record.append(lane_record)
        source = Int32(cute.arch.shuffle_sync(source_global_token, owner_lane))
        return record, source

    @cute.jit
    def _issue(self, record, source_global_token, segment, slot_row, barrier, records, staging) -> None:
        """Stash the owner's route words and the segment index in SMEM and TMA-pull segment ``segment`` of its row
        and of its scale row into slot ``slot_row``."""
        lane_idx = self._lane_idx
        for word in cutlass.range_constexpr(self.route_words):
            if lane_idx + Int32(word * self._LANES) < Int32(self.topk):
                records[slot_row, Int32(word * self._LANES) + lane_idx] = record[word]
        if cutlass.const_expr(self.dispatch_segments > 1):
            if lane_idx == Int32(0):
                records[slot_row, self.topk] = Int64(segment)
        cute.arch.sync_warp()
        slot_data, slot_sf = self._slot(staging, slot_row)
        data_bytes, sf_bytes, data_offset, sf_offset = self._segment_extent(segment)
        source_rank = source_global_token // Int32(self.max_tokens_per_rank)
        source_token = source_global_token % Int32(self.max_tokens_per_rank)
        peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), source_rank, Int64(0))
        source_data_address = (self._token_comm_args.activation.iterator.toint() + peer_offset
                               + Int64(source_token) * Int64(self.bytes_per_token) + Int64(data_offset))
        remote_sf = cute.make_tensor(cute.make_ptr(
            self._token_comm_args.activation_sf.dtype,
            self._token_comm_args.activation_sf.iterator.toint() + peer_offset,
            AddressSpace.gmem, assumed_align=self._token_comm_args.activation_sf.iterator.max_alignment),
            self._token_comm_args.activation_sf.layout)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, data_bytes + sf_bytes)
            tma_load_1d(slot_data.iterator, source_data_address, barrier, data_bytes)
            tma_load_1d(slot_sf.iterator, remote_sf[Int64(source_token), None].iterator.toint() + Int64(sf_offset),
                        barrier, sf_bytes)
        cute.arch.sync_warp()

    @cute.jit
    def _segment_extent(self, segment):
        """(data bytes, scale bytes, data byte offset, scale byte offset) of segment ``segment`` of a row."""
        row_sf_bytes = self.activation_sf_hidden_padded * int(self.activation_sf_dtype.width) // 8
        if cutlass.const_expr(self.dispatch_segments == 1):
            return Int32(self.bytes_per_token), Int32(row_sf_bytes), Int32(0), Int32(0)
        segment_bytes = self.dispatch_segment_elements * int(self.activation_dtype.width) // 8
        segment_sf_bytes = (self.dispatch_segment_elements // self.activation_sf_vector_size
                            * int(self.activation_sf_dtype.width) // 8)
        data_offset = segment * Int32(segment_bytes)
        sf_offset = segment * Int32(segment_sf_bytes)
        data_bytes = Int32(segment_bytes)
        sf_bytes = Int32(segment_sf_bytes)
        if segment == Int32(self.dispatch_segments - 1):
            data_bytes = Int32(self.bytes_per_token) - data_offset
            sf_bytes = Int32(row_sf_bytes) - sf_offset
        return data_bytes, sf_bytes, data_offset, sf_offset

    @cute.jit
    def _store(self, slot_row, barrier, phase, records, staging, sf_atom, destination_data,
               destination_sf, ready) -> None:
        """Wait for slot ``slot_row``'s pull and write its segment and scale segment to every local route row. After
        the row's last segment, wait for all its bulk writes and release each route's ready counter; after an earlier
        segment, only for the slot's bulk reads."""
        lane_idx = self._lane_idx
        cute.arch.mbarrier_wait(barrier, phase)
        record = []
        for word in cutlass.range_constexpr(self.route_words):
            lane_record = Int64(0)
            if lane_idx + Int32(word * self._LANES) < Int32(self.topk):
                lane_record = records[slot_row, Int32(word * self._LANES) + lane_idx]
            record.append(lane_record)
        segment = Int32(0)
        if cutlass.const_expr(self.dispatch_segments > 1):
            segment = Int32(records[slot_row, self.topk])
        data_bytes, _, data_offset, _ = self._segment_extent(segment)
        stage, slot_sf = self._slot(staging, slot_row)
        source_sf_values = cute.slice_(slot_sf, (0, None))
        source_sf_vectors = cute.zipped_divide(source_sf_values, (4,))
        for slot in cutlass.range_constexpr(self.topk):
            word = record[slot // self._LANES]
            lo = cute.arch.shuffle_sync(Int32(word & Int64(0xFFFFFFFF)), Int32(slot % self._LANES))
            hi = cute.arch.shuffle_sync(Int32(word >> Int64(32)), Int32(slot % self._LANES))
            route = (Int64(hi) << Int64(32)) | (Int64(lo) & Int64(0xFFFFFFFF))
            if route != Int64(0):
                destination_row = self._router.route_row(route) - Int32(1)
                destination_address = (destination_data.toint() + Int64(destination_row) * Int64(self.bytes_per_token)
                                       + Int64(data_offset))
                dst = cute.make_ptr(self.activation_dtype, destination_address, AddressSpace.gmem, assumed_align=16)
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(dst, stage.iterator, data_bytes)
                cute.arch.sync_warp()
                sf_row = self._router.route_sf_row(route, destination_row)
                sf_row_view = destination_sf[Int64(sf_row), ((None, None), None)]
                sf_values = cute.group_modes(cute.slice_(sf_row_view, (0, None, None)), 0, 2)
                sf_vectors = cute.zipped_divide(sf_values, (4,))
                row_vectors = cute.size(sf_vectors, mode=[1])
                if cutlass.const_expr(self.dispatch_segments == 1):
                    for sf_round in cutlass.range_constexpr(ceil_div(row_vectors, 32)):
                        vector = Int32(sf_round * 32) + lane_idx
                        if vector < Int32(row_vectors):
                            cute.copy(sf_atom, source_sf_vectors[None, vector], sf_vectors[None, vector])
                else:
                    # This segment's scale vectors: [segment * per_segment, ...) of the row, staged from 0 on.
                    per_segment = self.dispatch_segment_elements // self.activation_sf_vector_size // 4
                    first = segment * Int32(per_segment)
                    for sf_round in cutlass.range_constexpr(ceil_div(per_segment, 32)):
                        vector = Int32(sf_round * 32) + lane_idx
                        if (vector < Int32(per_segment)) & (first + vector < Int32(row_vectors)):
                            cute.copy(sf_atom, source_sf_vectors[None, vector], sf_vectors[None, first + vector])
        cute.arch.sync_warp()
        cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(self.dispatch_segments == 1):
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.sync_warp()
            self._publish(record, ready)
        else:
            if segment == Int32(self.dispatch_segments - 1):
                cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.sync_warp()
                self._publish(record, ready)
            else:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.sync_warp()

    @cute.jit
    def _publish(self, record, ready) -> None:
        """Lane l releases routes l, l + 32, ... (asynchronous GPU-scope release add, all lanes at once): the row's
        bulk writes are complete and ordered before it."""
        lane_idx = self._lane_idx
        for word in cutlass.range_constexpr(self.route_words):
            if lane_idx + Int32(word * self._LANES) < Int32(self.topk):
                if record[word] != Int64(0):
                    ready_slot = self._router.route_ready_slot(record[word],
                                                               self._router.route_row(record[word]) - Int32(1))
                    red_async_add_release_gpu_s32(ready + ready_slot, Int32(1))
        cute.arch.sync_warp()


__all__ = ["TokenCommDeterministicSmSpecialized"]
