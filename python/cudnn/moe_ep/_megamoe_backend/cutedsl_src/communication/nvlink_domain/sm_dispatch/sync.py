# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Kernel tail of the SM-specialized dispatch (``EarlyTail``) and the router's sizes copy it needs
(``EarlySizesRouter``).

Kernel tail ("early"; the mode requires a kernel without a combine, launched without programmatic dependent launch):
* the router copies the final per-expert sizes into a local tail-reset copy right before it publishes sizes_ready;
  ``local_expert_sizes`` returns that copy and the scheduler's sizes_ready wait is dropped (the router finished
  before the megakernel on the same stream);
* right after its token_in every CTA's transfer warps arrive on a grid counter (arrive-only); CTA 0 waits, zeroes
  ``sizes`` / ``sizes_ready`` (the only shared counters a peer's next router writes without first depending on this
  kernel's end) and does the cross-rank arrive -- hidden behind compute;
* right after all dFC2-role CTAs finish their dFC2 tiles (and remote ``dprob`` atomic adds), the last dFC2-role CTA
  publishes a cross-rank ``dprob_done`` arrival -- hidden behind the dFC1 tail;
* kernel end: one all-wait grid barrier, every CTA zeroes its slice of the local tail space and of the rest of the
  shared tail space, and CTA 0 waits for the peers' (long since arrived) early and ``dprob_done`` signals.
"""

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32

from ....helpers.device_workspace import DeviceWorkspace
from ....helpers.iket_compat import iket
from ....helpers.ptx_helpers import nanosleep, red_add_relaxed_sys_s32, special_register_u32
from ....helpers.software_sync import NvlinkBarrier
from ....helpers.utils import ceil_div
from ..token_comm_deterministic import _MetadataPushRouter, _SortedElement

class EarlySizesRouter(_MetadataPushRouter):
    """Router of the early kernel tail: copy the final per-expert sizes (after the receive-limit truncation; the
    caller synchronized the CTA) into the local copy the megakernel reads, then publish sizes_ready as before. Its
    counting sort recomputes the ``match.any`` masks instead of carrying them (spill-free)."""

    # The SM-specialized token_in walks the truncated sizes and sizes its SF / ready regions by the route bounds.
    dedup_capped_receive = True

    sizes_copy_region = "nvlink.token_comm.sm_specialized.sizes_copy"

    @cute.jit
    def _build_histogram(self, expert_registers: cute.Tensor, histogram: cute.Tensor):
        """``_MetadataPushRouter._build_histogram`` without keeping the per-element ``match.any`` masks: with 32
        elements per lane, 32 experts + 32 masks live from the histogram to the sort exceeded the 128-register cap of
        the 512-thread CTA (router STACK 64-96). ``_sort_router_elements`` recomputes them."""
        lane_mask_less_than = (Int32(1) << self._router_lane_idx) - Int32(1)
        for register_idx in cutlass.range_constexpr(cute.size(expert_registers)):
            expert = expert_registers[register_idx]
            match_mask = Int32(cute.arch.match_sync(0xFFFFFFFF, expert, kind="any"))
            histogram_slot = expert * Int32(self.router_warps_per_cta + 1) + self._router_warp_idx
            rank_in_group = Int32(cute.arch.popc(match_mask & lane_mask_less_than))
            if rank_in_group == Int32(0):
                cute.arch.atomic_add(
                    histogram.iterator + histogram_slot, Int32(cute.arch.popc(match_mask)), sem="relaxed", scope="cta"
                )
        cute.arch.sync_threads()
        return None

    @cute.jit
    def _sort_router_elements(self, expert_registers, match_masks, score_registers, sorted_elements,
                              expert_run_starts, warp_histogram, topk_index_type) -> None:
        """``_MetadataPushRouter._sort_router_elements`` with each ``match.any`` mask recomputed (``match_masks`` is
        None): the same experts in the same lanes give the same masks, so the stable counting-sort order and the
        outputs are unchanged."""
        lane_mask_less_than = (Int32(1) << self._router_lane_idx) - Int32(1)
        for register_idx in cutlass.range_constexpr(cute.size(expert_registers)):
            expert = expert_registers[register_idx]
            match_mask = Int32(cute.arch.match_sync(0xFFFFFFFF, expert, kind="any"))
            group_size = Int32(cute.arch.popc(match_mask))
            rank_in_group = Int32(cute.arch.popc(match_mask & lane_mask_less_than))
            warp_base = warp_histogram[expert, self._router_warp_idx]
            token_idx, topk_slot = self._router_value_coordinate(register_idx, topk_index_type)
            flat_topk_index = token_idx * Int32(self.topk) + topk_slot
            destination = expert_run_starts[expert] + warp_base + rank_in_group
            # Every lane in an equal-expert group reads the old cursor before its leader advances it.
            cute.arch.sync_warp()
            if rank_in_group == Int32(0):
                warp_histogram[expert, self._router_warp_idx] = warp_base + group_size
            if cutlass.const_expr(self.apply_topk_at_fc1):
                sorted_elements[destination] = _SortedElement(flat_topk_index, score_registers[register_idx]).pack()
            else:
                sorted_elements[destination] = _SortedElement(flat_topk_index, None).pack()
            cute.arch.sync_warp()

    @cute.jit
    def _publish_push_table_and_sizes_ready(self, sizes_ready: cute.Pointer) -> None:
        sizes = self._device_workspace.tensor(self.sizes_region)
        sizes_copy = self._device_workspace.ptr(self.sizes_copy_region)
        block_thread_count = self.router_warps_per_cta * 32
        for copy_round in cutlass.range_constexpr(ceil_div(self.expert_count_padded, block_thread_count)):
            expert = Int32(copy_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                cute.arch.store(sizes_copy + expert, sizes[expert])
        cute.arch.sync_threads()
        _MetadataPushRouter._publish_push_table_and_sizes_ready(self, sizes_ready)


class EarlyTail:
    """The early kernel tail as a mixin of ``TokenCommDeterministic`` (module docstring); the class also builds its
    router as an ``EarlySizesRouter``."""

    _SIGN_BIT = -2147483648  # 0x80000000 as Int32: sense bit of software grid counter

    tail_early_counter_region = "nvlink.token_comm.sm_specialized.early_grid_counter"
    tail_dispatch_done_region = "nvlink.token_comm.sm_specialized.dispatch_done"
    tail_dprob_counter_region = "nvlink.token_comm.sm_specialized.dprob_done_counter"
    tail_dprob_phase_region = "nvlink.token_comm.sm_specialized.dprob_done_phase"
    tail_dprob_signal_region = "nvlink.token_comm.sm_specialized.dprob_done_signal"
    publish_dispatch_done: bool = False

    @property
    def sizes_copy_row_ints(self) -> int:
        """Sizes copy: every padded expert (+1, rounded to 16 bytes)."""
        return (self.expert_count_padded + 1 + 3) // 4 * 4

    def register_early_tail(self, workspace: DeviceWorkspace) -> None:
        workspace.register(self.tail_early_counter_region, cutlass.Int32, (1,), buffer_space="local",
                           byte_alignment=16, reset="zero_on_first_allocate")
        if self.publish_dispatch_done:
            workspace.register(self.tail_dispatch_done_region, cutlass.Int32, (1,), buffer_space="local",
                               byte_alignment=16, reset="tail_reset")
        # Local count of dFC2-role CTAs that finished all dFC2 tiles / remote dprob adds; reset by reset_tail.
        workspace.register(self.tail_dprob_counter_region, cutlass.Int32, (1,), buffer_space="local",
                           byte_alignment=16, reset="tail_reset")
        # Persistent 2-slot period-4 ping-pong cross-rank completion signal for remote dprob atomic adds.
        workspace.register(self.tail_dprob_phase_region, cutlass.Int32, (1,), buffer_space="local",
                           byte_alignment=16, reset="zero_on_first_allocate")
        workspace.register(self.tail_dprob_signal_region, cutlass.Int32, (2,), buffer_space="shared",
                           byte_alignment=16, reset="zero_on_first_allocate")
        # Written by this rank's router right before it publishes sizes_ready; reset by the kernel tail, so a read
        # before the router's copy would see zeros, never a stale size.
        workspace.register(EarlySizesRouter.sizes_copy_region, cutlass.Int32, (self.sizes_copy_row_ints,),
                           buffer_space="local", byte_alignment=16, reset="tail_reset")

    # ------------------------------------------------------------------------------------------------ sizes
    @cute.jit
    def local_expert_sizes(self, device_workspace: DeviceWorkspace, local_rank: Int32) -> cute.Tensor:
        """The router's local sizes copy (the shared ``sizes`` are zeroed mid-kernel by the early tail)."""
        copy_base = device_workspace.ptr(EarlySizesRouter.sizes_copy_region)
        return cute.make_tensor(copy_base + local_rank * Int32(self.experts_per_rank),
                                cute.make_layout((self.experts_per_rank,)))

    @cute.jit
    def wait_for_sizes_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: int = 1000) -> None:
        """Scheduler warp: no wait and no read of the shared ``sizes_ready`` (zeroed mid-kernel by CTA 0): the router
        that wrote the sizes copy ran to completion before this kernel (same stream, no programmatic dependent
        launch). Keep this path free of work: a sizes copy here grew the 56-register scheduler warp's stack."""
        pass

    # ------------------------------------------------------------------------------------------------ early tail
    @cute.jit
    def _tail_rendezvous(self) -> None:
        cute.arch.barrier(barrier_id=self.grid_sync_barrier_id, number_of_threads=self.transfer_thread_count)

    @cute.jit
    def _tail_grid(self, counter, transfer_thread_idx, all_wait: bool, poll_sleep_ns: int = 0) -> None:
        """Software grid barrier on a sense-reversing counter (``SoftwareGridSync`` arithmetic). ``all_wait``: every
        CTA returns after every CTA arrived; otherwise non-leader CTAs only arrive (one release add) and return at
        once, and only the leader CTA (linear index 0) waits. Waiting CTAs poll with all lanes of transfer warp 0
        (warp-uniform in front of the CTA barrier), then acquire for all their transfer threads."""
        self._tail_rendezvous()
        is_leader = self._linear_cta_idx == Int32(0)
        delta = Int32(1)
        if is_leader:
            delta = Int32(Uint32(0x80000000) - (Uint32(self.promised_launchable_sm_count) - Uint32(1)))
        if cutlass.const_expr(all_wait):
            if self._transfer_warp_idx == Int32(0):
                old = Int32(0)
                if transfer_thread_idx == Int32(0):
                    old = cute.arch.atomic_add(counter, delta, sem="release", scope="gpu")
                old = Int32(cute.arch.shuffle_sync(old, Int32(0)))
                current = cute.arch.load(counter, Int32, sem="relaxed", scope="gpu")
                while ((current ^ old) & Int32(self._SIGN_BIT)) == Int32(0):
                    if cutlass.const_expr(poll_sleep_ns > 0):
                        nanosleep(poll_sleep_ns)
                    current = cute.arch.load(counter, Int32, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_gpu()
                cute.arch.sync_warp()
            self._tail_rendezvous()
        else:
            if is_leader:
                if self._transfer_warp_idx == Int32(0):
                    old = Int32(0)
                    if transfer_thread_idx == Int32(0):
                        old = cute.arch.atomic_add(counter, delta, sem="release", scope="gpu")
                    old = Int32(cute.arch.shuffle_sync(old, Int32(0)))
                    current = cute.arch.load(counter, Int32, sem="relaxed", scope="gpu")
                    while ((current ^ old) & Int32(self._SIGN_BIT)) == Int32(0):
                        if cutlass.const_expr(poll_sleep_ns > 0):
                            nanosleep(poll_sleep_ns)
                        current = cute.arch.load(counter, Int32, sem="relaxed", scope="gpu")
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.sync_warp()
                self._tail_rendezvous()
            else:
                if transfer_thread_idx == Int32(0):
                    cute.arch.atomic_add(counter, delta, sem="release", scope="gpu")

    @cute.jit
    def _tail_cross_rank_arrive(self, transfer_thread_idx) -> None:
        """Leader CTA: release everything this rank did (fence.sys after a CTA barrier, cumulative over the grid
        barrier) and add this rank's arrival into every peer's signal word of the current phase (the phase /
        direction encoding of ``NvlinkBarrier.arrive_and_wait``: period 4, two signal slots)."""
        phase_counter = self._device_workspace.ptr(NvlinkBarrier.phase_counter_region)
        signal = self._device_workspace.ptr(NvlinkBarrier.signal_region)
        status = cute.arch.load(phase_counter, Int32, sem="relaxed", scope="gpu") & Int32(3)
        signal_phase = status & Int32(1)
        signal_delta = Int32(1) - Int32(2) * (status >> Int32(1))
        self._tail_rendezvous()  # every thread's shared-space reset (and phase read) is before the fence
        if transfer_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        self._tail_rendezvous()
        signal_base = signal.toint()
        for rank_round in cutlass.range_constexpr(ceil_div(self.world_size, self.transfer_thread_count)):
            destination_rank = Int32(rank_round * self.transfer_thread_count) + transfer_thread_idx
            if destination_rank < Int32(self.world_size):
                red_add_relaxed_sys_s32(
                    self._token_comm_args.peer_rank_ptr_mapper.map(
                        signal_base, destination_rank, Int64(signal_phase * Int32(4))),
                    signal_delta,
                )
        self._tail_rendezvous()  # all phase reads happened before the increment
        if transfer_thread_idx == Int32(0):
            cute.arch.atomic_add(phase_counter, Int32(1), sem="relaxed", scope="gpu")

    @cute.jit
    def _tail_cross_rank_wait(self, transfer_thread_idx) -> None:
        """Leader CTA thread 0: wait until every rank arrived in the round this rank arrived in last (both early
        token_in arrival and dFC2 remote dprob completion)."""
        if transfer_thread_idx == Int32(0):
            phase_counter = self._device_workspace.ptr(NvlinkBarrier.phase_counter_region)
            signal = self._device_workspace.ptr(NvlinkBarrier.signal_region)
            status = (cute.arch.load(phase_counter, Int32, sem="relaxed", scope="gpu") - Int32(1)) & Int32(3)
            signal_phase = status & Int32(1)
            signal_target = Int32(self.world_size) * (Int32(1) - (status >> Int32(1)))
            while cute.arch.load(signal + signal_phase, Int32, sem="acquire", scope="sys") != signal_target:
                pass
            dprob_phase = self._device_workspace.ptr(self.tail_dprob_phase_region)
            dprob_signal = self._device_workspace.ptr(self.tail_dprob_signal_region)
            d_status = (cute.arch.load(dprob_phase, Int32, sem="relaxed", scope="gpu") - Int32(1)) & Int32(3)
            d_slot = d_status & Int32(1)
            d_target = Int32(self.world_size) * (Int32(1) - (d_status >> Int32(1)))
            while cute.arch.load(dprob_signal + d_slot, Int32, sem="acquire", scope="sys") != d_target:
                pass

    @cute.jit
    def epilogue_dprob_done_arrive(self, tidx, task_tile_boundary_bar, peer_mapper) -> None:
        """Called once per CTA by all epilogue warps when no further dFC2 tiles will run on this CTA.

        Only the ``2 * K`` dFC2-role CTAs ever emit remote ``dprob`` atomic adds. Each arrives after syncing its
        epilogue warps and issuing a sys-scope fence; the last dFC2-role CTA broadcasts this rank's ``dprob_done``
        signal to all peers (2-slot period-4 ping-pong, hidden behind the dFC1 tail)."""
        cluster_z = special_register_u32("ctaid.z")
        role_k = self.role_plan.role_count_device()
        if self.role_plan.role_index_device(cluster_z) < role_k:
            task_tile_boundary_bar.arrive_and_wait()
            if tidx == Int32(0):
                cute.arch.fence_acq_rel_sys()
                counter = self._device_workspace.ptr(self.tail_dprob_counter_region)
                old = cute.arch.atomic_add(counter, Int32(1), sem="acq_rel", scope="gpu")
                if old == role_k * Int32(2) - Int32(1):
                    phase_ptr = self._device_workspace.ptr(self.tail_dprob_phase_region)
                    signal_base = self._device_workspace.ptr(self.tail_dprob_signal_region).toint()
                    phase_val = cute.arch.load(phase_ptr, Int32, sem="relaxed", scope="gpu")
                    status = phase_val & Int32(3)
                    slot = status & Int32(1)
                    delta = Int32(1) - Int32(2) * (status >> Int32(1))
                    cute.arch.fence_acq_rel_sys()
                    for dest_rank in cutlass.range_constexpr(self.world_size):
                        red_add_relaxed_sys_s32(
                            peer_mapper.map(signal_base, Int32(dest_rank), Int64(slot * Int32(4))),
                            delta,
                        )
                    cute.arch.store(phase_ptr, phase_val + Int32(1), sem="relaxed", scope="gpu")

    def _tail_shared_granules(self):
        """(early, rest): 16-byte-granule byte ranges of the shared tail_reset prefix. ``early`` covers ``sizes`` and
        ``sizes_ready``, the only shared tail counters a peer's next router writes without first depending on this
        rank's kernel end (its size broadcast): CTA 0 zeroes them before the early cross-rank arrive and nothing may
        touch them at the kernel end (a peer may already have added into them). ``rest`` (metadata_ready, the
        input-dedup route table, ...) is written by the peers' next push only after every rank's next size broadcast,
        i.e. after this kernel ended, so every CTA zeroes its slice of it at the kernel end."""
        workspace = self._device_workspace
        end = workspace.tail_reset_bytes("shared")
        early = []
        for name in (self._router.sizes_region, self._router.sizes_ready_region):
            early.append((workspace.offset(name) // 16 * 16, (workspace.offset(name) + workspace.nbytes(name) + 15)
                          // 16 * 16))
        early.sort()
        rest, cursor = [], 0
        for start, stop in early:
            if start > cursor:
                rest.append((cursor, start))
            cursor = max(cursor, stop)
        if cursor < end:
            rest.append((cursor, end))
        return early, rest

    @cute.jit
    def _tail_zero_bytes(self, buffer_space: str, ranges, thread: Int32, thread_count) -> None:
        """Zero the 16-byte granules of ``ranges`` (compile-time byte ranges) with ``thread_count`` threads."""
        zero = cute.make_rmem_tensor((4,), Int32)
        for element in cutlass.range_constexpr(4):
            zero[element] = Int32(0)
        store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
        base = self._device_workspace._base[buffer_space].toint()
        for range_index in cutlass.range_constexpr(len(ranges)):
            start = ranges[range_index][0]
            count = (ranges[range_index][1] - start) // 16
            vectors = cute.make_tensor(
                cute.make_ptr(Int32, base + Int64(start), cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((count, 4), stride=(4, 1)))
            for reset_round in cutlass.range_constexpr((count + thread_count - 1) // thread_count):
                index = Int32(reset_round * thread_count) + thread
                if index < Int32(count):
                    cute.copy(store_atom, zero, vectors[index, None])

    @cute.jit
    def _tail_early_arrive(self) -> None:
        """Transfer warps, right after their token_in: every pull and every read of the shared size-broadcast /
        route-table planes of this CTA is complete (``token_src_metadata`` remains live for epilogue remote ``dprob``
        adds, which are gated by ``dprob_done``). Arrive-only: CTA 0 waits, zeroes the two size-broadcast targets and
        publishes this rank's cross-rank arrival."""
        transfer_thread_idx = self._transfer_warp_idx * Int32(32) + self._lane_idx
        iket.range_push("tail.early_arrive")
        self._tail_grid(self._device_workspace.ptr(self.tail_early_counter_region), transfer_thread_idx, False, 1000)
        iket.range_pop()
        if self._linear_cta_idx == Int32(0):
            iket.range_push("tail.early_publish")
            if cutlass.const_expr(self.publish_dispatch_done):
                if transfer_thread_idx == Int32(0):
                    cute.arch.store(
                        self._device_workspace.ptr(self.tail_dispatch_done_region),
                        Int32(1),
                        sem="release",
                        scope="gpu",
                    )
            early_ranges, _ = self._tail_shared_granules()
            self._tail_zero_bytes("shared", early_ranges, transfer_thread_idx, self.transfer_thread_count)
            self._tail_cross_rank_arrive(transfer_thread_idx)
            iket.range_pop()

    @cute.jit
    def reset_tail(self) -> None:
        """Kernel end: all-wait grid barrier, every CTA zeroes its slice of the local tail space and of the rest of
        the shared tail space, and CTA 0 waits for the peers' early token_in and dprob_done signals."""
        transfer_thread_idx = self._transfer_warp_idx * Int32(32) + self._lane_idx
        iket.range_push("tail.grid")
        self._tail_grid(self._device_workspace.ptr(NvlinkBarrier.grid_counter_region), transfer_thread_idx, True)
        iket.range_pop()
        iket.range_push("tail.reset_workspace")
        _, rest_ranges = self._tail_shared_granules()
        self._tail_zero_bytes(
            "shared", rest_ranges, self._linear_cta_idx * Int32(self.transfer_thread_count) + transfer_thread_idx,
            self.promised_launchable_sm_count * self.transfer_thread_count)
        self._device_workspace.reset_tail_space(
            "local", self._linear_cta_idx * Int32(self.transfer_thread_count) + transfer_thread_idx,
            self.promised_launchable_sm_count * self.transfer_thread_count)
        iket.range_pop()
        if self._linear_cta_idx == Int32(0):
            iket.range_push("tail.publish_wait")
            self._tail_cross_rank_wait(transfer_thread_idx)
            iket.range_pop()


__all__ = ["EarlySizesRouter", "EarlyTail"]
