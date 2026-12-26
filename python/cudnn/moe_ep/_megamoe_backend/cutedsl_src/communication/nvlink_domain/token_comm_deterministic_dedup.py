# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Combine-deduplicating deterministic token communication: dispatch as in token_comm_deterministic, combine reduces
a token's expert copies on the destination rank and pushes one row per (src_rank, src_token)."""

from typing import ClassVar, Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64

from ...api import ImplDesc, OptionalRequirement, ProblemDesc
from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.iket_compat import iket
from ...helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    cvt_rn_bf16x2_f32x2,
    f32x2_pack,
    fma_rn_f32x2_bf16x2_unpacked,
    nanosleep,
    tma_load_1d,
)
from ...helpers.smem_workspace import SmemWorkspace
from ...helpers.utils import ceil_div
from ..token_protocol import TokenSrcMetadata
from .token_comm_deterministic import TokenCommDeterministic, _copy_atom


class TokenCommDeterministicDedup(TokenCommDeterministic):
    """Deterministic token communication with combine dedup: the dispatch is the base class's, the combine is its own.

    A pool row that is its token's only copy on this rank is pushed by the FC2 epilogue. The copies of the other
    tokens stay in the local FC2 pool; the combine warps push their sum to ``pre_reduced[src_token, this rank]``."""

    reduction_round_group: ClassVar[int] = 4
    # Last-copy reduce: per combine warp, token_back_fill_buffers buffers of token_back_copies_per_fill chunks.
    token_back_chunk_bytes: ClassVar[int] = 2048
    token_back_copies_per_fill: ClassVar[int] = 1
    token_back_fill_buffers: ClassVar[int] = 2
    # Combine-warp fc2_done prefix-wait spin cadence and backoff cap (ns).
    fc2_done_wait_sleep_ns: ClassVar[int] = 500
    fc2_done_wait_sleep_max_ns: ClassVar[int] = 8000
    valid_rank_mask_threads: ClassVar[int] = 128

    # Per source token: bitmask of the ranks whose slot of the pre-reduced plane holds a row.
    valid_rank_mask_region = "nvlink.token_comm.valid_rank_mask"
    # token_back_mode None: per pool row = (prev_pool_row + 1) | has_next (bit 30).
    copy_link_region = "nvlink.token_comm.dedup_copy_link"
    copy_link_has_next: ClassVar[int] = 1 << 30

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            **super().impl_desc_require(),
            # Copies per combine fill (one mbarrier wait).
            "dedup_copies_per_fill": OptionalRequirement(int),
            # Cap (ns) of the fc2_done poll backoff.
            "dedup_poll_max_sleep_ns": OptionalRequirement(int),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        copies_per_fill = impl_desc.get("dedup_copies_per_fill")
        if copies_per_fill is not None:
            if isinstance(copies_per_fill, bool) or not isinstance(copies_per_fill, int):
                raise TypeError(f"dedup_copies_per_fill must be an int, got {type(copies_per_fill).__name__}.")
            if not 1 <= copies_per_fill <= 4:
                raise ValueError(f"dedup_copies_per_fill must be in [1, 4], got {copies_per_fill}.")
            self.token_back_copies_per_fill = int(copies_per_fill)
        poll_max_sleep_ns = impl_desc.get("dedup_poll_max_sleep_ns")
        if poll_max_sleep_ns is not None:
            if isinstance(poll_max_sleep_ns, bool) or not isinstance(poll_max_sleep_ns, int):
                raise TypeError(f"dedup_poll_max_sleep_ns must be an int, got {type(poll_max_sleep_ns).__name__}.")
            if poll_max_sleep_ns < self.fc2_done_wait_sleep_ns:
                raise ValueError(
                    f"dedup_poll_max_sleep_ns must be >= {self.fc2_done_wait_sleep_ns}, got {poll_max_sleep_ns}."
                )
            self.fc2_done_wait_sleep_max_ns = int(poll_max_sleep_ns)
        super().__init__(problem_desc, impl_desc)
        if self.input_dedup_mode != "rank":
            raise ValueError("Combine dedup requires input_dedup_mode='rank': its routes name a token's copies.")
        if self.token_back_mode is None and self.worst_case_token_count >= self.copy_link_has_next:
            raise ValueError(
                f"Combine dedup copy_link_region packs row+1 in 30 bits; worst_case_token_count "
                f"({self.worst_case_token_count}) must be < {self.copy_link_has_next}."
            )

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        if self.token_back_mode not in (None, "standalone_warps", "reuse_dispatch_warps"):
            raise ValueError(
                "Combine dedup pushes the reduced rows from the combine warps; token_back_mode must be "
                f"standalone_warps, reuse_dispatch_warps or None, got {self.token_back_mode!r}."
            )
        if self.activation_is_quantized:
            raise NotImplementedError("Combine dedup requires the BF16 wire.")
        if self.combine_format.is_quantized or self.combine_format.act_dtype is not cutlass.BFloat16:
            raise ValueError("Combine dedup supports the BF16 combine format only.")
        if self.reduce_topk_in_kernel:
            raise ValueError("Combine dedup sums the rank slots in the separate reduce; reduce_topk_in_kernel must be off.")
        if self.drop_on_overflow:
            raise ValueError("Combine dedup's rank mask names every routed rank; drop_on_overflow must be off.")
        if self.topk > 32:
            raise ValueError("Combine dedup keeps a token's routes one per lane; topk must be <= 32.")
        if self.world_size > 32:
            raise ValueError("Combine dedup keeps the destination-rank mask in an Int32; world_size must be <= 32.")
        if self.token_back_chunk_bytes > 32 * 16 * self.reduction_round_group:
            raise ValueError("The token-back chunk exceeds one reduce round; its accumulators must fit registers.")

    @property
    def pre_reduced_slots_per_token(self) -> int:
        # One slot per pushing rank: the reduce sums the slots named by valid_rank_mask.
        return self.world_size

    @property
    def output_token_bytes(self) -> int:
        return self.hidden_size * int(self.combine_format.act_dtype.width) // 8

    @property
    def token_back_stage_slots(self) -> int:
        """Chunk slots of SMEM per combine warp: fill buffers x copies per fill."""
        return self.token_back_fill_buffers * self.token_back_copies_per_fill

    def _register_main_workspace(self, workspace: DeviceWorkspace) -> None:
        super()._register_main_workspace(workspace)
        workspace.register(
            self.valid_rank_mask_region, cutlass.Int32, (self.max_tokens_per_rank,), buffer_space="local"
        )
        if self.token_back_mode is None:
            workspace.register(
                self.copy_link_region, cutlass.Int32, (self.worst_case_token_count,), buffer_space="local"
            )

    def register_smem_regions(self, workspace: SmemWorkspace) -> None:
        if self.token_back_mode is None:
            super().register_smem_regions(workspace)
            return
        workspace.register_mbarrier(self.token_in_mbarrier_region, self.transfer_warp_count)
        workspace.register_mbarrier(
            self.token_back_mbarrier_region, self.transfer_warp_count * self.token_back_fill_buffers
        )
        workspace.register_tensor(
            self.expert_sizes_smem_region, cutlass.Int32, (self.experts_per_rank,), byte_alignment=16
        )
        transfer_overlay = workspace.create_overlay("nvlink.token_comm.main_smem.transfer")
        self._register_token_in_staging(transfer_overlay.add_lifetime("token_in"))
        if self.token_back_mode == "standalone_warps":
            token_back_lifetime = workspace.create_overlay(
                "nvlink.token_comm.main_smem.standalone_token_back"
            ).add_lifetime("token_back")
        else:
            token_back_lifetime = transfer_overlay.add_lifetime("token_back")
        chunk_elements = self.token_back_chunk_bytes * 8 // int(self.combine_format.act_dtype.width)
        token_back_lifetime.register_tensor(
            self.token_back_activation_smem_region,
            self.combine_format.act_dtype,
            (self.transfer_warp_count, self.token_back_stage_slots, chunk_elements),
            byte_alignment=16,
        )

    @cute.jit
    def valid_rank_mask_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.valid_rank_mask_region)

    @cute.jit
    def launch_router(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        overflow_flag: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
    ) -> None:
        """The base router does not produce the rank mask: write it from the top-k indices, then route."""
        device_workspace.assign_device_members(local_workspace, shared_workspace)
        valid_rank_mask = self.valid_rank_mask_tensor(device_workspace)
        device_workspace.remove_device_members()
        threads = self.valid_rank_mask_threads
        self._valid_rank_mask_kernel(topk_indices, valid_rank_mask).launch(
            grid=[ceil_div(self.max_tokens_per_rank, threads), 1, 1], block=[threads, 1, 1], stream=stream
        )
        super().launch_router(
            topk_indices,
            topk_scores,
            overflow_flag,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host,
            device_workspace,
            stream,
        )

    @cute.kernel
    def _valid_rank_mask_kernel(self, topk_indices: cute.Tensor, valid_rank_mask: cute.Tensor) -> None:
        """``valid_rank_mask[token]``: bit ``r`` is set when a valid route of the token lands on rank ``r``."""
        max_tokens = Int32(valid_rank_mask.shape[0])
        tokens = cutlass.min(max_tokens, Int32(topk_indices.shape[0]))
        token_idx = cute.arch.block_idx()[0] * Int32(self.valid_rank_mask_threads) + cute.arch.thread_idx()[0]
        if token_idx < tokens:
            routes = cute.make_tensor(topk_indices.iterator, cute.make_layout((tokens * Int32(self.topk),)))
            mask = Int32(0)
            for slot in cutlass.range_constexpr(self.topk):
                # The low 32 bits, as the Router reads them; out-of-range experts are not routed.
                expert = Int32(routes[token_idx * Int32(self.topk) + Int32(slot)])
                if cutlass.Uint32(expert) < cutlass.Uint32(self.expert_count):
                    mask = mask | (Int32(1) << (expert // Int32(self.experts_per_rank)))
            valid_rank_mask[token_idx] = mask
        elif token_idx < max_tokens:
            valid_rank_mask[token_idx] = Int32(0)

    @cute.jit
    def _on_input_dedup_owner(
        self, metadata_pointer: cute.Pointer, source_rank: Int32, source_token: Int32, route_row: Int32
    ) -> None:
        """Before any copy of the token is ready: write ``dst_order_id`` (ascending pool row) and ``dst_token_cnt``
        into the records of its copies on this rank."""
        lane_idx = self._lane_idx
        is_copy = route_row != Int32(0)
        copy_count = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(is_copy)))
        if cutlass.const_expr(self.token_back_mode is None):
            previous_row = Int32(0)
            has_next = Int32(0)
            if copy_count > Int32(1):
                for slot in cutlass.range_constexpr(self.topk):
                    slot_row = Int32(cute.arch.shuffle_sync(route_row, Int32(slot)))
                    if (slot_row < route_row) & (slot_row > previous_row):
                        previous_row = slot_row
                    if slot_row > route_row:
                        has_next = Int32(self.copy_link_has_next)
            copy_link = self._device_workspace.tensor(self.copy_link_region)
            if is_copy:
                copy_link[route_row - Int32(1)] = previous_row | has_next
            return
        if copy_count > Int32(1):
            for slot in cutlass.range_constexpr(self.topk):
                slot_row = Int32(cute.arch.shuffle_sync(route_row, Int32(slot)))
                slot_order = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(is_copy & (route_row < slot_row))))
                if (slot_row != Int32(0)) & (lane_idx == Int32(0)):
                    TokenSrcMetadata(
                        src_rank=source_rank,
                        src_token=source_token,
                        src_topk=Int32(slot),
                        dst_order_id=slot_order,
                        dst_token_cnt=copy_count,
                    ).store(metadata_pointer.toint() + Int64(slot_row - Int32(1)) * Int64(TokenSrcMetadata.nbytes))
            # The records must be visible before the ready flags another lane of this warp releases.
            if lane_idx == Int32(0):
                cute.arch.fence_acq_rel_gpu()
            cute.arch.sync_warp()

    @cute.jit
    def token_back(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """Combine warps: walk the pool in expert order and, at the last copy of every multi-copy source token,
        reduce its copies in fp32 (ascending pool row), round once to bf16 and push the row to the source rank.
        Single-copy rows are pushed by the FC2 epilogue."""
        transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        global_worker_idx = self._linear_cta_idx * Int32(self.transfer_warp_count) + transfer_warp_idx
        global_worker_count = Int32(self.promised_launchable_sm_count * self.transfer_warp_count)
        token_back_mbarriers = smem_workspace.ptr(self.token_back_mbarrier_region, smem_base)
        worker_mbarriers = token_back_mbarriers + transfer_warp_idx * Int32(self.token_back_fill_buffers)
        token_back_stages = smem_workspace.tensor(self.token_back_activation_smem_region, smem_base)
        stage_base = token_back_stages[transfer_warp_idx, None, None].iterator.toint()
        if lane_idx == Int32(0):
            for buffer_idx in cutlass.range_constexpr(self.token_back_fill_buffers):
                cute.arch.mbarrier_init(worker_mbarriers + buffer_idx, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()

        owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        if cutlass.const_expr(self.token_back_mode == "standalone_warps"):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id, num_threads=2 * self.transfer_thread_count
            )
            sizes_ready_barrier.arrive_and_wait()

        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        # Fills issued by this worker so far: fill s uses buffer s % B and phase (s // B) & 1 of its mbarrier.
        fill_sequence = Int32(0)

        next_dense_token = global_worker_idx - global_worker_count
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            next_dense_token = Int32(0)
        next_dense_token = self.next_token(next_dense_token)
        completed_expert_prefix = Int32(0)
        expert_valid_begin = Int32(0)

        iket.range_push("token_back.work")
        local_expert = Int32(0)
        while local_expert < Int32(self.experts_per_rank):
            expert_token_count = owned_sizes[local_expert]
            expert_valid_end = expert_valid_begin + expert_token_count
            while next_dense_token < expert_valid_end:
                # The copy info of a row is final once its expert's FC2 is done (token_in wrote it before the row
                # was ready), and by then every copy of a token whose last copy is this row holds its FC2 output.
                if completed_expert_prefix <= local_expert:
                    iket.range_push("token_back.wait_fc2_warp_prefix")
                    completed_expert_prefix = self._wait_fc2_expert_prefix(
                        owned_sizes, completed_expert_prefix, local_expert
                    )
                    iket.range_pop()
                pool_token_idx = pool_expert_bases[local_expert] + next_dense_token - expert_valid_begin
                metadata = TokenSrcMetadata.load(
                    token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                )
                if (metadata.is_last_copy != Int32(0)) and (metadata.dst_token_cnt > Int32(1)):
                    fill_sequence = self._reduce_and_push(
                        metadata.src_rank,
                        metadata.src_token,
                        metadata.dst_token_cnt,
                        worker_mbarriers,
                        stage_base,
                        fill_sequence,
                    )
                next_dense_token = self.next_token(next_dense_token)

            expert_valid_begin = expert_valid_end
            local_expert = local_expert + Int32(1)
        cute.arch.fence_proxy("async")
        cute.arch.sync_warp()
        iket.range_pop()

    @cute.jit
    def _wait_fc2_expert_prefix(self, owned_sizes: cute.Tensor, completed_prefix: Int32, local_expert: Int32) -> Int32:
        """Wait until every local expert up to ``local_expert`` has published all its FC2 tiles; return the prefix."""
        lane_idx = self._lane_idx
        fc2_done = self._device_workspace.ptr(self.fc2_done_region)
        wait_sleep_ns = Int32(self.fc2_done_wait_sleep_ns)
        while completed_prefix <= local_expert:
            prefix_base = (completed_prefix // Int32(32)) * Int32(32)
            checked_expert = prefix_base + Int32(31) - lane_idx
            lane_ready = checked_expert >= Int32(self.experts_per_rank)
            if checked_expert < Int32(self.experts_per_rank):
                checked_count = owned_sizes[checked_expert]
                checked_target = (
                    (checked_count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
                ) * Int32(self.fc2_done_signals_per_token_tile)
                lane_ready = cute.arch.load(fc2_done + checked_expert, Int32, sem="acquire", scope="gpu") >= checked_target
            ready_mask = cute.arch.vote_ballot_sync(lane_ready)
            completed_prefix = cutlass.min(
                prefix_base + Int32(cute.arch.clz(~ready_mask)), Int32(self.experts_per_rank)
            )
            if completed_prefix <= local_expert:
                nanosleep(wait_sleep_ns)
                wait_sleep_ns = cutlass.min(wait_sleep_ns * Int32(2), Int32(self.fc2_done_wait_sleep_max_ns))
        # The lanes' acquires are ordered, then the copies written with ordinary stores are fenced for the TMA reads.
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.global")
        return completed_prefix

    @cute.jit
    def _issue_fill(
        self,
        sequence: Int32,
        fill_idx: Int32,
        fills_per_chunk: Int32,
        copy_count: Int32,
        copy_row: Int32,
        worker_mbarriers: cute.Pointer,
        stage_base,
        pool_address: Int64,
    ) -> None:
        """Load fill ``fill_idx`` (one hidden chunk of up to ``token_back_copies_per_fill`` copies, each from its own
        pool row; lane c of ``copy_row`` holds copy c's row) into buffer ``sequence % token_back_fill_buffers``."""
        chunk_bytes = self.token_back_chunk_bytes
        copies_per_fill = self.token_back_copies_per_fill
        row_bytes = self.output_token_bytes
        chunk_idx = fill_idx // fills_per_chunk
        first_copy = (fill_idx - chunk_idx * fills_per_chunk) * Int32(copies_per_fill)
        copies = cutlass.min(Int32(copies_per_fill), copy_count - first_copy)
        load_bytes = cutlass.min(Int32(chunk_bytes), Int32(row_bytes) - chunk_idx * Int32(chunk_bytes))
        buffer_idx = sequence % Int32(self.token_back_fill_buffers)
        mbarrier = worker_mbarriers + buffer_idx
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbarrier, copies * load_bytes)
        for copy_in_fill in cutlass.range_constexpr(copies_per_fill):
            copy_idx = first_copy + Int32(copy_in_fill)
            row = Int32(cute.arch.shuffle_sync(copy_row, copy_idx))
            if copy_idx < copy_count:
                destination = cute.make_ptr(
                    cutlass.Uint8,
                    stage_base + buffer_idx * Int32(copies_per_fill * chunk_bytes) + Int32(copy_in_fill * chunk_bytes),
                    AddressSpace.smem,
                    assumed_align=16,
                )
                source = pool_address + Int64(row) * Int64(row_bytes) + Int64(chunk_idx) * Int64(chunk_bytes)
                with cute.arch.elect_one():
                    tma_load_1d(destination, source, mbarrier, load_bytes)

    @cute.jit
    def _reduce_and_push(
        self,
        src_rank: Int32,
        src_token: Int32,
        copy_count: Int32,
        worker_mbarriers: cute.Pointer,
        stage_base,
        fill_sequence: Int32,
    ) -> Int32:
        """Reduce the copies of one source token chunk by chunk, push each chunk, return the fill sequence."""
        lane_idx = self._lane_idx
        chunk_bytes = self.token_back_chunk_bytes
        copies_per_fill = self.token_back_copies_per_fill
        fill_buffers = self.token_back_fill_buffers
        row_bytes = self.output_token_bytes
        chunk_count = ceil_div(row_bytes, chunk_bytes)
        round_group = min(self.reduction_round_group, ceil_div(min(chunk_bytes, row_bytes) // 16, 32))

        # The pool rows of the copies, from the input-dedup routes of the source token: lane c gets copy c's row.
        routes = self._device_workspace.ptr(self._router.input_dedup_routes_region)
        source_global_token = src_rank * Int32(self.max_tokens_per_rank) + src_token
        record = self._load_input_dedup_route_batch(routes, source_global_token, Int32(0))
        route_row = self._router.route_row(record)
        is_copy = route_row != Int32(0)
        copy_row = Int32(0)
        for slot in cutlass.range_constexpr(self.topk):
            slot_row = Int32(cute.arch.shuffle_sync(route_row, Int32(slot)))
            slot_order = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(is_copy & (route_row < slot_row))))
            if (slot_row != Int32(0)) & (slot_order == lane_idx):
                copy_row = slot_row - Int32(1)
        pool_address = self._device_workspace.ptr(self.fc2_activation_region).toint()

        peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), src_rank, Int64(0))
        remote_activation = cute.make_tensor(
            cute.make_ptr(
                self._token_comm_args.pre_reduced_activation.dtype,
                self._token_comm_args.pre_reduced_activation.iterator.toint() + peer_offset,
                AddressSpace.gmem,
                assumed_align=(self._token_comm_args.pre_reduced_activation.iterator.max_alignment),
            ),
            self._token_comm_args.pre_reduced_activation.layout,
        )
        destination_row = remote_activation[Int64(src_token), self._local_rank, None]
        word_atom = _copy_atom(cutlass.Int32, 128)
        vector_layout = cute.make_layout((4,))
        one2 = f32x2_pack(cutlass.Float32(1.0), cutlass.Float32(1.0))  # {1.0, 1.0} weight for the fp32 adds
        fills_per_chunk = (copy_count + Int32(copies_per_fill - 1)) // Int32(copies_per_fill)
        fill_count = fills_per_chunk * Int32(chunk_count)

        prefetch = fill_buffers - 1
        iket.range_push("token_back.push_data")
        # Prologue: the first fill_buffers - 1 fills.
        for ahead in cutlass.range_constexpr(prefetch):
            if Int32(ahead) < fill_count:
                self._issue_fill(
                    fill_sequence + Int32(ahead),
                    Int32(ahead),
                    fills_per_chunk,
                    copy_count,
                    copy_row,
                    worker_mbarriers,
                    stage_base,
                    pool_address,
                )
        # Whole-chunk fp32 accumulators (round_group x 32 lanes x 16 B covers the chunk, checked at construction).
        words = cute.make_rmem_tensor((4,), cutlass.Int32)
        acc = cute.make_rmem_tensor((4, round_group), cutlass.Int64)
        # Rolled loop over the fills of the token: the body exists once in SASS.
        for fill_idx in cutlass.range(fill_count, unroll=1):
            chunk_idx = fill_idx // fills_per_chunk
            fill_in_chunk = fill_idx - chunk_idx * fills_per_chunk
            first_copy = fill_in_chunk * Int32(copies_per_fill)
            sequence = fill_sequence + fill_idx
            buffer_base = stage_base + (sequence % Int32(fill_buffers)) * Int32(copies_per_fill * chunk_bytes)
            current_vectors = cutlass.min(
                Int32(chunk_bytes), Int32(row_bytes) - chunk_idx * Int32(chunk_bytes)
            ) // Int32(16)
            # Prefetch into the buffer fill i - 1 used; wait only for the read of its bulk copy.
            if fill_idx + Int32(prefetch) < fill_count:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                self._issue_fill(
                    sequence + Int32(prefetch),
                    fill_idx + Int32(prefetch),
                    fills_per_chunk,
                    copy_count,
                    copy_row,
                    worker_mbarriers,
                    stage_base,
                    pool_address,
                )
            if fill_in_chunk == Int32(0):
                for group in cutlass.range_constexpr(round_group):
                    for word in cutlass.range_constexpr(4):
                        acc[word, group] = Int64(0)
            cute.arch.mbarrier_wait(
                worker_mbarriers + sequence % Int32(fill_buffers),
                (sequence // Int32(fill_buffers)) & Int32(1),
            )
            iket.range_push("token_back.reduce")
            # Copies accumulate in 0..cnt-1 order; groups are 512 B apart so adjacent lanes keep contiguous 16 B.
            for copy_in_fill in cutlass.range_constexpr(copies_per_fill):
                if first_copy + Int32(copy_in_fill) < copy_count:
                    for group in cutlass.range_constexpr(round_group):
                        vector_idx = Int32(group * 32) + lane_idx
                        if vector_idx < current_vectors:
                            slot_vector = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.Int32,
                                    buffer_base + Int32(copy_in_fill * chunk_bytes) + vector_idx * Int32(16),
                                    AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                vector_layout,
                            )
                            cute.copy(word_atom, slot_vector, words)
                            for word in cutlass.range_constexpr(4):
                                # sm_100 / sm_103 have no fma.f32x2.bf16x2: widen the bf16 pair first.
                                acc[word, group] = fma_rn_f32x2_bf16x2_unpacked(words[word], one2, acc[word, group])
            iket.range_pop()
            if fill_in_chunk == fills_per_chunk - Int32(1):
                # Round once to bf16 into slot 0 of this buffer and push the chunk from there.
                for group in cutlass.range_constexpr(round_group):
                    vector_idx = Int32(group * 32) + lane_idx
                    if vector_idx < current_vectors:
                        slot0_vector = cute.make_tensor(
                            cute.make_ptr(
                                cutlass.Int32, buffer_base + vector_idx * Int32(16), AddressSpace.smem, assumed_align=16
                            ),
                            vector_layout,
                        )
                        for word in cutlass.range_constexpr(4):
                            words[word] = cvt_rn_bf16x2_f32x2(acc[word, group])
                        cute.copy(word_atom, words, slot0_vector)
                # Generic-proxy SMEM writes must be visible to the bulk copy (async proxy) that reads slot 0.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                chunk_source = cute.make_ptr(cutlass.Uint8, buffer_base, AddressSpace.smem, assumed_align=16)
                destination_chunk = cute.make_ptr(
                    cutlass.Uint8,
                    destination_row.iterator.toint() + Int64(chunk_idx) * Int64(chunk_bytes),
                    AddressSpace.gmem,
                    assumed_align=16,
                )
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(destination_chunk, chunk_source, current_vectors * Int32(16))
                cute.arch.cp_async_bulk_commit_group()
            cute.arch.sync_warp()
        # The pushes of this token must have landed before the worker moves on.
        cute.arch.cp_async_bulk_wait_group(0)
        iket.range_pop()
        cute.arch.sync_warp()
        return fill_sequence + fill_count


__all__ = ["TokenCommDeterministicDedup"]
