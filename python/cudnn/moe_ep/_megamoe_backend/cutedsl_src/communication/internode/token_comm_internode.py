# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Internode token communication component: NVLink domain plus NCCL GIN rail relay.

Selected through the master switch ``ImplDesc["internode"] = True`` (``token_comm_kind == "internode_gin"``);
with the switch off (the default) the kernel never imports this module. Carries the internode
configuration (``ranks_per_node``, ``enable_nccl_gin``, ``relay_warp_count``). In the
single-node degenerate configuration (one NVLink domain, ``enable_nccl_gin`` false) every hook
delegates to :class:`TokenCommNonDeterministic`, so the fused kernel's output is bitwise
identical to the NVLink-domain component; the relay warp group (warps 12-15) only reserves its
place in the CTA layout. With several NVLink domains the component runs the internode dispatch
(Step 3 splits and the coalesced Stage 1 payload puts from the router, the relay records and the
relay pull in the fused kernel) and the internode combine (landing-region pushes, the rail
peer's gather-reduce, one coalesced return put per source node, the ordered TopkReduce at the
origin). "legacy" throughout this package means the standalone MegaMoE implementation outside
``next/`` (the non-next/ code path) that this component was ported from; its protocol
invariants I1 to I12 are documented in ``docs/internode_megamoe_design.md``.
"""

from __future__ import annotations

from typing import ClassVar, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Boolean, Int32, Int64, Uint64, extract_mlir_values, new_from_mlir_values

import dataclasses
import functools

from ...helpers.ptx_helpers import add_rn_bf16x2_words, cp_async_bulk_s2g, tma_load_1d
from ...helpers.macro_batch import macro_batch_geometry
from ...helpers.relay_implementation import relay_implementation
from ...helpers.flag_batch import SysReleaseFlagBatchTracker, make_flag_batch_tracker
from ...helpers.dsl_helpers import mark_alignment
from ...helpers.iket_compat import iket
from ...helpers.ptx_helpers import (
    read_globaltimer_ns,
    nanosleep,
    read_clock64,
    red_add_relaxed_sys_s32,
    stg_b64,
    stg_f32,
)
from .lsa_peer_mapper import _device_trap
from .router_internode import GIN_SIGNAL_OP_ADD
from ..token_protocol import TokenSrcMetadata

from ...api import ImplDesc, OptionalRequirement, ProblemDesc
from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.smem_workspace import SmemWorkspace
from ...helpers.utils import ceil_div
from ..nvlink_domain.token_comm import TokenCommArgs, TokenCommNonDeterministic, _copy_atom
from .node_local_barrier import NodeLocalNvlinkBarrier
from .router_internode import InternodeMetadataRouter


class _InputQueueState:
    """Two monotonic cursors: expert, dense row, token/SF/ready-slot bases."""

    def __init__(self, fields):
        self.fields = tuple(fields)

    def __extract_mlir_values__(self):
        return [v for field in self.fields for v in extract_mlir_values(field)]

    def __new_from_mlir_values__(self, values):
        result = []
        offset = 0
        for field in self.fields:
            count = len(extract_mlir_values(field))
            result.append(new_from_mlir_values(field, values[offset:offset + count]))
            offset += count
        assert offset == len(values)
        return type(self)(result)


@dataclasses.dataclass(frozen=True)
class _FanoutSysReleaseFlagBatchTracker(SysReleaseFlagBatchTracker):
    """fc2_done flag tracker of the internode component: the owner's counter plus every node peer's mirror.

    ``fire`` publishes with the fence-based release pattern (one system fence, then relaxed
    system-scope adds): the flag counter itself as before, and, for flags inside the fc2_done region
    (``fc2_lo <= address < fc2_hi``; the epilogue batches the FC1 done flags through the same
    tracker), ``fc2_done_mirror[owner in node, e]`` of all ``fanout_ranks`` node peers (offsets
    ``off0..off7`` from the LSA mapper, the unused ones zero). The rail peers' gather then acquires
    its local mirror instead of polling the owner over NVLink (I9 chain unchanged: row stores ->
    fence -> increment -> acquire -> row loads). Per-count subclasses (``_fanout_tracker_class``)
    keep every dataclass field a DSL value.
    """

    mirror_delta: Int64
    fc2_lo: Int64
    fc2_hi: Int64
    off0: Int64
    off1: Int64
    off2: Int64
    off3: Int64
    off4: Int64
    off5: Int64
    off6: Int64
    off7: Int64

    fanout_ranks: ClassVar[int] = 8

    @cute.jit
    def _make(self, flag_address: Int64, accumulated_flags: Int32, phase: Int32) -> "_FanoutSysReleaseFlagBatchTracker":
        return type(self)(
            flag_address=flag_address,
            accumulated_flags=accumulated_flags,
            phase=phase,
            thread_idx=self.thread_idx,
            mirror_delta=self.mirror_delta,
            fc2_lo=self.fc2_lo,
            fc2_hi=self.fc2_hi,
            off0=self.off0,
            off1=self.off1,
            off2=self.off2,
            off3=self.off3,
            off4=self.off4,
            off5=self.off5,
            off6=self.off6,
            off7=self.off7,
        )

    @cute.jit
    def fire(self) -> None:
        if self.flag_address != Int64(0):
            cute.arch.fence_acq_rel_sys()
            red_add_relaxed_sys_s32(self.flag_address, Int32(1))
            # Only FC2 completion flags have mirrors; the FC1 done flags share this tracker.
            if self.flag_address >= self.fc2_lo:
                if self.flag_address < self.fc2_hi:
                    mirror_address = self.flag_address + self.mirror_delta
                    offsets = (self.off0, self.off1, self.off2, self.off3, self.off4, self.off5, self.off6, self.off7)
                    for peer in cutlass.range_constexpr(self.fanout_ranks):
                        red_add_relaxed_sys_s32(mirror_address + offsets[peer], Int32(1))



    @cute.jit
    def publish_local_fc2_arrival_gpu(self, expert_address: Int64, arrival_address: Int64,
                                      target: Int32, next_phase: Int32):
        # No early gather observes local-only tiles. Peer stores are drained
        # before entry and published by the unchanged grid/node tail.
        return self._make(flag_address=Int64(0), accumulated_flags=Int32(0), phase=next_phase)

    @cute.jit
    def publish_fc2_arrival_and_mirrors(self, expert_address: Int64, arrival_address: Int64,
                                    target: Int32, mirror_address: Int64, next_phase: Int32):
        # All stores are drained and CTA-synchronized before entry. Each task
        # immediately contributes to a GPU acquire/release RMW chain. Writers
        # are in this same fused-kernel memory synchronization domain.
        if self.thread_idx == Int32(0):
            arrival = cute.make_ptr(Int32, arrival_address, AddressSpace.gmem, assumed_align=4)
            prior = cute.arch.atomic_add(arrival, Int32(1), sem="acq_rel", scope="gpu")
            if prior == target - Int32(1):
                # The final acquire imports every prior arrival's stores.
                # Cumulativity carries them through this SYS release pattern
                # to gather's existing system acquire. No next-task/phase wait.
                cute.arch.fence_acq_rel_sys()
                red_add_relaxed_sys_s32(expert_address, target)
                offsets = (self.off0, self.off1, self.off2, self.off3, self.off4, self.off5, self.off6, self.off7)
                for peer in cutlass.range_constexpr(self.fanout_ranks):
                    red_add_relaxed_sys_s32(mirror_address + offsets[peer], target)
        return self._make(flag_address=Int64(0), accumulated_flags=Int32(0), phase=next_phase)



@functools.lru_cache(maxsize=None)
def _fanout_tracker_class(fanout_ranks: int):
    if not 1 <= fanout_ranks <= 8:
        raise ValueError(f"fc2_done fan-out supports 1 to 8 node peers, got {fanout_ranks}.")
    return type(f"FanoutSysReleaseFlagBatchTracker{fanout_ranks}", (_FanoutSysReleaseFlagBatchTracker,), {"fanout_ranks": fanout_ranks})


@dataclasses.dataclass(frozen=True)
class _Fc2DoneFanout:
    """Handed to the FC2 epilogue (``fc2_done_fanout``): builds the fan-out tracker with this rank's mirror delta."""

    mirror_delta: Int64  # peer mirror cell of expert e = fc2_done address of e + mirror_delta + peer offset
    fc2_lo: Int64  # [fc2_lo, fc2_hi): this rank's fc2_done counters (other flag addresses are FC1 done flags)
    fc2_hi: Int64
    node_base: Int32  # first rank of this node (peer j = node_base + j)

    fanout_ranks: ClassVar[int] = 8

    def make_tracker(self, peer_rank_ptr_mapper, *, phase: Int32, thread_idx: Int32):
        offsets = [
            peer_rank_ptr_mapper.map(Int64(0), self.node_base + Int32(peer), Int64(0)) for peer in range(self.fanout_ranks)
        ]
        offsets += [Int64(0)] * (8 - len(offsets))
        return _fanout_tracker_class(self.fanout_ranks)(
            flag_address=Int64(0),
            accumulated_flags=Int32(0),
            phase=phase,
            thread_idx=thread_idx,
            mirror_delta=self.mirror_delta,
            fc2_lo=self.fc2_lo,
            fc2_hi=self.fc2_hi,
            off0=offsets[0],
            off1=offsets[1],
            off2=offsets[2],
            off3=offsets[3],
            off4=offsets[4],
            off5=offsets[5],
            off6=offsets[6],
            off7=offsets[7],
        )


@functools.lru_cache(maxsize=None)
def _fanout_desc_class(fanout_ranks: int):
    return type(f"Fc2DoneFanout{fanout_ranks}", (_Fc2DoneFanout,), {"fanout_ranks": fanout_ranks})


class TokenCommInternodeGin(TokenCommNonDeterministic):
    """NVLink-domain token communication extended with an internode relay warp group."""

    # Warps 12-15 of the 16-warp CTA; mutually exclusive with ``token_back_mode == "standalone_warps"``.
    relay_warp_idx_start: ClassVar[int] = 12
    # Relay records carry marker | slot | top-k in the 16-bit top-k field.
    wide_topk_records: ClassVar[bool] = True
    supported_relay_warp_counts: ClassVar[Tuple[int, ...]] = (0, 4)
    # Named barrier of the relay warp group (ids 9-13 belong to the NVLink component and the finalize barrier).
    relay_group_barrier_id: ClassVar[int] = 14
    # Relay warps -> transfer warps handoff before the tail: the tail's counter reset must not race the
    # relay group's combine (its completion counters and this rank's send counts are still in use).
    relay_done_barrier_id: ClassVar[int] = 15
    # Bound the spin in SM cycles so a missing peer at the tail triggers a trap.
    rail_barrier_timeout_cycles: ClassVar[int] = 60_000_000_000
    # Combine gather-reduce chunk: hidden elements per pass of one warp (32 per lane, 64 B BF16 per
    # top-k slot). 512 and 256 were measured neutral to worse at N2R4 and N4R8.
    combine_chunk_elements: ClassVar[int] = 1024
    # Per-CTA SMEM cache of the owners' fc2_done targets and "seen done" flags, indexed by node
    # expert (owner in node x experts + local expert): the gather decodes a route with SMEM reads
    # instead of two NVLink round trips per top-k slot.
    relay_fc2_target_smem_region: ClassVar[str] = "internode.relay_smem.fc2_targets"
    relay_fc2_done_smem_region: ClassVar[str] = "internode.relay_smem.fc2_done"
    # Chunk groups per message in the gather: work item = (message, group); more groups = more NVLink
    # round trips in flight per message across warps.
    combine_gather_groups: ClassVar[int] = 4
    # Named barrier on which the relay warps arrive after the SMEM cache build and the epilogue warps
    # wait before joining the gather. Id 11 is the NVLink component's standalone_size_barrier_id,
    # which only the standalone token-back mode uses (mutually exclusive with relay warps).
    combine_join_barrier_id: ClassVar[int] = 11
    # Epilogue warps of the mega kernel (its epilogue_warp_ids) that join the gather after their last tile.
    combine_epilogue_worker_warps: ClassVar[int] = 4

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            **super().impl_desc_require(),
            "ranks_per_node": int,
            "enable_nccl_gin": bool,
            "relay_implementation": OptionalRequirement(str),
            "tile_queue_policy": OptionalRequirement(str),
            "token_in_queue_policy": OptionalRequirement(str),
            "macro_batch_mode": OptionalRequirement(str),
            "macro_batch_size": OptionalRequirement(int),
            "relay_warp_count": OptionalRequirement(int),
            "fc2_done_release_scope": OptionalRequirement(str),
            "router_pack_cta_count": OptionalRequirement(int),
            "phase_stamps": OptionalRequirement(bool),
        }

    def _make_router(self, problem_desc: ProblemDesc, impl_desc: ImplDesc):
        return InternodeMetadataRouter(problem_desc, impl_desc)

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        super().__init__(problem_desc, impl_desc)
        self.relay_implementation = relay_implementation(impl_desc)
        self.macro_batch_mode = impl_desc.get("macro_batch_mode", "off")
        self.macro_batch_size = impl_desc.get("macro_batch_size", 8192)
        self.macro_count, self.macro_chunks = macro_batch_geometry(
            problem_desc["max_tokens_per_rank"], self.macro_batch_mode, self.macro_batch_size)
        self.tile_queue_policy = impl_desc.get("tile_queue_policy", "fifo")
        self.token_in_queue_policy = impl_desc.get(
            "token_in_queue_policy", "relay_first" if self.tile_queue_policy == "relay_first" else "dense")
        if self.token_in_queue_policy not in ("dense", "relay_first"):
            raise ValueError("token_in_queue_policy must be dense or relay_first")
        if self.token_in_queue_policy == "relay_first" and self.tile_queue_policy != "relay_first":
            raise ValueError("relay-first token input requires tile_queue_policy=relay_first")
        self.ranks_per_node = impl_desc["ranks_per_node"]
        self.enable_nccl_gin = impl_desc["enable_nccl_gin"]
        self.relay_warp_count = impl_desc.get("relay_warp_count", 4 if self.enable_nccl_gin else 0)
        # GIN mode publishes fc2_done for other ranks' system-scope acquires (I9); the degenerate
        # mode keeps the GPU scope unless a test forces "sys".
        self._fc2_done_release_scope = impl_desc.get("fc2_done_release_scope", "sys" if self.enable_nccl_gin else "gpu")
        self._validate_internode_configuration()
        self.nccl_device_bitcode = None
        if self.enable_nccl_gin:
            from ...helpers.nccl_device_bitcode import use_inline_nccl_device_bitcode
            self.nccl_device_bitcode = use_inline_nccl_device_bitcode(
                mode="stock" if self.relay_implementation == "legacy" else None)
        # The all-rank barrier of the NVLink-domain protocol becomes a node-local barrier:
        # same sense-reversing scheme, peers = the ranks_per_node ranks of this rank's node.
        self._nvlink_barrier = NodeLocalNvlinkBarrier(
            world_size=self.world_size, ranks_per_node=self.ranks_per_node, barrier_id=self.grid_sync_barrier_id
        )
        self._gin_gpu_ptr = None
        self._gin_thread_ptr = None
        self._team_rail_value = None
        self._gin_window = None
        self._gin_shared_window_offset = None

    def _validate_internode_configuration(self) -> None:
        if self.ranks_per_node <= 0 or self.world_size % self.ranks_per_node != 0:
            raise ValueError(
                f"ranks_per_node must divide world_size, got {self.ranks_per_node} and {self.world_size}."
            )
        self.num_nodes = self.world_size // self.ranks_per_node
        if self.relay_warp_count not in self.supported_relay_warp_counts:
            raise ValueError(
                f"relay_warp_count must be one of {self.supported_relay_warp_counts}, got {self.relay_warp_count}."
            )
        if self.num_nodes > 1 and not self.enable_nccl_gin:
            raise ValueError("More than one NVLink domain requires enable_nccl_gin.")
        if self.relay_warp_count > 0 and self.token_back_mode == "standalone_warps":
            raise ValueError("Relay warps 12-15 and token_back_mode='standalone_warps' both need warps 12-15.")
        if self.num_nodes > 1 and self.token_back_mode != "epi_warps":
            # The relay landing scatter lives in the direct FC2 epilogue.
            # Dispatch token_back skips relay records and cannot replace it.
            # Relay-first also elides local expert-completion increments used
            # only by dispatch token_back. Reject this unsupported contract
            # before a device launch can wait on missing rows or counters.
            raise NotImplementedError(
                "Internode relay requires token_back_mode='epi_warps'; dispatch token return "
                "does not publish relay landing rows or the relay-first local completion contract."
            )
        if self._fc2_done_release_scope not in ("gpu", "sys"):
            raise ValueError(f"fc2_done_release_scope must be 'gpu' or 'sys', got {self._fc2_done_release_scope!r}.")
        if self.enable_nccl_gin and self._fc2_done_release_scope != "sys":
            raise ValueError("enable_nccl_gin requires fc2_done_release_scope='sys' (design invariant I9).")
        if self.num_nodes > 1 and self.relay_warp_count == 0:
            raise ValueError("More than one NVLink domain needs the relay warp group (relay_warp_count=4).")
        if self.num_nodes > 1 and self.hidden_size % self.combine_chunk_elements != 0:
            raise ValueError(
                f"The relay combine reduces {self.combine_chunk_elements}-element chunks; hidden_size={self.hidden_size}."
            )
        # The CTA-specialized and multi-stage token transfers of the NVLink-domain component read the
        # pool through the router directly; the relay hooks (final layout, relay records, landing rows)
        # are only wired into the single-stage token_in / token_back paths.
        if self.num_nodes > 1 and (
            getattr(self, "cta_specialized", False) or self.dispatch_stage_depth > 1 or self.combine_stage_depth > 1
        ):
            raise NotImplementedError(
                "The internode component supports neither comm_cta_count > 0 nor comm_stage_depths above (1, 1)."
            )
        # The relay message carries the FP4 row, its scale factors, the route words and the top-k
        # weights; the per-token FC1 activation scale is not part of the wire format yet.
        if self.num_nodes > 1 and self._router.fc1_activation_per_token_scale:
            raise NotImplementedError(
                "fc1_activation_per_token_scale is not relayed across NVLink domains by the internode component."
            )

    @property
    def name_token(self) -> str:
        """Compile-cache token: every constexpr of this component."""
        return (
            f"comminode_rpn{self.ranks_per_node}_gin{int(self.enable_nccl_gin)}_relay{self.relay_warp_count}"
            f"_fc2{self._fc2_done_release_scope}_pack{self._router.router_pack_cta_count}"
            f"_stamps{int(self._router.phase_stamps)}"
            + ("_legacy_v1" if self.relay_implementation == "legacy" else "")
            + (f"_bc{self.nccl_device_bitcode['mode']}{self.nccl_device_bitcode['sha256'][:12]}" if self.nccl_device_bitcode else "")
            + (f"_macro{self.macro_count}x{self.macro_batch_size}_{self.macro_batch_mode}_interonly_v4" if self.macro_batch_mode != "off" else "")
            + ("_inputq_v1" if self.ready_first_token_in else "")
        )

    @property
    def fc2_done_release_scope(self) -> str:
        return self._fc2_done_release_scope

    @property
    def requires_gin_resources(self) -> bool:
        return self.enable_nccl_gin

    @property
    def relays(self) -> bool:
        """Relay tokens exist: GIN on and more than one logical node."""
        return self._router.exchanges_remote_splits

    @property
    def relay_record_topk_marker(self) -> Optional[int]:
        return self._router.relay_record_topk_marker if self.relays else None

    @property
    def relay_warp_total(self) -> int:
        return self.promised_launchable_sm_count * self.relay_warp_count

    @property
    def combine_worker_warps_per_cta(self) -> int:
        """Warps per CTA that take combine gather items: the relay warps plus the epilogue warps."""
        return self.relay_warp_count + self.combine_epilogue_worker_warps

    @property
    def combine_worker_total(self) -> int:
        """Arrivals SM0 waits for on ``combine_reduce_done`` before the return puts."""
        return self.promised_launchable_sm_count * self.combine_worker_warps_per_cta

    @cute.jit
    def relay_landing_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.relays):
            return None
        return device_workspace.tensor(self._router.combine_landing_rows_region)

    @cute.jit
    def fc2_done_fanout(self, device_workspace: DeviceWorkspace, peer_rank_ptr_mapper):
        """Fan-out descriptor for the FC2 epilogue's fc2_done tracker (None without relay tokens).

        The owner's increment of ``fc2_done[e]`` is mirrored into ``fc2_done_mirror[owner in node, e]``
        of every node peer; ``mirror_delta`` maps this rank's flag address of expert ``e`` to its own
        mirror cell, and the LSA peer offset shifts that address into the peer's arena (both regions
        live in the shared arena).
        """
        if cutlass.const_expr(not self.relays):
            return None
        ranks_per_node = Int32(self.ranks_per_node)
        owner_in_node = self._local_rank % ranks_per_node
        node_base = (self._local_rank // ranks_per_node) * ranks_per_node
        mirror_base = device_workspace.ptr(self._router.fc2_done_mirror_region).toint()
        fc2_done_base = device_workspace.ptr(self.fc2_done_region).toint()
        mirror_delta = mirror_base + Int64(owner_in_node) * Int64(self.experts_per_rank * 4) - fc2_done_base
        return _fanout_desc_class(self.ranks_per_node)(
            mirror_delta=mirror_delta,
            fc2_lo=fc2_done_base,
            fc2_hi=fc2_done_base + Int64(self.experts_per_rank * 4),
            node_base=node_base,
        )

    @property
    def relay_slot_count(self) -> int:
        return self._router.remote_node_count if self.relays else 0

    @cute.jit
    def combine_landing_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.relays):
            return None
        return device_workspace.tensor(self._router.combine_landing_region)

    @cute.jit
    def message_index_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.relays):
            return None
        return device_workspace.tensor(self._router.message_index_region)

    @property
    def publishes_fc2_done(self) -> bool:
        # The rail peers gather the owners' relay FC2 rows after the owners' completion counters (I9).
        return self.token_back_enabled or self.relays

    @property
    def fc2_done_buffer_space(self) -> str:
        return "shared" if self.relays else "local"

    # ---------------------------------------------------------------- pool-layout hooks (final layout)

    @cute.jit
    def local_expert_sizes(self, device_workspace: DeviceWorkspace, local_rank: Int32) -> cute.Tensor:
        if cutlass.const_expr(self.relays):
            return self._router.final_sizes_tensor(device_workspace)
        return self._router.local_expert_sizes(device_workspace, local_rank)

    @cute.jit
    def wait_for_sizes_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: int = 1000) -> None:
        if cutlass.const_expr(self.relays):
            self._router.wait_for_layout_ready(device_workspace, sleep_cycles)
        else:
            self._router.wait_for_sizes_ready(device_workspace, sleep_cycles)

    @cute.jit
    def pool_expert_base_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        if cutlass.const_expr(self.relays):
            return self._router.final_pool_base_tensor(device_workspace)
        return self._router.pool_expert_base_tensor(device_workspace)

    @cute.jit
    def token_src_metadata_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        if cutlass.const_expr(self.relays):
            return self._router.final_records_tensor(device_workspace)
        return self._router.token_src_metadata_tensor(device_workspace)

    @cute.jit
    def token_src_metadata_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        if cutlass.const_expr(self.relays):
            return device_workspace.ptr(self._router.final_records_region)
        return self._router.token_src_metadata_pointer(device_workspace)

    @cute.jit
    def fc1_topk_scores_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(self.relays):
            return self._router.final_scores_tensor(device_workspace)
        return self._router.fc1_topk_scores_tensor(device_workspace)

    @cute.jit
    def token_in(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        if cutlass.const_expr(self.ready_first_token_in):
            self._ready_first_token_in(smem_workspace, smem_base)
        else:
            TokenCommNonDeterministic.token_in(self, smem_workspace, smem_base)

    @cute.jit
    def _ready_first_token_in(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """Wait for pushed metadata, then pull activation payloads into local pools."""
        transfer_warp_idx = self._dispatch_warp_idx
        dispatch_worker_idx = self._dispatch_worker_idx
        lane_idx = self._lane_idx
        global_warp_idx = dispatch_worker_idx
        global_warp_count = Int32(self.dispatch_cta_count * self.dispatch_warp_count)

        pool_expert_bases = self.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self.token_src_metadata_pointer(self._device_workspace)

        iket.range_push("token_in.wait_sizes_ready")
        self.wait_for_sizes_ready(self._device_workspace)
        iket.range_pop()
        iket.range_push("token_in.stage_sizes")
        owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        source_sizes = self.local_expert_sizes(self._device_workspace, self._local_rank)
        copy_elements = 4 if self.experts_per_rank % 4 == 0 else 1
        source_size_vectors = cute.zipped_divide(
            (mark_alignment(source_sizes, 16) if cutlass.const_expr(copy_elements == 4) else source_sizes),
            (copy_elements,),
        )
        destination_size_vectors = cute.zipped_divide(owned_sizes, (copy_elements,))
        size_vector_count = cute.size(destination_size_vectors, mode=[1])
        size_copy_atom = _copy_atom(cutlass.Int32, copy_elements * 32)
        # Stride by the role's own thread count, not the class constant: with a split dispatch owns
        # twelve warps rather than the fused world's four, and the barrier below counts the same set.
        dispatch_thread_count = self.dispatch_warp_count * 32
        size_copy_rounds = ceil_div(size_vector_count, dispatch_thread_count)
        size_copy_registers = cute.make_rmem_tensor((copy_elements, size_copy_rounds), cutlass.Int32)
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
        for size_copy_round in cutlass.range_constexpr(size_copy_rounds):
            vector_idx = Int32(size_copy_round * dispatch_thread_count) + transfer_thread_idx
            if vector_idx < Int32(size_vector_count):
                cute.copy(
                    size_copy_atom,
                    source_size_vectors[None, vector_idx],
                    size_copy_registers[None, size_copy_round],
                )
        iket.range_pop()

        iket.range_push("token_in.wait_metadata_ready")
        self._router.wait_for_metadata_ready(self._device_workspace)
        # The peers' rows this flag publishes were written with generic stores; token_in pulls them below
        # with TMA (async proxy), so the acquire is followed by a proxy fence, as the router's size exchange does.
        cute.arch.fence_proxy("async.global")
        iket.range_pop()

        for size_copy_round in cutlass.range_constexpr(size_copy_rounds):
            vector_idx = Int32(size_copy_round * dispatch_thread_count) + transfer_thread_idx
            if vector_idx < Int32(size_vector_count):
                cute.copy(
                    size_copy_atom,
                    size_copy_registers[None, size_copy_round],
                    destination_size_vectors[None, vector_idx],
                )
        iket.range_push("token_in.size_barrier")
        token_in_size_barrier = pipeline.NamedBarrier(
            barrier_id=self.token_in_size_barrier_id,
            num_threads=dispatch_thread_count,
        )
        token_in_size_barrier.arrive_and_wait()
        iket.range_pop()
        if cutlass.const_expr(not self.cta_specialized and self.token_back_mode in self.standalone_combine_modes):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id,
                num_threads=2 * self.transfer_thread_count,
            )
            sizes_ready_barrier.arrive()

        if cutlass.const_expr(self.dispatch_stage_depth > 1):
            self._token_in_multi_stage(
                smem_workspace,
                smem_base,
                owned_sizes,
                pool_expert_bases,
                transfer_warp_idx,
                lane_idx,
                global_warp_idx,
                global_warp_count,
            )
            self._publish_dispatch_done(lane_idx)
            if cutlass.const_expr(self.token_back_enabled and self.token_back_mode != "standalone_warps"):
                # The staged loop drained every group, so its stages are free for the combine laid over them.
                iket.range_push("token_in.transfer_barrier")
                pipeline.NamedBarrier(
                    barrier_id=self.transfer_lifetime_barrier_id,
                    num_threads=dispatch_thread_count,
                ).arrive_and_wait()
                iket.range_pop()
            return

        token_in_mbarriers = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base)
        token_in_activation = smem_workspace.tensor(self.token_in_activation_smem_region, smem_base)
        warp_mbarrier = token_in_mbarriers + transfer_warp_idx
        warp_activation_stage = token_in_activation[transfer_warp_idx, None]
        if cutlass.const_expr(self.activation_is_quantized):
            token_in_sf = smem_workspace.tensor(self.token_in_sf_smem_region, smem_base)
            warp_sf_stage = token_in_sf[transfer_warp_idx, (None, None)]
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(warp_mbarrier, 1)
        cute.arch.sync_warp()

        fc1_activation_pointer = self._device_workspace.ptr(self.fc1_activation_region)
        fc1_ready_counter = self._device_workspace.ptr(self.fc1_ready_region)
        activation_bytes = cute.cosize(warp_activation_stage) * int(self.activation_dtype.width) // 8
        activation_sf_bytes = 0
        if cutlass.const_expr(self.activation_is_quantized):
            fc1_activation_sf = self.fc1_activation_sf_tensor(self._device_workspace)
            activation_sf_bytes = cute.cosize(warp_sf_stage) * int(self.activation_sf_dtype.width) // 8
            sf_copy_elements = 4
            source_sf_values = cute.slice_(warp_sf_stage, (0, None))
            source_sf_vectors = cute.zipped_divide(source_sf_values, (sf_copy_elements,))
            sf_copy_atom = _copy_atom(self.activation_sf_dtype, sf_copy_elements * int(self.activation_sf_dtype.width))

        pull_phase = Int32(0)
        next_dense_token = global_warp_idx
        expert_valid_begin = Int32(0)
        if cutlass.const_expr(self.activation_is_quantized):
            expert_sf_begin = Int32(0)
        expert_ready_slot_begin = Int32(0)
        flag_tracker = make_flag_batch_tracker(
            use_async=self.token_in_flag_batch == 1,
            flag_address=Int64(0),
            accumulated_flags=Int32(0),
            phase=Int32(0),
            thread_idx=lane_idx,
        )

        local_expert = Int32(0)
        more_work = local_expert < Int32(self.experts_per_rank)
        input_queues = self.make_input_queues(global_warp_idx)
        while more_work:
            more_work, local_expert, next_dense_token, expert_valid_begin, expert_sf_begin, expert_ready_slot_begin, input_queues = self.next_input_work(
                input_queues, owned_sizes, global_warp_count)
            pull_count = Int32(more_work)

            for pull_round in cutlass.range(pull_count, unroll=1):
                dense_token_idx = next_dense_token + Int32(pull_round) * global_warp_count
                token_in_expert = dense_token_idx - expert_valid_begin
                pool_token_idx = pool_expert_bases[local_expert] + token_in_expert
                ready_slot_idx = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)
                # Row of this token in the dispatch pool (the metadata stays indexed by pool_token_idx).
                pool_row_idx = pool_token_idx

                self.wait_for_pool_record(local_expert, token_in_expert)
                metadata = TokenSrcMetadata.load(
                    token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes),
                    wide_topk=self.wide_topk_records,
                )
                peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
                remote_activation_address, remote_sf_address = self.pull_source_addresses(metadata, peer_offset)

                if cutlass.const_expr(self.token_in_stage_split):
                    # Chunked pull: the halved stage bounces each token row in two pieces,
                    # trading one extra NVLink round trip per token for SMEM.
                    for chunk_idx in cutlass.range_constexpr(self._token_in_stage_chunk_count):
                        chunk_offset = Int64(chunk_idx) * Int64(activation_bytes)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(warp_mbarrier, Int32(activation_bytes))
                            tma_load_1d(
                                warp_activation_stage.iterator,
                                Int64(remote_activation_address) + chunk_offset,
                                warp_mbarrier,
                                Int32(activation_bytes),
                            )
                        cute.arch.sync_warp()
                        cute.arch.mbarrier_wait(warp_mbarrier, pull_phase)
                        pull_phase = pull_phase ^ Int32(1)

                        chunk_destination = cute.make_ptr(
                            self.activation_dtype,
                            fc1_activation_pointer.toint()
                            + Int64(pool_row_idx) * Int64(self.bytes_per_token)
                            + chunk_offset,
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            cp_async_bulk_s2g(chunk_destination, warp_activation_stage.iterator, Int32(activation_bytes))
                        cute.arch.sync_warp()
                        cute.arch.cp_async_bulk_commit_group()
                        # The next chunk reuses the stage once this store has read it; the flag below
                        # waits for the stores themselves.
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.sync_warp()
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            warp_mbarrier, Int32(activation_bytes + activation_sf_bytes)
                        )
                        tma_load_1d(
                            warp_activation_stage.iterator,
                            Int64(remote_activation_address),
                            warp_mbarrier,
                            Int32(activation_bytes),
                        )
                        if cutlass.const_expr(self.activation_is_quantized):
                            tma_load_1d(
                                warp_sf_stage.iterator, remote_sf_address, warp_mbarrier, Int32(activation_sf_bytes)
                            )
                    cute.arch.sync_warp()
                    cute.arch.mbarrier_wait(warp_mbarrier, pull_phase)

                    destination_activation = cute.make_ptr(
                        self.activation_dtype,
                        fc1_activation_pointer.toint() + Int64(pool_row_idx) * Int64(self.bytes_per_token),
                        AddressSpace.gmem,
                        assumed_align=16,
                    )
                    with cute.arch.elect_one():
                        cp_async_bulk_s2g(destination_activation, warp_activation_stage.iterator, Int32(activation_bytes))
                    cute.arch.sync_warp()
                    cute.arch.cp_async_bulk_commit_group()

                if cutlass.const_expr(self.activation_is_quantized):
                    sf_token_idx = expert_sf_begin + token_in_expert
                    destination_sf_row = fc1_activation_sf[Int64(sf_token_idx), ((None, None), None)]
                    destination_sf_values = cute.slice_(destination_sf_row, (0, None, None))
                    destination_sf_values = cute.group_modes(destination_sf_values, 0, 2)
                    destination_sf_vectors = cute.zipped_divide(destination_sf_values, (sf_copy_elements,))
                    sf_vector_count = cute.size(destination_sf_vectors, mode=[1])
                    for sf_round in cutlass.range_constexpr(ceil_div(sf_vector_count, 32)):
                        sf_vector_idx = Int32(sf_round * 32) + lane_idx
                        if sf_vector_idx < Int32(sf_vector_count):
                            cute.copy(
                                sf_copy_atom,
                                source_sf_vectors[None, sf_vector_idx],
                                destination_sf_vectors[None, sf_vector_idx],
                            )

                # The FC1 GEMM TMA-loads a row once a flag covering it is visible. .read only means the
                # bulk store has read the stage, so a row whose accumulate() publishes waits for the
                # stores to complete, which also completes the batch's earlier rows.
                if flag_tracker.publishes_on_accumulate(Int32(0), self.token_in_flag_batch):
                    cute.arch.cp_async_bulk_wait_group(0)
                else:
                    if cutlass.const_expr(not self.token_in_stage_split):
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.sync_warp()
                ready_address = (fc1_ready_counter + ready_slot_idx).toint()
                flag_tracker = flag_tracker.accumulate(Int32(0), self.token_in_flag_batch, ready_address)
                cute.arch.sync_warp()
                if cutlass.const_expr(not self.token_in_stage_split):
                    pull_phase = pull_phase ^ Int32(1)


        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()
        flag_tracker.fire()
        cute.arch.sync_warp()
        self._publish_dispatch_done(lane_idx)
        if cutlass.const_expr(self.token_back_enabled and self.token_back_mode != "standalone_warps"):
            iket.range_push("token_in.transfer_barrier")
            transfer_lifetime_barrier = pipeline.NamedBarrier(
                barrier_id=self.transfer_lifetime_barrier_id,
                num_threads=dispatch_thread_count,
            )
            transfer_lifetime_barrier.arrive_and_wait()
            iket.range_pop()


    @property
    def ready_first_token_in(self) -> bool:
        return self.token_in_queue_policy == "relay_first"

    @cute.jit
    def make_input_queues(self, worker: Int32):
        return _InputQueueState([Int32(0), worker, Int32(0), Int32(0), Int32(0)] * ((getattr(self, "macro_count", 2) + 1) if getattr(self, "macro_batch_mode", "off") != "off" else 2))

    @cute.jit
    def _advance_input_cursor(self, cursor, sizes, stride: Int32, relay: bool, macro: int = -1):
        expert, dense, token_base, sf_base, ready_base = cursor.fields
        intra = self._router.intra_count_tensor(self._device_workspace)
        found = Boolean(False)
        while expert < Int32(self.experts_per_rank) and not found:
            total = sizes[expert]
            begin = token_base
            end = token_base + total
            if cutlass.const_expr(relay):
                begin = begin + intra[expert]
            else:
                end = token_base + intra[expert]
            if cutlass.const_expr(macro >= 0):
                if expert // Int32(self.experts_per_rank // (getattr(self, "macro_count", 2) + 1)) != Int32(macro):
                    end = begin
            if dense < begin:
                dense = dense + ((begin - dense + stride - Int32(1)) // stride) * stride
            if dense < end:
                found = Boolean(True)
            else:
                token_base = token_base + total
                sf_base = sf_base + ((total + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)) * Int32(self.sf_padding_block)
                ready_base = ready_base + ((total + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot))
                expert = expert + Int32(1)
        return _InputQueueState([expert, dense, token_base, sf_base, ready_base])

    @cute.jit
    def next_input_work(self, queues, sizes, stride: Int32):
        if cutlass.const_expr(getattr(self, "macro_batch_mode", "off") != "off"):
            return self._next_macro_input_work(queues, sizes, stride)
        local = self._advance_input_cursor(_InputQueueState(queues.fields[:5]), sizes, stride, False)
        relay = self._advance_input_cursor(_InputQueueState(queues.fields[5:]), sizes, stride, True)
        intra = self._router.intra_count_tensor(self._device_workspace)
        resolved = Boolean(False)
        valid = Boolean(False)
        selected = local
        while not resolved:
            relay_ready = Boolean(False)
            if relay.fields[0] < Int32(self.experts_per_rank):
                if self._lane_idx == Int32(0):
                    expert = relay.fields[0]
                    address = self._device_workspace.ptr(self._router.relay_written_region) + expert * Int32(self._router.relay_written_stride)
                    relay_ready = cute.arch.load(address, Int32, sem="acquire", scope="sys") >= sizes[expert] - intra[expert]
                relay_ready = cute.arch.shuffle_sync(Int32(relay_ready), Int32(0)) != Int32(0)
            if relay_ready:
                selected = relay
                relay = _InputQueueState([relay.fields[0], relay.fields[1] + stride, *relay.fields[2:]])
                valid = Boolean(True)
                resolved = Boolean(True)
            elif local.fields[0] < Int32(self.experts_per_rank):
                selected = local
                local = _InputQueueState([local.fields[0], local.fields[1] + stride, *local.fields[2:]])
                valid = Boolean(True)
                resolved = Boolean(True)
            elif relay.fields[0] >= Int32(self.experts_per_rank):
                resolved = Boolean(True)
            else:
                nanosleep(200)
        expert, dense, token_base, sf_base, ready_base = selected.fields
        return valid, expert, dense, token_base, sf_base, ready_base, _InputQueueState([*local.fields, *relay.fields])

    @cute.jit
    def _next_macro_input_work(self, queues, sizes, stride: Int32):
        for index in cutlass.range_constexpr(getattr(self, "macro_count", 2) + 1):
            cursor = self._advance_input_cursor(_InputQueueState(queues.fields[index*5:index*5+5]),
                                                sizes, stride, index < self.macro_count, index + 1 if index < self.macro_count else 0)
            queues = _InputQueueState([*queues.fields[:index*5], *cursor.fields, *queues.fields[index*5+5:]])
        resolved = Boolean(False)
        valid = Boolean(False)
        selected = _InputQueueState(queues.fields[:5])
        while not resolved:
            exhausted = Boolean(True)
            for index in cutlass.range_constexpr(self.macro_count + 1):
                cursor = _InputQueueState(queues.fields[index*5:index*5+5])
                expert = cursor.fields[0]
                if expert < Int32(self.experts_per_rank):
                    exhausted = Boolean(False)
                    ready = Boolean(True)
                    if cutlass.const_expr(index < self.macro_count):
                        ready = Boolean(False)
                        if self._lane_idx == Int32(0):
                            address = self._device_workspace.ptr(self._router.relay_written_region) + expert * Int32(self._router.relay_written_stride)
                            ready = cute.arch.load(address, Int32, sem="acquire", scope="sys") >= sizes[expert] - self._router.intra_count_tensor(self._device_workspace)[expert]
                        ready = cute.arch.shuffle_sync(Int32(ready), Int32(0)) != Int32(0)
                    if ready and not resolved:
                        selected = cursor
                        cursor = _InputQueueState([expert, cursor.fields[1] + stride, *cursor.fields[2:]])
                        queues = _InputQueueState([*queues.fields[:index*5], *cursor.fields, *queues.fields[index*5+5:]])
                        resolved = Boolean(True)
                        valid = Boolean(True)
            if exhausted:
                resolved = Boolean(True)
            if not resolved:
                nanosleep(200)
        expert, dense, token_base, sf_base, ready_base = selected.fields
        return valid, expert, dense, token_base, sf_base, ready_base, queues


    @cute.jit
    def wait_for_pool_record(self, local_expert: Int32, token_in_expert: Int32) -> None:
        if cutlass.const_expr(self.relays):
            intra_count = self._router.intra_count_tensor(self._device_workspace)
            if token_in_expert >= intra_count[local_expert]:
                # relay_written[e] is released by the node peer that holds the message only after
                # that peer's own payload landed (publisher-side join in _scan_relay_routes), so the
                # relay position waits for this one counter and the row pull below may read the
                # message bytes from that peer. This rank's payload_landed says nothing about the
                # peer's receive range, so it is not consulted here.
                self._router.wait_for_relay_records(self._device_workspace, local_expert)

    @cute.jit
    def pull_source_addresses(self, metadata: TokenSrcMetadata, peer_offset: Int64) -> Tuple[Int64, Int64]:
        activation_address, sf_address = TokenCommNonDeterministic.pull_source_addresses(self, metadata, peer_offset)
        # The NVLink-domain component hands back the row pointer; relay tokens need an address. A
        # conditional expression, not an ``if`` statement: the DSL rewrites statements into regions
        # and the value must not change shape across one.
        sf_address = sf_address if isinstance(sf_address, Int64) else sf_address.toint()
        if cutlass.const_expr(self.relays):
            if metadata.src_topk >= Int32(self._router.relay_record_topk_marker):
                # Relay token: the payload is the landed message in the rail peer's receive range
                # (same window offset on every rank of the node); the top-k field carries the source slot.
                source_slot = (metadata.src_topk >> Int32(self._router.relay_record_slot_shift)) & Int32(0x7FF)
                message_address = (
                    self._device_workspace.ptr(self._router.relay_recv_buffer_region).toint()
                    + peer_offset
                    + Int64(source_slot) * Int64(self._router.relay_range_bytes)
                    + Int64(metadata.src_token) * Int64(self._router.relay_message.message_bytes)
                )
                activation_address = message_address + Int64(self._router.relay_message.token_data_offset)
                sf_address = message_address + Int64(self._router.relay_message.sf_data_offset)
        return activation_address, sf_address

    @cute.jit
    def token_back_pushes(self, metadata: TokenSrcMetadata) -> Boolean:
        if cutlass.const_expr(self.relays):
            return metadata.src_topk < Int32(self._router.relay_record_topk_marker)
        return Boolean(True)

    def prepare_device_resources(self, gin_dev_comm, gin_window, gin_shared_window_offset=None) -> None:
        """Materialize the GIN handles at kernel entry (the legacy token_comm_hook_prepare_device_resources).

        ``DevComm`` is a by-value kernel argument whose nccl4py pointer is lazy: it must be
        materialized while the argument dominates the full kernel, and only its scalar GIN
        pointers and the rail-team value may be carried into nested JIT regions (passing the
        native wrappers as jit operands or extracting them later violates dominance).
        """
        if not self.enable_nccl_gin:
            if gin_dev_comm is not None or gin_window is not None:
                raise ValueError("gin_dev_comm / gin_window given but enable_nccl_gin is False.")
            return
        if gin_dev_comm is None or gin_window is None:
            raise ValueError("enable_nccl_gin requires gin_dev_comm and gin_window kernel arguments.")
        from nccl.core.device import cute as nccl_cute

        gin_gpu = gin_dev_comm.gin(
            nccl_cute.GinBackendMask.GDAKI, context_id=0, resource_sharing_mode=nccl_cute.GinResourceSharingMode.GPU
        )
        gin_thread = gin_dev_comm.gin(
            nccl_cute.GinBackendMask.GDAKI, context_id=0, resource_sharing_mode=nccl_cute.GinResourceSharingMode.THREAD
        )
        self._gin_gpu_ptr = gin_gpu.ptr
        self._gin_thread_ptr = gin_thread.ptr
        self._team_rail_value = gin_dev_comm.team_rail.__extract_mlir_values__()[0]
        self._gin_window = gin_window
        # None (the fused kernel's default) means the shared workspace starts at the window base.
        self._gin_shared_window_offset = Int64(0) if gin_shared_window_offset is None else gin_shared_window_offset

    def remove_device_members(self) -> None:
        super().remove_device_members()
        self._gin_gpu_ptr = None
        self._gin_thread_ptr = None
        self._team_rail_value = None
        self._gin_window = None
        self._gin_shared_window_offset = None

    @cute.jit
    def assign_device_members(
        self,
        *,
        device_workspace: DeviceWorkspace,
        token_comm_args: TokenCommArgs,
        local_rank: Int32,
        linear_cta_idx: Int32,
    ) -> None:
        # Explicit base call (zero-argument super() inside a @cute.jit method resolves from the runtime type).
        TokenCommNonDeterministic.assign_device_members(
            self,
            device_workspace=device_workspace,
            token_comm_args=token_comm_args,
            local_rank=local_rank,
            linear_cta_idx=linear_cta_idx,
        )
        self._nvlink_barrier.assign_local_rank(local_rank)

    @cute.jit
    def reset_tail(self) -> None:
        """Kernel tail: node-local drain, rail barrier across the logical nodes, counter reset, publish.

        The rail barrier (legacy ``internode_rail_barrier``) keeps every logical node in the same
        launch generation before the registered buffers are reused: a node may only issue the next
        launch's Step 3 / Stage 1 puts once every rank of every other node has drained this launch,
        i.e. finished pulling from its landed messages (I8). Two signal slots alternate phase and
        direction (four-state counter), so a replayed launch cannot inherit a satisfied barrier.
        The arrival signals are issued early, by SM0 relay warp 0 right after its return puts
        (``_issue_rail_arrival``); the tail only waits for the peers' signals.
        """
        if cutlass.const_expr(not self.relays):
            TokenCommNonDeterministic.reset_tail(self)
        else:
            transfer_warp_idx = self._transfer_warp_idx
            lane_idx = self._lane_idx
            transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
            iket.range_push("tail.wait_relay_warps")
            self._relay_done_barrier().arrive_and_wait()
            iket.range_pop()
            iket.range_push("tail.nvlink_drain")
            self._nvlink_barrier.arrive_and_wait(
                self.transfer_thread_count,
                Int32(self.promised_launchable_sm_count),
                self._linear_cta_idx,
                transfer_thread_idx,
                prologue_grid_sync=True,
                # Only CTA0 waits for node peers inside arrive_and_wait.
                # Fanout mirrors may target an otherwise idle peer, so every
                # reset CTA must wait for CTA0's node-wide drain observation.
                epilogue_grid_sync=self.tile_queue_policy == "relay_first",
            )
            iket.range_pop()
            iket.range_push("tail.rail_barrier")
            if self._linear_cta_idx == Int32(0):
                if transfer_thread_idx == Int32(0):
                    self._rail_barrier()
                    self._router.stamp(self._device_workspace, 14)
            iket.range_pop()
            total_reset_threads = self.promised_launchable_sm_count * self.transfer_thread_count
            global_reset_thread = self._linear_cta_idx * Int32(self.transfer_thread_count) + transfer_thread_idx
            iket.range_push("tail.reset_workspace")
            self._device_workspace.reset_tail_space("shared", global_reset_thread, total_reset_threads)
            self._device_workspace.reset_tail_space("local", global_reset_thread, total_reset_threads)
            iket.range_pop()
            iket.range_push("tail.nvlink_publish")
            self._nvlink_barrier.arrive_and_wait(
                self.transfer_thread_count,
                Int32(self.promised_launchable_sm_count),
                self._linear_cta_idx,
                transfer_thread_idx,
                prologue_grid_sync=True,
                epilogue_grid_sync=False,
            )
            iket.range_pop()
            if self._linear_cta_idx == Int32(0):
                if transfer_thread_idx == Int32(0):
                    self._router.stamp(self._device_workspace, 15)

    @cute.jit
    def _rail_barrier(self) -> None:
        """SM0 transfer thread 0: wait for every remote node's generation signal of this phase, advance the counter.

        The signals themselves were issued by SM0 relay warp 0 right after its return puts
        (``_issue_rail_arrival``), so this wait usually finds them landed.
        """
        from nccl.core.device import cute as nccl_cute
        from nccl.core.device.cute.gin import Gin

        router = self._router
        gin = Gin(ptr=self._gin_thread_ptr)
        counter = self._device_workspace.ptr(router.rail_barrier_counter_region)
        status = cute.arch.load(counter, Int32, sem="relaxed", scope="gpu") & Int32(3)
        signal_phase = status & Int32(1)
        target = Uint64(self.num_nodes - 1)
        if (status >> Int32(1)) != Int32(0):
            target = Uint64(0)
        signal_id = Int32(router.barrier_signal_base) + signal_phase
        cute.arch.atomic_add(counter, Int32(1), sem="relaxed", scope="gpu")
        barrier_start = read_clock64()
        while gin.read_signal(signal=signal_id, bits=64, ord=nccl_cute.MemoryOrder.ACQUIRE) != target:
            if read_clock64() - barrier_start > Int64(self.rail_barrier_timeout_cycles):
                _device_trap()

    def register_smem_regions(self, workspace: SmemWorkspace) -> None:
        TokenCommNonDeterministic.register_smem_regions(self, workspace)
        if self.relays and self.tile_queue_policy != "relay_first":
            entries = self.ranks_per_node * self.experts_per_rank
            workspace.register_tensor(self.relay_fc2_target_smem_region, cutlass.Int32, (entries,), byte_alignment=16)
            workspace.register_tensor(self.relay_fc2_done_smem_region, cutlass.Int32, (entries,), byte_alignment=16)

    @cute.jit
    def relay_warp_body(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """Body of relay warps 12-15 (Stage 3c receiver side; the sends happen in the router).

        SM0's relay warps: Step 5a (wait for every source node's Step 3 block: row plus header
        plane), publish "rows landed" to the node peers and wait for theirs, Step 5c (final
        per-expert layout from the intra counts and the rows landed at all rail peers of the node),
        copy the intra records / scores into the final pool positions, publish ``layout_ready``;
        SM0 relay warp 0 then waits for every source node's Stage 1 credit and publishes
        ``payload_landed`` (the layout and the scan need the rows and headers only). Every other
        relay warp of the grid scans the landed header planes of this rank for routes to the node's
        experts and writes the relay records (``relay_written[e]`` counts the records of expert
        ``e``, released behind the scanning rank's ``payload_landed``; the token_in relay pulls wait
        for it alone). Degenerate
        configuration: exit.
        """
        if cutlass.const_expr(self.relays):
            thread_idx, _, _ = cute.arch.thread_idx()
            relay_thread = thread_idx - Int32(self.relay_warp_idx_start * 32)
            relay_warp = cute.arch.make_warp_uniform(relay_thread // Int32(32))
            lane = relay_thread % Int32(32)
            relay_threads = self.relay_warp_count * 32
            group_barrier = pipeline.NamedBarrier(barrier_id=self.relay_group_barrier_id, num_threads=relay_threads)
            if self._linear_cta_idx == Int32(0):
                if relay_warp == Int32(0):
                    if lane == Int32(0):
                        self._router.stamp(self._device_workspace, 3)
                iket.range_push("relay.sm0_metadata")
                self._sm0_metadata_phase(relay_warp, lane, group_barrier)
                iket.range_pop()
            iket.range_push("relay.wait_layout_ready")
            self._router.wait_for_layout_ready(self._device_workspace)
            iket.range_pop()
            # The pushed records need every owner's published relay_base (system fence + arrival).
            iket.range_push("relay.wait_layout_published")
            self._wait_layout_published(lane)
            iket.range_pop()
            # SM0 relay warp 0 owns the payload credit wait (end of _sm0_metadata_phase) and takes no
            # scan share, so no record waits for the payload; SM0 relay warp 1 takes the scan-side
            # stamps (9, 10, 16) instead.
            if self._linear_cta_idx == Int32(0):
                if relay_warp == Int32(1):
                    if lane == Int32(0):
                        self._router.stamp(self._device_workspace, 9)
            # The scan reads the landed header planes, which arrived with the rows (acquired by SM0
            # before layout_ready): it runs while the payload is still in flight.
            iket.range_push("relay.scan_routes")
            self._scan_relay_routes(relay_warp, lane)
            iket.range_pop()
            if self._linear_cta_idx == Int32(0):
                if relay_warp == Int32(1):
                    if lane == Int32(0):
                        self._router.stamp(self._device_workspace, 10)
                    self._stamp_records_and_fc2_completion(lane)
            iket.range_push("relay.gather_reduce")
            self._gather_reduce_and_return(relay_warp, lane, smem_workspace, smem_base, group_barrier)
            iket.range_pop()
            # Release this CTA's transfer warps into the tail only now (see reset_tail).
            self._relay_done_barrier().arrive()

    def _relay_done_barrier(self):
        return pipeline.NamedBarrier(
            barrier_id=self.relay_done_barrier_id, num_threads=self.transfer_thread_count + self.relay_warp_count * 32
        )

    @cute.jit
    def _sm0_metadata_phase(self, relay_warp: Int32, lane: Int32, group_barrier) -> None:
        router = self._router
        workspace = self._device_workspace
        mapper = self._token_comm_args.peer_rank_ptr_mapper
        experts = self.experts_per_rank
        slots = router.remote_node_count
        ranks_per_node = self.ranks_per_node
        node_base = (self._local_rank // Int32(ranks_per_node)) * Int32(ranks_per_node)
        in_node = self._local_rank - node_base
        from nccl.core.device import cute as nccl_cute
        from nccl.core.device.cute.gin import Gin

        # Step 5a (one thread): Step 3 rows of every source slot, monotonic shadows (I8). The layout
        # needs only the rows (the node peers read this rank's recv_splits rows after landed_ready);
        # the Stage 1 payload credits are waited after layout_ready (split wait, see the end of this
        # method), so the layout no longer sits behind the payload landing.
        if relay_warp == Int32(0):
            gin = Gin(ptr=self._gin_gpu_ptr)
            coop = nccl_cute.thread()
            # Three lane-0 waits, each closed by a warp barrier (bar.warp.sync orders memory among
            # the warp's threads, so the lanes of Step 5c read what lane 0 acquired).
            iket.range_push("relay.step5a_wait_rows")
            if lane == Int32(0):
                for src_slot in cutlass.range_constexpr(slots):
                    signal_id = Int32(router.splits_signal_base + src_slot)
                    shadow = gin.signal_shadow_pointer(signal=signal_id)
                    old_target = cute.arch.atomic_add(shadow, Uint64(1), sem="relaxed", scope="gpu")
                    gin.wait_signal(
                        coop, signal=signal_id, least=Uint64(old_target) + Uint64(1), bits=64, ord=nccl_cute.MemoryOrder.ACQUIRE
                    )
                # Landed rows are visible to this thread: publish "rows landed" to the node peers (I2).
                cute.arch.fence_acq_rel_sys()
                landed_address = workspace.ptr(router.landed_ready_region).toint()
                for peer_index in cutlass.range_constexpr(ranks_per_node):
                    red_add_relaxed_sys_s32(mapper.map(landed_address, node_base + Int32(peer_index), Int64(0)), Int32(1))
            cute.arch.sync_warp()
            iket.range_pop()
            iket.range_push("relay.wait_node_landed")
            if lane == Int32(0):
                landed = workspace.ptr(router.landed_ready_region)
                while cute.arch.load(landed, Int32, sem="acquire", scope="sys") != Int32(ranks_per_node):
                    nanosleep(200)
                router.stamp(workspace, 5)
            cute.arch.sync_warp()
            iket.range_pop()
            iket.range_push("relay.wait_metadata_ready")
            if lane == Int32(0):
                # The intra records of the node peers were pushed before metadata_ready.
                metadata_ready = workspace.ptr(router.metadata_ready_region)
                while cute.arch.load(metadata_ready, Int32, sem="acquire", scope="sys") != Int32(router.metadata_ready_target):
                    nanosleep(200)
                router.stamp(workspace, 6)
            cute.arch.sync_warp()
            iket.range_pop()
        group_barrier.arrive_and_wait()
        # Step 5c on relay warp 0: the experts of the rank are processed in chunks of 32, lane e of a
        # chunk owning expert chunk*32 + e; the exclusive prefix of the padded widths carries across
        # chunks (warp-uniform carry from lane 31). Before 2026-10-22 a single pass handled lane e ==
        # expert e only, so ranks with more than 32 experts (seed EP 16 x 640 experts = 40 per rank)
        # never laid out experts 32.., leaving zero pool records that the pulls then read.
        iket.range_push("relay.step5c_layout")
        if relay_warp == Int32(0):
            # The intra totals are complete once every node peer's size broadcast arrived.
            router.wait_for_sizes_ready(workspace)
            intra_sizes = router.local_expert_sizes(workspace, self._local_rank)
            recv_splits_address = workspace.ptr(router.recv_splits_region).toint()
            relay_base = workspace.tensor(router.layout_relay_base_region)
            carry = Int32(0)
            for chunk in cutlass.range_constexpr((experts + 31) // 32):
                chunk_expert = Int32(chunk * 32) + lane
                expert = cutlass.min(chunk_expert, Int32(experts - 1))
                active = chunk_expert < Int32(experts)
                intra = Int32(0)
                if active:
                    intra = intra_sizes[expert]
                # Relay rows of expert e per (source slot, rail peer), read from every node peer's landed row.
                relay_total = Int32(0)
                bucket_counts = []
                for src_slot in cutlass.range_constexpr(slots):
                    for peer_index in cutlass.range_constexpr(ranks_per_node):
                        count = Int32(0)
                        if active:
                            row_address = (
                                mapper.map(recv_splits_address, node_base + Int32(peer_index), Int64(0))
                                + Int64(src_slot * router.splits_row_pitch_bytes)
                                + Int64(in_node * experts + expert) * Int64(4)
                            )
                            count = cute.arch.load(
                                cute.make_ptr(Int32, row_address, AddressSpace.gmem, assumed_align=4), Int32, sem="relaxed", scope="sys"
                            )
                        bucket_counts.append(count)
                        relay_total = relay_total + count
                total = intra + relay_total
                padded = ((total + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)) * Int32(
                    self.token_padding_block
                )
                # Exclusive prefix of the padded widths over the chunk's experts (lane order): Hillis-Steele
                # scan with index shuffles (the source lane is clamped; lanes below the distance keep their
                # value). Inactive lanes contribute 0.
                prefix = padded
                for shift in cutlass.range_constexpr(5):
                    distance = 1 << shift
                    source_lane = cutlass.max(lane - Int32(distance), Int32(0))
                    neighbour = cute.arch.shuffle_sync(prefix, source_lane)
                    if lane >= Int32(distance):
                        prefix = prefix + neighbour
                pool_base = carry + prefix - padded
                if active:
                    router.final_sizes_tensor(workspace)[expert] = total
                    router.final_pool_base_tensor(workspace)[expert] = pool_base
                    router.intra_count_tensor(workspace)[expert] = intra
                    running = pool_base + intra
                    bucket = 0
                    for src_slot in cutlass.range_constexpr(slots):
                        for peer_index in cutlass.range_constexpr(ranks_per_node):
                            relay_base[expert, Int32(src_slot), Int32(peer_index)] = running
                            running = running + bucket_counts[bucket]
                            bucket += 1
                # Chunk total (inclusive prefix of lane 31) becomes the next chunk's base.
                carry = carry + cute.arch.shuffle_sync(prefix, Int32(31))
            cute.arch.sync_warp()
        group_barrier.arrive_and_wait()
        if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
            if relay_warp == Int32(0):
                if lane == Int32(0):
                    layout = workspace.tensor("relay_first.layout")
                    tile_base = Int32(0)
                    for expert in range(experts):
                        total = router.final_sizes_tensor(workspace)[expert]
                        intra = router.intra_count_tensor(workspace)[expert]
                        tiles = (total + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
                        local_tiles = intra // Int32(self.tokens_per_fc1_ready_slot)
                        if intra == total:
                            local_tiles = tiles
                        layout[expert, Int32(0)] = local_tiles
                        layout[expert, Int32(1)] = tiles - local_tiles
                        layout[expert, Int32(2)] = tile_base
                        tile_base = tile_base + tiles
            group_barrier.arrive_and_wait()
        iket.range_pop()
        if relay_warp == Int32(0):
            if lane == Int32(0):
                router.stamp(workspace, 7)
        iket.range_push("relay.copy_intra_records")
        # Copy the intra records (and scores) from the router's staging layout into the final layout:
        # one pass over the intra positions of the rank, the expert of a position found against the
        # running prefix of the intra counts held in registers. Keep four positions in flight
        # per thread to avoid a sequence of dependent per-expert base loads.
        intra_count = router.intra_count_tensor(workspace)
        final_bases = router.final_pool_base_tensor(workspace)
        staging_bases = router.pool_expert_base_tensor(workspace)
        staging_records = router.token_src_metadata_tensor(workspace)
        final_records = router.final_records_tensor(workspace)
        relay_thread = relay_warp * Int32(32) + lane
        relay_threads = self.relay_warp_count * 32
        if cutlass.const_expr(self.macro_batch_mode != "off"):
            # Group zero owns the global intra pool; macro groups have no intra rows.
            for local_expert in cutlass.range(experts // (self.macro_count + 1), unroll=1):
                count = intra_count[local_expert]
                for position in cutlass.range(relay_thread, count, relay_threads, unroll=1):
                    source_index = staging_bases[local_expert] + position
                    destination_index = final_bases[local_expert] + position
                    final_records[destination_index] = staging_records[source_index]
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        router.final_scores_tensor(workspace)[destination_index] = router.fc1_topk_scores_tensor(workspace)[source_index]
        else:
            expert_counts = []
            expert_prefix_end = []
            expert_final_base = []
            expert_staging_base = []
            total_intra = Int32(0)
            for local_expert in cutlass.range_constexpr(experts):
                count = intra_count[local_expert]
                expert_counts.append(count)
                expert_final_base.append(final_bases[local_expert])
                expert_staging_base.append(staging_bases[local_expert])
                total_intra = total_intra + count
                expert_prefix_end.append(total_intra)
            copy_rounds = (total_intra + Int32(relay_threads - 1)) // Int32(relay_threads)
            for copy_round in cutlass.range(copy_rounds, unroll=4):
                position = Int32(copy_round) * Int32(relay_threads) + relay_thread
                if position < total_intra:
                    expert_index = Int32(0)
                    for local_expert in cutlass.range_constexpr(experts):
                        if position >= expert_prefix_end[local_expert]:
                            expert_index = expert_index + Int32(1)
                    source_index = Int32(0)
                    destination_index = Int32(0)
                    for local_expert in cutlass.range_constexpr(experts):
                        if expert_index == Int32(local_expert):
                            offset = position - (expert_prefix_end[local_expert] - expert_counts[local_expert])
                            source_index = expert_staging_base[local_expert] + offset
                            destination_index = expert_final_base[local_expert] + offset
                    final_records[destination_index] = staging_records[source_index]
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        router.final_scores_tensor(workspace)[destination_index] = router.fc1_topk_scores_tensor(workspace)[
                            source_index
                        ]
        group_barrier.arrive_and_wait()
        iket.range_pop()
        if relay_thread == Int32(0):
            # The final sizes are read by the node peers' combine (I2): system fence, then one arrival per peer.
            cute.arch.fence_acq_rel_sys()
            published_address = workspace.ptr(router.layout_published_region).toint()
            for peer_index in cutlass.range_constexpr(ranks_per_node):
                red_add_relaxed_sys_s32(mapper.map(published_address, node_base + Int32(peer_index), Int64(0)), Int32(1))
            cute.arch.atomic_add(workspace.ptr(router.layout_ready_region), Int32(1), sem="release", scope="gpu")
            router.stamp(workspace, 8)
            # Step 5a, second half: the Stage 1 payload credit of every source slot (monotonic shadows,
            # I8; the credit is the expert-hit sum of the landed row). The scan warps of this rank
            # release their relay_written increments only behind payload_landed (gpu-scope release
            # here, acquire in _scan_relay_routes), which is what lets the owners' token_in read the
            # message bytes behind relay_written alone; the scan itself needs the header planes
            # only, which came with the rows. Stamp 4 keeps its meaning "payload landed".
            iket.range_push("relay.step5a_wait_payload")
            payload_gin = Gin(ptr=self._gin_gpu_ptr)
            payload_coop = nccl_cute.thread()
            recv_splits = workspace.tensor(router.recv_splits_region)
            for src_slot in cutlass.range_constexpr(slots):
                credit = router.relay_expert_credit(recv_splits, Int32(src_slot))
                credit_signal = Int32(router.relay_node_signal_base + src_slot)
                credit_shadow = payload_gin.signal_shadow_pointer(signal=credit_signal)
                old_credit = cute.arch.atomic_add(credit_shadow, Uint64(credit), sem="relaxed", scope="gpu")
                payload_gin.wait_signal(
                    payload_coop,
                    signal=credit_signal,
                    least=Uint64(old_credit) + Uint64(credit),
                    bits=64,
                    ord=nccl_cute.MemoryOrder.ACQUIRE,
                )
            cute.arch.fence_acq_rel_sys()
            cute.arch.atomic_add(workspace.ptr(router.payload_landed_region), Int32(1), sem="release", scope="gpu")
            router.stamp(workspace, 4)
            iket.range_pop()

    @cute.jit
    def _window_tensor(self, region_name: str, region_byte_offset: Int64, dtype, layout, alignment: int):
        """Window-relative view inside a shared region (see InternodeMetadataRouter._window_tensor)."""
        byte_offset = (
            self._gin_shared_window_offset + Int64(self._device_workspace.offset(region_name)) + region_byte_offset
        )
        window_base = self._gin_window.tensor(Int32, cute.make_layout((1,), stride=(1,))).iterator.toint()
        return cute.make_tensor(
            cute.make_ptr(dtype, window_base + byte_offset, AddressSpace.gmem, assumed_align=alignment), layout
        )

    @cute.jit
    def _gather_reduce_and_return(
        self, relay_warp: Int32, lane: Int32, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, group_barrier
    ) -> None:
        """Combine Stage 1 + 2 of the rail peer (relay warps, joined by the epilogue warps) and the origin's credit wait (SM0).

        Every landed message of this rank is reduced per (message, chunk group) work item: for its
        routed top-k slots, in slot order, the owner's FC2 row (BF16, pushed by the owner's epilogue
        into this rank's landing cell) is accumulated in FP32 and cast once to the BF16 node partial
        (I11); the owner's per-expert fc2_done target is derived from its published final size (I9).
        The items are strided over every combine worker of the grid: the relay warps, plus the
        epilogue warps once they ran out of tiles (``epilogue_tail_body``). SM0 then returns each
        source node's dense partial range with one put carrying the message count as the ADD credit,
        and waits for the credits of the nodes this rank sent to (I5, I8).
        """
        self._build_fc2_cache(relay_warp, lane, smem_workspace, smem_base, group_barrier)
        if cutlass.const_expr(self.macro_batch_mode != "off"):
            # Keep the existing sender available while B computes. Letting it
            # claim even one B gather item could defer every A put until B FC2.
            if self._linear_cta_idx != Int32(0) or relay_warp != Int32(0):
                self._gather_items(relay_warp, lane, smem_workspace, smem_base)
        else:
            self._gather_items(relay_warp, lane, smem_workspace, smem_base)
        self._finish_gather_worker(lane)
        if self._linear_cta_idx == Int32(0):
            if relay_warp == Int32(0):
                self._return_partials_and_wait(lane)

    @cute.jit
    def input_gather_tail_body(self, smem_workspace, smem_base):
        # These warps already drained their token-in tasks. They keep their
        # original finalize/reset participation and do not join the separate
        # relay/epilogue cache barrier or legacy worker-exit counter.
        if cutlass.const_expr(self.relays and self.tile_queue_policy == "relay_first"):
            router = self._router
            workspace = self._device_workspace
            router.wait_for_layout_ready(workspace)
            messages = Int32(0)
            for slot in cutlass.range_constexpr(router.remote_node_count):
                messages = messages + workspace.tensor(router.recv_splits_region)[Int32(slot), Int32(router.node_experts)]
            if messages >= Int32(self.relay_warp_total):
                worker = Int32(self.relay_warp_count + self.combine_epilogue_worker_warps) + self._transfer_warp_idx
                self._gather_items(worker, self._lane_idx, smem_workspace, smem_base)

    @cute.jit
    def epilogue_tail_body(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, epilogue_warp: Int32) -> None:
        """Epilogue warp after its last tile: join the gather as combine worker ``relay_warp_count + epilogue_warp``.

        Epilogue warps can join the gather after their last FC2 tile. With phase_interleave,
        all experts finish together, so gather items become ready at the end of FC2.
        The join doubles the worker warps. Relay warps arrive at the join barrier after
        building the SMEM cache. Epilogue warps wait there before reading the cache.
        """
        if cutlass.const_expr(self.relays):
            thread_idx, _, _ = cute.arch.thread_idx()
            lane = thread_idx % Int32(32)
            if self._linear_cta_idx == Int32(0):
                if epilogue_warp == Int32(0):
                    if lane == Int32(0):
                        # fc2_local_done (stamp 17, phase_stamps only): the tail entry would follow this
                        # gather (finalize barrier), so the stamp is taken here.
                        self._stamp_local_fc2_done()
            iket.range_push("mega.epilogue_gather")
            # The relay warps arrive on the join barrier after their scan, i.e. behind layout_ready
            # (SM0 acquired the header planes before publishing it): the CTA barrier orders this
            # warp's header loads after that acquire (as for the cache).
            self._combine_join_barrier().arrive_and_wait()
            self._gather_items(Int32(self.relay_warp_count) + epilogue_warp, lane, smem_workspace, smem_base)
            self._finish_gather_worker(lane)
            iket.range_pop()

    def _combine_join_barrier(self):
        return pipeline.NamedBarrier(
            barrier_id=self.combine_join_barrier_id,
            num_threads=(self.relay_warp_count + self.combine_epilogue_worker_warps) * 32,
        )

    @cute.jit
    def _build_fc2_cache(
        self, relay_warp: Int32, lane: Int32, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, group_barrier
    ) -> None:
        """Relay warps: per-CTA SMEM cache of every owner's fc2_done target per expert plus a "done observed" flag.

        One NVLink read of the owner's published final size per entry (every node peer published its
        final layout: system fence + arrival), spread over the CTA's relay threads. A warp that observes
        fc2_done >= target publishes the flag with a CTA-scope release; a warp that reads the flag with
        a CTA-scope acquire is ordered after that system acquire, hence after the owner's FC2 row
        stores (I9 chain through the CTA). Every relay thread then fences and arrives on the join
        barrier so the epilogue warps read a complete cache.
        """
        router = self._router
        mapper = self._token_comm_args.peer_rank_ptr_mapper
        experts = self.experts_per_rank
        ranks_per_node = self.ranks_per_node
        node_base = (self._local_rank // Int32(ranks_per_node)) * Int32(ranks_per_node)
        relay_threads = self.relay_warp_count * 32
        sizes_address = self._device_workspace.ptr(router.layout_sizes_region).toint()
        iket.range_push("relay.gather_cache_build")
        relay_thread = relay_warp * Int32(32) + lane
        entry_count = ranks_per_node * experts
        # Tile-based relay-first readiness never reads this expert cache.
        # The join synchronization below still orders epilogue helpers.
        if cutlass.const_expr(self.tile_queue_policy != "relay_first"):
            fc2_targets = smem_workspace.tensor(self.relay_fc2_target_smem_region, smem_base)
            fc2_seen = smem_workspace.tensor(self.relay_fc2_done_smem_region, smem_base)
            entry = relay_thread
            while entry < Int32(entry_count):
                owner_in_node = entry // Int32(experts)
                local_expert = entry % Int32(experts)
                owner_offset = mapper.map(Int64(0), node_base + owner_in_node, Int64(0))
                owner_size = cute.arch.load(
                    cute.make_ptr(Int32, sizes_address + owner_offset + Int64(local_expert) * Int64(4), AddressSpace.gmem, assumed_align=4),
                    Int32,
                    sem="relaxed",
                    scope="sys",
                )
                tiles = (owner_size + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
                fc2_targets[entry] = tiles * Int32(self.fc2_done_signals_per_token_tile)
                fc2_seen[entry] = Int32(0)
                entry = entry + Int32(relay_threads)
        group_barrier.arrive_and_wait()
        cute.arch.fence_acq_rel_cta()
        self._combine_join_barrier().arrive()
        iket.range_pop()

    @cute.jit
    def _finish_gather_worker(self, lane: Int32) -> None:
        """Retire a gather worker without delaying relay-first puts on worker exits.

        Legacy gather publishes rows here. Relay-first already released every
        partial to SM0 and uses one final system fence at the put boundary.
        All modes retain the worker arrival for the existing tail protocol.
        """
        cute.arch.sync_warp()
        if lane == Int32(0):
            if cutlass.const_expr(self.tile_queue_policy != "relay_first"):
                cute.arch.fence_acq_rel_sys()
            cute.arch.atomic_add(
                self._device_workspace.ptr(self._router.combine_reduce_done_region), Int32(1), sem="release", scope="gpu"
            )

    @cute.jit
    def _gather_groups_for_messages(self, message_count: Int32) -> Int32:
        groups = Int32(self.combine_gather_groups)
        if cutlass.const_expr(self.tile_queue_policy == "relay_first" and self._router.remote_node_count * self._router.max_relay_tokens_per_node >= self.relay_warp_total):
            # Once every early relay worker can own a whole message, splitting
            # each message across warps only repeats route/ready/queue work.
            if message_count >= Int32(self.relay_warp_total):
                groups = Int32(1)
        return groups

    @cute.jit
    def _gather_items(self, worker: Int32, lane: Int32, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        if cutlass.const_expr(getattr(self, "relay_implementation", "optimized") == "legacy"):
            self._legacy_gather_items(worker, lane, smem_workspace, smem_base)
        else:
            self._optimized_gather_items(worker, lane, smem_workspace, smem_base)

    # Retained verbatim from 213c5ef, apart from the method name.
    @cute.jit
    def _legacy_gather_items(self, worker: Int32, lane: Int32, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """Combine worker ``worker`` of this CTA: its grid-strided (message, chunk group) items of every source slot."""
        router = self._router
        workspace = self._device_workspace
        slots = router.remote_node_count
        hidden = self.hidden_size
        chunk_elements = self.combine_chunk_elements
        lane_elements = chunk_elements // 32
        lane_bytes = lane_elements * 2
        # Worker numbering: every relay warp of the grid comes first, then
        # every epilogue warp. The relay warps are free as soon as their scan is done, the epilogue warps
        # only after their last FC2 tile, so with few items (small T) the gather no longer waits for FC2 to
        # end. SM0's relay warps are numbered last among the relay warps: they also carry the layout,
        # return-put and origin-wait duties.
        relay_warps = self.relay_warp_count
        sm_count = Int32(self.promised_launchable_sm_count)
        relay_cta = self._linear_cta_idx - Int32(1)
        if self._linear_cta_idx == Int32(0):
            relay_cta = sm_count - Int32(1)
        # (DSL: a value assigned under a dynamic branch must exist before it.)
        global_worker = sm_count * Int32(relay_warps) + self._linear_cta_idx * Int32(
            self.combine_epilogue_worker_warps
        ) + (worker - Int32(relay_warps))
        if worker < Int32(relay_warps):
            global_worker = relay_cta * Int32(relay_warps) + worker
        total_workers = Int32(self.combine_worker_total)
        recv_splits = workspace.tensor(router.recv_splits_region)
        landing_address = workspace.ptr(router.combine_landing_rows_region).toint()
        # Local mirror of every node peer's fc2_done (fanned out by the owners' epilogues), indexed by node expert.
        mirror_address = workspace.ptr(router.fc2_done_mirror_region).toint()
        partial_address = workspace.ptr(router.intra_node_reduce_region).toint()
        load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        chunk_count = hidden // chunk_elements
        gather_groups = self.combine_gather_groups
        chunks_per_group = ceil_div(chunk_count, gather_groups)
        fc2_targets = smem_workspace.tensor(self.relay_fc2_target_smem_region, smem_base)
        fc2_seen = smem_workspace.tensor(self.relay_fc2_done_smem_region, smem_base)
        # One flattened (slot, message, chunk group) index space over every source slot (the per-slot
        # loop restarted the grid stride at worker 0 for each slot, so with a few messages per slot the
        # whole gather landed on the first two CTAs, half of it on their epilogue warps).
        slot_counts = []
        total_messages = Int32(0)
        for slot_index in cutlass.range_constexpr(slots):
            slot_count = recv_splits[Int32(slot_index), Int32(router.node_experts)]
            slot_counts.append(slot_count)
            total_messages = total_messages + slot_count
        work = global_worker
        while work < total_messages * Int32(gather_groups):
            message = work // Int32(gather_groups)
            chunk_group = work % Int32(gather_groups)
            # Locate the slot of the flat message index (slots are constexpr, counts dynamic).
            src_slot = Int32(0)
            for slot_index in cutlass.range_constexpr(slots):
                if src_slot == Int32(slot_index):
                    if message >= slot_counts[slot_index]:
                        message = message - slot_counts[slot_index]
                        src_slot = src_slot + Int32(1)
            # Route words and weights come from the landed header plane (local memory, visible
            # since layout_ready); the gather reads no message bytes.
            header_address = self._relay_header_address(Int32(src_slot), message)
            partial_row = partial_address + Int64(src_slot) * Int64(router.combine_range_bytes) + Int64(message) * Int64(router.combine_row_bytes)
            # Route decode once per message (warp-uniform values). Every route word and weight
            # is loaded before any dependent use (one round trip for the message instead of one per
            # slot), and the owners' completion is checked by one lane per top-k slot at the same
            # time, so the completion checks share a single round trip.
            iket.range_push("relay.gather_route_decode")
            route_words = []
            raw_weights = []
            for topk_slot in cutlass.range_constexpr(self.topk):
                route_words.append(
                    cute.arch.load(
                        cute.make_ptr(Int32, header_address + Int64(topk_slot * 4), AddressSpace.gmem, assumed_align=4),
                        Int32,
                        sem="relaxed",
                        scope="gpu",
                    )
                )
            if cutlass.const_expr(not router.apply_topk_at_fc1):
                # Unrouted slots hold an unused weight inside the header; the load is unconditional.
                for topk_slot in cutlass.range_constexpr(self.topk):
                    raw_weights.append(
                        cute.arch.load(
                            cute.make_ptr(
                                cutlass.Float32,
                                header_address + Int64(router.relay_header_weights_offset + topk_slot * 4),
                                AddressSpace.gmem,
                                assumed_align=4,
                            ),
                            cutlass.Float32,
                            sem="relaxed",
                            scope="gpu",
                        )
                    )
            # The owner's completion (I9), lane k for top-k slot k, read from this rank's local mirror
            # (the owner's epilogue fans its increments out to every node peer): the CTA cache
            # short-circuits the system-scope acquire once any warp of the CTA observed the target
            # (CTA release/acquire pair); the warp barrier below orders every lane's row loads after
            # the acquires.
            lane_route_word = route_words[0]
            for topk_slot in cutlass.range_constexpr(1, self.topk):
                if lane == Int32(topk_slot):
                    lane_route_word = route_words[topk_slot]
            if lane < Int32(self.topk):
                if lane_route_word != Int32(router.unrouted_route_word):
                    lane_node_expert = lane_route_word & Int32(0xFFFF)
                    seen_pointer = fc2_seen.iterator + lane_node_expert
                    if cute.arch.load(seen_pointer, Int32, sem="acquire", scope="cta") == Int32(0):
                        target = fc2_targets[lane_node_expert]
                        done_pointer = cute.make_ptr(
                            Int32, mirror_address + Int64(lane_node_expert) * Int64(4), AddressSpace.gmem, assumed_align=4
                        )
                        while cute.arch.load(done_pointer, Int32, sem="acquire", scope="sys") < target:
                            nanosleep(200)
                        cute.arch.atomic_add(seen_pointer, Int32(1), sem="release", scope="cta")
            cute.arch.sync_warp()
            route_valid = []
            route_row_address = []
            route_weight = []
            for topk_slot in cutlass.range_constexpr(self.topk):
                valid = route_words[topk_slot] != Int32(router.unrouted_route_word)
                # Unrouted slots read the message's own partial row (local, never used): every
                # slot's loads are issued unconditionally so one chunk costs one round trip.
                row_address = partial_row
                weight = cutlass.Float32(1.0)
                if valid:
                    # The owner pushed this route's FC2 row into this rank's landing cell (slot, message, k).
                    row_address = landing_address + (
                        (Int64(src_slot) * Int64(router.max_relay_tokens_per_node) + Int64(message)) * Int64(self.topk)
                        + Int64(topk_slot)
                    ) * Int64(hidden * 2)
                    if cutlass.const_expr(not router.apply_topk_at_fc1):
                        weight = raw_weights[topk_slot]
                route_valid.append(valid)
                route_row_address.append(row_address)
                route_weight.append(weight)
            iket.range_pop()
            iket.range_push("relay.gather_rows")
            for chunk_local in cutlass.range_constexpr(chunks_per_group):
                chunk_idx = chunk_group * Int32(chunks_per_group) + Int32(chunk_local)
                chunk_valid = chunk_idx < Int32(chunk_count)
                # Out-of-range chunks of the last group read and write chunk 0 with weight 0 (see below).
                chunk_offset = Int64(chunk_idx) * Int64(chunk_elements * 2) + Int64(lane) * Int64(lane_bytes)
                if chunk_idx >= Int32(chunk_count):
                    chunk_offset = Int64(lane) * Int64(lane_bytes)
                acc = cute.make_rmem_tensor((lane_elements,), cutlass.Float32)
                for element in cutlass.range_constexpr(lane_elements):
                    acc[element] = cutlass.Float32(0.0)
                # Issue NVLink loads for every slot in the chunk before the first FMA
                # to overlap the round trips to the owners.
                chunk_values = []
                for topk_slot in cutlass.range_constexpr(self.topk):
                    values = cute.make_rmem_tensor((lane_elements,), cutlass.BFloat16)
                    source = cute.make_tensor(
                        cute.make_ptr(cutlass.BFloat16, route_row_address[topk_slot] + chunk_offset, AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((lane_elements,), stride=(1,)),
                    )
                    cute.copy(load_atom, source, values)
                    chunk_values.append(values)
                for topk_slot in cutlass.range_constexpr(self.topk):
                    if route_valid[topk_slot]:
                        values = chunk_values[topk_slot]
                        weight_pair = (route_weight[topk_slot], route_weight[topk_slot])
                        for element in cutlass.range_constexpr(0, lane_elements, 2):
                            value_pair = (cutlass.Float32(values[element]), cutlass.Float32(values[element + 1]))
                            acc[element], acc[element + 1] = cute.arch.fma_packed_f32x2(
                                value_pair, weight_pair, (acc[element], acc[element + 1])
                            )
                if chunk_valid:
                    partial = cute.make_rmem_tensor((lane_elements,), cutlass.BFloat16)
                    partial.store(acc.load().to(cutlass.BFloat16))
                    destination = cute.make_tensor(
                        cute.make_ptr(cutlass.BFloat16, partial_row + chunk_offset, AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((lane_elements,), stride=(1,)),
                    )
                    cute.copy(load_atom, partial, destination)
            iket.range_pop()
            work = work + total_workers

    @cute.jit
    def _optimized_gather_items(self, worker: Int32, lane: Int32, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        if cutlass.const_expr(self.tile_queue_policy == "relay_first" and self._router.remote_node_count * self._router.max_relay_tokens_per_node >= self.relay_warp_total):
            router = self._router
            splits = self._device_workspace.tensor(router.recv_splits_region)
            messages = Int32(0)
            for slot in cutlass.range_constexpr(router.remote_node_count):
                messages = messages + splits[Int32(slot), Int32(router.node_experts)]
            if self._gather_groups_for_messages(messages) == Int32(1):
                self._gather_items_for_groups(worker, lane, smem_workspace, smem_base, 1)
            else:
                self._gather_items_for_groups(worker, lane, smem_workspace, smem_base, self.combine_gather_groups)
        else:
            self._gather_items_for_groups(worker, lane, smem_workspace, smem_base, self.combine_gather_groups)

    @cute.jit
    def _gather_items_for_groups(self, worker: Int32, lane: Int32, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, gather_groups: cutlass.Constexpr[int]) -> None:
        """Combine worker ``worker`` of this CTA: its grid-strided (message, chunk group) items of every source slot."""
        router = self._router
        workspace = self._device_workspace
        mapper = self._token_comm_args.peer_rank_ptr_mapper
        experts = self.experts_per_rank
        slots = router.remote_node_count
        ranks_per_node = self.ranks_per_node
        node_base = (self._local_rank // Int32(ranks_per_node)) * Int32(ranks_per_node)
        hidden = self.hidden_size
        chunk_elements = self.combine_chunk_elements
        lane_elements = chunk_elements // 32
        lane_bytes = lane_elements * 2
        # Worker numbering: every relay warp of the grid comes first, then
        # every epilogue warp. The relay warps are free as soon as their scan is done, the epilogue warps
        # only after their last FC2 tile, so with few items (small T) the gather no longer waits for FC2 to
        # end. SM0's relay warps are numbered last among the relay warps: they also carry the layout,
        # return-put and origin-wait duties.
        relay_warps = self.relay_warp_count
        sm_count = Int32(self.promised_launchable_sm_count)
        relay_cta = self._linear_cta_idx - Int32(1)
        if self._linear_cta_idx == Int32(0):
            relay_cta = sm_count - Int32(1)
        # (DSL: a value assigned under a dynamic branch must exist before it.)
        global_worker = sm_count * Int32(relay_warps) + self._linear_cta_idx * Int32(
            self.combine_epilogue_worker_warps
        ) + (worker - Int32(relay_warps))
        if worker < Int32(relay_warps):
            global_worker = relay_cta * Int32(relay_warps) + worker
        total_workers = Int32(self.combine_worker_total)
        recv_splits = workspace.tensor(router.recv_splits_region)
        landing_address = workspace.ptr(router.combine_landing_rows_region).toint()
        # Local mirror of every node peer's fc2_done (fanned out by the owners' epilogues), indexed by node expert.
        mirror_address = workspace.ptr(router.fc2_done_mirror_region).toint()
        partial_address = workspace.ptr(router.intra_node_reduce_region).toint()
        load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        chunk_count = hidden // chunk_elements
        chunks_per_group = ceil_div(chunk_count, gather_groups)
        if cutlass.const_expr(self.tile_queue_policy != "relay_first"):
            fc2_targets = smem_workspace.tensor(self.relay_fc2_target_smem_region, smem_base)
            fc2_seen = smem_workspace.tensor(self.relay_fc2_done_smem_region, smem_base)
        # One flattened (slot, message, chunk group) index space over every source slot (the per-slot
        # loop restarted the grid stride at worker 0 for each slot, so with a few messages per slot the
        # whole gather landed on the first two CTAs, half of it on their epilogue warps).
        slot_counts = []
        total_messages = Int32(0)
        for slot_index in cutlass.range_constexpr(slots):
            slot_count = recv_splits[Int32(slot_index), Int32(router.node_experts)]
            slot_counts.append(slot_count)
            total_messages = total_messages + slot_count
        work = global_worker
        if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
            work = self._claim_gather(lane)
        while work < total_messages * Int32(gather_groups):
            message = work // Int32(gather_groups)
            chunk_group = work % Int32(gather_groups)
            # Locate the slot of the flat message index (slots are constexpr, counts dynamic).
            src_slot = Int32(0)
            for slot_index in cutlass.range_constexpr(slots):
                if src_slot == Int32(slot_index):
                    if message >= slot_counts[slot_index]:
                        message = message - slot_counts[slot_index]
                        src_slot = src_slot + Int32(1)
            if cutlass.const_expr(self.macro_batch_mode != "off"):
                flat = work // Int32(gather_groups)
                located = Boolean(False)
                for macro in cutlass.range_constexpr(self.macro_count):
                    for slot_index in cutlass.range_constexpr(slots):
                        begin = Int32(0)
                        for previous in cutlass.range_constexpr(macro):
                            begin = begin + workspace.tensor(router.recv_splits_region)[Int32(slot_index), Int32(router.node_experts + 1 + previous)]
                        count = workspace.tensor(router.recv_splits_region)[Int32(slot_index), Int32(router.node_experts + 1 + macro)]
                        if not located:
                            if flat < count:
                                src_slot = Int32(slot_index)
                                message = begin + flat
                                located = Boolean(True)
                            else:
                                flat = flat - count
            if True:
                # Route words and weights come from the landed header plane (local memory, visible
                # since layout_ready); the gather reads no message bytes.
                header_address = self._relay_header_address(Int32(src_slot), message)
                partial_row = partial_address + Int64(src_slot) * Int64(router.combine_range_bytes) + Int64(message) * Int64(router.combine_row_bytes)
                # Route decode once per message (warp-uniform values). Every route word and weight
                # is loaded before any dependent use (one round trip for the message instead of one per
                # slot), and the owners' completion is checked by one lane per top-k slot at the same
                # time, so the completion checks share a single round trip.
                iket.range_push("relay.gather_route_decode")
                route_words = []
                raw_weights = []
                for topk_slot in cutlass.range_constexpr(self.topk):
                    route_words.append(
                        cute.arch.load(
                            cute.make_ptr(Int32, header_address + Int64(topk_slot * 4), AddressSpace.gmem, assumed_align=4),
                            Int32,
                            sem="relaxed",
                            scope="gpu",
                        )
                    )
                if cutlass.const_expr(not router.apply_topk_at_fc1):
                    # Unrouted slots hold an unused weight inside the header; the load is unconditional.
                    for topk_slot in cutlass.range_constexpr(self.topk):
                        raw_weights.append(
                            cute.arch.load(
                                cute.make_ptr(
                                    cutlass.Float32,
                                    header_address + Int64(router.relay_header_weights_offset + topk_slot * 4),
                                    AddressSpace.gmem,
                                    assumed_align=4,
                                ),
                                cutlass.Float32,
                                sem="relaxed",
                                scope="gpu",
                            )
                        )
                # The owner's completion (I9), lane k for top-k slot k, read from this rank's local mirror
                # (the owner's epilogue fans its increments out to every node peer): the CTA cache
                # short-circuits the system-scope acquire once any warp of the CTA observed the target
                # (CTA release/acquire pair); the warp barrier below orders every lane's row loads after
                # the acquires.
                if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                    mapped = workspace.tensor("relay_first.route_mapped")
                    if lane == Int32(0):
                        while cute.arch.load(mapped.iterator + src_slot * Int32(router.max_relay_tokens_per_node) + message,
                                             Int32, sem="acquire", scope="gpu") == Int32(0):
                            nanosleep(200)
                    cute.arch.sync_warp()
                lane_route_word = route_words[0]
                for topk_slot in cutlass.range_constexpr(1, self.topk):
                    if lane == Int32(topk_slot):
                        lane_route_word = route_words[topk_slot]
                if lane < Int32(self.topk):
                    if lane_route_word != Int32(router.unrouted_route_word):
                        if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                            done_address = workspace.tensor("relay_first.route_done_ptr")[src_slot, message, lane]
                            done_pointer = cute.make_ptr(Int32, done_address, AddressSpace.gmem, assumed_align=4)
                            while cute.arch.load(done_pointer, Int32, sem="acquire", scope="sys") < Int32(self.fc2_done_signals_per_token_tile):
                                nanosleep(200)
                        else:
                            lane_node_expert = lane_route_word & Int32(0xFFFF)
                            seen_pointer = fc2_seen.iterator + lane_node_expert
                            if cute.arch.load(seen_pointer, Int32, sem="acquire", scope="cta") == Int32(0):
                                target = fc2_targets[lane_node_expert]
                                done_pointer = cute.make_ptr(
                                    Int32, mirror_address + Int64(lane_node_expert) * Int64(4), AddressSpace.gmem, assumed_align=4
                                )
                                while cute.arch.load(done_pointer, Int32, sem="acquire", scope="sys") < target:
                                    nanosleep(200)
                                cute.arch.atomic_add(seen_pointer, Int32(1), sem="release", scope="cta")
                cute.arch.sync_warp()
                route_valid = []
                route_row_address = []
                route_weight = []
                for topk_slot in cutlass.range_constexpr(self.topk):
                    valid = route_words[topk_slot] != Int32(router.unrouted_route_word)
                    # Unrouted slots read the message's own partial row (local, never used): every
                    # slot's loads are issued unconditionally so one chunk costs one round trip.
                    row_address = partial_row
                    weight = cutlass.Float32(1.0)
                    if valid:
                        # The owner pushed this route's FC2 row into this rank's landing cell (slot, message, k).
                        row_address = landing_address + (
                            (Int64(src_slot) * Int64(router.max_relay_tokens_per_node) + Int64(message)) * Int64(self.topk)
                            + Int64(topk_slot)
                        ) * Int64(hidden * 2)
                        if cutlass.const_expr(not router.apply_topk_at_fc1):
                            weight = raw_weights[topk_slot]
                    route_valid.append(valid)
                    route_row_address.append(row_address)
                    route_weight.append(weight)
                route_count = Int32(0)
                first_row = partial_row
                second_row = partial_row
                for topk_slot in cutlass.range_constexpr(self.topk):
                    if route_valid[topk_slot]:
                        if route_count == Int32(0):
                            first_row = route_row_address[topk_slot]
                        if route_count == Int32(1):
                            second_row = route_row_address[topk_slot]
                        route_count = route_count + Int32(1)
                iket.range_pop()
                iket.range_push("relay.gather_rows")
                use_packed_bf16 = Boolean(False)
                if cutlass.const_expr(gather_groups == 1 and self.tile_queue_policy == "relay_first" and router.apply_topk_at_fc1):
                    use_packed_bf16 = route_count <= Int32(2)
                    if use_packed_bf16:
                        word_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
                        for chunk_local in cutlass.range_constexpr(chunks_per_group):
                            chunk_idx = chunk_group * Int32(chunks_per_group) + Int32(chunk_local)
                            if chunk_idx < Int32(chunk_count):
                                chunk_offset = Int64(chunk_idx) * Int64(chunk_elements * 2) + Int64(lane) * Int64(lane_bytes)
                                result = cute.make_rmem_tensor((lane_elements // 2,), Int32)
                                for word in cutlass.range_constexpr(lane_elements // 2):
                                    result[word] = Int32(0)
                                if route_count > Int32(0):
                                    row0 = cute.make_tensor(cute.make_ptr(Int32, first_row + chunk_offset, AddressSpace.gmem, assumed_align=16), cute.make_layout((lane_elements // 2,), stride=(1,)))
                                    cute.copy(word_atom, row0, result)
                                if route_count == Int32(2):
                                    other = cute.make_rmem_tensor((lane_elements // 2,), Int32)
                                    row1 = cute.make_tensor(cute.make_ptr(Int32, second_row + chunk_offset, AddressSpace.gmem, assumed_align=16), cute.make_layout((lane_elements // 2,), stride=(1,)))
                                    cute.copy(word_atom, row1, other)
                                    for word in cutlass.range_constexpr(lane_elements // 2):
                                        result[word] = add_rn_bf16x2_words(result[word], other[word])
                                destination = cute.make_tensor(cute.make_ptr(Int32, partial_row + chunk_offset, AddressSpace.gmem, assumed_align=16), cute.make_layout((lane_elements // 2,), stride=(1,)))
                                cute.copy(word_atom, result, destination)

                if not use_packed_bf16:
                    for chunk_local in cutlass.range_constexpr(chunks_per_group):
                        chunk_idx = chunk_group * Int32(chunks_per_group) + Int32(chunk_local)
                        chunk_valid = chunk_idx < Int32(chunk_count)
                        # Out-of-range chunks of the last group read and write chunk 0 with weight 0 (see below).
                        chunk_offset = Int64(chunk_idx) * Int64(chunk_elements * 2) + Int64(lane) * Int64(lane_bytes)
                        if chunk_idx >= Int32(chunk_count):
                            chunk_offset = Int64(lane) * Int64(lane_bytes)
                        acc = cute.make_rmem_tensor((lane_elements,), cutlass.Float32)
                        for element in cutlass.range_constexpr(lane_elements):
                            acc[element] = cutlass.Float32(0.0)
                        # Latency-bound gather (NVLink loads from the owners): issue every slot's vectors of
                        # the chunk before the first FMA so the chunk costs one round trip, not one per slot
                        chunk_values = []
                        for topk_slot in cutlass.range_constexpr(self.topk):
                            values = cute.make_rmem_tensor((lane_elements,), cutlass.BFloat16)
                            source = cute.make_tensor(
                                cute.make_ptr(cutlass.BFloat16, route_row_address[topk_slot] + chunk_offset, AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((lane_elements,), stride=(1,)),
                            )
                            cute.copy(load_atom, source, values)
                            chunk_values.append(values)
                        for topk_slot in cutlass.range_constexpr(self.topk):
                            if route_valid[topk_slot]:
                                values = chunk_values[topk_slot]
                                weight_pair = (route_weight[topk_slot], route_weight[topk_slot])
                                for element in cutlass.range_constexpr(0, lane_elements, 2):
                                    value_pair = (cutlass.Float32(values[element]), cutlass.Float32(values[element + 1]))
                                    acc[element], acc[element + 1] = cute.arch.fma_packed_f32x2(
                                        value_pair, weight_pair, (acc[element], acc[element + 1])
                                    )
                        if chunk_valid:
                            partial = cute.make_rmem_tensor((lane_elements,), cutlass.BFloat16)
                            partial.store(acc.load().to(cutlass.BFloat16))
                            destination = cute.make_tensor(
                                cute.make_ptr(cutlass.BFloat16, partial_row + chunk_offset, AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((lane_elements,), stride=(1,)),
                            )
                            cute.copy(load_atom, partial, destination)
                iket.range_pop()
                if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                    # All partial stores are local to this GPU. The warp sync
                    # carries every lane's stores to the elected release RMW.
                    # SM0 acquires the complete RMW chain, then publishes the
                    # partials to the NIC with one system fence before the puts.
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        if cutlass.const_expr(self.macro_batch_mode != "off"):
                            self._publish_macro_message(src_slot, message, Int32(gather_groups))
                        cute.arch.atomic_add(workspace.ptr("relay_first.gather_done"), Int32(1), sem="release", scope="gpu")
                    work = self._claim_gather(lane)
                else:
                    work = work + total_workers

    @cute.jit
    def _publish_macro_message(self, slot: Int32, message: Int32, groups: Int32):
        """Lane 0, after warp-sync: join ALL hidden groups before counting a row.

        Acq_rel RMWs carry every producer's stores into the final group's
        release, and then into both the chunk and whole-macro RMW chains.
        The sender's acquire and system fence publish that chain to the NIC.
        """
        workspace = self._device_workspace
        router = self._router
        arrived = cute.arch.atomic_add(
            workspace.tensor("macro.message_groups").iterator
            + slot * Int32(router.max_relay_tokens_per_node) + message,
            Int32(1), sem="acq_rel", scope="gpu")
        if arrived + Int32(1) == groups:
            macro = Int32(0)
            relative = message
            prefix = Int32(0)
            for index in cutlass.range_constexpr(getattr(self, "macro_count", 2)):
                size = workspace.tensor(router.recv_splits_region)[slot, Int32(router.node_experts + 1 + index)]
                if message >= prefix and message < prefix + size:
                    macro = Int32(index)
                    relative = message - prefix
                prefix = prefix + size
            chunk = relative // Int32(64)
            cute.arch.atomic_add(
                workspace.tensor("macro.chunk_ready").iterator
                + (slot * Int32(getattr(self, "macro_count", 2)) + macro) * Int32(getattr(self, "macro_chunks", 128)) + chunk,
                Int32(1), sem="acq_rel", scope="gpu")
            cute.arch.atomic_add(workspace.tensor("macro.ready").iterator
                + slot * Int32(getattr(self, "macro_count", 2)) + macro, Int32(1), sem="acq_rel", scope="gpu")

    @cute.jit
    def _send_macro_partials(self, slot: Int32):
        """One existing GIN sender lane per peer; no cross-peer ready barrier."""
        workspace = self._device_workspace
        router = self._router
        total = workspace.tensor(router.recv_splits_region)[slot, Int32(router.node_experts)]
        begin = Int32(0)
        for macro in cutlass.range_constexpr(getattr(self, "macro_count", 2)):
            count = workspace.tensor(router.recv_splits_region)[slot, Int32(router.node_experts + 1 + macro)]
            sent = Int32(0)
            while sent < count:
                rows = count
                if cutlass.const_expr(self.macro_batch_mode == "whole"):
                    ready = workspace.tensor("macro.ready").iterator + slot * Int32(getattr(self, "macro_count", 2)) + Int32(macro)
                    while cute.arch.load(ready, Int32, sem="acquire", scope="gpu") < count:
                        nanosleep(200)
                else:
                    chunk = sent // Int32(64)
                    chunk_count = (count + Int32(63)) // Int32(64)
                    ready_base = (workspace.tensor("macro.chunk_ready").iterator
                        + (slot * Int32(getattr(self, "macro_count", 2)) + Int32(macro)) * Int32(getattr(self, "macro_chunks", 128)))
                    expected = cutlass.min(Int32(64), count - sent)
                    while cute.arch.load(ready_base + chunk, Int32, sem="acquire", scope="gpu") < expected:
                        nanosleep(200)
                    end_chunk = chunk + Int32(1)
                    consecutive = Boolean(True)
                    for extra in cutlass.range_constexpr(15):
                        candidate = chunk + Int32(extra + 1)
                        if candidate < chunk_count and consecutive:
                            expected_next = cutlass.min(Int32(64), count - candidate * Int32(64))
                            if cute.arch.load(ready_base + candidate, Int32, sem="acquire", scope="gpu") >= expected_next:
                                end_chunk = candidate + Int32(1)
                            else:
                                consecutive = Boolean(False)
                    rows = cutlass.min(count, end_chunk * Int32(64)) - sent
                # The complete local producer chain was acquired above. Publish
                # it system-wide before handing a source range to the NIC.
                cute.arch.fence_acq_rel_sys()
                # Same peer and sender lane: the final put's total credit
                # certifies preceding ranges in this invocation's generation.
                final = begin + sent + rows == total
                self._issue_return_put(slot, begin + sent, rows, final)
                sent = sent + rows
            begin = begin + count

    @cute.jit
    def _claim_gather(self, lane: Int32) -> Int32:
        claim = Int32(0)
        if lane == Int32(0):
            claim = cute.arch.atomic_add(self._device_workspace.ptr("relay_first.gather_claim"),
                                         Int32(1), sem="relaxed", scope="gpu")
        return cute.arch.shuffle_sync(claim, Int32(0))

    @cute.jit
    def _issue_return_put(self, src_slot: Int32, begin: Int32 = Int32(0), rows: Int32 = Int32(-1), final: Boolean = Boolean(True)) -> None:
        if cutlass.const_expr(getattr(self, "relay_implementation", "optimized") == "legacy"):
            self._legacy_issue_return_put(src_slot)
        else:
            self._optimized_issue_return_put(src_slot, begin, rows, final)

    # Retained verbatim from 213c5ef, apart from the method name.
    @cute.jit
    def _legacy_issue_return_put(self, src_slot: Int32) -> None:
        """One coalesced return put: this rank's partials of source slot ``src_slot`` to that node's landing range.

        The GIN handle is rebuilt here from the entry-materialized pointer: a ``Gin`` object must not
        cross a nested JIT boundary (MLIR dominance failure).
        """
        from nccl.core.device import cute as nccl_cute
        from nccl.core.device.cute.gin import Gin

        router = self._router
        workspace = self._device_workspace
        gin = Gin(ptr=self._gin_gpu_ptr)
        coop = nccl_cute.thread()
        source_node, my_slot_at_source = router._remote_slot_geometry_for(src_slot, self._local_rank)
        recv_splits = workspace.tensor(router.recv_splits_region)
        message_count = recv_splits[src_slot, Int32(router.node_experts)]
        if message_count > Int32(0):
            range_layout = cute.make_layout((message_count * Int32(router.combine_row_bytes),), stride=(1,))
            src_range = self._window_tensor(
                router.intra_node_reduce_region, Int64(src_slot) * Int64(router.combine_range_bytes), cutlass.Uint8, range_layout, 16
            )
            dst_range = self._window_tensor(
                router.combine_landing_region, Int64(my_slot_at_source) * Int64(router.combine_range_bytes), cutlass.Uint8, range_layout, 16
            )
            gin.put(
                self._team_rail_value,
                source_node,
                self._gin_window,
                dst_range,
                self._gin_window,
                src_range,
                coop,
                is_signal=True,
                signal_id=Int32(router.combine_arrival_signal_base) + my_slot_at_source,
                signal_op=GIN_SIGNAL_OP_ADD,
                signal_op_arg=Int64(message_count),
                given_release=nccl_cute.ThreadScope.THREAD,
            )

    @cute.jit
    def _optimized_issue_return_put(self, src_slot: Int32, begin: Int32 = Int32(0), rows: Int32 = Int32(-1), final: Boolean = Boolean(True)) -> None:
        """One coalesced return put: this rank's partials of source slot ``src_slot`` to that node's landing range.

        The GIN handle is rebuilt here from the entry-materialized pointer: a ``Gin`` object must not
        cross a nested JIT boundary (MLIR dominance failure).
        """
        from nccl.core.device import cute as nccl_cute
        from nccl.core.device.cute.gin import Gin

        router = self._router
        workspace = self._device_workspace
        gin = Gin(ptr=self._gin_gpu_ptr)
        coop = nccl_cute.thread()
        source_node, my_slot_at_source = router._remote_slot_geometry_for(src_slot, self._local_rank)
        recv_splits = workspace.tensor(router.recv_splits_region)
        message_count = recv_splits[src_slot, Int32(router.node_experts)]
        count = message_count
        if rows >= Int32(0):
            count = rows
        if count > Int32(0):
            range_layout = cute.make_layout((count * Int32(router.combine_row_bytes),), stride=(1,))
            src_range = self._window_tensor(
                router.intra_node_reduce_region, Int64(src_slot) * Int64(router.combine_range_bytes) + Int64(begin) * Int64(router.combine_row_bytes), cutlass.Uint8, range_layout, 16
            )
            dst_range = self._window_tensor(
                router.combine_landing_region, Int64(my_slot_at_source) * Int64(router.combine_range_bytes) + Int64(begin) * Int64(router.combine_row_bytes), cutlass.Uint8, range_layout, 16
            )
            gin.put(
                self._team_rail_value,
                source_node,
                self._gin_window,
                dst_range,
                self._gin_window,
                src_range,
                coop,
                is_signal=final,
                signal_id=Int32(router.combine_arrival_signal_base) + my_slot_at_source,
                signal_op=GIN_SIGNAL_OP_ADD,
                signal_op_arg=Int64(message_count),
                given_release=nccl_cute.ThreadScope.THREAD,
            )

    @cute.jit
    def _return_partials_and_wait(self, lane: Int32) -> None:
        """SM0 relay warp 0: one coalesced return put per source node (lanes), then the origin's credit waits."""
        from nccl.core.device import cute as nccl_cute
        from nccl.core.device.cute.gin import Gin

        router = self._router
        workspace = self._device_workspace
        slots = router.remote_node_count
        gin = Gin(ptr=self._gin_gpu_ptr)
        coop = nccl_cute.thread()
        if cutlass.const_expr(self.macro_batch_mode != "off"):
            if lane < Int32(slots):
                self._send_macro_partials(lane)
            cute.arch.sync_warp()
        # Lane 0 acquires the rendezvous; the warp barrier orders the issuing lanes after it.
        iket.range_push("relay.wait_reduce_done")
        if lane == Int32(0):
            reduce_done = workspace.ptr(router.combine_reduce_done_region)
            target = Int32(self.combine_worker_total)
            if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                reduce_done = workspace.ptr("relay_first.gather_done")
                messages = Int32(0)
                for slot in cutlass.range_constexpr(slots):
                    messages = messages + workspace.tensor(router.recv_splits_region)[Int32(slot), Int32(router.node_experts)]
                # Every worker selects its groups from these same immutable counts.
                target = messages * self._gather_groups_for_messages(messages)
            while cute.arch.load(reduce_done, Int32, sem="acquire", scope="gpu") != target:
                nanosleep(200)
            router.stamp(workspace, 11)
        cute.arch.sync_warp()
        iket.range_pop()
        iket.range_push("relay.return_fence")
        if lane < Int32(slots):
            cute.arch.fence_acq_rel_sys()
        cute.arch.sync_warp()
        iket.range_pop()
        iket.range_push("relay.return_put")
        # One lane per source node; a sequential node-rotated issue order was measured to land no earlier.
        if cutlass.const_expr(self.macro_batch_mode == "off"):
            if lane < Int32(slots):
                self._issue_return_put(lane)
        cute.arch.sync_warp()
        if lane == Int32(0):
            router.stamp(workspace, 12)
        iket.range_pop()
        # Early rail arrive (I8; the legacy internode_rail_arrive), right after the return puts so the
        # signal crosses the fabric while this rank waits for its own partials: every read of this
        # launch's landed rows and payload on this rank and its node peers completed before
        # reduce_done (fc2_done and layout_published chains), so a peer that sees the signal may
        # overwrite this rank's receive ranges in the next launch. The return source needs no later
        # arrival: this rank rewrites staging slot s in launch i+1 only for messages node s sent in
        # launch i+1, which node s issues after its own tail of launch i, i.e. after its origin wait
        # observed this rank's return put of launch i. One lane per remote node issues the
        # generation signal; the tail's _rail_barrier only waits.
        iket.range_push("relay.rail_arrive")
        if lane < Int32(slots):
            self._issue_rail_arrival(lane)
        cute.arch.sync_warp()
        iket.range_pop()
        iket.range_push("relay.origin_wait")
        if lane == Int32(0):
            # Origin wait: every node this rank sent messages to returns exactly that many partials (I5, I8).
            send_count = workspace.tensor(router.send_count_region)
            for remote_slot in cutlass.range_constexpr(slots):
                expected = send_count[Int32(remote_slot), Int32(router.node_experts)]
                signal_id = Int32(router.combine_arrival_signal_base + remote_slot)
                shadow = gin.signal_shadow_pointer(signal=signal_id)
                old_target = cute.arch.atomic_add(shadow, Uint64(expected), sem="relaxed", scope="gpu")
                gin.wait_signal(
                    coop, signal=signal_id, least=Uint64(old_target) + Uint64(expected), bits=64, ord=nccl_cute.MemoryOrder.ACQUIRE
                )
            router.stamp(workspace, 13)
        cute.arch.sync_warp()
        iket.range_pop()

    @cute.jit
    def _issue_rail_arrival(self, dst_slot: Int32) -> None:
        """One lane: this launch's rail-barrier generation signal to the remote node of ``dst_slot``.

        Same two-slot phase derivation as ``_rail_barrier``; the four-state counter is advanced by
        the tail's wait alone, so arrive and wait derive the same slot and delta. The GIN handle is
        rebuilt from the entry-materialized pointer (nested JIT boundary); the lanes issue
        concurrently, hence the GPU-shared handle like the return puts.
        """
        from nccl.core.device import cute as nccl_cute
        from nccl.core.device.cute.gin import Gin

        router = self._router
        gin = Gin(ptr=self._gin_gpu_ptr)
        coop = nccl_cute.thread()
        counter = self._device_workspace.ptr(router.rail_barrier_counter_region)
        status = cute.arch.load(counter, Int32, sem="relaxed", scope="gpu") & Int32(3)
        signal_phase = status & Int32(1)
        signal_delta = Int64(1)
        if (status >> Int32(1)) != Int32(0):
            signal_delta = Int64(-1)
        signal_id = Int32(router.barrier_signal_base) + signal_phase
        peer_node, _ = router._remote_slot_geometry_for(dst_slot, self._local_rank)
        gin.signal(self._team_rail_value, peer_node, True, signal_id, GIN_SIGNAL_OP_ADD, signal_delta, coop)

    @cute.jit
    def _stamp_records_and_fc2_completion(self, lane: Int32) -> None:
        """Diagnostic stamp (phase_stamps only), SM0 relay warp 1: every local expert's relay records
        complete (stamp 16; a few us after the warp's own scan, so its gather items barely move)."""
        if cutlass.const_expr(self._router.phase_stamps):
            router = self._router
            workspace = self._device_workspace
            for local_expert in cutlass.range(self.experts_per_rank, unroll=1):
                router.wait_for_relay_records(workspace, Int32(local_expert))
            if lane == Int32(0):
                router.stamp(workspace, 16)
            cute.arch.sync_warp()

    @cute.jit
    def _stamp_local_fc2_done(self) -> None:
        """Diagnostic stamp (phase_stamps only): every local expert's FC2 tiles published (stamp 17).

        Taken by SM0 epilogue warp 0 lane 0 when it runs out of tiles, where the poll distorts no
        gather work of other warps."""
        if cutlass.const_expr(self._router.phase_stamps):
            router = self._router
            workspace = self._device_workspace
            sizes = router.final_sizes_tensor(workspace)
            fc2_done = workspace.ptr(self.fc2_done_region)
            for local_expert in cutlass.range(self.experts_per_rank, unroll=1):
                size = sizes[local_expert]
                tiles = (size + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
                if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                    tiles = workspace.tensor("relay_first.layout")[local_expert, Int32(1)]
                target = tiles * Int32(self.fc2_done_signals_per_token_tile)
                while cute.arch.load(fc2_done + local_expert, Int32, sem="acquire", scope="sys") < target:
                    nanosleep(200)
            router.stamp(workspace, 17)

    @cute.jit
    def _wait_layout_published(self, lane: Int32) -> None:
        """Warp-level wait until every node peer published its final layout (system fence + arrival)."""
        if lane == Int32(0):
            published = self._device_workspace.ptr(self._router.layout_published_region)
            while cute.arch.load(published, Int32, sem="acquire", scope="sys") != Int32(self.ranks_per_node):
                nanosleep(200)
        cute.arch.sync_warp()

    @cute.jit
    def _relay_header_address(self, src_slot: Int32, message: Int32) -> Int64:
        """Address of the landed header (route words, then weights) of ``message`` of source slot ``src_slot``."""
        router = self._router
        return (
            self._device_workspace.ptr(router.recv_splits_region).toint()
            + Int64(src_slot) * Int64(router.splits_row_pitch_bytes)
            + Int64(router.splits_row_bytes)
            + Int64(message) * Int64(router.relay_header_bytes)
        )

    @cute.jit
    def _scan_relay_routes(self, relay_warp: Int32, lane: Int32) -> None:
        """Every relay warp of every CTA (but SM0 warp 0): push the relay records of this rank's landed messages to their owners.

        Thread ``g`` of the grid-wide scanner space handles messages ``g, g + G, ...`` of every
        source slot that landed at this rank. Each rank scans only its own messages.
        Route words and weights come from the header plane that landed with the Step 3 row,
        so the scan overlaps the payload flight. A route word naming an expert of node-local
        owner ``o`` becomes one record at the next free row of the owner's (expert, slot, this rank)
        bucket: the owner's published ``relay_base`` plus this rank's fill counter of the (owner,
        expert, slot) bucket (rows of a bucket are filled in arrival order, which does not matter for
        correctness: every row is independent and returns to its own source). The record (and score)
        is stored into the owner's final layout over NVLink; then, behind this rank's
        ``payload_landed`` (the owner reads the message bytes from this rank's receive range behind
        the counter alone) and a system fence, the owner's ``relay_written[expert]`` receives one
        release increment per record (I9 chain:
        relay_written -> pull -> tile -> fc2_done -> the owner's FC2 epilogue pushes the row into this
        rank's landing cell (slot, message, k)).
        """
        router = self._router
        workspace = self._device_workspace
        mapper = self._token_comm_args.peer_rank_ptr_mapper
        experts = self.experts_per_rank
        slots = router.remote_node_count
        ranks_per_node = self.ranks_per_node
        node_base = (self._local_rank // Int32(ranks_per_node)) * Int32(ranks_per_node)
        in_node = self._local_rank - node_base
        relay_threads = self.relay_warp_count * 32
        # Scanner space = every relay thread of the grid except SM0 relay warp 0, which waits for the
        # payload credits instead (relay_warp_body); it must not hold back any message's records.
        global_thread = self._linear_cta_idx * Int32(relay_threads) + relay_warp * Int32(32) + lane - Int32(32)
        global_threads = Int32(self.promised_launchable_sm_count * relay_threads - 32)
        recv_splits = workspace.tensor(router.recv_splits_region)
        relay_base_address = workspace.ptr(router.layout_relay_base_region).toint()
        push_fill = workspace.tensor(router.layout_push_fill_region)
        records_address = workspace.ptr(router.final_records_region).toint()
        written_address = workspace.ptr(router.relay_written_region).toint()
        # Flatten (slot, message) so threads can scan messages from different slots
        # in parallel without a serial loop over slots.
        slot_counts = []
        total_messages = Int32(0)
        for slot_index in cutlass.range_constexpr(slots):
            slot_count = recv_splits[Int32(slot_index), Int32(router.node_experts)]
            slot_counts.append(slot_count)
            total_messages = total_messages + slot_count
        work = global_thread
        if global_thread < Int32(0):
            work = total_messages
        while work < total_messages:
            src_slot = Int32(0)
            message = work
            for slot_index in cutlass.range_constexpr(slots):
                if src_slot == Int32(slot_index):
                    if message >= slot_counts[slot_index]:
                        message = message - slot_counts[slot_index]
                        src_slot = src_slot + Int32(1)
            header_address = self._relay_header_address(src_slot, message)
            # Records this thread pushes for the message: released per owner expert after the fence.
            wrote_record = []
            wrote_owner_offset = []
            wrote_expert = []
            for _ in cutlass.range_constexpr(self.topk):
                wrote_record.append(Boolean(False))
                wrote_owner_offset.append(Int64(0))
                wrote_expert.append(Int32(0))
            for topk_slot in cutlass.range_constexpr(self.topk):
                route_word = cute.arch.load(
                    cute.make_ptr(Int32, header_address + Int64(topk_slot * 4), AddressSpace.gmem, assumed_align=4),
                    Int32,
                    sem="relaxed",
                    scope="gpu",
                )
                if route_word != Int32(router.unrouted_route_word):
                    node_expert = route_word & Int32(0xFFFF)
                    owner_in_node = node_expert // Int32(experts)
                    local_expert = node_expert % Int32(experts)
                    owner_offset = mapper.map(Int64(0), node_base + owner_in_node, Int64(0))
                    fill = cute.arch.atomic_add(
                        push_fill.iterator + (owner_in_node * Int32(experts) + local_expert) * Int32(slots) + src_slot,
                        Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                    # The owner's relay_base[(expert, slot, this rank)] from its published layout.
                    base = cute.arch.load(
                        cute.make_ptr(
                            Int32,
                            relay_base_address
                            + owner_offset
                            + Int64((local_expert * Int32(slots) + src_slot) * Int32(ranks_per_node) + in_node) * Int64(4),
                            AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        Int32,
                        sem="relaxed",
                        scope="sys",
                    )
                    row = base + fill
                    if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                        layout_address = workspace.ptr("relay_first.layout").toint() + owner_offset
                        tile_base = cute.arch.load(cute.make_ptr(Int32,
                            layout_address + Int64(local_expert * Int32(3) + Int32(2)) * Int64(4),
                            AddressSpace.gmem, assumed_align=4), Int32, sem="relaxed", scope="sys")
                        pool_base = cute.arch.load(cute.make_ptr(Int32,
                            workspace.ptr(router.layout_pool_base_region).toint() + owner_offset + Int64(local_expert) * Int64(4),
                            AddressSpace.gmem, assumed_align=4), Int32, sem="relaxed", scope="sys")
                        tile_slot = tile_base + (row - pool_base) // Int32(self.tokens_per_fc1_ready_slot)
                        workspace.tensor("relay_first.route_done_ptr")[src_slot, message, Int32(topk_slot)] = (
                            workspace.ptr("relay_first.fc2_ready_mirror").toint() + Int64(owner_in_node) * Int64(self.max_fc1_ready_slot_count * 32 * 4) + Int64(tile_slot) * Int64(32 * 4))
                    stg_b64(
                        records_address + owner_offset + Int64(row) * Int64(TokenSrcMetadata.nbytes),
                        TokenSrcMetadata(
                            src_rank=self._local_rank,
                            src_token=message,
                            src_topk=Int32(router.relay_record_topk_marker + topk_slot)
                            + (src_slot << Int32(router.relay_record_slot_shift)),
                        ).pack(wide_topk=True),
                    )
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        weight = cute.arch.load(
                            cute.make_ptr(
                                cutlass.Float32,
                                header_address + Int64(router.relay_header_weights_offset + topk_slot * 4),
                                AddressSpace.gmem,
                                assumed_align=4,
                            ),
                            cutlass.Float32,
                            sem="relaxed",
                            scope="gpu",
                        )
                        stg_f32(
                            workspace.ptr(router.final_scores_region).toint() + owner_offset + Int64(row) * Int64(4), weight
                        )
                    wrote_record[topk_slot] = Boolean(True)
                    wrote_owner_offset[topk_slot] = owner_offset
                    wrote_expert[topk_slot] = local_expert
            # Fence-based release pattern (PTX: fence, then strong relaxed writes by the same thread):
            # one system fence per writing thread orders its record and score stores into the owners
            # and its local reverse-map stores; the relaxed increments of the owners' per-expert
            # counters are what the owners' acquire loads synchronize with (I9 chain:
            # relay_written -> pull -> tile -> fc2_done).
            if cutlass.const_expr(self.tile_queue_policy == "relay_first"):
                cute.arch.fence_acq_rel_sys()
                mapped = workspace.tensor("relay_first.route_mapped")
                cute.arch.atomic_add(mapped.iterator + src_slot * Int32(router.max_relay_tokens_per_node) + message,
                                     Int32(1), sem="release", scope="gpu")
            wrote_any = Boolean(False)
            for topk_slot in cutlass.range_constexpr(self.topk):
                wrote_any = wrote_any | wrote_record[topk_slot]
            if wrote_any:
                # Publisher-side join: the owner's token_in reads the message bytes from THIS rank's
                # receive range behind relay_written alone, so the increments wait for this rank's
                # payload_landed (SM0's gpu-scope release after the Stage 1 credits). The record
                # stores above already overlapped the payload flight; only the publish is held to
                # max(scan, landing), and the owner polls one counter per expert.
                landed = workspace.ptr(router.payload_landed_region)
                while cute.arch.load(landed, Int32, sem="acquire", scope="gpu") != Int32(1):
                    nanosleep(200)
                cute.arch.fence_acq_rel_sys()
                for topk_slot in cutlass.range_constexpr(self.topk):
                    if wrote_record[topk_slot]:
                        red_add_relaxed_sys_s32(
                            written_address
                            + wrote_owner_offset[topk_slot]
                            + Int64(wrote_expert[topk_slot]) * Int64(router.relay_written_stride * 4),
                            Int32(1),
                        )
            work = work + global_threads


__all__ = ["TokenCommInternodeGin"]
