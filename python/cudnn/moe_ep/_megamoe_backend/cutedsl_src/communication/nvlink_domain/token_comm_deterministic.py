"""Metadata-push routing with a fixed token sequence and fused communication."""

import dataclasses
import os
from typing import Callable, ClassVar, Optional, Tuple, Union

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Boolean, Int32, Int64
from cutlass.utils.blockscaled_layout import tile_atom_to_shape_SF

from ...api import ImplDesc, KernelComponent, OptionalRequirement, ProblemDesc
from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.dsl_helpers import smem_exclusive_prefix
from ...helpers.flag_batch import make_flag_batch_tracker
from ...helpers.iket_compat import iket
from ...helpers.software_sync import NvlinkBarrier
from ...helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    cp_reduce_async_bulk_add_bf16_s2g,
    cp_reduce_async_bulk_add_u32_s2g,
    nanosleep,
    read_clock64,
    red_add_relaxed_sys_s32,
    red_add_release_gpu_s32,
    stg_b64,
    stg_f32,
    tma_load_1d,
)
from ...helpers.smem_workspace import SmemWorkspace
from ...helpers.utils import ceil_div, round_up
from ...quant_def import CombineFormat, QuantKind
from ..token_protocol import TokenSrcMetadata
from .symmetric_buffer import SymmetricBufferDevice
from .bf16_dispatch import issue_chunk, pull_vector_row, quantize_chunk, quantize_fanout_tile, save_row_tile
from .cta_split import CtaSplitMixin
from .token_comm import TokenBackMode, TokenBackScheduleMode, TokenCommArgs, _load_router_registers, _worker_coordinates


_quant_spec = {
    "bf16": (cutlass.BFloat16, None, 0),
    "nvfp4": (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
    "mxfp4": (cutlass.Float4E2M1FN, cutlass.Float8E8M0FNU, 32),
    "mxfp8_e4m3": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
    "mxfp8_e5m2": (cutlass.Float8E5M2, cutlass.Float8E8M0FNU, 32),
    "mxfp4_mxfp8": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
}


@dataclasses.dataclass(frozen=True)
class _ReceiveCapacity:
    raw_route_count: int
    logical_route_count: int
    padded_route_count: int


def _compute_receive_capacity(
    *,
    world_size: int,
    max_tokens_per_rank: int,
    topk: int,
    experts_per_rank: int,
    max_recv_size_per_rank: int,
    padding_block: int,
) -> _ReceiveCapacity:
    raw_route_count = world_size * max_tokens_per_rank * topk
    logical_route_count = min(max_recv_size_per_rank, raw_route_count)
    active_expert_count = min(experts_per_rank, logical_route_count)
    padded_block_count = active_expert_count + (logical_route_count - active_expert_count) // padding_block
    return _ReceiveCapacity(
        raw_route_count=raw_route_count,
        logical_route_count=logical_route_count,
        padded_route_count=padded_block_count * padding_block,
    )


def resolve_receive_limit(problem_desc, *, raw_route_count: int) -> Tuple[int, Optional[int]]:
    """Return ``(max_recv_size_per_rank, data_token_capacity)`` for a problem descriptor.

    Without ``data_token_capacity`` (legacy mode) the logical route limit L is
    required and clamped to the raw route count R, exactly as before. With it
    (physical capacity mode) the receive pool has exactly that many rows, a
    destination overflows only when its padded expert segments do not fit, and
    no logical limit applies, so L normalizes to R. An explicit L is then
    accepted only when it does not cap the routes below R.

    ``data_token_capacity`` is returned as given, so it is ``None`` in legacy
    mode. The pool's row count in either mode is ``worst_case_token_count``.
    """
    data_token_capacity = problem_desc.get("data_token_capacity")
    requested_limit = problem_desc.get("max_recv_size_per_rank")
    if data_token_capacity is None:
        if requested_limit is None:
            raise ValueError("TokenComm requires max_recv_size_per_rank or data_token_capacity.")
        return min(requested_limit, raw_route_count), None
    if requested_limit is not None and min(requested_limit, raw_route_count) != raw_route_count:
        raise ValueError(
            "data_token_capacity replaces the logical receive limit: max_recv_size_per_rank must be omitted "
            f"or cover every raw route ({raw_route_count}), got {requested_limit}."
        )
    return raw_route_count, data_token_capacity


def _physical_padded_route_bound(
    *,
    effective_token_capacity: int,
    token_padding_block: int,
    experts_per_rank: int,
    raw_route_count: int,
    padding_block: int,
) -> int:
    """Upper bound on ``sum_e round_up(n_e, padding_block)`` for retained routes in physical mode.

    Retained expert sizes satisfy ``sum_e round_up(n_e, token_padding_block) <= C``
    and ``sum_e n_e <= R``. ``padding_block`` is the SF padding block or the fc1
    ready-slot size, either a multiple or a divisor of the token padding block.
    """
    tp = token_padding_block
    if padding_block % tp == 0:
        # An expert that occupies j blocks holds more than (j - 1) * padding_block rows, i.e. at least
        # tp * (m * (j - 1) + 1) token-padded rows with m = padding_block // tp. Summing over at most
        # min(E, Q) active experts, Q = C // tp, gives the block count below.
        blocks_per_padding_block = padding_block // tp
        token_blocks = effective_token_capacity // tp
        active_experts = min(experts_per_rank, token_blocks)
        bound = (active_experts + (token_blocks - active_experts) // blocks_per_padding_block) * padding_block
    elif tp % padding_block == 0:
        # A finer padding never needs more rows than the token padding does.
        bound = effective_token_capacity
    else:
        raise ValueError(
            f"padding block {padding_block} and token_padding_block {tp} must divide one another "
            "in the physical capacity mode."
        )
    raw_bound = _compute_receive_capacity(
        world_size=1,
        max_tokens_per_rank=raw_route_count,
        topk=1,
        experts_per_rank=experts_per_rank,
        max_recv_size_per_rank=raw_route_count,
        padding_block=padding_block,
    ).padded_route_count
    return min(bound, raw_bound)


@dataclasses.dataclass(frozen=True)
class _SortedElement:
    flat_topk_index: Int32
    topk_score: Optional[cutlass.Float32]

    def pack(self) -> Union[Int64, Int32]:
        if cutlass.const_expr(self.topk_score is None):
            return self.flat_topk_index
        scratch = cute.make_rmem_tensor((2,), cutlass.Int32)
        scratch[0] = self.flat_topk_index
        cute.recast_tensor(scratch, cutlass.Float32)[1] = self.topk_score
        return cute.recast_tensor(scratch, cutlass.Int64)[0]

    @classmethod
    def from_packed(cls, packed: Union[Int64, Int32]) -> "_SortedElement":
        if cutlass.const_expr(type(packed).width == 32):
            return cls(flat_topk_index=Int32(packed), topk_score=None)
        scratch = cute.make_rmem_tensor((2,), cutlass.Int32)
        cute.recast_tensor(scratch, cutlass.Int64)[0] = packed
        return cls(flat_topk_index=scratch[0], topk_score=cute.recast_tensor(scratch, cutlass.Float32)[1])


@cute.jit
def _copy_atom(dtype, num_bits_per_copy: int):
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=num_bits_per_copy)


@cute.jit
def _mark_alignment(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment), tensor.layout
    )


@cute.jit
def _device_trap() -> None:
    """Terminate the current kernel after its failure state is published."""
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="trap;",
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class _MetadataPushRouter(KernelComponent):
    """Sort and push routing metadata into each destination rank's final pool."""

    router_smem_limit_bytes: ClassVar[int] = 227 * 1024
    router_warps_per_cta: ClassVar[int] = 16
    # Rank dedup with a capped receive capacity (dropped routes stay absent: zero route words). Only a token_in that
    # walks the truncated sizes and sizes its SF / ready regions by ``route_sf_row_bound`` / ``route_ready_slot_bound``
    # (the SM-specialized one) opts in.
    dedup_capped_receive: ClassVar[bool] = False

    sizes_by_rank_region = "nvlink.token_comm.sizes_by_rank"
    sizes_region = "nvlink.token_comm.sizes"
    sizes_ready_region = "nvlink.token_comm.sizes_ready"
    metadata_ready_region = "nvlink.token_comm.metadata_ready"
    sorted_metadata_region = "nvlink.token_comm.sorted_metadata"
    sorted_scores_region = "nvlink.token_comm.sorted_scores"
    pool_expert_base_region = "nvlink.token_comm.pool_expert_base"
    token_src_metadata_region = "nvlink.token_comm.token_src_metadata"
    fc1_topk_scores_region = "nvlink.token_comm.fc1_topk_scores"
    source_expert_base_region = "nvlink.token_comm.source_expert_base"
    push_destination_base_region = "nvlink.token_comm.push_destination_base"
    sorted_metadata_ready_region = "nvlink.token_comm.sorted_metadata_ready"
    # Private continuation: zero means this (source token, topk slot) is absent.
    unique_tokens_region = "nvlink.router.unique_tokens"
    unique_owner_rows_region = "nvlink.router.unique_owner_rows"
    unique_bucket_counts_region = "nvlink.router.unique_bucket_counts"
    unique_bucket_rows = 512
    unique_count_region = "nvlink.router.unique_count"
    input_dedup_routes_region = "nvlink.token_comm.input_dedup_routes"
    push_table_ready_region = "nvlink.token_comm.push_table_ready"
    router_histogram_done_region = "nvlink.token_comm.router_histogram_done"
    router_cta_histograms_region = "nvlink.token_comm.router_cta_histograms"
    source_base_ready_region = "nvlink.token_comm.source_base_ready"

    router_data_histogram_region = "nvlink.token_comm.router_smem.data_histogram"
    router_data_totals_region = "nvlink.token_comm.router_smem.data_totals"
    router_data_prefix_region = "nvlink.token_comm.router_smem.data_prefix"
    router_data_warp_totals_region = "nvlink.token_comm.router_smem.data_warp_totals"
    router_data_sorted_region = "nvlink.token_comm.router_smem.data_sorted"
    router_data_base_region = "nvlink.token_comm.router_smem.data_base"
    router_helper_size_matrix_region = "nvlink.token_comm.router_smem.helper_size_matrix"
    router_helper_totals_region = "nvlink.token_comm.router_smem.helper_totals"
    router_helper_prefix_region = "nvlink.token_comm.router_smem.helper_prefix"
    router_helper_warp_totals_region = "nvlink.token_comm.router_smem.helper_warp_totals"
    router_helper_load_mbarrier_region = "nvlink.token_comm.router_smem.helper_load_mbarrier"

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "world_size": int,
            "expert_count": int,
            "topk": int,
            "max_tokens_per_rank": int,
            # Logical route limit L (legacy mode); optional once data_token_capacity is given.
            "max_recv_size_per_rank": OptionalRequirement(int),
            # Physical receive-pool rows P; selects the physical capacity mode.
            "data_token_capacity": OptionalRequirement(Optional[int]),
            "apply_topk_at_fc1": bool,
            "batch_invariant": OptionalRequirement(bool),
            "quant_kind": OptionalRequirement(Optional[str]),
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {"token_padding_block": int, "promised_launchable_sm_count": int, "drop_on_overflow": bool,
                "input_dedup_mode": OptionalRequirement(str),
                "router_push_stripes": OptionalRequirement(int),
                "router_warp_prefix": OptionalRequirement(bool),
                "interleave_source_ranks": OptionalRequirement(bool),
                "router_use_pdl": OptionalRequirement(bool),
                "router_spin_cycles": OptionalRequirement(int),
                "router_wait_spin_cycles": OptionalRequirement(int),
                "sf_padding_block": OptionalRequirement(int),
                "tokens_per_fc1_ready_slot": OptionalRequirement(int)}

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)
        if impl_desc.get("adaptive_route_experts"):
            raise NotImplementedError("The adaptive route is implemented in token_comm.py's router only.")

        self.world_size = problem_desc["world_size"]
        self.expert_count = problem_desc["expert_count"]
        self.topk = problem_desc["topk"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.max_recv_size_per_rank, self.data_token_capacity = resolve_receive_limit(
            problem_desc, raw_route_count=self.world_size * self.max_tokens_per_rank * self.topk
        )
        self.physical_capacity_mode = self.data_token_capacity is not None
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]
        self.batch_invariant = problem_desc.get("batch_invariant", False)
        self.quant_kind = problem_desc.get("quant_kind")

        self.token_padding_block = impl_desc["token_padding_block"]
        self.promised_launchable_sm_count = impl_desc["promised_launchable_sm_count"]
        self.drop_on_overflow = impl_desc["drop_on_overflow"]
        self.interleave_source_ranks = bool(impl_desc.get("interleave_source_ranks", False))
        self.router_use_pdl = bool(impl_desc.get("router_use_pdl", False))
        self.router_spin_cycles = int(impl_desc.get("router_spin_cycles", 150))
        self.router_wait_spin_cycles = int(impl_desc.get("router_wait_spin_cycles", 1000))

        self.input_dedup_mode = impl_desc.get("input_dedup_mode", "off")
        if self.input_dedup_mode not in ("off", "rank", "unique_list"):
            raise ValueError("input_dedup_mode must be off, rank or unique_list")
        # The retained specialization uses expert-major ownership and publishes
        # readiness only after every local fanout store has completed.
        self.input_dedup_store_mode = "batched" if self.input_dedup_mode != "off" else "serial"
        self.input_dedup_order = "expert" if self.input_dedup_mode != "off" else "token"
        self._validate_router_configuration()
        token_capacity = self.receive_capacity(self.token_padding_block)
        if self.physical_capacity_mode:
            # Overflow, truncation and metadata stores use the largest token-padded row count that
            # fits in P; rows in [C, P) are allocated but never hold a route.
            self.effective_token_capacity = (
                self.data_token_capacity // self.token_padding_block * self.token_padding_block
            )
            if self.effective_token_capacity == 0:
                raise ValueError(
                    f"data_token_capacity must hold at least one token_padding_block "
                    f"({self.token_padding_block} rows), got {self.data_token_capacity}."
                )
            if self.batch_invariant and self.effective_token_capacity < token_capacity.padded_route_count:
                raise ValueError(
                    "batch_invariant requires data_token_capacity to hold the padded raw route count "
                    f"({token_capacity.padded_route_count} rows), got {self.data_token_capacity}."
                )
        if self.input_dedup_mode != "off":
            if not self.apply_topk_at_fc1:
                raise ValueError("Input dedup requires per-route FC1 scores")
            if self.quant_kind is None:
                raise ValueError("Input dedup requires quant_kind")
            self.sf_padding_block = impl_desc["sf_padding_block"]
            self.tokens_per_fc1_ready_slot = impl_desc["tokens_per_fc1_ready_slot"]
            if self.sf_padding_block <= 0 or self.tokens_per_fc1_ready_slot <= 0:
                raise ValueError("Input dedup requires positive SF padding and ready-slot granularity")
            if (self.max_recv_size_per_rank != self.world_size * self.max_tokens_per_rank * self.topk
                    and self.input_dedup_mode != "unique_list" and not self.dedup_capped_receive):
                raise ValueError("Input dedup requires uncapped receive capacity")
            if (self.physical_capacity_mode and self.input_dedup_mode != "unique_list"
                    and self.effective_token_capacity < token_capacity.padded_route_count):
                raise ValueError(
                    "Input dedup cannot truncate routes: data_token_capacity must hold the padded raw route count "
                    f"({token_capacity.padded_route_count} rows), got {self.data_token_capacity}."
                )
            # Route words exist only for rows below the effective capacity (physical_store guards them).
            pool_rows = self.effective_token_capacity if self.physical_capacity_mode else token_capacity.padded_route_count
            self._set_route_word_layout(pool_rows)
        self.raw_route_count = token_capacity.raw_route_count
        self.logical_route_capacity = token_capacity.logical_route_count
        if self.physical_capacity_mode:
            self.worst_case_token_count = self.data_token_capacity
        else:
            self.worst_case_token_count = token_capacity.padded_route_count
            self.effective_token_capacity = self.worst_case_token_count
        self.expert_count_padded = round_up(self.expert_count, 4)
        self.expert_count_with_trash = self.expert_count_padded + 1
        self.router_elements_per_lane, self.router_data_cta_count = self._router_launch_configuration()
        self.router_tokens_per_cta = self.router_elements_per_lane * self.router_warps_per_cta * 32
        self.router_push_stripes = impl_desc.get("router_push_stripes", 1)
        self.router_warp_prefix = impl_desc.get("router_warp_prefix", False)
        if self.router_push_stripes not in (1, 2, 4):
            raise ValueError("router_push_stripes must be 1, 2 or 4")
        self.router_push_cta_count = self._router_push_launch_configuration()
        self.router_grid_cta_count = max(self.router_data_cta_count + 1, self.router_push_cta_count)
        if self.router_grid_cta_count > self.promised_launchable_sm_count:
            raise ValueError(
                "Router grid exceeds promised_launchable_sm_count; all metadata-push CTAs must be concurrently resident."
            )
        self._router_smem_workspace = self._build_router_smem_workspace()

        self._device_workspace = None
        self._peer_rank_ptr_mapper = None
        self._router_local_rank = None
        self._router_thread_idx = None
        self._router_linear_cta_idx = None
        self._router_grid_thread_idx = None
        self._router_warp_idx = None
        self._router_lane_idx = None
        self._overflow_flag = None

    @property
    def activation_is_quantized(self) -> bool:
        return _quant_spec[self.quant_kind][1] is not None

    # ------------------------------------------------------------------------------------------------ route word
    # Route word (rank dedup), one Int64 per (source token, top-k slot), zero = absent:
    #   bits [0, row_bits)                       pool_row + 1
    #   bits [row_bits, row_bits + sf_bits)      SF row - pool_row + sf_bias        (none on a scale-free wire)
    #   bits [row_bits + sf_bits, 64)            ready slot - pool_row // T + ready_bias   (T = tokens per ready slot)
    # Both offsets are per-expert constants bounded by the expert count and the paddings (not by the pool size), so
    # the row field takes every remaining bit and any pool size fits. Equal token / SF paddings give a zero SF offset
    # (no field).
    def _set_route_word_layout(self, padded_route_count: int) -> None:
        e = self.experts_per_rank
        p, s, t = self.token_padding_block, self.sf_padding_block, self.tokens_per_fc1_ready_slot
        # SF row - pool row = sum over earlier experts of pad_S(c) - pad_P(c), each in [-(P - 1), S - 1].
        if not self.activation_is_quantized or p == s:
            self.route_sf_bias, sf_span = 0, 1
        else:
            self.route_sf_bias = (e - 1) * (p - 1)
            sf_span = (e - 1) * (p + s - 2) + 1
        # ready slot - pool_row // T = sum ceil(c / T) - (sum pad_P(c)) // T - {0, 1} over earlier experts:
        # in [-((E - 1)(P - 1) // T) - 2, E].
        self.route_ready_bias = (e - 1) * (p - 1) // t + 2
        ready_span = self.route_ready_bias + e + 1
        self.route_sf_bits = (sf_span - 1).bit_length()
        self.route_ready_bits = ready_span.bit_length()
        self.route_row_bits = 64 - self.route_sf_bits - self.route_ready_bits
        # The kernel's pool-row invariant, not a shape limit: pool rows are Int32 throughout the kernel (token_in, TMA
        # coordinates, ready slots), so pool_row + 1 must be a non-negative Int32 (2**31 pool rows per rank cannot be
        # allocated).
        if padded_route_count >= (1 << 31):
            raise ValueError("Input dedup pool rows are Int32 in the kernel: padded receive capacity must be < 2**31")
        # pool_row + 1 must fit the bits the SF / ready offsets leave (only unequal token / SF paddings with very many
        # experts per rank or a very large SF padding come near).
        if padded_route_count >= (1 << self.route_row_bits):
            raise ValueError(f"Input dedup route word: padded receive capacity must be < 2**{self.route_row_bits} rows")

    @property
    def route_sf_row_bound(self) -> int:
        """SF rows a route can address: every pool row plus the largest SF offset."""
        return self.worst_case_token_count + (self.route_sf_bias and (self.experts_per_rank - 1) * (
            self.sf_padding_block - 1))

    @property
    def route_ready_slot_bound(self) -> int:
        """Ready slots a route can address."""
        return self.worst_case_token_count // self.tokens_per_fc1_ready_slot + self.experts_per_rank + 1

    def route_pack(self, pool_row, sf_row, ready_slot):
        """The route word of a destination (Int32 pool row, SF row, ready slot)."""
        word = Int64(pool_row + Int32(1))
        if cutlass.const_expr(self.route_sf_bits > 0):
            word = word | (Int64(sf_row - pool_row + Int32(self.route_sf_bias)) << Int64(self.route_row_bits))
        ready = ready_slot - pool_row // Int32(self.tokens_per_fc1_ready_slot) + Int32(self.route_ready_bias)
        return word | (Int64(ready) << Int64(self.route_row_bits + self.route_sf_bits))

    def route_row(self, route):
        """``pool_row + 1`` of a route word (0: absent route)."""
        return Int32(route & Int64((1 << self.route_row_bits) - 1))

    def route_sf_row(self, route, pool_row):
        if cutlass.const_expr(self.route_sf_bits == 0):
            return pool_row
        return pool_row + Int32((route >> Int64(self.route_row_bits)) & Int64((1 << self.route_sf_bits) - 1)) - Int32(
            self.route_sf_bias)

    def route_ready_slot(self, route, pool_row):
        t = self.tokens_per_fc1_ready_slot
        if cutlass.const_expr(t & (t - 1) == 0):
            slot = pool_row >> Int32(t.bit_length() - 1)
        else:
            slot = pool_row // Int32(t)
        field = (route >> Int64(self.route_row_bits + self.route_sf_bits)) & Int64((1 << self.route_ready_bits) - 1)
        return slot + Int32(field) - Int32(self.route_ready_bias)

    def _validate_router_configuration(self) -> None:
        if self.physical_capacity_mode:
            if type(self.data_token_capacity) is not int:
                raise TypeError(f"data_token_capacity must be an int, got {type(self.data_token_capacity).__name__}.")
            # Pool rows and route words index rows with Int32.
            if not 0 < self.data_token_capacity < (1 << 31):
                raise ValueError(f"data_token_capacity must be in [1, 2**31 - 1], got {self.data_token_capacity}.")
        if type(self.max_recv_size_per_rank) is not int:
            raise TypeError(f"max_recv_size_per_rank must be an int, got {type(self.max_recv_size_per_rank).__name__}.")
        if type(self.drop_on_overflow) is not bool:
            raise TypeError(f"drop_on_overflow must be a bool, got {type(self.drop_on_overflow).__name__}.")
        positive_fields = (
            "world_size",
            "expert_count",
            "topk",
            "max_tokens_per_rank",
            "max_recv_size_per_rank",
            "token_padding_block",
            "promised_launchable_sm_count",
        )
        for field_name in positive_fields:
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(f"{field_name} must be positive, got {value}.")
        TokenSrcMetadata.validate_routing_capacity(
            world_size=self.world_size, topk=self.topk, max_tokens_per_rank=self.max_tokens_per_rank
        )
        if self.expert_count % self.world_size != 0:
            raise ValueError(
                f"expert_count must be divisible by world_size, got {self.expert_count} and {self.world_size}."
            )
        if self.expert_count > 16384:
            raise NotImplementedError("TokenComm supports at most 16384 global experts.")
        if self.topk > self.expert_count:
            raise ValueError(f"topk must not exceed expert_count, got {self.topk} and {self.expert_count}.")

    @property
    def experts_per_rank(self) -> int:
        return self.expert_count // self.world_size

    def receive_capacity(self, padding_block: int) -> _ReceiveCapacity:
        return _compute_receive_capacity(
            world_size=self.world_size,
            max_tokens_per_rank=self.max_tokens_per_rank,
            topk=self.topk,
            experts_per_rank=self.experts_per_rank,
            max_recv_size_per_rank=self.max_recv_size_per_rank,
            padding_block=padding_block,
        )

    def padded_route_bound(self, padding_block: int) -> int:
        """Most rows of ``padding_block`` granularity that the routes kept for one rank can occupy."""
        if not self.physical_capacity_mode:
            return self.receive_capacity(padding_block).padded_route_count
        return _physical_padded_route_bound(
            effective_token_capacity=self.effective_token_capacity,
            token_padding_block=self.token_padding_block,
            experts_per_rank=self.experts_per_rank,
            raw_route_count=self.world_size * self.max_tokens_per_rank * self.topk,
            padding_block=padding_block,
        )

    def _router_launch_configuration(self) -> Tuple[int, int]:
        def next_power_of_two(value: int) -> int:
            return 1 << (max(value, 1) - 1).bit_length()

        routed_token_capacity = self.max_tokens_per_rank * self.topk
        minimum_cta_capacity = 2048
        maximum_cta_capacity = 16384
        maximum_data_cta_count = 128
        maximum_supported_tokens = maximum_cta_capacity * maximum_data_cta_count
        if routed_token_capacity > maximum_supported_tokens:
            raise NotImplementedError(f"The router supports at most {maximum_supported_tokens} routed tokens per rank.")
        cta_capacity = min(maximum_cta_capacity, next_power_of_two(max(routed_token_capacity, minimum_cta_capacity)))
        elements_per_lane = cta_capacity // (self.router_warps_per_cta * 32)
        data_cta_count = ceil_div(routed_token_capacity, cta_capacity)
        return elements_per_lane, data_cta_count

    def _router_push_launch_configuration(self) -> int:
        return ceil_div(self.expert_count * self.router_push_stripes, self.router_warps_per_cta)

    def _build_router_smem_workspace(self) -> SmemWorkspace:
        workspace = SmemWorkspace()
        workspace.register_mbarrier(self.router_helper_load_mbarrier_region, 1)
        overlay = workspace.create_overlay("nvlink.token_comm.router_smem.role")
        data_lifetime = overlay.add_lifetime("data_cta")
        data_lifetime.register_tensor(
            self.router_data_histogram_region,
            cutlass.Int32,
            (self.expert_count_with_trash, self.router_warps_per_cta + 1),
            stride=(self.router_warps_per_cta + 1, 1),
        )
        data_lifetime.register_tensor(
            self.router_data_totals_region, cutlass.Int32, (self.expert_count_with_trash,), byte_alignment=16
        )
        data_lifetime.register_tensor(
            self.router_data_prefix_region, cutlass.Int32, (self.expert_count_with_trash,), byte_alignment=16
        )
        data_lifetime.register_tensor(self.router_data_warp_totals_region, cutlass.Int32, (self.router_warps_per_cta,))
        data_lifetime.register_tensor(
            self.router_data_sorted_region,
            (cutlass.Int64 if self.apply_topk_at_fc1 else cutlass.Int32),
            (self.router_tokens_per_cta,),
            byte_alignment=16,
        )
        if self.router_data_cta_count > 1:
            data_lifetime.register_tensor(
                self.router_data_base_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
            )

        helper_lifetime = overlay.add_lifetime("helper_cta")
        helper_lifetime.register_tensor(
            self.router_helper_size_matrix_region,
            cutlass.Int32,
            (self.world_size, self.expert_count_padded),
            stride=(self.expert_count_padded, 1),
            byte_alignment=16,
        )
        helper_lifetime.register_tensor(
            self.router_helper_totals_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
        )
        helper_lifetime.register_tensor(
            self.router_helper_prefix_region, cutlass.Int32, (self.expert_count_padded,), byte_alignment=16
        )
        helper_lifetime.register_tensor(
            self.router_helper_warp_totals_region, cutlass.Int32, (self.router_warps_per_cta,), byte_alignment=16
        )
        workspace.finalize(max_bytes=self.router_smem_limit_bytes)
        return workspace

    @property
    def router_smem_workspace(self) -> SmemWorkspace:
        return self._router_smem_workspace

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        """Register router-private state and Router-to-Main outputs."""
        self._register_router_workspace(workspace)

    def _register_router_workspace(self, workspace: DeviceWorkspace) -> None:
        maximum_routed_tokens = self.max_tokens_per_rank * self.topk
        if self.input_dedup_mode != "off":
            workspace.register(
                self.input_dedup_routes_region, cutlass.Int64,
                (self.world_size * maximum_routed_tokens,),
                buffer_space="shared", byte_alignment=128, reset="tail_reset",
            )
        if self.input_dedup_mode == "unique_list":
            # The compact prefix and its length are overwritten. Sparse marks and counts reset after peer drain.
            workspace.register(self.unique_tokens_region, Int32, (self.world_size * self.max_tokens_per_rank,),
                               buffer_space="local", byte_alignment=128)
            workspace.register(self.unique_count_region, Int32, (1,), buffer_space="local")
            workspace.register(self.unique_owner_rows_region, Int32, (self.worst_case_token_count,),
                               buffer_space="local", reset="tail_reset")
            workspace.register(self.unique_bucket_counts_region, Int32,
                               (ceil_div(self.worst_case_token_count, self.unique_bucket_rows),),
                               buffer_space="local", reset="tail_reset")
        workspace.register(
            self.sizes_by_rank_region,
            cutlass.Int32,
            (self.world_size, self.expert_count_padded),
            buffer_space="shared",
            stride=(self.expert_count_padded, 1),
        )
        workspace.register(
            self.sizes_region, cutlass.Int32, (self.expert_count_padded,), buffer_space="shared", reset="tail_reset"
        )
        workspace.register(self.sizes_ready_region, cutlass.Int32, (1,), buffer_space="shared", reset="tail_reset")
        workspace.register(self.metadata_ready_region, cutlass.Int32, (1,), buffer_space="shared", reset="tail_reset")
        workspace.register(self.sorted_metadata_region, cutlass.Int64, (maximum_routed_tokens,), buffer_space="local")
        if self.apply_topk_at_fc1:
            workspace.register(
                self.sorted_scores_region, cutlass.Float32, (maximum_routed_tokens,), buffer_space="local"
            )
        workspace.register(
            self.token_src_metadata_region,
            cutlass.Int64,
            (self.worst_case_token_count,),
            buffer_space="shared",
            byte_alignment=16,
        )
        if self.apply_topk_at_fc1:
            workspace.register(
                self.fc1_topk_scores_region, cutlass.Float32, (self.worst_case_token_count,), buffer_space="shared"
            )
        workspace.register(self.pool_expert_base_region, cutlass.Int32, (self.experts_per_rank,), buffer_space="local")
        workspace.register(
            self.source_expert_base_region, cutlass.Int32, (self.expert_count_padded,), buffer_space="local"
        )
        workspace.register(
            self.push_destination_base_region, cutlass.Int32, (self.expert_count_padded,), buffer_space="local"
        )
        workspace.register(
            self.sorted_metadata_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
        )
        workspace.register(self.push_table_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset")
        if self.router_data_cta_count > 1:
            workspace.register(
                self.router_cta_histograms_region,
                cutlass.Int32,
                (self.router_data_cta_count, self.expert_count_padded),
                buffer_space="local",
                stride=(self.expert_count_padded, 1),
            )
            workspace.register(
                self.router_histogram_done_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
            )
            workspace.register(
                self.source_base_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
            )

    def __extract_mlir_values__(self) -> list:
        return []

    def __new_from_mlir_values__(self, values: list) -> "_MetadataPushRouter":
        if values:
            raise ValueError("_MetadataPushRouter carries no MLIR values.")
        return self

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
        """Launch counting-sort DATA, size-exchange HELPER, and metadata PUSH roles."""
        if cutlass.const_expr(self.apply_topk_at_fc1 and topk_scores is None):
            raise ValueError("apply_topk_at_fc1 requires router topk_scores.")
        if cutlass.const_expr(overflow_flag.iterator.dtype is not cutlass.Int32):
            raise TypeError("overflow_flag must use Int32 elements.")
        if cutlass.const_expr(cute.size(overflow_flag) != 1):
            raise ValueError("overflow_flag must contain exactly one element.")
        peer_rank_ptr_mapper = peer_rank_ptr_mapper_host.make_device_object()
        self._router_kernel(
            topk_indices,
            topk_scores,
            overflow_flag,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper,
            device_workspace,
        ).launch(
            grid=[self.router_grid_cta_count, 1, 1],
            block=[self.router_warps_per_cta * 32, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            **({"use_pdl": True} if self.router_use_pdl else {}),
        )

        if cutlass.const_expr(self.input_dedup_mode == "unique_list"):
            blocks = ceil_div(self.world_size * self.max_tokens_per_rank, 256)
            self._mark_unique_tokens(local_workspace, shared_workspace, device_workspace).launch(
                grid=[blocks, 1, 1], block=[256, 1, 1], stream=stream)

            buckets = ceil_div(self.worst_case_token_count, self.unique_bucket_rows)
            self._compact_unique_tokens(local_workspace, shared_workspace, device_workspace).launch(
                grid=[ceil_div(buckets, 8), 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def _mark_unique_tokens(self, local_workspace: cute.Pointer, shared_workspace: cute.Pointer,
                               device_workspace: DeviceWorkspace):
        """Mark the first retained FC1 pool row for each source token in this receiver."""
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        token = block * Int32(256) + thread
        device_workspace.assign_device_members(local_workspace, shared_workspace)
        self.wait_for_metadata_ready(device_workspace)
        routes = device_workspace.ptr(self.input_dedup_routes_region)
        if token < Int32(self.world_size * self.max_tokens_per_rank):
            first_row = Int32(0x7fffffff)
            for slot in cutlass.range_constexpr(self.topk):
                word = cute.arch.load(routes + token * Int32(self.topk) + Int32(slot), Int64)
                if word != Int64(0):
                    row = self.route_row(word) - Int32(1)
                    first_row = cutlass.min(first_row, row)
            if first_row != Int32(0x7fffffff):
                owners = device_workspace.ptr(self.unique_owner_rows_region)
                cute.arch.store(owners + first_row, token + Int32(1))
                counts = device_workspace.ptr(self.unique_bucket_counts_region)
                cute.arch.atomic_add(counts + first_row // Int32(self.unique_bucket_rows),
                                     Int32(1), sem="relaxed", scope="gpu")
        device_workspace.remove_device_members()

    @cute.kernel
    def _compact_unique_tokens(self, local_workspace: cute.Pointer, shared_workspace: cute.Pointer,
                               device_workspace: DeviceWorkspace):
        """Stable compaction by first FC1 consumer row, independent of CTA arrival order."""
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        bucket = block * Int32(8) + thread // Int32(32)
        lane = thread % Int32(32)
        buckets = cutlass.const_expr(ceil_div(self.worst_case_token_count, self.unique_bucket_rows))
        device_workspace.assign_device_members(local_workspace, shared_workspace)
        if bucket < Int32(buckets):
            counts = device_workspace.ptr(self.unique_bucket_counts_region)
            prefix = Int32(0)
            for earlier in cutlass.range(lane, bucket, 32, unroll=1):
                prefix += cute.arch.load(counts + earlier, Int32)
            offset = Int32(cute.arch.warp_redux_sync(prefix, "add"))
            owners = device_workspace.ptr(self.unique_owner_rows_region)
            output = device_workspace.ptr(self.unique_tokens_region)
            for stripe in cutlass.range_constexpr(self.unique_bucket_rows // 32):
                row = bucket * Int32(self.unique_bucket_rows) + Int32(32 * stripe) + lane
                owner = Int32(0)
                if row < Int32(self.worst_case_token_count):
                    owner = cute.arch.load(owners + row, Int32)
                mask = Int32(cute.arch.vote_ballot_sync(owner != Int32(0)))
                if owner != Int32(0):
                    before = mask & ((Int32(1) << lane) - Int32(1))
                    cute.arch.store(output + offset + Int32(cute.arch.popc(before)), owner - Int32(1))
                offset += Int32(cute.arch.popc(mask))
            if bucket == Int32(buckets - 1) and lane == Int32(0):
                cute.arch.store(device_workspace.ptr(self.unique_count_region), offset)
        device_workspace.remove_device_members()

    @cute.kernel
    def _router_kernel(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        overflow_flag: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        linear_cta_idx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.router_use_pdl):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        block_thread_count = self.router_warps_per_cta * 32
        grid_thread_idx = thread_idx + linear_cta_idx * block_thread_count
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)

        storage_type = self._router_smem_workspace.storage_class()
        smem_allocator = cutlass.utils.SmemAllocator()
        storage = smem_allocator.allocate(storage_type)
        smem_base = storage.buffer.data_ptr()

        device_workspace.assign_device_members(local_workspace, shared_workspace)
        self._device_workspace = device_workspace
        self._peer_rank_ptr_mapper = peer_rank_ptr_mapper
        self._router_local_rank = local_rank
        self._router_thread_idx = thread_idx
        self._router_linear_cta_idx = linear_cta_idx
        self._router_grid_thread_idx = grid_thread_idx
        self._router_warp_idx = warp_idx
        self._router_lane_idx = lane_idx
        self._overflow_flag = overflow_flag

        if cutlass.const_expr(self.router_data_cta_count == 1):
            self._router_single_cta(topk_indices, topk_scores, smem_base)
        else:
            self._router_multiple_ctas(topk_indices, topk_scores, smem_base)
        if linear_cta_idx < Int32(self.router_push_cta_count):
            self._router_push_metadata()

        device_workspace.remove_device_members()
        self._device_workspace = None
        self._peer_rank_ptr_mapper = None
        self._router_local_rank = None
        self._router_thread_idx = None
        self._router_linear_cta_idx = None
        self._router_grid_thread_idx = None
        self._router_warp_idx = None
        self._router_lane_idx = None
        self._overflow_flag = None

    @cute.jit
    def _router_single_cta(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if self._router_linear_cta_idx < Int32(self.router_data_cta_count):
            block_thread_count = self.router_warps_per_cta * 32
            trash_bucket = self.expert_count_padded
            histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
            totals = self._router_smem_workspace.tensor(self.router_data_totals_region, smem_base)
            prefix = self._router_smem_workspace.tensor(self.router_data_prefix_region, smem_base)
            warp_totals = self._router_smem_workspace.tensor(self.router_data_warp_totals_region, smem_base)
            sorted_elements = self._router_smem_workspace.tensor(self.router_data_sorted_region, smem_base)

            histogram_element_count = self.expert_count_with_trash * (self.router_warps_per_cta + 1)
            histogram_flat = cute.make_tensor(histogram.iterator, cute.make_layout((histogram_element_count,)))
            zero_round_count = ceil_div(histogram_element_count, block_thread_count)
            for zero_round in cutlass.range_constexpr(zero_round_count):
                slot = Int32(zero_round * block_thread_count) + self._router_thread_idx
                if slot < Int32(histogram_element_count):
                    histogram_flat[slot] = Int32(0)

            iket.range_push("router.histogram")
            expert_registers, score_registers = self._load_router_inputs(topk_indices, topk_scores)
            cute.arch.sync_threads()
            match_masks = self._build_histogram(expert_registers, histogram)
            self._prefix_warp_histogram(histogram, totals)
            iket.range_pop()

            iket.range_push("router.prefix_and_publish")
            publish_sizes = self._broadcast_sizes_to_peers(
                cute.make_tensor(totals.iterator, cute.make_layout((self.expert_count_padded,)))
            )
            total_valid_routes = smem_exclusive_prefix(
                cute.make_tensor(totals.iterator, cute.make_layout((self.expert_count_padded,))),
                cute.make_tensor(prefix.iterator, cute.make_layout((self.expert_count_padded,))),
                warp_totals,
                block_thread_count,
                self._router_thread_idx,
                self._router_lane_idx,
                self._router_warp_idx,
            )
            if self._router_thread_idx == Int32(0):
                prefix[trash_bucket] = total_valid_routes
            source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
            expert_round_count = ceil_div(self.expert_count_padded, block_thread_count)
            for expert_round in cutlass.range_constexpr(expert_round_count):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    source_expert_base[expert] = prefix[expert]
            cute.arch.sync_threads()
            publish_sizes()
            iket.range_pop()

            iket.range_push("router.sort")
            self._sort_router_elements(
                expert_registers, match_masks, score_registers, sorted_elements, prefix, histogram, topk_indices.dtype
            )
            cute.arch.sync_threads()
            iket.range_pop()
            iket.range_push("router.write_out")
            self._dump_contiguous_router_output(sorted_elements, total_valid_routes)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.sorted_metadata_ready_region), Int32(1), sem="release", scope="gpu"
                )
            iket.range_pop()
        elif self._router_linear_cta_idx == Int32(self.router_data_cta_count):
            self._router_helper_single_cta(smem_base)

    @cute.jit
    def _router_multiple_ctas(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor], smem_base: cute.Pointer
    ) -> None:
        if self._router_linear_cta_idx < Int32(self.router_data_cta_count):
            block_thread_count = self.router_warps_per_cta * 32
            trash_bucket = self.expert_count_padded
            expert_round_count = ceil_div(self.expert_count_padded, block_thread_count)
            histogram = self._router_smem_workspace.tensor(self.router_data_histogram_region, smem_base)
            totals = self._router_smem_workspace.tensor(self.router_data_totals_region, smem_base)
            prefix = self._router_smem_workspace.tensor(self.router_data_prefix_region, smem_base)
            warp_totals = self._router_smem_workspace.tensor(self.router_data_warp_totals_region, smem_base)
            sorted_elements = self._router_smem_workspace.tensor(self.router_data_sorted_region, smem_base)
            dump_base = self._router_smem_workspace.tensor(self.router_data_base_region, smem_base)

            histogram_element_count = self.expert_count_with_trash * (self.router_warps_per_cta + 1)
            histogram_flat = cute.make_tensor(histogram.iterator, cute.make_layout((histogram_element_count,)))
            zero_round_count = ceil_div(histogram_element_count, block_thread_count)
            for zero_round in cutlass.range_constexpr(zero_round_count):
                slot = Int32(zero_round * block_thread_count) + self._router_thread_idx
                if slot < Int32(histogram_element_count):
                    histogram_flat[slot] = Int32(0)

            iket.range_push("router.histogram")
            expert_registers, score_registers = self._load_router_inputs(topk_indices, topk_scores)
            cute.arch.sync_threads()
            match_masks = self._build_histogram(expert_registers, histogram)
            self._prefix_warp_histogram(histogram, totals)
            iket.range_pop()

            iket.range_push("router.reserve_and_prefix")
            cta_histograms = self._device_workspace.tensor(self.router_cta_histograms_region)
            for expert_round in cutlass.range_constexpr(expert_round_count):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    cta_histograms[self._router_linear_cta_idx, expert] = totals[expert]
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.router_histogram_done_region), Int32(1), sem="release", scope="gpu"
                )

            total_valid_routes = smem_exclusive_prefix(
                cute.make_tensor(totals.iterator, cute.make_layout((self.expert_count_padded,))),
                cute.make_tensor(prefix.iterator, cute.make_layout((self.expert_count_padded,))),
                warp_totals,
                block_thread_count,
                self._router_thread_idx,
                self._router_lane_idx,
                self._router_warp_idx,
            )
            if self._router_thread_idx == Int32(0):
                prefix[trash_bucket] = total_valid_routes
            cute.arch.sync_threads()
            iket.range_pop()
            iket.range_push("router.sort")
            self._sort_router_elements(
                expert_registers, match_masks, score_registers, sorted_elements, prefix, histogram, topk_indices.dtype
            )
            cute.arch.sync_threads()
            iket.range_pop()

            iket.range_push("router.wait_source_base")
            source_base_ready = self._device_workspace.ptr(self.source_base_ready_region)
            if self._router_thread_idx == Int32(0):
                while cute.arch.load(source_base_ready, Int32, sem="acquire", scope="gpu") != Int32(1):
                    nanosleep(self.router_spin_cycles)
            cute.arch.sync_threads()
            iket.range_pop()

            iket.range_push("router.write_out")
            source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
            cta_histograms = self._device_workspace.tensor(self.router_cta_histograms_region)
            for expert_round in cutlass.range_constexpr(expert_round_count):
                expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if expert < Int32(self.expert_count_padded):
                    dump_base[expert] = source_expert_base[expert] + cta_histograms[self._router_linear_cta_idx, expert]
            cute.arch.sync_threads()
            self._dump_router_output_by_expert(totals, prefix, dump_base, sorted_elements)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.atomic_add(
                    self._device_workspace.ptr(self.sorted_metadata_ready_region), Int32(1), sem="release", scope="gpu"
                )
            iket.range_pop()
        elif self._router_linear_cta_idx == Int32(self.router_data_cta_count):
            self._router_helper_multiple_ctas(smem_base)

    @cute.jit
    def _router_helper_single_cta(self, smem_base: cute.Pointer) -> None:
        iket.range_push("router.compute_push_tables")
        self._compute_push_tables(smem_base)
        iket.range_pop()

    @cute.jit
    def _router_helper_multiple_ctas(self, smem_base: cute.Pointer) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        totals = self._router_smem_workspace.tensor(self.router_helper_totals_region, smem_base)
        prefix = self._router_smem_workspace.tensor(self.router_helper_prefix_region, smem_base)
        warp_totals = self._router_smem_workspace.tensor(self.router_helper_warp_totals_region, smem_base)
        cta_histograms = self._device_workspace.tensor(self.router_cta_histograms_region)
        source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
        expert_round_count = ceil_div(self.expert_count_padded, block_thread_count)

        histogram_done = self._device_workspace.ptr(self.router_histogram_done_region)
        iket.range_push("router.wait_histogram")
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(histogram_done, Int32, sem="acquire", scope="gpu") != Int32(
                self.router_data_cta_count
            ):
                nanosleep(self.router_spin_cycles)
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("router.broadcast_sizes")
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                running = Int32(0)
                for cta_idx in cutlass.range_constexpr(self.router_data_cta_count):
                    count = cta_histograms[cta_idx, expert]
                    cta_histograms[cta_idx, expert] = running
                    running = running + count
                totals[expert] = running
        cute.arch.sync_threads()

        publish_sizes = self._broadcast_sizes_to_peers(totals)
        smem_exclusive_prefix(
            totals,
            prefix,
            warp_totals,
            block_thread_count,
            self._router_thread_idx,
            self._router_lane_idx,
            self._router_warp_idx,
        )
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                source_expert_base[expert] = prefix[expert]
        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.source_base_ready_region), Int32(1), sem="release", scope="gpu"
            )
        publish_sizes()
        iket.range_pop()

        iket.range_push("router.compute_push_tables")
        self._compute_push_tables(smem_base)
        iket.range_pop()

    @cute.jit
    def _router_push_metadata(self) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        sorted_metadata_ready = self._device_workspace.ptr(self.sorted_metadata_ready_region)
        push_table_ready = self._device_workspace.ptr(self.push_table_ready_region)
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(sorted_metadata_ready, Int32, sem="acquire", scope="gpu") != Int32(
                self.router_data_cta_count
            ):
                nanosleep(self.router_spin_cycles)
            while cute.arch.load(push_table_ready, Int32, sem="acquire", scope="gpu") != Int32(1):
                nanosleep(self.router_spin_cycles)
        cute.arch.sync_threads()

        worker = self._router_linear_cta_idx * Int32(self.router_warps_per_cta) + self._router_warp_idx
        global_expert = worker // Int32(self.router_push_stripes)
        stripe = worker % Int32(self.router_push_stripes)
        if global_expert < Int32(self.expert_count):
            sizes_by_rank = self._device_workspace.tensor(self.sizes_by_rank_region)
            source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
            push_destination_base = self._device_workspace.tensor(self.push_destination_base_region)
            route_count = sizes_by_rank[self._router_local_rank, global_expert]
            source_begin = source_expert_base[global_expert]
            destination_begin = push_destination_base[global_expert]
            destination_rank = global_expert // Int32(self.experts_per_rank)
            if cutlass.const_expr(self.interleave_source_ranks):
                source_counts = [sizes_by_rank[r, global_expert] for r in range(self.world_size)]
            peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
            source_metadata = self._device_workspace.ptr(self.sorted_metadata_region)
            destination_metadata_address = (
                self._device_workspace.ptr(self.token_src_metadata_region).toint() + peer_offset
            )
            if cutlass.const_expr(self.apply_topk_at_fc1):
                source_scores = self._device_workspace.ptr(self.sorted_scores_region)
                destination_scores_address = (
                    self._device_workspace.ptr(self.fc1_topk_scores_region).toint() + peer_offset
                )
            if cutlass.const_expr(self.input_dedup_mode != "off"):
                destination_routes_address = self._device_workspace.ptr(self.input_dedup_routes_region).toint() + peer_offset
                local_expert = global_expert % Int32(self.experts_per_rank)
                global_sizes = self._device_workspace.tensor(self.sizes_region)
                pool_begin = Int32(0)
                sf_begin = Int32(0)
                ready_begin = Int32(0)
                if cutlass.const_expr(self.router_warp_prefix):
                    for batch in cutlass.range_constexpr((self.experts_per_rank + 31) // 32):
                        expert = Int32(32 * batch) + self._router_lane_idx
                        if expert < local_expert:
                            count = global_sizes[destination_rank * Int32(self.experts_per_rank) + expert]
                            pool_begin += ((count + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)) * Int32(self.token_padding_block)
                            if cutlass.const_expr(self.token_padding_block != self.sf_padding_block):
                                sf_begin += ((count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)) * Int32(self.sf_padding_block)
                            ready_begin += (count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
                    for bit in cutlass.range_constexpr(5):
                        pool_begin += Int32(cute.arch.shuffle_sync_bfly(pool_begin, offset=1 << bit))
                        if cutlass.const_expr(self.token_padding_block != self.sf_padding_block):
                            sf_begin += Int32(cute.arch.shuffle_sync_bfly(sf_begin, offset=1 << bit))
                        ready_begin += Int32(cute.arch.shuffle_sync_bfly(ready_begin, offset=1 << bit))
                    if cutlass.const_expr(self.token_padding_block == self.sf_padding_block):
                        sf_begin = pool_begin
                else:
                    for earlier in cutlass.range_constexpr(self.experts_per_rank):
                        if Int32(earlier) < local_expert:
                            count = global_sizes[destination_rank * Int32(self.experts_per_rank) + Int32(earlier)]
                            pool_begin = pool_begin + (
                                (count + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)
                            ) * Int32(self.token_padding_block)
                            sf_begin = sf_begin + (
                                (count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)
                            ) * Int32(self.sf_padding_block)
                            ready_begin = ready_begin + (
                                (count + Int32(self.tokens_per_fc1_ready_slot - 1))
                                // Int32(self.tokens_per_fc1_ready_slot)
                            )
            route_round_count = (route_count + Int32(31)) // Int32(32)
            for route_round in cutlass.range(stripe, route_round_count, self.router_push_stripes, unroll=1):
                route = Int32(route_round) * Int32(32) + self._router_lane_idx
                if route < route_count:
                    source_position = source_begin + route
                    destination_position = destination_begin + route
                    if cutlass.const_expr(self.interleave_source_ranks):
                        # Visit source ranks in order, skipping exhausted ranks.
                        # This is also the canonical row order of fc1_preact:
                        # FWD and BWD must select the same ordering.
                        round_robin_offset = Int32(0)
                        for source_rank in cutlass.range_constexpr(self.world_size):
                            count = source_counts[source_rank]
                            round_robin_offset = round_robin_offset + cutlass.min(route, count)
                            if Int32(source_rank) < Int32(self._router_local_rank) and route < count:
                                round_robin_offset = round_robin_offset + Int32(1)
                        destination_position = destination_begin + round_robin_offset
                    physical_store = Int32(destination_position < Int32(self.effective_token_capacity))
                    metadata = cute.arch.load(source_metadata + source_position, cutlass.Int64)
                    stg_b64(
                        destination_metadata_address + Int64(destination_position) * Int64(TokenSrcMetadata.nbytes),
                        metadata,
                        physical_store,
                    )
                    if cutlass.const_expr(self.input_dedup_mode != "off"):
                        # Decode through the protocol class: the record layout changed (token:u16 | topk:u8 |
                        # rank:u8 | order:u8 | cnt:u8) and a hand-rolled mask here silently indexed the wrong route.
                        decoded = TokenSrcMetadata.unpack(Int64(metadata))
                        source_token = decoded.src_token
                        source_slot = decoded.src_topk
                        route_index = (self._router_local_rank * Int32(self.max_tokens_per_rank) + source_token) * Int32(self.topk) + source_slot
                        token_in_expert = destination_position - pool_begin
                        sf_position = sf_begin + token_in_expert
                        ready_slot = ready_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)
                        # Zero denotes an absent route; the destination row
                        # also gives each source token/receiver a unique owner.
                        # For a capped receiver, any route whose row fits has no clipped
                        # preceding expert: its raw padded start follows their raw
                        # ends. Thus raw and clipped prefixes agree for its SF and
                        # ready slot. The same predicate drops metadata and slots.
                        packed_route = self.route_pack(destination_position, sf_position, ready_slot)
                        stg_b64(destination_routes_address + Int64(route_index) * Int64(8), packed_route, physical_store)
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        score = cute.arch.load(source_scores + source_position, cutlass.Float32)
                        stg_f32(
                            destination_scores_address + Int64(destination_position) * Int64(4), score, physical_store
                        )

        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        # Keep notifier threads behind the leader's system fence.
        cute.arch.sync_threads()
        metadata_ready_address = self._device_workspace.ptr(self.metadata_ready_region).toint()
        rank_round_count = ceil_div(self.world_size, block_thread_count)
        for rank_round in cutlass.range_constexpr(rank_round_count):
            destination_rank = Int32(rank_round * block_thread_count) + self._router_thread_idx
            if destination_rank < Int32(self.world_size):
                red_add_relaxed_sys_s32(
                    self._peer_rank_ptr_mapper.map(metadata_ready_address, destination_rank, Int64(0)), Int32(1)
                )

    @cute.jit
    def _broadcast_sizes_to_peers(self, smem_expert_counts: cute.Tensor) -> Callable[[], None]:
        block_thread_count = self.router_warps_per_cta * 32
        row_bytes = Int32(self.expert_count_padded * 4)
        matrix_address = self._device_workspace.ptr(self.sizes_by_rank_region).toint()
        total_address = self._device_workspace.ptr(self.sizes_region).toint()
        rank_round_count = ceil_div(self.world_size, self.router_warps_per_cta)
        for rank_round in cutlass.range_constexpr(rank_round_count):
            destination_rank = self._router_warp_idx + Int32(rank_round * self.router_warps_per_cta)
            if destination_rank < Int32(self.world_size):
                peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
                destination_row_address = (
                    matrix_address
                    + peer_offset
                    + Int64(Int32(self._router_local_rank) * Int32(self.expert_count_padded)) * Int64(4)
                )
                destination_row = cute.make_ptr(
                    cutlass.Int32, destination_row_address, AddressSpace.gmem, assumed_align=16
                )
                destination_total = cute.make_ptr(
                    cutlass.Int32, total_address + peer_offset, AddressSpace.gmem, assumed_align=16
                )
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(destination_row, smem_expert_counts.iterator, row_bytes)
                    cp_reduce_async_bulk_add_u32_s2g(destination_total, smem_expert_counts.iterator, row_bytes)
                    cute.arch.cp_async_bulk_commit_group()

        def finalize() -> None:
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.sync_threads()
            if self._router_thread_idx == Int32(0):
                cute.arch.fence_acq_rel_sys()
            cute.arch.sync_threads()
            ready_address = self._device_workspace.ptr(self.sizes_ready_region).toint()
            ready_round_count = ceil_div(self.world_size, block_thread_count)
            for ready_round in cutlass.range_constexpr(ready_round_count):
                destination_rank = Int32(ready_round * block_thread_count) + self._router_thread_idx
                if destination_rank < Int32(self.world_size):
                    red_add_relaxed_sys_s32(
                        self._peer_rank_ptr_mapper.map(ready_address, destination_rank, Int64(0)), Int32(1)
                    )

        return finalize

    @cute.jit
    def _compute_push_tables(self, smem_base: cute.Pointer) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        owner_expert_begin = Int32(self._router_local_rank) * Int32(self.experts_per_rank)
        matrix_bytes = self.world_size * self.expert_count_padded * 4

        size_matrix = self._router_smem_workspace.tensor(self.router_helper_size_matrix_region, smem_base)
        padded_totals = self._router_smem_workspace.tensor(self.router_helper_totals_region, smem_base)
        prefix = self._router_smem_workspace.tensor(self.router_helper_prefix_region, smem_base)
        warp_totals = self._router_smem_workspace.tensor(self.router_helper_warp_totals_region, smem_base)
        load_mbarrier = self._router_smem_workspace.ptr(self.router_helper_load_mbarrier_region, smem_base)
        sizes = self._device_workspace.tensor(self.sizes_region)

        if self._router_thread_idx == Int32(0):
            cute.arch.mbarrier_init(load_mbarrier, 1)

        sizes_ready = self._device_workspace.ptr(self.sizes_ready_region)
        iket.range_push("router.wait_sizes_ready")
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(sizes_ready, Int32, sem="acquire", scope="sys") != Int32(self.raw_sizes_ready_target):
                nanosleep(self.router_spin_cycles)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("router.load_sizes_and_prefix")
        if self._router_thread_idx == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(load_mbarrier, Int32(matrix_bytes))
            tma_load_1d(
                size_matrix.iterator,
                self._device_workspace.ptr(self.sizes_by_rank_region),
                load_mbarrier,
                Int32(matrix_bytes),
            )

        padded_expert_rounds = ceil_div(self.expert_count_padded, block_thread_count)
        for expert_round in cutlass.range_constexpr(padded_expert_rounds):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_padded):
                expert_size = sizes[expert]
                padded_totals[expert] = (
                    (expert_size + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)
                ) * Int32(self.token_padding_block)
        cute.arch.sync_threads()
        smem_exclusive_prefix(
            padded_totals,
            prefix,
            warp_totals,
            block_thread_count,
            self._router_thread_idx,
            self._router_lane_idx,
            self._router_warp_idx,
        )
        pool_expert_base = self._device_workspace.tensor(self.pool_expert_base_region)
        local_expert_rounds = ceil_div(self.experts_per_rank, block_thread_count)
        for expert_round in cutlass.range_constexpr(local_expert_rounds):
            local_expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if local_expert < Int32(self.experts_per_rank):
                pool_expert_base[local_expert] = prefix[owner_expert_begin + local_expert] - prefix[owner_expert_begin]

        cute.arch.mbarrier_wait(load_mbarrier, 0)
        iket.range_pop()

        iket.range_push("router.build_push_destinations")
        push_destination_base = self._device_workspace.tensor(self.push_destination_base_region)
        padded_expert_rounds = ceil_div(self.expert_count_padded, block_thread_count)
        for expert_round in cutlass.range_constexpr(padded_expert_rounds):
            global_expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if global_expert < Int32(self.expert_count):
                destination_rank = global_expert // Int32(self.experts_per_rank)
                destination_expert_begin = destination_rank * Int32(self.experts_per_rank)
                destination_pool_base = prefix[global_expert] - prefix[destination_expert_begin]
                source_ring_offset = Int32(0)
                if cutlass.const_expr(not self.interleave_source_ranks):
                    local_ring_position = (
                        Int32(self._router_local_rank) - destination_rank + Int32(self.world_size)
                    ) % Int32(self.world_size)
                    for ring_position in cutlass.range_constexpr(self.world_size):
                        source_rank = (destination_rank + Int32(ring_position)) % Int32(self.world_size)
                        if Int32(ring_position) < local_ring_position:
                            source_ring_offset = source_ring_offset + size_matrix[source_rank, global_expert]
                push_destination_base[global_expert] = destination_pool_base + source_ring_offset
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("router.apply_receive_limit")
        if self._router_thread_idx == Int32(0):
            warp_totals[0] = Int32(0)
            warp_totals[1] = Int32(0)
        cute.arch.sync_threads()

        # sizes[] contains the same pre-truncation, all-source expert totals on
        # every rank once raw_sizes_ready_target has been observed. Compute the
        # group-wide policy bit locally so no post-kernel collective is needed.
        # Slot 0 counts overflowing destinations; slot 1 records this rank's
        # destination bit for local-only truncation.
        rank_round_count = ceil_div(self.world_size, block_thread_count)
        for rank_round in cutlass.range_constexpr(rank_round_count):
            destination_rank = Int32(rank_round * block_thread_count) + self._router_thread_idx
            if destination_rank < Int32(self.world_size):
                destination_expert_begin = destination_rank * Int32(self.experts_per_rank)
                if cutlass.const_expr(self.physical_capacity_mode):
                    # A destination overflows exactly when its token-padded expert segments do not fit
                    # in C; since C and every segment base are padding multiples, that is exactly when
                    # truncation below would drop a route.
                    padded_destination_total = Int32(0)
                    for local_expert in cutlass.range_constexpr(self.experts_per_rank):
                        expert_total = sizes[destination_expert_begin + Int32(local_expert)]
                        padded_destination_total = padded_destination_total + (
                            (expert_total + Int32(self.token_padding_block - 1)) // Int32(self.token_padding_block)
                        ) * Int32(self.token_padding_block)
                    destination_overflow = Int32(
                        padded_destination_total > Int32(self.effective_token_capacity)
                    )
                else:
                    raw_destination_total = Int32(0)
                    for local_expert in cutlass.range_constexpr(self.experts_per_rank):
                        raw_destination_total = (
                            raw_destination_total
                            + sizes[destination_expert_begin + Int32(local_expert)]
                        )
                    destination_overflow = Int32(
                        raw_destination_total > Int32(self.max_recv_size_per_rank)
                    )
                if destination_overflow:
                    cute.arch.atomic_add(
                        warp_totals.iterator,
                        Int32(1),
                        scope="cta",
                    )
                if destination_rank == Int32(self._router_local_rank):
                    warp_totals[1] = destination_overflow
        cute.arch.sync_threads()
        global_did_overflow = Int32(warp_totals[0] > Int32(0))
        local_did_overflow = warp_totals[1]

        if cutlass.const_expr(self.drop_on_overflow):
            local_expert_rounds = ceil_div(self.experts_per_rank, block_thread_count)
            for expert_round in cutlass.range_constexpr(local_expert_rounds):
                local_expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
                if local_expert < Int32(self.experts_per_rank):
                    # Keep every raw row that still lands inside the statically allocated padded pool.
                    raw_size = sizes[owner_expert_begin + local_expert]
                    retained_size = Int32(0)
                    remaining_capacity = Int32(self.effective_token_capacity) - pool_expert_base[local_expert]
                    if remaining_capacity > Int32(0):
                        retained_size = cutlass.min(raw_size, remaining_capacity)
                    if local_did_overflow:
                        sizes[owner_expert_begin + local_expert] = retained_size

        if self._router_thread_idx == Int32(0):
            cute.arch.store(
                self._overflow_flag.iterator,
                global_did_overflow,
                sem="relaxed",
                scope="sys",
            )
        cute.arch.sync_threads()

        if cutlass.const_expr(self.drop_on_overflow):
            self._publish_push_table_and_sizes_ready(sizes_ready)
        else:
            if global_did_overflow:
                if self._router_thread_idx == Int32(0):
                    cute.arch.fence_acq_rel_sys()
                    _device_trap()
            else:
                self._publish_push_table_and_sizes_ready(sizes_ready)
        iket.range_pop()

    @cute.jit
    def _publish_push_table_and_sizes_ready(self, sizes_ready: cute.Pointer) -> None:
        if self._router_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_gpu()
            cute.arch.atomic_add(
                self._device_workspace.ptr(self.push_table_ready_region), Int32(1), sem="relaxed", scope="gpu"
            )
            cute.arch.atomic_add(sizes_ready, Int32(1), sem="relaxed", scope="gpu")

    @cute.jit
    def _load_router_inputs(
        self, topk_indices: cute.Tensor, topk_scores: Optional[cute.Tensor]
    ) -> Tuple[cute.Tensor, Optional[cute.Tensor]]:
        expert_registers, score_registers, actual_token_count = _load_router_registers(self, topk_indices, topk_scores)
        expert_registers_u32 = cute.recast_tensor(expert_registers, cutlass.Uint32)
        for register_idx in cutlass.range_constexpr(cute.size(expert_registers)):
            token_idx, _ = self._router_value_coordinate(register_idx, topk_indices.dtype)
            is_invalid = (expert_registers_u32[register_idx] >= cutlass.Uint32(self.expert_count)) | (
                token_idx >= actual_token_count
            )
            if is_invalid:
                expert_registers[register_idx] = Int32(self.expert_count_padded)
        return expert_registers, score_registers

    @cute.jit
    def _build_histogram(self, expert_registers: cute.Tensor, histogram: cute.Tensor) -> cute.Tensor:
        register_count = cute.size(expert_registers)
        match_masks = cute.make_rmem_tensor((register_count,), cutlass.Int32)
        lane_mask_less_than = (Int32(1) << self._router_lane_idx) - Int32(1)
        for register_idx in cutlass.range_constexpr(register_count):
            expert = expert_registers[register_idx]
            match_mask = Int32(cute.arch.match_sync(0xFFFFFFFF, expert, kind="any"))
            match_masks[register_idx] = match_mask
            histogram_slot = expert * Int32(self.router_warps_per_cta + 1) + self._router_warp_idx
            rank_in_group = Int32(cute.arch.popc(match_mask & lane_mask_less_than))
            if rank_in_group == Int32(0):
                cute.arch.atomic_add(
                    histogram.iterator + histogram_slot, Int32(cute.arch.popc(match_mask)), sem="relaxed", scope="cta"
                )
        cute.arch.sync_threads()
        return match_masks

    @cute.jit
    def _prefix_warp_histogram(self, histogram: cute.Tensor, totals: cute.Tensor) -> None:
        """Turn per-warp counts into fixed warp bases and expert totals."""
        block_thread_count = self.router_warps_per_cta * 32
        expert_round_count = ceil_div(self.expert_count_with_trash, block_thread_count)
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = Int32(expert_round * block_thread_count) + self._router_thread_idx
            if expert < Int32(self.expert_count_with_trash):
                running = Int32(0)
                for warp in cutlass.range_constexpr(self.router_warps_per_cta):
                    count = histogram[expert, warp]
                    histogram[expert, warp] = running
                    running = running + count
                totals[expert] = running
        cute.arch.sync_threads()

    @cute.jit
    def _sort_router_elements(
        self,
        expert_registers: cute.Tensor,
        match_masks: cute.Tensor,
        score_registers: Optional[cute.Tensor],
        sorted_elements: cute.Tensor,
        expert_run_starts: cute.Tensor,
        warp_histogram: cute.Tensor,
        topk_index_type: type,
    ) -> None:
        """Stable CTA-local counting-sort scatter.

        The cursor for an expert is private to one warp.  ``match.any`` gives
        every equal-expert lane a fixed rank, and only that group's first lane
        advances the cursor.  Therefore the output order is a pure function of
        warp id, register round, and lane id rather than atomic arrival order.
        """
        register_count = cute.size(expert_registers)
        lane_mask_less_than = (Int32(1) << self._router_lane_idx) - Int32(1)
        for register_idx in cutlass.range_constexpr(register_count):
            expert = expert_registers[register_idx]
            match_mask = match_masks[register_idx]
            group_size = Int32(cute.arch.popc(match_mask))
            rank_in_group = Int32(cute.arch.popc(match_mask & lane_mask_less_than))
            warp_base = warp_histogram[expert, self._router_warp_idx]
            token_idx, topk_slot = self._router_value_coordinate(register_idx, topk_index_type)
            flat_topk_index = token_idx * Int32(self.topk) + topk_slot
            destination = expert_run_starts[expert] + warp_base + rank_in_group

            # Every lane in an equal-expert group reads the old cursor before
            # its leader advances it for the next register round.
            cute.arch.sync_warp()
            if rank_in_group == Int32(0):
                warp_histogram[expert, self._router_warp_idx] = warp_base + group_size
            if cutlass.const_expr(self.apply_topk_at_fc1):
                sorted_elements[destination] = _SortedElement(flat_topk_index, score_registers[register_idx]).pack()
            else:
                sorted_elements[destination] = _SortedElement(flat_topk_index, None).pack()
            cute.arch.sync_warp()

    @cute.jit
    def _router_value_coordinate(self, register_idx: int, topk_index_type: type) -> Tuple[Int32, Int32]:
        elements_per_vector = 128 // topk_index_type.width
        tile_span = elements_per_vector * self.router_data_cta_count * self.router_warps_per_cta * 32
        flat_index = Int32(
            register_idx // elements_per_vector * tile_span + register_idx % elements_per_vector
        ) + self._router_grid_thread_idx * Int32(elements_per_vector)
        return (flat_index // Int32(self.topk), flat_index % Int32(self.topk))

    @cute.jit
    def _dump_contiguous_router_output(self, sorted_elements: cute.Tensor, total_valid_routes: Int32) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        metadata_address = self._device_workspace.ptr(self.sorted_metadata_region).toint()
        if cutlass.const_expr(self.apply_topk_at_fc1):
            score_address = self._device_workspace.ptr(self.sorted_scores_region).toint()
        dump_round_count = (total_valid_routes + Int32(block_thread_count - 1)) // Int32(block_thread_count)
        for dump_round in cutlass.range(dump_round_count, unroll=4):
            position = Int32(dump_round * block_thread_count) + self._router_thread_idx
            predicate = Int32(position < total_valid_routes)
            element = _SortedElement.from_packed(sorted_elements[position])
            metadata = TokenSrcMetadata(
                src_rank=Int32(self._router_local_rank),
                src_token=(element.flat_topk_index // Int32(self.topk)),
                src_topk=(element.flat_topk_index % Int32(self.topk)),
            )
            stg_b64(metadata_address + Int64(position) * Int64(TokenSrcMetadata.nbytes), metadata.pack(), predicate)
            if cutlass.const_expr(self.apply_topk_at_fc1):
                stg_f32(score_address + Int64(position) * Int64(4), element.topk_score, predicate)

    @cute.jit
    def _dump_router_output_by_expert(
        self,
        expert_totals: cute.Tensor,
        expert_run_starts: cute.Tensor,
        expert_dump_bases: cute.Tensor,
        sorted_elements: cute.Tensor,
    ) -> None:
        metadata_address = self._device_workspace.ptr(self.sorted_metadata_region).toint()
        if cutlass.const_expr(self.apply_topk_at_fc1):
            score_address = self._device_workspace.ptr(self.sorted_scores_region).toint()
        expert_round_count = ceil_div(self.expert_count_padded, self.router_warps_per_cta)
        for expert_round in cutlass.range_constexpr(expert_round_count):
            expert = self._router_warp_idx + Int32(expert_round * self.router_warps_per_cta)
            if expert < Int32(self.expert_count_padded):
                run_begin = expert_run_starts[expert]
                run_length = expert_totals[expert]
                dump_begin = expert_dump_bases[expert]
                route_round_count = (run_length + Int32(31)) // Int32(32)
                for route_round in cutlass.range(route_round_count, unroll=1):
                    route = Int32(route_round) * Int32(32) + self._router_lane_idx
                    predicate = Int32(route < run_length)
                    element = _SortedElement.from_packed(sorted_elements[predicate * (run_begin + route)])
                    output_position = dump_begin + route
                    metadata = TokenSrcMetadata(
                        src_rank=Int32(self._router_local_rank),
                        src_token=(element.flat_topk_index // Int32(self.topk)),
                        src_topk=(element.flat_topk_index % Int32(self.topk)),
                    )
                    stg_b64(
                        metadata_address + Int64(output_position) * Int64(TokenSrcMetadata.nbytes),
                        metadata.pack(),
                        predicate,
                    )
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        stg_f32(score_address + Int64(output_position) * Int64(4), element.topk_score, predicate)

    @cute.jit
    def local_expert_sizes(self, device_workspace: DeviceWorkspace, local_rank: Int32) -> cute.Tensor:
        """Return this rank's contiguous expert-size view."""
        sizes = device_workspace.tensor(self.sizes_region)
        expert_begin = local_rank * Int32(self.experts_per_rank)
        return cute.make_tensor(sizes.iterator + expert_begin, cute.make_layout((self.experts_per_rank,)))

    @property
    def metadata_ready_target(self) -> int:
        return self.router_push_cta_count * self.world_size

    @property
    def raw_sizes_ready_target(self) -> int:
        return self.world_size

    @property
    def published_sizes_ready_target(self) -> int:
        return self.world_size + 1

    @cute.jit
    def sizes_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.sizes_region)

    @cute.jit
    def pool_expert_base_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.pool_expert_base_region)

    @cute.jit
    def token_src_metadata_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        return device_workspace.ptr(self.token_src_metadata_region)

    @cute.jit
    def wait_for_sizes_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: Optional[int] = None) -> None:
        eff_cycles = self.router_wait_spin_cycles if sleep_cycles is None else sleep_cycles
        thread_idx, _, _ = cute.arch.thread_idx()
        lane_idx = thread_idx % Int32(32)
        if lane_idx == Int32(0):
            sizes_ready = device_workspace.ptr(self.sizes_ready_region)
            while cute.arch.load(sizes_ready, Int32, sem="acquire", scope="gpu") != Int32(
                self.published_sizes_ready_target
            ):
                nanosleep(eff_cycles)
        cute.arch.sync_warp()

    @cute.jit
    def wait_for_metadata_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: Optional[int] = None) -> None:
        eff_cycles = self.router_wait_spin_cycles if sleep_cycles is None else sleep_cycles
        thread_idx, _, _ = cute.arch.thread_idx()
        lane_idx = thread_idx % Int32(32)
        if lane_idx == Int32(0):
            metadata_ready = device_workspace.ptr(self.metadata_ready_region)
            while cute.arch.load(metadata_ready, Int32, sem="acquire", scope="sys") != Int32(
                self.metadata_ready_target
            ):
                nanosleep(eff_cycles)
        cute.arch.sync_warp()

    @cute.jit
    def token_src_metadata_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.token_src_metadata_region)

    @cute.jit
    def fc1_topk_scores_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.apply_topk_at_fc1):
            return None
        return device_workspace.tensor(self.fc1_topk_scores_region)


class TokenCommDeterministic(CtaSplitMixin, KernelComponent):
    """Fused communication with a fixed logical token-position sequence."""

    # The router this transport builds (a subclass may extend it).
    router_class: ClassVar[type] = _MetadataPushRouter
    transfer_warp_count: ClassVar[int] = 4
    transfer_thread_count: ClassVar[int] = transfer_warp_count * 32
    standalone_chunk_bytes: ClassVar[int] = 2048
    token_back_chunk_bytes: ClassVar[int] = 0  # Use the base transport's automatic staging size.
    minimum_pacing_window_cycles: ClassVar[int] = 512
    standalone_max_backoff_cycles: ClassVar[int] = 500
    adaptive_minimum_sleep_cycles: ClassVar[int] = 50
    transfer_lifetime_barrier_id: ClassVar[int] = 9
    grid_sync_barrier_id: ClassVar[int] = 10
    standalone_size_barrier_id: ClassVar[int] = 11
    token_in_size_barrier_id: ClassVar[int] = 12

    bf16_source_region = "nvlink.token_comm.bf16_source"
    dedup_quant_scale_region = "nvlink.token_comm.dedup_quant_scale"
    quant_stage_region = "nvlink.token_comm.main_smem.quant_stage"
    fc1_ready_region = "nvlink.token_comm.fc1_ready"
    fc1_prefix_ready_region = "nvlink.token_comm.fc1_prefix_ready"
    fc1_activation_region = "nvlink.token_comm.fc1_activation"
    fc1_activation_sf_region = "nvlink.token_comm.fc1_activation_sf"
    fc2_done_region = "nvlink.token_comm.fc2_done"
    fc2_activation_region = "nvlink.token_comm.fc2_activation"
    fc2_activation_sf_region = "nvlink.token_comm.fc2_activation_sf"
    pre_reduced_activation_region = "nvlink.token_comm.pre_reduced_activation"
    pre_reduced_activation_sf_region = "nvlink.token_comm.pre_reduced_activation_sf"
    token_back_schedule_region = "nvlink.token_comm.token_back_schedule"
    dispatch_warps_done_region = "nvlink.token_comm.dispatch_warps_done"
    operand_trace_region = "nvlink.token_comm.retired_operand_trace"
    pair_stage_trace_region = "nvlink.token_comm.pair_stage_trace"
    receive_trace_region = "nvlink.token_comm.receive_row_trace"

    token_in_mbarrier_region = "nvlink.token_comm.main_smem.token_in_mbarriers"
    token_back_mbarrier_region = "nvlink.token_comm.main_smem.token_back_mbarriers"
    expert_sizes_smem_region = "nvlink.token_comm.main_smem.expert_sizes"
    token_in_activation_smem_region = "nvlink.token_comm.main_smem.token_in_activation"
    token_in_sf_smem_region = "nvlink.token_comm.main_smem.token_in_sf"
    token_back_activation_smem_region = "nvlink.token_comm.main_smem.token_back_activation"
    token_back_sf_smem_region = "nvlink.token_comm.main_smem.token_back_sf"

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "world_size": int,
            "expert_count": int,
            "topk": int,
            "max_tokens_per_rank": int,
            # Logical route limit L (legacy mode); optional once data_token_capacity is given.
            "max_recv_size_per_rank": OptionalRequirement(int),
            # Physical receive-pool rows P; selects the physical capacity mode.
            "data_token_capacity": OptionalRequirement(Optional[int]),
            "hidden_size": int,
            "quant_kind": str,
            "combine_format": CombineFormat,
            "apply_topk_at_fc1": bool,
            "bf16_dispatch": OptionalRequirement(bool),
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "token_padding_block": int,
            "sf_padding_block": int,
            "tokens_per_fc1_ready_slot": int,
            "fc2_done_signals_per_token_tile": int,
            "promised_launchable_sm_count": int,
            # Optional so existing component users keep the four-warp ABI.
            # Embedding kernels must still launch exactly this many transfer
            # warps and include them in their block-wide synchronization.
            "token_in_transfer_warp_count": OptionalRequirement(int),
            "token_in_flag_batch": int,
            "token_in_async_flags": OptionalRequirement(bool),
            "input_dedup_mode": OptionalRequirement(str),
            "router_push_stripes": OptionalRequirement(int),
            "router_warp_prefix": OptionalRequirement(bool),
            "interleave_source_ranks": OptionalRequirement(bool),
            "token_back_mode": Optional[str],            # None: dispatch only
            "token_back_schedule_mode": Optional[str],
            "reduce_topk_in_kernel": bool,
            "drop_on_overflow": bool,
            "token_in_stage_split": OptionalRequirement(bool),
            "token_in_stage_chunks": OptionalRequirement(Optional[int]),
            "external_dispatch_pool": OptionalRequirement(bool),
            "save_dispatch_bf16": OptionalRequirement(bool),
            "dispatch_rows_per_warp": OptionalRequirement(int),
            "dispatch_tile_quant": OptionalRequirement(bool),
            "fc1_prefix_tiles": OptionalRequirement(int),
            "dedup_parallel_scales": OptionalRequirement(bool),
            "packed_row_cvt": OptionalRequirement(bool),
            "dedup_inplace": OptionalRequirement(bool),
            "dedup_defer_writes": OptionalRequirement(bool),
            "dedup_prefetch_next": OptionalRequirement(bool),
            "dedup_save_first": OptionalRequirement(bool),
            "dedup_refill_before_fanout": OptionalRequirement(bool),
            "pair_stage_trace": OptionalRequirement(bool),
            "dedup_single_store": OptionalRequirement(bool),
            "dispatch_register_pull": OptionalRequirement(bool),
            "token_back_chunk_bytes": OptionalRequirement(int),
            "token_back_pacing": OptionalRequirement(bool),
            "token_back_after_dispatch_percent": OptionalRequirement(int),
            "retired_gemm_trace": OptionalRequirement(bool),
            "receive_row_trace": OptionalRequirement(bool),
            "dispatch_quant_chunk_elements": OptionalRequirement(int),
            "dispatch_quant_stages": OptionalRequirement(int),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.world_size = problem_desc["world_size"]
        self.expert_count = problem_desc["expert_count"]
        self.topk = problem_desc["topk"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.max_recv_size_per_rank, self.data_token_capacity = resolve_receive_limit(
            problem_desc, raw_route_count=self.world_size * self.max_tokens_per_rank * self.topk
        )
        self.hidden_size = problem_desc["hidden_size"]
        self.quant_kind = problem_desc["quant_kind"]
        self.combine_format = problem_desc["combine_format"]
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]

        self.token_padding_block = impl_desc["token_padding_block"]
        self.sf_padding_block = impl_desc["sf_padding_block"]
        self.tokens_per_fc1_ready_slot = impl_desc["tokens_per_fc1_ready_slot"]
        self.fc2_done_signals_per_token_tile = impl_desc["fc2_done_signals_per_token_tile"]
        self.promised_launchable_sm_count = impl_desc["promised_launchable_sm_count"]
        self.transfer_warp_count = impl_desc.get(
            "token_in_transfer_warp_count", type(self).transfer_warp_count
        )
        self.transfer_thread_count = self.transfer_warp_count * 32
        self.token_in_flag_batch = impl_desc["token_in_flag_batch"]
        self.token_in_async_flags = impl_desc.get("token_in_async_flags", False)
        self.token_back_mode: TokenBackMode = impl_desc["token_back_mode"]
        self.token_back_schedule_mode: TokenBackScheduleMode = impl_desc["token_back_schedule_mode"]
        self.reduce_topk_in_kernel = impl_desc["reduce_topk_in_kernel"]
        self.drop_on_overflow = impl_desc["drop_on_overflow"]
        self.token_in_stage_split = impl_desc.get("token_in_stage_split", False)
        self._token_in_stage_chunk_count = 2 if self.token_in_stage_split else 1
        self.token_in_stage_chunks = impl_desc.get("token_in_stage_chunks")
        if self.token_in_stage_chunks is not None:
            if isinstance(self.token_in_stage_chunks, bool) or not isinstance(self.token_in_stage_chunks, int):
                raise TypeError(f"token_in_stage_chunks must be a Python int, got {self.token_in_stage_chunks!r}.")
            if not self.token_in_stage_split or self.token_in_stage_chunks < 2:
                raise ValueError("token_in_stage_chunks needs token_in_stage_split and at least two chunks.")
            self._token_in_stage_chunk_count = self.token_in_stage_chunks
        self.external_dispatch_pool = impl_desc.get("external_dispatch_pool", False)

        self._configure_dispatch_quantization(problem_desc, impl_desc)
        chunk_bytes = impl_desc.get("token_back_chunk_bytes", 0)
        if chunk_bytes:
            if (chunk_bytes < 16 or chunk_bytes % 16 or not self.bf16_dispatch
                    or self.token_back_mode not in ("reuse_dispatch_warps", "standalone_warps")
                    or self.combine_format.is_quantized):
                raise ValueError("Chunked BF16 token-back requires a 16-byte multiple and BF16 warp writeback.")
            self.token_back_chunk_bytes = chunk_bytes
        self._validate_configuration()
        self._router = self.router_class(problem_desc, impl_desc)
        self.interleave_source_ranks = self._router.interleave_source_ranks
        self.input_dedup_mode = self._router.input_dedup_mode
        self.input_dedup_store_mode = self._router.input_dedup_store_mode
        self.input_dedup_order = self._router.input_dedup_order
        if self.input_dedup_mode != "off" and self.quant_kind not in ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8", "bf16"):
            raise ValueError("Input dedup requires MXFP8, MXFP4xMXFP8, or BF16")
        self._nvlink_barrier = NvlinkBarrier(world_size=self.world_size, barrier_id=self.grid_sync_barrier_id)
        self._device_workspace = None
        self._token_comm_args = None
        self._local_rank = None
        self._linear_cta_idx = None
        self._transfer_warp_idx = None
        self._lane_idx = None

    def _configure_dispatch_quantization(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self.bf16_dispatch = problem_desc.get("bf16_dispatch", False)
        self.ordered_dispatch = impl_desc.get("input_dedup_mode", "off") == "unique_list"
        self.save_dispatch_bf16 = impl_desc.get("save_dispatch_bf16", False)
        self.dispatch_rows_per_warp = impl_desc.get("dispatch_rows_per_warp", 1)
        self.dispatch_tile_quant = impl_desc.get("dispatch_tile_quant", False)
        self.fc1_prefix_tiles = impl_desc.get("fc1_prefix_tiles", 0)
        self.dedup_parallel_scales = impl_desc.get("dedup_parallel_scales", False)
        self.packed_row_cvt = impl_desc.get("packed_row_cvt", False)
        self.dedup_inplace = impl_desc.get("dedup_inplace", False)
        self.dedup_defer_writes = impl_desc.get("dedup_defer_writes", False)
        self.dedup_prefetch_next = impl_desc.get("dedup_prefetch_next", False)
        self.dedup_save_first = impl_desc.get("dedup_save_first", False)
        self.dedup_refill_before_fanout = impl_desc.get("dedup_refill_before_fanout", False)
        self.pair_stage_trace = impl_desc.get("pair_stage_trace", False)
        self.dedup_single_store = impl_desc.get("dedup_single_store", False)
        if self.dispatch_tile_quant and self.dispatch_rows_per_warp < 4:
            raise ValueError("Tiled row quantization requires a multi-row receive warp.")
        self.dispatch_register_pull = impl_desc.get("dispatch_register_pull", False)
        if self.dispatch_register_pull and (not self.bf16_dispatch or self.hidden_size % 512
                or self.dispatch_rows_per_warp != 1 or impl_desc.get("input_dedup_mode", "off") != "off"):
            raise ValueError("Register BF16 pulls require per-route input and a hidden width divisible by 512.")
        self.token_back_pacing = impl_desc.get("token_back_pacing", True)
        self.token_back_after_dispatch_percent = impl_desc.get("token_back_after_dispatch_percent", 0)
        self.retired_gemm_trace = impl_desc.get("retired_gemm_trace", False)
        self.receive_row_trace = impl_desc.get("receive_row_trace", False)
        if self.receive_row_trace and (not self.bf16_dispatch or self.dispatch_rows_per_warp != 32
                                       or self.token_padding_block % 32):
            raise ValueError("Row trace requires a 32-row BF16 receiver and aligned expert pools.")
        if not 0 <= self.token_back_after_dispatch_percent <= 100 or (
            self.token_back_after_dispatch_percent and self.token_back_mode != "reuse_dispatch_warps"
        ):
            raise ValueError("Dispatch completion gating requires reused dispatch warps and a percentage in [0, 100].")
        self.dispatch_quant_stages = impl_desc.get("dispatch_quant_stages", 2 if self.bf16_dispatch or self.ordered_dispatch else 1)
        chunk = impl_desc.get("dispatch_quant_chunk_elements", 1280)
        self.dispatch_quant_chunk_elements = min(self.hidden_size, chunk)
        if self.dispatch_rows_per_warp not in (1, 4, 8, 16, 32):
            raise ValueError("dispatch_rows_per_warp must be one of 1, 4, 8, 16 or 32")
        if self.dispatch_rows_per_warp > 1 and (
            not self.bf16_dispatch
            or impl_desc.get("input_dedup_mode", "off") != "off"
            or self.tokens_per_fc1_ready_slot % self.dispatch_rows_per_warp
            or self.hidden_size % self.dispatch_quant_chunk_elements
        ):
            raise ValueError("Multi-row pulls require BF16 and whole K/ready tiles.")
        if self.bf16_dispatch or self.ordered_dispatch:
            if self.quant_kind not in ("mxfp8_e4m3", "mxfp8_e5m2"):
                raise ValueError("BF16 wire quantization requires MXFP8 FC1 operands.")
            dedup_mode = impl_desc.get("input_dedup_mode", "off")
            supported_stages = (1, 2, 3, 4, 6, 8) if self.ordered_dispatch else (1, 2)
            if self.ordered_dispatch:
                if (self.dedup_inplace or self.dedup_save_first or self.dedup_single_store) and not self.save_dispatch_bf16:
                    raise ValueError("These receive options require a saved BF16 source pool.")
                if self.topk > 32 and (self.dedup_inplace or self.dedup_single_store):
                    raise ValueError("In-place and single-store fanout require topk <= 32.")
            if (type(self.dispatch_quant_stages) is not int or self.dispatch_quant_stages not in supported_stages
                    or chunk <= 0 or chunk % 128 or self.dispatch_quant_chunk_elements > 4096):
                raise ValueError(f"Dispatch requires stages in {supported_stages} and a positive 128-aligned effective chunk <= 4096.")
            if self.external_dispatch_pool or self.token_in_stage_split or type(self) is not TokenCommDeterministic:
                raise ValueError("BF16 quantizing dispatch requires the deterministic internal MXFP8 pool.")
            if (self.dedup_inplace or self.dedup_parallel_scales or self.dedup_defer_writes) and not self.ordered_dispatch:
                raise ValueError("Batched fanout options require ordered dispatch.")
            if (self.pair_stage_trace or self.dedup_save_first) and not self.ordered_dispatch:
                raise ValueError("Pair stage tracing and early BF16 saves require paired pulls.")
            if self.dedup_refill_before_fanout and not (dedup_mode == "unique_list" and self.dedup_save_first and self.dedup_prefetch_next):
                raise ValueError("Refill before fanout requires ordered unique pulls, early BF16 save and rolling prefetch.")
            if self.dedup_save_first and (self.dedup_single_store or self.dedup_inplace):
                raise ValueError("Early BF16 saves require separate BF16 and encoded fanout buffers.")
            if self.dedup_single_store and (not self.ordered_dispatch or self.hidden_size % 512 or self.dispatch_quant_chunk_elements % 512):
                raise ValueError("Single-route vector stores require paired BF16 pulls with complete K512 stripes.")
            if self.dedup_prefetch_next and not self.ordered_dispatch:
                raise ValueError("Rolling chunk prefetch requires paired BF16 pulls.")
            if self.dedup_inplace and (self.hidden_size % 512 or self.dispatch_quant_chunk_elements % 512):
                raise ValueError("In-place FP8 fanout requires complete K512 stripes.")
            if dedup_mode == "rank":
                raise ValueError("BF16 training rank dispatch requires the ordered unique list.")
        elif self.dispatch_quant_stages != 1 or self.save_dispatch_bf16:
            raise ValueError("Dispatch quantization staging requires BF16 wire input.")

    def _validate_configuration(self) -> None:
        positive_fields = ("hidden_size", "token_padding_block", "sf_padding_block", "tokens_per_fc1_ready_slot")
        for field_name in positive_fields:
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(f"{field_name} must be positive, got {value}.")
        if self.quant_kind not in _quant_spec:
            raise ValueError(f"Unsupported quant_kind {self.quant_kind!r}.")
        if self.token_back_mode not in ("epi_warps", "standalone_warps", "reuse_dispatch_warps", None):
            raise ValueError(f"Unsupported token_back_mode {self.token_back_mode!r}.")
        if self.token_back_enabled and self.token_back_schedule_mode not in ("static", "atomic_counter"):
            raise ValueError(
                f"token_back_schedule_mode must be static or atomic_counter, got {self.token_back_schedule_mode!r}."
            )
        if self.token_in_async_flags and self.token_in_flag_batch != 1:
            raise ValueError("Asynchronous token-in flags require token_in_flag_batch=1.")
        if not 1 <= self.token_in_flag_batch <= 32:
            raise ValueError(f"token_in_flag_batch must be in [1, 32], got {self.token_in_flag_batch}.")
        if (
            isinstance(self.transfer_warp_count, bool)
            or not isinstance(self.transfer_warp_count, int)
            or not 1 <= self.transfer_warp_count <= 32
        ):
            raise ValueError(
                "token_in_transfer_warp_count must be in [1, 32], got "
                f"{self.transfer_warp_count}."
            )
        if self.tokens_per_fc1_ready_slot % self.token_padding_block != 0:
            raise ValueError("tokens_per_fc1_ready_slot must be divisible by token_padding_block.")
        _pad_lo = min(self.sf_padding_block, self.token_padding_block)
        _pad_hi = max(self.sf_padding_block, self.token_padding_block)
        if _pad_hi % _pad_lo != 0:
            raise ValueError("sf_padding_block and token_padding_block must be power-of-two multiples of each other.")
        if self.token_back_enabled and self.fc2_done_signals_per_token_tile <= 0:
            raise ValueError("fc2_done_signals_per_token_tile must be positive when token-back is enabled.")
        if self.reduce_topk_in_kernel and self.combine_format.act_dtype is not cutlass.BFloat16:
            raise ValueError("In-kernel top-k reduction requires BF16 combine data.")
        if self.activation_is_quantized:
            element_block = self.activation_sf_vector_size * 4
            if self.hidden_size % element_block != 0:
                raise ValueError(f"{self.quant_kind} requires hidden_size divisible by {element_block}.")
        else:
            # The 1D bulk copies move whole token rows, so each row must be whole 16-byte lines.
            row_element_block = 128 // int(self.activation_dtype.width)
            if self.hidden_size % row_element_block != 0:
                raise ValueError(f"The BF16 wire requires hidden_size divisible by {row_element_block}.")
        if self.sf_padding_block % 128 != 0:
            raise ValueError("sf_padding_block must be a multiple of 128.")
        if self.token_in_stage_split:
            # Scale-free only: the SF pull and the token-back scale stage both assume one whole-row stage per
            # transfer warp. The token-back data stage follows the split stage (register_smem_regions).
            if self.activation_is_quantized or self.token_back_push_sf:
                raise NotImplementedError(
                    "token_in_stage_split requires the BF16 wire and an unquantized combine format."
                )
            if self.token_in_stage_chunks is None:
                if self.bytes_per_token % (self._token_in_stage_chunk_count * 16) != 0:
                    raise ValueError("token_in_stage_split must cut a token row into whole 16-byte chunks.")
            else:
                if self.bytes_per_token % 16 != 0:
                    raise ValueError("token_in_stage_chunks needs a token row of whole 16-byte lines.")
                if self._token_in_stage_chunk_count * self.token_in_stage_elements < self.hidden_size:
                    raise ValueError("token_in_stage_chunks must cover the whole token row.")

    @property
    def experts_per_rank(self) -> int:
        return self.expert_count // self.world_size

    @property
    def token_in_stage_elements(self) -> int:
        """Activation elements per token-in stage (one chunk of a split token row)."""
        if not self.token_in_stage_split:
            return self.hidden_size
        if self.token_in_stage_chunks is None:
            return self.hidden_size // self._token_in_stage_chunk_count
        line_elements = 128 // int(self.activation_dtype.width)
        chunk_elements = ceil_div(self.hidden_size, self._token_in_stage_chunk_count)
        return ceil_div(chunk_elements, line_elements) * line_elements

    @property
    def activation_is_quantized(self) -> bool:
        return _quant_spec[self.quant_kind][1] is not None

    @property
    def wire_dtype(self) -> type:
        return cutlass.BFloat16 if self.bf16_dispatch else self.activation_dtype

    @property
    def activation_dtype(self) -> type:
        return _quant_spec[self.quant_kind][0]

    @property
    def activation_sf_dtype(self) -> type:
        return _quant_spec[self.quant_kind][1]

    @property
    def activation_sf_vector_size(self) -> int:
        return _quant_spec[self.quant_kind][2]

    @property
    def bytes_per_token(self) -> int:
        return self.hidden_size * int(self.activation_dtype.width) // 8

    @property
    def activation_sf_hidden_padded(self) -> int:
        if not self.activation_is_quantized:
            return 0
        valid_hidden = self.hidden_size // self.activation_sf_vector_size
        elements_per_16_bytes = 128 // int(self.activation_sf_dtype.width)
        return int(round_up(valid_hidden, elements_per_16_bytes))

    @property
    def combine_sf_hidden_padded(self) -> int:
        if not self.combine_format.is_quantized:
            return 0
        valid_hidden = self.hidden_size // self.combine_format.scale_block
        elements_per_16_bytes = 128 // int(self.combine_format.scale_dtype.width)
        return int(round_up(valid_hidden, elements_per_16_bytes))

    @property
    def token_back_push_data(self) -> bool:
        return self.token_back_mode not in ("epi_warps", None)

    @property
    def token_back_push_sf(self) -> bool:
        return self.token_back_mode is not None and self.combine_format.is_quantized

    @property
    def token_back_enabled(self) -> bool:
        return self.token_back_push_data or self.token_back_push_sf

    @property
    def pre_reduced_slots_per_token(self) -> int:
        """Rows of the pre-reduced plane per source token: one per top-k route."""
        return self.topk

    @property
    def input_dedup_route_row_mask(self) -> int:
        """Bits of an input-dedup route record that hold the destination pool row plus one."""
        return (1 << self._router.route_row_bits) - 1

    @property
    def worst_case_token_count(self) -> int:
        return self._router.worst_case_token_count

    @property
    def physical_capacity_mode(self) -> bool:
        """True when the caller sized the pool with ``data_token_capacity``."""
        return self._router.physical_capacity_mode

    @property
    def effective_token_capacity(self) -> int:
        """Pool rows that can hold routes; overflow and truncation are decided against it.

        Equals ``worst_case_token_count`` in legacy mode and ``data_token_capacity``
        rounded down to ``token_padding_block`` in the physical capacity mode.
        """
        return self._router.effective_token_capacity

    @property
    def fc1_pool_token_count(self) -> int:
        """Rows of the dispatch pool: the worst case (subclasses may hold fewer)."""
        return self.worst_case_token_count

    @property
    def fc1_pool_sf_token_count(self) -> int:
        """Scale rows of the dispatch pool: the worst case (subclasses may hold fewer)."""
        return self.worst_case_sf_token_count

    @property
    def worst_case_sf_token_count(self) -> int:
        # The SF pool has to be at least as tall as the data pool: once
        # token_padding_block may exceed sf_padding_block, an expert's data
        # cursor can walk past the SF-capacity-derived row count.
        sf_capacity = self._router.padded_route_bound(self.sf_padding_block)
        return max(sf_capacity, self.worst_case_token_count)

    @property
    def max_fc1_ready_slot_count(self) -> int:
        return self._router.padded_route_bound(self.tokens_per_fc1_ready_slot) // self.tokens_per_fc1_ready_slot

    @property
    def router_smem_workspace(self) -> SmemWorkspace:
        return self._router.router_smem_workspace

    @property
    def expert_count_padded(self) -> int:
        return self._router.expert_count_padded

    @property
    def expert_count_with_trash(self) -> int:
        return self._router.expert_count_with_trash

    @property
    def router_elements_per_lane(self) -> int:
        return self._router.router_elements_per_lane

    @property
    def router_warps_per_cta(self) -> int:
        return self._router.router_warps_per_cta

    @property
    def router_data_cta_count(self) -> int:
        return self._router.router_data_cta_count

    @property
    def router_tokens_per_cta(self) -> int:
        return self._router.router_tokens_per_cta

    @property
    def router_push_cta_count(self) -> int:
        return self._router.router_push_cta_count

    @property
    def router_grid_cta_count(self) -> int:
        return self._router.router_grid_cta_count

    @property
    def metadata_ready_target(self) -> int:
        return self._router.metadata_ready_target

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        self._router.register_device_workspace(workspace)
        self._register_main_workspace(workspace)
        self._nvlink_barrier.register_device_workspace(workspace)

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
        self._router.launch_router(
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

    @cute.jit
    def local_expert_sizes(self, device_workspace: DeviceWorkspace, local_rank: Int32) -> cute.Tensor:
        return self._router.local_expert_sizes(device_workspace, local_rank)

    @property
    def sizes_ready_region(self) -> str:
        """The counter ``wait_for_sizes_ready`` polls until it reaches ``sizes_ready_target``."""
        return self._router.sizes_ready_region

    @property
    def sizes_ready_target(self) -> int:
        return self._router.published_sizes_ready_target

    @cute.jit
    def wait_for_sizes_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: Optional[int] = None) -> None:
        self._router.wait_for_sizes_ready(device_workspace, sleep_cycles)

    @cute.jit
    def token_src_metadata_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return self._router.token_src_metadata_tensor(device_workspace)

    @cute.jit
    def fc1_topk_scores_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        return self._router.fc1_topk_scores_tensor(device_workspace)

    @cute.jit
    def assign_device_members(
        self,
        *,
        device_workspace: DeviceWorkspace,
        token_comm_args: TokenCommArgs,
        local_rank: Int32,
        linear_cta_idx: Int32,
    ) -> None:
        if cutlass.const_expr(self.external_dispatch_pool and token_comm_args.fc1_activation_pool is None):
            raise ValueError("external_dispatch_pool requires TokenCommArgs.fc1_activation_pool.")
        if cutlass.const_expr(not self.external_dispatch_pool and token_comm_args.fc1_activation_pool is not None):
            raise ValueError("TokenCommArgs.fc1_activation_pool is only consumed under external_dispatch_pool.")
        self._device_workspace = device_workspace
        self._token_comm_args = token_comm_args
        self._local_rank = local_rank
        self._linear_cta_idx = linear_cta_idx
        thread_idx, _, _ = cute.arch.thread_idx()
        transfer_thread_idx = thread_idx % Int32(self.transfer_thread_count)
        self._transfer_warp_idx = cute.arch.make_warp_uniform(transfer_thread_idx // Int32(32))
        self._lane_idx = transfer_thread_idx % Int32(32)
        self._nvlink_barrier.assign_device_members(device_workspace, token_comm_args.peer_rank_ptr_mapper)

    def remove_device_members(self) -> None:
        self._nvlink_barrier.remove_device_members()
        self._device_workspace = None
        self._token_comm_args = None
        self._local_rank = None
        self._linear_cta_idx = None
        self._transfer_warp_idx = None
        self._lane_idx = None

    def __extract_mlir_values__(self) -> list:
        return []

    def __new_from_mlir_values__(self, values: list) -> "TokenCommDeterministic":
        if values:
            raise ValueError("TokenCommDeterministic carries no MLIR values.")
        return self

    @property
    def fc2_done_slot_count(self) -> int:
        """Entries of the fc2_done counter region: one per local expert (subclasses may count finer)."""
        return self.experts_per_rank

    def _register_main_workspace(self, workspace: DeviceWorkspace) -> None:
        if self.fc1_prefix_tiles:
            workspace.register(self.fc1_prefix_ready_region, cutlass.Int32,
                               (self.max_fc1_ready_slot_count,), buffer_space="local", reset="tail_reset")
        workspace.register(
            self.fc1_ready_region,
            cutlass.Int32,
            (self.max_fc1_ready_slot_count,),
            buffer_space="local",
            reset="tail_reset",
        )
        if not self.external_dispatch_pool:
            activation_element_count = self.fc1_pool_token_count * self.hidden_size
            workspace.register(
                self.fc1_activation_region,
                self.activation_dtype,
                (activation_element_count,),
                buffer_space="local",
                byte_alignment=128,
            )
        if self.save_dispatch_bf16:
            workspace.register(
                self.bf16_source_region, cutlass.BFloat16, (self.worst_case_token_count, self.hidden_size),
                buffer_space="local", mem_order=(1, 0), byte_alignment=128,
            )
        if self.activation_is_quantized:
            activation_sf_element_count = self.fc1_pool_sf_token_count * self.activation_sf_hidden_padded
            workspace.register(
                self.fc1_activation_sf_region,
                self.activation_sf_dtype,
                (activation_sf_element_count,),
                buffer_space="local",
                byte_alignment=128,
            )
        if self.token_back_enabled:
            workspace.register(
                self.fc2_done_region, cutlass.Int32, (self.fc2_done_slot_count,), buffer_space="local", reset="tail_reset"
            )
        if self.token_back_push_data:
            fc2_element_count = self.worst_case_token_count * self.hidden_size
            workspace.register(
                self.fc2_activation_region,
                self.combine_format.act_dtype,
                (fc2_element_count,),
                buffer_space="local",
                byte_alignment=128,
            )
        if self.token_back_push_sf:
            fc2_sf_element_count = self.worst_case_token_count * self.combine_sf_hidden_padded
            workspace.register(
                self.fc2_activation_sf_region,
                self.combine_format.scale_dtype,
                (fc2_sf_element_count,),
                buffer_space="local",
                byte_alignment=128,
            )
        if self.token_back_enabled and self.token_back_schedule_mode == "atomic_counter":
            workspace.register(
                self.token_back_schedule_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
            )
        if self.token_back_after_dispatch_percent:
            workspace.register(self.dispatch_warps_done_region, cutlass.Int32, (1,),
                               buffer_space="local", reset="tail_reset")
        if self.retired_gemm_trace:
            workspace.register(self.operand_trace_region, cutlass.Int64,
                               (self.promised_launchable_sm_count, 5, 128), buffer_space="local", mem_order=(2, 1, 0))
        if self.pair_stage_trace:
            # Eight sampled warps, 64 windows of two consecutive batches per warp.
            workspace.register(self.pair_stage_trace_region, cutlass.Int64,
                               (1024 * self.dispatch_quant_stages, ceil_div(self.hidden_size, self.dispatch_quant_chunk_elements), 8),
                               buffer_space="local", mem_order=(2, 1, 0))
        if self.receive_row_trace:
            workspace.register(self.receive_trace_region, cutlass.Int64,
                               (ceil_div(self.worst_case_token_count, 32), 8), buffer_space="local", mem_order=(1, 0))
        if not self.reduce_topk_in_kernel and self.token_back_mode is not None:
            workspace.register(
                self.pre_reduced_activation_region,
                self.combine_format.act_dtype,
                (self.max_tokens_per_rank, self.pre_reduced_slots_per_token, self.hidden_size),
                buffer_space="shared",
                mem_order=(2, 1, 0),
                byte_alignment=128,
            )
            if self.combine_format.is_quantized:
                workspace.register(
                    self.pre_reduced_activation_sf_region,
                    self.combine_format.scale_dtype,
                    (self.max_tokens_per_rank, self.pre_reduced_slots_per_token, self.combine_sf_hidden_padded),
                    buffer_space="shared",
                    mem_order=(2, 1, 0),
                    byte_alignment=128,
                )

    def register_smem_regions(self, workspace: SmemWorkspace, *, token_in: bool = True, worker_warps: int = 0) -> None:
        warp_count = worker_warps or self.transfer_warp_count
        stage_input = token_in and not self.dispatch_register_pull
        if stage_input:
            workspace.register_mbarrier(self.token_in_mbarrier_region, warp_count * self.dispatch_quant_stages)
        if token_in or self.token_back_enabled:
            workspace.register_tensor(
                self.expert_sizes_smem_region, cutlass.Int32, (self.experts_per_rank,), byte_alignment=16
            )
        if self.token_back_enabled:
            workspace.register_mbarrier(self.token_back_mbarrier_region, warp_count)
        if stage_input or (self.token_back_enabled and self.token_back_mode != "standalone_warps"):
            transfer_overlay = workspace.create_overlay("nvlink.token_comm.main_smem.transfer")
        if stage_input:
            self._register_token_in_staging(transfer_overlay.add_lifetime("token_in"), worker_warps)

        if not self.token_back_enabled:
            return

        if self.token_back_mode == "standalone_warps":
            token_back_lifetime = workspace.create_overlay(
                "nvlink.token_comm.main_smem.standalone_token_back"
            ).add_lifetime("token_back")
        else:
            token_back_lifetime = transfer_overlay.add_lifetime("token_back")

        if self.token_back_mode == "standalone_warps":
            available_bytes_per_warp = self.standalone_chunk_bytes
        else:
            activation_bytes = self.token_in_stage_elements * int(self.activation_dtype.width) // 8
            sf_bytes = (
                self.activation_sf_hidden_padded * int(self.activation_sf_dtype.width) // 8
                if self.activation_is_quantized
                else 0
            )
            available_bytes_per_warp = activation_bytes + sf_bytes

        if self.token_back_push_data:
            bytes_per_output_token = self.hidden_size * int(self.combine_format.act_dtype.width) // 8
            if self.token_back_chunk_bytes:
                chunk_bytes = min(self.token_back_chunk_bytes, bytes_per_output_token)
            elif self.token_back_mode == "standalone_warps":
                chunk_bytes = self.standalone_chunk_bytes
            elif available_bytes_per_warp < bytes_per_output_token:
                chunk_bytes = activation_bytes
            else:
                chunk_bytes = bytes_per_output_token
            if not self.token_back_chunk_bytes and self.token_back_mode != "standalone_warps" and bytes_per_output_token % chunk_bytes != 0:
                raise ValueError("Token-back data chunk bytes must divide one row.")
            chunk_elements = chunk_bytes * 8 // int(self.combine_format.act_dtype.width)
            token_back_lifetime.register_tensor(
                self.token_back_activation_smem_region,
                self.combine_format.act_dtype,
                (warp_count, chunk_elements),
                byte_alignment=16,
            )
        if self.token_back_push_sf:
            sf_row_bytes = self.combine_sf_hidden_padded * int(self.combine_format.scale_dtype.width) // 8
            if sf_row_bytes > available_bytes_per_warp:
                raise ValueError("Token-back scale row exceeds its per-warp stage.")
            token_back_lifetime.register_tensor(
                self.token_back_sf_smem_region,
                self.combine_format.scale_dtype,
                (warp_count, (self.combine_format.scale_block, self.combine_sf_hidden_padded)),
                stride=(self.combine_sf_hidden_padded, (0, 1)),
                byte_alignment=16,
            )

    def _register_token_in_staging(self, token_in_lifetime, worker_warps: int = 0) -> None:
        warp_count = worker_warps or self.transfer_warp_count
        token_in_lifetime.register_tensor(
            self.token_in_activation_smem_region,
            self.wire_dtype,
            (warp_count, self.dispatch_rows_per_warp * self.dispatch_quant_stages * self.dispatch_quant_chunk_elements
             if self.bf16_dispatch or self.ordered_dispatch else self.token_in_stage_elements),
            byte_alignment=16,
        )
        if self.ordered_dispatch or (self.bf16_dispatch and self.dispatch_rows_per_warp == 1
                                  and self.dispatch_quant_stages == 1):
            if self.bf16_dispatch and not self.dedup_inplace:
                token_in_lifetime.register_tensor(
                    self.quant_stage_region, self.activation_dtype, (warp_count, self.dispatch_quant_chunk_elements),
                    byte_alignment=16,
                )
            if self.input_dedup_mode != "off":
                token_in_lifetime.register_tensor(
                    self.dedup_quant_scale_region, cutlass.Int32,
                    (warp_count, self.dispatch_quant_chunk_elements // 128),
                    byte_alignment=16,
                )
        if self.activation_is_quantized and not (self.bf16_dispatch or self.ordered_dispatch):
            token_in_lifetime.register_tensor(
                self.token_in_sf_smem_region,
                self.activation_sf_dtype,
                (warp_count, (self.activation_sf_vector_size, self.activation_sf_hidden_padded)),
                stride=(self.activation_sf_hidden_padded, (0, 1)),
                byte_alignment=16,
            )

    def configure_separate_dispatch(self, clusters: int, *, overlap: bool = False) -> None:
        if type(clusters) is not int or clusters < 0 or clusters > self.promised_launchable_sm_count:
            raise ValueError("dispatch_clusters must be between zero and the resident CTA count")
        if clusters and (not self.bf16_dispatch or self.token_back_mode not in ("epi_warps", None)
                         or self.token_back_enabled):
            raise ValueError("Separate dispatch requires BF16 wire and epilogue or deferred token-back")
        if overlap and not clusters:
            raise ValueError("Dispatch overlap requires a separate dispatch launch")
        self.dispatch_clusters = clusters
        self.dispatch_overlap = overlap
        if clusters:
            workspace = SmemWorkspace()
            self.register_dispatch_smem_regions(workspace)
            workspace.finalize()
            self.dispatch_smem_ws = workspace
            self.dispatch_smem_storage = workspace.storage_class()

    def register_dispatch_smem_regions(self, workspace: SmemWorkspace, worker_warps: int = 0) -> None:
        workspace.register_tensor(
            self.expert_sizes_smem_region, cutlass.Int32, (self.experts_per_rank,), byte_alignment=16
        )
        if self.dispatch_register_pull:
            return
        overlay = workspace.create_overlay("nvlink.token_comm.main_smem.transfer")
        warp_count = worker_warps or self.transfer_warp_count
        workspace.register_mbarrier(self.token_in_mbarrier_region, warp_count * self.dispatch_quant_stages)
        self._register_token_in_staging(overlay.add_lifetime("token_in"), worker_warps)

    @cute.jit
    def launch_separate_dispatch(self, activation, peer_mapper, rank, local_workspace, shared_workspace,
                                 device_workspace, stream):
        # A standalone 1-CTA cluster writes the same ready flags as the fused receiver.
        self._separate_dispatch_kernel(
            activation, peer_mapper, rank, local_workspace, shared_workspace, device_workspace
        ).launch(grid=[self.dispatch_clusters, 1, 1], block=[self.transfer_thread_count, 1, 1], stream=stream)

    @cute.kernel
    def _separate_dispatch_kernel(self, activation: cute.Tensor, peer_mapper: SymmetricBufferDevice, rank: Int32,
                                  local_workspace: cute.Pointer, shared_workspace: cute.Pointer,
                                  device_workspace: DeviceWorkspace):
        cta, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.dispatch_overlap):
            # The dependent grid is eligible after every receiver CTA is resident.
            cute.arch.griddepcontrol_launch_dependents()
        storage = cutlass.utils.SmemAllocator().allocate(self.dispatch_smem_storage)
        device_workspace.assign_device_members(local_workspace, shared_workspace)
        self.assign_device_members(
            device_workspace=device_workspace,
            token_comm_args=TokenCommArgs(activation, None, activation, None, peer_mapper),
            local_rank=rank, linear_cta_idx=cta,
        )
        self.token_in(self.dispatch_smem_ws, storage.buffer.data_ptr(), worker_ctas=self.dispatch_clusters)
        self.remove_device_members()
        device_workspace.remove_device_members()

    @cute.jit
    def fc1_ready_counter_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        return device_workspace.ptr(self.fc1_ready_region)

    @property
    def dispatch_pool_shape(self) -> Tuple[int, int]:
        """Row-major ``(pool_capacity, hidden)`` geometry of the dispatch pool, workspace-owned or external."""
        return (self.fc1_pool_token_count, self.hidden_size)

    @cute.jit
    def fc1_activation_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        if cutlass.const_expr(self.external_dispatch_pool):
            raise ValueError("The dispatch pool is caller-owned under external_dispatch_pool; use the passed tensor.")
        return cute.make_tensor(
            device_workspace.ptr(self.fc1_activation_region),
            cute.make_layout(self.dispatch_pool_shape, stride=(self.hidden_size, 1)),
        )

    @cute.jit
    def fc1_activation_sf_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.activation_is_quantized):
            return None
        layout = tile_atom_to_shape_SF(
            (self.fc1_pool_sf_token_count, self.hidden_size, 1), self.activation_sf_vector_size
        )
        return cute.make_tensor(device_workspace.ptr(self.fc1_activation_sf_region), cute.select(layout, mode=[0, 1]))

    @cute.jit
    def fc2_done_counter_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.token_back_enabled):
            return None
        return device_workspace.tensor(self.fc2_done_region)

    @cute.jit
    def fc2_activation_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.token_back_push_data):
            return None
        return cute.make_tensor(
            device_workspace.ptr(self.fc2_activation_region),
            cute.make_layout(
                (self.worst_case_token_count, 1, self.hidden_size), stride=(self.hidden_size, self.hidden_size, 1)
            ),
        )

    @cute.jit
    def fc2_activation_sf_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.token_back_push_sf):
            return None
        return cute.make_tensor(
            device_workspace.ptr(self.fc2_activation_sf_region),
            cute.make_layout(
                (
                    self.worst_case_token_count,
                    1,
                    (self.combine_format.scale_block, self.hidden_size // self.combine_format.scale_block),
                ),
                stride=(self.combine_sf_hidden_padded, self.combine_sf_hidden_padded, (0, 1)),
            ),
        )

    @cute.jit
    def pre_reduced_activation_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        """Return the source-domain combine plane when top-k reduction is separate."""
        if cutlass.const_expr(self.reduce_topk_in_kernel or self.token_back_mode is None):
            return None
        return device_workspace.tensor(self.pre_reduced_activation_region)

    @cute.jit
    def pre_reduced_activation_sf_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        """Return the source-domain combine scale plane when one is required."""
        if cutlass.const_expr(self.reduce_topk_in_kernel or not self.combine_format.is_quantized
                              or self.token_back_mode is None):
            return None
        return device_workspace.tensor(self.pre_reduced_activation_sf_region)

    @cute.jit
    def _load_input_dedup_route_batch(
        self, routes: cute.Pointer, source_global_token: Int32, route_batch: Int32,
    ) -> Int64:
        """Keep one route per lane; predicate the final partial batch."""
        route_slot = route_batch * Int32(32) + self._lane_idx
        record = Int64(0)
        if route_slot < Int32(self.topk):
            record = cute.arch.load(
                routes + source_global_token * Int32(self.topk) + route_slot, Int64
            )
        return record

    def _on_input_dedup_owner(
        self, metadata_pointer: cute.Pointer, source_rank: Int32, source_token: Int32, route_row: Int32
    ) -> None:
        """Hook run by the warp that owns a source token, before it pulls the token; ``route_row`` is each lane's
        route of the token (pool row plus one, zero for none). Nothing here."""
        pass

    @cute.jit
    def _fanout_quantized_lane(self, record, stage, quant_stage, quant_scales, destination, sf, start,
                          elements: cutlass.Constexpr):
        row = self._router.route_row(record) - Int32(1)
        sf_row = self._router.route_sf_row(record, row)
        if record != Int64(0):
            offset = Int64(row) * Int64(self.hidden_size) + Int64(start)
            cp_async_bulk_s2g(destination + offset, quant_stage.iterator, Int32(elements))
            if cutlass.const_expr(self.save_dispatch_bf16 and not self.dedup_inplace and not self.dedup_save_first):
                cp_async_bulk_s2g(self._device_workspace.ptr(self.bf16_source_region) + offset,
                                  stage, Int32(2 * elements))
            if cutlass.const_expr(not self.dedup_parallel_scales):
                sf_start = cute.domain_offset((Int64(sf_row), Int32(start)), sf).iterator
                sf_words = cute.recast_ptr(sf_start, dtype=Int32)
                for atom in cutlass.range_constexpr(elements // 128):
                    cute.arch.store(sf_words + Int32(atom * 128), quant_scales[atom])

        if cutlass.const_expr(self.dedup_parallel_scales):
            # Each live route is sparse across top-k lanes. Spread its scale
            # words across the entire warp, one K128 word per active lane.
            lane = cute.arch.lane_idx()
            mask = Int32(cute.arch.vote_ballot_sync(record != Int64(0)))
            while mask != Int32(0):
                low = mask & (Int32(0) - mask)
                owner = Int32(cute.arch.popc(low - Int32(1)))
                owner_sf_row = Int32(cute.arch.shuffle_sync(sf_row, owner))
                base = cute.domain_offset((Int64(owner_sf_row), Int32(start)), sf).iterator
                if lane < Int32(elements // 128):
                    cute.arch.store(cute.recast_ptr(base, dtype=Int32) + lane * Int32(128), quant_scales[lane])
                mask = mask ^ low

    @cute.jit
    def _ordered_route_batch(self, first_record, item, limit, routes, batch: cutlass.Constexpr):
        record = first_record
        if cutlass.const_expr(batch > 0):
            record = Int64(0)
            if item < limit:
                tokens = self._device_workspace.ptr(self._router.unique_tokens_region)
                identity = cute.arch.load(tokens + item, Int32)
                record = self._load_input_dedup_route_batch(routes, identity, Int32(batch))
        return record

    @cute.jit
    def _load_ordered_scales(self, item, begin: cutlass.Constexpr, count: cutlass.Constexpr, lane, scales):
        tokens = self._device_workspace.ptr(self._router.unique_tokens_region)
        identity = cute.arch.load(tokens + item, Int32)
        source = identity // Int32(self.max_tokens_per_rank)
        token = identity % Int32(self.max_tokens_per_rank)
        src = self._token_comm_args.activation_sf[Int64(token), None].iterator
        peer = self._token_comm_args.peer_rank_ptr_mapper.map(src.toint(), source, Int64(0))
        words = cute.make_ptr(Int32, peer + Int64(begin // 32), AddressSpace.gmem, assumed_align=4)
        for stripe in cutlass.range_constexpr(ceil_div(count // 128, 32)):
            atom = Int32(32 * stripe) + lane
            if atom < Int32(count // 128):
                scales[atom] = cute.arch.load(words + atom, Int32)
        cute.arch.sync_warp()

    @cute.jit
    def _ordered_item(self, item, limit, routes):
        peer, record = Int64(0), Int64(0)
        if item < limit:
            identity = cute.arch.load(self._device_workspace.ptr(self._router.unique_tokens_region) + item, Int32)
            source = identity // Int32(self.max_tokens_per_rank)
            token = identity % Int32(self.max_tokens_per_rank)
            record = self._load_input_dedup_route_batch(routes, identity, Int32(0))
            offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), source, Int64(0))
            peer = self._token_comm_args.activation.iterator.toint() + offset + Int64(token) * Int64(self.hidden_size * self.wire_dtype.width // 8)
        return peer, record

    @cute.jit
    def _refill_ordered_stage(self, stage, barrier, peer, record, item, limit, routes, next_k: cutlass.Constexpr):
        chunk = cutlass.const_expr(self.dispatch_quant_chunk_elements)
        if cutlass.const_expr(next_k < self.hidden_size):
            count = cutlass.const_expr(min(chunk, self.hidden_size - next_k))
            if peer != Int64(0):
                issue_chunk(stage, peer + Int64(self.wire_dtype.width // 8 * next_k), barrier, self.wire_dtype.width // 8 * count)
        else:
            peer, record = self._ordered_item(
                item, limit, routes)
            if peer != Int64(0):
                issue_chunk(stage, peer, barrier, self.wire_dtype.width // 8 * chunk)
        return peer, record

    @cute.jit
    def _token_in_ordered(self, workspace, base, worker, workers, warp, lane):
        """Pull each listed identity once and publish every retained route after its fanout stores."""
        from ...helpers.ptx_helpers import read_globaltimer_ns
        chunk = cutlass.const_expr(self.dispatch_quant_chunk_elements)
        slots = cutlass.const_expr(self.dispatch_quant_stages)
        stages = workspace.tensor(self.token_in_activation_smem_region, base)[warp, None].iterator
        quant = None
        if cutlass.const_expr(self.bf16_dispatch and not self.dedup_inplace):
            quant = workspace.tensor(self.quant_stage_region, base)[warp, None]
        scales = workspace.tensor(self.dedup_quant_scale_region, base)[warp, None]
        barriers = workspace.ptr(self.token_in_mbarrier_region, base) + warp * Int32(slots)
        if cutlass.const_expr(self.dedup_prefetch_next):
            published = cute.make_rmem_tensor((slots,), Int64)
        if cutlass.const_expr(self.pair_stage_trace):
            issue_ns = cute.make_rmem_tensor((slots,), Int64)
        phases = cute.make_rmem_tensor((slots,), Int32)
        records = cute.make_rmem_tensor((slots,), Int64)
        peers = cute.make_rmem_tensor((slots,), Int64)
        for slot in cutlass.range_constexpr(slots):
            if lane == Int32(0):
                cute.arch.mbarrier_init(barriers + slot, 1)
            phases[slot] = Int32(0)
        cute.arch.sync_warp()
        dw = self._device_workspace
        routes = dw.ptr(self._router.input_dedup_routes_region)
        destination = dw.ptr(self.fc1_activation_region)
        sf = self.fc1_activation_sf_tensor(dw)
        flags = dw.ptr(self.fc1_ready_region)
        limit = cute.arch.load(dw.ptr(self._router.unique_count_region), Int32)
        work = worker * Int32(slots)
        exp = cutlass.const_expr(8 if self.quant_kind == "mxfp8_e4m3" else 15)
        while work < limit:
            if cutlass.const_expr(self.pair_stage_trace):
                trace_batch = work // (Int32(slots) * workers)
                sampled = ((worker % Int32(32) == Int32(0)) & (worker < Int32(256))
                           & (trace_batch % Int32(32) < Int32(2)) & (trace_batch < Int32(2048)))
                trace_pair = (worker // Int32(32)) * Int32(128) + (trace_batch // Int32(32)) * Int32(2) + trace_batch % Int32(2)
            for slot in cutlass.range_constexpr(slots):
                item = work + Int32(slot)
                if cutlass.const_expr(self.dedup_prefetch_next):
                    if work == worker * Int32(slots):
                        peers[slot], records[slot] = self._ordered_item(
                            item, limit, routes)
                        if peers[slot] != Int64(0):
                            issue_chunk(stages + Int32(slot * chunk), peers[slot], barriers + slot, self.wire_dtype.width // 8 * chunk)
                            if cutlass.const_expr(self.pair_stage_trace):
                                issue_ns[slot] = Int64(read_globaltimer_ns())
                else:
                    peers[slot], records[slot] = self._ordered_item(
                        item, limit, routes)
            for part in cutlass.range_constexpr(ceil_div(self.hidden_size, chunk)):
                begin = cutlass.const_expr(part * chunk)
                count = cutlass.const_expr(min(chunk, self.hidden_size - begin))
                if cutlass.const_expr(not self.dedup_prefetch_next):
                    for slot in cutlass.range_constexpr(slots):
                        if peers[slot] != Int64(0):
                            issue_chunk(stages + Int32(slot * chunk), peers[slot] + Int64(begin * self.wire_dtype.width // 8),
                                        barriers + slot, self.wire_dtype.width // 8 * count)
                            if cutlass.const_expr(self.pair_stage_trace):
                                issue_ns[slot] = Int64(read_globaltimer_ns())
                for slot in cutlass.range_constexpr(slots):
                    active_record = records[slot]
                    if cutlass.const_expr(self.dedup_prefetch_next and begin + count == self.hidden_size):
                        published[slot] = active_record
                    if peers[slot] != Int64(0):
                        stage = stages + Int32(slot * chunk)
                        if cutlass.const_expr(self.pair_stage_trace):
                            active_issue = issue_ns[slot]
                            wait_begin = Int64(read_globaltimer_ns())
                        cute.arch.mbarrier_wait(barriers + slot, phases[slot])
                        phases[slot] ^= Int32(1)
                        if cutlass.const_expr(self.pair_stage_trace):
                            wait_end = Int64(read_globaltimer_ns())
                            quant_end = wait_end
                        if cutlass.const_expr(self.dedup_save_first):
                            for save_batch in cutlass.range_constexpr(ceil_div(self.topk, 32)):
                                save_route = self._ordered_route_batch(active_record, work + Int32(slot), limit, routes, save_batch)
                                if save_route != Int64(0):
                                    row = self._router.route_row(save_route) - Int32(1)
                                    offset = Int64(row) * Int64(self.hidden_size) + Int64(begin)
                                    cp_async_bulk_s2g(dw.ptr(self.bf16_source_region) + offset, stage, Int32(2 * count))
                            cute.arch.cp_async_bulk_commit_group()
                        use_shared = cutlass.Boolean(True)
                        if cutlass.const_expr(self.dedup_single_store):
                            owners = Int32(cute.arch.vote_ballot_sync(records[slot] != Int64(0)))
                            use_shared = (owners & (owners - Int32(1))) != Int32(0)
                            if not use_shared:
                                owner = Int32(cute.arch.popc(owners - Int32(1)))
                                lane_row = self._router.route_row(records[slot]) - Int32(1)
                                lane_sf_row = self._router.route_sf_row(records[slot], lane_row)
                                row = Int32(cute.arch.shuffle_sync(lane_row, owner))
                                sf_row = Int32(cute.arch.shuffle_sync(lane_sf_row, owner))
                                offset = Int64(row) * Int64(self.hidden_size) + Int64(begin)
                                with cute.arch.elect_one():
                                    cp_async_bulk_s2g(dw.ptr(self.bf16_source_region) + offset, stage, Int32(self.wire_dtype.width // 8 * count))
                                out = cute.make_tensor(destination + offset, cute.make_layout((count,)))
                                sf_ptr = cute.domain_offset((Int64(sf_row), Int32(begin)), sf).iterator
                                words = cute.make_tensor(cute.recast_ptr(sf_ptr, dtype=Int32), cute.make_layout((self.hidden_size,)))
                                quantize_fanout_tile(stage, out, words, lane, count, self.activation_dtype, exp,
                                                     packed_cvt=self.packed_row_cvt, direct=True)
                        if use_shared:
                            encoded = quant
                            if cutlass.const_expr(self.dedup_inplace):
                                if records[slot] != Int64(0):
                                    row = self._router.route_row(records[slot]) - Int32(1)
                                    off = Int64(row) * Int64(self.hidden_size) + Int64(begin)
                                    cp_async_bulk_s2g(dw.ptr(self.bf16_source_region) + off, stage, Int32(self.wire_dtype.width // 8 * count))
                                cute.arch.cp_async_bulk_commit_group()
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.sync_warp()
                                encoded = cute.make_tensor(cute.recast_ptr(stage, dtype=self.activation_dtype), cute.make_layout((count,)))
                            if cutlass.const_expr(not self.bf16_dispatch):
                                # The peer already supplied MXFP8. Keep the four E8M0 bytes per K128
                                # intact and use the same local scale layout as the BF16 converter.
                                encoded = cute.make_tensor(stage, cute.make_layout((count,)))
                                self._load_ordered_scales(work + Int32(slot), begin, count, lane, scales)
                            elif cutlass.const_expr(count % 512 == 0):
                                quantize_fanout_tile(stage, encoded, scales, lane, count, self.activation_dtype, exp,
                                                     in_place=self.dedup_inplace, packed_cvt=self.packed_row_cvt)
                            else:
                                quantize_chunk(stage, quant, quant.iterator, scales, lane, count, self.activation_dtype,
                                               exp, scale_stride=1, emit_bulk=False, packed_stage=True)
                            if cutlass.const_expr(self.pair_stage_trace):
                                quant_end = Int64(read_globaltimer_ns())
                            if cutlass.const_expr(self.dedup_refill_before_fanout):
                                # FP8 and scale use different storage. At this point
                                # only the earlier raw BF16 store could still read stage.
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.sync_warp()
                                peers[slot], records[slot] = self._refill_ordered_stage(
                                    stages + Int32(slot * chunk), barriers + slot, peers[slot], records[slot],
                                    work + workers * Int32(slots) + Int32(slot), limit, routes, begin + count)
                                if cutlass.const_expr(self.pair_stage_trace):
                                    issue_ns[slot] = Int64(read_globaltimer_ns())
                            for fanout_batch in cutlass.range_constexpr(ceil_div(self.topk, 32)):
                                fanout_route = self._ordered_route_batch(active_record, work + Int32(slot), limit, routes, fanout_batch)
                                self._fanout_quantized_lane(fanout_route, stage, encoded, scales, destination, sf, begin, count)
                        cute.arch.cp_async_bulk_commit_group()
                        if cutlass.const_expr(self.pair_stage_trace):
                            fanout_end = Int64(read_globaltimer_ns())
                        if cutlass.const_expr(self.dedup_defer_writes):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        else:
                            cute.arch.cp_async_bulk_wait_group(0)
                        cute.arch.sync_warp()
                        if cutlass.const_expr(self.pair_stage_trace):
                            retired = Int64(read_globaltimer_ns())
                            if sampled and lane == Int32(0):
                                trace = dw.tensor(self.pair_stage_trace_region)
                                index = trace_pair * Int32(slots) + Int32(slot)
                                trace[index, part, 0] = active_issue
                                trace[index, part, 1] = wait_begin
                                trace[index, part, 2] = wait_end
                                trace[index, part, 3] = quant_end
                                trace[index, part, 4] = fanout_end
                                trace[index, part, 5] = retired
                                trace[index, part, 6] = Int64(work + Int32(slot))
                                trace[index, part, 7] = Int64(worker)
                    if cutlass.const_expr(self.dedup_prefetch_next and not self.dedup_refill_before_fanout):
                        peers[slot], records[slot] = self._refill_ordered_stage(
                            stages + Int32(slot * chunk), barriers + slot, peers[slot], records[slot],
                            work + workers * Int32(slots) + Int32(slot), limit, routes, begin + count)
                        if cutlass.const_expr(self.pair_stage_trace):
                            issue_ns[slot] = Int64(read_globaltimer_ns())
            if cutlass.const_expr(self.dedup_defer_writes):
                cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.fence_acq_rel_gpu()
            cute.arch.fence_proxy("async.global")
            cute.arch.sync_warp()
            for slot in cutlass.range_constexpr(slots):
                release_record = records[slot]
                if cutlass.const_expr(self.dedup_prefetch_next):
                    release_record = published[slot]
                for release_batch in cutlass.range_constexpr(ceil_div(self.topk, 32)):
                    release_route = self._ordered_route_batch(release_record, work + Int32(slot), limit, routes, release_batch)
                    if release_route != Int64(0):
                        row = self._router.route_row(release_route) - Int32(1)
                        ready_slot = self._router.route_ready_slot(release_route, row)
                        red_add_release_gpu_s32(flags + ready_slot, Int32(1))
            work += workers * Int32(slots)

    @cute.jit
    def _token_in_deduplicated(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer) -> None:
        """One remote TMA payload per source token/receiver group, original row outputs.

        Router writes a direct slot index before its original metadata publication.
        Each slot has one source-router writer. Full tail drain precedes index reset.
        The original resident communication warps guarantee progress; no new kernel,
        cross-CTA waiting, mathematical operation, or reduced output is introduced.
        """
        iket.range_push("token_in.deduplicated_payload")
        lane_idx = self._lane_idx
        transfer_warp_idx = self._transfer_warp_idx
        route_batch_count = ceil_div(self.topk, 32)
        global_warp_idx = self._linear_cta_idx * Int32(self.transfer_warp_count) + transfer_warp_idx
        global_warp_count = Int32(self.promised_launchable_sm_count * self.transfer_warp_count)
        routes = self._device_workspace.ptr(self._router.input_dedup_routes_region)
        stage = smem_workspace.tensor(self.token_in_activation_smem_region, smem_base)[transfer_warp_idx, None]
        if cutlass.const_expr(self.activation_is_quantized):
            sf_stage = smem_workspace.tensor(self.token_in_sf_smem_region, smem_base)[transfer_warp_idx, (None, None)]
        barrier = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base) + transfer_warp_idx
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(barrier, 1)
        cute.arch.sync_warp()
        activation_bytes = cute.cosize(stage) * int(self.activation_dtype.width) // 8
        sf_bytes = 0
        if cutlass.const_expr(self.activation_is_quantized):
            sf_bytes = cute.cosize(sf_stage) * int(self.activation_sf_dtype.width) // 8
            source_sf_values = cute.slice_(sf_stage, (0, None))
            source_sf_vectors = cute.zipped_divide(source_sf_values, (4,))
            sf_atom = _copy_atom(self.activation_sf_dtype, 4 * int(self.activation_sf_dtype.width))
            destination_sf = self.fc1_activation_sf_tensor(self._device_workspace)
        router = self._router
        chunk_count = self._token_in_stage_chunk_count if cutlass.const_expr(self.token_in_stage_split) else 1
        if cutlass.const_expr(self.external_dispatch_pool):
            destination_data = self._token_comm_args.fc1_activation_pool.iterator
        else:
            destination_data = self._device_workspace.ptr(self.fc1_activation_region)
        ready = self._device_workspace.ptr(self.fc1_ready_region)
        flags = make_flag_batch_tracker(use_async=self.token_in_async_flags, flag_address=Int64(0),
                    accumulated_flags=Int32(0), phase=Int32(0), thread_idx=lane_idx)
        pull_phase = Int32(0)
        # Traverse the same dense, expert-major valid rows as original
        # token_in; physical pool padding never becomes a work item.
        owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        pool_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        work_limit = Int32(0)
        for expert_sum in cutlass.range_constexpr(self.experts_per_rank):
            work_limit = work_limit + owned_sizes[Int32(expert_sum)]
        current_expert = Int32(0)
        expert_valid_begin = Int32(0)
        expert_valid_end = owned_sizes[Int32(0)]
        work = global_warp_idx
        while work < work_limit:
            # work < sum(sizes) proves a nonempty expert remains, including
            # leading/interior zero-size experts and the final partial wave.
            while work >= expert_valid_end:
                expert_valid_begin = expert_valid_end
                current_expert = current_expert + Int32(1)
                expert_valid_end = expert_valid_end + owned_sizes[current_expert]
            pool_row = pool_bases[current_expert] + work - expert_valid_begin
            source_rank_from_row = Int32(0)
            source_token_from_row = Int32(0)
            if lane_idx == Int32(0):
                metadata = TokenSrcMetadata.load(
                    metadata_pointer.toint() + Int64(pool_row) * Int64(TokenSrcMetadata.nbytes)
                )
                source_rank_from_row = metadata.src_rank
                source_token_from_row = metadata.src_token
            source_rank_from_row = Int32(cute.arch.shuffle_sync(source_rank_from_row, Int32(0)))
            source_token_from_row = Int32(cute.arch.shuffle_sync(source_token_from_row, Int32(0)))
            source_global_token = source_rank_from_row * Int32(self.max_tokens_per_rank) + source_token_from_row
            # Every route owns a distinct destination row. Select the smallest
            # row across ALL batches, preserving expert-major ownership without
            # packing a local expert ID. Repeated experts still have distinct rows.
            record = self._load_input_dedup_route_batch(routes, source_global_token, Int32(0))
            route_row = router.route_row(record)
            earlier_owner = (route_row != Int32(0)) & (route_row < pool_row + Int32(1))
            has_earlier_owner = cute.arch.vote_ballot_sync(earlier_owner)
            if cutlass.const_expr(self.topk > 32):
                for route_batch in cutlass.range(1, route_batch_count, unroll=1):
                    other = self._load_input_dedup_route_batch(routes, source_global_token, route_batch)
                    other_row = router.route_row(other)
                    earlier_owner = (other_row != Int32(0)) & (other_row < pool_row + Int32(1))
                    has_earlier_owner = has_earlier_owner | cute.arch.vote_ballot_sync(earlier_owner)
            # The current valid row guarantees at least one local route, even
            # when this receiver's first matching route is in a later batch.
            if has_earlier_owner == Int32(0):
                source_rank = source_global_token // Int32(self.max_tokens_per_rank)
                source_token = source_global_token % Int32(self.max_tokens_per_rank)
                self._on_input_dedup_owner(metadata_pointer, source_rank, source_token, route_row)
                peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), source_rank, Int64(0))
                source_data_address = self._token_comm_args.activation.iterator.toint() + peer_offset + Int64(source_token) * Int64(self.bytes_per_token)
                if cutlass.const_expr(self.activation_is_quantized):
                    remote_sf = cute.make_tensor(cute.make_ptr(
                        self._token_comm_args.activation_sf.dtype,
                        self._token_comm_args.activation_sf.iterator.toint() + peer_offset,
                        AddressSpace.gmem, assumed_align=self._token_comm_args.activation_sf.iterator.max_alignment),
                        self._token_comm_args.activation_sf.layout)
                for chunk_idx in cutlass.range_constexpr(chunk_count):
                    chunk_offset = chunk_idx * activation_bytes
                    chunk_bytes = min(activation_bytes, self.bytes_per_token - chunk_offset)
                    chunk_source = source_data_address + Int64(chunk_offset) if chunk_offset else source_data_address
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(barrier, Int32(chunk_bytes + sf_bytes))
                        tma_load_1d(stage.iterator, chunk_source, barrier, Int32(chunk_bytes))
                        if cutlass.const_expr(self.activation_is_quantized):
                            tma_load_1d(sf_stage.iterator, remote_sf[Int64(source_token), None].iterator, barrier, Int32(sf_bytes))
                    cute.arch.sync_warp()
                    cute.arch.mbarrier_wait(barrier, pull_phase)
                    for route_batch in cutlass.range(route_batch_count, unroll=1):
                        batch_record = record
                        if cutlass.const_expr(self.topk > 32):
                            if route_batch != Int32(0):
                                batch_record = self._load_input_dedup_route_batch(
                                    routes, source_global_token, route_batch
                                )
                        for slot in cutlass.range_constexpr(min(self.topk, 32)):
                            lo = cute.arch.shuffle_sync(Int32(batch_record & Int64(0xFFFFFFFF)), Int32(slot))
                            hi = cute.arch.shuffle_sync(Int32(batch_record >> Int64(32)), Int32(slot))
                            route = (Int64(hi) << Int64(32)) | (Int64(lo) & Int64(0xFFFFFFFF))
                            if route != Int64(0):
                                destination_row = router.route_row(route) - Int32(1)
                                destination_address = destination_data.toint() + Int64(destination_row) * Int64(self.bytes_per_token)
                                if cutlass.const_expr(chunk_offset):
                                    destination_address = destination_address + Int64(chunk_offset)
                                dst = cute.make_ptr(self.activation_dtype, destination_address,
                                    AddressSpace.gmem, assumed_align=16)
                                with cute.arch.elect_one():
                                    cp_async_bulk_s2g(dst, stage.iterator, Int32(chunk_bytes))
                                cute.arch.sync_warp()
                                if cutlass.const_expr(self.activation_is_quantized):
                                    sf_row = router.route_sf_row(route, destination_row)
                                    sf_row_view = destination_sf[Int64(sf_row), ((None, None), None)]
                                    sf_values = cute.group_modes(cute.slice_(sf_row_view, (0, None, None)), 0, 2)
                                    sf_vectors = cute.zipped_divide(sf_values, (4,))
                                    for sf_round in cutlass.range_constexpr(ceil_div(cute.size(sf_vectors, mode=[1]), 32)):
                                        vector = Int32(sf_round * 32) + lane_idx
                                        if vector < Int32(cute.size(sf_vectors, mode=[1])):
                                            cute.copy(sf_atom, source_sf_vectors[None, vector], sf_vectors[None, vector])
                    # Every batch has issued its stores before any ready is
                    # published. All destinations are distinct pool rows. Their S2G
                    # copies may share one bulk async-group without write-order
                    # dependencies. Keep both source stages immutable until the
                    # full wait below; .read alone is insufficient for ready.
                    cute.arch.sync_warp()
                    cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(chunk_idx + 1 < chunk_count):
                        # The next chunk reuses the stage: its S2G reads must be done.
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.sync_warp()
                        pull_phase = pull_phase ^ Int32(1)
                cute.arch.cp_async_bulk_wait_group(0)
                # Join every bulk issuer and every generic SF writer before
                # the elected lane publishes any destination's release flag.
                cute.arch.sync_warp()
                for route_batch in cutlass.range(route_batch_count, unroll=1):
                    batch_record = record
                    if cutlass.const_expr(self.topk > 32):
                        if route_batch != Int32(0):
                            batch_record = self._load_input_dedup_route_batch(
                                routes, source_global_token, route_batch
                            )
                    for slot in cutlass.range_constexpr(min(self.topk, 32)):
                        lo = cute.arch.shuffle_sync(Int32(batch_record & Int64(0xFFFFFFFF)), Int32(slot))
                        hi = cute.arch.shuffle_sync(Int32(batch_record >> Int64(32)), Int32(slot))
                        route = (Int64(hi) << Int64(32)) | (Int64(lo) & Int64(0xFFFFFFFF))
                        if route != Int64(0):
                            ready_slot = router.route_ready_slot(route, router.route_row(route) - Int32(1))
                            flags = flags.accumulate(
                                Int32(0), self.token_in_flag_batch, (ready + ready_slot).toint()
                            )
                            cute.arch.sync_warp()
                pull_phase = pull_phase ^ Int32(1)
            work = work + global_warp_count
        flags.fire()
        cute.arch.sync_warp()
        iket.range_pop()

    @cute.jit
    def _issue_row_group(self, stage, barrier, remote_row, lane, valid_rows, column):
        width = cutlass.const_expr(self.dispatch_quant_chunk_elements)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, valid_rows * Int32(2 * width))
        cute.arch.sync_warp()
        if lane < valid_rows:
            tma_load_1d(stage + lane * Int32(width), remote_row + Int64(2 * column),
                        barrier, Int32(2 * width))

    @cute.jit
    def _token_in_row_groups(self, workspace, smem_base, sizes, pool_bases, metadata_ptr,
                             warp, worker, workers, lane):
        """Pipeline BF16 pulls across adjacent expert rows and release the group's one FC1 slot."""
        from ...helpers.ptx_helpers import read_globaltimer_ns
        rows = cutlass.const_expr(self.dispatch_rows_per_warp)
        width = cutlass.const_expr(self.dispatch_quant_chunk_elements)
        columns = cutlass.const_expr(self.hidden_size // width)
        exponent = cutlass.const_expr(8 if self.quant_kind == "mxfp8_e4m3" else 15)
        stage_ptr = workspace.tensor(self.token_in_activation_smem_region, smem_base)[warp, None].iterator
        stages = cutlass.const_expr(self.dispatch_quant_stages)
        barriers = workspace.ptr(self.token_in_mbarrier_region, smem_base) + warp * Int32(stages)
        if lane == Int32(0):
            cute.arch.mbarrier_init(barriers, 1)
            if cutlass.const_expr(stages == 2):
                cute.arch.mbarrier_init(barriers + 1, 1)
        cute.arch.sync_warp()
        data = self._device_workspace.ptr(self.fc1_activation_region)
        scales = self.fc1_activation_sf_tensor(self._device_workspace)
        flags = self._device_workspace.ptr(self.fc1_ready_region)
        sf_base, slot_base, group_base, sequence = Int32(0), Int32(0), Int32(0), Int32(0)
        group = worker
        for expert in cutlass.range(self.experts_per_rank, unroll=1):
            count = sizes[expert]
            end = group_base + (count + Int32(rows - 1)) // Int32(rows)
            while group < end:
                first = (group - group_base) * Int32(rows)
                valid = cutlass.min(count - first, Int32(rows))
                pool_row = pool_bases[expert] + first
                remote = Int64(0)
                if cutlass.const_expr(self.receive_row_trace):
                    trace_start = Int64(read_globaltimer_ns())
                    remote_source = cutlass.Boolean(False)
                if lane < valid:
                    meta = TokenSrcMetadata.load(metadata_ptr.toint() + Int64(pool_row + lane) * Int64(TokenSrcMetadata.nbytes))
                    if cutlass.const_expr(self.receive_row_trace):
                        remote_source = meta.src_rank != self._local_rank
                    remote = (self._token_comm_args.activation.iterator.toint()
                              + self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), meta.src_rank, Int64(0))
                              + Int64(meta.src_token) * Int64(2 * self.hidden_size))
                if cutlass.const_expr(self.receive_row_trace):
                    source_count = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(remote_source)))
                    trace_resolved = Int64(read_globaltimer_ns())
                idx = sequence & Int32(stages - 1)
                if cutlass.const_expr(stages == 2):
                    self._issue_row_group(stage_ptr + idx * Int32(rows * width), barriers + idx,
                                          remote, lane, valid, Int32(0))
                for tile in cutlass.range(columns, unroll=1):
                    idx = sequence & Int32(stages - 1)
                    stage = stage_ptr + idx * Int32(rows * width)
                    column = tile * Int32(width)
                    if cutlass.const_expr(stages == 1):
                        # All lanes must finish using the one slab before the next pull overwrites it.
                        if cutlass.const_expr(self.save_dispatch_bf16):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.sync_warp()
                        self._issue_row_group(stage, barriers, remote, lane, valid, column)
                    cute.arch.mbarrier_wait(barriers + idx, (sequence // Int32(stages)) & Int32(1))
                    if cutlass.const_expr(stages == 2):
                        if tile + Int32(1) < Int32(columns):
                            if cutlass.const_expr(self.save_dispatch_bf16):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                cute.arch.sync_warp()
                            other = idx ^ Int32(1)
                            self._issue_row_group(stage_ptr + other * Int32(rows * width), barriers + other,
                                                  remote, lane, valid, column + Int32(width))
                    if cutlass.const_expr(self.save_dispatch_bf16):
                        if lane < valid:
                            original = self._device_workspace.ptr(self.bf16_source_region)
                            offset = Int64(pool_row + lane) * Int64(self.hidden_size) + Int64(column)
                            cp_async_bulk_s2g(original + offset, stage + lane * Int32(width), Int32(2 * width))
                        cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(self.dispatch_tile_quant):
                        save_row_tile(stage, data, scales, pool_row, sf_base + first, column, valid, lane,
                                      rows, width, self.hidden_size, self.activation_dtype, exponent, packed_cvt=self.packed_row_cvt)
                    else:
                        for row in cutlass.range(valid, unroll=1):
                            offset = Int64(pool_row + row) * Int64(self.hidden_size) + Int64(column)
                            scale_ptr = cute.domain_offset((Int64(sf_base + first + row), column), scales).iterator
                            scale_words = cute.make_tensor(cute.recast_ptr(scale_ptr, dtype=Int32), cute.make_layout((self.hidden_size,)))
                            quantize_chunk(stage + row * Int32(width), None, data + offset, scale_words,
                                           lane, width, self.activation_dtype, exponent)
                    if cutlass.const_expr(self.fc1_prefix_tiles):
                        if tile + Int32(1) == Int32(self.fc1_prefix_tiles):
                            # Only the row data and its SFA are consumed by the first FC1 K tiles.
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.fence_proxy("async.global")
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                partial = self._device_workspace.ptr(self.fc1_prefix_ready_region)
                                red_add_release_gpu_s32(partial + slot_base + first // Int32(self.tokens_per_fc1_ready_slot), valid)
                    sequence += Int32(1)
                if cutlass.const_expr(self.save_dispatch_bf16):
                    cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.fence_acq_rel_gpu()
                cute.arch.fence_proxy("async.global")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    red_add_release_gpu_s32(flags + slot_base + first // Int32(self.tokens_per_fc1_ready_slot), valid)
                if cutlass.const_expr(self.receive_row_trace):
                    if lane == Int32(0):
                        trace = self._device_workspace.tensor(self.receive_trace_region)
                        index = pool_row // Int32(rows)
                        trace[index, 0] = trace_start
                        trace[index, 1] = trace_resolved
                        trace[index, 2] = Int64(read_globaltimer_ns())
                        trace[index, 3] = Int64(expert)
                        trace[index, 4] = Int64(worker)
                        trace[index, 5] = Int64(valid)
                        trace[index, 6] = Int64(source_count)
                        trace[index, 7] = Int64(source_count)
                group += workers
            sf_base += ((count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)) * Int32(self.sf_padding_block)
            slot_base += (count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(self.tokens_per_fc1_ready_slot)
            group_base = end

    @cute.jit
    def stamp_operand_event(self, role: cutlass.Constexpr, ordinal, stride: cutlass.Constexpr):
        from ...helpers.ptx_helpers import read_globaltimer_ns
        if self._lane_idx == Int32(0) and ordinal % Int32(stride) == Int32(0) and ordinal < Int32(128 * stride):
            stamps = self._device_workspace.tensor(self.operand_trace_region)
            stamps[self._linear_cta_idx, role, ordinal // Int32(stride)] = Int64(read_globaltimer_ns())

    @cute.jit
    def _pull_bf16_row(
        self, stage_base, quant_stage, barriers, address, next_address, row_sequence,
        fc1_pool, pool_row, fc1_sf, sf_row, lane,
    ) -> None:
        chunk = cutlass.const_expr(self.dispatch_quant_chunk_elements)
        chunks = cutlass.const_expr(ceil_div(self.hidden_size, chunk))
        stages = cutlass.const_expr(self.dispatch_quant_stages)
        exponent = cutlass.const_expr(8 if self.quant_kind == "mxfp8_e4m3" else 15)
        for part in cutlass.range_constexpr(chunks):
            begin = cutlass.const_expr(part * chunk)
            count = cutlass.const_expr(min(chunk, self.hidden_size - begin))
            sequence = row_sequence * Int32(chunks) + Int32(part)
            idx = sequence % Int32(stages)
            stage = stage_base + idx * Int32(chunk)
            barrier = barriers + idx
            if cutlass.const_expr(stages == 1):
                issue_chunk(stage, address + Int64(2 * begin), barrier, 2 * count)
            elif cutlass.const_expr(part == 0):
                if row_sequence == Int32(0):
                    issue_chunk(stage, address, barrier, 2 * count)
            cute.arch.sync_warp()
            cute.arch.mbarrier_wait(barrier, (sequence // Int32(stages)) & Int32(1))
            if cutlass.const_expr(stages == 2):
                other = idx ^ Int32(1)
                next_stage = stage_base + other * Int32(chunk)
                if cutlass.const_expr(self.save_dispatch_bf16):
                    # The last save from the alternate stage must have read SMEM before its next G2S.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
                if cutlass.const_expr(part + 1 < chunks):
                    next_size = cutlass.const_expr(min(chunk, self.hidden_size - begin - chunk))
                    issue_chunk(next_stage, address + Int64(2 * (begin + chunk)), barriers + other, 2 * next_size)
                else:
                    if next_address != Int64(0):
                        issue_chunk(next_stage, next_address, barriers + other, 2 * chunk)
            offset = Int64(pool_row) * Int64(self.hidden_size) + Int64(begin)
            if cutlass.const_expr(self.save_dispatch_bf16):
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(self._device_workspace.ptr(self.bf16_source_region) + offset, stage, Int32(2 * count))
            # Slice the same SF layout as the MMA consumer. One packed Int32 covers four consecutive K32 blocks.
            sf_start = cute.domain_offset((Int64(sf_row), Int32(begin)), fc1_sf).iterator
            scales = cute.make_tensor(cute.recast_ptr(sf_start, dtype=Int32), cute.make_layout((self.hidden_size,)))
            quantize_chunk(stage, quant_stage, fc1_pool + offset, scales, lane, count, self.activation_dtype, exponent)
            if cutlass.const_expr(self.save_dispatch_bf16 or stages == 1):
                cute.arch.cp_async_bulk_commit_group()
                if cutlass.const_expr(stages == 1):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
        # Every lane stores FP8/scale data, even when a different lane publishes the FC1-ready counter.
        cute.arch.fence_acq_rel_gpu()
        cute.arch.fence_proxy("async.global")
        cute.arch.sync_warp()

    @cute.jit
    def token_in(
        self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer,
        worker_ctas: cutlass.Constexpr[int] = 0,
        worker_cta_offset: cutlass.Constexpr[int] = 0,
        worker_warps: cutlass.Constexpr[int] = 0,
    ) -> None:
        """Wait for pushed metadata, then pull activation payloads into local pools."""
        warp_count = cutlass.const_expr(worker_warps or self.transfer_warp_count)
        thread_count = cutlass.const_expr(warp_count * 32)
        if cutlass.const_expr(worker_warps):
            transfer_warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        else:
            transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        global_warp_idx = (self._linear_cta_idx - Int32(worker_cta_offset)) * Int32(warp_count) + transfer_warp_idx
        global_warp_count = Int32((worker_ctas or self.promised_launchable_sm_count) * warp_count)

        sizes = self._router.sizes_tensor(self._device_workspace)
        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)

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
        size_copy_rounds = ceil_div(size_vector_count, thread_count)
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
        for size_copy_round in cutlass.range_constexpr(size_copy_rounds):
            vector_idx = Int32(size_copy_round * thread_count) + transfer_thread_idx
            if vector_idx < Int32(size_vector_count):
                cute.copy(
                    size_copy_atom, source_size_vectors[None, vector_idx], destination_size_vectors[None, vector_idx]
                )
        cute.arch.cp_async_commit_group()
        iket.range_pop()

        iket.range_push("token_in.wait_metadata_ready")
        self._router.wait_for_metadata_ready(self._device_workspace)
        # The peers' rows this flag publishes were written with generic stores; token_in pulls them below
        # with TMA (async proxy), so the acquire is followed by a proxy fence, as the router's size exchange does.
        cute.arch.fence_proxy("async.global")
        iket.range_pop()

        cute.arch.cp_async_wait_group(0)
        iket.range_push("token_in.size_barrier")
        token_in_size_barrier = pipeline.NamedBarrier(
            barrier_id=self.token_in_size_barrier_id, num_threads=thread_count
        )
        token_in_size_barrier.arrive_and_wait()
        iket.range_pop()
        if cutlass.const_expr(self.token_back_mode == "standalone_warps"):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id, num_threads=2 * self.transfer_thread_count
            )
            sizes_ready_barrier.arrive()

        if cutlass.const_expr(self.ordered_dispatch):
            self._token_in_ordered(smem_workspace, smem_base, global_warp_idx, global_warp_count, transfer_warp_idx, lane_idx)
        elif cutlass.const_expr(self.input_dedup_mode == "rank"):
            self._token_in_deduplicated(smem_workspace, smem_base)
        if cutlass.const_expr(self.dispatch_rows_per_warp > 1):
            self._token_in_row_groups(smem_workspace, smem_base, owned_sizes, pool_expert_bases,
                                     token_metadata_pointer, transfer_warp_idx, global_warp_idx,
                                     global_warp_count, lane_idx)
        if cutlass.const_expr(self.input_dedup_mode == "off" and self.dispatch_rows_per_warp == 1):
            iket.range_push("token_in.pull_payload")
            if cutlass.const_expr(not self.dispatch_register_pull):
                token_in_mbarriers = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base)
                token_in_activation = smem_workspace.tensor(self.token_in_activation_smem_region, smem_base)
                warp_mbarrier = token_in_mbarriers + transfer_warp_idx * Int32(self.dispatch_quant_stages)
                warp_activation_stage = token_in_activation[transfer_warp_idx, None]
                activation_bytes = cute.cosize(warp_activation_stage) * int(self.activation_dtype.width) // 8
                if lane_idx == Int32(0):
                    for stage_idx in cutlass.range_constexpr(self.dispatch_quant_stages):
                        cute.arch.mbarrier_init(warp_mbarrier + stage_idx, 1)
                cute.arch.sync_warp()
            if cutlass.const_expr(self.activation_is_quantized and not self.bf16_dispatch):
                token_in_sf = smem_workspace.tensor(self.token_in_sf_smem_region, smem_base)
                warp_sf_stage = token_in_sf[transfer_warp_idx, (None, None)]
            if cutlass.const_expr(self.external_dispatch_pool):
                fc1_activation_pointer = self._token_comm_args.fc1_activation_pool.iterator
            else:
                fc1_activation_pointer = self._device_workspace.ptr(self.fc1_activation_region)
            fc1_ready_counter = self._device_workspace.ptr(self.fc1_ready_region)
            activation_sf_bytes = 0
            if cutlass.const_expr(self.activation_is_quantized):
                fc1_activation_sf = self.fc1_activation_sf_tensor(self._device_workspace)
            if cutlass.const_expr(self.activation_is_quantized and not self.bf16_dispatch):
                activation_sf_bytes = cute.cosize(warp_sf_stage) * int(self.activation_sf_dtype.width) // 8
                sf_copy_elements = 4
                source_sf_values = cute.slice_(warp_sf_stage, (0, None))
                source_sf_vectors = cute.zipped_divide(source_sf_values, (sf_copy_elements,))
                sf_copy_atom = _copy_atom(self.activation_sf_dtype, sf_copy_elements * int(self.activation_sf_dtype.width))

            quant_stage = None
            if cutlass.const_expr(self.bf16_dispatch and self.dispatch_quant_stages == 1 and not self.dispatch_register_pull):
                quant_stage = smem_workspace.tensor(self.quant_stage_region, smem_base)[transfer_warp_idx, None]
            next_dense_token = global_warp_idx
            expert_valid_begin = Int32(0)
            if cutlass.const_expr(self.activation_is_quantized):
                expert_sf_begin = Int32(0)
            expert_ready_slot_begin = Int32(0)
            pull_phase = Int32(0)
            flag_tracker = make_flag_batch_tracker(
                use_async=self.token_in_async_flags,
                flag_address=Int64(0),
                accumulated_flags=Int32(0),
                phase=Int32(0),
                thread_idx=lane_idx,
            )

            local_expert = Int32(0)
            while local_expert < Int32(self.experts_per_rank):
                expert_token_count = owned_sizes[local_expert]
                pool_expert_base = pool_expert_bases[local_expert]
                expert_valid_end = expert_valid_begin + expert_token_count
                pull_count = Int32(0)
                if next_dense_token < expert_valid_end:
                    pull_count = (expert_valid_end - next_dense_token + global_warp_count - Int32(1)) // global_warp_count

                for pull_round in cutlass.range(pull_count, unroll=1):
                    dense_token_idx = next_dense_token + Int32(pull_round) * global_warp_count
                    token_in_expert = dense_token_idx - expert_valid_begin
                    pool_token_idx = pool_expert_base + token_in_expert
                    ready_slot_idx = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)

                    metadata = TokenSrcMetadata.load(
                        token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                    )
                    peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
                    remote_activation_address = (
                        self._token_comm_args.activation.iterator.toint()
                        + peer_offset
                        + Int64(metadata.src_token) * Int64(self.hidden_size * self.wire_dtype.width // 8)
                    )
                    if cutlass.const_expr(self.activation_is_quantized and not self.bf16_dispatch):
                        remote_sf = cute.make_tensor(
                            cute.make_ptr(
                                self._token_comm_args.activation_sf.dtype,
                                self._token_comm_args.activation_sf.iterator.toint() + peer_offset,
                                AddressSpace.gmem,
                                assumed_align=(self._token_comm_args.activation_sf.iterator.max_alignment),
                            ),
                            self._token_comm_args.activation_sf.layout,
                        )
                        remote_sf_row = remote_sf[Int64(metadata.src_token), None]

                    if cutlass.const_expr(self.dispatch_register_pull):
                        offset = Int64(pool_token_idx) * Int64(self.hidden_size)
                        raw = None
                        if cutlass.const_expr(self.save_dispatch_bf16):
                            raw = self._device_workspace.ptr(self.bf16_source_region) + offset
                        sf_ptr = cute.domain_offset((Int64(expert_sf_begin + token_in_expert), Int32(0)), fc1_activation_sf).iterator
                        sf_words = cute.make_tensor(cute.recast_ptr(sf_ptr, dtype=Int32), cute.make_layout((self.hidden_size,)))
                        pull_vector_row(remote_activation_address, raw, fc1_activation_pointer + offset,
                                        sf_words, lane_idx, self.hidden_size, self.activation_dtype,
                                        8 if self.quant_kind == "mxfp8_e4m3" else 15)
                    elif cutlass.const_expr(self.bf16_dispatch):
                        next_address = Int64(0)
                        if cutlass.const_expr(self.dispatch_quant_stages == 2):
                            # Find this warp's next row across variable-sized (including empty) experts.
                            next_idx = dense_token_idx + global_warp_count
                            next_expert = local_expert
                            next_begin = expert_valid_begin
                            next_end = expert_valid_end
                            while (next_idx >= next_end) & (next_expert + Int32(1) < Int32(self.experts_per_rank)):
                                next_expert += Int32(1)
                                next_begin = next_end
                                next_end += owned_sizes[next_expert]
                            if next_idx < next_end:
                                next_row = pool_expert_bases[next_expert] + next_idx - next_begin
                                next_meta = TokenSrcMetadata.load(
                                    token_metadata_pointer.toint() + Int64(next_row) * Int64(TokenSrcMetadata.nbytes)
                                )
                                next_address = (
                                    self._token_comm_args.activation.iterator.toint()
                                    + self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), next_meta.src_rank, Int64(0))
                                    + Int64(next_meta.src_token) * Int64(self.hidden_size * 2)
                                )
                        self._pull_bf16_row(
                            warp_activation_stage.iterator, quant_stage, warp_mbarrier, remote_activation_address,
                            next_address, dense_token_idx // global_warp_count, fc1_activation_pointer, pool_token_idx,
                            fc1_activation_sf, expert_sf_begin + token_in_expert, lane_idx,
                        )
                    elif cutlass.const_expr(self.token_in_stage_split):
                        # Chunked pull: the halved stage bounces each token row in two pieces,
                        # trading one extra NVLink round trip per token for SMEM.
                        for chunk_idx in cutlass.range_constexpr(self._token_in_stage_chunk_count):
                            chunk_offset = Int64(chunk_idx) * Int64(activation_bytes)
                            chunk_bytes = min(activation_bytes, self.bytes_per_token - chunk_idx * activation_bytes)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(warp_mbarrier, Int32(chunk_bytes))
                                tma_load_1d(
                                    warp_activation_stage.iterator,
                                    Int64(remote_activation_address) + chunk_offset,
                                    warp_mbarrier,
                                    Int32(chunk_bytes),
                                )
                            cute.arch.sync_warp()
                            cute.arch.mbarrier_wait(warp_mbarrier, pull_phase)
                            pull_phase = pull_phase ^ Int32(1)

                            chunk_destination = cute.make_ptr(
                                self.activation_dtype,
                                fc1_activation_pointer.toint()
                                + Int64(pool_token_idx) * Int64(self.bytes_per_token)
                                + chunk_offset,
                                AddressSpace.gmem,
                                assumed_align=16,
                            )
                            with cute.arch.elect_one():
                                cp_async_bulk_s2g(chunk_destination, warp_activation_stage.iterator, Int32(chunk_bytes))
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
                                    warp_sf_stage.iterator, remote_sf_row.iterator, warp_mbarrier, Int32(activation_sf_bytes)
                                )
                        cute.arch.sync_warp()
                        cute.arch.mbarrier_wait(warp_mbarrier, pull_phase)

                        destination_activation = cute.make_ptr(
                            self.activation_dtype,
                            fc1_activation_pointer.toint() + Int64(pool_token_idx) * Int64(self.bytes_per_token),
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            cp_async_bulk_s2g(destination_activation, warp_activation_stage.iterator, Int32(activation_bytes))
                        cute.arch.sync_warp()
                        cute.arch.cp_async_bulk_commit_group()

                    if cutlass.const_expr(self.activation_is_quantized and not self.bf16_dispatch):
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
                    if cutlass.const_expr(not self.token_in_stage_split and not self.bf16_dispatch):
                        pull_phase = pull_phase ^ Int32(1)

                next_dense_token = next_dense_token + pull_count * global_warp_count
                expert_valid_begin = expert_valid_end
                if cutlass.const_expr(self.activation_is_quantized):
                    expert_sf_begin = expert_sf_begin + (
                        (expert_token_count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)
                    ) * Int32(self.sf_padding_block)
                expert_ready_slot_begin = expert_ready_slot_begin + (
                    (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1))
                    // Int32(self.tokens_per_fc1_ready_slot)
                )
                local_expert = local_expert + Int32(1)

            # The tail flush publishes a batch that never filled.
            if cutlass.const_expr(self.token_in_flag_batch > 1):
                cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.sync_warp()
            flag_tracker.fire()
            cute.arch.sync_warp()
            iket.range_pop()
        if cutlass.const_expr(self.token_back_enabled and self.token_back_mode != "standalone_warps"):
            iket.range_push("token_in.transfer_barrier")
            transfer_lifetime_barrier = pipeline.NamedBarrier(
                barrier_id=self.transfer_lifetime_barrier_id, num_threads=thread_count
            )
            transfer_lifetime_barrier.arrive_and_wait()
            iket.range_pop()

    @cute.jit
    def _stateless_pace(self, reference_window: Int32, current_window: Int32) -> None:
        sleep_cycles = Int32(0)
        if current_window < reference_window:
            sleep_cycles = reference_window - current_window
        elif current_window > reference_window:
            sleep_cycles = cutlass.min(current_window - reference_window, Int32(self.standalone_max_backoff_cycles))
        if sleep_cycles > Int32(0):
            nanosleep(sleep_cycles)

    @cute.jit
    def _adaptive_pace(self, average_window: Int32, current_window: Int32, low_window: int, high_window: int) -> Int32:
        sleep_cycles = Int32(0)
        if current_window > average_window:
            average_window = average_window + ((current_window - average_window + Int32(3)) // Int32(4))
            sleep_cycles = current_window - average_window
            if sleep_cycles > Int32(high_window):
                sleep_cycles = Int32(high_window)
        else:
            average_window = average_window - ((average_window - current_window + Int32(3)) // Int32(4))
            sleep_cycles = average_window - current_window
        if sleep_cycles > Int32(self.adaptive_minimum_sleep_cycles):
            nanosleep(sleep_cycles)
        if average_window > Int32(high_window):
            average_window = Int32(high_window)
        if average_window < Int32(low_window):
            average_window = Int32(low_window)
        return average_window

    @cute.jit
    def token_back(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer,
                   worker_ctas: cutlass.Constexpr[int] = 0, worker_cta_offset: cutlass.Constexpr[int] = 0,
                   worker_warps: cutlass.Constexpr[int] = 0) -> None:
        """Push completed FC2 data and scale rows to source ranks."""
        transfer_warp_idx = self._transfer_warp_idx
        if cutlass.const_expr(worker_warps):
            transfer_warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = self._lane_idx
        if cutlass.const_expr(not self.token_back_enabled):
            return
        if cutlass.const_expr(self.retired_gemm_trace):
            self.stamp_operand_event(4, transfer_warp_idx * Int32(2), 1)
        if cutlass.const_expr(
            self.combine_format.is_quantized and self._token_comm_args.pre_reduced_activation_sf is None
        ):
            raise ValueError("Quantized token-back requires a scale destination.")

        warp_count = cutlass.const_expr(worker_warps or self.transfer_warp_count)
        worker_count = cutlass.const_expr((worker_ctas or self.promised_launchable_sm_count) * warp_count)
        global_worker_idx = (self._linear_cta_idx - Int32(worker_cta_offset)) * Int32(warp_count) + transfer_warp_idx
        if cutlass.const_expr(self.token_back_after_dispatch_percent):
            # Every resident receiver reaches token_back after its own last RX.
            # FC2 still uses its per-expert release/acquire before copying rows.
            done = self._device_workspace.ptr(self.dispatch_warps_done_region)
            target = cutlass.const_expr((worker_count * self.token_back_after_dispatch_percent + 99) // 100)
            cute.arch.sync_warp()
            if lane_idx == Int32(0):
                red_add_release_gpu_s32(done, Int32(1))
                while cute.arch.load(done, Int32, sem="acquire", scope="gpu") < Int32(target):
                    nanosleep(128)
            cute.arch.sync_warp()
        global_worker_count = Int32(worker_count)
        token_back_mbarriers = smem_workspace.ptr(self.token_back_mbarrier_region, smem_base)
        worker_mbarrier = token_back_mbarriers + transfer_warp_idx
        if cutlass.const_expr(self.token_back_push_data):
            token_back_activation = smem_workspace.tensor(self.token_back_activation_smem_region, smem_base)
            worker_activation_stage = token_back_activation[transfer_warp_idx, None]
            activation_chunk_bytes = (
                cute.cosize(worker_activation_stage) * int(self.combine_format.act_dtype.width) // 8
            )
        if cutlass.const_expr(self.token_back_push_sf):
            token_back_sf = smem_workspace.tensor(self.token_back_sf_smem_region, smem_base)
            worker_sf_stage = token_back_sf[transfer_warp_idx, (None, None)]
            sf_chunk_bytes = cute.cosize(worker_sf_stage) * int(self.combine_format.scale_dtype.width) // 8
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(worker_mbarrier, 1)
        cute.arch.sync_warp()

        owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)
        if cutlass.const_expr(self.token_back_mode == "standalone_warps"):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id, num_threads=2 * self.transfer_thread_count
            )
            sizes_ready_barrier.arrive_and_wait()

        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        fc2_done = self._device_workspace.ptr(self.fc2_done_region)
        if cutlass.const_expr(self.token_back_push_data):
            fc2_activation_pointer = self._device_workspace.ptr(self.fc2_activation_region)
            output_token_bytes = self.hidden_size * int(self.combine_format.act_dtype.width) // 8
            activation_chunk_count = ceil_div(output_token_bytes, activation_chunk_bytes)
            data_window_unit = ceil_div(activation_chunk_bytes * 2, 3)
            reuse_data_pacing_enabled = (
                self.token_back_pacing and self.token_back_mode == "reuse_dispatch_warps" and data_window_unit > self.minimum_pacing_window_cycles
            )
            # Preserve the empirical low:initial:high ratio of 1:2.5:5.
            data_average_window = Int32(data_window_unit)
            data_low_window = data_window_unit * 2 // 5
            data_high_window = data_window_unit * 2
            print(f"[{data_window_unit}, {data_low_window}, {data_high_window}]")
        if cutlass.const_expr(self.token_back_push_sf):
            fc2_sf_pointer = self._device_workspace.ptr(self.fc2_activation_sf_region)
            output_sf_bytes = self.combine_sf_hidden_padded * int(self.combine_format.scale_dtype.width) // 8
            sf_chunk_count = ceil_div(output_sf_bytes, sf_chunk_bytes)
            sf_window_unit = ceil_div(sf_chunk_bytes * 2, 3)
            reuse_sf_pacing_enabled = (
                self.token_back_mode == "reuse_dispatch_warps" and sf_window_unit > self.minimum_pacing_window_cycles
            )
            sf_average_window = Int32(sf_window_unit)
            sf_low_window = sf_window_unit * 2 // 5
            sf_high_window = sf_window_unit * 2

        next_dense_token = global_worker_idx - global_worker_count
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            next_dense_token = Int32(0)
        next_dense_token = self.next_token(next_dense_token, worker_count)
        expert_valid_begin = Int32(0)
        transfer_phase = Int32(0)

        iket.range_push("token_back.work")
        if cutlass.const_expr(self.retired_gemm_trace):
            trace_remote = Int32(0)
        local_expert = Int32(0)
        while local_expert < Int32(self.experts_per_rank):
            expert_token_count = owned_sizes[local_expert]
            expert_valid_end = expert_valid_begin + expert_token_count
            if next_dense_token < expert_valid_end:
                token_tile_count = (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(
                    self.tokens_per_fc1_ready_slot
                )
                completion_target = token_tile_count * Int32(self.fc2_done_signals_per_token_tile)
                iket.range_push("token_back.wait_fc2")
                while cute.arch.load(fc2_done + local_expert, Int32, sem="acquire", scope="gpu") < completion_target:
                    nanosleep(500)
                # The FC2 epilogue writes the rows this counter publishes with ordinary stores
                # (data rows on the non-bulk path, scale rows on every path); TMA reads them below.
                cute.arch.fence_proxy("async.global")
                iket.range_pop()

            while next_dense_token < expert_valid_end:
                token_in_expert = next_dense_token - expert_valid_begin
                pool_token_idx = pool_expert_bases[local_expert] + token_in_expert
                metadata = TokenSrcMetadata.load(
                    token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                )
                destination_topk = metadata.src_topk
                if cutlass.const_expr(self.reduce_topk_in_kernel):
                    destination_topk = Int32(0)
                peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
                is_remote_token = metadata.src_rank != self._local_rank

                if cutlass.const_expr(self.token_back_push_data):
                    iket.range_push("token_back.push_data")
                    local_activation_address = fc2_activation_pointer.toint() + Int64(pool_token_idx) * Int64(
                        output_token_bytes
                    )
                    remote_activation = cute.make_tensor(
                        cute.make_ptr(
                            self._token_comm_args.pre_reduced_activation.dtype,
                            self._token_comm_args.pre_reduced_activation.iterator.toint() + peer_offset,
                            AddressSpace.gmem,
                            assumed_align=(self._token_comm_args.pre_reduced_activation.iterator.max_alignment),
                        ),
                        self._token_comm_args.pre_reduced_activation.layout,
                    )
                    destination_row = remote_activation[Int64(metadata.src_token), destination_topk, None]
                    for chunk_idx in cutlass.range_constexpr(activation_chunk_count):
                        chunk_byte_offset = Int64(chunk_idx * activation_chunk_bytes)
                        chunk_bytes_this_round = min(
                            activation_chunk_bytes, output_token_bytes - chunk_idx * activation_chunk_bytes
                        )
                        current_chunk_bytes = Int32(chunk_bytes_this_round)
                        current_window_unit = ceil_div(chunk_bytes_this_round * 2, 3)
                        stateless_data_pacing_enabled = (
                            self.token_back_pacing and self.token_back_mode != "reuse_dispatch_warps"
                            and current_window_unit > self.minimum_pacing_window_cycles
                        )
                        round_start_clock = Int64(0)
                        if cutlass.const_expr(reuse_data_pacing_enabled or stateless_data_pacing_enabled):
                            if is_remote_token:
                                round_start_clock = read_clock64()
                            else:
                                round_start_clock = round_start_clock
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(worker_mbarrier, current_chunk_bytes)
                            tma_load_1d(
                                worker_activation_stage.iterator,
                                local_activation_address + chunk_byte_offset,
                                worker_mbarrier,
                                current_chunk_bytes,
                            )
                        cute.arch.mbarrier_wait(worker_mbarrier, transfer_phase)
                        destination_chunk = cute.make_ptr(
                            cutlass.Uint8,
                            destination_row.iterator.toint() + chunk_byte_offset,
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            if cutlass.const_expr(self.reduce_topk_in_kernel):
                                cp_reduce_async_bulk_add_bf16_s2g(
                                    destination_chunk, worker_activation_stage.iterator, current_chunk_bytes
                                )
                            else:
                                cp_async_bulk_s2g(
                                    destination_chunk, worker_activation_stage.iterator, current_chunk_bytes
                                )
                        cute.arch.cp_async_bulk_commit_group()
                        if cutlass.const_expr(self.retired_gemm_trace and chunk_idx == 0):
                            if is_remote_token & (transfer_warp_idx == Int32(0)):
                                self.stamp_operand_event(2, trace_remote, 32)
                                trace_remote += Int32(1)
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        transfer_phase = transfer_phase ^ Int32(1)
                        if cutlass.const_expr(reuse_data_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                data_average_window = self._adaptive_pace(
                                    data_average_window, current_window, data_low_window, data_high_window
                                )
                        elif cutlass.const_expr(stateless_data_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                self._stateless_pace(Int32(current_window_unit), current_window)
                    iket.range_pop()

                if cutlass.const_expr(self.token_back_push_sf):
                    iket.range_push("token_back.push_sf")
                    local_sf_address = fc2_sf_pointer.toint() + Int64(pool_token_idx) * Int64(output_sf_bytes)
                    remote_sf = cute.make_tensor(
                        cute.make_ptr(
                            self._token_comm_args.pre_reduced_activation_sf.dtype,
                            self._token_comm_args.pre_reduced_activation_sf.iterator.toint() + peer_offset,
                            AddressSpace.gmem,
                            assumed_align=(self._token_comm_args.pre_reduced_activation_sf.iterator.max_alignment),
                        ),
                        self._token_comm_args.pre_reduced_activation_sf.layout,
                    )
                    destination_sf_row = remote_sf[Int64(metadata.src_token), destination_topk, None]
                    for chunk_idx in cutlass.range_constexpr(sf_chunk_count):
                        chunk_byte_offset = Int64(chunk_idx * sf_chunk_bytes)
                        chunk_bytes_this_round = min(sf_chunk_bytes, output_sf_bytes - chunk_idx * sf_chunk_bytes)
                        current_chunk_bytes = Int32(chunk_bytes_this_round)
                        current_window_unit = ceil_div(chunk_bytes_this_round * 2, 3)
                        stateless_sf_pacing_enabled = (
                            self.token_back_mode != "reuse_dispatch_warps"
                            and current_window_unit > self.minimum_pacing_window_cycles
                        )
                        round_start_clock = Int64(0)
                        if cutlass.const_expr(reuse_sf_pacing_enabled or stateless_sf_pacing_enabled):
                            if is_remote_token:
                                round_start_clock = read_clock64()
                            else:
                                round_start_clock = round_start_clock
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(worker_mbarrier, current_chunk_bytes)
                            tma_load_1d(
                                worker_sf_stage.iterator,
                                local_sf_address + chunk_byte_offset,
                                worker_mbarrier,
                                current_chunk_bytes,
                            )
                        cute.arch.mbarrier_wait(worker_mbarrier, transfer_phase)
                        destination_chunk = cute.make_ptr(
                            cutlass.Uint8,
                            destination_sf_row.iterator.toint() + chunk_byte_offset,
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            cp_async_bulk_s2g(destination_chunk, worker_sf_stage.iterator, current_chunk_bytes)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        transfer_phase = transfer_phase ^ Int32(1)
                        if cutlass.const_expr(reuse_sf_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                sf_average_window = self._adaptive_pace(
                                    sf_average_window, current_window, sf_low_window, sf_high_window
                                )
                        elif cutlass.const_expr(stateless_sf_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                self._stateless_pace(Int32(current_window_unit), current_window)
                    iket.range_pop()

                cute.arch.sync_warp()
                next_dense_token = self.next_token(next_dense_token, worker_count)

            expert_valid_begin = expert_valid_end
            local_expert = local_expert + Int32(1)
        # Each chunk above waits only until its bulk copy has read shared memory (wait_group.read); the
        # writes to the source ranks can still be in flight. The callers go on to the CTA tail barrier,
        # and the cross-rank barrier in reset_tail (fence.acq_rel.sys and red.add) does not complete
        # pending bulk writes, so a peer could leave it and read the returned rows or scales while they
        # are still being written. Drain them here, as StagedTokenCommDeterministic.token_back does.
        with cute.arch.elect_one():
            cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()
        if cutlass.const_expr(self.retired_gemm_trace):
            self.stamp_operand_event(4, transfer_warp_idx * Int32(2) + Int32(1), 1)
        iket.range_pop()

    @cute.jit
    def next_token(self, current_token: Int32, worker_count: cutlass.Constexpr[int] = 0) -> Int32:
        global_worker_count = worker_count or self.promised_launchable_sm_count * self.transfer_warp_count
        schedule_counter = None
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            schedule_counter = self._device_workspace.ptr(self.token_back_schedule_region)
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            claimed_token = Int32(0)
            if self._lane_idx == Int32(0):
                claimed_token = cute.arch.atomic_add(schedule_counter, Int32(1), sem="relaxed", scope="gpu")
            return Int32(cute.arch.shuffle_sync(claimed_token, Int32(0)))
        return current_token + global_worker_count

    @cute.jit
    def reset_tail(self) -> None:
        """Reset communication state with all configured token-in transfer warps."""
        transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
        iket.range_push("tail.nvlink_drain")
        self._nvlink_barrier.arrive_and_wait(
            self.transfer_thread_count,
            Int32(self.promised_launchable_sm_count),
            self._linear_cta_idx,
            transfer_thread_idx,
            prologue_grid_sync=True,
            epilogue_grid_sync=False,
        )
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
            prologue_grid_sync=False,
            epilogue_grid_sync=True,
        )
        iket.range_pop()
        if cutlass.const_expr(os.environ.get("MEGA_USE_NCU", "0") == "1"):
            iket.range_push("tail.ncu_finalize")
            self._nvlink_barrier.finalize(
                2,
                self.transfer_thread_count,
                Int32(self.promised_launchable_sm_count),
                self._linear_cta_idx,
                transfer_thread_idx,
            )
            iket.range_pop()


class _CtaSpMetadataPushRouter(_MetadataPushRouter):
    """Router of :class:`CtaSpTokenCommDeterministic`.

    * ``router_push_split`` warps share one expert's metadata push (strided 32-route rounds), capped at
      ``max_router_push_split`` and halved while the push grid would exceed ``promised_launchable_sm_count``.
      If even one warp per expert exceeds ``promised_launchable_sm_count``, the push grid is capped at
      ``promised_launchable_sm_count`` and each warp loops over multiple experts so every expert is covered.
      Multiple warps per expert distribute the remote stores across warps.
    * ``router_max_cta_capacity`` caps the per-CTA routed-token capacity (more, smaller data CTAs).
    * The ready waits poll with the whole warp (see ``wait_for_sizes_ready``).
    """

    max_router_push_split: ClassVar[int] = 8

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {**super().impl_desc_require(), "router_max_cta_capacity": OptionalRequirement(int)}

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        # Read before the base constructor, which sizes the grid through _router_launch_configuration.
        self.router_max_cta_capacity = int(impl_desc.get("router_max_cta_capacity", 16384))
        super().__init__(problem_desc, impl_desc)
        if self.input_dedup_mode != "off":
            raise ValueError("_CtaSpMetadataPushRouter does not implement input dedup.")

    def _router_push_launch_configuration(self) -> int:
        split = self.max_router_push_split
        while (
            split > 1
            and ceil_div(self.expert_count * split, self.router_warps_per_cta) > self.promised_launchable_sm_count
        ):
            split //= 2
        self.router_push_split = split
        return min(
            ceil_div(self.expert_count * self.router_push_split, self.router_warps_per_cta),
            self.promised_launchable_sm_count,
        )

    def _router_launch_configuration(self) -> Tuple[int, int]:
        def next_power_of_two(value: int) -> int:
            return 1 << (max(value, 1) - 1).bit_length()

        capacity = self.router_max_cta_capacity
        lane_count = self.router_warps_per_cta * 32
        if capacity & (capacity - 1) or not lane_count <= capacity <= 16384:
            raise ValueError(
                f"router_max_cta_capacity must be a power of two in [{lane_count}, 16384], got {capacity}."
            )
        routed_token_capacity = self.max_tokens_per_rank * self.topk
        minimum_cta_capacity = 2048
        maximum_cta_capacity = capacity
        maximum_data_cta_count = 128
        maximum_supported_tokens = maximum_cta_capacity * maximum_data_cta_count
        if routed_token_capacity > maximum_supported_tokens:
            raise NotImplementedError(f"The router supports at most {maximum_supported_tokens} routed tokens per rank.")
        cta_capacity = min(maximum_cta_capacity, next_power_of_two(max(routed_token_capacity, minimum_cta_capacity)))
        elements_per_lane = cta_capacity // (self.router_warps_per_cta * 32)
        data_cta_count = ceil_div(routed_token_capacity, cta_capacity)
        return elements_per_lane, data_cta_count

    @cute.jit
    def _push_expert_slice(
        self,
        global_push_warp: Int32,
        sizes_by_rank: cute.Tensor,
        source_expert_base: cute.Tensor,
        push_destination_base: cute.Tensor,
        source_metadata: cute.Pointer,
        destination_metadata_base: Int64,
        source_scores,
        destination_scores_base,
    ) -> None:
        if cutlass.const_expr(self.router_push_split == 1):
            global_expert = global_push_warp
            push_sub = Int32(0)
        else:
            global_expert = global_push_warp // Int32(self.router_push_split)
            push_sub = global_push_warp % Int32(self.router_push_split)
        if global_expert < Int32(self.expert_count):
            route_count = sizes_by_rank[self._router_local_rank, global_expert]
            source_begin = source_expert_base[global_expert]
            destination_begin = push_destination_base[global_expert]
            destination_rank = global_expert // Int32(self.experts_per_rank)
            if cutlass.const_expr(self.interleave_source_ranks):
                source_counts = [sizes_by_rank[r, global_expert] for r in range(self.world_size)]
            peer_offset = self._peer_rank_ptr_mapper.map(Int64(0), destination_rank, Int64(0))
            destination_metadata_address = destination_metadata_base + peer_offset
            if cutlass.const_expr(self.apply_topk_at_fc1):
                destination_scores_address = destination_scores_base + peer_offset
            route_round_count = (route_count + Int32(31)) // Int32(32)
            if cutlass.const_expr(self.router_push_split == 1):
                my_round_count = route_round_count
            else:
                my_round_count = (route_round_count - push_sub + Int32(self.router_push_split - 1)) // Int32(
                    self.router_push_split
                )
            for my_round in cutlass.range(my_round_count, unroll=1):
                route_round = (
                    Int32(my_round)
                    if cutlass.const_expr(self.router_push_split == 1)
                    else push_sub + Int32(my_round) * Int32(self.router_push_split)
                )
                route = Int32(route_round) * Int32(32) + self._router_lane_idx
                if route < route_count:
                    source_position = source_begin + route
                    destination_position = destination_begin + route
                    if cutlass.const_expr(self.interleave_source_ranks):
                        round_robin_offset = Int32(0)
                        for source_rank in cutlass.range_constexpr(self.world_size):
                            count = source_counts[source_rank]
                            round_robin_offset = round_robin_offset + cutlass.min(route, count)
                            if Int32(source_rank) < Int32(self._router_local_rank) and route < count:
                                round_robin_offset = round_robin_offset + Int32(1)
                        destination_position = destination_begin + round_robin_offset
                    physical_store = Int32(destination_position < Int32(self.effective_token_capacity))
                    metadata = cute.arch.load(source_metadata + source_position, cutlass.Int64)
                    stg_b64(
                        destination_metadata_address + Int64(destination_position) * Int64(TokenSrcMetadata.nbytes),
                        metadata,
                        physical_store,
                    )
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        score = cute.arch.load(source_scores + source_position, cutlass.Float32)
                        stg_f32(
                            destination_scores_address + Int64(destination_position) * Int64(4), score, physical_store
                        )

    @cute.jit
    def _router_push_metadata(self) -> None:
        block_thread_count = self.router_warps_per_cta * 32
        sorted_metadata_ready = self._device_workspace.ptr(self.sorted_metadata_ready_region)
        push_table_ready = self._device_workspace.ptr(self.push_table_ready_region)
        if self._router_thread_idx == Int32(0):
            while cute.arch.load(sorted_metadata_ready, Int32, sem="acquire", scope="gpu") != Int32(
                self.router_data_cta_count
            ):
                nanosleep(self.router_spin_cycles)
            while cute.arch.load(push_table_ready, Int32, sem="acquire", scope="gpu") != Int32(1):
                nanosleep(self.router_spin_cycles)
        cute.arch.sync_threads()

        sizes_by_rank = self._device_workspace.tensor(self.sizes_by_rank_region)
        source_expert_base = self._device_workspace.tensor(self.source_expert_base_region)
        push_destination_base = self._device_workspace.tensor(self.push_destination_base_region)
        source_metadata = self._device_workspace.ptr(self.sorted_metadata_region)
        destination_metadata_base = self._device_workspace.ptr(self.token_src_metadata_region).toint()
        source_scores = None
        destination_scores_base = None
        if cutlass.const_expr(self.apply_topk_at_fc1):
            source_scores = self._device_workspace.ptr(self.sorted_scores_region)
            destination_scores_base = self._device_workspace.ptr(self.fc1_topk_scores_region).toint()

        base_push_warp = self._router_linear_cta_idx * Int32(self.router_warps_per_cta) + self._router_warp_idx
        total_push_warps = self.router_push_cta_count * self.router_warps_per_cta
        push_warp_rounds = ceil_div(self.expert_count * self.router_push_split, total_push_warps)
        if cutlass.const_expr(push_warp_rounds == 1):
            self._push_expert_slice(
                base_push_warp,
                sizes_by_rank,
                source_expert_base,
                push_destination_base,
                source_metadata,
                destination_metadata_base,
                source_scores,
                destination_scores_base,
            )
        else:
            for push_round in cutlass.range(push_warp_rounds, unroll=1):
                self._push_expert_slice(
                    base_push_warp + Int32(push_round) * Int32(total_push_warps),
                    sizes_by_rank,
                    source_expert_base,
                    push_destination_base,
                    source_metadata,
                    destination_metadata_base,
                    source_scores,
                    destination_scores_base,
                )

        cute.arch.sync_threads()
        if self._router_thread_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        # Keep notifier threads behind the leader's system fence.
        cute.arch.sync_threads()
        metadata_ready_address = self._device_workspace.ptr(self.metadata_ready_region).toint()
        rank_round_count = ceil_div(self.world_size, block_thread_count)
        for rank_round in cutlass.range_constexpr(rank_round_count):
            destination_rank = Int32(rank_round * block_thread_count) + self._router_thread_idx
            if destination_rank < Int32(self.world_size):
                red_add_relaxed_sys_s32(
                    self._peer_rank_ptr_mapper.map(metadata_ready_address, destination_rank, Int64(0)), Int32(1)
                )

    @cute.jit
    def wait_for_sizes_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: Optional[int] = None) -> None:
        # Whole-warp poll with a redux.sync loop condition: a lane-0-only spin loop inside a
        # divergent region makes ptxas drop warp convergence for the entire kernel (every warp
        # role then compiles to ELECT + R2UR.BROADCAST, ~2x the MMA k-loop issue cost).
        eff_cycles = self.router_wait_spin_cycles if sleep_cycles is None else sleep_cycles
        sizes_ready = device_workspace.ptr(self.sizes_ready_region)
        target = Int32(self.published_sizes_ready_target)
        ready = cute.arch.warp_redux_sync(
            Int32(cute.arch.load(sizes_ready, Int32, sem="acquire", scope="gpu") == target), "min"
        )
        while ready == Int32(0):
            nanosleep(eff_cycles)
            ready = cute.arch.warp_redux_sync(
                Int32(cute.arch.load(sizes_ready, Int32, sem="acquire", scope="gpu") == target), "min"
            )

    @cute.jit
    def wait_for_metadata_ready(self, device_workspace: DeviceWorkspace, sleep_cycles: Optional[int] = None) -> None:
        # Whole-warp poll (see wait_for_sizes_ready).
        eff_cycles = self.router_wait_spin_cycles if sleep_cycles is None else sleep_cycles
        metadata_ready = device_workspace.ptr(self.metadata_ready_region)
        target = Int32(self.metadata_ready_target)
        ready = cute.arch.warp_redux_sync(
            Int32(cute.arch.load(metadata_ready, Int32, sem="acquire", scope="sys") == target), "min"
        )
        while ready == Int32(0):
            nanosleep(eff_cycles)
            ready = cute.arch.warp_redux_sync(
                Int32(cute.arch.load(metadata_ready, Int32, sem="acquire", scope="sys") == target), "min"
            )


class CtaSpTokenCommDeterministic(TokenCommDeterministic):
    """TokenCommDeterministic for the Rubin GLU CTA-Sp / comm-split MegaMoE (training forward).

    Adds, on top of the base class: dedicated communication CTAs (``comm_cta_count``, ``comm_warps``,
    ``comm_stage_depths``) and standalone-warp token-back, multi-stage token_in pulls (static schedule,
    prefetched routing records, dispatch prologue / streaming split), multi-stage token-back, the
    asynchronous tail and the ``_CtaSpMetadataPushRouter``. Input dedup, in-kernel top-k reduction and an
    external dispatch pool are not supported.
    """

    # Asynchronous tail (tail_async): per-step CTA arrivals and per-rank readiness counters
    # (entry s = steps rank s has finished; this rank's own entry is its own step count).
    # Never tail-reset.
    tail_arrive_region = "nvlink.token_comm.tail_arrive"
    tail_ready_flags_region = "nvlink.token_comm.tail_ready_flags"

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "token_padding_block": int,
            "sf_padding_block": int,
            "tokens_per_fc1_ready_slot": int,
            "fc2_done_signals_per_token_tile": int,
            "promised_launchable_sm_count": int,
            # Optional so existing component users keep the four-warp ABI.
            # Embedding kernels must still launch exactly this many transfer
            # warps and include them in their block-wide synchronization.
            "token_in_transfer_warp_count": OptionalRequirement(int),
            "token_in_flag_batch": int,
            "token_in_async_flags": OptionalRequirement(bool),
            "token_back_mode": str,
            "token_back_schedule_mode": str,
            # fc2_done per cluster token tile (fc1_ready slots) instead of per expert: token_back
            # pushes a token as soon as its own token tile's FC2 is done.
            "fc2_done_per_token_tile": OptionalRequirement(bool),
            # Replace the tail's cross-rank drain + publish barriers by local last-arriver reset and
            # per-rank readiness counters (see async_tail).
            "tail_async": OptionalRequirement(bool),
            # token_in: load the next pull's metadata while this one is in flight (serial and
            # pipelined paths).
            "token_in_prefetch_metadata": OptionalRequirement(bool),
            # True: the _CtaSpMetadataPushRouter (several warps per expert push, capped per-CTA
            # capacity); False (default): the base _MetadataPushRouter.
            "push_split_router": OptionalRequirement(bool),
            "router_max_cta_capacity": OptionalRequirement(int),
            # Per-transfer-warp token_in pipeline depth without comm CTAs (comm_stage_depths[0] wins).
            "token_in_stages": OptionalRequirement(int),
            # Only "static" (kept for callers that state it).
            "token_in_schedule_mode": OptionalRequirement(str),
            # Skip token-back's per-expert fc2_done spin: the routed FC2 ran in an earlier launch,
            # so stream order already covers it and nothing in this launch signals the counters.
            "skip_fc2_done_wait": OptionalRequirement(bool),
            "reduce_topk_in_kernel": bool,
            "drop_on_overflow": bool,
            "comm_cta_count": OptionalRequirement(int),
            "comm_warps": OptionalRequirement(tuple),
            "comm_stage_depths": OptionalRequirement(tuple),
            "token_back_chunk_bytes": OptionalRequirement(int),
            # Ring workspace: token blocks requested for the dispatch pool (None or 0: off). Token block b lives
            # in slot b % ring_token_blocks and keeps the slot until block b is retired by its per-block fc2_done
            # count; token_in pulls a row of block b >= ring_token_blocks only once block b - ring_token_blocks is
            # retired. The component decides whether the request is in effect (fewer rows than the worst case and
            # no more scale rows) and keeps the active slot count in self.ring_token_blocks.
            "ring_token_blocks": OptionalRequirement(Optional[int]),
            "token_in_active_warps": OptionalRequirement(int),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.world_size = problem_desc["world_size"]
        self.expert_count = problem_desc["expert_count"]
        self.topk = problem_desc["topk"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.max_recv_size_per_rank, self.data_token_capacity = resolve_receive_limit(
            problem_desc, raw_route_count=self.world_size * self.max_tokens_per_rank * self.topk
        )
        self.hidden_size = problem_desc["hidden_size"]
        self.quant_kind = problem_desc["quant_kind"]
        self.combine_format = problem_desc["combine_format"]
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]

        self.token_padding_block = impl_desc["token_padding_block"]
        self.sf_padding_block = impl_desc["sf_padding_block"]
        self.tokens_per_fc1_ready_slot = impl_desc["tokens_per_fc1_ready_slot"]
        self.fc2_done_signals_per_token_tile = impl_desc["fc2_done_signals_per_token_tile"]
        self.promised_launchable_sm_count = impl_desc["promised_launchable_sm_count"]
        self.transfer_warp_count = impl_desc.get(
            "token_in_transfer_warp_count", type(self).transfer_warp_count
        )
        self.transfer_thread_count = self.transfer_warp_count * 32
        self.token_in_flag_batch = impl_desc["token_in_flag_batch"]
        self.token_in_async_flags = impl_desc.get("token_in_async_flags", False)
        self.token_back_mode: TokenBackMode = impl_desc["token_back_mode"]
        self.token_back_schedule_mode: TokenBackScheduleMode = impl_desc["token_back_schedule_mode"]
        self.reduce_topk_in_kernel = impl_desc["reduce_topk_in_kernel"]
        if self.reduce_topk_in_kernel:
            raise NotImplementedError("CtaSpTokenCommDeterministic has no in-kernel top-k reduction.")
        # Fixed here (not configurable); inherited TokenCommDeterministic code reads them.
        self.external_dispatch_pool = False
        self.token_in_stage_split = False
        self._token_in_stage_chunk_count = 1
        self.drop_on_overflow = impl_desc["drop_on_overflow"]
        self.fc2_done_per_token_tile = bool(impl_desc.get("fc2_done_per_token_tile", False))
        # Requested ring size (None when absent); ring_token_blocks holds the active count once Router exists.
        self._requested_ring_token_blocks = impl_desc.get("ring_token_blocks")
        self.ring_token_blocks = 0
        self.tail_async = bool(impl_desc.get("tail_async") or False)
        # Per-transfer-warp token_in pipeline depth (comm_stage_depths[0] overrides); 1 = serial pull loop.
        self.token_in_stages = int(impl_desc.get("token_in_stages", 1))
        if self.token_in_stages not in (1, 2, 3, 4):
            raise ValueError(f"token_in_stages must be in [1, 4], got {self.token_in_stages}.")
        if impl_desc.get("token_in_schedule_mode", "static") != "static":
            raise ValueError("CtaSpTokenCommDeterministic supports only token_in_schedule_mode='static'.")
        self.skip_fc2_done_wait = bool(impl_desc.get("skip_fc2_done_wait", False))
        self.token_in_prefetch_metadata = bool(impl_desc.get("token_in_prefetch_metadata", False))

        comm_cta_count = impl_desc.get("comm_cta_count", 0)
        if (
            isinstance(comm_cta_count, bool)
            or not isinstance(comm_cta_count, int)
            or not 0 <= comm_cta_count < self.promised_launchable_sm_count
        ):
            raise ValueError(
                "comm_cta_count must be a nonnegative integer leaving at least one compute CTA."
            )
        self.cta_specialized = comm_cta_count > 0
        if self.cta_specialized:
            comm_warps = impl_desc.get("comm_warps")
            if (
                not isinstance(comm_warps, tuple)
                or len(comm_warps) != 2
                or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in comm_warps)
            ):
                raise ValueError(
                    "Dedicated communication CTAs require comm_warps as two positive integers."
                )
            self.dispatch_warp_count, self.combine_warp_count = comm_warps
            self.dispatch_warp_start = 0
            self.combine_warp_start = self.dispatch_warp_count
            self.dispatch_cta_count = comm_cta_count
            self.combine_cta_count = comm_cta_count
        else:
            self.dispatch_warp_start = 8
            self.combine_warp_start = 12 if self.token_back_mode == "standalone_warps" else 8
            self.dispatch_warp_count = self.transfer_warp_count
            self.combine_warp_count = self.transfer_warp_count
            self.dispatch_cta_count = self.promised_launchable_sm_count
            self.combine_cta_count = self.promised_launchable_sm_count
        default_depths = (self.token_in_stages, 1)
        self.comm_stage_depths = tuple(impl_desc.get("comm_stage_depths", default_depths))
        self.token_back_chunk_bytes = impl_desc.get("token_back_chunk_bytes", self.standalone_chunk_bytes)
        if "comm_stage_depths" in impl_desc:
            self.token_in_stages = int(self.comm_stage_depths[0])
            if self.token_in_stages not in (1, 2, 3, 4):
                raise ValueError(f"comm_stage_depths[0] must be in [1, 4], got {self.token_in_stages}.")
        self.token_in_active_warps = int(impl_desc.get("token_in_active_warps") or self.dispatch_warp_count)
        if not 1 <= self.token_in_active_warps <= self.dispatch_warp_count:
            raise ValueError(
                f"token_in_active_warps must be in [1, {self.dispatch_warp_count}], got {self.token_in_active_warps}."
            )
        if self.token_in_active_warps < self.dispatch_warp_count and self.token_in_stages != 1:
            raise ValueError("token_in_active_warps < dispatch_warp_count requires token_in_stages=1.")

        self._configure_dispatch_quantization(problem_desc, impl_desc)
        self._validate_configuration()
        if impl_desc.get("push_split_router", False):
            self._router = _CtaSpMetadataPushRouter(problem_desc, impl_desc)
        else:
            if "router_max_cta_capacity" in impl_desc:
                raise ValueError("router_max_cta_capacity needs push_split_router=True.")
            self._router = self.router_class(problem_desc, impl_desc)
        # The requested ring is in effect only when it shrinks data rows and does not grow scale rows.
        requested = self._requested_ring_token_blocks
        if (
            requested
            and requested * self.tokens_per_fc1_ready_slot < self.worst_case_token_count
            and requested * self.ring_sf_rows_per_block <= self.worst_case_sf_token_count
        ):
            self.ring_token_blocks = requested
        # Inherited code reads these; the router rejects input dedup, so they keep their defaults.
        self.interleave_source_ranks = self._router.interleave_source_ranks
        self.input_dedup_mode = self._router.input_dedup_mode
        self.input_dedup_store_mode = self._router.input_dedup_store_mode
        self.input_dedup_order = self._router.input_dedup_order
        self._nvlink_barrier = NvlinkBarrier(world_size=self.world_size, barrier_id=self.grid_sync_barrier_id)
        self._device_workspace = None
        self._token_comm_args = None
        self._local_rank = None
        self._linear_cta_idx = None
        self._transfer_warp_idx = None
        self._lane_idx = None
        self._dispatch_warp_idx = None
        self._combine_warp_idx = None
        self._dispatch_worker_idx = None
        self._combine_worker_idx = None

    @property
    def dispatch_stage_depth(self) -> int:
        return self.token_in_stages

    @property
    def combine_stage_depth(self) -> int:
        return int(self.comm_stage_depths[1])

    @property
    def combine_output_token_bytes(self) -> int:
        return self.hidden_size * int(self.combine_format.act_dtype.width) // 8

    def _validate_configuration(self) -> None:
        super()._validate_configuration()
        # A requested ring is validated as a ring whatever the problem size (before Router resolves in-effect).
        requested = self._requested_ring_token_blocks
        if requested is not None and (type(requested) is not int or requested < 0):
            raise ValueError(f"ring_token_blocks must be a non-negative int or None, got {requested!r}.")
        if requested:
            if self.dispatch_stage_depth != 1 or self.combine_stage_depth != 1:
                raise NotImplementedError(
                    f"The ring workspace requires comm_stage_depths=(1, 1), got {self.comm_stage_depths}."
                )
            if not self.token_back_enabled:
                raise ValueError(
                    "The ring workspace requires fc2_done (token_back_enabled): epi_warps with a non-quantized "
                    "combine format has no FC2 completion count to retire a block."
                )
            if not self.fc2_done_per_token_tile or self.skip_fc2_done_wait:
                raise ValueError(
                    "The ring workspace requires fc2_done_per_token_tile=True and skip_fc2_done_wait=False."
                )
            if self.tokens_per_fc1_ready_slot % 128 != 0:
                raise ValueError(
                    "The ring workspace requires tokens_per_fc1_ready_slot to be a multiple of 128, "
                    f"got {self.tokens_per_fc1_ready_slot}."
                )
        if self.token_back_enabled and self.combine_stage_depth > 1:
            if self.token_back_schedule_mode != "static":
                raise ValueError("Multi-stage token-back requires static scheduling.")
            if self.combine_format.is_quantized:
                if self.combine_sf_row_bytes > self.token_back_chunk_bytes:
                    raise ValueError("Multi-stage token-back needs the scale row to fit one chunk.")

    @property
    def combine_sf_row_bytes(self) -> int:
        return self.combine_sf_hidden_padded * int(self.combine_format.scale_dtype.width) // 8

    @property
    def token_back_data_chunk_count(self) -> int:
        """Data chunks per token on the multi-stage token-back path."""
        return ceil_div(self.combine_output_token_bytes, self.token_back_chunk_bytes)

    @property
    def token_back_chunks_per_token(self) -> int:
        """Multi-stage token-back chunks per token: the data chunks, then one scale-row chunk."""
        return self.token_back_data_chunk_count + (1 if self.token_back_push_sf else 0)

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        self._router.register_device_workspace(workspace)
        self._register_main_workspace(workspace)
        self._nvlink_barrier.register_device_workspace(workspace)
        if self.tail_async:
            for name, space, count in (
                (self.tail_arrive_region, "local", 1),
                (self.tail_ready_flags_region, "shared", self.world_size),
            ):
                workspace.register(
                    name, cutlass.Int32, (count,), buffer_space=space, byte_alignment=16,
                    reset="zero_on_first_allocate",
                )

    def tail_ready_flags_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        """This rank's readiness counters, one per source rank (tail_async)."""
        return device_workspace.tensor(self.tail_ready_flags_region)

    @cute.jit
    def async_tail(self, lane_idx: Int32, cta_count: Int32) -> None:
        """Tail without cross-rank barriers; one warp per CTA, after the CTA's work is done.

        Every CTA arrives on a local counter and leaves. The last one zeroes the tail-reset
        space and then raises every rank's readiness counter for this rank.

        Safe without waiting for the peers: the only remote writes into this rank's tail space
        are the Router's (sizes / readiness), which this rank's dispatch already waited for; and a
        peer's next-step Router writes only after that peer's TopK saw this rank's readiness,
        which is raised after the reset. The TopK waits for every rank's readiness instead of
        the old drain (every peer's token_back into this rank has landed).
        """
        dw = self._device_workspace
        arrive = dw.ptr(self.tail_arrive_region)
        old = Int32(0)
        if lane_idx == Int32(0):
            # acq_rel: releases this CTA's work (ordered by the caller's CTA barrier) and, for
            # the last arriver, acquires every other CTA's.
            old = cute.arch.atomic_add(arrive, Int32(1), sem="acq_rel", scope="gpu")
        old = cute.arch.shuffle_sync(old, Int32(0))
        if old == cta_count - Int32(1):
            dw.reset_tail_space("shared", lane_idx, 32)
            dw.reset_tail_space("local", lane_idx, 32)
            cute.arch.sync_warp()
            if lane_idx == Int32(0):
                # Next step's arrivals start after this kernel ends.
                cute.arch.atomic_add(arrive, Int32(0) - cta_count, sem="relaxed", scope="gpu")
                # One thread publishes: the warp barrier above orders the other lanes' resets
                # before this one system fence, which then releases every relaxed raise below
                # (a release per raise would pay one system fence each).
                cute.arch.fence_acq_rel_sys()
                flags_address = dw.ptr(self.tail_ready_flags_region).toint()
                for rank in cutlass.range_constexpr(self.world_size):
                    peer_flag = self._token_comm_args.peer_rank_ptr_mapper.map(
                        flags_address, Int32(rank), Int64(self._local_rank) * Int64(4)
                    )
                    red_add_relaxed_sys_s32(peer_flag, Int32(1))
            cute.arch.sync_warp()

    @cute.jit
    def assign_device_members(
        self,
        *,
        device_workspace: DeviceWorkspace,
        token_comm_args: TokenCommArgs,
        local_rank: Int32,
        linear_cta_idx: Int32,
        dispatch_cta_ordinal: Optional[Int32] = None,
        combine_cta_ordinal: Optional[Int32] = None,
    ) -> None:
        if cutlass.const_expr(
            self.cta_specialized and (dispatch_cta_ordinal is None or combine_cta_ordinal is None)
        ):
            raise ValueError("Specialized token communication requires explicit dispatch and combine CTA ordinals.")
        if cutlass.const_expr(token_comm_args.fc1_activation_pool is not None):
            raise ValueError("CtaSpTokenCommDeterministic owns its dispatch pool; fc1_activation_pool must be None.")
        self._device_workspace = device_workspace
        self._token_comm_args = token_comm_args
        self._local_rank = local_rank
        self._linear_cta_idx = linear_cta_idx
        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        transfer_thread_idx = thread_idx % Int32(self.transfer_thread_count)
        self._transfer_warp_idx = cute.arch.make_warp_uniform(transfer_thread_idx // Int32(32))
        self._lane_idx = transfer_thread_idx % Int32(32)
        self._dispatch_warp_idx, self._dispatch_worker_idx = _worker_coordinates(
            self.dispatch_warp_start,
            self.dispatch_warp_count,
            warp_idx,
            self._transfer_warp_idx,
            linear_cta_idx,
            dispatch_cta_ordinal,
        )
        self._combine_warp_idx, self._combine_worker_idx = _worker_coordinates(
            self.combine_warp_start,
            self.combine_warp_count,
            warp_idx,
            self._transfer_warp_idx,
            linear_cta_idx,
            combine_cta_ordinal,
        )
        self._nvlink_barrier.assign_device_members(device_workspace, token_comm_args.peer_rank_ptr_mapper)

    def remove_device_members(self) -> None:
        super().remove_device_members()
        self._dispatch_warp_idx = None
        self._combine_warp_idx = None
        self._dispatch_worker_idx = None
        self._combine_worker_idx = None

    @property
    def fc2_done_slot_count(self) -> int:
        """One fc2_done counter per cluster token tile with fc2_done_per_token_tile, else per expert."""
        return self.max_fc1_ready_slot_count if self.fc2_done_per_token_tile else self.experts_per_rank

    @property
    def ring_enabled(self) -> bool:
        """True when the ring workspace is in effect (ring_token_blocks > 0)."""
        return self.ring_token_blocks > 0

    @property
    def ring_sf_rows_per_block(self) -> int:
        """Scale rows of one ring slot: the token block rounded up to whole 128-row scale atoms."""
        return round_up(self.tokens_per_fc1_ready_slot, 128)

    @property
    def fc1_pool_token_count(self) -> int:
        """Rows of the dispatch pool: the worst case, or ring_token_blocks token blocks with a ring workspace."""
        if self.ring_enabled:
            return self.ring_token_blocks * self.tokens_per_fc1_ready_slot
        return self.worst_case_token_count

    @property
    def fc1_pool_sf_token_count(self) -> int:
        """Scale rows of the dispatch pool; with a ring workspace every slot owns whole 128-row scale atoms."""
        if self.ring_enabled:
            return self.ring_token_blocks * self.ring_sf_rows_per_block
        return self.worst_case_sf_token_count

    def register_smem_regions(self, workspace: SmemWorkspace) -> None:
        stages = self.token_in_stages
        workspace.register_mbarrier(
            self.token_in_mbarrier_region, self.dispatch_warp_count * stages
        )
        if self.token_back_enabled:
            workspace.register_mbarrier(
                self.token_back_mbarrier_region,
                self.combine_warp_count * self.combine_stage_depth,
            )
        workspace.register_tensor(
            self.expert_sizes_smem_region, cutlass.Int32, (self.experts_per_rank,), byte_alignment=16
        )
        transfer_overlay = workspace.create_overlay("nvlink.token_comm.main_smem.transfer")
        self._register_token_in_staging(transfer_overlay.add_lifetime("token_in"))
        if not self.token_back_enabled:
            return

        if self.token_back_mode == "standalone_warps":
            token_back_lifetime = workspace.create_overlay(
                "nvlink.token_comm.main_smem.standalone_token_back"
            ).add_lifetime("token_back")
        else:
            token_back_lifetime = transfer_overlay.add_lifetime("token_back")
        self._register_token_back_staging(token_back_lifetime)

    def _register_token_in_staging(self, token_in_lifetime) -> None:
        stages = self.token_in_stages
        warp_slots = self.token_in_active_warps
        token_in_lifetime.register_tensor(
            self.token_in_activation_smem_region,
            self.activation_dtype,
            (warp_slots, stages, self.hidden_size),
            byte_alignment=16,
        )
        if self.activation_is_quantized:
            sf_padded = self.activation_sf_hidden_padded
            token_in_lifetime.register_tensor(
                self.token_in_sf_smem_region,
                self.activation_sf_dtype,
                (warp_slots, stages, (self.activation_sf_vector_size, sf_padded)),
                stride=(stages * sf_padded, sf_padded, (0, 1)),
                byte_alignment=16,
            )

    def _register_token_back_staging(self, token_back_lifetime) -> None:
        if not self.token_back_enabled:
            return
        if self.token_back_mode == "standalone_warps":
            available_bytes_per_warp = self.token_back_chunk_bytes
        else:
            activation_bytes = self.bytes_per_token
            sf_bytes = (
                self.activation_sf_hidden_padded * int(self.activation_sf_dtype.width) // 8
                if self.activation_is_quantized
                else 0
            )
            available_bytes_per_warp = activation_bytes + sf_bytes

        if self.token_back_push_data:
            bytes_per_output_token = self.hidden_size * int(self.combine_format.act_dtype.width) // 8
            if self.token_back_mode == "standalone_warps":
                chunk_bytes = self.token_back_chunk_bytes
            elif available_bytes_per_warp < bytes_per_output_token:
                chunk_bytes = self.bytes_per_token
            else:
                chunk_bytes = bytes_per_output_token
            if self.token_back_mode != "standalone_warps" and bytes_per_output_token % chunk_bytes != 0:
                raise ValueError("Token-back data chunk bytes must divide one row.")
            chunk_elements = chunk_bytes * 8 // int(self.combine_format.act_dtype.width)
            shape = (
                (self.combine_warp_count, chunk_elements)
                if self.combine_stage_depth == 1
                else (self.combine_warp_count, self.combine_stage_depth, chunk_elements)
            )
            token_back_lifetime.register_tensor(
                self.token_back_activation_smem_region,
                self.combine_format.act_dtype,
                shape,
                byte_alignment=16,
            )
        if self.token_back_push_sf:
            sf_row_bytes = self.combine_sf_hidden_padded * int(self.combine_format.scale_dtype.width) // 8
            if sf_row_bytes > available_bytes_per_warp:
                raise ValueError("Token-back scale row exceeds its per-warp stage.")
            token_back_lifetime.register_tensor(
                self.token_back_sf_smem_region,
                self.combine_format.scale_dtype,
                (self.combine_warp_count, (self.combine_format.scale_block, self.combine_sf_hidden_padded)),
                stride=(self.combine_sf_hidden_padded, (0, 1)),
                byte_alignment=16,
            )

    @cute.jit
    def _token_in_issue_one(
        self,
        pull_round,
        stage,
        next_dense_token,
        global_warp_count,
        expert_valid_begin,
        pool_expert_base,
        token_metadata_pointer,
        token_in_activation,
        token_in_sf,
        stage_mbar_base,
        activation_bytes,
        activation_sf_bytes,
        metadata=None,
    ) -> None:
        """Issue one remote token load into a warp-local pipeline stage (``metadata`` = prefetched record)."""
        transfer_warp_idx = self._dispatch_warp_idx
        if cutlass.const_expr(metadata is None):
            metadata = self._token_in_load_metadata(
                pull_round, next_dense_token, global_warp_count, expert_valid_begin, pool_expert_base,
                token_metadata_pointer,
            )
        peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
        remote_activation_address = (
            self._token_comm_args.activation.iterator.toint()
            + peer_offset
            + Int64(metadata.src_token) * Int64(self.bytes_per_token)
        )
        remote_sf = cute.make_tensor(
            cute.make_ptr(
                self._token_comm_args.activation_sf.dtype,
                self._token_comm_args.activation_sf.iterator.toint() + peer_offset,
                AddressSpace.gmem,
                assumed_align=(self._token_comm_args.activation_sf.iterator.max_alignment),
            ),
            self._token_comm_args.activation_sf.layout,
        )
        remote_sf_row = remote_sf[Int64(metadata.src_token), None]
        stage_mbarrier = stage_mbar_base + stage
        stage_activation = token_in_activation[transfer_warp_idx, stage, None]
        stage_sf = token_in_sf[transfer_warp_idx, stage, (None, None)]
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                stage_mbarrier, Int32(activation_bytes + activation_sf_bytes)
            )
            tma_load_1d(
                stage_activation.iterator,
                Int64(remote_activation_address),
                stage_mbarrier,
                Int32(activation_bytes),
            )
            tma_load_1d(stage_sf.iterator, remote_sf_row.iterator, stage_mbarrier, Int32(activation_sf_bytes))
        cute.arch.sync_warp()

    @cute.jit
    def _token_in_load_metadata(
        self, pull_round, next_dense_token, global_warp_count, expert_valid_begin, pool_expert_base,
        token_metadata_pointer,
    ):
        """Routing record (source rank / token) of the pull issued in ``pull_round``."""
        dense_token_idx = next_dense_token + pull_round * global_warp_count
        pool_token_idx = pool_expert_base + dense_token_idx - expert_valid_begin
        return TokenSrcMetadata.load(
            token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
        )

    @cute.jit
    def _token_in_store_one(
        self,
        pull_round,
        stage,
        phase,
        next_dense_token,
        global_warp_count,
        expert_valid_begin,
        expert_sf_begin,
        expert_ready_slot_begin,
        pool_expert_base,
        token_in_activation,
        token_in_sf,
        stage_mbar_base,
        activation_bytes,
        sf_copy_atom,
        fc1_activation_pointer,
        fc1_activation_sf,
        fc1_ready_counter,
        flag_tracker,
    ):
        """Wait for one issued stage, store it to the local pools, and publish readiness."""
        transfer_warp_idx = self._dispatch_warp_idx
        lane_idx = self._lane_idx
        cute.arch.mbarrier_wait(stage_mbar_base + stage, phase)
        dense_token_idx = next_dense_token + pull_round * global_warp_count
        token_in_expert = dense_token_idx - expert_valid_begin
        pool_token_idx = pool_expert_base + token_in_expert
        sf_token_idx = expert_sf_begin + token_in_expert
        ready_slot_idx = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)
        stage_activation = token_in_activation[transfer_warp_idx, stage, None]
        stage_sf = token_in_sf[transfer_warp_idx, stage, (None, None)]

        destination_activation = cute.make_ptr(
            self.activation_dtype,
            fc1_activation_pointer.toint() + Int64(pool_token_idx) * Int64(self.bytes_per_token),
            AddressSpace.gmem,
            assumed_align=16,
        )
        with cute.arch.elect_one():
            cp_async_bulk_s2g(destination_activation, stage_activation.iterator, Int32(activation_bytes))
        cute.arch.sync_warp()
        cute.arch.cp_async_bulk_commit_group()

        sf_copy_elements = 4
        source_sf_vectors = cute.zipped_divide(cute.slice_(stage_sf, (0, None)), (sf_copy_elements,))
        destination_sf_row = fc1_activation_sf[Int64(sf_token_idx), ((None, None), None)]
        destination_sf_values = cute.group_modes(cute.slice_(destination_sf_row, (0, None, None)), 0, 2)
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

        # The FC1 GEMM TMA-loads a row once a flag covering it is visible. .read only means the bulk store has
        # read the stage, so a row whose accumulate() publishes waits for the stores to complete, which also
        # completes the batch's earlier rows.
        if flag_tracker.publishes_on_accumulate(Int32(0), self.token_in_flag_batch):
            cute.arch.cp_async_bulk_wait_group(0)
        else:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()
        ready_address = (fc1_ready_counter + ready_slot_idx).toint()
        flag_tracker = flag_tracker.accumulate(Int32(0), self.token_in_flag_batch, ready_address)
        cute.arch.sync_warp()
        return flag_tracker

    @cute.jit
    def _token_in_pipelined(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        owned_sizes: cute.Tensor,
        pool_expert_bases: cute.Tensor,
        token_metadata_pointer: cute.Pointer,
        global_warp_idx: Int32,
        global_warp_count: Int32,
        prologue_experts: Optional[int] = None,
        streaming_cta_count: Optional[int] = None,
    ) -> None:
        """Pull payloads with ``token_in_stages`` remote loads in flight per transfer warp.

        Same token assignment, pool layout and readiness publication as the serial
        loop in ``token_in``; only the issue/store overlap differs.
        """
        transfer_warp_idx = self._dispatch_warp_idx
        lane_idx = self._lane_idx
        stages = self.token_in_stages
        iket.range_push("token_in.pull_payload")
        token_in_mbarriers = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base)
        token_in_activation = smem_workspace.tensor(self.token_in_activation_smem_region, smem_base)
        token_in_sf = smem_workspace.tensor(self.token_in_sf_smem_region, smem_base)
        stage_mbar_base = token_in_mbarriers + transfer_warp_idx * Int32(stages)

        fc1_activation_pointer = self._device_workspace.ptr(self.fc1_activation_region)
        fc1_activation_sf = self.fc1_activation_sf_tensor(self._device_workspace)
        fc1_ready_counter = self._device_workspace.ptr(self.fc1_ready_region)
        activation_bytes = (
            cute.cosize(token_in_activation[transfer_warp_idx, 0, None]) * int(self.activation_dtype.width) // 8
        )
        activation_sf_bytes = (
            cute.cosize(token_in_sf[transfer_warp_idx, 0, (None, None)])
            * int(self.activation_sf_dtype.width)
            // 8
        )
        sf_copy_atom = _copy_atom(self.activation_sf_dtype, 4 * int(self.activation_sf_dtype.width))

        expert_limit = Int32(self.experts_per_rank)
        if cutlass.const_expr(prologue_experts is not None and streaming_cta_count is not None):
            expert_limit = Int32(prologue_experts)
            if self._linear_cta_idx < Int32(streaming_cta_count):
                expert_limit = Int32(self.experts_per_rank)

        active_warp_count = global_warp_count
        next_dense_token = global_warp_idx
        expert_valid_begin = Int32(0)
        expert_sf_begin = Int32(0)
        expert_ready_slot_begin = Int32(0)
        flag_tracker = make_flag_batch_tracker(
            use_async=self.token_in_async_flags,
            flag_address=Int64(0),
            accumulated_flags=Int32(0),
            phase=Int32(0),
            thread_idx=lane_idx,
        )

        local_expert = Int32(0)
        while local_expert < expert_limit:
            if cutlass.const_expr(prologue_experts is not None and streaming_cta_count is not None):
                if local_expert == Int32(prologue_experts):
                    active_warp_count = Int32(streaming_cta_count * self.dispatch_warp_count)
                    next_dense_token = expert_valid_begin + global_warp_idx
            expert_token_count = owned_sizes[local_expert]
            pool_expert_base = pool_expert_bases[local_expert]
            expert_valid_end = expert_valid_begin + expert_token_count
            pull_count = Int32(0)
            if next_dense_token < expert_valid_end:
                pull_count = (expert_valid_end - next_dense_token + active_warp_count - Int32(1)) // active_warp_count

            # Every stage issued for the previous expert has been waited on, so the
            # barriers are quiescent; re-arm them so phases restart at 0 per expert.
            if lane_idx == Int32(0):
                for stage in cutlass.range_constexpr(stages):
                    cute.arch.mbarrier_init(stage_mbar_base + Int32(stage), 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()

            issue_ctx = (
                next_dense_token,
                active_warp_count,
                expert_valid_begin,
                pool_expert_base,
                token_metadata_pointer,
                token_in_activation,
                token_in_sf,
                stage_mbar_base,
                activation_bytes,
                activation_sf_bytes,
            )
            for prologue_stage in cutlass.range_constexpr(stages):
                if Int32(prologue_stage) < pull_count:
                    self._token_in_issue_one(Int32(prologue_stage), Int32(prologue_stage), *issue_ctx)
            for pull_round in cutlass.range(pull_count, unroll=1):
                stage = Int32(pull_round) % Int32(stages)
                phase = (Int32(pull_round) // Int32(stages)) & Int32(1)
                if cutlass.const_expr(self.token_in_prefetch_metadata):
                    # Start the refill's routing-record load now so its latency hides behind this
                    # round's wait and pool store (clamped to a valid round; used only if issued).
                    prefetch_metadata = self._token_in_load_metadata(
                        cutlass.min(Int32(pull_round) + Int32(stages), pull_count - Int32(1)),
                        next_dense_token, active_warp_count, expert_valid_begin, pool_expert_base,
                        token_metadata_pointer,
                    )
                flag_tracker = self._token_in_store_one(
                    Int32(pull_round),
                    stage,
                    phase,
                    next_dense_token,
                    active_warp_count,
                    expert_valid_begin,
                    expert_sf_begin,
                    expert_ready_slot_begin,
                    pool_expert_base,
                    token_in_activation,
                    token_in_sf,
                    stage_mbar_base,
                    activation_bytes,
                    sf_copy_atom,
                    fc1_activation_pointer,
                    fc1_activation_sf,
                    fc1_ready_counter,
                    flag_tracker,
                )
                # The store above drained this stage's SMEM (bulk-copy read wait), so
                # it can take the pull ``stages`` rounds ahead.
                prefetch_round = Int32(pull_round) + Int32(stages)
                if prefetch_round < pull_count:
                    if cutlass.const_expr(self.token_in_prefetch_metadata):
                        self._token_in_issue_one(prefetch_round, stage, *issue_ctx, metadata=prefetch_metadata)
                    else:
                        self._token_in_issue_one(prefetch_round, stage, *issue_ctx)

            next_dense_token = next_dense_token + pull_count * active_warp_count
            expert_valid_begin = expert_valid_end
            expert_sf_begin = expert_sf_begin + (
                (expert_token_count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)
            ) * Int32(self.sf_padding_block)
            expert_ready_slot_begin = expert_ready_slot_begin + (
                (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1))
                // Int32(self.tokens_per_fc1_ready_slot)
            )
            local_expert = local_expert + Int32(1)

        # The tail flush publishes a batch that never filled.
        if cutlass.const_expr(self.token_in_flag_batch > 1):
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.sync_warp()
        flag_tracker.fire()
        cute.arch.sync_warp()
        iket.range_pop()

    @cute.jit
    def _ring_row(self, ready_slot_idx: Int32, token_in_expert: Int32) -> Int32:
        """Row of a token inside its ring slot: block % ring_token_blocks, keeping its row inside the block."""
        if cutlass.const_expr(self.ring_token_blocks > 0 and (self.ring_token_blocks & (self.ring_token_blocks - 1)) == 0):
            slot = ready_slot_idx & Int32(self.ring_token_blocks - 1)
        else:
            slot = ready_slot_idx % Int32(self.ring_token_blocks)
        if cutlass.const_expr((self.tokens_per_fc1_ready_slot & (self.tokens_per_fc1_ready_slot - 1)) == 0):
            in_block = token_in_expert & Int32(self.tokens_per_fc1_ready_slot - 1)
        else:
            in_block = token_in_expert % Int32(self.tokens_per_fc1_ready_slot)
        return slot * Int32(self.tokens_per_fc1_ready_slot) + in_block

    @cute.jit
    def _previous_occupant_retired(self, block: Int32) -> Boolean:
        """Has FC2 finished for the block that held this block's ring slot before it? One whole-warp look."""
        arrived = cute.arch.load(
            self._device_workspace.element_ptr(self.fc2_done_region, block - Int32(self.ring_token_blocks)),
            Int32,
            sem="acquire",
            scope="gpu",
        )
        return (
            cute.arch.warp_redux_sync(
                Int32(arrived >= Int32(self.fc2_done_signals_per_token_tile)), "min"
            )
            != Int32(0)
        )

    @cute.jit
    def token_in(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        prologue_experts: Optional[int] = None,
        streaming_cta_count: Optional[int] = None,
    ) -> None:
        """Wait for pushed metadata, then pull activation payloads into local pools."""
        transfer_warp_idx = self._dispatch_warp_idx
        lane_idx = self._lane_idx
        dispatch_thread_count = self.dispatch_warp_count * 32
        global_warp_idx = self._dispatch_worker_idx
        global_warp_count = Int32(self.dispatch_cta_count * self.dispatch_warp_count)

        sizes = self._router.sizes_tensor(self._device_workspace)
        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)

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
        size_copy_rounds = ceil_div(size_vector_count, dispatch_thread_count)
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
        for size_copy_round in cutlass.range_constexpr(size_copy_rounds):
            vector_idx = Int32(size_copy_round * dispatch_thread_count) + transfer_thread_idx
            if vector_idx < Int32(size_vector_count):
                cute.copy(
                    size_copy_atom, source_size_vectors[None, vector_idx], destination_size_vectors[None, vector_idx]
                )
        cute.arch.cp_async_commit_group()
        iket.range_pop()

        iket.range_push("token_in.wait_metadata_ready")
        self._router.wait_for_metadata_ready(self._device_workspace)
        # The peers' rows this flag publishes were written with generic stores; token_in pulls them below
        # with TMA (async proxy), so the acquire is followed by a proxy fence, as the router's size exchange does.
        cute.arch.fence_proxy("async.global")
        iket.range_pop()

        cute.arch.cp_async_wait_group(0)
        iket.range_push("token_in.size_barrier")
        token_in_size_barrier = pipeline.NamedBarrier(
            barrier_id=self.token_in_size_barrier_id, num_threads=dispatch_thread_count
        )
        token_in_size_barrier.arrive_and_wait()
        iket.range_pop()
        if cutlass.const_expr(not self.cta_specialized and self.token_back_mode == "standalone_warps"):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id, num_threads=2 * self.transfer_thread_count
            )
            sizes_ready_barrier.arrive()

        expert_limit = Int32(self.experts_per_rank)
        if cutlass.const_expr(self.token_in_stages > 1):
            self._token_in_pipelined(
                smem_workspace,
                smem_base,
                owned_sizes,
                pool_expert_bases,
                token_metadata_pointer,
                global_warp_idx,
                global_warp_count,
                prologue_experts=prologue_experts,
                streaming_cta_count=streaming_cta_count,
            )
        if cutlass.const_expr(self.token_in_stages == 1):
            iket.range_push("token_in.pull_payload")
            token_in_mbarriers = smem_workspace.ptr(self.token_in_mbarrier_region, smem_base)
            token_in_activation = smem_workspace.tensor(self.token_in_activation_smem_region, smem_base)
            stage_warp_idx = (
                cutlass.min(transfer_warp_idx, Int32(self.token_in_active_warps - 1))
                if cutlass.const_expr(self.token_in_active_warps < self.dispatch_warp_count)
                else transfer_warp_idx
            )
            warp_mbarrier = token_in_mbarriers + transfer_warp_idx
            warp_activation_stage = token_in_activation[stage_warp_idx, 0, None]
            if cutlass.const_expr(self.activation_is_quantized):
                token_in_sf = smem_workspace.tensor(self.token_in_sf_smem_region, smem_base)
                warp_sf_stage = token_in_sf[stage_warp_idx, 0, (None, None)]
            if lane_idx == Int32(0) and transfer_warp_idx < Int32(self.token_in_active_warps):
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

            if cutlass.const_expr(prologue_experts is not None and streaming_cta_count is not None):
                expert_limit = Int32(prologue_experts)
                if self._linear_cta_idx < Int32(streaming_cta_count):
                    expert_limit = Int32(self.experts_per_rank)

            if cutlass.const_expr(self.token_in_active_warps < self.dispatch_warp_count):
                if transfer_warp_idx >= Int32(self.token_in_active_warps):
                    expert_limit = Int32(0)
                effective_global_warp_idx = (
                    (global_warp_idx // Int32(self.dispatch_warp_count)) * Int32(self.token_in_active_warps)
                    + transfer_warp_idx
                )
                active_warp_count = Int32(self.dispatch_cta_count * self.token_in_active_warps)
                next_dense_token = effective_global_warp_idx
            else:
                effective_global_warp_idx = global_warp_idx
                active_warp_count = global_warp_count
                next_dense_token = global_warp_idx
            expert_valid_begin = Int32(0)
            if cutlass.const_expr(self.activation_is_quantized):
                expert_sf_begin = Int32(0)
            expert_ready_slot_begin = Int32(0)
            pull_phase = Int32(0)
            flag_tracker = make_flag_batch_tracker(
                use_async=self.token_in_async_flags,
                flag_address=Int64(0),
                accumulated_flags=Int32(0),
                phase=Int32(0),
                thread_idx=lane_idx,
            )

            local_expert = Int32(0)

            while local_expert < expert_limit:
                if cutlass.const_expr(prologue_experts is not None and streaming_cta_count is not None):
                    if local_expert == Int32(prologue_experts):
                        active_warp_count = Int32(streaming_cta_count * self.token_in_active_warps)
                        next_dense_token = expert_valid_begin + effective_global_warp_idx
                expert_token_count = owned_sizes[local_expert]
                pool_expert_base = pool_expert_bases[local_expert]
                expert_valid_end = expert_valid_begin + expert_token_count

                # Metadata prefetch: the next token's routing record is loaded while this token's
                # remote pull is in flight (removes one dependent global load per token).
                prefetched_metadata = Int64(0)
                if cutlass.const_expr(self.token_in_prefetch_metadata):
                    if next_dense_token < expert_valid_end:
                        prefetched_metadata = Int64(cute.arch.load(
                            TokenSrcMetadata._pointer(
                                token_metadata_pointer.toint()
                                + Int64(pool_expert_base + next_dense_token - expert_valid_begin)
                                * Int64(TokenSrcMetadata.nbytes)
                            ),
                            Int64,
                            scope="gpu",
                        ))

                while next_dense_token < expert_valid_end:
                    dense_token_idx = next_dense_token
                    token_in_expert = dense_token_idx - expert_valid_begin
                    pool_token_idx = pool_expert_base + token_in_expert
                    ready_slot_idx = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)
                    pool_row_idx = pool_token_idx
                    if cutlass.const_expr(self.ring_enabled):
                        # Keep loop-carried variable order (prefetched_metadata, pull_phase, flag_tracker,
                        # next_dense_token) identical when ring_enabled is False so the off-path binary is unchanged.
                        prefetched_metadata = prefetched_metadata
                        pull_phase = pull_phase
                        pool_row_idx = self._ring_row(ready_slot_idx, token_in_expert)
                        if ready_slot_idx >= Int32(self.ring_token_blocks):
                            retired = self._previous_occupant_retired(ready_slot_idx)
                            if not retired:
                                if cutlass.const_expr(self.token_in_flag_batch > 1):
                                    # Publish held ready flags before sleeping: the block we wait for may need them.
                                    cute.arch.cp_async_bulk_wait_group(0)
                                    cute.arch.sync_warp()
                                    flag_tracker.fire()
                                    flag_tracker = flag_tracker.drained()
                                iket.range_push("token_in.ring_wait")
                                while not retired:
                                    nanosleep(500)
                                    retired = self._previous_occupant_retired(ready_slot_idx)
                                iket.range_pop()
                            # Order the row's async bulk stores into the reused slot behind the acquire of fc2_done.
                            cute.arch.fence_proxy("async.global")
                            cute.arch.sync_warp()

                    if cutlass.const_expr(self.token_in_prefetch_metadata):
                        metadata = TokenSrcMetadata.unpack(prefetched_metadata)
                    else:
                        metadata = TokenSrcMetadata.load(
                            token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                        )
                    peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
                    remote_activation_address = (
                        self._token_comm_args.activation.iterator.toint()
                        + peer_offset
                        + Int64(metadata.src_token) * Int64(self.bytes_per_token)
                    )
                    if cutlass.const_expr(self.activation_is_quantized):
                        remote_sf = cute.make_tensor(
                            cute.make_ptr(
                                self._token_comm_args.activation_sf.dtype,
                                self._token_comm_args.activation_sf.iterator.toint() + peer_offset,
                                AddressSpace.gmem,
                                assumed_align=(self._token_comm_args.activation_sf.iterator.max_alignment),
                            ),
                            self._token_comm_args.activation_sf.layout,
                        )
                        remote_sf_row = remote_sf[Int64(metadata.src_token), None]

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
                                warp_sf_stage.iterator, remote_sf_row.iterator, warp_mbarrier, Int32(activation_sf_bytes)
                            )
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.token_in_prefetch_metadata):
                        following_token = next_dense_token + active_warp_count
                        if following_token < expert_valid_end:
                            prefetched_metadata = Int64(cute.arch.load(
                                TokenSrcMetadata._pointer(
                                    token_metadata_pointer.toint()
                                    + Int64(pool_expert_base + following_token - expert_valid_begin)
                                    * Int64(TokenSrcMetadata.nbytes)
                                ),
                                Int64,
                                scope="gpu",
                            ))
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
                        if cutlass.const_expr(self.ring_enabled):
                            sf_token_idx = pool_row_idx
                        else:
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


                    # A row whose accumulate() publishes waits for its stores to complete (.read only frees the stage).
                    if flag_tracker.publishes_on_accumulate(Int32(0), self.token_in_flag_batch):
                        cute.arch.cp_async_bulk_wait_group(0)
                    else:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
                    ready_address = (fc1_ready_counter + ready_slot_idx).toint()
                    flag_tracker = flag_tracker.accumulate(Int32(0), self.token_in_flag_batch, ready_address)
                    cute.arch.sync_warp()
                    pull_phase = pull_phase ^ Int32(1)
                    next_dense_token = next_dense_token + active_warp_count

                expert_valid_begin = expert_valid_end
                if cutlass.const_expr(self.activation_is_quantized):
                    expert_sf_begin = expert_sf_begin + (
                        (expert_token_count + Int32(self.sf_padding_block - 1)) // Int32(self.sf_padding_block)
                    ) * Int32(self.sf_padding_block)
                expert_ready_slot_begin = expert_ready_slot_begin + (
                    (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1))
                    // Int32(self.tokens_per_fc1_ready_slot)
                )
                local_expert = local_expert + Int32(1)

            # The tail flush publishes a batch that never filled.
            if cutlass.const_expr(self.token_in_flag_batch > 1):
                cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.sync_warp()
            flag_tracker.fire()
            cute.arch.sync_warp()
            iket.range_pop()
        if cutlass.const_expr(self.token_back_enabled and self.token_back_mode != "standalone_warps"):
            iket.range_push("token_in.transfer_barrier")
            transfer_lifetime_barrier = pipeline.NamedBarrier(
                barrier_id=self.transfer_lifetime_barrier_id, num_threads=dispatch_thread_count
            )
            transfer_lifetime_barrier.arrive_and_wait()
            iket.range_pop()

    @cute.jit
    def _issue_combine_read(
        self,
        smem_workspace,
        smem_base,
        chunk_round,
        stage_index,
        first_dense_token,
        expert_valid_begin,
        pool_expert_base,
        worker_count,
        warp_slot,
        lane_idx,
        ready_slot_begin=None,
    ) -> None:
        chunk_bytes = self.token_back_chunk_bytes
        chunk_count = self.token_back_chunks_per_token
        data_chunk_count = self.token_back_data_chunk_count
        stage = smem_workspace.tensor(self.token_back_activation_smem_region, smem_base)
        stage_mbarrier = (
            smem_workspace.ptr(self.token_back_mbarrier_region, smem_base)
            + warp_slot * Int32(self.combine_stage_depth)
            + stage_index
        )
        fc2_activation_pointer = self._device_workspace.ptr(self.fc2_activation_region)

        token_round = chunk_round // Int32(chunk_count)
        chunk_idx = chunk_round - token_round * Int32(chunk_count)
        dense_token_idx = first_dense_token + token_round * worker_count
        pool_token_idx = pool_expert_base + (dense_token_idx - expert_valid_begin)
        fc2_row = pool_token_idx
        current_chunk_bytes = Int32(chunk_bytes)
        remaining_bytes = Int32(self.combine_output_token_bytes) - chunk_idx * Int32(chunk_bytes)
        if remaining_bytes < current_chunk_bytes:
            current_chunk_bytes = remaining_bytes
        else:
            current_chunk_bytes = current_chunk_bytes
        source_address = (
            fc2_activation_pointer.toint()
            + Int64(fc2_row) * Int64(self.combine_output_token_bytes)
            + Int64(chunk_idx) * Int64(chunk_bytes)
        )
        if cutlass.const_expr(self.token_back_push_sf):
            # The last chunk of a token carries its scale row.
            if chunk_idx == Int32(data_chunk_count):
                current_chunk_bytes = Int32(self.combine_sf_row_bytes)
                source_address = self._device_workspace.ptr(self.fc2_activation_sf_region).toint() + Int64(
                    fc2_row
                ) * Int64(self.combine_sf_row_bytes)
            else:
                source_address = source_address
        if cutlass.const_expr(self.fc2_done_per_token_tile):
            # Before a token's first chunk: wait for its own cluster token tile's FC2.
            if chunk_idx == Int32(0):
                if lane_idx == Int32(0):
                    fc2_done = self._device_workspace.ptr(self.fc2_done_region)
                    ready_slot = ready_slot_begin + (dense_token_idx - expert_valid_begin) // Int32(
                        self.tokens_per_fc1_ready_slot
                    )
                    while cute.arch.load(fc2_done + ready_slot, Int32, sem="acquire", scope="gpu") < Int32(
                        self.fc2_done_signals_per_token_tile
                    ):
                        nanosleep(200)
                    # The FC2 epilogue writes the rows this counter publishes with ordinary stores
                    # (data rows on the non-bulk path, scale rows on every path); TMA reads them below.
                    cute.arch.fence_proxy("async.global")
        if lane_idx == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(stage_mbarrier, current_chunk_bytes)
            tma_load_1d(
                stage[warp_slot, stage_index, None].iterator,
                source_address,
                stage_mbarrier,
                current_chunk_bytes,
            )

    @cute.jit
    def _token_back_multi_stage(
        self,
        smem_workspace,
        smem_base,
        owned_sizes,
        transfer_warp_idx,
        lane_idx,
        global_worker_idx,
        global_worker_count,
    ) -> None:
        depth = self.combine_stage_depth
        chunk_bytes = self.token_back_chunk_bytes
        chunk_count = self.token_back_chunks_per_token
        data_chunk_count = self.token_back_data_chunk_count

        stage = smem_workspace.tensor(self.token_back_activation_smem_region, smem_base)
        worker_mbarrier = smem_workspace.ptr(self.token_back_mbarrier_region, smem_base) + transfer_warp_idx * Int32(
            depth
        )
        if lane_idx == Int32(0):
            for init_stage in cutlass.range_constexpr(depth):
                cute.arch.mbarrier_init(worker_mbarrier + Int32(init_stage), 1)
        cute.arch.sync_warp()

        if cutlass.const_expr(not self.cta_specialized and self.token_back_mode == "standalone_warps"):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id,
                num_threads=2 * self.transfer_thread_count,
            )
            sizes_ready_barrier.arrive_and_wait()

        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        fc2_done = self._device_workspace.ptr(self.fc2_done_region)

        next_dense_token = global_worker_idx
        push_phase_mask = Int32(0)
        expert_valid_begin = Int32(0)
        expert_ready_slot_begin = Int32(0)
        local_expert = Int32(0)
        while local_expert < Int32(self.experts_per_rank):
            expert_token_count = owned_sizes[local_expert]
            expert_valid_end = expert_valid_begin + expert_token_count
            token_count = Int32(0)
            if next_dense_token < expert_valid_end:
                token_count = (
                    expert_valid_end - next_dense_token + global_worker_count - Int32(1)
                ) // global_worker_count
                if not cutlass.const_expr(self.skip_fc2_done_wait or self.fc2_done_per_token_tile):
                    token_tile_count = (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(
                        self.tokens_per_fc1_ready_slot
                    )
                    completion_target = token_tile_count * Int32(self.fc2_done_signals_per_token_tile)
                    iket.range_push("token_back.wait_fc2")
                    while cute.arch.load(fc2_done + local_expert, Int32, sem="acquire", scope="gpu") < completion_target:
                        nanosleep(500)
                    # The FC2 epilogue writes the rows this counter publishes with ordinary stores
                    # (data rows on the non-bulk path, scale rows on every path); TMA reads them below.
                    cute.arch.fence_proxy("async.global")
                    iket.range_pop()
            chunk_total = token_count * Int32(chunk_count)
            pool_expert_base = pool_expert_bases[local_expert]

            if chunk_total > Int32(0):
                if lane_idx == Int32(0):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            for prologue_chunk in cutlass.range_constexpr(depth):
                if Int32(prologue_chunk) < chunk_total:
                    self._issue_combine_read(
                        smem_workspace,
                        smem_base,
                        Int32(prologue_chunk),
                        Int32(prologue_chunk),
                        next_dense_token,
                        expert_valid_begin,
                        pool_expert_base,
                        global_worker_count,
                        transfer_warp_idx,
                        lane_idx,
                        expert_ready_slot_begin,
                    )
            cute.arch.sync_warp()

            stage_idx = Int32(0)
            for chunk_round in cutlass.range(chunk_total, unroll=1):
                token_round = chunk_round // Int32(chunk_count)
                chunk_idx = chunk_round - token_round * Int32(chunk_count)
                dense_token_idx = next_dense_token + token_round * global_worker_count
                pool_token_idx = pool_expert_base + (dense_token_idx - expert_valid_begin)
                metadata = TokenSrcMetadata.load(
                    token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                )
                destination_topk = metadata.src_topk
                peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
                remote_activation = cute.make_tensor(
                    cute.make_ptr(
                        self._token_comm_args.pre_reduced_activation.dtype,
                        self._token_comm_args.pre_reduced_activation.iterator.toint() + peer_offset,
                        AddressSpace.gmem,
                        assumed_align=(self._token_comm_args.pre_reduced_activation.iterator.max_alignment),
                    ),
                    self._token_comm_args.pre_reduced_activation.layout,
                )
                destination_row = remote_activation[Int64(metadata.src_token), destination_topk, None]
                current_chunk_bytes = Int32(chunk_bytes)
                remaining_bytes = Int32(self.combine_output_token_bytes) - chunk_idx * Int32(chunk_bytes)
                if remaining_bytes < current_chunk_bytes:
                    current_chunk_bytes = remaining_bytes
                else:
                    current_chunk_bytes = current_chunk_bytes
                destination_address = destination_row.iterator.toint() + Int64(chunk_idx) * Int64(chunk_bytes)
                if cutlass.const_expr(self.token_back_push_sf):
                    if chunk_idx == Int32(data_chunk_count):
                        remote_sf = cute.make_tensor(
                            cute.make_ptr(
                                self._token_comm_args.pre_reduced_activation_sf.dtype,
                                self._token_comm_args.pre_reduced_activation_sf.iterator.toint() + peer_offset,
                                AddressSpace.gmem,
                                assumed_align=(
                                    self._token_comm_args.pre_reduced_activation_sf.iterator.max_alignment
                                ),
                            ),
                            self._token_comm_args.pre_reduced_activation_sf.layout,
                        )
                        destination_address = remote_sf[
                            Int64(metadata.src_token), destination_topk, None
                        ].iterator.toint()
                        current_chunk_bytes = Int32(self.combine_sf_row_bytes)
                    else:
                        destination_address = destination_address
                destination_chunk = cute.make_ptr(
                    cutlass.Uint8,
                    destination_address,
                    AddressSpace.gmem,
                    assumed_align=16,
                )
                cute.arch.mbarrier_wait(
                    worker_mbarrier + stage_idx,
                    (push_phase_mask >> stage_idx) & Int32(1),
                )
                push_phase_mask = push_phase_mask ^ (Int32(1) << stage_idx)
                if lane_idx == Int32(0):
                    cp_async_bulk_s2g(
                        destination_chunk,
                        stage[transfer_warp_idx, stage_idx, None].iterator,
                        current_chunk_bytes,
                    )
                    cute.arch.cp_async_bulk_commit_group()
                cute.arch.sync_warp()

                refill_round = chunk_round + Int32(depth)
                if refill_round < chunk_total:
                    if lane_idx == Int32(0):
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
                    self._issue_combine_read(
                        smem_workspace,
                        smem_base,
                        refill_round,
                        stage_idx,
                        next_dense_token,
                        expert_valid_begin,
                        pool_expert_base,
                        global_worker_count,
                        transfer_warp_idx,
                        lane_idx,
                        expert_ready_slot_begin,
                    )
                cute.arch.sync_warp()
                stage_idx = stage_idx + Int32(1)
                if stage_idx == Int32(depth):
                    stage_idx = Int32(0)

            next_dense_token = next_dense_token + token_count * global_worker_count
            expert_valid_begin = expert_valid_end
            expert_ready_slot_begin = expert_ready_slot_begin + (
                expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)
            ) // Int32(self.tokens_per_fc1_ready_slot)
            local_expert = local_expert + Int32(1)

        if lane_idx == Int32(0):
            cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()

    @cute.jit
    def token_back(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
    ) -> None:
        """Push completed FC2 data and scale rows to source ranks."""
        transfer_warp_idx = self._combine_warp_idx
        combine_worker_idx = self._combine_worker_idx
        lane_idx = self._lane_idx
        if cutlass.const_expr(not self.token_back_enabled):
            return
        if cutlass.const_expr(
            self.combine_format.is_quantized and self._token_comm_args.pre_reduced_activation_sf is None
        ):
            raise ValueError("Quantized token-back requires a scale destination.")

        if cutlass.const_expr(self.cta_specialized):
            self._router.wait_for_sizes_ready(self._device_workspace)
            owned_sizes = self._router.local_expert_sizes(self._device_workspace, self._local_rank)
            self._router.wait_for_metadata_ready(self._device_workspace)
        else:
            owned_sizes = smem_workspace.tensor(self.expert_sizes_smem_region, smem_base)

        global_worker_idx = combine_worker_idx
        global_worker_count = Int32(self.combine_cta_count * self.combine_warp_count)
        if cutlass.const_expr(
            self.fc2_done_per_token_tile
            and self.combine_stage_depth > 1
            and self.token_back_schedule_mode == "atomic_counter"
        ):
            raise NotImplementedError(
                "fc2_done_per_token_tile is not implemented on the atomic multi-stage token_back path."
            )
        if cutlass.const_expr(self.combine_stage_depth > 1):
            self._token_back_multi_stage(
                smem_workspace,
                smem_base,
                owned_sizes,
                transfer_warp_idx,
                lane_idx,
                global_worker_idx,
                global_worker_count,
            )
            return
        token_back_mbarriers = smem_workspace.ptr(self.token_back_mbarrier_region, smem_base)
        worker_mbarrier = token_back_mbarriers + transfer_warp_idx
        if cutlass.const_expr(self.token_back_push_data):
            token_back_activation = smem_workspace.tensor(self.token_back_activation_smem_region, smem_base)
            worker_activation_stage = token_back_activation[transfer_warp_idx, None]
            activation_chunk_bytes = (
                cute.cosize(worker_activation_stage) * int(self.combine_format.act_dtype.width) // 8
            )
        if cutlass.const_expr(self.token_back_push_sf):
            token_back_sf = smem_workspace.tensor(self.token_back_sf_smem_region, smem_base)
            worker_sf_stage = token_back_sf[transfer_warp_idx, (None, None)]
            sf_chunk_bytes = cute.cosize(worker_sf_stage) * int(self.combine_format.scale_dtype.width) // 8
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(worker_mbarrier, 1)
        cute.arch.sync_warp()

        if cutlass.const_expr(not self.cta_specialized and self.token_back_mode == "standalone_warps"):
            sizes_ready_barrier = pipeline.NamedBarrier(
                barrier_id=self.standalone_size_barrier_id, num_threads=2 * self.transfer_thread_count
            )
            sizes_ready_barrier.arrive_and_wait()

        pool_expert_bases = self._router.pool_expert_base_tensor(self._device_workspace)
        token_metadata_pointer = self._router.token_src_metadata_pointer(self._device_workspace)
        fc2_done = self._device_workspace.ptr(self.fc2_done_region)
        if cutlass.const_expr(self.token_back_push_data):
            fc2_activation_pointer = self._device_workspace.ptr(self.fc2_activation_region)
            output_token_bytes = self.hidden_size * int(self.combine_format.act_dtype.width) // 8
            activation_chunk_count = ceil_div(output_token_bytes, activation_chunk_bytes)
            data_window_unit = ceil_div(activation_chunk_bytes * 2, 3)
            reuse_data_pacing_enabled = (
                self.token_back_mode == "reuse_dispatch_warps" and data_window_unit > self.minimum_pacing_window_cycles
            )
            # Preserve the empirical low:initial:high ratio of 1:2.5:5.
            data_average_window = Int32(data_window_unit)
            data_low_window = data_window_unit * 2 // 5
            data_high_window = data_window_unit * 2
        if cutlass.const_expr(self.token_back_push_sf):
            fc2_sf_pointer = self._device_workspace.ptr(self.fc2_activation_sf_region)
            output_sf_bytes = self.combine_sf_hidden_padded * int(self.combine_format.scale_dtype.width) // 8
            sf_chunk_count = ceil_div(output_sf_bytes, sf_chunk_bytes)
            sf_window_unit = ceil_div(sf_chunk_bytes * 2, 3)
            reuse_sf_pacing_enabled = (
                self.token_back_mode == "reuse_dispatch_warps" and sf_window_unit > self.minimum_pacing_window_cycles
            )
            sf_average_window = Int32(sf_window_unit)
            sf_low_window = sf_window_unit * 2 // 5
            sf_high_window = sf_window_unit * 2

        next_dense_token = global_worker_idx - global_worker_count
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            next_dense_token = Int32(0)
        next_dense_token = self.next_token(next_dense_token)
        expert_valid_begin = Int32(0)
        expert_ready_slot_begin = Int32(0)
        transfer_phase = Int32(0)

        iket.range_push("token_back.work")
        local_expert = Int32(0)
        while local_expert < Int32(self.experts_per_rank):
            expert_token_count = owned_sizes[local_expert]
            expert_valid_end = expert_valid_begin + expert_token_count
            if next_dense_token < expert_valid_end and not cutlass.const_expr(
                self.skip_fc2_done_wait or self.fc2_done_per_token_tile
            ):
                token_tile_count = (expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)) // Int32(
                    self.tokens_per_fc1_ready_slot
                )
                completion_target = token_tile_count * Int32(self.fc2_done_signals_per_token_tile)
                iket.range_push("token_back.wait_fc2")
                while cute.arch.load(fc2_done + local_expert, Int32, sem="acquire", scope="gpu") < completion_target:
                    nanosleep(500)
                # The FC2 epilogue writes the rows this counter publishes with ordinary stores
                # (data rows on the non-bulk path, scale rows on every path); TMA reads them below.
                cute.arch.fence_proxy("async.global")
                iket.range_pop()

            while next_dense_token < expert_valid_end:
                token_in_expert = next_dense_token - expert_valid_begin
                pool_token_idx = pool_expert_bases[local_expert] + token_in_expert
                if cutlass.const_expr(self.fc2_done_per_token_tile):
                    # Wait only for this token's own cluster token tile's FC2.
                    if lane_idx == Int32(0):
                        ready_slot = expert_ready_slot_begin + token_in_expert // Int32(self.tokens_per_fc1_ready_slot)
                        while cute.arch.load(fc2_done + ready_slot, Int32, sem="acquire", scope="gpu") < Int32(
                            self.fc2_done_signals_per_token_tile
                        ):
                            nanosleep(200)
                        # The FC2 epilogue writes the rows this counter publishes with ordinary stores
                        # (data rows on the non-bulk path, scale rows on every path); TMA reads them below.
                        cute.arch.fence_proxy("async.global")
                    cute.arch.sync_warp()
                metadata = TokenSrcMetadata.load(
                    token_metadata_pointer.toint() + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                )
                destination_topk = metadata.src_topk
                peer_offset = self._token_comm_args.peer_rank_ptr_mapper.map(Int64(0), metadata.src_rank, Int64(0))
                is_remote_token = metadata.src_rank != self._local_rank

                if cutlass.const_expr(self.token_back_push_data):
                    iket.range_push("token_back.push_data")
                    local_activation_address = fc2_activation_pointer.toint() + Int64(pool_token_idx) * Int64(
                        output_token_bytes
                    )
                    remote_activation = cute.make_tensor(
                        cute.make_ptr(
                            self._token_comm_args.pre_reduced_activation.dtype,
                            self._token_comm_args.pre_reduced_activation.iterator.toint() + peer_offset,
                            AddressSpace.gmem,
                            assumed_align=(self._token_comm_args.pre_reduced_activation.iterator.max_alignment),
                        ),
                        self._token_comm_args.pre_reduced_activation.layout,
                    )
                    destination_row = remote_activation[Int64(metadata.src_token), destination_topk, None]
                    for chunk_idx in cutlass.range_constexpr(activation_chunk_count):
                        chunk_byte_offset = Int64(chunk_idx * activation_chunk_bytes)
                        chunk_bytes_this_round = min(
                            activation_chunk_bytes, output_token_bytes - chunk_idx * activation_chunk_bytes
                        )
                        current_chunk_bytes = Int32(chunk_bytes_this_round)
                        current_window_unit = ceil_div(chunk_bytes_this_round * 2, 3)
                        stateless_data_pacing_enabled = (
                            self.token_back_mode != "reuse_dispatch_warps"
                            and current_window_unit > self.minimum_pacing_window_cycles
                        )
                        round_start_clock = Int64(0)
                        if cutlass.const_expr(reuse_data_pacing_enabled or stateless_data_pacing_enabled):
                            if is_remote_token:
                                round_start_clock = read_clock64()
                            else:
                                round_start_clock = round_start_clock
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(worker_mbarrier, current_chunk_bytes)
                            tma_load_1d(
                                worker_activation_stage.iterator,
                                local_activation_address + chunk_byte_offset,
                                worker_mbarrier,
                                current_chunk_bytes,
                            )
                        cute.arch.mbarrier_wait(worker_mbarrier, transfer_phase)
                        destination_chunk = cute.make_ptr(
                            cutlass.Uint8,
                            destination_row.iterator.toint() + chunk_byte_offset,
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            cp_async_bulk_s2g(
                                destination_chunk, worker_activation_stage.iterator, current_chunk_bytes
                            )
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        transfer_phase = transfer_phase ^ Int32(1)
                        if cutlass.const_expr(reuse_data_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                data_average_window = self._adaptive_pace(
                                    data_average_window, current_window, data_low_window, data_high_window
                                )
                        elif cutlass.const_expr(stateless_data_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                self._stateless_pace(Int32(current_window_unit), current_window)
                    iket.range_pop()

                if cutlass.const_expr(self.token_back_push_sf):
                    iket.range_push("token_back.push_sf")
                    local_sf_address = fc2_sf_pointer.toint() + Int64(pool_token_idx) * Int64(output_sf_bytes)
                    remote_sf = cute.make_tensor(
                        cute.make_ptr(
                            self._token_comm_args.pre_reduced_activation_sf.dtype,
                            self._token_comm_args.pre_reduced_activation_sf.iterator.toint() + peer_offset,
                            AddressSpace.gmem,
                            assumed_align=(self._token_comm_args.pre_reduced_activation_sf.iterator.max_alignment),
                        ),
                        self._token_comm_args.pre_reduced_activation_sf.layout,
                    )
                    destination_sf_row = remote_sf[Int64(metadata.src_token), destination_topk, None]
                    for chunk_idx in cutlass.range_constexpr(sf_chunk_count):
                        chunk_byte_offset = Int64(chunk_idx * sf_chunk_bytes)
                        chunk_bytes_this_round = min(sf_chunk_bytes, output_sf_bytes - chunk_idx * sf_chunk_bytes)
                        current_chunk_bytes = Int32(chunk_bytes_this_round)
                        current_window_unit = ceil_div(chunk_bytes_this_round * 2, 3)
                        stateless_sf_pacing_enabled = (
                            self.token_back_mode != "reuse_dispatch_warps"
                            and current_window_unit > self.minimum_pacing_window_cycles
                        )
                        round_start_clock = Int64(0)
                        if cutlass.const_expr(reuse_sf_pacing_enabled or stateless_sf_pacing_enabled):
                            if is_remote_token:
                                round_start_clock = read_clock64()
                            else:
                                round_start_clock = round_start_clock
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(worker_mbarrier, current_chunk_bytes)
                            tma_load_1d(
                                worker_sf_stage.iterator,
                                local_sf_address + chunk_byte_offset,
                                worker_mbarrier,
                                current_chunk_bytes,
                            )
                        cute.arch.mbarrier_wait(worker_mbarrier, transfer_phase)
                        destination_chunk = cute.make_ptr(
                            cutlass.Uint8,
                            destination_sf_row.iterator.toint() + chunk_byte_offset,
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            cp_async_bulk_s2g(destination_chunk, worker_sf_stage.iterator, current_chunk_bytes)
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        transfer_phase = transfer_phase ^ Int32(1)
                        if cutlass.const_expr(reuse_sf_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                sf_average_window = self._adaptive_pace(
                                    sf_average_window, current_window, sf_low_window, sf_high_window
                                )
                        elif cutlass.const_expr(stateless_sf_pacing_enabled):
                            if is_remote_token:
                                current_window = Int32(read_clock64() - round_start_clock)
                                self._stateless_pace(Int32(current_window_unit), current_window)
                    iket.range_pop()

                cute.arch.sync_warp()
                next_dense_token = self.next_token(next_dense_token)

            expert_valid_begin = expert_valid_end
            expert_ready_slot_begin = expert_ready_slot_begin + (
                expert_token_count + Int32(self.tokens_per_fc1_ready_slot - 1)
            ) // Int32(self.tokens_per_fc1_ready_slot)
            local_expert = local_expert + Int32(1)
        with cute.arch.elect_one():
            cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()
        iket.range_pop()

    @cute.jit
    def next_token(self, current_token: Int32) -> Int32:
        global_worker_count = self.combine_cta_count * self.combine_warp_count
        schedule_counter = None
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            schedule_counter = self._device_workspace.ptr(self.token_back_schedule_region)
        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            claimed_token = Int32(0)
            if self._lane_idx == Int32(0):
                claimed_token = cute.arch.atomic_add(schedule_counter, Int32(1), sem="relaxed", scope="gpu")
            return Int32(cute.arch.shuffle_sync(claimed_token, Int32(0)))
        return current_token + global_worker_count

    @cute.jit
    def reset_tail(self) -> None:
        """Reset communication state with all configured token-in transfer warps."""
        self.reset_tail_drain()
        self.reset_tail_finish()

    @cute.jit
    def reset_tail_drain(self) -> None:
        """First half of ``reset_tail``: the GPU-wide + cross-rank drain. Once it returns, every
        rank has finished its token_back pushes, so the combine plane is complete."""
        transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
        iket.range_push("tail.nvlink_drain")
        self._nvlink_barrier.arrive_and_wait(
            self.transfer_thread_count,
            Int32(self.promised_launchable_sm_count),
            self._linear_cta_idx,
            transfer_thread_idx,
            prologue_grid_sync=True,
            epilogue_grid_sync=False,
        )
        iket.range_pop()

    @cute.jit
    def reset_tail_finish(self) -> None:
        """Second half of ``reset_tail``: zero the tail-reset workspace and publish."""
        transfer_warp_idx = self._transfer_warp_idx
        lane_idx = self._lane_idx
        transfer_thread_idx = transfer_warp_idx * Int32(32) + lane_idx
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
            prologue_grid_sync=False,
            epilogue_grid_sync=True,
        )
        iket.range_pop()
        if cutlass.const_expr(os.environ.get("MEGA_USE_NCU", "0") == "1"):
            iket.range_push("tail.ncu_finalize")
            self._nvlink_barrier.finalize(
                2,
                self.transfer_thread_count,
                Int32(self.promised_launchable_sm_count),
                self._linear_cta_idx,
                transfer_thread_idx,
            )
            iket.range_pop()


__all__ = ["CtaSpTokenCommDeterministic", "TokenCommDeterministic"]
