# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Scheduling adapter for the BF16 swap-AB GLU FC12 kernel."""

import dataclasses
from typing import ClassVar, List, Literal, Optional, Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass.cute.typing import Pointer
from cutlass.cutlass_dsl import Int32, Int64, extract_mlir_values, new_from_mlir_values

from ......helpers.dsl_helpers import spin_peek, spin_wait
from .....schedulers.fc12_mapping import BlockPhase, SwapAbFc12WorkTileInfo, peek_ready_bit


# Swap-AB roles: weights are the MMA-A operand (expert-anchored), the token side is
# MMA-B. "d" is the fc1 output store target, "fc2_activation" its reread as fc2's B;
# "c" is the raw pre-SwiGLU gate+up pool (generate_c).
TensorRole = Literal["fc1_weight", "fc2_weight", "fc1_activation", "fc2_activation", "d", "c", "topk"]


@cute.jit
def _rewrite_tensor_shape(tensor: cute.Tensor, new_shape: Tuple) -> cute.Tensor:
    return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=tensor.stride))


@dataclasses.dataclass(frozen=True)
class SwapAbFc12Bf16Extension:
    """Kernel-owned work-tile preparation and GMEM view adapter."""

    work_tile_type: ClassVar[type] = SwapAbFc12WorkTileInfo

    fc1_done_counter_pointer: Pointer
    fc2_spin_threshold: Int32
    fc1_ready_counter_pointer: Optional[Pointer] = None
    shared_fc1_done_counter_pointer: Optional[Pointer] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fc2_spin_threshold", Int32(self.fc2_spin_threshold))

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values: List[ir.Value] = []
        values.extend(extract_mlir_values(self.fc1_done_counter_pointer))
        values.extend(extract_mlir_values(self.fc2_spin_threshold))
        if self.fc1_ready_counter_pointer is not None:
            values.extend(extract_mlir_values(self.fc1_ready_counter_pointer))
        if self.shared_fc1_done_counter_pointer is not None:
            values.extend(extract_mlir_values(self.shared_fc1_done_counter_pointer))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "SwapAbFc12Bf16Extension":
        value_index = 0

        def rebuild(field):
            nonlocal value_index
            field_value_count = len(extract_mlir_values(field))
            result = new_from_mlir_values(field, values[value_index : value_index + field_value_count])
            value_index += field_value_count
            return result

        fc1_done_counter_pointer = rebuild(self.fc1_done_counter_pointer)
        fc2_spin_threshold = rebuild(self.fc2_spin_threshold)
        fc1_ready_counter_pointer = (
            rebuild(self.fc1_ready_counter_pointer) if self.fc1_ready_counter_pointer is not None else None
        )
        shared_fc1_done_counter_pointer = (
            rebuild(self.shared_fc1_done_counter_pointer) if self.shared_fc1_done_counter_pointer is not None else None
        )
        if value_index != len(values):
            raise ValueError(
                f"SwapAbFc12Bf16Extension MLIR value count mismatch: consumed {value_index}, got {len(values)}."
            )
        return type(self)(
            fc1_done_counter_pointer=fc1_done_counter_pointer,
            fc2_spin_threshold=fc2_spin_threshold,
            fc1_ready_counter_pointer=fc1_ready_counter_pointer,
            shared_fc1_done_counter_pointer=shared_fc1_done_counter_pointer,
        )

    @cute.jit
    def prepare_work_tile(self, work_tile: SwapAbFc12WorkTileInfo) -> SwapAbFc12WorkTileInfo:
        """Pack kernel readiness observations into the published tile flags."""
        phase_and_flags = work_tile.phase_and_flags
        if work_tile.is_valid_tile:
            counter_slot = work_tile.cumulative_token_block_count + work_tile.tile_n_idx
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            is_fc2 = work_tile.phase == Int32(BlockPhase.Linear2)

            if cutlass.const_expr(self.fc1_ready_counter_pointer is not None):
                if is_fc1:
                    counter_pointer = self.fc1_ready_counter_pointer + counter_slot
                    peek_flag = Int32(0)
                    if spin_peek(counter_pointer, lambda value: value >= work_tile.valid_tokens_in_cta_tile):
                        peek_flag = Int32(peek_ready_bit)
                    phase_and_flags = work_tile.phase_and_flags | peek_flag

            if is_fc2:
                counter_pointer = self.fc1_done_counter_pointer + counter_slot
                peek_flag = Int32(0)
                if spin_peek(counter_pointer, lambda value: value >= self.fc2_spin_threshold):
                    peek_flag = Int32(peek_ready_bit)
                phase_and_flags = work_tile.phase_and_flags | peek_flag

            if cutlass.const_expr(self.shared_fc1_done_counter_pointer is not None):
                # A shared FC2 tile waits on the shared counter of its token block (the shared sizes are the routed
                # ones, so the threshold is the routed one).
                if work_tile.phase == Int32(BlockPhase.SharedLinear2):
                    counter_pointer = self.shared_fc1_done_counter_pointer + counter_slot
                    peek_flag = Int32(0)
                    if spin_peek(counter_pointer, lambda value: value >= self.fc2_spin_threshold):
                        peek_flag = Int32(peek_ready_bit)
                    phase_and_flags = work_tile.phase_and_flags | peek_flag

        return SwapAbFc12WorkTileInfo(
            expert_idx=work_tile.expert_idx,
            tile_m_idx=work_tile.tile_m_idx,
            tile_n_idx=work_tile.tile_n_idx,
            cumulative_data_physical_row=(work_tile.cumulative_data_physical_row),
            cumulative_sf_physical_row=(work_tile.cumulative_sf_physical_row),
            cumulative_token_block_count=(work_tile.cumulative_token_block_count),
            valid_tokens_in_cta_tile=(work_tile.valid_tokens_in_cta_tile),
            phase_and_flags=phase_and_flags,
        )

    @cute.jit
    def wait_for_input(self, work_tile: SwapAbFc12WorkTileInfo) -> None:
        """Wait until the current FC1 input tile is ready."""
        if cutlass.const_expr(self.fc1_ready_counter_pointer is not None):
            counter_slot = work_tile.cumulative_token_block_count + work_tile.tile_n_idx
            counter_pointer = self.fc1_ready_counter_pointer + counter_slot
            spin_wait(
                counter_pointer,
                lambda value: value >= work_tile.valid_tokens_in_cta_tile,
                peek_status=work_tile.peek_ready,
            )
            cute.arch.fence_proxy("async.global")

    @cute.jit
    def get_gmem_tensor(
        self,
        tensor_name: TensorRole,
        tensor: cute.Tensor,
        work_tile: SwapAbFc12WorkTileInfo,
        *,
        use_stg_fc1: cutlass.Constexpr[bool] = False,
    ) -> Tuple[cute.Tensor, Optional[Pointer]]:
        """Resolve one kernel tensor to its current expert/task-tile view."""
        expert_idx = work_tile.expert_idx
        data_token_offset = work_tile.cumulative_data_physical_row
        shape = tensor.shape
        singleton = Int32(1)

        if cutlass.const_expr(tensor_name in ("fc1_weight", "fc2_weight")):
            result = cute.domain_offset((0, 0, expert_idx), tensor)
            return (_rewrite_tensor_shape(result, (shape[0], shape[1], singleton)), None)

        if cutlass.const_expr(tensor_name in ("fc1_activation", "fc2_activation", "d", "c")):
            # Real pool pointers need a wide row-stride product. TMA uses row coordinates.
            if cutlass.const_expr(tensor_name == "c" or use_stg_fc1):
                data_token_offset = Int64(data_token_offset)
            result = cute.domain_offset((data_token_offset, 0, 0), tensor)
            return (_rewrite_tensor_shape(result, (shape[0], shape[1], singleton)), None)

        if cutlass.const_expr(tensor_name == "topk"):
            return (cute.domain_offset((data_token_offset,), tensor), None)

        raise ValueError(f"Unknown tensor_name: {tensor_name!r}.")


__all__ = ["SwapAbFc12Bf16Extension", "TensorRole"]
