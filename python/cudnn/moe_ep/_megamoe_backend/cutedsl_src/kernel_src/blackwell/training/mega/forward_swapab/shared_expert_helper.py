# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host-side shared-expert wiring of the Blackwell BF16 swap-AB MegaMoE forward kernel."""

from typing import NamedTuple, Optional, Tuple

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32

from ......api import ImplDesc, OptionalRequirement, ProblemDesc
from ......helpers.device_workspace import DeviceWorkspace
from ......helpers.utils import round_up
from ......quant_def import CombineFormat
from ....custom_mix_cga_helpers import TmaAtomOrPair
from .swap_ab_fc12_bf16_epilogue import SharedEpilogueBindings, SwapABGatedActBF16Epilogue

# The shared expert's operands are plain BF16, as the routed ones.
SHARED_QUANT_KIND = "bf16"
# Token rows of the shared FC1 pool and of the caller's shared_fc1_c: whole epilogue token subtiles.
SHARED_TOKEN_ROW_UNIT = 64


def shared_kernel_problem_requirements() -> dict:
    """Optional problem keys of a kernel with a fused shared expert."""
    return {
        # Shared expert fusion (optional): a dense bf16 FFN over this rank's tokens, with the routed widths.
        "shared_expert": OptionalRequirement(bool),
        "shared_quant_kind": OptionalRequirement(Optional[str]),
        "shared_hidden_size": OptionalRequirement(Optional[int]),
        "shared_intermediate_gateup_size": OptionalRequirement(Optional[int]),
        "shared_output_size": OptionalRequirement(Optional[int]),
        # Add ``shared_output`` into ``output_activation`` in the separate reduce launch.
        "reduce_shared_output": OptionalRequirement(bool),
    }


def shared_kernel_impl_requirements() -> dict:
    """Optional impl keys of a kernel with a fused shared expert."""
    return {
        # Shared FC2 before ("early") or after ("tail") the routed work; "auto" (default) lets the kernel choose.
        "shared_l2_position": OptionalRequirement(Optional[str]),
        # Shared tile ids from their own atomic counters (default under atomic routed work) or by grid stride.
        "shared_work_id_mode": OptionalRequirement(Optional[str]),
        # Shared FC1 L2 swizzle: walk the tiles G feature blocks at a time so fewer weight bytes are live (0: off,
        # unset: the kernel's default).
        "shared_fc1_swizzle": OptionalRequirement(Optional[int]),
    }


class SharedExpertTmaParams(NamedTuple):
    """TMA load descriptors of the shared expert, in the routed ``_kernel`` parameter order.

    fc1: A = W1_s, B = this rank's tokens; fc2: A = W2_s, B = the shared FC1 output pool."""

    fc1_tma_a_tensor: cute.Tensor
    fc1_tma_a_atom: cute.CopyAtom
    fc2_tma_a_tensor: cute.Tensor
    fc2_tma_a_atom: cute.CopyAtom
    fc1_tma_b_tensor: cute.Tensor
    fc1_tma_b_atom_or_pair: TmaAtomOrPair
    fc2_tma_b_tensor: cute.Tensor
    fc2_tma_b_atom_or_pair: TmaAtomOrPair


class SharedExpertKernelMixin:
    """Shared-expert binding for the BF16 forward kernel class, which declares the two ``shared_*_region`` names."""

    @staticmethod
    def check_shared_dims(shared: dict) -> None:
        """Raise unless the shared kind is bf16 and the shared GEMM sizes are positive static ints."""
        if shared["shared_quant_kind"] != SHARED_QUANT_KIND:
            raise ValueError(
                f"shared_quant_kind must be {SHARED_QUANT_KIND!r}, got {shared['shared_quant_kind']!r}."
            )
        for key in ("shared_hidden_size", "shared_intermediate_gateup_size", "shared_output_size"):
            value = shared[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive static int, got {value!r}.")

    def _resolve_shared_expert(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        """Bind the optional shared-expert fields; partial or unsupported combinations raise."""
        self.shared_expert = bool(problem_desc.get("shared_expert", False))
        shared_keys = (
            "shared_quant_kind",
            "shared_hidden_size",
            "shared_intermediate_gateup_size",
            "shared_output_size",
        )
        supplied = {key: problem_desc.get(key) for key in shared_keys}
        position = impl_desc.get("shared_l2_position")
        self.shared_work_id_mode = impl_desc.get("shared_work_id_mode")
        self.shared_fc1_swizzle = impl_desc.get("shared_fc1_swizzle")
        self.reduce_shared_output = bool(problem_desc.get("reduce_shared_output", False))
        if not self.shared_expert:
            stray = [key for key, value in supplied.items() if value is not None]
            if self.reduce_shared_output:
                stray.append("reduce_shared_output")
            if position is not None:
                stray.append("shared_l2_position")
            if self.shared_work_id_mode is not None:
                stray.append("shared_work_id_mode")
            if self.shared_fc1_swizzle is not None:
                stray.append("shared_fc1_swizzle")
            if stray:
                raise ValueError(f"{', '.join(stray)} require shared_expert=True.")
            self.shared_quant_kind = None
            self.shared_hidden_size = None
            self.shared_intermediate_gateup_size = None
            self.shared_output_size = None
            self._shared_l2_position_request = None
            return
        missing = [key for key, value in supplied.items() if value is None]
        if missing:
            raise ValueError(f"shared_expert=True requires {', '.join(missing)}.")
        self.check_shared_dims(supplied)
        self.shared_quant_kind = supplied["shared_quant_kind"]
        self.shared_hidden_size = supplied["shared_hidden_size"]
        self.shared_intermediate_gateup_size = supplied["shared_intermediate_gateup_size"]
        self.shared_output_size = supplied["shared_output_size"]
        # The shared tiles run the routed mainloop and epilogue, so the shared GEMMs have the routed sizes.
        shared_sizes = (self.shared_hidden_size, self.shared_intermediate_gateup_size, self.shared_output_size)
        routed_sizes = (self.hidden_size, self.intermediate_gateup_size, self.hidden_size)
        if shared_sizes != routed_sizes:
            raise NotImplementedError(
                "The shared expert must have the routed sizes: shared_hidden_size / shared_intermediate_gateup_size / "
                f"shared_output_size = {shared_sizes}, routed {routed_sizes}."
            )
        if self.reduce_shared_output and self.reduce_topk_in_kernel:
            raise ValueError(
                "reduce_shared_output adds the shared term in the TopkReduce launch; it needs "
                "reduce_topk_in_kernel=False."
            )
        # The scheduler validates and resolves the request into ``shared_l2_position``.
        self._shared_l2_position_request = position

    @property
    def shared_l2_position(self) -> Optional[str]:
        """The resolved shared FC2 position (``early`` or ``tail``), or None without a shared expert."""
        return self.scheduler.shared_fc2_position

    def _shared_scheduler_impl_fields(self, position: Optional[str] = None, fc1_swizzle: Optional[int] = None) -> dict:
        """Impl keys that hand the shared tile stream to the scheduler; the arguments override the requested values."""
        return {
            "shared_expert_stream": self.shared_expert,
            "shared_l2_position": position if position is not None else self._shared_l2_position_request,
            "shared_work_id_mode": self.shared_work_id_mode,
            "shared_fc1_swizzle": fc1_swizzle if fc1_swizzle is not None else self.shared_fc1_swizzle,
        }

    def _make_shared_epilogue(self, fc12_problem_desc: ProblemDesc, resolved_impl_desc: ImplDesc) -> None:
        """Second epilogue instance for the shared FC2 tiles (a local store); it borrows the routed scratch SMEM."""
        self.shared_epilogue = None
        if not self.shared_expert:
            return
        shared_epilogue_problem_desc = ProblemDesc(
            {
                **fc12_problem_desc,
                "expert_count": 1,
                # shared_output is a local bf16 tensor.
                "combine_format": CombineFormat.parse("bf16"),
            }
        )
        shared_epilogue_impl_desc = ImplDesc(
            {
                **resolved_impl_desc,
                # Communication off makes the bulk path the local FC2 TMA store and the other the local STG.
                "communication_enabled": False,
                "reduce_topk_in_kernel": False,
                "token_back_push_data": False,
                "combine_dedup": False,
                # The shared FC1 tiles (and their fc1_c) run through the routed epilogue instance.
                "generate_c": False,
            }
        )
        self.shared_epilogue = SwapABGatedActBF16Epilogue(shared_epilogue_problem_desc, shared_epilogue_impl_desc)

    def _shared_smem_kwargs(self) -> dict:
        """Epilogue SMEM arguments that add the shared FC2 store tile to the routed scratch."""
        return dict(shared_fc2_staging_spec=self.shared_epilogue.fc2_staging_spec if self.shared_expert else None)

    @property
    def shared_token_rows(self) -> int:
        """Rows of the shared FC1 pool and of ``shared_fc1_c``: the tokens in whole epilogue subtiles."""
        return round_up(self.max_tokens_per_rank, SHARED_TOKEN_ROW_UNIT)

    def _register_shared_workspace(self, device_workspace: DeviceWorkspace) -> None:
        """The shared FC1 output pool and one done counter per shared token block."""
        if not self.shared_expert:
            return
        device_workspace.register(
            self.shared_fc1_output_region,
            self.epilogue.fc1_output_dtype,
            (self.shared_token_rows, self.intermediate_gateup_size // 2),
            buffer_space="local",
            mem_order=(1, 0),
            byte_alignment=128,
        )
        device_workspace.register(
            self.shared_fc1_done_counter_region,
            cutlass.Int32,
            (self.scheduler.shared_token_blocks,),
            buffer_space="local",
            byte_alignment=16,
            reset="tail_reset",
        )

    def _shared_name_suffix(self) -> str:
        if not self.shared_expert:
            return ""
        return (
            f"_shared{self.shared_quant_kind}_k{self.shared_hidden_size}_i{self.shared_intermediate_gateup_size}"
            f"_n{self.shared_output_size}"
            + ("" if self.shared_work_id_mode is None else f"_ids{self.shared_work_id_mode}")
            + f"_l2{self.shared_l2_position}"
            + (f"_fc1sw{self.scheduler._shared_fc1_swizzle}" if self.scheduler._shared_fc1_swizzle else "")
            + ("_reduced" if self.reduce_shared_output else "")
        )

    def _shared_fake_arguments(self, fake_tensor, tokens: int) -> dict:
        """AOT fake tensors for the trailing shared-expert operands (empty without a shared expert)."""
        if not self.shared_expert:
            return {}
        hidden = self.hidden_size
        gateup = self.intermediate_gateup_size
        fake_arguments = dict(
            shared_activation=fake_tensor(cutlass.BFloat16, (tokens, hidden), (1, 0), set(), 16),
            shared_fc1_weight=fake_tensor(self.a_dtype, (1, hidden, gateup), (2, 0, 1), set(), 16),
            shared_fc2_weight=fake_tensor(self.a_dtype, (1, gateup // 2, hidden), (2, 0, 1), set(), 16),
            # 32 B, like output_activation under the shared term: the top-k reduce reads it in wide accesses.
            shared_output=fake_tensor(cutlass.BFloat16, (tokens, hidden), (1, 0), set(), 32),
        )
        if self.generate_c:
            fake_arguments["shared_fc1_c"] = fake_tensor(
                cutlass.BFloat16, self.get_aux_output_shapes()["shared_fc1_c"], (1, 0), set(), 32
            )
        if self.reduce_shared_output:
            fake_arguments["output_activation"] = fake_tensor(cutlass.BFloat16, (tokens, hidden), (1, 0), {0}, 32)
        return fake_arguments

    def _check_shared_operands(self, operands: dict) -> None:
        """The shared operands with a shared expert and none without; ``shared_fc1_c`` iff ``generate_c``."""
        if not self.shared_expert:
            for operand_name, operand in operands.items():
                if operand is not None:
                    raise ValueError(f"{operand_name} requires a kernel built with shared_expert=True.")
            return
        for operand_name in ("shared_activation", "shared_fc1_weight", "shared_fc2_weight", "shared_output"):
            if operands[operand_name] is None:
                raise ValueError(f"shared_expert=True requires {operand_name}.")
        if self.generate_c != (operands["shared_fc1_c"] is not None):
            raise ValueError("shared_fc1_c must be passed iff generate_c (see get_aux_output_shapes).")
        tokens = self.max_tokens_per_rank
        hidden = self.hidden_size
        gateup = self.intermediate_gateup_size
        # (dtype, shape, token-indexed); a token-indexed tensor needs at least ``tokens`` rows.
        expected = {
            "shared_activation": (tokens, hidden),
            "shared_fc1_weight": (1, hidden, gateup),
            "shared_fc2_weight": (1, gateup // 2, hidden),
            "shared_output": (tokens, hidden),
            "shared_fc1_c": (self.shared_token_rows, gateup),
        }
        for operand_name, operand in operands.items():
            if operand is None:
                continue
            if operand.element_type is not cutlass.BFloat16:
                raise TypeError(f"{operand_name} must be BFloat16, got {operand.element_type}.")
            shape = expected[operand_name]
            if len(operand.shape) != len(shape):
                raise ValueError(f"{operand_name} must be rank {len(shape)}.")
            for axis, (extent, expected_extent) in enumerate(zip(operand.shape, shape)):
                if isinstance(extent, int) and extent != expected_extent:
                    raise ValueError(f"{operand_name} axis {axis} has {extent} entries, expected {expected_extent}.")

    def _prepare_shared_operands(
        self,
        shared_activation: Optional[cute.Tensor],
        shared_fc1_weight: Optional[cute.Tensor],
        shared_fc2_weight: Optional[cute.Tensor],
        shared_output: Optional[cute.Tensor],
        shared_fc1_c: Optional[cute.Tensor],
    ) -> dict:
        """The shared ``_kernel`` arguments: TMA load descriptors, the store atoms and the GEMM-domain outputs.
        Empty without a shared expert, so such a kernel keeps its signature."""
        if not self.shared_expert:
            return {}
        singleton = Int32(1)
        hidden = self.hidden_size
        gateup = self.intermediate_gateup_size
        downproj = gateup // 2
        tokens = self.max_tokens_per_rank
        token_rows = self.shared_token_rows
        shared_fc1_output = self._device_workspace.tensor(self.shared_fc1_output_region)

        def weight_view(weight: cute.Tensor, rows: int, columns: int) -> cute.Tensor:
            """(1, K, M) expert bank -> (M, K, 1), as the routed weights are viewed."""
            return cute.make_tensor(
                weight.iterator,
                cute.make_layout((Int32(rows), Int32(columns), singleton), stride=(weight.stride[2], weight.stride[1], 0)),
            )

        def token_view(tensor: cute.Tensor, rows: int, columns: int) -> cute.Tensor:
            return cute.make_tensor(
                tensor.iterator,
                cute.make_layout((rows, Int32(columns), singleton), stride=(tensor.stride[0], tensor.stride[1], 0)),
            )

        shared_fc1_output_gemm = token_view(shared_fc1_output, token_rows, downproj)
        (
            fc1_tma_a_tensor,
            fc1_tma_a_atom,
            fc2_tma_a_tensor,
            fc2_tma_a_atom,
            fc1_tma_b_tensor,
            fc1_tma_b_atom_or_pair,
            fc2_tma_b_tensor,
            fc2_tma_b_atom_or_pair,
        ) = self._mainloop.prepare_tma_load_params(
            fc1_a=weight_view(shared_fc1_weight, gateup, hidden),
            # Shared FC1 B is this rank's dense token tensor: a plain tiled TMA leg, no dispatch.
            fc1_b=token_view(shared_activation, tokens, hidden),
            fc2_a=weight_view(shared_fc2_weight, hidden, downproj),
            fc2_b=shared_fc1_output_gemm,
        )
        shared_fc2_output = cute.make_tensor(
            shared_output.iterator,
            cute.make_layout(
                (tokens, 1, hidden), stride=(shared_output.stride[0], shared_output.stride[0], shared_output.stride[1])
            ),
        )
        # The routed epilogue stores the shared FC1 tiles; the shared instance the local FC2 tiles.
        fc1_output_tma_atom, fc1_output_tma_tensor, _, _ = self.epilogue.prepare_tma_store_params(
            shared_fc1_output_gemm, shared_fc2_output
        )
        _, _, fc2_output_tma_atom, fc2_output_tma_tensor = self.shared_epilogue.prepare_tma_store_params(
            shared_fc1_output_gemm, shared_fc2_output
        )
        # STG hands the epilogue the real GMEM tensor; TMA hands it the fake TMA-domain template.
        if cutlass.const_expr(self.use_stg_fc1):
            fc1_epilogue_output = shared_fc1_output_gemm
        else:
            fc1_epilogue_output = fc1_output_tma_tensor
        return dict(
            shared_tma=SharedExpertTmaParams(
                fc1_tma_a_tensor=fc1_tma_a_tensor,
                fc1_tma_a_atom=fc1_tma_a_atom,
                fc2_tma_a_tensor=fc2_tma_a_tensor,
                fc2_tma_a_atom=fc2_tma_a_atom,
                fc1_tma_b_tensor=fc1_tma_b_tensor,
                fc1_tma_b_atom_or_pair=fc1_tma_b_atom_or_pair,
                fc2_tma_b_tensor=fc2_tma_b_tensor,
                fc2_tma_b_atom_or_pair=fc2_tma_b_atom_or_pair,
            ),
            shared_fc1_output_tma_atom=fc1_output_tma_atom,
            shared_fc1_output=fc1_epilogue_output,
            shared_fc2_output_tma_atom=fc2_output_tma_atom,
            shared_fc2_output_tma_tensor=fc2_output_tma_tensor,
            shared_fc2_output=shared_fc2_output,
            shared_fc1_c=None if shared_fc1_c is None else token_view(shared_fc1_c, token_rows, gateup),
        )

    def _shared_counter_bindings(self):
        """Device-side shared FC1 done counter pointer (None without a shared expert)."""
        if not self.shared_expert:
            return None
        return self._device_workspace.tensor(self.shared_fc1_done_counter_region).iterator

    def _shared_device_bindings(
        self,
        shared_tma: Optional[SharedExpertTmaParams],
        shared_fc1_output_tma_atom: Optional[cute.CopyAtom],
        shared_fc1_output: Optional[cute.Tensor],
        shared_fc2_output_tma_atom: Optional[cute.CopyAtom],
        shared_fc2_output_tma_tensor: Optional[cute.Tensor],
        shared_fc2_output: Optional[cute.Tensor],
        shared_fc1_c: Optional[cute.Tensor],
    ) -> Tuple[dict, dict, dict]:
        """The shared keyword arguments of the TMA-A, TMA-B and epilogue warps (empty when disabled)."""
        if not self.shared_expert:
            return {}, {}, {}
        tma_a_args = dict(
            shared_fc1_tma_a_tensor=shared_tma.fc1_tma_a_tensor,
            shared_fc1_tma_a_atom=shared_tma.fc1_tma_a_atom,
            shared_fc2_tma_a_tensor=shared_tma.fc2_tma_a_tensor,
            shared_fc2_tma_a_atom=shared_tma.fc2_tma_a_atom,
        )
        tma_b_args = dict(
            shared_fc1_tma_b_tensor=shared_tma.fc1_tma_b_tensor,
            shared_fc1_tma_b_atom_or_pair=shared_tma.fc1_tma_b_atom_or_pair,
            shared_fc2_tma_b_tensor=shared_tma.fc2_tma_b_tensor,
            shared_fc2_tma_b_atom_or_pair=shared_tma.fc2_tma_b_atom_or_pair,
            shared_fc1_done_counter_pointer=self._shared_counter_bindings(),
        )
        epilogue_args = dict(
            shared=SharedEpilogueBindings(
                base=self.shared_epilogue,
                tma_atom_fc1_output=shared_fc1_output_tma_atom,
                fc1_output=shared_fc1_output,
                fc1_done_counter=self._device_workspace.tensor(self.shared_fc1_done_counter_region),
                fc2_output=shared_fc2_output,
                fc1_c=shared_fc1_c,
                tma_atom_fc2_output=shared_fc2_output_tma_atom,
                fc2_tma_output=shared_fc2_output_tma_tensor,
            )
        )
        return tma_a_args, tma_b_args, epilogue_args


__all__ = [
    "SHARED_QUANT_KIND",
    "SharedExpertKernelMixin",
    "SharedExpertTmaParams",
    "shared_kernel_impl_requirements",
    "shared_kernel_problem_requirements",
]
