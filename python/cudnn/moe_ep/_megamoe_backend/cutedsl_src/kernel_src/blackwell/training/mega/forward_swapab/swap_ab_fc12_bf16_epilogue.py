# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Autonomous epilogue for the fused FC1+FC2 swap-AB BF16 MegaMoE kernel.

Per-thread RMEM tensors flow between the transpose / activation / cast / fc2
store steps as bare ``cute.Tensor`` fragments; their thread distribution is a
fixed physical property of the surrounding atom sequence and is documented in
local comments. FC2 store mappings are finite ``FunctionMapping`` objects
evaluated at runtime to drive metadata lookup and destination pointer math.
"""

import dataclasses
import hashlib
from typing import Callable, ClassVar, List, Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.typing import AddressSpace
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm

from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferDevice
from ......communication.token_protocol import TokenSrcMetadata
from ......quant_def import CombineFormat
from ......api import ImplDesc, KernelComponent, OptionalRequirement, ProblemDesc, StaticOrRuntimeIntegerType
from ......helpers.bi_arithmetic.activation import ActivationVariant, PackedF32, activation_accumulator
from ......helpers.bi_arithmetic.bf16_pointwise import bf16_pointwise
from ......helpers.act_quant import srelu_act, tanh_srelu_act
from ......helpers.flag_batch import GpuReleaseFlagBatchTracker
from ......helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    cp_reduce_async_bulk_add_bf16_s2g,
    movmatrix_b16,
    red_add_relaxed_sys_v2_bf16x2,
)
from ......helpers.smem_workspace import SmemRegion, SmemWorkspace
from .....function_mapping import CoordinateSpace, FunctionMapping
from .....schedulers.fc12_mapping import BlockPhase, SwapAbFc12WorkTileInfo
from .....schedulers.base import SchedulerConsumer
from .swap_ab_fc12_bf16_extension import SwapAbFc12Bf16Extension

# Widths of the [gate | up] blocks along W1's gateup axis that the FC1 path accepts; 0 = gate and up stored apart:
# [inter_half gate | inter_half up].
SupportedGateUpInterleaves = (0, 16)


class Region:
    """Codegen-time region tag for a 16x32 sub-region within a 32x32 tile."""

    Top = 0
    Bottom = 1


# =============================================================================
# TmemTranspose16x32
# =============================================================================


class _TmemTranspose16x32Core:
    """Physical implementation of the 16x32 -> 32x16 TMEM in-place transpose.

    The transpose is a fixed sequence of tcgen05 32-bit element atoms; each
    32-bit slot is an fp32 SwiGLU-fold value for FC1. The (thread, reg) ->
    (tmem_dp, tmem_col) input / output mapping is documented on the
    ``TmemTranspose16x32`` subclass, which is the public entry point.

    Per-thread RMEM coordinate convention:

      - ``lane_idx`` -- warp lane id (= thread index within warp), in [0, 32).
      - ``elem_idx`` -- per-thread reg index, in [0, 16).
    """

    _PermR1 = (0, 8, 2, 10, 4, 12, 6, 14, 1, 9, 3, 11, 5, 13, 7, 15)
    _PermR3 = (0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15)
    _PermR4 = (0, 8, 2, 10, 4, 12, 6, 14, 1, 9, 3, 11, 5, 13, 7, 15)

    _TmemRowStride = 1 << 16
    _io_dtype = cutlass.Float32

    @staticmethod
    def _tmem_layout(num_lanes: int, num_cols: int) -> cute.Layout:
        return cute.make_layout(
            (((num_lanes, num_cols), 1),), stride=(((_TmemTranspose16x32Core._TmemRowStride, 1), 0),)
        )

    @staticmethod
    def _rmem_copy_view(rmem: cute.Tensor, num_regs: int, offset: int = 0) -> cute.Tensor:
        return cute.make_tensor(rmem.iterator + offset, cute.make_layout((((num_regs,), 1),), stride=(((1,), 0),)))

    def __init__(self, tmem_ptr, region: int, reg_tensor: Optional[cute.Tensor] = None) -> None:
        # The whole transpose is built from 32-bit element atoms; _io_dtype
        # drives _src_regs / output / every LDTM/STTM atom below, so guard the
        # invariant once here (tautological today, defensive against future
        # dtype edits).
        if cutlass.const_expr(self._io_dtype.width != 32):
            raise TypeError(
                f"{type(self).__name__} requires a 32-bit _io_dtype (the "
                f"transpose uses 32-bit element atoms), got {self._io_dtype} "
                f"(width {self._io_dtype.width})."
            )

        half_lane_off = 16 * self._TmemRowStride
        if region == Region.Top:
            src_ptr = tmem_ptr
            dst_ptr = tmem_ptr
        elif region == Region.Bottom:
            src_ptr = tmem_ptr + half_lane_off
            dst_ptr = tmem_ptr + 16
        else:
            raise ValueError("region must be Region.Top or Region.Bottom")

        self.region = region

        self._tmem_src_full = cute.make_tensor(src_ptr, self._tmem_layout(16, 32))
        self._tmem_dst_full = cute.make_tensor(dst_ptr, self._tmem_layout(32, 16))
        self._tmem_dst_top = cute.make_tensor(dst_ptr, self._tmem_layout(16, 16))
        self._tmem_dst_bot = cute.make_tensor(dst_ptr + half_lane_off, self._tmem_layout(16, 16))

        self._atom_ld16x64 = cute.make_copy_atom(tcgen05.Ld16x64bOp(tcgen05.Repetition.x16), self._io_dtype)
        self._atom_st16x128 = cute.make_copy_atom(tcgen05.St16x128bOp(tcgen05.Repetition.x8), self._io_dtype)
        self._atom_st32x32 = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), self._io_dtype)
        self._atom_ld16x256 = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x2), self._io_dtype)
        self._atom_ld16x128 = cute.make_copy_atom(tcgen05.Ld16x128bOp(tcgen05.Repetition.x4), self._io_dtype)

        self._src_regs = cute.make_rmem_tensor((16,), self._io_dtype)
        # ``output`` is a bare (16,) RMEM fragment; its (lane_idx, elem_idx)
        # distribution after all four rounds is the transpose output mapping
        # documented on ``TmemTranspose16x32``.
        self.output = cute.make_rmem_tensor((16,), self._io_dtype)

        # skip-R1.Load mode: ``reg_tensor`` must already be in the transpose
        # input distribution (see ``TmemTranspose16x32``); we copy it in lieu
        # of the R1 LDTM.
        # Weak entry guard (replaces the removed input contract): the transpose
        # atoms are 32-bit element atoms over exactly 16 regs/lane, so the fed
        # tensor must be a 32-bit element type of size 16.
        self._reg_tensor = reg_tensor
        if reg_tensor is not None:
            if cutlass.const_expr(reg_tensor.element_type.width != 32):
                raise TypeError(
                    f"{type(self).__name__} reg_tensor must be a 32-bit element "
                    f"type, got element type "
                    f"{reg_tensor.element_type} (width {reg_tensor.element_type.width})."
                )
            if cutlass.const_expr(cute.size(reg_tensor) != 16):
                raise ValueError(
                    f"{type(self).__name__} reg_tensor must hold exactly 16 elements, got {cute.size(reg_tensor)}."
                )
            for r in range(16):
                self._src_regs[r] = reg_tensor[r]

    # -- R1 ------------------------------------------------------------------

    def r1_load(self) -> None:
        """LDTM src region -> ``_src_regs``.  No-op in skip-R1.Load mode."""
        if self._reg_tensor is not None:
            return
        cute.copy(self._atom_ld16x64, self._tmem_src_full, self._rmem_copy_view(self._src_regs, 16))

    def r1_perm(self) -> None:
        for r in range(16):
            self.output[r] = self._src_regs[self._PermR1[r]]

    def r1_store(self) -> None:
        cute.copy(self._atom_st16x128, self._rmem_copy_view(self.output, 16), self._tmem_src_full)

    # -- R2 ------------------------------------------------------------------

    def r2_load(self) -> None:
        cute.copy(self._atom_ld16x64, self._tmem_src_full, self._rmem_copy_view(self._src_regs, 16))

    def r2_store(self) -> None:
        cute.copy(self._atom_st32x32, self._rmem_copy_view(self._src_regs, 16), self._tmem_dst_full)

    # -- R3 ------------------------------------------------------------------

    def r3_load_top(self) -> None:
        cute.copy(self._atom_ld16x256, self._tmem_dst_top, self._rmem_copy_view(self._src_regs, 8, offset=0))

    def r3_load_bot(self) -> None:
        cute.copy(self._atom_ld16x256, self._tmem_dst_bot, self._rmem_copy_view(self._src_regs, 8, offset=8))

    def r3_perm(self) -> None:
        for r in range(16):
            self.output[r] = self._src_regs[self._PermR3[r]]

    def r3_store(self) -> None:
        cute.copy(self._atom_st32x32, self._rmem_copy_view(self.output, 16), self._tmem_dst_full)

    # -- R4 ------------------------------------------------------------------

    def r4_load_top(self) -> None:
        cute.copy(self._atom_ld16x128, self._tmem_dst_top, self._rmem_copy_view(self._src_regs, 8, offset=0))

    def r4_load_bot(self) -> None:
        cute.copy(self._atom_ld16x128, self._tmem_dst_bot, self._rmem_copy_view(self._src_regs, 8, offset=8))

    def r4_perm(self) -> None:
        for r in range(16):
            self.output[r] = self._src_regs[self._PermR4[r]]

    def r4_store(self) -> None:
        cute.copy(self._atom_st32x32, self._rmem_copy_view(self.output, 16), self._tmem_dst_full)

    def from_r1_perm_until_last_store(self) -> cute.Tensor:
        self.r1_perm()
        self.r1_store()
        self.r2_load()
        self.r2_store()
        self.r3_load_top()
        self.r3_load_bot()
        self.r3_perm()
        self.r3_store()
        self.r4_load_top()
        self.r4_load_bot()
        self.r4_perm()
        return self.output


class TmemTranspose16x32(_TmemTranspose16x32Core):
    """FC1 16x32 -> 32x16 TMEM in-place transpose.

    The per-thread RMEM ``(lane_idx, elem_idx) -> (tmem_dp, tmem_col)`` mapping
    is fixed by the underlying atom sequence. Each slot is an fp32 SwiGLU-fold
    value and ``tmem_col`` is the intermediate-output index.

    Input distribution -- what each (lane_idx, elem_idx) reg holds on entry
    (i.e. straight after the 16-dp x 32-col source LDTM, or as fed in via
    ``reg_tensor`` for skip-R1.Load mode):

        tmem_dp  = elem_idx * 2 + (lane_idx // 2) % 2          # in [0, 32)
        tmem_col = (lane_idx % 2) * 8 + lane_idx // 4          # in [0, 16)

    Output distribution -- after all four rounds, the 32-dp x 16-col result has
    each lane owning one full dp-row of 16 cols:

        tmem_dp  = lane_idx                                    # in [0, 32)
        tmem_col = elem_idx                                    # in [0, 16)
    """


# =============================================================================
# TmemTranspose32x32Inplace
# =============================================================================


class TmemTranspose32x32Inplace:
    """fc1 epi 32x32 in-place TMEM transpose: two ``TmemTranspose16x32``
    sub-instances (``top`` = lanes 0..15, ``bot`` = lanes 16..31).

    Optional ``reg_tensor_top`` / ``reg_tensor_bot`` enable skip-R1.Load mode
    for both halves; they must be provided or omitted together.
    """

    def __init__(
        self, tmem_ptr, reg_tensor_top: Optional[cute.Tensor] = None, reg_tensor_bot: Optional[cute.Tensor] = None
    ) -> None:
        if (reg_tensor_top is None) != (reg_tensor_bot is None):
            raise ValueError(
                "TmemTranspose32x32Inplace: reg_tensor_top and reg_tensor_bot "
                "must be provided or omitted together (both halves either "
                "skip-R1.Load or do R1.Load)."
            )
        self.top = TmemTranspose16x32(tmem_ptr, Region.Top, reg_tensor=reg_tensor_top)
        self.bot = TmemTranspose16x32(tmem_ptr, Region.Bottom, reg_tensor=reg_tensor_bot)

    def issue_through_r4_load(self) -> None:
        """Rounds 1..3 plus the final (r4) load issue. The r4 loads' registers are not
        consumed here, so independent register/GMEM work slotted between this and
        ``finish_r4_perm`` executes under the final TMEM load latency."""
        self.bot.r1_perm()
        self.top.r1_perm()
        self.bot.r1_store()
        self.top.r1_store()

        self.bot.r2_load()
        self.top.r2_load()
        self.top.r2_store()
        self.bot.r2_store()

        self.top.r3_load_top()
        self.top.r3_load_bot()
        self.bot.r3_load_top()
        self.bot.r3_load_bot()
        self.top.r3_perm()
        self.bot.r3_perm()
        self.top.r3_store()
        self.bot.r3_store()

        self.top.r4_load_top()
        self.top.r4_load_bot()
        self.bot.r4_load_top()
        self.bot.r4_load_bot()

    def finish_r4_perm(self) -> Tuple[cute.Tensor, cute.Tensor]:
        self.top.r4_perm()
        self.bot.r4_perm()
        return self.top.output, self.bot.output

    def from_r1_perm_until_last_store(self) -> Tuple[cute.Tensor, cute.Tensor]:
        self.issue_through_r4_load()
        return self.finish_r4_perm()


class TmemTranspose32x64B16Movm:
    """FC2 warp-local 32-hidden x 64-token BF16 transpose using MOVM.

    Input is the flat ``[top, bottom]`` distribution produced by two
    16dp256bit accumulator loads followed by ``fc2_f2fp``. Output
    ``(lane_idx, elem_idx)`` coordinates are:

        token  = lane_idx + 32 * (elem_idx // 32)
        hidden = elem_idx % 32

    The fixed register permutation between MOVM and STTM is an SSA rename. It
    keeps each thread's two complete hidden-32 rows without any lane exchange.
    """

    _tmem_row_stride = 1 << 16
    _store_reg_source_indices = (
        0,
        2,
        1,
        3,
        16,
        18,
        17,
        19,
        8,
        10,
        9,
        11,
        24,
        26,
        25,
        27,
        4,
        6,
        5,
        7,
        20,
        22,
        21,
        23,
        12,
        14,
        13,
        15,
        28,
        30,
        29,
        31,
    )

    @staticmethod
    def _tmem_layout(num_lanes: int, num_cols: int) -> cute.Layout:
        return cute.make_layout(
            (((num_lanes, num_cols), 1),), stride=(((TmemTranspose32x64B16Movm._tmem_row_stride, 1), 0),)
        )

    @staticmethod
    def _rmem_copy_view(rmem: cute.Tensor, num_regs: int, offset: int = 0) -> cute.Tensor:
        return cute.make_tensor(rmem.iterator + offset, cute.make_layout((((num_regs,), 1),), stride=(((1,), 0),)))

    @cute.jit
    def __init__(self, tmem_ptr, reg_tensor: cute.Tensor) -> None:
        if cutlass.const_expr(reg_tensor.element_type is not cutlass.BFloat16):
            raise TypeError(f"{type(self).__name__} expects BF16 input after f2fp, got {reg_tensor.element_type}.")
        if cutlass.const_expr(cute.size(reg_tensor) != 64):
            raise ValueError(f"{type(self).__name__} expects 64 BF16 elements, got {cute.size(reg_tensor)}.")

        movm_words = movmatrix_b16(cute.recast_tensor(reg_tensor, cutlass.Int32))
        self._store_words = cute.make_rmem_tensor(movm_words.layout, movm_words.element_type)
        for store_reg in cutlass.range_constexpr(32):
            self._store_words[store_reg] = movm_words[self._store_reg_source_indices[store_reg]]

        half_lane_offset = 16 * self._tmem_row_stride
        self._tmem_top = cute.make_tensor(tmem_ptr, self._tmem_layout(16, 32))
        self._tmem_bottom = cute.make_tensor(tmem_ptr + half_lane_offset, self._tmem_layout(16, 32))
        self._tmem_full = cute.make_tensor(tmem_ptr, self._tmem_layout(32, 32))
        self._store_atom = cute.make_copy_atom(tcgen05.St16x128bOp(tcgen05.Repetition.x8), cutlass.Float32)
        self._load_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)

    @cute.jit
    def __call__(self) -> cute.Tensor:
        movm_words_f32 = cute.recast_tensor(self._store_words, cutlass.Float32)
        cute.copy(self._store_atom, self._rmem_copy_view(movm_words_f32, 16), self._tmem_top)
        cute.copy(self._store_atom, self._rmem_copy_view(movm_words_f32, 16, offset=16), self._tmem_bottom)

        output_words = cute.make_rmem_tensor((32,), cutlass.Float32)
        cute.copy(self._load_atom, self._tmem_full, self._rmem_copy_view(output_words, 32))
        return cute.recast_tensor(output_words, cutlass.BFloat16)


class SwapABGatedActBF16Epilogue(KernelComponent):
    """Autonomous epilogue for the swap-AB SwiGLU BF16 kernel.

    ``run()`` is the single entry point the kernel calls inside the epi
    warp body.  The kernel's responsibility is reduced to:

      - allocate / free TMEM and build ``acc_tensor``
      - construct the AB / acc pipelines
      - obtain the scheduler consumer

    Everything else (acc consumer state, task-tile loop, TMA store commit /
    drain, per-subtile dispatch) lives inside this class.
    """

    _EpilogueSyncWaitBarId = 1  # Arrive and wait only
    _EpilogueAsyncBarIdBase = 4  # Some arrive, the others arrive and wait
    _EpilogueFc1GateUpInterleave = 16
    _EpilogueTokenTileSize = 64  # Fundamentally the epi_tile_n
    _EpilogueFc1IntermediateGateUpTileSize = 128  # Fundamentally epi_tile_m
    _EpilogueFc1IntermediateDownTileSize = 64  # Fundamentally epi_tile_m // 2
    _EpilogueFc2HiddenTileSize = 128  # Fundamentally epi_tile_m
    _EpilogueWarpCnt = 4
    # One warp owns this many intermediate_down outputs per token: the TMEM transpose gives each
    # warp 32 accumulator rows, which the gate/up interleave halves.
    _EpilogueFc1IntermediateDownPerWarp = 16
    smem_scratch_overlay: ClassVar[str] = "blackwell.swap_ab_gated_act_bf16_epilogue.scratch"
    fc1_staging_region: ClassVar[str] = "blackwell.swap_ab_gated_act_bf16_epilogue.fc1_staging"
    fc2_staging_region: ClassVar[str] = "blackwell.swap_ab_gated_act_bf16_epilogue.fc2_staging"
    shared_fc2_staging_region: ClassVar[str] = "blackwell.swap_ab_gated_act_bf16_epilogue.fc2_staging.shared"
    _ScratchByteAlignment = 128

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "hidden_size": StaticOrRuntimeIntegerType,
            "intermediate_gateup_size": StaticOrRuntimeIntegerType,
            "combine_format": CombineFormat,
            "gate_up_clamp": OptionalRequirement(Optional[float]),
            "batch_invariant": OptionalRequirement(bool),
            "gate_up_interleave": OptionalRequirement(int),
            # SiTU (Kimi K3) selects a different gated-activation core; optional so
            # existing SwiGLU descriptors stay valid unchanged. See _resolve_situ_betas.
            "swiglu_alpha": OptionalRequirement(Optional[float]),
            "swiglu_beta": OptionalRequirement(Optional[float]),
            "situ_beta": OptionalRequirement(Optional[float]),
            "situ_linear_beta": OptionalRequirement(Optional[float]),
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, object]:
        return {
            "mma_tiler_mnk": tuple,
            "cluster_shape_mn": tuple,
            "use_2cta_instrs": bool,
            "fc2_use_bulk": bool,
            "communication_enabled": bool,
            "act_func": OptionalRequirement(Optional[str]),
            "tanh_clamp_scale": OptionalRequirement(Optional[float]),
            "fc1_epi_flag_batch": int,
            "fc2_epi_flag_batch": int,
            "fc2_tma_stages": OptionalRequirement(int),
            "use_stg_fc1": OptionalRequirement(bool),
            "generate_c": OptionalRequirement(bool),
            "reduce_topk_in_kernel": OptionalRequirement(bool),
            "token_back_push_data": OptionalRequirement(bool),
            "combine_dedup": OptionalRequirement(bool),
        }

    @staticmethod
    def _resolve_situ_betas(problem_desc: ProblemDesc) -> Tuple[Optional[float], Optional[float]]:
        """Resolve the SiTU (Kimi K3) betas from the ProblemDesc; ``(None, None)`` means SwiGLU.

        Both betas must be given together, and SiTU excludes ``gate_up_clamp``. They are baked in at
        codegen time exactly like ``gate_up_clamp``, so the enclosing KernelClass must also fold them
        into its ``name()`` cache key.
        """
        beta = problem_desc.get("situ_beta")
        linear_beta = problem_desc.get("situ_linear_beta")
        if (beta is None) != (linear_beta is None):
            raise ValueError(f"situ_beta and situ_linear_beta must be set together, got {beta} and {linear_beta}.")
        if beta is None:
            return None, None
        if beta <= 0 or linear_beta <= 0:
            raise ValueError(f"SiTU beta parameters must be positive, got {beta} and {linear_beta}.")
        if problem_desc["gate_up_clamp"] is not None:
            raise ValueError("SiTU does not support gate_up_clamp; the two activation variants are exclusive.")
        return float(beta), float(linear_beta)

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc, *, fc1_projections: int = 2) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.acc_dtype = cutlass.Float32
        self.hidden_size = problem_desc["hidden_size"]
        self.intermediate_gateup_size = problem_desc["intermediate_gateup_size"]
        self.combine_format = problem_desc["combine_format"]
        self.gate_up_clamp = problem_desc.get("gate_up_clamp")
        self.batch_invariant = problem_desc.get("batch_invariant", False)
        self.act_func = impl_desc.get("act_func")
        self.fc1_projections = fc1_projections
        self.tanh_clamp_scale = impl_desc.get("tanh_clamp_scale")
        self.gate_up_interleave = problem_desc.get("gate_up_interleave", self._EpilogueFc1GateUpInterleave)
        if self.gate_up_interleave not in SupportedGateUpInterleaves:
            raise ValueError(
                f"gate_up_interleave must be one of {SupportedGateUpInterleaves}, got {self.gate_up_interleave}."
            )
        self.activation_suffix = ""
        if self.fc1_projections == 1:
            if self.gate_up_interleave != self._EpilogueFc1GateUpInterleave:
                raise ValueError("BF16 pointwise activation requires a single FC1 accumulator.")
        elif self.batch_invariant:
            self.situ_beta = problem_desc.get("situ_beta")
            self.situ_linear_beta = problem_desc.get("situ_linear_beta")
            # The ordered BI recipe clamps gate and up before either activation.
            self.activation_variant = ActivationVariant(
                "bf16", "situ" if self.situ_beta is not None else "swiglu",
                problem_desc.get("swiglu_alpha"), problem_desc.get("swiglu_beta"),
                self.situ_beta, self.situ_linear_beta, self.gate_up_clamp,
            )
            if (
                self.activation_variant.swiglu_alpha is not None
                or self.situ_beta is not None
                or self.gate_up_clamp is not None
            ):
                signature = repr(self.activation_variant.signature).encode()
                self.activation_suffix = "_act" + hashlib.sha256(signature).hexdigest()[:16]
        else:
            if problem_desc.get("swiglu_alpha") is not None or problem_desc.get("swiglu_beta") is not None:
                raise ValueError("Custom BF16 SwiGLU requires batch_invariant=True.")
            self.situ_beta, self.situ_linear_beta = self._resolve_situ_betas(problem_desc)
        self.mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        self.cluster_shape_mn = impl_desc["cluster_shape_mn"]
        self.use_2cta_instrs = impl_desc["use_2cta_instrs"]
        self.fc2_use_bulk = impl_desc["fc2_use_bulk"]
        self.communication_enabled = impl_desc["communication_enabled"]
        self.fc1_epi_flag_batch = impl_desc["fc1_epi_flag_batch"]
        self.fc2_epi_flag_batch = impl_desc["fc2_epi_flag_batch"]
        self.use_stg_fc1 = impl_desc.get("use_stg_fc1", False)
        self.generate_c = impl_desc.get("generate_c", False)
        if self.generate_c and not self.communication_enabled:
            raise ValueError("generate_c targets the receiver-side pool; it requires the communication path.")

        if self.communication_enabled:
            for field_name in ("reduce_topk_in_kernel", "token_back_push_data"):
                if field_name not in impl_desc:
                    raise KeyError(f"Communication-enabled Epilogue requires ImplDesc field {field_name!r}.")
        self.reduce_topk_in_kernel = impl_desc.get("reduce_topk_in_kernel", False)
        self.token_back_push_data = impl_desc.get("token_back_push_data", False)
        if not self.communication_enabled and (self.reduce_topk_in_kernel or self.token_back_push_data):
            raise ValueError("A communication-disabled Epilogue cannot enable communication policies.")
        self.combine_dedup = bool(impl_desc.get("combine_dedup", False))
        if self.combine_dedup and not (self.communication_enabled and self.token_back_push_data):
            raise ValueError("combine_dedup needs the communication path and the combine warps (no epi_warps).")
        if self.combine_dedup and self.reduce_topk_in_kernel:
            raise ValueError("combine_dedup never reduces in the kernel.")

        # The FC1 hand-off and the FC2 combine wire are both plain BF16 data.
        self.fc1_output_dtype = cutlass.BFloat16
        if self.combine_format.is_quantized:
            raise ValueError(
                f"The BF16 epilogue supports only the unquantized bf16 combine format, got {self.combine_format}."
            )
        self.token_back_enabled = self.token_back_push_data
        self.fc2_output_is_local = not self.communication_enabled or self.token_back_push_data
        # Combine dedup resolves every row on its own (peer row or local pool row): per-token UBLK, never the tile TMA.
        self.fc2_use_tma = self.fc2_use_bulk and self.fc2_output_is_local and not self.combine_dedup
        self.fc2_use_ublk = self.fc2_use_bulk and (not self.fc2_output_is_local or self.combine_dedup)
        if self.reduce_topk_in_kernel and self.combine_format.act_dtype is not cutlass.BFloat16:
            raise ValueError("In-kernel top-k reduction requires a BF16 combine format.")
        self.reduce_topk_in_epilogue = self.reduce_topk_in_kernel and not self.token_back_push_data
        if (
            isinstance(self.hidden_size, int)
            and not self.fc2_use_bulk
            and not self.reduce_topk_in_epilogue
            and self.hidden_size % 16 != 0
        ):
            raise ValueError(
                "FC2 direct STG issues 256-bit BF16 stores and requires hidden_size divisible by 16; "
                f"got {self.hidden_size}. Enable an FC2 bulk-store path for this shape."
            )
        if not 1 <= self.fc1_epi_flag_batch <= 32 or not 1 <= self.fc2_epi_flag_batch <= 32:
            raise ValueError("Epilogue flag batch sizes must be in [1, 32].")
        # Interleaved gate/up pairs halve the output width of an accumulator tile.
        # Both pointwise and separate gate/up produce all 128 columns per block.
        self.cta_tile_intermediate_downproj = self._EpilogueFc1IntermediateDownTileSize * (
            2 if self.fc1_projections == 1 or self.gate_up_interleave == 0 else 1
        )
        self.cluster_tile_intermediate_downproj = self.cta_tile_intermediate_downproj * self.cluster_shape_mn[0]

        atom_thr_size = 2 if self.use_2cta_instrs else 1
        self.cta_tile_m = self._EpilogueFc2HiddenTileSize
        self.cta_tile_n = self.mma_tiler_mnk[1]
        self.cta_tile_k = self.mma_tiler_mnk[2]
        assert self.mma_tiler_mnk[0] // atom_thr_size == self.cta_tile_m
        assert self.cta_tile_n % self._EpilogueTokenTileSize == 0
        tmem_plan = impl_desc["tmem_plan"]
        self.num_tmem_alloc_cols = tmem_plan.allocation_columns
        self.num_accumulator_stages = tmem_plan.accumulator_stage_count
        self.num_accumulator_pipeline_stages = tmem_plan.accumulator_pipeline_stages
        self.num_accumulator_tmem_cols = tmem_plan.accumulator_columns
        self.accumulator_shape = (self.cta_tile_m, self.cta_tile_n, tmem_plan.accumulator_stage_count)
        self.accumulator_stride = (1 << 16, 1, tmem_plan.accumulator_stage_stride_columns)

        if isinstance(self.hidden_size, int) and self.hidden_size % (self.cta_tile_m * self.cluster_shape_mn[0]) == 0:
            self.fc2_hidden_needs_predicate: bool = False
        else:
            self.fc2_hidden_needs_predicate: bool = True

        if isinstance(self.intermediate_gateup_size, int):
            self.intermediate_downproj: Optional[int] = self.intermediate_gateup_size // self.fc1_projections
        else:
            self.intermediate_downproj: Optional[int] = None

        self.subtile_cnt = self.cta_tile_n // self._EpilogueTokenTileSize
        if self.gate_up_interleave == 0:
            if not isinstance(self.intermediate_gateup_size, int):
                raise ValueError("gate_up_interleave 0 (gate and up stored apart) needs a static intermediate size.")
            # A warp stores its outputs of a token as one window, predicated as a whole.
            down_per_warp = self.cta_tile_intermediate_downproj // self._EpilogueWarpCnt
            if self.intermediate_downproj % down_per_warp != 0:
                raise ValueError(
                    f"gate_up_interleave 0 needs whole {down_per_warp}-wide per-warp windows, got a "
                    f"down-projection width of {self.intermediate_downproj}."
                )

        # Each 64-column half of a token subtile needs one BF16 staging tile.
        self.fc1_staging_stages_per_subtile = (
            self.cta_tile_intermediate_downproj // self._EpilogueFc1IntermediateDownTileSize
        )
        self.fc1_staging_stage_bytes = (
            self._EpilogueTokenTileSize * self._EpilogueFc1IntermediateDownTileSize * self.fc1_output_dtype.width // 8
        )
        self.fc1_staging_bytes = self.subtile_cnt * self.fc1_staging_stages_per_subtile * self.fc1_staging_stage_bytes

        requested_fc2_tma_stages = impl_desc.get("fc2_tma_stages")
        if requested_fc2_tma_stages is not None and not 1 <= requested_fc2_tma_stages <= self.subtile_cnt:
            raise ValueError(f"fc2_tma_stages must be in [1, {self.subtile_cnt}], got {requested_fc2_tma_stages}.")
        if self.fc2_use_bulk:
            single_stage_region = self._make_fc2_single_stage_region()
            if self.fc2_use_ublk and single_stage_region.nbytes % 16 != 0:
                raise ValueError("Each FC2 UBLK staging stage must occupy a multiple of 16 bytes.")
            # Additional stages trade mainloop SMEM for store overlap.
            self.fc2_tma_stages = requested_fc2_tma_stages if requested_fc2_tma_stages is not None else 1
            self.fc2_staging_spec: Optional[SmemRegion] = self._make_fc2_staging_region(self.fc2_tma_stages)
        else:
            self.fc2_tma_stages = 0
            self.fc2_staging_spec = None

    @classmethod
    def epilogue_sync_barrier(cls) -> pipeline.NamedBarrier:
        """The one barrier every epilogue rendezvous uses: all four warps, arrive-and-wait.

        Reused rather than split per purpose because the participant set is always the same 128
        threads and no two uses are ever in flight together -- the tile-boundary rendezvous sits
        outside the subtile loop and FC2's bulk-store handshake belongs to a different work tile.
        """
        return pipeline.NamedBarrier(barrier_id=cls._EpilogueSyncWaitBarId, num_threads=32 * cls._EpilogueWarpCnt)

    def register_smem_regions(
        self, smem_workspace: SmemWorkspace, shared_fc2_staging_spec: Optional[SmemRegion] = None
    ) -> None:
        """Declare the epilogue scratch as one allocation shared by exclusive lifetimes.

        FC1's staging tile and FC2's store tile belong to different work tiles, separated by the
        tile-boundary TMA drain and rendezvous in ``run()``, so they never coexist; the shared expert's
        local FC2 store tile (``shared_fc2_staging_spec``) adds one more.  The shared FC1 tiles stage in the
        routed FC1 lifetime.
        """
        if self.use_stg_fc1 and self.fc2_staging_spec is None and shared_fc2_staging_spec is None:
            return
        overlay = smem_workspace.create_overlay(self.smem_scratch_overlay)
        if shared_fc2_staging_spec is not None:
            overlay.add_lifetime("shared_fc2_staging").register_tensor(
                self.shared_fc2_staging_region,
                shared_fc2_staging_spec.dtype,
                shared_fc2_staging_spec.shape,
                stride=shared_fc2_staging_spec.stride,
                swizzle=shared_fc2_staging_spec.swizzle,
                byte_alignment=shared_fc2_staging_spec.byte_alignment,
            )
        if not self.use_stg_fc1:
            overlay.add_lifetime("fc1_staging").register_tensor(
                self.fc1_staging_region, cutlass.Int8, (self.fc1_staging_bytes,), byte_alignment=128
            )
        if self.fc2_staging_spec is not None:
            overlay.add_lifetime("fc2_staging").register_tensor(
                self.fc2_staging_region,
                self.fc2_staging_spec.dtype,
                self.fc2_staging_spec.shape,
                stride=self.fc2_staging_spec.stride,
                swizzle=self.fc2_staging_spec.swizzle,
                byte_alignment=self.fc2_staging_spec.byte_alignment,
            )

    def fc1_staged_smem_layout(
        self, n_stages: int, without_stage_mode: bool = False
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        layout = sm100_utils.make_smem_layout_epi(
            self.fc1_output_dtype,
            utils.LayoutEnum.ROW_MAJOR,
            (self._EpilogueTokenTileSize, self._EpilogueFc1IntermediateDownTileSize),
            n_stages,
        )
        if without_stage_mode:
            return cute.select(layout, mode=[0, 1])
        return layout

    def fc2_tma_staged_smem_spec(self, n_stages: int) -> Tuple[Tuple, Tuple, Tuple[int, int, int]]:
        """Return the bank-conflict-free token-major FC2 TMA staging layout (BF16 wire)."""
        stage_stride = self._EpilogueTokenTileSize * self._EpilogueFc2HiddenTileSize
        wire_dtype = self.combine_format.act_dtype
        if wire_dtype is not cutlass.BFloat16:
            raise ValueError(f"Unsupported FC2 TMA staging dtype {wire_dtype}.")
        shape = ((32, 2), (64, 2), n_stages)
        stride = ((64, 2048), (1, 4096), stage_stride if n_stages > 1 else 0)
        swizzle = (3, 4, 3)
        return shape, stride, swizzle

    def fc2_tma_staged_smem_layout(self, n_stages: int, without_stage_mode: bool = False) -> cute.ComposedLayout:
        shape, stride, swizzle = self.fc2_tma_staged_smem_spec(n_stages)
        layout = cute.make_composed_layout(cute.make_swizzle(*swizzle), 0, cute.make_layout(shape, stride=stride))
        if without_stage_mode:
            return cute.select(layout, mode=[0, 1])
        return layout

    def _make_fc2_single_stage_region(self) -> SmemRegion:
        """Describe one FC2 bulk-staging subtile for TMA or UBLK."""
        if self.fc2_use_tma:
            shape, stride, swizzle = self.fc2_tma_staged_smem_spec(1)
            return SmemRegion(
                name="",
                kind="tensor",
                dtype=self.combine_format.act_dtype,
                shape=shape[:-1],
                stride=stride[:-1],
                swizzle=swizzle,
                byte_alignment=128,
            )
        return SmemRegion(
            name="",
            kind="tensor",
            dtype=self.combine_format.act_dtype,
            shape=(self._EpilogueTokenTileSize, self._EpilogueFc2HiddenTileSize),
            stride=(self._EpilogueFc2HiddenTileSize, 1),
            swizzle=None,
            byte_alignment=16,
        )

    def _make_fc2_staging_region(self, stage_count: int) -> SmemRegion:
        single_stage_region = self._make_fc2_single_stage_region()
        return SmemRegion(
            name="",
            kind="tensor",
            dtype=single_stage_region.dtype,
            shape=(*single_stage_region.shape, stage_count),
            stride=(*single_stage_region.stride, single_stage_region.cosize if stage_count > 1 else 0),
            swizzle=single_stage_region.swizzle,
            byte_alignment=single_stage_region.byte_alignment,
        )

    def prepare_tma_store_params(
        self, fc1_output_template: cute.Tensor, fc2_output_template: cute.Tensor
    ) -> Tuple[cute.CopyAtom, cute.Tensor, Optional[cute.CopyAtom], Optional[cute.Tensor]]:
        """Build the optional FC1 TMA store and the optional local FC2 TMA store."""
        if cutlass.const_expr(self.use_stg_fc1):
            # Direct STG consumes the BF16 registers; the caller hands the epilogue the real
            # GMEM tensor instead of a TMA template.
            fc1_atom = None
            fc1_tensor = None
        else:
            fc1_operation = cpasync.CopyBulkTensorTileS2GOp()
            fc1_smem_layout = self.fc1_staged_smem_layout(1, without_stage_mode=True)
            fc1_tile = (self._EpilogueTokenTileSize, self._EpilogueFc1IntermediateDownTileSize)
            fc1_atom, fc1_tensor = cpasync.make_tiled_tma_atom(
                fc1_operation, fc1_output_template, fc1_smem_layout, fc1_tile
            )

        if cutlass.const_expr(self.fc2_use_tma):
            # Keep tiled rest modes dynamic so a single static tile cannot collapse to stride zero.
            runtime_token_extent = cutlass.Int32(fc2_output_template.shape[0])
            runtime_hidden_extent = cutlass.Int32(fc2_output_template.shape[2])
            fc2_token_major_template = cute.make_tensor(
                fc2_output_template.iterator,
                cute.make_layout(
                    (runtime_token_extent, runtime_hidden_extent, cutlass.Int32(1)),
                    stride=(fc2_output_template.stride[0], fc2_output_template.stride[2], 0),
                ),
            )
            fc2_operation = cpasync.CopyBulkTensorTileS2GOp()
            fc2_smem_layout = self.fc2_tma_staged_smem_layout(1, without_stage_mode=True)
            fc2_tile = (self._EpilogueTokenTileSize, self._EpilogueFc2HiddenTileSize)
            fc2_atom, fc2_tensor = cpasync.make_tiled_tma_atom(
                fc2_operation, fc2_token_major_template, fc2_smem_layout, fc2_tile
            )
        else:
            fc2_atom = None
            fc2_tensor = None
        return fc1_atom, fc1_tensor, fc2_atom, fc2_tensor

    @cute.jit
    def run(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        tmem_ptr: cute.Pointer,
        acc_pipeline,
        # ── Sched ────────────────────────────────────────────────────────
        sched_consumer: SchedulerConsumer,
        kernel_extension: SwapAbFc12Bf16Extension,
        # ── tensors ──────────────────────────────────
        tma_atom_fc1_output: Optional[cute.CopyAtom],
        fc1_output: cute.Tensor,  # TMA: fake (m, n, l) domain; STG: the real GMEM tensor
        tma_atom_fc2_output: Optional[cute.CopyAtom],
        fc2_tma_output: Optional[cute.Tensor],  # Domain (physical_token, hidden, l=1)
        fc2_output: cute.Tensor,  # MoE domain (token, topk, hidden)
        fc1_done_counter: cute.Tensor,  # 1D tensor
        tidx: cutlass.Int32,
        topk_scores: Optional[cute.Tensor] = None,  # MoE domain (token,)
        token_src_metadata: Optional[cute.Tensor] = None,
        fc2_done_counter: Optional[cute.Tensor] = None,
        peer_rank_ptr_mapper: Optional[SymmetricBufferDevice] = None,
        fc1_c: Optional[cute.Tensor] = None,  # raw gate+up pool (pool_token, gateup, l=1)
        shared: Optional["SharedEpilogueBindings"] = None,
        combine_output: Optional[cute.Tensor] = None,  # combine dedup: the (token, rank, hidden) rank-slot plane
        local_rank: Optional[cutlass.Int32] = None,  # combine dedup: this rank's slot
    ):
        if cutlass.const_expr(self.combine_dedup and (combine_output is None or local_rank is None)):
            raise ValueError("combine_dedup requires the rank-slot plane and this rank's index.")
        if cutlass.const_expr(not smem_workspace.finalized):
            raise RuntimeError("SwapABGatedActBF16Epilogue.run requires a finalized SmemWorkspace.")
        if cutlass.const_expr(self.use_stg_fc1):
            fc1_staging_pointer = None
        else:
            fc1_staging_pointer = smem_workspace.ptr(self.fc1_staging_region, smem_base)
        if cutlass.const_expr(not self.use_stg_fc1 and tma_atom_fc1_output is None):
            raise ValueError("The FC1 TMA store requires a TMA atom unless use_stg_fc1 is set.")
        if cutlass.const_expr(self.fc2_tma_stages > 0):
            fc2_smem_tensor = smem_workspace.tensor(self.fc2_staging_region, smem_base)
        else:
            fc2_smem_tensor = None
        if cutlass.const_expr(self.fc2_use_tma and (tma_atom_fc2_output is None or fc2_tma_output is None)):
            raise ValueError("FC2 TMA store requires a TMA atom and token-major output tensor.")
        if cutlass.const_expr(
            self.communication_enabled and (token_src_metadata is None or peer_rank_ptr_mapper is None)
        ):
            raise ValueError("Communication-enabled Epilogue requires token metadata and a peer pointer mapper.")
        if cutlass.const_expr(self.token_back_enabled and fc2_done_counter is None):
            raise ValueError("Token-back requires an FC2 done counter.")
        if cutlass.const_expr(self.generate_c and fc1_c is None):
            raise ValueError("generate_c requires a caller-provided fc1_c pool tensor.")
        if cutlass.const_expr(not self.generate_c and fc1_c is not None):
            raise ValueError("fc1_c is only consumed under generate_c; pass None otherwise.")
        tmem_acc = cute.make_tensor(
            cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32),
            cute.make_layout(self.accumulator_shape, stride=self.accumulator_stride),
        )

        fc1_epi = SwapABFc1Epilogue(
            self,
            tidx,
            fc1_staging_pointer,
            kernel_extension,
            tma_atom_fc1_output,
            fc1_output,
            fc1_done_counter,
            topk_scores,
            fc1_c,
        )
        fc2_epi = SwapABFc2Epilogue(
            self,
            tidx,
            fc2_smem_tensor,
            tma_atom_fc2_output,
            fc2_tma_output,
            fc2_output,
            token_src_metadata,
            fc2_done_counter,
            peer_rank_ptr_mapper,
            combine_output,
            local_rank,
        )
        shared_fc1_epi = None
        shared_fc2_epi = None
        if cutlass.const_expr(shared is not None):
            if cutlass.const_expr(self.generate_c and shared.fc1_c is None):
                raise ValueError("generate_c requires the shared expert's fc1_c tensor too.")
            # The shared FC1 tiles run the routed FC1 path into the shared outputs, without a top-k score; the
            # shared FC2 tiles store locally through ``shared.base``.
            shared_fc1_epi = SwapABFc1Epilogue(
                self,
                tidx,
                fc1_staging_pointer,
                kernel_extension,
                shared.tma_atom_fc1_output,
                shared.fc1_output,
                shared.fc1_done_counter,
                None,
                shared.fc1_c,
            )
            shared_fc2_smem_tensor = None
            if cutlass.const_expr(shared.base.fc2_tma_stages > 0):
                shared_fc2_smem_tensor = smem_workspace.tensor(self.shared_fc2_staging_region, smem_base)
            shared_fc2_epi = SwapABFc2Epilogue(
                shared.base,
                tidx,
                shared_fc2_smem_tensor,
                shared.tma_atom_fc2_output,
                shared.fc2_tma_output,
                shared.fc2_output,
                None,
                None,
                None,
            )

        acc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_accumulator_pipeline_stages
        )
        wait_only_named_barrier = self.epilogue_sync_barrier()
        work_tile_info = sched_consumer.consume_work()

        flag_tracker = GpuReleaseFlagBatchTracker(
            flag_address=Int64(0),
            accumulated_flags=cutlass.Int32(0),
            phase=cutlass.Int32(work_tile_info.phase),
            thread_idx=tidx % (self._EpilogueWarpCnt * 32),
        )

        while work_tile_info.is_valid_tile:
            tmem_stage_idx = acc_consumer_state.index
            tmem_acc_current = tmem_acc[None, None, tmem_stage_idx]
            if cutlass.const_expr(shared is None):
                acc_consumer_state = self._run_tile(
                    fc1_epi, fc2_epi, work_tile_info, tmem_acc, tmem_acc_current, acc_pipeline, acc_consumer_state
                )
            else:
                if work_tile_info.phase >= cutlass.Int32(BlockPhase.SharedLinear1):
                    acc_consumer_state = self._run_tile(
                        shared_fc1_epi,
                        shared_fc2_epi,
                        work_tile_info,
                        tmem_acc,
                        tmem_acc_current,
                        acc_pipeline,
                        acc_consumer_state,
                        fc1_phase=BlockPhase.SharedLinear1,
                    )
                else:
                    acc_consumer_state = self._run_tile(
                        fc1_epi, fc2_epi, work_tile_info, tmem_acc, tmem_acc_current, acc_pipeline, acc_consumer_state
                    )
            prev_work_tile_info = work_tile_info
            cur_was_linear1 = prev_work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)

            acc_consumer_state.advance()

            if cutlass.const_expr(shared is None):
                work_tile_info = sched_consumer.consume_work()

                # Every asynchronous store commits at issue; drain before completion or scratch reuse.
                cute.arch.cp_async_bulk_wait_group(0)
                if cutlass.const_expr(self.fc2_use_bulk and self.token_back_enabled):
                    if not cur_was_linear1:
                        cute.arch.fence_proxy("async.global")
                wait_only_named_barrier.arrive_and_wait()

                # Publish completion for the work tile snapshotted above.
                if cur_was_linear1:
                    flag_tracker = fc1_epi.signal_fc1_done(prev_work_tile_info, work_tile_info, flag_tracker)
                else:
                    flag_tracker = fc2_epi.signal_fc2_done(prev_work_tile_info, work_tile_info, flag_tracker)
            else:
                # A shared FC1 tile publishes before the fetch: other CTAs' shared FC2 tiles wait on it, and the next
                # fetch may sit behind the scheduler's wait for the expert sizes.
                publish_before_fetch = prev_work_tile_info.phase == cutlass.Int32(BlockPhase.SharedLinear1)
                if publish_before_fetch:
                    cute.arch.cp_async_bulk_wait_group(0)
                    wait_only_named_barrier.arrive_and_wait()
                    flag_tracker = shared_fc1_epi.signal_fc1_done(
                        prev_work_tile_info, prev_work_tile_info, flag_tracker
                    )
                    flag_tracker.fire()
                    flag_tracker = flag_tracker.drained()

                work_tile_info = sched_consumer.consume_work()

                if not publish_before_fetch:
                    cute.arch.cp_async_bulk_wait_group(0)
                    if cutlass.const_expr(self.fc2_use_bulk and self.token_back_enabled):
                        if prev_work_tile_info.phase == cutlass.Int32(BlockPhase.Linear2):
                            cute.arch.fence_proxy("async.global")
                    wait_only_named_barrier.arrive_and_wait()
                    if cur_was_linear1:
                        flag_tracker = fc1_epi.signal_fc1_done(prev_work_tile_info, work_tile_info, flag_tracker)
                    else:
                        if prev_work_tile_info.phase == cutlass.Int32(BlockPhase.SharedLinear2):
                            # Shared FC2 rows stay local and complete nothing a token-back reader waits on.
                            flag_tracker = shared_fc2_epi.signal_fc2_done(
                                prev_work_tile_info, work_tile_info, flag_tracker
                            )
                        else:
                            flag_tracker = fc2_epi.signal_fc2_done(prev_work_tile_info, work_tile_info, flag_tracker)
        # Tail flush
        flag_tracker.fire()

    @cute.jit
    def _run_tile(
        self,
        fc1_epi: "SwapABFc1Epilogue",
        fc2_epi: "SwapABFc2Epilogue",
        work_tile_info: SwapAbFc12WorkTileInfo,
        tmem_acc: cute.Tensor,
        tmem_acc_current: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        fc1_phase: BlockPhase = BlockPhase.Linear1,
    ):
        """Run one work tile through the given FC1 / FC2 epilogue pair; returns the accumulator consumer state (an
        FC1 tile of gate / up stored apart leaves it on its second stage)."""
        if work_tile_info.phase == cutlass.Int32(fc1_phase):
            # The __call__ args should only take the while loop args, leave all loop irrevalent args to the init.
            if cutlass.const_expr(self.gate_up_interleave != 0):
                fc1_epi(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_current,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                )
            else:
                # Gate and up stored apart: the work tile is two accumulator stages, the gate GEMM in this
                # one and the up GEMM in the next.
                gate_consumer_state = acc_consumer_state.clone()
                acc_consumer_state.advance()
                fc1_epi(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_current,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=gate_consumer_state,
                    tmem_acc_up_tensor=tmem_acc[None, None, acc_consumer_state.index],
                    up_consumer_state=acc_consumer_state,
                )
        else:
            # The __call__ args should only take the while loop args, leave all loop irrevalent args to the init.
            fc2_epi(
                work_tile_info=work_tile_info,
                tmem_acc_tensor=tmem_acc_current,
                acc_pipeline=acc_pipeline,
                acc_consumer_state=acc_consumer_state,
            )
        return acc_consumer_state


@dataclasses.dataclass(frozen=True)
class SharedEpilogueBindings:
    """The shared expert's epilogue targets: its FC1 output pool, done counter and raw gate+up tensor for the routed
    FC1 path, and a second host instance (``base``, communication disabled) with the local FC2 output."""

    base: SwapABGatedActBF16Epilogue
    tma_atom_fc1_output: Optional[cute.CopyAtom]
    fc1_output: cute.Tensor  # TMA: fake (m, n, l) domain; STG: the real GMEM tensor
    fc1_done_counter: cute.Tensor  # one slot per shared token block
    fc2_output: cute.Tensor  # (token, 1, hidden) local
    fc1_c: Optional[cute.Tensor] = None  # raw gate+up (token, gateup, l=1), iff generate_c
    tma_atom_fc2_output: Optional[cute.CopyAtom] = None  # set when the shared FC2 takes the TMA store
    fc2_tma_output: Optional[cute.Tensor] = None

    def __post_init__(self) -> None:
        if self.base.communication_enabled:
            raise ValueError("The shared-expert epilogue must be built with communication disabled.")
        if self.base.fc2_use_tma and (self.tma_atom_fc2_output is None or self.fc2_tma_output is None):
            raise ValueError("A TMA-store shared FC2 needs its TMA atom and token-major output.")


class _ImmutableAfterInit:
    """Froze at the point calling `_freeze()`"""

    def __setattr__(self, name, value):
        if self.__dict__.get("_frozen_", False):
            raise AttributeError(f"{type(self).__name__} is immutable after __init__ (cannot set {name!r}).")
        object.__setattr__(self, name, value)

    def _freeze(self) -> None:
        object.__setattr__(self, "_frozen_", True)


# Device only object
class SwapABFc1Epilogue(_ImmutableAfterInit):
    def __init__(
        self,
        base: SwapABGatedActBF16Epilogue,
        tidx: cutlass.Int32,
        staging_pointer: Optional[cute.Pointer],
        kernel_extension: SwapAbFc12Bf16Extension,
        tma_atom_fc1_output: Optional[cute.CopyAtom],
        fc1_output: cute.Tensor,  # TMA: fake (m,n,l) domain; STG: the real GMEM tensor
        fc1_done_counter: cute.Tensor,  # 1D tensor
        topk_scores: Optional[cute.Tensor],
        fc1_c: Optional[cute.Tensor] = None,  # raw gate+up pool (pool_token, gateup, l=1)
    ):
        self.base = base
        self.tidx = tidx % (base._EpilogueWarpCnt * 32)
        self.warp_idx = self.tidx // 32
        self.lane_idx = self.tidx % 32
        if cutlass.const_expr(base.use_stg_fc1):
            self.smem_tensor = None
        else:
            # (token64, intermediate, stage). The swizzle travels with the layout instead of being
            # spelled out here, so the BF16 fc1 output picks up its own atom without a code change.
            staged_layout = base.fc1_staged_smem_layout(base.subtile_cnt * base.fc1_staging_stages_per_subtile)
            self.smem_tensor = cute.make_tensor(
                cute.recast_ptr(staging_pointer, staged_layout.inner, dtype=base.fc1_output_dtype),
                staged_layout.outer,
            )
        self.kernel_extension = kernel_extension
        self.fc1_tma_atom = tma_atom_fc1_output
        self.fc1_output = fc1_output
        self.fc1_done_counter = fc1_done_counter
        self.topk_scores = topk_scores
        self.fc1_c = fc1_c
        self._freeze()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def __extract_mlir_values__(self) -> List[ir.Value]:
        # This object is a loop-invariant Python context wrapper, not a
        # dynamic value.  Keep it out of scf.while iter_args and reconstruct by
        # identity across region boundaries.  Any field that becomes a
        # loop-carried SSA value must be passed explicitly to __call__ instead
        # of being stored here.
        return []

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "SwapABFc1Epilogue":
        assert len(values) == 0
        return self

    @cute.jit
    def signal_fc1_done(self, work_tile_info, next_work_tile_info, flag_tracker):
        # Only in-bound intermediate_downproj tiles signal; OOB -> null slot.
        needs_intermediate_guard = (
            self.intermediate_downproj is None
            or self.intermediate_downproj % self.cluster_tile_intermediate_downproj != 0
        )
        if cutlass.const_expr(needs_intermediate_guard):
            in_bound = work_tile_info.tile_m_idx * self.cta_tile_intermediate_downproj < self.fc1_output.shape[1]
        else:
            in_bound = True
        slot = work_tile_info.cumulative_token_block_count + work_tile_info.tile_n_idx
        flag_address = Int64(0)
        if in_bound:
            flag_address = (self.fc1_done_counter.iterator + slot).toint()
        return flag_tracker.accumulate(next_work_tile_info.phase, self.fc1_epi_flag_batch, flag_address)

    @cute.jit
    def __call__(
        self,
        work_tile_info: SwapAbFc12WorkTileInfo,
        tmem_acc_tensor: cute.Tensor,  # (cta_tile_m, cta_tile_n); the gate GEMM when gate and up are stored apart
        acc_pipeline,
        acc_consumer_state,
        tmem_acc_up_tensor: Optional[cute.Tensor] = None,  # (cta_tile_m, cta_tile_n) up GEMM (gate_up_interleave 0)
        up_consumer_state=None,
    ):
        # Widen the token tile index before multiplying by the physical row stride.
        # Both STG pools can exceed 2**31 elements within one expert. TMA uses coordinates.
        real_fc1_output, _ = self.kernel_extension.get_gmem_tensor(
            "d", self.fc1_output, work_tile_info, use_stg_fc1=self.use_stg_fc1
        )
        tile_n = work_tile_info.tile_n_idx
        output_tile_n = Int64(tile_n) if cutlass.const_expr(self.use_stg_fc1) else tile_n
        fc1_gmem_cta_view = cute.flat_divide(real_fc1_output, (self.cta_tile_n, self.cta_tile_intermediate_downproj))[
            None, None, output_tile_n, work_tile_info.tile_m_idx, 0
        ]
        if cutlass.const_expr(self.generate_c):
            real_fc1_c, _ = self.kernel_extension.get_gmem_tensor("c", self.fc1_c, work_tile_info)
            fc1_c_cta_view = cute.flat_divide(
                real_fc1_c, (self.cta_tile_n, self._EpilogueFc1IntermediateGateUpTileSize)
            )[None, None, Int64(tile_n), work_tile_info.tile_m_idx, 0]
        else:
            fc1_c_cta_view = None
        # (cta_tile_m, cta_tile_n) -> (epi_tile_m, epi_tile_n, iters)
        tmem_acc_tensor_tiled_by_epi_tile = cute.flat_divide(
            tmem_acc_tensor, (self._EpilogueFc1IntermediateGateUpTileSize, self._EpilogueTokenTileSize)
        )[None, None, 0, None]

        acc_pipeline.consumer_wait(acc_consumer_state)
        if cutlass.const_expr(self.gate_up_interleave == 0):
            tmem_acc_up_tensor_tiled_by_epi_tile = cute.flat_divide(
                tmem_acc_up_tensor, (self._EpilogueFc1IntermediateGateUpTileSize, self._EpilogueTokenTileSize)
            )[None, None, 0, None]
            acc_pipeline.consumer_wait(up_consumer_state)
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile

        for i in cutlass.range(self.subtile_cnt, unroll=1):
            subtile_idx = cutlass.Int32(i)
            if subtile_idx * cutlass.Int32(self._EpilogueTokenTileSize) < valid_tokens:
                if cutlass.const_expr(self.fc1_staging_stages_per_subtile == 1):
                    self.run_subtile(
                        work_tile_info=work_tile_info,
                        subtile_idx=subtile_idx,
                        tmem_subtile_tensor=tmem_acc_tensor_tiled_by_epi_tile[None, None, subtile_idx],
                        fc1_gmem_cta_view=fc1_gmem_cta_view,
                        fc1_c_cta_view=fc1_c_cta_view,
                    )
                else:
                    up_subtile = None
                    if cutlass.const_expr(self.fc1_projections == 2):
                        up_subtile = tmem_acc_up_tensor_tiled_by_epi_tile[None, None, subtile_idx]
                    self.run_subtile_full_width(
                        work_tile_info=work_tile_info,
                        subtile_idx=subtile_idx,
                        tmem_gate_subtile=tmem_acc_tensor_tiled_by_epi_tile[None, None, subtile_idx],
                        tmem_up_subtile=up_subtile,
                        fc1_gmem_cta_view=fc1_gmem_cta_view,
                        fc1_c_cta_view=fc1_c_cta_view,
                    )

        # Release at the natural task-tile boundary.
        cute.arch.fence_view_async_tmem_load()
        acc_pipeline.consumer_release(acc_consumer_state)
        if cutlass.const_expr(self.gate_up_interleave == 0):
            acc_pipeline.consumer_release(up_consumer_state)

    @cute.jit
    def run_subtile(
        self,
        work_tile_info: SwapAbFc12WorkTileInfo,
        subtile_idx: cutlass.Int32,
        # (intermedaite_gateup_tile, token_subtile), fundamentally (epi_tile_m, epi_tile_n)
        tmem_subtile_tensor: cute.Tensor,
        fc1_gmem_cta_view: cute.Tensor,  # (cta_token, 64)
        fc1_c_cta_view: Optional[cute.Tensor] = None,  # (cta_token, 128)
    ):
        if cutlass.const_expr(self.topk_scores is not None):
            # This means we need to perform DeepGEMM computation graph, topk_score at fc1 pre-store
            topk_score_tensor, _ = self.kernel_extension.get_gmem_tensor(
                "topk", self.topk_scores, work_tile_info
            )  # (tokens_this_expert)
        else:
            topk_score_tensor = None

        # Mapping of the transposed accumulator for the token-major output:
        # (epi_tid, val_id) -> (token_idx, intermediate_down_idx)
        # token_idx = epi_tid % 32 + val_id // 16 * 32
        # intermediate_down_idx = val_id % 16 + epi_tid // 32 * 16
        # Each thread holds (intermediate_down_16, token_2):(1, 16)

        # Step -1: preload topk scores.
        current_two_token_idices = (
            work_tile_info.tile_n_idx * self.cta_tile_n + subtile_idx * self._EpilogueTokenTileSize + self.lane_idx,
            work_tile_info.tile_n_idx * self.cta_tile_n
            + subtile_idx * self._EpilogueTokenTileSize
            + self.lane_idx
            + 32,
        )
        if cutlass.const_expr(topk_score_tensor is not None):
            topk_scores = (
                topk_score_tensor[current_two_token_idices[0]],
                topk_score_tensor[current_two_token_idices[1]],
            )
        else:
            topk_scores = None

        # Step 0: load tmem
        gate_token_0_32 = cute.make_rmem_tensor((16,), cutlass.Float32)
        up_token_0_32 = cute.make_rmem_tensor((16,), cutlass.Float32)
        gate_token_32_64 = cute.make_rmem_tensor((16,), cutlass.Float32)
        up_token_32_64 = cute.make_rmem_tensor((16,), cutlass.Float32)
        # Although hardcode is not right, but since the whole tmem transpose is too tricky, I have to hardcode...
        # (epi_tile_m, epi_tile_n) -> (warp_local_epi_tile_m, epi_tile_n)
        tmem_subtile_tensor_per_warp = cute.logical_divide(tmem_subtile_tensor, (32, None))[(None, 0), None]
        # (warp_local_epi_tile_m, epi_tile_n) -> (((16, 32), 1), (2, 2))
        tmem_subtile_tensor_in_first_load_view = cute.logical_divide(
            cute.zipped_divide(tmem_subtile_tensor_per_warp, (16, 32)), ((16, 32), 1)
        )
        atom = cute.make_copy_atom(tcgen05.Ld16x64bOp(tcgen05.Repetition.x16), cutlass.Float32)
        cute.copy(
            atom,
            wrap_into_copy_standard_layout(tmem_subtile_tensor_in_first_load_view[None, 0]),
            wrap_into_copy_standard_layout(gate_token_0_32),
        )
        cute.copy(
            atom,
            wrap_into_copy_standard_layout(tmem_subtile_tensor_in_first_load_view[None, 1]),
            wrap_into_copy_standard_layout(up_token_0_32),
        )
        cute.copy(
            atom,
            wrap_into_copy_standard_layout(tmem_subtile_tensor_in_first_load_view[None, 2]),
            wrap_into_copy_standard_layout(gate_token_32_64),
        )
        cute.copy(
            atom,
            wrap_into_copy_standard_layout(tmem_subtile_tensor_in_first_load_view[None, 3]),
            wrap_into_copy_standard_layout(up_token_32_64),
        )

        if cutlass.const_expr(self.generate_c):
            fc1_c_subtile_view = cute.flat_divide(
                fc1_c_cta_view, (self._EpilogueTokenTileSize, self._EpilogueFc1IntermediateGateUpTileSize)
            )[None, None, subtile_idx, 0]
        if cutlass.const_expr(self.generate_c or self.batch_invariant):
            # Both BI roles transpose before SwiGLU so all rows use the same arithmetic
            # regardless of the auxiliary stores or the token's position in this tile. Each
            # transpose scratches its OWN half's accumulator columns (its r1 perm consumes the
            # raw-load registers before the first scratch store). The 0-32 transpose is issued
            # through its final loads, then the 32-64 C store + swiglu (register/GMEM work)
            # runs under that load latency before the 0-32 outputs are consumed.
            token_32_64_tmem_trans = TmemTranspose32x32Inplace(
                tmem_subtile_tensor.iterator + 32, reg_tensor_top=gate_token_32_64, reg_tensor_bot=up_token_32_64
            )
            gate_token_32_64_trans_pre_act, up_token_32_64_trans_pre_act = (
                token_32_64_tmem_trans.from_r1_perm_until_last_store()
            )
            token_0_32_tmem_trans = TmemTranspose32x32Inplace(
                tmem_subtile_tensor.iterator, reg_tensor_top=gate_token_0_32, reg_tensor_bot=up_token_0_32
            )
            token_0_32_tmem_trans.issue_through_r4_load()
            if cutlass.const_expr(self.generate_c):
                self.fc1_c_pair_store(
                    gate_token_32_64_trans_pre_act, up_token_32_64_trans_pre_act, fc1_c_subtile_view, 1, work_tile_info
                )
            token_32_64_pre_store = self.swiglu_clamp(gate_token_32_64_trans_pre_act, up_token_32_64_trans_pre_act)
            gate_token_0_32_trans_pre_act, up_token_0_32_trans_pre_act = token_0_32_tmem_trans.finish_r4_perm()
            if cutlass.const_expr(self.generate_c):
                self.fc1_c_pair_store(
                    gate_token_0_32_trans_pre_act, up_token_0_32_trans_pre_act, fc1_c_subtile_view, 0, work_tile_info
                )
            token_0_32_pre_store = self.swiglu_clamp(gate_token_0_32_trans_pre_act, up_token_0_32_trans_pre_act)
        else:
            # Step 1: perform swiglu on the first part, interleave with the second's 32x32 tmem transpose.
            token_0_32_pre_store_pre_trans = self.swiglu_clamp(gate_token_0_32, up_token_0_32)

            # gate_token_32_64 / up_token_32_64 are already in the transpose input
            # distribution (see TmemTranspose16x32).
            token_32_64_tmem_trans = TmemTranspose32x32Inplace(
                tmem_subtile_tensor.iterator, reg_tensor_top=gate_token_32_64, reg_tensor_bot=up_token_32_64
            )

            # Transpose output: each lane holds (token_1, intermediate_16); tmem_dp
            # = lane_idx (token), tmem_col = elem_idx (intermediate output idx).
            gate_token_32_64_trans_pre_act, up_token_32_64_trans_pre_act = (
                token_32_64_tmem_trans.from_r1_perm_until_last_store()
            )

            token_32_64_pre_store = self.swiglu_clamp(gate_token_32_64_trans_pre_act, up_token_32_64_trans_pre_act)

            token_0_32_tmem_trans = TmemTranspose16x32(
                tmem_subtile_tensor.iterator, Region.Top, reg_tensor=token_0_32_pre_store_pre_trans
            )
            token_0_32_pre_store = token_0_32_tmem_trans.from_r1_perm_until_last_store()

        # (cta_token, cta_intermediate_down) -> (token_64, intermediate_64)
        fc1_gmem_subtile_view = cute.flat_divide(
            fc1_gmem_cta_view, (self._EpilogueTokenTileSize, self._EpilogueFc1IntermediateDownTileSize)
        )[None, None, subtile_idx, 0]

        if cutlass.const_expr(self.use_stg_fc1):
            # Steps 2+3 (STG): topk-weight + cast, then registers go straight to GMEM.
            self.fc1_stg_store(
                two_token=(token_0_32_pre_store, token_32_64_pre_store),
                topk_scores=topk_scores,
                fc1_gmem_subtile_view=fc1_gmem_subtile_view,
                work_tile_info=work_tile_info,
            )
            return

        # Step 2: topk-weight + f32 -> BF16 cast + STS
        self.fc1_cast_store(
            two_token=(token_0_32_pre_store, token_32_64_pre_store),
            topk_scores=topk_scores,
            subtile_idx=subtile_idx,
        )

        # Step 3: TMASTG
        # (token_64, intermeidate_64)
        fc1_smem = self.smem_tensor[None, None, subtile_idx]
        tma_smem_src, tma_gmem_dst = cpasync.tma_partition(
            self.fc1_tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(fc1_smem, 0, 2),
            cute.group_modes(fc1_gmem_subtile_view, 0, 2),
        )

        subtile_bar_id = subtile_idx + cutlass.Int32(SwapABGatedActBF16Epilogue._EpilogueAsyncBarIdBase)
        tma_ready_to_read_smem_named_barrier = pipeline.NamedBarrier(
            barrier_id=subtile_bar_id, num_threads=self._EpilogueWarpCnt * 32
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        if self.warp_idx == subtile_idx:
            tma_ready_to_read_smem_named_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                cute.copy(self.fc1_tma_atom, tma_smem_src, tma_gmem_dst)
                cute.arch.cp_async_bulk_commit_group()
        else:
            tma_ready_to_read_smem_named_barrier.arrive()

    @cute.jit
    def pointwise(self, acc: cute.Tensor):
        """Return the preactivation for training and the FP32 input to score weighting."""
        if cutlass.const_expr(self.act_func == "identity"):
            if cutlass.const_expr(self.batch_invariant):
                acc.store(acc.load().to(cutlass.BFloat16).to(cutlass.Float32))
            return acc, acc
        if cutlass.const_expr(self.batch_invariant):
            return bf16_pointwise(acc, self.tanh_clamp_scale)

        out = cute.make_rmem_tensor(acc.shape, cutlass.Float32)
        if cutlass.const_expr(self.tanh_clamp_scale is None):
            srelu_act(out, acc)
        else:
            tanh_srelu_act(out, acc, self.tanh_clamp_scale)
        return acc, out

    @cute.jit
    def run_subtile_full_width(
        self,
        work_tile_info: SwapAbFc12WorkTileInfo,
        subtile_idx: cutlass.Int32,
        # Pointwise uses the first accumulator alone. Separate gate/up uses both.
        tmem_gate_subtile: cute.Tensor,
        tmem_up_subtile: Optional[cute.Tensor],
        fc1_gmem_cta_view: cute.Tensor,  # (cta_token, 128)
        fc1_c_cta_view: Optional[cute.Tensor] = None,  # (cta_token, 128)
    ):
        """Process 128 down-projection outputs for one 64-token subtile.

        Each warp processes 32 rows per token, in two 16-row loads per accumulator and token half.
        The 32x32 transpose of a token half leaves each thread with its token's 32 outputs.

        Mapping of the transposed outputs: (epi_tid, val_id) -> (token_idx, intermediate_down_idx)
        token_idx = epi_tid % 32 + 32 * token_half
        intermediate_down_idx = val_id + epi_tid // 32 * 32
        """
        if cutlass.const_expr(self.topk_scores is not None):
            topk_score_tensor, _ = self.kernel_extension.get_gmem_tensor(
                "topk", self.topk_scores, work_tile_info
            )  # (tokens_this_expert)
        else:
            topk_score_tensor = None

        # Step -1: preload topk scores.
        current_two_token_idices = (
            work_tile_info.tile_n_idx * self.cta_tile_n + subtile_idx * self._EpilogueTokenTileSize + self.lane_idx,
            work_tile_info.tile_n_idx * self.cta_tile_n
            + subtile_idx * self._EpilogueTokenTileSize
            + self.lane_idx
            + 32,
        )
        if cutlass.const_expr(topk_score_tensor is not None):
            topk_scores = (
                topk_score_tensor[current_two_token_idices[0]],
                topk_score_tensor[current_two_token_idices[1]],
            )
        else:
            topk_scores = None

        # Step 0: the raw accumulator blocks.
        # (warp_local 32 rows, token_64) -> (((16, 32), 1), (2, 2)): block row_half + 2 * token_half.
        atom = cute.make_copy_atom(tcgen05.Ld16x64bOp(tcgen05.Repetition.x16), cutlass.Float32)
        raw_views = []
        accumulators = (tmem_gate_subtile,) if cutlass.const_expr(self.fc1_projections == 1) else (
            tmem_gate_subtile, tmem_up_subtile
        )
        for tmem_subtile_tensor in accumulators:
            tmem_subtile_tensor_per_warp = cute.logical_divide(tmem_subtile_tensor, (32, None))[(None, 0), None]
            raw_views.append(
                cute.logical_divide(cute.zipped_divide(tmem_subtile_tensor_per_warp, (16, 32)), ((16, 32), 1))
            )

        def load_raw(part, block_idx):
            regs = cute.make_rmem_tensor((16,), cutlass.Float32)
            cute.copy(
                atom,
                wrap_into_copy_standard_layout(raw_views[part][None, block_idx]),
                wrap_into_copy_standard_layout(regs),
            )
            return regs

        if cutlass.const_expr(self.generate_c):
            fc1_c_subtile_view = cute.flat_divide(
                fc1_c_cta_view, (self._EpilogueTokenTileSize, self.cta_tile_intermediate_downproj)
            )[None, None, subtile_idx, 0]

        if cutlass.const_expr(self.fc1_projections == 1):
            # Transpose before rounding in both roles. Overlap the last TMEM loads of the
            # second transpose with the first half's activation and optional preactivation store.
            first = TmemTranspose32x32Inplace(
                tmem_gate_subtile.iterator, reg_tensor_top=load_raw(0, 0), reg_tensor_bot=load_raw(0, 1)
            )
            first.issue_through_r4_load()
            second = TmemTranspose32x32Inplace(
                tmem_gate_subtile.iterator + 32, reg_tensor_top=load_raw(0, 2), reg_tensor_bot=load_raw(0, 3)
            )
            first_raw = join_rmem_halves(*first.finish_r4_perm())
            second.issue_through_r4_load()
            first_z, token_0_32_pre_store = self.pointwise(first_raw)
            if cutlass.const_expr(self.generate_c):
                self.fc1_c_part_store(first_z, fc1_c_subtile_view, 0, 0, work_tile_info)
            second_raw = join_rmem_halves(*second.finish_r4_perm())
            second_z, token_32_64_pre_store = self.pointwise(second_raw)
            if cutlass.const_expr(self.generate_c):
                self.fc1_c_part_store(second_z, fc1_c_subtile_view, 0, 1, work_tile_info)
        elif cutlass.const_expr(self.generate_c):
            # generate_c: gate and up transpose raw, each in its own stage's columns, so the raw values land
            # token-major.  The raw blocks are loaded per token half, and tokens 32-64 are finished (C store,
            # swiglu) before the 0-32 transposes start: both halves raw (128 values) next to the transposes'
            # registers do not fit the epilogue's register budget.  The 0-32 raw loads are issued under the
            # final load latency of the 32-64 transposes.
            gate_raw_2, gate_raw_3 = load_raw(0, 2), load_raw(0, 3)
            up_raw_2, up_raw_3 = load_raw(1, 2), load_raw(1, 3)
            gate_32_64_trans = TmemTranspose32x32Inplace(
                tmem_gate_subtile.iterator + 32, reg_tensor_top=gate_raw_2, reg_tensor_bot=gate_raw_3
            )
            up_32_64_trans = TmemTranspose32x32Inplace(
                tmem_up_subtile.iterator + 32, reg_tensor_top=up_raw_2, reg_tensor_bot=up_raw_3
            )
            gate_32_64_trans.issue_through_r4_load()
            up_32_64_trans.issue_through_r4_load()
            gate_raw_0, gate_raw_1 = load_raw(0, 0), load_raw(0, 1)
            up_raw_0, up_raw_1 = load_raw(1, 0), load_raw(1, 1)
            gate_token_32_64 = join_rmem_halves(*gate_32_64_trans.finish_r4_perm())
            up_token_32_64 = join_rmem_halves(*up_32_64_trans.finish_r4_perm())
            self.fc1_c_part_store(gate_token_32_64, fc1_c_subtile_view, 0, 1, work_tile_info)
            self.fc1_c_part_store(up_token_32_64, fc1_c_subtile_view, 1, 1, work_tile_info)
            token_32_64_pre_store = self.swiglu_clamp(gate_token_32_64, up_token_32_64)
            gate_0_32_trans = TmemTranspose32x32Inplace(
                tmem_gate_subtile.iterator, reg_tensor_top=gate_raw_0, reg_tensor_bot=gate_raw_1
            )
            gate_0_32_trans.issue_through_r4_load()
            up_0_32_trans = TmemTranspose32x32Inplace(
                tmem_up_subtile.iterator, reg_tensor_top=up_raw_0, reg_tensor_bot=up_raw_1
            )
            up_0_32_trans.issue_through_r4_load()
            gate_token_0_32 = join_rmem_halves(*gate_0_32_trans.finish_r4_perm())
            up_token_0_32 = join_rmem_halves(*up_0_32_trans.finish_r4_perm())
            self.fc1_c_part_store(gate_token_0_32, fc1_c_subtile_view, 0, 0, work_tile_info)
            self.fc1_c_part_store(up_token_0_32, fc1_c_subtile_view, 1, 0, work_tile_info)
            token_0_32_pre_store = self.swiglu_clamp(gate_token_0_32, up_token_0_32)
        else:
            gate_raw = []
            up_raw = []
            for block_idx in cutlass.range_constexpr(4):
                gate_raw.append(load_raw(0, block_idx))
            for block_idx in cutlass.range_constexpr(4):
                up_raw.append(load_raw(1, block_idx))
            # Step 1: swiglu ahead of the transposes; tokens 32-64's swiglu runs under the final load latency of the
            # 0-32 transpose.
            token_0_32_trans = TmemTranspose32x32Inplace(
                tmem_gate_subtile.iterator,
                reg_tensor_top=self.swiglu_clamp(gate_raw[0], up_raw[0]),
                reg_tensor_bot=self.swiglu_clamp(gate_raw[1], up_raw[1]),
            )
            token_0_32_trans.issue_through_r4_load()
            token_32_64_lower_pre_trans = self.swiglu_clamp(gate_raw[2], up_raw[2])
            token_32_64_upper_pre_trans = self.swiglu_clamp(gate_raw[3], up_raw[3])
            token_0_32_pre_store = join_rmem_halves(*token_0_32_trans.finish_r4_perm())
            token_32_64_trans = TmemTranspose32x32Inplace(
                tmem_gate_subtile.iterator + 32,
                reg_tensor_top=token_32_64_lower_pre_trans,
                reg_tensor_bot=token_32_64_upper_pre_trans,
            )
            token_32_64_pre_store = join_rmem_halves(*token_32_64_trans.from_r1_perm_until_last_store())

        if cutlass.const_expr(self.use_stg_fc1):
            # Steps 2+3 (STG): topk-weight + cast, then registers go straight to GMEM.
            self.fc1_stg_store(
                two_token=(token_0_32_pre_store, token_32_64_pre_store),
                topk_scores=topk_scores,
                fc1_gmem_subtile_view=cute.flat_divide(
                    fc1_gmem_cta_view, (self._EpilogueTokenTileSize, self.cta_tile_intermediate_downproj)
                )[None, None, subtile_idx, 0],
                work_tile_info=work_tile_info,
            )
            return

        # Step 2: topk-weight + f32 -> BF16 cast + STS
        self.fc1_cast_store(
            two_token=(token_0_32_pre_store, token_32_64_pre_store),
            topk_scores=topk_scores,
            subtile_idx=subtile_idx,
        )

        # Step 3: TMASTG, one (token_64, intermediate_64) store per staged half of the 128 outputs.
        tma_smem_srcs = []
        tma_gmem_dsts = []
        for down_half in cutlass.range_constexpr(self.fc1_staging_stages_per_subtile):
            fc1_smem = self.smem_tensor[None, None, subtile_idx * self.fc1_staging_stages_per_subtile + down_half]
            fc1_gmem_store_view = cute.flat_divide(
                fc1_gmem_cta_view, (self._EpilogueTokenTileSize, self._EpilogueFc1IntermediateDownTileSize)
            )[None, None, subtile_idx, down_half]
            tma_smem_src, tma_gmem_dst = cpasync.tma_partition(
                self.fc1_tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(fc1_smem, 0, 2),
                cute.group_modes(fc1_gmem_store_view, 0, 2),
            )
            tma_smem_srcs.append(tma_smem_src)
            tma_gmem_dsts.append(tma_gmem_dst)

        subtile_bar_id = subtile_idx + cutlass.Int32(SwapABGatedActBF16Epilogue._EpilogueAsyncBarIdBase)
        tma_ready_to_read_smem_named_barrier = pipeline.NamedBarrier(
            barrier_id=subtile_bar_id, num_threads=self._EpilogueWarpCnt * 32
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        if self.warp_idx == subtile_idx:
            tma_ready_to_read_smem_named_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                for down_half in cutlass.range_constexpr(self.fc1_staging_stages_per_subtile):
                    cute.copy(self.fc1_tma_atom, tma_smem_srcs[down_half], tma_gmem_dsts[down_half])
                cute.arch.cp_async_bulk_commit_group()
        else:
            tma_ready_to_read_smem_named_barrier.arrive()

    @cute.jit
    def swiglu_clamp(
        self,
        gate_rmem: cute.Tensor,  # fc1 acc; even-size 1D fp32 rmem
        up_rmem: cute.Tensor,  # fc1 acc; even-size 1D fp32 rmem
    ) -> cute.Tensor:
        # ── Input contract checks (compile-time): fp32, 1D, even-count, rmem ──
        # Wrapped in const_expr so the DSL evaluates them at trace time and the
        # raise fires during compilation rather than emitting a runtime branch.
        for _name, _t in (("gate_rmem", gate_rmem), ("up_rmem", up_rmem)):
            if cutlass.const_expr(_t.element_type is not cutlass.Float32):
                raise TypeError(f"swiglu_clamp: {_name} must be Float32, got {_t.element_type}")
            if cutlass.const_expr(_t.memspace != AddressSpace.rmem):
                raise ValueError(
                    f"swiglu_clamp: {_name} must be a register (rmem) tensor, got address space {_t.memspace}"
                )
            if cutlass.const_expr(cute.rank(_t) != 1):
                raise ValueError(f"swiglu_clamp: {_name} must be 1D, got rank {cute.rank(_t)}")
            if cutlass.const_expr(cute.size(_t) % 2 != 0):
                raise ValueError(f"swiglu_clamp: {_name} element count must be even, got {cute.size(_t)}")
        if cutlass.const_expr(cute.size(gate_rmem) != cute.size(up_rmem)):
            raise ValueError(
                "swiglu_clamp: gate_rmem and up_rmem must have equal size, got "
                f"{cute.size(gate_rmem)} vs {cute.size(up_rmem)}"
            )

        if cutlass.const_expr(self.batch_invariant):
            out = cute.make_rmem_tensor((cute.size(gate_rmem),), cutlass.Float32)
            for i in cutlass.range_constexpr(0, cute.size(gate_rmem), 2):
                out[i], out[i + 1] = activation_accumulator(
                    PackedF32, (gate_rmem[i], gate_rmem[i + 1]), (up_rmem[i], up_rmem[i + 1]),
                    variant=self.activation_variant,
                )
            return out

        # gate_rmem / up_rmem are the fc1 fp32 accumulator.  Order MUST be:
        #
        #   1. clamp, gpt-oss ``_apply_gate`` style:
        #        gate = min(gate, +limit)           (upper bound only)
        #        up   = clamp(up, -limit, +limit)   (symmetric)
        #   2. gated activation, either SwiGLU or SiTU (mutually exclusive; SiTU has no clamp):
        #        SwiGLU: out = up * gate * sigmoid(gate)
        #        SiTU:   out = beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)
        #                sigmoid(x) = rcp(1 + exp2(-x * log2e))
        #
        # The symmetric up-clamp is a single ``min.xorsign.abs.f32`` (magnitude
        # min(|up|, limit), sign = sign(up)^sign(limit) = sign(up) since limit>=0);
        # the gate-clamp is a plain ``min.f32``. ``.xorsign.abs`` has no f32x2 form,
        # so the clamp runs scalar while the swiglu core stays packed f32x2.
        n = cute.size(gate_rmem)
        out = cute.make_rmem_tensor((n,), cutlass.Float32)
        log2_e = 1.4426950408889634

        neg_log2e_pair = (cutlass.Float32(-log2_e), cutlass.Float32(-log2_e))
        one_pair = (cutlass.Float32(1.0), cutlass.Float32(1.0))
        if cutlass.const_expr(self.gate_up_clamp is not None):
            limit = cutlass.Float32(self.gate_up_clamp)

        for i in cutlass.range_constexpr(0, n, 2):
            g0 = gate_rmem[i]
            g1 = gate_rmem[i + 1]
            u0 = up_rmem[i]
            u1 = up_rmem[i + 1]

            # 1) clamp (skip when no clamp configured).
            if cutlass.const_expr(self.gate_up_clamp is not None):
                # gate upper-clamp: min(gate, +limit)
                g0 = cutlass.Float32(
                    llvm.inline_asm(
                        cutlass.Float32.mlir_type,
                        [g0.ir_value(), limit.ir_value()],
                        "min.f32 $0, $1, $2;",
                        "=f,f,f",
                        has_side_effects=True,
                        is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT,
                    )
                )
                g1 = cutlass.Float32(
                    llvm.inline_asm(
                        cutlass.Float32.mlir_type,
                        [g1.ir_value(), limit.ir_value()],
                        "min.f32 $0, $1, $2;",
                        "=f,f,f",
                        has_side_effects=True,
                        is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT,
                    )
                )
                # up symmetric-clamp: clamp(up, -limit, +limit) in one instruction
                u0 = cutlass.Float32(
                    llvm.inline_asm(
                        cutlass.Float32.mlir_type,
                        [u0.ir_value(), limit.ir_value()],
                        "min.xorsign.abs.f32 $0, $1, $2;",
                        "=f,f,f",
                        has_side_effects=True,
                        is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT,
                    )
                )
                u1 = cutlass.Float32(
                    llvm.inline_asm(
                        cutlass.Float32.mlir_type,
                        [u1.ir_value(), limit.ir_value()],
                        "min.xorsign.abs.f32 $0, $1, $2;",
                        "=f,f,f",
                        has_side_effects=True,
                        is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT,
                    )
                )

            # 2) gated activation on the (clamped) values.
            #    sigmoid(x) = rcp(1 + exp2(-x * log2e)) -- shared by both cores.
            def _sigmoid(p0, p1):
                neg = cute.arch.mul_packed_f32x2((p0, p1), neg_log2e_pair)
                e = (cute.math.exp2(neg[0], fastmath=True), cute.math.exp2(neg[1], fastmath=True))
                d = cute.arch.add_packed_f32x2(e, one_pair)
                return (cute.arch.rcp_approx(d[0]), cute.arch.rcp_approx(d[1]))

            sigmoid_pair = _sigmoid(g0, g1)

            if cutlass.const_expr(self.situ_beta is None):
                # SwiGLU: out = up * gate * sigmoid(gate)
                ug = cute.arch.mul_packed_f32x2((u0, u1), (g0, g1))
                out_pair = cute.arch.mul_packed_f32x2(ug, sigmoid_pair)
            else:
                # SiTU (Kimi K3), matching HF ``modeling_kimi.py``:
                #     situ_gate = beta        * tanh(gate / beta) * sigmoid(gate)
                #     situ_up   = linear_beta * tanh(up   / linear_beta)
                #     out       = situ_gate * situ_up
                #
                # ``tanh(z) = 2 * sigmoid(2z) - 1`` keeps the whole core on the packed f32x2 path --
                # there is no packed tanh, so calling one would force this loop back to scalar.
                #
                # beta * tanh(x/beta) = beta * (2*sigmoid(2x/beta) - 1) = 2*beta*sigmoid(2x/beta) - beta
                # so the reciprocals and the 2*beta factors fold at trace time.
                inv_2beta = cutlass.Float32(2.0 / self.situ_beta)
                two_beta = cutlass.Float32(2.0 * self.situ_beta)
                neg_beta = cutlass.Float32(-self.situ_beta)
                inv_2lbeta = cutlass.Float32(2.0 / self.situ_linear_beta)
                two_lbeta = cutlass.Float32(2.0 * self.situ_linear_beta)
                neg_lbeta = cutlass.Float32(-self.situ_linear_beta)

                gs = _sigmoid(*cute.arch.mul_packed_f32x2((g0, g1), (inv_2beta, inv_2beta)))
                tanh_g = cute.arch.add_packed_f32x2(
                    cute.arch.mul_packed_f32x2(gs, (two_beta, two_beta)), (neg_beta, neg_beta)
                )

                us = _sigmoid(*cute.arch.mul_packed_f32x2((u0, u1), (inv_2lbeta, inv_2lbeta)))
                tanh_u = cute.arch.add_packed_f32x2(
                    cute.arch.mul_packed_f32x2(us, (two_lbeta, two_lbeta)), (neg_lbeta, neg_lbeta)
                )

                situ_gate = cute.arch.mul_packed_f32x2(tanh_g, sigmoid_pair)
                out_pair = cute.arch.mul_packed_f32x2(situ_gate, tanh_u)

            out[i] = out_pair[0]
            out[i + 1] = out_pair[1]

        return out

    @cute.jit
    def _fc1_c_window_in_bound(self, work_tile_info: SwapAbFc12WorkTileInfo):
        # A trailing partial gateup tile must not spill into the next token row; the 32-wide
        # per-warp window is never split (GateUpInterleave keeps gateup a multiple of 32).
        window_gateup_idx = (
            work_tile_info.tile_m_idx * self._EpilogueFc1IntermediateGateUpTileSize + self.warp_idx * 32
        )
        return window_gateup_idx < self.fc1_c.shape[1]

    @cute.jit
    def fc1_c_pair_store(
        self,
        gate_pre_act: cute.Tensor,  # (16,) fp32; this lane's token, raw transposed gate
        up_pre_act: cute.Tensor,  # (16,) fp32; matching raw up
        fc1_c_subtile_view: cute.Tensor,  # (token_64, gateup_128) GMEM view
        half: int,
        work_tile_info: SwapAbFc12WorkTileInfo,
    ):
        # The unified transposes already hold the raw pair token-major; cast and emit this
        # lane's gate||up 64 B row segment. The store is ordering-free (its consumer is the
        # next kernel launch), so no fence or counter follows.
        casted = cute.make_rmem_tensor((32,), cutlass.BFloat16)
        cute.make_tensor(casted.iterator, cute.make_layout((16,))).store(gate_pre_act.load().to(cutlass.BFloat16))
        cute.make_tensor(casted.iterator + 16, cute.make_layout((16,))).store(up_pre_act.load().to(cutlass.BFloat16))

        in_bound = self._fc1_c_window_in_bound(work_tile_info)
        gmem_tiled = cute.zipped_divide(fc1_c_subtile_view, (1, 32))
        if in_bound:
            gmem_row = gmem_tiled[(0, None), (self.lane_idx + 32 * half, self.warp_idx)]
            self._fc1_c_store_row(casted, gmem_row.iterator.toint())

    @cute.jit
    def _fc1_c_store_row(self, src: cute.Tensor, address):
        """Emit one lane's BF16 row segment into ``fc1_c`` using 32 B stores when aligned, else 16 B."""
        def store_row(src_reg, dst_addr, vector_bytes):
            ptr = cute.make_ptr(cutlass.BFloat16, dst_addr, AddressSpace.gmem, assumed_align=vector_bytes)
            dst = cute.make_tensor(ptr, cute.make_layout((cute.size(src_reg),)))
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=vector_bytes * 8
            )
            cute.copy(atom, cute.coalesce(src_reg), dst)

        if (self.fc1_c.iterator.toint() & Int64(31)) == 0:
            store_row(src, address, 32)
        else:
            store_row(src, address, 16)

    @cute.jit
    def fc1_c_part_store(
        self,
        pre_act: cute.Tensor,  # (32,) BF16 or FP32 preactivation
        fc1_c_subtile_view: cute.Tensor,  # (token_64, 128) GMEM view
        part: int,  # 0: pointwise or gate, 1: up
        half: int,
        work_tile_info: SwapAbFc12WorkTileInfo,
    ):
        values_per_token = cute.size(pre_act)
        if cutlass.const_expr(pre_act.element_type is cutlass.BFloat16):
            casted = pre_act
        else:
            casted = cute.make_rmem_tensor((values_per_token,), cutlass.BFloat16)
            casted.store(pre_act.load().to(cutlass.BFloat16))

        # A trailing partial tile must not spill into the up block or the next token row.
        window_down_idx = (
            work_tile_info.tile_m_idx * self.cta_tile_intermediate_downproj + self.warp_idx * values_per_token
        )
        in_bound = window_down_idx < self.fc1_output.shape[1]
        gmem_tiled = cute.zipped_divide(fc1_c_subtile_view, (1, values_per_token))
        # Window index past the view's own four windows: the layout is linear, so this is the up block.
        window = self.warp_idx + part * (self.intermediate_downproj // values_per_token)
        if in_bound:
            gmem_row = gmem_tiled[(0, None), (self.lane_idx + 32 * half, window)]
            self._fc1_c_store_row(casted, gmem_row.iterator.toint())

    @cute.jit
    def fc1_stg_store(
        self,
        two_token: Tuple[cute.Tensor, cute.Tensor],  # two rmem tensor, each fp32 @ (token_1, intermediate_16)
        topk_scores: Optional[Tuple[cutlass.Float32, cutlass.Float32]],
        fc1_gmem_subtile_view: cute.Tensor,  # (token_64, intermediate_64) real GMEM view
        work_tile_info: SwapAbFc12WorkTileInfo,
    ):
        # Same weight+cast contract as fc1_cast_store, but each token's 16 BF16 go straight to
        # GMEM as one 32 B vector.
        values_per_token = cute.size(two_token[0])

        # A trailing partial down-tile (or a fully OOB tile from the padded schedule) must not
        # spill into the next token row: unlike TMA there is no hardware clamp, so predicate each
        # warp's whole window (16 wide, or 32 wide with gate and up stored apart; never split).
        window_down_idx = (
            work_tile_info.tile_m_idx * self.cta_tile_intermediate_downproj + self.warp_idx * values_per_token
        )
        in_bound = window_down_idx < self.fc1_output.shape[1]

        gmem_tiled = cute.zipped_divide(fc1_gmem_subtile_view, (1, values_per_token))
        store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.fc1_output_dtype, num_bits_per_copy=256)
        if in_bound:
            for half in cutlass.range_constexpr(2):
                tok = two_token[half]

                weighted = cute.make_rmem_tensor((values_per_token,), cutlass.Float32)
                if cutlass.const_expr(topk_scores is not None):
                    topk_pair = (topk_scores[half], topk_scores[half])
                    for i in cutlass.range_constexpr(0, values_per_token, 2):
                        w0, w1 = cute.arch.mul_packed_f32x2((tok[i], tok[i + 1]), topk_pair)
                        weighted[i] = w0
                        weighted[i + 1] = w1
                else:
                    for i in cutlass.range_constexpr(values_per_token):
                        weighted[i] = tok[i]

                casted = cute.make_rmem_tensor((values_per_token,), self.fc1_output_dtype)
                casted.store(weighted.load().to(self.fc1_output_dtype))

                gmem_thread_row = gmem_tiled[(0, None), (self.lane_idx + 32 * half, self.warp_idx)]
                # The row base and the 16-element window are both 32 B multiples, so promote the
                # alignment for a single 256-bit store.
                aligned_iterator = cute.make_ptr(
                    self.fc1_output_dtype,
                    gmem_thread_row.iterator.toint(),
                    AddressSpace.gmem,
                    assumed_align=32,
                )
                gmem_vector = cute.make_tensor(aligned_iterator, cute.make_layout((values_per_token,)))
                cute.copy(store_atom, cute.coalesce(casted), gmem_vector)

    @cute.jit
    def fc1_cast_store(
        self,
        two_token: Tuple[cute.Tensor, cute.Tensor],  # two FP32 fragments of 16 or 32 elements
        topk_scores: Optional[Tuple[cutlass.Float32, cutlass.Float32]],
        subtile_idx: cutlass.Int32,
    ):
        # Each thread holds a feature window for one token in each 32-token half.
        #
        # Per token:
        #   1. (Path A) pre-multiply topk weight into the values, if present.
        #   2. f32 -> BF16 cast (round-to-nearest -- the hand-off contract shared with the host
        #      reference's ``quantize``).
        #   3. STS the BF16 values into this subtile's shared output stage.
        # No scale factors, and hence no feature-axis predicate: the tail-tile clamp is owned by
        # the TMA store that follows in ``run_subtile``.
        values_per_token = cute.size(two_token[0])

        # This subtile's (token, intermediate) shared output stage, tiled into (1, 16) blocks so
        # each thread's cells slice out directly.
        if cutlass.const_expr(self.fc1_staging_stages_per_subtile == 1):
            smem_stage = self.smem_tensor[None, None, subtile_idx]
            stage_warp_idx = self.warp_idx
        else:
            # Full width uses two warps (64 outputs) per stage.
            warps_per_stage = self._EpilogueWarpCnt // self.fc1_staging_stages_per_subtile
            smem_stage = self.smem_tensor[
                None, None, subtile_idx * self.fc1_staging_stages_per_subtile + self.warp_idx // warps_per_stage
            ]
            stage_warp_idx = self.warp_idx % warps_per_stage
        # (token_64, intermediate_down_64) -> ((1, 16), (token_tile_size, warp_cnt))
        smem_tiled = cute.zipped_divide(smem_stage, (1, values_per_token))
        # 16 BF16 = 32 B per thread-row, spanning two 16 B swizzle atoms under Sw<3,4,3>; copy at
        # 128-bit granularity so every access stays inside one swizzle atom.
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.fc1_output_dtype,
            num_bits_per_copy=128,
        )

        for half in cutlass.range_constexpr(2):
            tok = two_token[half]

            # 1) topk-weight pre-multiply (Path A) into a weighted scratch.
            weighted = cute.make_rmem_tensor((values_per_token,), cutlass.Float32)
            if cutlass.const_expr(topk_scores is not None):
                topk_pair = (topk_scores[half], topk_scores[half])
                for i in cutlass.range_constexpr(0, values_per_token, 2):
                    w0, w1 = cute.arch.mul_packed_f32x2((tok[i], tok[i + 1]), topk_pair)
                    weighted[i] = w0
                    weighted[i + 1] = w1
            else:
                for i in cutlass.range_constexpr(values_per_token):
                    weighted[i] = tok[i]

            # 2) f32 -> BF16 cast (RN): the plain-data hand-off.
            casted = cute.make_rmem_tensor((values_per_token,), self.fc1_output_dtype)
            casted.store(weighted.load().to(self.fc1_output_dtype))

            # 3) STS into this subtile's shared output stage.
            # ((1, 16), (token_tile_size, warp_cnt)) -> (16)
            smem_thread_row = smem_tiled[(0, None), (self.lane_idx + 32 * half, stage_warp_idx)]
            cute.copy(store_atom, cute.coalesce(casted), cute.coalesce(smem_thread_row))


@dataclasses.dataclass(frozen=True)
class Fc2ProcessPipeline:
    tmem_acc_load: Callable
    f2fp: Callable
    post_f2fp_reorder: Callable
    store_function: Callable
    # Kept as a finer-grained, elem-level reading aid for the store-out layout
    # (never evaluated); ``store_out_mapping`` is the per-issue form that the
    # router actually evaluates at runtime to drive metadata / pointer math.
    fc2_cta_tile_mapping: FunctionMapping
    store_out_mapping: FunctionMapping
    require_tmem_trans: bool


# Device only object
class SwapABFc2Epilogue(_ImmutableAfterInit):
    def __init__(
        self,
        base: SwapABGatedActBF16Epilogue,
        tidx: cutlass.Int32,
        smem_tensor: Optional[cute.Tensor],
        tma_atom_fc2_output: Optional[cute.CopyAtom],
        fc2_tma_output: Optional[cute.Tensor],
        fc2_output: cute.Tensor,  # MoE domain (token, topk, hidden)
        token_src_metadata: Optional[cute.Tensor],
        fc2_done_counter: Optional[cute.Tensor],
        peer_rank_ptr_mapper: Optional[SymmetricBufferDevice],
        combine_output: Optional[cute.Tensor] = None,  # combine dedup: (token, rank, hidden) rank-slot plane
        local_rank: Optional[cutlass.Int32] = None,
    ):
        self.base = base
        self.tidx = tidx % (base._EpilogueWarpCnt * 32)
        self.warp_idx = self.tidx // 32
        self.lane_idx = self.tidx % 32
        self.tma_atom_fc2_output = tma_atom_fc2_output
        self.fc2_tma_output = fc2_tma_output
        self.fc2_output = fc2_output
        self.token_src_metadata = token_src_metadata
        self.fc2_done_counter = fc2_done_counter
        self.peer_rank_ptr_mapper = peer_rank_ptr_mapper
        self.combine_output = combine_output
        self.local_rank = local_rank
        if cutlass.const_expr(base.fc2_use_tma):
            self.smem_tensor = smem_tensor
            self.process_pipeline = make_fc2_tma_process_pipeline(
                combine_format=base.combine_format,
                cta_token_tile_size=base.cta_tile_n,
                cta_hidden_tile_size=base.cta_tile_m,
            )
        elif cutlass.const_expr(base.fc2_use_ublk):
            self.smem_tensor = smem_tensor
            self.process_pipeline = make_fc2_ublk_process_pipeline(
                combine_format=base.combine_format,
                cta_token_tile_size=base.cta_tile_n,
                cta_hidden_tile_size=base.cta_tile_m,
            )
        else:
            self.smem_tensor = None
            if cutlass.const_expr(base.reduce_topk_in_epilogue):
                self.process_pipeline = make_fc2_redg_process_pipeline(
                    combine_format=base.combine_format,
                    cta_token_tile_size=base.cta_tile_n,
                    cta_hidden_tile_size=base.cta_tile_m,
                )
            else:
                self.process_pipeline = make_fc2_stg_process_pipeline(
                    combine_format=base.combine_format,
                    cta_token_tile_size=base.cta_tile_n,
                    cta_hidden_tile_size=base.cta_tile_m,
                )
        self._freeze()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def __extract_mlir_values__(self) -> List[ir.Value]:
        # See SwapABFc1Epilogue.__extract_mlir_values__: this helper carries
        # only loop-invariant Python context.  It intentionally serializes no
        # MLIR values, so changing it to store loop-carried state would be a
        # correctness bug.
        return []

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "SwapABFc2Epilogue":
        assert len(values) == 0
        return self

    @cute.jit
    def signal_fc2_done(self, work_tile_info, next_work_tile_info, flag_tracker):
        publish: cutlass.Constexpr = self.token_back_enabled
        flag_address = Int64(0)
        if cutlass.const_expr(publish):
            flag_address = (self.fc2_done_counter.iterator + work_tile_info.expert_idx).toint()
        no_fire: cutlass.Constexpr = not publish
        return flag_tracker.accumulate(next_work_tile_info.phase, self.fc2_epi_flag_batch, flag_address, no_fire)

    @cute.jit
    def _make_output_router(self, work_tile_info: SwapAbFc12WorkTileInfo) -> "Fc2OutputRouter":
        task_tile_data_row_start = (
            work_tile_info.cumulative_data_physical_row + work_tile_info.tile_n_idx * cutlass.Int32(self.cta_tile_n)
        )
        hidden_base_this_cta_tile = work_tile_info.tile_m_idx * cutlass.Int32(self.cta_tile_m)
        valid_hidden_this_cta_tile = cutlass.Int32(self.fc2_output.shape[2]) - hidden_base_this_cta_tile
        if valid_hidden_this_cta_tile < 0:
            valid_hidden_this_cta_tile = 0
        if valid_hidden_this_cta_tile > self._EpilogueFc2HiddenTileSize:
            valid_hidden_this_cta_tile = self._EpilogueFc2HiddenTileSize

        metadata = None
        peer_rank_ptr_mapper = None
        data_token_base = task_tile_data_row_start
        combine_output = None
        local_rank = None
        if cutlass.const_expr(self.combine_dedup):
            # Both destinations: the metadata picks the peer row or the local pool row per token.
            metadata = cute.domain_offset((task_tile_data_row_start,), self.token_src_metadata)
            peer_rank_ptr_mapper = self.peer_rank_ptr_mapper
            combine_output = self.combine_output
            local_rank = self.local_rank
        elif cutlass.const_expr(self.token_src_metadata is not None and not self.token_back_push_data):
            metadata = cute.domain_offset((task_tile_data_row_start,), self.token_src_metadata)
            peer_rank_ptr_mapper = self.peer_rank_ptr_mapper
            data_token_base = None

        return Fc2OutputRouter(
            metadata=metadata,
            token_base=data_token_base,
            base_output=self.fc2_output,
            hidden_base_this_cta_tile=hidden_base_this_cta_tile,
            peer_rank_ptr_mapper=peer_rank_ptr_mapper,
            valid_tokens_this_cta_tile=work_tile_info.valid_tokens_in_cta_tile,
            valid_hidden_this_cta_tile=valid_hidden_this_cta_tile,
            reduce_topk_in_epilogue=self.reduce_topk_in_epilogue,
            output_mapping=self.process_pipeline.store_out_mapping,
            epi_tid=self.tidx,
            combine_output=combine_output,
            local_rank=local_rank,
        ).prefetch()

    @cute.jit
    def __call__(
        self,
        work_tile_info: SwapAbFc12WorkTileInfo,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
    ):
        acc_ready = False
        if not work_tile_info.peek_ready:
            acc_ready = True
            acc_pipeline.consumer_wait(acc_consumer_state)
        fc2_output_router = self._make_output_router(work_tile_info)
        # (cta_tile_m, cta_tile_n) -> (epi_tile_m, epi_tile_n, iters)
        tmem_acc_tensor_tiled_by_epi_tile = cute.flat_divide(
            tmem_acc_tensor, (self._EpilogueFc2HiddenTileSize, self._EpilogueTokenTileSize)
        )[None, None, 0, None]

        acc_pipeline.consumer_wait(acc_consumer_state, acc_ready)
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile

        for i in cutlass.range(self.subtile_cnt, unroll=1):
            subtile_idx = cutlass.Int32(i)
            if subtile_idx * cutlass.Int32(self._EpilogueTokenTileSize) < valid_tokens:
                self.run_subtile(
                    work_tile_info=work_tile_info,
                    epilogue_iter_idx=cutlass.Int32(i),
                    subtile_idx=subtile_idx,
                    tmem_subtile_tensor=tmem_acc_tensor_tiled_by_epi_tile[None, None, subtile_idx],
                    fc2_output_router=fc2_output_router,
                )

        # Release at the natural task-tile boundary.
        cute.arch.fence_view_async_tmem_load()
        acc_pipeline.consumer_release(acc_consumer_state)

    @cute.jit
    def run_subtile(
        self,
        work_tile_info: SwapAbFc12WorkTileInfo,
        epilogue_iter_idx: cutlass.Int32,
        subtile_idx: cutlass.Int32,
        # (hidden_tile, token_subtile), fundamentally (epi_tile_m, epi_tile_n)
        tmem_subtile_tensor: cute.Tensor,
        fc2_output_router: "Fc2OutputRouter",
    ):
        process_pipeline = self.process_pipeline
        loaded = process_pipeline.tmem_acc_load(tmem_subtile_tensor=tmem_subtile_tensor, epi=self)

        casted = process_pipeline.f2fp(*loaded)
        # reorder returns a bare RMEM fragment in the store's expected pre-store
        # distribution; reorder + store are paired 1:1 inside the pipeline.
        pre_store = process_pipeline.post_f2fp_reorder(casted=casted, tmem_subtile_view=tmem_subtile_tensor)
        process_pipeline.store_function(
            epi=self,
            subtile=pre_store,
            work_tile_info=work_tile_info,
            epilogue_iter_idx=epilogue_iter_idx,
            subtile_idx=subtile_idx,
            fc2_output_router=fc2_output_router,
        )


@dataclasses.dataclass(frozen=True)
class Fc2OutputRouter:
    # One packed i64 TokenSrcMetadata record per pool token. None means a local write.
    metadata: Optional[cute.Tensor]
    token_base: Optional[cutlass.Int32]
    base_output: cute.Tensor  # (token, topk, hidden)
    hidden_base_this_cta_tile: Union[cutlass.Int32, int]
    peer_rank_ptr_mapper: Optional[SymmetricBufferDevice]
    valid_tokens_this_cta_tile: cutlass.Int32
    valid_hidden_this_cta_tile: Union[cutlass.Int32, int]
    reduce_topk_in_epilogue: bool
    # Per-issue (epi_tid, iter_idx) -> (token_cta_tile, hidden_cta_tile) data mapping.
    output_mapping: FunctionMapping
    epi_tid: cutlass.Int32
    # After metadata prefetch
    dst_ptrs: Optional[cute.Tensor] = None  # i64 x (copy_iters_this_thread_cta_tile), fundamentally the pointers.
    valid: Optional[cute.Tensor] = None  # (copy_iters_this_thread_cta_tile)
    # Combine dedup: the (token, rank, hidden) rank-slot plane and this rank's slot.  A token's only copy on this
    # rank goes to the source rank's slot; the other rows go to the local pool row (``base_output``, ``token_base``).
    combine_output: Optional[cute.Tensor] = None
    local_rank: Optional[cutlass.Int32] = None

    def __post_init__(self) -> None:
        if self.combine_output is not None:
            if self.metadata is None or self.token_base is None or self.local_rank is None:
                raise ValueError("A combine-dedup Fc2OutputRouter requires metadata, a token base and the local rank.")
        elif (self.metadata is None) == (self.token_base is None):
            raise ValueError("Fc2OutputRouter requires exactly one of metadata or a token base.")
        if (self.metadata is None) != (self.peer_rank_ptr_mapper is None):
            raise ValueError("Fc2OutputRouter requires peer_rank_ptr_mapper iff metadata is set.")
        if self.reduce_topk_in_epilogue and self.metadata is None:
            raise ValueError("Fc2OutputRouter reduction requires metadata routing.")

    @cute.jit
    def prefetch(self) -> "Fc2OutputRouter":
        # Only the metadata (comm) path prefetches a pointer array: its
        # metadata-derived address has long-latency LDGs worth issuing early.
        # The local (no-comm) path computes its affine address on demand in
        # get_data_dst() -- no array, hence no runtime-indexed local-memory spill.
        if cutlass.const_expr(self.metadata is None):
            return self
        copy_iters: cutlass.Constexpr[int] = self.output_mapping.domain.axis_size("iter_idx")

        valid = cute.make_rmem_tensor((copy_iters,), cutlass.Int32)
        dst_ptrs = cute.make_rmem_tensor((copy_iters,), cutlass.Int64)

        for iter_idx in cutlass.range_constexpr(copy_iters):
            coord = self.output_mapping.evaluate(epi_tid=self.epi_tid, iter_idx=iter_idx)
            token_in_tile = cutlass.Int32(coord["token_in_cta_tile"])
            hidden_in_tile = cutlass.Int32(coord["hidden_in_cta_tile"])

            valid[iter_idx] = cutlass.Int32(0)
            dst_ptrs[iter_idx] = cutlass.Int64(0)

            token_valid = token_in_tile < self.valid_tokens_this_cta_tile
            hidden_valid = hidden_in_tile < cutlass.Int32(self.valid_hidden_this_cta_tile)
            if token_valid and hidden_valid:
                valid[iter_idx] = cutlass.Int32(1)
                md = TokenSrcMetadata.load(
                    self.metadata.iterator.toint() + Int64(token_in_tile) * Int64(TokenSrcMetadata.nbytes)
                )
                dst_rank = md.src_rank
                dst_token = md.src_token
                dst_hidden = hidden_in_tile + self.hidden_base_this_cta_tile
                if cutlass.const_expr(self.combine_output is not None):
                    if md.dst_token_cnt == cutlass.Int32(1):
                        dst_ptrs[iter_idx] = self.peer_rank_ptr_mapper.map_pointer(
                            cute.domain_offset(
                                (Int64(dst_token), self.local_rank, dst_hidden), self.combine_output
                            ).iterator,
                            dst_rank,
                            byte_alignment=32,
                        ).toint()
                    else:
                        dst_ptrs[iter_idx] = self.base_output[
                            Int64(self.token_base + token_in_tile), None, dst_hidden
                        ].iterator.toint()
                else:
                    if cutlass.const_expr(not self.reduce_topk_in_epilogue):
                        dst_topk = md.src_topk
                    else:
                        dst_topk = 0
                    # Int64 token coord: domain_offset on (token, topk, hidden)
                    # computes dst_token*K*H, which overflows int32 once T*K*H > 2^31.
                    dst_ptrs[iter_idx] = self.peer_rank_ptr_mapper.map_pointer(
                        cute.domain_offset((Int64(dst_token), dst_topk, dst_hidden), self.base_output).iterator,
                        dst_rank,
                        byte_alignment=32,
                    ).toint()

        return dataclasses.replace(self, dst_ptrs=dst_ptrs, valid=valid)

    @cute.jit
    def get_data_dst(self, iter_idx: Union[int, cutlass.Int32]) -> Tuple[cute.Pointer, cutlass.Int32]:
        """Per-issue DATA destination: gmem pointer + validity predicate.

        The router owns ``base_output`` so the caller never re-assembles a
        pointer from a raw int; it just builds its own copy tensor (STG) or
        feeds the pointer to inline asm (REDG/UBLK).

        Alignment is unified at 32 B: only STG feeds this pointer to a real
        ``cute.copy`` (256 b vector store, genuinely 32 B aligned); REDG/UBLK
        only ``ptrtoint`` it for inline-asm issue, where the hint is inert.
        """
        if cutlass.const_expr(self.metadata is None):
            # no-comm: on-demand affine address (no prefetched array). The
            # invariant base hoists out of the caller's loop via CSE; a
            # constexpr iter folds the per-issue offset into the store.
            coord = self.output_mapping.evaluate(epi_tid=self.epi_tid, iter_idx=iter_idx)
            token_in_tile = cutlass.Int32(coord["token_in_cta_tile"])
            hidden_in_tile = cutlass.Int32(coord["hidden_in_cta_tile"])
            pred = cutlass.Int32(0)
            addr = cutlass.Int64(0)
            if token_in_tile < self.valid_tokens_this_cta_tile and hidden_in_tile < cutlass.Int32(
                self.valid_hidden_this_cta_tile
            ):
                pred = cutlass.Int32(1)
                dst_tokens = self.token_base + token_in_tile
                dst_hidden = hidden_in_tile + self.hidden_base_this_cta_tile
                # Int64 token coord: dst_tokens*K*H overflows int32 once T*K*H > 2^31.
                addr = self.base_output[Int64(dst_tokens), None, dst_hidden].iterator.toint()
        else:
            # comm: read the pointer / validity prefetched by prefetch().
            addr = self.dst_ptrs[iter_idx]
            pred = self.valid[iter_idx]
        ptr = cute.make_ptr(self.base_output.element_type, addr, AddressSpace.gmem, assumed_align=32)
        return ptr, pred


def make_fc2_stg_cta_store_out_mapping(combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int):
    assert cta_hidden_tile_size == 128
    assert cta_token_tile_size % 64 == 0
    wire_dtype = combine_format.act_dtype
    assert wire_dtype.width == 16, "fc2 STG wire dtype must be bf16."
    elems_per_stg = min(256 // wire_dtype.width, 32)
    stgs_per_hidden32 = 32 // elems_per_stg
    fundamental_mapping = FunctionMapping(
        domain=CoordinateSpace(("epi_tid", "elem_idx"), (128, cta_token_tile_size)),
        codomain=CoordinateSpace(
            ("token_in_cta_tile", "hidden_in_cta_tile"), (cta_token_tile_size, cta_hidden_tile_size)
        ),
        function=lambda epi_tid, elem_idx: {
            "token_in_cta_tile": epi_tid % 32 + elem_idx // 32 * 32,
            "hidden_in_cta_tile": elem_idx % 32 + epi_tid // 32 * 32,
        },
    )
    store_out_mapping = FunctionMapping(
        domain=CoordinateSpace(("epi_tid", "iter_idx"), (128, stgs_per_hidden32 * cta_token_tile_size // 32)),
        codomain=CoordinateSpace(
            ("token_in_cta_tile", "hidden_in_cta_tile"), (cta_token_tile_size, cta_hidden_tile_size)
        ),
        function=lambda epi_tid, iter_idx: {
            "token_in_cta_tile": epi_tid % 32 + iter_idx // stgs_per_hidden32 * 32,
            "hidden_in_cta_tile": (iter_idx % stgs_per_hidden32) * elems_per_stg + epi_tid // 32 * 32,
        },
    )
    return store_out_mapping, fundamental_mapping


def make_fc2_redg_cta_store_out_mapping(
    combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int
):
    assert cta_hidden_tile_size == 128
    assert cta_token_tile_size % 64 == 0
    # In-kernel reduce is bf16-only and never quantized.
    assert combine_format.act_dtype.width == 16
    assert not combine_format.is_quantized

    fundamental_mapping = FunctionMapping(
        domain=CoordinateSpace(("epi_tid", "elem_idx"), (128, cta_token_tile_size)),
        codomain=CoordinateSpace(
            ("token_in_cta_tile", "hidden_in_cta_tile"), (cta_token_tile_size, cta_hidden_tile_size)
        ),
        function=lambda epi_tid, elem_idx: {
            "token_in_cta_tile": (
                ((elem_idx // 4) // 16) * 64
                + (((elem_idx // 4) % 16) // 8) * 32
                + (((elem_idx // 4) % 8) // 4) * 16
                + (((elem_idx // 4) % 4) % 2) * 8
                + (epi_tid % 32) // 4
            ),
            "hidden_in_cta_tile": (
                (epi_tid // 32) * 32 + (epi_tid % 4) * 4 + (((elem_idx // 4) % 4) // 2) * 16 + elem_idx % 4
            ),
        },
    )
    # SIMT REDG emits one 8B red.v2.bf16x2 per 4 hidden elements. Each
    # 64-token subtile contributes two token rows per lane and 8 hidden
    # segments per token row.
    store_out_mapping = FunctionMapping(
        domain=CoordinateSpace(("epi_tid", "iter_idx"), (128, cta_token_tile_size // 64 * 16)),
        codomain=CoordinateSpace(
            ("token_in_cta_tile", "hidden_in_cta_tile"), (cta_token_tile_size, cta_hidden_tile_size)
        ),
        function=lambda epi_tid, iter_idx: {
            "token_in_cta_tile": (
                (iter_idx // 16) * 64
                + ((iter_idx % 16) // 8) * 32
                + ((iter_idx % 8) // 4) * 16
                + ((iter_idx % 4) % 2) * 8
                + (epi_tid % 32) // 4
            ),
            "hidden_in_cta_tile": ((epi_tid // 32) * 32 + (epi_tid % 4) * 4 + ((iter_idx % 4) // 2) * 16),
        },
    )
    return store_out_mapping, fundamental_mapping


def make_fc2_ublk_store_out_mapping(combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int):
    assert cta_hidden_tile_size == 128
    assert cta_token_tile_size % 64 == 0
    # UBLK pushes whole hidden rows by byte count, so the token/hidden mapping
    # is element-indexed and dtype-independent (wire dtype only sets copy bytes).
    assert combine_format.act_dtype.width == 16, "fc2 UBLK wire dtype must be bf16."
    assert cta_token_tile_size <= 256
    max_token_cta_tile = 256
    fundamental_mapping = FunctionMapping(
        domain=CoordinateSpace(("epi_tid", "elem_idx"), (128, cta_token_tile_size)),
        codomain=CoordinateSpace(
            ("token_in_cta_tile", "hidden_in_cta_tile"), (max_token_cta_tile, cta_hidden_tile_size)
        ),
        function=lambda epi_tid, elem_idx: {
            "token_in_cta_tile": elem_idx // cta_hidden_tile_size * 32
            + epi_tid % 8
            + epi_tid // 32 * 8
            + ((epi_tid % 32) // 8) * 64,
            "hidden_in_cta_tile": elem_idx % cta_hidden_tile_size,
        },
    )
    # One row per thread covers two 64-row subtiles per iteration.
    copy_iters = (cta_token_tile_size + 127) // 128
    store_out_mapping = FunctionMapping(
        domain=CoordinateSpace(("epi_tid", "iter_idx"), (128, copy_iters)),
        codomain=CoordinateSpace(
            ("token_in_cta_tile", "hidden_in_cta_tile"), (max_token_cta_tile, cta_hidden_tile_size)
        ),
        function=lambda epi_tid, iter_idx: {
            "token_in_cta_tile": (iter_idx * 128 + ((epi_tid % 32) // 16) * 64 + (epi_tid // 32) * 16 + epi_tid % 16),
            "hidden_in_cta_tile": 0,
        },
    )
    return store_out_mapping, fundamental_mapping


@cute.jit
def join_rmem_halves(lower: cute.Tensor, upper: cute.Tensor) -> cute.Tensor:
    """One register fragment holding ``lower`` then ``upper`` (a rename, no instruction)."""
    lower_size = cute.size(lower)
    joined = cute.make_rmem_tensor((lower_size + cute.size(upper),), lower.element_type)
    for i in cutlass.range_constexpr(lower_size):
        joined[i] = lower[i]
    for i in cutlass.range_constexpr(cute.size(upper)):
        joined[lower_size + i] = upper[i]
    return joined


# (...) -> ((atom_v, 1))
@cute.jit
def wrap_into_copy_standard_layout(tensor: cute.Tensor):
    tensor = cute.coalesce(cute.flatten(tensor))
    tensor = cute.append_ones(tensor, cute.rank(tensor) + 1)
    tensor = cute.group_modes(tensor, 0, cute.rank(tensor) - 1)
    tensor = cute.group_modes(tensor, 0, cute.rank(tensor))
    return tensor


@cute.jit
def fc2_f2fp(*tensors, **_) -> cute.Tensor:
    reorder_dtype = cutlass.BFloat16
    total_size = 0
    for t in tensors:
        total_size += cute.size(t)
    converted_acc = cute.make_rmem_tensor((total_size,), reorder_dtype)
    elems_processed = 0
    for t in tensors:
        current_tensor_size = cute.size(t)
        dst = cute.make_tensor(converted_acc.iterator + elems_processed, cute.make_layout((current_tensor_size,)))
        dst.store(t.load().to(reorder_dtype))
        elems_processed += current_tensor_size
    return converted_acc


@cute.jit
def post_f2fp_reorder_identity(*, casted: cute.Tensor, **_):
    # UBLK: the f2fp output is already in the pre-store distribution (each lane
    # owns one hidden element across the 64 subtile tokens); no reorder needed.
    return casted


@cute.jit
def fc2_stg_tmem_acc_load(*, tmem_subtile_tensor: cute.Tensor, **_):
    atom_ld16x256 = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x8), cutlass.Float32)
    ptr = tmem_subtile_tensor.iterator
    half_lane_offset = 16 * TmemTranspose32x64B16Movm._tmem_row_stride
    top_view = cute.make_tensor(ptr, TmemTranspose32x64B16Movm._tmem_layout(16, 64))
    bottom_view = cute.make_tensor(ptr + half_lane_offset, TmemTranspose32x64B16Movm._tmem_layout(16, 64))
    top = cute.make_rmem_tensor((32,), cutlass.Float32)
    bottom = cute.make_rmem_tensor((32,), cutlass.Float32)
    cute.copy(atom_ld16x256, top_view, TmemTranspose32x64B16Movm._rmem_copy_view(top, 32))
    cute.copy(atom_ld16x256, bottom_view, TmemTranspose32x64B16Movm._rmem_copy_view(bottom, 32))
    return top, bottom


@cute.jit
def fc2_ublk_tmem_acc_load(*, tmem_subtile_tensor: cute.Tensor, epi, **_):
    # UBLK consumes a warp-local 32-hidden x 64-token slice.  The caller passes
    # the CTA-level 128-hidden x 64-token subtile view, so select this epi
    # warp's hidden block before issuing LDTM.x64.
    tmem_subtile_per_warp = cute.logical_divide(tmem_subtile_tensor, (32, None))[(None, epi.warp_idx), None]
    raw_regs = cute.make_rmem_tensor((64,), cutlass.Float32)
    atom_ld32x32_x64 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32)
    cute.copy(
        atom_ld32x32_x64,
        wrap_into_copy_standard_layout(tmem_subtile_per_warp),
        wrap_into_copy_standard_layout(raw_regs),
    )
    return (raw_regs,)


@cute.jit
def fc2_stg_post_f2fp_reorder(
    *,
    casted: cute.Tensor,  # (subtile_cnt,)
    tmem_subtile_view: cute.Tensor,  # (epi_tile_m, epi_tile_n)
    **_,
):
    if cutlass.const_expr(cute.size(casted) != 64):
        raise NotImplementedError("fc2 stg pass expects 64 BF16 registers before store reorder.")
    return TmemTranspose32x64B16Movm(tmem_subtile_view.iterator, casted)()


@cute.jit
def fc2_redg_post_f2fp_reorder(*, casted: cute.Tensor, tmem_subtile_view: cute.Tensor, **_):
    # (epi_tid, elem_idx) -> (token_64, hidden_128), each thread hold token_2 x hidden_32
    natural = fc2_stg_post_f2fp_reorder(casted=casted, tmem_subtile_view=tmem_subtile_view)
    core_matrix_reorder_sttm_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), cutlass.Float32)
    core_matrix_reorder_ldtm_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x2), cutlass.Float32)
    # ((16, 2), token_32_group)
    token_groups = cute.logical_divide(cute.zipped_divide(natural, (32,)), (16, None))
    out = cute.make_rmem_tensor(token_groups.shape, casted.dtype)
    out_as_i32 = cute.recast_tensor(out, cutlass.Float32)
    # (32, 64)
    tmem_warp = cute.flat_divide(tmem_subtile_view, (32, cute.size(tmem_subtile_view, 1)))[None, None, 0, 0]
    # (16, 16, 16dp_group, token_32_groups). Note, this tmem can provide 2x cols since the original is bf16.
    tmem_groups = cute.flat_divide(tmem_warp, (16, 16))
    for group_idx in cutlass.range_constexpr(cute.size(token_groups, 1)):
        sttm_source = cute.recast_tensor(token_groups[None, group_idx], cutlass.Float32)
        sttm_destination = tmem_groups[None, None, None, group_idx]
        cute.copy(
            core_matrix_reorder_sttm_atom,
            wrap_into_copy_standard_layout(sttm_source),
            wrap_into_copy_standard_layout(sttm_destination),
        )
        cute.copy(
            core_matrix_reorder_ldtm_atom,
            wrap_into_copy_standard_layout(tmem_groups[None, None, 0, group_idx]),
            wrap_into_copy_standard_layout(out_as_i32[(None, 0), group_idx]),
        )
        cute.copy(
            core_matrix_reorder_ldtm_atom,
            wrap_into_copy_standard_layout(tmem_groups[None, None, 1, group_idx]),
            wrap_into_copy_standard_layout(out_as_i32[(None, 1), group_idx]),
        )
    return cute.coalesce(out)


@cute.jit
def fc2_stg_store_function(
    *,
    epi,
    subtile: cute.Tensor,  # BF16 pre-store fragment
    subtile_idx: cutlass.Int32,
    fc2_output_router: Fc2OutputRouter,
    **_,
):
    data_subtile = subtile
    stg_width_elems: cutlass.Constexpr[int] = min(32, 256 // data_subtile.element_type.width)
    stg_bits: cutlass.Constexpr[int] = stg_width_elems * data_subtile.element_type.width
    copy_atom_vec = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=stg_bits)
    elems_per_thread: cutlass.Constexpr[int] = cute.size(data_subtile)
    if cutlass.const_expr(elems_per_thread % stg_width_elems != 0):
        raise ValueError(
            "fc2 STG store requires pre-store elems per thread to be divisible "
            f"by STG issue width, got {elems_per_thread} and {stg_width_elems}."
        )

    iters_per_subtile: cutlass.Constexpr[int] = elems_per_thread // stg_width_elems
    copy_src = cute.zipped_divide(data_subtile, (stg_width_elems,))
    single_copy_layout = cute.make_layout(((stg_width_elems, 1),), stride=((1, 0),))
    subtile_iter_base = cutlass.Int32(subtile_idx) * cutlass.Int32(iters_per_subtile)
    for local_iter in cutlass.range_constexpr(iters_per_subtile):
        global_iter = subtile_iter_base + cutlass.Int32(local_iter)
        dst_ptr, pred = fc2_output_router.get_data_dst(global_iter)
        if pred != cutlass.Int32(0):
            src_i = cute.make_tensor(copy_src[None, local_iter].iterator, single_copy_layout)
            dst_i = cute.make_tensor(dst_ptr, single_copy_layout)
            cute.copy(copy_atom_vec, cute.recast_tensor(src_i, cutlass.Int32), cute.recast_tensor(dst_i, cutlass.Int32))


@cute.jit
def fc2_tma_store_function(
    *,
    epi,
    subtile: cute.Tensor,  # BF16 pre-store fragment
    work_tile_info: SwapAbFc12WorkTileInfo,
    epilogue_iter_idx: cutlass.Int32,
    subtile_idx: cutlass.Int32,
    fc2_output_router: Fc2OutputRouter,
    **_,
):
    if cutlass.const_expr(epi.smem_tensor is None or epi.tma_atom_fc2_output is None or epi.fc2_tma_output is None):
        raise ValueError("FC2 TMA store requires staged SMEM, a TMA atom, and a token-major output tensor.")

    data_subtile = subtile

    vector_elements: cutlass.Constexpr[int] = 128 // data_subtile.element_type.width
    if cutlass.const_expr(
        cute.rank(data_subtile) != 1
        or cute.size(data_subtile) != 2 * 32
        or data_subtile.stride[0] != 1
        or 32 % vector_elements != 0
    ):
        raise ValueError("FC2 TMA store requires a contiguous two-token by 32-hidden register fragment.")

    stage_idx = epilogue_iter_idx % cutlass.Int32(epi.fc2_tma_stages)
    smem_stage = epi.smem_tensor[None, None, stage_idx]
    store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), data_subtile.element_type, num_bits_per_copy=128)
    tiler_mn = (64, 128)
    layout_copy_tv = cute.make_layout(((32, 4), (32, 2)), stride=((1, 2048), (64, 32)))
    tiled_store = cute.make_tiled_copy(store_atom, layout_copy_tv, tiler_mn)
    thread_store = tiled_store.get_slice(epi.tidx)
    smem_partition = thread_store.partition_D(smem_stage)
    register_partition = cute.composition(data_subtile, cute.make_layout(smem_partition.shape))
    cute.copy(tiled_store, register_partition, smem_partition)

    token_tile_idx = (
        work_tile_info.cumulative_data_physical_row
        + work_tile_info.tile_n_idx * cutlass.Int32(epi.cta_tile_n)
        + subtile_idx * cutlass.Int32(epi._EpilogueTokenTileSize)
    ) // cutlass.Int32(epi._EpilogueTokenTileSize)
    tiled_output = cute.flat_divide(epi.fc2_tma_output, (epi._EpilogueTokenTileSize, epi._EpilogueFc2HiddenTileSize))
    gmem_subtile = tiled_output[None, None, token_tile_idx, work_tile_info.tile_m_idx, 0]
    tma_smem_src, tma_gmem_dst = cpasync.tma_partition(
        epi.tma_atom_fc2_output,
        0,
        cute.make_layout(1),
        cute.group_modes(smem_stage, 0, 2),
        cute.group_modes(gmem_subtile, 0, 2),
    )

    epilogue_barrier = SwapABGatedActBF16Epilogue.epilogue_sync_barrier()
    cute.arch.fence_proxy("async.shared", space="cta")
    epilogue_barrier.arrive_and_wait()
    if epi.warp_idx == cutlass.Int32(0):
        cute.copy(epi.tma_atom_fc2_output, tma_smem_src, tma_gmem_dst)
        cute.arch.cp_async_bulk_commit_group()
        cute.arch.cp_async_bulk_wait_group(epi.fc2_tma_stages - 1, read=True)
    epilogue_barrier.arrive_and_wait()


@cute.jit
def fc2_ublk_store_function_impl(
    *,
    epi,
    subtile: cute.Tensor,  # BF16 pre-store fragment
    epilogue_iter_idx: cutlass.Int32,
    subtile_idx: cutlass.Int32,
    fc2_output_router: Fc2OutputRouter,
    **_,
):
    smem_tensor = epi.smem_tensor
    if cutlass.const_expr(smem_tensor is None):
        raise ValueError("fc2 UBLK store requires epi.smem_tensor.")
    data_subtile = subtile

    smem_read_write_bar = SwapABGatedActBF16Epilogue.epilogue_sync_barrier()
    warp_idx = epi.warp_idx
    lane_idx = epi.lane_idx
    stage_cnt: cutlass.Constexpr[int] = epi.fc2_tma_stages
    stage_idx = epilogue_iter_idx % cutlass.Int32(stage_cnt)
    smem_stage = smem_tensor[None, None, stage_idx]
    # Reuse waits here so the previous copy overlaps the next subtile; run() drains the final commit.
    cute.arch.cp_async_bulk_wait_group(stage_cnt - 1, read=True)
    smem_read_write_bar.arrive_and_wait()

    if cutlass.const_expr(cute.size(data_subtile) != epi._EpilogueTokenTileSize):
        raise ValueError("BF16 UBLK staging requires one register per token in the 64-token subtile.")
    warp_hidden_base = cutlass.Int32(warp_idx * 32)
    for token_idx in cutlass.range_constexpr(epi._EpilogueTokenTileSize):
        smem_stage[token_idx, warp_hidden_base + lane_idx] = data_subtile[token_idx]

    cute.arch.fence_proxy("async.shared", space="cta")
    smem_read_write_bar.arrive_and_wait()

    copy_elems = cutlass.Int32(epi._EpilogueFc2HiddenTileSize)
    if cutlass.const_expr(epi.fc2_hidden_needs_predicate):
        copy_elems = cutlass.Int32(fc2_output_router.valid_hidden_this_cta_tile)
    copy_bytes = copy_elems * epi.combine_format.act_dtype.width // 8
    scratch_row = warp_idx * cutlass.Int32(16) + lane_idx % cutlass.Int32(16)
    copy_iters: cutlass.Constexpr[int] = fc2_output_router.output_mapping.domain.axis_size("iter_idx")
    for ublk_iter_idx in cutlass.range_constexpr(copy_iters):
        owned_subtile = cutlass.Int32(ublk_iter_idx * 2) + lane_idx // cutlass.Int32(16)
        if owned_subtile == subtile_idx:
            dst_ptr, pred = fc2_output_router.get_data_dst(ublk_iter_idx)
            if pred != cutlass.Int32(0):
                src_row = cute.slice_(smem_stage, (scratch_row, None))
                if cutlass.const_expr(epi.reduce_topk_in_epilogue):
                    cp_reduce_async_bulk_add_bf16_s2g(dst_ptr, src_row.iterator, copy_bytes)
                else:
                    cp_async_bulk_s2g(dst_ptr, src_row.iterator, copy_bytes)

    cute.arch.cp_async_bulk_commit_group()


@cute.jit
def fc2_redg_store_function(
    *,
    epi,
    subtile: cute.Tensor,  # BF16 pre-store fragment
    subtile_idx: cutlass.Int32,
    fc2_output_router: Fc2OutputRouter,
    **_,
):
    redg_width_elems: cutlass.Constexpr[int] = 4
    elems_per_thread: cutlass.Constexpr[int] = cute.size(subtile)
    if cutlass.const_expr(elems_per_thread % redg_width_elems != 0):
        raise ValueError(
            "fc2 REDG store requires pre-store elems per thread to be divisible "
            f"by REDG issue width, got {elems_per_thread} and {redg_width_elems}."
        )
    iters_per_subtile: cutlass.Constexpr[int] = elems_per_thread // redg_width_elems
    subtile_iter_base = cutlass.Int32(subtile_idx) * cutlass.Int32(iters_per_subtile)
    subtile_by_redg_issue = cute.zipped_divide(subtile, (redg_width_elems,))

    for local_iter in cutlass.range_constexpr(iters_per_subtile):
        global_iter = subtile_iter_base + cutlass.Int32(local_iter)
        dst_ptr, pred = fc2_output_router.get_data_dst(global_iter)
        if pred != cutlass.Int32(0):
            bf16x4 = subtile_by_redg_issue[None, local_iter]
            packed_bf16x2 = cute.recast_tensor(bf16x4, cutlass.Float32)
            red_add_relaxed_sys_v2_bf16x2(dst_ptr, cutlass.Float32(packed_bf16x2[0]), cutlass.Float32(packed_bf16x2[1]))


def make_fc2_stg_process_pipeline(
    *, combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int
) -> Fc2ProcessPipeline:
    store_out_mapping, fundamental_mapping = make_fc2_stg_cta_store_out_mapping(
        combine_format, cta_token_tile_size, cta_hidden_tile_size
    )
    return Fc2ProcessPipeline(
        tmem_acc_load=fc2_stg_tmem_acc_load,
        f2fp=fc2_f2fp,
        post_f2fp_reorder=fc2_stg_post_f2fp_reorder,
        store_function=fc2_stg_store_function,
        fc2_cta_tile_mapping=fundamental_mapping,
        store_out_mapping=store_out_mapping,
        require_tmem_trans=True,
    )


def make_fc2_tma_process_pipeline(
    *, combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int
) -> Fc2ProcessPipeline:
    store_out_mapping, fundamental_mapping = make_fc2_stg_cta_store_out_mapping(
        combine_format, cta_token_tile_size, cta_hidden_tile_size
    )
    return Fc2ProcessPipeline(
        tmem_acc_load=fc2_stg_tmem_acc_load,
        f2fp=fc2_f2fp,
        post_f2fp_reorder=fc2_stg_post_f2fp_reorder,
        store_function=fc2_tma_store_function,
        fc2_cta_tile_mapping=fundamental_mapping,
        store_out_mapping=store_out_mapping,
        require_tmem_trans=True,
    )


def make_fc2_redg_process_pipeline(
    *, combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int
) -> Fc2ProcessPipeline:
    store_out_mapping, fundamental_mapping = make_fc2_redg_cta_store_out_mapping(
        combine_format, cta_token_tile_size, cta_hidden_tile_size
    )
    return Fc2ProcessPipeline(
        tmem_acc_load=fc2_stg_tmem_acc_load,
        f2fp=fc2_f2fp,
        post_f2fp_reorder=fc2_redg_post_f2fp_reorder,
        store_function=fc2_redg_store_function,
        fc2_cta_tile_mapping=fundamental_mapping,
        store_out_mapping=store_out_mapping,
        require_tmem_trans=True,
    )


def make_fc2_ublk_process_pipeline(
    *, combine_format: CombineFormat, cta_token_tile_size: int, cta_hidden_tile_size: int
) -> Fc2ProcessPipeline:
    store_out_mapping, fundamental_mapping = make_fc2_ublk_store_out_mapping(
        combine_format, cta_token_tile_size, cta_hidden_tile_size
    )
    return Fc2ProcessPipeline(
        tmem_acc_load=fc2_ublk_tmem_acc_load,
        f2fp=fc2_f2fp,
        post_f2fp_reorder=post_f2fp_reorder_identity,
        store_function=fc2_ublk_store_function_impl,
        fc2_cta_tile_mapping=fundamental_mapping,
        store_out_mapping=store_out_mapping,
        require_tmem_trans=False,
    )


__all__ = [
    "Fc2OutputRouter",
    "Fc2ProcessPipeline",
    "SharedEpilogueBindings",
    "SwapABGatedActBF16Epilogue",
    "make_fc2_redg_process_pipeline",
    "make_fc2_stg_process_pipeline",
    "make_fc2_tma_process_pipeline",
    "make_fc2_ublk_process_pipeline",
]
