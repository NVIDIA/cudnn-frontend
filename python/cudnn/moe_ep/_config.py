# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public and resolved configuration contracts for :mod:`cudnn.moe_ep`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from numbers import Real
from typing import Literal

import torch.distributed as dist

from ._math import positive_fp32
from ._tuning import _FORWARD_KERNEL_TUNING_DEFAULTS, MoeEpTuningConfig
from ._types import MoeEpNativeWeightStorageMode, MoeFormat

_PHYSICAL_RECV_POOL_ALIGNMENT = 128
_MAX_KERNEL_ROUTE_INDEX = (1 << 31) - 1


class MoeEpFc1WeightLayout(str, Enum):
    """Logical gate/up ordering supplied by FC1 source weights."""

    GATE_THEN_UP = "gate_then_up"
    GATE_UP_INTERLEAVED_32 = "gate_up_interleaved_32"


def _require_positive_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True, kw_only=True)
class MoeEpModelConfig:
    """Model geometry and routing fan-out."""

    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int

    def __post_init__(self) -> None:
        for name in (
            "num_experts",
            "hidden_size",
            "intermediate_size",
            "top_k",
        ):
            _require_positive_integer(name, getattr(self, name))
        if self.top_k > self.num_experts:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed " f"num_experts ({self.num_experts})")


@dataclass(frozen=True, kw_only=True)
class MoeEpParallelConfig:
    """Expert-parallel group, capacity, overflow, and padding policy."""

    ep_group: dist.ProcessGroup | None = None
    max_tokens_per_rank: int | None = None
    physical_recv_pool_rows: int | None = None
    drop_on_overflow: bool = False
    token_padding_size: int = 128
    sf_padding_size: int = 128
    training_symmetric_backend: Literal["nvshmem", "torch"] = "nvshmem"

    def __post_init__(self) -> None:
        if self.training_symmetric_backend not in ("nvshmem", "torch"):
            raise ValueError("training_symmetric_backend must be 'nvshmem' or 'torch'")
        if self.ep_group is not None and not isinstance(self.ep_group, dist.ProcessGroup):
            raise ValueError("ep_group must be a torch.distributed.ProcessGroup or None, " f"got {type(self.ep_group).__name__}")
        if self.max_tokens_per_rank is not None and (
            isinstance(self.max_tokens_per_rank, bool) or not isinstance(self.max_tokens_per_rank, int) or self.max_tokens_per_rank < 0
        ):
            raise ValueError("max_tokens_per_rank must be a non-negative integer or None")
        if self.physical_recv_pool_rows is not None and (
            isinstance(self.physical_recv_pool_rows, bool) or not isinstance(self.physical_recv_pool_rows, int) or self.physical_recv_pool_rows <= 0
        ):
            raise ValueError("physical_recv_pool_rows must be a positive integer or None")
        if self.physical_recv_pool_rows is not None and self.physical_recv_pool_rows % _PHYSICAL_RECV_POOL_ALIGNMENT:
            raise ValueError("physical_recv_pool_rows must satisfy P % 128 == 0, " f"got P={self.physical_recv_pool_rows}")
        if self.physical_recv_pool_rows is not None and self.physical_recv_pool_rows > _MAX_KERNEL_ROUTE_INDEX:
            raise ValueError(
                "physical_recv_pool_rows exceeds the kernel Int32 route-index " f"limit ({_MAX_KERNEL_ROUTE_INDEX}), got " f"{self.physical_recv_pool_rows}"
            )
        if not isinstance(self.drop_on_overflow, bool):
            raise ValueError("drop_on_overflow must be a bool")
        for name in ("token_padding_size", "sf_padding_size"):
            _require_positive_integer(name, getattr(self, name))
        if self.sf_padding_size % 128:
            raise ValueError("sf_padding_size must be a positive multiple of 128, " f"got {self.sf_padding_size}")


@dataclass(frozen=True, kw_only=True)
class MoeEpDataPathConfig:
    """Formats, top-k placement, FC1 source layout, clamp, W4A8, and NVFP4 MegaMoE options.

    ``operand_format`` selects the expert weights and, by default, the
    activation compute format. Set ``activation_format`` only for mixed
    precision, e.g. BF16 activations with NVFP4 weights (W4A16). A plain
    BF16 tensor alone does not change the configured compute format.

    Attributes:
        output_format: Output activation format (default ``MoeFormat.BF16``).
            BF16 pointwise experts also accept ``MoeFormat.FP32`` for the final sum.
        combine_format: Combine reduction format (default ``MoeFormat.BF16``).
        apply_topk_in_fc1: Apply top-k routing probabilities inside FC1 (default ``True``).
        fc1_weight_layout: Logical FC1 weight layout (``GATE_THEN_UP`` for NVFP4;
            ``GATE_UP_INTERLEAVED_32`` for MXFP8/W4A8 training).
        gate_up_clamp: Optional positive finite SwiGLU clamp limit.
        operand_format: Expert weight format (default ``MoeFormat.MXFP8``;
            ``MoeFormat.MXFP4_MXFP8`` for Blackwell W4A8 training; must remain
            ``MoeFormat.MXFP8`` when ``compute_format=MoeFormat.NVFP4``).
        activation_format: Optional activation compute format for mixed precision.
        compute_format: Compute quantization format (``MoeFormat.MXFP8`` default, or
            ``MoeFormat.NVFP4`` for SM100-family NVFP4 MegaMoE).
        nvfp4_fused_forward: Enable the fused TRT-derived SM100 NVFP4 MegaMoE forward
            (requires ``compute_format=MoeFormat.NVFP4``).
        fc1_ring_slots: Bounded FC1 ring size in token blocks for fused NVFP4 forward
            or W4A8 phase-interleaved training forward. ``None`` selects automatically;
            ``0`` disables the ring; a positive integer requests at least that many slots.
        fc1_ring_overlap: Allow overlapped FC1/FC2 phase scheduling inside fused NVFP4
            forward (default ``True``; setting ``False`` disables the FC1 ring).
        recompute_fc1: Omit saved FC1 preactivations and post-SwiGLU activations from the
            forward record to reduce saved-activation memory (requires
            ``nvfp4_fused_forward=True``).
        dy_norm: Positive finite FP32 global scale for ``dY`` quantization in NVFP4 backward.
        dgu_norm: Positive finite FP32 global scale for ``dGU`` quantization in NVFP4 backward.
        x_wgrad_norm: Positive finite FP32 global scale for repacked ``X`` WGrad operands.
        a_wgrad_norm: Positive finite FP32 global scale for repacked ``A`` WGrad operands.
        stochastic_rounding: Enable hardware Philox4x32-7 stochastic rounding on NVFP4
            backward gradients (default ``False``).
        rht_wgrad: Enable 16-point Random Hadamard Transform on NVFP4 WGrad operands
            (default ``False``).
        rht_sign_mask: 16-bit sign mask for ``rht_wgrad=True`` (default ``0xB4D2``).
        act_func: Leave unset for gated experts. For batch-invariant BF16,
            ``"identity"``, ``"srelu"`` (squared ReLU) and ``"tanh_clamp_srelu_act"``
            select a single FC1 projection with the default weight layout and
            ``apply_topk_in_fc1=True``.
        tanh_clamp_scale: Positive finite FP32 scale required only for
            ``"tanh_clamp_srelu_act"``. Applies ``scale * tanh(x / scale)`` before squared ReLU.
        swiglu_io_precision: ``"fp32"`` (default) or ``"bf16"`` rounding boundary around
            SwiGLU for W4A8 training.
        dgrad_ring_slots: Bounded DGrad ring size for Blackwell rolling W4A8 DGrad
            (``0`` disables, ``None`` selects automatically, positive sets a floor).
        combine_reduction: ``"flat"`` (default) or ``"rank_bf16"`` rank-local BF16
            rounding before combine reduction for W4A8 with BF16 combine.
    """

    output_format: MoeFormat = MoeFormat.BF16
    combine_format: MoeFormat = MoeFormat.BF16
    apply_topk_in_fc1: bool = True
    fc1_weight_layout: MoeEpFc1WeightLayout = MoeEpFc1WeightLayout.GATE_THEN_UP
    gate_up_clamp: float | None = None
    operand_format: MoeFormat = MoeFormat.MXFP8
    activation_format: MoeFormat | None = None
    compute_format: MoeFormat = MoeFormat.MXFP8
    nvfp4_fused_forward: bool = False
    fc1_ring_slots: int | None = None
    fc1_ring_overlap: bool = True
    recompute_fc1: bool = False
    dy_norm: float = 1.0
    dgu_norm: float = 1.0
    x_wgrad_norm: float = 1.0
    a_wgrad_norm: float = 1.0
    stochastic_rounding: bool = False
    rht_wgrad: bool = False
    rht_sign_mask: int = 0xB4D2
    act_func: Literal["identity", "srelu", "tanh_clamp_srelu_act"] | None = None
    tanh_clamp_scale: float | None = None
    swiglu_io_precision: Literal["fp32", "bf16"] = "fp32"
    dgrad_ring_slots: int | None = 0
    combine_reduction: Literal["flat", "rank_bf16"] = "flat"

    @property
    def _fc1_projections(self) -> int:
        return 2 if self.act_func is None else 1

    @property
    def _activation_format(self) -> MoeFormat:
        if self.activation_format is not None:
            return self.activation_format
        return self.operand_format._activation_format

    @property
    def _uses_mxfp8_training_kernel(self) -> bool:
        if self.operand_format._is_w4a8:
            return self.activation_format is None
        return self.operand_format._is_mxfp8 and self._activation_format is self.operand_format

    def __post_init__(self) -> None:
        if self.compute_format not in (MoeFormat.MXFP8, MoeFormat.NVFP4) or not isinstance(self.compute_format, MoeFormat):
            raise ValueError("compute_format must be MoeFormat.MXFP8 or MoeFormat.NVFP4")
        if type(self.nvfp4_fused_forward) is not bool:
            raise ValueError("nvfp4_fused_forward must be a bool")
        if self.nvfp4_fused_forward and self.compute_format is not MoeFormat.NVFP4:
            raise ValueError("nvfp4_fused_forward requires compute_format=MoeFormat.NVFP4")
        if self.fc1_ring_slots is not None and (type(self.fc1_ring_slots) is not int or self.fc1_ring_slots < 0):
            raise ValueError("fc1_ring_slots must be None or a non-negative integer")
        if type(self.fc1_ring_overlap) is not bool:
            raise TypeError("fc1_ring_overlap must be a bool")
        if self.nvfp4_fused_forward and self.fc1_ring_slots and not self.fc1_ring_overlap:
            raise ValueError("the native FC1 ring executes inside the overlapped MegaMoE kernel")
        if self.fc1_ring_slots and self.compute_format is not MoeFormat.NVFP4 and not self.operand_format._is_w4a8:
            raise ValueError("fc1_ring_slots requires compute_format=MoeFormat.NVFP4 or W4A8 training")
        if self.fc1_ring_slots and self.compute_format is MoeFormat.NVFP4 and not self.nvfp4_fused_forward:
            raise ValueError("fc1_ring_slots requires nvfp4_fused_forward=True")
        for flag in ("stochastic_rounding", "rht_wgrad", "recompute_fc1"):
            if type(getattr(self, flag)) is not bool:
                raise TypeError(f"{flag} must be a bool")
            if getattr(self, flag) and self.compute_format is not MoeFormat.NVFP4:
                raise ValueError(f"{flag} requires compute_format=MoeFormat.NVFP4")
        if self.recompute_fc1 and not self.nvfp4_fused_forward:
            raise ValueError("recompute_fc1 requires nvfp4_fused_forward=True")
        if type(self.rht_sign_mask) is not int or not (0 <= self.rht_sign_mask <= 0xFFFF):
            raise ValueError("rht_sign_mask must be a 16-bit integer in [0, 0xFFFF]")
        for name in ("dy_norm", "dgu_norm", "x_wgrad_norm", "a_wgrad_norm"):
            object.__setattr__(self, name, positive_fp32(getattr(self, name), name))
        for name in ("operand_format", "output_format", "combine_format"):
            value = getattr(self, name)
            if not isinstance(value, MoeFormat):
                raise TypeError(f"{name} must be a MoeFormat, got {type(value).__name__}")
        if self.activation_format is not None and not isinstance(self.activation_format, MoeFormat):
            raise TypeError("activation_format must be a MoeFormat or None")
        if MoeFormat.FP32 in (self.operand_format, self.activation_format, self.combine_format):
            raise ValueError("FP32 is supported only as an output_format")
        if self.compute_format is MoeFormat.NVFP4:
            if self.operand_format is not MoeFormat.MXFP8:
                raise ValueError(f"operand_format={self.operand_format.name} is not supported with compute_format=MoeFormat.NVFP4")
            if self.activation_format is not None:
                raise ValueError("activation_format is not supported with compute_format=MoeFormat.NVFP4")
        if self.operand_format._is_w4a8 and self.activation_format is not None:
            raise ValueError("activation_format is not supported with operand_format=MoeFormat.MXFP4_MXFP8")
        if not self.operand_format._is_w4a8 and self._activation_format is not self.operand_format:
            mixed = (
                (MoeFormat.NVFP4, MoeFormat.BF16),
                (MoeFormat.MXFP4, MoeFormat.MXFP8),
                (MoeFormat.MXFP8, MoeFormat.BF16),
                (MoeFormat.MXFP8_E5M2, MoeFormat.BF16),
            )
            if (self.operand_format, self._activation_format) not in mixed:
                raise ValueError(f"unsupported operand_format={self.operand_format.value} with activation_format={self._activation_format.value}")
        for fmt in (MoeFormat.MXFP8_E5M2, MoeFormat.MXFP4, MoeFormat.MXFP4_MXFP8):
            if fmt in (self.combine_format, self.output_format):
                raise ValueError(f"{fmt.name} is not supported as combine_format or output_format")
        if not isinstance(self.apply_topk_in_fc1, bool):
            raise ValueError("apply_topk_in_fc1 must be a bool")
        if not isinstance(self.fc1_weight_layout, MoeEpFc1WeightLayout):
            raise TypeError("fc1_weight_layout must be a MoeEpFc1WeightLayout, " f"got {type(self.fc1_weight_layout).__name__}")
        if self._fc1_projections == 1:
            if self.act_func not in ("identity", "srelu", "tanh_clamp_srelu_act"):
                raise ValueError("act_func must be 'identity', 'srelu', 'tanh_clamp_srelu_act' or None")
            if self.operand_format is not MoeFormat.BF16:
                raise ValueError("act_func requires operand_format=MoeFormat.BF16")
            if not self.apply_topk_in_fc1:
                raise ValueError("Pointwise BF16 requires apply_topk_in_fc1=True")
            if self.gate_up_clamp is not None:
                raise ValueError("gate_up_clamp requires gated FC1 weights")
        elif self.output_format is MoeFormat.FP32:
            raise ValueError("FP32 output_format requires a BF16 pointwise act_func")
        if self.act_func == "tanh_clamp_srelu_act":
            object.__setattr__(self, "tanh_clamp_scale", positive_fp32(self.tanh_clamp_scale, "tanh_clamp_scale"))
        elif self.tanh_clamp_scale is not None:
            raise ValueError("tanh_clamp_scale requires act_func='tanh_clamp_srelu_act'")
        if self.dgrad_ring_slots is not None and (type(self.dgrad_ring_slots) is not int or self.dgrad_ring_slots < 0):
            raise ValueError("dgrad_ring_slots must be None or a non-negative integer")
        if self.dgrad_ring_slots != 0 and self.operand_format is not MoeFormat.MXFP4_MXFP8:
            raise ValueError("dgrad_ring_slots requires W4A8 training")
        if self.swiglu_io_precision not in ("fp32", "bf16"):
            raise ValueError("swiglu_io_precision must be 'fp32' or 'bf16'")
        if self.swiglu_io_precision == "bf16" and self.operand_format is not MoeFormat.MXFP4_MXFP8:
            raise ValueError("BF16 SwiGLU boundaries require W4A8 training")
        if self.combine_reduction not in ("flat", "rank_bf16"):
            raise ValueError("combine_reduction must be 'flat' or 'rank_bf16'")
        if self.combine_reduction == "rank_bf16" and (self.operand_format is not MoeFormat.MXFP4_MXFP8 or self.combine_format is not MoeFormat.BF16):
            raise ValueError("rank_bf16 requires W4A8 training with BF16 combine")
        value = self.gate_up_clamp
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("gate_up_clamp must be a finite non-negative real number or None")
        canonical = float(value)
        if not math.isfinite(canonical) or canonical < 0.0:
            raise ValueError("gate_up_clamp must be a finite non-negative real number or None")
        if canonical == 0.0:
            canonical = 0.0
        object.__setattr__(self, "gate_up_clamp", canonical)


@dataclass(frozen=True, kw_only=True)
class MoeEpConfig:
    """Complete public semantic configuration for one :class:`MoeEp`.

    Enable ``batch_invariant`` for bitwise-matched output across rollout
    and training forward on SM100, SM103 or SM107. Both phases must use the
    same GPU architecture, expert weights, activation and ordered routes for
    the token being compared.
    """

    model: MoeEpModelConfig
    parallel: MoeEpParallelConfig = field(default_factory=MoeEpParallelConfig)
    data_path: MoeEpDataPathConfig = field(default_factory=MoeEpDataPathConfig)
    inference_tuning: MoeEpTuningConfig = field(default_factory=MoeEpTuningConfig)
    training_forward_tuning: MoeEpTuningConfig = field(default_factory=MoeEpTuningConfig)
    training_backward_tuning: MoeEpTuningConfig = field(default_factory=MoeEpTuningConfig)
    training_weight_storage_mode: MoeEpNativeWeightStorageMode = MoeEpNativeWeightStorageMode.CONTIGUOUS
    validation_mode: Literal["strict", "trusted", "async"] = "strict"
    batch_invariant: bool = False

    @classmethod
    def for_w4a8_training(
        cls,
        model: MoeEpModelConfig,
        *,
        max_tokens_per_rank: int,
        ep_group: dist.ProcessGroup | None = None,
        capacity_factor: float | None = None,
        physical_recv_pool_rows: int | None = None,
        fc1_ring_slots: int | None = None,
        swiglu_io_precision: Literal["fp32", "bf16"] = "fp32",
        combine_reduction: Literal["flat", "rank_bf16"] = "flat",
        symmetric_backend: Literal["nvshmem", "torch"] = "nvshmem",
    ) -> MoeEpConfig:
        """Select a W4A8 training schedule from the EP group, local shard and receive budget.

        The default covers all routes. Supply either a multiple of the mean
        per-rank load or an exact padded row budget. Overflow remains fatal.
        No CUDA storage is allocated. Rebuild the config when changing groups.
        """
        if not isinstance(model, MoeEpModelConfig):
            raise TypeError("model must be a MoeEpModelConfig")
        _require_positive_integer("max_tokens_per_rank", max_tokens_per_rank)
        parallel = MoeEpParallelConfig(
            ep_group=ep_group,
            max_tokens_per_rank=max_tokens_per_rank,
            physical_recv_pool_rows=physical_recv_pool_rows,
            training_symmetric_backend=symmetric_backend,
        )
        if ep_group is not None and (not dist.is_available() or not dist.is_initialized()):
            raise RuntimeError("ep_group requires an initialized torch.distributed process group")
        world = 1 if ep_group is None else dist.get_world_size(ep_group)
        if world < 1 or model.num_experts % world:
            raise ValueError("num_experts must be divisible by the EP group size")
        local = model.num_experts // world
        mean_routes = max_tokens_per_rank * model.top_k
        full_rows = _required_padded_rows(world * mean_routes, experts_per_rank=local, padding_block=_PHYSICAL_RECV_POOL_ALIGNMENT)
        if capacity_factor is not None:
            if physical_recv_pool_rows is not None:
                raise ValueError("capacity_factor and physical_recv_pool_rows are mutually exclusive")
            if isinstance(capacity_factor, bool) or not isinstance(capacity_factor, Real) or not math.isfinite(capacity_factor) or capacity_factor < 1:
                raise ValueError("capacity_factor must be finite and at least 1")
            if capacity_factor < world:
                rows = _required_padded_rows(math.ceil(mean_routes * capacity_factor), experts_per_rank=local, padding_block=_PHYSICAL_RECV_POOL_ALIGNMENT)
                parallel = replace(parallel, physical_recv_pool_rows=rows)

        # A nominal cap can cover the entire group after per-expert padding.
        # The ready mask has two bits per 256 columns and 30 usable bits.
        covers_all = parallel.physical_recv_pool_rows is None or parallel.physical_recv_pool_rows >= full_rows
        effective_rows = full_rows if parallel.physical_recv_pool_rows is None else parallel.physical_recv_pool_rows
        if model.intermediate_size > 30 // 2 * 256:
            profile = "baseline"
        elif covers_all and _fits_rank_dedup(effective_rows, effective_rows):
            profile = "rank_dedup"
        else:
            profile = "rolling"
        return cls(
            model=model,
            parallel=parallel,
            data_path=MoeEpDataPathConfig(
                operand_format=MoeFormat.MXFP4_MXFP8,
                fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
                fc1_ring_slots=fc1_ring_slots,
                swiglu_io_precision=swiglu_io_precision,
                combine_reduction=combine_reduction,
            ),
            training_forward_tuning=MoeEpTuningConfig(scheduling="phase_interleave"),
            training_backward_tuning=MoeEpTuningConfig(dgrad_optimization=profile),
            validation_mode="async",
        )

    def __post_init__(self) -> None:
        for name, expected in (
            ("model", MoeEpModelConfig),
            ("parallel", MoeEpParallelConfig),
            ("data_path", MoeEpDataPathConfig),
            ("inference_tuning", MoeEpTuningConfig),
            ("training_forward_tuning", MoeEpTuningConfig),
            ("training_backward_tuning", MoeEpTuningConfig),
            (
                "training_weight_storage_mode",
                MoeEpNativeWeightStorageMode,
            ),
        ):
            value = getattr(self, name)
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be a {expected.__name__}, " f"got {type(value).__name__}")
        if self.validation_mode not in ("strict", "trusted", "async"):
            raise ValueError("validation_mode must be 'strict', 'trusted' or 'async', " f"got {self.validation_mode!r}")
        if not isinstance(self.batch_invariant, bool):
            raise ValueError("batch_invariant must be a bool")
        model = self.model
        data_path = self.data_path
        if self.parallel.training_symmetric_backend == "torch" and not data_path.operand_format._is_w4a8:
            raise ValueError("the torch symmetric backend requires W4A8 training")
        if self.batch_invariant and data_path.compute_format is MoeFormat.NVFP4:
            raise ValueError("batch_invariant=True is not supported with compute_format=MoeFormat.NVFP4")
        if data_path.operand_format is MoeFormat.MXFP4_MXFP8 and self.batch_invariant:
            raise ValueError("operand_format=MXFP4_MXFP8 does not support batch_invariant=True")
        if not data_path._uses_mxfp8_training_kernel or data_path.operand_format is MoeFormat.MXFP8_E5M2:
            if not self.batch_invariant:
                raise ValueError(
                    f"operand_format={data_path.operand_format.name} with {data_path._activation_format.name} activations requires batch_invariant=True"
                )
            if data_path.combine_format is not MoeFormat.BF16:
                raise ValueError(f"operand_format={data_path.operand_format.name} requires BF16 combine_format")
            if data_path.output_format not in (MoeFormat.BF16, MoeFormat.FP32):
                raise ValueError(f"unsupported output_format={data_path.output_format.name} for operand_format={data_path.operand_format.name}")
        for name, fmt in (
            ("output_format", data_path.output_format),
            ("combine_format", data_path.combine_format),
        ):
            required_multiple = 32 if fmt is MoeFormat.MXFP8 else 16 if fmt is MoeFormat.NVFP4 else 1
            if model.hidden_size % required_multiple:
                raise ValueError(f"hidden_size ({model.hidden_size}) must be divisible by " f"{required_multiple} for {name}={fmt.value}")
        for name, tuning in (
            ("inference_tuning", self.inference_tuning),
            ("training_forward_tuning", self.training_forward_tuning),
        ):
            if tuning.dgrad_optimization != "baseline":
                raise ValueError(
                    f"{name}.dgrad_optimization must be 'baseline'; " "dgrad optimization profiles are supported only by " "training_backward_tuning"
                )
            if tuning._effective_input_dedup_mode != "off":
                raise ValueError(f"{name}.input_dedup_mode must be 'off' or None")
        backward = self.training_backward_tuning
        for name in ("inference_tuning", "training_backward_tuning"):
            if getattr(self, name).shared_expert_token_back_warps is not None:
                raise ValueError(f"{name}.shared_expert_token_back_warps is only supported in training_forward_tuning")
        if backward.token_back_mode not in ("epi_warps", "standalone_warps"):
            raise ValueError("training_backward_tuning requires token_back_mode='epi_warps' or 'standalone_warps'")
        for name, default in _FORWARD_KERNEL_TUNING_DEFAULTS:
            if getattr(backward, name) != default:
                raise ValueError(
                    f"training_backward_tuning does not support {name}={getattr(backward, name)!r}; "
                    "forward kernel knobs are supported only by inference_tuning and training_forward_tuning"
                )


@dataclass(frozen=True)
class _ResolvedMoeEpTopology:
    ep_size: int
    ep_rank: int
    ep_global_ranks: tuple[int, ...]
    experts_per_rank: int


def _required_padded_rows(
    logical_route_capacity: int,
    *,
    experts_per_rank: int,
    padding_block: int,
) -> int:
    """Mirror the upstream deterministic-router padding formula."""

    active_expert_count = min(experts_per_rank, logical_route_capacity)
    padded_block_count = active_expert_count + (logical_route_capacity - active_expert_count) // padding_block
    return padded_block_count * padding_block


def _fits_rank_dedup(padded_rows: int, sf_rows: int) -> bool:
    # TokenCommDeterministic encodes pool_row + 1 and zero-based SF row
    # separately. The 20-bit ready slot spans at least 128 token rows.
    return padded_rows < (1 << 22) and sf_rows <= (1 << 22)


def _max_safe_logical_route_capacity(
    physical_rows: int,
    *,
    raw_route_count: int,
    experts_per_rank: int,
    padding_block: int,
) -> int:
    """Return the largest topology-valid L whose padded rows fit in P."""

    lower = 0
    upper = raw_route_count
    while lower < upper:
        candidate = (lower + upper + 1) // 2
        required_rows = _required_padded_rows(
            candidate,
            experts_per_rank=experts_per_rank,
            padding_block=padding_block,
        )
        if required_rows <= physical_rows:
            lower = candidate
        else:
            upper = candidate - 1
    if lower <= 0:
        raise ValueError("physical_recv_pool_rows cannot hold any positive logical route " f"capacity with padding_block={padding_block}: P={physical_rows}")
    return lower


@dataclass(frozen=True)
class _ResolvedMoeEpReceiveCapacity:
    """Exact data pool and full-topology padding requirements."""

    raw_route_count: int
    physical_recv_pool_rows: int
    training_logical_route_capacity: int
    training_required_padded_rows: int
    inference_required_padded_rows: int
    training_sf_pool_rows: int
    inference_sf_pool_rows: int


def _resolve_receive_capacity(
    config: MoeEpConfig,
    topology: _ResolvedMoeEpTopology,
) -> _ResolvedMoeEpReceiveCapacity:
    parallel = config.parallel
    max_tokens_per_rank = parallel.max_tokens_per_rank
    if max_tokens_per_rank is None or max_tokens_per_rank <= 0:
        raise ValueError("resolving receive capacity requires a positive " "max_tokens_per_rank")

    raw_route_count = topology.ep_size * max_tokens_per_rank * config.model.top_k
    if raw_route_count > _MAX_KERNEL_ROUTE_INDEX:
        raise ValueError("raw route count exceeds the kernel Int32 route-index limit: " f"R={raw_route_count}, limit={_MAX_KERNEL_ROUTE_INDEX}")

    training_padding = 256 if config.data_path.compute_format is MoeFormat.NVFP4 else _PHYSICAL_RECV_POOL_ALIGNMENT
    inference_padding = parallel.token_padding_size

    def full_rows(block: int) -> int:
        return _required_padded_rows(raw_route_count, experts_per_rank=topology.experts_per_rank, padding_block=block)

    training_required = full_rows(training_padding)
    inference_required = full_rows(inference_padding)
    physical_rows = parallel.physical_recv_pool_rows
    if physical_rows is None:
        canonical_rows = max(training_required, inference_required)
        pool_align = max(_PHYSICAL_RECV_POOL_ALIGNMENT, training_padding)
        physical_rows = (canonical_rows + pool_align - 1) // pool_align * pool_align
    if physical_rows > _MAX_KERNEL_ROUTE_INDEX:
        raise ValueError(f"resolved physical receive pool exceeds the kernel Int32 route-index limit: P={physical_rows}")

    backward = config.training_backward_tuning
    sm = backward.dgrad_optimization == "sm_specialized"
    if (sm or backward._effective_input_dedup_mode == "rank") and physical_rows < training_required:
        mode = "sm_specialized dispatch" if sm else "rank input deduplication"
        raise ValueError(
            f"training backward {mode} requires " "physical_recv_pool_rows >= the padded full-topology " f"capacity ({training_required}), got {physical_rows}"
        )

    # With coarser SF padding, bound SF rows by both raw routes and the
    # token blocks that fit. Finer SF padding never needs more than P rows.
    sf = parallel.sf_padding_size
    inference_sf_rows = physical_rows
    if sf % inference_padding == 0:
        block_bound = _required_padded_rows(
            physical_rows // inference_padding,
            experts_per_rank=topology.experts_per_rank,
            padding_block=sf // inference_padding,
        )
        inference_sf_rows = max(physical_rows, min(full_rows(sf), block_bound * inference_padding))
    if inference_sf_rows > _MAX_KERNEL_ROUTE_INDEX:
        raise ValueError(f"resolved scale-factor row capacity exceeds the kernel Int32 route-index limit: inference={inference_sf_rows}")

    training_logical = _max_safe_logical_route_capacity(
        physical_rows,
        raw_route_count=raw_route_count,
        experts_per_rank=topology.experts_per_rank,
        padding_block=_PHYSICAL_RECV_POOL_ALIGNMENT,
    )
    return _ResolvedMoeEpReceiveCapacity(
        raw_route_count=raw_route_count,
        physical_recv_pool_rows=physical_rows,
        training_logical_route_capacity=training_logical,
        training_required_padded_rows=training_required,
        inference_required_padded_rows=inference_required,
        training_sf_pool_rows=physical_rows,
        inference_sf_pool_rows=inference_sf_rows,
    )


@dataclass(frozen=True)
class ResolvedMoeEpConfig:
    """Private operator contract after EP topology resolution."""

    public_config: MoeEpConfig
    topology: _ResolvedMoeEpTopology
    receive_capacity: _ResolvedMoeEpReceiveCapacity = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "receive_capacity",
            _resolve_receive_capacity(self.public_config, self.topology),
        )


def resolve_moe_ep_config(config: MoeEpConfig) -> ResolvedMoeEpConfig:
    """Resolve process-group topology exactly once for a config generation."""

    if not isinstance(config, MoeEpConfig):
        raise TypeError(f"config must be a MoeEpConfig, got {type(config).__name__}")
    group = config.parallel.ep_group
    if group is None:
        ep_size = 1
        ep_rank = 0
        ep_global_ranks: tuple[int, ...] = ()
    else:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("ep_group requires an initialized torch.distributed process group")
        ep_size = dist.get_world_size(group)
        ep_rank = dist.get_rank(group)
        if ep_size <= 0 or ep_rank < 0 or ep_rank >= ep_size:
            raise ValueError("the current process must be a member of ep_group")
        ep_global_ranks = tuple(dist.get_global_rank(group, group_rank) for group_rank in range(ep_size))
        if len(set(ep_global_ranks)) != ep_size:
            raise RuntimeError("ep_group returned duplicate global ranks")
        if ep_global_ranks[ep_rank] != dist.get_rank():
            raise RuntimeError("ep_group rank mapping is inconsistent with the current global rank")

    num_experts = config.model.num_experts
    if num_experts % ep_size:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by EP size ({ep_size})")
    return ResolvedMoeEpConfig(
        public_config=config,
        topology=_ResolvedMoeEpTopology(
            ep_size=ep_size,
            ep_rank=ep_rank,
            ep_global_ranks=ep_global_ranks,
            experts_per_rank=num_experts // ep_size,
        ),
    )


__all__ = [
    "MoeEpConfig",
    "MoeEpDataPathConfig",
    "MoeEpFc1WeightLayout",
    "MoeEpModelConfig",
    "MoeEpParallelConfig",
]
