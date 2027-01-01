# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public and resolved configuration contracts for :mod:`cudnn.moe_ep`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from typing import Literal

import torch.distributed as dist

from ._math import positive_fp32
from ._tuning import _FORWARD_KERNEL_TUNING_DEFAULTS, MoeEpTuningConfig
from ._types import MoeEpNativeWeightStorageMode, MoeFormat

_PHYSICAL_RECV_POOL_ALIGNMENT = 128
_MAX_KERNEL_ROUTE_INDEX = (1 << 31) - 1
_UNSET_NORM: object = object()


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

    def __post_init__(self) -> None:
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
    """Formats, top-k placement, FC1 source layout, clamp, and NVFP4 MegaMoE options.

    ``operand_format`` selects the expert weights and, by default, the
    activation compute format. Set ``activation_format`` only for mixed
    precision, e.g. BF16 activations with NVFP4 weights (W4A16). A plain
    BF16 tensor alone does not change the configured compute format.

    Attributes:
        output_format: Output activation format (default ``MoeFormat.BF16``).
        combine_format: Combine reduction format (default ``MoeFormat.BF16``).
        apply_topk_in_fc1: Apply top-k routing probabilities inside FC1 (default ``True``).
        fc1_weight_layout: Logical FC1 weight layout (``GATE_THEN_UP`` for NVFP4;
            ``GATE_UP_INTERLEAVED_32`` for MXFP8 training).
        gate_up_clamp: Optional positive finite SwiGLU clamp limit.
        operand_format: Expert weight format (default ``MoeFormat.MXFP8``; must remain
            ``MoeFormat.MXFP8`` when ``compute_format=MoeFormat.NVFP4``).
        activation_format: Optional activation compute format for mixed precision.
        compute_format: Compute quantization format (``MoeFormat.MXFP8`` default, or
            ``MoeFormat.NVFP4`` for SM100-family NVFP4 MegaMoE).
        nvfp4_fused_forward: Enable the experimental fused TRT-derived SM100 NVFP4
            MegaMoE forward with delayed scaling (requires ``compute_format=MoeFormat.NVFP4``;
            default ``False`` uses the stateless exact current-scaling path).
        fc1_ring_slots: Bounded FC1 ring size in token blocks for fused NVFP4 forward.
            ``None`` (default) auto-enables ``max(32, min_ring + 8)`` whenever
            ``fc1_ring_overlap=True`` and the ring shrinks intermediate pools; ``0``
            disables the ring; a positive integer requests at least that many slots
            (requires ``compute_format=MoeFormat.NVFP4``, ``nvfp4_fused_forward=True``,
            and ``fc1_ring_overlap=True``).
        fc1_ring_overlap: Allow overlapped FC1/FC2 phase scheduling inside fused NVFP4
            forward (default ``True``; setting ``False`` disables the FC1 ring).
        recompute_fc1: Omit saved FC1 preactivations and post-SwiGLU activations from the
            forward record to reduce saved-activation memory (requires
            ``nvfp4_fused_forward=True``).
        dy_norm: Positive finite FP32 global scale for ``dY`` quantization in NVFP4 backward,
            or ``None`` (default under ``MoeFormat.NVFP4``) to scale by the maximum absolute
            gradient on each backward call (NVFP4 only, shared across EP8 ranks through
            symmetric memory).
        dgu_norm: Positive finite FP32 global scale for ``dGU`` quantization in NVFP4 backward,
            or ``None`` (default under ``MoeFormat.NVFP4``) for automatic GPU scaling (NVFP4 only).
            On the default stateless unfused path (``nvfp4_fused_forward=False``), computes exact
            two-pass current scaling ``672 / max(abs(dGU))`` on GPU using full-capacity BF16 dGU scratch (and packs
            single-quantized FP32 ``A`` for FC2 WGrad when ``I % 256 == 0``). On the experimental
            fused path (``nvfp4_fused_forward=True``), uses delayed layer-wide observed ``amax(dGU)``
            when an experimental :class:`MoeEpNvfp4ScaleState` is supplied, falling back to an
            analytic cold-start estimate derived from ``dy_norm``, ``w2_norm``, and ``fc1_norm``.
        x_wgrad_norm: Positive finite FP32 global scale for repacked ``X`` WGrad operands,
            or ``None`` (default under ``MoeFormat.NVFP4``) to derive automatically on GPU
            from ``forward_record.activation_norms`` (NVFP4 only).
        a_wgrad_norm: Positive finite FP32 global scale for repacked ``A`` WGrad operands,
            or ``None`` (default under ``MoeFormat.NVFP4``) to derive automatically on GPU
            from ``forward_record.activation_norms`` (NVFP4 only).
        stochastic_rounding: Enable hardware Philox4x32-7 stochastic rounding on NVFP4
            backward gradients (default ``False``).
        rht_wgrad: Enable 16-point Random Hadamard Transform on NVFP4 WGrad operands
            (default ``False``).
        rht_sign_mask: 16-bit sign mask for ``rht_wgrad=True`` (default ``0xB4D2``).
        input_norm: Positive finite FP32 global scale for forward ``X`` quantization,
            ``"weights"`` to use ``weights.input_norm``, or ``None`` (default under
            ``MoeFormat.NVFP4``) for automatic per-step current-scaling across EP ranks.
        fc1_norm: Positive finite FP32 global scale for forward post-SwiGLU ``A`` quantization,
            ``"weights"`` to use ``weights.fc1_norm_const``, or ``None`` (default under
            ``MoeFormat.NVFP4``) for automatic per-expert scaling (exact per-expert
            current-scaling in unfused forward; experimental per-expert delayed scaling with
            analytic cold-start in fused MegaMoE forward).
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
    dy_norm: float | None = _UNSET_NORM  # type: ignore[assignment]
    dgu_norm: float | None = _UNSET_NORM  # type: ignore[assignment]
    x_wgrad_norm: float | None = _UNSET_NORM  # type: ignore[assignment]
    a_wgrad_norm: float | None = _UNSET_NORM  # type: ignore[assignment]
    stochastic_rounding: bool = False
    rht_wgrad: bool = False
    rht_sign_mask: int = 0xB4D2
    input_norm: float | Literal["weights"] | None = _UNSET_NORM  # type: ignore[assignment]
    fc1_norm: float | Literal["weights"] | None = _UNSET_NORM  # type: ignore[assignment]

    @classmethod
    def nvfp4_training(
        cls,
        *,
        nvfp4_fused_forward: bool = False,
        recompute_fc1: bool = False,
        stochastic_rounding: bool = True,
        rht_wgrad: bool = True,
        rht_sign_mask: int = 0xB4D2,
        gate_up_clamp: float | None = None,
        fc1_ring_slots: int | None = None,
        fc1_ring_overlap: bool = True,
        input_norm: float | Literal["weights"] | None = None,
        fc1_norm: float | Literal["weights"] | None = None,
        dy_norm: float | None = None,
        dgu_norm: float | None = None,
        x_wgrad_norm: float | None = None,
        a_wgrad_norm: float | None = None,
    ) -> MoeEpDataPathConfig:
        """Preset matching Transformer Engine ``NVFP4BlockScaling()`` training defaults.

        Defaults to stateless exact current scaling across all four dynamic tensors
        (``X``, ``A``, ``dY``, and ``dGU``), hardware stochastic rounding on backward
        gradients, and 16-point RHT on WGrad operands (zero manual ``*_norm`` constants
        and no :class:`MoeEpNvfp4ScaleState` required). Pass ``nvfp4_fused_forward=True``
        to opt into the experimental fused Blackwell MegaMoE forward and delayed-scaling
        path.
        """
        return cls(
            compute_format=MoeFormat.NVFP4,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP,
            nvfp4_fused_forward=nvfp4_fused_forward,
            recompute_fc1=recompute_fc1,
            stochastic_rounding=stochastic_rounding,
            rht_wgrad=rht_wgrad,
            rht_sign_mask=rht_sign_mask,
            gate_up_clamp=gate_up_clamp,
            fc1_ring_slots=fc1_ring_slots,
            fc1_ring_overlap=fc1_ring_overlap,
            input_norm=input_norm,
            fc1_norm=fc1_norm,
            dy_norm=dy_norm,
            dgu_norm=dgu_norm,
            x_wgrad_norm=x_wgrad_norm,
            a_wgrad_norm=a_wgrad_norm,
        )

    @property
    def _activation_format(self) -> MoeFormat:
        return self.operand_format if self.activation_format is None else self.activation_format

    @property
    def _uses_mxfp8_training_kernel(self) -> bool:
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
        if self.fc1_ring_slots and self.compute_format is not MoeFormat.NVFP4:
            raise ValueError("fc1_ring_slots requires compute_format=MoeFormat.NVFP4")
        if self.fc1_ring_slots and not self.nvfp4_fused_forward:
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
            value = getattr(self, name)
            if value is _UNSET_NORM:
                resolved_val = None if self.compute_format is MoeFormat.NVFP4 else 1.0
                object.__setattr__(self, name, resolved_val)
            elif value is None:
                if self.compute_format is not MoeFormat.NVFP4:
                    raise ValueError(f"{name}=None requires compute_format=MoeFormat.NVFP4")
            else:
                object.__setattr__(self, name, positive_fp32(value, name))
        for name in ("input_norm", "fc1_norm"):
            value = getattr(self, name)
            if value is _UNSET_NORM:
                resolved_val = None if self.compute_format is MoeFormat.NVFP4 else 1.0
                object.__setattr__(self, name, resolved_val)
            elif value is None or value == "weights":
                if self.compute_format is not MoeFormat.NVFP4:
                    raise ValueError(f"{name}={value!r} requires compute_format=MoeFormat.NVFP4")
            else:
                object.__setattr__(self, name, positive_fp32(value, name))
        for name in ("operand_format", "output_format", "combine_format"):
            value = getattr(self, name)
            if not isinstance(value, MoeFormat):
                raise TypeError(f"{name} must be a MoeFormat, got {type(value).__name__}")
        if self.activation_format is not None and not isinstance(self.activation_format, MoeFormat):
            raise TypeError("activation_format must be a MoeFormat or None")
        if self.compute_format is MoeFormat.NVFP4:
            if self.operand_format is not MoeFormat.MXFP8:
                raise ValueError(f"operand_format={self.operand_format.name} is not supported with compute_format=MoeFormat.NVFP4")
            if self.activation_format is not None:
                raise ValueError("activation_format is not supported with compute_format=MoeFormat.NVFP4")
        if self._activation_format is not self.operand_format:
            mixed = (
                (MoeFormat.NVFP4, MoeFormat.BF16),
                (MoeFormat.MXFP4, MoeFormat.MXFP8),
                (MoeFormat.MXFP8, MoeFormat.BF16),
                (MoeFormat.MXFP8_E5M2, MoeFormat.BF16),
            )
            if (self.operand_format, self._activation_format) not in mixed:
                raise ValueError(f"unsupported operand_format={self.operand_format.value} with activation_format={self._activation_format.value}")
        for fmt in (MoeFormat.MXFP8_E5M2, MoeFormat.MXFP4):
            if fmt in (self.combine_format, self.output_format):
                raise ValueError(f"{fmt.name} is supported only as an operand_format or activation_format")
        if not isinstance(self.apply_topk_in_fc1, bool):
            raise ValueError("apply_topk_in_fc1 must be a bool")
        if not isinstance(self.fc1_weight_layout, MoeEpFc1WeightLayout):
            raise TypeError("fc1_weight_layout must be a MoeEpFc1WeightLayout, " f"got {type(self.fc1_weight_layout).__name__}")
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

    Enable ``batch_invariant`` for bitwise-matched BF16 output across rollout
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
    validation_mode: Literal["strict", "trusted"] = "strict"
    batch_invariant: bool = False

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
        if self.validation_mode not in ("strict", "trusted"):
            raise ValueError("validation_mode must be 'strict' or 'trusted', " f"got {self.validation_mode!r}")
        if not isinstance(self.batch_invariant, bool):
            raise ValueError("batch_invariant must be a bool")
        model = self.model
        data_path = self.data_path
        if self.batch_invariant and data_path.compute_format is MoeFormat.NVFP4:
            raise ValueError("batch_invariant=True is not supported with compute_format=MoeFormat.NVFP4")
        if not data_path._uses_mxfp8_training_kernel or data_path.operand_format is MoeFormat.MXFP8_E5M2:
            if not self.batch_invariant:
                raise ValueError(
                    f"operand_format={data_path.operand_format.name} with {data_path._activation_format.name} activations requires batch_invariant=True"
                )
            if data_path.combine_format is not MoeFormat.BF16 or data_path.output_format is not MoeFormat.BF16:
                raise ValueError(f"operand_format={data_path.operand_format.name} requires BF16 combine_format and output_format")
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
    """Static exact-P contract plus operation-scoped logical capacities."""

    raw_route_count: int
    physical_recv_pool_rows: int
    training_logical_route_capacity: int
    inference_logical_route_capacity: int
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
    if parallel.physical_recv_pool_rows is None:
        canonical_rows = max(
            _required_padded_rows(
                raw_route_count,
                experts_per_rank=topology.experts_per_rank,
                padding_block=training_padding,
            ),
            _required_padded_rows(
                raw_route_count,
                experts_per_rank=topology.experts_per_rank,
                padding_block=inference_padding,
            ),
        )
        pool_align = max(_PHYSICAL_RECV_POOL_ALIGNMENT, training_padding)
        physical_rows = (canonical_rows + pool_align - 1) // pool_align * pool_align
    else:
        physical_rows = parallel.physical_recv_pool_rows
    if physical_rows > _MAX_KERNEL_ROUTE_INDEX:
        raise ValueError("resolved physical receive pool exceeds the kernel Int32 " f"route-index limit: P={physical_rows}")

    training_logical = _max_safe_logical_route_capacity(
        physical_rows,
        raw_route_count=raw_route_count,
        experts_per_rank=topology.experts_per_rank,
        padding_block=training_padding,
    )
    inference_logical = _max_safe_logical_route_capacity(
        physical_rows,
        raw_route_count=raw_route_count,
        experts_per_rank=topology.experts_per_rank,
        padding_block=inference_padding,
    )
    training_required = _required_padded_rows(
        training_logical,
        experts_per_rank=topology.experts_per_rank,
        padding_block=training_padding,
    )
    inference_required = _required_padded_rows(
        inference_logical,
        experts_per_rank=topology.experts_per_rank,
        padding_block=inference_padding,
    )

    if config.training_backward_tuning._effective_input_dedup_mode == "rank":
        required_for_all_routes = _required_padded_rows(
            raw_route_count,
            experts_per_rank=topology.experts_per_rank,
            padding_block=training_padding,
        )
        if physical_rows < required_for_all_routes:
            raise ValueError(
                "training backward rank input deduplication requires "
                "physical_recv_pool_rows >= the padded full-topology "
                f"capacity ({required_for_all_routes}), got {physical_rows}"
            )
        training_logical = raw_route_count
        training_required = required_for_all_routes

    training_sf_required = _required_padded_rows(
        training_logical,
        experts_per_rank=topology.experts_per_rank,
        padding_block=_PHYSICAL_RECV_POOL_ALIGNMENT,
    )
    inference_sf_required = _required_padded_rows(
        inference_logical,
        experts_per_rank=topology.experts_per_rank,
        padding_block=parallel.sf_padding_size,
    )
    training_sf_rows = max(physical_rows, training_sf_required)
    inference_sf_rows = max(physical_rows, inference_sf_required)
    if max(training_sf_rows, inference_sf_rows) > _MAX_KERNEL_ROUTE_INDEX:
        raise ValueError(
            "resolved scale-factor row capacity exceeds the kernel Int32 " "route-index limit: " f"training={training_sf_rows}, inference={inference_sf_rows}"
        )
    return _ResolvedMoeEpReceiveCapacity(
        raw_route_count=raw_route_count,
        physical_recv_pool_rows=physical_rows,
        training_logical_route_capacity=training_logical,
        inference_logical_route_capacity=inference_logical,
        training_required_padded_rows=training_required,
        inference_required_padded_rows=inference_required,
        training_sf_pool_rows=training_sf_rows,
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
