# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python API surface for fused SwiGLU MoE with expert parallelism.

The public API performs contract validation and dispatches through a private,
lazy backend seam. Device-runtime implementation details remain outside this
module.
"""

from __future__ import annotations

import contextlib
import threading
import warnings
import weakref
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import torch
import torch.distributed as dist

from ._config import (
    MoeEpConfig,
    MoeEpFc1WeightLayout,
    ResolvedMoeEpConfig,
    resolve_moe_ep_config,
)
from ._contracts import (
    _TrainingCollectiveError,
    first_w4a8_launch,
    gather_training_preflight,
    training_collective_device,
    training_peer_preparation,
    training_preflight,
    validate_training_device,
)
from ._tuning import (
    MoeEpAutotuneCandidateResult,
    MoeEpAutotuneResult,
    MoeEpTuningConfig,
)
from ._types import (
    BlockScaledTensor,
    MoeEpBackwardWeightStaging,
    MoeEpBackwardWeights,
    MoeEpForwardWeightStaging,
    MoeEpForwardWeights,
    MoeEpNativeBackwardWeights,
    MoeEpNativeDiscreteBackwardWeights,
    MoeEpNativeDiscreteForwardWeights,
    MoeEpNativeDiscreteWeight,
    MoeEpNativeForwardWeights,
    MoeEpNativeWeightStorageMode,
    MoeEpNvfp4BackwardWeights,
    MoeEpNvfp4ForwardWeights,
    MoeEpNvfp4FusedForwardWeights,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingDiscreteWgradOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOperands,
    MoeEpTrainingWgradOutputs,
    MoeEpW4A8Weights,
    MoeEpTrainingSavedState,
    MoeEpWgradLayout,
    MoeFormat,
    MoeTensor,
)
from ._validation import (
    shared_activation_scale_spec,
    validate_backward_source_weights,
    validate_forward,
    validate_forward_source_weights,
    validate_native_backward_weights,
    validate_native_discrete_backward_weights,
    validate_native_discrete_forward_weights,
    validate_native_forward_weights,
    validate_shared_activation_scale,
    validate_training_backward_outputs,
    validate_training_discrete_wgrad_outputs,
    validate_training_forward_outputs,
    validate_training_forward_state,
    validate_training_input,
    validate_training_non_aliasing,
    validate_training_wgrad_operands,
    validate_training_wgrad_outputs,
)

if TYPE_CHECKING:
    from ._backend import MoeEpBackend


@dataclass(frozen=True)
class _MoeEpExecutionState:
    resolved_config: ResolvedMoeEpConfig
    backend: "MoeEpBackend | None"

    def __post_init__(self) -> None:
        if self.backend is None:
            return
        if self.backend.resolved_config is not self.resolved_config:
            raise ValueError("backend must own the exact resolved config generation")
        if self.backend.device.type != "cuda" or self.backend.device.index is None:
            raise ValueError("backend must expose a CUDA device with a concrete ordinal")


def _validate_training_assert_capability(
    config: ResolvedMoeEpConfig,
) -> None:
    """Fail before allocation when graph error-mode primitives are unavailable."""

    parallel = config.public_config.parallel
    if parallel.drop_on_overflow and config.public_config.validation_mode != "async":
        return
    if not callable(getattr(torch, "_assert_async", None)):
        raise RuntimeError("drop_on_overflow=False or validation_mode='async' training requires callable " "torch._assert_async before CUDA Graph capture")


def _resolve_training_device(
    device: torch.device | str | int | None,
) -> torch.device:
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("prepare_training requires an available CUDA device")
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, bool):
        raise TypeError("device must be a CUDA device, ordinal, or None")
    if isinstance(device, int):
        resolved = torch.device("cuda", device)
    else:
        resolved = torch.device(device)
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
    if resolved.type != "cuda":
        raise ValueError(f"training device must be CUDA, got {resolved}")
    if resolved.index is None or resolved.index < 0 or resolved.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {resolved} is not available")
    return resolved


def _training_tuning_key(tuning: MoeEpTuningConfig) -> MoeEpTuningConfig:
    mode = tuning._effective_input_dedup_mode
    profile = tuning._kernel_dgrad_optimization
    if tuning.input_dedup_mode == mode and tuning.dgrad_optimization == profile:
        return tuning
    return replace(tuning, input_dedup_mode=mode, dgrad_optimization=profile)


def _training_prepare_signature(resolved: ResolvedMoeEpConfig) -> tuple[object, ...]:
    """Rank-independent request facts needed before preparing either kernel."""
    config = resolved.public_config
    parallel = config.parallel
    return (
        config.model,
        config.data_path,
        config.batch_invariant,
        config.validation_mode,
        config.training_weight_storage_mode,
        _training_tuning_key(config.training_forward_tuning),
        _training_tuning_key(config.training_backward_tuning),
        resolved.receive_capacity,
        resolved.topology.ep_global_ranks,
        parallel.max_tokens_per_rank,
        parallel.drop_on_overflow,
        parallel.token_padding_size,
        parallel.sf_padding_size,
        parallel.training_symmetric_backend,
    )


def _named_moe_tensors(
    name: str,
    value: MoeTensor,
) -> dict[str, torch.Tensor]:
    if isinstance(value, BlockScaledTensor):
        return {
            f"{name}.data": value.data,
            f"{name}.scale": value.scale,
        }
    return {name: value}


def pack_forward_weights(
    weights: MoeEpForwardWeights,
    *,
    out: MoeEpForwardWeightStaging,
) -> MoeEpNativeForwardWeights:
    """Pack axis-1 MXFP8 or MXFP4 weights into caller-owned native storage.

    Supply contiguous FC1 (E, H, 2I) and FC2 (E, I, H) sources on one device.
    The returned weights borrow the disjoint, 16-byte aligned buffers in out.
    FC1 changes from gate-then-up order to interleaved 32-channel strips.
    """

    from ._megamoe_backend.mxfp8._training_weights import materialize_forward

    return materialize_forward(
        weights,
        out=out,
        fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
    )


def pack_backward_weights(
    weights: MoeEpBackwardWeights,
    *,
    out: MoeEpBackwardWeightStaging,
) -> MoeEpNativeBackwardWeights:
    """Pack separately quantized W2 (E, H, I) and W1 (E, 2I, H) transposes.

    Use contiguous axis-1 MXFP8 or MXFP4 sources on one device. The returned
    weights borrow the disjoint, 16-byte aligned buffers in out.
    """

    from ._megamoe_backend.mxfp8._training_weights import materialize_backward

    return materialize_backward(
        weights,
        out=out,
        fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
    )


class MoeEp:
    """Fused SwiGLU MoE operator with contiguous expert parallel sharding.

    Global expert ``e`` belongs to group-relative EP rank
    ``e // experts_per_rank``.  The constructor captures static configuration;
    calling the instance accepts runtime tensors for this rank.

    Construction is config-only: pass one frozen :class:`MoeEpConfig`.
    Nested model, parallel, data-path, and phase-specific tuning values are
    exposed through read-only properties. There is no scalar-kwargs
    constructor or post-construction general reconfiguration surface.

    For matching MXFP8 activations and weights, the backend stages plain
    BF16/FP32 operands to the selected MXFP8 format. Prequantized
    ``BlockScaledTensor`` operands must use that same format. The default
    is E4M3. Select E5M2 with
    ``MoeEpDataPathConfig(operand_format=MoeFormat.MXFP8_E5M2)`` and
    ``batch_invariant=True``. Both use one E8M0 scale per 32 values. Final
    output is BF16. ``combine_format`` may be BF16 or MXFP8; forward MXFP8
    combine quantizes each FP32 route accumulator directly before top-k
    reduction. Matching MXFP8 operands require ``apply_topk_in_fc1=True``.
    FP4 weights and mixed activation and weight formats support batch-invariant
    inference only. Set ``activation_format`` to select a different activation
    format from the weights' ``operand_format``. SM100-family NVFP4 MegaMoE
    training is enabled via ``compute_format=MoeFormat.NVFP4``.

    Set ``MoeEpConfig.batch_invariant=True`` on both rollout and training
    instances to obtain bitwise-identical output for the same token,
    ordered routes, routing weights and expert weights across batch sizes.
    SM100, SM103 and SM107 support matching MXFP8 or BF16 forward calls
    with BF16 combine and a full receive pool. Select
    ``operand_format=MoeFormat.BF16`` for plain BF16 activations and weights.
    For a single BF16 FC1 projection, select a pointwise ``act_func`` in
    ``MoeEpDataPathConfig``. Set ``output_format=MoeFormat.FP32`` to keep
    the final sum in FP32. Both instances must use the same data path.

    ``__call__`` is the inference-only forward surface. Training uses
    :meth:`prepare_training` and :meth:`training_forward`. Matching MXFP8
    activation and weight formats also support :meth:`training_backward`.
    Caller-owned output bundles carry all explicit cross-phase state.

    The backend is created lazily on the first supported forward call. Valid
    combinations outside the current backend capability matrix fail explicitly
    instead of returning uninitialized storage. Once created, a backend and its
    workspaces are bound to that call's device; use a separate ``MoeEp``
    instance for another device.

    ``validation_mode="strict"`` validates expert IDs before eager execution.
    ``validation_mode="async"`` checks IDs on device, including graph replay.
    Invalid CUDA IDs cause a fatal device assertion.
    ``validation_mode="trusted"`` skips only that value-range check; callers
    must guarantee that every routing ID belongs to ``[0, num_experts)``.
    Negative IDs and dropped-route sentinels are not supported. Only
    "async" repeats the check on graph replay. Structural tensor, workspace,
    aliasing, and overflow checks remain enabled in all modes.

    ``physical_recv_pool_rows`` is the exact number of physical padded
    receive-pool rows. An explicit value ``P`` must satisfy ``P % 128 == 0``.
    Only complete token padding blocks are usable. Overflow depends on the
    actual padded rows per destination. ``None`` selects a static canonical
    pool that covers both inference and training padding policies.
    BF16, FP4 and mixed-format calls require this automatic pool.
    """

    def __init__(self, config: MoeEpConfig) -> None:
        self._lifecycle_lock = threading.RLock()
        resolved = resolve_moe_ep_config(config)
        self._execution_state = _MoeEpExecutionState(
            resolved_config=resolved,
            backend=None,
        )
        self._validated_topk = None
        self._training_state = None
        self._inline_operands = None
        self._cold_roles: set[str] = set()
        self._training_requirements: (
            Mapping[
                str,
                tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int],
            ]
            | None
        ) = None
        self._validated_discrete_pointer_tables: dict[
            int,
            tuple[weakref.ReferenceType[torch.Tensor], int, int],
        ] = {}
        self._failed_training_backend = None
        self._poisoned = False
        self._closed = False

    @property
    def config(self) -> MoeEpConfig:
        return self._execution_state.resolved_config.public_config

    @property
    def num_experts(self) -> int:
        return self.config.model.num_experts

    @property
    def hidden_size(self) -> int:
        return self.config.model.hidden_size

    @property
    def intermediate_size(self) -> int:
        return self.config.model.intermediate_size

    @property
    def top_k(self) -> int:
        return self.config.model.top_k

    @property
    def ep_group(self) -> dist.ProcessGroup | None:
        return self.config.parallel.ep_group

    @property
    def ep_size(self) -> int:
        return self._execution_state.resolved_config.topology.ep_size

    @property
    def ep_rank(self) -> int:
        return self._execution_state.resolved_config.topology.ep_rank

    @property
    def ep_global_ranks(self) -> tuple[int, ...]:
        return self._execution_state.resolved_config.topology.ep_global_ranks

    @property
    def experts_per_rank(self) -> int:
        return self._execution_state.resolved_config.topology.experts_per_rank

    @property
    def max_tokens_per_rank(self) -> int | None:
        return self.config.parallel.max_tokens_per_rank

    @property
    def training_route_capacity(self) -> int:
        """Routes guaranteed to fit per receiving rank after per-expert padding.

        MXFP8 and W4A8 use 128-row blocks. NVFP4 uses 256-row blocks
        and requires full routing capacity at preparation.
        """
        return self._execution_state.resolved_config.receive_capacity.training_logical_route_capacity

    @property
    def physical_recv_pool_rows(self) -> int:
        return self._execution_state.resolved_config.receive_capacity.physical_recv_pool_rows

    @property
    def drop_on_overflow(self) -> bool:
        return self.config.parallel.drop_on_overflow

    @property
    def token_padding_size(self) -> int:
        return self.config.parallel.token_padding_size

    @property
    def sf_padding_size(self) -> int:
        return self.config.parallel.sf_padding_size

    @property
    def output_format(self) -> MoeFormat:
        return self.config.data_path.output_format

    @property
    def combine_format(self) -> MoeFormat:
        return self.config.data_path.combine_format

    @property
    def compute_format(self) -> MoeFormat:
        return self.config.data_path.compute_format

    @property
    def apply_topk_in_fc1(self) -> bool:
        return self.config.data_path.apply_topk_in_fc1

    @property
    def fc1_weight_layout(self) -> MoeEpFc1WeightLayout:
        return self.config.data_path.fc1_weight_layout

    @property
    def gate_up_clamp(self) -> float | None:
        return self.config.data_path.gate_up_clamp

    @property
    def inference_tuning(self) -> MoeEpTuningConfig:
        return self.config.inference_tuning

    @property
    def training_forward_tuning(self) -> MoeEpTuningConfig:
        return self.config.training_forward_tuning

    @property
    def training_backward_tuning(self) -> MoeEpTuningConfig:
        return self.config.training_backward_tuning

    @property
    def training_weight_storage_mode(self) -> MoeEpNativeWeightStorageMode:
        return self.config.training_weight_storage_mode

    @property
    def batch_invariant(self) -> bool:
        return self.config.batch_invariant

    @property
    def validation_mode(self) -> Literal["strict", "trusted", "async"]:
        """Return the immutable expert-ID validation policy."""

        return self.config.validation_mode

    @staticmethod
    def _tensor_version(tensor: torch.Tensor) -> int | None:
        if not isinstance(tensor, torch.Tensor):
            return None
        try:
            return tensor._version
        except RuntimeError:
            return None

    @staticmethod
    def _routing_key(ids: torch.Tensor) -> tuple | None:
        version = MoeEp._tensor_version(ids)
        if version is None or ids.layout != torch.strided:
            return None
        # Storage and view changes can preserve both object identity and version.
        return version, ids.data_ptr(), ids.shape, ids.stride(), ids.dtype, ids.device, ids.is_neg()

    @staticmethod
    def _discrete_pointer_tables(
        weights: MoeEpNativeDiscreteForwardWeights | MoeEpNativeDiscreteBackwardWeights | MoeEpTrainingDiscreteWgradOutputs,
    ) -> tuple[torch.Tensor, ...]:
        if isinstance(weights, MoeEpTrainingDiscreteWgradOutputs):
            return (weights.fc1_ptrs, weights.fc2_ptrs)
        if isinstance(weights, MoeEpNativeDiscreteForwardWeights):
            pair = (weights.fc1, weights.fc2)
        elif isinstance(weights, MoeEpNativeDiscreteBackwardWeights):
            pair = (weights.w2_transpose, weights.w1_transpose)
        else:
            raise TypeError("discrete weights must be a forward or backward discrete bundle")
        return tuple(tensor for weight in pair for tensor in (weight.payload_ptrs, weight.scale_ptrs))

    def _validate_discrete_pointer_lifetime(
        self,
        weights: MoeEpNativeDiscreteForwardWeights | MoeEpNativeDiscreteBackwardWeights | MoeEpTrainingDiscreteWgradOutputs,
        *,
        validate,
        device: torch.device,
    ) -> None:
        tables = self._discrete_pointer_tables(weights)
        with torch.cuda.device(device):
            capturing = torch.cuda.is_current_stream_capturing()
        self._validated_discrete_pointer_tables = {
            identity: record for identity, record in self._validated_discrete_pointer_tables.items() if record[0]() is not None
        }

        def is_validated(table: torch.Tensor) -> bool:
            version = self._tensor_version(table)
            if version is None:
                return False
            record = self._validated_discrete_pointer_tables.get(id(table))
            return record is not None and record[0]() is table and record[1] == int(table.data_ptr()) and record[2] == version

        if self.validation_mode != "trusted" and capturing:
            versionless = tuple(index for index, table in enumerate(tables) if self._tensor_version(table) is None)
            if versionless:
                raise RuntimeError(
                    "strict CUDA Graph capture requires discrete pointer tables "
                    "with PyTorch version counters; inference-mode tables are "
                    f"unsupported (table indices {versionless})"
                )
            missing = tuple(index for index, table in enumerate(tables) if not is_validated(table))
            if missing:
                raise RuntimeError("discrete pointer tables must pass one strict eager validation " "before CUDA Graph capture")
        validate_pointees = self.validation_mode != "trusted" and not capturing and any(not is_validated(table) for table in tables)
        validate(
            self._execution_state.resolved_config,
            weights,
            device=device,
            validate_pointees=validate_pointees,
        )
        if self.validation_mode != "trusted" and not capturing:
            for table in tables:
                version = self._tensor_version(table)
                if version is not None:
                    self._validated_discrete_pointer_tables[id(table)] = (
                        weakref.ref(table),
                        int(table.data_ptr()),
                        version,
                    )

    @staticmethod
    def _native_weight_tensors(
        weights: MoeEpNativeForwardWeights | MoeEpNativeBackwardWeights | MoeEpNativeDiscreteForwardWeights | MoeEpNativeDiscreteBackwardWeights,
    ) -> dict[str, torch.Tensor]:
        if isinstance(weights, MoeEpNativeForwardWeights):
            return {
                "weights.fc1.payload": weights.fc1.payload,
                "weights.fc1.scale": weights.fc1.scale,
                "weights.fc2.payload": weights.fc2.payload,
                "weights.fc2.scale": weights.fc2.scale,
            }
        if isinstance(weights, MoeEpNativeBackwardWeights):
            return {
                "weights.w2_transpose.payload": weights.w2_transpose.payload,
                "weights.w2_transpose.scale": weights.w2_transpose.scale,
                "weights.w1_transpose.payload": weights.w1_transpose.payload,
                "weights.w1_transpose.scale": weights.w1_transpose.scale,
            }
        if isinstance(weights, MoeEpNativeDiscreteForwardWeights):
            return {
                "weights.fc1.payload_ptrs": weights.fc1.payload_ptrs,
                "weights.fc1.scale_ptrs": weights.fc1.scale_ptrs,
                "weights.fc2.payload_ptrs": weights.fc2.payload_ptrs,
                "weights.fc2.scale_ptrs": weights.fc2.scale_ptrs,
            }
        if isinstance(weights, MoeEpNativeDiscreteBackwardWeights):
            return {
                "weights.w2_transpose.payload_ptrs": weights.w2_transpose.payload_ptrs,
                "weights.w2_transpose.scale_ptrs": weights.w2_transpose.scale_ptrs,
                "weights.w1_transpose.payload_ptrs": weights.w1_transpose.payload_ptrs,
                "weights.w1_transpose.scale_ptrs": weights.w1_transpose.scale_ptrs,
            }
        raise TypeError(f"unsupported native weight bundle {type(weights).__name__}")

    def _get_backend(self, request):
        """Validate the request and return a backend for the caller to publish."""

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("MoeEp is closed")
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            from . import _backend

            state = self._execution_state
            resolved = state.resolved_config
            backend = state.backend
            if backend is not None and request.device != backend.device:
                raise ValueError(f"MoeEp backend is bound to {backend.device}; " f"create a separate MoeEp instance for {request.device}")

            _backend.validate_config(resolved)
            _backend.validate_request(resolved, request)

            if backend is None:
                backend = _backend.create_backend(
                    resolved,
                    request.device,
                )
            return backend

    def __call__(
        self,
        activation: MoeTensor,
        fc1_weight: MoeTensor,
        fc2_weight: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> MoeTensor:
        """Validate and dispatch one fused MoE+EP forward call.

        Expected logical shapes are ``activation=(T,H)``,
        ``fc1_weight=(E_local,H,2I)``, ``fc2_weight=(E_local,I,H)``, and
        ``topk_idx=topk_weights=(T,K)``. A BF16 pointwise ``act_func`` uses
        ``fc1_weight=(E_local,H,I)`` with no gate projection.

        For training outputs, use :meth:`prepare_training` followed by
        :meth:`training_forward`.
        """

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("MoeEp is closed")
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            resolved = self._execution_state.resolved_config
            preflight = contextlib.nullcontext()
            # Request validation must participate again if a later local pack
            # failed. Only the backend knows when every rank passed staging.
            backend = self._execution_state.backend
            if resolved.topology.ep_size > 1 and (backend is None or not backend.inference_launch_ready):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("MoeEp must be warmed up before CUDA Graph capture")
                preflight = training_preflight(resolved, device=getattr(activation, "device", None), stage="first inference request")
            with preflight:
                if self.config.data_path.compute_format is MoeFormat.NVFP4:
                    raise NotImplementedError(
                        "NVFP4 MoeEp is supported via prepare_training() / training_forward(); inference forward is not supported for NVFP4"
                    )
                strict = self.validation_mode == "strict"
                key = self._routing_key(topk_idx) if strict else None
                cached = self._validated_topk
                validate_expert_ids = self.validation_mode == "async" or (strict and not (cached is not None and cached[0] is topk_idx and cached[1] == key))
                request = validate_forward(
                    resolved,
                    activation,
                    fc1_weight,
                    fc2_weight,
                    topk_idx,
                    topk_weights,
                    validate_expert_ids=validate_expert_ids,
                )
                backend = self._get_backend(request)
            if self._execution_state.backend is None:
                self._execution_state = replace(self._execution_state, backend=backend)
            result = backend.forward(request)
            # Capture can validate metadata without checking routing values.
            if validate_expert_ids:
                stable = request.expert_ids_checked and key is not None and key == self._routing_key(topk_idx)
                self._validated_topk = (topk_idx, key) if stable else None
            return result

    def autotune_inference(
        self,
        activation: MoeTensor,
        fc1_weight: MoeTensor,
        fc2_weight: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        candidates: Sequence[MoeEpTuningConfig],
        warmup_iters: int = 3,
        timed_iters: int = 10,
        max_candidates: int = 32,
    ) -> MoeEpAutotuneResult:
        """Collectively sweep matching MXFP8 inference configurations and apply the winner.

        Candidate compilation, allocation, and warmup are excluded from CUDA
        Event timing. The measured region includes input/weight staging, the
        MegaMoE launch, and the output copy performed by a normal forward.
        """

        from . import _backend
        from ._autotune import (
            benchmark_candidate,
            normalize_candidates,
            raise_preflight_errors,
            select_winner,
            synchronize_candidate,
            verify_candidates_across_ranks,
            verify_state_across_ranks,
        )

        with self._lifecycle_lock:
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            state = self._execution_state
            # Keep the active backend alive until a winner passes final
            # validation. Candidate failure must not invalidate its warmed
            # workspace or any CUDA Graph that still references it.
            group = state.resolved_config.public_config.parallel.ep_group
            entry_error: BaseException | None = None
            normalized: tuple[MoeEpTuningConfig, ...] = ()
            try:
                if self._closed:
                    raise RuntimeError("MoeEp is closed")
                if self._training_state is not None:
                    raise RuntimeError("autotune_inference must be called before " "prepare_training()")
                if self.config.data_path.compute_format is MoeFormat.NVFP4:
                    raise NotImplementedError(
                        "NVFP4 MoeEp is supported via prepare_training() / training_forward(); autotune_inference is not supported for NVFP4"
                    )
                normalized = normalize_candidates(
                    state.resolved_config.public_config.inference_tuning,
                    candidates,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    max_candidates=max_candidates,
                )
            except BaseException as exc:
                entry_error = exc
            with training_collective_device(group, getattr(activation, "device", None)):
                raise_preflight_errors(
                    entry_error,
                    phase="inference entry",
                    group=group,
                )
            verify_candidates_across_ranks(normalized, group)
            # CUDA ordinals are rank-local; device binding is checked against
            # this rank's request during preflight below.
            verify_state_across_ranks(
                (
                    state.backend is not None,
                    self._training_state is not None,
                ),
                group,
            )

            candidate_requests: list[tuple[ResolvedMoeEpConfig, object]] = []
            preflight_error: BaseException | None = None
            try:
                self._require_matching_mxfp8("autotune_inference")
                for index, tuning in enumerate(normalized):
                    try:
                        public_config = replace(
                            state.resolved_config.public_config,
                            inference_tuning=tuning,
                        )
                        config = ResolvedMoeEpConfig(
                            public_config=public_config,
                            topology=state.resolved_config.topology,
                        )
                        request = validate_forward(
                            config,
                            activation,
                            fc1_weight,
                            fc2_weight,
                            topk_idx,
                            topk_weights,
                            validate_expert_ids=self.validation_mode != "trusted",
                        )
                        if request.device.type != "cuda":
                            raise ValueError(f"autotune requires CUDA inputs, got {request.device}")
                        if state.backend is not None and state.backend.device != request.device:
                            raise ValueError("MoeEp backend is bound to " f"{state.backend.device}; cannot autotune on " f"{request.device}")
                        with torch.cuda.device(request.device):
                            if torch.cuda.is_current_stream_capturing():
                                raise RuntimeError("autotune cannot run during CUDA Graph capture")
                        _backend.validate_config(config)
                        _backend.validate_request(config, request)
                        candidate_requests.append((config, request))
                    except BaseException as exc:
                        raise RuntimeError(f"MoeEp autotune candidate {index} {tuning!r} " f"failed during preflight: {exc}") from exc
            except BaseException as exc:
                preflight_error = exc
            raise_preflight_errors(
                preflight_error,
                phase="inference preflight",
                group=group,
            )
            assert candidate_requests
            device = candidate_requests[0][1].device

            results: list[MoeEpAutotuneCandidateResult] = []
            for index, (tuning, candidate) in enumerate(zip(normalized, candidate_requests)):
                candidate_config, request = candidate
                backend = None
                phase = "backend creation"
                try:
                    backend = _backend.create_backend(
                        candidate_config,
                        device,
                    )
                    phase = "compile/prime"
                    with torch.cuda.device(device):
                        output = backend.forward(request)
                        del output
                        phase = "warmup"
                        for _ in range(warmup_iters):
                            output = backend.forward(request)
                            del output
                        phase = "pre-timing synchronize"
                        synchronize_candidate(device, group)
                        phase = "timing"
                        latency_ms, samples_ms = benchmark_candidate(
                            lambda: backend.forward(request),
                            device=device,
                            group=group,
                            timed_iters=timed_iters,
                        )
                        phase = "post-timing synchronize"
                        synchronize_candidate(device, group)
                    results.append(
                        MoeEpAutotuneCandidateResult(
                            tuning=tuning,
                            latency_ms=latency_ms,
                            samples_ms=samples_ms,
                        )
                    )
                    phase = "teardown"
                    backend.close()
                    backend = None
                    if group is not None:
                        dist.barrier(group=group)
                except BaseException as exc:
                    if backend is not None:
                        with contextlib.suppress(Exception):
                            backend.close()
                    raise RuntimeError(f"MoeEp autotune candidate {index} {tuning!r} failed during {phase}: {exc}") from exc

            winner = select_winner(results)
            winner_config, winner_request = candidate_requests[normalized.index(winner.tuning)]
            winner_backend = None
            try:
                winner_backend = _backend.create_backend(
                    winner_config,
                    device,
                )
                with torch.cuda.device(device):
                    output = winner_backend.forward(winner_request)
                    del output
                    synchronize_candidate(device, group)
            except BaseException as exc:
                if winner_backend is not None:
                    with contextlib.suppress(Exception):
                        winner_backend.close()
                raise RuntimeError(f"MoeEp autotune winner {winner.tuning!r} failed final validation: {exc}") from exc

            old_backend = state.backend
            if old_backend is not None:
                try:
                    synchronize_candidate(device, group)
                    old_backend.close()
                    if group is not None:
                        dist.barrier(group=group)
                except BaseException as exc:
                    with contextlib.suppress(Exception):
                        winner_backend.close()
                    self._poisoned = True
                    raise RuntimeError("MoeEp autotune_inference failed during active " f"backend replacement: {exc}") from exc
            self._execution_state = _MoeEpExecutionState(
                resolved_config=winner_config,
                backend=winner_backend,
            )
            self._validated_topk = None
            return MoeEpAutotuneResult(
                mode="inference",
                winner=winner.tuning,
                candidates=tuple(results),
            )

    def _autotune_training_phase(
        self,
        phase_name: Literal["training_forward", "training_backward"],
        activation: MoeTensor,
        grad_output: MoeTensor | None,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        forward_weights: MoeEpNativeForwardWeights | MoeEpNativeDiscreteForwardWeights,
        backward_weights: MoeEpNativeBackwardWeights | MoeEpNativeDiscreteBackwardWeights | None,
        candidates: Sequence[MoeEpTuningConfig],
        warmup_iters: int = 3,
        timed_iters: int = 10,
        max_candidates: int = 32,
    ) -> MoeEpAutotuneResult:
        """Sweep one training phase and atomically apply its winner."""

        from . import _backend
        from ._autotune import (
            allocate_training_outputs,
            benchmark_candidate,
            normalize_candidates,
            raise_preflight_errors,
            select_winner,
            synchronize_candidate,
            verify_candidates_across_ranks,
            verify_state_across_ranks,
        )

        with self._lifecycle_lock:
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            execution_state = self._execution_state
            resolved = execution_state.resolved_config
            weight_storage_mode = resolved.public_config.training_weight_storage_mode
            # Training candidates coexist with the active inference backend;
            # only a successful winner commit retires that backend.
            group = resolved.public_config.parallel.ep_group
            device: torch.device | None = None
            entry_error: BaseException | None = None
            normalized: tuple[MoeEpTuningConfig, ...] = ()
            tuning_key = _training_tuning_key if phase_name == "training_backward" else None
            try:
                if self._closed:
                    raise RuntimeError("MoeEp is closed")
                if self._training_state is not None:
                    raise RuntimeError(f"autotune_{phase_name} must be called before " "prepare_training()")
                if resolved.public_config.data_path.compute_format is MoeFormat.NVFP4:
                    raise NotImplementedError(f"NVFP4 MoeEp does not support autotune_{phase_name}")
                self._require_matching_mxfp8(f"autotune_{phase_name}")
                if phase_name == "training_backward" and (grad_output is None or backward_weights is None):
                    raise TypeError("training backward autotune requires grad_output and " "backward_weights")
                activation_device = torch.device(activation.device)
                if activation_device.type != "cuda":
                    raise ValueError(f"autotune_{phase_name} requires CUDA inputs, got {activation_device}")
                device = activation_device
                validate_training_device(resolved, device)
                baseline_tuning = (
                    resolved.public_config.training_forward_tuning if phase_name == "training_forward" else resolved.public_config.training_backward_tuning
                )
                normalized = normalize_candidates(
                    baseline_tuning,
                    candidates,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    max_candidates=max_candidates,
                    key=tuning_key,
                )
                if phase_name == "training_backward" and any(t.dgrad_optimization == "sm_specialized" for t in (baseline_tuning, *normalized)):
                    raise NotImplementedError("sm_specialized requires manual tuning, including dfc2_role_clusters")
            except BaseException as exc:
                entry_error = exc
            with training_collective_device(group, device):
                raise_preflight_errors(entry_error, phase=f"{phase_name} entry", group=group)
                verify_candidates_across_ranks(tuple(map(tuning_key, normalized)) if tuning_key is not None else normalized, group)
                verify_state_across_ranks(
                    (execution_state.backend is not None, self._training_state is not None, weight_storage_mode.value),
                    group,
                )
            assert device is not None
            preflight_error: BaseException | None = None
            candidate_configs: list[ResolvedMoeEpConfig] = []
            token_count = -1
            try:
                from ._megamoe_backend.mxfp8._training_execute import (
                    launch_training_backward,
                    launch_training_forward,
                )

                if execution_state.backend is not None and execution_state.backend.device != device:
                    raise ValueError("MoeEp backend is bound to " f"{execution_state.backend.device}; cannot autotune " f"on {device}")
                with torch.cuda.device(device):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(f"autotune_{phase_name} cannot run during " "CUDA Graph capture")
                for index, tuning in enumerate(normalized):
                    try:
                        public_config = execution_state.resolved_config.public_config
                        if phase_name == "training_forward":
                            public_config = replace(
                                public_config,
                                training_forward_tuning=tuning,
                            )
                        else:
                            public_config = replace(
                                public_config,
                                training_backward_tuning=tuning,
                            )
                        config = ResolvedMoeEpConfig(
                            public_config=public_config,
                            topology=execution_state.resolved_config.topology,
                        )
                        _validate_training_assert_capability(config)
                        _backend.validate_config(config)
                        _backend.validate_training_config(config)
                        activation_tokens = validate_training_input(
                            config,
                            "activation",
                            activation,
                            topk_idx,
                            topk_weights,
                            device=device,
                            validate_expert_ids=self.validation_mode != "trusted",
                            defer_async_expert_ids=True,
                        )
                        if phase_name == "training_backward":
                            assert grad_output is not None
                            grad_tokens = validate_training_input(
                                config,
                                "grad_output",
                                grad_output,
                                topk_idx,
                                topk_weights,
                                device=device,
                                validate_expert_ids=(self.validation_mode != "trusted"),
                                defer_async_expert_ids=True,
                            )
                            if activation_tokens != grad_tokens:
                                raise ValueError("activation and grad_output must have the " "same token count, got " f"{activation_tokens} and {grad_tokens}")
                        if weight_storage_mode is MoeEpNativeWeightStorageMode.DISCRETE:
                            self._validate_discrete_pointer_lifetime(
                                forward_weights,
                                validate=validate_native_discrete_forward_weights,
                                device=device,
                            )
                            if phase_name == "training_backward":
                                assert backward_weights is not None
                                self._validate_discrete_pointer_lifetime(
                                    backward_weights,
                                    validate=(validate_native_discrete_backward_weights),
                                    device=device,
                                )
                        else:
                            validate_native_forward_weights(
                                config,
                                forward_weights,
                                device=device,
                            )
                            if phase_name == "training_backward":
                                assert backward_weights is not None
                                validate_native_backward_weights(
                                    config,
                                    backward_weights,
                                    device=device,
                                )
                        token_count = activation_tokens
                        candidate_configs.append(config)
                    except BaseException as exc:
                        raise RuntimeError(f"MoeEp autotune_{phase_name} candidate {index} " f"{tuning!r} failed during preflight: {exc}") from exc
            except BaseException as exc:
                preflight_error = exc
            with training_collective_device(group, device):
                raise_preflight_errors(preflight_error, phase=f"{phase_name} preflight", group=group)
            assert candidate_configs and token_count >= 0
            signature = (phase_name, warmup_iters, timed_iters, tuple(map(_training_prepare_signature, candidate_configs)))
            if any(value != signature for value in gather_training_preflight(resolved, signature, device=device, stage=f"{phase_name} candidate config")):
                raise RuntimeError("MoeEp autotune training config and timing options must match on every EP rank")

            results: list[MoeEpAutotuneCandidateResult] = []
            for index, (tuning, config) in enumerate(zip(normalized, candidate_configs)):
                backend = None
                phase = "backend creation"
                try:
                    with training_preflight(config, device=device, stage=f"{phase_name} candidate {index} backend creation"):
                        backend = _backend.create_backend(config, device)
                    phase = "training preparation"
                    with torch.cuda.device(device), contextlib.ExitStack() as local:
                        training_state = backend.prepare_training()
                        local.enter_context(training_preflight(config, device=device, stage="autotune forward preparation"))
                        requirements = training_state.public_requirements()
                        symmetric_buffers = training_state.public_symmetric_buffers()
                        forward_out, backward_out = allocate_training_outputs(
                            requirements,
                            device,
                            symmetric_buffers,
                        )
                        forward_names = (
                            "output",
                            "fc1_preact",
                            "fc1_a",
                            "fc1_sfa",
                            "valid_route_counts",
                            "expert_offsets",
                        )
                        backward_names = (
                            "grad_activation",
                            "dprob",
                            "fc1_b",
                            "fc1_sfb",
                            "fc2_a",
                            "fc2_sfa",
                            "fc2_b",
                            "fc2_sfb",
                        )
                        validate_training_forward_outputs(
                            forward_out,
                            {name: requirements[name] for name in forward_names},
                            device=device,
                        )
                        validate_training_backward_outputs(
                            backward_out,
                            {name: requirements[name] for name in backward_names},
                            device=device,
                        )
                        validate_training_forward_state(
                            fc1_preact=forward_out.fc1_preact,
                            fc1_a=forward_out.fc1_a,
                            fc1_sfa=forward_out.fc1_sfa,
                            valid_route_counts=forward_out.valid_route_counts,
                            expert_offsets=forward_out.expert_offsets,
                            requirements={
                                name: requirements[name]
                                for name in (
                                    "fc1_preact",
                                    "fc1_a",
                                    "fc1_sfa",
                                    "valid_route_counts",
                                    "expert_offsets",
                                )
                            },
                            device=device,
                        )
                        execution = training_state.views(token_count=token_count)

                        # Autotune owns a fresh private workspace that callers cannot alias.
                        def run_forward(cold_start=None):
                            return launch_training_forward(
                                training_state,
                                execution,
                                activation,
                                topk_idx,
                                topk_weights,
                                weights=forward_weights,
                                out=forward_out,
                                caller_tensors=None,
                                cold_start=cold_start,
                            )

                        def run_backward(cold_start=None):
                            assert grad_output is not None
                            assert backward_weights is not None
                            return launch_training_backward(
                                training_state,
                                execution,
                                grad_output,
                                topk_idx,
                                topk_weights,
                                weights=backward_weights,
                                fc1_preact=forward_out.fc1_preact,
                                fc1_a=forward_out.fc1_a,
                                fc1_sfa=forward_out.fc1_sfa,
                                valid_route_counts=forward_out.valid_route_counts,
                                expert_offsets=forward_out.expert_offsets,
                                out=backward_out,
                                caller_tensors=None,
                                cold_start=cold_start,
                            )

                        phase = "compile/prime"
                        # Each prime closes its local checks before accessing peers.
                        # Keep both the saved-state producer and these exchanges out of timing.
                        run_forward(local)
                        timed_call = run_forward
                        if phase_name == "training_backward":
                            local.enter_context(training_preflight(config, device=device, stage="autotune backward preparation"))
                            run_backward(local)
                            timed_call = run_backward
                        phase = "warmup"
                        for _ in range(warmup_iters):
                            timed_call()
                        phase = "pre-timing synchronize"
                        synchronize_candidate(device, group)
                        phase = "timing"
                        latency_ms, samples_ms = benchmark_candidate(
                            timed_call,
                            device=device,
                            group=group,
                            timed_iters=timed_iters,
                        )
                        phase = "post-timing synchronize"
                        synchronize_candidate(device, group)
                    results.append(
                        MoeEpAutotuneCandidateResult(
                            tuning=tuning,
                            latency_ms=latency_ms,
                            samples_ms=samples_ms,
                        )
                    )
                    phase = "teardown"
                    backend.close()
                    backend = None
                    if group is not None:
                        dist.barrier(group=group)
                except BaseException as exc:
                    self._discard_training_backend(backend, exc)
                    raise RuntimeError(f"MoeEp autotune_{phase_name} candidate {index} " f"{tuning!r} failed during {phase}: {exc}") from exc

            winner = select_winner(results)
            winner_config = candidate_configs[normalized.index(winner.tuning)]
            old_backend = execution_state.backend
            if old_backend is not None:
                try:
                    synchronize_candidate(device, group)
                    old_backend.close()
                    if group is not None:
                        dist.barrier(group=group)
                except BaseException as exc:
                    self._poisoned = True
                    raise RuntimeError(f"MoeEp autotune_{phase_name} failed during active " f"backend teardown: {exc}") from exc
            self._execution_state = _MoeEpExecutionState(
                resolved_config=winner_config,
                backend=None,
            )
            self._validated_topk = None
            return MoeEpAutotuneResult(
                mode=phase_name,
                winner=winner.tuning,
                candidates=tuple(results),
            )

    def autotune_training_forward(
        self,
        activation: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        forward_weights: MoeEpNativeForwardWeights | MoeEpNativeDiscreteForwardWeights,
        candidates: Sequence[MoeEpTuningConfig],
        warmup_iters: int = 3,
        timed_iters: int = 10,
        max_candidates: int = 32,
    ) -> MoeEpAutotuneResult:
        """Tune only the training-forward phase and apply its winner."""

        return self._autotune_training_phase(
            "training_forward",
            activation,
            None,
            topk_idx,
            topk_weights,
            forward_weights=forward_weights,
            backward_weights=None,
            candidates=candidates,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            max_candidates=max_candidates,
        )

    def autotune_training_backward(
        self,
        activation: MoeTensor,
        grad_output: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        forward_weights: MoeEpNativeForwardWeights | MoeEpNativeDiscreteForwardWeights,
        backward_weights: MoeEpNativeBackwardWeights | MoeEpNativeDiscreteBackwardWeights,
        candidates: Sequence[MoeEpTuningConfig],
        warmup_iters: int = 3,
        timed_iters: int = 10,
        max_candidates: int = 32,
    ) -> MoeEpAutotuneResult:
        """Tune only training backward and apply its winner."""

        return self._autotune_training_phase(
            "training_backward",
            activation,
            grad_output,
            topk_idx,
            topk_weights,
            forward_weights=forward_weights,
            backward_weights=backward_weights,
            candidates=candidates,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            max_candidates=max_candidates,
        )

    def warmup(
        self,
        activation: MoeTensor,
        fc1_weight: MoeTensor,
        fc2_weight: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        """Prepare a forward plan for CUDA Graph capture.

        This runs one complete eager forward and synchronizes its CUDA device,
        forcing runtime bootstrap, symmetric allocation, weight staging, JIT
        compilation, and the first real kernel launch to finish before capture.

        For expert-parallel execution this method is collective by contract:
        every rank in ``ep_group`` must call it concurrently with valid inputs.
        It intentionally does not issue a process-group barrier; callers should
        align all ranks after warmup and replay captured graphs in lockstep.
        """

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("MoeEp is closed")
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            output = self(
                activation,
                fc1_weight,
                fc2_weight,
                topk_idx,
                topk_weights,
            )
            del output
            device = activation.device
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    def training_shared_activation_scale_spec(self) -> tuple[tuple[int, int], tuple[int, int], torch.dtype, int]:
        """Return shape, stride, dtype and byte alignment for the blocked shared input scales.

        The rank-two tensor describes storage. Pack logical scales in 128x4 tiles
        as documented for Shared Expert forward, including capacity padding.
        """
        with self._lifecycle_lock:
            self._require_training_prepared()
            if not getattr(self._training_state, "shared_enabled", False):
                raise RuntimeError("shared activation scales require prepare_training(enable_shared_expert=True)")
            return shared_activation_scale_spec(self._execution_state.resolved_config)

    def training_symmetric_buffers(
        self,
    ) -> Mapping[str, torch.Tensor]:
        """Return stable instance-owned symmetric input/output buffers.

        BF16 exposes only ``output``. Later training calls on this instance
        may overwrite these buffers.
        """

        with self._lifecycle_lock:
            self._require_training_prepared()
            assert self._training_state is not None
            return self._training_state.public_symmetric_buffers()

    def _require_matching_mxfp8(self, operation: str) -> None:
        if not self.config.data_path._uses_mxfp8_training_kernel:
            raise NotImplementedError(f"{operation} requires matching MXFP8 activation and weight formats")

    @contextlib.contextmanager
    def _guard_training_preparation(self):
        try:
            yield
        except _TrainingCollectiveError:
            # Releasing local resources does not restore a failed process group.
            self._poisoned = True
            raise

    def prepare_training(
        self,
        *,
        device: torch.device | str | int | None = None,
        enable_combine_wgrad: bool = False,
        enable_shared_expert: bool = False,
        enable_inline_wgrad: bool = False,
    ) -> Mapping[
        str,
        tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int],
    ]:
        """Collectively prepare private training runtime and return contracts.

        ``device`` defaults to the current CUDA device. MXFP8 training retains
        no weights. BF16 training caches the latest versioned weight pair
        and its kernel-ready representations for reuse.
        Stable symmetric input and final-output buffers are available through
        :meth:`training_symmetric_buffers` (for ``MoeFormat.NVFP4``, ``output``,
        ``grad_activation``, ``backward_input``, and ``dprob`` are exposed as
        symmetric buffers).

        BF16 supports forward only. Use the default ``GATE_THEN_UP`` layout
        and contiguous weight storage. The returned contracts describe the
        instance's ``output`` and caller-owned ``fc1_preact`` and ``fc1_a``.

        For ``MoeFormat.MXFP8``, set ``enable_combine_wgrad=True`` on every EP rank
        to prepare the fused backward entry on Rubin with E4M3 operands. For
        ``MoeFormat.NVFP4``, ``fc1_weight_layout=GATE_THEN_UP`` is required on an
        SM100-family GPU (``enable_combine_wgrad=True`` raises ``ValueError``),
        supporting both the fused MegaMoE forward path (``nvfp4_fused_forward=True``)
        and the unfused path (``nvfp4_fused_forward=False``); NVFP4 environment
        overrides are validated symmetrically across ranks during preflight. The
        prepared mode is fixed for the lifetime of the training instance.

        Set ``enable_shared_expert=True`` on every EP rank for the shared
        forward mode. It returns forward-only requirements, including the local shared
        output and three caller-owned shared saved tensors. Query the input
        scale layout with :meth:`training_shared_activation_scale_spec`.

        With W4A8, enable_inline_wgrad reserves reusable private operands for
        training_backward_with_wgrad. Only grad_activation and dprob need
        to be supplied in the backward output bundle. The deferred API
        continues to accept explicitly owned operands. For multi-rank W4A8,
        warm up each forward and backward entry point eagerly. Ranks exchange
        validation and staging errors on each attempt until the first peer
        launch for that entry point. Retry rejected calls on all ranks.

        All training work for this instance must execute sequentially on one
        CUDA stream. This contract is documented but not checked at runtime.
        """
        from . import _backend

        with self._lifecycle_lock, self._guard_training_preparation():
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            execution_state = self._execution_state
            resolved = execution_state.resolved_config
            weight_storage_mode = resolved.public_config.training_weight_storage_mode.value
            nvfp4_env_sig = None
            resolved_device = None
            entry_error = None
            try:
                if self._closed:
                    raise RuntimeError("MoeEp is closed")
                if self._training_state is not None:
                    raise RuntimeError("MoeEp training is already prepared")
                if not isinstance(enable_combine_wgrad, bool):
                    raise TypeError("enable_combine_wgrad must be a bool")
                if not isinstance(enable_shared_expert, bool):
                    raise TypeError("enable_shared_expert must be a bool")
                if not isinstance(enable_inline_wgrad, bool):
                    raise TypeError("enable_inline_wgrad must be a bool")
                if enable_inline_wgrad and (
                    enable_combine_wgrad or enable_shared_expert or not self.config.data_path.operand_format._is_w4a8 or weight_storage_mode != "contiguous"
                ):
                    raise ValueError("enable_inline_wgrad requires contiguous W4A8 training without enable_combine_wgrad or enable_shared_expert")
                if enable_shared_expert and enable_combine_wgrad:
                    raise ValueError("enable_shared_expert and enable_combine_wgrad are mutually exclusive")
                is_nvfp4 = resolved.public_config.data_path.compute_format is MoeFormat.NVFP4
                if is_nvfp4:
                    if enable_shared_expert:
                        raise NotImplementedError("Shared Expert requires MXFP8 training")
                    if resolved.public_config.training_backward_tuning.dgrad_optimization == "sm_specialized":
                        raise NotImplementedError("sm_specialized requires Rubin MXFP8 training")
                    if resolved.public_config.training_forward_tuning.shared_expert_token_back_warps is not None:
                        raise ValueError("shared_expert_token_back_warps requires Shared Expert forward")
                    if enable_combine_wgrad:
                        raise ValueError("enable_combine_wgrad is not supported for NVFP4 MegaMoE")
                elif self.config.data_path.operand_format is MoeFormat.BF16:
                    if enable_shared_expert:
                        raise NotImplementedError("Shared Expert requires MXFP8 training")
                    if self.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_THEN_UP:
                        raise ValueError("BF16 prepare_training requires fc1_weight_layout=GATE_THEN_UP")
                    if self.training_weight_storage_mode is not MoeEpNativeWeightStorageMode.CONTIGUOUS:
                        raise NotImplementedError("BF16 prepare_training requires training_weight_storage_mode=CONTIGUOUS")
                    if enable_combine_wgrad:
                        raise NotImplementedError("BF16 supports training forward only and requires enable_combine_wgrad=False")
                else:
                    self._require_matching_mxfp8("prepare_training")
                    if self.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32:
                        raise ValueError("prepare_training requires fc1_weight_layout=GATE_UP_INTERLEAVED_32")
                resolved_device = _resolve_training_device(device)
                validate_training_device(resolved, resolved_device)
                if is_nvfp4:
                    from ._nvfp4_compat import (
                        env_preflight_signature,
                        parse_fused_forward_env_overrides,
                        require_nvfp4_cutedsl,
                        resolve_default_ring_slots,
                    )

                    require_nvfp4_cutedsl("Blackwell NVFP4 MoE training", resolved_device)
                    nvfp4_env = (
                        parse_fused_forward_env_overrides(
                            default_gather_clusters=None,
                            default_ring_slots=resolve_default_ring_slots(resolved.public_config.data_path),
                            ring_overlap=resolved.public_config.data_path.fc1_ring_overlap,
                        )
                        if resolved.public_config.data_path.nvfp4_fused_forward
                        else None
                    )
                    nvfp4_env_sig = env_preflight_signature(nvfp4_env)
            except BaseException as exc:
                entry_error = exc
            mode = (weight_storage_mode, enable_combine_wgrad, enable_shared_expert, enable_inline_wgrad)
            modes = gather_training_preflight(resolved, mode, device=resolved_device, stage="prepare_training entry", error=entry_error)
            if any(value[0] != weight_storage_mode for value in modes):
                raise RuntimeError("MoeEpConfig.training_weight_storage_mode must match " "on every expert-parallel rank; modes by rank: " f"{modes}")
            if any(value[1] != enable_combine_wgrad for value in modes):
                raise RuntimeError("enable_combine_wgrad must match on every expert-parallel rank")
            if any(value[2] != enable_shared_expert for value in modes):
                raise RuntimeError("enable_shared_expert must match on every expert-parallel rank")
            if any(value[3] != enable_inline_wgrad for value in modes):
                raise RuntimeError("enable_inline_wgrad must match on every expert-parallel rank")
            assert resolved_device is not None
            signature = (_training_prepare_signature(resolved), nvfp4_env_sig)
            if any(value != signature for value in gather_training_preflight(resolved, signature, device=resolved_device, stage="prepare_training config")):
                raise RuntimeError("MoeEp prepare_training config must match on every expert-parallel rank")

            if resolved.public_config.data_path.compute_format is MoeFormat.NVFP4:
                training_state = None
                try:
                    with training_peer_preparation(resolved, resolved_device) as peers, torch.cuda.device(resolved_device):
                        from ._nvfp4_training import Nvfp4Training

                        training_state = Nvfp4Training(resolved, resolved_device, peers=peers)
                        requirements = training_state.public_requirements()
                except BaseException as exc:
                    if training_state is not None:
                        try:
                            training_state.close()
                        except Exception as cleanup:
                            self._poisoned = True
                            _backend._note_cleanup_error(exc, cleanup)
                    raise
                self._training_state = training_state
                self._training_requirements = requirements
                return requirements

            backend = execution_state.backend
            next_execution_state = execution_state
            training_state = None
            try:
                with training_preflight(resolved, device=resolved_device, stage="prepare_training backend creation"):
                    _validate_training_assert_capability(resolved)
                    _backend.validate_config(resolved)
                    _backend.validate_training_config(resolved)
                    if backend is None:
                        backend = _backend.create_backend(resolved, resolved_device)
                        next_execution_state = replace(execution_state, backend=backend)
                    elif resolved_device != backend.device:
                        raise ValueError(f"MoeEp backend is bound to {backend.device}; got {resolved_device}")
                assert backend is not None
                with torch.cuda.device(resolved_device):
                    if enable_shared_expert:
                        training_state = backend.prepare_training(enable_shared_expert=True)
                    elif enable_combine_wgrad:
                        training_state = backend.prepare_training(enable_combine_wgrad=True)
                    else:
                        training_state = backend.prepare_training()
                requirements = training_state.public_requirements()
                if enable_inline_wgrad:
                    with training_preflight(resolved, device=resolved_device, stage="inline WGrad operands"):
                        if training_state.wgrad_prepared is None:
                            raise RuntimeError(training_state.wgrad_unavailable_reason)
                        self._inline_operands = {
                            name: torch.empty_strided(shape, stride, dtype=dtype, device=resolved_device)
                            for name in ("fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb")
                            for shape, stride, dtype, _ in (requirements[name],)
                        }
            except BaseException as exc:
                self._inline_operands = None
                if backend is execution_state.backend and training_state is not None:
                    reset_training = getattr(backend, "reset_training_state", None)
                    if reset_training is not None:
                        with contextlib.suppress(Exception):
                            reset_training()
                self._discard_training_backend(backend, exc)
                raise
            self._execution_state = next_execution_state
            self._training_state = training_state
            self._training_requirements = requirements
            if self.config.data_path.operand_format._is_w4a8 and self.ep_size > 1:
                self._cold_roles.update(("forward", "backward", "inline backward"))
            return requirements

    def _discard_training_backend(self, backend, primary: BaseException) -> None:
        """Keep a close-only owner for failed initialization, even for temporary candidates."""
        from ._backend import _note_cleanup_error

        if backend is None:
            return
        if getattr(backend, "_failed_training_state", None) is None:
            if backend is self._execution_state.backend:
                return
            try:
                backend.close()
                return
            except Exception as exc:
                _note_cleanup_error(primary, exc)
        self._failed_training_backend = backend
        self._poisoned = True

    def _w4a8_plan_state(self, device):
        """Use the same backend geometry before and after allocation."""
        if self._training_state is not None:
            if device != self._training_state.device:
                raise ValueError("memory plan must use the prepared device")
            return self._training_state
        from . import _backend

        resolved = self._execution_state.resolved_config
        validate_training_device(resolved, device)
        _backend.validate_config(resolved)
        _backend.validate_training_config(resolved)
        return _backend.create_backend(resolved, device).plan_training()

    def _w4a8_executor(self, *, recompute, windowed, recycle_wgrad=False, wgrad_ring_slots=1):
        from ._w4a8_windows import TrainingPlan

        self._require_training_prepared()
        if self._training_state.wgrad_prepared is None:
            raise RuntimeError(self._training_state.wgrad_unavailable_reason)
        return TrainingPlan(
            self._training_state,
            self.training_symmetric_buffers(),
            recycle_wgrad=recycle_wgrad,
            wgrad_ring_slots=wgrad_ring_slots,
            recompute=recompute,
            windowed=windowed,
        )

    def _require_training_prepared(self) -> None:
        if self._closed:
            raise RuntimeError("MoeEp is closed")
        if self._poisoned:
            raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
        if self._training_state is None or self._training_requirements is None:
            raise RuntimeError("prepare_training() must be called first")

    def _training_requirement_subset(
        self,
        names: tuple[str, ...],
    ) -> dict[str, tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int]]:
        assert self._training_requirements is not None
        return {name: self._training_requirements[name] for name in names}

    def quantize_weights(
        self,
        fc1: torch.Tensor,
        fc2: torch.Tensor,
        *,
        fc1_layout: MoeEpFc1WeightLayout = MoeEpFc1WeightLayout.GATE_THEN_UP,
        out: MoeEpW4A8Weights | None = None,
    ) -> MoeEpW4A8Weights:
        """Quantize (E, 2I, H) and (E, H, I) masters into both native orientations.

        Use contiguous, 16-byte aligned BF16 or FP32 masters of the same dtype
        on one Blackwell CUDA device. H and I must be multiples of 128.
        fc1_layout describes the source. Native FC1 uses interleaved 32-channel
        strips. Supply disjoint out buffers to refresh both orientations in
        place. Warm up the dtype and layout before capture and reuse out.
        """
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("MoeEp is closed")
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after an autotune runtime failure")
            from ._megamoe_backend.mxfp8._w4a8_quantize import quantize_weights

            return quantize_weights(self._execution_state.resolved_config, fc1, fc2, fc1_layout=fc1_layout, out=out)

    def pack_forward_weights(
        self,
        weights: MoeEpForwardWeights,
        *,
        out: MoeEpForwardWeightStaging,
    ) -> MoeEpNativeForwardWeights:
        """Materialize MXFP8 or MXFP4 (W4A8) source weights into caller-owned native storage."""

        self._require_matching_mxfp8("pack_forward_weights")
        resolved = self._execution_state.resolved_config
        validate_forward_source_weights(resolved, weights)
        from ._megamoe_backend.mxfp8._training_weights import materialize_forward

        return materialize_forward(
            weights,
            out=out,
            fc1_weight_layout=resolved.public_config.data_path.fc1_weight_layout,
        )

    def pack_backward_weights(
        self,
        weights: MoeEpBackwardWeights,
        *,
        out: MoeEpBackwardWeightStaging,
    ) -> MoeEpNativeBackwardWeights:
        """Materialize MXFP8 or MXFP4 (W4A8) source transpose weights into caller-owned storage."""

        self._require_matching_mxfp8("pack_backward_weights")
        resolved = self._execution_state.resolved_config
        validate_backward_source_weights(resolved, weights)
        from ._megamoe_backend.mxfp8._training_weights import materialize_backward

        return materialize_backward(
            weights,
            out=out,
            fc1_weight_layout=resolved.public_config.data_path.fc1_weight_layout,
        )

    def training_forward(
        self,
        activation: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        weights: MoeEpForwardWeights | MoeEpNativeForwardWeights | MoeEpNativeDiscreteForwardWeights | MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights,
        out: MoeEpTrainingForwardOutputs,
        shared_weights: MoeEpNativeForwardWeights | None = None,
        shared_activation_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run forward sequentially on this instance's training CUDA stream.

        For BF16, pass the same plain tensors as in :meth:`__call__`, wrapping
        the FC1 and FC2 weights in ``MoeEpForwardWeights``.
        Use ``training_symmetric_buffers()["output"]`` as ``out.output``.
        Supply ``out.fc1_preact`` for raw FC1 values before any clamp and
        ``out.fc1_a`` for routed activations. Leave the remaining fields unset. Run once
        eagerly with the same versioned weights before CUDA Graph capture.
        Keep those weights unchanged for replay.

        MXFP8 and W4A8 require kernel-native weights and the full forward
        output bundle returned by the training buffer contract. Keep the
        state tensors alive and unchanged until backward consumes them.

        Return the active routed BF16 rows. Shared forward also writes
        unweighted local rows to ``out.shared_output``. Supply one expert in
        ``shared_weights`` and blocked E8M0 ``shared_activation_scale`` matching
        the quantized activation on every call, including graph replay.

        For ``MoeFormat.NVFP4``, ``activation`` must be a BF16 CUDA tensor ``(T, H)``,
        ``weights`` must be :class:`MoeEpNvfp4FusedForwardWeights` or logical
        :class:`MoeEpNvfp4ForwardWeights`, and ``out`` must supply all buffers listed by
        :meth:`prepare_training` (with ``fc1_preact``, ``saved_a``, and ``saved_sfa``
        set to ``None`` when ``recompute_fc1=True``). Returns ``out.output[:T]``.
        """

        with self._lifecycle_lock:
            self._require_training_prepared()
            assert self._training_state is not None
            assert self._training_requirements is not None
            if self.config.data_path.compute_format is MoeFormat.NVFP4:
                if shared_weights is not None or shared_activation_scale is not None:
                    raise ValueError("shared inputs require enable_shared_expert=True")
                with torch.cuda.device(self._training_state.device):
                    return self._training_state.forward(activation, topk_idx, topk_weights, weights, out)
            execution_state = self._execution_state
            assert execution_state.backend is not None
            device = execution_state.backend.device
            if self.config.data_path.operand_format is MoeFormat.BF16:
                preflight = contextlib.nullcontext()
                if not self._training_state.ep_launch_ready:
                    with torch.cuda.device(device):
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError("MoeEp must be warmed up before CUDA Graph capture")
                    preflight = training_preflight(execution_state.resolved_config, device=device, stage="first BF16 training request")
                with preflight:
                    if shared_weights is not None or shared_activation_scale is not None:
                        raise ValueError("shared inputs require enable_shared_expert=True")
                    if not isinstance(weights, MoeEpForwardWeights):
                        raise TypeError("BF16 training weights must be a MoeEpForwardWeights")
                    request = validate_forward(
                        execution_state.resolved_config,
                        activation,
                        weights.fc1,
                        weights.fc2,
                        topk_idx,
                        topk_weights,
                        validate_expert_ids=self.validation_mode != "trusted",
                    )
                    self._get_backend(request)
                    validate_training_forward_outputs(out, self._training_requirements, device=device)
                    for name in ("fc1_sfa", "valid_route_counts", "expert_offsets", "shared_output", "shared_fc1_preact", "shared_fc1_a", "shared_fc1_sfa"):
                        if getattr(out, name) is not None:
                            raise ValueError(f"BF16 training requires out.{name} to be None")
                    for name in self._training_requirements:
                        if getattr(out, name).is_neg():
                            raise ValueError(f"out.{name} must not be a negative view")
                    if out.output.data_ptr() != self._training_state.public_symmetric_buffers()["output"].data_ptr():
                        raise ValueError("out.output must be the instance's symmetric output buffer from training_symmetric_buffers()")
                    validate_training_non_aliasing(
                        {
                            "activation": activation,
                            "topk_idx": topk_idx,
                            "topk_weights": topk_weights,
                            "weights.fc1": weights.fc1,
                            "weights.fc2": weights.fc2,
                            "out.output": out.output,
                            "out.fc1_preact": out.fc1_preact,
                            "out.fc1_a": out.fc1_a,
                        }
                    )
                with torch.cuda.device(device):
                    return self._training_state.training_forward(request, out)

            shared_enabled = getattr(self._training_state, "shared_enabled", False)
            cold = shared_enabled and self._training_state.shared_compiled is None
            if cold:
                with torch.cuda.device(device):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("shared expert forward must be compiled before CUDA Graph capture")

            # The first shared launch closes this scope immediately before publishing
            # the compiled callable. Any earlier local exception joins the same exchange.
            with contextlib.ExitStack() if cold else first_w4a8_launch(self._training_state, self._cold_roles, "forward") as cold_start:
                if cold:
                    cold_start.enter_context(training_preflight(execution_state.resolved_config, device=device, stage="prepare shared expert forward"))
                token_count = validate_training_input(
                    execution_state.resolved_config,
                    "activation",
                    activation,
                    topk_idx,
                    topk_weights,
                    device=device,
                    validate_expert_ids=self.validation_mode != "trusted",
                    defer_async_expert_ids=True,
                )
                if self._training_state.weight_storage_mode == "discrete":
                    self._validate_discrete_pointer_lifetime(
                        weights,
                        validate=validate_native_discrete_forward_weights,
                        device=device,
                    )
                else:
                    validate_native_forward_weights(
                        execution_state.resolved_config,
                        weights,
                        device=device,
                    )
                shared_names = ("shared_fc1_preact", "shared_fc1_a", "shared_fc1_sfa", "shared_output")
                forward_names = ("output", "fc1_preact", "fc1_a", "fc1_sfa", "valid_route_counts", "expert_offsets")
                validate_training_forward_outputs(
                    out,
                    self._training_requirement_subset(forward_names + shared_names if shared_enabled else forward_names),
                    device=device,
                )
                shared_tensors = {f"out.{name}": getattr(out, name) for name in shared_names}
                shared_tensors["shared_activation_scale"] = shared_activation_scale
                if shared_enabled:
                    validate_shared_activation_scale(execution_state.resolved_config, shared_activation_scale, device=device)
                    validate_native_forward_weights(execution_state.resolved_config, shared_weights, device=device, shared=True)
                    shared_tensors.update({f"shared_{name}": tensor for name, tensor in self._native_weight_tensors(shared_weights).items()})
                elif shared_weights is not None or any(tensor is not None for tensor in shared_tensors.values()):
                    raise ValueError("shared weights, activation scale and destinations require prepare_training(enable_shared_expert=True)")
                aliases = {
                    **_named_moe_tensors("activation", activation),
                    "topk_idx": topk_idx,
                    "topk_weights": topk_weights,
                    **self._native_weight_tensors(weights),
                    "out.output": out.output,
                    "out.fc1_preact": out.fc1_preact,
                    "out.fc1_a": out.fc1_a,
                    "out.fc1_sfa": out.fc1_sfa,
                    "out.valid_route_counts": out.valid_route_counts,
                    "out.expert_offsets": out.expert_offsets,
                    **shared_tensors,
                }
                from ._megamoe_backend.mxfp8._training_execute import (
                    launch_training_forward,
                )

                with torch.cuda.device(device):
                    execution = self._training_state.views(
                        token_count=token_count,
                    )
                    return launch_training_forward(
                        self._training_state,
                        execution,
                        activation,
                        topk_idx,
                        topk_weights,
                        weights=weights,
                        out=out,
                        shared_weights=shared_weights,
                        shared_activation_scale=shared_activation_scale,
                        cold_start=cold_start,
                        caller_tensors=aliases,
                    )

    def training_backward(
        self,
        grad_output: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        weights: MoeEpNativeBackwardWeights | MoeEpNativeDiscreteBackwardWeights | MoeEpNvfp4BackwardWeights,
        fc1_preact: torch.Tensor | None = None,
        fc1_a: torch.Tensor | None = None,
        fc1_sfa: torch.Tensor | None = None,
        valid_route_counts: torch.Tensor | None = None,
        expert_offsets: torch.Tensor | None = None,
        out: MoeEpTrainingBackwardOutputs | None = None,
        forward_record: MoeEpTrainingForwardOutputs | None = None,
        overlap: bool = True,
        dw1: torch.Tensor | None = None,
        dw2: torch.Tensor | None = None,
        accumulate_wgrad: bool = False,
        rng_seed: int = 0,
        rng_offset: int = 0,
        forward_weights: MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights | None = None,
        saved_state: MoeEpTrainingSavedState | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        MoeEpTrainingWgradOperands | None,
    ]:
        """Run backward sequentially using explicit caller-owned forward state.

        For ``MoeFormat.MXFP8`` / ``MoeFormat.MXFP4_MXFP8``, pass either
        ``saved_state`` (from ``forward_out.saved_state()``) or the individual
        ``fc1_preact``, ``fc1_a``, ``fc1_sfa``, ``valid_route_counts``, and
        ``expert_offsets`` tensors together with ``out``; NVFP4-only kwargs
        are rejected with ``ValueError``.

        For ``MoeFormat.NVFP4``, pass ``forward_record`` (from :meth:`training_forward`),
        ``weights`` (:class:`MoeEpNvfp4BackwardWeights`), and ``out``
        (:class:`MoeEpTrainingBackwardOutputs`); MXFP8-only positional/record kwargs
        must be ``None``. On EP2+, NVFP4 backward validates arguments and buffers
        rank-locally before peer barriers and provides no coordinated retry guarantee;
        callers must ensure every rank supplies valid matching buffers before entry.
        Optional NVFP4 arguments:

        - ``overlap``: Overlap peer transport and WGrad repacking across streams (default ``True``).
        - ``dw1``, ``dw2``: Contiguous 16-byte-aligned non-negative-view FP32 master-layout
          gradient targets ``(E_local, 2I, H)`` and ``(E_local, H, I)`` for inline WGrad.
          When supplied together with a minimal ``out`` (only ``grad_activation`` and ``dprob``
          populated), inline WGrad writes directly into internal grouped operands and returns
          ``(grad_x, grad_p, None)``; on scalar-fallback shapes (``fused_grouped_out=False``),
          warm up minimal inline-WGrad backward once before CUDA Graph capture.
        - ``accumulate_wgrad``: Accumulate inline WGrad into ``dw1``/``dw2`` via TMA reduce-add
          (requires ``dw1`` and ``dw2``; warm up once before CUDA Graph capture).
        - ``rng_seed``, ``rng_offset``: Non-bool integers in ``[0, 2**31 - 1]`` for Philox4x32-7
          stochastic rounding when ``stochastic_rounding=True``.
        - ``forward_weights``: Required when ``recompute_fc1=True`` to recompute FC1 preactivations.
        """

        with self._lifecycle_lock, first_w4a8_launch(self._training_state, self._cold_roles, "backward") as cold_start:
            if saved_state is not None:
                if not isinstance(saved_state, MoeEpTrainingSavedState):
                    raise TypeError("saved_state must be a MoeEpTrainingSavedState")
                if any(v is not None for v in (fc1_preact, fc1_a, fc1_sfa, valid_route_counts, expert_offsets)):
                    raise ValueError("saved_state and individual forward tensors are mutually exclusive")
                fc1_preact, fc1_a, fc1_sfa, valid_route_counts, expert_offsets = saved_state
            self._require_training_prepared()
            assert self._training_state is not None
            if self.config.data_path.compute_format is MoeFormat.NVFP4:
                if not isinstance(overlap, bool):
                    raise TypeError("overlap must be a bool")
                if not isinstance(accumulate_wgrad, bool):
                    raise TypeError("accumulate_wgrad must be a bool")
                if any(v is not None for v in (fc1_preact, fc1_a, fc1_sfa, valid_route_counts, expert_offsets)):
                    raise ValueError("NVFP4 training_backward accepts forward_record instead of MXFP8 tensor kwargs")
                with torch.cuda.device(self._training_state.device):
                    return self._training_state.backward(
                        grad_output,
                        topk_idx,
                        topk_weights,
                        weights,
                        forward_record,
                        out,
                        overlap,
                        dw1,
                        dw2,
                        accumulate_wgrad=accumulate_wgrad,
                        rng_seed=rng_seed,
                        rng_offset=rng_offset,
                        forward_weights=forward_weights,
                    )
            if (
                forward_record is not None
                or dw1 is not None
                or dw2 is not None
                or not overlap
                or accumulate_wgrad
                or rng_seed != 0
                or rng_offset != 0
                or forward_weights is not None
            ):
                raise ValueError("forward_record, scheduled wgrad, overlap, SR, recompute_fc1, and accumulate_wgrad require NVFP4 training")
            if fc1_preact is None:
                raise TypeError("fc1_preact is required for MXFP8 training_backward")
            return self._training_backward_impl(
                grad_output,
                topk_idx,
                topk_weights,
                weights=weights,
                fc1_preact=fc1_preact,
                fc1_a=fc1_a,
                fc1_sfa=fc1_sfa,
                valid_route_counts=valid_route_counts,
                expert_offsets=expert_offsets,
                out=out,
                cold_start=cold_start,
            )

    def compact_training_record(self, record: MoeEpTrainingForwardOutputs) -> MoeEpTrainingForwardOutputs:
        """Compact a live NVFP4 forward record to only its active routed rows.

        Reads ``record.expert_offsets[-1]`` on the host (device-to-host sync), allocates
        newly cloned tensors trimmed to at least one 256-row tile, raises ``RuntimeError``
        if invoked during CUDA Graph capture, and raises ``ValueError`` on MXFP8 instances.
        """

        with self._lifecycle_lock:
            self._require_training_prepared()
            if self.config.data_path.compute_format is not MoeFormat.NVFP4:
                raise ValueError("compact_training_record requires NVFP4 training")
            with torch.cuda.device(self._training_state.device):
                return self._training_state.compact_record(record)

    def training_backward_with_wgrad(
        self,
        grad_output: MoeTensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        weights: MoeEpNativeBackwardWeights,
        fc1_preact: torch.Tensor,
        fc1_a: torch.Tensor,
        fc1_sfa: torch.Tensor,
        valid_route_counts: torch.Tensor,
        expert_offsets: torch.Tensor,
        out: MoeEpTrainingBackwardOutputs,
        wgrad_out: MoeEpTrainingWgradOutputs,
        accumulate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run backward and write dense weight gradients on the same stream.

        Use enable_inline_wgrad for W4A8 with BF16 or FP32 destinations.
        Set accumulate=True to add to initialized buffers. The Rubin
        enable_combine_wgrad path requires BF16 and overwrite mode.
        Keep forward state and weights
        alive on the launch stream until its backward completes. The returned
        grad-activation and dprob views share instance storage.
        """

        with self._lifecycle_lock, first_w4a8_launch(self._training_state, self._cold_roles, "inline backward") as cold_start:
            return self._training_backward_impl(
                grad_output,
                topk_idx,
                topk_weights,
                weights=weights,
                fc1_preact=fc1_preact,
                fc1_a=fc1_a,
                fc1_sfa=fc1_sfa,
                valid_route_counts=valid_route_counts,
                expert_offsets=expert_offsets,
                out=out,
                cold_start=cold_start,
                combined=True,
                wgrad_out=wgrad_out,
                accumulate=accumulate,
            )

    def _training_backward_impl(
        self,
        grad_output,
        topk_idx,
        topk_weights,
        *,
        weights,
        fc1_preact,
        fc1_a,
        fc1_sfa,
        valid_route_counts,
        expert_offsets,
        out,
        cold_start,
        combined=False,
        wgrad_out=None,
        accumulate=False,
    ):
        self._require_training_prepared()
        self._require_matching_mxfp8("training_backward_with_wgrad" if combined else "training_backward")
        assert self._training_state is not None
        if getattr(self._training_state, "shared_enabled", False):
            raise NotImplementedError("training backward is unavailable with enable_shared_expert=True")
        if self.config.data_path.compute_format is MoeFormat.NVFP4:
            raise NotImplementedError("NVFP4 MoeEp does not support training_backward_with_wgrad; pass dw1 and dw2 to training_backward()")
        prepared_for_combine = getattr(self._training_state, "combine_prepared", None) is not None
        inline = combined and self._inline_operands is not None
        if not isinstance(accumulate, bool) or (accumulate and not inline):
            raise ValueError("accumulate must be a bool and requires enable_inline_wgrad when true")
        if combined and not prepared_for_combine and not inline:
            option = "enable_inline_wgrad" if self.config.data_path.operand_format._is_w4a8 else "enable_combine_wgrad"
            raise RuntimeError(f"training_backward_with_wgrad requires prepare_training({option}=True)")
        if not combined and prepared_for_combine:
            raise RuntimeError("a fused training instance requires training_backward_with_wgrad")
        execution_state = self._execution_state
        assert execution_state.backend is not None
        device = execution_state.backend.device
        if out is None:
            raise TypeError("out must be a MoeEpTrainingBackwardOutputs")
        with torch.cuda.device(device):
            token_count = validate_training_input(
                execution_state.resolved_config,
                "grad_output",
                grad_output,
                topk_idx,
                topk_weights,
                device=device,
                validate_expert_ids=self.validation_mode != "trusted",
                defer_async_expert_ids=True,
            )
            if self._training_state.weight_storage_mode == "discrete":
                self._validate_discrete_pointer_lifetime(
                    weights,
                    validate=validate_native_discrete_backward_weights,
                    device=device,
                )
            else:
                validate_native_backward_weights(
                    execution_state.resolved_config,
                    weights,
                    device=device,
                )
            if fc1_preact is None:
                raise ValueError("fc1_preact from the matching forward is required")
            backward_output = out
            if inline:
                if not isinstance(out, MoeEpTrainingBackwardOutputs) or any(getattr(out, name) is not None for name in self._inline_operands):
                    raise ValueError("inline WGrad expects only grad_activation and dprob")
                backward_output = replace(out, **self._inline_operands)
            validate_training_backward_outputs(
                backward_output,
                self._training_requirement_subset(
                    (
                        "grad_activation",
                        "dprob",
                        "fc1_b",
                        "fc1_sfb",
                        "fc2_a",
                        "fc2_sfa",
                        "fc2_b",
                        "fc2_sfb",
                    )
                ),
                device=device,
            )
            validate_training_forward_state(
                fc1_preact=fc1_preact,
                fc1_a=fc1_a,
                fc1_sfa=fc1_sfa,
                valid_route_counts=valid_route_counts,
                expert_offsets=expert_offsets,
                requirements=self._training_requirement_subset(
                    (
                        "fc1_preact",
                        "fc1_a",
                        "fc1_sfa",
                        "valid_route_counts",
                        "expert_offsets",
                    )
                ),
                device=device,
            )
            aliases = {
                **_named_moe_tensors("grad_output", grad_output),
                "topk_idx": topk_idx,
                "topk_weights": topk_weights,
                **self._native_weight_tensors(weights),
                "fc1_preact": fc1_preact,
                "fc1_a": fc1_a,
                "fc1_sfa": fc1_sfa,
                "valid_route_counts": valid_route_counts,
                "expert_offsets": expert_offsets,
                "out.grad_activation": backward_output.grad_activation,
                "out.dprob": backward_output.dprob,
                "out.fc1_b": backward_output.fc1_b,
                "out.fc1_sfb": backward_output.fc1_sfb,
                "out.fc2_a": backward_output.fc2_a,
                "out.fc2_sfa": backward_output.fc2_sfa,
                "out.fc2_b": backward_output.fc2_b,
                "out.fc2_sfb": backward_output.fc2_sfb,
            }
            if combined:
                layouts = validate_training_wgrad_outputs(execution_state.resolved_config, wgrad_out, device=device)
                if not inline and any(contract != (torch.bfloat16, MoeEpWgradLayout.GEMM_ROW_MAJOR) for contract in layouts.values()):
                    raise ValueError("wgrad_out must use dense BF16 GEMM_ROW_MAJOR buffers")
                aliases.update({"wgrad_out.fc1": wgrad_out.fc1, "wgrad_out.fc2": wgrad_out.fc2})
            from ._megamoe_backend.mxfp8._training_execute import (
                launch_training_backward,
            )

            execution = self._training_state.views(
                token_count=token_count,
            )
            result = launch_training_backward(
                self._training_state,
                execution,
                grad_output,
                topk_idx,
                topk_weights,
                weights=weights,
                fc1_preact=fc1_preact,
                fc1_a=fc1_a,
                fc1_sfa=fc1_sfa,
                valid_route_counts=valid_route_counts,
                expert_offsets=expert_offsets,
                out=backward_output,
                caller_tensors=aliases,
                cold_start=cold_start,
                **({"wgrad_out": wgrad_out} if prepared_for_combine else {}),
            )
            if inline:
                from ._megamoe_backend.mxfp8._training_execute import launch_training_wgrad

                dx, dp, operands = result
                launch_training_wgrad(self._training_state, execution, operands, out=wgrad_out, dense_layouts=layouts, accumulate=accumulate)
                return dx, dp
            return result

    def training_wgrad(
        self,
        operands: MoeEpTrainingWgradOperands,
        *,
        out: MoeEpTrainingWgradOutputs | MoeEpTrainingDiscreteWgradOutputs | None = None,
        accumulate: bool = False,
        dw1: torch.Tensor | None = None,
        dw2: torch.Tensor | None = None,
        accumulate_wgrad: bool | None = None,
    ) -> MoeEpTrainingWgradOutputs | MoeEpTrainingDiscreteWgradOutputs | None:
        """Compute dW1 and dW2 from the operands of :meth:`training_backward`.

        For ``MoeFormat.MXFP8`` / ``MoeFormat.MXFP4_MXFP8``, the WGrad kernel
        (Blackwell SM100/SM103 ``GroupedGemmWgradSm100`` or Rubin SM107
        ``BlockScaledMoeWgradKernel``) reads ``operands`` in place, so they
        must be the caller-owned buffers in the exact layouts that ``prepare_training``
        returned. Each expert reduces over its whole padded segment, whose padding rows
        contribute zero. ``accumulate=False`` overwrites ``out``; ``accumulate=True`` adds
        to it. Runs on the current CUDA stream after the backward that produced ``operands``.
        Requires MXFP8 E4M3 activation/gradient operands (including ``MXFP4_MXFP8``).
        Passing NVFP4-only kwargs (``dw1``, ``dw2``, ``accumulate_wgrad``) on MXFP8/W4A8 raises
        ``ValueError``.

        For ``MoeFormat.NVFP4``, pass either ``out=MoeEpTrainingWgradOutputs(fc1, fc2)``
        (each a 16-byte-aligned non-negative-view FP32 tensor in zero-copy transposed
        ``WEIGHT_ROW_MAJOR`` layout or contiguous ``GEMM_ROW_MAJOR`` ``(E_local, H, 2I)`` /
        ``(E_local, I, H)`` layout, which stages and copies back) OR direct contiguous
        16-byte-aligned non-negative-view FP32 master-layout buffers ``dw1``
        ``(E_local, 2I, H)`` and ``dw2`` ``(E_local, H, I)`` (mutually exclusive). Returns
        ``out`` when ``out`` is provided, or ``None`` when ``dw1``/``dw2`` are provided.
        ``accumulate`` (or NVFP4 alias ``accumulate_wgrad``) controls TMA accumulation
        (passing ``accumulate=True`` with ``accumulate_wgrad=False`` raises ``ValueError``;
        warm up ``accumulate=True`` once before CUDA Graph capture). With windowed
        NVFP4 WGrad, deferred reduction follows the inline window and tail groups
        for the same routing and prepared plan.
        """

        with self._lifecycle_lock:
            self._require_training_prepared()
            self._require_matching_mxfp8("training_wgrad")
            assert self._training_state is not None
            if getattr(self._training_state, "shared_enabled", False):
                raise NotImplementedError("training WGrad is unavailable with enable_shared_expert=True")
            if self.config.data_path.compute_format is MoeFormat.NVFP4:
                if not isinstance(accumulate, bool):
                    raise TypeError(f"accumulate must be a bool, got {type(accumulate).__name__}")
                if accumulate_wgrad is not None and not isinstance(accumulate_wgrad, bool):
                    raise TypeError(f"accumulate_wgrad must be a bool or None, got {type(accumulate_wgrad).__name__}")
                if accumulate_wgrad is not None and accumulate and not accumulate_wgrad:
                    raise ValueError("conflicting accumulate=True and accumulate_wgrad=False")
                if out is not None and (dw1 is not None or dw2 is not None):
                    raise ValueError("pass either out=MoeEpTrainingWgradOutputs or dw1/dw2, not both")
                if out is None and (dw1 is None) != (dw2 is None):
                    raise ValueError("supply both dw1 and dw2 together")
                acc = accumulate if accumulate_wgrad is None else accumulate_wgrad
                st = self._training_state
                copy_back_1 = None
                copy_back_2 = None
                if out is not None:
                    if not isinstance(out, MoeEpTrainingWgradOutputs):
                        raise TypeError(f"NVFP4 training_wgrad expects MoeEpTrainingWgradOutputs or dw1/dw2, got {type(out).__name__}")
                    operand_tensors = st.validate_wgrad_operands(operands)
                    e_loc, h_dim, i_dim = st.topology.experts_per_rank, st.h, st.i
                    for name, buf, expected_shape in (
                        ("out.fc1", out.fc1, (e_loc, h_dim, 2 * i_dim)),
                        ("out.fc2", out.fc2, (e_loc, i_dim, h_dim)),
                    ):
                        if not isinstance(buf, torch.Tensor):
                            raise TypeError(f"{name} must be a torch.Tensor, got {type(buf).__name__}")
                        if tuple(buf.shape) != expected_shape or buf.dtype != torch.float32 or buf.device != st.device:
                            raise ValueError(f"{name} must be a float32 tensor of shape {expected_shape} on {st.device}")
                        if buf.is_neg():
                            raise ValueError(f"{name} must not be a lazy-negative view")
                        if buf.data_ptr() % 16:
                            raise ValueError(f"{name} must be 16-byte aligned")
                    fc1_t = out.fc1.transpose(1, 2)
                    fc2_t = out.fc2.transpose(1, 2)
                    if not (fc1_t.is_contiguous() or out.fc1.is_contiguous()):
                        raise ValueError("MoeEpTrainingWgradOutputs.fc1 must be contiguous in GEMM_ROW_MAJOR or WEIGHT_ROW_MAJOR transpose layout")
                    if not (fc2_t.is_contiguous() or out.fc2.is_contiguous()):
                        raise ValueError("MoeEpTrainingWgradOutputs.fc2 must be contiguous in GEMM_ROW_MAJOR or WEIGHT_ROW_MAJOR transpose layout")
                    validate_training_non_aliasing(dict(operand_tensors, out_fc1=out.fc1, out_fc2=out.fc2))
                    with torch.cuda.device(st.device):
                        if fc1_t.is_contiguous():
                            dw1 = fc1_t
                        else:
                            dw1 = fc1_t.contiguous() if acc else torch.empty((e_loc, 2 * i_dim, h_dim), dtype=out.fc1.dtype, device=out.fc1.device)
                            copy_back_1 = (out.fc1, dw1)
                        if fc2_t.is_contiguous():
                            dw2 = fc2_t
                        else:
                            dw2 = fc2_t.contiguous() if acc else torch.empty((e_loc, h_dim, i_dim), dtype=out.fc2.dtype, device=out.fc2.device)
                            copy_back_2 = (out.fc2, dw2)
                if dw1 is None or dw2 is None:
                    raise ValueError("NVFP4 training_wgrad requires dw1 and dw2 (or out=MoeEpTrainingWgradOutputs)")
                with torch.cuda.device(st.device):
                    st.wgrad(operands, dw1, dw2, accumulate=acc)
                    if copy_back_1 is not None:
                        copy_back_1[0].copy_(copy_back_1[1].transpose(1, 2))
                    if copy_back_2 is not None:
                        copy_back_2[0].copy_(copy_back_2[1].transpose(1, 2))
                return out
            if dw1 is not None or dw2 is not None or accumulate_wgrad is not None:
                raise ValueError("dw1, dw2, and accumulate_wgrad are NVFP4-only options; use out= and accumulate= for MXFP8 training_wgrad")
            if getattr(self._training_state, "combine_prepared", None) is not None:
                raise RuntimeError("a fused training instance requires training_backward_with_wgrad")
            execution_state = self._execution_state
            assert execution_state.backend is not None
            device = execution_state.backend.device
            if not isinstance(accumulate, bool):
                raise TypeError(f"accumulate must be a bool, got {type(accumulate).__name__}")
            if getattr(self._training_state, "wgrad_prepared", None) is None:
                reason = getattr(self._training_state, "wgrad_unavailable_reason", None)
                raise RuntimeError(reason or "MoeEp training WGrad is unavailable for this backend")
            if out is None:
                raise TypeError("out must be a MoeEpTrainingWgradOutputs or MoeEpTrainingDiscreteWgradOutputs")
            validate_training_wgrad_operands(
                operands,
                self._training_requirement_subset(
                    (
                        "fc1_a",
                        "fc1_sfa",
                        "fc1_b",
                        "fc1_sfb",
                        "fc2_a",
                        "fc2_sfa",
                        "fc2_b",
                        "fc2_sfb",
                        "valid_route_counts",
                        "expert_offsets",
                    )
                ),
                device=device,
            )
            dense_layouts = None
            if isinstance(out, MoeEpTrainingDiscreteWgradOutputs):
                self._validate_discrete_pointer_lifetime(
                    out,
                    validate=validate_training_discrete_wgrad_outputs,
                    device=device,
                )
                output_tensors = {"out.fc1_ptrs": out.fc1_ptrs, "out.fc2_ptrs": out.fc2_ptrs}
            else:
                dense_layouts = validate_training_wgrad_outputs(
                    execution_state.resolved_config,
                    out,
                    device=device,
                )
                output_tensors = {"out.fc1": out.fc1, "out.fc2": out.fc2}
            validate_training_non_aliasing(
                {
                    **{f"operands.{name}": getattr(operands, name) for name in operands.__dataclass_fields__},
                    **output_tensors,
                }
            )
            from ._megamoe_backend.mxfp8._training_execute import (
                launch_training_wgrad,
            )

            with torch.cuda.device(device):
                execution = self._training_state.views(token_count=0)
                return launch_training_wgrad(
                    self._training_state,
                    execution,
                    operands,
                    out=out,
                    dense_layouts=dense_layouts,
                    accumulate=accumulate,
                )

    def _close(self, *, from_finalizer: bool = False) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            state = self._execution_state
            # The torch backend owns the training state. Its finalizer must
            # synchronize locally without entering a barrier on the EP group.
            torch_symmetric = state.resolved_config.public_config.parallel.training_symmetric_backend == "torch"
            cleanup = {"from_finalizer": True} if torch_symmetric and from_finalizer else {}
            if self._training_state is not None and not torch_symmetric:
                close_training = getattr(self._training_state, "close", None)
                if close_training is not None:
                    close_training()
            if self._failed_training_backend is not None:
                if self._failed_training_backend is not state.backend:
                    self._failed_training_backend.close(**cleanup)
                self._failed_training_backend = None
            if state.backend is not None:
                close_backend = getattr(state.backend, "close", None)
                if close_backend is not None:
                    close_backend(**cleanup)
                self._execution_state = replace(state, backend=None)
            self._validated_topk = None
            self._validated_discrete_pointer_tables.clear()
            self._training_state = None
            self._cold_roles.clear()
            self._training_requirements = None
            self._inline_operands = None
            self._closed = True

    def close(self) -> None:
        """Release compiled-backend instance resources; idempotent."""
        self._close(from_finalizer=False)

    def __enter__(self) -> "MoeEp":
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("MoeEp is closed")
            if self._poisoned:
                raise RuntimeError("MoeEp is unusable after a runtime failure; close the instance")
            return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            self.close()
        except Exception as cleanup:
            if exc_value is None:
                raise
            from ._backend import _note_cleanup_error

            _note_cleanup_error(exc_value, cleanup)
        return False

    def __del__(self) -> None:
        if not hasattr(self, "_closed"):
            return
        try:
            self._close(from_finalizer=True)
        except Exception as exc:
            # Explicit close propagates cleanup failures. During GC there is no
            # safe global point to retry CUDA/NVSHMEM teardown, so report the
            # failure without retaining the backend indefinitely.
            with contextlib.suppress(Exception):
                warnings.warn(
                    f"MoeEp finalizer could not release backend resources: {exc}",
                    ResourceWarning,
                    stacklevel=2,
                )


__all__ = [
    "BlockScaledTensor",
    "MoeEp",
    "MoeEpAutotuneCandidateResult",
    "MoeEpAutotuneResult",
    "MoeEpBackwardWeightStaging",
    "MoeEpBackwardWeights",
    "MoeEpForwardWeightStaging",
    "MoeEpForwardWeights",
    "MoeEpNativeBackwardWeights",
    "MoeEpNativeDiscreteBackwardWeights",
    "MoeEpNativeDiscreteForwardWeights",
    "MoeEpNativeDiscreteWeight",
    "MoeEpNativeForwardWeights",
    "MoeEpNativeWeightStorageMode",
    "MoeEpNvfp4BackwardWeights",
    "MoeEpNvfp4ForwardWeights",
    "MoeEpNvfp4FusedForwardWeights",
    "MoeEpTrainingBackwardOutputs",
    "MoeEpTrainingDiscreteWgradOutputs",
    "MoeEpTrainingForwardOutputs",
    "MoeEpTrainingWgradOperands",
    "MoeEpTrainingWgradOutputs",
    "MoeEpW4A8Weights",
    "MoeEpTrainingSavedState",
    "MoeEpWgradLayout",
    "MoeFormat",
    "MoeTensor",
    "pack_backward_weights",
    "pack_forward_weights",
]
