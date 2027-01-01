# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-rank and EP-subgroup MXFP8 execution backend orchestration."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import replace

import torch

from ..._backend import _note_cleanup_error
from ..._config import ResolvedMoeEpConfig
from ..._contracts import BackendUnavailableError, _ForwardCall, gather_training_preflight, training_preflight
from ..._types import MoeFormat
from .._plan import _InferenceRuntimeWorkspaceOwner
from ._adapter import Mxfp8InputAdapter, Mxfp8Weights
from ._arch import architecture_for, inference_architecture_for
from ._backward_compile import prepare_backward_kernel
from ._compile import (
    CompiledMxfp8Kernel,
    PreparedMxfp8Kernel,
    compile_or_get,
    prepare_environment,
    prepare_kernel,
    prepare_mixed_cga_launch,
)
from ._config import Mxfp8KernelConfig, Mxfp8MixedCgaLaunch
from ._launch import launch_forward


class Mxfp8Backend:
    """Own forward/backward executors and per-instance plan resources."""

    def __init__(
        self,
        config: ResolvedMoeEpConfig,
        device: torch.device,
    ) -> None:
        self._resolved_config = config
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError(f"MoeEp MXFP8 backend requires a CUDA device, got {resolved_device}")
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        self._device = resolved_device
        self._adapter = Mxfp8InputAdapter(config.public_config.data_path.fc1_weight_layout)
        self._captured_weights: dict[int, Mxfp8Weights] = {}
        self._prepare_context: tuple[tuple[int, int], int] | None = None
        self._mixed_cga_launch: Mxfp8MixedCgaLaunch | None = None
        self._prepared_kernel: PreparedMxfp8Kernel | None = None
        self._compiled: CompiledMxfp8Kernel | None = None
        self._inference_resources: _InferenceRuntimeWorkspaceOwner | None = None
        self._warmed_up = False
        self._closed = False
        self._completion_event: torch.cuda.Event | None = None
        self._completion_recorded = False
        self._device_work_may_be_pending = False
        self.inference_launch_ready = config.topology.ep_size == 1
        self._training_state = None
        self._failed_training_state = None
        self._lock = threading.RLock()

    @property
    def warmed_up(self) -> bool:
        return self._warmed_up

    @property
    def resolved_config(self) -> ResolvedMoeEpConfig:
        return self._resolved_config

    @property
    def device(self) -> torch.device:
        return self._device

    def _ensure_prepare_context(self) -> tuple[tuple[int, int], int]:
        if self._prepare_context is None:
            self._prepare_context = prepare_environment(self.device, batch_invariant=self.resolved_config.public_config.batch_invariant)
        return self._prepare_context

    def _mixed_cga_launch_for(self, tuning) -> Mxfp8MixedCgaLaunch | None:
        """Query 4-CTA occupancy only for a phase whose tuning selects mixed CGA."""

        if not tuning.mixed_cga:
            return None
        if self._mixed_cga_launch is None:
            _, launch_cluster_count = self._ensure_prepare_context()
            self._mixed_cga_launch = prepare_mixed_cga_launch(
                self.device,
                fallback_max_active_clusters=launch_cluster_count,
            )
        return self._mixed_cga_launch

    @property
    def kernel_fingerprint(self) -> dict | None:
        """Fingerprint of the callable compiled by the most recent launch."""

        if self._compiled is None:
            return None
        return self._compiled.fingerprint

    @property
    def execution_fingerprint(self) -> dict | None:
        """Describe kernel identity separately from the source-weight contract."""

        if self._compiled is None:
            return None
        return {
            "kernel": self._compiled.fingerprint,
            "input_contract": {
                "fc1_weight_layout": (self.resolved_config.public_config.data_path.fc1_weight_layout.value),
            },
        }

    def _prepare_inference_kernel(self) -> PreparedMxfp8Kernel:
        try:
            architecture, launch_cluster_count = self._ensure_prepare_context()
            inference_architecture_for(architecture, batch_invariant=self.resolved_config.public_config.batch_invariant)
            kernel_config = Mxfp8KernelConfig.for_inference(
                self.resolved_config,
                launch_cluster_count=launch_cluster_count,
                mixed_cga_launch=self._mixed_cga_launch_for(self.resolved_config.public_config.inference_tuning),
            )
            return prepare_kernel(
                self.resolved_config,
                kernel_config,
                self.device,
                architecture=architecture,
            )
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError("MoeEp MXFP8 backend requires the 'cutedsl' and 'comm' " "optional dependencies and their shared libraries") from exc

    def _inference_signature(self, prepared: PreparedMxfp8Kernel) -> tuple:
        public = self.resolved_config.public_config
        topology = self.resolved_config.topology
        capacity = self.resolved_config.receive_capacity
        return (
            prepared.config.tuning_signature(),
            prepared.architecture,
            public.batch_invariant,
            public.data_path.operand_format.value,
            prepared.config.combine_format,
            capacity.physical_recv_pool_rows,
            capacity.raw_route_count,
            capacity.inference_sf_pool_rows,
            prepared.config.token_padding_block,
            prepared.config.sf_padding_block,
            public.parallel.drop_on_overflow,
            topology.ep_size,
            topology.experts_per_rank,
            public.model.num_experts,
            public.model.hidden_size,
            public.model.intermediate_size,
            public.model.top_k,
            public.parallel.max_tokens_per_rank,
        )

    def _prepare_inference(self, stream) -> None:
        # Exchange local errors in the same collective as the configuration.
        # Other formats also use this exchange, even if preparation fails.
        resources = signature = error = None
        try:
            prepared = self._prepare_inference_kernel()
            resources = _InferenceRuntimeWorkspaceOwner(self.resolved_config, self.device, prepared.workspace_requirements)
            if self.resolved_config.topology.ep_size > 1:
                stream.synchronize()
                signature = self._inference_signature(prepared)
        except BaseException as exc:
            error = exc
        rank_signatures = gather_training_preflight(self.resolved_config, signature, device=self.device, stage="MXFP8 forward configuration", error=error)
        if any(item != rank_signatures[0] for item in rank_signatures[1:]):
            raise RuntimeError(
                "MoeEp inference configuration, capacity, policy, and tuning "
                "must match on every expert-parallel rank; effective "
                "signatures by rank: "
                f"{rank_signatures}"
            )
        assert resources is not None
        self._prepared_kernel = prepared
        self._inference_resources = resources

    def forward(self, request: _ForwardCall):
        with self._lock:
            if self._closed or self._failed_training_state is not None:
                raise RuntimeError("MoeEp MXFP8 backend is closed or requires teardown")
            if request.device != self.device:
                raise ValueError(f"MoeEp MXFP8 backend is bound to {self.device}, " f"got {request.device}")

            with torch.cuda.device(self.device):
                capturing = torch.cuda.is_current_stream_capturing()
                if capturing and not self._adapter.weights_have_version_counters(request):
                    raise NotImplementedError(
                        "CUDA graph capture does not support inference tensor "
                        "weights without version counters; eager calls remain "
                        "supported and repack those weights on every call"
                    )
                if capturing and (not self._warmed_up or not self._adapter.has_cached_weights(request)):
                    raise RuntimeError("MoeEp MXFP8 backend and weights must be warmed up " "before CUDA graph capture")

                stream = torch.cuda.current_stream(self.device)
                if self._device_work_may_be_pending:
                    torch.cuda.synchronize(self.device)
                    self._device_work_may_be_pending = False
                if self._completion_event is None:
                    self._completion_event = torch.cuda.Event()
                elif self._completion_recorded and not capturing:
                    stream.wait_event(self._completion_event)

                if self._inference_resources is None:
                    self._prepare_inference(stream)
                prepared = self._prepared_kernel
                assert prepared is not None and self._inference_resources is not None
                device_work_attempted = False
                try:
                    # Allocation zeroing, input staging, weight transforms,
                    # compilation, and launch can all enqueue device work.
                    # Record one completion event even if a later step fails so
                    # a retry on another stream cannot race those writes.
                    device_work_attempted = True
                    resources = self._inference_resources.prepare(request)
                    # A barrier alone strands peers if the first pack fails.
                    # Exchange local failures after staging, before any peer writes.
                    ready = (
                        contextlib.nullcontext()
                        if self.inference_launch_ready
                        else training_preflight(self.resolved_config, device=self.device, stage="MXFP8 first launch")
                    )
                    with ready:
                        inputs = self._adapter.stage(
                            request,
                            resources,
                            prepared.config,
                            local_workspace_zero_bytes=(prepared.local_workspace_zero_bytes),
                            shared_workspace_zero_bytes=(prepared.shared_workspace_zero_bytes),
                            pre_reduced_activation_offset=(prepared.pre_reduced_activation_offset),
                            pre_reduced_activation_bytes_per_token=(prepared.pre_reduced_activation_bytes_per_token),
                            pre_reduced_activation_sf_offset=(prepared.pre_reduced_activation_sf_offset),
                            pre_reduced_activation_sf_bytes_per_token=(prepared.pre_reduced_activation_sf_bytes_per_token),
                            col_quant_data_rows=prepared.col_quant_data_rows,
                            col_quant_sf_elements=prepared.col_quant_sf_elements,
                            fc1_c=None,
                        )
                        self._compiled = compile_or_get(
                            prepared,
                            inputs,
                            resources,
                        )
                        if not self.inference_launch_ready:
                            stream.synchronize()
                    self.inference_launch_ready = True
                    if capturing:
                        # The adapter's current pack may change before graph replay.
                        self._captured_weights[id(inputs.weights)] = inputs.weights
                    output = launch_forward(
                        self._compiled,
                        inputs,
                        resources,
                        drop_on_overflow=(self.resolved_config.public_config.parallel.drop_on_overflow),
                    )
                except (ImportError, OSError) as exc:
                    raise BackendUnavailableError(
                        "MoeEp MXFP8 backend requires the 'cutedsl' and 'comm' " "optional dependencies and their shared libraries"
                    ) from exc
                finally:
                    if device_work_attempted and not capturing:
                        try:
                            self._completion_event.record(stream)
                            self._completion_recorded = True
                            self._device_work_may_be_pending = False
                        except Exception:
                            self._completion_recorded = False
                            self._device_work_may_be_pending = True
                            raise

                self._warmed_up = True
                return output

    def _build_training_state(self, *, enable_combine_wgrad: bool, enable_shared_expert: bool, plan_only: bool):
        """Resolve workspace layouts without acquiring the symmetric runtime."""
        if enable_combine_wgrad:
            from ._combine_wgrad_compile import validate_combine_wgrad

            validate_combine_wgrad(self.resolved_config, torch.cuda.get_device_capability(self.device))
        if enable_shared_expert:
            from ._shared_forward import prepare_shared_forward
            from ._training_resources import _Mxfp8TrainingState

            forward = prepare_shared_forward(self.resolved_config, self.device)
            return _Mxfp8TrainingState(self.resolved_config, self.device, forward, None, plan_only=plan_only)
        forward_tuning = self.resolved_config.public_config.training_forward_tuning
        if forward_tuning.shared_expert_token_back_warps is not None:
            raise ValueError("shared_expert_token_back_warps requires enable_shared_expert=True")
        architecture, launch_cluster_count = self._ensure_prepare_context()
        # Before the mixed-CGA occupancy query and any allocation, so every rank declines alike.
        kernel_architecture = architecture_for(architecture, batch_invariant=self.resolved_config.public_config.batch_invariant)
        kernel_architecture.validate_forward_tuning(
            "training_forward_tuning",
            forward_tuning,
            self.resolved_config.public_config.data_path.combine_format,
        )
        kernel_architecture.validate_backward_tuning(self.resolved_config.public_config.training_backward_tuning)
        forward_kernel_config = Mxfp8KernelConfig.for_training_forward(
            self.resolved_config,
            launch_cluster_count=launch_cluster_count,
            mixed_cga_launch=self._mixed_cga_launch_for(forward_tuning),
        )
        backward_kernel_config = Mxfp8KernelConfig.for_training_backward(
            self.resolved_config,
            launch_cluster_count=launch_cluster_count,
        )
        if enable_combine_wgrad:
            backward_kernel_config = replace(backward_kernel_config, token_back_mode=None)
        backward = prepare_backward_kernel(
            self.resolved_config,
            backward_kernel_config,
            self.device,
            architecture=architecture,
        )
        forward = prepare_kernel(
            self.resolved_config,
            forward_kernel_config,
            self.device,
            architecture=architecture,
            backward_state_bytes=backward.local_workspace_zero_bytes if forward_kernel_config.operand_format._is_w4a8 else 0,
        )
        from ._training_resources import _Mxfp8TrainingState
        from ._wgrad_compile import prepare_wgrad, wgrad_unavailable_reason

        # WGrad is optional: on an architecture without a WGrad kernel or
        # without a DSL that has Rubin TMA overrides, forward/backward still
        # prepare and training_wgrad reports why.
        wgrad = None
        standalone = None
        if backward_kernel_config.dgrad_optimization == "sm_specialized" and not enable_combine_wgrad:
            from ._standalone_combine import prepare_standalone

            standalone = prepare_standalone(backward)
        combine = combine_callable = None
        if enable_combine_wgrad:
            from ._combine_wgrad_compile import compile_combine_wgrad_or_get, prepare_combine_wgrad

            combine = prepare_combine_wgrad(backward)
            combine_callable = compile_combine_wgrad_or_get(combine)
            wgrad_reason = "standalone training_wgrad is unavailable for a fused training instance"
        elif forward_kernel_config.operand_format is MoeFormat.MXFP8_E5M2:
            wgrad_reason = "MoeEp training WGrad requires MXFP8 E4M3 operands"
        else:
            wgrad_reason = wgrad_unavailable_reason(kernel_architecture)
        if wgrad_reason is None:
            wgrad = prepare_wgrad(
                self.resolved_config,
                pool_rows=backward.pool_token_capacity,
                token_padding=backward_kernel_config.token_padding_block,
                sf_padding=backward_kernel_config.sf_padding_block,
                device=self.device,
                architecture=architecture,
            )
        return _Mxfp8TrainingState(
            self.resolved_config,
            self.device,
            forward,
            backward,
            wgrad=wgrad,
            wgrad_unavailable_reason=wgrad_reason,
            combine=combine,
            combine_callable=combine_callable,
            standalone=standalone,
            plan_only=plan_only,
        )

    def plan_training(self):
        """Return an unbound layout for memory inspection only."""
        return self._build_training_state(enable_combine_wgrad=False, enable_shared_expert=False, plan_only=True)

    def prepare_training(self, *, enable_combine_wgrad: bool = False, enable_shared_expert: bool = False):
        """Allocate private instance state for stateless training calls."""

        with self._lock:
            if self._failed_training_state is not None:
                raise RuntimeError("MoeEp training initialization failed; close the instance")
            state = None
            try:
                with training_preflight(self.resolved_config, device=self.device, stage="prepare_training local state"):
                    if self._closed:
                        raise RuntimeError("MoeEp MXFP8 backend is closed")
                    if self._training_state is not None:
                        raise RuntimeError("MoeEp training is already prepared")
                    with torch.cuda.device(self.device):
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError("private training state must be prepared before CUDA graph capture")
                    state = self._build_training_state(
                        enable_combine_wgrad=enable_combine_wgrad,
                        enable_shared_expert=enable_shared_expert,
                        plan_only=False,
                    )
                    state.public_requirements()
            except BaseException as primary:
                if state is not None:
                    try:
                        state.close()
                    except Exception as exc:
                        self._failed_training_state = state
                        _note_cleanup_error(primary, exc)
                raise
            assert state is not None
            try:
                state.prepare()
            except BaseException:
                if state.requires_teardown:
                    self._failed_training_state = state
                raise
            self._training_state = state
            return state

    def reset_training_state(self) -> None:
        """Close and clear only the training state, keeping an inference backend intact."""

        with self._lock:
            if self._training_state is not None:
                self._training_state.close()
                self._training_state = None

    def close(self, *, from_finalizer: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            with torch.cuda.device(self.device):
                if torch.cuda.is_current_stream_capturing():
                    if from_finalizer:
                        raise RuntimeError("deferred MoeEp MXFP8 backend cleanup skipped during CUDA graph capture")
                    raise RuntimeError("MoeEp MXFP8 backend cannot be closed during " "CUDA graph capture")
                if not from_finalizer and (self._inference_resources is not None or self._training_state is not None):
                    torch.cuda.synchronize(self.device)
                if self._failed_training_state is not None:
                    self._failed_training_state.close()
                    self._failed_training_state = None
                self._adapter.close()
                self._captured_weights.clear()
                if self._training_state is not None:
                    if from_finalizer:
                        try:
                            self._training_state.close(from_finalizer=True)
                        except TypeError:
                            self._training_state.close()
                    else:
                        self._training_state.close()
                    self._training_state = None
                if self._inference_resources is not None:
                    self._inference_resources.close()
                    self._inference_resources = None
                self._prepare_context = None
                self._mixed_cga_launch = None
                self._prepared_kernel = None
                self._compiled = None
                self._completion_event = None
                self._completion_recorded = False
                self._device_work_may_be_pending = False
                self.inference_launch_ready = self.resolved_config.topology.ep_size == 1
                self._closed = True


__all__ = ["Mxfp8Backend"]
