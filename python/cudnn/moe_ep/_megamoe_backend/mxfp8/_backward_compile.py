# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compilation and ABI metadata for MegaMoE MXFP8 dGLU backward."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from typing import Any

import torch

from ..._config import ResolvedMoeEpConfig
from .._plan import PreparedResources
from .._workspace import WorkspaceRequirements
from ._compile import (
    _pre_reduced_sf_workspace_metadata,
    _pre_reduced_workspace_metadata,
)
from ._arch import MegaMoeArchitecture, architecture_for
from ._compile_common import _compile_kernel
from ._config import Mxfp8KernelConfig
from ._launch import _to_cute, _to_cute_ptr, _to_discrete_ptr_table


@dataclass(frozen=True)
class PreparedMxfp8BackwardKernel:
    config: Mxfp8KernelConfig
    device: torch.device
    architecture: tuple[int, int]
    kernel: Any
    launch_cluster_count: int
    workspace_requirements: WorkspaceRequirements
    pool_token_capacity: int
    pre_reduced_activation_offset: int | None
    pre_reduced_activation_bytes_per_token: int
    pre_reduced_activation_sf_offset: int | None
    pre_reduced_activation_sf_bytes_per_token: int
    local_workspace_zero_bytes: int
    shared_workspace_zero_bytes: int
    dfc2_recompute: bool
    dfc2_col_output: bool
    enable_grad_y2_col_quant: bool


@dataclass(frozen=True)
class Mxfp8BackwardLaunchInputs:
    grad_out: torch.Tensor
    grad_out_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_weight_sf: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_sf: torch.Tensor
    beta: torch.Tensor
    fc1_preact: torch.Tensor
    output_activation: torch.Tensor
    overflow_flag: torch.Tensor
    dprob: torch.Tensor
    fc1_recompute: torch.Tensor
    fc1_recompute_sf: torch.Tensor
    fc1_col_output: torch.Tensor
    fc1_col_output_sf: torch.Tensor
    grad_y2: torch.Tensor
    grad_y2_sf: torch.Tensor
    local_workspace: torch.Tensor
    shared_workspace: torch.Tensor
    token_count: int


@dataclass(frozen=True)
class CompiledMxfp8BackwardKernel:
    key: tuple
    callable: Any


_COMPILE_LOCK = threading.RLock()
_COMPILE_CACHE: dict[tuple, CompiledMxfp8BackwardKernel] = {}


def _dgrad_selector_kwargs(
    config: Mxfp8KernelConfig,
) -> dict[str, object]:
    """Map the public MoeEP profile to upstream schedule and transport fields.

    Upstream resolves omitted ``schedule_mode`` and ``input_dedup_mode`` with
    ``"auto"`` defaults, so the profile pins both explicitly.
    """

    if config.dgrad_optimization == "sm_specialized":
        return dict(
            schedule_mode="phase_interleave",
            input_dedup_mode=config.input_dedup_mode,
            token_in_async_flags=True,
            dispatch_mode="sm_specialized",
            dfc2_role_clusters=config.dfc2_role_clusters,
        )
    ds3 = config.dgrad_optimization == "ds3_ep4_pattern"
    return {
        "schedule_mode": "grouped" if config.dgrad_optimization == "baseline" else "phase_interleave",
        "input_dedup_mode": config.input_dedup_mode,
        "token_in_async_flags": ds3,
    }


def _blackwell_dgrad_selector_kwargs(
    config: Mxfp8KernelConfig,
) -> dict[str, object]:
    """Map the public MoeEP profile to the Blackwell kernel's preset selectors.

    The vendored Blackwell dGLU kernel still selects upstream's ``optimized``
    schedule and ``ds3_ep4_v1`` preset by flag. The preset requires an explicit
    ``fc2_in_kernel_topk_reduce=False`` and owns the scheduler stages and the
    grad-y2 grid, so ds3 passes the preset's own values to resolve without
    overrides.
    """

    ds3 = config.dgrad_optimization == "ds3_ep4_pattern"
    return {
        "force_static_sched": config.force_static_sched,
        "clc_bundle_size": config.clc_bundle_size,
        "num_sched_stages": 2 if ds3 else config.num_sched_stages,
        "fc2_in_kernel_topk_reduce": False,
        "num_ctas_grad_y2_col_quant": -1 if ds3 else 2368,
        "enable_dgrad_optimizations": ds3,
        "dgrad_schedule": "optimized" if config.dgrad_optimization == "rolling" else None,
    }


# FP8 conversion is selected by architecture and scale dtype, independently
# of the schedule. Only the fields below are profile-dependent.
_RESOLVED_DGRAD_PROFILES = {
    "baseline": {"schedule_mode": "grouped", "input_dedup_mode": "off", "token_in_async_flags": False, "dfc1_m_group": 1},
    "rolling": {"schedule_mode": "phase_interleave", "input_dedup_mode": "off", "token_in_async_flags": False, "dfc1_m_group": 16},
    "ds3_ep4_pattern": {
        "schedule_mode": "phase_interleave",
        "input_dedup_mode": "rank",
        "token_in_async_flags": True,
        "dfc1_m_group": 16,
    },
}
# On Blackwell, ``optimized`` keeps M1 traversal and every profile keeps the
# portable FP8 conversion. A ds3_ep4_v1 resolution with overrides is named
# ds3_ep4_v1_custom, so the profile name also rules out overrides.
_BLACKWELL_RESOLVED_DGRAD_PROFILES = {
    "baseline": {"dgrad_optimization_profile": "explicit", **_RESOLVED_DGRAD_PROFILES["baseline"]},
    "rolling": {
        "dgrad_optimization_profile": "optimized",
        **_RESOLVED_DGRAD_PROFILES["rolling"],
        "dfc1_m_group": 1,
    },
    "ds3_ep4_pattern": {
        "dgrad_optimization_profile": "ds3_ep4_v1",
        **_RESOLVED_DGRAD_PROFILES["ds3_ep4_pattern"],
    },
}


def _validate_resolved_dgrad_profile(
    config: Mxfp8KernelConfig,
    kernel: Any,
    kernel_architecture: MegaMoeArchitecture,
) -> None:
    """Reject drift between the MoeEP profile and upstream resolution."""

    profiles = _BLACKWELL_RESOLVED_DGRAD_PROFILES if kernel_architecture.uses_blackwell_dgrad else _RESOLVED_DGRAD_PROFILES
    if config.dgrad_optimization == "sm_specialized":
        if kernel_architecture.uses_blackwell_dgrad:
            raise NotImplementedError("sm_specialized dispatch requires Rubin SM107")
        from ..cutedsl_src.communication.nvlink_domain.sm_dispatch.plan import SmDispatchRolePlan

        roles = SmDispatchRolePlan.build(config.launch_cluster_count, requested=config.dfc2_role_clusters)
        if not (
            kernel.sm_specialized_dispatch
            and kernel.sm_dfc2_role_mask == roles.role_mask
            and kernel.group_hint == config.launch_cluster_count
            and kernel.mma_tiler_mnk == (256, 256, 128)
            and kernel.cluster_shape_mnk == (2, 1, 1)
            and kernel.use_2cta_instrs
            and kernel.load_balance_mode == "atomic_counter"
            and kernel.token_in_transfer_warp_count == 3
            and kernel.dfc2_d_pipe_stages == 2
            and kernel.sm_dfc2_role_clusters == config.dfc2_role_clusters
            and kernel.launch_cluster_count == config.launch_cluster_count
            and kernel.token_comm.dispatch_pull_every_route == (config.input_dedup_mode == "off")
            and kernel.flag_batch == 1
            and kernel.epi_flag_batch == (1, None)
        ):
            raise RuntimeError("sm_specialized dispatch resolved to an incompatible role split or transport")
        expected = {"schedule_mode": "phase_interleave", "dfc1_m_group": 16, "token_in_async_flags": True}
    else:
        expected = profiles[config.dgrad_optimization]
    if not kernel_architecture.uses_blackwell_dgrad:
        expected = {**expected, "input_dedup_mode": config.input_dedup_mode}
    resolved_dgrad = kernel.resolved_dgrad_config
    actual = {name: resolved_dgrad[name] for name in expected}
    if actual != expected:
        raise RuntimeError(
            "MegaMoE dgrad profile resolution drifted from the MoeEP "
            f"integration contract: requested {config.dgrad_optimization!r}, "
            f"resolved {actual!r}, expected {expected!r}"
        )


def prepare_backward_kernel(
    resolved_config: ResolvedMoeEpConfig,
    config: Mxfp8KernelConfig,
    device: torch.device,
    *,
    architecture: tuple[int, int],
) -> PreparedMxfp8BackwardKernel:
    """Instantiate the fixed dGLU specialization for the device architecture."""

    from ..cutedsl_src.quant_def import CombineFormat
    from ._formats import operand_dtype, weight_operand_dtype

    kernel_architecture = architecture_for(architecture, batch_invariant=resolved_config.public_config.batch_invariant)
    if config.operand_format._is_w4a8 and not kernel_architecture.supports_w4a8:
        raise NotImplementedError(f"MoeEp MegaMoE operand_format='mxfp4_mxfp8' is not supported on {kernel_architecture.name}")
    if kernel_architecture.uses_blackwell_dgrad:
        selector_kwargs = _blackwell_dgrad_selector_kwargs(config)
    else:
        selector_kwargs = _dgrad_selector_kwargs(config)

    # Ring reuse requires a bounded producer lead and M1 consumption.
    # Normalize requested floors to the actual layout before building the JIT key.
    requested = config.dgrad_ring_slots
    slots = 0
    if requested != 0 and kernel_architecture.uses_blackwell_dgrad and config.dgrad_optimization == "rolling":
        from ..cutedsl_src.kernel_src.schedulers.fc12_scheduler import minimum_phase_interleave_hint, minimum_phase_interleave_ring_token_blocks

        tile_m, tile_n, _ = config.mma_tiler_mnk
        schedule = dict(
            blocks_fc1=(config.intermediate + tile_n - 1) // tile_n,
            blocks_fc2=(config.hidden + tile_n - 1) // tile_n,
            launch_cluster_cnt_merge_as_preferred=config.launch_cluster_count,
        )
        minimum = minimum_phase_interleave_ring_token_blocks(**schedule, hint=minimum_phase_interleave_hint(**schedule))
        candidate = max(32, minimum + 8) if requested is None else max(minimum, requested)
        if candidate * tile_m < config.physical_recv_pool_size:
            slots = candidate
            selector_kwargs.update(
                ring_slots=slots,
                dfc2_subtile_publish=False,
                phase_interleave_prologue_tiles=None,
                phase_interleave_defer_consumers_until_full=False,
                phase_interleave_fuse_ready_probe_and_producer_claim=False,
            )
    elif requested:
        raise ValueError("explicit dgrad_ring_slots requires Blackwell rolling DGrad")
    config = replace(config, dgrad_ring_slots=slots)

    try:
        kernel = kernel_architecture.backward_kernel_class().from_kwargs(
            mma_tiler_mnk=config.mma_tiler_mnk,
            cluster_shape_mnk=config.cluster_shape_mnk,
            use_2cta_instrs=config.use_2cta_instrs,
            group_hint=config.group_hint,
            token_padding_block=config.token_padding_block,
            sf_padding_block=config.sf_padding_block,
            load_balance_mode=config.load_balance_mode,
            static_expert_shape=(
                config.num_experts,
                config.intermediate,
                config.hidden,
            ),
            ab_dtype=operand_dtype(config.operand_format),
            sf_vec_size=config.sf_vec_size,
            world_size=config.world_size,
            local_rank=0,
            num_topk=config.top_k,
            max_tokens_per_rank=config.max_tokens_per_rank,
            data_token_capacity=config.physical_recv_pool_size,
            hidden=config.hidden,
            launch_cluster_count=config.launch_cluster_count,
            drop_on_overflow=config.kernel_drop_on_overflow,
            token_back_mode=config.token_back_mode,
            epi_flag_batch=config.epi_flag_batch,
            flag_batch=config.flag_batch,
            combine_format=CombineFormat.parse(config.combine_format),
            act_func=config.act_func,
            gate_up_clamp=config.gate_up_clamp,
            dfc2_recompute=config.dfc2_recompute,
            dfc2_col_output=config.dfc2_col_output,
            enable_grad_y2_col_quant=config.enable_grad_y2_col_quant,
            weight_storage_mode=config.weight_storage_mode,
            **(
                {"weight_dtype": weight_operand_dtype(config.operand_format), "bf16_swiglu_io": config.bf16_swiglu_io, "rank_bf16": config.rank_bf16}
                if kernel_architecture.supports_w4a8
                else {}
            ),
            **selector_kwargs,
        )
    except ValueError as error:
        if not kernel_architecture.uses_blackwell_dgrad or config.dgrad_optimization != "ds3_ep4_pattern":
            raise
        raise NotImplementedError(
            f"MoeEp training backward dgrad_optimization='ds3_ep4_pattern' is unsupported on {kernel_architecture.name} for this configuration: {error}"
        ) from error
    for name in ("token_back_mode", "input_dedup_mode"):
        actual, expected = getattr(kernel, name), getattr(config, name)
        if actual != expected:
            raise RuntimeError(f"MegaMoE backward {name} resolved to {actual!r}, expected {expected!r}")
    if not kernel_architecture.uses_blackwell_dgrad and config.dgrad_optimization != "sm_specialized" and kernel.sm_specialized_dispatch:
        raise RuntimeError("Rubin warp dispatch unexpectedly resolved to sm_specialized")
    _validate_resolved_dgrad_profile(config, kernel, kernel_architecture)
    local_bytes, shared_bytes = kernel.get_workspace_sizes()
    local_zero, shared_zero = kernel.require_zero_workspace_leading_bytes
    device_workspace = kernel._mega_device_workspace
    pool_capacity = int(kernel.pool_token_capacity)
    if pool_capacity != config.physical_recv_pool_size:
        raise RuntimeError(
            "MegaMoE data_token_capacity did not preserve the prescribed " f"physical pool: {pool_capacity} != " f"{config.physical_recv_pool_size}"
        )
    fc1_preact_shape = tuple(int(extent) for extent in kernel.get_fc1_preact_shape())
    expected_preact_shape = (
        pool_capacity,
        2 * config.intermediate,
    )
    if fc1_preact_shape != expected_preact_shape:
        raise RuntimeError("MegaMoE dGLU fc1_preact shape mismatch: " f"{fc1_preact_shape} != {expected_preact_shape}")
    aux_shapes = {name: tuple(int(extent) for extent in shape) for name, shape in kernel.get_aux_output_shapes().items()}
    dprob_bytes = math.prod(aux_shapes["dprob"]) * torch.float32.itemsize
    requirements = WorkspaceRequirements.for_mxfp8(
        resolved_config,
        kernel_local_workspace_bytes=local_bytes,
        kernel_shared_workspace_bytes=shared_bytes,
        backward_dprob_bytes=dprob_bytes,
    )
    pre_reduced_offset, pre_reduced_bytes_per_token = None, 0
    pre_reduced_sf_offset, pre_reduced_sf_bytes_per_token = None, 0
    if config.token_back_mode is not None:
        pre_reduced_offset, pre_reduced_bytes_per_token = _pre_reduced_workspace_metadata(device_workspace, config, shared_bytes)
        if pre_reduced_offset is None or pre_reduced_bytes_per_token <= 0:
            raise RuntimeError("MegaMoE MXFP8 backward requires standalone pre-reduced activation")
        pre_reduced_sf_offset, pre_reduced_sf_bytes_per_token = _pre_reduced_sf_workspace_metadata(device_workspace, config, shared_bytes)
    return PreparedMxfp8BackwardKernel(
        config=config,
        device=torch.device(device),
        architecture=architecture,
        kernel=kernel,
        launch_cluster_count=config.launch_cluster_count,
        workspace_requirements=requirements,
        pool_token_capacity=pool_capacity,
        pre_reduced_activation_offset=pre_reduced_offset,
        pre_reduced_activation_bytes_per_token=pre_reduced_bytes_per_token,
        pre_reduced_activation_sf_offset=pre_reduced_sf_offset,
        pre_reduced_activation_sf_bytes_per_token=(pre_reduced_sf_bytes_per_token),
        local_workspace_zero_bytes=int(local_zero),
        shared_workspace_zero_bytes=int(shared_zero),
        dfc2_recompute=config.dfc2_recompute,
        dfc2_col_output=config.dfc2_col_output,
        enable_grad_y2_col_quant=config.enable_grad_y2_col_quant,
    )


def _layout_signature(inputs: Mxfp8BackwardLaunchInputs) -> tuple:
    tensors = tuple(value for value in inputs.__dict__.values() if isinstance(value, torch.Tensor))
    return tuple((tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype) for tensor in tensors)


def build_backward_runtime_kwargs(
    inputs: Mxfp8BackwardLaunchInputs,
    resources: PreparedResources,
    *,
    weight_storage_mode: str = "contiguous",
) -> dict[str, Any]:
    import cuda.bindings.driver as cuda

    stream = resources.runtime.current_stream()
    if weight_storage_mode == "contiguous":
        convert_weight = _to_cute
    elif weight_storage_mode == "discrete":
        convert_weight = _to_discrete_ptr_table
    else:
        raise ValueError("weight_storage_mode must be 'contiguous' or 'discrete', " f"got {weight_storage_mode!r}")
    return {
        "grad_out": _to_cute(inputs.grad_out),
        "grad_out_sf": _to_cute(inputs.grad_out_sf),
        "topk_idx": _to_cute(inputs.topk_idx),
        "topk_weights": _to_cute(inputs.topk_weights, assumed_align=4),
        "fc1_weight": convert_weight(inputs.fc1_weight),
        "fc1_weight_sf": convert_weight(inputs.fc1_weight_sf),
        "fc2_weight": convert_weight(inputs.fc2_weight),
        "fc2_weight_sf": convert_weight(inputs.fc2_weight_sf),
        "beta": _to_cute(inputs.beta, assumed_align=4),
        "fc1_preact": _to_cute(
            inputs.fc1_preact,
            assumed_align=128,
            dynamic_layout=False,
        ),
        "output_activation": _to_cute(inputs.output_activation),
        "overflow_flag": _to_cute(
            inputs.overflow_flag,
            assumed_align=4,
            dynamic_layout=False,
        ),
        "dprob": _to_cute(inputs.dprob, dynamic_layout=False),
        "fc1_recompute": _to_cute(
            inputs.fc1_recompute,
            assumed_align=128,
            dynamic_layout=False,
        ),
        "fc1_recompute_sf": _to_cute(
            inputs.fc1_recompute_sf,
            assumed_align=128,
            dynamic_layout=False,
        ),
        "fc1_col_output": _to_cute(
            inputs.fc1_col_output,
            assumed_align=128,
            dynamic_layout=False,
        ),
        "fc1_col_output_sf": _to_cute(
            inputs.fc1_col_output_sf,
            assumed_align=128,
            dynamic_layout=False,
        ),
        "grad_y2": _to_cute(
            inputs.grad_y2,
            assumed_align=128,
            dynamic_layout=False,
        ),
        "grad_y2_sf": _to_cute(
            inputs.grad_y2_sf,
            dynamic_layout=False,
        ),
        "local_workspace": _to_cute_ptr(inputs.local_workspace),
        "shared_workspace": _to_cute_ptr(inputs.shared_workspace),
        "peer_rank_ptr_mapper_host": (resources.workspace.peer_mapping.to_sym_buffer_host()),
        "stream": cuda.CUstream(stream.cuda_stream),
    }


def compile_backward_or_get(
    prepared: PreparedMxfp8BackwardKernel,
    inputs: Mxfp8BackwardLaunchInputs,
    resources: PreparedResources,
) -> CompiledMxfp8BackwardKernel:
    signature = _layout_signature(inputs)
    key = prepared.config.compile_key(
        prepared.device,
        prepared.architecture,
        signature,
    )
    if prepared.config.dgrad_optimization == "sm_specialized":
        key += (prepared.kernel.sm_dfc2_role_mask,)
    with _COMPILE_LOCK:
        cached = _COMPILE_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(prepared.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MXFP8 backward kernel must be compiled before capture")
            runtime_kwargs = build_backward_runtime_kwargs(
                inputs,
                resources,
                weight_storage_mode=prepared.config.weight_storage_mode,
            )
            compiled = CompiledMxfp8BackwardKernel(
                key=key,
                callable=_compile_kernel(prepared.kernel, runtime_kwargs),
            )
        _COMPILE_CACHE[key] = compiled
        return compiled


__all__ = [
    "CompiledMxfp8BackwardKernel",
    "Mxfp8BackwardLaunchInputs",
    "PreparedMxfp8BackwardKernel",
    "build_backward_runtime_kwargs",
    "compile_backward_or_get",
    "prepare_backward_kernel",
]
