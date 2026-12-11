# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rubin CTA-Sp shared forward preparation and launch."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ..._backend import training_preflight
from ..._config import ResolvedMoeEpConfig
from ..._tuning import _DEFAULT_SHARED_EXPERT_TOKEN_BACK_WARPS, MoeEpTuningConfig
from ..._types import MoeEpNativeForwardWeights, MoeEpTrainingForwardOutputs, MoeFormat
from .._runtime import _runtime_debug
from ._compile import PreparedMxfp8Kernel, prepare_environment, prepare_kernel, prepare_mixed_cga_launch
from ._config import Mxfp8KernelConfig
from ._cutedsl import _public_cutedsl_version
from ._fingerprint import build_kernel_fingerprint
from ._launch import _to_cute, _to_cute_ptr

if TYPE_CHECKING:
    from ._adapter import Mxfp8LaunchInputs
    from ._training_resources import Mxfp8TrainingExecutionViews, _Mxfp8TrainingState


def prepare_shared_forward(resolved: ResolvedMoeEpConfig, device: torch.device) -> PreparedMxfp8Kernel:
    public = resolved.public_config
    if torch.cuda.get_device_capability(device) != (10, 7) or resolved.topology.ep_size not in (4, 32):
        raise NotImplementedError("enable_shared_expert requires a Rubin SM107 EP4 or EP32 group")
    if public.data_path.combine_format is not MoeFormat.BF16:
        raise NotImplementedError("enable_shared_expert requires BF16 combine")
    if public.training_weight_storage_mode.value != "contiguous":
        raise NotImplementedError("enable_shared_expert requires contiguous native weights")
    requested_tuning = public.training_forward_tuning
    if requested_tuning != MoeEpTuningConfig(shared_expert_token_back_warps=requested_tuning.shared_expert_token_back_warps):
        raise ValueError("enable_shared_expert accepts only shared_expert_token_back_warps in training_forward_tuning")
    if public.model.hidden_size % 256:
        raise NotImplementedError("enable_shared_expert requires hidden_size divisible by 256")
    version = _public_cutedsl_version()
    if version is None or version.split("+", 1)[0] != "4.8.1":
        raise NotImplementedError(f"enable_shared_expert requires CuTe DSL 4.8.1, found {version or 'no public DSL'}")
    from cutlass.base_dsl.version_info import CUDA_VERSION

    if CUDA_VERSION.major != 13:
        raise NotImplementedError(f"enable_shared_expert requires the CuTe DSL CUDA 13 compiler, found {CUDA_VERSION}")

    architecture, fallback_clusters = prepare_environment(device)
    mixed = prepare_mixed_cga_launch(device, fallback_max_active_clusters=fallback_clusters)
    if not mixed.fallback_cluster_count:
        raise NotImplementedError("enable_shared_expert requires a mixed-CGA launch with fallback clusters")
    tuning = replace(
        public.training_forward_tuning, scheduling="atomic", mixed_cga=True, token_back_mode="standalone_warps", epi_flag_batch=(4, 2), token_in_flag_batch=1
    )
    tuned = replace(resolved, public_config=replace(public, training_forward_tuning=tuning))
    config = Mxfp8KernelConfig.for_training_forward(tuned, launch_cluster_count=mixed.launch_cluster_count, mixed_cga_launch=mixed)
    return prepare_kernel(
        resolved,
        replace(config, group_hint=384),
        device,
        architecture=architecture,
        shared_expert_token_back_warps=requested_tuning.shared_expert_token_back_warps or _DEFAULT_SHARED_EXPERT_TOKEN_BACK_WARPS,
    )


def _stage_shared_scale(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copy the transport's row scales into the shared GEMM's blocked atom view."""

    rows, columns = src.shape
    row_blocks, column_blocks = rows // 128, columns // 4
    plain = src.view(torch.uint8).view(row_blocks, 4, 32, column_blocks, 4)
    blocked = dst.view(torch.uint8).view(row_blocks, column_blocks, 32, 4, 4)
    blocked.permute(0, 3, 2, 1, 4).copy_(plain)


def launch_shared_forward(
    state: _Mxfp8TrainingState,
    execution: Mxfp8TrainingExecutionViews,
    inputs: Mxfp8LaunchInputs,
    shared_weights: MoeEpNativeForwardWeights,
    out: MoeEpTrainingForwardOutputs,
) -> None:
    import cuda.bindings.driver as cuda

    prepared = state.forward_prepared
    entry = prepared.shared_expert
    workspace = execution.forward.workspace
    mapping = workspace.peer_mapping
    offsets = mapping.offsets + (0,) * (entry.mapper_offset_count - mapping.world_size)
    addresses = (mapping.base_address, *offsets)
    stream = cuda.CUstream(execution.forward.runtime.current_stream().cuda_stream)
    weights = inputs.weights
    assert execution.shared_scale is not None and execution.shared_output is not None
    assert out.shared_fc1_preact is not None and out.shared_fc1_a is not None and out.shared_fc1_sfa is not None
    assert inputs.fc1_c is not None and inputs.col_quant_data is not None and inputs.col_quant_sf is not None
    _stage_shared_scale(inputs.activation_sf, execution.shared_scale)
    dynamic = (
        inputs.activation,
        inputs.activation_sf,
        inputs.topk_indices,
        inputs.topk_scores,
        weights.fc1_weight,
        weights.fc1_weight_sf,
        weights.fc2_weight,
        weights.fc2_weight_sf,
        inputs.activation,
        execution.shared_scale,
        shared_weights.fc1.payload,
        shared_weights.fc1.scale,
        shared_weights.fc2.payload,
        shared_weights.fc2.scale,
        inputs.output_data,
        execution.shared_output,
    )
    saved = (
        inputs.fc1_c,
        out.shared_fc1_preact,
        inputs.col_quant_data,
        inputs.col_quant_sf,
        out.shared_fc1_a,
        out.shared_fc1_sfa.view(torch.uint8),
    )
    bindings = (
        *(_to_cute(tensor, assumed_align=4 if index == 3 else 16, dynamic_layout=index != 9) for index, tensor in enumerate(dynamic)),
        *(_to_cute(tensor, assumed_align=128, dynamic_layout=False) for tensor in saved),
        _to_cute(inputs.overflow_flag, assumed_align=4, dynamic_layout=False),
        _to_cute_ptr(inputs.local_workspace, assumed_align=entry.workspace_layout[0][1]),
        _to_cute_ptr(inputs.shared_workspace, assumed_align=entry.workspace_layout[1][1]),
    )
    if state.shared_compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("shared expert forward must be compiled before CUDA Graph capture")
        from cutlass.cutlass_dsl import Int32, Int64

        with training_preflight(state.resolved_config, device=state.device, stage="compile shared expert forward"):
            compiled = entry.aot_compile(*bindings, Int32(inputs.token_count), *(Int64(address) for address in addresses), Int32(mapping.rank), stream)
            layout = tuple((tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype) for tensor in (*dynamic, *saved))
            fingerprint = build_kernel_fingerprint(prepared, layout)
        state.shared_compiled = compiled
        _runtime_debug("training-forward.shared-compilation", fingerprint=fingerprint)
    state.shared_compiled(*bindings, inputs.token_count, *addresses, mapping.rank, stream)
