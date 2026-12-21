# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation and static TVM FFI bindings for the fused backward consumer."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any

import torch

from ..._config import ResolvedMoeEpConfig
from ..._types import MoeFormat
from .._workspace import WorkspaceViews
from ._adapter import _typed_view
from ._backward_compile import PreparedMxfp8BackwardKernel
from ._compile_common import _prepare_environment
from ._cutedsl import require_rubin_wgrad_cutedsl
from ._wgrad_compile import Mxfp8WgradVariant, build_wgrad_problem_desc, scale_view, wgrad_problems

_COMPILE_LOCK = RLock()
_COMPILE_CACHE: dict[tuple, Any] = {}


def validate_combine_wgrad(config: ResolvedMoeEpConfig, architecture: tuple[int, int]) -> None:
    public = config.public_config
    tuning = public.training_backward_tuning
    if architecture != (10, 7):
        raise NotImplementedError("Combine–WGrad requires a Rubin SM107 device")
    if public.data_path.operand_format is not MoeFormat.MXFP8:
        raise NotImplementedError("Combine–WGrad requires MXFP8 E4M3 operands")
    if (tuning.dgrad_optimization, tuning._effective_input_dedup_mode) not in {("baseline", "off"), ("rolling", "rank")}:
        raise NotImplementedError("Combine–WGrad requires baseline + off or rolling + rank backward tuning")
    if tuning.token_back_mode != "epi_warps":
        raise ValueError("enable_combine_wgrad conflicts with an explicit token_back_mode override")
    if public.training_weight_storage_mode.value != "contiguous":
        raise NotImplementedError("Combine–WGrad requires contiguous native training weights")
    if public.parallel.drop_on_overflow:
        raise ValueError("enable_combine_wgrad requires drop_on_overflow=False")
    if not 1 <= config.topology.ep_size <= 8:
        raise NotImplementedError("Combine–WGrad supports up to eight EP ranks in one NVLink domain")
    if public.model.hidden_size % 512 or public.model.intermediate_size % 512:
        raise NotImplementedError("Combine–WGrad requires hidden_size and intermediate_size to be multiples of 512")
    require_rubin_wgrad_cutedsl()
    from cutlass.base_dsl.version_info import CUDA_VERSION

    compiler = (CUDA_VERSION.major, CUDA_VERSION.minor)
    if compiler < (13, 4):
        raise RuntimeError(f"Combine–WGrad on Rubin requires a CuTe DSL CUDA compiler >=13.4; loaded {compiler[0]}.{compiler[1]}")


@dataclass(frozen=True)
class PreparedCombineWgrad:
    producer: PreparedMxfp8BackwardKernel
    entry: Any
    resources: Any
    rows_offset: int
    metadata_offset: int
    counts_offset: int

    @property
    def landing_bytes(self) -> int:
        config = self.producer.config
        return config.max_tokens_per_rank * config.top_k * self.resources.row_bytes

    def abi(self) -> dict:
        return {
            "name": self.entry.name(),
            "mapper_offset_count": self.resources.mapper_offset_count,
            "dw1_a_major": self.entry.dw1_a_major.name,
            "pool_padding": self.entry.pool_padding,
            "pool_capacity": self.producer.pool_token_capacity,
            "max_tokens_per_rank": self.producer.config.max_tokens_per_rank,
            "slots": self.entry.slots,
            "producer_offsets": [self.rows_offset, self.metadata_offset, self.counts_offset],
        }


@dataclass(frozen=True)
class CombineWgradBuffers:
    rows: torch.Tensor
    metadata: torch.Tensor
    counts: torch.Tensor
    landing: torch.Tensor
    counter: torch.Tensor
    aux: torch.Tensor
    workspace: torch.Tensor
    ends2: torch.Tensor
    mapper_args: tuple[int, ...]


def prepare_combine_wgrad(producer: PreparedMxfp8BackwardKernel) -> PreparedCombineWgrad:
    from cutlass.cute.nvgpu import OperandMajorMode

    from ..cutedsl_src.api import ImplDesc, ProblemDesc
    from ..cutedsl_src.kernel_src.rubin.training.mega.combine_wgrad.entry import RubinTrainingCombineWgrad

    config = producer.config
    _, preferred = _prepare_environment(producer.device, cluster_size=4, context="Combine–WGrad")
    slots = max(preferred, producer.launch_cluster_count // 2)
    variant = Mxfp8WgradVariant(output_dtype=torch.bfloat16, n_major=True, storage="dense", accumulate=False)
    dw1, dw2 = (
        build_wgrad_problem_desc(problem, experts=config.num_experts, token_padding=config.token_padding_block, variant=variant)
        for problem in wgrad_problems(config.hidden, config.intermediate, fused=True)
    )
    entry = RubinTrainingCombineWgrad(
        ProblemDesc({"num_topk": config.top_k, "world": config.world_size, "combine_format": config.combine_format}),
        ImplDesc({"slots": slots}),
        dw1_problem=dw1,
        dw2_problem=dw2,
    )
    kernel = producer.kernel
    if (
        (entry.experts, entry.hidden, entry.intermediate) != (config.num_experts, config.hidden, config.intermediate)
        or entry.pool_padding != config.token_padding_block
        or entry.pool_padding != config.sf_padding_block
        or entry.dw1_a_major != OperandMajorMode.MN
        or entry.quant_kind != "mxfp8_e4m3"
        or producer.pool_token_capacity != config.physical_recv_pool_size
    ):
        raise ValueError("Combine–WGrad descriptors do not match the backward producer")
    entry.validate_launch_geometry(pool_token_capacity=producer.pool_token_capacity, max_tokens_per_rank=config.max_tokens_per_rank)
    resources = entry.get_resource_requirements()
    if resources.row_bytes != kernel.combine_row_bytes:
        raise RuntimeError("Combine–WGrad producer and consumer row formats differ")
    workspace = kernel._mega_device_workspace
    rows = workspace.offset(kernel.combine_row_pool_region)
    metadata = kernel._shared_metadata_offset
    counts = workspace.offset(kernel.grad_y2_sizes_region)
    local, shared = kernel.get_workspace_sizes()
    pool = producer.pool_token_capacity
    for name, offset, length, capacity, alignment in (
        ("rows", rows, pool * resources.row_bytes, local, 16),
        ("metadata", metadata, pool * torch.int64.itemsize, shared, 8),
        ("counts", counts, config.num_experts * torch.int32.itemsize, local, 4),
    ):
        if offset < 0 or offset % alignment or offset + length > capacity:
            raise ValueError(f"Invalid Combine–WGrad producer region for {name}")
    return PreparedCombineWgrad(producer, entry, resources, rows, metadata, counts)


def bind_combine_wgrad(
    prepared: PreparedCombineWgrad,
    flat: WorkspaceViews,
    backward: WorkspaceViews,
) -> CombineWgradBuffers:
    config = prepared.producer.config
    resources = prepared.resources
    pool = prepared.producer.pool_token_capacity
    experts = config.num_experts
    rows = backward.local["kernel_local_workspace"].narrow(0, prepared.rows_offset, pool * resources.row_bytes)
    metadata = backward.symmetric["kernel_shared_workspace"].narrow(0, prepared.metadata_offset, pool * torch.int64.itemsize)
    counts = backward.local["kernel_local_workspace"].narrow(0, prepared.counts_offset, experts * torch.int32.itemsize)
    mapper = flat.peer_mapping
    offsets = mapper.offsets + (0,) * (resources.mapper_offset_count - mapper.world_size)
    return CombineWgradBuffers(
        rows=_typed_view(rows, torch.uint8, (pool, resources.row_bytes)),
        metadata=_typed_view(metadata, torch.int64, (pool,)),
        counts=_typed_view(counts, torch.int32, (experts,)),
        landing=_typed_view(flat.symmetric["combine.landing"], torch.uint8, (config.max_tokens_per_rank, config.top_k, resources.row_bytes)),
        counter=_typed_view(flat.symmetric["combine.counter"], torch.int64, (resources.counter_words,)),
        aux=_typed_view(flat.local["combine.aux"], torch.int32, (resources.aux_words,)),
        workspace=flat.local["combine.workspace"],
        ends2=_typed_view(flat.local["combine.ends2"], torch.int32, (experts,)),
        mapper_args=(mapper.base_address, *offsets, mapper.rank),
    )


def compile_combine_wgrad_or_get(prepared: PreparedCombineWgrad):
    producer, entry = prepared.producer, prepared.entry
    config = producer.config
    key = (producer.device, config, producer.pool_token_capacity, entry.slots, entry.name(), prepared.resources.mapper_offset_count)
    with _COMPILE_LOCK:
        if key not in _COMPILE_CACHE:
            _COMPILE_CACHE[key] = entry.aot_compile(pool_token_capacity=producer.pool_token_capacity, max_tokens_per_rank=config.max_tokens_per_rank)
        return _COMPILE_CACHE[key]


def build_combine_wgrad_args(prepared, buffers, fc1_a, fc1_sfa, ends1, out, gradients, tokens, stream):
    import cuda.bindings.driver as cuda

    config = prepared.producer.config
    pool = prepared.producer.pool_token_capacity
    return (
        fc1_a.T,
        out.fc1_b,
        scale_view(fc1_sfa, config.hidden, pool),
        scale_view(out.fc1_sfb, 2 * config.intermediate, pool),
        gradients.fc1,
        ends1,
        out.fc2_a.T,
        out.fc2_b,
        scale_view(out.fc2_sfa, config.intermediate, pool),
        scale_view(out.fc2_sfb, config.hidden, pool),
        gradients.fc2,
        buffers.ends2,
        buffers.rows,
        buffers.metadata,
        buffers.counts,
        buffers.landing,
        buffers.counter,
        buffers.aux,
        out.grad_activation,
        buffers.workspace.data_ptr(),
        tokens,
        *buffers.mapper_args,
        cuda.CUstream(stream.cuda_stream),
    )


def launch_combine_wgrad(prepared, compiled, buffers, args):
    config = prepared.producer.config
    padding = config.token_padding_block
    ends2 = buffers.ends2
    torch.add(buffers.counts, padding - 1, out=ends2)
    torch.div(ends2, padding, rounding_mode="floor", out=ends2)
    ends2.mul_(padding)
    torch.cumsum(ends2, dim=0, out=ends2)
    compiled(*args)
