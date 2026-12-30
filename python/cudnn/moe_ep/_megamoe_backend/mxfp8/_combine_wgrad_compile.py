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
from ._combine_common import bind_combine_views, producer_offsets
from ._backward_compile import PreparedMxfp8BackwardKernel
from ._compile_common import _prepare_environment
from ._cutedsl import require_rubin_wgrad_cutedsl
from ._wgrad_compile import scale_view

_COMPILE_LOCK = RLock()
_COMPILE_CACHE: dict[tuple, Any] = {}


def validate_combine_wgrad(config: ResolvedMoeEpConfig, architecture: tuple[int, int]) -> None:
    public = config.public_config
    tuning = public.training_backward_tuning
    if architecture != (10, 7):
        raise NotImplementedError("Combine–WGrad requires a Rubin SM107 device")
    if public.data_path.operand_format is not MoeFormat.MXFP8:
        raise NotImplementedError("Combine–WGrad requires MXFP8 E4M3 operands")
    if (tuning.dgrad_optimization, tuning._effective_input_dedup_mode) not in {
        ("baseline", "off"),
        ("rolling", "rank"),
        ("sm_specialized", "off"),
        ("sm_specialized", "rank"),
    }:
        raise NotImplementedError("Combine–WGrad requires baseline + off or rolling + rank backward tuning, or sm_specialized")
    if tuning.token_back_mode != "epi_warps":
        raise ValueError("enable_combine_wgrad conflicts with an explicit token_back_mode override")
    if public.training_weight_storage_mode.value != "contiguous":
        raise NotImplementedError("Combine–WGrad requires contiguous native training weights")
    if public.parallel.drop_on_overflow:
        raise ValueError("enable_combine_wgrad requires drop_on_overflow=False")
    if public.model.hidden_size % 512 or public.model.intermediate_size % 512:
        raise NotImplementedError("Combine–WGrad requires hidden_size and intermediate_size to be multiples of 512")
    require_rubin_wgrad_cutedsl()
    from cutlass.base_dsl.version_info import CUDA_VERSION

    compiler = (CUDA_VERSION.major, CUDA_VERSION.minor)
    if compiler < (13, 4):
        raise RuntimeError(f"Combine–WGrad on Rubin requires a CuTe DSL CUDA compiler >=13.4; loaded {compiler[0]}.{compiler[1]}")


@dataclass(frozen=True)
class CombineWgradResources:
    row_bytes: int
    counter_words: int
    aux_words: int
    workspace_bytes: int


@dataclass(frozen=True)
class PreparedCombineWgrad:
    producer: PreparedMxfp8BackwardKernel
    entry: Any
    resources: CombineWgradResources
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
            "binding": "dynamic_dx_nested_mapper_v1",
            "mapper_offset_count": self.entry.world_size,
            "resources": vars(self.resources),
            "zero_prefix": self.entry.require_zero_workspace_leading_bytes,
            "dw1_a_major": self.entry.dw1_a_major_mode.name,
            "pool_padding": self.entry.token_padding_block,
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
    mapper_args: tuple[int, tuple[int, ...], int]


def _validate_launch_geometry(entry, pool: int, max_tokens: int) -> None:
    from ..cutedsl_src.kernel_src.schedulers.work_id_claim import WorkIdExhaustedSentinel

    if type(pool) is not int or pool <= 0 or pool % entry.token_padding_block:
        raise ValueError("Combine–WGrad pool must be a positive multiple of token_padding_block")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("Combine–WGrad requires positive max_tokens_per_rank")
    # Dynamic AOT has no capacity arguments. Reserve terminal work claims by all CTAs.
    push = entry.push
    ctas = 4 * entry.slots
    terminal = ctas * push.warps * push.plan.chains_per_warp * push.plan.CHUNK_ROWS
    if max_tokens * entry.hidden_size >= 1 << 31 or pool + terminal >= 1 << 31 or entry.wgrad.scheduler.ticket_count + ctas >= WorkIdExhaustedSentinel:
        raise ValueError("Combine–WGrad geometry exceeds the device work counter range")


def prepare_combine_wgrad(producer: PreparedMxfp8BackwardKernel) -> PreparedCombineWgrad:
    from cutlass.cute.nvgpu import OperandMajorMode

    from ..cutedsl_src.api import ImplDesc, ProblemDesc
    from ..cutedsl_src.kernel_src.rubin.training.mega.combine_wgrad.kernel import CombineWgradKernel
    from ..cutedsl_src.quant_def import CombineFormat

    config = producer.config
    _, preferred = _prepare_environment(producer.device, cluster_size=4, context="Combine–WGrad")
    slots = max(preferred, producer.launch_cluster_count // 2)
    entry = CombineWgradKernel(
        ProblemDesc(
            dict(
                expert_count=config.num_experts * config.world_size,
                world_size=config.world_size,
                hidden_size=config.hidden,
                intermediate_gateup_size=2 * config.intermediate,
                topk=config.top_k,
                quant_kind="mxfp8_e4m3",
                combine_format=CombineFormat.parse(config.combine_format),
                # FE stores FC1 A as contiguous token rows, then binds its transpose.
                dw1_a_major_mode=OperandMajorMode.MN,
            )
        ),
        ImplDesc(dict(token_padding_block=config.token_padding_block, launch_cluster_count=slots)),
    )
    if (
        (entry.num_experts_per_rank, entry.hidden_size, entry.intermediate_downproj_size) != (config.num_experts, config.hidden, config.intermediate)
        or entry.token_padding_block != config.token_padding_block
        or entry.token_padding_block != config.sf_padding_block
        or entry.dw1_a_major_mode != OperandMajorMode.MN
        or entry.quant_kind != "mxfp8_e4m3"
        or producer.pool_token_capacity != config.physical_recv_pool_size
    ):
        raise ValueError("Combine–WGrad descriptors do not match the backward producer")
    _validate_launch_geometry(entry, producer.pool_token_capacity, config.max_tokens_per_rank)
    resources = CombineWgradResources(entry.push.row_bytes, entry.counter_words, entry.aux_words, entry.get_workspace_size())
    # The local slab is zeroed once on allocation. Later launches reuse live sync state.
    if not 0 <= entry.require_zero_workspace_leading_bytes <= resources.workspace_bytes:
        raise ValueError("Invalid Combine–WGrad workspace zero prefix")
    rows, metadata, counts = producer_offsets(producer, resources.row_bytes)
    return PreparedCombineWgrad(producer, entry, resources, rows, metadata, counts)


def bind_combine_wgrad(
    prepared: PreparedCombineWgrad,
    flat: WorkspaceViews,
    backward: WorkspaceViews,
) -> CombineWgradBuffers:
    resources = prepared.resources
    experts = prepared.producer.config.num_experts
    mapper = flat.peer_mapping
    if mapper.world_size != prepared.entry.world_size or len(mapper.offsets) != mapper.world_size:
        raise ValueError("Combine–WGrad peer mapping does not match EP group")
    workspace = flat.local["combine.workspace"]
    if workspace.data_ptr() % 128 or workspace.nbytes < resources.workspace_bytes:
        raise ValueError("Invalid Combine–WGrad workspace size or alignment")
    return CombineWgradBuffers(
        **bind_combine_views(prepared, flat, backward),
        workspace=workspace,
        ends2=_typed_view(flat.local["combine.ends2"], torch.int32, (experts,)),
        mapper_args=mapper.to_sym_buffer_host(),
    )


def compile_combine_wgrad_or_get(prepared: PreparedCombineWgrad):
    producer, entry = prepared.producer, prepared.entry
    config = producer.config
    key = (producer.device, config, producer.pool_token_capacity, entry.slots, entry.name(), entry.world_size)
    with _COMPILE_LOCK:
        if key not in _COMPILE_CACHE:
            _COMPILE_CACHE[key] = entry.aot_compile()
        return _COMPILE_CACHE[key]


def build_combine_wgrad_args(prepared, buffers, fc1_a, fc1_sfa, ends1, out, gradients, grad_activation, stream):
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
        # Only dX carries local T. Peers can write the entire Tmax landing region.
        grad_activation,
        buffers.workspace.data_ptr(),
        buffers.mapper_args,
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
