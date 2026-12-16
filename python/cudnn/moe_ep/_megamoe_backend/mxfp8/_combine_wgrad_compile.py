# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparation and static TVM FFI bindings for the fused backward consumer."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any

import torch

from ..._config import ResolvedMoeEpConfig
from ..._math import round_up
from ..._types import MoeFormat
from .._workspace import WorkspaceViews
from ._adapter import _typed_view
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
    rows_offset: int
    metadata_offset: int
    counts_offset: int

    @property
    def landing_bytes(self) -> int:
        config = self.producer.config
        return config.max_tokens_per_rank * config.top_k * self.entry.fused.push.row_bytes

    def abi(self) -> dict:
        fused = self.entry.fused
        return {
            "name": self.entry.name(),
            "mapper_offset_count": self.entry.mapper_offset_count,
            "dw1_a_major": "MN",
            "slots": fused.slots,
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

    from ..cutedsl_src.kernel_src.rubin.training.mega.combine_wgrad.entry import RubinTrainingCombineWgrad
    from ..cutedsl_src.kernel_src.schedulers.work_id_claim import WorkIdExhaustedSentinel

    config = producer.config
    _, preferred = _prepare_environment(producer.device, cluster_size=4, context="Combine–WGrad")
    slots = max(preferred, producer.launch_cluster_count // 2)
    entry = RubinTrainingCombineWgrad(
        experts=config.num_experts,
        hidden=config.hidden,
        intermediate=config.intermediate,
        num_topk=config.top_k,
        world=config.world_size,
        quant_kind="mxfp8_e4m3",
        combine_format=config.combine_format,
        pool_padding=config.token_padding_block,
        slots=slots,
        dw1_a_major_mode=OperandMajorMode.MN,
    )
    fused = entry.fused
    kernel = producer.kernel
    if fused.push.row_bytes != kernel.combine_row_bytes:
        raise RuntimeError("Combine–WGrad producer and consumer row formats differ")
    # Include room for terminal claims by all CTAs and all Push chains.
    if (
        max(
            config.max_tokens_per_rank * config.hidden,
            producer.pool_token_capacity + 4 * slots * fused.push.warps * fused.push.plan.chains_per_warp * fused.push.plan.CHUNK_ROWS,
        )
        >= 1 << 31
        or fused.wgrad.scheduler.ticket_count + 4 * slots >= WorkIdExhaustedSentinel
    ):
        raise ValueError("Combine–WGrad geometry exceeds the device work counter range")
    workspace = kernel._mega_device_workspace
    return PreparedCombineWgrad(
        producer,
        entry,
        workspace.offset(kernel.combine_row_pool_region),
        kernel._shared_metadata_offset,
        workspace.offset(kernel.grad_y2_sizes_region),
    )


def bind_combine_wgrad(
    prepared: PreparedCombineWgrad,
    flat: WorkspaceViews,
    backward: WorkspaceViews,
) -> CombineWgradBuffers:
    config = prepared.producer.config
    fused = prepared.entry.fused
    pool = prepared.producer.pool_token_capacity
    experts = config.num_experts
    rows = backward.local["kernel_local_workspace"].narrow(0, prepared.rows_offset, pool * fused.push.row_bytes)
    metadata = backward.symmetric["kernel_shared_workspace"].narrow(0, prepared.metadata_offset, pool * torch.int64.itemsize)
    counts = backward.local["kernel_local_workspace"].narrow(0, prepared.counts_offset, experts * torch.int32.itemsize)
    mapper = flat.peer_mapping
    offsets = mapper.offsets + (0,) * (prepared.entry.mapper_offset_count - mapper.world_size)
    return CombineWgradBuffers(
        rows=_typed_view(rows, torch.uint8, (pool, fused.push.row_bytes)),
        metadata=_typed_view(metadata, torch.int64, (pool,)),
        counts=_typed_view(counts, torch.int32, (experts,)),
        landing=_typed_view(flat.symmetric["combine.landing"], torch.uint8, (config.max_tokens_per_rank, config.top_k, fused.push.row_bytes)),
        counter=_typed_view(flat.symmetric["combine.counter"], torch.int64, (fused.counter_words,)),
        aux=_typed_view(flat.local["combine.aux"], torch.int32, (fused.aux_words,)),
        workspace=flat.local["combine.workspace"],
        ends2=_typed_view(flat.local["combine.ends2"], torch.int32, (experts,)),
        mapper_args=(mapper.base_address, *offsets, mapper.rank),
    )


def compile_combine_wgrad_or_get(prepared: PreparedCombineWgrad):
    import cutlass
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
    from cutlass.cute.typing import AddressSpace

    producer, entry = prepared.producer, prepared.entry
    config, fused = producer.config, entry.fused
    key = (producer.device, config, producer.pool_token_capacity, fused.slots)
    with _COMPILE_LOCK:
        if key in _COMPILE_CACHE:
            return _COMPILE_CACHE[key]

        def tensor(dtype, shape, order=None, alignment=16):
            return make_fake_compact_tensor(dtype, shape, stride_order=order, assumed_align=alignment)

        experts = config.num_experts
        hidden, intermediate = config.hidden, config.intermediate
        pool = producer.pool_token_capacity
        data, scale = cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU
        i32, i64 = cutlass.Int32, cutlass.Int64

        def operands(m, n, b_order):
            return (
                tensor(data, (m, pool), (0, 1)),
                tensor(data, (pool, n), b_order),
                tensor(scale, (round_up(m, 128), pool // 32), (1, 0)),
                tensor(scale, (round_up(n, 128), pool // 32), (1, 0)),
                tensor(cutlass.BFloat16, (experts, m, n), (2, 1, 0)),
                tensor(i32, (experts,), alignment=4),
            )

        u8 = cutlass.Uint8
        tmax, row_bytes = config.max_tokens_per_rank, fused.push.row_bytes
        compiled = entry.aot_compile(
            *operands(hidden, 2 * intermediate, (1, 0)),
            *operands(intermediate, hidden, (0, 1)),
            tensor(u8, (pool, row_bytes), (1, 0)),
            tensor(i64, (pool,), alignment=8),
            tensor(i32, (experts,), alignment=4),
            tensor(u8, (tmax, config.top_k, row_bytes), (2, 1, 0)),
            tensor(i64, (fused.counter_words,), alignment=8),
            tensor(i32, (fused.aux_words,), alignment=4),
            tensor(cutlass.BFloat16, (tmax, hidden), (1, 0)),
            make_ptr(u8, 128, AddressSpace.gmem, assumed_align=128),
            i32(0),
            *(i64(0) for _ in range(1 + entry.mapper_offset_count)),
            i32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
        )
        _COMPILE_CACHE[key] = compiled
        return compiled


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
