# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process JIT cache for the vendored MegaMoE MXFP8 forward kernels."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any

import torch

from ..._config import ResolvedMoeEpConfig, _fits_rank_dedup, _required_padded_rows
from .._plan import PreparedResources
from .._workspace import WorkspaceRequirements
from ._adapter import Mxfp8LaunchInputs
from ._arch import architecture_for
from ._compile_common import _compile_kernel, _prepare_environment
from ._config import (
    MXFP8_CLUSTER_SHAPE_MNK,
    MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK,
    Mxfp8KernelConfig,
    Mxfp8MixedCgaLaunch,
    resolve_mixed_cga_launch,
)
from ._fingerprint import build_kernel_fingerprint
from ._launch import build_runtime_kwargs, layout_signature


@dataclass(frozen=True)
class PreparedMxfp8Kernel:
    config: Mxfp8KernelConfig
    device: torch.device
    architecture: tuple[int, int]
    kernel: Any
    launch_cluster_count: int
    workspace_requirements: WorkspaceRequirements
    pool_token_capacity: int
    col_quant_data_rows: int
    col_quant_sf_elements: int
    token_src_metadata_offset: int
    token_src_metadata_bytes: int
    col_quant_sizes_offset: int | None
    col_quant_sizes_bytes: int
    pre_reduced_activation_offset: int | None
    pre_reduced_activation_bytes_per_token: int
    pre_reduced_activation_sf_offset: int | None
    pre_reduced_activation_sf_bytes_per_token: int
    local_workspace_zero_bytes: int
    shared_workspace_zero_bytes: int
    shared_expert: Any = None
    backward_state_offset: int | None = None


@dataclass(frozen=True)
class CompiledMxfp8Kernel:
    key: tuple
    callable: Any
    fingerprint: dict[str, Any]


_COMPILE_LOCK = threading.RLock()
_COMPILE_CACHE: dict[tuple, CompiledMxfp8Kernel] = {}
_TOKEN_SRC_METADATA_REGION = "nvlink.token_comm.token_src_metadata"
_PRE_REDUCED_ACTIVATION_REGION = "nvlink.token_comm.pre_reduced_activation"
_PRE_REDUCED_ACTIVATION_SF_REGION = "nvlink.token_comm.pre_reduced_activation_sf"


def prepare_environment(
    device: torch.device,
    *,
    batch_invariant: bool = False,
) -> tuple[tuple[int, int], int]:
    """Query the device environment before constructing a final config."""

    cluster_size = MXFP8_CLUSTER_SHAPE_MNK[0] * MXFP8_CLUSTER_SHAPE_MNK[1]
    return _prepare_environment(
        device,
        cluster_size=cluster_size,
        context="forward",
        batch_invariant=batch_invariant,
    )


def prepare_mixed_cga_launch(
    device: torch.device,
    *,
    fallback_max_active_clusters: int,
) -> Mxfp8MixedCgaLaunch:
    """Query resident 4-CTA clusters and split the device for mixed CGA."""

    _, preferred_max_active_clusters = _prepare_environment(
        device,
        cluster_size=MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK[0] * MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK[1],
        context="forward mixed CGA",
    )
    return resolve_mixed_cga_launch(
        preferred_max_active_clusters=preferred_max_active_clusters,
        fallback_max_active_clusters=fallback_max_active_clusters,
    )


def _pre_reduced_workspace_metadata(
    device_workspace: Any,
    config: Mxfp8KernelConfig,
    shared_bytes: int,
) -> tuple[int | None, int]:
    """Describe the standalone combine plane."""
    region = device_workspace.region(_PRE_REDUCED_ACTIVATION_REGION)
    if region.buffer_space != "shared":
        raise RuntimeError("MegaMoE pre_reduced_activation must reside in shared workspace")
    offset = int(device_workspace.offset(_PRE_REDUCED_ACTIVATION_REGION))
    nbytes = int(device_workspace.nbytes(_PRE_REDUCED_ACTIVATION_REGION))
    wire_bits_per_element = {
        "bf16": 16,
        "32e4m3xe8m0": 8,
    }
    try:
        element_bits = wire_bits_per_element[config.combine_format]
    except KeyError as exc:
        raise ValueError(f"unsupported combine wire format {config.combine_format!r}") from exc
    wire_bits_per_token = config.top_k * config.hidden * element_bits
    if wire_bits_per_token % 8:
        raise RuntimeError("combine wire row is not byte aligned")
    bytes_per_token = wire_bits_per_token // 8
    expected_bytes = config.max_tokens_per_rank * bytes_per_token
    if nbytes != expected_bytes:
        raise RuntimeError(
            "MegaMoE pre_reduced_activation size does not match " f"combine_format={config.combine_format!r}: {nbytes} bytes, " f"expected {expected_bytes}"
        )
    if offset + nbytes > shared_bytes:
        raise RuntimeError("MegaMoE pre_reduced_activation region exceeds shared workspace")
    return offset, bytes_per_token


def _pre_reduced_sf_workspace_metadata(
    device_workspace: Any,
    config: Mxfp8KernelConfig,
    shared_bytes: int,
) -> tuple[int | None, int]:
    """Describe the standalone quantized-combine scale plane, if present."""
    if config.combine_format == "bf16":
        return None, 0

    region = device_workspace.region(_PRE_REDUCED_ACTIVATION_SF_REGION)
    if region.buffer_space != "shared":
        raise RuntimeError("MegaMoE pre_reduced_activation_sf must reside in shared workspace")
    offset = int(device_workspace.offset(_PRE_REDUCED_ACTIVATION_SF_REGION))
    nbytes = int(device_workspace.nbytes(_PRE_REDUCED_ACTIVATION_SF_REGION))
    if nbytes % config.max_tokens_per_rank:
        raise RuntimeError("MegaMoE pre_reduced_activation_sf size is not token aligned")
    if offset + nbytes > shared_bytes:
        raise RuntimeError("MegaMoE pre_reduced_activation_sf region exceeds shared workspace")
    return offset, nbytes // config.max_tokens_per_rank


def prepare_kernel(
    resolved_config: ResolvedMoeEpConfig,
    config: Mxfp8KernelConfig,
    device: torch.device,
    *,
    architecture: tuple[int, int],
    shared_expert_token_back_warps: int | None = None,
    backward_state_bytes: int = 0,
) -> PreparedMxfp8Kernel:
    """Instantiate the kernel and derive exact allocation requirements."""

    from ..cutedsl_src.quant_def import CombineFormat
    from ._formats import operand_dtype, operand_quant_kind, weight_operand_dtype

    kernel_architecture = architecture_for(architecture, batch_invariant=config.batch_invariant)
    if config.operand_format._is_w4a8 and not kernel_architecture.supports_w4a8:
        raise NotImplementedError(f"MoeEp MegaMoE operand_format='mxfp4_mxfp8' is not supported on {kernel_architecture.name}")
    kernel_class = kernel_architecture.forward_kernel_class()

    options = dict(
        mma_tiler_mnk=config.mma_tiler_mnk,
        cluster_shape_mnk=config.cluster_shape_mnk,
        use_2cta_instrs=config.use_2cta_instrs,
        group_hint=config.group_hint,
        token_padding_block=config.token_padding_block,
        sf_padding_block=config.sf_padding_block,
        load_balance_mode=config.load_balance_mode,
        force_static_sched=config.force_static_sched,
        clc_bundle_size=config.clc_bundle_size,
        num_sched_stages=config.num_sched_stages,
        sf_vec_size=config.sf_vec_size,
        launch_cluster_count=config.launch_cluster_count,
        drop_on_overflow=config.kernel_drop_on_overflow,
        token_back_mode=config.token_back_mode,
        epi_flag_batch=config.epi_flag_batch,
        flag_batch=config.flag_batch,
        generate_c=config.generate_c,
        act_func=config.act_func,
        fc2_use_bulk=config.fc2_use_bulk,
        enable_col_quant=config.enable_col_quant,
        weight_storage_mode=config.weight_storage_mode,
        **(
            {"weight_dtype": weight_operand_dtype(config.operand_format), "bf16_swiglu_io": config.bf16_swiglu_io, "rank_bf16": config.rank_bf16}
            if config.operand_format._is_w4a8
            else {}
        ),
    )
    if config.fc2_tma_stages is not None:
        options["fc2_tma_stages"] = config.fc2_tma_stages
    schedule_kwargs = dict(
        schedule_mode=config.schedule_mode,
        fallback_cluster_shape_mn=config.fallback_cluster_shape_mn,
        preferred_cluster_count=config.preferred_cluster_count,
        fallback_cluster_count=config.fallback_cluster_count,
    )
    if config.fc1_pass != "save" and (not config.operand_format._is_w4a8 or config.schedule_mode != "phase_interleave"):
        raise ValueError("FC1 checkpointing requires W4A8 phase_interleave")
    if config.fc1_ring_slots and config.schedule_mode != "phase_interleave":
        raise ValueError("fc1_ring_slots requires phase_interleave training forward")
    if kernel_architecture.supports_forward_schedule_options:
        options.update({name: value for name, value in schedule_kwargs.items() if value is not None})
        # The fused requantizer writes K-major columns. FE WGrad needs token-major rows.
        options["fuse_routed_col_quant"] = False
        if config.generate_c and not config.batch_invariant and shared_expert_token_back_warps is None:
            # Backward reconstructs the route order to read saved FC1 rows. Match its
            # router geometry even when forward would automatically use smaller CTAs.
            options["router_max_cta_capacity"] = None
    elif (
        kernel_architecture.supports_forward_phase_interleave
        and config.schedule_mode == "phase_interleave"
        and config.fallback_cluster_shape_mn is None
        and config.preferred_cluster_count is None
        and config.fallback_cluster_count is None
    ):
        # Blackwell forward rolling phase-interleave bundle: deferred consumer
        # admission, M16 FC2 traversal, direct FC1/C stores for deeper A/B
        # pipelining (5x6), warpgroup register rebalance, and rank input dedup
        # when the full padded routes fit and the pool meets the FE limits.
        uncapped_recv = config.max_recv_size_per_rank
        padded_rows = _required_padded_rows(uncapped_recv, experts_per_rank=config.num_experts, padding_block=config.token_padding_block)
        sf_rows = _required_padded_rows(uncapped_recv, experts_per_rank=config.num_experts, padding_block=config.sf_padding_block)
        use_rank_dedup = (
            not config.batch_invariant
            and config.flag_batch == 1
            and config.physical_recv_pool_size >= padded_rows
            and _fits_rank_dedup(config.physical_recv_pool_size, sf_rows)
        )
        # A ring needs a bounded producer lead. Ring-bounded deferred admission
        # gates FC1 claims against the live FC2 claim counter (falling back to
        # FC2 when at the lead limit), preserving M16 + deferred admission
        # without stalling the pipeline.
        from ..cutedsl_src.kernel_src.schedulers.fc12_scheduler import minimum_phase_interleave_ring_token_blocks

        slots = 0
        if config.fc1_ring_slots != 0:
            tile_m, tile_n, _ = config.mma_tiler_mnk
            schedule = dict(
                blocks_fc1=(2 * config.intermediate + tile_n - 1) // tile_n,
                blocks_fc2=(config.hidden + tile_n - 1) // tile_n,
                launch_cluster_cnt_merge_as_preferred=config.launch_cluster_count,
            )
            minimum = minimum_phase_interleave_ring_token_blocks(**schedule, hint=0, fc2_m_group=16)
            candidate = max(64, minimum + 24) if config.fc1_ring_slots is None else max(minimum, config.fc1_ring_slots)
            if candidate * tile_m < config.physical_recv_pool_size:
                slots = candidate
        # All requested floors resolving to one layout share the JIT key.
        config = replace(config, fc1_ring_slots=slots)
        options.update(
            ring_slots=slots,
            fc1_pass=config.fc1_pass,
            schedule_mode="phase_interleave",
            phase_interleave_prologue_tiles=0,
            phase_interleave_defer_consumers_until_full=True,
            phase_interleave_fuse_ready_probe_and_producer_claim=True,
            fc2_m_group=16,
            use_stg_fc1=True,
            use_stg_fc1_c=config.generate_c,
            epi_reg_cnt=256,
            task_reg_cnt=72,
            input_dedup_mode="rank" if use_rank_dedup else "off",
            token_in_async_flags=(config.flag_batch == 1),
        )
    elif schedule_kwargs != dict(
        schedule_mode="grouped",
        fallback_cluster_shape_mn=None,
        preferred_cluster_count=None,
        fallback_cluster_count=None,
    ):
        # The tuning check declines these before preparation; keep the kernel from silently dropping them.
        raise NotImplementedError(f"MoeEp MegaMoE forward schedule options {schedule_kwargs} are not supported on " f"{kernel_architecture.name}")
    if backward_state_bytes:
        options["backward_state_bytes"] = backward_state_bytes

    shared_expert = None
    if config.batch_invariant:
        import cutlass

        from ..cutedsl_src.api import ImplDesc, ProblemDesc
        from ..cutedsl_src.batch_invariant import BatchInvariantMegaMoE

        problem = ProblemDesc(
            dict(
                expert_count=config.world_size * config.num_experts,
                intermediate_gateup_size=config.fc1_out,
                hidden_size=config.hidden,
                quant_kind=operand_quant_kind(config.operand_format),
                combine_format=CombineFormat.parse(config.combine_format),
                world_size=config.world_size,
                # The peer mapping supplies the runtime rank, so all ranks can compile the same kernel.
                local_rank=0,
                topk=config.top_k,
                max_tokens_per_rank=config.max_tokens_per_rank,
                data_token_capacity=config.physical_recv_pool_size,
                gate_up_clamp=config.gate_up_clamp,
                batch_invariant=config.batch_invariant,
            )
        )
        options.update(acc_dtype=cutlass.Float32, use_stg_fc1=False, fc2_in_kernel_topk_reduce=False)
        kernel = BatchInvariantMegaMoE(problem, ImplDesc(options), is_inference=not config.generate_c)
        if not isinstance(kernel, kernel_class):
            raise RuntimeError(f"MegaMoE DSL target selected {type(kernel).__name__} for {kernel_architecture.name}")
    else:
        options.update(
            static_expert_shape=(config.num_experts, config.fc1_out, config.hidden),
            ab_dtype=operand_dtype(config.operand_format),
            batch_invariant=False,
            world_size=config.world_size,
            local_rank=0,
            num_topk=config.top_k,
            max_tokens_per_rank=config.max_tokens_per_rank,
            data_token_capacity=config.physical_recv_pool_size,
            hidden=config.hidden,
            gate_up_clamp=config.gate_up_clamp,
            combine_format=CombineFormat.parse(config.combine_format),
        )
        if shared_expert_token_back_warps is None:
            kernel = kernel_class.from_kwargs(**options)
        else:
            from ..cutedsl_src.kernel_src.rubin.training.mega.fwd_glu.shared_expert_entry import RubinTrainingSharedExpertFwd

            options.pop("drop_on_overflow")  # CTA-Sp always completes the transport protocol.
            shared_expert = RubinTrainingSharedExpertFwd(**options, comm_clusters=9, comm_warps=(4, shared_expert_token_back_warps), use_stg_fc1=True)
            kernel = shared_expert.routed
    if shared_expert is not None:
        (local_bytes, local_alignment, local_zero_bytes, *_), (shared_bytes, shared_alignment, shared_zero_bytes, *_) = shared_expert.workspace_layout
    else:
        local_bytes, shared_bytes = kernel.get_workspace_sizes()
        local_zero_bytes, shared_zero_bytes = kernel.require_zero_workspace_leading_bytes
    for name, zero_bytes, total_bytes in (
        ("local", local_zero_bytes, local_bytes),
        ("shared", shared_zero_bytes, shared_bytes),
    ):
        if zero_bytes < 0 or zero_bytes > total_bytes:
            raise RuntimeError(f"MegaMoE kernel {name} zero prefix {zero_bytes} exceeds " f"workspace size {total_bytes}")
    device_workspace = kernel._mega_device_workspace
    metadata_region = device_workspace.region(_TOKEN_SRC_METADATA_REGION)
    if metadata_region.buffer_space != "shared":
        raise RuntimeError("MegaMoE token_src_metadata must reside in shared workspace")
    token_src_metadata_offset = int(device_workspace.offset(_TOKEN_SRC_METADATA_REGION))
    token_src_metadata_bytes = int(device_workspace.nbytes(_TOKEN_SRC_METADATA_REGION))
    if token_src_metadata_offset + token_src_metadata_bytes > shared_bytes:
        raise RuntimeError("MegaMoE token_src_metadata region exceeds shared workspace")
    pool_token_capacity = int(kernel.pool_token_capacity)
    if pool_token_capacity != config.physical_recv_pool_size:
        raise RuntimeError(
            "MegaMoE data_token_capacity did not preserve the prescribed " f"physical pool: {pool_token_capacity} != " f"{config.physical_recv_pool_size}"
        )
    if token_src_metadata_bytes != pool_token_capacity * 8:
        raise RuntimeError("MegaMoE token_src_metadata must contain one Int64 per pool token")
    col_quant_data_rows = pool_token_capacity if config.enable_col_quant else 0
    col_quant_sf_elements = int(kernel.token_comm.worst_case_sf_token_count) * (config.hidden // config.sf_vec_size) if config.enable_col_quant else 0
    if config.enable_col_quant:
        col_quant_sizes_region = device_workspace.region(kernel.col_quant_sizes_region)
        if col_quant_sizes_region.buffer_space != "local":
            raise RuntimeError("MegaMoE col-quant expert-size snapshot must reside in " "local workspace")
        col_quant_sizes_offset = int(device_workspace.offset(kernel.col_quant_sizes_region))
        col_quant_sizes_bytes = int(device_workspace.nbytes(kernel.col_quant_sizes_region))
        expected_sizes_bytes = config.num_experts * torch.int32.itemsize
        if col_quant_sizes_bytes != expected_sizes_bytes:
            raise RuntimeError("MegaMoE col-quant expert-size snapshot has " f"{col_quant_sizes_bytes} bytes, expected " f"{expected_sizes_bytes}")
        if col_quant_sizes_offset + col_quant_sizes_bytes > local_bytes:
            raise RuntimeError("MegaMoE col-quant expert-size snapshot exceeds local workspace")
    else:
        col_quant_sizes_offset = None
        col_quant_sizes_bytes = 0
    requirements = WorkspaceRequirements.for_mxfp8(
        resolved_config,
        kernel_local_workspace_bytes=local_bytes,
        kernel_shared_workspace_bytes=shared_bytes,
        col_quant_data_bytes=col_quant_data_rows * config.hidden,
        col_quant_sf_bytes=col_quant_sf_elements,
    )
    if shared_expert is not None:
        requirements = replace(
            requirements,
            local_regions=tuple(
                replace(region, alignment=max(region.alignment, local_alignment)) if region.name == "kernel_local_workspace" else region
                for region in requirements.local_regions
            ),
            symmetric_regions=tuple(
                replace(region, alignment=max(region.alignment, shared_alignment)) if region.name == "kernel_shared_workspace" else region
                for region in requirements.symmetric_regions
            ),
        )
    (
        pre_reduced_activation_offset,
        pre_reduced_activation_bytes_per_token,
    ) = _pre_reduced_workspace_metadata(
        device_workspace,
        config,
        shared_bytes,
    )
    (
        pre_reduced_activation_sf_offset,
        pre_reduced_activation_sf_bytes_per_token,
    ) = _pre_reduced_sf_workspace_metadata(
        device_workspace,
        config,
        shared_bytes,
    )
    return PreparedMxfp8Kernel(
        config=config,
        device=torch.device(device),
        architecture=architecture,
        kernel=kernel,
        launch_cluster_count=config.launch_cluster_count,
        workspace_requirements=requirements,
        pool_token_capacity=pool_token_capacity,
        col_quant_data_rows=col_quant_data_rows,
        col_quant_sf_elements=col_quant_sf_elements,
        token_src_metadata_offset=token_src_metadata_offset,
        token_src_metadata_bytes=token_src_metadata_bytes,
        col_quant_sizes_offset=col_quant_sizes_offset,
        col_quant_sizes_bytes=col_quant_sizes_bytes,
        pre_reduced_activation_offset=pre_reduced_activation_offset,
        pre_reduced_activation_bytes_per_token=(pre_reduced_activation_bytes_per_token),
        pre_reduced_activation_sf_offset=pre_reduced_activation_sf_offset,
        pre_reduced_activation_sf_bytes_per_token=(pre_reduced_activation_sf_bytes_per_token),
        local_workspace_zero_bytes=int(local_zero_bytes),
        shared_workspace_zero_bytes=int(shared_zero_bytes),
        shared_expert=shared_expert,
        backward_state_offset=int(device_workspace.offset(kernel.backward_state_region)) if backward_state_bytes else None,
    )


def compile_or_get(
    prepared: PreparedMxfp8Kernel,
    inputs: Mxfp8LaunchInputs,
    resources: PreparedResources,
) -> CompiledMxfp8Kernel:
    signature = layout_signature(inputs)
    key = (
        *prepared.config.compile_key(
            prepared.device,
            prepared.architecture,
            signature,
        ),
        prepared.backward_state_offset,
        int(getattr(prepared.kernel, "backward_state_bytes", 0)),
    )
    with _COMPILE_LOCK:
        cached = _COMPILE_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(prepared.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MXFP8 kernel must be compiled before CUDA graph capture")

            compile_kwargs = build_runtime_kwargs(
                inputs,
                resources,
                weight_storage_mode=prepared.config.weight_storage_mode,
            )
            compiled = CompiledMxfp8Kernel(
                key=key,
                callable=_compile_kernel(prepared.kernel, compile_kwargs),
                fingerprint=build_kernel_fingerprint(
                    prepared,
                    signature,
                ),
            )
        _COMPILE_CACHE[key] = compiled
        return compiled


__all__ = [
    "CompiledMxfp8Kernel",
    "PreparedMxfp8Kernel",
    "compile_or_get",
    "prepare_environment",
    "prepare_kernel",
    "prepare_mixed_cga_launch",
]
