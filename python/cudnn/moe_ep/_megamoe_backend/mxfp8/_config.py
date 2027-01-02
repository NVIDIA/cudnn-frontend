# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import-light static configuration for the MegaMoE MXFP8 kernels."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

import torch

from ..._config import ResolvedMoeEpConfig
from ..._types import MoeFormat
from ._formats import combine_wire_format

_PHYSICAL_POOL_ALIGNMENT = 128
MXFP8_CLUSTER_SHAPE_MNK = (2, 1, 1)
# The only mixed-CGA geometry upstream validates for the training GLU kernel.
MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK = (4, 1, 1)
MXFP8_MIXED_CGA_FALLBACK_CLUSTER_SHAPE_MN = (2, 1)


@dataclass(frozen=True)
class Mxfp8MixedCgaLaunch:
    """Resident preferred 4-CTA clusters and fallback 2-CTA clusters."""

    preferred_cluster_count: int
    fallback_cluster_count: int

    @property
    def launch_cluster_count(self) -> int:
        """Grid Z: preferred-cluster slots, two fallback clusters per slot."""

        return self.preferred_cluster_count + self.fallback_cluster_count // 2


def resolve_mixed_cga_launch(
    *,
    preferred_max_active_clusters: int,
    fallback_max_active_clusters: int,
) -> Mxfp8MixedCgaLaunch:
    """Split the device between 4-CTA and 2-CTA clusters.

    Mirrors upstream ``tester/host_utils.max_active_clusters``: fallback clusters
    fill only the CTA capacity the preferred clusters leave idle, rounded to
    whole preferred-cluster slots.
    """

    preferred = preferred_max_active_clusters
    fallback_total = fallback_max_active_clusters
    if preferred <= 0:
        raise RuntimeError("hardware occupancy query returned no launchable 4-CTA clusters")
    if fallback_total * 2 < preferred * 4:
        raise RuntimeError(
            "mixed CGA requires the 2-CTA cluster capacity to cover the 4-CTA capacity, " f"got {fallback_total} 2-CTA and {preferred} 4-CTA clusters"
        )
    split = MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK[0] // MXFP8_MIXED_CGA_FALLBACK_CLUSTER_SHAPE_MN[0]
    remaining = (fallback_total * 2 - preferred * 4) // 2
    return Mxfp8MixedCgaLaunch(
        preferred_cluster_count=preferred,
        fallback_cluster_count=remaining // split * split,
    )


def _resolve_forward_scheduling(scheduling: str) -> tuple[str, str]:
    """Map public ``scheduling`` to ``(load_balance_mode, schedule_mode)``."""

    return {
        "static": ("static", "grouped"),
        "atomic": ("atomic_counter", "grouped"),
        "phase_interleave": ("atomic_counter", "phase_interleave"),
    }[scheduling]


def _resolve_fc2_bulk_store(value: str | int) -> tuple[bool, int | None]:
    """Map public ``fc2_bulk_store`` to ``(fc2_use_bulk, fc2_tma_stages)``."""

    if value == "off":
        return False, None
    if value == "auto":
        return True, None
    return True, value


@dataclass(frozen=True)
class Mxfp8KernelConfig:
    """Fully resolved code-generation/ABI constants for one phase."""

    num_experts: int
    world_size: int
    hidden: int
    intermediate: int
    top_k: int
    max_tokens_per_rank: int
    gate_up_clamp: float | None
    generate_c: bool
    physical_recv_pool_size: int
    # Raw topology bound for plan identity. Only physical rows go to the kernel.
    max_recv_size_per_rank: int
    kernel_drop_on_overflow: bool
    enable_col_quant: bool
    dfc2_recompute: bool
    dfc2_col_output: bool
    enable_grad_y2_col_quant: bool
    token_padding_block: int
    sf_padding_block: int
    sf_vec_size: int
    combine_format: str
    weight_storage_mode: str
    group_hint: int
    token_back_mode: str | None
    epi_flag_batch: tuple[int, int]
    flag_batch: int
    mma_tiler_mnk: tuple[int, int, int] = (256, 256, 128)
    cluster_shape_mnk: tuple[int, int, int] = MXFP8_CLUSTER_SHAPE_MNK
    launch_cluster_count: int = 1
    use_2cta_instrs: bool = True
    load_balance_mode: str = "static"
    force_static_sched: bool = True
    clc_bundle_size: int | None = None
    num_sched_stages: int | None = None
    act_func: str = "swiglu"
    fc2_use_bulk: bool = False
    fc2_tma_stages: int | None = None
    dgrad_optimization: Literal[
        "baseline",
        "rolling",
        "ds3_ep4_pattern",
        "sm_specialized",
    ] = "baseline"
    # Forward kernel only; the backward schedule follows dgrad_optimization.
    schedule_mode: str = "grouped"
    fallback_cluster_shape_mn: tuple[int, int] | None = None
    preferred_cluster_count: int | None = None
    fallback_cluster_count: int | None = None
    input_dedup_mode: Literal["off", "rank"] = "off"
    batch_invariant: bool = False
    operand_format: MoeFormat = MoeFormat.MXFP8
    dfc2_role_clusters: int | None = None
    fc1_ring_slots: int | None = 0
    fc1_pass: Literal["save", "checkpoint", "recompute"] = "save"
    bf16_swiglu_io: bool = False
    dgrad_ring_slots: int | None = 0
    rank_bf16: bool = False

    def __post_init__(self) -> None:
        if self.physical_recv_pool_size <= 0:
            raise ValueError("physical_recv_pool_size must be positive")
        if self.physical_recv_pool_size % _PHYSICAL_POOL_ALIGNMENT:
            raise ValueError("physical_recv_pool_size must satisfy P % 128 == 0, " f"got P={self.physical_recv_pool_size}")
        if self.max_recv_size_per_rank <= 0:
            raise ValueError("max_recv_size_per_rank must be positive")
        if self.group_hint <= 0:
            raise ValueError("group_hint must be positive")
        if self.launch_cluster_count <= 0:
            raise ValueError("launch_cluster_count must be positive")
        if self.batch_invariant and self.group_hint != self.launch_cluster_count:
            raise ValueError(f"batch_invariant requires group_hint=None or the resident cluster count ({self.launch_cluster_count}), got {self.group_hint}")
        if self.dgrad_optimization not in (
            "baseline",
            "rolling",
            "ds3_ep4_pattern",
            "sm_specialized",
        ):
            raise ValueError("dgrad_optimization must be 'baseline', 'rolling', or " f"'ds3_ep4_pattern' or 'sm_specialized', got {self.dgrad_optimization!r}")
        if self.weight_storage_mode not in ("contiguous", "discrete"):
            raise ValueError("weight_storage_mode must be 'contiguous' or 'discrete', " f"got {self.weight_storage_mode!r}")
        if self.dgrad_optimization == "sm_specialized":
            n, k = self.launch_cluster_count, self.dfc2_role_clusters
            if n < 2 or self.group_hint != n:
                raise ValueError(f"sm_specialized requires N >= 2 and group_hint=None or N ({n})")
            if type(k) is not int or not (n + 2) // 3 <= k < n:
                raise ValueError(f"dfc2_role_clusters must be in [{(n + 2) // 3}, {n - 1}] for N={n}, got {k}")
            if self.token_back_mode is not None:
                raise ValueError("sm_specialized requires external combine")
        elif self.dfc2_role_clusters is not None:
            raise ValueError("dfc2_role_clusters requires sm_specialized")
        if self.input_dedup_mode not in ("off", "rank"):
            raise ValueError(f"invalid input_dedup_mode {self.input_dedup_mode!r}")
        if self.input_dedup_mode == "rank" and not self.dfc2_recompute:
            raise ValueError("rank input deduplication requires training backward")
        if self.dgrad_optimization == "ds3_ep4_pattern" and self.input_dedup_mode != "rank":
            raise ValueError("ds3_ep4_pattern requires rank input deduplication")

    @classmethod
    def _for_phase(
        cls,
        config: ResolvedMoeEpConfig,
        *,
        phase: Literal[
            "inference",
            "training_forward",
            "training_backward",
        ],
        launch_cluster_count: int,
        weight_storage_mode: str,
        mixed_cga_launch: Mxfp8MixedCgaLaunch | None = None,
    ) -> "Mxfp8KernelConfig":
        topology = config.topology
        public = config.public_config
        model = public.model
        parallel = public.parallel
        data_path = public.data_path
        if topology.ep_size < 1:
            raise ValueError("MXFP8 execution requires a positive EP size")
        if topology.ep_rank < 0 or topology.ep_rank >= topology.ep_size:
            raise ValueError(f"ep_rank {topology.ep_rank} is outside EP size " f"{topology.ep_size}")
        if parallel.max_tokens_per_rank is None:
            raise ValueError("MXFP8 execution requires max_tokens_per_rank")
        if launch_cluster_count <= 0:
            raise ValueError("launch_cluster_count must be positive")
        training = phase != "inference"
        if phase == "inference":
            tuning = public.inference_tuning
        elif phase == "training_forward":
            tuning = public.training_forward_tuning
        else:
            tuning = public.training_backward_tuning
        backward = phase == "training_backward"
        dgrad_optimization = tuning._kernel_dgrad_optimization if backward else "baseline"
        token_padding_block = 128 if training else parallel.token_padding_size
        sf_padding_block = 128 if training else parallel.sf_padding_size
        receive_capacity = config.receive_capacity
        physical_recv_pool_size = receive_capacity.physical_recv_pool_rows
        if physical_recv_pool_size < token_padding_block:
            raise ValueError(f"physical_recv_pool_rows must hold at least one token_padding_block ({token_padding_block} rows)")
        if sf_padding_block % token_padding_block and token_padding_block % sf_padding_block:
            raise ValueError("token_padding_size and sf_padding_size must divide one another")
        sm = dgrad_optimization == "sm_specialized"
        k = tuning.dfc2_role_clusters
        if sm and k is None:
            k = launch_cluster_count // 2
        ds3 = dgrad_optimization == "ds3_ep4_pattern"
        if backward:
            load_balance_mode = "atomic_counter" if dgrad_optimization in ("rolling", "ds3_ep4_pattern", "sm_specialized") else "static"
            schedule_mode = "grouped"
            fc2_use_bulk, fc2_tma_stages = False, None
        else:
            load_balance_mode, schedule_mode = _resolve_forward_scheduling(tuning.scheduling)
            fc2_use_bulk, fc2_tma_stages = _resolve_fc2_bulk_store(tuning.fc2_bulk_store)
        cluster_shape_mnk = MXFP8_CLUSTER_SHAPE_MNK
        fallback_cluster_shape_mn = preferred_cluster_count = fallback_cluster_count = None
        if not backward and tuning.mixed_cga:
            if mixed_cga_launch is None:
                raise ValueError(f"{phase} mixed_cga requires a mixed-CGA launch geometry")
            cluster_shape_mnk = MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK
            launch_cluster_count = mixed_cga_launch.launch_cluster_count
            # With no fallback clusters the kernel collapses to a uniform 4-CTA launch.
            if mixed_cga_launch.fallback_cluster_count:
                fallback_cluster_shape_mn = MXFP8_MIXED_CGA_FALLBACK_CLUSTER_SHAPE_MN
                preferred_cluster_count = mixed_cga_launch.preferred_cluster_count
                fallback_cluster_count = mixed_cga_launch.fallback_cluster_count
        return cls(
            num_experts=topology.experts_per_rank,
            world_size=topology.ep_size,
            hidden=model.hidden_size,
            intermediate=model.intermediate_size,
            top_k=model.top_k,
            max_tokens_per_rank=parallel.max_tokens_per_rank,
            gate_up_clamp=data_path.gate_up_clamp,
            bf16_swiglu_io=data_path.swiglu_io_precision == "bf16",
            rank_bf16=data_path.combine_reduction == "rank_bf16" and topology.ep_size > 1,
            batch_invariant=public.batch_invariant and not backward,
            operand_format=data_path.operand_format,
            generate_c=training,
            fc1_ring_slots=(data_path.fc1_ring_slots if phase == "training_forward" and data_path.operand_format._is_w4a8 else 0),
            physical_recv_pool_size=physical_recv_pool_size,
            max_recv_size_per_rank=receive_capacity.raw_route_count,
            # Token communication must always complete its publish/tail protocol.
            # The public policy is applied after the kernel returns.
            kernel_drop_on_overflow=True,
            enable_col_quant=training,
            dfc2_recompute=backward,
            dfc2_col_output=backward,
            enable_grad_y2_col_quant=backward,
            combine_format=combine_wire_format(data_path.combine_format),
            token_padding_block=token_padding_block,
            sf_padding_block=sf_padding_block,
            sf_vec_size=32,
            group_hint=(launch_cluster_count if tuning.group_hint is None else tuning.group_hint),
            token_back_mode=None if sm else tuning.token_back_mode,
            dfc2_role_clusters=k,
            input_dedup_mode=tuning._effective_input_dedup_mode if backward else "off",
            epi_flag_batch=((4, 2) if ds3 else tuning.epi_flag_batch),
            flag_batch=tuning.token_in_flag_batch,
            weight_storage_mode=weight_storage_mode,
            cluster_shape_mnk=cluster_shape_mnk,
            launch_cluster_count=launch_cluster_count,
            load_balance_mode=load_balance_mode,
            fc2_use_bulk=fc2_use_bulk,
            fc2_tma_stages=fc2_tma_stages,
            dgrad_optimization=dgrad_optimization,
            dgrad_ring_slots=data_path.dgrad_ring_slots if backward else 0,
            schedule_mode=schedule_mode,
            fallback_cluster_shape_mn=fallback_cluster_shape_mn,
            preferred_cluster_count=preferred_cluster_count,
            fallback_cluster_count=fallback_cluster_count,
        )

    @classmethod
    def for_inference(
        cls,
        config: ResolvedMoeEpConfig,
        *,
        launch_cluster_count: int,
        mixed_cga_launch: Mxfp8MixedCgaLaunch | None = None,
    ) -> "Mxfp8KernelConfig":
        return cls._for_phase(
            config,
            phase="inference",
            launch_cluster_count=launch_cluster_count,
            weight_storage_mode="contiguous",
            mixed_cga_launch=mixed_cga_launch,
        )

    @classmethod
    def for_training_forward(
        cls,
        config: ResolvedMoeEpConfig,
        *,
        launch_cluster_count: int,
        mixed_cga_launch: Mxfp8MixedCgaLaunch | None = None,
    ) -> "Mxfp8KernelConfig":
        return cls._for_phase(
            config,
            phase="training_forward",
            launch_cluster_count=launch_cluster_count,
            weight_storage_mode=(config.public_config.training_weight_storage_mode.value),
            mixed_cga_launch=mixed_cga_launch,
        )

    @classmethod
    def for_training_backward(
        cls,
        config: ResolvedMoeEpConfig,
        *,
        launch_cluster_count: int,
    ) -> "Mxfp8KernelConfig":
        return cls._for_phase(
            config,
            phase="training_backward",
            launch_cluster_count=launch_cluster_count,
            weight_storage_mode=(config.public_config.training_weight_storage_mode.value),
        )

    @property
    def fc1_out(self) -> int:
        return 2 * self.intermediate

    @property
    def cluster_size(self) -> int:
        return self.cluster_shape_mnk[0] * self.cluster_shape_mnk[1]

    def tuning_signature(self) -> tuple:
        """Return the effective rank-independent transport/scheduler knobs."""

        signature = (
            self.token_back_mode,
            self.epi_flag_batch,
            self.flag_batch,
            self.group_hint,
            self.fc2_use_bulk,
            self.fc2_tma_stages,
            self.load_balance_mode,
            self.schedule_mode,
            self.cluster_shape_mnk,
            self.fallback_cluster_shape_mn,
        )

        if self.dgrad_optimization == "sm_specialized":
            return signature + (self.dgrad_optimization, self.dfc2_role_clusters, self.input_dedup_mode)
        return signature

    def effective_config(self) -> dict[str, object]:
        """Return the complete JSON-safe compile-time configuration."""

        result: dict[str, object] = {}
        for definition in fields(self):
            value = getattr(self, definition.name)
            result[definition.name] = list(value) if isinstance(value, tuple) else value
        return result

    def compile_key(
        self,
        device: torch.device,
        architecture: tuple[int, int],
        layout_signature: tuple,
    ) -> tuple:
        """Return a pointer/stream-independent in-process JIT cache key."""

        canonical_device = torch.device(device)
        dev_idx = torch.cuda.current_device() if canonical_device.type == "cuda" and canonical_device.index is None else canonical_device.index
        return (
            self,
            dev_idx,
            architecture,
            layout_signature,
        )


__all__ = [
    "MXFP8_CLUSTER_SHAPE_MNK",
    "MXFP8_MIXED_CGA_CLUSTER_SHAPE_MNK",
    "MXFP8_MIXED_CGA_FALLBACK_CLUSTER_SHAPE_MN",
    "Mxfp8KernelConfig",
    "Mxfp8MixedCgaLaunch",
    "resolve_mixed_cga_launch",
]
