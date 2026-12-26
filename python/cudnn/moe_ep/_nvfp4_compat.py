# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule 7 CuTe DSL compatibility and environment preflight helpers for NVFP4 MoE-EP."""

from __future__ import annotations

import os
import torch

from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

#: Architectures whose CuTe target requires a newer DSL compiler binding.
NVFP4_MOE_DSL_COMPILER_FLOORS: dict[tuple[int, int], tuple[int, int]] = {(10, 7): (13, 4)}


def _dsl_compiler_version() -> tuple[int, int] | None:
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - do not decline on an unreadable version field
        return None


def require_nvfp4_cutedsl(what: str, device: torch.device | None = None) -> tuple[int, int] | None:
    """Validate CuTe DSL floor, SM100-family target, and compiler floor before kernel imports/JIT."""
    error = cutedsl_requirement_error(what, require_installed=True)
    if error is not None:
        raise ImportError(error)
    if device is None:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        raise NotImplementedError(f"{what} requires SM100-family (compute capability 10.x); found SM{major}{minor}")
    cc = (int(major), int(minor))
    arch_error = cutedsl_arch_requirement_error(cc)
    if arch_error is not None:
        raise RuntimeError(arch_error)
    compiler_floor = NVFP4_MOE_DSL_COMPILER_FLOORS.get(cc)
    compiler = _dsl_compiler_version() if compiler_floor is not None else None
    if compiler is not None and compiler < compiler_floor:
        raise RuntimeError(
            f"{what} on SM{cc[0]}{cc[1]} needs a CuTe DSL that compiles with CUDA "
            f"{compiler_floor[0]}.{compiler_floor[1]} or newer; the installed DSL compiles with "
            f"CUDA {compiler[0]}.{compiler[1]}."
        )
    return cc


def resolve_default_ring_slots(data_path) -> int | None:
    """Resolve the default FC1 ring setting from ``MoeEpDataPathConfig`` before env overrides."""
    if data_path.fc1_ring_slots is None and not data_path.fc1_ring_overlap:
        return 0
    return data_path.fc1_ring_slots


def parse_fused_forward_env_overrides(
    default_gather_clusters: int | None = None,
    default_ring_slots: int | None = None,
    *,
    ring_overlap: bool = True,
) -> dict[str, object]:
    """Parse NVFP4 fused-forward environment overrides locally before collective preflight."""
    gc_raw = os.environ.get("CUDNN_NVFP4_FUSED_GATHER_CLUSTERS")
    gather_clusters = default_gather_clusters if gc_raw is None else int(gc_raw)
    dedup_raw = os.environ.get("CUDNN_NVFP4_FUSED_COMBINE_DEDUP", "0").strip().lower()
    if dedup_raw not in ("0", "1", "true", "false", "on", "off", ""):
        raise ValueError(f"invalid CUDNN_NVFP4_FUSED_COMBINE_DEDUP={dedup_raw!r}")
    hint_raw = os.environ.get("CUDNN_NVFP4_FUSED_HINT")
    if hint_raw is None:
        hint_mode: tuple[str, int | None] = ("unset", None)
    elif hint_raw.strip() == "":
        hint_mode = ("empty", None)
    else:
        hint_mode = ("value", int(hint_raw))
    ring_raw = os.environ.get("CUDNN_NVFP4_FUSED_RING_BLOCKS")
    if ring_raw is None:
        ring_blocks: int | None = None if default_ring_slots is None else int(default_ring_slots)
    elif ring_raw.strip().lower() == "auto":
        ring_blocks = None
    else:
        ring_blocks = int(ring_raw)
        if ring_blocks < 0:
            raise ValueError(f"CUDNN_NVFP4_FUSED_RING_BLOCKS must be non-negative or 'auto', got {ring_raw!r}")
    if not ring_overlap and (ring_blocks is None or ring_blocks > 0):
        raise ValueError("the native FC1 ring executes inside the overlapped MegaMoE kernel (fc1_ring_overlap=False)")
    return {
        "gather_clusters": gather_clusters,
        "combine_dedup": dedup_raw in ("1", "true", "on"),
        "hint_mode": hint_mode,
        "hint": hint_mode[1],
        "ring_blocks": ring_blocks,
    }


def env_preflight_signature(env_cfg: dict[str, object] | None) -> tuple[object, ...]:
    """Validate the GEMM overlap margin on every rank, including unfused forward."""
    # TileGemm reads this before the peer rendezvous. Parse it while a local error
    # can still be reported to all peers through prepare_training entry preflight.
    raw_margin = os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0")
    try:
        margin = int(raw_margin)
    except ValueError as exc:
        raise ValueError(f"invalid CUDNNFE_CLUSTER_OVERLAP_MARGIN={raw_margin!r}") from exc
    if env_cfg is None:
        return (margin,)
    return (
        margin,
        env_cfg["gather_clusters"],
        env_cfg["combine_dedup"],
        env_cfg["hint_mode"],
        env_cfg["ring_blocks"],
    )
