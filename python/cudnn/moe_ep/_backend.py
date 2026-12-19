# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight private backend seam for :class:`cudnn.moe_ep.MoeEp`.

Capability policy and the executable factory are imported lazily through this
backend-neutral seam. Importing :mod:`cudnn` still does not load CuTeDSL or
initialize CUDA.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist

from ._config import ResolvedMoeEpConfig
from ._contracts import _ForwardCall
from ._types import MoeTensor


class MoeEpBackend(Protocol):
    """Instance-local backend created lazily for one static ``MoeEp`` config."""

    @property
    def resolved_config(self) -> ResolvedMoeEpConfig:
        """Return the exact resolved config generation owned by this backend."""

    @property
    def device(self) -> torch.device:
        """Return the concrete CUDA device owned by this backend."""

    def forward(self, request: _ForwardCall) -> MoeTensor:
        """Execute one already-validated forward request."""

    def close(self) -> None:
        """Release backend-owned resources."""


class BackendUnavailableError(RuntimeError):
    """The requested supported path has no executable runtime backend yet."""


@dataclass(frozen=True)
class _TrainingPreflightError:
    kind: str
    message: str


def training_collective_device(group: dist.ProcessGroup | None, device: torch.device | None):
    """Use the rank's bound group device even when its working device is invalid."""
    bound_device = getattr(group, "bound_device_id", None)
    if bound_device is not None and bound_device.type == "cuda":
        return torch.cuda.device(bound_device)
    if group is not None and device is not None and device.type == "cuda":
        return torch.cuda.device(device)
    # An unbound NCCL group needs a valid CUDA device selected by the caller.
    return nullcontext()


def validate_training_device(config: ResolvedMoeEpConfig, device: torch.device) -> None:
    """Keep the working device consistent with an explicitly bound EP group."""
    group = config.public_config.parallel.ep_group
    bound_device = getattr(group, "bound_device_id", None)
    if bound_device is not None and bound_device.type == "cuda" and device != bound_device:
        raise ValueError(f"MoeEp EP group is bound to {bound_device}, got training device {device}")


def gather_training_preflight(
    config: ResolvedMoeEpConfig,
    value: object = None,
    *,
    device: torch.device | None,
    stage: str,
    error: BaseException | None = None,
) -> list[object]:
    """Exchange rank-local status while preserving the original local exception."""
    group = config.public_config.parallel.ep_group
    if group is None:
        if error is not None:
            raise error
        return [value]

    payload = value if error is None else _TrainingPreflightError(type(error).__name__, str(error))
    gathered: list[object] = [None] * config.topology.ep_size
    with training_collective_device(group, device):
        dist.all_gather_object(gathered, payload, group=group)
    if error is not None:
        raise error
    failures = [f"rank {rank}: {result.kind}: {result.message}" for rank, result in enumerate(gathered) if isinstance(result, _TrainingPreflightError)]
    if failures:
        raise RuntimeError(f"MoeEp {stage} failed before runtime entry: " + "; ".join(failures))
    return gathered


@contextmanager
def training_preflight(config: ResolvedMoeEpConfig, *, device: torch.device, stage: str):
    """Coordinate one local preparation block before proceeding as a group."""
    error = None
    try:
        yield
    except BaseException as exc:
        error = exc
    gather_training_preflight(config, device=device, stage=stage, error=error)


def validate_config(config: ResolvedMoeEpConfig) -> None:
    """Run the selected backend's static capability gate lazily."""

    from ._megamoe_backend._capability import validate_config as validate

    validate(config)


def validate_training_config(config: ResolvedMoeEpConfig) -> None:
    """Check training-only limits without changing inference admission."""
    from ._megamoe_backend._capability import validate_training_config as validate

    validate(config)


def validate_request(
    config: ResolvedMoeEpConfig,
    request: _ForwardCall,
) -> None:
    """Run the selected backend's per-request capability gate lazily."""

    from ._megamoe_backend._capability import validate_request as validate

    validate(config, request)


def create_backend(
    config: ResolvedMoeEpConfig,
    device: torch.device,
) -> MoeEpBackend:
    """Create the default backend without an allocation-only fallback."""

    if not config.public_config.data_path._uses_mxfp8_training_kernel:
        from ._megamoe_backend._bi_forward import BatchInvariantForwardBackend

        return BatchInvariantForwardBackend(config, device)

    from ._megamoe_backend.mxfp8._backend import Mxfp8Backend

    return Mxfp8Backend(config, device)


__all__ = [
    "BackendUnavailableError",
    "MoeEpBackend",
    "create_backend",
    "validate_config",
    "validate_request",
    "validate_training_config",
]
