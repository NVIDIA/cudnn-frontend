# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request and collective preparation contracts shared by MoeEp and its backends."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist

from ._config import ResolvedMoeEpConfig
from ._types import MoeTensor


@dataclass(frozen=True)
class _ForwardCall:
    """Dynamic inputs for one synchronously validated inference call."""

    activation: MoeTensor
    fc1_weight: MoeTensor
    fc2_weight: MoeTensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    token_count: int
    device: torch.device
    expert_ids_checked: bool = False


class BackendUnavailableError(RuntimeError):
    """The requested supported path has no executable runtime backend yet."""


@dataclass(frozen=True)
class _TrainingPreflightError:
    kind: str
    message: str


class _TrainingCollectiveError(RuntimeError):
    """A failed exchange, distinct from a successful exchange that rejected preparation."""


@contextmanager
def _training_collective():
    try:
        yield
    except Exception as exc:
        raise _TrainingCollectiveError(f"MoeEp training collective failed: {exc}") from exc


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
    with _training_collective(), training_collective_device(group, device):
        dist.all_gather_object(gathered, payload, group=group)
    if error is not None:
        raise error
    failures = [f"rank {rank}: {result.kind}: {result.message}" for rank, result in enumerate(gathered) if isinstance(result, _TrainingPreflightError)]
    if failures:
        raise RuntimeError(f"MoeEp {stage} failed before runtime entry: " + "; ".join(failures))
    return gathered


@contextmanager
def training_preflight(config: ResolvedMoeEpConfig, *, device: torch.device | None, stage: str):
    """Coordinate one local preparation block before proceeding as a group."""
    error = None
    try:
        yield
    except BaseException as exc:
        error = exc
    gather_training_preflight(config, device=device, stage=stage, error=error)


def first_w4a8_launch(state, cold_roles: set[str], role: str):
    """Exchange local failures on every attempt until this role is ready."""
    if role not in cold_roles:
        return nullcontext()
    # Autograd workers may have no current CUDA driver context.
    with torch.cuda.device(state.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"warm up the first EP {role} before graph capture")

    @contextmanager
    def prepare():
        with ExitStack() as local:
            local.enter_context(training_preflight(state.resolved_config, device=state.device, stage=f"first W4A8 {role}"))
            # The launcher closes the stack immediately before accessing peers.
            yield local
        cold_roles.remove(role)

    return prepare()


__all__: list[str] = []


class _TrainingPeerPreparation:
    """Keep the local error exchange outside every blocking operation."""

    def __init__(self, local, config, device):
        self.local = local
        self.config = config
        self.device = device

    def begin_local(self, stage):
        self.local.enter_context(training_preflight(self.config, device=self.device, stage=stage))

    def gather(self, value, *, stage, error):
        self.local.close()
        values = gather_training_preflight(self.config, value, device=self.device, stage=stage, error=error)
        self.begin_local("NVFP4 arena preparation")
        return values

    def connect(self, rendezvous, buffer, group):
        # A failed rendezvous must never cause another exchange on this group.
        self.local.close()
        with _training_collective():
            handle = rendezvous(buffer, group)
        self.begin_local("NVFP4 peer binding")
        return handle


@contextmanager
def training_peer_preparation(config: ResolvedMoeEpConfig, device: torch.device):
    with ExitStack() as local:
        peers = _TrainingPeerPreparation(local, config, device)
        peers.begin_local("NVFP4 local preparation")
        yield peers
