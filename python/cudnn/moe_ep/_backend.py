# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight private backend seam for :class:`cudnn.moe_ep.MoeEp`.

Capability policy and the executable factory are imported lazily through this
backend-neutral seam. Importing :mod:`cudnn` still does not load CuTeDSL or
initialize CUDA.
"""

from __future__ import annotations

from typing import Protocol

import torch

from ._config import ResolvedMoeEpConfig
from ._contracts import BackendUnavailableError, _ForwardCall
from ._types import MoeTensor


class MoeEpBackend(Protocol):
    """Instance-local backend created lazily for one static ``MoeEp`` config."""

    @property
    def resolved_config(self) -> ResolvedMoeEpConfig:
        """Return the exact resolved config generation owned by this backend."""

    @property
    def device(self) -> torch.device:
        """Return the concrete CUDA device owned by this backend."""

    @property
    def inference_launch_ready(self) -> bool:
        """Whether the first distributed inference launch has passed preparation."""

    def forward(self, request: _ForwardCall) -> MoeTensor:
        """Execute one already-validated forward request."""

    def close(self) -> None:
        """Release backend-owned resources."""


def _note_cleanup_error(primary: BaseException, secondary: BaseException) -> None:
    """Preserve the original exception and diagnostics from a failed rollback."""
    if hasattr(primary, "add_note"):
        primary.add_note(f"MoeEp cleanup failed: {type(secondary).__name__}: {secondary}")
    else:  # Python 3.10
        primary.__cause__ = secondary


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
