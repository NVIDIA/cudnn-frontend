# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant linear-attention kernels for RL post-training."""

from importlib import import_module

_EXPORT_MODULES = {
    "batch_invariant_gated_delta_net_forward": ".gdn.api",
    "batch_invariant_recurrent_kda_forward": ".kda",
    "batch_invariant_recurrent_kda_extend_forward": ".kda",
    "batch_invariant_recurrent_kda_verify_forward": ".kda",
    "accept_batch_invariant_recurrent_kda_tokens": ".kda",
    "reset_batch_invariant_recurrent_kda_state": ".kda",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    if name in _EXPORT_MODULES:
        value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
