# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/gdn/__init__.py (2cc98cb7b792).

"""Batch-invariant Gated Delta Net (class ``gdn.bf16.c64``). Light imports only."""

from importlib import import_module

_EXPORT_MODULES = {
    "batch_invariant_gated_delta_net_forward": ".api",
    "training_state_rows": ".train",
    "training_state_slots": ".train",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    if name in _EXPORT_MODULES:
        value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
