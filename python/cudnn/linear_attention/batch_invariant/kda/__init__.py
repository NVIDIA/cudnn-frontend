# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/kda/ (2cc98cb7b).

"""Batch-invariant recurrent Kimi Delta Attention (class ``kda.bf16.c16``).

Light imports only: public PyTorch functions load lazily on first access so
importing ``cudnn.linear_attention.batch_invariant.kda`` or ``spec`` pulls
neither PyTorch nor the CuTe DSL.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "kimi_delta_attention_forward": ".api",
    "kimi_delta_attention_extend_forward": ".api",
    "kimi_delta_attention_verify_forward": ".api",
    "kimi_delta_attention_accept_tokens": ".api",
    "kimi_delta_attention_reset_state": ".api",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    if name in _EXPORT_MODULES:
        value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
