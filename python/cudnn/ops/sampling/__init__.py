# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sampling ops.

Public symbols resolve on first attribute access so importing ``cudnn.ops.sampling``
requires neither PyTorch nor the CuTe DSL.
"""

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "softmax_forward": ("cudnn.sampling.batch_invariant.api", "softmax_forward"),
    "log_softmax_forward": ("cudnn.sampling.batch_invariant.api", "log_softmax_forward"),
    "log_probs_forward": ("cudnn.sampling.batch_invariant.api", "log_probs_forward"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = target
    try:
        value = getattr(importlib.import_module(module_name), attr_name)
    except ImportError as error:
        from cudnn import _optional_dependency_message

        raise ImportError(_optional_dependency_message(name, error)) from error

    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
