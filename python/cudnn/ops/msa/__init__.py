# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax sparse attention (MSA) ops.

Public symbols resolve on first attribute access so importing ``cudnn.ops.msa``
requires neither PyTorch nor the CuTe DSL.
"""

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "sparse_attention_forward": ("cudnn.msa.api", "sparse_attention_forward"),
    "indexer_forward": ("cudnn.msa.api", "indexer_forward"),
    "top_k_forward": ("cudnn.msa.api", "top_k_forward"),
    "SparseAttentionMetadata": ("cudnn.msa.ops", "SparseAttentionMetadata"),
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
