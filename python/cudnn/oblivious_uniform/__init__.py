# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-oblivious, topology-independent uniform weight initialization.

Public symbols resolve lazily so importing ``cudnn.oblivious_uniform`` does not
eagerly pull PyTorch or the CuTe DSL.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS = {
    "oblivious_uniform": (".api", "oblivious_uniform"),
    "oblivious_uniform_reference": (".reference", "oblivious_uniform_reference"),
    "param_id_to_uint64": (".reference", "param_id_to_uint64"),
    "philox4x32_10": (".reference", "philox4x32_10"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
