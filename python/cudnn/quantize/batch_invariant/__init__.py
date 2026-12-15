# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant block-scale quantizers (MXFP8, MXFP4, NVFP4). Light imports only: the public functions, which need
torch, load on first access, and the CuTeDSL kernels on first call, so that the spec and layout modules import without
a tensor framework."""

from importlib import import_module

_EXPORT_MODULES = {
    "mxfp8_quantize_forward": ".api",
    "mxfp4_quantize_forward": ".api",
    "nvfp4_quantize_forward": ".nvfp4_api",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    if name in _EXPORT_MODULES:
        value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
