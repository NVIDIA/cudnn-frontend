# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 training quantization operations (SM100+).

Lazy exports keep ``import cudnn`` and ``import cudnn.ops`` free of eager
PyTorch and CuTeDSL imports.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "nvfp4_training_quantize_forward": ".api",
    "nvfp4_weight_2d_quantize_forward": ".api",
    "rmsnorm_rht_nvfp4_quantize_forward": ".fused_api",
    "swiglu_nvfp4_quantize_forward": ".fused_api",
    "swiglu_nvfp4_quantize_backward": ".fused_api",
    "nvfp4_adamw_step_forward": ".fused_api",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
