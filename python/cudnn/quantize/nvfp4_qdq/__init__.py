# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused CuTe DSL NVFP4 quantize-dequantize (QDQ) and amax operations.

Light imports only: the CuTe DSL kernel module is loaded on first call after
checking the DSL version floor and device capability.
"""

from .api import (
    nvfp4_amax_forward,
    nvfp4_amax_grouped_forward,
    nvfp4_qdq_forward,
    nvfp4_qdq_grouped_forward,
)

__all__ = [
    "nvfp4_amax_forward",
    "nvfp4_amax_grouped_forward",
    "nvfp4_qdq_forward",
    "nvfp4_qdq_grouped_forward",
]
