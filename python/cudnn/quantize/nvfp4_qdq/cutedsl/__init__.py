# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL backend implementation for fused NVFP4 QDQ operations.

Keep this package light on import: callers must gate the CuTe DSL version and
architecture requirements in :mod:`cudnn.quantize.nvfp4_qdq.api` before
importing :mod:`.kernels`.
"""
