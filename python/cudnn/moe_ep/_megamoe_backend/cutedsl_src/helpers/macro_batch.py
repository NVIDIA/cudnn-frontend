# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Static macro-batch geometry shared by the Blackwell components."""
SUPPORTED_MACRO_BATCH_SIZES = (2048, 4096, 8192)


def macro_batch_geometry(tokens, mode, size=8192):
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("tokens must be a positive integer")
    if mode not in ("off", "whole", "chunk"):
        raise ValueError("macro_batch_mode must be off, whole or chunk")
    if type(size) is not int or size not in SUPPORTED_MACRO_BATCH_SIZES:
        raise ValueError("macro_batch_size must be 2048, 4096 or 8192 tokens")
    count = (tokens + size - 1) // size if mode != "off" else 1
    return count, (size + 63) // 64
