# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared compiler, architecture and launch admission for the D512 quantized pairs."""

import re


def environment_error(cc, version):
    if tuple(cc) not in ((10, 0), (10, 3), (10, 7)):
        return f"D512 FP8 backward requires SM100, SM103 or SM107; got {cc}"
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version[1]) if version and version[0] == "nvidia-cutlass-dsl" else None
    if match is None or tuple(map(int, match.groups())) < (4, 8, 0):
        return f"D512 FP8 backward requires nvidia-cutlass-dsl >= 4.8.0; found {version}"
    return None


def fp8_format_error(cc, width, has_e5m2):
    if width == 256 and tuple(cc) not in ((10, 0), (10, 3)):
        return "D256 per-tensor FP8 backward requires SM100 or SM103"
    if width != 256 and (width != 512 or has_e5m2):
        return "requires D256 or D512; E5M2 is supported only at D256"
    return None


def launch_error(batch, heads, kv_heads, sq, sk, width=512):
    """The dense quantized owners' additional limits, after ``validate_dense_bounds``.

    Each CTA owns 128 gradient columns. Both precisions use the same
    rounded Int32 delta rows. Two-byte gradients set the TMA stride bound
    even when the activation payloads are FP8. These checks also apply to
    causal schedules: the helper and owner grids still use batch/head axes.
    """
    if max(batch, heads, kv_heads) > 65535:
        return "batch/head grid dimensions must fit CUDA grid.y/z (65535)"
    if (width // 128) * ((max(sq, sk) + 127) // 128) > 2**31 - 1:
        return "gradient tile grid exceeds CUDA grid.x"
    if batch * heads * ((sq + 127) // 128 * 128) > 2**31 - 1:
        return "rounded delta index exceeds the Int32 range"
    if max(sq, sk) * heads * width * 2 >= 2**40:
        return "BSHD byte strides exceed TMA limits"
    return None
