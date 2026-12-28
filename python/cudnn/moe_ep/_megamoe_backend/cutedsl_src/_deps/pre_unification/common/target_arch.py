# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Resolve the CuTe DSL compile target without importing the host test utilities."""


def get_cutedsl_target_arch() -> str:
    from cutlass.cutlass_dsl import CuTeDSL

    arch = CuTeDSL._get_dsl().get_arch_enum()
    return f"sm_{arch.major}{arch.minor}"
