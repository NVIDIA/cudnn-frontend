# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Programmatic dependent launch (PDL): the one process-wide opt-out.

A kernel launched with PDL (the programmatic-stream-serialization attribute) may start before its predecessor on the stream
finishes; it executes ``griddepcontrol.wait`` before its first global read or write. PDL changes when a kernel may start, never
what it computes.

``CUDNN_FRONTEND_DISABLE_PDL=1`` launches every FROST kernel that would use PDL without it: the graph-API plans and the kernel
families that launch with PDL unconditionally (GEMM, convolution, linear attention, SDPA backward chains). It is read when a plan
is built or a kernel module is loaded, so set it before the process builds any plan. The compiled-kernel cache keys on it.

Importable without torch and without the CuTe DSL."""

import os

ENV_DISABLE = "CUDNN_FRONTEND_DISABLE_PDL"


def graph_pdl_default() -> bool:
    """Whether kernels that support PDL launch with it (False under ``CUDNN_FRONTEND_DISABLE_PDL=1``)."""
    return os.environ.get(ENV_DISABLE, "0").strip().lower() not in ("1", "true", "yes", "on")
