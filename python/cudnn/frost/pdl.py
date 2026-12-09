# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Programmatic dependent launch (PDL): the one process-wide opt-out.

A kernel launched with PDL (the programmatic-stream-serialization attribute) may start before its predecessor on the stream
finishes; it executes ``griddepcontrol.wait`` before its first global read or write. PDL changes when a kernel may start, never
what it computes.

``CUDNN_FRONTEND_DISABLE_PDL=1`` launches without PDL the kernels that read it: the graph-API plans and the families whose
launch constants read it (the FROST GEMM templates, convolution wgrad, the linear-attention ``USE_PDL`` modules, the SDPA backward
chains). It is read when a plan
is built or a kernel module is loaded, so set it before the process imports any kernel. The compiled-kernel cache keys on it
(:func:`cache_tag`).

Importable without torch and without the CuTe DSL."""

import os

ENV_DISABLE = "CUDNN_FRONTEND_DISABLE_PDL"


_SEEN: set = set()


def _read() -> bool:
    return os.environ.get(ENV_DISABLE, "0").strip().lower() not in ("1", "true", "yes", "on")


def graph_pdl_default() -> bool:
    """Whether kernels that support PDL launch with it (False under ``CUDNN_FRONTEND_DISABLE_PDL=1``)."""
    value = _read()
    _SEEN.add(value)
    return value


def cache_tag() -> str:
    """The compiled-cache manifest field: ``"on"`` / ``"off"`` while every read in this process agrees with the current value,
    ``"unknown"`` once they differ. Module constants read the variable at import, so a process that changed it afterwards
    holds objects of both policies, and an unknown field keeps the persistent cache out of it."""
    value = _read()
    if _SEEN - {value}:
        return "unknown"
    return "on" if value else "off"
