# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled objects of the batch-invariant attention kernels.

Every kernel of the class (the row body, the decode bodies, the split-KV fixup) compiles through
:func:`cudnn.frost.compiled_cache.compile_cached` for one CUDA ordinal: inside that device's context, with that part's own
``--gpu-arch`` (the DSL would otherwise target whichever device it detects), under a cache key that is the kernel's static
name. The cache's manifest carries the cuDNN source digest, so an edit to any kernel source invalidates its objects.
"""

from __future__ import annotations

import re
from typing import Any, Callable

#: The cache module of the class: one key prefix for every kernel it compiles.
MODULE = "batch_invariant_sdpa"
#: Bumped when a kernel's launch signature changes without its static name changing.
CACHE_VERSION = 1


def sanitize_symbol_name(name: str) -> str:
    """``name`` as a valid C symbol and file-name component."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


def compile_options(device: int) -> str:
    """The ``compile_cached`` options for a kernel built for CUDA ordinal ``device``: TVM-FFI plus the part's target."""
    from cudnn.frost.device import compute_capability

    major, minor = compute_capability(device)
    return f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a"


def compile_kernel(kernel: Any, *args: Any, name: str, device: int) -> Any:
    """``cute.compile(kernel, *args)`` through the compiled-object cache, for CUDA ordinal ``device``."""
    from cudnn.frost.compiled_cache import compile_cached

    return compile_cached(kernel, *args, cache_key=f"{MODULE}_v{CACHE_VERSION}_{name}", symbol=MODULE, options=compile_options(device))


def build_and_load(name: str, compile_fn: Callable[[], Any], device: int) -> Any:
    """Run ``compile_fn`` (which ends in :func:`compile_kernel`) inside ``device``'s context and return its object."""
    from cudnn.frost.device import device_context

    del name  # the kernel's static name is its cache key, which ``compile_fn`` passes to :func:`compile_kernel`
    with device_context(device):
        return compile_fn()
