# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public-API marker: a stability level and NVTX ranges.

``cudnn_api`` records an op's public name and stability level and wraps each
call in an NVTX range named for the public API. ``kernel_range`` marks a kernel
launch inside it. Both use an NVTX binding the process already has (PyTorch's,
else the ``nvtx`` package) and do nothing without one. This module imports no
framework.

Ranges are on when an NVTX tool is attached (``NVTX_INJECTION64_PATH`` is set,
as Nsight Systems does); ``CUDNN_FRONTEND_NVTX=1`` or ``0`` overrides that.
When they are off, ``cudnn_api`` returns the function unwrapped.
"""

import functools
import os
import sys
from typing import NamedTuple

STABILITY_LEVELS = ("stable", "experimental")
KERNEL_PREFIX = "cudnn.kernel."

enabled = os.environ.get("CUDNN_FRONTEND_NVTX", "1" if "NVTX_INJECTION64_PATH" in os.environ else "0") != "0"
push = None
pop = None
probed_torch = None


class ApiInfo(NamedTuple):
    name: str
    stability: str


def api_info(obj):
    """Return the ``ApiInfo`` of a marked API, else None."""
    return getattr(obj, "__cudnn_api__", None)


def kernel_range_name(label):
    """Return the NVTX name of a kernel launch, or None when ranges are off."""
    return KERNEL_PREFIX + label if enabled else None


def bind():
    # A later torch import can supply a binding; otherwise probe only once.
    global push, pop, probed_torch
    has_torch = "torch" in sys.modules
    if not enabled or probed_torch == has_torch:
        return False
    probed_torch = has_torch
    try:
        if has_torch:
            from torch._C import _nvtx

            push, pop = _nvtx.rangePushA, _nvtx.rangePop
        else:
            import nvtx

            push, pop = nvtx.push_range, nvtx.pop_range
    except ImportError:
        return False
    return True


def jax_tracing(args, kwargs):
    # A traced call records the op and launches nothing; a range here would time tracing.
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    clean = getattr(sys.modules.get("jax._src.core"), "trace_state_clean", None)
    if clean is not None:
        return not clean()
    tracer = jax.core.Tracer
    return any(isinstance(value, tracer) for value in (*args, *kwargs.values()))


def cudnn_api(*, stability, name=None):
    """Mark a public API. ``name`` defaults to ``cudnn.ops.<function name>``."""
    if stability not in STABILITY_LEVELS:
        raise ValueError(f"stability must be one of {STABILITY_LEVELS}, got {stability!r}")

    def decorate(fn):
        api_name = name or "cudnn.ops." + fn.__name__
        fn.__cudnn_api__ = ApiInfo(api_name, stability)
        if not enabled:
            return fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if (push is None and not bind()) or jax_tracing(args, kwargs):
                return fn(*args, **kwargs)
            push(api_name)
            try:
                return fn(*args, **kwargs)
            finally:
                pop()

        return wrapper

    return decorate


class Range:
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        push(self.name)

    def __exit__(self, *exc):
        pop()


class NoRange:
    __slots__ = ()

    def __enter__(self):
        pass

    def __exit__(self, *exc):
        pass


NO_RANGE = NoRange()


def kernel_range(label):
    """Context manager marking one kernel launch as ``cudnn.kernel.<label>``."""
    if push is None and not bind():
        return NO_RANGE
    return Range(KERNEL_PREFIX + label)
