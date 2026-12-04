# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/support.py and flashinfer/batch_invariant/jit.py (4240c662f91c).

"""The gates and the compile entry of the batch-invariant attention class.

Light imports only (``torch`` and the cuDNN helpers): the public functions import this module before any kernel module,
so the CuTe DSL version and the device are checked before a kernel module (whose top level assumes the DSL floor) loads.

- :class:`BatchInvariantUnsupportedError` is what an input outside the class raises (:func:`unsupported`). Nothing falls
  back to another kernel.
- :func:`check_device` is the device gate: a CUDA device of one of the class's architectures, a CuTe DSL at or above
  :data:`CUTEDSL_FLOOR` that can target it, and on SM107 a DSL bound to a CUDA 13.4 or newer compiler.
- :func:`compile_kernel` compiles a kernel through ``cudnn.frost.compiled_cache`` for one device ordinal, under that
  device's context and for that part's ``--gpu-arch``.
"""

from __future__ import annotations

import functools
import re
from typing import Any, Iterable, Tuple, Union

import torch

#: The compute capabilities the class is stated for: SM100 (B200), SM103 (B300), SM107 (Rubin).
ATTENTION_ARCHS = ((10, 0), (10, 3), (10, 7))
#: The CuTe DSL the kernels are qualified on (python/cudnn/AGENTS.md Rule 7: passed explicitly).
CUTEDSL_FLOOR = (4, 8, 0)
#: Parts whose target only a DSL bound to a newer compiler has: DSL 4.8 traces sm_107a only with CUDA >= 13.4.
DSL_COMPILER_FLOORS = {(10, 7): (13, 4)}
#: The ``compiled_cache`` module name of every kernel of the class; part of each cache key.
CACHE_MODULE = "batch_invariant_attention"
#: Bumped when a change outside the cuDNN source tree must invalidate the persistent objects.
CACHE_VERSION = 1


class BatchInvariantUnsupportedError(ValueError):
    """An input the batch-invariant attention class does not cover.

    The class never falls back to another kernel: an unsupported shape, dtype, layout or argument raises this error,
    whose message names the class and the limit."""


def unsupported(class_name: str, what: str, limit: str) -> BatchInvariantUnsupportedError:
    """The typed error of class ``class_name`` for input ``what`` outside it; ``limit`` states what the class takes."""
    return BatchInvariantUnsupportedError(
        f"the batch-invariant attention class `{class_name}` does not support {what}; the limit is {limit}. " "The class never falls back to another kernel."
    )


def resolve_device(device) -> torch.device:
    """``device`` as a ``torch.device`` with an explicit CUDA ordinal (the current device's when it has none)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def compute_capability(device) -> Tuple[int, int]:
    """The compute capability of CUDA device ``device``."""
    from cudnn.frost.device import compute_capability as _cc

    return tuple(int(x) for x in _cc(resolve_device(device).index))


def _arch_names(archs: Iterable[Tuple[int, int]]) -> str:
    return ", ".join(f"SM{a}{b}" for a, b in archs)


def _dsl_compiler_version():
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - a DSL that does not report its compiler is not declined on a value we failed to read
        return None


def check_device(device, class_name: str, archs: Iterable[Tuple[int, int]] = ATTENTION_ARCHS) -> Tuple[int, int]:
    """The compute capability of ``device`` after the class's gates. A non-CUDA device raises ``ValueError``, another
    architecture ``NotImplementedError``, and a CuTe DSL that cannot build the kernels for the part ``ImportError`` naming
    the version (python/cudnn/AGENTS.md Rule 7). A passing check is cached per (device, class, archs)."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"{class_name}: the tensors must be on a CUDA device; got device {device}")
    return _check_device_cached(resolve_device(device), class_name, tuple(archs))


@functools.lru_cache(maxsize=None)
def _check_device_cached(device: torch.device, class_name: str, archs: Tuple[Tuple[int, int], ...]) -> Tuple[int, int]:
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

    cc = compute_capability(device)
    if cc not in archs:
        raise NotImplementedError(f"{class_name}: requires one of {_arch_names(archs)}; found SM{cc[0]}{cc[1]}")
    error = cutedsl_requirement_error(class_name, floor=CUTEDSL_FLOOR, require_installed=True) or cutedsl_arch_requirement_error(cc)
    floor = DSL_COMPILER_FLOORS.get(cc)
    compiler = _dsl_compiler_version() if error is None and floor is not None else None
    if compiler is not None and compiler < floor:
        error = (
            f"{class_name} on SM{cc[0]}{cc[1]} needs a CuTe DSL that compiles with CUDA {floor[0]}.{floor[1]} or newer; the "
            f"installed DSL compiles with CUDA {compiler[0]}.{compiler[1]} (install 'nvidia-cutlass-dsl[cu13]' and run under a "
            "CUDA 13 driver)"
        )
    if error is not None:
        raise ImportError(error)
    return cc


def device_support_pdl(device) -> bool:
    """Whether ``device`` can launch with programmatic dependent launch (SM90 and newer)."""
    device = torch.device(device)
    return device.type == "cuda" and compute_capability(device)[0] >= 9


def canonicalize_torch_dtype(dtype: Union[torch.dtype, str]) -> torch.dtype:
    """A ``torch.dtype`` from a dtype or the name of one (``"bfloat16"``)."""
    if isinstance(dtype, str):
        return getattr(torch, dtype)
    if isinstance(dtype, torch.dtype):
        return dtype
    raise TypeError(f"dtype must be a string or torch.dtype, got {type(dtype)}")


def unpack_paged_kv_cache(paged_kv_cache, kv_layout: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(k, v)`` from a ``(k, v)`` pair, or from one tensor that stacks them along dimension 1 (``(pages, 2, ...)``)."""
    del kv_layout  # the layout of each half is the caller's; only the stacking axis is fixed
    if isinstance(paged_kv_cache, (tuple, list)):
        k, v = paged_kv_cache
        return k, v
    if isinstance(paged_kv_cache, torch.Tensor):
        k, v = paged_kv_cache.unbind(dim=1)
        return k, v
    raise TypeError(f"expected a (k, v) pair or one stacked tensor, got {type(paged_kv_cache).__name__}")


def sanitize_symbol_name(name: str) -> str:
    """``name`` as a valid C symbol component."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


def arch_name(device) -> str:
    """The CuTe DSL target of ``device`` (``"sm_100a"``, ``"sm_103a"``, ``"sm_107a"``)."""
    major, minor = compute_capability(device)
    return f"sm_{major}{minor}a"


def compile_kernel(kernel_name: str, device, kernel: Any, *args: Any) -> Any:
    """``cute.compile(kernel, *args)`` for CUDA ``device`` as a tvm-ffi object, cached in-process per device and on disk by
    ``cudnn.frost.compiled_cache`` under ``kernel_name`` (the kernel's static identity). Compiled under the device's context
    and for that part's own target, so on a host mixing parts no kernel is built for, or loaded on, another one."""
    from cudnn.frost.compiled_cache import compile_cached
    from cudnn.frost.device import device_context

    device = resolve_device(device)
    with device_context(device.index):
        return compile_cached(
            kernel,
            *args,
            cache_key=f"{CACHE_MODULE}_v{CACHE_VERSION}_{kernel_name}",
            symbol=CACHE_MODULE,
            options=f"--enable-tvm-ffi --gpu-arch={arch_name(device)}",
        )
