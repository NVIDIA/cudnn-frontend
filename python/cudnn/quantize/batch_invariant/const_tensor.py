# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/const_tensor.py (76f90ef94).

"""Cached device constants for the batch-invariant quantization APIs.

A kernel argument that is a constant filled from a Python scalar (such as the global scale of the NVFP4 quantizer)
would otherwise allocate and launch a fill kernel on every call. The kernels only read such a tensor, so one fill per
``(kind, device, dtype, value, shape)`` serves every call with that value: :func:`const_fill` returns the cached tensor
and the call issues no kernel of its own for it.

Ordering follows :mod:`cudnn.frost.init_order`: the fill runs on the creating call's stream and is recorded with
:func:`init_order.record` before publication; a call on any stream orders behind pending fills via
:func:`init_order.order_behind` (device-side ``wait_event``, zero host synchronization; empty in the steady state).
Inside a CUDA-graph capture on the tensor's device the cache is not consulted: the call fills its own tensor into the
graph, as every call did before (an event recorded outside a capture cannot be waited on inside it). The cache is
bounded per ``kind``; past the bound a call fills a fresh tensor.
"""

from __future__ import annotations

import struct
import threading
from typing import Dict, Tuple

import torch

from cudnn._torch_stream import device_context
from cudnn.frost import init_order

__all__ = ["const_fill"]

#: (kind, device, dtype, value key, shape) -> tensor
_CACHE: Dict[tuple, torch.Tensor] = {}
#: entries per ``kind``: past the bound a call of that kind fills a fresh tensor; another kind's entries are unaffected
_CACHE_MAX = 256
_COUNTS: Dict[str, int] = {}
_MISS_LOCK = threading.Lock()


def _value_key(value):
    """The key of a value that is not its own key (:func:`const_fill` uses a plain int and a nonzero, non-NaN float as
    they stand). A Python float by its IEEE-754 bits -- ``+0.0`` and ``-0.0`` are different tensors (``0.0 == -0.0``
    would share a dict key and the result would depend on which was filled first), and a NaN is one entry instead of a
    new one per call (``nan != nan`` never finds its own key); an int (or bool) by its value."""
    if isinstance(value, float):
        return ("f", struct.pack("<d", value))
    if isinstance(value, (bool, int)):
        return ("i", int(value))
    return ("o", value)


def const_fill(shape: Tuple[int, ...], value, dtype: torch.dtype, device, kind: str = "const") -> torch.Tensor:
    """The tensor ``torch.full(shape, value, dtype=dtype, device=device)``, cached per ``(kind, device, dtype, value,
    shape)`` and ordered across streams through :mod:`cudnn.frost.init_order`; ``kind`` names the user, each with its
    own bound. The caller must only read it. Entries are never evicted: a tensor handed out may still be read by a
    kernel in flight on another stream, and the bound-and-fallback keeps every such tensor alive."""
    dev = device
    if type(dev) is not torch.device:
        dev = torch.device(device)
    if dev.type != "cuda":
        return torch.full(shape, value, dtype=dtype, device=dev)
    index = dev.index
    current = torch.cuda.current_device()
    if index is None:
        index = current
        dev = torch.device("cuda", index)
    if index != current:
        with device_context(dev):
            capturing = torch.cuda.is_current_stream_capturing()
    else:
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        return torch.full(shape, value, dtype=dtype, device=dev)
    tv = type(value)
    if (tv is float and value and value == value) or tv is int:
        # equal floats have equal bits except the two zeros, a NaN equals nothing, and equal ints are one value
        vkey = value
    else:
        vkey = _value_key(value)
    key = (kind, dev, dtype, vkey, shape)
    pending = init_order.pending_of(dev)
    t = _CACHE.get(key)
    if t is None:
        t = torch.full(shape, value, dtype=dtype, device=dev)
        if _COUNTS.get(kind, 0) >= _CACHE_MAX:
            return t
        init_order.record(pending, (t,))
        # Cache hits remain lock-free; serialize the miss publication so neither duplicate same-key races nor distinct
        # concurrent misses can replace a published tensor or exceed `_CACHE_MAX`.
        with _MISS_LOCK:
            won = _CACHE.get(key)
            if won is None:
                if _COUNTS.get(kind, 0) >= _CACHE_MAX:
                    return t
                _CACHE[key] = t
                _COUNTS[kind] = _COUNTS.get(kind, 0) + 1
                return t
            t = won
    if pending:
        init_order.order_behind(pending, torch.cuda.current_stream(dev), (init_order.span(t),))
    return t
