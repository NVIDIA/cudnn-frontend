# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/attention/batch_invariant/neutral.py (4240c662f91c).

"""The per-tensor ``k_scale`` / ``v_scale`` arguments of the batch-invariant attention class.

A scale is ``None``, a real number, or a one-element floating-point tensor. The per-tensor low-bit KV classes take the two
scales as operands (:func:`scale_value`); every other class takes them at ``None`` or exactly ``1.0``, which multiplies
nothing (:func:`check_unit_scales`). A device tensor is read back at most once per tensor version (:func:`resolve_scale`).
"""

from __future__ import annotations

import numbers
import weakref
from typing import Dict, Mapping, Optional, Tuple

import torch

from .support import unsupported

_UNIT_SCALES = "unscaled K / V (k_scale / v_scale of None or exactly 1.0, as a number or a one-element floating-point tensor)"
_SCALE_FORMS = (
    "a Python number or a one-element floating-point tensor (a device tensor is read once per tensor version; inside a "
    "CUDA-graph capture its value must already be known: pass a Python number or a CPU tensor, or call once before the capture)"
)
# device scale tensors already read: id(tensor) -> (weak reference to the tensor, its version when read, the value)
_DEVICE_SCALES: Dict[int, Tuple[weakref.ref, Optional[int], float]] = {}


def _scale_version(value: torch.Tensor) -> Optional[int]:
    """The version a remembered scale is keyed on: the tensor's version counter, or ``None`` for an inference tensor,
    which has none (reading ``_version`` on it raises)."""
    return None if value.is_inference() else value._version


def _read_device_scale(value: torch.Tensor) -> float:
    """The one device readback of a scale tensor (a synchronisation point)."""
    return float(value.item())


def resolve_scale(class_name: str, name: str, value, limit: str = _UNIT_SCALES):
    """The host number of one scale argument, for eager and CUDA graph mode alike (``None``, no scale, stays ``None``):

    * a real number (``numbers.Real``: a Python int or float, a numpy integer or floating scalar; not a bool) is itself;
    * a one-element floating-point CPU tensor is read on the host at every call;
    * a one-element floating-point device tensor is read back at most once per tensor version: the value is remembered
      for the tensor object (held through a weak reference, so a recycled ``id`` cannot alias it) and its ``_version``,
      and later calls with the same unmodified tensor issue no readback and no synchronisation. An in-place write bumps
      the version and the next call reads again. A tensor created under ``torch.inference_mode()`` has no version
      counter: it is read once for the tensor object. Storage changed without a version bump (``set_``, writes through a
      raw pointer or another framework's view, an in-place write to an inference tensor) is the caller's responsibility.
      A CUDA-graph capture cannot read the device: a tensor whose value is not known when a forward executes inside a
      capture raises, so it is resolved by a call before the capture (the warm-up forward).

    Any other form (several elements, an integer or bool tensor, a bool, a string or another non-number) raises the
    typed error. ``limit``: the calling class's statement of the scales it takes, quoted in those refusals."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise unsupported(class_name, f"{name} as a tensor of {value.numel()} elements", limit)
        if not value.dtype.is_floating_point:
            raise unsupported(class_name, f"{name} as a tensor of dtype {value.dtype}", limit)
        if value.device.type == "cpu":
            return value.item()
        key = id(value)
        known = _DEVICE_SCALES.get(key)
        version = _scale_version(value)
        if known is not None and known[0]() is value and known[1] == version:
            return known[2]
        if value.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise unsupported(
                class_name,
                f"{name} as a tensor on {value.device} first seen inside a CUDA-graph capture (its value cannot be read there)",
                _SCALE_FORMS,
            )
        number = _read_device_scale(value)

        def forget(ref, key=key):
            entry = _DEVICE_SCALES.get(key)
            if entry is not None and entry[0] is ref:
                del _DEVICE_SCALES[key]

        _DEVICE_SCALES[key] = (weakref.ref(value, forget), version, number)
        return number
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise unsupported(class_name, f"{name}={value!r} ({type(value).__name__})", limit)
    return value


def check_unit_scales(class_name: str, named: Mapping[str, object]) -> None:
    """Each scale of ``named`` must be ``None`` or exactly one (compared with ``1.0`` exactly, no tolerance;
    :func:`resolve_scale` says which forms of the argument are read). A unit scale multiplies nothing, so it is the unscaled
    class; any other value is a term the class does not have."""
    for name, value in named.items():
        if value is None:
            continue
        shown = resolve_scale(class_name, name, value, _UNIT_SCALES)
        if float(shown) != 1.0:
            raise unsupported(class_name, f"{name}={shown!r}", _UNIT_SCALES)


def scale_value(x, name: str, class_name: str) -> float:
    """A per-tensor scale a class takes as an operand (the ``k_scale`` / ``v_scale`` of a per-tensor low-bit KV class):
    ``None`` (1.0), or the host number of :func:`resolve_scale` -- so a one-element device tensor is read back once per
    tensor version, not at every forward, and its value is on the host when the class folds it into its constants. A form
    that is not a scale raises the class's typed error."""
    if x is None:
        return 1.0
    return float(resolve_scale(class_name, name, x, f"{name} as the class's per-tensor scale: {_SCALE_FORMS}"))
