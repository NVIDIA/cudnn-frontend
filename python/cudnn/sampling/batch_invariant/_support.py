# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/support.py (e9d1911de3dc).

"""The gates of the batch-invariant sampling classes: the device and DSL check of a class, the "unsupported raises" rule,
and the checks of caller-owned output buffers. Imports torch (the entries import it anyway); never the CuTe DSL."""

from __future__ import annotations

import functools
from typing import Iterable, Tuple

import torch

from cudnn.quantize.batch_invariant.api import _check_device, _require_cutedsl


class BatchInvariantUnsupportedError(ValueError):
    """``batch_invariant=True`` was asked for an input the batch-invariant class does not cover.

    The mode never falls back to a non-invariant kernel: an unsupported shape, dtype, layout or device raises this
    error, whose message names the class and the limit."""


def unsupported(class_name: str, what: str, limit: str) -> BatchInvariantUnsupportedError:
    return BatchInvariantUnsupportedError(
        f"batch_invariant=True: the class `{class_name}` does not support {what}; the limit is {limit}. "
        "The batch-invariant mode never falls back to another kernel."
    )


def _arch_names(archs: Iterable[Tuple[int, int]]) -> str:
    return " / ".join(f"SM{a}{b}" for a, b in archs)


def check_device(device: torch.device, class_name: str, archs: Iterable[Tuple[int, int]]) -> None:
    """The class's gates on ``device``, in order: a CUDA device (:class:`BatchInvariantUnsupportedError` otherwise), one
    of the compute capabilities ``archs`` the class ``class_name`` supports (``NotImplementedError`` naming them
    otherwise), a CuTe DSL at the floor that can target the part (``ImportError`` naming the version otherwise), and a DSL
    that builds for this device in this process (``NotImplementedError`` naming the device otherwise: the DSL builds for
    CUDA device 0 unless ``CUTE_DSL_ARCH`` names the target). Runs before any kernel module is imported. A passing check
    is cached per (CUDA ordinal, class, archs) for the process, since neither the part nor the installed DSL changes
    within it; a failing check is not cached and raises again on the next call."""
    if device.type != "cuda":
        raise unsupported(class_name, f"device {device}", f"a CUDA device of architecture {_arch_names(archs)}")
    _check_device_cached(torch.cuda.current_device() if device.index is None else device.index, class_name, tuple(archs))


@functools.cache
def _check_device_cached(index: int, class_name: str, archs: Tuple[Tuple[int, int], ...]) -> None:
    device = torch.device("cuda", index)
    _check_device(device, class_name, archs)
    _require_cutedsl(f"batch-invariant sampling ({class_name})", device)
    target = _dsl_target_error(index)
    if target is not None:
        raise NotImplementedError(f"batch_invariant=True: the class `{class_name}` cannot be built for {device}: {target}")


@functools.cache
def _dsl_target_error(index: int):
    """FE's check that the CuTe DSL builds for CUDA device ``index`` (None) or why not, cached per ordinal: the DSL fixes
    its target once per process."""
    from cudnn.frost.device import device_context, dsl_target_error

    with device_context(index):
        return dsl_target_error()


def out_buffer(
    t,
    name: str,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    like: torch.Tensor,
    align: int = 16,
):
    """A caller-owned output buffer (an ``out=`` argument): ``None`` passes through; otherwise the tensor is checked and
    returned as given -- not requiring grad, not an inference tensor outside ``torch.inference_mode()`` (the kernel writes
    it outside autograd, where PyTorch refuses both in-place updates), not a negative view (its stored values are the
    negated logical ones), on ``like``'s device, of ``dtype`` and exactly ``shape``, contiguous and ``align``-byte aligned
    (the kernels store through vector copies). A buffer that fails is refused with ``ValueError``, never copied: an
    ``out=`` is written in place or not at all (CUDA graphs and framework-owned structures rely on the address)."""
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"{name} must be a tensor, got {type(t).__name__}")
    if t.requires_grad:
        raise ValueError(f"{name} requires grad: the kernel writes it outside autograd; pass a buffer that does not require grad")
    if t.is_inference() and not torch.is_inference_mode_enabled():
        raise ValueError(f"{name} is an inference tensor and the call is outside torch.inference_mode(), where PyTorch refuses in-place updates to it")
    if t.is_neg():
        raise ValueError(f"{name} is a negative view (its stored values are the negated logical ones); pass a plain buffer")
    if t.device != like.device:
        raise ValueError(f"{name} must be on {like.device}, got {t.device}")
    if t.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned (its storage offset is not)")
    return t


def byte_range(t: torch.Tensor) -> Tuple[int, int]:
    """The half-open byte range ``[start, end)`` a tensor's elements occupy, for any strides (the extent is the largest
    element offset plus one, times the element size); an empty tensor spans nothing."""
    start = t.data_ptr()
    numel = t.numel()
    if numel == 0:
        return (start, start)
    if t.is_contiguous():
        return (start, start + numel * t.element_size())
    extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True) if n > 1)
    return (start, start + extent * t.element_size())


def check_no_overlap(outputs, inputs, in_place=()):
    """An output buffer may overlap neither another output nor any input -- a partial overlap is a corruption (a row's
    values read after another row's store) -- except an output that IS the input it is allowed to replace in place:
    ``in_place`` lists the ``(output name, input name)`` pairs that must then describe the same elements, with the same
    dtype, shape, strides and start address (the kernel writes every element after the thread that owns it read it;
    equal byte ranges are not enough: another element mapping over the same bytes stores where other threads still
    read). ``outputs`` / ``inputs`` are ``(name, value)`` pairs whose tensors are checked (``None``, a Python-number
    temperature or a non-tensor buffer is skipped: the buffer's own check refuses the latter); a violation raises
    ``ValueError``. Without an output buffer there is nothing to check and no input is touched: the eager entries that
    allocate their outputs pay nothing for it."""
    outs = [(n, t, byte_range(t)) for n, t in outputs if isinstance(t, torch.Tensor)]
    if not outs:
        return
    ins = [(n, t, byte_range(t)) for n, t in inputs if isinstance(t, torch.Tensor)]

    def overlap(a, b):
        return a[0] < b[1] and b[0] < a[1]

    for i, (n, t, r) in enumerate(outs):
        for m, _, q in outs[i + 1 :]:
            if overlap(r, q):
                raise ValueError(f"{n} and {m} overlap in memory: the outputs need distinct buffers")
        for m, u, q in ins:
            if overlap(r, q):
                if (n, m) in in_place and (t.dtype, t.shape, t.stride(), t.data_ptr()) == (u.dtype, u.shape, u.stride(), u.data_ptr()):
                    continue
                how = " without aliasing it exactly (the same dtype, shape, strides and start address)" if (n, m) in in_place else ""
                raise ValueError(f"{n} overlaps {m} in memory{how}: an output buffer may not overlap an input")
