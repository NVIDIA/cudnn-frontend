# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/sampling/classes.py (e9d1911de3dc).

"""The receipts of the row class ``lse.row``: :func:`softmax_fingerprint`, :func:`log_softmax_fingerprint` and
:func:`log_probs_fingerprint` (the fingerprints of ``cudnn.ops.sampling.softmax_forward``, ``log_softmax_forward`` and
``log_probs_forward`` under ``batch_invariant=True``).

The three APIs run one class, ``lse.row``, whose specification is a function of the vocabulary ``N`` (the two row
trees), the input dtype (the output conversion of the probabilities; the leaves of a 16-bit input are its exact
widenings, so ``softmax`` with ``out_dtype=torch.float32`` is the fp32 input's specification) and whether a temperature
enters the scale (``c = LOG2E`` or ``div(LOG2E, T)``). The batch, the configuration the dispatcher picks, the SM count,
PDL and the layout enter nothing. Two outputs with the same receipt, the same inputs and the same GPU architecture are the
same bits; a receipt change is a release-note item. Light imports only: torch is imported only to name a ``torch.dtype``."""

from __future__ import annotations

_DTYPE_NAMES = {
    "bf16": "bf16",
    "f16": "f16",
    "fp16": "f16",
    "f32": "f32",
    "fp32": "f32",
}


def _in_fmt(dtype) -> str:
    """The class's name of an input dtype: ``"bf16"`` / ``"f16"`` / ``"f32"`` (a string or a ``torch.dtype``)."""
    if isinstance(dtype, str):
        if dtype in _DTYPE_NAMES:
            return _DTYPE_NAMES[dtype]
        raise ValueError(f"dtype {dtype!r}: one of bf16 / f16 / f32")
    import torch

    names = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
    if dtype in names:
        return names[dtype]
    raise ValueError(f"dtype {dtype!r}: one of torch.bfloat16 / float16 / float32")


def _lse_row_fingerprint(N: int, dtype, temperature, out_dtype=None) -> str:
    from .spec import spec_fingerprint

    in_fmt = _in_fmt(dtype)
    if out_dtype is not None:
        out_fmt = _in_fmt(out_dtype)
        if out_fmt == "f32":
            in_fmt = "f32"  # the probabilities before the output conversion: the fp32 input's specification
        elif out_fmt != in_fmt:
            raise ValueError(
                f"out_dtype {out_dtype!r}: the input dtype or f32 (the class converts its probabilities to the input dtype or leaves them in fp32)"
            )
    return spec_fingerprint(int(N), in_fmt, bool(temperature))


def _log_softmax_fingerprint(N: int, dtype, temperature, out_dtype=None) -> str:
    """``log_softmax``'s receipt: the class fingerprint, or with ``out_dtype`` the input's 16-bit dtype the 16-bit output
    member's (the log-softmax element converted once to the input format: a different output, a different receipt)."""
    from .spec import spec_fingerprint

    in_fmt = _in_fmt(dtype)
    cvt = False
    if out_dtype is not None:
        out_fmt = _in_fmt(out_dtype)
        if out_fmt == in_fmt and in_fmt != "f32":
            cvt = True
        elif out_fmt != "f32":
            raise ValueError(f"out_dtype {out_dtype!r}: the input dtype (the 16-bit output member) or f32 (the fp32 row)")
    return spec_fingerprint(int(N), in_fmt, bool(temperature), logprobs_cvt=cvt)


def _log_probs_fingerprint(N: int, dtype, temperature) -> str:
    """``log_probs``'s receipt: the row class's (the token's chain is the log-softmax element's, the temperature form)."""
    return _lse_row_fingerprint(N, dtype, temperature)


def _require_dims(op: str, **dims) -> None:
    # a fixed dimension has no default: one passed as None is as missing as one left out
    missing = [d for d, v in dims.items() if v is None]
    if missing:
        raise TypeError(f"{op} needs the fixed dimensions {missing}")


def softmax_fingerprint(N: int, dtype, temperature, out_dtype=None) -> str:
    """The receipt of ``cudnn.ops.sampling.softmax_forward(..., batch_invariant=True)`` for vocabulary ``N``, the logits'
    ``dtype`` (``torch.bfloat16`` / ``torch.float16`` / ``torch.float32`` or ``"bf16"`` / ``"f16"`` / ``"f32"``) and
    whether a ``temperature`` is given (``bool(temperature)``; its value enters nothing). ``out_dtype=torch.float32`` names
    the probabilities before the output conversion (the fp32 input's receipt); ``None`` or the input dtype the plain one.
    Returns ``"lse-row-<16 hex digits>"``."""
    _require_dims("softmax_fingerprint", N=N, dtype=dtype, temperature=temperature)
    return _lse_row_fingerprint(N, dtype, temperature, out_dtype)


def log_softmax_fingerprint(N: int, dtype, temperature, out_dtype=None) -> str:
    """The receipt of ``cudnn.ops.sampling.log_softmax_forward(..., batch_invariant=True)``: the dimensions of
    :func:`softmax_fingerprint`; ``out_dtype`` the input's 16-bit dtype names the 16-bit output member (the row
    converted once to the input dtype, its own receipt), ``None`` or ``torch.float32`` the fp32 row."""
    _require_dims("log_softmax_fingerprint", N=N, dtype=dtype, temperature=temperature)
    return _log_softmax_fingerprint(N, dtype, temperature, out_dtype)


def log_probs_fingerprint(N: int, dtype, temperature) -> str:
    """The receipt of ``cudnn.ops.sampling.log_probs_forward(..., batch_invariant=True)`` (with or without
    ``return_lse``): the dimensions of :func:`softmax_fingerprint`; the number of token ids per row enters nothing."""
    _require_dims("log_probs_fingerprint", N=N, dtype=dtype, temperature=temperature)
    return _log_probs_fingerprint(N, dtype, temperature)
