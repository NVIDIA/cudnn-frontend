# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant sampling: the row class ``lse.row`` (softmax, log-softmax and token log-probabilities), the
inverse-CDF draw class ``sample.icdf.v1`` and the top-k / top-p / min-p kept-set class ``support.row.v1`` of the
truncated draws.

Its ops are public through ``cudnn.ops.sampling`` alone; this package exports the classes' receipts and their error
class. Light imports only: the exports load on first access (the error class needs torch), and the CuTeDSL kernels on
an op's first call (after the DSL version gate), so that the specification modules (:mod:`.spec`, :mod:`.sterm`,
:mod:`.schedule`, :mod:`.classes`, :mod:`.stream`, :mod:`.draw_spec`, :mod:`.draw_schedule`, :mod:`.support_spec`,
:mod:`.support_schedule`, :mod:`._keys`) import without a tensor framework or the DSL."""

from importlib import import_module

_EXPORT_MODULES = {
    "softmax_fingerprint": ".classes",
    "log_softmax_fingerprint": ".classes",
    "log_probs_fingerprint": ".classes",
    "fingerprint": ".classes",
    "class_name": ".classes",
    "BatchInvariantUnsupportedError": "._support",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    if name in _EXPORT_MODULES:
        value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
