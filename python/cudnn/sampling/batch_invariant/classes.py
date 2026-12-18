# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/sampling/classes.py and the fingerprint registry of
# flashinfer/batch_invariant/__init__.py (e9d1911de3dc).

"""The receipts of the row class ``lse.row``: :func:`softmax_fingerprint`, :func:`log_softmax_fingerprint` and
:func:`log_probs_fingerprint` (the fingerprints of ``cudnn.ops.sampling.softmax_forward``, ``log_softmax_forward`` and
``log_probs_forward`` under ``batch_invariant=True``).

The three APIs run one class, ``lse.row``, whose specification is a function of the vocabulary ``N`` (the two row
trees), the input dtype (the output conversion of the probabilities; the leaves of a 16-bit input are its exact
widenings, so ``softmax`` with ``out_dtype=torch.float32`` is the fp32 input's specification) and whether a temperature
enters the scale (``c = LOG2E`` or ``div(LOG2E, T)``). The batch, the configuration the dispatcher picks, the SM count,
PDL and the layout enter nothing. Two outputs with the same receipt, the same inputs and the same GPU architecture are the
same bits; a receipt change is a release-note item. Light imports only: torch is imported only to name a ``torch.dtype``.

The generic :func:`fingerprint` (``fingerprint(op, **dims)``) and :func:`class_name` cover every batch-invariant sampling
op under its operator name, with the registry's dimension rules (a fixed dimension that is missing or ``None`` raises
``TypeError``, an unknown one ``TypeError``, an op without a class ``ValueError``): ``fingerprint("softmax", N=, dtype=,
temperature=[, out_dtype=])``, ``fingerprint("log_softmax", N=, dtype=, temperature=[, out_dtype=])``,
``fingerprint("log_probs", N=, dtype=, temperature=[, top_k=, top_p=, min_p=, filter_apply_order=])`` (with a filter the
kept-set log-probability: the row class's receipt joined with the support class's), ``fingerprint("sampling_from_probs",
N=, dtype=)``, ``fingerprint("sampling_from_logits", N=, dtype=[, temperature=])``, and the truncated samplers'
``fingerprint("top_k_sampling_from_probs", N=, dtype=)``, ``fingerprint("top_p_sampling_from_probs", ...)``,
``fingerprint("min_p_sampling_from_probs", ...)``, ``fingerprint("top_k_top_p_sampling_from_probs", N=, dtype=[,
filter_apply_order=])`` and ``fingerprint("top_k_top_p_sampling_from_logits", N=, dtype=[, filter_apply_order=,
temperature=])`` -- the receipts of the ``cudnn.ops.sampling`` functions ``<op>_forward``, a sampler's without
``sampling_`` (``top_k_sampling_from_probs``: ``top_k_from_probs_forward``). The two samplers run
the draw class ``sample.icdf.v1`` (``draw_spec.py``): its specification is a function of the vocabulary (the sum tree and
the prefix nodes read from it) and of whether the weights are the given probabilities or the ``lse.row`` weights of the
logits; the input dtype is a validated dimension that enters nothing (the leaves of a 16-bit input are its exact
widenings and the draw converts no output). The five truncated samplers run no class of their own: the kept set is
``support.row.v1`` (``support_spec.py``: the filter set and order, the selection rules, the vocabulary's sum tree and the
weight form) and the draw over it is ``sample.icdf.v1``'s reading of the masked tree, so their receipt joins the two
fingerprints."""

from __future__ import annotations

from typing import Any, Callable, Dict, NamedTuple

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
    """The receipt of ``cudnn.ops.sampling.log_probs_forward(..., batch_invariant=True)`` without a filter (with or
    without ``return_lse``): the dimensions of :func:`softmax_fingerprint`; the number of token ids per row enters
    nothing. With ``top_k`` / ``top_p`` / ``min_p`` the receipt is ``fingerprint("log_probs", ..., top_k=, top_p=,
    min_p=, filter_apply_order=)``, which the order enters even with one filter: there it changes the receipt but
    not the bytes."""
    _require_dims("log_probs_fingerprint", N=N, dtype=dtype, temperature=temperature)
    return _log_probs_fingerprint(N, dtype, temperature)


# ---------------------------------------------------------------- the draws (sample.icdf.v1) and the kept sets (support.row.v1)
def _draw_fingerprint(N: int, dtype, from_logits: bool = False, temperature: bool = False) -> str:
    from .draw_spec import spec_fingerprint

    in_fmt = _in_fmt(dtype)
    return spec_fingerprint(int(N), bool(from_logits), in_fmt, bool(temperature))


def _support_fingerprint(N: int, dtype, filters, from_logits: bool, temperature: bool = False) -> str:
    """The support class's fingerprint (``support_spec.py``): the filter set, the selection rules, the vocabulary
    (the sum tree the kept mass is read from), the weight form (with or without a temperature in the scale) and the
    output format. The class has no registry entry of its own: the truncated samplers' and ``log_probs``' receipts join
    it."""
    from .support_spec import spec_fingerprint

    return spec_fingerprint(filters, int(N), bool(from_logits), _in_fmt(dtype), bool(temperature))


def _kept_log_probs_fingerprint(
    N: int,
    dtype,
    temperature,
    top_k=None,
    top_p=None,
    min_p=None,
    filter_apply_order: str = "top_k_first",
) -> str:
    """``log_probs``' receipt with the optional filters: the row class's, or with a filter the kept-set
    log-probability's -- the row class's (the token's chain, the temperature form) joined with the support class's (the
    filter set and order, the vocabulary's tree); the parameter values move nothing, their presence does."""
    from .support_spec import Filters

    base = _lse_row_fingerprint(N, dtype, temperature)
    if top_k is None and top_p is None and min_p is None:
        return base
    filters = Filters(
        top_k=1 if top_k is not None else None,
        top_p=1.0 if top_p is not None else None,
        min_p=0.0 if min_p is not None else None,
        order=filter_apply_order,
    )
    return f"{base}+{_support_fingerprint(N, dtype, filters, True, bool(temperature))}"


def _draw_support_fingerprint(N: int, dtype, filters, from_logits: bool, temperature: bool = False) -> str:
    """The truncated samplers' receipt: the draw class's fingerprint (the tree the kept mass and the prefixes are read
    from) joined with the support class's (the kept set); no class of its own. For logits both halves embed the scale
    ``c``, so a temperature in the scale is another receipt."""
    return f"{_draw_fingerprint(N, dtype, from_logits, temperature)}+" f"{_support_fingerprint(N, dtype, filters, from_logits, temperature)}"


def _top_k_sampling_fingerprint(N: int, dtype) -> str:
    from .support_spec import Filters

    return _draw_support_fingerprint(N, dtype, Filters(top_k=1), False)


def _top_p_sampling_fingerprint(N: int, dtype) -> str:
    from .support_spec import Filters

    return _draw_support_fingerprint(N, dtype, Filters(top_p=1.0), False)


def _min_p_sampling_fingerprint(N: int, dtype) -> str:
    from .support_spec import Filters

    return _draw_support_fingerprint(N, dtype, Filters(min_p=0.0), False)


def _top_k_top_p_sampling_probs_fingerprint(N: int, dtype, filter_apply_order: str = "top_k_first") -> str:
    from .support_spec import Filters

    return _draw_support_fingerprint(N, dtype, Filters(top_k=1, top_p=1.0, order=filter_apply_order), False)


def _top_k_top_p_sampling_logits_fingerprint(N: int, dtype, filter_apply_order: str = "top_k_first", temperature: bool = False) -> str:
    from .support_spec import Filters

    return _draw_support_fingerprint(
        N,
        dtype,
        Filters(top_k=1, top_p=1.0, order=filter_apply_order),
        True,
        bool(temperature),
    )


def _draw_probs_fingerprint(N: int, dtype) -> str:
    return _draw_fingerprint(N, dtype, False)


def _draw_logits_fingerprint(N: int, dtype, temperature=False) -> str:
    """The logits form's receipt: the draw over ``lse.row``'s weights, with or without a temperature in the scale."""
    return _draw_fingerprint(N, dtype, True, bool(temperature))


# ------------------------------------------------------------------------------------------------------------ the registry
class ClassInfo(NamedTuple):
    """A consistency class behind an op: its name, the fixed dimensions its fingerprint takes, the function computing the
    fingerprint from them, the optional dimensions (flags of the specification with a default) the function also accepts,
    a note the missing-dimension error carries, and the waivers: pairs ``(flag, dim)`` of an optional flag that, when set,
    names a class in which the fixed dimension ``dim`` is not a dimension (it is then not required)."""

    name: str
    dims: tuple
    fingerprint: Callable[..., str]
    optional: tuple = ()
    note: str = ""
    waived: tuple = ()


def register(classes: Dict[str, Any], class_info: Any) -> None:
    """Add the sampling classes to a registry of :class:`ClassInfo`-shaped records (``classes[op] = class_info(name, dims,
    fingerprint, optional)``; :data:`CLASSES` is this module's): ``softmax``, ``log_softmax`` and ``log_probs`` take the
    vocabulary ``N``, the input ``dtype`` and whether a ``temperature`` is given; ``softmax`` optionally ``out_dtype`` (f32:
    the probabilities before the output conversion), ``log_softmax`` optionally ``out_dtype`` (the input's 16-bit dtype:
    the converted row, the 16-bit output member); ``sampling_from_probs`` and ``sampling_from_logits`` (the draw class)
    take ``N`` and the input ``dtype``, ``sampling_from_logits`` optionally whether a ``temperature`` enters the scale; the
    five truncated samplers take ``N`` and ``dtype``, the two top-k + top-p ones optionally ``filter_apply_order``, the
    logits one optionally whether a ``temperature`` enters the scale; ``log_probs`` optionally the filters (``top_k`` /
    ``top_p`` / ``min_p`` / ``filter_apply_order``: the kept-set log-probability's joined receipt)."""
    dims = ("N", "dtype", "temperature")
    classes["softmax"] = class_info("lse.row", dims, _lse_row_fingerprint, ("out_dtype",))
    classes["log_softmax"] = class_info("lse.row", dims, _log_softmax_fingerprint, ("out_dtype",))
    classes["log_probs"] = class_info(
        "lse.row",
        dims,
        _kept_log_probs_fingerprint,
        ("top_k", "top_p", "min_p", "filter_apply_order"),
    )
    # the inverse-CDF draw (draw_api.py): one class with two weight forms (the given probabilities / the lse.row weights
    # of the logits, with or without a temperature in the scale), hence the fingerprints per vocabulary; the input dtype
    # enters nothing
    classes["sampling_from_probs"] = class_info("sample.icdf.v1", ("N", "dtype"), _draw_probs_fingerprint)
    classes["sampling_from_logits"] = class_info("sample.icdf.v1", ("N", "dtype"), _draw_logits_fingerprint, ("temperature",))
    # the truncated samplers (draw_support_api.py): the support class's kept set, then the draw class over it -- the
    # fingerprint joins the two (the filter set per entry, the order a dimension of the top-k + top-p entries); the dtype
    # is validated and enters nothing (both constituents widen a 16-bit input exactly and convert no output)
    joined = "sample.icdf.v1+support.row.v1"
    classes["top_k_sampling_from_probs"] = class_info(joined, ("N", "dtype"), _top_k_sampling_fingerprint)
    classes["top_p_sampling_from_probs"] = class_info(joined, ("N", "dtype"), _top_p_sampling_fingerprint)
    classes["min_p_sampling_from_probs"] = class_info(joined, ("N", "dtype"), _min_p_sampling_fingerprint)
    classes["top_k_top_p_sampling_from_probs"] = class_info(
        joined,
        ("N", "dtype"),
        _top_k_top_p_sampling_probs_fingerprint,
        ("filter_apply_order",),
    )
    classes["top_k_top_p_sampling_from_logits"] = class_info(
        joined,
        ("N", "dtype"),
        _top_k_top_p_sampling_logits_fingerprint,
        ("filter_apply_order", "temperature"),
    )


#: The sampling ops' classes, by operator name (:func:`register`).
CLASSES: Dict[str, ClassInfo] = {}
register(CLASSES, ClassInfo)


def fingerprint(op: str, **dims) -> str:
    """The receipt of a batch-invariant sampling output: the fingerprint of the consistency class the op ``op`` (the
    operator name of the ``cudnn.ops.sampling`` function ``<op>_forward``, a sampler's without ``sampling_``) computes
    under ``batch_invariant=True`` for the fixed dimensions ``dims`` (the module docstring lists them per op). Two
    outputs with the same fingerprint, the same inputs and the same GPU architecture are the same bits, whatever the
    batch, the configuration the dispatcher picked or the entry; a fingerprint change is a release-note item. An op
    without a class raises ``ValueError``; an unknown dimension, or a fixed one that is missing or ``None``, raises
    ``TypeError``."""
    info = CLASSES.get(op)
    if info is None:
        raise ValueError(f"no batch-invariant class behind {op!r}; the APIs with one are {sorted(CLASSES)}")
    unknown = sorted(set(dims) - set(info.dims) - set(info.optional))
    if unknown:
        raise TypeError(f"fingerprint({op!r}) takes the fixed dimensions {list(info.dims)} and the optional {list(info.optional)}, not {unknown}")
    # a fixed dimension has no default: one passed as None is as missing as one left out
    waived = {d for flag, d in info.waived if dims.get(flag)}
    missing = [d for d in info.dims if dims.get(d) is None and d not in waived]
    if missing:
        raise TypeError(f"fingerprint({op!r}) needs the fixed dimensions {missing}" + (f": {info.note}" if info.note else ""))
    return info.fingerprint(**dims)


def class_name(op: str) -> str:
    """The consistency class name behind the op ``op`` (``"lse.row"``, ``"sample.icdf.v1"`` or
    ``"sample.icdf.v1+support.row.v1"``); an op without a class raises ``ValueError``."""
    info = CLASSES.get(op)
    if info is None:
        raise ValueError(f"no batch-invariant class behind {op!r}; the APIs with one are {sorted(CLASSES)}")
    return info.name
