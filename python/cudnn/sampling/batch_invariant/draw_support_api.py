# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/sampling/draw_support_api.py (e9d1911de3dc).

"""Torch-facing entry points of the truncated draw: the support class's kept set, then the draw class over it.

The public functions (``cudnn.ops.sampling``, defined in :mod:`.api`) serve ``batch_invariant=True`` only. :func:`top_k_from_probs_forward`,
:func:`top_p_from_probs_forward`, :func:`min_p_from_probs_forward`,
:func:`top_k_top_p_from_probs_forward` and :func:`top_k_top_p_from_logits_forward` draw one token per
output row from the kept set of ``support.row.v1`` (top-k: the k-th largest weight, ties kept; top-p: the smallest
upward-closed set whose declared fixed-point mass reaches ``p``; min-p: ``w >= mul(w_max, min_p)``;
``filter_apply_order`` the two orders of the support class), drawn by ``sample.icdf.v1``'s inverse CDF over the
canonical sum tree of the kept weights (the dropped ones ``+0``) at the fp32 uniform of the request-keyed stream
(``stream.py``: the row's ``(seed, offset)``, the draw index the Philox counter). The RNG is the classes' own, as for
``from_probs_forward``: one key per output row, and the slot in the batch enters nothing. No class of its own:
the kept set is the support class's integer procedure and the draw is the draw class's reading of the masked tree
(``classes.py`` joins the two fingerprints).

:func:`top_k_sampling_from_probs_batch_invariant`, :func:`top_p_sampling_from_probs_batch_invariant`,
:func:`min_p_sampling_from_probs_batch_invariant`, :func:`top_k_top_p_sampling_from_probs_batch_invariant` and
:func:`top_k_top_p_sampling_from_logits_batch_invariant` are the same draws with the argument forms of the FlashInfer
functions they serve (``indices`` / ``generator`` / ``seed`` / ``offset`` positional, the test hooks ``config=`` /
``sm_count=``), returning a tensor or a tuple. :func:`draw_support` is the generic entry the tests drive (``config=``
to force a member of the enumerated space, ``sm_count=`` to ask the dispatcher for another part's pick, ``draw=`` the
block index, ``return_logprob`` the drawn token's log-probability under the full distribution -- ``lse.row``'s
``log_probs`` at the token, what a trainer re-scores -- and ``return_kept_logprob`` the one renormalised over the kept
set, the probability it was drawn with). :func:`kept_log_probs` is the score form behind ``log_probs_forward(...,
top_k= / top_p= / min_p=)``. Every unsupported input raises (:class:`BatchInvariantUnsupportedError` for an input
outside the classes); nothing falls back.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import functools
import numbers

import torch

from cudnn._api import kernel_range
from cudnn._torch_stream import caller_stream, device_context
from cudnn.frost import init_order
from cudnn.frost.pdl import graph_pdl_default
from cudnn.quantize.batch_invariant.const_tensor import _value_key

from ._keys import INCREMENT_PER_ROW
from ._support import check_no_overlap, out_buffer, unsupported
from .api import (
    _DTYPE_STR,
    _aligned_rows,
    _pdl,
    _rows,
    _scalar_f32,
    _temperature,
    check_input,
)
from .draw_api import _check_per_row_keys, _resolve_keys, _row_keys, check_draw_launch_grid
from .schedule import BLOCK, SMEM_BUDGET, LSEConfig, device_sm_count, max_vec_elems
from .support_schedule import support_config
from .support_spec import ORDERS, Filters

#: The class name of the composition (``classes.py``): the draw class over the support class's kept set.
CLASS = "sample.icdf.v1+support.row.v1"
#: The compute capabilities the support class is stated and tested for: SM100 (B200), SM103 (B300), SM107 (Rubin).
SUPPORT_ARCHS = ((10, 0), (10, 3), (10, 7))
#: A truncated draw's NVTX label (``cudnn.kernel.<label>``) by its input kind and filter set (logits, top_k, top_p, min_p):
#: the public op that draws with them, as ``<op>_fwd``; a set no public op takes (the generic entry's) is named for the
#: kernel family, ``draw_support_fwd``.
_KERNEL_LABELS = {
    (False, True, False, False): "top_k_sampling_from_probs_fwd",
    (False, False, True, False): "top_p_sampling_from_probs_fwd",
    (False, False, False, True): "min_p_sampling_from_probs_fwd",
    (False, True, True, False): "top_k_top_p_sampling_from_probs_fwd",
    (True, True, True, False): "top_k_top_p_sampling_from_logits_fwd",
}


def _check_input(x: torch.Tensor, name: str) -> int:
    return check_input(x, name, CLASS, SUPPORT_ARCHS)


@functools.lru_cache(maxsize=None)
def _filters_for(use_k: bool, use_p: bool, use_m: bool, order: str) -> Filters:
    """The filter-set descriptor of a call (which filters, the order): the values are the class's placeholders (the kernel reads
    the per-row tensors), so one object per set -- its construction rounds the placeholders through the exact binary32 model."""
    return Filters(
        top_k=1 if use_k else None,
        top_p=1.0 if use_p else None,
        min_p=0.0 if use_m else None,
        order=order,
    )


def _row_param(
    value,
    M: int,
    lead: Tuple[int, ...],
    device,
    dtype: torch.dtype,
    name: str,
    hi: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], bool]:
    """``None`` -> ``(None, False)``; a scalar or a tensor of one value, of shape ``(M,)`` or of the input's leading
    shape -> ``((M,) tensor of dtype, True)``. The parameters are exact in their dtype (``top_k`` int32, ``top_p`` /
    ``min_p`` the binary32 values the class compares with); an integer ``top_k`` tensor of another width is clamped to
    ``[0, hi]`` (``hi = N``) in its own dtype before the int32 cast, so a value past the int32 range never wraps
    (``k <= 0`` keeps nothing and ``k >= N`` everything: the boundaries are preserved). A Python scalar comes as
    :func:`_check_filters` read it."""
    if value is None:
        return None, False
    if isinstance(value, torch.Tensor):
        value = value.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
        if value.dtype == dtype and value.device == device and value.dim() == 1 and value.shape[0] == M and value.is_contiguous():
            return value, True  # already the kernel's form: no copy, no view
        t = value.to(device=device)
        if dtype == torch.int32 and t.dtype != torch.int32 and not t.dtype.is_floating_point and hi is not None:
            t = t.clamp(0, hi)
        t = t.to(dtype=dtype).reshape(-1)
        if t.numel() == 1 and M != 1:
            t = t.expand(M)
        if t.shape != (M,):
            raise ValueError(
                f"{name} must be a scalar or a tensor of one value, of shape ({M},) or of the input's leading shape " f"{lead}; got {tuple(value.shape)}"
            )
        return t.contiguous(), True
    # The per-row tensor of a Python-scalar filter value is a cached device constant the kernel only reads: one fill per
    # (device, dtype, value, rows) serves every call with that scalar while it is among the most recently used
    # (``_scalar_rows``). A CUDA-graph capture fills its own tensor into the graph (an event recorded outside a capture
    # cannot be waited on inside it). A stream other than the filling one orders behind the fill
    # (``cudnn.frost.init_order``) and is recorded on the tensor, so the block of an evicted tensor is not reused under
    # that stream's reads.
    if device.index == torch.cuda.current_device():  # as const_fill does: no context entered on the current device
        capturing = torch.cuda.is_current_stream_capturing()
    else:
        with device_context(device):
            capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        return torch.full((M,), value, dtype=dtype, device=device), True
    t, filled_on = _scalar_rows(device, dtype, value if value else _value_key(value), M, value)
    if caller_stream(device.index) != filled_on:
        t.record_stream(torch.cuda.current_stream(device))
    pending = init_order.pending_of(device)
    if pending:  # empty in the steady state
        init_order.order_behind(pending, torch.cuda.current_stream(device), (init_order.span(t),))
    return t, True


@functools.lru_cache(maxsize=1024)
def _scalar_rows(device: torch.device, dtype: torch.dtype, key, M: int, value) -> Tuple[torch.Tensor, int]:
    """The ``(M,)`` tensor of a Python-scalar filter ``value`` and the raw handle of the stream that filled it, kept for the
    1024 most recently used ``(device, dtype, value, rows)``: a few filter values at every batch size a server runs, so a
    steady workload neither allocates nor fills. ``key`` is the value, or ``const_tensor._value_key`` of a zero (``+0.0``
    and ``-0.0`` are two tensors). The fill is recorded with ``cudnn.frost.init_order`` before the tensor is published."""
    t = torch.full((M,), value, dtype=dtype, device=device)
    init_order.record(init_order.pending_of(device), (t,))
    return t, caller_stream(device.index)


def _check_filters(top_k, top_p, min_p, M: int, Msrc: int, lead: Tuple[int, ...], src_lead: Optional[Tuple[int, ...]]):
    """Every refusal of the filter values, before any copy or allocation (``ValueError`` naming the filter), and the values
    as the class reads them: a tensor of one value (any shape), of one value per output row (shape ``(M,)`` or ``lead``)
    or, under an index gather (``src_lead`` the input's leading shape, ``None`` without one), of one value per source row
    (shape ``(Msrc,)`` or ``src_lead``), as given; a Python scalar a real number (not a str or a bool: ``int()`` /
    ``float()`` would take ``"5"`` or ``True``) in its filter's range -- for ``top_k`` an integer in the int32 range (a
    float is truncated toward zero), for ``top_p`` / ``min_p`` a number ``>= 0`` that rounds to a finite FP32 number -- as
    an int or as that FP32 value (the value the kernel compares with, rounded on the host as for a temperature)."""
    checked = []
    for value, name in ((top_k, "top_k"), (top_p, "top_p"), (min_p, "min_p")):
        if isinstance(value, torch.Tensor):
            shape = tuple(value.shape)  # the shape, not the count: a transposed tensor would give a row another row's value
            if value.numel() != 1 and src_lead is not None and shape not in ((Msrc,), src_lead):
                raise ValueError(f"{name}: with indices a per-row tensor has one entry per source row, of shape ({Msrc},) or {src_lead}; got {shape}")
            if value.numel() != 1 and src_lead is None and shape not in ((M,), lead):
                raise ValueError(f"{name} must be a scalar or a tensor of one value, of shape ({M},) or of the input's leading shape {lead}; got {shape}")
        elif value is not None:
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"{name} must be None, a real number or a tensor; got {type(value).__name__}")
            if name == "top_k":
                try:
                    v = int(value)
                except (OverflowError, ValueError):  # an infinite or NaN float
                    raise ValueError(f"{name}={value!r} out of the int32 range") from None
                if not (-(1 << 31) <= v < (1 << 31)):
                    raise ValueError(f"{name}={value!r} out of the int32 range")
            else:
                try:
                    v = float(value)
                except OverflowError:  # an integer beyond the float range
                    raise ValueError(f"{name} must be a finite number >= 0.0; got an integer beyond the float range") from None
                if not (v >= 0.0) or v != v or v == float("inf"):
                    raise ValueError(f"{name}={value!r} must be a finite number >= 0.0")
                v = _scalar_f32(v)  # binary32, round to nearest even: an FP64 value past FP32's range rounds to infinity
                if not (0.0 <= v < float("inf")):
                    raise ValueError(f"{name}={value!r} rounds to {v!r} in FP32: a {name} must round to a finite FP32 number >= 0.0")
            value = v
        checked.append(value)
    return checked


def _source_row_param(value, indices, idx, Msrc: int, name: str):
    """The rule for a per-row filter tensor under an index gather (FlashInfer's samplers take it so): one entry per SOURCE
    row (a row of ``probs`` / ``logits``), read at ``indices[i]`` for output ``i``, so outputs that map to the same row
    share it. Gathered here once, so every entry reads output ``i``'s threshold at ``indices[i]`` (an index outside the
    source rows reads row 0: that output is invalid anyway); a tensor of one value broadcasts; without ``indices`` the
    tensor is per row as given."""
    if indices is None or not isinstance(value, torch.Tensor) or value.numel() == 1:
        return value
    t = value.reshape(-1).to(idx.device)
    if t.numel() != Msrc:
        raise ValueError(f"{name}: with indices a per-row tensor has one entry per source row ({Msrc}); got " f"{t.numel()}")
    if Msrc == 0:
        return torch.zeros(idx.numel(), dtype=t.dtype, device=t.device)
    return t[idx.clamp(0, Msrc - 1)]


def draw_support(
    x: torch.Tensor,
    seed,
    offset,
    *,
    from_logits: bool = False,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    top_k: Optional[Union[int, torch.Tensor]] = None,
    top_p: Optional[Union[float, torch.Tensor]] = None,
    min_p: Optional[Union[float, torch.Tensor]] = None,
    order: str = "top_k_first",
    indices: Optional[torch.Tensor] = None,
    draw: int = 0,
    return_logprob: bool = False,
    return_kept_logprob: bool = False,
    enable_pdl: bool = False,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
    early_finish: str = "mass",
    count_list: Optional[bool] = None,
    return_valid: bool = True,
    return_mass: bool = True,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    kept_logprob_out: Optional[torch.Tensor] = None,
    _checked_n: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """One launch of the composition: ``{"samples"`` (int32, ``-1`` for an invalid row), ``"valid"`` (bool, with
    ``return_valid``), ``"mass"`` (with ``return_mass``)
    (fp32: the kept weights' canonical tree), with ``return_logprob`` (logits only) ``"logp"`` (fp32: the drawn token's
    natural log-probability under the FULL distribution at the given temperature, ``mul(add(z, neg(lg2(S))), LN2)`` with
    ``S`` the row's sum tree -- ``lse.row``'s ``log_probs`` at the token, bit for bit; never renormalised over the kept set;
    NaN where invalid) and with ``return_kept_logprob`` (logits only) ``"kept_logp"`` (fp32: the one renormalised over the
    kept set, ``mul(add(z, neg(lg2(mass))), LN2)``, the probability the token was drawn with; NaN where invalid)``}``, each of
    shape ``indices.shape`` or ``x.shape[:-1]``. ``top_k`` / ``top_p`` / ``min_p`` (at least one) are scalars or per-row
    tensors, ``order`` the support class's (``"top_k_first"``: top-p on the top-k kept mass; ``"joint"``: both on the
    row). ``seed`` / ``offset`` are the rows' keys (int64 / uint64 tensors of one value per output row; a single value for
    one row), ``draw`` the block of the stream the uniform is read from. A row whose kept mass is not a positive finite
    number (nothing kept: ``k <= 0``, no positive weight; a non-finite row) is invalid, and so is an output whose index
    lies outside the source rows. Bitwise identical for every ``config`` of the support kernel's space (one row per CTA,
    the staged share within the budget), every batch composition and every ``sm_count``; ``early_finish`` (``"mass"``,
    ``"all"``, ``""``) and ``count_list`` (``None``: the kernel's rule) are the selection's placements, pinned against each
    other by the suite. ``out`` (int32), ``logprob_out`` and ``kept_logprob_out`` (fp32; each
    implies its ``return_*``) are caller-owned buffers of the output shape, written in place and returned as given.
    ``enable_pdl`` launches with programmatic dependent launch (off under ``CUDNN_FRONTEND_DISABLE_PDL=1``).
    ``_checked_n`` is the vocabulary a public entry's gate already returned for ``x``, after which the entry checked the
    filters too (the gate and the filter checks then run once per call)."""
    name = "logits" if from_logits else "probs"
    N = _check_input(x, name) if _checked_n is None else _checked_n
    if order not in ORDERS:
        raise ValueError(f"order={order!r}: one of {ORDERS}")
    if top_k is None and top_p is None and min_p is None:
        raise ValueError("at least one of top_k / top_p / min_p (the plain draw is from_probs_forward / from_logits_forward)")
    if logprob_out is not None:
        return_logprob = True
    if kept_logprob_out is not None:
        return_kept_logprob = True
    if (return_logprob or return_kept_logprob) and not from_logits:
        raise ValueError("the drawn token's log-probability is defined for logits")
    if early_finish not in ("", "mass", "all"):
        raise ValueError(f"early_finish must be '', 'mass' or 'all', got {early_finish!r}")
    # an output may overlap neither another output nor an input, checked on the caller's tensors: the conversions below
    # copy (a negative view, a broadcast key, a temperature or filter tensor of another form), and a copy hides an alias
    check_no_overlap(
        [("out", out), ("logprob_out", logprob_out), ("kept_logprob_out", kept_logprob_out)],
        [
            ("x", x),
            ("seed", seed),
            ("offset", offset),
            ("indices", indices),
            ("temperature", temperature),
            ("top_k", top_k),
            ("top_p", top_p),
            ("min_p", min_p),
        ],
    )
    dev = x.device
    Msrc = x.numel() // N
    if indices is not None:
        if indices.dtype not in (torch.int32, torch.int64):
            raise unsupported(CLASS, f"indices of dtype {indices.dtype}", "int32 or int64 indices")
        lead: Tuple[int, ...] = tuple(indices.shape)
        M = indices.numel()
    else:
        lead = tuple(x.shape[:-1])
        M = Msrc
    elem_bytes = x.element_size()
    if config is None:
        try:
            config = support_config(N, M, elem_bytes, sm_count or device_sm_count(dev))
        except ValueError as e:  # no member of the space stages this row within the budget
            raise unsupported(CLASS, f"a vocabulary of {N} with {elem_bytes}-byte elements", str(e)) from None
    else:
        config.validate(N, elem_bytes)
        if config.rows_per_cta != 1:
            raise ValueError("the truncated draw needs a config with one row per CTA")
        if config.blocks_per_cta(N) * BLOCK * elem_bytes > SMEM_BUDGET:
            raise ValueError("the CTA's share of the row exceeds the staging budget: use a config with more CTAs per row")
        if config.vec_elems > max_vec_elems(N, elem_bytes):
            raise ValueError("config vector width exceeds the row alignment")
    check_draw_launch_grid(config, M, CLASS)  # before any copy or allocation
    _check_per_row_keys(seed, offset, M)  # the keys', the filters' and the temperature's refusals, before any copy too
    if _checked_n is None:  # a public entry checked the filters before it reserved the key
        top_k, top_p, min_p = _check_filters(top_k, top_p, min_p, M, Msrc, lead, tuple(x.shape[:-1]) if indices is not None else None)
    temp_t, c = _temperature(temperature, M, lead, dev) if from_logits else (None, 0.0)
    ob = out_buffer(out, "out", lead, torch.int32, x, 4)
    lb = out_buffer(logprob_out, "logprob_out", lead, torch.float32, x, 4) if return_logprob else None
    kb = out_buffer(kept_logprob_out, "kept_logprob_out", lead, torch.float32, x, 4) if return_kept_logprob else None
    x = x.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
    try:
        x2 = _rows(x, N, name)
    except ValueError:
        x2 = x.reshape(-1, N).contiguous()  # a strided view: copied first, a placement
    idx = None
    if indices is not None:
        idx = indices.resolve_neg().to(device=dev, dtype=torch.int64).reshape(-1).contiguous()
    seeds, offs = _row_keys(seed, offset, M, dev)
    # a per-row filter tensor is one entry per SOURCE row when indices is given
    top_k = _source_row_param(top_k, indices, idx, Msrc, "top_k")
    top_p = _source_row_param(top_p, indices, idx, Msrc, "top_p")
    min_p = _source_row_param(min_p, indices, idx, Msrc, "min_p")
    k_t, use_k = _row_param(top_k, M, lead, dev, torch.int32, "top_k", hi=N)
    p_t, use_p = _row_param(top_p, M, lead, dev, torch.float32, "top_p")
    m_t, use_m = _row_param(min_p, M, lead, dev, torch.float32, "min_p")
    filters = _filters_for(use_k, use_p, use_m, order)
    x2 = _aligned_rows(x2, config.vec_elems * elem_bytes)
    tok = ob.view(-1) if ob is not None else torch.empty(M, dtype=torch.int32, device=dev)
    # the operands this call does not use stay None: the kernel compiles them out. The validity word is never read
    # (validity is the token's sign: an invalid row draws -1) and the kept mass only when asked for, so neither is
    # stored otherwise and the call allocates nothing it does not return (a Python-scalar filter is a cached per-row
    # constant; per-row tensors are read as given)
    valid = None
    mass = torch.empty(M, dtype=torch.float32, device=dev) if return_mass else None
    lp = None
    if return_logprob:
        lp = lb.view(-1) if lb is not None else torch.empty(M, dtype=torch.float32, device=dev)
    lpk = None
    if return_kept_logprob:
        lpk = kb.view(-1) if kb is not None else torch.empty(M, dtype=torch.float32, device=dev)
    if M > 0 and (indices is None or Msrc > 0):
        from .draw_support_kernel import get_compiled_kernel  # after the DSL gate (Rule 7) and every check of the call

        pdl = bool(enable_pdl) and graph_pdl_default()
        kernel = get_compiled_kernel(
            _DTYPE_STR[x.dtype],
            N,
            config,
            from_logits,
            filters,
            temp_t is not None,
            indices is not None,
            return_logprob,
            pdl,
            early_finish,
            return_kept_logprob,
            count_list=count_list,
            return_mass=return_mass,
            device=dev,
        )
        with kernel_range(_KERNEL_LABELS.get((from_logits, use_k, use_p, use_m), "draw_support_fwd")):
            kernel(
                x2,
                seeds,
                offs,
                idx,
                None,  # token ids: the score form's
                k_t if use_k else None,
                p_t if use_p else None,
                m_t if use_m else None,
                temp_t,
                tok,
                valid,
                lp,
                lpk,
                mass,
                float(c),
                int(draw),
                M,
                Msrc,
                N,
                int(pdl),
            )
        # the kernel wrote the caller's buffers behind autograd's back: mark them mutated in place
        for t in (ob, lb, kb):
            if t is not None and not t.is_inference():
                torch.autograd.graph.increment_version(t)
    elif M > 0:
        # a gather from an empty source: every index lies outside the source rows, nothing is read or kept
        tok.fill_(-1)
        if return_mass:
            mass.zero_()
        if return_logprob:
            lp.fill_(float("nan"))
        if return_kept_logprob:
            lpk.fill_(float("nan"))
    res = {"samples": ob if ob is not None else tok.view(lead)}
    if return_mass:
        res["mass"] = mass.view(lead)
    if return_valid:  # a comparison kernel: formed only when asked for
        res["valid"] = (tok != -1).view(lead)
    if return_logprob:
        res["logp"] = lb if lb is not None else lp.view(lead)
    if return_kept_logprob:
        res["kept_logp"] = kb if kb is not None else lpk.view(lead)
    return res


def kept_log_probs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    *,
    top_k: Optional[Union[int, torch.Tensor]] = None,
    top_p: Optional[Union[float, torch.Tensor]] = None,
    min_p: Optional[Union[float, torch.Tensor]] = None,
    order: str = "top_k_first",
    return_logprob: bool = False,
    enable_pdl: bool = False,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
    early_finish: str = "mass",
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """``log_probs_forward(logits, token_ids, temperature, top_k=, top_p=, min_p=, filter_apply_order=)``: the score form
    of the composition. One launch computes, per row, ``support.row.v1``'s kept set and mass over ``lse.row``'s weights
    (the sampler's selection, verbatim) and returns ``{"kept_logp"`` (fp32, ``logits.shape[:-1]``: the log-probability of
    ``token_ids[r]`` under the kept-set distribution, ``mul(add(z_t, neg(lg2(mass))), LN2)`` -- bit for bit the
    ``kept_logp`` the truncated samplers return for the token they drew; ``-inf`` for a token outside the kept set, NaN for
    an id outside ``[0, N)`` or a row whose kept mass is not a positive finite number) ``[, "logp"]`` (with
    ``return_logprob``: the full distribution's, ``log_probs`` at the token)``}``. One id per row; ``top_k`` / ``top_p`` /
    ``min_p`` (at least one) and ``order`` as :func:`draw_support` takes them. ``out`` / ``logprob_out`` are caller-owned
    fp32 buffers of the row shape, written in place and returned as given."""
    N = _check_input(logits, "logits")
    if order not in ORDERS:
        raise ValueError(f"order={order!r}: one of {ORDERS}")
    if top_k is None and top_p is None and min_p is None:
        raise ValueError("at least one of top_k / top_p / min_p (the plain log-probability is log_probs_forward without them)")
    if logprob_out is not None:
        return_logprob = True
    check_no_overlap(  # on the caller's tensors: the conversions below copy, and a copy hides an alias
        [("out", out), ("logprob_out", logprob_out)],
        [("logits", logits), ("token_ids", token_ids), ("temperature", temperature), ("top_k", top_k), ("top_p", top_p), ("min_p", min_p)],
    )
    dev = logits.device
    lead: Tuple[int, ...] = tuple(logits.shape[:-1])
    M = logits.numel() // N
    elem_bytes = logits.element_size()
    if config is None:
        try:
            config = support_config(N, M, elem_bytes, sm_count or device_sm_count(dev))
        except ValueError as e:  # no member of the space stages this row within the budget
            raise unsupported(CLASS, f"a vocabulary of {N} with {elem_bytes}-byte elements", str(e)) from None
    else:
        config.validate(N, elem_bytes)
        if config.rows_per_cta != 1:
            raise ValueError("the support's score needs a config with one row per CTA")
        if config.blocks_per_cta(N) * BLOCK * elem_bytes > SMEM_BUDGET:
            raise ValueError("the CTA's share of the row exceeds the staging budget: use a config with more CTAs per row")
        if config.vec_elems > max_vec_elems(N, elem_bytes):
            raise ValueError("config vector width exceeds the row alignment")
    check_draw_launch_grid(config, M, CLASS)  # before any copy or allocation
    if token_ids.dtype not in (torch.int32, torch.int64):  # the ids', the filters' and the temperature's refusals too
        raise unsupported(CLASS, f"token_ids of dtype {token_ids.dtype}", "int32 or int64 ids")
    if tuple(token_ids.shape) != lead:
        raise ValueError(f"one token id per row under a filter (shape {lead}); got {tuple(token_ids.shape)}")
    top_k, top_p, min_p = _check_filters(top_k, top_p, min_p, M, M, lead, None)
    temp_t, c = _temperature(temperature, M, lead, dev)
    kb = out_buffer(out, "out", lead, torch.float32, logits, 4)
    lb = out_buffer(logprob_out, "logprob_out", lead, torch.float32, logits, 4) if return_logprob else None
    logits = logits.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
    try:
        x2 = _rows(logits, N, "logits")
    except ValueError:
        x2 = logits.reshape(-1, N).contiguous()  # a strided view: copied first, a placement
    ids = token_ids.resolve_neg().to(device=dev, dtype=torch.int64).reshape(-1).contiguous()
    k_t, use_k = _row_param(top_k, M, lead, dev, torch.int32, "top_k", hi=N)
    p_t, use_p = _row_param(top_p, M, lead, dev, torch.float32, "top_p")
    m_t, use_m = _row_param(min_p, M, lead, dev, torch.float32, "min_p")
    filters = _filters_for(use_k, use_p, use_m, order)
    x2 = _aligned_rows(x2, config.vec_elems * elem_bytes)
    lpk = kb.view(-1) if kb is not None else torch.empty(M, dtype=torch.float32, device=dev)
    lp = None
    if return_logprob:
        lp = lb.view(-1) if lb is not None else torch.empty(M, dtype=torch.float32, device=dev)
    # the membership word and the kept mass are not returned: neither is stored (the kernel compiles both stores out)
    kept = None
    mass = None
    if M > 0:
        from .draw_support_kernel import get_compiled_kernel  # after the DSL gate (Rule 7) and every check of the call

        pdl = bool(enable_pdl) and graph_pdl_default()
        kernel = get_compiled_kernel(
            _DTYPE_STR[logits.dtype],
            N,
            config,
            True,
            filters,
            temp_t is not None,
            False,
            return_logprob,
            pdl,
            early_finish,
            True,
            True,
            return_mass=False,
            device=dev,
        )
        with kernel_range("log_probs_fwd"):  # the public op's (log_probs_forward with a filter), as without one
            kernel(
                x2,
                None,  # seed: no stream in the score form
                None,  # offset
                None,  # indices
                ids,
                k_t if use_k else None,
                p_t if use_p else None,
                m_t if use_m else None,
                temp_t,
                None,  # tokens: nothing is drawn (the store is compiled out)
                kept,
                lp,
                lpk,
                mass,
                float(c),
                0,
                M,
                M,
                N,
                int(pdl),
            )
        # the kernel wrote the caller's buffers behind autograd's back: mark them mutated in place
        for t in (kb, lb):
            if t is not None and not t.is_inference():
                torch.autograd.graph.increment_version(t)
    res = {"kept_logp": kb if kb is not None else lpk.view(lead)}
    if return_logprob:
        res["logp"] = lb if lb is not None else lp.view(lead)
    return res


def _entry(
    x: torch.Tensor,
    from_logits: bool,
    filters: dict,
    per_row: int,
    indices,
    generator,
    seed,
    offset,
    return_valid: bool,
    enable_pdl,
    config,
    sm_count,
    temperature=None,
    return_logprob: bool = False,
    return_kept_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    kept_logprob_out: Optional[torch.Tensor] = None,
):
    """The public entries' common body: the key resolution and validation (``draw_api._resolve_keys``: a pair reserved
    from the generator takes ``per_row`` offsets per output row), the draw, the output dtype rule (the indices' dtype with
    ``indices``), the outputs in the flags' order: ``samples[, logp][, kept_logp][, valid]``. ``out`` takes the samples: an
    int32 buffer is the kernel's own output; with int64 ``indices`` an int64 buffer is filled by a cast from the kernel's
    int32 tokens (FlashInfer's dtype contract). The two log-probability buffers imply their ``return_*`` flags."""
    name = "logits" if from_logits else "probs"
    N = _check_input(x, name)
    if indices is not None:
        if indices.dtype not in (torch.int32, torch.int64):
            raise unsupported(CLASS, f"indices of dtype {indices.dtype}", "int32 or int64 indices")
        M = int(indices.numel())
    else:
        M = int(x.numel() // N) if N else 0
    # the filters' refusals before the key is reserved: a refused filter leaves the generator where it was
    lead = tuple(indices.shape) if indices is not None else tuple(x.shape[:-1])
    src_lead = tuple(x.shape[:-1]) if indices is not None else None
    filters = dict(filters)
    filters["top_k"], filters["top_p"], filters["min_p"] = _check_filters(
        filters.get("top_k"), filters.get("top_p"), filters.get("min_p"), M, x.numel() // N, lead, src_lead
    )
    seed, offset = _resolve_keys(seed, offset, generator, M * per_row, M, x.device)
    out64 = None
    if out is not None and indices is not None and indices.dtype == torch.int64 and out.dtype == torch.int64:
        # the dtype contract gives int64 samples with int64 indices: the kernel's int32 tokens are cast into the
        # caller's int64 buffer (an int32 buffer is written directly)
        out64, out = (
            out_buffer(out, "out", tuple(indices.shape), torch.int64, x, 8),
            None,
        )
        check_no_overlap(  # on the caller's tensors, as draw_support() checks the others
            [
                ("out", out64),
                ("logprob_out", logprob_out),
                ("kept_logprob_out", kept_logprob_out),
            ],
            [
                ("x", x),
                ("seed", seed),
                ("offset", offset),
                ("indices", indices),
                ("temperature", temperature),
                *((name, filters.get(name)) for name in ("top_k", "top_p", "min_p")),
            ],
        )
    if logprob_out is not None:
        return_logprob = True
    if kept_logprob_out is not None:
        return_kept_logprob = True
    res = draw_support(
        x,
        seed,
        offset,
        from_logits=from_logits,
        temperature=temperature,
        indices=indices,
        return_logprob=return_logprob,
        return_kept_logprob=return_kept_logprob,
        enable_pdl=_pdl(enable_pdl, x.device),
        config=config,
        sm_count=sm_count,
        return_valid=return_valid,
        return_mass=False,
        out=out,
        logprob_out=logprob_out,
        kept_logprob_out=kept_logprob_out,
        _checked_n=N,
        **filters,
    )
    samples = res["samples"]
    if out64 is not None:
        samples = out64.copy_(samples)
    elif out is None and indices is not None and indices.dtype != samples.dtype:
        samples = samples.to(indices.dtype)  # the dtype contract: the output takes the indices' dtype
    outs = [samples]
    if return_logprob:
        outs.append(res["logp"])
    if return_kept_logprob:
        outs.append(res["kept_logp"])
    if return_valid:
        outs.append(res["valid"])
    return outs[0] if len(outs) == 1 else tuple(outs)


def top_k_sampling_from_probs_batch_invariant(
    probs: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    indices: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
):
    """:func:`top_k_from_probs_forward` with FlashInfer's call shape (``indices``, ``generator``, ``seed``,
    ``offset`` and ``return_valid`` positional), the test hooks ``config`` / ``sm_count`` (a member of the enumerated
    space / another part's dispatcher pick: the bits never depend on them), and the samples returned as a tensor (the
    pair ``(samples, valid)`` with ``return_valid``). ``out`` is a caller-owned buffer for the samples (int32 of the
    output shape, or int64 with int64 ``indices``), written in place and returned.

    One token per output row from the top-k kept set of ``support.row.v1`` (the k-th largest weight is the cut, ties at
    it are kept; ``k <= 0`` keeps nothing, ``k >= N`` everything), drawn by ``sample.icdf.v1`` over the kept weights at
    the fp32 uniform of the request stream keyed by the row's ``(seed, offset)`` -- one key per output row (a scalar, a
    length-one tensor or the pair reserved from the ``generator`` serves a single row; with more rows such a shared key
    raises ``ValueError``). ``probs``: unnormalised weights ``>= 0``, bf16 / f16 / fp32; ``top_k`` an int or an int32 /
    int64 tensor of one value or one per row; ``indices[i]`` selects the source row of output ``i``. Returns int32 tokens
    (the indices' dtype with ``indices``; ``-1`` for a row whose kept weights do not sum to a positive finite number --
    nothing kept, no positive weight, a non-finite row -- and for an output whose index lies outside the source rows),
    and with ``return_valid`` the bool mask of the valid rows. ``enable_pdl=None`` follows the device.

    Raises :class:`BatchInvariantUnsupportedError` for any input outside the classes; it never falls back."""
    return _entry(
        probs,
        False,
        {"top_k": top_k},
        INCREMENT_PER_ROW["top_k"],
        indices,
        generator,
        seed,
        offset,
        return_valid,
        enable_pdl,
        config,
        sm_count,
        out=out,
    )


def top_p_sampling_from_probs_batch_invariant(
    probs: torch.Tensor,
    top_p: Union[float, torch.Tensor],
    indices: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
):
    """:func:`top_p_from_probs_forward` with FlashInfer's call shape: the draw of
    :func:`top_k_sampling_from_probs_batch_invariant` from the top-p kept set of ``support.row.v1`` -- the smallest
    upward-closed set of weights whose declared fixed-point mass (``trunc(mul(p_j, div(2^44, S)))``, an exact integer sum)
    reaches ``trunc(mul(p, 2^44))``, ties at the cut kept, every positive weight when ``p >= 1`` or when the positive mass
    does not reach the target, zero weights never; ``top_p`` a float or an fp32 tensor of one value or one per row."""
    return _entry(
        probs,
        False,
        {"top_p": top_p},
        INCREMENT_PER_ROW["top_p"],
        indices,
        generator,
        seed,
        offset,
        return_valid,
        enable_pdl,
        config,
        sm_count,
        out=out,
    )


def min_p_sampling_from_probs_batch_invariant(
    probs: torch.Tensor,
    min_p: Union[float, torch.Tensor],
    indices: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
):
    """:func:`min_p_from_probs_forward` with FlashInfer's call shape: the draw of
    :func:`top_k_sampling_from_probs_batch_invariant` from the min-p kept set of ``support.row.v1`` -- the weights
    ``w_j >= mul(w_max, min_p)`` with ``w_max`` the row's ``max`` tree; ``min_p`` a float or an fp32 tensor of one value
    or one per row (``0`` keeps every positive weight)."""
    return _entry(
        probs,
        False,
        {"min_p": min_p},
        INCREMENT_PER_ROW["min_p"],
        indices,
        generator,
        seed,
        offset,
        return_valid,
        enable_pdl,
        config,
        sm_count,
        out=out,
    )


def top_k_top_p_sampling_from_probs_batch_invariant(
    probs: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    top_p: Union[float, torch.Tensor],
    indices: Optional[torch.Tensor] = None,
    filter_apply_order: str = "top_k_first",
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    return_valid: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
):
    """:func:`top_k_top_p_from_probs_forward` with FlashInfer's call shape (``filter_apply_order`` positional
    after ``indices``): the draw of :func:`top_k_sampling_from_probs_batch_invariant` from the kept set under both
    filters -- ``"top_k_first"``: the top-k cut, then the top-p cut with the kept mass as ``S`` (the masked tree);
    ``"joint"``: both cuts on the whole row, intersected (the support class's two orders; the order is a dimension of the
    fingerprint)."""
    if filter_apply_order not in ORDERS:
        raise ValueError(f"Invalid filter_apply_order: {filter_apply_order}")
    if top_k is None or top_p is None:  # both are required, as in FlashInfer's signature: None is no filter value
        raise ValueError(f"{'top_k' if top_k is None else 'top_p'} is None: top_k_top_p_sampling_from_probs applies both top_k and top_p")
    return _entry(
        probs,
        False,
        {"top_k": top_k, "top_p": top_p, "order": filter_apply_order},
        INCREMENT_PER_ROW["top_k_top_p"],
        indices,
        generator,
        seed,
        offset,
        return_valid,
        enable_pdl,
        config,
        sm_count,
        out=out,
    )


def top_k_top_p_sampling_from_logits_batch_invariant(
    logits: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    top_p: Union[float, torch.Tensor],
    indices: Optional[torch.Tensor] = None,
    filter_apply_order: str = "top_k_first",
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    *,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    return_logprob: bool = False,
    return_kept_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    kept_logprob_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
):
    """:func:`top_k_top_p_from_logits_forward` with FlashInfer's call shape:
    :func:`top_k_top_p_sampling_from_probs_batch_invariant` over the ``lse.row`` weights ``e_j = ex2.approx.ftz((x_j - m)
    c)`` of the row, ``c = log2(e) / temperature`` (``None``, a positive scalar or one per row, as
    :func:`softmax_forward` takes it), without materialising the probabilities; the row's ``S`` is ``lse.row``'s ``s``,
    so the kept set and the draw are those of the row's softmax at that temperature. A row of ``-inf`` logits or with a
    ``+inf`` or NaN logit is invalid and draws ``-1``.

    ``return_logprob`` adds the drawn token's natural log-probability under the full distribution at the given
    temperature -- ``lse.row``'s ``log_probs(logits, samples, temperature)`` bit for bit, never renormalised over the kept
    set (what a trainer re-scores); ``return_kept_logprob`` adds the one renormalised over the kept set (the probability
    the token was drawn with); both fp32 of the samples' shape, NaN for an invalid row. Returns the samples alone, or the
    tuple ``(samples[, logp][, kept_logp])``. ``out`` (int32 of the output shape, or int64 with int64 ``indices``),
    ``logprob_out`` and ``kept_logprob_out`` (fp32; each implies its ``return_*``) are caller-owned buffers, written in
    place and returned."""
    if filter_apply_order not in ORDERS:
        raise ValueError(f"Invalid filter_apply_order: {filter_apply_order}")
    if top_k is None or top_p is None:  # both are required, as in FlashInfer's signature: None is no filter value
        raise ValueError(f"{'top_k' if top_k is None else 'top_p'} is None: top_k_top_p_sampling_from_logits applies both top_k and top_p")
    return _entry(
        logits,
        True,
        {"top_k": top_k, "top_p": top_p, "order": filter_apply_order},
        INCREMENT_PER_ROW["top_k_top_p"],
        indices,
        generator,
        seed,
        offset,
        False,
        enable_pdl,
        config,
        sm_count,
        temperature=temperature,
        return_logprob=return_logprob,
        return_kept_logprob=return_kept_logprob,
        out=out,
        logprob_out=logprob_out,
        kept_logprob_out=kept_logprob_out,
    )
