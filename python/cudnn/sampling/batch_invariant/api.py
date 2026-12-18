# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/sampling/api.py (e9d1911de3dc).

"""Torch-facing entry points of the batch-invariant row class ``lse.row``, and the public functions of the draws.

The public functions (``cudnn.ops.sampling``) serve ``batch_invariant=True`` only:

* :func:`softmax_forward`: ``softmax(logits / temperature)`` along the last dimension, in the input dtype (or in fp32
  with ``out_dtype``);
* :func:`log_softmax_forward`: the fp32 log-softmax row, or with ``out_dtype`` the input's 16-bit dtype the row
  converted once to it (the 16-bit output member, its own receipt);
* :func:`log_probs_forward`: the natural log-probability of one or ``K`` token ids per row in fp32, and with
  ``return_lse`` the row's log-sum-exp (the same launch); with ``top_k`` / ``top_p`` / ``min_p`` the token's
  log-probability under a truncated sampler's kept set (``draw_support_api.kept_log_probs``);
* the draws: :func:`from_probs_forward` and :func:`from_logits_forward` (class ``sample.icdf.v1``,
  entries in ``draw_api.py``), and :func:`top_k_from_probs_forward`, :func:`top_p_from_probs_forward`,
  :func:`min_p_from_probs_forward`, :func:`top_k_top_p_from_probs_forward` and
  :func:`top_k_top_p_from_logits_forward` (``sample.icdf.v1+support.row.v1``, entries in
  ``draw_support_api.py``).

Each takes the temperature as ``None``, a positive scalar that rounds to a normal finite FP32 number (validated on the
host) or a per-row tensor of f16 / bf16 / f32 / f64 of shape ``logits.shape[:-1]`` or ``(rows,)`` (its values are not
validated on the device -- a check would need a synchronisation and would break CUDA-graph capture -- so each, as FP32,
must be a positive normal finite number: a ``0`` yields a NaN row). Every unsupported input raises
(:class:`BatchInvariantUnsupportedError` for an input outside the class); nothing falls back.

:func:`lse_row` is the generic entry the tests drive (``mode=`` for every output of the class, ``config=`` to force a
member of the enumerated space, ``sm_count=`` to ask the dispatcher for another part's pick);
:func:`softmax_batch_invariant`, :func:`log_softmax_batch_invariant` and :func:`log_probs_batch_invariant` are the
class's entries with the argument forms of the FlashInfer functions they serve (``enable_pdl`` positional, ``config=`` /
``sm_count=``), returning tensors.
"""

from __future__ import annotations

import functools
import math
import numbers
from typing import Dict, Optional, Tuple, Union

import torch

from cudnn._api import cudnn_api, kernel_range
from cudnn._tupledict import TupleDict
from cudnn.frost.pdl import graph_pdl_default
from cudnn.quantize.batch_invariant.api import _device_support_pdl
from cudnn.quantize.batch_invariant.fp_interface import exact as fp32

from ._support import BatchInvariantUnsupportedError, check_device, check_no_overlap, out_buffer, unsupported
from .schedule import (
    VOCAB_COVERED,
    LSEConfig,
    default_config,
    device_sm_count,
    max_vec_elems,
)
from .spec import (
    LOG_SOFTMAX,
    LOG_SOFTMAX_CVT,
    LOGP,
    LOGP_LSE,
    SOFTMAX,
    SOFTMAX_F32,
    Mode,
    scale_value,
)

CLASS = "lse.row"
#: The compute capabilities the class is stated and tested for: SM100 (B200), SM103 (B300), SM107 (Rubin).
LSE_ROW_ARCHS = ((10, 0), (10, 3), (10, 7))
MAX_VOCAB = 1 << 31
MAX_GRID_X = (1 << 31) - 1  # CUDA's limit on a launch's grid X
MAX_IDS_PER_ROW = 1024  # token ids per row: the kernel unrolls one gather per 32 ids, one compiled kernel per multiple of 32
_DTYPE_STR = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_TEMPERATURE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _rows(t: torch.Tensor, N: int, name: str) -> torch.Tensor:
    try:
        t2 = t.view(-1, N)
    except RuntimeError:
        raise ValueError(f"{name} of shape {tuple(t.shape)} cannot be viewed as (rows, {N}) without a copy") from None
    if t2.stride(-1) != 1:
        raise ValueError(f"{name} must have a unit stride along the vocabulary")
    return t2


@functools.lru_cache(maxsize=4096)
def _scalar_f32(T: float) -> float:
    """``T`` rounded to binary32 (RNE), memoised like ``spec.scale_value``: the exact rounding takes tens of microseconds."""
    return fp32.to_f32(T)


def _temperature(temperature, M: int, lead: Tuple[int, ...], device) -> Tuple[Optional[torch.Tensor], float]:
    """``(per-row f32 tensor | None, host scale c)``. A scalar is rounded to binary32 and ``c = div(LOG2E, T)`` is formed
    on the host with the device's ``div.rn``; a scalar that rounds to zero or infinity is refused (its ``c`` is infinite
    or zero, and ``0 * inf`` makes NaN rows in some configurations only), and so is one that rounds to a subnormal,
    whose ``c`` is infinite below about 4.24e-39 and finite above it (1.23e38 to 3.40e38). A tensor of shape ``(M,)`` or
    ``lead`` (the logits' leading dimensions) is widened / rounded (RNE) to f32 and the kernel forms ``c`` per row. The
    tensor's values are not validated (a device check would need a synchronisation and break CUDA-graph capture): each,
    as f32, must be a positive normal finite number with a positive finite ``c``; a ``0`` gives ``c = inf`` and a NaN
    row, a negative, subnormal or non-finite value an undefined row."""
    if temperature is None:
        return None, scale_value(None)
    if isinstance(temperature, torch.Tensor):
        temperature = temperature.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
        if temperature.dtype not in _TEMPERATURE_DTYPES:
            raise unsupported(
                CLASS,
                f"a temperature tensor of dtype {temperature.dtype}",
                "f16 / bf16 / f32 / f64 temperatures",
            )
        if (
            temperature.dtype == torch.float32
            and temperature.device == device
            and temperature.dim() == 1
            and temperature.shape[0] == M
            and temperature.is_contiguous()
        ):
            return temperature, 0.0  # already the kernel's form: no copy, no view
        t = temperature.to(device=device, dtype=torch.float32)
        if t.dim() == 0 or t.numel() == 1:
            t = t.reshape(1).expand(M)
        elif tuple(t.shape) == tuple(lead):
            t = t.reshape(M)
        if t.shape != (M,):
            raise ValueError(f"temperature must have one value per row: shape ({M},) or {tuple(lead)}; got shape {tuple(temperature.shape)}")
        return t.contiguous(), 0.0
    if isinstance(temperature, bool) or not isinstance(temperature, numbers.Real):  # float() would take "0.7" or True
        raise ValueError(f"temperature must be None, a real number or a tensor; got {type(temperature).__name__}")
    try:
        T = float(temperature)
    except OverflowError:  # an integer beyond the float range
        raise ValueError("temperature must be a positive finite number; got an integer beyond the float range") from None
    if not (T > 0.0) or not math.isfinite(T):
        raise ValueError(f"temperature must be a positive finite number; got {temperature!r}")
    T32, c = _scalar_f32(T), scale_value(T)
    if not (2.0**-126 <= T32 < math.inf and 0.0 < c < math.inf):
        raise ValueError(
            f"temperature {temperature!r} rounds to {T32!r} in FP32 (scale LOG2E / T = {c!r}): a temperature must round to a "
            "positive normal finite FP32 number, not zero, a subnormal or infinity, whose scale is positive and finite"
        )
    return None, c


def check_input(
    x: torch.Tensor,
    name: str,
    cls: str,
    archs,
    vocab_hint: str = (f"every vocabulary up to {VOCAB_COVERED} has a configuration; beyond it the row's alignment decides"),
) -> int:
    """The device, dtype, rank and vocabulary checks shared by the mode's sampling entries (the row class, the draw,
    the support): ``BatchInvariantUnsupportedError`` naming ``cls`` on a miss (``NotImplementedError`` for another
    architecture, ``ImportError`` for a CuTe DSL that cannot build the kernel); returns the vocabulary ``N``."""
    check_device(x.device, cls, archs)
    if x.dtype not in _DTYPE_STR:
        raise unsupported(cls, f"{name} dtype {x.dtype}", f"bf16, f16 or fp32 {name}")
    if x.dim() < 1:
        raise unsupported(cls, f"a {x.dim()}-D input", f"{name} of shape (..., vocabulary)")
    N = int(x.shape[-1])
    if not (0 < N < MAX_VOCAB):
        raise unsupported(cls, f"a vocabulary of {N}", f"0 < vocabulary < 2^31 ({vocab_hint})")
    return N


def _check_logits(logits: torch.Tensor) -> int:
    return check_input(logits, "logits", CLASS, LSE_ROW_ARCHS)


def check_launch_grid(config: LSEConfig, M: int, N: int) -> None:
    """Refuse ``M`` rows of the row class ``lse.row`` that one launch of ``config`` cannot cover
    (:class:`BatchInvariantUnsupportedError`; the draws' rule is ``draw_api.check_draw_launch_grid``): the kernel
    launches ``ceil(M / rows_per_cta)`` row groups of ``live_ctas(N)`` CTAs (a re-reading cluster) or ``cluster`` CTAs
    along grid X, with no grid-stride loop, and CUDA's grid X stops at ``2^31 - 1`` (the DSL narrows a larger one to 32
    bits: a launch that fails, or one that silently drops rows). Host arithmetic only."""
    launched = config.live_ctas(N) if config.cluster > 1 and config.stage == "reread" else config.cluster
    grid_x = -(-M // config.rows_per_cta) * launched
    if grid_x > MAX_GRID_X:
        raise unsupported(
            CLASS,
            f"{M} rows with the configuration {config.describe()} (a grid of {grid_x} CTAs along X)",
            "CUDA's grid-X limit of 2^31 - 1 CTAs (one launch, no grid-stride loop)",
        )


def _aligned_rows(x2: torch.Tensor, align: int) -> torch.Tensor:
    """The row view the kernel's vector loads accept: a base aligned to ``align`` bytes and a row stride that is a
    multiple of it (a view into a wider tensor or an under-aligned storage offset is copied: a placement, not numerics)."""
    M = x2.shape[0]
    if x2.data_ptr() % align or (M > 1 and (x2.stride(0) * x2.element_size()) % align):
        return x2.clone(memory_format=torch.contiguous_format)
    return x2


def _kernel_label(mode: Mode) -> str:
    """The launch's NVTX label (``cudnn.kernel.<label>``): the op whose output ``mode`` writes, as ``<op>_fwd``."""
    if mode.logp:
        return "log_probs_fwd"
    if mode.probs:
        return "softmax_fwd"
    return "log_softmax_fwd" if mode.logprobs else "logsumexp_fwd"


def lse_row(
    mode: Mode,
    logits: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    token_ids: Optional[torch.Tensor] = None,
    *,
    enable_pdl: bool = False,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    lse_out: Optional[torch.Tensor] = None,
    logp_out: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """One launch of the class for the outputs ``mode`` names: ``"probs"`` (the softmax row in the input dtype, or in
    fp32 for ``probs_f32``), ``"logprobs"`` (the log-softmax row, fp32, or in the input dtype for ``logprobs_cvt``),
    ``"lse"`` (fp32 per row) and ``"logp"`` (fp32:
    the log-probability of ``token_ids``, one id per row of shape ``logits.shape[:-1]`` or ``K`` ids per row of shape
    ``logits.shape[:-1] + (K,)``, ``K <= MAX_IDS_PER_ROW``, NaN for an id outside ``[0, N)``). Bitwise identical for
    every ``config`` in :func:`schedule.lse_valid_configs`, every batch composition and every ``sm_count``. ``out`` (the row output),
    ``lse_out`` and ``logp_out`` are caller-owned buffers written in place and returned as given (``_support.out_buffer``:
    the output dtype and shape, contiguous, the row output 16-byte aligned); without them the outputs are allocated.
    ``enable_pdl`` launches with programmatic dependent launch (off under ``CUDNN_FRONTEND_DISABLE_PDL=1``)."""
    N = _check_logits(logits)
    # an output may not overlap another output or an input, except the row output aliasing the logits exactly (in
    # place: every thread writes the elements it read, after reading them). Not with a token gather in the same launch:
    # the token's logit may lie in a peer CTA's share, already overwritten by its row output (the public entries never
    # combine a row output with the gather; the generic entry refuses the alias then)
    check_no_overlap(  # on the caller's tensors: the conversions below copy, and a copy hides an alias
        [("out", out), ("lse_out", lse_out), ("logp_out", logp_out)],
        [("logits", logits), ("temperature", temperature), ("token_ids", token_ids)],
        in_place=() if mode.logp else (("out", "logits"),),
    )
    lead = logits.shape[:-1]
    M = math.prod(lead)
    elem_bytes = logits.element_size()
    if config is None:
        try:
            config = default_config(
                N,
                M,
                elem_bytes,
                sm_count or device_sm_count(logits.device),
                row_output=mode.row_output,
            )
        except ValueError as e:  # an empty configuration space: a long odd row beyond VOCAB_COVERED
            raise unsupported(CLASS, str(e), f"vocabularies up to {VOCAB_COVERED}") from None
    else:
        config.validate(N, elem_bytes)
    if config.vec_elems > max_vec_elems(N, elem_bytes):
        raise ValueError("config vector width exceeds the row alignment")
    check_launch_grid(config, M, N)  # before any copy or allocation
    K, multi = 1, False
    if mode.logp:  # the token ids' checks, before any copy or allocation
        if token_ids is None:
            raise ValueError("token_ids are required for the log-probability output")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise unsupported(CLASS, f"token_ids of dtype {token_ids.dtype}", "int32 or int64 ids")
        lead_t = tuple(lead)
        if tuple(token_ids.shape) == lead_t:
            multi = False
        elif token_ids.dim() == len(lead_t) + 1 and tuple(token_ids.shape[:-1]) == lead_t and token_ids.shape[-1] > 0:
            multi, K = True, int(token_ids.shape[-1])
        else:
            raise ValueError(
                f"token_ids must have one id per row (shape {lead_t}) or K >= 1 ids per row (shape {lead_t + ('K',)}); " f"got {tuple(token_ids.shape)}"
            )
        if K > MAX_IDS_PER_ROW:
            raise unsupported(
                CLASS,
                f"{K} token ids per row",
                f"{MAX_IDS_PER_ROW} ids per row (one compiled kernel per multiple of 32 ids); split a longer list across calls: "
                "an id's log-probability does not depend on the other ids",
            )
    temp_t, c = _temperature(temperature, M, tuple(lead), logits.device)  # a refused scalar: before any copy too
    logits = logits.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
    try:
        x2 = _rows(logits, N, "logits")
    except ValueError:
        # not viewable as rows with a unit stride along the vocabulary (a strided column view, a non-contiguous
        # leading layout): copied first, a placement
        x2 = logits.reshape(-1, N).contiguous()
    x2 = _aligned_rows(x2, config.vec_elems * elem_bytes)
    dev = logits.device
    res: Dict[str, torch.Tensor] = {}
    yb = lb = pb = None  # the caller-owned buffers, when given
    # the operands a mode does not use stay None: the kernel compiles them out
    y = None
    if mode.row_output:
        row_dtype = logits.dtype if ((mode.probs and not mode.probs_f32) or mode.logprobs_cvt) else torch.float32
        yb = out_buffer(out, "out", tuple(logits.shape), row_dtype, logits, 16)
        y = yb.view(M, N) if yb is not None else torch.empty((M, N), dtype=row_dtype, device=dev)
        res["probs" if mode.probs else "logprobs"] = yb if yb is not None else y.view(*lead, N)
    elif out is not None:
        raise ValueError("out is the row output's buffer: this mode writes no row output")
    lse_t = None
    if mode.lse:
        lb = out_buffer(lse_out, "lse_out", tuple(lead), torch.float32, logits, 4)
        lse_t = lb.view(-1) if lb is not None else torch.empty(M, dtype=torch.float32, device=dev)
        res["lse"] = lb if lb is not None else lse_t.view(lead)
    elif lse_out is not None:
        raise ValueError("lse_out needs return_lse=True")
    logp_t = tok = None
    if mode.logp:
        tok = token_ids.resolve_neg().to(device=dev, dtype=torch.int64).reshape(M, K).contiguous()
        pb = out_buffer(
            logp_out,
            "logp_out",
            tuple(lead) + ((K,) if multi else ()),
            torch.float32,
            logits,
            4,
        )
        logp_t = pb.view(M, K) if pb is not None else torch.empty((M, K), dtype=torch.float32, device=dev)
        res["logp"] = pb if pb is not None else (logp_t.view(*lead, K) if multi else logp_t.view(lead))
    elif logp_out is not None:
        raise ValueError("logp_out is the token log-probabilities' buffer: this mode writes none")
    if M == 0:  # no rows: nothing to launch; the outputs keep their documented shapes
        return res
    from .kernel import get_compiled_kernel, k_slots_for  # after the DSL gate (Rule 7) and every check of the call

    pdl = bool(enable_pdl) and graph_pdl_default()
    kernel = get_compiled_kernel(
        _DTYPE_STR[logits.dtype],
        N,
        config,
        mode,
        temp_t is not None,
        pdl,
        k_slots_for(K),
        device=dev,
    )
    with kernel_range(_kernel_label(mode)):
        kernel(
            x2,
            y,
            lse_t,
            tok,
            logp_t,
            temp_t,
            float(c),
            M,
            N,
            K,
            int(pdl),
        )
    # the kernel wrote the caller's buffers behind autograd's back: mark them mutated in place
    for t in (yb, lb, pb):
        if t is not None and not t.is_inference():
            torch.autograd.graph.increment_version(t)
    return res


def _pdl(enable_pdl: Optional[bool], device) -> bool:
    if enable_pdl is None:
        return _device_pdl(device)
    return bool(enable_pdl)


@functools.cache
def _device_pdl(device) -> bool:
    # per device for the process, no PDL off CUDA: the entries resolve it before the class's gate, which refuses that device
    return device.type == "cuda" and bool(_device_support_pdl(device))


def softmax_batch_invariant(
    logits: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    enable_pdl: Optional[bool] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
) -> torch.Tensor:
    """:func:`softmax_forward` with FlashInfer's call shape (``enable_pdl`` positional), the test hooks ``config`` /
    ``sm_count`` (a member of the enumerated space / another part's dispatcher pick: the bits never depend on them), and the
    probabilities returned as a tensor. ``out`` is a caller-owned buffer of the output dtype and ``logits.shape``
    (contiguous, 16-byte aligned), written in place and returned.

    ``softmax(logits / temperature)`` along the last dimension, in the input dtype: ``p_j = cvt(ex2((x_j - m) c) / s)``
    with the canonical row trees for ``m`` and ``s``. ``out_dtype=torch.float32`` returns the probabilities before the
    output conversion (for a 16-bit input these are the fp32 input's class bit for bit, since the leaves are the exact
    widenings: ``softmax(x, out_dtype=torch.float32) == softmax(x.float())``). ``enable_pdl=None`` follows the device
    (PDL on SM >= 9.0).

    Raises :class:`BatchInvariantUnsupportedError` for any input outside the class; it never falls back."""
    if out_dtype is None or out_dtype == logits.dtype:
        mode = SOFTMAX
    elif out_dtype == torch.float32:
        mode = SOFTMAX_F32
    else:
        raise unsupported(
            CLASS,
            f"out_dtype {out_dtype}",
            "the input dtype (out_dtype=None) or torch.float32",
        )
    return lse_row(
        mode,
        logits,
        temperature,
        enable_pdl=_pdl(enable_pdl, logits.device),
        config=config,
        sm_count=sm_count,
        out=out,
    )["probs"]


def log_softmax_batch_invariant(
    logits: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    enable_pdl: Optional[bool] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
) -> torch.Tensor:
    """:func:`log_softmax_forward` with FlashInfer's call shape, the test hooks ``config`` / ``sm_count``, and the row
    returned as a tensor. ``out`` is a caller-owned buffer of the output dtype and ``logits.shape`` (contiguous, 16-byte
    aligned), written in place and returned.

    The natural log-softmax row of ``logits / temperature`` in fp32, shape ``logits.shape``: ``logp_j = ((x_j - m) c -
    lg2(s)) ln2`` from the same two trees as the softmax; :func:`log_probs_batch_invariant` is this row gathered at the
    token ids. ``out_dtype`` the input's 16-bit dtype returns the row converted once (``cvt.rn``) to it -- the 16-bit
    output member (``spec.LOG_SOFTMAX_CVT``, its own receipt: ``classes.log_softmax_fingerprint(..., out_dtype=)``), the
    trainers' ``aten::_log_softmax(bf16) -> bf16`` shape, bit for bit torch's RNE conversion of the fp32 row; ``None`` /
    ``torch.float32`` the fp32 row.

    Raises :class:`BatchInvariantUnsupportedError` for any input outside the class (dtype, device, an ``out_dtype`` that
    is neither the input dtype nor fp32); it never falls back."""
    if out_dtype is None or out_dtype == torch.float32:
        mode = LOG_SOFTMAX
    elif out_dtype == logits.dtype:
        mode = LOG_SOFTMAX_CVT
    else:
        raise unsupported(
            CLASS,
            f"out_dtype {out_dtype} for {logits.dtype} logits",
            "the input dtype (the 16-bit output member) or torch.float32 (out_dtype=None)",
        )
    return lse_row(
        mode,
        logits,
        temperature,
        enable_pdl=_pdl(enable_pdl, logits.device),
        config=config,
        sm_count=sm_count,
        out=out,
    )["logprobs"]


def log_probs_batch_invariant(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    enable_pdl: Optional[bool] = None,
    *,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse_out: Optional[torch.Tensor] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
    top_k: Optional[Union[int, torch.Tensor]] = None,
    top_p: Optional[Union[float, torch.Tensor]] = None,
    min_p: Optional[Union[float, torch.Tensor]] = None,
    filter_apply_order: str = "top_k_first",
):
    """:func:`log_probs_forward` with FlashInfer's call shape, the test hooks ``config`` / ``sm_count``, and the
    log-probabilities returned as a tensor (``(logp, lse)`` with ``return_lse``). ``out`` (fp32, the ids' shape) and
    ``lse_out`` (fp32, ``logits.shape[:-1]``) are caller-owned buffers, written in place and returned.

    The natural log-probability of ``token_ids[r]`` under ``softmax(logits[r] / temperature)``, fp32 of shape
    ``logits.shape[:-1]`` for one id per row or ``logits.shape[:-1] + (K,)`` for ``K`` ids per row:
    ``logp = ((x_t - m) c - lg2(s)) ln2`` from the same two trees as the softmax (NaN for an id outside ``[0, N)``). With
    ``return_lse`` also the row's natural log-sum-exp ``lse = (m c + lg2(s)) ln2`` (one launch).

    With ``top_k`` / ``top_p`` / ``min_p`` (and ``filter_apply_order``, as the truncated samplers take them) the value is
    the token's log-probability under the sampler's kept-set distribution instead: ``support.row.v1``'s kept set and mass at
    the row, then ``mul(add(z_t, neg(lg2(mass))), LN2)`` -- bit for bit the ``kept_logp`` the truncated samplers return for
    the token they drew (the engines' processed log-probability); ``-inf`` for a token outside the kept set, NaN for an id
    outside ``[0, N)`` or a row whose kept mass is not a positive finite number (``draw_support_api.kept_log_probs``). One
    id per row; ``return_lse`` is the full row's statistic and is refused with a filter.

    Raises :class:`BatchInvariantUnsupportedError` for any input outside the class; it never falls back."""
    if top_k is not None or top_p is not None or min_p is not None:
        if return_lse or lse_out is not None:
            name = "return_lse" if return_lse else "lse_out"
            raise ValueError(f"the log-sum-exp ({name}) is the full row's statistic: call log_probs_forward without the filters for it")
        from .draw_support_api import kept_log_probs

        return kept_log_probs(
            logits,
            token_ids,
            temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            order=filter_apply_order,
            enable_pdl=_pdl(enable_pdl, logits.device),
            config=config,
            sm_count=sm_count,
            out=out,
        )["kept_logp"]
    res = lse_row(
        LOGP_LSE if return_lse else LOGP,
        logits,
        temperature,
        token_ids,
        enable_pdl=_pdl(enable_pdl, logits.device),
        config=config,
        sm_count=sm_count,
        logp_out=out,
        lse_out=lse_out,
    )
    return (res["logp"], res["lse"]) if return_lse else res["logp"]


# ---------------------------------------------------------------------------------------------------- the public functions
def _keyword_error(op: str, batch_invariant, cls: str = CLASS) -> BatchInvariantUnsupportedError:
    return BatchInvariantUnsupportedError(
        f"cudnn.ops.sampling.{op} serves batch_invariant=True only (the class `{cls}`); got batch_invariant={batch_invariant!r}. "
        "Nothing falls back to another kernel."
    )


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.softmax_forward")
def softmax_forward(
    logits: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    *,
    batch_invariant: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant softmax (numerical class ``lse.row``) on SM100, SM103 and SM107.

    ``softmax(logits / temperature)`` along the last dimension: ``p_j = cvt(mul.rn(ex2.approx.ftz(z_j), div.rn(1, s)))``
    with ``z_j = mul.rn(add.rn(x_j, -m), c)``, ``c = log2(e)`` (no temperature) or ``div.rn(log2(e), T)``, the row
    maximum ``m`` and the sum ``s`` of the ``ex2`` terms each a fixed reduction tree that depends on the vocabulary
    ``N`` alone (an 8-element sequential fold per lane slot, a pairwise tree over the 256-element blocks padded to a
    power of two, a pairwise tree over the 32 lanes). A row's bytes are the same for any batch size, row position,
    neighbouring rows, kernel configuration and SM count; the output equals FlashInfer's
    ``softmax(..., batch_invariant=True)`` bit for bit on the same architecture.

    Args:
        logits: ``(..., N)`` bf16, fp16 or fp32 CUDA tensor, ``0 < N < 2^31`` (every ``N`` up to ``2^21`` is served; beyond
            it the row's alignment decides). The rows must fit one launch: its CTAs (one per row or group of rows, times
            the CTAs a row spans: up to 16 for long rows) are at most CUDA's grid-X limit of ``2^31 - 1``. Rows that
            cannot be viewed as ``(rows, N)`` with a unit stride, and rows whose base address or row stride is not a
            multiple of the kernel's vector bytes, are copied first; pass a contiguous tensor (or a row view with a 16-byte
            aligned row stride) to avoid the copy.
        temperature: ``None``, a positive real number that rounds to a normal finite FP32 number (zero and infinity
            make the scale ``LOG2E / T`` infinite or zero), or a per-row tensor (f16 / bf16 / f32 / f64,
            shape ``logits.shape[:-1]``, ``(rows,)``, 0-d or one element) whose values, rounded to FP32 (FP64 included),
            must be positive normal finite numbers with a positive finite scale (they are not checked on the device, which
            would need a host synchronization: ``0`` gives a NaN row). A tensor that is not fp32, contiguous, ``(rows,)``
            and on the logits' device is converted first; pass that form to avoid the copy (a CPU tensor is copied to the
            device and cannot be captured in a CUDA graph).
        batch_invariant: must be ``True``; any other value raises.
        out_dtype: ``None`` or ``logits.dtype`` for probabilities in the input dtype; ``torch.float32`` for the
            probabilities before the output conversion (for 16-bit logits these equal the softmax of ``logits.float()``).
        out: optional caller-owned output of the output dtype and ``logits.shape``, contiguous, 16-byte aligned and not
            requiring grad, written in place and returned; it may be ``logits`` itself (in place: the same dtype, shape,
            strides and start address) and may overlap no other input.
        enable_pdl: programmatic dependent launch; ``None`` enables it on SM 9.0 and newer (``CUDNN_FRONTEND_DISABLE_PDL=1``
            turns it off).

    Returns:
        :class:`TupleDict` ``(probs,)``.

    Raises:
        BatchInvariantUnsupportedError: an input outside the class (``batch_invariant`` not ``True``, a non-CUDA
            tensor, an unsupported dtype or ``out_dtype``, an empty vocabulary, more rows than one launch covers); a
            ``ValueError``.
        ValueError: an ``out`` buffer of another device, dtype or shape, non-contiguous, under-aligned, requiring grad,
            an inference tensor outside ``torch.inference_mode()``, a negative view, or overlapping an input as passed,
            the temperature tensor included (other than ``out`` being ``logits`` itself); a temperature that is neither a
            tensor nor a real number, or a scalar one that does not round to a positive normal finite FP32 number; a
            temperature tensor of another shape.
        NotImplementedError: a GPU other than SM100, SM103 or SM107, or one the CuTe DSL does not build for in this
            process (a host whose CUDA device 0 has another architecture, unless ``CUTE_DSL_ARCH`` names the GPU's
            target, for example ``sm_100a``).
        ImportError: a CuTe DSL below 4.8.0, or one that cannot build for the GPU (SM107 needs a DSL that compiles with
            CUDA 13.4 or newer).
    """
    if batch_invariant is not True:
        raise _keyword_error("softmax_forward", batch_invariant)
    return TupleDict(probs=softmax_batch_invariant(logits, temperature, enable_pdl, out_dtype=out_dtype, out=out))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.log_softmax_forward")
def log_softmax_forward(
    logits: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    *,
    batch_invariant: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant log-softmax (numerical class ``lse.row``) on SM100, SM103 and SM107.

    The natural log-softmax row of ``logits / temperature``: ``logp_j = mul.rn(add.rn(z_j, -lg2.approx.ftz(s)), ln 2)``
    from the same ``z_j`` and the same two row trees as :func:`softmax_forward`; :func:`log_probs_forward` is this row
    gathered at the token ids. A row's bytes are the same for any batch size, row position, neighbouring rows, kernel
    configuration and SM count; the output equals FlashInfer's ``log_softmax(..., batch_invariant=True)`` bit for bit on
    the same architecture.

    Args:
        logits, temperature, batch_invariant, out, enable_pdl: as for :func:`softmax_forward`.
        out_dtype: ``None`` or ``torch.float32`` for the fp32 row; the logits' 16-bit dtype for the row converted once
            (round to nearest even) to it, the 16-bit output member with its own receipt.

    Returns:
        :class:`TupleDict` ``(log_probs,)``: shape ``logits.shape``.

    Raises:
        BatchInvariantUnsupportedError, ValueError, NotImplementedError, ImportError: as for :func:`softmax_forward`.
    """
    if batch_invariant is not True:
        raise _keyword_error("log_softmax_forward", batch_invariant)
    return TupleDict(log_probs=log_softmax_batch_invariant(logits, temperature, enable_pdl, out_dtype=out_dtype, out=out))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.log_probs_forward")
def log_probs_forward(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    *,
    batch_invariant: bool = False,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    top_k: Optional[Union[int, torch.Tensor]] = None,
    top_p: Optional[Union[float, torch.Tensor]] = None,
    min_p: Optional[Union[float, torch.Tensor]] = None,
    filter_apply_order: str = "top_k_first",
) -> TupleDict:
    """Batch-invariant token log-probabilities (numerical class ``lse.row``) on SM100, SM103 and SM107.

    The natural log-probability of ``token_ids`` under ``softmax(logits / temperature)``: the log-softmax element of
    :func:`log_softmax_forward` at each id, from the same two row trees (``NaN`` for an id outside ``[0, N)``). With
    ``return_lse`` also the row's natural log-sum-exp ``lse = mul.rn(add.rn(mul.rn(m, c), lg2.approx.ftz(s)), ln 2)``,
    from the same launch. Equal to FlashInfer's ``log_probs(..., batch_invariant=True)`` bit for bit on the same
    architecture.

    With ``top_k`` / ``top_p`` / ``min_p`` the value is instead the token's log-probability under a truncated sampler's
    kept set (numerical classes ``sample.icdf.v1`` over ``support.row.v1``): the kept set and its mass (the canonical sum
    tree of the kept weights) of the row as :func:`top_k_top_p_from_logits_forward` selects them with the same
    filters, then ``mul.rn(add.rn(z_t, -lg2.approx.ftz(mass)), ln 2)`` -- bit for bit the ``kept_logp`` that sampler
    returns for the token it drew; ``-inf`` for a token outside the kept set, ``NaN`` for an id outside ``[0, N)`` or a
    row whose kept mass is not a positive finite number.

    Args:
        logits, temperature, batch_invariant, enable_pdl: as for :func:`softmax_forward`.
        token_ids: int32 or int64 ids on any device, shape ``logits.shape[:-1]`` (one id per row) or
            ``logits.shape[:-1] + (K,)`` with ``1 <= K <= 1024`` (each multiple of 32 ids up to 1024 compiles its own
            kernel; split a longer list across calls: an id's log-probability does not depend on the other ids). Ids
            that are not a contiguous int64 tensor on the logits' device are converted first; pass that form to avoid the
            copy.
        return_lse: also return the row's log-sum-exp.
        out: optional caller-owned fp32 buffer of the ids' shape, contiguous, 4-byte aligned and not requiring grad,
            written in place and returned; it may not overlap an input.
        lse_out: optional caller-owned fp32 buffer of shape ``logits.shape[:-1]`` for the log-sum-exp, under the rules of
            ``out`` (needs ``return_lse=True``).
        top_k, top_p, min_p: optional filters of the truncated samplers, as
            :func:`top_k_top_p_from_logits_forward` and :func:`min_p_from_probs_forward` take them (a
            scalar, or a tensor of one value, of shape ``(rows,)`` or of ``logits.shape[:-1]``). With any of them the
            output is the kept-set log-probability: one id per row (``token_ids`` of shape ``logits.shape[:-1]``), no
            ``return_lse`` / ``lse_out``, and the logits' row must fit the truncated samplers' staging budget (every
            ``N`` up to ``2^20`` 16-bit or ``2^19`` fp32 elements).
        filter_apply_order: ``"top_k_first"`` (default) or ``"joint"``, as for
            :func:`top_k_top_p_from_logits_forward`; read only with a filter.

    Returns:
        :class:`TupleDict` ``(log_probs,)``, or ``(log_probs, lse)`` with ``return_lse=True``; ``log_probs`` has the ids'
        shape.

    Raises:
        BatchInvariantUnsupportedError: as for :func:`softmax_forward`; more than 1024 ids per row.
        NotImplementedError, ImportError: as for :func:`softmax_forward`.
        ValueError: as for :func:`softmax_forward`, for ``out`` and ``lse_out`` alike (which may not overlap each other
            either); ``lse_out`` without ``return_lse=True``; token ids of another shape; with a filter also ``return_lse`` /
            ``lse_out``, ids of another shape than one per row, a filter value that is neither a tensor nor a real number
            or lies outside its range, a filter tensor of another shape or an unknown ``filter_apply_order``.
    """
    if batch_invariant is not True:
        raise _keyword_error("log_probs_forward", batch_invariant)
    res = log_probs_batch_invariant(
        logits,
        token_ids,
        temperature,
        enable_pdl,
        return_lse=return_lse,
        out=out,
        lse_out=lse_out,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        filter_apply_order=filter_apply_order,
    )
    if return_lse:
        log_probs, lse = res
        return TupleDict(log_probs=log_probs, lse=lse)
    return TupleDict(log_probs=res)


# ------------------------------------------------------------------------------------------ the draws' public functions
# The draw classes' entries are in draw_api.py and draw_support_api.py, which import this module: each function below
# imports its entry when it is called.
@cudnn_api(stability="experimental", name="cudnn.ops.sampling.from_probs_forward")
def from_probs_forward(
    probs: torch.Tensor,
    *,
    batch_invariant: bool = False,
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    return_valid: bool = False,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant sampling from probabilities (numerical class ``sample.icdf.v1``) on SM100, SM103 and SM107.

    One token per output row by the inverse CDF over the row's weights ``w_j`` (the given values widened exactly to
    fp32). Their sum ``S`` is a fixed ``add.rn`` tree that depends on the vocabulary ``N`` alone (an 8-element sequential
    fold per lane slot, a pairwise tree over the 256-element blocks padded to a power of two, a pairwise tree over the 32
    lanes); the threshold is ``t = mul.rn(u, S)`` with ``u`` the fp32 uniform in (0, 1] of the request-keyed stream
    ``stream.philox4x32-10.splitmix-key.v1`` at the row's ``(seed, offset)``. The token is the first element in the
    tree's order with ``w_j > 0`` whose inclusive prefix (read off the same tree's nodes) is ``>= t``; when rounding
    leaves none, the last element with ``w_j > 0``; ``-1`` when ``S`` is not a positive finite number. A row's token
    depends on its weights and its key alone: the same for any batch size, row position, neighbouring rows, kernel
    configuration and SM count. The samples equal FlashInfer's ``sampling_from_probs(..., batch_invariant=True)`` bit for
    bit on the same architecture, for the same keys.

    Args:
        probs: ``(..., N)`` bf16, fp16 or fp32 CUDA tensor of unnormalised weights ``>= 0``, ``0 < N < 2^31`` (every ``N``
            up to ``2^21`` is served; beyond it only where the row's alignment admits a member within 512 elements per
            thread). The output rows must fit one launch: its CTAs (one per output row or group of rows, times the CTAs
            of a row's cluster: up to 16) are at most CUDA's grid-X limit of ``2^31 - 1``. Rows that cannot be viewed as
            ``(rows, N)`` with a unit stride, and rows whose base address or row stride is not a multiple of the kernel's
            vector bytes, are copied first; pass a contiguous tensor to avoid the copy.
        batch_invariant: must be ``True``; any other value raises.
        indices: optional int32 or int64 tensor: output ``i`` draws from row ``indices[i]`` of ``probs`` (flattened to
            ``(rows, N)``), and the outputs take ``indices.shape``. An index outside the source rows makes its output
            invalid (token ``-1``). Indices that are not a contiguous int64 tensor on the probs' device are converted
            first.
        seed: the rows' Philox seeds: an int64 / uint64 (read by its bits) 1-D tensor on the probs' device with one value
            per output row, or one value for all rows; or a Python int in ``[-2^63, 2^64)``, one from ``2^63`` up read
            as a uint64 (one output row only). Given together with
            ``offset``, both tensors or both ints; with several output rows at least one of the two has one value per
            row. A tensor that is not a contiguous int64 ``(rows,)`` tensor is converted first.
        offset: the rows' Philox offsets, in the forms of ``seed``.
        generator: the CUDA ``torch.Generator`` a single output row's pair is reserved from when ``seed`` or ``offset`` is
            ``None`` (the device's default CUDA generator when ``None``): the reservation FlashInfer's
            ``sampling_from_probs`` makes, which advances the generator. With several output rows, or while the
            device's current stream is capturing a CUDA graph, keys left to the generator raise before it advances.
        return_valid: also return the bool mask of the valid rows (``samples != -1``; one comparison kernel).
        out: optional caller-owned buffer for the samples: int32 of the output shape, 4-byte aligned, written by the
            kernel; or, with int64 ``indices``, int64 of the output shape, 8-byte aligned, filled by a copy of the
            kernel's int32 tokens (one allocation and one copy kernel; pass an int32 buffer to avoid them). Contiguous,
            not requiring grad, not overlapping an input or a key as passed; written in place and returned.
        enable_pdl: programmatic dependent launch; ``None`` enables it on SM 9.0 and newer (``CUDNN_FRONTEND_DISABLE_PDL=1``
            turns it off).

    Returns:
        :class:`TupleDict` ``(samples,)``, or ``(samples, valid)`` with ``return_valid=True``: ``samples`` of shape
        ``probs.shape[:-1]`` (``indices.shape`` with ``indices``), ``-1`` for an invalid row, int32 (int64 with int64
        ``indices``: without ``out`` the int32 tokens are cast, which allocates).

    Raises:
        BatchInvariantUnsupportedError: an input outside the class (``batch_invariant`` not ``True``, a non-CUDA tensor,
            an unsupported dtype of ``probs`` or ``indices``, an empty vocabulary, a vocabulary beyond the served ones,
            more output rows than one launch covers); a ``ValueError``.
        ValueError: keys shared by several output rows; ``seed`` / ``offset`` of mixed kinds or of another dtype, rank,
            length or device, or a Python key that is not an int in ``[-2^63, 2^64)``; keys left to the generator for
            several rows, under CUDA graph capture or to a generator that is not a CUDA one; an ``out`` buffer of
            another device, dtype or shape, non-contiguous, under-aligned, requiring grad, an inference tensor outside
            ``torch.inference_mode()``, a negative view, or overlapping an input as passed (a key or temperature tensor
            included).
        NotImplementedError: a GPU other than SM100, SM103 or SM107, or one the CuTe DSL does not build for in this
            process (a host whose CUDA device 0 has another architecture, unless ``CUTE_DSL_ARCH`` names the GPU's
            target, for example ``sm_100a``).
        ImportError: a CuTe DSL below 4.8.0, or one that cannot build for the GPU (SM107 needs a DSL that compiles with
            CUDA 13.4 or newer).
    """
    from .draw_api import CLASS as DRAW_CLASS, sampling_from_probs_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("from_probs_forward", batch_invariant, DRAW_CLASS)
    res = sampling_from_probs_batch_invariant(probs, indices, generator, seed, offset, return_valid, out=out, enable_pdl=enable_pdl)
    if return_valid:
        samples, valid = res
        return TupleDict(samples=samples, valid=valid)
    return TupleDict(samples=res)


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.from_logits_forward")
def from_logits_forward(
    logits: torch.Tensor,
    *,
    batch_invariant: bool = False,
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    return_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant sampling from logits (numerical class ``sample.icdf.v1``) on SM100, SM103 and SM107.

    The draw of :func:`from_probs_forward` over the row's ``lse.row`` weights ``e_j =
    ex2.approx.ftz(mul.rn(add.rn(x_j, -m), c))`` (``m`` the row maximum's fixed ``max.f32`` tree, ``c = log2(e)`` or
    ``div.rn(log2(e), T)``), without materialising the probabilities: ``S`` is ``softmax_forward``'s row sum bit for bit.
    A row of ``-inf`` logits, or with a NaN, draws ``-1``. A row's token depends on its logits, temperature and key alone;
    the samples equal FlashInfer's ``sampling_from_logits(..., batch_invariant=True)`` bit for bit on the same
    architecture, for the same keys.

    Args:
        logits: ``(..., N)`` bf16, fp16 or fp32 CUDA tensor, ``0 < N < 2^31`` (the served vocabularies and the copies of
            :func:`from_probs_forward`).
        batch_invariant, indices, seed, offset, generator, enable_pdl: as for :func:`from_probs_forward` (the
            generator reservation is the one FlashInfer's ``sampling_from_logits`` makes).
        temperature: ``None``, a positive real number that rounds to a normal finite FP32 number, or a tensor (f16 / bf16
            / f32 / f64) of one value per output row (shape ``(rows,)``, the output shape, 0-d or one element) whose values,
            rounded to FP32, must be positive normal finite numbers (they are not checked on the device: ``0`` makes the
            row invalid). A tensor that is not fp32, contiguous, ``(rows,)`` and on the logits' device is converted first;
            pass that form to avoid the copy.
        return_logprob: also return the drawn token's natural log-probability under the full distribution at the given
            temperature: fp32, NaN for an invalid row, equal bit for bit to ``log_probs_forward(logits, samples,
            temperature)`` (the value a trainer re-scoring the token computes).
        out: as for :func:`from_probs_forward`.
        logprob_out: optional caller-owned fp32 buffer of the output shape for the log-probability, contiguous and 4-byte
            aligned, under the rules of ``out`` and not overlapping it; written in place and returned. It implies
            ``return_logprob=True``.

    Returns:
        :class:`TupleDict` ``(samples,)``, or ``(samples, logp)`` with ``return_logprob=True`` (or ``logprob_out``):
        ``samples`` as for :func:`from_probs_forward`; ``logp`` fp32 of the samples' shape.

    Raises:
        BatchInvariantUnsupportedError, ValueError, NotImplementedError, ImportError: as for
            :func:`from_probs_forward`; also ``ValueError`` for a temperature that is neither a tensor nor a real
            number, a scalar one that does not round to a positive normal finite FP32 number or a temperature tensor of
            another shape, and ``BatchInvariantUnsupportedError`` for a temperature tensor of another dtype.
    """
    from .draw_api import CLASS as DRAW_CLASS, sampling_from_logits_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("from_logits_forward", batch_invariant, DRAW_CLASS)
    with_logp = return_logprob or logprob_out is not None
    res = sampling_from_logits_batch_invariant(
        logits,
        indices,
        generator,
        seed,
        offset,
        temperature=temperature,
        return_logprob=return_logprob,
        out=out,
        logprob_out=logprob_out,
        enable_pdl=enable_pdl,
    )
    if with_logp:
        samples, logp = res
        return TupleDict(samples=samples, logp=logp)
    return TupleDict(samples=res)


def _outputs(res, *names: str) -> TupleDict:
    """An entry's result (the samples alone, or the tuple ``(samples[, logp][, kept_logp][, valid])``) as the public
    :class:`TupleDict` with those names, in that order."""
    return TupleDict(zip(names, res if len(names) > 1 else (res,), strict=True))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.top_k_from_probs_forward")
def top_k_from_probs_forward(
    probs: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    *,
    batch_invariant: bool = False,
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    return_valid: bool = False,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant top-k sampling from probabilities (numerical classes ``sample.icdf.v1`` over ``support.row.v1``)
    on SM100, SM103 and SM107.

    One token per output row from the top-k kept set: the weights at or above the ``k``-th largest weight of the row,
    compared as fp32 bit patterns (ties at the cut are kept; ``k <= 0`` keeps nothing, ``k >= N`` everything). The token
    is drawn by the inverse CDF over the canonical sum tree of the kept weights (the dropped ones read ``+0``): the first
    kept positive weight in tree order whose inclusive prefix reaches ``mul.rn(u, mass)``, with ``mass`` the tree's total
    and ``u`` the fp32 uniform in (0, 1] of the request-keyed stream ``stream.philox4x32-10.splitmix-key.v1`` (Philox4x32-10
    keyed by a SplitMix64 mix of the row's ``(seed, offset)``, block 0, word 0). The token depends on the row's weights,
    its filter value and its key alone: the same for any batch size, row position, neighbouring rows, kernel
    configuration and SM count; it equals FlashInfer's ``top_k_sampling_from_probs(..., batch_invariant=True)`` bit for
    bit on the same architecture.

    Args:
        probs: ``(..., N)`` bf16, fp16 or fp32 CUDA tensor of unnormalised weights ``>= 0`` (a row holding a negative
            weight or a NaN is invalid). The padded row must fit the staging budget of a cluster: every ``N`` up to
            ``2^20`` 16-bit or ``2^19`` fp32 elements is served. The output rows must fit one launch: its CTAs (one
            cluster of up to 16 per output row) are at most CUDA's grid-X limit of ``2^31 - 1``. Rows that cannot be
            viewed as ``(rows, N)`` with a unit stride, and rows whose base address or row stride is not a multiple of the
            kernel's vector bytes, are copied first; pass a contiguous tensor to avoid the copy.
        top_k: a Python int in the int32 range, or a tensor of one value, of shape ``(rows,)`` or of the leading shape
            ``probs.shape[:-1]`` (with ``indices``: one value per source row, read at ``indices[i]``): integer (one of
            another width is clamped to ``[0, N]`` before the int32 conversion), floating-point (truncated toward zero)
            or bool (``0`` or ``1``), as FlashInfer accepts them. A tensor that is not
            int32, contiguous, ``(rows,)`` and on the input's device is converted first; pass that form to avoid the
            copy. A Python int is served from a cached device constant.
        batch_invariant: must be ``True``; any other value raises.
        indices: optional int32 or int64 tensor; output ``i`` draws from the source row ``indices[i]`` (an index
            outside ``[0, rows)`` makes that output invalid). The outputs then have ``indices.shape`` and the samples
            the indices' dtype (int32 tokens are converted to int64 for int64 indices).
        seed, offset: the rows' keys: both Python ints in ``[-2^63, 2^64)`` or both int64 / uint64 1-D tensors on the
            input's device, of one value or one value per output row (a uint64 key is read by its bits). With more than
            one output row at least one of them must hold one value per row: a key shared by every row raises
            ``ValueError``. The tensors are read by the kernel, so a CUDA graph replays them with their current values.
        generator: with ``seed`` or ``offset`` missing and one output row, the key is reserved from this CUDA
            ``torch.Generator`` (the device's default CUDA generator when ``None``): 32 offsets per row, four-aligned,
            as FlashInfer's samplers reserve them. Refused with more than one output row (before the generator advances)
            and under CUDA-graph capture: pass explicit per-row ``seed`` and ``offset`` tensors there.
        return_valid: also return the bool mask of the valid rows.
        out: optional caller-owned int32 buffer of the output shape (int64 with int64 ``indices``: filled from the
            int32 tokens by a copy), contiguous, 4-byte aligned and not requiring grad, written in place and returned;
            it may not overlap an input, a key or a filter tensor as passed.
        enable_pdl: programmatic dependent launch; ``None`` enables it on SM 9.0 and newer (``CUDNN_FRONTEND_DISABLE_PDL=1``
            turns it off).

    Returns:
        :class:`TupleDict` ``(samples,)``, or ``(samples, valid)`` with ``return_valid=True``: the tokens (int32, or the
        indices' dtype with ``indices``), ``-1`` for an invalid row (nothing kept, no positive weight, a negative or
        non-finite weight, an index outside the source rows); ``valid`` is ``samples != -1``.

    Raises:
        BatchInvariantUnsupportedError: an input outside the classes (``batch_invariant`` not ``True``, a non-CUDA
            tensor, an unsupported dtype, a row beyond the staging budget, more output rows than one launch covers); a
            ``ValueError``.
        ValueError: a key shared by several output rows, a malformed key, a filter value that is neither a tensor nor a
            real number or lies outside its range, a filter tensor of another shape, a generator-reserved key under
            CUDA-graph capture or from a generator that is not a CUDA one, an ``out`` buffer of another device,
            dtype or shape, non-contiguous, under-aligned, requiring grad, an inference tensor outside
            ``torch.inference_mode()``, a negative view, or overlapping an input as passed (a key or filter tensor
            included).
        NotImplementedError: a GPU other than SM100, SM103 or SM107, or one the CuTe DSL does not build for in this
            process (a host whose CUDA device 0 has another architecture, unless ``CUTE_DSL_ARCH`` names the GPU's
            target, for example ``sm_100a``).
        ImportError: a CuTe DSL below 4.8.0, or one that cannot build for the GPU (SM107 needs a DSL that compiles with
            CUDA 13.4 or newer).
    """
    from .draw_support_api import CLASS as TRUNCATED_CLASS, top_k_sampling_from_probs_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("top_k_from_probs_forward", batch_invariant, TRUNCATED_CLASS)
    res = top_k_sampling_from_probs_batch_invariant(probs, top_k, indices, generator, seed, offset, return_valid, out=out, enable_pdl=enable_pdl)
    return _outputs(res, "samples", *(("valid",) if return_valid else ()))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.top_p_from_probs_forward")
def top_p_from_probs_forward(
    probs: torch.Tensor,
    top_p: Union[float, torch.Tensor],
    *,
    batch_invariant: bool = False,
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    return_valid: bool = False,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant top-p sampling from probabilities (numerical classes ``sample.icdf.v1`` over ``support.row.v1``)
    on SM100, SM103 and SM107.

    The draw of :func:`top_k_from_probs_forward` from the top-p kept set: the smallest upward-closed set of the
    row's weights whose declared fixed-point mass reaches the target -- each weight's mass is the exact integer
    ``trunc(mul.rn(w_j, div.rn(2^44, S)))`` with ``S`` the row's canonical sum tree, the target ``trunc(mul.rn(p,
    2^44))`` -- ties at the cut kept, every positive weight when ``p >= 1`` or when the positive mass does not reach the
    target, zero weights never (a row whose ``div.rn(2^44, S)`` overflows keeps nothing). It equals FlashInfer's
    ``top_p_sampling_from_probs(..., batch_invariant=True)`` bit for bit on the same architecture.

    Args:
        probs, batch_invariant, indices, seed, offset, return_valid, out, enable_pdl: as for
            :func:`top_k_from_probs_forward`.
        top_p: a Python float ``>= 0`` that rounds to a finite FP32 number, or a tensor of one value, of shape ``(rows,)``
            or of the leading shape (with ``indices``: one value per source row), rounded to fp32 (its values are not
            checked).
        generator: as for :func:`top_k_from_probs_forward` (32 offsets per row).

    Returns:
        :class:`TupleDict` ``(samples,)`` or ``(samples, valid)``, as for :func:`top_k_from_probs_forward`.

    Raises:
        BatchInvariantUnsupportedError, ValueError, NotImplementedError, ImportError: as for
            :func:`top_k_from_probs_forward`.
    """
    from .draw_support_api import CLASS as TRUNCATED_CLASS, top_p_sampling_from_probs_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("top_p_from_probs_forward", batch_invariant, TRUNCATED_CLASS)
    res = top_p_sampling_from_probs_batch_invariant(probs, top_p, indices, generator, seed, offset, return_valid, out=out, enable_pdl=enable_pdl)
    return _outputs(res, "samples", *(("valid",) if return_valid else ()))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.min_p_from_probs_forward")
def min_p_from_probs_forward(
    probs: torch.Tensor,
    min_p: Union[float, torch.Tensor],
    *,
    batch_invariant: bool = False,
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    return_valid: bool = False,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant min-p sampling from probabilities (numerical classes ``sample.icdf.v1`` over ``support.row.v1``)
    on SM100, SM103 and SM107.

    The draw of :func:`top_k_from_probs_forward` from the min-p kept set: the weights ``w_j >= mul.rn(w_max,
    min_p)`` with ``w_max`` the row's canonical ``max`` tree (``min_p = 0`` keeps every positive weight, ``min_p > 1``
    nothing). It equals FlashInfer's ``min_p_sampling_from_probs(..., batch_invariant=True)`` bit for bit on the same
    architecture.

    Args:
        probs, batch_invariant, indices, seed, offset, return_valid, out, enable_pdl: as for
            :func:`top_k_from_probs_forward`.
        min_p: a Python float ``>= 0`` that rounds to a finite FP32 number, or a tensor of one value, of shape ``(rows,)``
            or of the leading shape (with ``indices``: one value per source row), rounded to fp32 (its values are not
            checked).
        generator: as for :func:`top_k_from_probs_forward`, with one offset per row (four-aligned).

    Returns:
        :class:`TupleDict` ``(samples,)`` or ``(samples, valid)``, as for :func:`top_k_from_probs_forward`.

    Raises:
        BatchInvariantUnsupportedError, ValueError, NotImplementedError, ImportError: as for
            :func:`top_k_from_probs_forward`.
    """
    from .draw_support_api import CLASS as TRUNCATED_CLASS, min_p_sampling_from_probs_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("min_p_from_probs_forward", batch_invariant, TRUNCATED_CLASS)
    res = min_p_sampling_from_probs_batch_invariant(probs, min_p, indices, generator, seed, offset, return_valid, out=out, enable_pdl=enable_pdl)
    return _outputs(res, "samples", *(("valid",) if return_valid else ()))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.top_k_top_p_from_probs_forward")
def top_k_top_p_from_probs_forward(
    probs: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    top_p: Union[float, torch.Tensor],
    *,
    batch_invariant: bool = False,
    filter_apply_order: str = "top_k_first",
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    return_valid: bool = False,
    out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant top-k + top-p sampling from probabilities (numerical classes ``sample.icdf.v1`` over
    ``support.row.v1``) on SM100, SM103 and SM107.

    The draw of :func:`top_k_from_probs_forward` from the kept set under both filters, in the order
    ``filter_apply_order`` names: ``"top_k_first"`` applies the top-k cut, then the top-p cut of
    :func:`top_p_from_probs_forward` with the top-k kept mass in place of the row's ``S``; ``"joint"`` applies
    both cuts to the whole row and keeps their intersection. The order is part of the receipt. It equals FlashInfer's
    ``top_k_top_p_sampling_from_probs(..., batch_invariant=True)`` bit for bit on the same architecture.

    Args:
        probs, batch_invariant, indices, seed, offset, return_valid, out, enable_pdl: as for
            :func:`top_k_from_probs_forward`.
        top_k: as for :func:`top_k_from_probs_forward`; required (``None`` raises ``ValueError``).
        top_p: as for :func:`top_p_from_probs_forward`; required (``None`` raises ``ValueError``).
        filter_apply_order: ``"top_k_first"`` (default) or ``"joint"``; anything else raises ``ValueError``.
        generator: as for :func:`top_k_from_probs_forward` (32 offsets per row).

    Returns:
        :class:`TupleDict` ``(samples,)`` or ``(samples, valid)``, as for :func:`top_k_from_probs_forward`.

    Raises:
        BatchInvariantUnsupportedError, ValueError, NotImplementedError, ImportError: as for
            :func:`top_k_from_probs_forward`.
    """
    from .draw_support_api import CLASS as TRUNCATED_CLASS, top_k_top_p_sampling_from_probs_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("top_k_top_p_from_probs_forward", batch_invariant, TRUNCATED_CLASS)
    res = top_k_top_p_sampling_from_probs_batch_invariant(
        probs, top_k, top_p, indices, filter_apply_order, generator, seed, offset, return_valid, out=out, enable_pdl=enable_pdl
    )
    return _outputs(res, "samples", *(("valid",) if return_valid else ()))


@cudnn_api(stability="experimental", name="cudnn.ops.sampling.top_k_top_p_from_logits_forward")
def top_k_top_p_from_logits_forward(
    logits: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    top_p: Union[float, torch.Tensor],
    *,
    batch_invariant: bool = False,
    filter_apply_order: str = "top_k_first",
    indices: Optional[torch.Tensor] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    return_logprob: bool = False,
    return_kept_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    kept_logprob_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
) -> TupleDict:
    """Batch-invariant top-k + top-p sampling from logits (numerical classes ``sample.icdf.v1`` over ``support.row.v1``)
    on SM100, SM103 and SM107.

    :func:`top_k_top_p_from_probs_forward` over the weights of :func:`softmax_forward`, without materialising
    the probabilities: ``e_j = ex2.approx.ftz(mul.rn(add.rn(x_j, -m), c))`` with ``c = log2(e)`` (no temperature) or
    ``div.rn(log2(e), T)`` and ``m`` the row's canonical ``max`` tree; the row's ``S`` is the sum tree of
    :func:`softmax_forward`'s ``s``, so the kept set and the draw are those of the row's softmax at that temperature. A
    row of ``-inf`` logits or with a ``+inf`` or NaN logit is invalid, in either order. It equals FlashInfer's
    ``top_k_top_p_sampling_from_logits(..., batch_invariant=True)`` bit for bit on the same architecture, except on a
    row with a NaN logit, which FlashInfer e9d1911de's kernel can keep valid under ``"top_k_first"``.

    Args:
        logits: ``(..., N)`` bf16, fp16 or fp32 CUDA tensor; the size limits and the copies are those of ``probs`` in
            :func:`top_k_from_probs_forward`.
        top_k, top_p, batch_invariant, filter_apply_order, indices, seed, offset, generator, enable_pdl: as for
            :func:`top_k_top_p_from_probs_forward`.
        temperature: ``None``, a positive real number that rounds to a normal finite FP32 number, or a tensor of one value
            per output row (f16 / bf16 / f32 / f64, shape ``(rows,)``, the output's leading shape, 0-d or one element)
            whose values, rounded to FP32, must be positive normal finite numbers (they are not checked on the device:
            ``0`` gives a NaN row). A tensor that is not fp32, contiguous, ``(rows,)`` and on the logits' device is
            converted first.
        return_logprob: also return the drawn token's natural log-probability under the full distribution at the
            given temperature: ``log_probs_forward(logits, samples, temperature)`` bit for bit, never renormalised
            over the kept set (the value a trainer re-scores); fp32, NaN for an invalid row.
        return_kept_logprob: also return the drawn token's log-probability renormalised over the kept set (the
            probability it was drawn with): ``log_probs_forward(logits, samples, temperature, top_k=, top_p=,
            filter_apply_order=)`` bit for bit; fp32, NaN for an invalid row.
        out: as for :func:`top_k_from_probs_forward`.
        logprob_out, kept_logprob_out: optional caller-owned fp32 buffers of the output shape, contiguous and 4-byte
            aligned, under the rules of ``out``, written in place and returned; each implies its ``return_*`` flag. No
            output buffer may overlap an input or another output.

    Returns:
        :class:`TupleDict` ``(samples[, logp][, kept_logp])``, the log-probabilities as requested.

    Raises:
        BatchInvariantUnsupportedError, ValueError, NotImplementedError, ImportError: as for
            :func:`top_k_from_probs_forward`; ``ValueError`` also for a temperature that is neither a tensor nor
            a real number, a scalar one that does not round to a positive normal finite FP32 number or a temperature
            tensor of another shape.
    """
    from .draw_support_api import CLASS as TRUNCATED_CLASS, top_k_top_p_sampling_from_logits_batch_invariant

    if batch_invariant is not True:
        raise _keyword_error("top_k_top_p_from_logits_forward", batch_invariant, TRUNCATED_CLASS)
    res = top_k_top_p_sampling_from_logits_batch_invariant(
        logits,
        top_k,
        top_p,
        indices,
        filter_apply_order,
        generator,
        seed,
        offset,
        temperature=temperature,
        return_logprob=return_logprob,
        return_kept_logprob=return_kept_logprob,
        out=out,
        logprob_out=logprob_out,
        kept_logprob_out=kept_logprob_out,
        enable_pdl=enable_pdl,
    )
    names = ("samples",) + (("logp",) if return_logprob or logprob_out is not None else ())
    names += ("kept_logp",) if return_kept_logprob or kept_logprob_out is not None else ()
    return _outputs(res, *names)
