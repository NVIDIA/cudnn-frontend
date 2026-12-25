# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/sampling/draw_api.py (e9d1911de3dc).

"""Torch-facing entry points of the draw class ``sample.icdf.v1``.

The public functions (``cudnn.ops.sampling``, defined in :mod:`.api`) serve ``batch_invariant=True`` only:

* :func:`from_probs_forward`: one token per output row of unnormalised weights;
* :func:`from_logits_forward`: one token per output row of logits, drawn from the ``lse.row`` weights
  ``e_j = ex2((x_j - m) c)`` without materialising the probabilities, and with ``return_logprob`` the drawn token's
  log-probability from the same statistics.

Both draw by the inverse CDF over the canonical sum tree of the row's weights, from the fp32 uniform of the
request-keyed stream (``stream.py``). The RNG is the class's own: a row's key is ``(seed, offset)`` -- the per-row tensors
as given, one key per output row; a scalar, a length-one tensor or the pair reserved from a ``generator`` (:mod:`._keys`,
the reservation FlashInfer's samplers make) serves a single row, and a call with more rows and such a shared key raises
``ValueError`` (every row would draw at the same uniform: identical rows identical tokens) -- and the draw index is the
Philox counter; the row's slot in the batch enters nothing, so the token is a function of (row, seed, offset) alone. The
uniforms are not those of a sampler that seeds ``curand_init(seed, slot, offset)``, for any slot. Under CUDA graph
capture the keys must be tensors (the kernel reads them at every replay): a pair reserved from a generator during the
capture would be fixed into the graph, so such a call raises ``ValueError``.

:func:`draw` is the generic entry the tests drive (``config=`` to force a member of the enumerated space, ``sm_count=``
to ask the dispatcher for another part's pick, ``draw=`` the block index, ``return_logprob`` the drawn token's
log-probability from the same statistics); :func:`sampling_from_probs_batch_invariant` and
:func:`sampling_from_logits_batch_invariant` are the class's entries with the argument forms of the FlashInfer functions
they serve (``config=`` / ``sm_count=``), returning tensors. Every unsupported input raises
(:class:`BatchInvariantUnsupportedError` for an input outside the class); nothing falls back.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch

from cudnn._api import kernel_range
from cudnn.frost.pdl import graph_pdl_default

from ._keys import _validate_and_convert_seed_offset, draw_increment, get_seed_and_offset
from ._support import check_no_overlap, out_buffer, unsupported
from .api import (
    _DTYPE_STR,
    MAX_GRID_X,
    _aligned_rows,
    _pdl,
    _rows,
    _temperature,
    check_input,
)
from .draw_schedule import SHARE_MAX, draw_config
from .schedule import (
    LOADS_PER_THREAD_MAX,
    VOCAB_COVERED,
    LSEConfig,
    device_sm_count,
    max_vec_elems,
)
from .stream import MASK64

CLASS = "sample.icdf.v1"
#: The compute capabilities the class is stated and tested for: SM100 (B200), SM103 (B300), SM107 (Rubin).
DRAW_ARCHS = ((10, 0), (10, 3), (10, 7))
_KEY_DTYPES = (torch.int64, torch.uint64)


def _check_input(x: torch.Tensor, name: str) -> int:
    """The device, dtype, rank and vocabulary checks of an input (the mode's shared check, naming this class); returns
    ``N``."""
    return check_input(
        x,
        name,
        CLASS,
        DRAW_ARCHS,
        f"every vocabulary up to {VOCAB_COVERED} has a configuration; beyond it only where the row's alignment admits a "
        f"member within {SHARE_MAX} elements per thread",
    )


def check_draw_launch_grid(config: LSEConfig, M: int, cls: str = CLASS) -> None:
    """Refuse ``M`` output rows of the draw classes that one launch of ``config`` cannot cover
    (:class:`BatchInvariantUnsupportedError` naming ``cls``: ``sample.icdf.v1``, or ``sample.icdf.v1+support.row.v1`` for
    the truncated draws; the row class's rule is ``api.check_launch_grid``): the draw kernels launch
    ``ceil(M / rows_per_cta)`` row groups of ``cluster`` CTAs along grid X -- the whole
    cluster, also where only some of its CTAs own a block of the row (``DrawSupportKernel`` holds one row per CTA group:
    ``M * cluster``) -- with no grid-stride loop, and CUDA's grid X stops at ``2^31 - 1`` (the DSL narrows a larger one
    to 32 bits). Host arithmetic only."""
    grid_x = -(-M // config.rows_per_cta) * config.cluster
    if grid_x > MAX_GRID_X:
        raise unsupported(
            cls,
            f"{M} rows with the configuration {config.describe()} (a grid of {grid_x} CTAs along X)",
            "CUDA's grid-X limit of 2^31 - 1 CTAs (one launch, no grid-stride loop)",
        )


def _shared_key_error(M: int) -> ValueError:
    """The refusal of a key shared by several output rows (the operator takes ``seed`` / ``offset`` both as tensors or both
    as scalars, so the per-row form is two tensors, at least one with a value per output row)."""
    return ValueError(
        f"a batch-invariant draw of {M} rows needs one key per output row: pass seed and offset both as int64 / uint64 "
        f"tensors, at least one of them with {M} values (a request's own (seed, offset) pair); a key shared by every row "
        "(scalars, length-one tensors or a bare generator) would give every row the same uniform, so identical rows would "
        "draw identical tokens"
    )


def _capture_key_error() -> ValueError:
    """The refusal of keys left to a generator while the launch stream is capturing a CUDA graph."""
    return ValueError(
        "a batch-invariant draw captured in a CUDA graph needs explicit keys: pass seed and offset as int64 / uint64 "
        "tensors on the input's device (one value per output row), which the captured kernel reads at every replay; a "
        "(seed, offset) pair reserved from a generator during the capture would be fixed into the graph, so every replay "
        "would draw the same tokens"
    )


def _capturing(device) -> bool:
    """Whether the current stream of ``device`` is capturing a CUDA graph."""
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _signed64(v: int) -> int:
    """A Python int reduced to its signed 64-bit value (uint64 keys by their bits)."""
    v = int(v) & MASK64
    return v - (1 << 64) if v >= 1 << 63 else v


def _row_keys(seed, offset, M: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rows' ``(seed, offset)`` keys as two int64 ``(M,)`` tensors: a tensor of ``M`` values as given (int64, or
    uint64 by its bits); a scalar or a length-one tensor broadcasts to the rows -- for a single output row only: with
    ``M > 1`` a key shared by every row is refused (``ValueError``), since every row would then draw at the same uniform
    and identical rows would draw identical tokens (the class has no slot to separate them by)."""

    def one(v, name):
        if isinstance(v, torch.Tensor):
            v = v.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
            if v.dtype == torch.int64 and v.device == device and v.dim() == 1 and v.shape[0] == M and v.is_contiguous():
                return (
                    v,
                    M == 1,
                )  # already the kernel's form (one key per row): no copy, no view
            if v.dtype not in _KEY_DTYPES:
                raise ValueError(f"{name} tensor must be int64/uint64")
            t = v.to(device=device)
            if t.dtype == torch.uint64:
                t = t.view(torch.int64)
            t = t.reshape(-1)
            shared = t.numel() == 1
            if shared and M != 1:
                t = t.expand(M)
            if t.shape != (M,):
                raise ValueError(f"{name} tensor length must be 1 or {M} (one value per output row); got {tuple(v.shape)}")
            return t.contiguous(), shared
        return torch.full((M,), _signed64(v), dtype=torch.int64, device=device), True

    s, s_shared = one(seed, "seed")
    o, o_shared = one(offset, "offset")
    if M > 1 and s_shared and o_shared:
        raise _shared_key_error(M)
    return s, o


def _check_per_row_keys(seed, offset, M: int) -> None:
    """Refuse a key shared by all of ``M > 1`` output rows before either key is converted: two Python ints or two
    one-value tensors key every row alike (:func:`_shared_key_error`)."""
    if M > 1 and (not isinstance(seed, torch.Tensor) or seed.numel() == 1) and (not isinstance(offset, torch.Tensor) or offset.numel() == 1):
        raise _shared_key_error(M)


def _resolve_keys(seed, offset, generator, increment: int, M: int, device):
    """The key resolution of the public entries: without both ``seed`` and ``offset`` the pair is reserved from the
    generator (:func:`._keys.get_seed_and_offset`, the reservation FlashInfer's samplers make, ``increment`` offsets) -- for
    one output row only, and never while the device's current stream is capturing a CUDA graph (both refused before the
    generator advances) -- then both are validated (both tensors or both scalars; int64 / uint64, 1-D, one value or one
    per output row, not one value for every row) and returned as given: the draw converts them (:func:`_row_keys`) after
    its overlap check, which reads the caller's tensors."""
    if seed is None or offset is None:
        if M > 1:  # the generator's pair would key every row alike: refused before the generator's state is advanced
            raise _shared_key_error(M)
        if _capturing(device):  # the reserved pair would be fixed into the graph: every replay would draw alike
            raise _capture_key_error()
        if generator is not None and generator.device.type != "cuda":
            raise ValueError(
                f"generator must be a CUDA torch.Generator (torch.Generator(device='cuda')), got one on {generator.device}: the key "
                "is reserved from a CUDA generator's offset; pass a CUDA generator, or seed and offset"
            )
        seed, offset = get_seed_and_offset(increment, generator, device)
    _validate_and_convert_seed_offset(seed, offset, device, M)
    _check_per_row_keys(seed, offset, M)
    return seed, offset


def draw(
    x: torch.Tensor,
    seed,
    offset,
    *,
    from_logits: bool = False,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    indices: Optional[torch.Tensor] = None,
    draw: int = 0,
    return_logprob: bool = False,
    enable_pdl: bool = False,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
    return_valid: bool = True,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    _checked_n: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """One launch of the class: ``{"samples"`` (int32, ``-1`` for an invalid row), ``"valid"`` (bool, with
    ``return_valid``), and with ``return_logprob`` (logits only) ``"logp"`` (fp32: the drawn token's natural
    log-probability from the same ``m`` and ``S``, NaN where invalid)``}``, each of shape ``indices.shape`` or
    ``x.shape[:-1]``. ``out`` (int32) and ``logprob_out`` (fp32; it implies ``return_logprob``) are caller-owned buffers
    of that shape, written in place and returned as given. ``seed`` / ``offset`` are the
    rows' keys (int64 / uint64 tensors of one value per output row; a single value, as a Python int or a length-one
    tensor, for one row), ``draw`` the block of the stream the uniform is read from. An index outside the source rows
    makes its output row invalid (token ``-1``). Bitwise identical for every ``config`` in
    :func:`schedule.all_valid_configs` (at one row per CTA with ``indices``), every batch composition and every
    ``sm_count``. ``enable_pdl`` launches with programmatic dependent launch (off under ``CUDNN_FRONTEND_DISABLE_PDL=1``).
    ``_checked_n`` is the vocabulary a public entry's gate already returned for ``x`` (the gate then runs once per call)."""
    name = "logits" if from_logits else "probs"
    if logprob_out is not None:
        return_logprob = True
    if return_logprob and not from_logits:
        raise ValueError("the drawn token's log-probability is defined for logits")
    N = _check_input(x, name) if _checked_n is None else _checked_n
    # an output may overlap neither another output nor an input, checked on the caller's tensors: the conversions below
    # copy (a negative view, a broadcast key, a temperature tensor of another form), and a copy hides an alias
    check_no_overlap(
        [("out", out), ("logprob_out", logprob_out)],
        [("x", x), ("seed", seed), ("offset", offset), ("indices", indices), ("temperature", temperature)],
    )
    dev = x.device
    if indices is not None:
        if indices.dtype not in (torch.int32, torch.int64):
            raise unsupported(CLASS, f"indices of dtype {indices.dtype}", "int32 or int64 indices")
        lead: Tuple[int, ...] = tuple(indices.shape)
        M = indices.numel()
    else:
        lead = tuple(x.shape[:-1])
        M = x.numel() // N
    elem_bytes = x.element_size()
    if config is None:
        try:
            config = draw_config(N, M, elem_bytes, sm_count or device_sm_count(dev))
        except ValueError as e:  # no member within the share bound: a row beyond VOCAB_COVERED
            raise unsupported(
                CLASS,
                str(e),
                f"vocabularies up to {VOCAB_COVERED} (beyond it only where a member keeps the share within {SHARE_MAX} elements per thread)",
            ) from None
    else:
        config.validate(N, elem_bytes)
        loads = config.elems_per_thread(N) // config.vec_elems
        if config.stage != "regs" and loads > LOADS_PER_THREAD_MAX:
            raise ValueError(
                f"config {config.describe()} issues {loads} loads per thread per pass; the enumerated space bounds a "
                f"re-read or staged member at {LOADS_PER_THREAD_MAX} (such a kernel compiles for minutes)"
            )
    if indices is not None and config.rows_per_cta != 1:
        raise ValueError("an index gather needs a config with one row per CTA")
    if config.vec_elems > max_vec_elems(N, elem_bytes):
        raise ValueError("config vector width exceeds the row alignment")
    check_draw_launch_grid(config, M)  # before any copy or allocation
    _check_per_row_keys(seed, offset, M)  # the keys' and the temperature's refusals, before any copy too
    temp_t, c = _temperature(temperature, M, lead, dev) if from_logits else (None, 0.0)
    ob = out_buffer(out, "out", lead, torch.int32, x, 4)
    lb = out_buffer(logprob_out, "logprob_out", lead, torch.float32, x, 4) if return_logprob else None
    x = x.resolve_neg()  # a negative view by its logical values (itself when the bit is clear)
    try:
        x2 = _rows(x, N, name)
    except ValueError:
        x2 = x.reshape(-1, N).contiguous()  # a strided view: copied first, a placement
    Msrc = x2.shape[0]
    idx = None  # compiled out without a gather
    if indices is not None:
        idx = indices.resolve_neg().to(device=dev, dtype=torch.int64).reshape(-1).contiguous()
    seeds, offs = _row_keys(seed, offset, M, dev)
    x2 = _aligned_rows(x2, config.vec_elems * elem_bytes)
    tok = ob.view(-1) if ob is not None else torch.empty(M, dtype=torch.int32, device=dev)
    # the kernel's validity word is never read: validity is the token's sign (an invalid row draws -1), so its store is
    # compiled out (the slot is None) and the call allocates nothing it does not return
    lp = None
    if return_logprob:
        lp = lb.view(-1) if lb is not None else torch.empty(M, dtype=torch.float32, device=dev)
    if M > 0 and (indices is None or Msrc > 0):
        from .draw_kernel import get_compiled_kernel  # after the DSL gate (Rule 7) and every check of the call

        pdl = bool(enable_pdl) and graph_pdl_default()
        kernel = get_compiled_kernel(
            _DTYPE_STR[x.dtype],
            N,
            config,
            from_logits,
            temp_t is not None,
            indices is not None,
            return_logprob,
            pdl,
            device=dev,
        )
        with kernel_range("sampling_from_logits_fwd" if from_logits else "sampling_from_probs_fwd"):  # the public op's
            kernel(
                x2,
                seeds,
                offs,
                idx,
                tok,
                None,
                lp,
                temp_t,
                float(c),
                int(draw),
                M,
                Msrc,
                N,
                int(pdl),
            )
        # the kernel wrote the caller's buffers behind autograd's back: mark them mutated in place
        for t in (ob, lb):
            if t is not None and not t.is_inference():
                torch.autograd.graph.increment_version(t)
    elif M > 0:  # a gather from an empty source: every index lies outside the source rows, nothing is read
        tok.fill_(-1)
        if return_logprob:
            lp.fill_(float("nan"))
    res = {"samples": ob if ob is not None else tok.view(lead)}
    if return_valid:  # a comparison kernel: formed only when asked for
        res["valid"] = (tok != -1).view(lead)
    if return_logprob:
        res["logp"] = lb if lb is not None else lp.view(lead)
    return res


def _entry(
    x: torch.Tensor,
    from_logits: bool,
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
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
):
    """The public entries' common body: the key resolution and validation, the draw, the output dtype rule (the
    indices' dtype with ``indices``); the outputs ``samples[, logp][, valid]``. ``out`` takes the samples: an int32
    buffer is the kernel's own output; with int64 ``indices`` an int64 buffer is filled by a cast from the kernel's int32
    tokens (the dtype contract: int64 samples with int64 indices). ``logprob_out`` takes the log-probability."""
    name = "logits" if from_logits else "probs"
    N = _check_input(x, name)
    if indices is not None:
        if indices.dtype not in (torch.int32, torch.int64):
            raise unsupported(CLASS, f"indices of dtype {indices.dtype}", "int32 or int64 indices")
        M = int(indices.numel())
    else:
        M = int(x.numel() // N) if N else 0
    increment = draw_increment(M, N, from_logits)  # the reservation FlashInfer's samplers make per call
    seed, offset = _resolve_keys(seed, offset, generator, increment, M, x.device)
    out64 = None
    if out is not None and indices is not None and indices.dtype == torch.int64 and out.dtype == torch.int64:
        # the dtype contract gives int64 samples with int64 indices: the kernel's int32 tokens are cast into the
        # caller's int64 buffer (an int32 buffer is written directly)
        out64, out = (
            out_buffer(out, "out", tuple(indices.shape), torch.int64, x, 8),
            None,
        )
        check_no_overlap(  # on the caller's tensors, as draw() checks the others
            [("out", out64), ("logprob_out", logprob_out)],
            [("x", x), ("seed", seed), ("offset", offset), ("indices", indices), ("temperature", temperature)],
        )
    if logprob_out is not None:
        return_logprob = True
    res = draw(
        x,
        seed,
        offset,
        from_logits=from_logits,
        temperature=temperature,
        indices=indices,
        return_logprob=return_logprob,
        enable_pdl=_pdl(enable_pdl, x.device),
        config=config,
        sm_count=sm_count,
        return_valid=return_valid,
        out=out,
        logprob_out=logprob_out,
        _checked_n=N,
    )
    samples = res["samples"]
    if out64 is not None:
        samples = out64.copy_(samples)
    elif out is None and indices is not None and indices.dtype != samples.dtype:
        samples = samples.to(indices.dtype)  # the dtype contract: the output takes the indices' dtype
    outs = [samples]
    if return_logprob:
        outs.append(res["logp"])
    if return_valid:
        outs.append(res["valid"])
    return outs[0] if len(outs) == 1 else tuple(outs)


def sampling_from_probs_batch_invariant(
    probs: torch.Tensor,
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
    """:func:`from_probs_forward` with FlashInfer's call shape (``indices``, ``generator``, ``seed``, ``offset``
    and ``return_valid`` positional), the test hooks ``config`` / ``sm_count`` (a member of the enumerated space / another
    part's dispatcher pick: the bits never depend on them), and the samples returned as a tensor (``(samples, valid)``
    with ``return_valid``). ``out`` is a caller-owned buffer for the samples (int32 of the output shape, or int64 with
    int64 ``indices``), written in place and returned.

    One token per output row of ``probs`` (unnormalised weights ``>= 0``; bf16 / f16 / fp32, any vocabulary) by the
    inverse CDF over the canonical sum tree of the row, with the fp32 uniform of the request stream keyed by the row's
    ``(seed, offset)`` at block 0 -- one key per output row (a scalar, a length-one tensor or the pair reserved from the
    ``generator`` serves a single row; with more rows such a shared key raises ``ValueError``). ``indices[i]`` selects the
    source row of output ``i``. Returns int32 tokens (the indices' dtype with ``indices``; ``-1`` for a row whose weights
    do not sum to a positive finite number, and for an output whose index lies outside the source rows), and with
    ``return_valid`` the bool mask of the valid rows. ``enable_pdl=None`` follows the device.

    Raises :class:`BatchInvariantUnsupportedError` for any input outside the class (dtype, device, architecture); it
    never falls back."""
    return _entry(
        probs,
        False,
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


def sampling_from_logits_batch_invariant(
    logits: torch.Tensor,
    indices: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    seed: Optional[Union[int, torch.Tensor]] = None,
    offset: Optional[Union[int, torch.Tensor]] = None,
    *,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    return_logprob: bool = False,
    out: Optional[torch.Tensor] = None,
    logprob_out: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    config: Optional[LSEConfig] = None,
    sm_count: Optional[int] = None,
):
    """:func:`from_logits_forward` with FlashInfer's call shape (``indices``, ``generator``, ``seed`` and
    ``offset`` positional), the test hooks ``config`` / ``sm_count``, and the samples returned as a tensor (``(samples,
    logp)`` with ``return_logprob``): the class ``sample.icdf.v1`` over the ``lse.row`` weights ``e_j =
    ex2.approx.ftz((x_j - m) c)`` of the row, ``c = log2(e) / temperature`` (``None``, a positive scalar or one per row,
    as ``softmax_forward`` takes it), without materialising the probabilities. The same draw as
    :func:`sampling_from_probs_batch_invariant`; a row of ``-inf`` logits (or with a NaN) is invalid and draws ``-1``.

    ``return_logprob`` adds the drawn token's natural log-probability under the full distribution at the given
    temperature (fp32, the samples' shape, NaN for an invalid row): ``lse.row``'s ``log_probs(logits, samples,
    temperature)`` bit for bit -- the value a trainer re-scoring the token computes. ``out`` (int32 of the output shape, or
    int64 with int64 ``indices``) and ``logprob_out`` (fp32; it implies ``return_logprob``) are caller-owned buffers,
    written in place and returned.

    Raises :class:`BatchInvariantUnsupportedError` for any input outside the class; it never falls back."""
    return _entry(
        logits,
        True,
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
        out=out,
        logprob_out=logprob_out,
    )
