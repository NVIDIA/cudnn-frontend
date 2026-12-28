# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host entry of the fused GDP block (``kernel/gdp_block_f16.py`` around the ``call_invariant`` recurrence).

The block is batch invariant and call invariant: a token's output bytes depend on its sequence's rows up to that token
and on the parameters only, not on the other sequences of the call and not on how the sequence is cut into calls.  A
prefill, a chunked prefill and one-token decode calls of the same sequence return the same bytes.  It has no other
mode: the constructor's ``batch_invariant`` / ``call_invariant`` keywords name the promise and accept ``True`` only.

One call serves every shape.  Per token, with ``H = heads``::

    x[T, 772 H] bf16 = [ z: 64 H | v in: 3 x 64 H | k in: 3 x 128 H | q in: 128 H | b: 3 H | a: H ]

    v, k, q  = silu(causal_conv4(v in, k in, q in))          k, q rows L2-normalized (epsilon 1e-6)
    beta     = sigmoid(b)                                     gate = exp(-exp(A_log) softplus(a + dt_bias))
    o        = gated_delta_product(q, k, v, gate, beta, ...)  three Householder rows per token, K 128, V 64
    out[T, 64 H] bf16 = rms_norm(o silu(z), epsilon 1e-5) norm_weight

A slot is one row of three caller-owned buffers: the fp32 ``state`` pool and the ``open_chunk`` buffer of
:func:`cudnn.linear_attention.gated_delta_product` (interchangeable with that op's), and ``conv_state``
``[n_slots, 3 + num_spec_tokens, 704 H]`` bf16, the sequence's last convolution inputs (three, and the drafts' of a
window call; ``num_spec_tokens`` is read from the buffer, 0 to 20).  ``positions[i]`` is the number of tokens
sequence ``i`` has consumed; at 0 the sequence starts from a zero state and whatever its slot held is ignored (the
block zeroes the slot's ``state`` row, where the op would take it as the caller's initial state).  The recurrence's guards apply: a position that
does not match the slot, a slot outside the pool or one that two sequences of a call name gives NaN rows for that
sequence and leaves the slot refused until a call at position 0.

A call with ``num_accepted_tokens`` (int32 ``[sequences]``, as in the fused GDN verify step) is a window call of
speculative decoding: each sequence's next token and drafts behind it.  The slot's next window call names how many of
those tokens are kept, the first included, and starts at the window's position plus that count; behind a call without
``num_accepted_tokens`` the count is 1.  It drops what the slot holds behind its position and runs its own tokens from
there, so the kept tokens' bytes are those of any other cut of the sequence.  Drafts stay droppable while their
64-token block is open (:func:`cudnn.linear_attention.gated_delta_product_window_limit`) and while ``conv_state``
holds their inputs (``num_spec_tokens`` of them); a call that starts further back, or whose count does not lead to
its position, is refused like a position that does not match.  A window call of few tokens steps them one by one from its
position; a longer one replays the open block (same bytes).  A window call runs inside a sequence's first 8192 tokens,
on ``open_chunk`` rows of the default size: rows of the ``long_sequences`` size are refused by name (``ValueError``),
and a window that would pass token 8192 is refused like a position that does not match.

A call on slots launches ``pre`` (the prep and restart thread blocks), the recurrence (the op's slot forward, which allocates
its output and workspace through torch as it always does) and ``post`` (the norm and convolution-state thread blocks),
on torch's current stream of the entry's device.  The six operand tensors between them are allocated per call through torch as well.  No
slot is written before the host checks of the block and of the recurrence's slot operands pass (a failure behind
them, such as an allocation, can leave a position-0 sequence's ``state`` row zeroed).

The whole call is one function of the C++ launcher (:mod:`cudnn.cpp_launcher`): once a signature (every operand's
dtype, shape, strides and device, and the head count) has been called a few times, its later calls allocate and launch
from C++ and skip this module's Python, the checks included -- a call whose operands are less aligned or overlap
differently than the recorded one runs the Python again.  No forward reads a device value on the host (the backward
of a stateless call reads ``cu_seqlens``).

No DSL import at module level: the kernels are imported by a call or by :meth:`GdpBlockFused.compile`, behind the version
and architecture gates.  The binding checks (:func:`check_binding`) run before every compile and every launch.
:meth:`GdpBlockFused.compile` runs the call its operands describe with every launch left out, so it builds what that
call builds (the block's launches, the recurrence's plan and its launches) and the call behind it compiles nothing.

Not served (typed declines): an odd head count or one outside 2 .. 80, a part outside compute capability 10.x, a
``conv_state`` of more than 23 rows, the output mask, a quantized output, the backward of a call on slots.

A call without the slot operands is stateless (whole sequences from a zero state, the same bytes); with grad enabled
it carries a backward whose gradients are those of :func:`torch_block`.  ``saved=`` hands such a call a caller-owned
:class:`GdpBlockSaved`; the kernels write the call's intermediate rows into it in place of their own buffers.

A call with ``open_piece`` is a span call (:func:`span_call`): every sequence of the call is a run of a longer
sequence's tokens from a 64-token block boundary, as one rank of a context-parallel run holds it, started from and
leaving one row each of ``state``, ``conv_state`` and ``open_piece``.  Forward only; it takes ``saved`` as well.
"""

import dataclasses
import math
import threading
from typing import Optional, Tuple

from cudnn._torch_stream import device_context  # imports no framework at module level
from cudnn.cpp_launcher import cpp_launched  # imports no framework at module level
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error, cutedsl_requirement_error, cutedsl_state

NAME = "the fused GDP block"
KEY_DIM, VALUE_DIM, STEPS, TAPS = 128, 64, 3, 4
MIN_HEADS, MAX_HEADS = 2, 80
MAX_SPEC_TOKENS = 20  # drafts of a window call whose inputs a slot's conv_state can hold
SUPPORTED_CC_RANGES = ((100, 109),)
SUPPORTED_CC_TEXT = "10.x (SM100-class)"
DSL_FLOOR = (4, 8, 0)
DSL_FLOOR_TEXT = ".".join(str(x) for x in DSL_FLOOR)
ALIGN_BYTES = 16


def conv_channels(heads: int) -> int:
    """Columns of ``x`` the convolution reads, and the row width of ``conv_state``."""
    return heads * (STEPS * VALUE_DIM + (STEPS + 1) * KEY_DIM)


def row_channels(heads: int) -> int:
    """Columns of ``x``."""
    return heads * VALUE_DIM + conv_channels(heads) + (STEPS + 1) * heads


def out_channels(heads: int) -> int:
    """Columns of ``out``."""
    return heads * VALUE_DIM


def conv_state_rows(num_spec_tokens: int = 0) -> int:
    """Rows of a slot's ``conv_state`` that serve window calls of up to ``num_spec_tokens`` drafts (0: no window)."""
    if isinstance(num_spec_tokens, bool) or not isinstance(num_spec_tokens, int):
        raise ValueError(f"{NAME}: num_spec_tokens must be an int, got {num_spec_tokens!r}")
    if not 0 <= num_spec_tokens <= MAX_SPEC_TOKENS:
        raise NotImplementedError(f"{NAME} serves window calls of 0 to {MAX_SPEC_TOKENS} drafts, got num_spec_tokens = {num_spec_tokens}")
    return TAPS - 1 + num_spec_tokens


def validate_heads(heads) -> int:
    if isinstance(heads, bool) or not isinstance(heads, int):
        raise ValueError(f"{NAME}: heads must be an int, got {heads!r}")
    if heads < MIN_HEADS or heads > MAX_HEADS or heads % 2:
        raise NotImplementedError(f"{NAME} serves an even head count from {MIN_HEADS} to {MAX_HEADS} (a row is addressed in 16-byte pieces), got {heads}")
    return heads


def cc_supported(cc) -> bool:
    if cc is None:
        return False
    code = 10 * int(cc[0]) + int(cc[1])
    return any(lo <= code <= hi for lo, hi in SUPPORTED_CC_RANGES)


def _dsl_error(device_cc) -> Optional[str]:
    """The DSL gates in order (installed, version floor, the part's target, the bound compiler); None when the installed DSL serves the part."""
    installed, _ = cutedsl_state()
    if not installed:
        return f"{NAME} requires nvidia-cutlass-dsl >= {DSL_FLOOR_TEXT}; the CuTe DSL is not installed"
    msg = cutedsl_requirement_error(NAME, floor=DSL_FLOOR)
    if msg is None:
        arch = cutedsl_arch_requirement_error(tuple(device_cc)) or cutedsl_compiler_requirement_error(tuple(device_cc))
        msg = None if arch is None else f"{NAME}: {arch}"
    return msg


def resolve_device(device):
    """``device`` as a concrete ``torch.device``: a CUDA device without an index is the current one."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _rows_ok(t, width: int) -> bool:
    """Unit-stride rows of ``width`` elements that start 16 bytes apart or a multiple, and do not overlap: every
    leading stride spans what lies below it."""
    step = ALIGN_BYTES // t.element_size()
    strides, spans = t.stride(), [width]
    for extent in reversed(t.shape[1:-1]):
        spans.insert(0, int(extent) * strides[len(strides) - 1 - len(spans)])
    return strides[-1] == 1 and all(stride % step == 0 and stride >= span for stride, span in zip(strides[:-1], spans))


def check_binding(
    heads,
    x,
    cu_seqlens,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    state,
    open_chunk,
    conv_state,
    state_indices,
    positions,
    out,
    device=None,
    num_accepted_tokens=None,
) -> Tuple[int, int]:
    """The binding checks, run before every compile and every launch: ``TypeError`` for a non-tensor or a dtype,
    ``ValueError`` for a device, shape, stride, alignment or an overlap of a written buffer, ``NotImplementedError``
    for an operand of a call on slots that requires grad.  Returns ``(tokens,
    sequences)``.  The slot operands of the recurrence (``state``, ``open_chunk``, ``positions``) are checked again, in
    full, by the op.  Host-only metadata arithmetic: no value of a device tensor is read."""
    import torch

    from cudnn._buffer_utils import check_buffers_disjoint

    tensors = dict(
        x=x, cu_seqlens=cu_seqlens, conv_weight=conv_weight, A_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight,
        state=state, open_chunk=open_chunk, conv_state=conv_state, state_indices=state_indices, positions=positions, out=out,
    )  # fmt: skip
    stateless = all(tensors[name] is None for name in SLOT_NAMES)
    if stateless:
        tensors = {name: t for name, t in tensors.items() if name not in SLOT_NAMES}
        if num_accepted_tokens is not None:
            raise TypeError(f"{NAME}: num_accepted_tokens are the counts of a window call on slots; a stateless call takes none")
    elif any(tensors[name] is None for name in SLOT_NAMES):
        missing = next(name for name in SLOT_NAMES if tensors[name] is None)
        raise TypeError(f"{NAME}: a call on slots takes all of {', '.join(SLOT_NAMES)} and a stateless call none of them; {missing} is missing")
    if num_accepted_tokens is not None:
        tensors["num_accepted_tokens"] = num_accepted_tokens
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{NAME}: {name} must be a torch.Tensor, got {type(t).__name__}")
    if not stateless and torch.is_grad_enabled() and any(t.requires_grad for t in tensors.values()):
        name = next(name for name, t in tensors.items() if t.requires_grad)
        raise NotImplementedError(f"{NAME} is forward only: {name} requires grad; call it under torch.no_grad() or detach the operand")
    _refuse_lazy_negative(tensors.items())
    want = resolve_device(device) if device is not None else x.device
    for name, t in tensors.items():
        if t.device != want:
            raise ValueError(f"{NAME}: every operand must live on one device ({want}); {name} is on {t.device}")
    bf16, fp32, ints = (torch.bfloat16,), (torch.float32,), (torch.int32, torch.int64)
    dtypes = dict(
        x=bf16, conv_weight=bf16, norm_weight=bf16, conv_state=bf16, out=bf16, A_log=fp32, dt_bias=fp32, state=fp32,
        open_chunk=(torch.uint8,), cu_seqlens=ints, state_indices=ints, positions=ints, num_accepted_tokens=(torch.int32,),
    )  # fmt: skip
    for name, allowed in dtypes.items():
        if name in tensors and tensors[name].dtype not in allowed:
            raise TypeError(f"{NAME}: {name} must be {' or '.join(str(d) for d in allowed)}, got {tensors[name].dtype}")
    conv, row, width = conv_channels(heads), row_channels(heads), out_channels(heads)
    if x.dim() != 2 or x.shape[0] < 1 or x.shape[1] != row:
        raise ValueError(f"{NAME}: x must be [tokens, {row}] with at least one token ({heads} heads); got {tuple(x.shape)}")
    tokens = int(x.shape[0])
    if tokens * STEPS * heads * KEY_DIM >= 1 << 31:
        most = ((1 << 31) - 1) // (STEPS * heads * KEY_DIM)
        raise ValueError(f"{NAME}: a call holds at most {most} tokens at {heads} heads (its k rows are addressed by element in 31 bits); got {tokens}")
    if cu_seqlens.dim() != 1 or cu_seqlens.shape[0] < 2:
        raise ValueError(f"{NAME}: cu_seqlens must be [sequences + 1] with at least one sequence; got {tuple(cu_seqlens.shape)}")
    seqs = int(cu_seqlens.shape[0]) - 1
    for name in ("state_indices", "positions", "num_accepted_tokens"):
        if name in tensors and tuple(tensors[name].shape) != (seqs,):
            raise ValueError(f"{NAME}: {name} must be [sequences] = [{seqs}]; got {tuple(tensors[name].shape)}")
    if conv_weight.numel() != conv * TAPS or conv_weight.shape[0] != conv or conv_weight.shape[-1] != TAPS:
        raise ValueError(f"{NAME}: conv_weight must be [{conv}, {TAPS}] or [{conv}, 1, {TAPS}]; got {tuple(conv_weight.shape)}")
    for name, n in (("A_log", heads), ("dt_bias", heads), ("norm_weight", width)):
        if tuple(tensors[name].shape) != (n,):
            raise ValueError(f"{NAME}: {name} must be [{n}]; got {tuple(tensors[name].shape)}")
    if not stateless:
        if state.dim() != 4 or tuple(state.shape[1:]) != (heads, VALUE_DIM, KEY_DIM):
            raise ValueError(f"{NAME}: state must be [n_slots, {heads}, {VALUE_DIM}, {KEY_DIM}]; got {tuple(state.shape)}")
        slots = int(state.shape[0])
        if slots < 1:
            raise ValueError(f"{NAME}: the slot pool must hold at least one slot; state has {slots} rows")
        if conv_state.dim() != 3 or conv_state.shape[0] != slots or conv_state.shape[2] != conv or conv_state.shape[1] < TAPS - 1:
            raise ValueError(
                f"{NAME}: conv_state must be [n_slots, {TAPS - 1} + num_spec_tokens, {conv}] with n_slots = {slots} (one row per state pool row); "
                f"got {tuple(conv_state.shape)}"
            )
        if conv_state.shape[1] > TAPS - 1 + MAX_SPEC_TOKENS:
            raise NotImplementedError(
                f"{NAME} serves window calls of 0 to {MAX_SPEC_TOKENS} drafts: conv_state holds at most {TAPS - 1 + MAX_SPEC_TOKENS} rows per slot, "
                f"got {int(conv_state.shape[1])}"
            )
        if open_chunk.dim() != 2 or open_chunk.shape[0] != slots:
            raise ValueError(f"{NAME}: open_chunk must be [n_slots, open_chunk_size] with n_slots = {slots}; got {tuple(open_chunk.shape)}")
        if num_accepted_tokens is not None:
            from .common.gdp_slot import WINDOW_LONG_ROWS, slot_tables

            if open_chunk.shape[1] == slot_tables(heads, heads, heads, True).size:
                raise ValueError(f"{NAME}: {WINDOW_LONG_ROWS}")
    if tuple(out.shape) != (tokens, width):
        raise ValueError(f"{NAME}: out must be [tokens, {width}] = [{tokens}, {width}]; got {tuple(out.shape)}")
    for name in ("conv_weight", "A_log", "dt_bias", "norm_weight", "out", "cu_seqlens", "state_indices", "positions", "num_accepted_tokens"):
        if name in tensors and not tensors[name].is_contiguous():
            raise ValueError(f"{NAME}: {name} must be contiguous; got strides {tuple(tensors[name].stride())}")
    if not _rows_ok(x, row):
        raise ValueError(f"{NAME}: x needs unit-stride rows that start a multiple of 16 bytes apart and do not overlap; got strides {tuple(x.stride())}")
    if not stateless and not _rows_ok(conv_state, conv):
        raise ValueError(
            f"{NAME}: conv_state needs unit-stride rows that start a multiple of 16 bytes apart and do not overlap; got strides {tuple(conv_state.stride())}"
        )
    for name in ("x", "conv_weight", "norm_weight", "conv_state", "out"):
        if name in tensors and tensors[name].data_ptr() % ALIGN_BYTES:
            raise ValueError(
                f"{NAME}: {name} must start at a {ALIGN_BYTES}-byte aligned address, got data_ptr % {ALIGN_BYTES} = {tensors[name].data_ptr() % ALIGN_BYTES}"
            )
    if not stateless:
        step = ALIGN_BYTES // state.element_size()
        strides = state.stride()
        if (
            strides[3] != 1
            or any(s % step for s in strides[:3])
            or strides[2] < KEY_DIM
            or strides[1] < VALUE_DIM * strides[2]
            or strides[0] < heads * strides[1]
            or state.data_ptr() % ALIGN_BYTES
        ):
            raise ValueError(
                f"{NAME}: state needs [{heads}, {VALUE_DIM}, {KEY_DIM}] rows with unit K stride and 16-byte aligned, non-overlapping row, head and slot strides; got {tuple(strides)}"
            )
    written = [(name, tensors[name]) for name in ("out", "conv_state", "state", "open_chunk") if name in tensors]
    read = [(name, t) for name, t in tensors.items() if name not in ("out", "conv_state", "state", "open_chunk")]
    check_buffers_disjoint(written, read, what=f"the kernels of {NAME}")
    return tokens, seqs


def check_support(heads, *operands, device=None, device_cc=None, num_accepted_tokens=None) -> Tuple[int, int]:
    """:func:`check_binding` plus the architecture gate (``NotImplementedError`` for operands off a CUDA device or a
    part the block does not serve).  ``device_cc`` overrides the compute-capability probe (tests)."""
    import torch

    shape = check_binding(heads, *operands, device=device, num_accepted_tokens=num_accepted_tokens)
    dev = operands[0].device
    if device_cc is None and dev.type != "cuda":
        raise NotImplementedError(f"{NAME} serves CUDA tensors only; the operands are on {dev}")
    cc = tuple(torch.cuda.get_device_capability(dev)) if device_cc is None else tuple(device_cc)
    if not cc_supported(cc):
        raise NotImplementedError(f"{NAME} serves compute capability {SUPPORTED_CC_TEXT}; this device is {cc[0]}.{cc[1]}")
    return shape


SLOT_NAMES = ("state", "open_chunk", "conv_state", "state_indices", "positions")
SAVED_NAMES = ("q", "k", "v", "gate", "beta", "core")


@dataclasses.dataclass(frozen=True, eq=False)
class GdpBlockSaved:
    """The intermediate rows a stateless call writes into caller-owned buffers (``saved=``), for a backward the caller
    runs.  Append-only.  ``T`` tokens, ``H`` heads; each buffer is contiguous, 16-byte aligned and overlaps nothing.

    ========= ================== ======= ======================================================================
    field     shape              dtype   rows
    ========= ================== ======= ======================================================================
    ``q``     ``[T, H, 128]``    bf16    the normalized query of each token
    ``k``     ``[3T, H, 128]``   bf16    the normalized keys, three per token in step order
    ``v``     ``[3T, H, 64]``    bf16    the values, three per token
    ``gate``  ``[T, H]``         fp32    the decay of each token, in the linear domain
    ``beta``  ``[3T, H]``        fp32    the write strengths, three per token
    ``core``  ``[T, H, 64]``     bf16    the recurrence's output, in front of the gated norm
    ========= ================== ======= ======================================================================
    """

    q: object
    k: object
    v: object
    gate: object
    beta: object
    core: object


def saved_shapes(heads: int, tokens: int) -> dict:
    """``{field: (shape, dtype)}`` of the :class:`GdpBlockSaved` buffers of a call of ``tokens`` rows."""
    import torch

    bf16, fp32 = torch.bfloat16, torch.float32
    return dict(
        q=((tokens, heads, KEY_DIM), bf16), k=((tokens * STEPS, heads, KEY_DIM), bf16), v=((tokens * STEPS, heads, VALUE_DIM), bf16),
        gate=((tokens, heads), fp32), beta=((tokens * STEPS, heads), fp32), core=((tokens, heads, VALUE_DIM), bf16),
    )  # fmt: skip


def check_saved(heads, saved, operands, out, device) -> tuple:
    """The checks of a ``saved`` record, run by every call the launcher does not replay; returns its buffers in field order.
    ``TypeError`` for the record, a non-tensor or a dtype, ``ValueError`` for a device, shape, stride, alignment or an
    overlap, ``NotImplementedError`` for a buffer that requires grad while grad is enabled or carries the lazy negative bit."""
    import torch

    from cudnn._buffer_utils import check_buffers_disjoint

    if not isinstance(saved, GdpBlockSaved):
        raise TypeError(f"{NAME}: saved must be a GdpBlockSaved, got {type(saved).__name__}")
    x = operands[0]  # check_binding ran in front
    fields = [(f"saved.{name}", getattr(saved, name)) for name in SAVED_NAMES]
    want = saved_shapes(heads, int(x.shape[0]))
    for (name, t), (shape, dtype) in zip(fields, want.values()):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{NAME}: {name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dtype != dtype:
            raise TypeError(f"{NAME}: {name} must be {dtype}, got {t.dtype}")
        if t.device != device:
            raise ValueError(f"{NAME}: every operand must live on one device ({device}); {name} is on {t.device}")
        if tuple(t.shape) != shape:
            raise ValueError(f"{NAME}: {name} must be {list(shape)} ({heads} heads, {int(x.shape[0])} tokens); got {tuple(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"{NAME}: {name} must be contiguous; got strides {tuple(t.stride())}")
        if t.data_ptr() % ALIGN_BYTES:
            raise ValueError(f"{NAME}: {name} must start at a {ALIGN_BYTES}-byte aligned address, got data_ptr % {ALIGN_BYTES} = {t.data_ptr() % ALIGN_BYTES}")
        if t.requires_grad and torch.is_grad_enabled():
            raise NotImplementedError(f"{NAME}: {name} is written in place and cannot require grad")
    _refuse_lazy_negative(fields)
    read = [(name, t) for name, t in zip(OPERAND_NAMES, operands) if isinstance(t, torch.Tensor)]
    check_buffers_disjoint(fields + [("out", out)], read, what=f"the kernels of {NAME}")
    return tuple(t for _, t in fields)


OPERAND_NAMES = ("x", "cu_seqlens", "conv_weight", "A_log", "dt_bias", "norm_weight", "state", "open_chunk", "conv_state", "state_indices", "positions", "out")


def _refuse_grad(operands) -> None:
    """``NotImplementedError`` for an operand that requires grad while grad is enabled; one flag read when it is not."""
    import torch

    if torch.is_grad_enabled():
        for name, t in zip(OPERAND_NAMES, operands):
            if isinstance(t, torch.Tensor) and t.requires_grad:
                raise NotImplementedError(f"{NAME} is forward only: {name} requires grad; call it under torch.no_grad() or detach the operand")


def _refuse_lazy_negative(named) -> None:
    """``NotImplementedError`` for an operand with torch's lazy negative bit: the kernels read the stored bytes."""
    for name, t in named:
        if t is not None and t.is_neg():
            raise NotImplementedError(
                f"{NAME} needs {name} without the lazy negative bit (the kernels read and write the stored bytes, and the values of such a "
                f"view are their negation; no copy is made); got a tensor with is_neg() set"
            )


def _refuse_out_grad(out) -> None:
    import torch

    if isinstance(out, torch.Tensor) and out.requires_grad and torch.is_grad_enabled():
        raise NotImplementedError(f"{NAME}: out is written in place and cannot require grad")


_served = set()  # (device index, head count) whose part and DSL passed the gates
# A second pass on copies in verify mode must preserve a possible write from the first pass.
_phase = threading.local()


def _wrote() -> bool:
    """Whether the call that just raised may have written an operand: False only when its checks declined it."""
    return getattr(_phase, "at", None) != "checks"


def _bump_each(rows) -> None:
    """Move the autograd version of every tensor of ``rows`` that has one."""
    import torch

    for t in rows:
        if isinstance(t, torch.Tensor) and not t.is_inference():
            torch.autograd.graph.increment_version(t)


@cpp_launched
def block_call(
    x,
    cu_seqlens,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    state,
    open_chunk,
    conv_state,
    state_indices,
    positions,
    out,
    heads: int,
    device_index: int,
    num_accepted_tokens=None,
):
    """One call of the block on the current stream of device ``device_index``; returns ``out``.  Everything it does
    follows from its arguments' metadata, so the C++ launcher replays a signature's later calls.  ``num_accepted_tokens``
    makes it a window call."""
    import torch

    from cudnn.linear_attention.ops.gdp import run_gdp_fwd
    from cudnn.linear_attention.ops.gdp_open_chunk import check_open_chunk

    if getattr(_phase, "at", None) is None:
        _phase.at = "checks"
    device = torch.device("cuda", device_index) if device_index >= 0 else torch.device("cpu")
    operands = (x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out)
    window = num_accepted_tokens is not None
    tokens, seqs = check_binding(heads, *operands, device=device, num_accepted_tokens=num_accepted_tokens)
    if (device_index, heads) not in _served:
        check_support(heads, *operands, device=device, num_accepted_tokens=num_accepted_tokens)
        msg = _dsl_error(torch.cuda.get_device_capability(device))
        if msg is not None:
            raise NotImplementedError(msg)
        _served.add((device_index, heads))
    from .kernel import gdp_block_f16 as kernels

    cu_safe = torch.empty(cu_seqlens.shape[0], dtype=torch.int32, device=device)
    # the counts the recurrence checks: the caller's, or 0 where conv_state does not reach back to the position
    kept = torch.empty(seqs, dtype=torch.int32, device=device) if window else cu_safe
    buffers = dict(
        x=x, cu_seqlens=cu_seqlens, positions=positions, state_indices=state_indices, conv_weight=conv_weight, conv_state=conv_state,
        a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight, out=out, state=state, o=out,
        cu_safe=cu_safe, open_chunk=open_chunk, accepted=num_accepted_tokens if window else cu_safe, kept=kept,
        q=torch.empty(tokens, heads, KEY_DIM, dtype=torch.bfloat16, device=device),
        k=torch.empty(tokens * STEPS, heads, KEY_DIM, dtype=torch.bfloat16, device=device),
        v=torch.empty(tokens * STEPS, heads, VALUE_DIM, dtype=torch.bfloat16, device=device),
        gate=torch.empty(tokens, heads, dtype=torch.float32, device=device),
        beta=torch.empty(tokens * STEPS, heads, dtype=torch.float32, device=device),
    )  # fmt: skip
    rows = (buffers["q"], buffers["k"], buffers["v"], buffers["gate"], buffers["beta"])
    # the op's own checks of its slot operands, in front of the first launch: a call it would decline writes no slot
    check_open_chunk(
        open_chunk, positions, *rows, state, state_indices, STEPS, False, (("cu_seqlens", cu_seqlens), ("num_accepted_tokens", num_accepted_tokens))
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    compiled = kernels.build_block(buffers, heads=heads, device=device_index, stream=stream, window=window)
    _phase.at = "launch"
    kernels.run_pre(compiled, buffers, heads=heads, stream=stream)  # also the offsets everything behind it reads
    # what gated_delta_product(..., call_invariant=True, state_indices=, open_chunk=, positions=) runs under its custom op
    buffers["o"] = run_gdp_fwd(
        q=rows[0], k=rows[1], v=rows[2], g=rows[3], beta=rows[4], cu_seqlens=buffers["cu_safe"], num_householder=STEPS, scale=KEY_DIM**-0.5,
        initial_state=state, batch_invariant=True, gate_domain="linear", output_final_state=True, final_state_out=state,
        state_indices=state_indices, call_invariant=True, open_chunk=open_chunk, positions=positions,
        num_accepted_tokens=kept if window else None,
    )[0]  # fmt: skip
    kernels.run_post(compiled, buffers, heads=heads, stream=stream)
    return out


@cpp_launched
def stateless_call(
    x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, out, heads: int, device_index: int, q=None, k=None, v=None, gate=None, beta=None, core=None
):
    """One stateless call of the block (every sequence whole, from a zero state) on the current stream; returns ``out``.
    ``q`` .. ``core`` are the buffers of a :class:`GdpBlockSaved`, all or none: the kernels write them in place of their own."""
    import torch

    from cudnn.linear_attention.ops.gdp import run_gdp_fwd

    if getattr(_phase, "at", None) is None:
        _phase.at = "checks"
    device = torch.device("cuda", device_index) if device_index >= 0 else torch.device("cpu")
    operands = (x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, None, None, None, None, None, out)
    tokens, _ = check_binding(heads, *operands, device=device)
    if (device_index, heads) not in _served:
        check_support(heads, *operands, device=device)
        msg = _dsl_error(torch.cuda.get_device_capability(device))
        if msg is not None:
            raise NotImplementedError(msg)
        _served.add((device_index, heads))
    from .kernel import gdp_block_f16 as kernels

    rows = None
    if any(t is not None for t in (q, k, v, gate, beta, core)):
        rows = check_saved(heads, GdpBlockSaved(q, k, v, gate, beta, core), operands[:6], out, device)
    buffers = stateless_buffers(x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, out, heads, tokens, device, rows)
    stream = torch.cuda.current_stream(device).cuda_stream
    compiled = kernels.build_block(buffers, heads=heads, device=device_index, stream=stream, stateless=True)
    _phase.at = "launch"
    kernels.run_pre(compiled, buffers, heads=heads, stream=stream, stateless=True)
    buffers["o"] = run_gdp_fwd(
        q=buffers["q"], k=buffers["k"], v=buffers["v"], g=buffers["gate"], beta=buffers["beta"], cu_seqlens=buffers["cu_safe"],
        num_householder=STEPS, scale=KEY_DIM**-0.5, batch_invariant=True, gate_domain="linear", call_invariant=True, output=core,
    )[0]  # fmt: skip
    kernels.run_post(compiled, buffers, heads=heads, stream=stream, stateless=True)
    return out


SPAN_NAMES = ("state", "conv_state", "positions", "open_piece")
OPEN_PIECE_ROWS = 256  # rows of K fp32 values per head: the open piece's start state and its two summaries
MAX_SPAN_SEQUENCES = 4096  # sequences of one span call, as of one slot call (common/gdp_slot.py)


def check_span_binding(heads, x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, state, conv_state, positions, open_piece, out, device=None, saved=()):
    """The binding checks of a span call, run before every launch: those of a stateless call for the operands both
    take, then the four carry operands (one row per sequence of the call) and the disjointness of everything the call
    writes.  Returns ``(tokens, sequences)``.  Host-only metadata arithmetic: no value of a device tensor is read."""
    import torch

    from cudnn._buffer_utils import check_buffers_disjoint

    tokens, seqs = check_binding(heads, x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, None, None, None, None, None, out, device=device)
    carry = dict(state=state, conv_state=conv_state, positions=positions, open_piece=open_piece)
    for name, t in carry.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{NAME}: a span call takes all of {', '.join(SPAN_NAMES)}; {name} must be a torch.Tensor, got {type(t).__name__}")
    named = dict(x=x, cu_seqlens=cu_seqlens, conv_weight=conv_weight, A_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight, out=out, **carry)
    if torch.is_grad_enabled() and any(t.requires_grad for t in named.values()):
        name = next(name for name, t in named.items() if t.requires_grad)
        raise NotImplementedError(f"{NAME}: a span call is forward only: {name} requires grad; call it under torch.no_grad() or detach the operand")
    _refuse_lazy_negative(carry.items())
    conv = conv_channels(heads)
    shapes = dict(
        state=((seqs, heads, VALUE_DIM, KEY_DIM), (torch.float32,)),
        conv_state=((seqs, TAPS - 1, conv), (torch.bfloat16,)),
        positions=((seqs,), (torch.int32, torch.int64)),
        open_piece=((seqs, heads, OPEN_PIECE_ROWS, KEY_DIM), (torch.float32,)),
    )
    for name, (shape, allowed) in shapes.items():
        t = carry[name]
        if t.device != x.device:
            raise ValueError(f"{NAME}: every operand must live on one device ({x.device}); {name} is on {t.device}")
        if t.dtype not in allowed:
            raise TypeError(f"{NAME}: {name} must be {' or '.join(str(d) for d in allowed)}, got {t.dtype}")
        dense = tuple(math.prod(shape[axis + 1 :]) for axis in range(len(shape)))  # is_contiguous passes any stride of a one-row axis
        if tuple(t.shape) != shape or tuple(t.stride()) != dense or (name != "positions" and t.data_ptr() % ALIGN_BYTES):
            raise ValueError(
                f"{NAME}: {name} of a span call must be a contiguous{'' if name == 'positions' else ', 16-byte aligned'} {list(shape)} tensor "
                f"(one row per sequence of the call); got {tuple(t.shape)} with strides {tuple(t.stride())}"
            )
    written = [("out", out), ("conv_state", conv_state), ("state", state), ("open_piece", open_piece), *zip(SAVED_NAMES, saved)]
    read = [(name, t) for name, t in named.items() if name not in ("out", "conv_state", "state", "open_piece")]
    check_buffers_disjoint(written, read, what=f"the kernels of {NAME}")
    return tokens, seqs


@cpp_launched
def span_call(
    x,
    cu_seqlens,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    state,
    conv_state,
    positions,
    open_piece,
    rows_of,
    out,
    heads: int,
    device_index: int,
    q=None,
    k=None,
    v=None,
    gate=None,
    beta=None,
    core=None,
):
    """One span call of the block on the current stream; returns ``out``.  Sequence ``i`` of the call starts at token
    ``positions[i]`` of its sequence (a multiple of 64) from row ``i`` of ``state``, ``conv_state`` and ``open_piece``
    and leaves the three rows for the span behind it.  ``rows_of`` is the table ``0 .. sequences - 1``: the kernels of a
    call on slots run with it as the slot indices.  ``q`` .. ``core`` are the buffers of a :class:`GdpBlockSaved`."""
    import torch

    from cudnn.linear_attention.ops.gdp import run_gdp_fwd
    from cudnn.linear_attention.ops.gdp_open_chunk import check_span

    if getattr(_phase, "at", None) is None:
        _phase.at = "checks"
    device = torch.device("cuda", device_index) if device_index >= 0 else torch.device("cpu")
    carried = (state, conv_state, positions, open_piece)
    saved = tuple(t for t in (q, k, v, gate, beta, core) if t is not None)
    tokens, seqs = check_span_binding(heads, x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, *carried, out, device=device, saved=saved)
    if (device_index, heads) not in _served:
        check_support(heads, x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, None, None, None, None, None, out, device=device)
        msg = _dsl_error(torch.cuda.get_device_capability(device))
        if msg is not None:
            raise NotImplementedError(msg)
        _served.add((device_index, heads))
    from .kernel import gdp_block_f16 as kernels

    rows = None
    if saved:
        operands = (x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight)
        rows = check_saved(heads, GdpBlockSaved(q, k, v, gate, beta, core), operands, out, device)
    buffers = stateless_buffers(x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, out, heads, tokens, device, rows)
    buffers.update(positions=positions, state_indices=rows_of, conv_state=conv_state, state=state)
    held = (buffers["q"], buffers["k"], buffers["v"], buffers["gate"], buffers["beta"])
    # the op's own checks of its carry operands, in front of the first launch: a call it would decline writes no row
    check_span(open_piece, positions, *held, state, None, seqs, STEPS, False, (("cu_seqlens", cu_seqlens),))
    stream = torch.cuda.current_stream(device).cuda_stream
    compiled = kernels.build_block(buffers, heads=heads, device=device_index, stream=stream, span=True)
    _phase.at = "launch"
    kernels.run_pre(compiled, buffers, heads=heads, stream=stream)
    # what gated_delta_product(..., call_invariant=True, positions=, open_piece=) runs under its custom op
    buffers["o"] = run_gdp_fwd(
        q=held[0], k=held[1], v=held[2], g=held[3], beta=held[4], cu_seqlens=buffers["cu_safe"], num_householder=STEPS, scale=KEY_DIM**-0.5,
        initial_state=state, batch_invariant=True, gate_domain="linear", output_final_state=True, final_state_out=state,
        call_invariant=True, positions=positions, open_piece=open_piece, output=core,
    )[0]  # fmt: skip
    kernels.run_post(compiled, buffers, heads=heads, stream=stream)
    return out


def stateless_buffers(x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, out, heads, tokens, device, saved=None):
    """The kernels' buffers of a stateless call; the slot operands, which that build never reads, are stand-ins.
    ``saved``: the caller's ``(q, k, v, gate, beta, core)`` in place of the call's own rows."""
    import torch

    rows = dict(cu_safe=torch.empty(cu_seqlens.shape[0], dtype=torch.int32, device=device))
    if saved is not None:
        rows.update(zip(SAVED_NAMES[:5], saved[:5]))
    else:
        rows.update((name, torch.empty(shape, dtype=dtype, device=device)) for name, (shape, dtype) in list(saved_shapes(heads, tokens).items())[:5])
    return dict(
        x=x, cu_seqlens=cu_seqlens, conv_weight=conv_weight, a_log=a_log, dt_bias=dt_bias, norm_weight=norm_weight, out=out, o=out,
        positions=rows["cu_safe"], state_indices=rows["cu_safe"], conv_state=rows["q"], state=rows["gate"],
        open_chunk=rows["cu_safe"], accepted=rows["cu_safe"], kept=rows["cu_safe"], **rows,
    )  # fmt: skip


def torch_block(x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, heads: int):
    """The stateless block in fp32 torch around the op's default recurrence: what the backward differentiates."""
    import torch
    import torch.nn.functional as F

    from cudnn.linear_attention import gated_delta_product

    h, t, conv = heads, x.shape[0], conv_channels(heads)
    z, mixed, b, a = x.float().split([h * VALUE_DIM, conv, STEPS * h, h], dim=-1)
    weight = conv_weight.float().reshape(conv, 1, TAPS)
    bounds = cu_seqlens.tolist()
    if bounds[0] != 0 or bounds[-1] != t or any(last < first for first, last in zip(bounds[:-1], bounds[1:])):
        raise ValueError(f"{NAME}: cu_seqlens does not partition the call's {t} rows; such a call has no gradient")
    spans = [(first, last) for first, last in zip(bounds[:-1], bounds[1:]) if last > first]
    y = torch.cat([F.conv1d(mixed[first:last].t().unsqueeze(0), weight, padding=TAPS - 1, groups=conv)[0, :, : last - first].t() for first, last in spans])
    v, k, q = F.silu(y).split([STEPS * h * VALUE_DIM, STEPS * h * KEY_DIM, h * KEY_DIM], dim=-1)
    k, q = k.reshape(t * STEPS, h, KEY_DIM), q.reshape(t, h, KEY_DIM)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    gate = (-a_log.float().exp() * F.softplus(a + dt_bias.float())).exp()
    beta = b.sigmoid().reshape(t * STEPS, h)
    bf16 = torch.bfloat16
    core = gated_delta_product(
        q.to(bf16).contiguous(), k.to(bf16).contiguous(), v.reshape(t * STEPS, h, VALUE_DIM).to(bf16).contiguous(), gate.contiguous(), beta.contiguous(),
        cu_seqlens.to(torch.int32), STEPS, scale=KEY_DIM**-0.5, gate_domain="linear",
    )  # fmt: skip
    core = (core[0] if isinstance(core, tuple) else core).float().reshape(t, h, VALUE_DIM)
    hs = core * F.silu(z).reshape(t, h, VALUE_DIM)
    hs = hs * torch.rsqrt(hs.square().mean(-1, keepdim=True) + 1e-5)
    return hs.reshape(t, h * VALUE_DIM) * norm_weight.float()


_function = []


def stateless_function():
    """The autograd function of a stateless call: the kernels' forward, and gradients taken through :func:`torch_block`."""
    if not _function:
        import torch

        class StatelessGdpBlock(torch.autograd.Function):
            @staticmethod
            def forward(ctx, out, x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight, heads, device_index, saved):
                ctx.save_for_backward(x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight)
                ctx.heads = heads
                ctx.mark_dirty(out)  # the first input: a view's history is rebased through it
                read = [t.detach() for t in (x, cu_seqlens, conv_weight, a_log, dt_bias, norm_weight)]
                _phase.at = None
                try:
                    stateless_call(*read, out, heads, device_index, *saved)
                except BaseException:
                    if _wrote():
                        _bump_each((out, *saved))
                    raise
                _bump_each(saved)  # in front of the saved inputs' versions: a field may share its counter with one
                return out

            @staticmethod
            def backward(ctx, d_out):
                if torch.is_grad_enabled():  # create_graph: the gradients would carry no graph of their own
                    raise NotImplementedError(f"{NAME}: the backward of a stateless call is differentiable once; create_graph=True is not served")
                x, cu_seqlens, *weights = ctx.saved_tensors
                with torch.enable_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                    leaves = [t.detach().requires_grad_(True) for t in (x, *weights)]
                    model = torch_block(leaves[0], cu_seqlens, *leaves[1:], ctx.heads)
                    wanted = [i for i, slot in enumerate((1, 3, 4, 5, 6)) if ctx.needs_input_grad[slot]]
                    grads = torch.autograd.grad(model, [leaves[i] for i in wanted], d_out.float(), allow_unused=True)
                found = dict(zip(wanted, grads))
                cast = [None if found.get(i) is None else found[i].to(t.dtype).reshape(t.shape) for i, t in enumerate((x, *weights))]
                return None, cast[0], None, cast[1], cast[2], cast[3], cast[4], None, None, None

        _function.append(StatelessGdpBlock)
    return _function[0]


class GdpBlockFused:
    """The fused GDP block of one rank's ``heads`` heads: built once, called for every prefill and decode of every
    layer (all tensors are call arguments).  ``batch_invariant`` and ``call_invariant`` state what every call
    guarantees and accept ``True`` only; they are also readable as attributes.  The device is resolved to a concrete
    CUDA ordinal at construction and every operand of every call must live on it.  An entry built for a non-CUDA
    device (host tests) runs every decline."""

    def __init__(self, device, heads: int, *, batch_invariant: bool = True, call_invariant: bool = True):
        for name, value in (("batch_invariant", batch_invariant), ("call_invariant", call_invariant)):
            if value is not True:
                raise NotImplementedError(f"{NAME} has no other mode: {name} must be True, got {value!r}")
        import torch

        self.device = resolve_device(device)
        self._is_neg = torch.Tensor.is_neg
        self._bump = torch.autograd.graph.increment_version
        self.device_index: int = self.device.index if self.device.type == "cuda" else -1
        self.heads: int = validate_heads(heads)
        self.batch_invariant = True
        self.call_invariant = True
        self.conv_channels = conv_channels(self.heads)
        self._rows_of = None  # the sequences of a span call as slot indices, made by the first span call
        self.row_channels = row_channels(self.heads)
        self.out_channels = out_channels(self.heads)

    @staticmethod
    def conv_state_rows(num_spec_tokens: int = 0) -> int:
        """Rows per slot of a ``conv_state`` that serves window calls of up to ``num_spec_tokens`` drafts (0 to 20): three
        more.  With 0 the slots serve prefill and decode only."""
        return conv_state_rows(num_spec_tokens)

    def _stateless_out(self, x):
        """The ``out`` a stateless call allocates for ``x``."""
        import torch

        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{NAME}: x must be a torch.Tensor, got {type(x).__name__}")
        if x.dim() != 2:
            raise ValueError(f"{NAME}: x must be [tokens, {self.row_channels}]; got {tuple(x.shape)}")
        return torch.empty(x.shape[0], self.out_channels, dtype=torch.bfloat16, device=x.device)

    def saved_shapes(self, tokens: int) -> dict:
        """``{field: (shape, dtype)}`` of the :class:`GdpBlockSaved` buffers a stateless call of ``tokens`` rows writes."""
        return saved_shapes(self.heads, int(tokens))

    def _saved_rows(self, saved, operands) -> tuple:
        return check_saved(self.heads, saved, operands[:6], operands[11], self.device)

    def _saved_fields(self, saved, operands) -> tuple:
        """The record's buffers; the full checks when the entry has no launcher or a flag its signature does not hold is set."""
        import torch

        if type(saved) is GdpBlockSaved and self.device_index >= 0:
            rows = (saved.q, saved.k, saved.v, saved.gate, saved.beta, saved.core)
            try:
                flagged = any(map(self._is_neg, rows)) or (torch.is_grad_enabled() and any(t.requires_grad for t in rows))
            except (TypeError, AttributeError):
                flagged = True  # a field that is no tensor
            if not flagged:
                return rows
        check_binding(self.heads, *operands, device=self.device)
        return self._saved_rows(saved, operands)

    def _span_operands(
        self, x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out, saved, open_piece
    ):
        """The checks of a span call in front of the launcher; returns its operands, carry, ``out``, saved rows and sequences."""
        if open_chunk is not None or state_indices is not None:
            raise TypeError(f"{NAME}: a span call (open_piece) takes {', '.join(SPAN_NAMES)} and neither open_chunk nor state_indices")
        if out is None:
            out = self._stateless_out(x)
        carried = (state, conv_state, positions, open_piece)
        operands = (x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight)
        _refuse_out_grad(out)
        rows = ()
        if saved is not None:
            check_span_binding(self.heads, *operands, *carried, out, device=self.device)
            rows = self._saved_rows(saved, (*operands, None, None, None, None, None, out))
        tokens, seqs = check_span_binding(self.heads, *operands, *carried, out, device=self.device, saved=rows)
        if self.device_index < 0:
            check_support(self.heads, *operands, None, None, None, None, None, out, device=self.device)
            raise NotImplementedError(f"{NAME} serves CUDA tensors only; the entry was built for {self.device}")
        if seqs > MAX_SPAN_SEQUENCES:
            raise ValueError(f"{NAME}: a span call serves 1 to {MAX_SPAN_SEQUENCES} sequences, got {seqs}")
        return operands, carried, out, rows, seqs

    def _span(self, *call):
        """A span call: its checks in front of the launcher, the launched call, and the version bumps of what it wrote."""
        import torch

        operands, carried, out, rows, seqs = self._span_operands(*call)
        if torch.cuda.is_current_stream_capturing():  # a table of the capture's own: the graph fills it on every replay
            rows_of = torch.arange(seqs, dtype=torch.int32, device=self.device)
        else:
            if self._rows_of is None:  # filled once and waited for, so no later call reads it across streams unfilled
                table = torch.arange(MAX_SPAN_SEQUENCES, dtype=torch.int32, device=self.device)
                torch.cuda.synchronize(self.device)
                self._rows_of = table
            rows_of = self._rows_of[:seqs]
        written = (out, carried[0], carried[1], carried[3], *rows)
        _phase.at = None
        try:
            with device_context(self.device_index):
                span_call(*operands, *carried, rows_of, out, self.heads, self.device_index, *rows)
        except BaseException:
            if _wrote():
                _bump_each(written)
            raise
        _bump_each(written)
        return out

    def compile(
        self,
        x,
        cu_seqlens,
        conv_weight,
        A_log,
        dt_bias,
        norm_weight,
        *,
        state=None,
        open_chunk=None,
        conv_state=None,
        state_indices=None,
        positions=None,
        out=None,
        saved=None,
        num_accepted_tokens=None,
        open_piece=None,
    ) -> None:
        """Validate (the typed declines of the call these operands describe, on every call), gate the DSL and build what
        that call builds: the block's two launches, the recurrence's plan for the call's shape and the launches that
        plan runs.  Launches nothing and writes no operand, so the same call behind it compiles nothing.  The operands
        select the call as they do for a call: a stateless call, a call on slots, a window call (``num_accepted_tokens``)
        or a span call (``open_piece``); no value of an operand is read (only its metadata and address), and the scratch
        rows of a call of that size are allocated and dropped.  A later call of another shape builds its plan, and one
        whose shape takes another path of the recurrence (one token per sequence, a window call, slot rows of the long
        size, a stateless call past 8192 rows, a window call of many tokens, another sequence count at few heads)
        compiles that path's launch, on its first call: compile once per kind and size class of call a server makes.
        Not seen here: the two refusals torch raises while a stateless call records its graph (an ``out`` view or an
        inference operand autograd cannot take), the backward of such a call, the table the first span call makes,
        and another thread's cuDNN handle."""
        import torch

        from cudnn import cpp_launcher

        heads, index = self.heads, self.device_index
        if open_piece is not None:
            if num_accepted_tokens is not None:
                raise TypeError(f"{NAME}: num_accepted_tokens are the counts of a window call on slots; a span call (open_piece) takes none")
            operands, carried, out, rows, seqs = self._span_operands(
                x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out, saved, open_piece
            )
            rows_of = torch.empty(seqs, dtype=torch.int32, device=self.device)  # nothing launches, so the table is not read
            call = lambda: span_call(*operands, *carried, rows_of, out, heads, index, *rows)  # noqa: E731
            checked = (*operands, None, None, None, None, None, out)
            counts = None
        elif state is not None:  # a call on slots
            checked = (x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out)
            if saved is not None:
                raise NotImplementedError(f"{NAME}: saved is written by a stateless call only; a call on slots keeps no intermediate rows")
            counts = num_accepted_tokens
            _refuse_grad(checked)
            given = () if counts is None else (counts,)
            call = lambda: block_call(*checked, heads, index, *given)  # noqa: E731
        else:
            if out is None:
                out = self._stateless_out(x)
            checked = (x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out)
            counts = num_accepted_tokens
            if any(operand is not None for operand in checked[7:11]) or counts is not None:
                check_binding(heads, *checked, device=self.device, num_accepted_tokens=counts)  # declined by name, as by the call
            _refuse_lazy_negative((name, t) for name, t in zip(OPERAND_NAMES, checked) if isinstance(t, torch.Tensor))
            differentiated = torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in checked[:6])
            _refuse_out_grad(out)
            rows = () if saved is None else self._saved_fields(saved, checked)
            if differentiated and index >= 0:
                check_binding(heads, *checked, device=self.device)
                if out.is_inference() and not torch.is_inference_mode_enabled():
                    raise NotImplementedError(f"{NAME}: out is an inference tensor, which a call that records a graph cannot write outside inference mode")
            call = lambda: stateless_call(*(t.detach() for t in checked[:6]), out, heads, index, *rows)  # noqa: E731
        check_support(heads, *checked, device=self.device, num_accepted_tokens=counts)
        msg = _dsl_error(torch.cuda.get_device_capability(self.device))
        if msg is not None:
            raise NotImplementedError(msg)
        _phase.at = None
        try:
            with device_context(index), torch.no_grad(), cpp_launcher._building():
                call()
        finally:
            _phase.at = None

    def __call__(
        self,
        x,
        cu_seqlens,
        conv_weight,
        A_log,
        dt_bias,
        norm_weight,
        *,
        state=None,
        open_chunk=None,
        conv_state=None,
        state_indices=None,
        positions=None,
        out=None,
        saved=None,
        num_accepted_tokens=None,
        open_piece=None,
    ):
        """Run the block over the call's rows and return ``out``.  A call in which every sequence holds one token is a
        decode step, any other a prefill; both give a token the same bytes.  ``state``, ``open_chunk`` and
        ``conv_state`` rows of the named slots are updated in place.  Without the five slot operands the call is
        stateless: every sequence is whole and starts from a zero state, nothing is kept, and a token's bytes are those
        of the calls on slots.  ``saved`` (a stateless call only) is a caller-owned :class:`GdpBlockSaved` whose buffers
        the same kernels write in place of their own: the call's intermediate rows, for a backward the caller runs.
        ``num_accepted_tokens`` (a call on slots only; int32 ``[sequences]``) makes the call a window call: each sequence
        starts that many tokens behind the first token of its slot's last window call (one behind the last token of any
        other call), and what the slot held behind that position is dropped.
        With ``open_piece`` (fp32 ``[sequences, heads, 256, 128]``) the call is a span call: sequence ``i`` is a run of
        a longer sequence's tokens from token ``positions[i]``, a multiple of 64, and row ``i`` of ``state`` (fp32
        ``[sequences, heads, 64, 128]``), of ``conv_state`` (``[sequences, 3, conv_channels]``) and of ``open_piece`` is
        what the span in front of it left; the three rows are updated in place for the span behind it (the state at
        the span's last 64-token boundary, the last three input rows, the open piece of a sequence past token 8192).
        At position 0 the rows are not read.  Spans cut at multiples of 64 and run in order return the bytes of the
        stateless call over the whole sequences.  It takes ``saved`` as the stateless call does and is forward only."""
        if open_piece is not None:
            if num_accepted_tokens is not None:
                raise TypeError(f"{NAME}: num_accepted_tokens are the counts of a window call on slots; a span call (open_piece) takes none")
            return self._span(
                x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out, saved, open_piece
            )
        if state is not None:  # a call on slots
            operands = (x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out)
            if saved is not None:
                raise NotImplementedError(f"{NAME}: saved is written by a stateless call only; a call on slots keeps no intermediate rows")
            counts = () if num_accepted_tokens is None else (num_accepted_tokens,)
            _refuse_grad(operands)  # here as well: a signature's later calls skip the checks of block_call
            try:  # and the lazy negative bit, which the signature does not hold
                lazy = any(map(self._is_neg, operands + counts))
            except TypeError:
                lazy = False  # an operand that is not a tensor: block_call declines it by name
            if lazy:
                check_binding(self.heads, *operands, device=self.device, num_accepted_tokens=num_accepted_tokens)
            if self.device_index < 0:  # the typed declines without the launcher, which needs a CUDA device for its key
                check_support(self.heads, *operands, device=self.device, num_accepted_tokens=num_accepted_tokens)
                raise NotImplementedError(f"{NAME} serves CUDA tensors only; the entry was built for {self.device}")
            written = (out, state, open_chunk, conv_state)
            _phase.at = None
            try:
                with device_context(self.device_index):
                    block_call(*operands, self.heads, self.device_index, *counts)
            except BaseException:
                if _wrote():  # a call its checks declined wrote nothing: graphs that saved these buffers stay valid
                    _bump_each(written)
                raise
            try:  # a graph that saved a written buffer's earlier bytes sees the write, also when the launcher replays the call
                self._bump(written)
            except (RuntimeError, TypeError):  # a torch that takes one tensor, or an inference tensor
                _bump_each(written)
            return out
        import torch

        if out is None:
            out = self._stateless_out(x)
        operands = (x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, state, open_chunk, conv_state, state_indices, positions, out)
        if any(operand is not None for operand in operands[7:11]) or num_accepted_tokens is not None:
            # some slot operands without the others, or the counts of a window call without slots: declined by name
            check_binding(self.heads, *operands, device=self.device, num_accepted_tokens=num_accepted_tokens)
        _refuse_lazy_negative((name, t) for name, t in zip(OPERAND_NAMES, operands) if isinstance(t, torch.Tensor))
        differentiated = torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in operands[:6])
        _refuse_out_grad(out)
        rows = ()
        if saved is not None:
            rows = self._saved_fields(saved, operands)
        if self.device_index < 0:
            check_support(self.heads, *operands, device=self.device)
            raise NotImplementedError(f"{NAME} serves CUDA tensors only; the entry was built for {self.device}")
        with device_context(self.device_index):
            if differentiated:
                check_binding(self.heads, *operands, device=self.device)  # in front of the graph: a declined call records nothing
                if out.is_inference() and not torch.is_inference_mode_enabled():
                    raise NotImplementedError(f"{NAME}: out is an inference tensor, which a call that records a graph cannot write outside inference mode")
                try:
                    return stateless_function().apply(out, *operands[:6], self.heads, self.device_index, rows)
                except NotImplementedError:
                    raise
                except RuntimeError as error:
                    if "view" not in str(error) or "inplace" not in str(error).lower():  # torch's refusals to rebase a view
                        raise
                    raise NotImplementedError(
                        f"{NAME}: out is a view autograd cannot write through (made under no_grad, or by split, chunk or unbind); "
                        f"its rows may hold the call's output. Pass a tensor that owns its rows, or leave out to the call"
                    ) from error
            _phase.at = None
            try:
                stateless_call(*operands[:6], out, self.heads, self.device_index, *rows)
            except BaseException:
                if _wrote():
                    _bump_each((out, *rows))
                raise
            _bump_each((out, *rows))  # a graph that saved a written buffer's earlier rows sees the write
            return out
