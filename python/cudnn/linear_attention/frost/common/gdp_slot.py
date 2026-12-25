# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layout of one row of the ``open_chunk`` buffer of ``gated_delta_product(..., call_invariant=True)``: the caller-owned
half of a sequence's slot.  Importable without a tensor framework and without the CuTe DSL.

Under ``call_invariant`` a token's bytes do not depend on the call around it when the call starts at a 64-token block
boundary of the sequence.  A slot therefore keeps the fp32 state at the sequence's last block boundary (the caller's state
pool row) and, in one row of the uint8 ``open_chunk`` buffer, the inputs of the tokens behind that boundary (at most 63)
and what a one-token call needs of the open 64-row chunk.  A call of several tokens replays the open tokens together with
its own from the boundary state; a call of one token per sequence continues the open chunk (``kernel/gdp_step_f16.py``).
A window call (``num_accepted_tokens``) starts ``num_accepted_tokens`` tokens behind the row's window word and drops
the tokens the slot holds behind that position (:func:`window_limit` bounds the drafts that stay droppable); a sequence
it brings no token keeps its slot as it is (at position 0 it restarts).

One row, for ``HK`` key heads, ``HV`` value heads and ``HO = max(H, HV)`` output heads (:func:`slot_tables`)::

    int64 position   tokens the slot holds (a negative value: the slot is invalid)
    int64 format     layout version, head counts and dtypes of the rows below, whether the step regions are kept
    k     [64, 3, HK, 128]  io dtype
    v     [64, 3, HV, 64]   io dtype
    beta  [64, 3, HO]       4 bytes per value reserved; the call's beta dtype
    g     [64, HO]          4 bytes per value reserved; the call's g dtype
    step  [HO, STEP_BYTES]  per head, the open chunk of the one-token step (``STEP_*`` offsets)
    int64 window     the first token of the slot's last window call: the next window call starts behind it by the
                     count of tokens it keeps
    int64 held       the count that call left the slot at; the window word counts while the slot still holds it (a
                     call without counts that brings tokens moves the slot on, and then a window call starts at the
                     count the slot holds, with a count of 1).  A call without counts that brings tokens to
                     position 0 writes the window word invalid, so the count it reaches cannot revive the pair
    48 bytes reserved (the tables in front keep the offsets and the row its alignment of layout version 2)
    long  [HO, LONG_BYTES]  per head, the open piece of a sequence past its first piece (``LONG_*`` offsets); a row of
                            the long size only

Token ``t`` of the open block is row ``t`` of each table.  A head's step region::

    int64 position   tokens this head's region holds (the header's count once a call is done)
    int64 claim      the sequence of the last one-token call that took the head (shows a second sequence on the slot)
    log   [64]       fp32 log2 gate of each open token
    beta  [192]      fp32 beta of each open row
    state_bf [16, 64, 8]  io dtype, the state at the start of the open chunk, rounded, by blocks of 8 columns
    state    [16, 64, 8]  fp32, the state at the start of the open chunk when that is not the block's (the pool row holds it)
    factor   [64, 64]   io dtype, the chunk factor's rows
    y        [64, 64]   io dtype
    u_bf     [64, 64]   io dtype

With ``o`` open tokens the open chunk is ``3 o // 64`` and holds ``3 o % 64`` rows.  Live are the tables' rows of the open
tokens, ``state_bf``, ``state`` behind the block's first chunk and the open chunk's rows of ``factor``, ``y`` and ``u_bf``;
what lies behind them is not specified and never read (:func:`live_bytes`).  The live bytes are those one call over the
sequence leaves, however it was cut into calls; the window word is not among them.

A row comes in two sizes (:func:`slot_tables`), and the size a call's buffer has says which the call serves.  A row
without the long region holds a sequence of up to ``LONG_FROM`` tokens.  A sequence past them is cut at the boundaries
of the anchored schedule (``common/piece_chain.py``), and the state behind a boundary is ``x @ m + h`` of the piece in
front of it: a row of the long size keeps that piece.  A head's long region, all fp32, holds the open piece at the
slot's last block boundary ``P``, live once ``P >= LONG_FROM``::

    x  [64, 128]   the state at the start of the open piece
    h  [64, 128]   the piece's state summary up to ``P`` (the recurrence from zero)
    m  [128, 128]  the piece's transition up to ``P`` (the recurrence without values from the identity)

On a boundary ``x`` is the pool row, ``h`` zero and ``m`` the identity.  A window call runs on rows without the long
region only (:func:`slot_operand_refusal`).
"""

import threading
from typing import NamedTuple

BLOCK_TOKENS = 64
STEPS, KEY_DIM, VALUE_DIM = 3, 128, 64
HEADER_BYTES = 16
TAIL_BYTES = 64  # the window and held words and reserved bytes behind the step regions
IO_BYTES = 2
GATE_BYTES = 4
INVALID_POSITION = -1
MAX_SEQUENCES = 4096  # sequences of one slot call
WINDOW_STEP_TOKENS = 8  # a window call of at most this many tokens per sequence, on average, steps them; a longer one replays
DTYPE_CODES = {"bfloat16": 1, "float16": 2, "float32": 3}
FORMAT_VERSION = 3
FORMAT_VERSION_LONG = 4  # a row with the long region
FORMAT_STEP = 1 << 52  # set by a plan that keeps the step regions
CHUNK_ROWS = 64
STEP_POSITION = 0
STEP_CLAIM = 8
STEP_LOG = 16
STEP_BETA = STEP_LOG + BLOCK_TOKENS * 4
STEP_STATE_BF = STEP_BETA + BLOCK_TOKENS * STEPS * 4
STEP_STATE = STEP_STATE_BF + VALUE_DIM * KEY_DIM * IO_BYTES
STEP_FACTOR = STEP_STATE + VALUE_DIM * KEY_DIM * 4
STEP_Y = STEP_FACTOR + CHUNK_ROWS * CHUNK_ROWS * IO_BYTES
STEP_U_BF = STEP_Y + CHUNK_ROWS * VALUE_DIM * IO_BYTES
STEP_BYTES = STEP_U_BF + CHUNK_ROWS * VALUE_DIM * IO_BYTES
LONG_X = 0
LONG_H = LONG_X + VALUE_DIM * KEY_DIM * 4
LONG_M = LONG_H + VALUE_DIM * KEY_DIM * 4
LONG_BYTES = LONG_M + KEY_DIM * KEY_DIM * 4
LONG_FROM = 8192  # the anchored schedule's first boundary (piece_chain.ANCHOR_HI): the long region is live from there
MAX_TOKENS = (1 << 31) - 8192  # tokens a sequence over a slot holds: positions are int32 in the piece table


def block_start_rows(total_tokens: int, num_sequences: int) -> int:
    """Block starts a call of ``total_tokens`` tokens in ``num_sequences`` sequences can hold, however the tokens are
    split (a sequence of ``L`` tokens has ``ceil(L / 64)``): the rows of a ``train_states`` buffer."""
    return max(1, min(total_tokens, (total_tokens + (BLOCK_TOKENS - 1) * num_sequences) // BLOCK_TOKENS))


class SlotTables(NamedTuple):
    """Byte offsets of the tables in a row, and the row's size."""

    k: int
    v: int
    beta: int
    g: int
    step: int
    window: int
    long: int
    size: int


def slot_tables(heads_k: int, heads_v: int, heads_o: int, long: bool = False) -> SlotTables:
    """The row's table offsets; ``long``: the row of the long size, with the heads' long regions at ``.long``."""
    k = HEADER_BYTES
    v = k + BLOCK_TOKENS * STEPS * heads_k * KEY_DIM * IO_BYTES
    beta = v + BLOCK_TOKENS * STEPS * heads_v * VALUE_DIM * IO_BYTES
    g = beta + BLOCK_TOKENS * STEPS * heads_o * GATE_BYTES
    step = g + BLOCK_TOKENS * heads_o * GATE_BYTES
    window = step + heads_o * STEP_BYTES
    behind = window + TAIL_BYTES
    return SlotTables(k, v, beta, g, step, window, behind, behind + (heads_o * LONG_BYTES if long else 0))


MAX_ROW_PITCH = 1 << 33  # the long region is addressed in fp32 words of 31 bits


def row_pitch_served(pitch: int, size: int) -> bool:
    """Whether rows of ``size`` bytes may lie ``pitch`` bytes apart: 16-byte aligned, not overlapping, and near enough
    for the kernels' row strides."""
    return pitch % 16 == 0 and size <= pitch < MAX_ROW_PITCH


WINDOW_LONG_ROWS = (
    "num_accepted_tokens (a window call) is served on open_chunk rows without the long region, inside a sequence's first "
    f"{LONG_FROM} tokens; rows of the long_sequences size take calls without it"
)


def slot_operand_refusal(ports, sequences: int, heads_k: int, heads_v: int, heads_o: int):
    """Why the declared slot operands are not a slot call's of ``sequences`` sequences, or ``None``.  ``ports`` maps a
    port to its ``(dtype name, dims)``: the kernels index ``positions`` and ``num_accepted_tokens`` by sequence and write
    a row of ``open_chunk`` through its last byte for every row of the state pool, which is fp32.  The row has one of
    the two sizes of :func:`slot_tables`; a window call takes the one without the long region."""
    size, long_size = slot_tables(heads_k, heads_v, heads_o).size, slot_tables(heads_k, heads_v, heads_o, True).size
    pool = ports.get("initial_state")
    if pool is None or pool[0] != "FLOAT":
        return f"open_chunk requires an fp32 state pool (initial_state), got {pool[0] if pool else 'none'}"
    pool_rows = pool[1][0] if pool is not None and pool[1] else 0
    dtype, dims = ports.get("open_chunk", (None, ()))
    if dtype != "UINT8" or tuple(dims) not in ((pool_rows, size), (pool_rows, long_size)) or pool_rows < 1:
        return (
            f"open_chunk must be uint8 [N_pool, open_chunk_size] = [{pool_rows}, {size}] (one row per state pool row; "
            f"{long_size} with long_sequences), got {dtype} {list(dims)}"
        )
    if "num_accepted_tokens" in ports and dims[1] == long_size:
        return WINDOW_LONG_ROWS
    for port, wants in (("positions", ("INT32", "INT64")), ("state_indices", ("INT32", "INT64")), ("num_accepted_tokens", ("INT32",))):
        if port not in ports:
            continue
        dtype, dims = ports[port]
        if dtype not in wants or tuple(dims) != (sequences,):
            return f"{port} must be {' or '.join(w.lower() for w in wants)} [N] = [{sequences}] (one per sequence of cu_seqlens), got {dtype} {list(dims)}"
    return None


IO_KINDS = ("BFLOAT16", "HALF")
GATE_KINDS = ("FLOAT", "BFLOAT16", "HALF")
OFFSET_KINDS = ("INT32", "INT64")
STATE_KINDS = GATE_KINDS + ("FP8_E4M3", "FP8_E5M2")
OPEN_PIECE_ROWS = LONG_BYTES // (4 * KEY_DIM)  # rows of K fp32 values per head in an open_piece row: x, h and m of the long region


UNTYPED = (None, "NOT_SET")  # an output the graph gives no element type


def forward_operand_refusal(ports, steps: int, checkpoint: int = 0, after_block: bool = False):
    """Why the operands of a GDP forward are not one call's, or ``None``: ``(error class, text)``.  ``ports`` maps a
    port to its ``(dtype name, dims)``, as a graph declares them (inputs and outputs) or as the tensors of a call have
    them.  The kernels take the tokens ``T``, the heads ``H`` and the key width ``K`` from q, the value heads ``HV``
    and the value width ``V`` from v, ``HO = max(H, HV)``, the rows ``T * steps`` and the sequences ``N`` from
    ``cu_seqlens``, and index every other operand by those counts, so each is held to its whole shape, rank and every
    extent: k and v in q's dtype, k ``[rows, HK, K]`` and v ``[rows, HV, V]`` (or token-major, ``[T, steps, ...]``);
    ``g`` ``[T, HO]``; beta ``[rows, HO]`` (or ``[T, steps, HO]``); ``a_log`` and ``dt_bias`` ``[HO]``; a state
    ``[N, HO, V, K]``; the per-sequence operands ``[N]``; ``open_piece`` ``[N, HO, OPEN_PIECE_ROWS, K]``; the slot rows
    as :func:`slot_operand_refusal` holds them; the summaries of the preceding ranks ``[P, HO, V, K]`` and
    ``[P, HO, K, K]``; ``O`` ``[T, HO, V]``; ``final_state`` ``[N, HO, V, K]``;
    ``composed_initial_state`` ``[1, HO, V, K]``.  Three operands may hold more rows than the call addresses: a pool
    with ``state_indices`` (the rule bounds the declaration and the indices are held on the device as before;
    ``final_state`` is then the pool, of the pool's rows), ``train_states`` (:func:`block_start_rows` or more: a row
    per block start is written) and ``state_checkpoints`` (the rows of ``checkpoint`` sub-tokens, one more per sequence without
    ``after_block``, or more).  An output states its dims (``graph.gdp`` infers them); its element type is not read
    here (a graph context may fill it in) except a ``final_state`` beside an ``initial_state``, which has the seed's;
    offsets for no sequence go with no token.  Any other extent or element type is not the call's."""
    kind, dims = ports["q"]
    if len(dims) != 3 or kind not in IO_KINDS:
        return (TypeError if len(dims) == 3 else ValueError), f"q must be bfloat16 or float16 [tokens, H, K], got {kind} {list(dims)}"
    tokens, heads, width = dims
    rows = tokens * steps
    for name in ("k", "v"):
        other, shape = ports[name]
        if other != kind:
            return TypeError, f"{name} must have q's dtype ({kind}), got {other}"
        if not ((len(shape) == 3 and shape[0] == rows) or (len(shape) == 4 and shape[0] == tokens and shape[1] == steps)):
            return ValueError, f"{name} must carry {rows} rows (q rows * num_householder) of [heads, values], or be token-major, got {list(shape)}"
    key, value = ports["k"][1], ports["v"][1]
    if key[-1] != width:
        return ValueError, f"k must hold q's {width} values per row, got {list(key)}"
    heads_v, values = value[-2], value[-1]
    out = max(heads, heads_v)
    if key[-2] not in (heads, heads_v) or min(heads, heads_v) < 1 or out % min(heads, heads_v):
        return ValueError, f"k must have q's {heads} heads or v's {heads_v}, one count a multiple of the other, got {list(key)}"
    other, shape = ports["g"]
    if other not in GATE_KINDS or tuple(shape) != (tokens, out):
        return ValueError, f"g must be [{tokens}, {out}] (q rows, max(H, HV)) in fp32, bf16 or fp16, got {other} {list(shape)}"
    other, shape = ports["beta"]
    if other not in ("FLOAT", kind) or tuple(shape) not in ((rows, out), (tokens, steps, out)):
        return ValueError, f"beta must hold {out} values per row (max(H, HV)) of {rows} rows in fp32 or q's dtype, got {other} {list(shape)}"
    other, shape = ports["cu_seqlens"]
    if other not in OFFSET_KINDS or len(shape) != 1 or shape[0] < 1 or (shape[0] == 1 and tokens):
        return ValueError, f"cu_seqlens must be [N + 1] offsets in int32 or int64 (a sequence or more for {tokens} tokens), got {other} {list(shape)}"
    sequences = shape[0] - 1
    for name in ("a_log", "dt_bias"):
        if name in ports:
            other, shape = ports[name]
            if other not in GATE_KINDS or tuple(shape) != (out,):
                return ValueError, f"{name} must be [{out}] (one value per head, max(H, HV)) in fp32, bf16 or fp16, got {other} {list(shape)}"
    state = (out, values, width)
    pooled = "state_indices" in ports
    if pooled and "initial_state" not in ports:
        return ValueError, "state_indices names rows of an initial_state pool, and the graph declares none"
    blocks = block_start_rows(tokens, sequences)
    for name, kinds, counted, least in (("initial_state", STATE_KINDS, not pooled, min(sequences, 1)), ("train_states", ("FLOAT",), False, blocks)):
        if name in ports:
            other, shape = ports[name]
            formed = other in kinds and len(shape) == 4 and tuple(shape[1:]) == state
            if formed and name == "train_states" and shape[0] < least:
                return ValueError, (
                    f"train_states must be [rows, {out}, {values}, {width}] with rows >= {least}, the block starts of {tokens} tokens in {sequences} "
                    f"sequences; got {list(shape)}"
                )
            if not formed or (shape[0] != sequences if counted else shape[0] < least):
                first = f"{sequences}" if counted else "rows"
                per = ", one per sequence" if counted else f", {least} or more" if formed else ""
                # the two widths disagree and nothing else: v is named beside the state
                rows_fit = not counted or shape[0] == sequences
                only_v = other in kinds and len(shape) == 4 and (shape[1], shape[3]) == (out, width) and shape[2] != values and rows_fit
                lead = f"v holds {values} values per row and the rows of {name} hold {shape[2]}: " if only_v else ""
                return ValueError, f"{lead}{name} must be [{first}, {out}, {values}, {width}] (rows of [HO, V, K]{per}), got {other} {list(shape)}"
    slot = ("positions", "state_indices", "num_accepted_tokens")
    for name, kinds in zip(slot, (OFFSET_KINDS, OFFSET_KINDS, ("INT32",))):
        if name in ports:
            other, shape = ports[name]
            if other not in kinds or tuple(shape) != (sequences,):
                wants = " or ".join(k.lower() for k in kinds)
                return ValueError, f"{name} must be {wants} [N] = [{sequences}] (one per sequence of cu_seqlens), got {other} {list(shape)}"
    if "open_piece" in ports:
        other, shape = ports["open_piece"]
        if other != "FLOAT" or tuple(shape) != (sequences, out, OPEN_PIECE_ROWS, width):
            return ValueError, f"open_piece must be fp32 [{sequences}, {out}, {OPEN_PIECE_ROWS}, {width}] (one row per sequence), got {other} {list(shape)}"
    if "open_chunk" in ports:
        rows = {name: ports[name] for name in ("open_chunk", "initial_state", *slot) if name in ports}
        refusal = slot_operand_refusal(rows, sequences, key[-2], heads_v, out)
        if refusal:
            return ValueError, refusal
    ranks = None
    for name, row in (("preceding_state_update", state), ("preceding_transition", (out, width, width))):
        if name in ports:
            other, shape = ports[name]
            if other != "FLOAT" or len(shape) != 4 or tuple(shape[1:]) != row or shape[0] < 1 or ranks not in (None, shape[0]):
                wants = ", ".join(str(d) for d in row)
                return ValueError, f"{name} must be fp32 [P, {wants}] (a row per preceding rank, P on both summaries), got {other} {list(shape)}"
            ranks = shape[0]
    seed = ports["initial_state"] if "initial_state" in ports else None
    held = seed[1][0] if pooled else sequences
    whose = "the rows of the initial_state pool, which it is written to" if pooled else "one row per sequence of cu_seqlens"
    outputs = (
        ("O", (tokens, out, values), "a row per token of q", (kind,)),
        ("final_state", (held, *state), whose, (seed[0],) if seed else STATE_KINDS),
        ("composed_initial_state", (1, *state), "the one row the preceding summaries fold into", ("FLOAT",)),
    )
    for name, shape, what, kinds in outputs:  # full rank and extents; a type only where node_ports reports one
        if name not in ports:
            continue
        other, dims = ports[name]
        if tuple(dims) != shape or other not in UNTYPED + kinds:
            wants = "" if other in UNTYPED + kinds else f" in {' or '.join(kinds)}"
            return ValueError, f"{name} must be {list(shape)} ({what}){wants}, got {other} {list(dims)}"
    if "state_checkpoints" in ports:
        dims = ports["state_checkpoints"][1]
        least = max(tokens * steps // checkpoint + (0 if after_block else sequences), 1) if checkpoint else 0
        if len(dims) != 4 or tuple(dims[1:]) != state or dims[0] < least:
            return ValueError, (
                f"state_checkpoints must be [rows, {out}, {values}, {width}] with rows >= {least}, the checkpoints of {tokens * steps} sub-tokens in "
                f"{sequences} sequences; got {list(dims)}"
            )
    return None


def node_ports(node):
    """A graph node's ``{port: (dtype name, dims)}``, inputs and outputs, as :func:`forward_operand_refusal` reads them."""
    ports = {name: (getattr(t.get_data_type(), "name", None), tuple(int(d) for d in t.dim or ())) for name, t in node.inputs.items() if t is not None}
    seeded = node.inputs.get("initial_state") is not None
    for name, t in node.outputs.items():  # an output's type may be the graph context's; a seeded final_state's is the seed's
        if t is not None:
            kind = getattr(t.get_data_type(), "name", None) if seeded and name == "final_state" else None
            ports[name] = (kind, tuple(int(d) for d in t.dim or ()))
    return ports


def node_refusal(node):
    """:func:`forward_operand_refusal` of the declarations of a GDP forward node."""
    params = node.params
    steps, checkpoint = int(params.get("num_householder", 1) or 1), int(params.get("checkpoint_every_n_tokens", 0) or 0)
    return forward_operand_refusal(node_ports(node), steps, checkpoint, bool(params.get("checkpoint_after_block", False)))


def pool_rows_nest(shape, steps, unit: int) -> bool:
    """Whether a state pool bound as its declared ``[N, HO, V, K]`` lies as the op requires: unit stride along K, a row
    stride of ``K`` or more, a head stride of ``V`` rows or more, a slot stride of ``HO`` heads or more, the three in
    multiples of ``unit`` elements.  An axis of one element is not held to its stride, which addresses nothing (a
    DLPack export may rewrite it); the axis outside it then spans the block inside."""
    if len(shape) != 4 or len(steps) != 4:
        return False
    slots, heads, rows, columns = shape
    if columns > 1 and steps[3] != 1:
        return False
    block = columns
    for extent, step in ((rows, steps[2]), (heads, steps[1]), (slots, steps[0])):
        if extent > 1:
            if step < block or step % unit:
                return False
            block = extent * step
    return True


DTYPE_BYTES = {"uint8": 1, "int8": 1, "bool": 1, "float16": 2, "bfloat16": 2, "int32": 4, "float32": 4, "int64": 8, "float64": 8}
SLOT_OVERRIDES = "a slot call takes each operand's extents from the buffer bound, so execute-time shape or stride overrides are not supported"
SLOT_WRITTEN = ("open_chunk", "initial_state", "O")
SPAN_OVERRIDES = SLOT_OVERRIDES.replace("a slot call", "a span call")
SPAN_WRITTEN = ("open_piece", "initial_state", "O")  # a span call's carry rows and its output


class SpanChecked(threading.local):
    """Set on a thread while the op executes a span call: the op held every operand to its declared element type and
    extents, ``check_span`` held the carry and the overlaps, and ``O`` is a buffer the op or the block allocated, so
    the plan skips :func:`slot_call_refusal`."""

    on = False


span_checked = SpanChecked()


def slot_overlap_refusal(written, read, kernels: str = "slot"):
    """Why a slot call cannot run on these buffers, or ``None``: the kernels write the slot rows, the state pool and
    the output while they read every other operand.  Entries are ``(port, (lo, hi))``.  ``kernels``: ``"span"`` for a
    span call, whose kernels write its two carry buffers and the output."""
    for i, (name, (lo, hi)) in enumerate(written):
        for other, (other_lo, other_hi) in written[i + 1 :] + read:
            if lo < other_hi and other_lo < hi:
                return f"{name} is written by the {kernels} kernels and must not share bytes with {other}"
    return None


def slot_call_refusal(facts, bindings, device: int, size: int, described=(), kernels: str = "slot"):
    """Why a slot call cannot run on the operands a variant pack holds, or ``None``.  ``bindings`` are the plan's
    ``(port, declared dims, declared dtype name)`` and ``facts`` each operand's ``(address, dtype name, (device type,
    device), elements the producer holds or -1, shape, strides)`` as the pack describes it for this call.  The kernels
    index every operand by its declared extents, so each must be CUDA storage of the plan's device that holds those
    extents in elements of the declared width (the pack reads such a buffer as the declared dtype, and leaves one that
    is smaller or of another shape with its own description, which is declined here); the slot rows of ``size`` bytes
    must be 16-byte aligned and lie as :func:`row_pitch_served` allows; the slot rows and the state pool must be the
    storage they declare where the producer states its size (a contiguous buffer that holds more is read as the
    declaration by the pack, at the declared row pitch: rows of the other size, or another row count, are declined
    here; a bare address states no size; ``described`` are the ports of the operands the pack read as
    their declaration from a view of another shape or axis order, which is declined too, also where the view's bytes
    lie as the declaration's do); the pool's slots, heads and rows must not overlap (the kernels follow its three outer
    strides, as the op requires them); and nothing may share bytes with what the kernels write.  ``kernels="span"``
    holds a span call's operands to the same rules, with ``open_piece`` and ``initial_state`` in the place of the slot
    rows and the pool (the plan itself takes both dense and 16-byte aligned, one row per sequence)."""
    span = kernels == "span"
    wrote = SPAN_WRITTEN if span else SLOT_WRITTEN
    rows, pool = wrote[0], wrote[1]
    written, read, here, unknown = [], [], (2, device), (-1, -1)
    for (port, dims, dtype), (address, bound, where, held, shape, steps) in zip(bindings, facts):
        if where != here and where != unknown:
            return f"{port} must be CUDA storage on cuda:{device}"
        if (dims and shape != dims) or (dtype is not None and bound != dtype):
            return f"{port} must be bound as {dtype or bound} {list(dims or shape)} (its declaration), got {bound or 'another dtype'} {list(shape)}"
        reach, backward = 1, False
        for extent, step in zip(shape, steps):
            reach += (extent - 1) * step
            backward |= step < 0
        if 0 in shape:
            reach = 0
        if backward or 0 <= held < reach:
            return f"{port} is bound with extents {list(shape)} and strides {list(steps)} that reach {reach} elements of storage that holds {held}"
        if port == rows or port == pool:
            if held > reach:  # more storage than declared would run at the declared pitch, across the caller's rows
                return f"{port} is bound to storage of {held} elements, and its declaration {list(shape)} with strides {list(steps)} reaches {reach}"
            if held >= 0 and port in described:  # a directly executed graph takes the declared view only
                return f"{port} is bound through a view of another shape or axis order than its declaration {list(shape)} with strides {list(steps)}"
            if port == "open_chunk" and (steps[1] != 1 or not row_pitch_served(steps[0], size) or address % 16):
                return (
                    f"open_chunk must be bound as [N_pool, open_chunk_size] = {list(shape)} rows of unit stride, 16-byte aligned, not "
                    f"overlapping and less than {MAX_ROW_PITCH} bytes apart, got strides {list(steps)} at address % 16 = {address % 16}"
                )
            if port == "initial_state" and len(steps) == 4 and not span:  # a span plan takes its rows dense (run_span)
                unit = 16 // DTYPE_BYTES.get(bound, 4)
                nested = steps[3] == 1 and steps[2] >= shape[3] and steps[1] >= shape[2] * steps[2] and steps[0] >= shape[1] * steps[1]
                # the op's rule; where it fails, the same rule without the strides of axes of one element
                if (not nested or steps[0] % unit or steps[1] % unit or steps[2] % unit) and not pool_rows_nest(shape, steps, unit):
                    return (
                        f"initial_state must be bound as {list(shape)} rows of unit stride in their last axis whose 16-byte aligned row, "
                        f"head and slot strides do not overlap, got strides {list(steps)}"
                    )
        if port != "final_state":  # the pool, bound a second time
            (written if port in wrote else read).append((port, (address, address + reach * DTYPE_BYTES.get(bound, 1))))
    written.sort(key=lambda entry: wrote.index(entry[0]))
    return slot_overlap_refusal(written, read, kernels)


def format_word(heads_k: int, heads_v: int, heads_o: int, io_dtype: str, g_dtype: str, beta_dtype: str, long: bool = False) -> int:
    """The header's format word for these head counts and dtype names; ``long``: of a row of the long size."""
    return (
        heads_k
        | heads_v << 12
        | heads_o << 24
        | DTYPE_CODES[io_dtype] << 36
        | DTYPE_CODES[g_dtype] << 40
        | DTYPE_CODES[beta_dtype] << 44
        | (FORMAT_VERSION_LONG if long else FORMAT_VERSION) << 48
    )


def word_halves(word: int):
    """``(low, high)`` int32 halves of a format word for a launch: ``high * 2**32 + low`` is the word, with ``low`` signed."""
    low, high = word & 0xFFFFFFFF, word >> 32
    return (low - (1 << 32), high + 1) if low >= 1 << 31 else (low, high)


def live_bytes(
    position: int, heads_k: int, heads_v: int, heads_o: int, step: bool = True, g_bytes: int = GATE_BYTES, beta_bytes: int = GATE_BYTES, long: bool = False
):
    """The ``(offset, length)`` byte ranges of a row that are live at ``position`` tokens; ``step``: the step regions too;
    ``long``: a row of the long size."""
    tables = slot_tables(heads_k, heads_v, heads_o, long)
    held = position % BLOCK_TOKENS
    rows = held * STEPS
    spans = [(0, HEADER_BYTES)]  # the window word behind the tables tells of the last call, not of the sequence
    spans.append((tables.k, rows * heads_k * KEY_DIM * IO_BYTES))
    spans.append((tables.v, rows * heads_v * VALUE_DIM * IO_BYTES))
    spans.append((tables.beta, rows * heads_o * beta_bytes))
    spans.append((tables.g, held * heads_o * g_bytes))
    if step:
        fill = rows % CHUNK_ROWS
        for head in range(heads_o):
            base = tables.step + head * STEP_BYTES
            spans.append((base + STEP_POSITION, 8))
            spans.append((base + STEP_LOG, held * 4))
            spans.append((base + STEP_BETA, rows * 4))
            spans.append((base + STEP_STATE_BF, (STEP_FACTOR if rows >= CHUNK_ROWS else STEP_STATE) - STEP_STATE_BF))
            for offset, width in ((STEP_FACTOR, CHUNK_ROWS * IO_BYTES), (STEP_Y, VALUE_DIM * IO_BYTES), (STEP_U_BF, VALUE_DIM * IO_BYTES)):
                spans.append((base + offset, fill * width))
    if long and position - held >= LONG_FROM:
        spans.append((tables.long, heads_o * LONG_BYTES))
    return [span for span in spans if span[1]]


def window_limit(position: int) -> int:
    """The most tokens a window call at ``position`` may hold for every token behind its first to stay droppable: none of
    them may close the sequence's 64-token block (the first token is committed and may)."""
    held = position % BLOCK_TOKENS
    return BLOCK_TOKENS if held == BLOCK_TOKENS - 1 else BLOCK_TOKENS - 1 - held
