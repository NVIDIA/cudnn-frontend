# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact piece chain for the chunked linear-attention kernels: the piece rule (``choose_pieces``), the piece table
(piece-wise ``cu_pieces`` and the piece work-item tables, built by ``kernel/*_chain_prologue_f16.py``) and the fp32 state
chain that seeds every piece with its exact incoming state.  When ``B * HO`` leaves SMs idle the batch is cut into one
wave of ``num_seqs * pieces`` slots that run as independent sequences, every slot spanning the same number of chunks so a
sequence fills slots in proportion to its length; their summaries ``H_j`` (state from a zero seed) and ``M_j``
(transition, stored domain ``M_buf = M^T``) are chained in fp32::

    X_{j+1} = X_j @ M_j + H_j                       (reverse=False, transpose=False)
    X_j     = X_{j+1} @ M_j^T + G_j                 (reverse=True, transpose=True, H plays G)
    X_j     = X_{j+1} @ M_j + G_j                   (reverse=True, transpose=False: M_j already stored transposed)

``reverse`` is the walk order and ``transpose`` the read pattern of ``M``; the intra-GPU backward sets both, the
context-parallel backward fold only ``reverse`` since the backward summary's transition is ``M_buf^T`` as stored.
``emit_states`` stores every slot's entry state into ``X``; a fold that only needs ``tail`` turns it off and binds no ``X``.
``emit_summary`` also composes the running product ``summary_m`` so ``tail = seed @ summary_m + tail_zero_seed``.
Layouts, fp32 unless stated: ``H``, ``X`` ``[capacity, HO, V, K]``; ``M`` ``[capacity, HO, K, K]``;
``seed`` / ``tail`` ``[num_seqs, HO, V, K]`` (fp32 or bf16); ``summary_m`` ``[num_seqs, HO, K, K]``.  Slots are flat in
sequence order: sequence ``b`` owns ``main_rows[b] // HO .. main_rows[b + 1] // HO``, its piece ``j`` being slot
``main_rows[b] // HO + j`` (the public summary chain without a piece table keeps the fixed grid ``b * pieces + j``).
Empty pieces carry ``H = 0``, ``M = I`` and fall through exactly.  Piece table workspace (``piece_table_layout``):
``main_rows`` / ``summary_rows`` int32 ``[num_seqs + 1]`` (row bases of each sequence in the main and summary work-item
tables, entry ``num_seqs`` the row count) and ``cu_pieces`` int32 ``[capacity + 1]`` in real tokens, the flat
slot starts followed by the batch end, each 16-byte aligned; the rows of a sequence's last filled piece carry
``final_dst`` and those of its first ``dstate_dst``, so the main kernels write ``final_state`` / ``d_initial_state`` in place.
Capacity defaults to ``num_seqs * pieces``; length-rule KDA plans use the tighter shape-only ``piece_capacity`` bound.
"""

import math
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass.cute.runtime import from_dlpack

from cudnn.frost.buffers import DeviceView
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fadd2, ffma2, fp32_to_fp16
from cudnn.frost.tile_dsl.tma import (
    cp_async_commit,
    cp_async_wait,
    ld_global,
    ld_global_v2,
    ld_global_v4,
    ld_shared_v2,
    ld_shared_v4,
    st_global,
    st_global_v2,
    st_global_v4,
    st_shared_v2,
    st_shared_v4,
)
from cudnn.frost.pdl import graph_pdl_default

from .thd import SEQ_PLAN_QO

USE_PDL = graph_pdl_default()

CHAIN_MIN_PIECES = 3
CHAIN_MIN_PIECES_REVERSE = 2
CHAIN_MAX_PIECES = 16
CHAIN_PIECE_TOKENS = 1024
LENGTH_RULE_PIECE_TOKENS = 8192
# the anchored schedule: piece boundaries at fixed token positions of a sequence
ANCHOR_LO = 2048
ANCHOR_HI = 8192
ANCHOR_SWITCH = 32768
TRAIN_MAX_TOKENS = ANCHOR_HI + ANCHOR_LO - 1  # a train_states sequence ends in front of the anchored schedule's second boundary
CHAIN_MIN_UNITS_PER_PIECE = 4
CHAIN_MIN_MEAN_TOKENS = 2048
DV_SPLIT_TILES = 2
# What a GDN forward chain costs against the plan it replaces, in units of the uncut prefill (``chain_pays``, ``chain_group_pays``).
CHAIN_PASSES_PCT = 218
CHAIN_FIXED_TOKENS = 1620
# The fixed part of a chain tail, in tokens of the uncut prefill: what the tail's prologue, state chain and launches cost beside the
# leftover round it replaces.  A tail of ``p`` slots is taken from a mean of ``100 * p * CHAIN_TAIL_FIXED_TOKENS / (100 * p - CHAIN_PASSES_PCT)`` tokens.
CHAIN_TAIL_FIXED_TOKENS = 2239
CHAIN_GROUP_TILE_TOKENS = 7
DV_SPLIT_CHUNK_PCT = 86

PIECE_TABLE_ALIGN = 256
PIECE_TABLE_THREADS = 1024  # split_k.ORDER_THREADS: one CTA, a thread per sequence
CHAIN_K_WARPS = 4
CHAIN_ROW_GROUPS = 2
CHAIN_WARPS = CHAIN_K_WARPS * CHAIN_ROW_GROUPS
CHAIN_LANES = 32
CHAIN_THREADS = CHAIN_WARPS * CHAIN_LANES
CHAIN_K_TILE = 8
CHAIN_M_BUFFERS = 2
CHAIN_BURST = 16

DTYPE_NAMES = {cutlass.Float32: "float32", cutlass.BFloat16: "bfloat16", cutlass.Float16: "float16", cutlass.Int32: "int32", cutlass.Int64: "int64"}
STATE_DTYPES = ("float32", "bfloat16")


def dtype_name(dtype) -> str:
    """Bare dtype name (``"float32"``, ``"int64"``, ...) from a torch dtype, a cutlass type or a string."""
    if dtype in DTYPE_NAMES:
        return DTYPE_NAMES[dtype]
    return str(dtype).split(".")[-1]


# ---- piece rule -----------------------------------------------------------------------------------


def piece_budget(*, num_seqs, heads_out, num_sm, total_tokens, b_t, expand_num, unit_chunks):
    """The one-wave slot budget of a plan without ``batch_invariant``: ``num_sm // tiles`` capped at ``CHAIN_MAX_PIECES`` or one
    piece per ``CHAIN_PIECE_TOKENS`` of the mean sequence length, whichever is larger, and at ``CHAIN_MIN_UNITS_PER_PIECE`` units
    of ``unit_chunks`` chunks per piece."""
    num_seqs = max(1, int(num_seqs))
    tiles = num_seqs * max(1, int(heads_out))
    total_chunks = -(-(int(total_tokens) * max(1, int(expand_num))) // int(b_t))
    cap = max(CHAIN_MAX_PIECES, int(total_tokens) // (num_seqs * CHAIN_PIECE_TOKENS))
    return min(int(num_sm) // tiles, cap, total_chunks // (num_seqs * CHAIN_MIN_UNITS_PER_PIECE * int(unit_chunks)))


def choose_pieces(*, num_seqs, heads_out, num_sm, total_tokens, b_t, cadence_tokens, batch_invariant, expand_num, reverse=False, compose_tail=False):
    """``(pieces, unit_chunks)`` of one plan, a pure function of shapes shared by forward and backward; ``pieces`` is the
    slot budget per sequence, ``num_seqs * pieces`` the wave the piece table hands out, 0 when the plan does not chain.
    Boundaries are multiples of ``unit_chunks = lcm(expand_num, cadence_chunks)`` chunks.  Without ``batch_invariant`` the
    budget is the one-wave geometry ``num_sm // (num_seqs * heads_out)`` capped at ``CHAIN_MAX_PIECES`` (or one piece per
    ``CHAIN_PIECE_TOKENS`` of the mean sequence length, whichever is larger) and
    ``CHAIN_MIN_UNITS_PER_PIECE``, chaining from ``CHAIN_MIN_PIECES`` (``CHAIN_MIN_PIECES_REVERSE`` for ``reverse``); the
    piece table then gives every slot the same span, ``ceil(total_chunks / (num_seqs * pieces))`` chunks, so a sequence
    fills slots in proportion to its length and an uneven batch walks the same critical path as an even one.  With
    ``batch_invariant`` the length rule applies: ``clamp(ceil(total / LENGTH_RULE_PIECE_TOKENS), 1, CHAIN_MAX_PIECES)``
    slots, each sequence filling ``ceil(len_b / LENGTH_RULE_PIECE_TOKENS)`` of them on device, so outputs are bitwise the
    same alone and in any batch; a provably one-piece batch runs uncut unless ``compose_tail`` (the summaries chain even
    then).  Below a mean of ``CHAIN_MIN_MEAN_TOKENS`` tokens per sequence the non-invariant plan does not chain."""
    b_t = int(b_t)
    expand_num = max(1, int(expand_num))
    cadence_chunks = max(1, int(cadence_tokens) // b_t)
    unit_chunks = math.lcm(expand_num, cadence_chunks)
    if batch_invariant:
        pieces = min(max(1, -(-int(total_tokens) // LENGTH_RULE_PIECE_TOKENS)), CHAIN_MAX_PIECES)
        if pieces == 1 and not compose_tail:
            return 0, unit_chunks
        return pieces, unit_chunks
    if int(total_tokens) < max(1, int(num_seqs)) * CHAIN_MIN_MEAN_TOKENS:
        return 0, unit_chunks
    pieces = piece_budget(
        num_seqs=num_seqs, heads_out=heads_out, num_sm=num_sm, total_tokens=total_tokens, b_t=b_t, expand_num=expand_num, unit_chunks=unit_chunks
    )
    if pieces >= (CHAIN_MIN_PIECES_REVERSE if reverse else CHAIN_MIN_PIECES):
        return pieces, unit_chunks
    return 0, unit_chunks


def chain_pays(*, pieces, num_seqs, total_tokens, split=False, tail=False) -> bool:
    """Whether a GDN forward chain of ``pieces`` slots per sequence is faster than the plan that runs without it.

    A chain runs every chunk through the summary and through the prefill and factors it in a pass of its own:
    ``CHAIN_PASSES_PCT`` percent of the uncut prefill's work per chunk, shared by ``pieces`` slots that run side by side.  Its
    prologue, state chain and extra launches cost what the uncut prefill spends on ``CHAIN_FIXED_TOKENS`` tokens, whatever the
    length.  The plan it replaces walks a sequence at the uncut prefill's pace, or at ``DV_SPLIT_CHUNK_PCT`` percent of it
    where that plan is the d_v split (``split``).  The chain pays from the mean sequence length at which the per-chunk gain
    covers the fixed part::

        mean_tokens * (rival_pct - CHAIN_PASSES_PCT / pieces) >= 100 * fixed_tokens

    ``tail``: the chain of ``choose_tail`` replaces the leftover tiles' round of the uncut prefill, which needs no launch of
    its own and starts on the first CTAs to finish, so its fixed part is ``CHAIN_TAIL_FIXED_TOKENS``.  The rule's inputs are
    the slot budget (the SM count over the tiles), the tokens and the rival plan; its four constants are tuning."""
    pieces, num_seqs = int(pieces), max(1, int(num_seqs))
    rival_pct = DV_SPLIT_CHUNK_PCT if split else 100
    fixed_tokens = CHAIN_TAIL_FIXED_TOKENS if tail else CHAIN_FIXED_TOKENS
    return int(total_tokens) * (rival_pct * pieces - CHAIN_PASSES_PCT) >= 100 * fixed_tokens * pieces * num_seqs


def chain_group_pays(*, pieces, num_seqs, heads_out, num_sm, total_tokens) -> bool:
    """Whether a GDN forward plan of ``num_seqs`` sequences and ``total_tokens`` tokens can gain from the length-rule chain
    group of ``pieces`` slots it would carry (``ragged_pieces``), whatever the sequence lengths.

    The group runs the whole batch when the device hands it over.  It gains the most when one sequence holds every token:
    the length rule then cuts it into ``min(pieces, ceil(total_tokens / LENGTH_RULE_PIECE_TOKENS))`` slots, which advance it
    at ``CHAIN_PASSES_PCT`` percent of the uncut pace shared by the slots.  Beside a chain's own fixed part the group pays
    for every other (sequence, head) tile of the batch: the state chain launches CTAs for each, the chain prologue lists
    each, and their CTAs wait for the SMs the cut sequence's slots hold.  That is ``CHAIN_GROUP_TILE_TOKENS`` tokens of the
    uncut prefill per tile where the slots hold every SM, and in proportion to the SMs they hold where they hold fewer.
    Where the best case does not cover the fixed part the plan carries no group."""
    slots = min(int(pieces), -(-int(total_tokens) // LENGTH_RULE_PIECE_TOKENS))
    heads_out, num_sm = max(1, int(heads_out)), max(1, int(num_sm))
    held_sms = min(slots * heads_out, num_sm)
    other_tiles = (max(1, int(num_seqs)) - 1) * heads_out
    fixed_tokens_by_sms = CHAIN_FIXED_TOKENS * num_sm + CHAIN_GROUP_TILE_TOKENS * other_tiles * held_sms
    return int(total_tokens) * (100 * slots - CHAIN_PASSES_PCT) * num_sm >= 100 * fixed_tokens_by_sms * slots


def ragged_pieces(*, heads_out, num_sm, total_tokens):
    """Slot cap of the length-rule chain group a main plan without pieces carries for the gate of its first kernel to take
    (``common/tail.py``), 0 for no group: the slots that keep one sequence's ``heads_out`` tiles in one wave, at most
    ``CHAIN_MAX_PIECES``.  The group cuts a sequence at ``CHAIN_MIN_PIECES`` slots or more, so a plan whose wave holds fewer of
    one sequence, or whose tokens fill fewer at ``LENGTH_RULE_PIECE_TOKENS`` each, carries none."""
    pieces = min(int(num_sm) // max(1, int(heads_out)), CHAIN_MAX_PIECES)
    return pieces if min(pieces, -(-int(total_tokens) // LENGTH_RULE_PIECE_TOKENS)) >= CHAIN_MIN_PIECES else 0


def is_dv_split(*, num_seqs, heads_out, dim_v, num_sm, total_tokens, b_t, expand_num, unit_chunks, uncut=False):
    """Whether a plan without pieces and without ``batch_invariant`` runs the d_v split: every (sequence, head) tile as
    ``DV_SPLIT_TILES`` CTAs, each owning ``dim_v // DV_SPLIT_TILES`` value columns, at ``dim_v`` 128.  A plan takes it at the
    tile counts where the slot budget is exactly ``DV_SPLIT_TILES``.  ``uncut``: the plan runs one item per tile whatever the
    gates (no split-K table, ``overwrite_initial_state``); with one sequence and no chain group for the device to take
    (``ragged_pieces``) it then takes the split wherever its ``DV_SPLIT_TILES * heads_out`` CTAs fit in one wave of ``num_sm``,
    at every length the plan does not chain."""
    if int(dim_v) != 128:
        return False
    budget = piece_budget(
        num_seqs=num_seqs, heads_out=heads_out, num_sm=num_sm, total_tokens=total_tokens, b_t=b_t, expand_num=expand_num, unit_chunks=unit_chunks
    )
    if budget == DV_SPLIT_TILES:
        return True
    if not uncut or int(num_seqs) != 1 or DV_SPLIT_TILES * max(1, int(heads_out)) > int(num_sm):
        return False
    return ragged_pieces(heads_out=heads_out, num_sm=num_sm, total_tokens=total_tokens) == 0


def piece_capacity(*, num_seqs: int, pieces: int, total_tokens: int, batch_invariant: bool) -> int:
    """Shape-only slot capacity; independent of the per-sequence split rule.

    A length-rule sequence of length ``L`` uses at most ``max(1, ceil(L / 8192))`` slots, including an empty sequence's
    identity slot.  This is at most ``1 + floor(L / 8192)``; summing over the batch bounds the capacity by
    ``num_seqs + floor(total_tokens / 8192)`` as well as the original ``num_seqs * pieces``.  Chunk/cadence rounding
    can only reduce the filled count.  No sequence lengths need to be read back from the device.
    """
    capacity = int(num_seqs) * int(pieces)
    if batch_invariant:
        capacity = min(capacity, int(num_seqs) + int(total_tokens) // LENGTH_RULE_PIECE_TOKENS)
    return capacity


def anchor_boundary(position: int) -> int:
    """The first boundary of the anchored schedule strictly after token ``position`` of a sequence: ``ANCHOR_HI``, then every
    ``ANCHOR_LO`` tokens up to ``ANCHOR_SWITCH``, then every ``ANCHOR_HI``."""
    position = int(position)
    step = ANCHOR_LO if position < ANCHOR_SWITCH else ANCHOR_HI
    return max(ANCHOR_HI, (position // step + 1) * step)


def anchor_slots(position: int, length: int, carried: bool = False) -> int:
    """Slots the anchored piece table gives ``length`` tokens that start at token ``position`` of their sequence: one, one more
    per boundary inside them, and an empty last slot where they end on a boundary past the first (its entry state is the
    state behind that boundary).  ``carried`` (a slot's tokens, whose open piece is carried on): also where they end on
    the first boundary."""
    end = int(position) + int(length)
    slots, boundary = 1, anchor_boundary(position)
    while boundary < end:
        slots, boundary = slots + 1, anchor_boundary(boundary)
    return slots + int(boundary == end and int(length) > 0 and (end > ANCHOR_HI or carried))


def anchor_summary_capacity(*, total_tokens: int) -> int:
    """Shape-only count of the slots an anchored table summarizes (every slot of a sequence but its last): each lies in
    front of a boundary inside or at the end of its sequence, and boundaries are at least ``ANCHOR_LO`` tokens apart."""
    return int(total_tokens) // ANCHOR_LO + 1


def anchor_capacity(*, num_seqs: int, total_tokens: int, carried: bool = False) -> int:
    """Shape-only slot capacity of an anchored table: one slot per sequence and one behind every summarized slot.
    ``carried``: the sequences start at any block boundary, so each may also reach one schedule boundary with as few as
    64 tokens; boundaries are at least ``ANCHOR_LO`` tokens apart."""
    if carried:
        return int(num_seqs) + min(int(num_seqs), int(total_tokens) // 64) + anchor_summary_capacity(total_tokens=total_tokens)
    return int(num_seqs) + anchor_summary_capacity(total_tokens=total_tokens)


def anchor_inner_capacity(*, num_seqs: int, total_tokens: int) -> int:
    """Shape-only count of the slots of a ``carried`` table that are not their sequence's last: the ones the state chain
    reads a summary of."""
    return min(int(num_seqs), int(total_tokens) // 64) + anchor_summary_capacity(total_tokens=total_tokens)


def split_table_words(*, num_seqs: int, pieces: int, chains: int) -> int:
    """int32 words of the split form's tables (:func:`split_views`) for ``pieces`` slots and ``chains`` entry-state rows."""
    return 3 * int(num_seqs) + 4 + int(pieces) + int(chains)


@cute.jit
def split_views(tables, num_seqs, n_pieces):
    """``(first_rows, rest_rows, first_x, first_count, slot_seeds, chain_seqs)`` of the split form's tables
    (:func:`piece_table_body`), one int32 region."""
    rows = num_seqs + cutlass.Int32(1)
    seeds = cutlass.Int32(3) * num_seqs + cutlass.Int32(4)
    chains = cutlass.Int32(tables.shape[0]) - seeds - n_pieces
    return (
        cute.make_tensor(tables.iterator, cute.make_layout((rows,), stride=(1,))),
        cute.make_tensor(tables.iterator + rows, cute.make_layout((rows,), stride=(1,))),
        cute.make_tensor(tables.iterator + cutlass.Int32(2) * rows, cute.make_layout((num_seqs,), stride=(1,))),
        cute.make_tensor(tables.iterator + seeds - cutlass.Int32(2), cute.make_layout((2,), stride=(1,))),
        cute.make_tensor(tables.iterator + seeds, cute.make_layout((n_pieces,), stride=(1,))),
        cute.make_tensor(tables.iterator + seeds + n_pieces, cute.make_layout((chains,), stride=(1,))),
    )


# ---- piece table ----------------------------------------------------------------------------------


class PieceTableLayout(NamedTuple):
    """Byte offsets of the piece-table workspace regions, the work-item row capacity and the total size."""

    main_rows: int
    summary_rows: int
    cu_pieces: int
    main_count: int
    summary_count: int
    item_rows: int
    nbytes: int


def piece_table_layout(num_seqs: int, pieces: int, heads_out: int, *, capacity: int | None = None) -> PieceTableLayout:
    """``main_rows`` / ``summary_rows`` int32 ``[num_seqs + 1]`` (each sequence's first row; entry ``num_seqs``
    is the table's row count), each followed by its item count (``main_count`` / ``summary_count``), and ``cu_pieces``
    int32 ``[capacity + 1]``, each 16-aligned; 256-aligned total.  ``item_rows`` is the work-item capacity.  The default
    capacity is ``num_seqs * pieces``; length-rule callers may supply the tighter ``piece_capacity`` bound."""
    num_seqs = int(num_seqs)
    capacity = num_seqs * int(pieces) if capacity is None else int(capacity)
    rows_bytes = -(-4 * (num_seqs + 2) // 16) * 16
    cu_pieces = 2 * rows_bytes
    cu_bytes = -(-4 * (capacity + 1) // 16) * 16
    nbytes = -(-(cu_pieces + cu_bytes) // PIECE_TABLE_ALIGN) * PIECE_TABLE_ALIGN
    return PieceTableLayout(0, rows_bytes, cu_pieces, 4 * (num_seqs + 1), rows_bytes + 4 * (num_seqs + 1), capacity * int(heads_out), nbytes)


@cute.jit
def chunks_per_slot(unit_chunks: cutlass.Constexpr[int], total_chunks, slots):
    """Chunks per slot when ``total_chunks`` are shared by ``slots`` slots: ``ceil(total_chunks / slots)`` rounded up to a
    whole number of ``unit_chunks``, at least one unit."""
    span = (total_chunks + slots - cutlass.Int32(1)) // slots
    span = span if span > cutlass.Int32(1) else cutlass.Int32(1)
    units = (span + cutlass.Int32(unit_chunks - 1)) // cutlass.Int32(unit_chunks)
    return units * cutlass.Int32(unit_chunks)


@cute.jit
def piece_count(
    pieces: cutlass.Int32,
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    length,
    span_chunks,
    min_slots: cutlass.Constexpr[int] = 2,
):
    """Slots a sequence of ``length`` real tokens takes: ``ceil(chunks / span_chunks)`` (the length rule:
    ``clamp(ceil(length / LENGTH_RULE_PIECE_TOKENS), 1, pieces)``, one below ``min_slots``), at least one."""
    if cutlass.const_expr(length_rule):
        count = (length + cutlass.Int32(LENGTH_RULE_PIECE_TOKENS - 1)) // cutlass.Int32(LENGTH_RULE_PIECE_TOKENS)
        count = count if count < cutlass.Int32(pieces) else cutlass.Int32(pieces)
        if cutlass.const_expr(min_slots > 2):
            count = count if count >= cutlass.Int32(min_slots) else cutlass.Int32(1)
    else:
        chunks = (length * cutlass.Int32(expand_num) + cutlass.Int32(b_t - 1)) // cutlass.Int32(b_t)
        count = (chunks + span_chunks - cutlass.Int32(1)) // span_chunks
    return count if count > cutlass.Int32(1) else cutlass.Int32(1)


@cute.jit
def piece_span(
    pieces: cutlass.Int32,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    length,
    span_chunks,
    min_slots: cutlass.Constexpr[int] = 2,
):
    """``(span_tokens, last)`` of a sequence of ``length`` real tokens taking ``piece_count`` slots: the piece span in
    real tokens (Int64, the sequence's chunks spread evenly over its slots and rounded up to units) and the index of its
    last filled slot (0 when empty)."""
    chunks = (length * cutlass.Int32(expand_num) + cutlass.Int32(b_t - 1)) // cutlass.Int32(b_t)
    count = piece_count(pieces, b_t, expand_num, length_rule, length, span_chunks, min_slots)
    own_span = (chunks + count - cutlass.Int32(1)) // count
    own_span = own_span if own_span > cutlass.Int32(1) else cutlass.Int32(1)
    span_units = (own_span + cutlass.Int32(unit_chunks - 1)) // cutlass.Int32(unit_chunks)
    span_tokens = cutlass.Int64(span_units) * cutlass.Int64(unit_chunks * b_t // expand_num)
    span_tokens32 = span_tokens.to(cutlass.Int32)
    filled = (length + span_tokens32 - cutlass.Int32(1)) // span_tokens32
    last = filled - cutlass.Int32(1) if filled > cutlass.Int32(1) else cutlass.Int32(0)
    return span_tokens, last


@cute.jit
def anchor_next(position):
    """Device form of :func:`anchor_boundary`."""
    lo = (position // cutlass.Int32(ANCHOR_LO) + cutlass.Int32(1)) * cutlass.Int32(ANCHOR_LO)
    hi = (position // cutlass.Int32(ANCHOR_HI) + cutlass.Int32(1)) * cutlass.Int32(ANCHOR_HI)
    boundary = lo if position < cutlass.Int32(ANCHOR_SWITCH) else hi
    return boundary if boundary > cutlass.Int32(ANCHOR_HI) else cutlass.Int32(ANCHOR_HI)


@cute.jit
def anchor_last(position, length, carried: cutlass.Constexpr[bool] = False):
    """Index of the last slot of :func:`anchor_slots`."""
    end = position + length
    last = cutlass.Int32(0)
    boundary = anchor_next(position)
    while boundary < end:
        last = last + cutlass.Int32(1)
        boundary = anchor_next(boundary)
    closes = (boundary == end) and (length > cutlass.Int32(0))
    if cutlass.const_expr(not carried):
        closes = closes and (end > cutlass.Int32(ANCHOR_HI))
    return last + cutlass.Int32(1) if closes else last


@cute.jit
def piece_table_body(
    n_threads: cutlass.Constexpr[int],
    pieces: cutlass.Int32,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    heads_out: cutlass.Int32,
    tidx,
    num_seqs: cutlass.Int32,
    mCu: cute.Tensor,
    mCuPieces: cute.Tensor,
    mMainRows: cute.Tensor,
    mSummaryRows: cute.Tensor,
    summary_skip: cutlass.Constexpr[int] = 0,
    min_slots: cutlass.Constexpr[int] = 2,
    anchored: cutlass.Constexpr[bool] = False,
    mPos0: cute.Tensor | None = None,
    mSeqPlan: cute.Tensor | None = None,
    mPlace: cute.Tensor | None = None,
    mFirstRows: cute.Tensor | None = None,
    mRestRows: cute.Tensor | None = None,
    mSeedRows: cute.Tensor | None = None,
    mFirstX: cute.Tensor | None = None,
    mChainSeqs: cute.Tensor | None = None,
    mSeedIndices: cute.Tensor | None = None,
    row_limit=None,
):
    """Piece table of one CTA (every thread calls; CTA barriers inside).  The wave is ``num_seqs * pieces`` slots and every
    slot spans ``span = ceil(total_chunks / wave)`` chunks (units rounded up); thread ``b`` owns sequence ``b``, taking
    ``count_b = ceil(nc_b / span)`` slots (the length rule: its own count), each ``roundup(ceil(nc_b / count_b),
    unit_chunks)`` chunks.  When the per-sequence ceilings would overflow the wave the span is recomputed against
    ``wave - (num_seqs - 1)`` slots, which cannot overflow.  Slots are flat in sequence order: sequence ``b``'s first slot
    is ``main_rows[b] // heads_out`` and ``cu_pieces[slot + j] = cu[b] + min(j * span_b, len_b)``; ``main_rows`` /
    ``summary_rows`` are the per-sequence row bases of the main table (one row per filled slot and head, slot 0 of an
    empty sequence included) and of the summary table (sequences with two or more filled slots, without the last /
    first one under ``summary_skip`` 1 / -1).  The entries from the
    batch end to the last element of ``cu_pieces`` all hold the batch end, so the table stays monotone over its capacity
    for the consumers that size the slots from its shape.  The length rule permits a capacity smaller than the wave
    without changing any sequence's split.  ``anchored``: a sequence's slots end at the boundaries of the anchored schedule
    (:func:`anchor_slots`), counted from its start position ``mPos0[b]`` (0 without it), whatever the batch holds.
    ``mPlace`` (with ``mSeqPlan``, the sequence plan of ``common/thd.py``): the carried form for a slot call's tokens.
    ``mCu`` counts each sequence's tokens and ``mPlace[slot]`` receives the call token its rows start at (the plan's
    ``SEQ_PLAN_QO`` on); every slot is summarized but the one of a sequence that stays inside the first piece, a
    sequence's last one included (the open piece it leaves).  ``mFirstRows`` (the split form, ``summary_skip`` 2): a
    sequence's first slot runs apart from the chain behind it.  ``mFirstRows`` / ``mRestRows`` are the row bases of the
    tables of the first slots and of every other slot, the summary table holds neither a sequence's first slot nor its
    last, ``mSeedRows[slot]`` is the row a slot's item is seeded from (a first slot: the sequence's row of the caller's
    states, by ``mSeedIndices``; any other: its row ``slot - seq - 1`` of the chain's entry states), ``mFirstX[seq]`` the
    entry-state row of the sequence's second slot, and ``mChainSeqs[row]`` the sequence whose second slot holds that row
    (-1: none).  ``row_limit`` (the call's token rows): offsets that do not partition them (one below zero, falling, or past
    the rows) make every sequence empty, so the tables stay inside their capacity.  Deterministic, no host sync."""
    num_warps = cutlass.const_expr(n_threads // 32)
    sWarpMain = cutlass.Array(cutlass.Int32, num_warps, space=cutlass.AddressSpace.smem, alignment=16)
    sWarpSummary = cutlass.Array(cutlass.Int32, num_warps, space=cutlass.AddressSpace.smem, alignment=16)
    lane = tidx % cutlass.Int32(32)
    warp = tidx // cutlass.Int32(32)

    # ---- one round trip: this thread's first sequence and the batch total ----------------------------------------------
    first_read = tidx if tidx < num_seqs else num_seqs - cutlass.Int32(1)
    first_start = cutlass.Int32(mCu[first_read])
    first_end = cutlass.Int32(mCu[first_read + 1])
    total_tokens = cutlass.Int32(mCu[num_seqs]) - cutlass.Int32(mCu[0])

    # ---- the slot span: one wave shared by the whole batch, guarded against the per-sequence ceilings ----------------
    total_chunks = (total_tokens * cutlass.Int32(expand_num) + cutlass.Int32(b_t - 1)) // cutlass.Int32(b_t)
    wave = num_seqs * cutlass.Int32(pieces)
    span_chunks = chunks_per_slot(unit_chunks, total_chunks, wave)
    if cutlass.const_expr(not length_rule):
        if num_seqs > cutlass.Int32(1):
            taken = cutlass.Int32(0)
            probe_start = cutlass.Int32(0)
            while probe_start < num_seqs:
                b = probe_start + tidx
                valid = b < num_seqs
                length = first_end - first_start
                if probe_start > cutlass.Int32(0):
                    b_read = b if valid else num_seqs - cutlass.Int32(1)
                    length = cutlass.Int32(mCu[b_read + 1]) - cutlass.Int32(mCu[b_read])
                count = piece_count(pieces, b_t, expand_num, length_rule, length, span_chunks)
                # ---- CTA sum of the counts: warp scan, lane 31 parks the warp total, every thread adds the words ----
                inclusive = count if valid else cutlass.Int32(0)
                for offset in [1, 2, 4, 8, 16]:
                    other = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, inclusive, offset, 0, kind=nvvm.Shfl.UP))
                    inclusive = inclusive + (other if lane >= cutlass.Int32(offset) else cutlass.Int32(0))
                if lane == cutlass.Int32(31):
                    sWarpMain[warp] = inclusive
                nvvm.barrier_cta_sync()
                total = cutlass.Int32(0)
                for i in cutlass.range_constexpr(num_warps):
                    total = total + sWarpMain[i]
                nvvm.barrier_cta_sync()
                taken = taken + total
                probe_start = probe_start + cutlass.Int32(n_threads)
            if taken > wave:
                span_chunks = chunks_per_slot(unit_chunks, total_chunks, wave - num_seqs + cutlass.Int32(1))

    disorder = False
    if cutlass.const_expr(row_limit is not None):
        wrong = cutlass.Int32(0)
        probe = tidx
        while probe < num_seqs:
            lo_row = cutlass.Int64(mCu[probe])
            hi_row = cutlass.Int64(mCu[probe + cutlass.Int32(1)])
            if (lo_row < cutlass.Int64(0)) or (hi_row < lo_row) or (hi_row > cutlass.Int64(row_limit)):
                wrong = cutlass.Int32(1)
            probe = probe + cutlass.Int32(n_threads)
        for offset in [1, 2, 4, 8, 16]:
            other = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, wrong, offset, 0, kind=nvvm.Shfl.UP))
            wrong = wrong + (other if lane >= cutlass.Int32(offset) else cutlass.Int32(0))
        if lane == cutlass.Int32(31):
            sWarpMain[warp] = wrong
        nvvm.barrier_cta_sync()
        found = cutlass.Int32(0)
        for i in cutlass.range_constexpr(num_warps):
            found = found + sWarpMain[i]
        nvvm.barrier_cta_sync()
        disorder = found > cutlass.Int32(0)
        first_start = cutlass.Int32(0) if disorder else first_start
        first_end = cutlass.Int32(0) if disorder else first_end
    if cutlass.const_expr(mChainSeqs is not None):
        unset = tidx
        while unset < cutlass.Int32(mChainSeqs.shape[0]):
            mChainSeqs[unset] = cutlass.Int32(-1)
            unset = unset + cutlass.Int32(n_threads)
        nvvm.barrier_cta_sync()
    running_main = cutlass.Int32(0)
    running_summary = cutlass.Int32(0)
    block_start = cutlass.Int32(0)
    while block_start < num_seqs:
        b = block_start + tidx
        valid = b < num_seqs
        start = first_start
        end = first_end
        if block_start > cutlass.Int32(0):
            b_read = b if valid else num_seqs - cutlass.Int32(1)
            start = cutlass.Int32(mCu[b_read])
            end = cutlass.Int32(mCu[b_read + 1])
        if cutlass.const_expr(row_limit is not None):
            start = cutlass.Int32(0) if disorder else start
            end = cutlass.Int32(0) if disorder else end
        length = end - start
        position = cutlass.Int32(0)
        span_tokens = cutlass.Int64(0)
        if cutlass.const_expr(anchored):
            if cutlass.const_expr(mPos0 is not None):
                position = cutlass.Int32(mPos0[b if valid else num_seqs - cutlass.Int32(1)])
            last = anchor_last(position, length, mPlace is not None)
        else:
            span_tokens, last = piece_span(pieces, unit_chunks, b_t, expand_num, length_rule, length, span_chunks, min_slots)
        rows = (last + cutlass.Int32(1)) * cutlass.Int32(heads_out)
        rows_main = rows if valid else cutlass.Int32(0)
        rows_summary = rows if (valid and last > cutlass.Int32(0)) else cutlass.Int32(0)
        if cutlass.const_expr(mPlace is not None):
            rows_summary = rows if (valid and (last > cutlass.Int32(0) or position >= cutlass.Int32(ANCHOR_HI))) else cutlass.Int32(0)
        # ---- summary skip -------------------------------------------------------------------------
        if cutlass.const_expr(summary_skip != 0):
            rows_summary = rows_summary - cutlass.Int32(heads_out) if rows_summary > cutlass.Int32(0) else cutlass.Int32(0)
        if cutlass.const_expr(summary_skip == 2):
            rows_summary = rows_summary - cutlass.Int32(heads_out) if rows_summary > cutlass.Int32(0) else cutlass.Int32(0)

        # ---- row bases: warp scan, then the warp totals -----------------------------------
        incl_main = rows_main
        incl_summary = rows_summary
        for off in [1, 2, 4, 8, 16]:
            other_main = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, incl_main, off, 0, kind=nvvm.Shfl.UP))
            other_summary = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, incl_summary, off, 0, kind=nvvm.Shfl.UP))
            incl_main = incl_main + (other_main if lane >= cutlass.Int32(off) else cutlass.Int32(0))
            incl_summary = incl_summary + (other_summary if lane >= cutlass.Int32(off) else cutlass.Int32(0))
        if lane == cutlass.Int32(31):
            sWarpMain[warp] = incl_main
            sWarpSummary[warp] = incl_summary
        nvvm.barrier_cta_sync()
        total_main = cutlass.Int32(0)
        total_summary = cutlass.Int32(0)
        warp_base_main = cutlass.Int32(0)
        warp_base_summary = cutlass.Int32(0)
        for w in cutlass.range_constexpr(num_warps):
            count_main = sWarpMain[w]
            count_summary = sWarpSummary[w]
            total_main = total_main + count_main
            total_summary = total_summary + count_summary
            warp_base_main = warp_base_main + (count_main if cutlass.Int32(w) < warp else cutlass.Int32(0))
            warp_base_summary = warp_base_summary + (count_summary if cutlass.Int32(w) < warp else cutlass.Int32(0))

        # ---- per-sequence: the flat slots and the row bases ---------------------------------
        if valid:
            length64 = cutlass.Int64(length)
            row_base = running_main + warp_base_main + incl_main - rows_main
            slot_base = row_base // cutlass.Int32(heads_out)
            j = cutlass.Int32(0)
            boundary = position
            while j <= last:
                offset = cutlass.Int64(j) * span_tokens
                if cutlass.const_expr(anchored):
                    offset = cutlass.Int64(boundary - position)
                    boundary = anchor_next(boundary)
                offset = offset if offset < length64 else length64
                mCuPieces[slot_base + j] = start + offset.to(cutlass.Int32)
                if cutlass.const_expr(mPlace is not None):
                    mPlace[slot_base + j] = cutlass.Int32(mSeqPlan[b, SEQ_PLAN_QO]) + offset.to(cutlass.Int32)
                if cutlass.const_expr(mFirstRows is not None):
                    seed_row = slot_base - b + j - cutlass.Int32(1)
                    if j == cutlass.Int32(0):
                        seed_row = b
                        if cutlass.const_expr(mSeedIndices is not None):
                            seed_row = cutlass.Int32(mSeedIndices[b])
                    mSeedRows[slot_base + j] = seed_row
                j = j + cutlass.Int32(1)
            if cutlass.const_expr(mFirstRows is not None):
                mFirstRows[b] = b * cutlass.Int32(heads_out)
                mRestRows[b] = row_base - b * cutlass.Int32(heads_out)
                mFirstX[b] = slot_base - b
                if last > cutlass.Int32(0):
                    mChainSeqs[slot_base - b] = b
            mMainRows[b] = row_base
            mSummaryRows[b] = running_summary + warp_base_summary + incl_summary - rows_summary
        running_main = running_main + total_main
        running_summary = running_summary + total_summary
        nvvm.barrier_cta_sync()
        block_start = block_start + cutlass.Int32(n_threads)
    # ---- the batch end, then padding to the wave: consumers that size the slots from cu_pieces' shape ----------------
    # (the T pass, the descriptor builders' callers) see the trailing slots as empty
    total_slots = running_main // cutlass.Int32(heads_out)
    batch_end = cutlass.Int32(mCu[num_seqs])
    if cutlass.const_expr(row_limit is not None):
        batch_end = cutlass.Int32(0) if disorder else batch_end
    tail = total_slots + tidx
    while tail < cutlass.Int32(mCuPieces.shape[0]):
        mCuPieces[tail] = batch_end
        if cutlass.const_expr(mPlace is not None):
            if tail < cutlass.Int32(mPlace.shape[0]):
                mPlace[tail] = cutlass.Int32(0)
        tail = tail + cutlass.Int32(n_threads)
    if tidx == 0:
        mMainRows[num_seqs] = running_main
        mSummaryRows[num_seqs] = running_summary
        if cutlass.const_expr(mFirstRows is not None):
            mFirstRows[num_seqs] = num_seqs * cutlass.Int32(heads_out)
            mRestRows[num_seqs] = running_main - num_seqs * cutlass.Int32(heads_out)


# ---- state chain ----------------------------------------------------------------------------------


@cute.kernel
def frost_piece_table(
    pieces: cutlass.Int32,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    mCu: cute.Tensor,
    mCuPieces: cute.Tensor,
    mMainRows: cute.Tensor,
    mSummaryRows: cute.Tensor,
):
    """:func:`piece_table_body` alone, in one CTA, for a plan that has no chain prologue to build it in."""
    piece_table_body(
        PIECE_TABLE_THREADS,
        pieces,
        unit_chunks,
        b_t,
        expand_num,
        length_rule,
        heads_out,
        cutlass.Int32(cute.arch.thread_idx()[0]),
        num_seqs,
        mCu,
        mCuPieces,
        mMainRows,
        mSummaryRows,
    )


@cute.jit
def launch_piece_table(
    pieces: cutlass.Int32,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    mCu: cute.Tensor,
    mCuPieces: cute.Tensor,
    mMainRows: cute.Tensor,
    mSummaryRows: cute.Tensor,
    stream: cuda.CUstream,
):
    frost_piece_table(pieces, unit_chunks, b_t, expand_num, length_rule, heads_out, num_seqs, mCu, mCuPieces, mMainRows, mSummaryRows).launch(
        grid=[1, 1, 1], block=[PIECE_TABLE_THREADS, 1, 1], stream=stream
    )


piece_table_cache = {}


def run_piece_table(cu_seqlens, cu_pieces, main_rows, summary_rows, stream, *, heads_out, b_t, unit_chunks=1, expand_num=1, length_rule=False, device) -> None:
    """The piece table on ``stream`` from ``cu_seqlens`` int32 ``[N + 1]`` (no host sync): ``cu_pieces`` int32 ``[N * pieces + 1]``
    and the row bases ``main_rows`` / ``summary_rows`` int32 ``[N + 1]``, as a chain prologue writes them (:func:`piece_table_body`).
    Compiled once per (``b_t``, ``unit_chunks``, ``expand_num``, ``length_rule``, device); the batch and piece counts are launch values."""
    num_seqs = int(main_rows.shape[0]) - 1
    pieces = (int(cu_pieces.shape[0]) - 1) // num_seqs
    key = (int(b_t), int(unit_chunks), int(expand_num), bool(length_rule), int(device))
    if key not in piece_table_cache:
        table = from_dlpack(DeviceView(256, (1,), "int32", int(device)), assumed_align=4).mark_layout_dynamic()
        piece_table_cache[key] = cute.compile(
            launch_piece_table, cutlass.Int32(1), int(unit_chunks), int(b_t), int(expand_num), bool(length_rule), cutlass.Int32(1),
            cutlass.Int32(1), table, table, table, table, cuda.CUstream(0), options="--enable-tvm-ffi",
        )  # fmt: skip
    piece_table_cache[key](pieces, int(heads_out), num_seqs, cu_seqlens, cu_pieces, main_rows, summary_rows, cuda.CUstream(int(stream)))


@cute.jit
def load_summary_store_state(h_addr, x_addr, state_values, width: cutlass.Constexpr[int]):
    """Read a row owner's H vector before replacing it with the incoming state.

    Exact H/X aliasing is safe because the same lane owns both vectors and no
    other lane reads H. Keep load and store in one assembly block: independent
    inline loads/stores do not describe this alias to the compiler. Named PTX
    temporaries retain H until all input operands have been consumed, so output
    register allocation cannot clobber the state values before the store.
    """
    if cutlass.const_expr(width == 2):
        return nvvm.inline_ptx(
            "{ .reg .f32 h0, h1; ld.global.v2.f32 {h0, h1}, [$2]; " "st.global.v2.f32 [$3], {$4, $5}; mov.f32 $0, h0; mov.f32 $1, h1; }",
            write_only_types=[cutlass.Float32] * 2,
            read_only_args=[h_addr, x_addr, state_values[0], state_values[1]],
        )
    else:
        return nvvm.inline_ptx(
            "{ .reg .f32 h0, h1, h2, h3; ld.global.v4.f32 {h0, h1, h2, h3}, [$4]; "
            "st.global.v4.f32 [$5], {$6, $7, $8, $9}; "
            "mov.f32 $0, h0; mov.f32 $1, h1; mov.f32 $2, h2; mov.f32 $3, h3; }",
            write_only_types=[cutlass.Float32] * 4,
            read_only_args=[h_addr, x_addr, state_values[0], state_values[1], state_values[2], state_values[3]],
        )


@cute.jit
def fp32_row_address(mT, seq, head, row, col):
    """Address of element ``[seq, head, row, col]`` of an fp32 state table."""
    offset = (
        cutlass.Int64(seq) * cutlass.Int64(mT.stride[0]) + cutlass.Int64(head) * cutlass.Int64(mT.stride[1]) + cutlass.Int64(row) * cutlass.Int64(mT.stride[2])
    )
    return mT.iterator.toint() + (offset + cutlass.Int64(col)) * cutlass.Int64(4)


@cute.jit
def fp32_row(mT, seq, head, row, col, count: cutlass.Constexpr[int]):
    """``count`` (2, or a multiple of 4) fp32 values of row ``[seq, head, row]`` of a state table from column ``col``."""
    addr = fp32_row_address(mT, seq, head, row, col)
    if cutlass.const_expr(count == 2):
        return list(ld_global_v2(addr, cutlass.Float32))
    return [x for q in range(count // 4) for x in ld_global_v4(addr + cutlass.Int64(16 * q), cutlass.Float32)]


@cute.kernel
def frost_state_chain(
    heads_out: cutlass.Int32,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    pieces: cutlass.Int32,
    reverse: cutlass.Constexpr[bool],
    transpose: cutlass.Constexpr[bool],
    has_seed: cutlass.Constexpr[bool],
    has_tail: cutlass.Constexpr[bool],
    emit_summary: cutlass.Constexpr[bool],
    emit_states: cutlass.Constexpr[bool],
    num_seqs: cutlass.Int32,
    mH: cute.Tensor | None,
    mM: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    mTail: cute.Tensor | None,
    mSummaryM: cute.Tensor | None,
    mMainRows: cute.Tensor | None,
    mSeedIndices: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    mTailEnable: cute.Tensor | None = None,
    mItemLimit: cute.Tensor | None = None,
    first_head_lo=None,
    head_divisor: cutlass.Constexpr[int] = 1,
    head_phase: cutlass.Int32 = 0,
    seed_start: cutlass.Constexpr[bool] = False,
    inner_slots: cutlass.Constexpr[bool] = False,
    mStart: cute.Tensor | None = None,
    mPos0: cute.Tensor | None = None,
    mSeqMap: cute.Tensor | None = None,
    mLen0: cute.Tensor | None = None,
    apart_end: cutlass.Constexpr[int] = 0,
):
    """CTA ``(seq, h, c)`` chains rows ``[c * rows, (c + 1) * rows)`` of the state and, under ``emit_summary``, the matching
    rows of the running M product.  Eight warps (two row groups times four k slices, lane ``l`` owning ``K / 32`` columns);
    each ``M_j`` is staged whole in SMEM by double-buffered ``cp.async`` and read as 8-wide k tiles (``transpose`` reads it
    as ``M_j^T``), the four slice partials added to ``H_j`` in slice order by the row owner.  ``reverse`` walks the slots
    last to first.  With ``mMainRows`` bound (the piece table's row bases) the walk covers the sequence's flat slots
    ``main_rows[seq] // HO .. main_rows[seq + 1] // HO``; without it the fixed grid ``seq * pieces + j``.  ``emit_states``
    stores every slot's entry state into ``X``.  A one-slot walk copies the seed into ``X`` when there is no tail or summary
    and otherwise yields ``tail = seed @ M_0 + H_0``.  With ``emit_summary`` and neither seed nor tail only the product is
    walked. ``head_divisor`` partitions independent heads; this launch handles
    ``h = state_h * head_divisor + head_phase``. Internal H/M/X buffers have
    ``HO // head_divisor`` heads, while caller seed/composed/tail/summary ports
    retain all HO heads. Row tables always retain the original HO stride.
    Divisor one and phase zero preserve the ordinary full-head launch.
    Internal FP32 H and X may be exactly the same view: each lane reads its H
    vector before writing X. Partial overlaps and aliasing M are not supported.
    ``seed_start``: the seed is the first slot's entry state only, and the walk starts from zero (the first slot's H holds
    the state its summary continued from the seed), so the second slot's entry is ``H_0``.  ``inner_slots``: H and M
    hold one row per slot that is not its sequence's last, slot ``s`` of sequence ``seq`` at ``s - seq``.  ``mStart``
    with ``mPos0`` (the carried form of a slot call, fp32 rows by ``mSeedIndices``): the first slot's entry state is
    ``mStart``'s row; the walk starts from ``mSeed``'s row, the state at the start of the open piece, or from zero as
    under ``seed_start`` for a sequence whose position ``mPos0[seq]`` lies in the first piece; and the last slot's entry
    state of a sequence of several slots goes to ``mSeed``'s row too, the start of the piece the call leaves open.
    ``mSeqMap`` (the split form, with ``inner_slots``): grid entry ``r`` chains sequence ``mSeqMap[r]`` (none below zero)
    from its second slot on, whose entry state is the seed; ``X`` holds one row per slot that is not its sequence's
    first, slot ``s`` at ``s - seq - 1``.  ``mLen0`` and ``apart_end`` (with ``mStart``; the split carried form): the first
    slot of a sequence that stands inside the first piece and ends at or below token ``apart_end`` ran as its own item
    and left its end state in ``mStart``'s row, which the walk takes in place of that slot's H."""
    K = cutlass.const_expr(dim_k)
    V = cutlass.const_expr(dim_v)
    HO = heads_out
    P = pieces
    product_rows = cutlass.const_expr(K * rows // V if emit_summary else 0)
    walk_state = cutlass.const_expr(has_seed or has_tail or not emit_summary)
    zero_entry = cutlass.const_expr((not has_seed and mComposed is None) or seed_start)
    walk_last = cutlass.const_expr(has_tail or emit_summary)
    cols_per_lane = cutlass.const_expr(K // CHAIN_LANES)
    k_slice = cutlass.const_expr(K // CHAIN_K_WARPS)
    tiles = cutlass.const_expr(k_slice // CHAIN_K_TILE)
    m_words = cutlass.const_expr(K * K)
    walk_group_rows = cutlass.const_expr(rows // CHAIN_ROW_GROUPS)
    walk_own_rows = cutlass.const_expr(rows // CHAIN_WARPS)
    product_group_rows = cutlass.const_expr(product_rows // CHAIN_ROW_GROUPS)
    product_own_rows = cutlass.const_expr(product_rows // CHAIN_WARPS)
    part_rows = cutlass.const_expr(rows + product_rows)

    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    warp = tidx // cutlass.Int32(CHAIN_LANES)
    lane = tidx % cutlass.Int32(CHAIN_LANES)
    k_warp = warp % cutlass.Int32(CHAIN_K_WARPS)
    row_group = warp // cutlass.Int32(CHAIN_K_WARPS)
    col0 = lane * cutlass.Int32(cols_per_lane)
    bid = cute.arch.block_idx()
    seq = cutlass.Int32(bid[0])
    mapped = cutlass.Boolean(True)
    if cutlass.const_expr(mSeqMap is not None):
        seq = cutlass.Int32(mSeqMap[seq])
        mapped = seq >= cutlass.Int32(0)
        seq = seq if mapped else cutlass.Int32(0)
    state_h = cutlass.Int32(bid[1])
    if cutlass.const_expr(first_head_lo is not None):
        chain_tile = seq + first_head_lo
        seq = chain_tile // cutlass.Int32(HO // head_divisor)
        state_h = chain_tile - seq * cutlass.Int32(HO // head_divisor)
    h = state_h * head_divisor + head_phase
    seed_seq = seq
    if cutlass.const_expr(mSeedIndices is not None):
        seed_seq = cutlass.Int32(mSeedIndices[seq])
    if cutlass.const_expr(mComposed is not None):
        boundary_seq = cutlass.Int32(cute.arch.grid_dim()[0]) - cutlass.Int32(1) if cutlass.const_expr(reverse) else cutlass.Int32(0)
        if cutlass.const_expr(reverse and first_head_lo is not None):
            boundary_seq = (boundary_seq + first_head_lo) // cutlass.Int32(HO // head_divisor)
        is_boundary = seq == boundary_seq
    row0 = cutlass.Int32(bid[2]) * cutlass.Int32(rows)
    product_row0 = cutlass.Int32(bid[2]) * cutlass.Int32(product_rows)

    # ---- walk bounds --------------------------------------------------------------------------
    seq_base = seq * cutlass.Int32(P)
    count = cutlass.Int32(P)
    if cutlass.const_expr(mMainRows is not None):
        row_base = cutlass.Int32(mMainRows[seq])
        seq_base = row_base // cutlass.Int32(HO)
        filled = (cutlass.Int32(mMainRows[seq + 1]) - row_base) // cutlass.Int32(HO)
        count = filled if filled > cutlass.Int32(0) else cutlass.Int32(1)
    if cutlass.const_expr(mSeqMap is not None):
        seq_base = seq_base + cutlass.Int32(1)
        count = count - cutlass.Int32(1) if count > cutlass.Int32(1) else cutlass.Int32(1)
    summary_base = seq_base
    if cutlass.const_expr(inner_slots):
        summary_base = seq_base - seq
    x_base = seq_base
    if cutlass.const_expr(mSeqMap is not None):
        x_base = seq_base - seq - cutlass.Int32(1)
    first_piece = cutlass.Boolean(False)
    apart = cutlass.Boolean(False)
    if cutlass.const_expr(mStart is not None):
        first_piece = cutlass.Int32(mPos0[seq]) < cutlass.Int32(ANCHOR_HI)
        if cutlass.const_expr(mLen0 is not None):
            apart = first_piece and (cutlass.Int32(mPos0[seq]) + cutlass.Int32(mLen0[seq]) <= cutlass.Int32(apart_end))

    sWalk = cutlass.Array(cutlass.Float32, rows * K, space=cutlass.AddressSpace.smem, alignment=16)
    if cutlass.const_expr(emit_summary):
        sProduct = cutlass.Array(cutlass.Float32, product_rows * K, space=cutlass.AddressSpace.smem, alignment=16)
    sPart = cutlass.Array(cutlass.Float32, CHAIN_K_WARPS * part_rows * K, space=cutlass.AddressSpace.smem, alignment=16)
    sM = cutlass.Array(cutlass.Float32, CHAIN_M_BUFFERS * m_words, space=cutlass.AddressSpace.smem, alignment=128)
    acc = cutlass.Array(cutlass.Float32, walk_group_rows * cols_per_lane)
    acc_product = cutlass.Array(cutlass.Float32, max(1, product_group_rows) * cols_per_lane)
    m_tile = cutlass.Array(cutlass.Float32, CHAIN_K_TILE * cols_per_lane)
    cur = cutlass.Array(cutlass.Float32, walk_own_rows * cols_per_lane)
    cur_product = cutlass.Array(cutlass.Float32, max(1, product_own_rows) * cols_per_lane)
    piece_h = cutlass.Array(cutlass.Float32, walk_own_rows * cols_per_lane)
    start = cutlass.Array(cutlass.Float32, walk_own_rows * cols_per_lane)

    # the sum that leaves a state as the walk of a summarized slot from zero does (a negative zero becomes positive)
    plus_zero = cutlass.Float32(0.0)
    one_piece = seq < cutlass.Int32(0)
    if cutlass.const_expr(mMainRows is not None and not (has_tail or emit_summary)):
        one_piece = count == cutlass.Int32(1)
    enabled = True
    if cutlass.const_expr(mTailEnable is not None):
        enabled = cutlass.Int32(mTailEnable[0]) != cutlass.Int32(0)
    if cutlass.const_expr(mItemLimit is not None):
        enabled = enabled and (seq * cutlass.Int32(HO) + h < cutlass.Int32(mItemLimit[1]))
    if cutlass.const_expr(mSeqMap is not None):
        enabled = enabled and mapped
    if enabled:
        if one_piece:
            if cutlass.const_expr(walk_state and emit_states):
                for rr in cutlass.range_constexpr(walk_own_rows):
                    seed_row = row_group * cutlass.Int32(walk_group_rows) + k_warp * cutlass.Int32(walk_own_rows) + cutlass.Int32(rr)
                    if cutlass.const_expr(has_seed):
                        seed_state_row = row0 + seed_row
                        seed_offset = (
                            cutlass.Int64(seed_seq) * cutlass.Int64(mSeed.stride[0])
                            + cutlass.Int64(h) * cutlass.Int64(mSeed.stride[1])
                            + cutlass.Int64(seed_state_row) * cutlass.Int64(mSeed.stride[2])
                            + cutlass.Int64(col0)
                        )
                        seed_iter = mSeed.iterator
                        seed_addr = seed_iter.toint() + seed_offset * cutlass.Int64(mSeed.element_type.width // 8)
                        if cutlass.const_expr(mSeed.element_type == cutlass.Float32):
                            if cutlass.const_expr(cols_per_lane == 2):
                                seed_vals = list(ld_global_v2(seed_addr, cutlass.Float32))
                            else:
                                seed_vals = [x for q in range(cols_per_lane // 4) for x in ld_global_v4(seed_addr + cutlass.Int64(16 * q), cutlass.Float32)]
                        elif cutlass.const_expr(mSeed.element_type.width == 8):
                            seed_vals = [mSeed[seed_seq, h, seed_state_row, col0 + cutlass.Int32(c)].to(cutlass.Float32) for c in range(cols_per_lane)]
                        else:
                            if cutlass.const_expr(cols_per_lane == 2):
                                seed_words = [ld_global(seed_addr, cutlass.Int32)]
                            elif cutlass.const_expr(cols_per_lane == 4):
                                seed_words = list(ld_global_v2(seed_addr, cutlass.Int32))
                            else:
                                seed_words = [w for q in range(cols_per_lane // 8) for w in ld_global_v4(seed_addr + cutlass.Int64(16 * q), cutlass.Int32)]
                            seed_vals = [x for word in seed_words for x in f16x2_to_f32(word, dtype=mSeed.element_type)]
                    else:
                        seed_vals = [cutlass.Float32(0.0)] * cols_per_lane
                    if cutlass.const_expr(mStart is not None):
                        seed_vals = fp32_row(mStart, seed_seq, h, row0 + seed_row, col0, cols_per_lane)
                    if cutlass.const_expr(mSeqMap is not None):
                        seed_vals = [seed_vals[c] + plus_zero for c in range(cols_per_lane)]
                    for c in cutlass.range_constexpr(cols_per_lane):
                        cur[rr * cols_per_lane + c] = seed_vals[c]
                    if cutlass.const_expr(mComposed is not None):
                        composed_offset = (
                            cutlass.Int64(h) * cutlass.Int64(mComposed.stride[1])
                            + cutlass.Int64(row0 + seed_row) * cutlass.Int64(mComposed.stride[2])
                            + cutlass.Int64(col0)
                        )
                        composed_addr = mComposed.iterator.toint() + composed_offset * cutlass.Int64(4)
                        composed_vals = []
                        if cutlass.const_expr(cols_per_lane == 2):
                            composed_vals = list(ld_global_v2(composed_addr, cutlass.Float32))
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                composed_vals = composed_vals + list(ld_global_v4(composed_addr + cutlass.Int64(16 * q), cutlass.Float32))
                        for c in cutlass.range_constexpr(cols_per_lane):
                            cur[rr * cols_per_lane + c] = composed_vals[c] if is_boundary else cur[rr * cols_per_lane + c]
                    seed_x_row = row0 + seed_row
                    seed_x_offset = (
                        cutlass.Int64(x_base) * cutlass.Int64(mX.stride[0])
                        + cutlass.Int64(state_h) * cutlass.Int64(mX.stride[1])
                        + cutlass.Int64(seed_x_row) * cutlass.Int64(mX.stride[2])
                        + cutlass.Int64(col0)
                    )
                    seed_x_iter = mX.iterator
                    seed_x_addr = seed_x_iter.toint() + seed_x_offset * cutlass.Int64(mX.element_type.width // 8)
                    seed_x_vals = [cur[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                    if cutlass.const_expr(cols_per_lane == 2):
                        st_global_v2(seed_x_addr, seed_x_vals, cutlass.Float32)
                    else:
                        for q in cutlass.range_constexpr(cols_per_lane // 4):
                            st_global_v4(seed_x_addr + cutlass.Int64(16 * q), seed_x_vals[4 * q : 4 * q + 4], cutlass.Float32)
        else:
            # ---- seeds --------------------------------------------------------------------------------
            for rr in cutlass.range_constexpr(walk_own_rows):
                seed_row = row_group * cutlass.Int32(walk_group_rows) + k_warp * cutlass.Int32(walk_own_rows) + cutlass.Int32(rr)
                if cutlass.const_expr(has_seed):
                    seed_state_row = row0 + seed_row
                    seed_offset = (
                        cutlass.Int64(seed_seq) * cutlass.Int64(mSeed.stride[0])
                        + cutlass.Int64(h) * cutlass.Int64(mSeed.stride[1])
                        + cutlass.Int64(seed_state_row) * cutlass.Int64(mSeed.stride[2])
                        + cutlass.Int64(col0)
                    )
                    seed_iter = mSeed.iterator
                    seed_addr = seed_iter.toint() + seed_offset * cutlass.Int64(mSeed.element_type.width // 8)
                    if cutlass.const_expr(mSeed.element_type == cutlass.Float32):
                        if cutlass.const_expr(cols_per_lane == 2):
                            seed_vals = list(ld_global_v2(seed_addr, cutlass.Float32))
                        else:
                            seed_vals = [x for q in range(cols_per_lane // 4) for x in ld_global_v4(seed_addr + cutlass.Int64(16 * q), cutlass.Float32)]
                    elif cutlass.const_expr(mSeed.element_type.width == 8):
                        seed_vals = [mSeed[seed_seq, h, seed_state_row, col0 + cutlass.Int32(c)].to(cutlass.Float32) for c in range(cols_per_lane)]
                    else:
                        if cutlass.const_expr(cols_per_lane == 2):
                            seed_words = [ld_global(seed_addr, cutlass.Int32)]
                        elif cutlass.const_expr(cols_per_lane == 4):
                            seed_words = list(ld_global_v2(seed_addr, cutlass.Int32))
                        else:
                            seed_words = [w for q in range(cols_per_lane // 8) for w in ld_global_v4(seed_addr + cutlass.Int64(16 * q), cutlass.Int32)]
                        seed_vals = [x for word in seed_words for x in f16x2_to_f32(word, dtype=mSeed.element_type)]
                else:
                    seed_vals = [cutlass.Float32(0.0)] * cols_per_lane
                if cutlass.const_expr(mStart is not None):
                    seed_vals = [cutlass.Float32(0.0) if first_piece else seed_vals[c] for c in range(cols_per_lane)]
                    start_vals = fp32_row(mStart, seed_seq, h, row0 + seed_row, col0, cols_per_lane)
                    for c in cutlass.range_constexpr(cols_per_lane):
                        start[rr * cols_per_lane + c] = start_vals[c]
                if cutlass.const_expr(mSeqMap is not None):
                    seed_vals = [seed_vals[c] + plus_zero for c in range(cols_per_lane)]
                for c in cutlass.range_constexpr(cols_per_lane):
                    cur[rr * cols_per_lane + c] = seed_vals[c]
                if cutlass.const_expr(mComposed is not None):
                    composed_offset = (
                        cutlass.Int64(h) * cutlass.Int64(mComposed.stride[1])
                        + cutlass.Int64(row0 + seed_row) * cutlass.Int64(mComposed.stride[2])
                        + cutlass.Int64(col0)
                    )
                    composed_addr = mComposed.iterator.toint() + composed_offset * cutlass.Int64(4)
                    composed_vals = []
                    if cutlass.const_expr(cols_per_lane == 2):
                        composed_vals = list(ld_global_v2(composed_addr, cutlass.Float32))
                    else:
                        for q in cutlass.range_constexpr(cols_per_lane // 4):
                            composed_vals = composed_vals + list(ld_global_v4(composed_addr + cutlass.Int64(16 * q), cutlass.Float32))
                    for c in cutlass.range_constexpr(cols_per_lane):
                        cur[rr * cols_per_lane + c] = composed_vals[c] if is_boundary else cur[rr * cols_per_lane + c]
                seed_walk_ptr = sWalk.data_ptr(seed_row * K + col0)
                seed_walk_vals = [cur[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                if cutlass.const_expr(cols_per_lane == 2):
                    st_shared_v2(seed_walk_ptr, seed_walk_vals, cutlass.Float32)
                else:
                    for q in cutlass.range_constexpr(cols_per_lane // 4):
                        st_shared_v4(seed_walk_ptr + 4 * q, seed_walk_vals[4 * q : 4 * q + 4], cutlass.Float32)
            if cutlass.const_expr(emit_summary):
                for rr in cutlass.range_constexpr(product_own_rows):
                    seed_row = row_group * cutlass.Int32(product_group_rows) + k_warp * cutlass.Int32(product_own_rows) + cutlass.Int32(rr)
                    for c in cutlass.range_constexpr(cols_per_lane):
                        cur_product[rr * cols_per_lane + c] = (
                            cutlass.Float32(1.0) if product_row0 + seed_row == col0 + cutlass.Int32(c) else cutlass.Float32(0.0)
                        )
                    seed_product_ptr = sProduct.data_ptr(seed_row * K + col0)
                    seed_product_vals = [cur_product[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                    if cutlass.const_expr(cols_per_lane == 2):
                        st_shared_v2(seed_product_ptr, seed_product_vals, cutlass.Float32)
                    else:
                        for q in cutlass.range_constexpr(cols_per_lane // 4):
                            st_shared_v4(seed_product_ptr + 4 * q, seed_product_vals[4 * q : 4 * q + 4], cutlass.Float32)
            # ---- the M staging offsets of this thread, the same for every slot ----------------------------
            m_dst_words = []
            m_src_elems = []
            for q in cutlass.range_constexpr(K * K // 4 // CHAIN_THREADS):
                chunk_id = tidx + cutlass.Int32(q * CHAIN_THREADS)
                m_row = chunk_id // cutlass.Int32(K // 4)
                m_chunk = chunk_id % cutlass.Int32(K // 4)
                m_dst_words.append(m_row * K + (m_chunk ^ ((m_row // cutlass.Int32(4)) % cutlass.Int32(8))) * cutlass.Int32(4))
                m_src_elems.append(cutlass.Int64(m_row) * cutlass.Int64(K) + cutlass.Int64(m_chunk) * cutlass.Int64(4))
            m_slot_elems = cutlass.Int64(HO // head_divisor) * cutlass.Int64(K * K)
            m_head_elems = cutlass.Int64(state_h) * cutlass.Int64(K * K)
            x_row_addrs = []
            h_row_addrs = []
            x_slot_bytes = cutlass.Int64(0)
            h_slot_bytes = cutlass.Int64(0)
            if cutlass.const_expr(walk_state):
                h_slot_bytes = cutlass.Int64(mH.stride[0]) * cutlass.Int64(mH.element_type.width // 8)
                if cutlass.const_expr(emit_states):
                    x_slot_bytes = cutlass.Int64(mX.stride[0]) * cutlass.Int64(mX.element_type.width // 8)
                for rr in cutlass.range_constexpr(walk_own_rows):
                    row = row0 + row_group * cutlass.Int32(walk_group_rows) + k_warp * cutlass.Int32(walk_own_rows) + cutlass.Int32(rr)
                    h_row_addrs.append(
                        mH.iterator.toint()
                        + (cutlass.Int64(state_h) * cutlass.Int64(mH.stride[1]) + cutlass.Int64(row) * cutlass.Int64(mH.stride[2]) + cutlass.Int64(col0))
                        * cutlass.Int64(mH.element_type.width // 8)
                    )
                    if cutlass.const_expr(emit_states):
                        x_row_addrs.append(
                            mX.iterator.toint()
                            + (cutlass.Int64(state_h) * cutlass.Int64(mX.stride[1]) + cutlass.Int64(row) * cutlass.Int64(mX.stride[2]) + cutlass.Int64(col0))
                            * cutlass.Int64(mX.element_type.width // 8)
                        )
            first_step = cutlass.Int32(0) if cutlass.const_expr(not reverse) else count - cutlass.Int32(1)
            steps = count if cutlass.const_expr(walk_last) else count - cutlass.Int32(1)
            first_buf_words = cutlass.Int32(0)
            first_slot_elems = cutlass.Int64(summary_base + first_step) * m_slot_elems + m_head_elems
            for q in cutlass.range_constexpr(K * K // 4 // CHAIN_THREADS):
                nvvm.cp_async_shared_global(
                    sM.data_ptr(first_buf_words + m_dst_words[q]), mM.iterator + first_slot_elems + m_src_elems[q], 16, nvvm.LoadCacheModifier.CG
                )
            cp_async_commit()

            # ---- walk ---------------------------------------------------------------------------------
            i = cutlass.Int32(0)
            while i < steps:
                step = i if cutlass.const_expr(not reverse) else count - cutlass.Int32(1) - i
                if cutlass.const_expr(walk_state):
                    x_slot_off = cutlass.Int64(x_base + step) * x_slot_bytes
                    h_slot_off = cutlass.Int64(summary_base + step) * h_slot_bytes
                    for rr in cutlass.range_constexpr(walk_own_rows):
                        h_addr = h_row_addrs[rr] + h_slot_off
                        if cutlass.const_expr(emit_states):
                            x_addr = x_row_addrs[rr] + x_slot_off
                            x_vals = [cur[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                            if cutlass.const_expr(mStart is not None):
                                x_vals = [start[rr * cols_per_lane + c] if i == cutlass.Int32(0) else x_vals[c] for c in range(cols_per_lane)]
                            if cutlass.const_expr(cols_per_lane == 2):
                                h_vals = list(load_summary_store_state(h_addr, x_addr, x_vals, 2))
                            else:
                                h_vals = []
                                for q in cutlass.range_constexpr(cols_per_lane // 4):
                                    h_vals += list(
                                        load_summary_store_state(h_addr + cutlass.Int64(16 * q), x_addr + cutlass.Int64(16 * q), x_vals[4 * q : 4 * q + 4], 4)
                                    )
                        elif cutlass.const_expr(cols_per_lane == 2):
                            h_vals = list(ld_global_v2(h_addr, cutlass.Float32))
                        else:
                            h_vals = [x for q in range(cols_per_lane // 4) for x in ld_global_v4(h_addr + cutlass.Int64(16 * q), cutlass.Float32)]
                        if cutlass.const_expr(mLen0 is not None):
                            h_vals = [start[rr * cols_per_lane + c] if (i == cutlass.Int32(0) and apart) else h_vals[c] for c in range(cols_per_lane)]
                        for c in cutlass.range_constexpr(cols_per_lane):
                            piece_h[rr * cols_per_lane + c] = h_vals[c]
                if i + cutlass.Int32(1) < steps:
                    next_step = step + cutlass.Int32(1) if cutlass.const_expr(not reverse) else step - cutlass.Int32(1)
                    next_buf_words = ((i + cutlass.Int32(1)) % cutlass.Int32(CHAIN_M_BUFFERS)) * cutlass.Int32(m_words)
                    next_slot_elems = cutlass.Int64(summary_base + next_step) * m_slot_elems + m_head_elems
                    for q in cutlass.range_constexpr(K * K // 4 // CHAIN_THREADS):
                        nvvm.cp_async_shared_global(
                            sM.data_ptr(next_buf_words + m_dst_words[q]), mM.iterator + next_slot_elems + m_src_elems[q], 16, nvvm.LoadCacheModifier.CG
                        )
                    cp_async_commit()
                    cp_async_wait(1)
                else:
                    cp_async_wait(0)
                nvvm.barrier_cta_sync()
                buf_words = (i % cutlass.Int32(CHAIN_M_BUFFERS)) * cutlass.Int32(m_words)

                # ---- one sweep over the k tiles feeds both accumulations -------------------------
                if cutlass.const_expr(walk_state):
                    for j in cutlass.range_constexpr(walk_group_rows * cols_per_lane):
                        acc[j] = cutlass.Float32(0.0)
                if cutlass.const_expr(emit_summary):
                    for j in cutlass.range_constexpr(product_group_rows * cols_per_lane):
                        acc_product[j] = cutlass.Float32(0.0)
                for tile in cutlass.range_constexpr(tiles):
                    k0 = k_warp * cutlass.Int32(k_slice) + cutlass.Int32(tile * CHAIN_K_TILE)
                    if cutlass.const_expr(transpose):
                        for c in cutlass.range_constexpr(cols_per_lane):
                            m_row = col0 + cutlass.Int32(c)
                            m_vals = []
                            for v in cutlass.range_constexpr(CHAIN_K_TILE // 4):
                                m_col = k0 + cutlass.Int32(4 * v)
                                m_chunk = m_col // cutlass.Int32(4)
                                m_ptr = sM.data_ptr(
                                    buf_words
                                    + (m_row * K + (m_chunk ^ ((m_row // cutlass.Int32(4)) % cutlass.Int32(8))) * cutlass.Int32(4))
                                    + m_col % cutlass.Int32(4)
                                )
                                m_vals += list(ld_shared_v4(m_ptr, cutlass.Float32))
                            for kk in cutlass.range_constexpr(CHAIN_K_TILE):
                                m_tile[kk * cols_per_lane + c] = m_vals[kk]
                    else:
                        for kk in cutlass.range_constexpr(CHAIN_K_TILE):
                            m_row = k0 + cutlass.Int32(kk)
                            m_vals = []
                            for v in cutlass.range_constexpr(cols_per_lane // min(4, cols_per_lane)):
                                m_col = col0 + cutlass.Int32(min(4, cols_per_lane) * v)
                                m_chunk = m_col // cutlass.Int32(4)
                                m_ptr = sM.data_ptr(
                                    buf_words
                                    + (m_row * K + (m_chunk ^ ((m_row // cutlass.Int32(4)) % cutlass.Int32(8))) * cutlass.Int32(4))
                                    + m_col % cutlass.Int32(4)
                                )
                                if cutlass.const_expr(cols_per_lane >= 4):
                                    m_vals += list(ld_shared_v4(m_ptr, cutlass.Float32))
                                else:
                                    m_vals += list(ld_shared_v2(m_ptr, cutlass.Float32))
                            for c in cutlass.range_constexpr(cols_per_lane):
                                m_tile[kk * cols_per_lane + c] = m_vals[c]
                    # packed fma pairs (c, c + 1) where the pair sits in one 16-byte M load (the row-major read); the
                    # transposed read gathers c and c + 1 from different loads, so it keeps the scalar fma
                    if cutlass.const_expr(walk_state):
                        for r in cutlass.range_constexpr(walk_group_rows):
                            op_row = row_group * cutlass.Int32(walk_group_rows) + cutlass.Int32(r)
                            for kq in cutlass.range_constexpr(CHAIN_K_TILE // 4):
                                x4 = ld_shared_v4(sWalk.data_ptr(op_row * K + k0 + cutlass.Int32(4 * kq)), cutlass.Float32)
                                for e in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(transpose):
                                        for c in cutlass.range_constexpr(cols_per_lane):
                                            acc[r * cols_per_lane + c] = cute.math.fma(
                                                x4[e], m_tile[(4 * kq + e) * cols_per_lane + c], acc[r * cols_per_lane + c]
                                            )
                                    else:
                                        for c in cutlass.range_constexpr(0, cols_per_lane, 2):
                                            acc[r * cols_per_lane + c], acc[r * cols_per_lane + c + 1] = ffma2(
                                                x4[e],
                                                x4[e],
                                                m_tile[(4 * kq + e) * cols_per_lane + c],
                                                m_tile[(4 * kq + e) * cols_per_lane + c + 1],
                                                acc[r * cols_per_lane + c],
                                                acc[r * cols_per_lane + c + 1],
                                            )
                    if cutlass.const_expr(emit_summary):
                        for r in cutlass.range_constexpr(product_group_rows):
                            op_row = row_group * cutlass.Int32(product_group_rows) + cutlass.Int32(r)
                            for kq in cutlass.range_constexpr(CHAIN_K_TILE // 4):
                                x4 = ld_shared_v4(sProduct.data_ptr(op_row * K + k0 + cutlass.Int32(4 * kq)), cutlass.Float32)
                                for e in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(transpose):
                                        for c in cutlass.range_constexpr(cols_per_lane):
                                            acc_product[r * cols_per_lane + c] = cute.math.fma(
                                                x4[e], m_tile[(4 * kq + e) * cols_per_lane + c], acc_product[r * cols_per_lane + c]
                                            )
                                    else:
                                        for c in cutlass.range_constexpr(0, cols_per_lane, 2):
                                            acc_product[r * cols_per_lane + c], acc_product[r * cols_per_lane + c + 1] = ffma2(
                                                x4[e],
                                                x4[e],
                                                m_tile[(4 * kq + e) * cols_per_lane + c],
                                                m_tile[(4 * kq + e) * cols_per_lane + c + 1],
                                                acc_product[r * cols_per_lane + c],
                                                acc_product[r * cols_per_lane + c + 1],
                                            )

                # ---- slice partials ------------------------------------------------------------------
                if cutlass.const_expr(walk_state):
                    for r in cutlass.range_constexpr(walk_group_rows):
                        op_row = row_group * cutlass.Int32(walk_group_rows) + cutlass.Int32(r)
                        part_ptr = sPart.data_ptr((k_warp * cutlass.Int32(part_rows) + op_row) * K + col0)
                        part_vals = [acc[r * cols_per_lane + c] for c in range(cols_per_lane)]
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_shared_v2(part_ptr, part_vals, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_shared_v4(part_ptr + 4 * q, part_vals[4 * q : 4 * q + 4], cutlass.Float32)
                if cutlass.const_expr(emit_summary):
                    for r in cutlass.range_constexpr(product_group_rows):
                        op_row = row_group * cutlass.Int32(product_group_rows) + cutlass.Int32(r)
                        part_ptr = sPart.data_ptr((k_warp * cutlass.Int32(part_rows) + cutlass.Int32(rows) + op_row) * K + col0)
                        part_vals = [acc_product[r * cols_per_lane + c] for c in range(cols_per_lane)]
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_shared_v2(part_ptr, part_vals, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_shared_v4(part_ptr + 4 * q, part_vals[4 * q : 4 * q + 4], cutlass.Float32)
                nvvm.barrier_cta_sync()

                # ---- owned rows: H_j plus the four slice partials in slice order ---------------------
                if cutlass.const_expr(walk_state):
                    for rr in cutlass.range_constexpr(walk_own_rows):
                        op_row = row_group * cutlass.Int32(walk_group_rows) + k_warp * cutlass.Int32(walk_own_rows) + cutlass.Int32(rr)
                        total = [piece_h[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                        for w2 in cutlass.range_constexpr(CHAIN_K_WARPS):
                            part_ptr = sPart.data_ptr((cutlass.Int32(w2 * part_rows) + op_row) * K + col0)
                            if cutlass.const_expr(cols_per_lane == 2):
                                part = list(ld_shared_v2(part_ptr, cutlass.Float32))
                            else:
                                part = [x for q in range(cols_per_lane // 4) for x in ld_shared_v4(part_ptr + 4 * q, cutlass.Float32)]
                            if cutlass.const_expr(zero_entry):
                                for c in cutlass.range_constexpr(cols_per_lane):
                                    part[c] = part[c] if i > cutlass.Int32(0) else cutlass.Float32(0.0)
                            if cutlass.const_expr(mStart is not None):
                                for c in cutlass.range_constexpr(cols_per_lane):
                                    part[c] = part[c] if (i > cutlass.Int32(0) or not first_piece) else cutlass.Float32(0.0)
                            for c in cutlass.range_constexpr(0, cols_per_lane, 2):
                                total[c], total[c + 1] = fadd2(total[c], total[c + 1], part[c], part[c + 1])
                        for c in cutlass.range_constexpr(cols_per_lane):
                            cur[rr * cols_per_lane + c] = total[c]
                        walk_ptr = sWalk.data_ptr(op_row * K + col0)
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_shared_v2(walk_ptr, total, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_shared_v4(walk_ptr + 4 * q, total[4 * q : 4 * q + 4], cutlass.Float32)
                if cutlass.const_expr(emit_summary):
                    for rr in cutlass.range_constexpr(product_own_rows):
                        op_row = row_group * cutlass.Int32(product_group_rows) + k_warp * cutlass.Int32(product_own_rows) + cutlass.Int32(rr)
                        total = [cutlass.Float32(0.0) for c in range(cols_per_lane)]
                        for w2 in cutlass.range_constexpr(CHAIN_K_WARPS):
                            part_ptr = sPart.data_ptr((cutlass.Int32(w2 * part_rows) + cutlass.Int32(rows) + op_row) * K + col0)
                            if cutlass.const_expr(cols_per_lane == 2):
                                part = list(ld_shared_v2(part_ptr, cutlass.Float32))
                            else:
                                part = [x for q in range(cols_per_lane // 4) for x in ld_shared_v4(part_ptr + 4 * q, cutlass.Float32)]
                            for c in cutlass.range_constexpr(0, cols_per_lane, 2):
                                total[c], total[c + 1] = fadd2(total[c], total[c + 1], part[c], part[c + 1])
                        for c in cutlass.range_constexpr(cols_per_lane):
                            cur_product[rr * cols_per_lane + c] = total[c]
                        product_ptr = sProduct.data_ptr(op_row * K + col0)
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_shared_v2(product_ptr, total, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_shared_v4(product_ptr + 4 * q, total[4 * q : 4 * q + 4], cutlass.Float32)
                nvvm.barrier_cta_sync()
                i = i + cutlass.Int32(1)

            # ---- the last slot's entry state ----------------------------------------------------------
            if cutlass.const_expr(walk_state and emit_states and not walk_last):
                last_step = steps if cutlass.const_expr(not reverse) else cutlass.Int32(0)
                last_slot_off = cutlass.Int64(x_base + last_step) * x_slot_bytes
                for rr in cutlass.range_constexpr(walk_own_rows):
                    x_addr = x_row_addrs[rr] + last_slot_off
                    x_vals = [cur[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                    if cutlass.const_expr(cols_per_lane == 2):
                        st_global_v2(x_addr, x_vals, cutlass.Float32)
                    else:
                        for q in cutlass.range_constexpr(cols_per_lane // 4):
                            st_global_v4(x_addr + cutlass.Int64(16 * q), x_vals[4 * q : 4 * q + 4], cutlass.Float32)
                    if cutlass.const_expr(mStart is not None):
                        # the piece the call leaves open starts from this state
                        open_row = row0 + row_group * cutlass.Int32(walk_group_rows) + k_warp * cutlass.Int32(walk_own_rows) + cutlass.Int32(rr)
                        open_addr = fp32_row_address(mSeed, seed_seq, h, open_row, col0)
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_global_v2(open_addr, x_vals, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_global_v4(open_addr + cutlass.Int64(16 * q), x_vals[4 * q : 4 * q + 4], cutlass.Float32)

            # ---- epilogue -----------------------------------------------------------------------------
            if cutlass.const_expr(has_tail):
                for rr in cutlass.range_constexpr(walk_own_rows):
                    out_row = row0 + row_group * cutlass.Int32(walk_group_rows) + k_warp * cutlass.Int32(walk_own_rows) + cutlass.Int32(rr)
                    tail_offset = (
                        cutlass.Int64(seq) * cutlass.Int64(mTail.stride[0])
                        + cutlass.Int64(h) * cutlass.Int64(mTail.stride[1])
                        + cutlass.Int64(out_row) * cutlass.Int64(mTail.stride[2])
                        + cutlass.Int64(col0)
                    )
                    tail_iter = mTail.iterator
                    tail_addr = tail_iter.toint() + tail_offset * cutlass.Int64(mTail.element_type.width // 8)
                    tail_vals = [cur[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                    if cutlass.const_expr(mTail.element_type == cutlass.Float32):
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_global_v2(tail_addr, tail_vals, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_global_v4(tail_addr + cutlass.Int64(16 * q), tail_vals[4 * q : 4 * q + 4], cutlass.Float32)
                    else:
                        tail_words = [fp32_to_fp16(tail_vals[2 * p], tail_vals[2 * p + 1], dtype=mTail.element_type) for p in range(cols_per_lane // 2)]
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_global(tail_addr, tail_words[0], cutlass.Int32)
                        elif cutlass.const_expr(cols_per_lane == 4):
                            st_global_v2(tail_addr, tail_words, cutlass.Int32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 8):
                                st_global_v4(tail_addr + cutlass.Int64(16 * q), tail_words[4 * q : 4 * q + 4], cutlass.Int32)
            if cutlass.const_expr(emit_summary):
                for rr in cutlass.range_constexpr(product_own_rows):
                    out_row = product_row0 + row_group * cutlass.Int32(product_group_rows) + k_warp * cutlass.Int32(product_own_rows) + cutlass.Int32(rr)
                    summary_m_addr = mSummaryM.iterator.toint() + (
                        ((cutlass.Int64(seq) * cutlass.Int64(HO) + cutlass.Int64(h)) * cutlass.Int64(K) + cutlass.Int64(out_row)) * cutlass.Int64(K)
                        + cutlass.Int64(col0)
                    ) * cutlass.Int64(mSummaryM.element_type.width // 8)
                    summary_vals = [cur_product[rr * cols_per_lane + c] for c in range(cols_per_lane)]
                    if cutlass.const_expr(mSummaryM.element_type == cutlass.Float32):
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_global_v2(summary_m_addr, summary_vals, cutlass.Float32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 4):
                                st_global_v4(summary_m_addr + cutlass.Int64(16 * q), summary_vals[4 * q : 4 * q + 4], cutlass.Float32)
                    else:
                        summary_words = [
                            fp32_to_fp16(summary_vals[2 * p], summary_vals[2 * p + 1], dtype=mSummaryM.element_type) for p in range(cols_per_lane // 2)
                        ]
                        if cutlass.const_expr(cols_per_lane == 2):
                            st_global(summary_m_addr, summary_words[0], cutlass.Int32)
                        elif cutlass.const_expr(cols_per_lane == 4):
                            st_global_v2(summary_m_addr, summary_words, cutlass.Int32)
                        else:
                            for q in cutlass.range_constexpr(cols_per_lane // 8):
                                st_global_v4(summary_m_addr + cutlass.Int64(16 * q), summary_words[4 * q : 4 * q + 4], cutlass.Int32)


@cute.jit
def launch_state_chain(
    heads_out: cutlass.Int32,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    pieces: cutlass.Int32,
    reverse: cutlass.Constexpr[bool],
    transpose: cutlass.Constexpr[bool],
    has_seed: cutlass.Constexpr[bool],
    has_tail: cutlass.Constexpr[bool],
    emit_summary: cutlass.Constexpr[bool],
    emit_states: cutlass.Constexpr[bool],
    num_seqs: cutlass.Int32,
    mH: cute.Tensor | None,
    mM: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    mTail: cute.Tensor | None,
    mSummaryM: cute.Tensor | None,
    mMainRows: cute.Tensor | None,
    mSeedIndices: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    stream: cuda.CUstream,
    mTailEnable: cute.Tensor | None = None,
    mItemLimit: cute.Tensor | None = None,
    first_head_lo=None,
    head_divisor: cutlass.Constexpr[int] = 1,
    head_phase: cutlass.Int32 = 0,
    seed_start: cutlass.Constexpr[bool] = False,
    inner_slots: cutlass.Constexpr[bool] = False,
    mStart: cute.Tensor | None = None,
    mPos0: cute.Tensor | None = None,
    mSeqMap: cute.Tensor | None = None,
    mLen0: cute.Tensor | None = None,
    apart_end: cutlass.Constexpr[int] = 0,
) -> None:
    slices = cutlass.const_expr(dim_v // rows)
    grid = (num_seqs, heads_out // head_divisor, slices)
    if cutlass.const_expr(first_head_lo is not None):
        grid = (num_seqs * (heads_out // head_divisor) - first_head_lo, 1, slices)
    frost_state_chain(
        heads_out,
        dim_v,
        dim_k,
        rows,
        pieces,
        reverse,
        transpose,
        has_seed,
        has_tail,
        emit_summary,
        emit_states,
        num_seqs,
        mH,
        mM,
        mX,
        mSeed,
        mTail,
        mSummaryM,
        mMainRows,
        mSeedIndices,
        mComposed,
        mTailEnable,
        mItemLimit,
        first_head_lo,
        head_divisor,
        head_phase,
        seed_start,
        inner_slots,
        mStart,
        mPos0,
        mSeqMap,
        mLen0,
        apart_end,
    ).launch(grid=grid, block=(CHAIN_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


state_chain_cache = {}


class CompiledStateChain(NamedTuple):
    """Build-time facts of one state-chain launch, produced by :func:`build_state_chain`."""

    compiled: object
    heads_out: int
    dim_v: int
    dim_k: int
    pieces: int
    rows_per_cta: int
    reverse: bool
    transpose: bool
    has_seed: bool
    has_tail: bool
    emit_summary: bool
    emit_states: bool
    filled_only: bool
    seed_dtype: str
    tail_dtype: str
    summary_dtype: str
    device: int
    has_seed_indices: bool
    has_composed: bool = False


def chain_rows_per_cta(dim_v, dim_k, num_seqs, heads_out, num_sm):
    """Rows of the state per chain CTA: ``dim_v // 16`` (16 CTAs per (sequence, head)) when that grid still fits
    the SMs and every warp keeps a whole row of the state and of the M product, else ``dim_v // 8``."""
    rows = dim_v // 16
    if num_seqs * heads_out * 16 <= num_sm and rows >= CHAIN_WARPS and dim_k * rows // dim_v >= CHAIN_WARPS:
        return rows
    return dim_v // 8


def build_state_chain(
    *,
    heads_out,
    dim_v,
    dim_k,
    pieces,
    rows_per_cta=None,
    reverse,
    transpose,
    has_seed,
    has_tail,
    emit_summary,
    emit_states=True,
    filled_only=False,
    seed_dtype="float32",
    tail_dtype="float32",
    summary_dtype="float32",
    device,
    opt_level,
    has_seed_indices=False,
    has_composed=False,
) -> CompiledStateChain:
    """Compile (cached per state geometry, flags, dtypes, device and ``opt_level``, the family's main-kernel level so the
    standalone chain is the one its hosts nest; ``heads_out`` and ``pieces`` are launch arguments and
    every tensor's layout is dynamic) the chain over ``pieces`` slots per sequence, ``rows_per_cta``
    state rows per CTA (default ``dim_v // 8``).  ``reverse`` walks the slots last to first and ``transpose`` reads each
    ``M`` as its transpose (the intra-GPU backward sets both; a fold over backward summaries, whose transitions are already
    transposed, sets ``reverse`` alone).  ``emit_states`` stores every slot's entry state into ``X``; off, no ``X`` is bound
    and the walk exists for ``tail`` alone.  ``filled_only`` binds the piece table's ``main_rows``; without ``has_tail``
    and ``emit_summary`` one-slot sequences receive the seed copy and only multi-piece sequences are summarized, with
    either every filled slot carries a summary and the tail / product come out of the one-slot walk too.
    ``summary_dtype`` is the dtype of ``summary_m`` (fp32 or bf16, round to nearest even); ``has_seed_indices`` binds an int32
    ``[num_seqs]`` table naming the row of ``seed`` each sequence reads."""
    HO, V, K, P = int(heads_out), int(dim_v), int(dim_k), int(pieces)
    rows = V // 8 if rows_per_cta is None else int(rows_per_cta)
    walk_state = bool(has_seed or has_tail or not emit_summary)
    if walk_state and not (has_tail or emit_states):
        raise ValueError("build_state_chain: a walked state needs a consumer, has_tail or emit_states")
    seed_name = dtype_name(seed_dtype) if has_seed else "float32"
    tail_name = dtype_name(tail_dtype) if has_tail else "float32"
    summary_name = dtype_name(summary_dtype) if emit_summary else "float32"
    key = (
        V,
        K,
        rows,
        bool(reverse),
        bool(transpose),
        bool(has_seed),
        bool(has_tail),
        bool(emit_summary),
        bool(emit_states),
        bool(filled_only),
        seed_name,
        tail_name,
        summary_name,
        int(device),
        int(opt_level),
        bool(has_seed_indices),
        bool(has_composed),
    )
    if key not in state_chain_cache:
        state_chain_cache[key] = cute.compile(
            launch_state_chain,
            cutlass.Int32(HO),
            V,
            K,
            rows,
            cutlass.Int32(P),
            bool(reverse),
            bool(transpose),
            bool(has_seed),
            bool(has_tail),
            bool(emit_summary),
            bool(emit_states),
            cutlass.Int32(1),
            from_dlpack(DeviceView(256, (1, HO, V, K), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3) if walk_state else None,
            from_dlpack(DeviceView(256, (1, HO, K, K), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            (
                from_dlpack(DeviceView(256, (1, HO, V, K), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if walk_state and emit_states
                else None
            ),
            from_dlpack(DeviceView(256, (1, HO, V, K), seed_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_seed else None,
            from_dlpack(DeviceView(256, (1, HO, V, K), tail_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_tail else None,
            (
                from_dlpack(DeviceView(256, (1, HO, K, K), summary_name, int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if emit_summary
                else None
            ),
            from_dlpack(DeviceView(256, (1,), "int32", int(device)), assumed_align=4).mark_layout_dynamic() if filled_only else None,
            from_dlpack(DeviceView(256, (1,), "int32", int(device)), assumed_align=4).mark_layout_dynamic() if has_seed_indices else None,
            from_dlpack(DeviceView(256, (1, HO, V, K), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3) if has_composed else None,
            cuda.CUstream(0),
            options=f"--enable-tvm-ffi --opt-level {int(opt_level)}",
        )
    return CompiledStateChain(
        state_chain_cache[key],
        HO,
        V,
        K,
        P,
        rows,
        bool(reverse),
        bool(transpose),
        bool(has_seed),
        bool(has_tail),
        bool(emit_summary),
        bool(emit_states),
        bool(filled_only),
        seed_name,
        tail_name,
        summary_name,
        int(device),
        bool(has_seed_indices),
        bool(has_composed),
    )


def run_state_chain(compiled: CompiledStateChain, num_seqs, H, M, X, seed, tail, summary_m, stream, main_rows=None, seed_indices=None, composed=None) -> None:
    """Chain ``num_seqs`` sequences: ``H`` / ``X`` fp32 ``[capacity, HO, V, K]``
    (``H`` None for a product-only chain, ``X`` None without ``emit_states``), ``M`` fp32 ``[capacity, HO, K, K]``,
    ``seed`` / ``tail`` ``[num_seqs, HO, V, K]`` and ``summary_m`` ``[num_seqs, HO, K, K]`` in their built dtypes (None when
    not built), the piece table's ``main_rows`` int32 ``[num_seqs + 1]`` when ``filled_only`` (the slots are then flat in
    sequence order, with capacity covering its filled slots; otherwise ``capacity = num_seqs * compiled.pieces``),
    ``seed_indices`` int32 ``[num_seqs]`` when built with ``has_seed_indices``, ``composed`` fp32 ``[1, HO, V, K]`` when built with
    ``has_composed`` (the context-parallel boundary sequence's entry state).
    H and X may be exactly the same FP32 view; this destroys H as each lane
    replaces its summary with the incoming state. Partial overlaps and aliasing
    M or the public seed/tail/product buffers are unsupported. The caller owns
    all buffers and keeps them live through completion on ``stream``; concurrent
    launches must not share writable storage. This prepared launch neither
    allocates nor compiles and may be captured in a CUDA Graph."""
    walk_state = compiled.has_seed or compiled.has_tail or not compiled.emit_summary
    compiled.compiled(
        int(compiled.heads_out),
        int(compiled.pieces),
        int(num_seqs),
        H if walk_state else None,
        M,
        X if walk_state and compiled.emit_states else None,
        seed if compiled.has_seed else None,
        tail if compiled.has_tail else None,
        summary_m if compiled.emit_summary else None,
        main_rows if compiled.filled_only else None,
        seed_indices if compiled.has_seed_indices else None,
        composed if compiled.has_composed else None,
        cuda.CUstream(int(stream)),
    )


frost_state_chain.set_name_prefix("cudnn", remove_cutlass_symbol=False)


# ---- scalar-transition chain (Mamba-2: the transition of a piece is one decay product per head) ------------------


@cute.kernel
def frost_scalar_state_chain(
    heads_out: cutlass.Int32,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    pieces: cutlass.Int32,
    has_seed: cutlass.Constexpr[bool],
    reverse: cutlass.Constexpr[bool],
    has_tail: cutlass.Constexpr[bool],
    emit_states: cutlass.Constexpr[bool],
    mH: cute.Tensor,
    mTransition: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    mTail: cute.Tensor | None,
    mMainRows: cute.Tensor | None,
    mSeedIndices: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    mTailEnable: cute.Tensor | None = None,
    mTransitionOut: cute.Tensor | None = None,
    first_head_lo=None,
):
    """CTA ``(seq, h, c)`` chains rows ``[c * rows, (c + 1) * rows)`` of the state over the sequence's filled slots
    ``main_rows[seq] // HO .. main_rows[seq + 1] // HO`` (the piece table), or without ``mMainRows`` over the fixed grid
    ``seq * pieces + j``.  Forward: ``X[first] = seed`` (zero without one) and ``X[j + 1] = gamma[j] X[j] + H[j]``, every
    slot's incoming state.  ``reverse`` (the backward chain): ``X[last] = seed`` and ``X[j - 1] = gamma[j] X[j] + H[j]``
    with ``H`` the per-slot gradient summaries, every slot's outgoing gradient.  ``emit_states`` stores those entry
    values into ``X``; ``has_tail`` also folds the last slot walked and stores the state beyond it into ``tail``.  A
    one-slot sequence receives the seed copy.  Every lane owns four consecutive state columns.
    The slots go ``CHAIN_BURST`` at a time (a sequence may hold more): every summary and
    transition of a burst is loaded before its walk, from one base address per tensor advanced by the slot stride, so the
    walk is the stores and packed fma steps with no round trip.
    ``H`` / ``X`` fp32 ``[slots, HO, V, K]``, ``mTransition`` fp32 ``[slots, HO]`` the log2 of each slot's decay product,
    ``seed`` / ``tail`` fp32 or 16-bit ``[num_seqs, HO, V, K]`` (``mSeedIndices`` names the seed row per sequence)."""
    K = cutlass.const_expr(dim_k)
    HO = heads_out
    n_vec = cutlass.const_expr(rows * K // 4)
    per_thread = cutlass.const_expr((n_vec + CHAIN_THREADS - 1) // CHAIN_THREADS)
    step_bytes = cutlass.const_expr(-4 if reverse else 4)

    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    bid = cute.arch.block_idx()
    seq = cutlass.Int32(bid[0])
    h = cutlass.Int32(bid[1])
    if cutlass.const_expr(first_head_lo is not None):
        chain_tile = seq + first_head_lo
        seq = chain_tile // cutlass.Int32(HO)
        h = chain_tile - seq * cutlass.Int32(HO)
    row0 = cutlass.Int32(bid[2]) * cutlass.Int32(rows)
    seed_seq = seq
    if cutlass.const_expr(mSeedIndices is not None):
        seed_seq = cutlass.Int32(mSeedIndices[seq])
    if cutlass.const_expr(mComposed is not None):
        boundary_seq = cutlass.Int32(cute.arch.grid_dim()[0]) - cutlass.Int32(1) if cutlass.const_expr(reverse) else cutlass.Int32(0)
        if cutlass.const_expr(reverse and first_head_lo is not None):
            boundary_seq = (boundary_seq + first_head_lo) // cutlass.Int32(HO)
        is_boundary = seq == boundary_seq

    enabled = True
    if cutlass.const_expr(mTailEnable is not None):
        enabled = cutlass.Int32(mTailEnable[0]) != cutlass.Int32(0)
    if enabled:
        # ---- walk bounds --------------------------------------------------------------------------
        first = seq * pieces
        count = pieces
        if cutlass.const_expr(mMainRows is not None):
            row_base = cutlass.Int32(mMainRows[seq])
            first = row_base // HO
            filled = (cutlass.Int32(mMainRows[seq + 1]) - row_base) // HO
            count = filled if filled > cutlass.Int32(0) else cutlass.Int32(1)
        slot0 = first + count - cutlass.Int32(1) if reverse else first

        # ---- one base address per tensor, advanced by the slot stride ----------------------------
        x_step = cutlass.Int64(0)
        if cutlass.const_expr(emit_states):
            x_step = cutlass.Int64(mX.stride[0]) * cutlass.Int64(step_bytes)
        h_step = cutlass.Int64(mH.stride[0]) * cutlass.Int64(step_bytes)
        transition_step = cutlass.Int64(mTransition.stride[0]) * cutlass.Int64(step_bytes)
        transition_base = mTransition.iterator.toint() + (
            cutlass.Int64(slot0) * cutlass.Int64(mTransition.stride[0]) + cutlass.Int64(h) * cutlass.Int64(mTransition.stride[1])
        ) * cutlass.Int64(4)
        x_base = []
        h_base = []
        for i in cutlass.range_constexpr(per_thread):
            vec = tidx + cutlass.Int32(i * CHAIN_THREADS)
            vec_owned = vec if vec < cutlass.Int32(n_vec) else cutlass.Int32(0)
            r = row0 + (vec_owned * cutlass.Int32(4)) // cutlass.Int32(K)
            c = (vec_owned * cutlass.Int32(4)) % cutlass.Int32(K)
            if cutlass.const_expr(emit_states):
                x_base.append(
                    mX.iterator.toint()
                    + (
                        cutlass.Int64(slot0) * cutlass.Int64(mX.stride[0])
                        + cutlass.Int64(h) * cutlass.Int64(mX.stride[1])
                        + cutlass.Int64(r) * cutlass.Int64(mX.stride[2])
                        + cutlass.Int64(c)
                    )
                    * cutlass.Int64(4)
                )
            h_base.append(
                mH.iterator.toint()
                + (
                    cutlass.Int64(slot0) * cutlass.Int64(mH.stride[0])
                    + cutlass.Int64(h) * cutlass.Int64(mH.stride[1])
                    + cutlass.Int64(r) * cutlass.Int64(mH.stride[2])
                    + cutlass.Int64(c)
                )
                * cutlass.Int64(4)
            )

        # ---- the seed: this lane's four columns of every owned row -------------------------------
        cur = cutlass.Array(cutlass.Float32, 4 * per_thread)
        for i in cutlass.range_constexpr(per_thread):
            vec = tidx + cutlass.Int32(i * CHAIN_THREADS)
            for e in cutlass.range_constexpr(4):
                cur[4 * i + e] = cutlass.Float32(0.0)
            if vec < cutlass.Int32(n_vec):
                r = row0 + (vec * cutlass.Int32(4)) // cutlass.Int32(K)
                c = (vec * cutlass.Int32(4)) % cutlass.Int32(K)
                if cutlass.const_expr(has_seed):
                    seed_offset = (
                        cutlass.Int64(seed_seq) * cutlass.Int64(mSeed.stride[0])
                        + cutlass.Int64(h) * cutlass.Int64(mSeed.stride[1])
                        + cutlass.Int64(r) * cutlass.Int64(mSeed.stride[2])
                        + cutlass.Int64(c)
                    )
                    seed_addr = mSeed.iterator.toint() + seed_offset * cutlass.Int64(mSeed.element_type.width // 8)
                    if cutlass.const_expr(mSeed.element_type == cutlass.Float32):
                        seed_vals = list(ld_global_v4(seed_addr, cutlass.Float32))
                    elif cutlass.const_expr(mSeed.element_type.width == 8):
                        seed_vals = [mSeed[seed_seq, h, r, c + cutlass.Int32(e)].to(cutlass.Float32) for e in range(4)]
                    else:
                        seed_words = list(ld_global_v2(seed_addr, cutlass.Int32))
                        seed_vals = [x for word in seed_words for x in f16x2_to_f32(word, dtype=mSeed.element_type)]
                    for e in cutlass.range_constexpr(4):
                        cur[4 * i + e] = seed_vals[e]
                if cutlass.const_expr(mComposed is not None):
                    composed_offset = (
                        cutlass.Int64(h) * cutlass.Int64(mComposed.stride[1]) + cutlass.Int64(r) * cutlass.Int64(mComposed.stride[2]) + cutlass.Int64(c)
                    )
                    composed_addr = mComposed.iterator.toint() + composed_offset * cutlass.Int64(4)
                    composed_vals = list(ld_global_v4(composed_addr, cutlass.Float32))
                    for e in cutlass.range_constexpr(4):
                        cur[4 * i + e] = composed_vals[e] if is_boundary else cur[4 * i + e]

        # ---- the slots in bursts of CHAIN_BURST: every summary and transition of the burst, then its walk ------
        # (the last slot's summary is folded only toward a tail, since no slot follows it)
        gamma = cutlass.Array(cutlass.Float32, CHAIN_BURST)
        summary = cutlass.Array(cutlass.Float32, 4 * per_thread * CHAIN_BURST)
        if cutlass.const_expr(mTransitionOut is not None):
            log2_product = cutlass.Array(cutlass.Float32, 1)
            log2_product[0] = cutlass.Float32(0.0)
        burst_first = cutlass.Int32(0)
        while burst_first < count:
            left = count - burst_first
            folded = left if cutlass.const_expr(has_tail) else left - cutlass.Int32(1)
            burst_x = cutlass.Int64(burst_first) * x_step
            burst_h = cutlass.Int64(burst_first) * h_step
            burst_transition = cutlass.Int64(burst_first) * transition_step
            for j in cutlass.range_constexpr(CHAIN_BURST):
                if cutlass.Int32(j) < folded:
                    gamma[j] = cute.math.exp2(
                        ld_global(transition_base + burst_transition + cutlass.Int64(j) * transition_step, cutlass.Float32), fastmath=True
                    )
                    if cutlass.const_expr(mTransitionOut is not None):
                        log2_product[0] = log2_product[0] + ld_global(transition_base + burst_transition + cutlass.Int64(j) * transition_step, cutlass.Float32)
                    for i in cutlass.range_constexpr(per_thread):
                        vec = tidx + cutlass.Int32(i * CHAIN_THREADS)
                        if vec < cutlass.Int32(n_vec):
                            summary_vals = ld_global_v4(h_base[i] + burst_h + cutlass.Int64(j) * h_step, cutlass.Float32)
                            for e in cutlass.range_constexpr(4):
                                summary[(j * per_thread + i) * 4 + e] = summary_vals[e]

            # ---- the walk: store this slot's incoming value, then fold its summary toward the next ---
            for j in cutlass.range_constexpr(CHAIN_BURST):
                if cutlass.Int32(j) < left:
                    if cutlass.const_expr(emit_states):
                        for i in cutlass.range_constexpr(per_thread):
                            vec = tidx + cutlass.Int32(i * CHAIN_THREADS)
                            if vec < cutlass.Int32(n_vec):
                                st_global_v4(x_base[i] + burst_x + cutlass.Int64(j) * x_step, [cur[4 * i + e] for e in range(4)], cutlass.Float32)
                    if cutlass.Int32(j) < folded:
                        for i in cutlass.range_constexpr(per_thread):
                            base = (j * per_thread + i) * 4
                            cur[4 * i], cur[4 * i + 1] = ffma2(gamma[j], gamma[j], cur[4 * i], cur[4 * i + 1], summary[base], summary[base + 1])
                            cur[4 * i + 2], cur[4 * i + 3] = ffma2(gamma[j], gamma[j], cur[4 * i + 2], cur[4 * i + 3], summary[base + 2], summary[base + 3])
            burst_first = burst_first + cutlass.Int32(CHAIN_BURST)

        # ---- the tail: the state beyond the last slot walked -------------------------------------
        if cutlass.const_expr(has_tail):
            for i in cutlass.range_constexpr(per_thread):
                vec = tidx + cutlass.Int32(i * CHAIN_THREADS)
                if vec < cutlass.Int32(n_vec):
                    r = row0 + (vec * cutlass.Int32(4)) // cutlass.Int32(K)
                    c = (vec * cutlass.Int32(4)) % cutlass.Int32(K)
                    tail_offset = (
                        cutlass.Int64(seq) * cutlass.Int64(mTail.stride[0])
                        + cutlass.Int64(h) * cutlass.Int64(mTail.stride[1])
                        + cutlass.Int64(r) * cutlass.Int64(mTail.stride[2])
                        + cutlass.Int64(c)
                    )
                    tail_addr = mTail.iterator.toint() + tail_offset * cutlass.Int64(mTail.element_type.width // 8)
                    tail_vals = [cur[4 * i + e] for e in range(4)]
                    if cutlass.const_expr(mTail.element_type == cutlass.Float32):
                        st_global_v4(tail_addr, tail_vals, cutlass.Float32)
                    else:
                        tail_words = [fp32_to_fp16(tail_vals[2 * p], tail_vals[2 * p + 1], dtype=mTail.element_type) for p in range(2)]
                        st_global_v2(tail_addr, tail_words, cutlass.Int32)
        if cutlass.const_expr(mTransitionOut is not None):
            if tidx == cutlass.Int32(0) and row0 == cutlass.Int32(0):
                mTransitionOut[seq, h] = log2_product[0].to(mTransitionOut.element_type)


@cute.jit
def launch_scalar_state_chain(
    heads_out: cutlass.Int32,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    pieces: cutlass.Int32,
    has_seed: cutlass.Constexpr[bool],
    reverse: cutlass.Constexpr[bool],
    has_tail: cutlass.Constexpr[bool],
    emit_states: cutlass.Constexpr[bool],
    num_seqs: cutlass.Int32,
    mH: cute.Tensor,
    mTransition: cute.Tensor,
    mX: cute.Tensor | None,
    mSeed: cute.Tensor | None,
    mTail: cute.Tensor | None,
    mMainRows: cute.Tensor | None,
    mSeedIndices: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    stream: cuda.CUstream,
    mTailEnable: cute.Tensor | None = None,
    mTransitionOut: cute.Tensor | None = None,
    first_head_lo=None,
) -> None:
    slices = cutlass.const_expr(dim_v // rows)
    grid = (num_seqs, heads_out, slices)
    if cutlass.const_expr(first_head_lo is not None):
        grid = (num_seqs * heads_out - first_head_lo, 1, slices)
    frost_scalar_state_chain(
        heads_out,
        dim_v,
        dim_k,
        rows,
        pieces,
        has_seed,
        reverse,
        has_tail,
        emit_states,
        mH,
        mTransition,
        mX,
        mSeed,
        mTail,
        mMainRows,
        mSeedIndices,
        mComposed,
        mTailEnable,
        mTransitionOut,
        first_head_lo,
    ).launch(grid=grid, block=(CHAIN_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


frost_scalar_state_chain.set_name_prefix("cudnn", remove_cutlass_symbol=False)
