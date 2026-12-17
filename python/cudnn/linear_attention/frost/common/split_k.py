# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

"""Split-K sequence partitioning for the scalar-gate chunked linear-attention
kernels, GDN and GDP (``gate (T, HO)``, b_t=64).  The per-key-channel gates of
KDA and GDN-2 never cut: their ``(I - beta k k^T) Diag(alpha)`` transition
moves state between channels, so no product of gates bounds what survives a
cut.  Those kernels still consume the work-item table below (uncut, d_v split
or piece chain) and share its decode helpers.

The main kernels are persistent, one CTA per (batch, head); when ``B * HO``
does not fill the SMs, long sequences serialize on a few CTAs.  This module
cuts a sequence into independent work items where the forget gates saturate
on BOTH sides of the cut, so the recurrent state (forward) and its gradient
(backward) can be rebuilt from a short warmup the item recomputes itself.
No state is exchanged between items.

Work-item row (``WORK_ITEM_FIELDS`` x int32, chunk units)::

    [batch_idx, head_idx, write_start, write_end, compute_start, compute_end, batch_start, batch_end,
     final_dst, dstate_dst]

The item writes outputs for ``[write_start, write_end)``.  Forward computes
``[compute_start, write_end)``, backward ``[write_start, compute_end)``; the
extra chunks on each side are the warmups, accurate to ``2^log2_threshold``.
``compute_start == 0`` seeds the true initial state and ``compute_end ==
num_chunks`` the true ``d_final_state``, so the uncut item ``(0, nc, 0, nc)``
reproduces the serial kernel exactly.  ``final_dst`` is the sequence whose
``final_state`` the item stores (the item writing the last chunk), ``dstate_dst``
the sequence whose ``d_initial_state`` it stores (the item writing chunk 0);
``-1`` stores nothing.  In chain mode ``batch_idx`` is the piece slot and the two
destinations name the sequence.

The pipeline:

0. plan: one thread settles the batch-wide span the piece choice may be
   overridden with and leaves it in the chunk scratch's last row.
1. scan: reduce the gate to one value per chunk, the clamped-log2 sum over
   the chunk's tokens, into the caller's GMEM scratch; every chunk of every
   tile is read.
2. walk: one CTA per (batch, head).  The tile's total decay first decides
   whether any cut can saturate and prices the expected warmup into the piece
   count.  Then one warp per candidate boundary prefix-sums the
   boundary's chunk window and binary-searches, one lane per snap offset, the
   smallest saturating warmup on each side; the cut is not pinned to
   ``j*span``: positions within ``SNAP_CHUNKS`` are scored on ``warmup_before
   + warmup_after + |offset|``, clamped to ``span // 2`` so adjacent cuts
   cannot cross.  Thread 0 emits every saturating cut.
3. order: bitonic-sort into ``work_items``, longest ``[compute_start,
   compute_end)`` first, so the ticket scheduler runs LPT, and zero the
   scheduler rings (dirty on exit).

With ``split=False`` scan and walk never launch and the prologue kernel
synthesizes the uncut item per (batch, head) from ``cu_seqlens`` alone: that
no-cuts table serves batch-invariant mode and checkpoint cadences a cut may
not cross.

The levelled table (:func:`level_order_body`, :func:`level_closing_body`; its
shapes: :func:`level_plan_shape`) is a second exact form for a batch whose
sequences have one chunk count and whose state lives in one buffer: the
(batch, head) chains are laid end to end, in groups of the value heads of one
key head, and shared out to the CTAs in balanced runs of chunks; a group that
crosses a share border runs as two items per chain, the first storing the
state the second starts from.  An order table beside it names, per row, the
level word the row sets behind its state store or is held for until it is
set; the level words follow the scheduler's ticket words
(:data:`LEVEL_WORD_BASE`).  The prologue decides on the device whether the
batch it is given can take that table (:func:`level_vote`,
:func:`level_takes`) and writes the uncut table where it cannot.
"""

import math
from typing import NamedTuple

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass.cute.runtime import from_dlpack

from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.handover import acquired_zero, poll_then_acquire, release_add
from cudnn.frost.tile_dsl.pointwise import opaque_f32_zero, softplus

from .host import get_dtype
from .piece_chain import chunks_per_slot, piece_span
from .thd import SEQ_PLAN_STORE
from .tail import gate_body
from cudnn.frost.device import current_device
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

WORK_ITEM_FIELDS = 10
WORK_ITEM_FINAL_DST = 8
WORK_ITEM_DSTATE_DST = 9
WALK_WINDOW_CHUNKS = 1088  # chunk window the walk prefix-sums per boundary; the cap is what the snap search leaves of it
SNAP_CHUNKS = 32  # cut-position search half-width
MAX_BLOCKS = 2048  # piece-count ceiling; host clamps ideal_chunks so the per-tile block count fits
WARP_SIZE = 32
WARPS = 8
THREADS_PER_BLOCK = WARPS * WARP_SIZE
SCAN_WARPS = 32  # scan warps per chunk row, each over b_t / SCAN_WARPS tokens; lane = head
SCAN_THREADS = SCAN_WARPS * WARP_SIZE
PLAN_THREADS = 128
SCAN_TOKEN_STRIDE = 1  # tokens sampled per chunk; a stride > 1 scales the effective threshold by it
OVERHEAD_TOKENS = 256  # per-item fixed cost for the piece model: state reseed + pipeline refill + typical warmup
P_WINDOW = 16  # fill-regime piece-count search width
P_BELOW = 8  # how far below the ideal-cap floor the fill-regime search may go
CUT_COST_NUMERATOR = 3
CUT_COST_DENOMINATOR = 4

ORDER_THREADS = 1024
ORDER_ELEMENTS = 4
ORDER_CAPACITY = ORDER_THREADS * ORDER_ELEMENTS  # sort capacity (32 KB SMEM); past this the device-side branch copies through unsorted

DEFAULT_LOG2_THRESHOLD = -10.0 / math.log(2.0)  # e^-10, in log2 units
RCP_LN2 = 1.4426950408889634  # 1/ln(2): natural-log gates -> the scan's log2 domain

LEVEL_WORD_BASE = 2  # a levelled plan's scheduler region: the two ticket words, then one level word per CTA (word w at BASE + w)


def level_scheduler_words(num_sms: int, banks: int = 1) -> int:
    """int32 words of the scheduler region of a levelled plan on ``num_sms`` CTAs: the ticket words and ``banks`` banks of
    ``num_sms`` level words (the word of sibling ``s`` of the group cut at share border ``b`` is ``group * b + s``, below
    ``group * (num_sms // group)``; border 0 cuts nothing, so its words keep the entry 0 free).  A kernel whose host
    launches it twice over one prologue (the steep-decay pair) takes a bank per launch: the words are zeroed once."""
    return LEVEL_WORD_BASE + int(banks) * int(num_sms)


def level_plan_shape(n_tiles: int, chunks: int, num_sms: int, heads: int, group: int, unit: int = 1) -> bool:
    """Whether ``n_tiles`` chains of ``chunks`` chunks each, ``heads`` per sequence in groups of ``group`` adjacent chains,
    can take the levelled table on ``num_sms`` CTAs.  The table shares the ``n_tiles // group`` groups out to
    ``num_sms // group`` shares, so: a group never straddles two sequences (``heads`` a multiple of ``group``); a prologue
    thread per share border and a table the uncut writer could sort (the device falls back to it); chains of at least two
    units -- ``unit`` chunks form one block the kernel never splits between two items (GDP's sub-token expansion: the
    output of a token block is formed on its last chunk; 1 for every other family), and a border that would leave a first
    part of an odd number of chunks moves up one block, which a one-block chain has no room for; a share longer than a
    chain by the move's reach, ``2 * unit - 2`` slots (no chain is then cut twice, also behind a border's move; it
    implies more groups than shares); a partial last round to level; and the order table's invariants on the host form
    of the table (:func:`level_table_gate`)."""
    n_tiles, chunks, num_sms, heads, group, unit = int(n_tiles), int(chunks), int(num_sms), int(heads), int(group), int(unit)
    if group < 1 or heads < 1 or heads % group != 0 or n_tiles % heads != 0:
        return False
    if num_sms > ORDER_THREADS or n_tiles > ORDER_CAPACITY or unit < 1 or chunks % unit != 0 or chunks < 2 * unit:
        return False
    groups, shares = n_tiles // group, num_sms // group
    if shares < 1 or groups % shares == 0 or (groups * chunks) // shares <= chunks + 2 * (unit - 1):
        return False
    return level_table_gate(*level_table(n_tiles, chunks, num_sms, group, unit), n_tiles, chunks, num_sms)


def level_table(n_tiles: int, chunks: int, num_sms: int, group: int, unit: int = 1):
    """The levelled table on the host, ``(parts, order)``: ``parts[row]`` is ``(chain, chunk_start, chunk_end)`` and
    ``order[row]`` the row's order entry, as :func:`level_order_body` and :func:`level_closing_body` write them on the
    device for a shape :func:`level_plan_shape`'s layout conditions hold for (``unit``: the block of chunks a border
    stands at the end of)."""
    groups, shares = n_tiles // group, num_sms // group
    q, rem = divmod(groups * chunks, shares)
    cuts = []
    for b in range(shares):
        border = b * q + min(b, rem)
        off = border % chunks
        border += (unit - off % unit) if off % unit != 0 else 0
        off = border % chunks
        border += unit if off != 0 and (chunks - off) % 2 != 0 else 0
        cuts.append(divmod(border, chunks))
    parts, order = [], []

    def add(group_idx, start, end, sign, b):
        for sibling in range(group):
            parts.append((group_idx * group + sibling, start, end))
            order.append(sign * (b * group + sibling))

    for b, (group_idx, off) in enumerate(cuts):
        add(group_idx, 0, chunks - off, 1 if off else 0, b)
    opening = {group_idx for group_idx, _ in cuts}
    for group_idx in range(groups):
        if group_idx not in opening:
            add(group_idx, 0, chunks, 0, 0)
    for b in sorted((b for b in range(shares) if cuts[b][1]), key=lambda b: (-cuts[b][1], b)):
        add(cuts[b][0], chunks - cuts[b][1], chunks, -1, b)
    return parts, order


def level_table_gate(parts, order, n_tiles: int, chunks: int, num_sms: int) -> bool:
    """Whether a levelled table keeps what the main kernel's order rests on: every chain is covered once, whole or as a
    first and a last part that meet; a level word is named by exactly one setting row (entry ``+w``) and one waiting row
    (``-w``), the two parts of one chain, the setting row above the waiting row (the ticket hands rows out in table
    order: a waiting row drawn in front of its setting row would wait for ever); the word lies inside the level words;
    and every setting row has a chunk to store a state behind (a row without one never sets its word)."""
    if len(parts) != len(order) or len(parts) > n_tiles + num_sms - 1:
        return False
    cover = {}
    for chain, start, end in parts:
        cover.setdefault(chain, []).append((start, end))
    for chain in range(n_tiles):
        pieces = sorted(cover.get(chain, ()))
        cut = len(pieces) == 2 and pieces[0][0] == 0 < pieces[0][1] == pieces[1][0] < pieces[1][1] == chunks
        if pieces != [(0, chunks)] and not cut:
            return False
    setting = {entry: row for row, entry in enumerate(order) if entry > 0}
    waiting = {-entry: row for row, entry in enumerate(order) if entry < 0}
    if set(setting) != set(waiting) or len(setting) + len(waiting) != sum(1 for entry in order if entry != 0):
        return False
    for word, row in setting.items():
        held = waiting[word]
        (chain, start, end), (held_chain, held_start, held_end) = parts[row], parts[held]
        if not (0 < word < num_sms and row < held and chain == held_chain and start == 0 < end == held_start < held_end == chunks):
            return False
    return True


def warmup_split_may_cut(num_seqs: int, heads_out: int, num_sms: int) -> bool:
    """Whether the fill rule can admit a cut for any packed lengths and gates.

    With at least one wave the ragged common-span search is inactive. In the fill regime, splitting into p > 1
    costs at least (tiles / SMs) * (chunks + p * overhead), even before warmup. At 75% wave occupancy or higher
    this exceeds the three-quarter margin against the uncut wave estimate. A tail leaves one full prefix wave
    when this proof applies. A ragged chain consumes the entire batch and leaves no prefix items.
    """
    n_tiles = num_seqs * heads_out
    waves = -(-n_tiles // num_sms)
    return n_tiles < num_sms or n_tiles >= 2 * num_sms or CUT_COST_DENOMINATOR * n_tiles < CUT_COST_NUMERATOR * num_sms * waves


LEVEL_OVERHEAD_CHUNKS = 5.65  # chunk-times the levelled table costs a CTA beside its share of the chunks
LEVEL_MARGIN_PCT = 2  # percent the levelled table must cost below the plan it replaces


def level_plan_pays(n_tiles: int, chunks: int, num_sms: int, group: int, b_t: int, tail_pieces: int = 0) -> bool:
    """Whether the levelled table is taken: in chunk-times of one CTA, it costs at least ``LEVEL_MARGIN_PCT`` less than the
    plan the engine would run in its place.  The levelled table costs a CTA its share of the chunks plus
    ``LEVEL_OVERHEAD_CHUNKS``; the uncut table ``ceil(n_tiles / num_sms)`` rounds of one tile; a chain tail of
    ``tail_pieces`` pieces, where the engine's plan carries one, its full waves as uncut rounds plus ``CHAIN_PASSES_PCT``
    of the chunks over the pieces plus ``CHAIN_TAIL_FIXED_TOKENS`` of fixed cost, the chain rule's own constants
    (piece_chain.py).  A value-width tail saves a part of one round and pays a second prologue and launch, so it is
    priced as the uncut table (``tail_pieces`` 0)."""
    from .piece_chain import CHAIN_PASSES_PCT, CHAIN_TAIL_FIXED_TOKENS

    levelled = n_tiles * chunks / (num_sms // group * group) + LEVEL_OVERHEAD_CHUNKS
    rival = -(-n_tiles // num_sms) * chunks
    if tail_pieces:
        rival = min(rival, (n_tiles // num_sms) * chunks + chunks * CHAIN_PASSES_PCT / 100 / tail_pieces + CHAIN_TAIL_FIXED_TOKENS / b_t)
    return (rival - levelled) * 100 > LEVEL_MARGIN_PCT * rival


def compute_ideal_chunks(total_tokens: int, n_heads_out: int, num_sms: int, b_t: int) -> int:
    """Ideal per-work-item span in chunks: total work across all (b,h)
    tiles divided by the SM count, floored at one chunk and clamped so the
    per-tile block count fits ``MAX_BLOCKS``."""
    total_chunks = -(-total_tokens // b_t)
    ideal_tokens = -(-(total_tokens * n_heads_out) // num_sms)
    ideal_chunks = max(1, -(-ideal_tokens // b_t))
    return max(ideal_chunks, -(-total_chunks // MAX_BLOCKS))


def warmup_cap_chunks(expand_num: int) -> int:
    """Chunks per side a cut may recompute: the walk's SMEM window minus the
    snap search, 512 at ``expand_num`` 1."""
    return WALK_WINDOW_CHUNKS // 2 - SNAP_CHUNKS * expand_num


def chunk_scratch_rows(total_tokens: int, batch_size: int, b_t: int) -> int:
    """Rows of the ``(rows, HO)`` fp32 chunk-value scratch the scan covers: per-batch chunk
    ranges are based at ``cu[b] // b_t + b``, so one extra row per sequence
    covers the ceil rounding, plus the last row, which carries the plan
    (:func:`frost_split_k_plan`) rather than a chunk value."""
    return total_tokens // b_t + batch_size + 1


def split_scratch_rows(total_tokens: int, batch_size: int, n_heads_out: int, b_t: int) -> int:
    """Rows the engines carve for the chunk scratch: :func:`chunk_scratch_rows` plus the plan kernel's table rows,
    two words per chunk row (sequence, chunk) and two per sequence (span, num_blocks), small integers kept as fp32."""
    rows = chunk_scratch_rows(total_tokens, batch_size, b_t)
    return rows + -(-(2 * rows + 2 * batch_size) // int(n_heads_out))


def max_work_items(total_tokens: int, batch_size: int, n_heads_out: int, ideal_chunks: int, b_t: int, num_sms: int) -> int:
    """Provable upper bound on the emitted item count: spans are capped at
    ``ideal_chunks`` (at most ``ceil(nc / ideal) + 1`` pieces per (b, h)),
    zero-length sequences emit one item each, and the fill-regime search
    can widen any tile by up to ``P_WINDOW - 1`` extra pieces."""
    total_chunks = -(-total_tokens // b_t)
    window = P_WINDOW - 1 if batch_size * n_heads_out < 2 * num_sms else 0
    return n_heads_out * (-(-total_chunks // ideal_chunks) + (2 + window) * batch_size)


@cute.jit
def decode_work_item(cfg, tile_idx, mWorkItems, mCuPieces=None, piece_heads: cutlass.Constexpr[int] = 0):
    """Tile decode shared by every warp body of the main kernels: read the
    work-item row (an uncut table row IS the whole sequence).  Returns
    ``(batch_idx, head_idx, batch_start, batch_end, batch_seqlen,
    batch_num_chunks, write_start, write_end, compute_start,
    compute_end)`` with chunk-unit bounds."""
    if cutlass.const_expr(mCuPieces is not None):
        batch_idx = tile_idx // piece_heads
        head_idx = tile_idx % piece_heads
        batch_start = mCuPieces[batch_idx]
        batch_end = mCuPieces[batch_idx + 1]
        batch_seqlen = batch_end - batch_start
        batch_num_chunks = cute.ceil_div(batch_seqlen, cfg.b_t)
        write_start = cutlass.Int32(0)
        write_end = batch_num_chunks
        compute_start = cutlass.Int32(0)
        compute_end = batch_num_chunks
    else:
        batch_idx = mWorkItems[tile_idx, 0]
        head_idx = mWorkItems[tile_idx, 1]
        write_start = mWorkItems[tile_idx, 2]
        write_end = mWorkItems[tile_idx, 3]
        compute_start = mWorkItems[tile_idx, 4]
        compute_end = mWorkItems[tile_idx, 5]
        batch_start = mWorkItems[tile_idx, 6]
        batch_end = mWorkItems[tile_idx, 7]
        batch_seqlen = batch_end - batch_start
        batch_num_chunks = cute.ceil_div(batch_seqlen, cfg.b_t)
    return batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end


@cute.jit
def decode_head(cfg, head_idx):
    """``(head_o, v_offset)`` of tile head ``head_idx``: the gate / output head and the tile's first value column.  Under
    ``cfg.tiles_per_head`` > 1 every gate head runs as ``tiles_per_head`` tiles of ``cfg.d_v`` value columns each."""
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        head_o = head_idx // cfg.tiles_per_head
        v_offset = (head_idx - head_o * cfg.tiles_per_head) * cfg.d_v
    else:
        head_o = head_idx
        v_offset = cutlass.Int32(0)
    return head_o, v_offset


@cute.jit
def emit_item(mWorkItems, mCount, batch_idx, head_idx, write_start, write_end, compute_start, compute_end, batch_start, batch_end, batch_num_chunks):
    slot = cutlass.Int32(nvvm.atomicrmw(nvvm.AtomicOp.ADD, mCount.iterator, cutlass.Int32(1)))
    mWorkItems[slot, 0] = batch_idx
    mWorkItems[slot, 1] = head_idx
    mWorkItems[slot, 2] = write_start
    mWorkItems[slot, 3] = write_end
    mWorkItems[slot, 4] = compute_start
    mWorkItems[slot, 5] = compute_end
    mWorkItems[slot, 6] = batch_start
    mWorkItems[slot, 7] = batch_end
    mWorkItems[slot, WORK_ITEM_FINAL_DST] = batch_idx if write_end == batch_num_chunks else cutlass.Int32(-1)
    mWorkItems[slot, WORK_ITEM_DSTATE_DST] = batch_idx if write_start == cutlass.Int32(0) else cutlass.Int32(-1)


@cute.jit
def clamped_log2(log_gate: cutlass.Constexpr[bool], gate_val: cutlass.Float32) -> cutlass.Float32:
    """Log2-domain decay increment, clamped to <= 0 (a gate > 1 must not
    relax the horizon)."""
    if cutlass.const_expr(log_gate):
        lg = gate_val * cutlass.Float32(RCP_LN2)
    else:
        lg = cute.math.log2(gate_val + cutlass.Float32(1e-10), fastmath=True)
    return lg if lg < cutlass.Float32(0.0) else cutlass.Float32(0.0)


@cute.jit
def expanded_cu_seqlen(expand_num: cutlass.Constexpr[int], mCuSeqlens, i):
    """One cumulative token boundary, ``mCuSeqlens[i]`` (``cu_seqlens`` or a ``cu_pieces`` slot boundary in the same units),
    scaled onto GDP's ``expand_num``-expanded sub-token timeline (1 folds to the plain load)."""
    v = cutlass.Int32(mCuSeqlens[i])
    if cutlass.const_expr(expand_num > 1):
        v = v * cutlass.Int32(expand_num)
    return v


@cute.jit
def piece_choice(
    overhead_chunks: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
    batch_num_chunks,
    n_tiles,
    ideal_chunks,
    warmup_est,
    align: cutlass.Constexpr[int] = 1,
):
    """Per-tile piece choice.  Returns ``(span, num_blocks)``.

    ``warmup_est`` is the warmup (chunks) every piece is expected to recompute;
    it joins the per-piece cost but not the uncut tile's, which recomputes
    nothing.  ``align`` rounds the span up to a whole number of chunks per GDP
    block, so every cut ``jj * span`` is block-aligned and a work item owns
    whole blocks.  Rounding up only lowers the piece count, so the
    ``max_work_items`` bound still holds."""
    oh = cutlass.Int32(overhead_chunks) + warmup_est
    # ---- even-spread cap: no span past ideal_chunks ----------------------------------
    p_hi = batch_num_chunks if batch_num_chunks < cutlass.Int32(MAX_BLOCKS) else cutlass.Int32(MAX_BLOCKS)
    p_hi = p_hi if p_hi > 0 else cutlass.Int32(1)
    p = (batch_num_chunks + ideal_chunks - cutlass.Int32(1)) // ideal_chunks
    p = p if p > 0 else cutlass.Int32(1)
    p = p if p < p_hi else p_hi
    if n_tiles < cutlass.Int32(2) * num_sms:

        # ---- fill regime: wave-quantized search around the cap -----------------------
        p_start = p - cutlass.Int32(P_BELOW)
        p_start = p_start if p_start > 0 else cutlass.Int32(1)
        best = cutlass.Int32(2147483647)
        for dp in cutlass.range(P_WINDOW):
            candidate = p_start + cutlass.Int32(dp)
            candidate = candidate if candidate < p_hi else p_hi
            span_c = (batch_num_chunks + candidate - cutlass.Int32(1)) // candidate
            waves = (n_tiles * candidate + num_sms - cutlass.Int32(1)) // num_sms
            estimate = waves * (span_c + oh)
            hit = estimate < best
            best = estimate if hit else best
            p = candidate if hit else p

        # ---- margin over uncut -------------------------------------------------------
        uncut_estimate = ((n_tiles + num_sms - cutlass.Int32(1)) // num_sms) * (batch_num_chunks + cutlass.Int32(overhead_chunks))
        if cutlass.Int32(CUT_COST_DENOMINATOR) * best > cutlass.Int32(CUT_COST_NUMERATOR) * uncut_estimate:
            p = cutlass.Int32(1)
    span = cutlass.Int32(0)
    num_blocks = cutlass.Int32(0)
    if batch_num_chunks > 0:
        span = (batch_num_chunks + p - cutlass.Int32(1)) // p
        if cutlass.const_expr(align > 1):
            span = ((span + cutlass.Int32(align - 1)) // cutlass.Int32(align)) * cutlass.Int32(align)
        num_blocks = (batch_num_chunks + span - cutlass.Int32(1)) // span
    return span, num_blocks


@cute.jit
def common_span(
    b_t: cutlass.Constexpr[int],
    overhead_chunks: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    n_heads_out: cutlass.Int32,
    num_sms: cutlass.Constexpr[int],
    n_tiles,
    ideal_chunks,
    batch_size,
    mCuSeqlens,
):
    """Span for :func:`span_choice` to force on every tile the per-sequence
    choice left uncut, or 0 to keep that choice.

    :func:`piece_choice` scores a piece count with ``waves = n_tiles *
    candidate``, which assumes every tile splits into ``candidate`` pieces; in
    a ragged batch the sequence that sets the makespan under-splits.  A span
    shared by the batch has the exact CTA count ``sum_b ceil(nc_b / span)``,
    which is what this search scores; the best span is taken when it beats the
    uncut estimate by the 3/4 margin.  Applies only when the batch is ragged
    and the per-sequence choice's grid underfills the SMs.  Batch-global,
    evaluated once per kernel and combined per tile.  The span carries
    :func:`piece_choice`'s ``expand_num`` alignment."""
    chosen = cutlass.Int32(0)
    if n_tiles < num_sms:

        # ---- ragged batch test -------------------------------------------------------
        max_chunks = cutlass.Int32(0)
        min_chunks = cutlass.Int32(2147483647)
        b = cutlass.Int32(0)
        while b < batch_size:
            nc = cute.ceil_div(expanded_cu_seqlen(expand_num, mCuSeqlens, b + 1) - expanded_cu_seqlen(expand_num, mCuSeqlens, b), b_t)
            max_chunks = max_chunks if max_chunks > nc else nc
            min_chunks = min_chunks if min_chunks < nc else nc
            b = b + cutlass.Int32(1)

        if min_chunks < max_chunks:

            # ---- grid of the per-sequence choice -------------------------------------
            blocks = cutlass.Int32(0)
            b = cutlass.Int32(0)
            while b < batch_size:
                nc = cute.ceil_div(expanded_cu_seqlen(expand_num, mCuSeqlens, b + 1) - expanded_cu_seqlen(expand_num, mCuSeqlens, b), b_t)
                _, nb = piece_choice(overhead_chunks, num_sms, nc, n_tiles, ideal_chunks, cutlass.Int32(0), expand_num)
                blocks = blocks + nb
                b = b + cutlass.Int32(1)

            # ---- underfilled: search a span shared by the batch ----------------------
            if blocks * n_heads_out < num_sms:
                best = cutlass.Int32(2147483647)
                common = max_chunks
                for dp in cutlass.range(P_WINDOW):
                    s = (max_chunks + cutlass.Int32(dp)) // (cutlass.Int32(dp) + cutlass.Int32(1))
                    if cutlass.const_expr(expand_num > 1):
                        s = ((s + cutlass.Int32(expand_num - 1)) // cutlass.Int32(expand_num)) * cutlass.Int32(expand_num)
                    ctas = cutlass.Int32(0)
                    b = cutlass.Int32(0)
                    while b < batch_size:
                        nc = cute.ceil_div(expanded_cu_seqlen(expand_num, mCuSeqlens, b + 1) - expanded_cu_seqlen(expand_num, mCuSeqlens, b), b_t)
                        ctas = ctas + cute.ceil_div(nc, s)
                        b = b + cutlass.Int32(1)
                    ctas = ctas * n_heads_out
                    waves = (ctas + num_sms - cutlass.Int32(1)) // num_sms
                    estimate = waves * (s + cutlass.Int32(overhead_chunks))
                    hit = estimate < best
                    best = estimate if hit else best
                    common = s if hit else common
                uncut = ((n_tiles + num_sms - cutlass.Int32(1)) // num_sms) * (max_chunks + cutlass.Int32(overhead_chunks))
                chosen = common if cutlass.Int32(CUT_COST_DENOMINATOR) * best <= cutlass.Int32(CUT_COST_NUMERATOR) * uncut else cutlass.Int32(0)
    return chosen


@cute.jit
def span_choice(
    overhead_chunks: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
    batch_num_chunks,
    n_tiles,
    ideal_chunks,
    common,
    warmup_est,
    align: cutlass.Constexpr[int] = 1,
):
    """Per-tile piece choice, overridden by the batch-wide ``common`` span
    from :func:`common_span` (0 when it does not apply) whenever the
    per-sequence choice left this tile in one piece.  ``warmup_est`` and
    ``align`` are :func:`piece_choice`'s; ``common`` already carries the
    alignment.  Returns ``(span, num_blocks)``."""
    span, num_blocks = piece_choice(overhead_chunks, num_sms, batch_num_chunks, n_tiles, ideal_chunks, warmup_est, align)
    if (n_tiles < num_sms) and (num_blocks == cutlass.Int32(1)) and (common > cutlass.Int32(0)):
        span = common if common < batch_num_chunks else batch_num_chunks
        num_blocks = cute.ceil_div(batch_num_chunks, span) if span > 0 else cutlass.Int32(0)
    return span, num_blocks


@cute.jit
def window_prefix(window_len: cutlass.Constexpr[int], sPre, base, lo_c, n_w, lane_idx, chunk_value_base, head_idx, mChunkVals):
    """Inclusive prefix of the chunk values ``[lo_c, lo_c + n_w)`` into
    ``sPre[base + 1 .. base + n_w]`` with ``sPre[base] = 0``.  The window is
    staged lane-strided, then each lane sums a contiguous run and the run
    totals are scanned across the warp."""
    value_ptr = mChunkVals.iterator.raw_ptr()
    value_off = cutlass.Int64(chunk_value_base + lo_c + lane_idx) * cutlass.Int64(mChunkVals.stride[0]) + cutlass.Int64(head_idx)
    value_step = cutlass.Int64(WARP_SIZE) * cutlass.Int64(mChunkVals.stride[0])
    for kk in cutlass.range_constexpr((window_len + WARP_SIZE - 1) // WARP_SIZE):
        i = cutlass.Int32(kk * WARP_SIZE) + lane_idx
        if i < n_w:
            sPre[base + cutlass.Int32(1) + i] = (value_ptr + (value_off + cutlass.Int64(kk) * value_step)).load()
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    run = (n_w + cutlass.Int32(WARP_SIZE - 1)) // cutlass.Int32(WARP_SIZE)
    start = lane_idx * run
    end = start + run
    end = end if end < n_w else n_w
    acc = cutlass.Float32(0.0)
    i = start
    while i < end:
        acc = acc + sPre[base + cutlass.Int32(1) + i]
        sPre[base + cutlass.Int32(1) + i] = acc
        i = i + cutlass.Int32(1)
    s = acc
    for off in [1, 2, 4, 8, 16]:
        o = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, s, off, 0, kind=nvvm.Shfl.UP))
        s = s + (o if lane_idx >= cutlass.Int32(off) else cutlass.Float32(0.0))
    excl = s - acc
    i = start
    while i < end:
        sPre[base + cutlass.Int32(1) + i] = sPre[base + cutlass.Int32(1) + i] + excl
        i = i + cutlass.Int32(1)
    if lane_idx == 0:
        sPre[base] = cutlass.Float32(0.0)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def search_fwd(sPre, base, xi, cap: cutlass.Constexpr[int], thresh):
    """Forward state warmup at window position ``xi``: the smallest ``s`` in
    ``[1, min(cap, xi)]`` whose chunk suffix ``[xi - s, xi)`` saturates, 0 if
    none.  The prefix is non-increasing, so a binary search finds it."""
    hi = cutlass.Int32(cap) if cutlass.Int32(cap) < xi else xi
    result = cutlass.Int32(0)
    if hi > 0:
        px = sPre[base + xi]
        if px - sPre[base + xi - hi] <= thresh:
            lo = cutlass.Int32(1)
            while lo < hi:
                mid = (lo + hi) // cutlass.Int32(2)
                ok = px - sPre[base + xi - mid] <= thresh
                hi = mid if ok else hi
                lo = lo if ok else mid + cutlass.Int32(1)
            result = lo
    return result


@cute.jit
def search_bwd(sPre, base, xi, n_w, cap: cutlass.Constexpr[int], thresh):
    """Reverse dstate warmup at window position ``xi``: the smallest ``s`` in
    ``[1, min(cap, n_w - xi)]`` whose chunk prefix ``[xi, xi + s)``
    saturates, 0 if none."""
    limit = n_w - xi
    hi = cutlass.Int32(cap) if cutlass.Int32(cap) < limit else limit
    result = cutlass.Int32(0)
    if hi > 0:
        px = sPre[base + xi]
        if sPre[base + xi + hi] - px <= thresh:
            lo = cutlass.Int32(1)
            while lo < hi:
                mid = (lo + hi) // cutlass.Int32(2)
                ok = sPre[base + xi + mid] - px <= thresh
                hi = mid if ok else hi
                lo = lo if ok else mid + cutlass.Int32(1)
            result = lo
    return result


@cute.jit
def read_plan(mChunkVals, n_scan_ctas):
    """The batch-wide span :func:`frost_split_k_plan` left in the scratch's
    plan row (the row after the chunk rows), or -1 when no tile of this batch
    can be cut.  Spans are small integers, exact in fp32."""
    return mChunkVals[n_scan_ctas - cutlass.Int32(1), 0].to(cutlass.Int32)


@cute.jit
def read_table_word(mChunkVals, n_scan_ctas, n_heads_out, word):
    """Word ``word`` of the plan kernel's table, the fp32 rows after the plan row read back as an integer."""
    return mChunkVals[n_scan_ctas + word // n_heads_out, word % n_heads_out].to(cutlass.Int32)


@cute.jit
def write_table_word(mChunkVals, n_scan_ctas, n_heads_out, word, value):
    """Word ``word`` of the plan kernel's table, an integer stored as fp32."""
    mChunkVals[n_scan_ctas + word // n_heads_out, word % n_heads_out] = cutlass.Float32(value)


@cute.kernel
def frost_split_k_plan(
    b_t: cutlass.Constexpr[int],
    overhead_chunks: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    n_heads_out: cutlass.Int32,
    num_sms: cutlass.Constexpr[int],
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    batch_size: cutlass.Int32,
    mCuSeqlens: cute.Tensor,
    mChunkVals: cute.Tensor,
    mCount: cute.Tensor,
    n_scan_ctas: cutlass.Int32,
    mItemLimit: cute.Tensor | None = None,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
):
    """One CTA: settle the batch-wide span once and leave it in the chunk
    scratch's plan row for the scan and the walk, -1 there when no tile of the
    batch admits a cut, and zero the item count.  Both answers are batch-global;
    the scan and the walk read them.  When cuts are possible the CTA also
    writes the table rows after the plan row: (sequence, chunk) per chunk row,
    -1 past a sequence's chunks, and (span, num_blocks) per sequence, so the
    scan and the walk read one entry instead of searching ``cu_seqlens`` and
    rerunning the span choice; with the plan at -1 nothing more is written."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    if cutlass.const_expr(mItemLimit is not None):
        if cutlass.const_expr(gate_sms > 0):
            gate_body(PLAN_THREADS, tidx, n_heads_out, gate_sms, mCuSeqlens, mItemLimit, gate_chain_pieces, gate_tail)
        n_tiles = cutlass.Int32(mItemLimit[1])
    sCut = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=8)
    sPlan = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=8)
    if tidx == 0:
        sCut[0] = cutlass.Int32(0)
    nvvm.barrier_cta_sync()

    # ---- cut admissibility over the batch: one thread per entry ----------------------
    cut = cutlass.Int32(0)
    b = tidx
    while b < batch_size:
        nc = cute.ceil_div(expanded_cu_seqlen(expand_num, mCuSeqlens, b + 1) - expanded_cu_seqlen(expand_num, mCuSeqlens, b), b_t)
        _, nb = piece_choice(overhead_chunks, num_sms, nc, n_tiles, ideal_chunks, cutlass.Int32(0), expand_num)
        cut = cutlass.Int32(1) if nb > cutlass.Int32(1) else cut
        b = b + cutlass.Int32(PLAN_THREADS)
    nvvm.atomicrmw("max", sCut.data_ptr(0), cut, space=nvvm.SharedSpace.shared_cta)
    nvvm.barrier_cta_sync()

    if tidx == 0:
        mCount[0] = cutlass.Int32(0)
        any_cut = sCut[0]
        common = common_span(b_t, overhead_chunks, expand_num, n_heads_out, num_sms, n_tiles, ideal_chunks, batch_size, mCuSeqlens)
        any_cut = cutlass.Int32(1) if common > cutlass.Int32(0) else any_cut
        plan_word = common if any_cut > cutlass.Int32(0) else cutlass.Int32(-1)
        mChunkVals[n_scan_ctas - cutlass.Int32(1), 0] = cutlass.Float32(plan_word)
        sPlan[0] = plan_word
    nvvm.barrier_cta_sync()
    plan_word = sPlan[0]
    if plan_word >= cutlass.Int32(0):
        # ---- the row table: (sequence, chunk) per chunk row, -1 past a sequence's chunks -------------------------
        row = tidx
        while row < n_scan_ctas:
            lo = cutlass.Int32(0)
            hi = batch_size - cutlass.Int32(1)
            while lo < hi:
                mid = (lo + hi + cutlass.Int32(1)) // cutlass.Int32(2)
                take = expanded_cu_seqlen(expand_num, mCuSeqlens, mid) // cutlass.Int32(b_t) + mid <= row
                lo = mid if take else lo
                hi = hi if take else mid - cutlass.Int32(1)
            start = expanded_cu_seqlen(expand_num, mCuSeqlens, lo)
            end = expanded_cu_seqlen(expand_num, mCuSeqlens, lo + cutlass.Int32(1))
            c = row - (start // cutlass.Int32(b_t) + lo)
            inside = (c >= cutlass.Int32(0)) and (c < cute.ceil_div(end - start, b_t))
            write_table_word(mChunkVals, n_scan_ctas, n_heads_out, cutlass.Int32(2) * row, lo if inside else cutlass.Int32(-1))
            write_table_word(mChunkVals, n_scan_ctas, n_heads_out, cutlass.Int32(2) * row + cutlass.Int32(1), c if inside else cutlass.Int32(-1))
            row = row + cutlass.Int32(PLAN_THREADS)
        # ---- the sequence table: (span, num_blocks) under the batch-wide span --------------------------------------
        seq = tidx
        while seq < batch_size:
            nc = cute.ceil_div(expanded_cu_seqlen(expand_num, mCuSeqlens, seq + cutlass.Int32(1)) - expanded_cu_seqlen(expand_num, mCuSeqlens, seq), b_t)
            span, num_blocks = span_choice(overhead_chunks, num_sms, nc, n_tiles, ideal_chunks, plan_word, cutlass.Int32(0), expand_num)
            word = cutlass.Int32(2) * n_scan_ctas + cutlass.Int32(2) * seq
            write_table_word(mChunkVals, n_scan_ctas, n_heads_out, word, span)
            write_table_word(mChunkVals, n_scan_ctas, n_heads_out, word + cutlass.Int32(1), num_blocks)
            seq = seq + cutlass.Int32(PLAN_THREADS)


@cute.kernel
def frost_split_k_scan_scalar(
    b_t: cutlass.Constexpr[int],
    log_gate: cutlass.Constexpr[bool],
    safe_gate: cutlass.Constexpr[bool],
    a_is_log: cutlass.Constexpr[bool],
    overhead_chunks: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    n_heads_out: cutlass.Int32,
    num_sms: cutlass.Constexpr[int],
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    batch_size: cutlass.Int32,
    mGate: cute.Tensor,
    mA: cute.Tensor | None,
    mDtBias: cute.Tensor | None,
    mCuSeqlens: cute.Tensor,
    mChunkVals: cute.Tensor,
    mCount: cute.Tensor,
    n_scan_ctas: cutlass.Int32,
):
    """Chunk scan: CTA ``(row, hg)`` covers chunk-scratch row ``row`` for heads ``[hg*32, (hg+1)*32)``; lane ``l`` owns
    head ``hg*32 + l`` (coalesced reads and writes), warp ``w`` the tokens ``[w * tpw, (w + 1) * tpw)`` of the chunk with
    ``tpw = b_t / SCAN_WARPS``; the warp partials meet in SMEM and warp 0 sums them in warp order into the row.  Every
    chunk of a tile with more than one block is read; the walk sums the whole tile.  With ``safe_gate`` each token
    contributes ``A[h] * softplus(g + dt_bias[h]) * RCP_LN2``, ``mA`` holding ``log(-A)`` under ``a_is_log`` (the GDN
    parameter) and ``A`` itself otherwise (Mamba-2); an absent ``mA`` is unit amplitude, an absent ``mDtBias`` zero
    bias.  The item count is the plan kernel's."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    bidx = cute.arch.block_idx()
    tidx = cutlass.Int32(tidx)
    lane_idx = tidx % cutlass.Int32(WARP_SIZE)
    widx = tidx // cutlass.Int32(WARP_SIZE)
    h = cutlass.Int32(bidx[1]) * cutlass.Int32(WARP_SIZE) + lane_idx
    h_ok = h < n_heads_out
    h_r = h if h_ok else cutlass.Int32(n_heads_out - 1)
    sPartial = cutlass.Array(cutlass.Float32, SCAN_THREADS, space=cutlass.AddressSpace.smem, alignment=16)
    a = cutlass.Float32(0.0)
    bias = cutlass.Float32(0.0)
    if cutlass.const_expr(safe_gate):
        if cutlass.const_expr(mA is not None and a_is_log):
            a = -cute.math.exp2(mA[h_r].to(cutlass.Float32) * cutlass.Float32(RCP_LN2), fastmath=True) * cutlass.Float32(RCP_LN2)
        elif cutlass.const_expr(mA is not None):
            a = mA[h_r].to(cutlass.Float32) * cutlass.Float32(RCP_LN2)
        else:
            a = -(opaque_f32_zero() + cutlass.Float32(1.0)) * cutlass.Float32(RCP_LN2)
        if cutlass.const_expr(mDtBias is not None):
            bias = mDtBias[h_r].to(cutlass.Float32)
        else:
            bias = opaque_f32_zero()
    common = read_plan(mChunkVals, n_scan_ctas)
    if common >= cutlass.Int32(0):
        # ---- the plan kernel's table names this row's (sequence, chunk) and the sequence's block count ------------
        row = cutlass.Int32(bidx[0])
        batch_idx = read_table_word(mChunkVals, n_scan_ctas, n_heads_out, cutlass.Int32(2) * row)
        c = read_table_word(mChunkVals, n_scan_ctas, n_heads_out, cutlass.Int32(2) * row + cutlass.Int32(1))
        batch_c = batch_idx if batch_idx >= cutlass.Int32(0) else cutlass.Int32(0)
        batch_start = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_c)
        batch_end = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_c + 1)
        chunk_value_base = batch_start // cutlass.Int32(b_t) + batch_c
        num_blocks = read_table_word(mChunkVals, n_scan_ctas, n_heads_out, cutlass.Int32(2) * n_scan_ctas + cutlass.Int32(2) * batch_c + cutlass.Int32(1))
        if (batch_idx >= cutlass.Int32(0)) and (num_blocks > 1):
            # ---- clamped-log2 partial over the warp's tokens, one head per lane ----------
            oob = cutlass.Float32(0.0) if cutlass.const_expr(log_gate) else cutlass.Float32(1.0)
            acc = cutlass.Float32(0.0)
            tokens_per_warp = cutlass.const_expr(b_t // SCAN_WARPS)
            for k in cutlass.range_constexpr(tokens_per_warp // SCAN_TOKEN_STRIDE):
                pos = batch_start + c * cutlass.Int32(b_t) + widx * cutlass.Int32(tokens_per_warp) + cutlass.Int32(k * SCAN_TOKEN_STRIDE)
                inb = pos < batch_end
                pos_r = pos if inb else batch_start
                if cutlass.const_expr(expand_num > 1):
                    row_r = pos_r // cutlass.Int32(expand_num)
                    inb = inb and (pos_r - row_r * cutlass.Int32(expand_num) == 0)
                    pos_r = row_r
                gv = (mGate.iterator + cutlass.Int64(pos_r) * cutlass.Int64(mGate.stride[0]) + h_r).load().to(cutlass.Float32)
                if cutlass.const_expr(safe_gate):
                    contrib = a * softplus(gv + bias)
                    acc = acc + (contrib if inb else cutlass.Float32(0.0))
                else:
                    gv = gv if inb else oob
                    acc = acc + clamped_log2(log_gate, gv)
            sPartial[tidx] = acc
            nvvm.barrier_cta_sync()
            # ---- warp 0: the row sum in warp order ------------------------------------------
            if widx == cutlass.Int32(0):
                total = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(SCAN_WARPS):
                    total = total + sPartial[cutlass.Int32(w * WARP_SIZE) + lane_idx]
                if h_ok:
                    mChunkVals[chunk_value_base + c, h] = total


@cute.kernel
def frost_split_k_walk(
    b_t: cutlass.Constexpr[int],
    overhead_chunks: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    warmup_cap: cutlass.Constexpr[int],
    n_heads_out: cutlass.Int32,
    num_sms: cutlass.Constexpr[int],
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    log2_thresh: cutlass.Float32,
    mCuSeqlens: cute.Tensor,
    mChunkVals: cute.Tensor,
    mStaging: cute.Tensor,
    mCount: cute.Tensor,
    n_scan_ctas: cutlass.Int32,
    mItemLimit: cute.Tensor | None = None,
):
    """One CTA per (batch, head).  The CTA first sums the tile's chunk values: a tile that does not saturate even as a whole stays
    uncut, otherwise the mean decay gives the warmup every piece will
    recompute and the piece count is re-chosen with that cost priced in.
    Then every candidate boundary is probed by its own warp: the warp
    prefix-sums the boundary's chunk window into SMEM and one lane per snap
    offset binary-searches the smallest saturating warmup on each side.
    Thread 0 emits every saturating cut."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    if cutlass.const_expr(mItemLimit is not None):
        n_tiles = cutlass.Int32(mItemLimit[1])
    tile = cutlass.Int32(cute.arch.block_idx()[0])
    lane_idx = tidx % cutlass.Int32(WARP_SIZE)
    widx = tidx // cutlass.Int32(WARP_SIZE)
    zero = cutlass.Int32(0)
    step = cutlass.const_expr(expand_num)
    window_len = cutlass.const_expr(2 * (warmup_cap + SNAP_CHUNKS * expand_num) + 1)
    sPartial = cutlass.Array(cutlass.Float32, WARPS, space=cutlass.AddressSpace.smem, alignment=16)
    sWarmup = cutlass.Array(cutlass.Int32, MAX_BLOCKS, space=cutlass.AddressSpace.smem, alignment=16)
    sPre = cutlass.Array(cutlass.Float32, WARPS * window_len, space=cutlass.AddressSpace.smem, alignment=16)

    common = read_plan(mChunkVals, n_scan_ctas)

    # ---- tile decode: chunk_value_base is the row base in the chunk scratch ----------
    batch_idx = tile // n_heads_out
    head_idx = tile % n_heads_out
    batch_start = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_idx)
    batch_end = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_idx + 1)
    batch_num_chunks = cute.ceil_div(batch_end - batch_start, b_t)
    chunk_value_base = batch_start // cutlass.Int32(b_t) + batch_idx
    span = cutlass.Int32(0)
    num_blocks = cutlass.Int32(1)
    if common >= cutlass.Int32(0):
        # ---- the plan kernel's table carries this sequence's span choice ---------------------
        word = cutlass.Int32(2) * n_scan_ctas + cutlass.Int32(2) * batch_idx
        span = read_table_word(mChunkVals, n_scan_ctas, n_heads_out, word)
        num_blocks = read_table_word(mChunkVals, n_scan_ctas, n_heads_out, word + cutlass.Int32(1))
    if cutlass.const_expr(mItemLimit is not None):
        num_blocks = num_blocks if tile < n_tiles else cutlass.Int32(1)

    if num_blocks > 1:
        # ---- whole-tile decay: no cut can saturate if the tile does not ---------------
        acc = cutlass.Float32(0.0)
        c = tidx
        tile_ptr = mChunkVals.iterator.raw_ptr()
        tile_off = cutlass.Int64(chunk_value_base + c) * cutlass.Int64(mChunkVals.stride[0]) + cutlass.Int64(head_idx)
        tile_step = cutlass.Int64(THREADS_PER_BLOCK) * cutlass.Int64(mChunkVals.stride[0])
        while c < batch_num_chunks:
            acc = acc + (tile_ptr + tile_off).load()
            c = c + cutlass.Int32(THREADS_PER_BLOCK)
            tile_off = tile_off + tile_step
        for off in [16, 8, 4, 2, 1]:
            acc = acc + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, acc, off, 31, kind=nvvm.Shfl.BFLY))
        if lane_idx == 0:
            sPartial[widx] = acc
        nvvm.barrier_cta_sync()
        total = cutlass.Float32(0.0)
        for w in cutlass.range_constexpr(WARPS):
            total = total + sPartial[w]
        if total > log2_thresh:
            num_blocks = cutlass.Int32(1)
        else:
            # ---- mean decay -> chunks per warmup; re-choose the pieces with it priced in
            w_f = (batch_num_chunks.to(cutlass.Float32) * log2_thresh) / total
            w_est = (w_f + cutlass.Float32(0.999)).to(cutlass.Int32)
            w_est = w_est if w_est > 0 else cutlass.Int32(1)
            _, nb0 = piece_choice(overhead_chunks, num_sms, batch_num_chunks, n_tiles, ideal_chunks, zero, expand_num)
            span_w, nb_w = piece_choice(overhead_chunks, num_sms, batch_num_chunks, n_tiles, ideal_chunks, w_est, expand_num)
            if (nb0 == cutlass.Int32(1)) and (common > cutlass.Int32(0)):
                # ---- ragged underfill override under the 3/4 margin ------------------
                s_c = common if common < batch_num_chunks else batch_num_chunks
                oh = cutlass.Int32(overhead_chunks)
                if cutlass.Int32(CUT_COST_DENOMINATOR) * (s_c + oh + w_est) <= cutlass.Int32(CUT_COST_NUMERATOR) * (batch_num_chunks + oh):
                    span_w = s_c
                    nb_w = cute.ceil_div(batch_num_chunks, s_c)
                else:
                    nb_w = cutlass.Int32(1)
            span = span_w
            num_blocks = nb_w

    if num_blocks <= 1:
        # ---- nothing to cut: emit the whole sequence ---------------------------------
        emit = tidx == 0
        if cutlass.const_expr(mItemLimit is not None):
            emit = emit and tile < n_tiles
        if emit:
            emit_item(
                mStaging,
                mCount,
                batch_idx,
                head_idx,
                cutlass.Int32(0),
                batch_num_chunks,
                cutlass.Int32(0),
                batch_num_chunks,
                batch_start,
                batch_end,
                batch_num_chunks,
            )

    else:
        # ---- probe every candidate boundary: one warp each -----------------------------
        big = cutlass.Int32(2147483647)
        cap = cutlass.Int32(warmup_cap)
        half = (span // cutlass.Int32(2)) // cutlass.Int32(step)
        half = half if half < cutlass.Int32(SNAP_CHUNKS) else cutlass.Int32(SNAP_CHUNKS)
        base = widx * cutlass.Int32(window_len)
        j = widx + cutlass.Int32(1)
        while j < num_blocks:
            target = j * span
            lo_c = target - half * cutlass.Int32(step) - cap
            lo_c = lo_c if lo_c > 0 else cutlass.Int32(0)
            hi_c = target + half * cutlass.Int32(step) + cap
            hi_c = hi_c if hi_c < batch_num_chunks else batch_num_chunks
            n_w = hi_c - lo_c
            window_prefix(window_len, sPre, base, lo_c, n_w, lane_idx, chunk_value_base, head_idx, mChunkVals)

            # ---- one lane per snap offset, |d| order 0, +1, -1, +2, -2, ... ------------
            best_key = big
            best_pack = cutlass.Int32(0)
            kmin = big
            n_off = cutlass.Int32(2) * half + cutlass.Int32(1)
            i = lane_idx
            searching = True
            while searching:
                ad = (i + cutlass.Int32(1)) // cutlass.Int32(2)
                neg = i % cutlass.Int32(2) == cutlass.Int32(0)
                d = -ad if neg else ad
                x = target + d * cutlass.Int32(step)
                in_range = (x > cutlass.Int32(0)) and (x < batch_num_chunks)
                xi = (x if in_range else target) - lo_c
                wb = search_fwd(sPre, base, xi, warmup_cap, log2_thresh)
                wa = search_bwd(sPre, base, xi, n_w, warmup_cap, log2_thresh)
                key = ((wb + wa + ad) * cutlass.Int32(64) + ad) * cutlass.Int32(2) + (cutlass.Int32(1) if neg else cutlass.Int32(0))
                live = in_range and (i < n_off) and (wb > 0) and (wa > 0) and (key < best_key)
                best_key = key if live else best_key
                best_pack = (wb + wa * cutlass.Int32(1024) + (d + cutlass.Int32(SNAP_CHUNKS)) * cutlass.Int32(1048576)) if live else best_pack
                i = i + cutlass.Int32(WARP_SIZE)
                # ---- prune: the next pass's offsets cannot beat a warmup pair found closer -----
                kmin = best_key
                for off in [16, 8, 4, 2, 1]:
                    other = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, kmin, off, 31, kind=nvvm.Shfl.BFLY))
                    kmin = kmin if kmin < other else other
                ad_next = (i - lane_idx + cutlass.Int32(1)) // cutlass.Int32(2)
                floor_next = (cutlass.Int32(2) + ad_next) * cutlass.Int32(128)
                searching = (i - lane_idx < n_off) and (floor_next < kmin)
            if (kmin < big) and (best_key == kmin):
                sWarmup[j] = best_pack
            if (kmin == big) and (lane_idx == 0):
                sWarmup[j] = cutlass.Int32(0)
            j = j + cutlass.Int32(WARPS)
        nvvm.barrier_cta_sync()

        # ---- emit: thread 0 walks the accepted cuts in order -------------------------
        if tidx == 0:
            prev_cut = cutlass.Int32(0)
            current_compute_start = cutlass.Int32(0)
            jj = cutlass.Int32(1)
            while jj < num_blocks:
                r = sWarmup[jj]
                if r != 0:
                    warmup_before = r % cutlass.Int32(1024)
                    warmup_after = (r // cutlass.Int32(1024)) % cutlass.Int32(1024)
                    write_end = jj * span + (r // cutlass.Int32(1048576) - cutlass.Int32(SNAP_CHUNKS)) * cutlass.Int32(step)
                    compute_end = write_end + warmup_after
                    compute_end = compute_end if compute_end < batch_num_chunks else batch_num_chunks
                    emit_item(
                        mStaging, mCount, batch_idx, head_idx, prev_cut, write_end, current_compute_start, compute_end, batch_start, batch_end, batch_num_chunks
                    )
                    current_compute_start = write_end - warmup_before
                    prev_cut = write_end
                jj = jj + cutlass.Int32(1)
            emit_item(
                mStaging,
                mCount,
                batch_idx,
                head_idx,
                prev_cut,
                batch_num_chunks,
                current_compute_start,
                batch_num_chunks,
                batch_start,
                batch_end,
                batch_num_chunks,
            )


@cute.jit
def gen_item_bounds(b_t: cutlass.Constexpr[int], n_heads_out, mCuSeqlens, item, expand_num: cutlass.Constexpr[int] = 1):
    """(batch, head, batch_start, batch_end, num_chunks) of the uncut
    whole-sequence item ``item``, a no-cuts table row is pure geometry."""
    batch_idx = item // n_heads_out
    head_idx = item % n_heads_out
    batch_start = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_idx)
    batch_end = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_idx + 1)
    batch_num_chunks = cute.ceil_div(batch_end - batch_start, b_t)
    return batch_idx, head_idx, batch_start, batch_end, batch_num_chunks


@cute.jit
def piece_item_bounds(
    b_t: cutlass.Constexpr[int],
    n_heads_out,
    mCuPieces,
    mRowBase,
    mSlotRows,
    item,
    expand_num: cutlass.Constexpr[int] = 1,
    first_head_lo=None,
    first_slot: cutlass.Constexpr[int] = 0,
):
    """(slot, head, row_start, row_end, num_chunks, final_dst, dstate_dst) of piece-table
    row ``item``: the owning sequence by binary search over ``mRowBase`` (each sequence's
    first row in this table, ``[num_seqs + 1]``, the chain prologue's piece table), then the
    slot and head within its block of ``filled_slots * n_heads_out`` rows; the flat slot is
    ``item // n_heads_out`` when this IS the main table (``mSlotRows`` None) and otherwise
    the sequence's first slot ``mSlotRows[seq] // n_heads_out`` (the main table's row bases)
    plus the slot within the sequence (from ``first_slot``); the kernel rows are the slot's ``cu_pieces``; the
    last filled slot stores ``final_state``, slot 0 ``d_initial_state``."""
    if cutlass.const_expr(first_head_lo is not None):
        live = n_heads_out - first_head_lo
        split_slots = mRowBase[1] // n_heads_out
        split_row = (item // live) * n_heads_out + first_head_lo + item % live
        item = split_row if item < split_slots * live else item + split_slots * first_head_lo
    lo = cutlass.Int32(0)
    hi = cutlass.Int32(mRowBase.shape[0]) - cutlass.Int32(2)
    while lo < hi:
        mid = (lo + hi + cutlass.Int32(1)) >> cutlass.Int32(1)
        if mRowBase[mid] <= item:
            lo = mid
        else:
            hi = mid - cutlass.Int32(1)
    batch_idx = lo
    local = item - mRowBase[batch_idx]
    slot_in_seq = local // n_heads_out
    head_idx = local - slot_in_seq * n_heads_out
    last = (mRowBase[batch_idx + 1] - mRowBase[batch_idx]) // n_heads_out - cutlass.Int32(1)
    # ---- first slot ------------------------------------------------------------------
    if cutlass.const_expr(first_slot != 0):
        slot_in_seq = slot_in_seq + cutlass.Int32(first_slot)
        last = last + cutlass.Int32(first_slot)
    if cutlass.const_expr(mSlotRows is None):
        slot = item // n_heads_out
    else:
        slot = mSlotRows[batch_idx] // n_heads_out + slot_in_seq
    row_start = expanded_cu_seqlen(expand_num, mCuPieces, slot)
    row_end = expanded_cu_seqlen(expand_num, mCuPieces, slot + 1)
    num_chunks = cute.ceil_div(row_end - row_start, b_t)
    final_dst = batch_idx if slot_in_seq == last else cutlass.Int32(-1)
    dstate_dst = batch_idx if slot_in_seq == cutlass.Int32(0) else cutlass.Int32(-1)
    return slot, head_idx, row_start, row_end, num_chunks, final_dst, dstate_dst


@cute.jit
def write_piece_item(mWorkItems, dst, slot, head_idx, row_start, row_end, num_chunks, final_dst, dstate_dst):
    mWorkItems[dst, 0] = slot
    mWorkItems[dst, 1] = head_idx
    mWorkItems[dst, 2] = cutlass.Int32(0)
    mWorkItems[dst, 3] = num_chunks
    mWorkItems[dst, 4] = cutlass.Int32(0)
    mWorkItems[dst, 5] = num_chunks
    mWorkItems[dst, 6] = row_start
    mWorkItems[dst, 7] = row_end
    mWorkItems[dst, WORK_ITEM_FINAL_DST] = final_dst
    mWorkItems[dst, WORK_ITEM_DSTATE_DST] = dstate_dst


@cute.jit
def single_wave_tables(
    n_threads: cutlass.Constexpr[int],
    pieces,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    heads,
    tidx,
    offsets,
    cuts,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    scheduler,
    summary_skip: cutlass.Constexpr[int] = 1,
    synchronize: cutlass.Constexpr[bool] = True,
):
    """Write a single sequence's two one-wave tables without sorting."""
    start = cutlass.Int32(offsets[0])
    length = cutlass.Int32(offsets[1]) - start
    chunks = cute.ceil_div(length, b_t)
    span_chunks = chunks_per_slot(unit_chunks, chunks, pieces)
    span_tokens, last = piece_span(pieces, unit_chunks, b_t, 1, False, length, span_chunks)
    for i in cutlass.range(tidx, cuts.shape[0], n_threads, unroll=1):
        cuts[i] = start + cutlass.min(cutlass.Int64(i) * span_tokens, cutlass.Int64(length)).to(cutlass.Int32)
    if tidx == 0:
        main_rows[0] = cutlass.Int32(0)
        main_rows[1] = (last + 1) * heads
        summary_rows[0] = cutlass.Int32(0)
        summary_items = last * heads
        if cutlass.const_expr(summary_skip == 0):
            summary_items = (last + 1) * heads if last > 0 else cutlass.Int32(0)
        summary_rows[1] = summary_items
        main_count[0] = (last + 1) * heads
        summary_count[0] = summary_items
    for i in cutlass.range(tidx, scheduler.shape[0], n_threads, unroll=1):
        scheduler[i] = cutlass.Int32(0)
    if cutlass.const_expr(work_items is not None):
        if tidx < (last + 1) * heads:
            slot = tidx // heads
            head = tidx % heads
            row_start = start + cutlass.min(cutlass.Int64(slot) * span_tokens, cutlass.Int64(length)).to(cutlass.Int32)
            row_end = start + cutlass.min(cutlass.Int64(slot + 1) * span_tokens, cutlass.Int64(length)).to(cutlass.Int32)
            row_chunks = cute.ceil_div(row_end - row_start, b_t)
            first = cutlass.Int32(0) if slot == 0 else cutlass.Int32(-1)
            final = cutlass.Int32(0) if slot == last else cutlass.Int32(-1)
            write_piece_item(work_items, tidx, slot, head, row_start, row_end, row_chunks, final, first)
            if cutlass.const_expr(work_items_summary is not None):
                if slot < last:
                    final = cutlass.Int32(0) if slot == last - 1 else cutlass.Int32(-1)
                    write_piece_item(work_items_summary, tidx, slot, head, row_start, row_end, row_chunks, final, first)
    if cutlass.const_expr(synchronize):
        nvvm.barrier_cta_sync()


@cute.jit
def write_item(
    gen: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    n_heads_out,
    mCuSeqlens,
    mStaging,
    mWorkItems,
    dst,
    src,
    expand_num: cutlass.Constexpr[int] = 1,
    chain: cutlass.Constexpr[bool] = False,
    mRowBase=None,
    mSlotRows=None,
    first_head_lo=None,
    item_base=None,
    first_slot: cutlass.Constexpr[int] = 0,
    mSeqPlan=None,
):
    """Final-table row ``dst`` from source item ``src``: the walk's staged row, (``gen``) the
    synthesized uncut item ``(0, nc, 0, nc)``, or (``chain``) the piece item regenerated from
    ``mCuSeqlens`` (then the piece-wise ``cu_pieces``), ``mRowBase`` and ``mSlotRows``.  ``mSeqPlan`` (the sequence plan of
    ``common/thd.py``): an uncut item stores its final state only where the plan's ``SEQ_PLAN_STORE`` word is nonzero."""
    if cutlass.const_expr(chain):
        slot, head_idx, row_start, row_end, num_chunks, final_dst, dstate_dst = piece_item_bounds(
            b_t, n_heads_out, mCuSeqlens, mRowBase, mSlotRows, src, expand_num, first_head_lo, first_slot
        )
        write_piece_item(mWorkItems, dst, slot, head_idx, row_start, row_end, num_chunks, final_dst, dstate_dst)
    elif cutlass.const_expr(gen):
        item = src
        if cutlass.const_expr(item_base is not None):
            item = src + item_base
        batch_idx, head_idx, batch_start, batch_end, batch_num_chunks = gen_item_bounds(b_t, n_heads_out, mCuSeqlens, item, expand_num)
        mWorkItems[dst, 0] = batch_idx
        mWorkItems[dst, 1] = head_idx
        mWorkItems[dst, 2] = cutlass.Int32(0)
        mWorkItems[dst, 3] = batch_num_chunks
        mWorkItems[dst, 4] = cutlass.Int32(0)
        mWorkItems[dst, 5] = batch_num_chunks
        mWorkItems[dst, 6] = batch_start
        mWorkItems[dst, 7] = batch_end
        final_dst = batch_idx
        if cutlass.const_expr(mSeqPlan is not None):
            final_dst = batch_idx if cutlass.Int32(mSeqPlan[batch_idx, SEQ_PLAN_STORE]) != cutlass.Int32(0) else cutlass.Int32(-1)
        mWorkItems[dst, WORK_ITEM_FINAL_DST] = final_dst
        mWorkItems[dst, WORK_ITEM_DSTATE_DST] = batch_idx
    else:
        for f in cutlass.range_constexpr(WORK_ITEM_FIELDS):
            mWorkItems[dst, cutlass.Int32(f)] = mStaging[src, cutlass.Int32(f)]


@cute.jit
def gen_interval_items(
    b_t: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    tidx,
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    span_chunks: cutlass.Int32,
    mCuSeqlens: cute.Tensor,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: cute.Tensor | None,
    expand_num: cutlass.Constexpr[int] = 1,
    first_head_lo=None,
    first_head_slots=None,
):
    """Checkpoint-seeded item synthesis: one work item per ``span_chunks``
    chunks of every (batch, head) tile, ``compute_start == write_start``
    (checkpoint-seeded, no warmup).  The span is a whole number of checkpoint
    intervals, so every item starts on a checkpoint row; the caller sizes it by
    the SM count.  No LPT sort; emission order is the atomic-counter order."""
    if tidx == 0:
        mCount[0] = cutlass.Int32(0)
        if cutlass.const_expr(mScheduler is not None):
            si = cutlass.Int32(0)
            while si < mScheduler.shape[0]:
                mScheduler[si] = cutlass.Int32(0)
                si = si + cutlass.Int32(1)
    nvvm.barrier_cta_sync()
    item = cutlass.Int32(tidx)
    while item < n_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_num_chunks = gen_item_bounds(b_t, n_heads_out, mCuSeqlens, item, expand_num)
        if cutlass.const_expr(first_head_lo is not None):
            if batch_idx < first_head_slots and head_idx < first_head_lo:
                batch_num_chunks = cutlass.Int32(0)
        j = cutlass.Int32(0)
        while j < batch_num_chunks:
            j_end = j + span_chunks
            j_end = j_end if j_end < batch_num_chunks else batch_num_chunks
            emit_item(mWorkItems, mCount, batch_idx, head_idx, j, j_end, j, j_end, batch_start, batch_end, batch_num_chunks)
            j = j + span_chunks
        item = item + cutlass.Int32(n_threads)


@cute.jit
def order_body(
    gen: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    order_elements: cutlass.Constexpr[int],
    tidx,
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    mCuSeqlens: cute.Tensor,
    mStaging: cute.Tensor | None,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: cute.Tensor | None,
    sKey,
    sIdx,
    sSpread,
    *,
    num_ctas: cutlass.Constexpr[int] = 0,
    expand_num: cutlass.Constexpr[int] = 1,
    chain: cutlass.Constexpr[bool] = False,
    mRowBase: cute.Tensor | None = None,
    mSlotRows: cute.Tensor | None = None,
    first_head_lo=None,
    item_base=None,
    first_slot: cutlass.Constexpr[int] = 0,
    mSeqPlan: cute.Tensor | None = None,
):
    """Bitonic-sort the staged items by ``compute_end - compute_start``,
    longest first, into ``work_items``; with ``gen`` synthesize the uncut item
    per (batch, head) from ``cu_seqlens`` instead, with ``chain`` the piece
    items from the piece-wise ``cu_seqlens``, the row bases ``mRowBase`` of this
    table and the main table's row bases ``mSlotRows`` that number the flat slots
    (``mCount`` holds their number).  Thread 0 also zeroes the
    scheduler ticket ring when one is passed.  ``mSeqPlan`` as in :func:`write_item`.  Caller owns ``sKey``/``sIdx`` (``n_threads *
    order_elements`` Int32 each) and a 2-cell ``sSpread``.  CTA-wide barriers
    inside: every thread of the calling CTA must reach it."""
    capacity = cutlass.const_expr(n_threads * order_elements)

    # ---- zero the scheduler ticket rings ---------------------------------------------
    if cutlass.const_expr(mScheduler is not None):
        if tidx == 0:
            si = cutlass.Int32(0)
            while si < mScheduler.shape[0]:
                mScheduler[si] = cutlass.Int32(0)
                si = si + cutlass.Int32(1)

    if cutlass.const_expr(gen):
        n = n_tiles
        if tidx == 0:
            mCount[0] = n_tiles
    else:
        n = mCount[0]

    # ---- copy through unsorted: past sort capacity, or one item per CTA --------------
    if (n > cutlass.Int32(capacity)) or (n <= cutlass.Int32(num_ctas)):
        i = tidx
        while i < n:
            write_item(
                gen,
                b_t,
                n_heads_out,
                mCuSeqlens,
                mStaging,
                mWorkItems,
                i,
                i,
                expand_num,
                chain,
                mRowBase,
                mSlotRows,
                first_head_lo,
                item_base,
                first_slot,
                mSeqPlan,
            )
            i = i + cutlass.Int32(n_threads)
    else:
        if tidx == 0:
            sSpread[0] = cutlass.Int32(2147483647)
            sSpread[1] = cutlass.Int32(-2147483648)

        b_pad = cutlass.Int32(1)
        while b_pad < n:
            b_pad = b_pad * cutlass.Int32(2)
        nvvm.barrier_cta_sync()
        kmin = cutlass.Int32(2147483647)
        kmax = cutlass.Int32(-2147483648)
        for e in cutlass.range_constexpr(order_elements):
            i = tidx + cutlass.Int32(e * n_threads)
            if i < n:
                if cutlass.const_expr(chain):
                    slot, head_idx, row_start, row_end, key, final_dst, dstate_dst = piece_item_bounds(
                        b_t, n_heads_out, mCuSeqlens, mRowBase, mSlotRows, i, expand_num, first_head_lo, first_slot
                    )
                elif cutlass.const_expr(gen):
                    item = i
                    if cutlass.const_expr(item_base is not None):
                        item = i + item_base
                    batch_idx, head_idx, batch_start, batch_end, batch_num_chunks = gen_item_bounds(b_t, n_heads_out, mCuSeqlens, item, expand_num)
                    key = batch_num_chunks
                else:
                    key = mStaging[i, 5] - mStaging[i, 4]
                sKey[i] = key
                sIdx[i] = i
                kmin = kmin if kmin < key else key
                kmax = kmax if kmax > key else key
            elif i < b_pad:
                sKey[i] = cutlass.Int32(-2147483648)
                sIdx[i] = i

        nvvm.atomicrmw("min", sSpread.data_ptr(0), kmin, space=nvvm.SharedSpace.shared_cta)
        nvvm.atomicrmw("max", sSpread.data_ptr(1), kmax, space=nvvm.SharedSpace.shared_cta)
        nvvm.barrier_cta_sync()
        if sSpread[0] == sSpread[1]:
            # ---- every key equal and nothing to sort ---------------------------------
            i2 = tidx
            while i2 < n:
                write_item(
                    gen,
                    b_t,
                    n_heads_out,
                    mCuSeqlens,
                    mStaging,
                    mWorkItems,
                    i2,
                    i2,
                    expand_num,
                    chain,
                    mRowBase,
                    mSlotRows,
                    first_head_lo,
                    item_base,
                    first_slot,
                    mSeqPlan,
                )
                i2 = i2 + cutlass.Int32(n_threads)
        else:
            # ---- bitonic sort, descending: k = subsequence width, j = distance -------
            k = cutlass.Int32(2)
            while k <= b_pad:
                j = k // cutlass.Int32(2)
                while j > 0:
                    for e in cutlass.range_constexpr(order_elements):
                        i = tidx + cutlass.Int32(e * n_threads)
                        if i < b_pad:
                            l = i ^ j
                            if l > i:
                                ki = sKey[i]
                                kl = sKey[l]
                                up = (i // k) % cutlass.Int32(2) == 0
                                dn = (i // k) % cutlass.Int32(2) == 1
                                swap = (up and ki < kl) or (dn and ki > kl)
                                if swap:
                                    sKey[i] = kl
                                    sKey[l] = ki
                                    si = sIdx[i]
                                    sIdx[i] = sIdx[l]
                                    sIdx[l] = si
                    nvvm.barrier_cta_sync()
                    j = j // cutlass.Int32(2)
                k = k * cutlass.Int32(2)

            # ---- write the table in sorted order -------------------------------------
            for e in cutlass.range_constexpr(order_elements):
                i = tidx + cutlass.Int32(e * n_threads)
                if i < n:
                    src = sIdx[i]
                    write_item(
                        gen,
                        b_t,
                        n_heads_out,
                        mCuSeqlens,
                        mStaging,
                        mWorkItems,
                        i,
                        src,
                        expand_num,
                        chain,
                        mRowBase,
                        mSlotRows,
                        first_head_lo,
                        item_base,
                        first_slot,
                        mSeqPlan,
                    )


@cute.jit
def write_level_item(n_heads_out, mCuSeqlens, mWorkItems, dst, chain, chunk_start, chunk_end, expand_num: cutlass.Constexpr[int] = 1):
    """Levelled-table row ``dst``: chunks ``[chunk_start, chunk_end)`` of chain ``chain = batch * n_heads_out + head``, started
    from the sequence's state row and stored back to it."""
    batch_idx = chain // n_heads_out
    mWorkItems[dst, 0] = batch_idx
    mWorkItems[dst, 1] = chain - batch_idx * n_heads_out
    mWorkItems[dst, 2] = chunk_start
    mWorkItems[dst, 3] = chunk_end
    mWorkItems[dst, 4] = chunk_start
    mWorkItems[dst, 5] = chunk_end
    mWorkItems[dst, 6] = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_idx)
    mWorkItems[dst, 7] = expanded_cu_seqlen(expand_num, mCuSeqlens, batch_idx + cutlass.Int32(1))
    mWorkItems[dst, WORK_ITEM_FINAL_DST] = batch_idx
    mWorkItems[dst, WORK_ITEM_DSTATE_DST] = batch_idx if chunk_start == cutlass.Int32(0) else cutlass.Int32(-1)


@cute.jit
def level_borders_below(x, q, rem, shares: cutlass.Constexpr[int]):
    """How many of the share borders ``b * q + min(b, rem)``, ``b`` in ``[0, shares)``, lie below line slot ``x``."""
    wide = q + cutlass.Int32(1)
    low = (x + q) // wide
    high = (x - rem + q - cutlass.Int32(1)) // q
    high = high if high < cutlass.Int32(shares) else cutlass.Int32(shares)
    return low if x <= rem * wide else high


@cute.jit
def level_border_cut(b, q, rem, chunks, unit: cutlass.Constexpr[int] = 1):
    """``(group, off)`` of share border ``b`` of the levelled table: the group of chains the border falls into and the
    line slots of that group below it (0: the border cuts nothing).  A border inside a block of ``unit`` chunks stands at
    the block's end (GDP's sub-token expansion; 1 elsewhere), and a border that would leave a first part of an odd
    number of chunks stands one block higher (the chunks of a chain run in pairs).  ``chunks`` must not be 0."""
    border = b * q + (b if b < rem else rem)
    off = border - (border // chunks) * chunks
    if cutlass.const_expr(unit > 1):
        into = off - (off // cutlass.Int32(unit)) * cutlass.Int32(unit)
        border = border + (cutlass.Int32(unit) - into if into != cutlass.Int32(0) else cutlass.Int32(0))
        off = border - (border // chunks) * chunks
    border = border + (cutlass.Int32(unit) if (off != cutlass.Int32(0)) and (((chunks - off) & cutlass.Int32(1)) != cutlass.Int32(0)) else cutlass.Int32(0))
    cut_group = border // chunks
    return cut_group, border - cut_group * chunks


@cute.jit
def level_planned_chunks(b_t: cutlass.Constexpr[int], n_rows, n_batch):
    """Chunks per chain a levelled plan was admitted for: the batch's ``n_rows`` token rows shared out to its ``n_batch``
    sequences.  The prologue lays the levelled table out for this count and takes the table only for a batch whose
    every sequence has it (:func:`level_vote`), a last chunk that is not full counted as one: another count is another shape."""
    return cute.ceil_div(n_rows // (n_batch if n_batch > cutlass.Int32(0) else cutlass.Int32(1)), b_t)


@cute.jit
def level_chunks_fit(shares: cutlass.Constexpr[int], groups, chunks, unit: cutlass.Constexpr[int] = 1):
    """:func:`level_plan_shape`'s conditions on the chunk count, on the device: chains of at least two blocks of ``unit``
    chunks, whole blocks, and a share longer than a chain by the move's reach.  Where they hold, every row index of the levelled table of
    ``groups`` groups of ``chunks`` chunks on ``shares`` shares lies inside the table, whatever the sequences' own lengths
    are."""
    whole = cutlass.Boolean(True)
    if cutlass.const_expr(unit > 1):
        whole = chunks - (chunks // cutlass.Int32(unit)) * cutlass.Int32(unit) == cutlass.Int32(0)
    return whole and (chunks >= cutlass.Int32(2 * unit)) and ((groups * chunks) // cutlass.Int32(shares) > chunks + cutlass.Int32(2 * (unit - 1)))


@cute.jit
def level_vote(
    b_t: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    shares: cutlass.Constexpr[int],
    tidx,
    n_batch: cutlass.Int32,
    groups,
    chunks,
    mCuSeqlens: cute.Tensor,
    sVerdict,
    *,
    expand_num: cutlass.Constexpr[int] = 1,
    mPoolRows: cute.Tensor | None = None,
):
    """A prologue CTA's verdict on the levelled table of ``groups`` groups of ``chunks`` chunks on ``shares`` shares, left
    in ``sVerdict[0]`` (one Int32 of shared memory, the caller's) in front of ONE CTA-wide barrier of the caller;
    :func:`level_takes` reads it behind that barrier.  The CTA's last warp forms it, the warp with the fewest rows to
    write: lane ``l`` checks the sequences ``l, l + 32, ...`` -- each has ``chunks`` chunks and, where the state lives in
    a pool (``mPoolRows``, the row per sequence), a row no sequence in front of it names -- the warp votes, and its
    first lane stores the vote together with :func:`level_chunks_fit`.  A levelled chain is cut where ``chunks`` says,
    and its second item starts from the row its first item stored: a batch of other lengths, or one whose row another
    sequence stores, takes the uncut table.  Every thread of the CTA calls this in converged control flow."""
    lane = tidx - cutlass.Int32(n_threads - WARP_SIZE)
    if lane >= cutlass.Int32(0):
        agrees = cutlass.Boolean(True)
        # every loop below runs the same turns in every lane: the warp stays converged up to its vote
        first = cutlass.Int32(0)
        while first < n_batch:
            seq = first + lane
            mine = seq < n_batch
            at = seq if mine else cutlass.Int32(0)  # a lane without a sequence reads sequence 0's words and drops them
            seq_start = expanded_cu_seqlen(expand_num, mCuSeqlens, at)
            seq_end = expanded_cu_seqlen(expand_num, mCuSeqlens, at + cutlass.Int32(1))
            if cutlass.const_expr(mPoolRows is not None):
                row = mPoolRows[at]
            agrees = agrees and ((not mine) or (cute.ceil_div(seq_end - seq_start, b_t) == chunks))
            if cutlass.const_expr(mPoolRows is not None):
                last = first + cutlass.Int32(WARP_SIZE - 1)
                last = last if last < n_batch else n_batch
                other = cutlass.Int32(0)
                while other < last:
                    agrees = agrees and ((not mine) or (other >= seq) or (mPoolRows[other] != row))
                    other = other + cutlass.Int32(1)
            first = first + cutlass.Int32(WARP_SIZE)
        warp_agrees = cutlass.Boolean(nvvm.vote_sync(0xFFFFFFFF, agrees, "all"))
        if lane == cutlass.Int32(0):
            sVerdict[0] = cutlass.Int32(1) if (warp_agrees and level_chunks_fit(shares, groups, chunks, expand_num)) else cutlass.Int32(0)


@cute.jit
def level_takes(sVerdict):
    """Whether the batch takes the levelled table: the CTA's verdict (:func:`level_vote`), one value for every thread of
    the CTA, read behind the barrier that follows the vote."""
    return sVerdict[0] != cutlass.Int32(0)


@cute.jit
def level_word(mScheduler, border, bank: cutlass.Constexpr[int] = 0):
    """The level word of share border ``border`` in the scheduler region of a level plan (behind the ticket words), in the
    bank of words that starts ``bank`` words behind them (:func:`level_scheduler_words`)."""
    return mScheduler.iterator + (cutlass.Int32(LEVEL_WORD_BASE + bank) + border)


@cute.jit
def level_order_entry(row, mLevelOrder):
    """The order entry of work-item ``row`` of a level plan (a row below the item count), one value across the calling
    warp -- nobody writes the table during the launch: ``+b`` the row is the first part of the tile cut at share border
    ``b`` and sets level word ``b`` behind its state store, ``-b`` it continues that tile and is held until the word is
    set, 0 neither."""
    return cute.arch.make_warp_uniform(cutlass.Int32(mLevelOrder[row]))


@cute.jit
def level_set(order, mScheduler, async_reader: cutlass.Constexpr[bool], bank: cutlass.Constexpr[int] = 0):
    """Level plan: every calling lane has stored the state of an item whose order entry ``order`` is ``+b``.  Each lane
    adds 1 to level word ``b`` with release -- behind a proxy fence where the second part's seed is read through the async
    proxy (``async_reader``: a TMA or bulk copy) -- so the lanes' stores are ordered in front of whoever acquires the full
    count.  The callers are every lane of the kernel's compute group 1."""
    release_add(level_word(mScheduler, order, bank), 1, async_reader)


@cute.jit
def level_hold(lanes: cutlass.Constexpr[int], row, mLevelOrder, mScheduler, bank: cutlass.Constexpr[int] = 0):
    """Level plan: the calling warp holds work-item ``row`` (a row below the item count) until the item in front of it in
    its tile has stored its state.  A row whose order entry is ``-b`` continues the tile cut at share border ``b``: the
    lanes poll level word ``b``, as one warp, until it reads the count of the lanes that add to it (``level_set``, the
    ``lanes`` of the CTA that ran the first part) and take one acquire load.  Returns 0, computed from that load on a held
    row (``tile_dsl.handover.acquired_zero``): the caller adds it to the row it goes on with and to the word it
    publishes, so nothing of the item can be addressed in front of the acquire.  The caller is a whole warp in converged
    control flow with one ``row``.

    The zero is the acquired count minus ``lanes`` and not the count masked by the release-zero: the load warp must not
    read that argument (a level plan).  The warp leaves the poll only when every lane has read that count, exactly one
    row of the table adds to a word and adds exactly that many, the word is cleared in front of the launch and nothing
    else stores it, so the acquire load behind the poll returns exactly that count in every lane."""
    hold = cutlass.Int32(0)
    order = level_order_entry(row, mLevelOrder)
    if order < cutlass.Int32(0):
        count = poll_then_acquire(level_word(mScheduler, cutlass.Int32(0) - order, bank), cutlass.Int32(lanes), True)
        hold = acquired_zero(count, lanes)
    return hold


@cute.jit
def level_order_body(
    b_t: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    order_elements: cutlass.Constexpr[int],
    num_ctas: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    tidx,
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    n_batch: cutlass.Int32,
    n_rows: cutlass.Int32,
    mCuSeqlens: cute.Tensor,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: cute.Tensor | None,
    sKey,
    sIdx,
    sSpread,
    sVerdict,
    *,
    expand_num: cutlass.Constexpr[int] = 1,
    mLevelOrder: cute.Tensor | None = None,
    mPoolRows: cute.Tensor | None = None,
):
    """The levelled work-item table of ``n_tiles`` chains of ONE length -- the chunk count the batch's ``n_rows`` token
    rows give its ``n_batch`` sequences (:func:`level_planned_chunks`) -- for ``num_ctas`` CTAs, every row in closed
    form, in place of :func:`order_body`'s no-cuts table.  The chains form groups of ``group`` adjacent ones (the value
    heads of one key head): a group is cut at one chunk and its chains stand in adjacent rows, so CTAs that become free
    together draw chains that load the same key rows.  The ``groups = n_tiles // group`` groups lie end to end on a line
    of ``groups * chunks`` slots in table order, shared out to ``shares = num_ctas // group`` shares: share ``b`` owns
    the slots from border ``b * q + min(b, rem)`` (:func:`level_border_cut`) to the next one.  A group's line slots
    ``[a, e)`` are its chunks ``[chunks - e, chunks - a)``, so of a group across border ``b`` the FIRST chunks open share
    ``b`` and the LAST chunks close share ``b - 1``.  Rows, each ``group`` times, sibling ``s`` of group row ``r`` in row
    ``group * r + s``::

        [0, shares)                      share b's opening group: whole, or the first chunks of the group across border b
        [shares, groups)                 every other whole group, table order
        [groups, groups + cuts)          the closing parts, longest first, ties in table order

    so that the ticket hands every opening part out in front of every closing part.  Every part names its sequence as
    ``final_dst``: it starts from the sequence's state row and stores its exit state there; only the part that owns chunk 0
    names it as ``dstate_dst``.  The table has ``n_tiles + group * cuts`` rows, at most ``n_tiles + num_ctas - 1``.
    ``mLevelOrder``, when passed, receives one entry per row written here: ``+w``, ``w = group * b + s``, for sibling
    ``s``'s opening part of the group across border ``b`` (it sets level word ``w`` behind its state store) and 0 for a
    whole chain; that chain's closing part gets ``-w`` (it is held until level word ``w`` is set) from
    :func:`level_closing_body`.  Thread 0 also zeroes every word of the scheduler region it is passed -- the ticket and,
    in a region of :func:`level_scheduler_words` words, the level words -- on every call.

    The table needs what :func:`level_plan_shape` asks of the shape and a batch that agrees with it, which only the
    device sees.  The CTA's last warp checks the batch (:func:`level_vote`) while the threads that own rows write them,
    wherever the chunk count alone allows the table (:func:`level_chunks_fit`: the rows then lie inside ``[0, n_tiles)``
    for any batch).  Behind one CTA-wide barrier every thread reads the verdict: a batch that takes the table is done;
    for any other -- a sequence of another chunk count, a chain of fewer than two chunks, a pool row
    named twice -- the CTA writes the uncut table over rows ``[0, n_tiles)`` through :func:`order_body`, with the order
    entry 0 for each row and the item count.  Caller owns ``sKey`` / ``sIdx`` / ``sSpread`` (:func:`order_body`'s) and
    ``sVerdict``; every thread of the calling CTA must reach the barriers inside.

    On the levelled path this body writes rows ``[0, n_tiles)`` and their order entries; the closing parts' rows, their
    order entries and the item count are :func:`level_closing_body`'s, which runs in another CTA of the same launch,
    decides from the same words and writes nothing in front of its own verdict (the rows of the two are disjoint and
    every thread of either forms its border's cut from the same closed form)."""
    if cutlass.const_expr(num_ctas // group < 1 or num_ctas > n_threads):
        raise ValueError(f"a levelled table needs a share and a prologue thread per CTA: {num_ctas} CTAs in groups of {group}, {n_threads} threads")
    if cutlass.const_expr(mScheduler is not None):
        if tidx == 0:
            si = cutlass.Int32(0)
            while si < mScheduler.shape[0]:
                mScheduler[si] = cutlass.Int32(0)
                si = si + cutlass.Int32(1)

    shares = cutlass.Int32(num_ctas // group)
    chunks = level_planned_chunks(b_t, n_rows * cutlass.Int32(expand_num), n_batch)
    groups = n_tiles // cutlass.Int32(group)
    level_vote(b_t, n_threads, num_ctas // group, tidx, n_batch, groups, chunks, mCuSeqlens, sVerdict, expand_num=expand_num, mPoolRows=mPoolRows)

    # ---- the levelled rows, in front of the verdict: the threads that own rows do not wait for the warp that checks the batch ----
    if level_chunks_fit(num_ctas // group, groups, chunks, expand_num):
        slots = groups * chunks
        q = slots // shares
        rem = slots - q * shares

        # ---- thread b owns border b: share b's opening group -------------------------------------------------
        if tidx < shares:
            cut_group, cut_off = level_border_cut(tidx, q, rem, chunks, expand_num)
            for sibling in cutlass.range_constexpr(group):
                dst = tidx * cutlass.Int32(group) + cutlass.Int32(sibling)
                write_level_item(
                    n_heads_out,
                    mCuSeqlens,
                    mWorkItems,
                    dst,
                    cut_group * cutlass.Int32(group) + cutlass.Int32(sibling),
                    cutlass.Int32(0),
                    chunks - cut_off,
                    expand_num,
                )
                if cutlass.const_expr(mLevelOrder is not None):
                    mLevelOrder[dst] = dst if cut_off != cutlass.Int32(0) else cutlass.Int32(0)

        # ---- the whole groups that open no share ----
        item = tidx
        while item < groups:
            first_raw = level_borders_below(item * chunks - cutlass.Int32(2 * expand_num - 1), q, rem, num_ctas // group)
            past_raw = level_borders_below((item + cutlass.Int32(1)) * chunks, q, rem, num_ctas // group)
            before = first_raw
            opened = cutlass.Boolean(False)
            b = first_raw
            while b < past_raw:
                opened_group, _ = level_border_cut(b, q, rem, chunks, expand_num)
                opened = opened or (opened_group == item)
                before = before + (cutlass.Int32(1) if opened_group < item else cutlass.Int32(0))
                b = b + cutlass.Int32(1)
            if not opened:
                for sibling in cutlass.range_constexpr(group):
                    dst = (shares + item - before) * cutlass.Int32(group) + cutlass.Int32(sibling)
                    write_level_item(
                        n_heads_out, mCuSeqlens, mWorkItems, dst, item * cutlass.Int32(group) + cutlass.Int32(sibling), cutlass.Int32(0), chunks, expand_num
                    )
                    if cutlass.const_expr(mLevelOrder is not None):
                        mLevelOrder[dst] = cutlass.Int32(0)
            item = item + cutlass.Int32(n_threads)

    nvvm.barrier_cta_sync()
    if not level_takes(sVerdict):
        # ---- the uncut table, over the rows above: no row sets a level word and none is held for one ----------
        if cutlass.const_expr(mLevelOrder is not None):
            entry = tidx
            while entry < n_tiles:
                mLevelOrder[entry] = cutlass.Int32(0)
                entry = entry + cutlass.Int32(n_threads)
        order_body(
            True,
            b_t,
            n_threads,
            order_elements,
            tidx,
            n_heads_out,
            n_tiles,
            mCuSeqlens,
            None,
            mCount,
            mWorkItems,
            None,
            sKey,
            sIdx,
            sSpread,
            expand_num=expand_num,
        )


@cute.jit
def level_closing_body(
    b_t: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    num_ctas: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    tidx,
    n_heads_out: cutlass.Int32,
    n_tiles: cutlass.Int32,
    n_batch: cutlass.Int32,
    n_rows: cutlass.Int32,
    mCuSeqlens: cute.Tensor,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    sRank,
    sVerdict,
    *,
    expand_num: cutlass.Constexpr[int] = 1,
    mLevelOrder: cute.Tensor | None = None,
    mPoolRows: cute.Tensor | None = None,
):
    """The closing parts of :func:`level_order_body`'s table -- rows ``[n_tiles, n_tiles + group * cuts)``, longest first,
    ties in table order, the siblings of a group in adjacent rows -- their order entries (``-w``) and the item count
    ``n_tiles + group * cuts`` into ``mCount``, for a CTA of its own in the same launch.  Thread ``b`` owns border ``b``
    (the same closed form as in the other body).  Where the batch does not take the levelled table
    (:func:`level_vote`, :func:`level_takes`: the same verdict as the other body's, from the same words) this body
    writes nothing: the uncut table and its count are the other body's.

    The row of a closing part is its rank among the closing parts.  Thread ``b`` leaves border ``b``'s key in word ``b``
    of ``sRank`` (the caller's, ``num_ctas // group`` Int32 of shared memory, written once): the closing part's length
    times the shares plus ``shares - b``, so that a larger key is a longer part or an equal one of an earlier border.
    Behind ONE CTA-wide barrier it reads the verdict (``sVerdict``, the caller's) and counts the borders with a larger
    key, one load and one compare each.  Every thread of the calling CTA must reach that barrier."""
    shares = cutlass.Int32(num_ctas // group)
    chunks = level_planned_chunks(b_t, n_rows * cutlass.Int32(expand_num), n_batch)
    groups = n_tiles // cutlass.Int32(group)
    slots = groups * chunks
    q = slots // shares
    rem = slots - q * shares

    cut_group = cutlass.Int32(0)
    cut_off = cutlass.Int32(0)
    key = cutlass.Int32(0)
    if tidx < shares:
        # a chunk count the table cannot be laid out for takes no levelled table: its keys are formed, never used
        cut_group, cut_off = level_border_cut(tidx, q, rem, chunks if chunks > cutlass.Int32(0) else cutlass.Int32(1), expand_num)
        key = cut_off * shares + (shares - tidx)
        sRank[tidx] = key
    level_vote(b_t, n_threads, num_ctas // group, tidx, n_batch, groups, chunks, mCuSeqlens, sVerdict, expand_num=expand_num, mPoolRows=mPoolRows)
    nvvm.barrier_cta_sync()

    if tidx < shares:
        if level_takes(sVerdict):
            ahead = cutlass.Int32(0)
            for other in cutlass.range_constexpr(1, num_ctas // group):
                ahead = ahead + (cutlass.Int32(1) if sRank[other] > key else cutlass.Int32(0))
            if cut_off != cutlass.Int32(0):
                for sibling in cutlass.range_constexpr(group):
                    dst = n_tiles + ahead * cutlass.Int32(group) + cutlass.Int32(sibling)
                    write_level_item(
                        n_heads_out,
                        mCuSeqlens,
                        mWorkItems,
                        dst,
                        cut_group * cutlass.Int32(group) + cutlass.Int32(sibling),
                        chunks - cut_off,
                        chunks,
                        expand_num,
                    )
                    if cutlass.const_expr(mLevelOrder is not None):
                        mLevelOrder[dst] = cutlass.Int32(0) - (tidx * cutlass.Int32(group) + cutlass.Int32(sibling))
            if tidx == 0:
                # border 0 cuts nothing: exactly the cut borders have a larger key, so its count is their number
                mCount[0] = n_tiles + ahead * cutlass.Int32(group)


@cute.jit
def launch(
    split: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    log_gate: cutlass.Constexpr[bool],
    safe_gate: cutlass.Constexpr[bool],
    a_is_log: cutlass.Constexpr[bool],
    overhead_chunks: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    warmup_cap: cutlass.Constexpr[int],
    n_heads_out: cutlass.Int32,
    num_sms: cutlass.Constexpr[int],
    n_tiles: cutlass.Int32,
    ideal_chunks: cutlass.Int32,
    batch_size: cutlass.Int32,
    log2_thresh: cutlass.Float32,
    mGate: cute.Tensor | None,
    mA: cute.Tensor | None,
    mDtBias: cute.Tensor | None,
    mCuSeqlens: cute.Tensor,
    mChunkVals: cute.Tensor | None,
    mStaging: cute.Tensor | None,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor | None,
    n_scan_ctas: cutlass.Int32,
    n_walk_ctas: cutlass.Int32,
    stream: cuda.CUstream,
    item_limit_word: cute.Tensor | None = None,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
) -> None:
    if cutlass.const_expr(split):
        frost_split_k_plan(
            b_t,
            overhead_chunks,
            expand_num,
            n_heads_out,
            num_sms,
            n_tiles,
            ideal_chunks,
            batch_size,
            mCuSeqlens,
            mChunkVals,
            mCount,
            n_scan_ctas,
            item_limit_word,
            gate_sms,
            gate_chain_pieces,
            gate_tail,
        ).launch(grid=(1, 1, 1), block=(PLAN_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)
        frost_split_k_scan_scalar(
            b_t,
            log_gate,
            safe_gate,
            a_is_log,
            overhead_chunks,
            expand_num,
            n_heads_out,
            num_sms,
            n_tiles,
            ideal_chunks,
            batch_size,
            mGate,
            mA,
            mDtBias,
            mCuSeqlens,
            mChunkVals,
            mCount,
            n_scan_ctas,
        ).launch(
            grid=(n_scan_ctas, -(-n_heads_out // WARP_SIZE), 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )
        frost_split_k_walk(
            b_t,
            overhead_chunks,
            expand_num,
            warmup_cap,
            n_heads_out,
            num_sms,
            n_tiles,
            ideal_chunks,
            log2_thresh,
            mCuSeqlens,
            mChunkVals,
            mStaging,
            mCount,
            n_scan_ctas,
            item_limit_word,
        ).launch(
            grid=(n_walk_ctas, 1, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )


compiled_cache = {}


class SplitTableFacts(NamedTuple):
    """What :func:`launch` is compiled with (the constexprs) and fed per call (the scalars), derived once from the gate,
    cu_seqlens and the machine; :func:`build_split_table` and the GDN warmup hosts share the derivation."""

    split: bool
    b_t: int
    log_gate: bool
    safe_gate: bool
    overhead_chunks: int
    expand_num: int
    warmup_cap: int
    n_heads_out: int
    num_sms: int
    n_tiles: int
    ideal_chunks: int
    batch_size: int
    log2_threshold: float
    n_scan_ctas: int
    n_walk_ctas: int
    gate_elem_bytes: int


def split_table_facts(gate, cu_seqlens, *, split, n_tiles, ideal_chunks, num_sms, b_t, log2_threshold, log_gate, safe_gate, expand_num) -> SplitTableFacts:
    if log2_threshold is None:
        log2_threshold = DEFAULT_LOG2_THRESHOLD
    n_heads_out = gate.shape[1]
    batch_size = cu_seqlens.shape[0] - 1
    n_scan_ctas = chunk_scratch_rows(gate.shape[0] * int(expand_num), batch_size, b_t)
    return SplitTableFacts(
        bool(split),
        int(b_t),
        bool(log_gate),
        bool(safe_gate),
        max(1, OVERHEAD_TOKENS // b_t),
        int(expand_num),
        warmup_cap_chunks(int(expand_num)),
        int(n_heads_out),
        int(num_sms),
        int(n_tiles),
        int(ideal_chunks or 0),
        int(batch_size),
        float(log2_threshold),
        int(n_scan_ctas),
        int(batch_size * n_heads_out),
        get_dtype(gate.dtype).width // 8,
    )


class TableRecipe(NamedTuple):
    """Build-time facts of one split-table launch: everything static is
    settled once so :func:`run_table` can replay the call as a straight
    line.  Produced by :func:`build_split_table`."""

    compiled: object
    split: bool
    safe_gate: bool
    n_heads_out: int
    n_tiles: int
    num_sms: int
    ideal_chunks: int
    batch_size: int
    log2_threshold: float
    n_scan_ctas: int
    n_walk_ctas: int
    expand_num: int


def run_table(
    r, gate, a_log, dt_bias, cu_seqlens, chunk_scratch, item_scratch, work_items, work_count, scheduler_counter, stream, *, expand_num=1, item_limit_word=None
) -> None:
    """The lowered split-table launch: no validation, no key build.  Only
    buffers move between calls; every scalar comes from the recipe
    (``expand_num`` is compiled in)."""
    r.compiled(
        r.n_heads_out,
        r.n_tiles,
        r.ideal_chunks,
        r.batch_size,
        r.log2_threshold,
        gate if r.split else None,
        a_log if r.safe_gate else None,
        dt_bias if r.safe_gate else None,
        cu_seqlens,
        chunk_scratch if r.split else None,
        item_scratch if r.split else None,
        work_items,
        work_count,
        scheduler_counter,
        r.n_scan_ctas,
        r.n_walk_ctas,
        cuda.CUstream(int(stream)),
        item_limit_word,
    )


def build_split_table(
    gate,
    cu_seqlens,
    work_items,
    work_count,
    *,
    ideal_chunks=None,
    n_tiles,
    num_sms,
    b_t,
    chunk_scratch=None,
    item_scratch=None,
    log2_threshold=None,
    log_gate=False,
    safe_gate=False,
    a_log=None,
    a_is_log=True,
    dt_bias=None,
    scheduler_counter,
    split=True,
    expand_num=1,
    opt_level,
    stream,
    item_limit_word=None,
) -> "TableRecipe":
    """Fill ``work_items``/``work_count`` with the split-K partition of the
    scalar ``gate (total_tokens, HO)`` / ``cu_seqlens (B+1,) int32``;
    ``log_gate`` means natural-log decay rather than linear alpha.  With
    ``safe_gate`` the gate holds RAW logits and the scan applies
    ``-exp(a_log[h]) * softplus(g + dt_bias[h])`` so cuts land on true decay;
    ``a_log`` / ``dt_bias`` may each be None under ``safe_gate`` (unit
    amplitude / zero bias); ``a_log`` holds ``log(-A)`` under ``a_is_log`` and
    ``A`` itself otherwise.

    With ``split=False`` nothing launches; each main kernel's prologue
    synthesizes the no-cuts table itself (``order_gen``).

    ``work_items`` and ``item_scratch`` are ``(max_items, WORK_ITEM_FIELDS)``
    int32 with ``max_items >= max_work_items(...)``; ``work_count`` is
    ``(1,)`` int32; ``chunk_scratch`` is ``(>= split_scratch_rows(...), HO)``
    fp32, whose LAST row carries the plan rather than a chunk value.
    ``scheduler_counter`` cells are zeroed by the order phase, the count by the
    plan.  ``expand_num`` scales every device-side ``cu_seqlens`` read onto
    GDP's expanded sub-token timeline, so the gate and all chunk geometry are
    in ``cu * expand_num`` units without materializing that array (1 = off)."""
    if not safe_gate:
        a_log = None
        dt_bias = None
    f = split_table_facts(
        gate,
        cu_seqlens,
        split=split,
        n_tiles=n_tiles,
        ideal_chunks=ideal_chunks,
        num_sms=num_sms,
        b_t=b_t,
        log2_threshold=log2_threshold,
        log_gate=log_gate,
        safe_gate=safe_gate,
        expand_num=expand_num,
    )
    n_heads_out, batch_size, gate_elem_bytes = f.n_heads_out, f.batch_size, f.gate_elem_bytes
    log2_threshold = f.log2_threshold
    n_scan_ctas, n_walk_ctas = f.n_scan_ctas, f.n_walk_ctas
    overhead_chunks, warmup_cap = f.overhead_chunks, f.warmup_cap
    cu_stream = cuda.CUstream(int(stream))
    gate_sms = int(num_sms) if item_limit_word is not None else 0

    key = (
        bool(split),
        b_t,
        num_sms,
        bool(log_gate),
        bool(safe_gate),
        bool(a_is_log),
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        int(expand_num),
        current_device(),
        int(opt_level),
        item_limit_word is not None,
    )
    if key not in compiled_cache:

        dt_bias_c = None
        if dt_bias is not None:
            dt_bias_c = from_dlpack(dt_bias, assumed_align=4)
            dt_bias_c.mark_compact_shape_dynamic(mode=0, stride_order=tuple(range(len(dt_bias.shape))), divisibility=1)
        chunk_scratch_c = None
        item_scratch_c = None
        if split:
            chunk_scratch_c = from_dlpack(chunk_scratch, assumed_align=4)
            chunk_scratch_c.mark_layout_dynamic(leading_dim=1)
            item_scratch_c = from_dlpack(item_scratch, assumed_align=4)
            item_scratch_c.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_items_c = from_dlpack(work_items, assumed_align=4)
        work_items_c.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_c = from_dlpack(work_count, assumed_align=4)
        work_count_c.mark_compact_shape_dynamic(mode=0, stride_order=(0,), divisibility=1)
        compiled_cache[key] = cute.compile(
            launch,
            bool(split),
            b_t,
            bool(log_gate),
            bool(safe_gate),
            bool(a_is_log),
            overhead_chunks,
            int(expand_num),
            warmup_cap,
            cutlass.Int32(n_heads_out),
            int(num_sms),
            cutlass.Int32(n_tiles),
            cutlass.Int32(ideal_chunks),
            cutlass.Int32(batch_size),
            cutlass.Float32(log2_threshold),
            from_dlpack(gate, assumed_align=(8 if gate_elem_bytes == 2 else 4)).mark_layout_dynamic(leading_dim=len(gate.shape) - 1) if split else None,
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            dt_bias_c,
            from_dlpack(cu_seqlens, assumed_align=4).mark_layout_dynamic(),
            chunk_scratch_c,
            item_scratch_c,
            work_items_c,
            work_count_c,
            from_dlpack(scheduler_counter, assumed_align=4).mark_layout_dynamic(),
            cutlass.Int32(n_scan_ctas),
            cutlass.Int32(n_walk_ctas),
            cu_stream,
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            gate_sms,
            options=f"--enable-tvm-ffi --opt-level {int(opt_level)}",
        )
    compiled_cache[key](
        n_heads_out,
        n_tiles,
        ideal_chunks,
        batch_size,
        float(log2_threshold),
        gate,
        a_log,
        dt_bias,
        cu_seqlens,
        chunk_scratch,
        item_scratch,
        work_items,
        work_count,
        scheduler_counter,
        n_scan_ctas,
        n_walk_ctas,
        cu_stream,
        item_limit_word,
    )
    return TableRecipe(
        compiled_cache[key],
        bool(split),
        bool(safe_gate),
        n_heads_out,
        n_tiles,
        num_sms,
        int(ideal_chunks),
        batch_size,
        float(log2_threshold),
        n_scan_ctas,
        n_walk_ctas,
        int(expand_num),
    )


frost_split_k_plan.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_split_k_scan_scalar.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_split_k_walk.set_name_prefix("cudnn", remove_cutlass_symbol=False)
