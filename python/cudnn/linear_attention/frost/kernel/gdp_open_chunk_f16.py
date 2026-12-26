# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two kernels around the forwards of a GDP ``open_chunk`` call (``common/gdp_slot.py`` has the slot's layout).

A sequence at position ``p`` with ``L`` new tokens has ``o = p % 64`` tokens open in its slot.  The call runs it as up
to two sequences of the ``call_invariant`` forward, each from the state pool row and each placed by a sequence plan
(``common/thd.py``):

* slot: tokens ``[0, min(o + L, 64))`` of the open block, k / v read from the slot's rows, q and O for the tokens from
  ``o`` on; stores the state when the block closes.  Not run for a sequence that starts on a boundary with a whole block
  of its own.
* rest: the tokens behind the open block, read from the call's rows: the further whole blocks and the tokens behind
  the last boundary as one sequence, which stores the state at that boundary (the forward's chunk loop does, where the
  sequence ends inside a block).

Where the call's k and v rows lie as the slot's do (dense, token-major), the two run as one sequence of one forward
(``single``): its first block from the slot's rows when the slot phase would run, every later token from the call's rows
(the plan's late maps, ``common/thd.py``), so a call launches one forward where it launched two.

``enter`` runs in front of the forwards: it checks each position against the slot's header (a window call's against
the row's window word and the call's accepted counts: such a call may start behind tokens the slot holds, which it
drops), appends the call's rows
that the open block takes to the slot, writes the two phases' token counts (``cu``), sequence plans and pool rows,
packs the gates and betas each phase reads and leaves each phase's token count as the word that enables its forward.
A sequence whose position, slot or token range is refused, or whose slot another sequence of the call names too, gets
no tokens in any phase; ``enter`` leaves each sequence's verdict in the workspace.  ``leave`` runs behind them and goes
by that verdict (its thread blocks rewrite the headers, so it cannot check them again): it stores the tokens behind the
new last boundary in the slot, writes the header and fills the O rows of a refused sequence with NaN.  The fill kernel
of ``gdp_step_f16.py`` then brings the heads' step regions to the header's position.

A call with at most half as many sequences as the device has multiprocessors launches several thread blocks per
sequence, which share its rows in stripes (``shares``).

Nothing here depends on the host knowing a position: the launches and their shapes follow from the operand shapes.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass.cute.runtime import from_dlpack

from cudnn import cpp_launcher
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.pdl import graph_pdl_default
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global_v4

from ..common.gdp_slot import BLOCK_TOKENS, INVALID_POSITION, MAX_SEQUENCES, slot_tables, word_halves
from ..common.thd import SEQ_PLAN_K, SEQ_PLAN_QO, SEQ_PLAN_QO_TOKENS, SEQ_PLAN_SKIP, SEQ_PLAN_STORE, SEQ_PLAN_V

USE_PDL = graph_pdl_default()

BLOCK = 1024
WARPS = BLOCK // 32
MAX_SEQS = MAX_SEQUENCES  # the packed starts of the phases are kept in shared memory
TABLE = 2 * MAX_SEQS  # buckets of the table that finds a slot two sequences name
PHASES = 2
PHASE_SLOT, PHASE_REST = 0, 1

open_chunk_cache = {}


def claim_bucket(address, sequence):
    """The table word at the shared-memory ``address``, which becomes ``sequence`` when it held 0: what it held."""
    return nvvm.inline_ptx("atom.shared.cas.b32 $0, [$1], $2, $3;", write_only_types=[cutlass.Int32], read_only_args=[address, cutlass.Int32(0), sequence])


@cute.jit
def find_twice(lane, lo, hi, sKey, sTable, sTwice):
    """``sTwice[seq]`` = 1 for every sequence of this warp's share whose slot another sequence of the call names too (the
    other one's as well), by one bucket of ``sTable`` per slot; every warp of the thread block calls it, between two
    of the block's barriers."""
    table = cutlass.Int32(sTable.data_ptr().toint())
    for seq in cutlass.range(lo + lane, hi, 32, unroll=1):
        key = sKey[seq]
        bucket = (key ^ (key >> cutlass.Int32(13)) ^ (key >> cutlass.Int32(26))) & cutlass.Int32(TABLE - 1)
        # a sequence outside the pool is refused for that and claims nothing
        pending = cutlass.Int32(1) if key >= cutlass.Int32(0) else cutlass.Int32(0)
        while pending != cutlass.Int32(0):
            held = claim_bucket(table + bucket * cutlass.Int32(4), seq + cutlass.Int32(1))
            if held == cutlass.Int32(0):
                pending = cutlass.Int32(0)
            else:
                if sKey[held - cutlass.Int32(1)] == key:
                    sTwice[seq] = cutlass.Int32(1)
                    sTwice[held - cutlass.Int32(1)] = cutlass.Int32(1)
                    pending = cutlass.Int32(0)
                else:
                    bucket = (bucket + cutlass.Int32(1)) & cutlass.Int32(TABLE - 1)


@cute.jit
def sequence_facts(b, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total, twice, mAccepted=None, window_word: cutlass.Constexpr[int] = 0):
    """Sequence ``b`` of the call: ``(good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole,
    n_tail)``.  ``row`` is the pool row (0 when ``state_indices[b]`` is outside the pool), ``first`` the sequence's first
    token in the call, ``n_slot`` the tokens of its slot phase, ``n_whole`` + ``n_tail`` those of the rest (whole blocks, then the tail) and ``appended`` the tokens
    of the call that the open block takes.  ``total`` is the call's token count: a sequence outside it is refused, and
    so is one whose slot is named twice (``twice`` nonzero, :func:`find_twice`).  With ``mAccepted`` the call is a window
    call: the position is the slot's last window call's start plus the accepted count (while the slot holds what that
    call left), or the count the slot holds with a count of 1; at or behind the slot's last block boundary and not
    behind the tokens it holds."""
    position = cutlass.Int64(mPos[b])
    first_row = cutlass.Int64(mCu[b])
    end_row = cutlass.Int64(mCu[b + cutlass.Int32(1)])
    inside = (first_row >= cutlass.Int64(0)) and (end_row >= first_row) and (end_row <= cutlass.Int64(total))
    first = first_row.to(cutlass.Int32) if inside else cutlass.Int32(0)
    length = (end_row - first_row).to(cutlass.Int32) if inside else cutlass.Int32(0)
    slot = cutlass.Int64(mIdx[b])
    slot_ok = (slot >= cutlass.Int64(0)) and (slot < cutlass.Int64(n_pool))
    row = slot if slot_ok else cutlass.Int64(0)
    header = mHeader.iterator.raw_ptr() + row * row_words
    held = cutlass.Int64(header.load())
    held_format = cutlass.Int64((header + 1).load())
    in_call = inside
    in_range = in_call and (position >= cutlass.Int64(0)) and (position + cutlass.Int64(length) <= cutlass.Int64(max_tokens))
    matches = (position == cutlass.Int64(0)) or ((held == position) and (held_format == word))
    if cutlass.const_expr(mAccepted is not None):
        accepted = cutlass.Int64(mAccepted[b])
        window = cutlass.Int64((header + window_word).load())
        boundary = held - (held & cutlass.Int64(BLOCK_TOKENS - 1))
        # the window word counts while the slot holds what the call that wrote it left: a later step or prefill ends that
        stamp = cutlass.Int64((header + (window_word + 1)).load())
        led = (window >= cutlass.Int64(0)) and (position - accepted == window) and (stamp == held)
        # a call that starts at the count the slot holds drops nothing: 1 serves there, whatever the last call was
        kept = (accepted >= cutlass.Int64(1)) and (led or ((position == held) and (accepted == cutlass.Int64(1))))
        within = (held >= cutlass.Int64(0)) and (position <= held) and (position >= boundary)
        matches = (position == cutlass.Int64(0)) or (kept and within and (held_format == word))
    good = slot_ok and in_range and matches and (twice == cutlass.Int32(0))
    opened = cutlass.Int32(position & cutlass.Int64(BLOCK_TOKENS - 1))
    tokens = opened + length
    use_slot = good and (length > cutlass.Int32(0)) and ((opened > cutlass.Int32(0)) or (tokens < cutlass.Int32(BLOCK_TOKENS)))
    block = tokens if tokens < cutlass.Int32(BLOCK_TOKENS) else cutlass.Int32(BLOCK_TOKENS)
    n_slot = block if use_slot else cutlass.Int32(0)
    appended = (block - opened) if use_slot else cutlass.Int32(0)
    rest = (length - appended) if good else cutlass.Int32(0)
    n_whole = (rest // cutlass.Int32(BLOCK_TOKENS)) * cutlass.Int32(BLOCK_TOKENS)
    n_tail = rest - n_whole
    return good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail


@cute.jit
def shares(tidx, bidx, num_ctas, n_seqs):
    """``(b, at, step)`` of thread block ``bidx``: its first sequence, and the items ``at, at + step, ..`` of a sequence's
    rows that this thread takes.  With ``num_ctas`` a multiple of ``n_seqs`` the blocks of a sequence stripe its rows,
    consecutive items on consecutive blocks."""
    stripes = cutlass.max(num_ctas // n_seqs, cutlass.Int32(1))
    return bidx % n_seqs, tidx * stripes + bidx // n_seqs, stripes * cutlass.Int32(BLOCK)


@cute.jit
def copy_rows(src, dst, vectors: cutlass.Constexpr[int]):
    """``vectors`` 16-byte pieces from address ``src`` to address ``dst``, every load issued in front of the stores."""
    pieces = [ld_global_v4(src + cutlass.Int64(16 * i), cutlass.Int32) for i in range(vectors)]
    for i in cutlass.range_constexpr(vectors):
        st_global_v4(dst + cutlass.Int64(16 * i), pieces[i], cutlass.Int32)


@cute.jit
def copy_tokens(
    at,
    step_items,
    geometry: cutlass.Constexpr,
    mK,
    mV,
    mG,
    mBeta,
    mSlotK,
    mSlotV,
    mSlotBeta,
    mSlotG,
    row,
    row_bytes,
    count,
    src_token,
    dst_token,
):
    """The call's k, v, beta and g rows of ``count`` tokens from ``src_token`` into the slot's rows from ``dst_token``:
    this thread's items (``shares``)."""
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    io_bytes = cutlass.const_expr(mK.element_type.width // 8)
    for heads, dim, source, table in ((heads_k, d_k, mK, mSlotK), (heads_v, d_v, mV, mSlotV)):
        rows_per_token = cutlass.const_expr(steps * heads)
        row_size = cutlass.const_expr(dim * io_bytes)
        base = source.iterator.toint()
        slot_base = table.iterator.toint() + row * row_bytes
        token_stride = cutlass.Int64(source.stride[0]) * cutlass.Int64(io_bytes)
        step_stride = cutlass.Int64(source.stride[1]) * cutlass.Int64(io_bytes)
        head_stride = cutlass.Int64(source.stride[2]) * cutlass.Int64(io_bytes)
        u = at
        while u < count * cutlass.Int32(rows_per_token):
            token = u // cutlass.Int32(rows_per_token)
            r = u - token * cutlass.Int32(rows_per_token)
            step = r // cutlass.Int32(heads)
            head = r - step * cutlass.Int32(heads)
            src = base + cutlass.Int64(src_token + token) * token_stride + cutlass.Int64(step) * step_stride + cutlass.Int64(head) * head_stride
            dst = slot_base + (cutlass.Int64(dst_token + token) * cutlass.Int64(rows_per_token) + cutlass.Int64(r)) * cutlass.Int64(row_size)
            copy_rows(src, dst, row_size // 16)
            u = u + step_items
    beta_bytes = cutlass.const_expr(mBeta.element_type.width // 8)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(beta_bytes))
    u = at
    while u < count * cutlass.Int32(steps * heads_o):
        token = u // cutlass.Int32(steps * heads_o)
        r = u - token * cutlass.Int32(steps * heads_o)
        step = r // cutlass.Int32(heads_o)
        head = r - step * cutlass.Int32(heads_o)
        (slot_beta + (cutlass.Int64(dst_token + token) * cutlass.Int64(steps * heads_o) + cutlass.Int64(r))).store(mBeta[src_token + token, step, head])
        u = u + step_items
    g_bytes = cutlass.const_expr(mG.element_type.width // 8)
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(g_bytes))
    u = at
    while u < count * cutlass.Int32(heads_o):
        token = u // cutlass.Int32(heads_o)
        head = u - token * cutlass.Int32(heads_o)
        (slot_g + (cutlass.Int64(dst_token + token) * cutlass.Int64(heads_o) + cutlass.Int64(head))).store(mG[src_token + token, head])
        u = u + step_items


@cute.jit
def pack_gates(at, step_items, geometry: cutlass.Constexpr, mG, mBeta, mGateOut, mBetaOut, count, src_token, dst_token):
    """The call's g and beta rows of ``count`` tokens from ``src_token`` into the packed tables from ``dst_token``: this
    thread's items (``shares``)."""
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    u = at
    while u < count * cutlass.Int32(heads_o):
        token = u // cutlass.Int32(heads_o)
        head = u - token * cutlass.Int32(heads_o)
        mGateOut[dst_token + token, head] = mG[src_token + token, head]
        u = u + step_items
    u = at
    while u < count * cutlass.Int32(steps * heads_o):
        r = u // cutlass.Int32(heads_o)
        head = u - r * cutlass.Int32(heads_o)
        token = r // cutlass.Int32(steps)
        step = r - token * cutlass.Int32(steps)
        mBetaOut[(dst_token + token) * cutlass.Int32(steps) + step, head] = mBeta[src_token + token, step, head]
        u = u + step_items


@cute.jit
def inclusive_scan(lane, value):
    """The warp's inclusive prefix sum of ``value`` over its lanes."""
    incl = value
    for offset in [1, 2, 4, 8, 16]:
        up = nvvm.shfl_sync(0xFFFFFFFF, incl, offset, 0, kind=nvvm.Shfl.UP)
        if lane >= offset:
            incl = incl + up
    return incl


@cute.kernel
def frost_gdp_open_chunk_enter(
    geometry: cutlass.Constexpr,
    single: cutlass.Constexpr[bool],
    carried: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotK: cute.Tensor,
    mSlotV: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mCuOut: cute.Tensor,
    mPlan: cute.Tensor,
    mRows: cute.Tensor,
    mGood: cute.Tensor,
    mEnable: cute.Tensor,
    mGateSlot: cute.Tensor,
    mBetaSlot: cute.Tensor,
    mGateRest: Optional[cute.Tensor],
    mBetaRest: Optional[cute.Tensor],
    mAccepted: Optional[cute.Tensor],
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
    max_tokens: cutlass.Int32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    window_word = cutlass.const_expr(slot_tables(heads_k, heads_v, heads_o).window // 8)  # the row's window word, in int64 words
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    num_ctas = cutlass.Int32(cute.arch.grid_dim()[0])
    lane = tidx % cutlass.Int32(32)
    n_seqs = cutlass.Int32(mPos.shape[0])
    row_words = row_bytes // cutlass.Int64(8)
    total = cutlass.Int32(mG.shape[0])
    io_bytes = cutlass.const_expr(mK.element_type.width // 8)
    sStart = cutlass.Array(cutlass.Int32, PHASES * MAX_SEQS, space=cutlass.AddressSpace.smem, alignment=16)
    sTwice = cutlass.Array(cutlass.Int32, MAX_SEQS, space=cutlass.AddressSpace.smem, alignment=16)

    # ---- every warp scans its share of the sequences; CTA 0 also writes the tables the forwards read ----
    sTotal = cutlass.Array(cutlass.Int32, PHASES * WARPS, space=cutlass.AddressSpace.smem, alignment=16)
    warp = tidx // cutlass.Int32(32)
    share = ((n_seqs + cutlass.Int32(BLOCK - 1)) // cutlass.Int32(BLOCK)) * cutlass.Int32(32)
    lo = warp * share
    hi = lo + share
    hi = hi if hi < n_seqs else n_seqs
    writes = bidx == cutlass.Int32(0)
    sKey = cutlass.Array(cutlass.Int32, MAX_SEQS, space=cutlass.AddressSpace.smem, alignment=16)
    sTable = cutlass.Array(cutlass.Int32, TABLE, space=cutlass.AddressSpace.smem, alignment=16)
    for bucket in cutlass.range(tidx, TABLE, BLOCK, unroll=1):
        sTable[bucket] = cutlass.Int32(0)
    sFalls = cutlass.Array(cutlass.Int32, WARPS, space=cutlass.AddressSpace.smem, alignment=16)
    falls = cutlass.Int32(0)
    for seq in cutlass.range(lo + lane, hi, 32, unroll=1):
        named = cutlass.Int64(mIdx[seq])
        inside = (named >= cutlass.Int64(0)) and (named < cutlass.Int64(n_pool))
        sKey[seq] = named.to(cutlass.Int32) if inside else cutlass.Int32(-1)
        sTwice[seq] = cutlass.Int32(0)
        lo_row = cutlass.Int64(mCu[seq])
        hi_row = cutlass.Int64(mCu[seq + cutlass.Int32(1)])
        if (lo_row < cutlass.Int64(0)) or (hi_row < lo_row) or (hi_row > cutlass.Int64(total)):
            falls = cutlass.Int32(1)
    # offsets that fall or leave the call's rows refuse every sequence: the rest of a call never passes the rows
    for offset in [1, 2, 4, 8, 16]:
        other = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, falls, offset, 0, kind=nvvm.Shfl.UP))
        falls = falls + (other if lane >= cutlass.Int32(offset) else cutlass.Int32(0))
    if lane == cutlass.Int32(31):
        sFalls[warp] = falls
    nvvm.barrier_cta_sync()
    find_twice(lane, lo, hi, sKey, sTable, sTwice)
    fallen = cutlass.Int32(0)
    for w in cutlass.range_constexpr(WARPS):
        fallen = fallen + sFalls[w]
    if fallen != cutlass.Int32(0):
        for seq in cutlass.range(lo + lane, hi, 32, unroll=1):
            sTwice[seq] = cutlass.Int32(1)
    nvvm.barrier_cta_sync()
    carry_slot = cutlass.Int32(0)
    carry_rest = cutlass.Int32(0)
    for b0 in cutlass.range(lo, hi, 32, unroll=1):
        b = b0 + lane
        live = b < hi
        at = b if live else cutlass.Int32(0)
        twice = sTwice[at]
        good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail = sequence_facts(
            at, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total, twice, mAccepted, window_word
        )
        count_slot = n_slot if live else cutlass.Int32(0)
        count_rest = (n_whole + n_tail) if live else cutlass.Int32(0)
        if cutlass.const_expr(single):
            count_slot = count_slot + count_rest
            count_rest = cutlass.Int32(0)
        incl_slot = inclusive_scan(lane, count_slot)
        incl_rest = inclusive_scan(lane, count_rest)
        if live:
            sStart[PHASE_SLOT * MAX_SEQS + b] = carry_slot + incl_slot - count_slot
            sStart[PHASE_REST * MAX_SEQS + b] = carry_rest + incl_rest - count_rest
            if writes:
                mRows[b] = row.to(cutlass.Int32)
                mGood[b] = cutlass.Int32(1) if good else cutlass.Int32(0)
                slot_elems = row * (row_bytes // cutlass.Int64(io_bytes))
                one, none = cutlass.Int64(1), cutlass.Int64(0)
                if cutlass.const_expr(single):
                    # the first block's rows: the slot's, as elements from the call's k / v, or the call's own
                    held = opened if n_slot > cutlass.Int32(0) else cutlass.Int32(0)
                    k_gap = (cutlass.Int64(mSlotK.iterator.toint()) - cutlass.Int64(mK.iterator.toint())) // cutlass.Int64(io_bytes)
                    v_gap = (cutlass.Int64(mSlotV.iterator.toint()) - cutlass.Int64(mV.iterator.toint())) // cutlass.Int64(io_bytes)
                    call_k = cutlass.Int64(first) * cutlass.Int64(mK.stride[0])
                    call_v = cutlass.Int64(first) * cutlass.Int64(mV.stride[0])
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_K] = (k_gap + slot_elems) if n_slot > cutlass.Int32(0) else call_k
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_V] = (v_gap + slot_elems) if n_slot > cutlass.Int32(0) else call_v
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_QO] = cutlass.Int64(first)
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_QO_TOKENS] = cutlass.Int64(length) if count_slot > cutlass.Int32(0) else none
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_SKIP] = cutlass.Int64(held)
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_STORE] = one if count_slot >= cutlass.Int32(BLOCK_TOKENS) else none
                else:
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_K] = slot_elems
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_V] = slot_elems
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_QO] = cutlass.Int64(first)
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_QO_TOKENS] = cutlass.Int64(appended)
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_SKIP] = cutlass.Int64(opened) if count_slot > cutlass.Int32(0) else none
                    mPlan[PHASE_SLOT, b, SEQ_PLAN_STORE] = one if count_slot == cutlass.Int32(BLOCK_TOKENS) else none
                    rest_token = cutlass.Int64(first + appended)
                    mPlan[PHASE_REST, b, SEQ_PLAN_K] = rest_token * cutlass.Int64(mK.stride[0])
                    mPlan[PHASE_REST, b, SEQ_PLAN_V] = rest_token * cutlass.Int64(mV.stride[0])
                    mPlan[PHASE_REST, b, SEQ_PLAN_QO] = rest_token
                    mPlan[PHASE_REST, b, SEQ_PLAN_QO_TOKENS] = cutlass.Int64(count_rest)
                    mPlan[PHASE_REST, b, SEQ_PLAN_SKIP] = none
                    if cutlass.const_expr(carried):
                        # SEQ_PLAN_POSITION: where the rest starts in its sequence, for the carried piece table
                        mPlan[PHASE_REST, b, SEQ_PLAN_SKIP] = (position + cutlass.Int64(appended)) if count_rest > cutlass.Int32(0) else none
                    mPlan[PHASE_REST, b, SEQ_PLAN_STORE] = one if count_rest >= cutlass.Int32(BLOCK_TOKENS) else none
        carry_slot = carry_slot + nvvm.shfl_sync(0xFFFFFFFF, incl_slot, 31, 31, kind=nvvm.Shfl.IDX)
        carry_rest = carry_rest + nvvm.shfl_sync(0xFFFFFFFF, incl_rest, 31, 31, kind=nvvm.Shfl.IDX)
    if lane == cutlass.Int32(0):
        sTotal[PHASE_SLOT * WARPS + warp] = carry_slot
        sTotal[PHASE_REST * WARPS + warp] = carry_rest
    nvvm.barrier_cta_sync()
    # ---- the tokens of the warps in front of this one make its starts the call's ----
    base_slot = cutlass.Int32(0)
    base_rest = cutlass.Int32(0)
    for w in cutlass.range(0, warp, 1, unroll=1):
        base_slot = base_slot + sTotal[cutlass.Int32(PHASE_SLOT * WARPS) + w]
        base_rest = base_rest + sTotal[cutlass.Int32(PHASE_REST * WARPS) + w]
    for b in cutlass.range(lo + lane, hi, 32, unroll=1):
        start_slot = sStart[PHASE_SLOT * MAX_SEQS + b] + base_slot
        start_rest = sStart[PHASE_REST * MAX_SEQS + b] + base_rest
        sStart[PHASE_SLOT * MAX_SEQS + b] = start_slot
        sStart[PHASE_REST * MAX_SEQS + b] = start_rest
        if writes:
            mCuOut[PHASE_SLOT, b] = start_slot
            mCuOut[PHASE_REST, b] = start_rest
    if writes and (tidx == cutlass.Int32(0)):
        for phase in cutlass.range_constexpr(PHASES):
            tokens = cutlass.Int32(0)
            for w in cutlass.range_constexpr(WARPS):
                tokens = tokens + sTotal[phase * WARPS + w]
            mCuOut[phase, n_seqs] = tokens
            mEnable[phase, 0] = tokens
    nvvm.barrier_cta_sync()

    # ---- every thread: its share of the rows of the sequences this CTA owns ----
    g_bytes = cutlass.const_expr(mG.element_type.width // 8)
    beta_bytes = cutlass.const_expr(mBeta.element_type.width // 8)
    b, at, step_items = shares(tidx, bidx, num_ctas, n_seqs)
    while b < n_seqs:
        good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail = sequence_facts(
            b, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total, sTwice[b], mAccepted, window_word
        )
        copy_tokens(at, step_items, geometry, mK, mV, mG, mBeta, mSlotK, mSlotV, mSlotBeta, mSlotG, row, row_bytes, appended, first, opened)
        start = sStart[PHASE_SLOT * MAX_SEQS + b]
        held_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(g_bytes))
        held_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(beta_bytes))
        held = opened if n_slot > cutlass.Int32(0) else cutlass.Int32(0)
        u = at
        while u < held * cutlass.Int32(heads_o):
            token = u // cutlass.Int32(heads_o)
            head = u - token * cutlass.Int32(heads_o)
            mGateSlot[start + token, head] = (held_g + cutlass.Int64(u)).load()
            u = u + step_items
        u = at
        while u < held * cutlass.Int32(steps * heads_o):
            r = u // cutlass.Int32(heads_o)
            head = u - r * cutlass.Int32(heads_o)
            mBetaSlot[start * cutlass.Int32(steps) + r, head] = (held_beta + cutlass.Int64(u)).load()
            u = u + step_items
        packed = appended
        if cutlass.const_expr(single):
            packed = appended + n_whole + n_tail
        pack_gates(at, step_items, geometry, mG, mBeta, mGateSlot, mBetaSlot, packed, first, start + held)
        if cutlass.const_expr(mGateRest is not None):
            pack_gates(at, step_items, geometry, mG, mBeta, mGateRest, mBetaRest, n_whole + n_tail, first + appended, sStart[PHASE_REST * MAX_SEQS + b])
        b = b + num_ctas


frost_gdp_open_chunk_enter.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.kernel
def frost_gdp_open_chunk_leave(
    geometry: cutlass.Constexpr,
    window: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotK: cute.Tensor,
    mSlotV: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mGood: cute.Tensor,
    mO: cute.Tensor,
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
    max_tokens: cutlass.Int32,
    nan: cutlass.Float32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    num_ctas = cutlass.Int32(cute.arch.grid_dim()[0])
    n_seqs = cutlass.Int32(mPos.shape[0])
    row_words = row_bytes // cutlass.Int64(8)
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    window_word = cutlass.const_expr(slot_tables(heads_k, heads_v, heads_o).window // 8)
    total = cutlass.Int32(mO.shape[0])
    row_elems = cutlass.const_expr(heads_o * d_v)
    b, at, step_items = shares(tidx, bidx, num_ctas, n_seqs)
    while b < n_seqs:
        seen, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail = sequence_facts(
            b, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total, cutlass.Int32(0)
        )
        # enter's verdict: another thread block of this launch may have rewritten the header by now
        good = cutlass.Int32(mGood[b]) != cutlass.Int32(0)
        nvvm.barrier_cta_sync()
        tokens = opened + length
        left = tokens & cutlass.Int32(BLOCK_TOKENS - 1)
        if good:
            if tokens >= cutlass.Int32(BLOCK_TOKENS):
                copy_tokens(
                    at,
                    step_items,
                    geometry,
                    mK,
                    mV,
                    mG,
                    mBeta,
                    mSlotK,
                    mSlotV,
                    mSlotBeta,
                    mSlotG,
                    row,
                    row_bytes,
                    left,
                    first + length - left,
                    cutlass.Int32(0),
                )
        else:
            if (first >= cutlass.Int32(0)) and (length > cutlass.Int32(0)) and (first + length <= total):
                wide = cutlass.Int64(at)  # tokens x heads x 64 values pass 31 bits
                while wide < cutlass.Int64(length) * cutlass.Int64(row_elems):
                    token = (wide // cutlass.Int64(row_elems)).to(cutlass.Int32)
                    r = (wide - cutlass.Int64(token) * cutlass.Int64(row_elems)).to(cutlass.Int32)
                    head = r // cutlass.Int32(d_v)
                    mO[first + token, head, r - head * cutlass.Int32(d_v)] = nan.to(mO.element_type)
                    wide = wide + cutlass.Int64(step_items)
        if slot_ok and (at == cutlass.Int32(0)):
            header = mHeader.iterator.raw_ptr() + row * row_words
            if cutlass.const_expr(window):
                # a sequence the call brings no token keeps its slot, the tokens behind the position included; at position 0 it restarts
                if good:
                    if (length > cutlass.Int32(0)) or (position == cutlass.Int64(0)):
                        header.store(position + cutlass.Int64(length))
                        (header + 1).store(word)
                        (header + window_word).store(position)
                        (header + (window_word + 1)).store(position + cutlass.Int64(length))
                else:
                    header.store(cutlass.Int64(INVALID_POSITION))
                    (header + 1).store(word)
            else:
                header.store((position + cutlass.Int64(length)) if good else cutlass.Int64(INVALID_POSITION))
                (header + 1).store(word)
                if good and (position == cutlass.Int64(0)) and (length > cutlass.Int32(0)):  # a restart ends the slot's window
                    (header + window_word).store(cutlass.Int64(INVALID_POSITION))
        b = b + num_ctas


frost_gdp_open_chunk_leave.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def token_major(t: cute.Tensor, steps: cutlass.Constexpr[int], rank: cutlass.Constexpr[int]):
    """The ``(token, step, ...)`` view of an operand given expanded (``[tokens * steps, ...]``, rank ``rank``) or token-major."""
    if cutlass.const_expr(len(t.shape) == rank + 1):
        return t
    if cutlass.const_expr(rank == 2):
        return cute.make_tensor(t.iterator, cute.make_layout((t.shape[0] // steps, steps, t.shape[1]), stride=(t.stride[0] * steps, t.stride[0], t.stride[1])))
    return cute.make_tensor(
        t.iterator,
        cute.make_layout((t.shape[0] // steps, steps, t.shape[1], t.shape[2]), stride=(t.stride[0] * steps, t.stride[0], t.stride[1], t.stride[2])),
    )


@cute.jit
def enter_host(
    geometry: cutlass.Constexpr,
    single: cutlass.Constexpr[bool],
    carried: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotK: cute.Tensor,
    mSlotV: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mCuOut: cute.Tensor,
    mPlan: cute.Tensor,
    mRows: cute.Tensor,
    mGood: cute.Tensor,
    mEnable: cute.Tensor,
    mGateSlot: cute.Tensor,
    mBetaSlot: cute.Tensor,
    mGateRest: Optional[cute.Tensor],
    mBetaRest: Optional[cute.Tensor],
    mAccepted: Optional[cute.Tensor],
    row_units: cutlass.Int32,
    n_pool: cutlass.Int32,
    word_lo: cutlass.Int32,
    word_hi: cutlass.Int32,
    max_tokens: cutlass.Int32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    steps = geometry[0]
    frost_gdp_open_chunk_enter(
        geometry,
        single,
        carried,
        mPos,
        mCu,
        mIdx,
        mHeader,
        token_major(mK, steps, 3),
        token_major(mV, steps, 3),
        mG,
        token_major(mBeta, steps, 2),
        mSlotK,
        mSlotV,
        mSlotBeta,
        mSlotG,
        mCuOut,
        mPlan,
        mRows,
        mGood,
        mEnable,
        mGateSlot,
        mBetaSlot,
        mGateRest,
        mBetaRest,
        mAccepted,
        cutlass.Int64(row_units) * cutlass.Int64(16),
        n_pool,
        cutlass.Int64(word_hi) * cutlass.Int64(1 << 32) + cutlass.Int64(word_lo),
        max_tokens,
    ).launch(grid=(num_ctas, 1, 1), block=(BLOCK, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def leave_host(
    geometry: cutlass.Constexpr,
    window: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotK: cute.Tensor,
    mSlotV: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mGood: cute.Tensor,
    mO: cute.Tensor,
    row_units: cutlass.Int32,
    n_pool: cutlass.Int32,
    word_lo: cutlass.Int32,
    word_hi: cutlass.Int32,
    max_tokens: cutlass.Int32,
    nan: cutlass.Float32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    steps = geometry[0]
    frost_gdp_open_chunk_leave(
        geometry,
        window,
        mPos,
        mCu,
        mIdx,
        mHeader,
        token_major(mK, steps, 3),
        token_major(mV, steps, 3),
        mG,
        token_major(mBeta, steps, 2),
        mSlotK,
        mSlotV,
        mSlotBeta,
        mSlotG,
        mGood,
        mO,
        cutlass.Int64(row_units) * cutlass.Int64(16),
        n_pool,
        cutlass.Int64(word_hi) * cutlass.Int64(1 << 32) + cutlass.Int64(word_lo),
        max_tokens,
        nan,
    ).launch(grid=(num_ctas, 1, 1), block=(BLOCK, 1, 1), stream=stream, use_pdl=USE_PDL)


ALIGNED = ("header", "k", "v", "slot_k", "slot_v", "slot_beta", "slot_g", "o", "plan", "enable")


def table_views(buffers, names):
    """The cute placeholders of the operands ``names``, every layout dynamic."""
    views = []
    for name in names:
        tensor = buffers[name]
        if tensor is None:
            views.append(None)
        else:
            views.append(from_dlpack(tensor, assumed_align=16 if name in ALIGNED else int(tensor.element_size())).mark_layout_dynamic())
    return views


ENTER_BUFFERS = (
    "positions",
    "cu_seqlens",
    "state_indices",
    "header",
    "k",
    "v",
    "gate",
    "beta",
    "slot_k",
    "slot_v",
    "slot_beta",
    "slot_g",
    "cu_out",
    "plan",
    "rows",
    "good",
    "enable",
    "gate_slot",
    "beta_slot",
    "gate_rest",
    "beta_rest",
    "accepted",
)
LEAVE_BUFFERS = ENTER_BUFFERS[:12] + ("good", "o")


def build_open_chunk(buffers, *, single, device, stream, carried=False):
    """Compile (cached per static config: dtypes, ranks, the slot's geometry, phases, ``single``, device) the ``enter`` and
    ``leave`` launches of one plan over ``buffers`` (``ENTER_BUFFERS`` and ``o``); ``slot_k`` / ``slot_v`` / ``slot_beta`` /
    ``slot_g`` are the tables of the buffer's first row, and a phase the call's shape rules out has no gate tables.
    ``single``: both phases as one sequence of one forward, whose tables are the slot phase's.  ``carried``: the rest
    phase runs the carried chain of pieces, whose plan holds each sequence's position."""
    steps, heads_k, d_k = (int(extent) for extent in buffers["slot_k"].shape[1:])
    heads_v, d_v = (int(extent) for extent in buffers["slot_v"].shape[2:])
    geometry = (steps, heads_k, heads_v, int(buffers["slot_g"].shape[1]), d_k, d_v)
    disk_key = (
        tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) if buffers[name] is not None else (name, None, 0) for name in (*ENTER_BUFFERS, "o")),
        geometry,
        bool(single),
        bool(carried),
    )
    key = (*disk_key, int(device))
    if key not in open_chunk_cache:
        scalars = [cutlass.Int32(0)] * 5
        enter = compile_cached(
            enter_host,
            geometry,
            bool(single),
            bool(carried),
            *table_views(buffers, ENTER_BUFFERS),
            *scalars,
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, "enter", disk_key)),
            symbol="frost_la_gdp_open_chunk_enter_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        leave = compile_cached(
            leave_host,
            geometry,
            buffers["accepted"] is not None,
            *table_views(buffers, LEAVE_BUFFERS),
            *scalars,
            cutlass.Float32(0.0),
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, "leave", disk_key)),
            symbol="frost_la_gdp_open_chunk_leave_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        open_chunk_cache[key] = (enter, leave)
    return open_chunk_cache[key]


def run_enter(compiled, buffers, *, row_bytes, n_pool, word, max_tokens, num_ctas, stream) -> None:
    cpp_launcher.launch(
        compiled,
        *(buffers[name] for name in ENTER_BUFFERS),
        int(row_bytes) // 16,
        int(n_pool),
        *word_halves(int(word)),
        int(max_tokens),
        int(num_ctas),
        cuda.CUstream(int(stream)),
    )


def run_leave(compiled, buffers, *, row_bytes, n_pool, word, max_tokens, num_ctas, stream) -> None:
    cpp_launcher.launch(
        compiled,
        *(buffers[name] for name in LEAVE_BUFFERS),
        int(row_bytes) // 16,
        int(n_pool),
        *word_halves(int(word)),
        int(max_tokens),
        float("nan"),
        int(num_ctas),
        cuda.CUstream(int(stream)),
    )
