# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two kernels around the forwards of a GDP ``open_chunk`` call (``common/gdp_slot.py`` has the slot's layout).

A sequence at position ``p`` with ``L`` new tokens has ``o = p % 64`` tokens open in its slot.  The call runs it as up
to three sequences of the ``call_invariant`` forward, each from the state pool row and each placed by a sequence plan
(``common/thd.py``):

* slot: tokens ``[0, min(o + L, 64))`` of the open block, k / v read from the slot's rows, q and O for the tokens from
  ``o`` on; stores the state when the block closes.  Not run for a sequence that starts on a boundary with a whole block
  of its own.
* whole: the further whole blocks, read from the call's rows; stores the state.
* tail: the tokens behind the last boundary, read from the call's rows; stores nothing.

``enter`` runs in front of the forwards: it checks each position against the slot's header, appends the call's rows
that the open block takes to the slot, writes the three phases' token counts (``cu``), sequence plans and pool rows,
packs the gates and betas each phase reads and leaves each phase's token count as the word that enables its forward.
A sequence whose position, slot or token range is refused gets no tokens in any phase.  ``leave`` runs behind them: it
stores the tokens behind the new last boundary in the slot, zeroes the rows behind them, writes the header and fills
the O rows of a refused sequence with NaN.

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

from ..common.gdp_slot import BLOCK_TOKENS, INVALID_POSITION, MAX_SEQUENCES
from ..common.thd import SEQ_PLAN_K, SEQ_PLAN_QO, SEQ_PLAN_QO_TOKENS, SEQ_PLAN_SKIP, SEQ_PLAN_STORE, SEQ_PLAN_V

USE_PDL = graph_pdl_default()

BLOCK = 1024
WARPS = BLOCK // 32
MAX_SEQS = MAX_SEQUENCES  # the packed starts of the three phases are kept in shared memory
PHASES = 3
PHASE_SLOT, PHASE_WHOLE, PHASE_TAIL = 0, 1, 2

open_chunk_cache = {}


@cute.jit
def sequence_facts(b, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total):
    """Sequence ``b`` of the call: ``(good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole,
    n_tail)``.  ``row`` is the pool row (0 when ``state_indices[b]`` is outside the pool), ``first`` the sequence's first
    token in the call, ``n_slot`` / ``n_whole`` / ``n_tail`` the tokens of its three phases and ``appended`` the tokens
    of the call that the open block takes.  ``total`` is the call's token count: a sequence outside it is refused."""
    position = cutlass.Int64(mPos[b])
    first = cutlass.Int32(mCu[b])
    length = cutlass.Int32(mCu[b + cutlass.Int32(1)]) - first
    slot = cutlass.Int64(mIdx[b])
    slot_ok = (slot >= cutlass.Int64(0)) and (slot < cutlass.Int64(n_pool))
    row = slot if slot_ok else cutlass.Int64(0)
    header = mHeader.iterator.raw_ptr() + row * row_words
    held = cutlass.Int64(header.load())
    held_format = cutlass.Int64((header + 1).load())
    in_call = (first >= cutlass.Int32(0)) and (length >= cutlass.Int32(0)) and (first + length <= total)
    in_range = in_call and (position >= cutlass.Int64(0)) and (position + cutlass.Int64(length) <= cutlass.Int64(max_tokens))
    matches = (position == cutlass.Int64(0)) or ((held == position) and (held_format == word))
    good = slot_ok and in_range and matches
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
def copy_rows(src, dst, vectors: cutlass.Constexpr[int]):
    """``vectors`` 16-byte pieces from address ``src`` to address ``dst``, every load issued in front of the stores."""
    pieces = [ld_global_v4(src + cutlass.Int64(16 * i), cutlass.Int32) for i in range(vectors)]
    for i in cutlass.range_constexpr(vectors):
        st_global_v4(dst + cutlass.Int64(16 * i), pieces[i], cutlass.Int32)


@cute.jit
def copy_tokens(
    tidx,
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
    """The call's k, v, beta and g rows of ``count`` tokens from ``src_token`` into the slot's rows from ``dst_token``,
    by every thread of the CTA."""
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
        u = tidx
        while u < count * cutlass.Int32(rows_per_token):
            token = u // cutlass.Int32(rows_per_token)
            r = u - token * cutlass.Int32(rows_per_token)
            step = r // cutlass.Int32(heads)
            head = r - step * cutlass.Int32(heads)
            src = base + cutlass.Int64(src_token + token) * token_stride + cutlass.Int64(step) * step_stride + cutlass.Int64(head) * head_stride
            dst = slot_base + (cutlass.Int64(dst_token + token) * cutlass.Int64(rows_per_token) + cutlass.Int64(r)) * cutlass.Int64(row_size)
            copy_rows(src, dst, row_size // 16)
            u = u + cutlass.Int32(BLOCK)
    beta_bytes = cutlass.const_expr(mBeta.element_type.width // 8)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(beta_bytes))
    u = tidx
    while u < count * cutlass.Int32(steps * heads_o):
        token = u // cutlass.Int32(steps * heads_o)
        r = u - token * cutlass.Int32(steps * heads_o)
        step = r // cutlass.Int32(heads_o)
        head = r - step * cutlass.Int32(heads_o)
        (slot_beta + (cutlass.Int64(dst_token + token) * cutlass.Int64(steps * heads_o) + cutlass.Int64(r))).store(mBeta[src_token + token, step, head])
        u = u + cutlass.Int32(BLOCK)
    g_bytes = cutlass.const_expr(mG.element_type.width // 8)
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(g_bytes))
    u = tidx
    while u < count * cutlass.Int32(heads_o):
        token = u // cutlass.Int32(heads_o)
        head = u - token * cutlass.Int32(heads_o)
        (slot_g + (cutlass.Int64(dst_token + token) * cutlass.Int64(heads_o) + cutlass.Int64(head))).store(mG[src_token + token, head])
        u = u + cutlass.Int32(BLOCK)


@cute.jit
def zero_tokens(
    tidx,
    geometry: cutlass.Constexpr,
    mSlotK,
    mSlotV,
    mSlotBeta,
    mSlotG,
    row,
    row_bytes,
    first_token,
):
    """Zero the slot's rows of the tokens from ``first_token`` to the end of the block, by every thread of the CTA."""
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    io_bytes = cutlass.const_expr(mSlotK.element_type.width // 8)
    zero = cutlass.Int32(0)
    count = cutlass.Int32(BLOCK_TOKENS) - first_token
    for heads, dim, table in ((heads_k, d_k, mSlotK), (heads_v, d_v, mSlotV)):
        vectors_per_token = cutlass.const_expr(steps * heads * dim * io_bytes // 16)
        slot_base = table.iterator.toint() + row * row_bytes + cutlass.Int64(first_token) * cutlass.Int64(vectors_per_token * 16)
        u = tidx
        while u < count * cutlass.Int32(vectors_per_token):
            st_global_v4(slot_base + cutlass.Int64(u) * cutlass.Int64(16), (zero, zero, zero, zero), cutlass.Int32)
            u = u + cutlass.Int32(BLOCK)
    beta_bytes = cutlass.const_expr(mSlotBeta.element_type.width // 8)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(beta_bytes)) + cutlass.Int64(first_token) * cutlass.Int64(steps * heads_o)
    u = tidx
    while u < count * cutlass.Int32(steps * heads_o):
        (slot_beta + cutlass.Int64(u)).store(cutlass.Float32(0.0).to(mSlotBeta.element_type))
        u = u + cutlass.Int32(BLOCK)
    g_bytes = cutlass.const_expr(mSlotG.element_type.width // 8)
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(g_bytes)) + cutlass.Int64(first_token) * cutlass.Int64(heads_o)
    u = tidx
    while u < count * cutlass.Int32(heads_o):
        (slot_g + cutlass.Int64(u)).store(cutlass.Float32(0.0).to(mSlotG.element_type))
        u = u + cutlass.Int32(BLOCK)


@cute.jit
def pack_gates(tidx, geometry: cutlass.Constexpr, mG, mBeta, mGateOut, mBetaOut, count, src_token, dst_token):
    """The call's g and beta rows of ``count`` tokens from ``src_token`` into the packed tables from ``dst_token``."""
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    u = tidx
    while u < count * cutlass.Int32(heads_o):
        token = u // cutlass.Int32(heads_o)
        head = u - token * cutlass.Int32(heads_o)
        mGateOut[dst_token + token, head] = mG[src_token + token, head]
        u = u + cutlass.Int32(BLOCK)
    u = tidx
    while u < count * cutlass.Int32(steps * heads_o):
        r = u // cutlass.Int32(heads_o)
        head = u - r * cutlass.Int32(heads_o)
        token = r // cutlass.Int32(steps)
        step = r - token * cutlass.Int32(steps)
        mBetaOut[(dst_token + token) * cutlass.Int32(steps) + step, head] = mBeta[src_token + token, step, head]
        u = u + cutlass.Int32(BLOCK)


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
    mEnable: cute.Tensor,
    mGateSlot: cute.Tensor,
    mBetaSlot: cute.Tensor,
    mGateWhole: Optional[cute.Tensor],
    mBetaWhole: Optional[cute.Tensor],
    mGateTail: Optional[cute.Tensor],
    mBetaTail: Optional[cute.Tensor],
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
    max_tokens: cutlass.Int32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    steps, heads_k, heads_v, heads_o, d_k, d_v = geometry
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    num_ctas = cutlass.Int32(cute.arch.grid_dim()[0])
    lane = tidx % cutlass.Int32(32)
    n_seqs = cutlass.Int32(mPos.shape[0])
    row_words = row_bytes // cutlass.Int64(8)
    total = cutlass.Int32(mG.shape[0])
    io_bytes = cutlass.const_expr(mK.element_type.width // 8)
    sStart = cutlass.Array(cutlass.Int32, PHASES * MAX_SEQS, space=cutlass.AddressSpace.smem, alignment=16)

    # ---- every warp scans its share of the sequences; CTA 0 also writes the tables the forwards read ----
    sTotal = cutlass.Array(cutlass.Int32, PHASES * WARPS, space=cutlass.AddressSpace.smem, alignment=16)
    warp = tidx // cutlass.Int32(32)
    share = ((n_seqs + cutlass.Int32(BLOCK - 1)) // cutlass.Int32(BLOCK)) * cutlass.Int32(32)
    lo = warp * share
    hi = lo + share
    hi = hi if hi < n_seqs else n_seqs
    writes = bidx == cutlass.Int32(0)
    carry_slot = cutlass.Int32(0)
    carry_whole = cutlass.Int32(0)
    carry_tail = cutlass.Int32(0)
    for b0 in cutlass.range(lo, hi, 32, unroll=1):
        b = b0 + lane
        live = b < hi
        at = b if live else cutlass.Int32(0)
        good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail = sequence_facts(
            at, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total
        )
        count_slot = n_slot if live else cutlass.Int32(0)
        count_whole = n_whole if live else cutlass.Int32(0)
        count_tail = n_tail if live else cutlass.Int32(0)
        incl_slot = inclusive_scan(lane, count_slot)
        incl_whole = inclusive_scan(lane, count_whole)
        incl_tail = inclusive_scan(lane, count_tail)
        if live:
            sStart[PHASE_SLOT * MAX_SEQS + b] = carry_slot + incl_slot - count_slot
            sStart[PHASE_WHOLE * MAX_SEQS + b] = carry_whole + incl_whole - count_whole
            sStart[PHASE_TAIL * MAX_SEQS + b] = carry_tail + incl_tail - count_tail
            if writes:
                mRows[b] = row.to(cutlass.Int32)
                slot_elems = row * (row_bytes // cutlass.Int64(io_bytes))
                one, none = cutlass.Int64(1), cutlass.Int64(0)
                mPlan[PHASE_SLOT, b, SEQ_PLAN_K] = slot_elems
                mPlan[PHASE_SLOT, b, SEQ_PLAN_V] = slot_elems
                mPlan[PHASE_SLOT, b, SEQ_PLAN_QO] = cutlass.Int64(first)
                mPlan[PHASE_SLOT, b, SEQ_PLAN_QO_TOKENS] = cutlass.Int64(appended)
                mPlan[PHASE_SLOT, b, SEQ_PLAN_SKIP] = cutlass.Int64(opened) if count_slot > cutlass.Int32(0) else none
                mPlan[PHASE_SLOT, b, SEQ_PLAN_STORE] = one if count_slot == cutlass.Int32(BLOCK_TOKENS) else none
                whole_token = cutlass.Int64(first + appended)
                mPlan[PHASE_WHOLE, b, SEQ_PLAN_K] = whole_token * cutlass.Int64(mK.stride[0])
                mPlan[PHASE_WHOLE, b, SEQ_PLAN_V] = whole_token * cutlass.Int64(mV.stride[0])
                mPlan[PHASE_WHOLE, b, SEQ_PLAN_QO] = whole_token
                mPlan[PHASE_WHOLE, b, SEQ_PLAN_QO_TOKENS] = cutlass.Int64(count_whole)
                mPlan[PHASE_WHOLE, b, SEQ_PLAN_SKIP] = none
                mPlan[PHASE_WHOLE, b, SEQ_PLAN_STORE] = one if count_whole > cutlass.Int32(0) else none
                tail_token = cutlass.Int64(first + appended + count_whole)
                mPlan[PHASE_TAIL, b, SEQ_PLAN_K] = tail_token * cutlass.Int64(mK.stride[0])
                mPlan[PHASE_TAIL, b, SEQ_PLAN_V] = tail_token * cutlass.Int64(mV.stride[0])
                mPlan[PHASE_TAIL, b, SEQ_PLAN_QO] = tail_token
                mPlan[PHASE_TAIL, b, SEQ_PLAN_QO_TOKENS] = cutlass.Int64(count_tail)
                mPlan[PHASE_TAIL, b, SEQ_PLAN_SKIP] = none
                mPlan[PHASE_TAIL, b, SEQ_PLAN_STORE] = none
        carry_slot = carry_slot + nvvm.shfl_sync(0xFFFFFFFF, incl_slot, 31, 31, kind=nvvm.Shfl.IDX)
        carry_whole = carry_whole + nvvm.shfl_sync(0xFFFFFFFF, incl_whole, 31, 31, kind=nvvm.Shfl.IDX)
        carry_tail = carry_tail + nvvm.shfl_sync(0xFFFFFFFF, incl_tail, 31, 31, kind=nvvm.Shfl.IDX)
    if lane == cutlass.Int32(0):
        sTotal[PHASE_SLOT * WARPS + warp] = carry_slot
        sTotal[PHASE_WHOLE * WARPS + warp] = carry_whole
        sTotal[PHASE_TAIL * WARPS + warp] = carry_tail
    nvvm.barrier_cta_sync()
    # ---- the tokens of the warps in front of this one make its starts the call's ----
    base_slot = cutlass.Int32(0)
    base_whole = cutlass.Int32(0)
    base_tail = cutlass.Int32(0)
    for w in cutlass.range(0, warp, 1, unroll=1):
        base_slot = base_slot + sTotal[cutlass.Int32(PHASE_SLOT * WARPS) + w]
        base_whole = base_whole + sTotal[cutlass.Int32(PHASE_WHOLE * WARPS) + w]
        base_tail = base_tail + sTotal[cutlass.Int32(PHASE_TAIL * WARPS) + w]
    for b in cutlass.range(lo + lane, hi, 32, unroll=1):
        start_slot = sStart[PHASE_SLOT * MAX_SEQS + b] + base_slot
        start_whole = sStart[PHASE_WHOLE * MAX_SEQS + b] + base_whole
        start_tail = sStart[PHASE_TAIL * MAX_SEQS + b] + base_tail
        sStart[PHASE_SLOT * MAX_SEQS + b] = start_slot
        sStart[PHASE_WHOLE * MAX_SEQS + b] = start_whole
        sStart[PHASE_TAIL * MAX_SEQS + b] = start_tail
        if writes:
            mCuOut[PHASE_SLOT, b] = start_slot
            mCuOut[PHASE_WHOLE, b] = start_whole
            mCuOut[PHASE_TAIL, b] = start_tail
    if writes and (tidx == cutlass.Int32(0)):
        for phase in cutlass.range_constexpr(PHASES):
            tokens = cutlass.Int32(0)
            for w in cutlass.range_constexpr(WARPS):
                tokens = tokens + sTotal[phase * WARPS + w]
            mCuOut[phase, n_seqs] = tokens
            mEnable[phase, 0] = tokens
    nvvm.barrier_cta_sync()

    # ---- every thread: the rows of the sequences this CTA owns ----
    g_bytes = cutlass.const_expr(mG.element_type.width // 8)
    beta_bytes = cutlass.const_expr(mBeta.element_type.width // 8)
    b = bidx
    while b < n_seqs:
        good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail = sequence_facts(
            b, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total
        )
        copy_tokens(tidx, geometry, mK, mV, mG, mBeta, mSlotK, mSlotV, mSlotBeta, mSlotG, row, row_bytes, appended, first, opened)
        start = sStart[PHASE_SLOT * MAX_SEQS + b]
        held_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(g_bytes))
        held_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // cutlass.Int64(beta_bytes))
        held = opened if n_slot > cutlass.Int32(0) else cutlass.Int32(0)
        u = tidx
        while u < held * cutlass.Int32(heads_o):
            token = u // cutlass.Int32(heads_o)
            head = u - token * cutlass.Int32(heads_o)
            mGateSlot[start + token, head] = (held_g + cutlass.Int64(u)).load()
            u = u + cutlass.Int32(BLOCK)
        u = tidx
        while u < held * cutlass.Int32(steps * heads_o):
            r = u // cutlass.Int32(heads_o)
            head = u - r * cutlass.Int32(heads_o)
            mBetaSlot[start * cutlass.Int32(steps) + r, head] = (held_beta + cutlass.Int64(u)).load()
            u = u + cutlass.Int32(BLOCK)
        pack_gates(tidx, geometry, mG, mBeta, mGateSlot, mBetaSlot, appended, first, start + held)
        if cutlass.const_expr(mGateWhole is not None):
            pack_gates(tidx, geometry, mG, mBeta, mGateWhole, mBetaWhole, n_whole, first + appended, sStart[PHASE_WHOLE * MAX_SEQS + b])
        if cutlass.const_expr(mGateTail is not None):
            pack_gates(tidx, geometry, mG, mBeta, mGateTail, mBetaTail, n_tail, first + appended + n_whole, sStart[PHASE_TAIL * MAX_SEQS + b])
        b = b + num_ctas


frost_gdp_open_chunk_enter.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.kernel
def frost_gdp_open_chunk_leave(
    geometry: cutlass.Constexpr,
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
    total = cutlass.Int32(mO.shape[0])
    row_elems = cutlass.const_expr(heads_o * d_v)
    b = bidx
    while b < n_seqs:
        good, slot_ok, row, position, first, length, opened, n_slot, appended, n_whole, n_tail = sequence_facts(
            b, mPos, mCu, mIdx, mHeader, row_words, n_pool, word, max_tokens, total
        )
        nvvm.barrier_cta_sync()
        tokens = opened + length
        left = tokens & cutlass.Int32(BLOCK_TOKENS - 1)
        if good:
            if tokens >= cutlass.Int32(BLOCK_TOKENS):
                copy_tokens(tidx, geometry, mK, mV, mG, mBeta, mSlotK, mSlotV, mSlotBeta, mSlotG, row, row_bytes, left, first + length - left, cutlass.Int32(0))
                zero_tokens(tidx, geometry, mSlotK, mSlotV, mSlotBeta, mSlotG, row, row_bytes, left)
            else:
                if position == cutlass.Int64(0):
                    zero_tokens(tidx, geometry, mSlotK, mSlotV, mSlotBeta, mSlotG, row, row_bytes, left)
        else:
            if (first >= cutlass.Int32(0)) and (length > cutlass.Int32(0)) and (first + length <= total):
                u = tidx
                while u < length * cutlass.Int32(row_elems):
                    token = u // cutlass.Int32(row_elems)
                    r = u - token * cutlass.Int32(row_elems)
                    head = r // cutlass.Int32(d_v)
                    mO[first + token, head, r - head * cutlass.Int32(d_v)] = nan.to(mO.element_type)
                    u = u + cutlass.Int32(BLOCK)
        if slot_ok and (tidx == cutlass.Int32(0)):
            header = mHeader.iterator.raw_ptr() + row * row_words
            header.store((position + cutlass.Int64(length)) if good else cutlass.Int64(INVALID_POSITION))
            (header + 1).store(word)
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
    mEnable: cute.Tensor,
    mGateSlot: cute.Tensor,
    mBetaSlot: cute.Tensor,
    mGateWhole: Optional[cute.Tensor],
    mBetaWhole: Optional[cute.Tensor],
    mGateTail: Optional[cute.Tensor],
    mBetaTail: Optional[cute.Tensor],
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
        mEnable,
        mGateSlot,
        mBetaSlot,
        mGateWhole,
        mBetaWhole,
        mGateTail,
        mBetaTail,
        cutlass.Int64(row_units) * cutlass.Int64(16),
        n_pool,
        cutlass.Int64(word_hi) * cutlass.Int64(1 << 32) + cutlass.Int64(word_lo),
        max_tokens,
    ).launch(grid=(num_ctas, 1, 1), block=(BLOCK, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def leave_host(
    geometry: cutlass.Constexpr,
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
    "enable",
    "gate_slot",
    "beta_slot",
    "gate_whole",
    "beta_whole",
    "gate_tail",
    "beta_tail",
)
LEAVE_BUFFERS = ENTER_BUFFERS[:12] + ("o",)


def build_open_chunk(buffers, *, device, stream):
    """Compile (cached per static config: dtypes, ranks, the slot's geometry, phases, device) the ``enter`` and ``leave``
    launches of one plan over ``buffers`` (``ENTER_BUFFERS`` and ``o``); ``slot_k`` / ``slot_v`` / ``slot_beta`` /
    ``slot_g`` are the tables of the buffer's first row, and a phase the call's shape rules out has no gate tables."""
    steps, heads_k, d_k = (int(extent) for extent in buffers["slot_k"].shape[1:])
    heads_v, d_v = (int(extent) for extent in buffers["slot_v"].shape[2:])
    geometry = (steps, heads_k, heads_v, int(buffers["slot_g"].shape[1]), d_k, d_v)
    disk_key = (
        tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) if buffers[name] is not None else (name, None, 0) for name in (*ENTER_BUFFERS, "o")),
        geometry,
    )
    key = (*disk_key, int(device))
    if key not in open_chunk_cache:
        scalars = [cutlass.Int32(0)] * 5
        enter = compile_cached(
            enter_host,
            geometry,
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
        int(word) & 0xFFFFFFFF,
        int(word) >> 32,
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
        int(word) & 0xFFFFFFFF,
        int(word) >> 32,
        int(max_tokens),
        float("nan"),
        int(num_ctas),
        cuda.CUstream(int(stream)),
    )
