# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

"""Coalesced state I/O between global memory and tensor memory through a per-warp shared-memory scratch, shared by the
FROST linear-attention kernels whose state lives in tensor memory with one lane per state row (the form of the chunked GDN
prefill, ``kernel/gdn_prefill_f16.py``).

A tensor-memory lane is a state row, so a row-per-lane 16-byte global load or store touches 32 state rows at once.  Here
lane j of a warp moves 16-byte piece j % P of row (32 // P) g + j // P per global instruction g, P pieces of 16 B per row
per exchange: 4 at 4-byte elements (8 rows x 64 B per instruction), 2 at 2- and 1-byte ones (16 rows x 32 B): full 32-byte
sectors either way.  A per-warp scratch of ``STATE_XFER_ROWS`` rows x 16 P bytes under the XOR swizzle of that row width
transposes between that order and the row-per-lane order of tcgen05.ld / tcgen05.st.  The scratch holds the tensor's own
bytes; a lane converts its own row's words, on a load behind the take and on a store in front of the put, so an fp32 state
converts nothing.  ``live_lanes`` lanes of a warp hold a row: 32, or 16 for the M = 64 accumulator layout, whose rows sit in
lanes 0-15 of each subpartition; the other lanes exchange words no global instruction reads or writes.
- The scratch hands words from lane to lane: what a lane loads from it, a different lane of its warp stored.  Lanes of a
  warp are not ordered against each other, so the warp synchronises (bar.warp.sync) behind the stores of an exchange, in
  front of its loads, and again behind the loads, in front of the next stores (``scratch_put``, ``scratch_take``).  A
  state of d_k columns is d_k / X exchanges in either direction (X = columns per exchange), two synchronisations each.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cudnn.frost.tile_dsl.tma import ld_global_v4

STATE_XFER_ROWS = 32  # rows of one warp's scratch region = the lanes of a warp
STATE_XFER_PIECE_BYTES = 16  # one global load or store per lane
STATE_XFER_PIECES = {4: 4, 2: 2, 1: 2}  # 16-byte pieces of one row per exchange, by element bytes: 64 B rows at 4-byte elements, 32 B below
STATE_XFER_COLS = {4: 16, 2: 16, 1: 32}  # columns of one row per exchange, by element bytes


@cute.jit
def tmem_row_matches(expected, state_address, width: cutlass.Constexpr[int], wait_for_load: cutlass.Constexpr[bool] = False,
                     piece_stride: cutlass.Constexpr[int] = 1):
    """Check all FP32 words of the warp's disjoint tensor-memory rows."""
    mismatch = cutlass.Int32(0)
    for start in cutlass.range_constexpr(0, width, 32):
        state = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(state_address + start, cutlass.Float32), num=32)
        if cutlass.const_expr(wait_for_load):
            nvvm.tcgen05_wait("load")
        for group in cutlass.range_constexpr(8):
            words = ld_global_v4(expected + (start + group * 4) * 4 * piece_stride, cutlass.Int32)
            for col in cutlass.range_constexpr(4):
                mismatch = mismatch | (state[group * 4 + col].bitcast(cutlass.Int32) ^ words[col])
    return nvvm.vote_sync(0xFFFFFFFF, mismatch == 0, "all")


@cute.jit
def state_scratch_maps(lane_idx, elem_bytes: cutlass.Constexpr[int], live_lanes: cutlass.Constexpr[int]):
    """``(co_off, row_off)``: where lane ``lane_idx`` of a warp finds its 16-byte pieces in the warp's state scratch, in
    elements from the scratch's base.  The scratch is ``STATE_XFER_ROWS`` rows of X columns under the XOR swizzle of the
    row's width; no descriptor reads it, the swizzle spreads the banks for both access orders.  ``co_off[g]`` is its piece
    of global instruction ``g`` in the coalesced order (piece ``lane % P`` of scratch row ``(32 // P) g + lane // P``),
    ``row_off[piece]`` is piece ``piece`` of its own tensor-memory row (scratch row ``lane``).  The two maps name the same
    pieces through different lanes."""
    pieces_per_row = cutlass.const_expr(STATE_XFER_PIECES[elem_bytes])
    cols = cutlass.const_expr(STATE_XFER_COLS[elem_bytes])
    piece_elems = cutlass.const_expr(STATE_XFER_PIECE_BYTES // elem_bytes)
    rows_per_instruction = cutlass.const_expr(STATE_XFER_ROWS // pieces_per_row)
    lane_col = (lane_idx % pieces_per_row) * piece_elems
    co_off = []
    for g in cutlass.range_constexpr(live_lanes // rows_per_instruction):
        co_row = cutlass.Int32(g * rows_per_instruction) + lane_idx // pieces_per_row
        co_off.append(co_row * cols + swizzle_xor(co_row, lane_col, row_stride=cols, elem_bytes=elem_bytes))
    row_off = []
    for piece in cutlass.range_constexpr(pieces_per_row):
        row_off.append(lane_idx * cols + swizzle_xor(lane_idx, cutlass.Int32(piece * piece_elems), row_stride=cols, elem_bytes=elem_bytes))
    return co_off, row_off


@cute.jit
def scratch_put(xfer_base, offsets, pieces):
    """The first half of an exchange through a warp's state scratch: every lane stores its 16-byte ``pieces`` at its
    ``offsets``, then the warp synchronises.  Lanes of a warp are not ordered against each other; behind the
    synchronisation every lane's stores are in the scratch for whichever lane loads them (``scratch_take``).  The caller
    is a whole warp in converged control flow."""
    for n in cutlass.range_constexpr(len(offsets)):
        (xfer_base + offsets[n]).store(pieces[n], alignment=16)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def scratch_take(xfer_base, offsets, piece_elems: cutlass.Constexpr[int]):
    """The second half of an exchange: every lane loads the 16-byte pieces at its ``offsets`` -- words other lanes of
    the warp stored (``scratch_put``) -- then the warp synchronises, so that no lane stores to the scratch again while
    another still loads from it.  Returns the pieces.  The caller is a whole warp in converged control flow."""
    pieces = [(xfer_base + offsets[n]).load(count=piece_elems, alignment=16) for n in range(len(offsets))]
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    return pieces


@cute.jit
def coalesced_state_loads(
    gState,
    gmem_row,
    row_step,
    gmem_col,
    v_offset,
    num_rounds: int,
    round_cols: int,
    elem_bytes: cutlass.Constexpr[int],
    live_lanes: cutlass.Constexpr[int],
    col_base: int = 0,
):
    """The global loads of one state in the coalesced order: per instruction ``g`` every lane reads 16 bytes of row
    ``gmem_row + g * row_step`` at column ``gmem_col`` of the exchange, the rounds from column ``col_base`` on.  Returns
    ``pieces[round][exchange][g]``."""
    cols = cutlass.const_expr(STATE_XFER_COLS[elem_bytes])
    piece_elems = cutlass.const_expr(STATE_XFER_PIECE_BYTES // elem_bytes)
    instructions = cutlass.const_expr(live_lanes * STATE_XFER_PIECES[elem_bytes] // STATE_XFER_ROWS)
    rows = [(gState.iterator + gState.layout((gmem_row + row_step * g + v_offset, 0))).raw_ptr() for g in range(instructions)]
    return [
        [
            [(rows[g] + (col_base + i * round_cols + x * cols) + gmem_col).load(count=piece_elems, alignment=16) for g in range(instructions)]
            for x in range(round_cols // cols)
        ]
        for i in range(num_rounds)
    ]


@cute.jit
def coalesced_state_to_tmem(
    pieces, xfer_base, xfer_co_off, xfer_row_off, tmem_state_addr, num_rounds: int, round_cols: int, elem_bytes: cutlass.Constexpr[int]
):
    """Through the warp's scratch into the row-per-lane order, converted to fp32, then one tcgen05.st per round of
    ``round_cols`` columns.  Per exchange every lane puts the pieces of its global loads and takes its own row's
    (``scratch_put``, ``scratch_take``: the warp synchronises behind either)."""
    cols = cutlass.const_expr(STATE_XFER_COLS[elem_bytes])
    piece_elems = cutlass.const_expr(STATE_XFER_PIECE_BYTES // elem_bytes)
    for i in cutlass.range_constexpr(num_rounds):
        words = []
        for x in cutlass.range_constexpr(round_cols // cols):
            scratch_put(xfer_base, xfer_co_off, pieces[i][x])
            row_pieces = scratch_take(xfer_base, xfer_row_off, piece_elems)
            for piece in cutlass.range_constexpr(len(xfer_row_off)):
                for t in cutlass.range_constexpr(piece_elems):
                    words.append(row_pieces[piece][t].to(cutlass.Float32))
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(tmem_state_addr + i * round_cols, cutlass.Float32),
            cutlass.Vector.from_elements(tuple(words), cutlass.Float32),
        )


@cute.jit
def coalesced_state_from_tmem(
    tmem_state_addr,
    xfer_base,
    xfer_co_off,
    xfer_row_off,
    gmem_rows,
    gmem_col,
    num_rounds: int,
    round_cols: int,
    elem_bytes: cutlass.Constexpr[int],
    dtype,
    free_bars=None,
    track_maximum: cutlass.Constexpr[bool] = False,
    track_minimum: cutlass.Constexpr[bool] = False,
):
    """One tcgen05.ld per round of ``round_cols`` columns, converted to ``dtype``, then through the warp's scratch into
    the coalesced order and out: per exchange every lane puts its row's pieces and takes the piece of each of its global
    stores (``scratch_put``, ``scratch_take``: the warp synchronises behind either), 32 // P rows x 16 P bytes per store
    instruction to ``gmem_rows[g]`` at column ``gmem_col`` of the exchange.  ``free_bars``, where the seed copy takes the
    fp32 state region over inside this store: every lane arrives ``mb_state_free`` behind the last round's tcgen05.ld
    (complete: tcgen05.wait::ld) and the stores of its first words. The optional extrema return each lane's minimum and
    maximum magnitudes in the original FP32 words, with signs removed so unsigned comparisons preserve magnitude order."""
    cols = cutlass.const_expr(STATE_XFER_COLS[elem_bytes])
    piece_elems = cutlass.const_expr(STATE_XFER_PIECE_BYTES // elem_bytes)
    minimum = cutlass.Uint32(0x7F800000)
    maximum = cutlass.Uint32(0)
    for i in cutlass.range_constexpr(num_rounds):
        state_vec = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_state_addr + i * round_cols, cutlass.Float32), num=32)
        if cutlass.const_expr(track_maximum or track_minimum):
            for col in cutlass.range_constexpr(round_cols):
                magnitude = state_vec[col].bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)
                if cutlass.const_expr(track_minimum):
                    minimum = cutlass.min(minimum, magnitude)
                if cutlass.const_expr(track_maximum):
                    maximum = cutlass.max(maximum, magnitude)
        for x in cutlass.range_constexpr(round_cols // cols):
            scratch_put(
                xfer_base,
                xfer_row_off,
                [
                    cutlass.Vector.from_elements(tuple(state_vec[x * cols + piece * piece_elems + t].to(dtype) for t in range(piece_elems)), dtype)
                    for piece in range(len(xfer_row_off))
                ],
            )
            if cutlass.const_expr(free_bars is not None and i == num_rounds - 1 and x == 0):
                # The item's last tcgen05.ld of the fp32 state region is complete and its first words are stored: the
                # region is the next seed's.
                nvvm.tcgen05_wait("load")
                free_bars.mb_state_free[0].arrive()
            store_pieces = scratch_take(xfer_base, xfer_co_off, piece_elems)
            for g in cutlass.range_constexpr(len(xfer_co_off)):
                (gmem_rows[g] + (i * round_cols + x * cols) + gmem_col).store(store_pieces[g], alignment=16)
    return minimum, maximum


@cute.jit
def store_full_word_state(tmem_state_addr, gState, warp_row, lane, columns: cutlass.Constexpr[int], track_minimum: cutlass.Constexpr[bool]):
    """Store a full 32-row FP32 TMEM partition without staging through shared memory.

    For .16x256b, each group of four lanes reads two adjacent words in each
    of two rows. The resulting 8-byte stores fill one sector per row.
    """
    low_row = warp_row + lane // 4
    column = (lane % 4) * 2
    minimum = cutlass.Uint32(0x7F800000)
    maximum = cutlass.Uint32(0)
    for half in cutlass.range_constexpr(2):
        row = low_row + half * 16
        dst_low = (gState.iterator + gState.layout((row, column))).raw_ptr()
        dst_high = (gState.iterator + gState.layout((row + 8, column))).raw_ptr()
        for block in cutlass.range_constexpr(columns // 32):
            values = nvvm.tcgen05_ld(
                "16x256b", nvvm.make_tmem_ptr(tmem_state_addr + ((half * 16) << 16) + block * 32, cutlass.Float32), num=4
            )
            nvvm.tcgen05_wait("load")
            for group in cutlass.range_constexpr(4):
                index = group * 4
                offset = block * 32 + group * 8
                low_words = cutlass.Vector.from_elements((values[index], values[index + 1]), cutlass.Float32)
                high_words = cutlass.Vector.from_elements((values[index + 2], values[index + 3]), cutlass.Float32)
                (dst_low + offset).store(low_words, alignment=8)
                (dst_high + offset).store(high_words, alignment=8)
                for i in cutlass.range_constexpr(4):
                    magnitude = values[index + i].bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)
                    if cutlass.const_expr(track_minimum):
                        minimum = cutlass.min(minimum, magnitude)
                    maximum = cutlass.max(maximum, magnitude)
    return minimum, maximum
