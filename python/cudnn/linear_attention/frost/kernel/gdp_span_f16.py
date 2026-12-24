# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two kernels around the chain of pieces of a GDP span call: ``gated_delta_product(..., call_invariant=True,
positions=..., open_piece=...)`` without ``open_chunk``.

A span is a run of one sequence's tokens that starts at a 64-token block boundary of the sequence, ``positions[b]``.
The call runs every span through the carried chain of pieces (``kernel/gdn_chain_forward_f16.py``), the one a slot call
runs for its tokens behind the open block: the piece table counts each span's boundaries of the anchored schedule from
its position, the chain is seeded from the span's ``initial_state`` row and its ``open_piece`` row (the layout of a
slot's long region, ``common/gdp_slot.py``) and leaves both at the span's last block boundary.

``enter`` runs in front of the chain.  It checks ``cu_seqlens`` (which must rise from 0 to the call's tokens) and each
position (a non-negative multiple of 64 that keeps the span inside the token range), and writes the chain's sequence
plan (``common/thd.py``), its state rows (the call's own, in order), its token counts and the word that enables it.  A
span whose position is refused runs from position 0 and ``leave`` fills its ``O`` rows, its state row and its
``open_piece`` row with NaN, so the span behind it returns NaN.  A sequence without tokens is not run: it keeps its
carry rows at a position a span may start at, and they are filled with NaN at a refused one.  Offsets that do not
partition the call's tokens refuse every span: the chain launches without work and ``leave`` fills every row of ``O``
and of the carry.

Nothing here depends on the host knowing a position.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cudnn import cpp_launcher
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.pdl import graph_pdl_default
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids

from ..common.gdp_slot import BLOCK_TOKENS, MAX_SEQUENCES
from ..common.thd import SEQ_PLAN_K, SEQ_PLAN_POSITION, SEQ_PLAN_QO, SEQ_PLAN_QO_TOKENS, SEQ_PLAN_STORE, SEQ_PLAN_V
from .gdp_open_chunk_f16 import BLOCK, shares, table_views, token_major

USE_PDL = graph_pdl_default()

MAX_SEQS = MAX_SEQUENCES

span_cache = {}


@cute.kernel
def frost_gdp_span_enter(
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mCuOut: cute.Tensor,
    mPlan: cute.Tensor,
    mRows: cute.Tensor,
    mGood: cute.Tensor,
    mEnable: cute.Tensor,
    total: cutlass.Int32,
    max_tokens: cutlass.Int32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    lane = cutlass.Int32(cute.arch.thread_idx()[0])
    n_seqs = cutlass.Int32(mPos.shape[0])
    falls = cutlass.Int32(0)
    for seq in cutlass.range(lane, n_seqs, 32, unroll=1):
        lo_row = cutlass.Int64(mCu[seq])
        hi_row = cutlass.Int64(mCu[seq + cutlass.Int32(1)])
        if (lo_row < cutlass.Int64(0)) or (hi_row < lo_row) or (hi_row > cutlass.Int64(total)):
            falls = cutlass.Int32(1)
        if (seq == cutlass.Int32(0)) and (lo_row != cutlass.Int64(0)):
            falls = cutlass.Int32(1)
        if (seq == n_seqs - cutlass.Int32(1)) and (hi_row != cutlass.Int64(total)):
            falls = cutlass.Int32(1)
    for offset in [1, 2, 4, 8, 16]:
        other = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, falls, offset, 0, kind=nvvm.Shfl.UP))
        falls = falls + (other if lane >= cutlass.Int32(offset) else cutlass.Int32(0))
    whole = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, falls, 31, 31, kind=nvvm.Shfl.IDX)) == cutlass.Int32(0)
    one, none = cutlass.Int64(1), cutlass.Int64(0)
    for b in cutlass.range(lane, n_seqs, 32, unroll=1):
        position = cutlass.Int64(mPos[b])
        first = cutlass.Int64(mCu[b]) if whole else none
        length = (cutlass.Int64(mCu[b + cutlass.Int32(1)]) - first) if whole else none
        aligned = (position & cutlass.Int64(BLOCK_TOKENS - 1)) == none
        in_range = (position >= none) and (position <= cutlass.Int64(max_tokens) - length)
        good = whole and aligned and in_range
        mRows[b] = b
        mGood[b] = cutlass.Int32(1) if good else cutlass.Int32(0)
        mCuOut[b] = first.to(cutlass.Int32)
        mPlan[b, SEQ_PLAN_K] = first * cutlass.Int64(mK.stride[0])
        mPlan[b, SEQ_PLAN_V] = first * cutlass.Int64(mV.stride[0])
        mPlan[b, SEQ_PLAN_QO] = first
        mPlan[b, SEQ_PLAN_QO_TOKENS] = length
        # a refused span runs from position 0: every position there is inside the piece table
        mPlan[b, SEQ_PLAN_POSITION] = position if (good and (length > none)) else none
        mPlan[b, SEQ_PLAN_STORE] = one if length >= cutlass.Int64(BLOCK_TOKENS) else none
    if lane == cutlass.Int32(0):
        tokens = total if whole else cutlass.Int32(0)
        mCuOut[n_seqs] = tokens
        mEnable[0] = tokens


frost_gdp_span_enter.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.kernel
def frost_gdp_span_leave(
    geometry: cutlass.Constexpr,
    mCu: cute.Tensor,
    mGood: cute.Tensor,
    mEnable: cute.Tensor,
    mO: cute.Tensor,
    mState: cute.Tensor,
    mPiece: cute.Tensor,
    nan: cutlass.Float32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    num_ctas = cutlass.Int32(cute.arch.grid_dim()[0])
    n_seqs = cutlass.Int32(mGood.shape[0])
    total = cutlass.Int32(mO.shape[0])
    heads_o, d_v = geometry
    row_elems = cutlass.const_expr(heads_o * d_v)
    b, at, step_items = shares(tidx, bidx, num_ctas, n_seqs)
    state_k = cutlass.Int64(mState.shape[3])
    state_head = cutlass.Int64(mState.shape[2]) * state_k
    state_row = cutlass.Int64(mState.shape[1]) * state_head
    piece_k = cutlass.Int64(mPiece.shape[3])
    piece_head = cutlass.Int64(mPiece.shape[2]) * piece_k
    piece_row = cutlass.Int64(mPiece.shape[1]) * piece_head
    if (cutlass.Int32(mEnable[0]) == cutlass.Int32(0)) and (total > cutlass.Int32(0)):
        # every carry row of the call, striped as the output's rows are below
        w = cutlass.Int64(bidx) * cutlass.Int64(BLOCK) + cutlass.Int64(tidx)
        while w < cutlass.Int64(n_seqs) * state_row:
            c_seq = (w // state_row).to(cutlass.Int32)
            rest = w - cutlass.Int64(c_seq) * state_row
            c_head = (rest // state_head).to(cutlass.Int32)
            rest = rest - cutlass.Int64(c_head) * state_head
            c_row = (rest // state_k).to(cutlass.Int32)
            mState[c_seq, c_head, c_row, (rest - cutlass.Int64(c_row) * state_k).to(cutlass.Int32)] = nan
            w = w + cutlass.Int64(num_ctas) * cutlass.Int64(BLOCK)
        w = cutlass.Int64(bidx) * cutlass.Int64(BLOCK) + cutlass.Int64(tidx)
        while w < cutlass.Int64(n_seqs) * piece_row:
            c_seq = (w // piece_row).to(cutlass.Int32)
            rest = w - cutlass.Int64(c_seq) * piece_row
            c_head = (rest // piece_head).to(cutlass.Int32)
            rest = rest - cutlass.Int64(c_head) * piece_head
            c_row = (rest // piece_k).to(cutlass.Int32)
            mPiece[c_seq, c_head, c_row, (rest - cutlass.Int64(c_row) * piece_k).to(cutlass.Int32)] = nan
            w = w + cutlass.Int64(num_ctas) * cutlass.Int64(BLOCK)
    if cutlass.Int32(mEnable[0]) == cutlass.Int32(0):
        # offsets that do not partition the call: every row of the call, striped over the launch's threads
        u = cutlass.Int64(bidx) * cutlass.Int64(BLOCK) + cutlass.Int64(tidx)
        while u < cutlass.Int64(total) * cutlass.Int64(row_elems):
            token = (u // cutlass.Int64(row_elems)).to(cutlass.Int32)
            r = (u - cutlass.Int64(token) * cutlass.Int64(row_elems)).to(cutlass.Int32)
            head = r // cutlass.Int32(d_v)
            mO[token, head, r - head * cutlass.Int32(d_v)] = nan.to(mO.element_type)
            u = u + cutlass.Int64(num_ctas) * cutlass.Int64(BLOCK)
        b = n_seqs
    while b < n_seqs:
        lo_row = cutlass.Int64(mCu[b])
        hi_row = cutlass.Int64(mCu[b + cutlass.Int32(1)])
        if cutlass.Int32(mGood[b]) == cutlass.Int32(0):
            if (lo_row >= cutlass.Int64(0)) and (hi_row >= lo_row) and (hi_row <= cutlass.Int64(total)):
                first = lo_row.to(cutlass.Int32)
                u = cutlass.Int64(at)
                while u < (hi_row - lo_row) * cutlass.Int64(row_elems):
                    token = (u // cutlass.Int64(row_elems)).to(cutlass.Int32)
                    r = (u - cutlass.Int64(token) * cutlass.Int64(row_elems)).to(cutlass.Int32)
                    head = r // cutlass.Int32(d_v)
                    mO[first + token, head, r - head * cutlass.Int32(d_v)] = nan.to(mO.element_type)
                    u = u + cutlass.Int64(step_items)
                # the carry of a refused span: the span behind it returns NaN instead of bytes of another position
                w = cutlass.Int64(at)
                while w < state_row:
                    c_head = (w // state_head).to(cutlass.Int32)
                    rest = w - cutlass.Int64(c_head) * state_head
                    c_row = (rest // state_k).to(cutlass.Int32)
                    mState[b, c_head, c_row, (rest - cutlass.Int64(c_row) * state_k).to(cutlass.Int32)] = nan
                    w = w + cutlass.Int64(step_items)
                w = cutlass.Int64(at)
                while w < piece_row:
                    c_head = (w // piece_head).to(cutlass.Int32)
                    rest = w - cutlass.Int64(c_head) * piece_head
                    c_row = (rest // piece_k).to(cutlass.Int32)
                    mPiece[b, c_head, c_row, (rest - cutlass.Int64(c_row) * piece_k).to(cutlass.Int32)] = nan
                    w = w + cutlass.Int64(step_items)
        b = b + num_ctas


frost_gdp_span_leave.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def enter_host(
    steps: cutlass.Constexpr[int],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mCuOut: cute.Tensor,
    mPlan: cute.Tensor,
    mRows: cute.Tensor,
    mGood: cute.Tensor,
    mEnable: cute.Tensor,
    total: cutlass.Int32,
    max_tokens: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_span_enter(mPos, mCu, token_major(mK, steps, 3), token_major(mV, steps, 3), mCuOut, mPlan, mRows, mGood, mEnable, total, max_tokens).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=USE_PDL
    )


@cute.jit
def leave_host(
    geometry: cutlass.Constexpr,
    mCu: cute.Tensor,
    mGood: cute.Tensor,
    mEnable: cute.Tensor,
    mO: cute.Tensor,
    mState: cute.Tensor,
    mPiece: cute.Tensor,
    nan: cutlass.Float32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_span_leave(geometry, mCu, mGood, mEnable, mO, mState, mPiece, nan).launch(
        grid=(num_ctas, 1, 1), block=(BLOCK, 1, 1), stream=stream, use_pdl=USE_PDL
    )


ENTER_BUFFERS = ("positions", "cu_seqlens", "k", "v", "cu_out", "plan", "rows", "good", "enable")
LEAVE_BUFFERS = ("cu_seqlens", "good", "enable", "o", "state", "piece")


def build_span(buffers, *, steps, device, stream):
    """Compile (cached per static config: dtypes, ranks, the output's heads and width, ``steps``, device) the ``enter`` and
    ``leave`` launches of one plan over ``buffers`` (``ENTER_BUFFERS`` and ``o``)."""
    disk_key = (
        tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) for name in (*ENTER_BUFFERS, "o", "state", "piece")),
        tuple(int(extent) for extent in buffers["o"].shape[1:]),
        int(steps),
    )
    key = (*disk_key, int(device))
    if key not in span_cache:
        enter = compile_cached(
            enter_host,
            int(steps),
            *table_views(buffers, ENTER_BUFFERS),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, "enter", disk_key)),
            symbol="frost_la_gdp_span_enter_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        leave = compile_cached(
            leave_host,
            disk_key[1],
            *table_views(buffers, LEAVE_BUFFERS),
            cutlass.Float32(0.0),
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, "leave", disk_key)),
            symbol="frost_la_gdp_span_leave_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        span_cache[key] = (enter, leave)
    return span_cache[key]


def run_enter(compiled, buffers, *, total, max_tokens, stream) -> None:
    cpp_launcher.launch(compiled, *(buffers[name] for name in ENTER_BUFFERS), int(total), int(max_tokens), cuda.CUstream(int(stream)))


def run_leave(compiled, buffers, *, num_ctas, stream) -> None:
    cpp_launcher.launch(compiled, *(buffers[name] for name in LEAVE_BUFFERS), float("nan"), int(num_ctas), cuda.CUstream(int(stream)))
