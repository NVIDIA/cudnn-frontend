# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The kernels of the fused GDP block around the recurrence (``gdp_step_f16.py`` and ``gdp_open_chunk_f16.py``).

One token's row of the projection ``x`` holds, per rank of ``heads`` heads: the output gate ``z`` (64 per head), the
convolution inputs of v (3 x 64 per head), k (3 x 128) and q (128), the beta inputs (3) and the gate input (1).

* ``pre`` runs first, as one launch of two kinds of thread blocks.  The prep blocks turn a call's rows into the
  recurrence's operands: the width-4 causal convolution with SiLU over v, k and q (the taps in front of a sequence's
  first row come from its slot's convolution state, or are zero in front of position 0), the L2 norm of every k and q
  row, ``beta = sigmoid(b)`` and the linear gate ``exp(-exp(A_log) softplus(a + dt_bias))``.  A thread of a long call
  walks several rows (``prep_run``), the three rows in front of each sliding along in registers.  They read the
  caller's offsets and stay inside the call's rows and the slots whatever those hold.  The restart blocks zero the
  state pool row of every sequence at position 0 (a sequence starts from a zero state whatever its slot held; in a
  span call, of every such sequence that has tokens), and
  the first of them writes ``cu_safe``, the offsets the recurrence and ``post`` read: ``cu_seqlens`` when its offsets
  partition the call's rows (they start at 0, are sorted and end at the row count), and zeros otherwise, so that such
  a call has only empty sequences, consumes no row and returns NaN rows.
* ``post`` runs behind the recurrence, again as two kinds of thread blocks.  The norm blocks are the output stage:
  ``o * silu(z)``, RMS norm over a head's 64 channels, times the weight; every row of a call whose offsets do not
  partition its rows is NaN (the recurrence computed none).  The state blocks leave each sequence's last three
  convolution inputs in its slot: the row of token ``t`` of a sequence lies at index ``t % 3``, so a one-token call
  writes one row and moves none.  A slot of ``3 + num_spec_tokens`` rows holds that many inputs, token ``t`` at index
  ``t % rows``: a window call leaves its drafts' inputs there, and the call behind it, which starts behind the tokens
  that were kept, finds its three rows in front by position, whatever was dropped.  In a window call the first restart
  block of each sequence passes the sequence's accepted count on to the recurrence, or 0 (which the recurrence
  refuses) where the call starts further behind the tokens the slot holds than the slot's rows reach.

A token's bytes depend on its own rows, the three rows in front of it and the parameters only: every product, sum and
reduction is a pinned instruction in a fixed order, so a row is the same in any batch and under any cut of its
sequence into calls, a one-token call included.
"""

import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass.cute.runtime import from_dlpack

from cudnn import cpp_launcher
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.pdl import graph_pdl_default
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global_v4

USE_PDL = graph_pdl_default()

I32, I64, F32, BF16 = cutlass.Int32, cutlass.Int64, cutlass.Float32, cutlass.BFloat16
KEY_DIM, VALUE_DIM, STEPS, TAPS = 128, 64, 3, 4
TOKENS = 16  # tokens of a thread block of ``norm``
PREP_RUNS = 4  # token runs of a thread block of ``prep``
PREP_THREADS = PREP_RUNS * 16  # 16 threads of 8 channels per run: a half warp reduces a 128-channel row
MAX_RUN = 8  # the most rows a thread walks in ``prep``
NORM_THREADS = TOKENS * 8  # 8 threads of 8 channels per token: a quarter warp reduces a head's 64 channels
STATE_CHANNELS = NORM_THREADS * 8  # convolution channels of a state block of ``post``
RESTART_THREADS = VALUE_DIM  # one thread per row of a head's state
FULL = 0xFFFFFFFF

block_cache = {}


def conv_channels(heads: int) -> int:
    return heads * (STEPS * VALUE_DIM + (STEPS + 1) * KEY_DIM)


def row_channels(heads: int) -> int:
    return heads * VALUE_DIM + conv_channels(heads) + (STEPS + 1) * heads


def bits(word: int):
    return F32(struct.unpack("<f", struct.pack("<I", word))[0])


def mul_rn(a, b):
    return nvvm.inline_ptx("mul.rn.f32 $0, $1, $2;", write_only_types=[F32], read_only_args=[a, b])


def add_rn(a, b):
    return nvvm.inline_ptx("add.rn.f32 $0, $1, $2;", write_only_types=[F32], read_only_args=[a, b])


def fma_rn_ftz(a, b, c):
    return nvvm.inline_ptx("fma.rn.ftz.f32 $0, $1, $2, $3;", write_only_types=[F32], read_only_args=[a, b, c])


def fma_rm_ftz(a, b, c):
    return nvvm.inline_ptx("fma.rm.ftz.f32 $0, $1, $2, $3;", write_only_types=[F32], read_only_args=[a, b, c])


def ex2_approx(a):
    return nvvm.inline_ptx("ex2.approx.f32 $0, $1;", write_only_types=[F32], read_only_args=[a])


def ex2_approx_ftz(a):
    return nvvm.inline_ptx("ex2.approx.ftz.f32 $0, $1;", write_only_types=[F32], read_only_args=[a])


def div_full(a, b):
    return nvvm.inline_ptx("div.full.f32 $0, $1, $2;", write_only_types=[F32], read_only_args=[a, b])


def sqrt_rn(a):
    return nvvm.inline_ptx("sqrt.rn.f32 $0, $1;", write_only_types=[F32], read_only_args=[a])


def negated(a):
    return nvvm.inline_ptx("neg.f32 $0, $1;", write_only_types=[F32], read_only_args=[a])


def as_i32(a):
    return nvvm.inline_ptx("mov.b32 $0, $1;", write_only_types=[I32], read_only_args=[a])


def as_f32(a):
    return nvvm.inline_ptx("mov.b32 $0, $1;", write_only_types=[F32], read_only_args=[a])


def i32_to_f32(a):
    return nvvm.inline_ptx("cvt.rn.f32.s32 $0, $1;", write_only_types=[F32], read_only_args=[a])


NEG_LOG2_E = 0xBFB8AA3B
LOG2_E = 0x3FB8AA3B
ONE = 0x3F800000
BF16_NAN_PAIR = 0x7FC07FC0  # two bf16 NaN


def exp_f32(x):
    """The math library's single-precision ``exp``, instruction for instruction."""
    t = nvvm.inline_ptx("cvt.ftz.sat.f32.f32 $0, $1;", write_only_types=[F32], read_only_args=[fma_rn_ftz(x, bits(0x3BBB989D), bits(0x3F000000))])
    m = fma_rm_ftz(t, bits(0x437C0000), bits(0x4B400001))
    n = negated(add_rn(m, bits(0xCB40007F)))
    r = fma_rn_ftz(x, bits(LOG2_E), n)
    r = fma_rn_ftz(x, bits(0x32A57060), r)
    scale = nvvm.inline_ptx("shl.b32 $0, $1, 23;", write_only_types=[F32], read_only_args=[m])
    return mul_rn(ex2_approx_ftz(r), scale)


LOG_COEFFICIENTS = (0x3E1039F6, 0xBDF8CDCC, 0x3E0F2955, 0xBE2AD8B9, 0x3E4CED0B, 0xBE7FFF22, 0x3EAAAA78, 0xBF000000)


@cute.jit
def log_f32(a):
    """The single-precision ``log`` the gate's softplus is defined with, instruction for instruction."""
    tiny = a < bits(0x00800000)
    x = mul_rn(a, bits(0x4B000000)) if tiny else a
    offset = bits(0xC1B80000) if tiny else F32(0.0)
    xi = as_i32(x)
    exponent = (xi + I32(-1059760811)) & I32(-8388608)
    e = fma_rn_ftz(i32_to_f32(exponent), bits(0x34000000), offset)
    f = add_rn(as_f32(xi - exponent), F32(-1.0))
    p = fma_rn_ftz(bits(0xBE055027), f, bits(LOG_COEFFICIENTS[0]))
    for i in cutlass.range_constexpr(len(LOG_COEFFICIENTS) - 1):
        p = fma_rn_ftz(p, f, bits(LOG_COEFFICIENTS[i + 1]))
    r = fma_rn_ftz(mul_rn(f, p), f, f)
    res = fma_rn_ftz(e, bits(0x3F317218), r)
    unbounded = (xi < I32(0)) or (xi >= I32(0x7F800000))
    res = fma_rn_ftz(x, bits(0x7F800000), bits(0x7F800000)) if unbounded else res
    res = bits(0xFF800000) if x == F32(0.0) else res
    return res


def sigmoid_times(y):
    """``y / (1 + exp(-y))``."""
    return div_full(y, add_rn(ex2_approx(mul_rn(y, bits(NEG_LOG2_E))), bits(ONE)))


def load8(addr):
    """Eight consecutive bf16 at ``addr`` (16-byte aligned), as fp32."""
    values = []
    for word in ld_global_v4(addr, I32):
        lo, hi = f16x2_to_f32(word, dtype=BF16)
        values += [lo, hi]
    return values


def rounded8(values):
    """Eight fp32 rounded to bf16: the four packed words."""
    return [fp32_to_fp16(values[2 * p], values[2 * p + 1], dtype=BF16) for p in range(4)]


def widened8(words):
    values = []
    for word in words:
        lo, hi = f16x2_to_f32(word, dtype=BF16)
        values += [lo, hi]
    return values


def square_sum8(values):
    """The sum of eight squares: the even and the odd elements pairwise, then the two halves."""
    sq = [mul_rn(v, v) for v in values]
    even = add_rn(add_rn(sq[0], sq[2]), add_rn(sq[4], sq[6]))
    odd = add_rn(add_rn(sq[1], sq[3]), add_rn(sq[5], sq[7]))
    return add_rn(even, odd)


def across(value, lanes: int):
    """``value`` summed over the ``lanes`` neighbouring lanes that share a row, widest exchange first."""
    offset = lanes // 2
    while offset:
        value = add_rn(value, F32(nvvm.shfl_sync(FULL, value, offset, 31, kind=nvvm.Shfl.BFLY)))
        offset //= 2
    return value


@cute.jit
def sequence_of(token, mCu, n_seqs):
    """The last sequence whose first row is at or in front of ``token``: the one that holds it."""
    lo = I32(0)
    hi = n_seqs
    while hi - lo > I32(1):
        mid = (lo + hi) >> I32(1)
        at = I32(mCu[mid]) <= token
        lo = mid if at else lo
        hi = hi if at else mid
    return lo


@cute.kernel
def frost_gdp_block_pre(
    heads: cutlass.Constexpr[int],
    stateless: cutlass.Constexpr[bool],
    window: cutlass.Constexpr[bool],
    span: cutlass.Constexpr[bool],
    state_rows: cutlass.Constexpr[int],
    mX: cute.Tensor,
    mCu: cute.Tensor,
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mConvW: cute.Tensor,
    mConvState: cute.Tensor,
    mALog: cute.Tensor,
    mDtBias: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mState: cute.Tensor,
    mSafe: cute.Tensor,
    mOpen: cute.Tensor,
    mAccepted: cute.Tensor,
    mKept: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    run: I32,
    tiles: I32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    if I32(cute.arch.block_idx()[0]) < tiles:
        prep_rows(heads, stateless, state_rows, mX, mCu, mPos, mIdx, mConvW, mConvState, mALog, mDtBias, mQ, mK, mV, mG, mBeta, total, n_seqs, n_pool, run)
    else:
        restart_rows(
            heads, stateless, window, span, state_rows, mPos, mIdx, mState, mCu, mSafe, mOpen, mAccepted, mKept, total, n_seqs, I32(mState.shape[0]), tiles
        )


frost_gdp_block_pre.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def prep_rows(
    heads: cutlass.Constexpr[int],
    stateless: cutlass.Constexpr[bool],
    state_rows: cutlass.Constexpr[int],
    mX,
    mCu,
    mPos,
    mIdx,
    mConvW,
    mConvState,
    mALog,
    mDtBias,
    mQ,
    mK,
    mV,
    mG,
    mBeta,
    total,
    n_seqs,
    n_pool,
    run,
):
    """A prep block of ``pre``: the recurrence's operands of its rows."""
    gate_dim = heads * VALUE_DIM
    v_dim, k_dim, q_dim = STEPS * heads * VALUE_DIM, STEPS * heads * KEY_DIM, heads * KEY_DIM
    conv_dim = v_dim + k_dim + q_dim
    tidx = I32(cute.arch.thread_idx()[0])
    tile, cb, _ = cute.arch.block_idx()
    lane = tidx & I32(15)
    first = (I32(tile) * I32(PREP_RUNS) + (tidx >> I32(4))) * run
    row_bytes = I64(mX.stride[0]) * I64(2)
    if I32(cb) < I32(conv_dim // KEY_DIM):
        c0 = I32(cb) * I32(KEY_DIM) + lane * I32(8)
        a_column = mX.iterator.toint() + I64(gate_dim + c0) * I64(2)
        a_pool = I64(0)
        state_bytes = I64(0)
        if cutlass.const_expr(not stateless):
            a_pool = mConvState.iterator.toint() + I64(c0) * I64(2)
            state_bytes = I64(mConvState.stride[1]) * I64(2)
        packed = []  # the weights stay packed between rows: fewer registers, more thread blocks at once
        for piece in cutlass.range_constexpr(4):
            packed += ld_global_v4(mConvW.iterator.toint() + (I64(c0) * I64(TAPS) + I64(8 * piece)) * I64(2), I32)
        start = I32(0)
        bound = I32(0)
        e0, e1, e2, e3 = I32(0), I32(0), I32(0), I32(0)
        m0, m1, m2, m3 = I32(0), I32(0), I32(0), I32(0)
        l0, l1, l2, l3 = I32(0), I32(0), I32(0), I32(0)
        last = total - I32(1)
        for j in cutlass.range(run, unroll=1):
            at = first + j
            live = at < total
            token = at if live else last
            a_x = a_column + I64(token) * row_bytes
            n0, n1, n2, n3 = ld_global_v4(a_x, I32)
            # the three rows in front slide along a thread's run; its first row and a sequence's first three fetch them
            if (j == I32(0)) or (token >= bound) or (token - start < I32(TAPS - 1)):
                seq = sequence_of(token, mCu, n_seqs)
                start = I32(mCu[seq])
                bound = I32(mCu[seq + I32(1)])
                local = token - start
                front = []
                if cutlass.const_expr(stateless):
                    for tap in cutlass.range_constexpr(TAPS - 1):
                        back = local - I32(TAPS - 1 - tap)
                        in_call = (back >= I32(0)) and (token >= I32(TAPS - 1 - tap))
                        a_tap = (a_x - I64(TAPS - 1 - tap) * row_bytes) if in_call else a_x
                        for word in ld_global_v4(a_tap, I32):
                            front.append(word if in_call else I32(0))
                else:
                    slot = I64(mIdx[seq])
                    position = I64(mPos[seq])
                    held = (position > I64(0)) and (slot >= I64(0)) and (slot < I64(n_pool))
                    a_state = a_pool + (slot if held else I64(0)) * I64(mConvState.stride[0]) * I64(2)
                    for tap in cutlass.range_constexpr(TAPS - 1):
                        back = local - I32(TAPS - 1 - tap)  # the row of the tap in the call's rows of the sequence
                        in_call = (back >= I32(0)) and (token >= I32(TAPS - 1 - tap))  # offsets that do not partition the rows read no row in front of the call
                        row = position + I64(back)  # the tap's row of the sequence: the slot holds it at ``row % rows``
                        kept = held and (local >= I32(0)) and (local < I32(TAPS - 1 - tap)) and (row >= I64(0))  # nor a row outside the slot
                        ring = (row - (row // I64(state_rows)) * I64(state_rows)) if kept else I64(0)
                        a_held = a_state + ring * state_bytes
                        a_tap = (a_x - I64(TAPS - 1 - tap) * row_bytes) if in_call else (a_held if kept else a_x)
                        for word in ld_global_v4(a_tap, I32):
                            front.append(word if (in_call or kept) else I32(0))
                e0, e1, e2, e3 = front[0], front[1], front[2], front[3]
                m0, m1, m2, m3 = front[4], front[5], front[6], front[7]
                l0, l1, l2, l3 = front[8], front[9], front[10], front[11]
            rows = (widened8([e0, e1, e2, e3]), widened8([m0, m1, m2, m3]), widened8([l0, l1, l2, l3]), widened8([n0, n1, n2, n3]))
            weights = widened8(packed[0:4]) + widened8(packed[4:8]) + widened8(packed[8:12]) + widened8(packed[12:16])
            acc = []
            for i in cutlass.range_constexpr(8):
                value = mul_rn(rows[0][i], weights[i * TAPS])
                for tap in cutlass.range_constexpr(1, TAPS):
                    value = add_rn(value, mul_rn(rows[tap][i], weights[i * TAPS + tap]))
                acc.append(value)
            y = widened8(rounded8(acc))
            words = rounded8([sigmoid_times(v) for v in y])
            if I32(cb) < I32(v_dim // KEY_DIM):
                if live:
                    st_global_v4(mV.iterator.toint() + (I64(token) * I64(v_dim) + I64(c0)) * I64(2), words, I32)
            else:
                y = widened8(words)
                norm = across(square_sum8(y), 16)
                r = div_full(bits(ONE), sqrt_rn(add_rn(norm, bits(0x358637BD))))
                scaled = rounded8([mul_rn(r, v) for v in y])
                if live:
                    if I32(cb) < I32((v_dim + k_dim) // KEY_DIM):
                        st_global_v4(mK.iterator.toint() + (I64(token) * I64(k_dim) + I64(c0 - I32(v_dim))) * I64(2), scaled, I32)
                    else:
                        st_global_v4(mQ.iterator.toint() + (I64(token) * I64(q_dim) + I64(c0 - I32(v_dim + k_dim))) * I64(2), scaled, I32)
            e0, e1, e2, e3 = m0, m1, m2, m3
            m0, m1, m2, m3 = l0, l1, l2, l3
            l0, l1, l2, l3 = n0, n1, n2, n3
    else:
        for j in cutlass.range(run, unroll=1):
            token = first + j
            if token < total:
                for i in cutlass.range(lane, I32(STEPS * heads), 16, unroll=1):
                    b = mX[token, I32(gate_dim + conv_dim) + i].to(F32)
                    s = div_full(bits(ONE), add_rn(ex2_approx(mul_rn(b, bits(NEG_LOG2_E))), bits(ONE)))
                    lo, _ = f16x2_to_f32(fp32_to_fp16(s, s, dtype=BF16), dtype=BF16)
                    mBeta[token * I32(STEPS * heads) + i] = lo
                for h in cutlass.range(lane, I32(heads), 16, unroll=1):
                    a = mX[token, I32(gate_dim + conv_dim + STEPS * heads) + h].to(F32)
                    xa = add_rn(a, F32(mDtBias[h]))
                    grown = ex2_approx(mul_rn(xa, bits(LOG2_E)))
                    summed = add_rn(grown, bits(ONE))
                    # where the sum rounds to one, log(1 + e^x) is e^x: the decay of a strongly negative input is kept
                    softplus = xa if xa > F32(20.0) else (grown if summed == bits(ONE) else log_f32(summed))
                    rate = negated(ex2_approx(mul_rn(F32(mALog[h]), bits(LOG2_E))))
                    mG[token * I32(heads) + h] = exp_f32(mul_rn(softplus, rate))


@cute.jit
def restart_rows(
    heads: cutlass.Constexpr[int],
    stateless: cutlass.Constexpr[bool],
    window: cutlass.Constexpr[bool],
    span: cutlass.Constexpr[bool],
    state_rows: cutlass.Constexpr[int],
    mPos,
    mIdx,
    mState,
    mCu,
    mSafe,
    mOpen,
    mAccepted,
    mKept,
    total,
    n_seqs,
    n_pool,
    tiles,
):
    """A restart block of ``pre``: a zero state for its (sequence, head) at position 0 (in a ``span`` build, where the
    sequence has tokens); the first one checks the offsets, and in a window call a sequence's first one its accepted count."""
    tidx = I32(cute.arch.thread_idx()[0])
    tile, cb, _ = cute.arch.block_idx()
    block = (I32(tile) - tiles) * I32(conv_channels(heads) // KEY_DIM + 1) + I32(cb)
    seq = block // I32(heads)
    head = block - seq * I32(heads)
    if (block == I32(0)) and (tidx < I32(32)):
        # one warp reads every offset: they partition the call's rows, or the call has no sequence at all
        bad = I32(0)
        count = n_seqs + I32(1)
        share = (count + I32(31)) >> I32(5)  # neighbouring offsets per thread: one cache line each, not one per offset
        first = tidx * share
        for step in cutlass.range(share, unroll=1):
            i = first + step
            if i < count:
                at = I64(mCu[i])
                before = (i - I32(1)) if i > I32(0) else I32(0)
                front = I64(mCu[before]) if i > I32(0) else I64(0)
                ends = (at == I64(total)) if i == n_seqs else (at <= I64(total))
                starts = (at == I64(0)) if i == I32(0) else (at >= front)
                bad = bad | (I32(0) if (starts and ends) else I32(1))
        for offset in cutlass.range_constexpr(5):
            bad = bad | I32(nvvm.shfl_sync(FULL, bad, 16 >> offset, 31, kind=nvvm.Shfl.BFLY))
        for step in cutlass.range(share, unroll=1):
            i = first + step
            if i < count:
                mSafe[i] = I32(0) if bad != I32(0) else I32(mCu[i])
    if cutlass.const_expr(not stateless):
        if seq < n_seqs:
            slot = I64(mIdx[seq])
            if cutlass.const_expr(window):
                if (head == I32(0)) and (tidx == I32(0)):
                    # the slot's rows hold the three inputs in front of a position at most ``rows - 3`` tokens back
                    position = I64(mPos[seq])
                    inside = (slot >= I64(0)) and (slot < I64(n_pool))
                    a_header = mOpen.iterator.toint() + (slot if inside else I64(0)) * I64(mOpen.stride[0])
                    held = nvvm.inline_ptx("ld.global.b64 $0, [$1];", write_only_types=[I64], read_only_args=[a_header])
                    reach = I64(state_rows - (TAPS - 1))
                    near = (position <= I64(0)) or (not inside) or (held < I64(0)) or (position > held) or (held - position <= reach)
                    mKept[seq] = I32(mAccepted[seq]) if near else I32(0)
            restart = (I64(mPos[seq]) == I64(0)) and (slot >= I64(0)) and (slot < I64(n_pool))
            if cutlass.const_expr(span):  # a span without tokens keeps its state row
                restart = restart and (I64(mCu[seq + I32(1)]) > I64(mCu[seq]))
            if restart:
                a_row = mState.iterator.toint() + (slot * I64(mState.stride[0]) + I64(head) * I64(mState.stride[1]) + I64(tidx) * I64(mState.stride[2])) * I64(
                    4
                )
                zero = [I32(0)] * 4
                for piece in cutlass.range_constexpr(KEY_DIM // 4):
                    st_global_v4(a_row + I64(16 * piece), zero, I32)


@cute.kernel
def frost_gdp_block_post(
    heads: cutlass.Constexpr[int],
    stateless: cutlass.Constexpr[bool],
    state_rows: cutlass.Constexpr[int],
    mO: cute.Tensor,
    mX: cute.Tensor,
    mWeight: cute.Tensor,
    mOut: cute.Tensor,
    mCu: cute.Tensor,
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mConvState: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    tiles: I32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    width = heads * VALUE_DIM
    tidx = I32(cute.arch.thread_idx()[0])
    tile, head, _ = cute.arch.block_idx()
    if I32(tile) < tiles:
        at = I32(tile) * I32(TOKENS) + (tidx >> I32(3))
        live = at < total
        token = at if live else total - I32(1)
        c0 = I32(head) * I32(VALUE_DIM) + (tidx & I32(7)) * I32(8)
        o = load8(mO.iterator.toint() + (I64(token) * I64(width) + I64(c0)) * I64(2))
        z = load8(mX.iterator.toint() + (I64(token) * I64(mX.stride[0]) + I64(c0)) * I64(2))
        weight = load8(mWeight.iterator.toint() + I64(c0) * I64(2))
        y = [mul_rn(sigmoid_times(z[i]), o[i]) for i in range(8)]
        mean = add_rn(div_full(across(square_sum8(y), 8), bits(0x42800000)), bits(0x3727C5AC))
        r = div_full(bits(ONE), sqrt_rn(mean))
        words = rounded8([mul_rn(mul_rn(y[i], r), weight[i]) for i in range(8)])
        refused = I32(mCu[n_seqs]) != total  # the offsets did not partition the rows: the recurrence computed none
        words = [I32(BF16_NAN_PAIR) if refused else word for word in words]
        if live:
            st_global_v4(mOut.iterator.toint() + (I64(token) * I64(width) + I64(c0)) * I64(2), words, I32)
    else:
        if cutlass.const_expr(not stateless):
            # a state block: the rows of a sequence's last tokens of the call, as many as its slot holds, each to ``row % rows``
            parts = cutlass.const_expr(-(-conv_channels(heads) // STATE_CHANNELS))
            block = (I32(tile) - tiles) * I32(heads) + I32(head)
            seq = block // I32(parts)
            c0 = (block - seq * I32(parts)) * I32(STATE_CHANNELS) + tidx * I32(8)
            if (seq < n_seqs) and (c0 < I32(conv_channels(heads))):
                first = I32(mCu[seq])
                bound = I32(mCu[seq + I32(1)])
                length = bound - first
                slot = I64(mIdx[seq])
                position = I64(mPos[seq])
                start = position if position > I64(0) else I64(0)
                if (length > I32(0)) and (slot >= I64(0)) and (slot < I64(n_pool)):
                    row_bytes = I64(mX.stride[0]) * I64(2)
                    a_x = mX.iterator.toint() + I64(width + c0) * I64(2)
                    a_state = mConvState.iterator.toint() + (slot * I64(mConvState.stride[0]) + I64(c0)) * I64(2)
                    state_bytes = I64(mConvState.stride[1]) * I64(2)
                    phase = I32(start - (start // I64(state_rows)) * I64(state_rows))  # no sum with the position: it could wrap
                    for back in cutlass.range_constexpr(state_rows):
                        if length > I32(back):
                            ring = I64((phase + (length - I32(1 + back)) % I32(state_rows)) % I32(state_rows))
                            words = ld_global_v4(a_x + I64(bound - I32(1 + back)) * row_bytes, I32)
                            st_global_v4(a_state + ring * state_bytes, words, I32)


frost_gdp_block_post.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def pre_host(
    heads: cutlass.Constexpr[int],
    stateless: cutlass.Constexpr[bool],
    window: cutlass.Constexpr[bool],
    span: cutlass.Constexpr[bool],
    state_rows: cutlass.Constexpr[int],
    mX: cute.Tensor,
    mCu: cute.Tensor,
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mConvW: cute.Tensor,
    mConvState: cute.Tensor,
    mALog: cute.Tensor,
    mDtBias: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mState: cute.Tensor,
    mSafe: cute.Tensor,
    mOpen: cute.Tensor,
    mAccepted: cute.Tensor,
    mKept: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    run: I32,
    tiles: I32,
    restart_tiles: I32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_block_pre(
        heads,
        stateless,
        window,
        span,
        state_rows,
        mX,
        mCu,
        mPos,
        mIdx,
        mConvW,
        mConvState,
        mALog,
        mDtBias,
        mQ,
        mK,
        mV,
        mG,
        mBeta,
        mState,
        mSafe,
        mOpen,
        mAccepted,
        mKept,
        total,
        n_seqs,
        n_pool,
        run,
        tiles,
    ).launch(grid=(tiles + restart_tiles, conv_channels(heads) // KEY_DIM + 1, 1), block=(PREP_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def post_host(
    heads: cutlass.Constexpr[int],
    stateless: cutlass.Constexpr[bool],
    state_rows: cutlass.Constexpr[int],
    mO: cute.Tensor,
    mX: cute.Tensor,
    mWeight: cute.Tensor,
    mOut: cute.Tensor,
    mCu: cute.Tensor,
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mConvState: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    state_tiles: I32,
    stream: cuda.CUstream,
) -> None:
    tiles = cute.ceil_div(total, TOKENS)
    frost_gdp_block_post(heads, stateless, state_rows, mO, mX, mWeight, mOut, mCu, mPos, mIdx, mConvState, total, n_seqs, n_pool, tiles).launch(
        grid=(tiles + state_tiles, heads, 1), block=(NORM_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL
    )


PRE_BUFFERS = (
    "x",
    "cu_seqlens",
    "positions",
    "state_indices",
    "conv_weight",
    "conv_state",
    "a_log",
    "dt_bias",
    "q",
    "k",
    "v",
    "gate",
    "beta",
    "state",
    "cu_safe",
    "open_chunk",
    "accepted",
    "kept",
)
POST_BUFFERS = ("o", "x", "norm_weight", "out", "cu_safe", "positions", "state_indices", "conv_state")
ALIGNED = ("x", "conv_weight", "conv_state", "q", "k", "v", "o", "norm_weight", "out", "state")
FLAT = ("q", "k", "v", "gate", "beta", "o", "out", "conv_weight", "norm_weight")  # addressed by element: one compact run


def views(buffers, names):
    placed = []
    for name in names:
        tensor = buffers[name].detach()  # an operand that requires grad is not exported as it is
        tensor = tensor.reshape(-1) if name in FLAT else tensor
        placed.append(from_dlpack(tensor, assumed_align=16 if name in ALIGNED else int(tensor.element_size())).mark_layout_dynamic())
    return placed


def build_block(buffers, *, heads, device, stream, stateless=False, window=False, span=False):
    """Compile (cached per head count, dtypes, ranks, build, rows of a slot's convolution state and device) the ``pre`` and
    ``post`` launches over ``buffers`` (``PRE_BUFFERS`` and ``POST_BUFFERS``).  ``window``: the build of a window call, whose
    ``pre`` reads ``open_chunk`` and ``accepted`` and writes ``kept``; the other builds read none of the three.  ``span``: the
    build of a span call, whose ``pre`` leaves the state row of a sequence without tokens as it is.  The rows of
    ``conv_state`` are a constant of the build: the row of a token is its index modulo them."""
    names = tuple(dict.fromkeys(PRE_BUFFERS + POST_BUFFERS))
    state_rows = TAPS - 1 if stateless else int(buffers["conv_state"].shape[1])
    disk_key = (
        int(heads), bool(stateless), bool(window), state_rows, tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) for name in names), bool(span),
    )  # fmt: skip
    key = (*disk_key, int(device))
    if key not in block_cache:
        options = "--enable-tvm-ffi --opt-level 2"
        a_stream = cuda.CUstream(int(stream))
        pre = compile_cached(
            pre_host, int(heads), bool(stateless), bool(window), bool(span), state_rows, *views(buffers, PRE_BUFFERS), I32(1), I32(1), I32(1), I32(1), I32(1), I32(1), a_stream,
            cache_key=repr((__name__, "pre", disk_key)), symbol="frost_la_gdp_block_pre_f16", options=options,
        )  # fmt: skip
        post = compile_cached(
            post_host, int(heads), bool(stateless), state_rows, *views(buffers, POST_BUFFERS), I32(1), I32(1), I32(1), I32(1), a_stream,
            cache_key=repr((__name__, "post", disk_key)), symbol="frost_la_gdp_block_post_f16", options=options,
        )  # fmt: skip
        block_cache[key] = (pre, post)
    return block_cache[key]


def placed(buffers, names):
    return (buffers[name].detach().reshape(-1) if name in FLAT else buffers[name].detach() for name in names)


def prep_run(total: int) -> int:
    """The rows a thread walks in ``pre``: a long call spends fewer thread blocks on its rows."""
    return max(1, min(MAX_RUN, total // 512))


def run_pre(compiled, buffers, *, heads, stream, stateless=False) -> None:
    """The recurrence's operands of the call's rows, a zero state for every sequence at position 0, and ``cu_safe``: the
    offsets the recurrence and ``post`` read.  It reads the convolution state and writes no slot but those state rows."""
    total, n_seqs = int(buffers["x"].shape[0]), int(buffers["cu_seqlens"].shape[0]) - 1
    n_pool = 0 if stateless else int(buffers["conv_state"].shape[0])
    run = prep_run(total)
    tiles = -(-total // (PREP_RUNS * run))
    restart_tiles = 1 if stateless else -(-n_seqs * int(heads) // (conv_channels(int(heads)) // KEY_DIM + 1))
    cpp_launcher.launch(compiled[0], *placed(buffers, PRE_BUFFERS), total, n_seqs, n_pool, run, tiles, restart_tiles, cuda.CUstream(int(stream)))


def run_post(compiled, buffers, *, heads, stream, stateless=False) -> None:
    """The output stage, and each sequence's last three convolution inputs into its slot."""
    total, n_seqs = int(buffers["x"].shape[0]), int(buffers["cu_seqlens"].shape[0]) - 1
    n_pool = 0 if stateless else int(buffers["conv_state"].shape[0])
    state_tiles = 0 if stateless else -(-n_seqs * -(-conv_channels(int(heads)) // STATE_CHANNELS) // int(heads))
    cpp_launcher.launch(compiled[1], *placed(buffers, POST_BUFFERS), total, n_seqs, n_pool, state_tiles, cuda.CUstream(int(stream)))
