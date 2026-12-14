# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The kernels of the fused GDP block around the recurrence (``gdp_step_f16.py`` and ``gdp_open_chunk_f16.py``).

One token's row of the projection ``x`` holds, per rank of ``heads`` heads: the output gate ``z`` (64 per head), the
convolution inputs of v (3 x 64 per head), k (3 x 128) and q (128), the beta inputs (3) and the gate input (1).

* ``prep`` turns a call's rows into the recurrence's operands: the width-4 causal convolution with SiLU over v, k and
  q (the taps in front of a sequence's first row come from its slot's convolution state, or are zero at position 0),
  the L2 norm of every k and q row, ``beta = sigmoid(b)`` and the linear gate ``exp(-exp(A_log) softplus(a + dt_bias))``.
  A thread of a long call walks several rows (``prep_run``), the three rows in front of each sliding along in registers.
* ``restart`` runs first.  It zeroes the state pool row of every sequence at position 0: a sequence starts from a zero
  state whatever its slot held.  It also writes ``cu_safe``, the offsets every other kernel and the recurrence read:
  ``cu_seqlens`` when its offsets partition the call's rows (they start at 0, are sorted and end at the row count),
  and zeros otherwise, so that such a call has only empty sequences, consumes no row and returns NaN rows.
* ``conv_state`` leaves each sequence's last three convolution inputs in its slot; it runs behind ``prep`` and the recurrence.
* ``norm`` is the output stage: ``o * silu(z)``, RMS norm over a head's 64 channels, times the weight.  Every row
  of a call whose offsets do not partition its rows is NaN: the recurrence computed none.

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
STATE_THREADS = 16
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
def frost_gdp_block_prep(
    heads: cutlass.Constexpr[int],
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
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    run: I32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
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
                slot = I64(mIdx[seq])
                held = (I64(mPos[seq]) > I64(0)) and (slot >= I64(0)) and (slot < I64(n_pool))
                a_state = a_pool + (slot if held else I64(0)) * I64(mConvState.stride[0]) * I64(2)
                front = []
                for tap in cutlass.range_constexpr(TAPS - 1):
                    back = local - I32(TAPS - 1 - tap)  # the row of the tap in the call's rows of the sequence
                    in_call = (back >= I32(0)) and (token >= I32(TAPS - 1 - tap))  # offsets that do not partition the rows read no row in front of the call
                    kept = held and (local >= I32(0)) and (local < I32(TAPS - 1 - tap))  # nor a row outside the slot
                    a_held = a_state + I64(local + I32(tap)) * state_bytes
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
                    softplus = xa if xa > F32(20.0) else log_f32(add_rn(ex2_approx(mul_rn(xa, bits(LOG2_E))), bits(ONE)))
                    rate = negated(ex2_approx(mul_rn(F32(mALog[h]), bits(LOG2_E))))
                    mG[token * I32(heads) + h] = exp_f32(mul_rn(softplus, rate))


@cute.kernel
def frost_gdp_block_conv_state(
    heads: cutlass.Constexpr[int],
    mX: cute.Tensor,
    mCu: cute.Tensor,
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mConvState: cute.Tensor,
    total: I32,
    n_pool: I32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    gate_dim = heads * VALUE_DIM
    tidx = I32(cute.arch.thread_idx()[0])
    seq, cb, _ = cute.arch.block_idx()
    first = I32(mCu[seq])
    bound = I32(mCu[I32(seq) + I32(1)])
    length = bound - first
    slot = I64(mIdx[seq])
    in_rows = (first >= I32(0)) and (first < bound) and (bound <= total)  # on the offsets themselves: a difference can wrap
    if in_rows and (slot >= I64(0)) and (slot < I64(n_pool)):
        c0 = I32(cb) * I32(KEY_DIM) + tidx * I32(8)
        held = I64(mPos[seq]) > I64(0)
        row_bytes = I64(mX.stride[0]) * I64(2)
        a_x = mX.iterator.toint() + I64(first) * row_bytes + I64(gate_dim + c0) * I64(2)
        state_bytes = I64(mConvState.stride[1]) * I64(2)
        a_state = mConvState.iterator.toint() + (slot * I64(mConvState.stride[0]) + I64(c0)) * I64(2)
        kept = []
        for row in cutlass.range_constexpr(TAPS - 1):
            back = length - I32(TAPS - 1 - row)
            in_call = back >= I32(0)
            # an older row moves up by ``length``; a sequence at position 0 has none
            a_from = (a_x + I64(back) * row_bytes) if in_call else (a_state + I64(length + I32(row)) * state_bytes)
            words = list(ld_global_v4(a_from, I32))
            for piece in cutlass.range_constexpr(4):
                words[piece] = words[piece] if (in_call or held) else I32(0)
            kept.append(words)
        for row in cutlass.range_constexpr(TAPS - 1):
            st_global_v4(a_state + I64(row) * state_bytes, kept[row], I32)


@cute.kernel
def frost_gdp_block_restart(
    heads: cutlass.Constexpr[int],
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mState: cute.Tensor,
    mCu: cute.Tensor,
    mSafe: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = I32(cute.arch.thread_idx()[0])
    seq, head, _ = cute.arch.block_idx()
    if (I32(seq) == I32(0)) and (I32(head) == I32(0)) and (tidx < I32(32)):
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
    slot = I64(mIdx[seq])
    if (I64(mPos[seq]) == I64(0)) and (slot >= I64(0)) and (slot < I64(n_pool)):
        a_row = mState.iterator.toint() + (slot * I64(mState.stride[0]) + I64(head) * I64(mState.stride[1]) + I64(tidx) * I64(mState.stride[2])) * I64(4)
        zero = [I32(0)] * 4
        for piece in cutlass.range_constexpr(KEY_DIM // 4):
            st_global_v4(a_row + I64(16 * piece), zero, I32)


@cute.kernel
def frost_gdp_block_norm(
    heads: cutlass.Constexpr[int],
    mO: cute.Tensor,
    mX: cute.Tensor,
    mWeight: cute.Tensor,
    mOut: cute.Tensor,
    mCu: cute.Tensor,
    total: I32,
    n_seqs: I32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    width = heads * VALUE_DIM
    tidx = I32(cute.arch.thread_idx()[0])
    tile, head, _ = cute.arch.block_idx()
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


@cute.jit
def prep_host(
    heads: cutlass.Constexpr[int],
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
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    run: I32,
    tiles: I32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_block_prep(heads, mX, mCu, mPos, mIdx, mConvW, mConvState, mALog, mDtBias, mQ, mK, mV, mG, mBeta, total, n_seqs, n_pool, run).launch(
        grid=(tiles, conv_channels(heads) // KEY_DIM + 1, 1), block=(PREP_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL
    )


@cute.jit
def conv_state_host(
    heads: cutlass.Constexpr[int],
    mX: cute.Tensor,
    mCu: cute.Tensor,
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mConvState: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_block_conv_state(heads, mX, mCu, mPos, mIdx, mConvState, total, n_pool).launch(
        grid=(n_seqs, conv_channels(heads) // KEY_DIM, 1), block=(STATE_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL
    )


@cute.jit
def restart_host(
    heads: cutlass.Constexpr[int],
    mPos: cute.Tensor,
    mIdx: cute.Tensor,
    mState: cute.Tensor,
    mCu: cute.Tensor,
    mSafe: cute.Tensor,
    total: I32,
    n_seqs: I32,
    n_pool: I32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_block_restart(heads, mPos, mIdx, mState, mCu, mSafe, total, n_seqs, n_pool).launch(
        grid=(n_seqs, heads, 1), block=(RESTART_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL
    )


@cute.jit
def norm_host(
    heads: cutlass.Constexpr[int],
    mO: cute.Tensor,
    mX: cute.Tensor,
    mWeight: cute.Tensor,
    mOut: cute.Tensor,
    mCu: cute.Tensor,
    total: I32,
    n_seqs: I32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_block_norm(heads, mO, mX, mWeight, mOut, mCu, total, n_seqs).launch(
        grid=(cute.ceil_div(total, TOKENS), heads, 1), block=(NORM_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL
    )


PREP_BUFFERS = ("x", "cu_safe", "positions", "state_indices", "conv_weight", "conv_state", "a_log", "dt_bias", "q", "k", "v", "gate", "beta")
STATE_BUFFERS = ("x", "cu_safe", "positions", "state_indices", "conv_state")
NORM_BUFFERS = ("o", "x", "norm_weight", "out", "cu_safe")
RESTART_BUFFERS = ("positions", "state_indices", "state", "cu_seqlens", "cu_safe")
ALIGNED = ("x", "conv_weight", "conv_state", "q", "k", "v", "o", "norm_weight", "out", "state")
FLAT = ("q", "k", "v", "gate", "beta", "o", "out", "conv_weight", "norm_weight")  # addressed by element: one compact run


def views(buffers, names):
    placed = []
    for name in names:
        tensor = buffers[name].reshape(-1) if name in FLAT else buffers[name]
        placed.append(from_dlpack(tensor, assumed_align=16 if name in ALIGNED else int(tensor.element_size())).mark_layout_dynamic())
    return placed


def build_block(buffers, *, heads, device, stream):
    """Compile (cached per head count, dtypes, ranks and device) the ``prep``, ``conv_state``, ``norm`` and ``restart``
    launches over ``buffers`` (``PREP_BUFFERS``, ``NORM_BUFFERS`` and ``state``)."""
    names = tuple(dict.fromkeys(PREP_BUFFERS + NORM_BUFFERS + RESTART_BUFFERS))
    disk_key = (int(heads), tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) for name in names))
    key = (*disk_key, int(device))
    if key not in block_cache:
        options = "--enable-tvm-ffi --opt-level 2"
        a_stream = cuda.CUstream(int(stream))
        prep = compile_cached(
            prep_host, int(heads), *views(buffers, PREP_BUFFERS), I32(1), I32(1), I32(1), I32(1), I32(1), a_stream,
            cache_key=repr((__name__, "prep", disk_key)), symbol="frost_la_gdp_block_prep_f16", options=options,
        )  # fmt: skip
        state = compile_cached(
            conv_state_host, int(heads), *views(buffers, STATE_BUFFERS), I32(1), I32(1), I32(1), a_stream,
            cache_key=repr((__name__, "conv_state", disk_key)), symbol="frost_la_gdp_block_conv_state_f16", options=options,
        )  # fmt: skip
        norm = compile_cached(
            norm_host, int(heads), *views(buffers, NORM_BUFFERS), I32(1), I32(1), a_stream,
            cache_key=repr((__name__, "norm", disk_key)), symbol="frost_la_gdp_block_norm_f16", options=options,
        )  # fmt: skip
        restart = compile_cached(
            restart_host, int(heads), *views(buffers, RESTART_BUFFERS), I32(1), I32(1), I32(1), a_stream,
            cache_key=repr((__name__, "restart", disk_key)), symbol="frost_la_gdp_block_restart_f16", options=options,
        )  # fmt: skip
        block_cache[key] = (prep, state, norm, restart)
    return block_cache[key]


def placed(buffers, names):
    return (buffers[name].reshape(-1) if name in FLAT else buffers[name] for name in names)


def prep_run(total: int) -> int:
    """The rows a thread walks in ``prep``: a long call spends fewer thread blocks on its rows."""
    return max(1, min(MAX_RUN, total // 512))


def run_prep(compiled, buffers, *, stream) -> None:
    """The recurrence's operands of the call's rows; reads the slots, writes none."""
    total, n_seqs, n_pool = int(buffers["x"].shape[0]), int(buffers["state_indices"].shape[0]), int(buffers["conv_state"].shape[0])
    run = prep_run(total)
    tiles = -(-total // (PREP_RUNS * run))
    cpp_launcher.launch(compiled[0], *placed(buffers, PREP_BUFFERS), total, n_seqs, n_pool, run, tiles, cuda.CUstream(int(stream)))


def run_conv_state(compiled, buffers, *, stream) -> None:
    """Each sequence's last three convolution inputs into its slot."""
    total, n_seqs, n_pool = int(buffers["x"].shape[0]), int(buffers["state_indices"].shape[0]), int(buffers["conv_state"].shape[0])
    cpp_launcher.launch(compiled[1], *placed(buffers, STATE_BUFFERS), total, n_seqs, n_pool, cuda.CUstream(int(stream)))


def run_restart(compiled, buffers, *, stream) -> None:
    """A zero state for every sequence at position 0, and ``cu_safe``: the offsets the other kernels and the recurrence
    read.  It runs first."""
    total, n_seqs, n_pool = int(buffers["x"].shape[0]), int(buffers["state_indices"].shape[0]), int(buffers["state"].shape[0])
    cpp_launcher.launch(compiled[3], *placed(buffers, RESTART_BUFFERS), total, n_seqs, n_pool, cuda.CUstream(int(stream)))


def run_norm(compiled, buffers, *, stream) -> None:
    total, n_seqs = int(buffers["x"].shape[0]), int(buffers["state_indices"].shape[0])
    cpp_launcher.launch(compiled[2], *placed(buffers, NORM_BUFFERS), total, n_seqs, cuda.CUstream(int(stream)))
