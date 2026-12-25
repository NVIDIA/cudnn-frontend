# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-token step of the GDP ``call_invariant`` forward over ``open_chunk`` slots (``common/gdp_slot.py`` has the layout).

One CTA of four warps per (sequence, head).  A token ``t`` of the open block owns the block's rows ``3 t .. 3 t + 2``; row
``R`` lies in the 64-row chunk ``R // 64`` at ``R % 64``.  The step continues the open chunk from what the head's step
region holds, with every product an ``mma.sync`` m16n8k16 chain with fp32 accumulation, the k16 groups in order:

* gate sums: the block's token logs and the chunk's row logs as two 32-wide prefix scans each;
* ``KS = state_bf K^T`` and ``state_bf q`` for the token's rows, ``Y = v - round(KS 2^cs)``;
* ``KQ`` of the chunk's rows against the token's, ``M = round(KQ 2^(cs_n - cs_r) beta_n)``;
* the chunk factor's rows by forward substitution (``common/rowwise_inverse.py`` states the rule), ``U = Y^T round(T beta)``;
* the output from the scaled ``state_bf q`` and the chunk's ``u_bf`` rows;
* at row 63 the chunk closes: ``state = state 2^cs63 + round(U 2^(cs63 - cs))^T K``; tokens 21 and 42 open the next chunk
  with their remaining rows and read the closed state; token 63 stores the block's state in the pool row.

The step kernel guards the position, records the token's rows in the slot, writes ``O`` and the header; it runs a
sequence's tokens in order, so a call of ``N`` tokens over ``N`` sequences is served whatever its ``cu_seqlens`` holds.
A slot that two sequences of the call name is refused in both, like a wrong position.  In a call of up to ``SCAN_SEQS``
sequences every warp compares the call's slots with its own in front of the guard.  In a larger call thread 0 of every
thread block, behind the block's stores, exchanges its sequence's number into the head's region; the later of two
finds the other's number there, writes NaN over both sequences' rows of the head and marks the slot invalid.

The fill kernel brings a head's region to the header's position from the rows a call of several tokens left in the slot,
one 64-row chunk of the open block per pass and with the step's bytes: two warps form ``-M`` of the chunk's rows and
solve the factor by rows (``common/rowwise_inverse.py``) while the other two form ``Y``; a chunk that is whole is then
closed, the open one stores its rows of the factor, ``Y`` and ``u_bf``.
"""

from dataclasses import dataclass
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
from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16, opaque_f32_zero, opaque_i32_zero, sub_f16x2
from cudnn.frost.tile_dsl.tma import ld_shared_v4, st_global, st_shared_v4

from ..common.rowwise_inverse import rowwise_inverse_64x64
from ..common.gdp_slot import (
    BLOCK_TOKENS,
    INVALID_POSITION,
    KEY_DIM,
    LONG_BYTES,
    LONG_FROM,
    LONG_H,
    LONG_M,
    LONG_X,
    STEP_BETA,
    STEP_BYTES,
    STEP_CLAIM,
    STEP_FACTOR,
    STEP_LOG,
    STEP_POSITION,
    STEP_STATE,
    STEP_STATE_BF,
    STEP_U_BF,
    STEP_Y,
    STEPS,
    VALUE_DIM,
    slot_tables,
    word_halves,
)
from ..common.piece_chain import ANCHOR_HI, ANCHOR_LO, ANCHOR_SWITCH
from ..common.split_k import RCP_LN2
from .gdp_open_chunk_f16 import token_major

USE_PDL = graph_pdl_default()

THREADS = 128
BLOCK_BYTES = 64 * 8 * 2  # the rounded state is kept by blocks of 8 columns: [16, 64, 8]
CTAS_PER_SM = 4  # the register budget ptxas gets: 128 per thread
I32, I64, F32, BF16 = cutlass.Int32, cutlass.Int64, cutlass.Float32, cutlass.BFloat16
FULL = 0xFFFFFFFF
M10, M20, M21 = 0, 1, 2
SOLVE_BARRIER = 1  # the two warps that form -M and solve the factor
SCAN_LOADS = 8  # slots of the call that a thread compares with its own
SCAN_SEQS = 32 * SCAN_LOADS  # sequences of a call whose slots every warp compares with its own


@dataclass(frozen=True)
class FactorTile:
    b_t: int = 64
    io_dtype: type = BF16


step_cache = {}


def ldg(kind, base, offset=0, dtype=I32):
    """A global load of ``kind`` (``b32``, ``f32``, ``u16``, ``b64``) at ``base`` plus a constant byte offset."""
    return nvvm.inline_ptx(f"ld.global.{kind} $0, [$1+{offset}];", write_only_types=[dtype], read_only_args=[base])


def ldg_v(count, base, offset=0, dtype=I32):
    kind = "f32" if dtype == F32 else "b32"
    outs = ", ".join(f"${i}" for i in range(count))
    return nvvm.inline_ptx(f"ld.global.v{count}.{kind} {{{outs}}}, [${count}+{offset}];", write_only_types=[dtype] * count, read_only_args=[base])


def stg(kind, base, value, offset=0):
    nvvm.inline_ptx(f"st.global.{kind} [$0+{offset}], $1;", read_only_args=[base, value])


def stg_v(base, values, offset=0, dtype=I32):
    kind = "f32" if dtype == F32 else "b32"
    ins = ", ".join(f"${i + 1}" for i in range(len(values)))
    nvvm.inline_ptx(f"st.global.v{len(values)}.{kind} [$0+{offset}], {{{ins}}};", read_only_args=[base, *values])


def ldg_f32(addr):
    return ldg("f32", addr, dtype=F32)


def ldg_u16(addr):
    return ldg("u16", addr)


def ldg_b64(addr):
    return ldg("b64", addr, dtype=I64)


def stg_u16(addr, word):
    stg("u16", addr, word)


def stg_b64(addr, value):
    stg("b64", addr, value)


def exchange(addr, value):
    """The 64-bit word at ``addr`` exchanged for ``value``: what it held."""
    return nvvm.inline_ptx("atom.global.exch.b64 $0, [$1], $2;", write_only_types=[I64], read_only_args=[addr, value])


def stage16(dst, base, offset, size):
    """16 bytes at ``base`` plus a constant offset into shared memory at ``dst``, the bytes from ``size`` on as +0."""
    nvvm.inline_ptx(f"cp.async.cg.shared.global [$0], [$1+{offset}], 16, $2;", read_only_args=[dst, base, size])


def staged():
    nvvm.inline_ptx("cp.async.commit_group;\n\tcp.async.wait_group 0;")


def sts_u16(addr, word):
    nvvm.inline_ptx("st.shared.u16 [$0], $1;", read_only_args=[addr, word])


def mul_rn(a, b):
    return nvvm.inline_ptx("mul.rn.f32 $0, $1, $2;", write_only_types=[F32], read_only_args=[a, b])


def sub_rn(a, b):
    return nvvm.inline_ptx("sub.rn.f32 $0, $1, $2;", write_only_types=[F32], read_only_args=[a, b])


def add_rn(a, b):
    return nvvm.inline_ptx("add.rn.f32 $0, $1, $2;", write_only_types=[F32], read_only_args=[a, b])


def fma_rn(a, b, c):
    return nvvm.inline_ptx("fma.rn.f32 $0, $1, $2, $3;", write_only_types=[F32], read_only_args=[a, b, c])


def ex2(x):
    return cute.math.exp2(x, fastmath=True)


def lg2(x):
    return cute.math.log2(x, fastmath=True)


def rounded(x):
    """``x`` rounded to the io dtype, as fp32."""
    lo, _ = f16x2_to_f32(fp32_to_fp16(x, x, dtype=BF16), dtype=BF16)
    return lo


def smem32(array):
    return I32(array.data_ptr().toint())


def swz(row, col):
    return col ^ ((row & 7) * 8)


def mma(a, b0, b1, c):
    return list(mma_m16n8k16_f32(a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3], BF16))


def frag_rows(tile, row0, col0, lane, width: int):
    """A fragment whose M index is the tile's row: rows ``row0 .. row0 + 15``, k ``col0 .. col0 + 15``."""
    row = row0 + lane % 16
    return list(nvvm.ldmatrix(tile + row * width + swz(row, col0 + (lane // 16) * 8), 4, nvvm.MMALayout.ROW))


def frag_cols(tile, row0, col0, lane, width: int):
    """A fragment whose k index is the tile's row: k ``row0 .. row0 + 15``, M ``col0 .. col0 + 15``."""
    row = row0 + lane % 16
    t = nvvm.ldmatrix(tile + row * width + swz(row, col0 + (lane // 16) * 8), 4, nvvm.MMALayout.COL)
    return [t[0], t[2], t[1], t[3]]


@cute.jit
def chain(tile, rows8, groups, warp, lane, c0, c1, c2, c3):
    """``c += A B`` over the first ``groups`` k16 groups; A's k index is the row of ``tile``, B's N index the row of the
    ``[8, 64]`` table ``rows8``."""
    for g in cutlass.range(groups, unroll=1):
        a = frag_cols(tile, g * 16, warp * 16, lane, 64)
        bb = nvvm.ldmatrix(rows8 + (lane % 8) * 64 + g * 16 + ((lane // 8) % 2) * 8, 2, nvvm.MMALayout.ROW)
        c0, c1, c2, c3 = mma_m16n8k16_f32(a[0], a[1], a[2], a[3], bb[0], bb[1], c0, c1, c2, c3, BF16)
    return c0, c1, c2, c3


@cute.jit
def scan32(x, lane):
    """The warp's inclusive prefix sum of ``x`` over its lanes."""
    for offset in (1, 2, 4, 8, 16):
        up = nvvm.shfl_sync(FULL, x, offset, 0, kind=nvvm.Shfl.UP)
        x = (x + up) if lane >= offset else x
    return x


def pick(x, index):
    """Lane ``index``'s ``x``."""
    return nvvm.shfl_sync(FULL, x, index, 31, kind=nvvm.Shfl.IDX)


@cute.jit
def token_rows(lq, lr, a_k, a_q):
    """The token's three k rows and q as the B fragments of the eight k16 groups (N index 0 .. 2: the rows, 3: q)."""
    a_bn = a_k[0] if lq == 0 else (a_k[1] if lq == 1 else (a_k[2] if lq == 2 else a_q))
    base = a_bn + I64(lr * 4)
    return [ldg("b32", base, (16 * g + d) * 2) for g in range(8) for d in (0, 8)]


@cute.jit
def restart(tidx, a_pool, pool_row_bytes, a_step):
    """The head's rounded state from the pool row."""
    src = a_pool + I64(tidx >> 1) * pool_row_bytes + I64((tidx & 1) * 256)
    dst = a_step + I64((tidx >> 1) * 16 + (tidx & 1) * (8 * BLOCK_BYTES))
    for batch in cutlass.range_constexpr(4):
        pieces = [ldg_v(4, src, (4 * batch + u) * 16, F32) for u in range(4)]
        for u in cutlass.range_constexpr(4):
            w = pieces[u]
            at = STEP_STATE_BF + (2 * batch + u // 2) * BLOCK_BYTES + (u % 2) * 8
            stg_v(dst, (fp32_to_fp16(w[0], w[1], dtype=BF16), fp32_to_fp16(w[2], w[3], dtype=BF16)), at)


@cute.jit
def scale_factor(tidx, a_step, chunk_row, sT, held=None):
    """The factor's rows in shared memory times the rows' betas, in place.  ``held``: the rows below it go to the head's
    region first, as they are."""
    zero = opaque_f32_zero()
    row = tidx >> 1
    half = tidx & 1
    s_t = smem32(sT)
    a_be = a_step + I64(STEP_BETA + (chunk_row + half * 32) * 4)
    a_row = a_step + I64(STEP_FACTOR + row * 128 + half * 64)
    for p in cutlass.range_constexpr(4):
        at = s_t + (row * 8 + ((half * 4 + p) ^ (row & 7))) * 16
        words = ld_shared_v4(at, I32)
        if cutlass.const_expr(held is not None):
            if row < held:
                stg_v(a_row, words, p * 16)
        be = list(ldg_v(4, a_be, p * 32, F32)) + list(ldg_v(4, a_be, p * 32 + 16, F32))
        scaled = []
        for e in cutlass.range_constexpr(4):
            lo, hi = f16x2_to_f32(words[e], dtype=BF16)
            j = half * 32 + p * 8 + 2 * e
            scaled.append(fp32_to_fp16(mul_rn(lo, be[2 * e] if j <= row else zero), mul_rn(hi, be[2 * e + 1] if j + 1 <= row else zero), dtype=BF16))
        st_shared_v4(at, scaled, I32)


@cute.jit
def close_chunk(
    carry: cutlass.Constexpr[bool],
    tidx,
    a_step,
    a_pool,
    pool_row_bytes,
    c0,
    chunk_row,
    row_lo,
    row_hi,
    cs63,
    a_k,
    a_q,
    sT,
    sY,
    sK,
    lane_rows: cutlass.Constexpr[bool] = False,
):
    """Close the open chunk, whose 64 rows of the factor, Y and K are in shared memory: U of the whole chunk, then the
    next chunk's state into the head's states (the pool row at the block's end; the block's first chunk starts from the
    pool row).  ``carry``: also the new rounded state times the token's rows and q, the fragment ``mma`` returns.
    ``lane_rows``: the state is a summary lane, 64 fp32 rows at ``a_pool`` updated in place; ``sT`` holds the factor
    times the betas already, and the head's step region is not written."""
    warp = tidx // 32
    lane = tidx % 32
    lq = lane // 4
    lr = lane % 4
    mA = warp * 16 + lq
    zero = opaque_f32_zero()
    cp63 = ex2(cs63)
    if cutlass.const_expr(not lane_rows):
        scale_factor(tidx, a_step, chunk_row, sT)
        nvvm.barrier_cta_sync()
    # ---- U of the chunk's 64 rows, decayed to the chunk's end, as this lane's fragments of the state update ----
    tile = sT.data_ptr()
    ya = [frag_cols(sY.data_ptr(), 16 * g, warp * 16, lane, 64) for g in range(4)]
    e_lo = ex2(sub_rn(cs63, row_lo))
    e_hi = ex2(sub_rn(cs63, row_hi))
    da = []
    for g in cutlass.range_constexpr(4):
        words = []
        for side in cutlass.range_constexpr(2):
            nb = 2 * g + side
            r = 8 * nb + lane % 8
            c = [zero, zero, zero, zero]
            for pair in cutlass.range_constexpr(2):
                bt = nvvm.ldmatrix(tile + r * 64 + swz(r, 32 * pair + (lane // 8) * 8), 4, nvvm.MMALayout.ROW)
                c = mma(ya[2 * pair], bt[0], bt[1], c)
                c = mma(ya[2 * pair + 1], bt[2], bt[3], c)
            scales = e_lo if cutlass.const_expr(nb < 4) else e_hi
            d_0 = pick(scales, (8 * nb + 2 * lr) & 31)
            d_1 = pick(scales, (8 * nb + 2 * lr + 1) & 31)
            words += [fp32_to_fp16(mul_rn(c[0], d_0), mul_rn(c[1], d_1), dtype=BF16), fp32_to_fp16(mul_rn(c[2], d_0), mul_rn(c[3], d_1), dtype=BF16)]
        da.append([words[0], words[1], words[2], words[3]])
    # ---- state = state 2^cs63 + dU^T K ----
    rows = sK.data_ptr()
    first = c0 == 0
    last = c0 == 2
    if cutlass.const_expr(lane_rows):
        first = cutlass.Boolean(True)
        last = cutlass.Boolean(True)
    # the pool row is [64, 128]; the slot keeps its fp32 state by blocks of 8 columns, [16, 64, 8]
    in_block = I64(32) if first else I64(64 * 32)
    out_block = I64(32) if last else I64(64 * 32)
    a_in = (a_pool + I64(mA) * pool_row_bytes if first else a_step + I64(STEP_STATE + mA * 32)) + I64(lr * 8)
    a_out = (a_pool + I64(mA) * pool_row_bytes if last else a_step + I64(STEP_STATE + mA * 32)) + I64(lr * 8)
    a_in_b = a_in + (I64(8) * pool_row_bytes if first else I64(256))
    a_out_b = a_out + (I64(8) * pool_row_bytes if last else I64(256))
    a_sb = a_step + I64(STEP_STATE_BF + mA * 16 + lr * 4)
    k1 = [zero, zero, zero, zero]
    if cutlass.const_expr(carry):
        b = token_rows(lq, lr, a_k, a_q)
    ahead = [[ldg_v(2, base + I64(side) * in_block, 0, F32) for base in (a_in, a_in_b)] for side in range(2)]
    for pair in cutlass.range_constexpr(8):
        acc = []
        for side in cutlass.range_constexpr(2):
            lo, hi = ahead[side]
            acc.append([mul_rn(lo[0], cp63), mul_rn(lo[1], cp63), mul_rn(hi[0], cp63), mul_rn(hi[1], cp63)])
        if cutlass.const_expr(pair < 7):
            ahead = [[ldg_v(2, base + I64(2 * pair + 2 + side) * in_block, 0, F32) for base in (a_in, a_in_b)] for side in range(2)]
        for g in cutlass.range_constexpr(4):
            krow = 16 * g + lane % 16
            bw = nvvm.ldmatrix(rows + krow * KEY_DIM + swz(krow, 16 * pair + (lane // 16) * 8), 4, nvvm.MMALayout.COL)
            acc[0] = mma(da[g], bw[0], bw[1], acc[0])
            acc[1] = mma(da[g], bw[2], bw[3], acc[1])
        words = []
        for side in cutlass.range_constexpr(2):
            block = 2 * pair + side
            c = acc[side]
            stg_v(a_out + I64(block) * out_block, (c[0], c[1]), 0, F32)
            stg_v(a_out_b + I64(block) * out_block, (c[2], c[3]), 0, F32)
            wa_s = fp32_to_fp16(c[0], c[1], dtype=BF16)
            wb_s = fp32_to_fp16(c[2], c[3], dtype=BF16)
            if cutlass.const_expr(not lane_rows):
                stg("b32", a_sb, wa_s, block * BLOCK_BYTES)
                stg("b32", a_sb, wb_s, block * BLOCK_BYTES + 128)
            words += [wa_s, wb_s]
        if cutlass.const_expr(carry):
            k1 = mma(words, b[2 * pair], b[2 * pair + 1], k1)
    return k1


@cute.jit
def readout(tidx, qs_a, qs_b, tcs, scale, groups, sU, sBo, a_o):
    """The token's ``O`` row: the scaled state product plus the chunk's ``u_bf`` rows against the readout weights."""
    warp = tidx // 32
    lane = tidx % 32
    lr = lane % 4
    zero = opaque_f32_zero()
    gain = ex2(tcs)
    o_a = mul_rn(mul_rn(qs_a, gain), scale) if lr == 0 else zero
    o_b = mul_rn(mul_rn(qs_b, gain), scale) if lr == 0 else zero
    o_a, _, o_b, _ = chain(sU.data_ptr(), sBo.data_ptr(), groups, warp, lane, o_a, zero, o_b, zero)
    # a k16 group the chunk has not reached adds +0
    o_a = add_rn(o_a, zero) if groups < 4 else o_a
    o_b = add_rn(o_b, zero) if groups < 4 else o_b
    if lr == 0:
        word = fp32_to_fp16(o_a, o_b, dtype=BF16)
        stg_u16(a_o + I64((warp * 16 + lane // 4) * 2), word)
        stg_u16(a_o + I64((warp * 16 + lane // 4 + 8) * 2), word >> 16)


@cute.jit
def token_step(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    tidx,
    head,
    t,
    a_k,
    a_v,
    a_q,
    a_o,
    lg_new,
    betas,
    a_slot_k,
    a_step,
    a_pool,
    pool_row_bytes,
    scale,
    sK,
    sT,
    sY,
    sU,
    sM,
    sTb,
    sBo,
    sScal,
):
    warp = tidx // 32
    lane = tidx % 32
    lq = lane // 4
    lr = lane % 4
    mA = warp * 16 + lq
    mB = mA + 8
    zero = opaque_f32_zero()
    blank = opaque_i32_zero()
    one = zero + F32(1.0)
    r0 = t * 3
    c0 = r0 // 64
    i0 = r0 - c0 * 64
    n0 = cutlass.min(I32(64) - i0, I32(3))
    ihi = i0 + n0 - 1
    groups_front = (i0 + 15) // 16
    groups_held = (ihi + 16) // 16
    if cutlass.const_expr(log_gate):
        lg1 = mul_rn(zero, zero + F32(RCP_LN2))
    else:
        lg1 = lg2(add_rn(one, zero + F32(1e-10)))

    # ---- the chunk's tiles into shared memory: the rows the products read, +0 behind the chunk's rows ----
    chunk_row = c0 * 64
    s_k, s_t, s_y, s_u = smem32(sK), smem32(sT), smem32(sY), smem32(sU)
    blanks = (blank, blank, blank, blank)
    if tidx < 64:
        for table in (sM, sTb, sBo):
            st_shared_v4(smem32(table) + tidx * 16, blanks, I32)
    whole = blank + I32(16)
    # a thread's u-th piece lies in the u-th k16 group of rows: a warp's copy instruction takes 512 contiguous bytes
    row = tidx >> 3
    a_tiles = a_step + I64(tidx * 16)
    at = (row * 8 + ((tidx & 7) ^ (row & 7))) * 16
    for u in cutlass.range_constexpr(4):
        held_bytes = whole if row + 16 * u < i0 else blank
        if u < groups_held:
            stage16(s_y + at + u * 2048, a_tiles, STEP_Y + u * 2048, held_bytes)
            stage16(s_u + at + u * 2048, a_tiles, STEP_U_BF + u * 2048, held_bytes)
        if u < groups_front:
            stage16(s_t + at + u * 2048, a_tiles, STEP_FACTOR + u * 2048, held_bytes)
    k_row = tidx >> 4
    k_at = (k_row * 16 + ((tidx & 15) ^ (k_row & 7))) * 16
    a_held = a_slot_k + I64(((chunk_row + k_row) * heads + head) * (KEY_DIM * 2) + (tidx & 15) * 16)
    for u in cutlass.range_constexpr(8):
        if u * 8 <= ihi:
            new = cutlass.min(cutlass.max(k_row + 8 * u - i0, I32(0)), I32(2))
            a_new = (a_k[0] if new == 0 else (a_k[1] if new == 1 else a_k[2])) + I64((tidx & 15) * 16)
            stage16(s_k + k_at + u * 2048, a_new if k_row + 8 * u >= i0 else a_held + I64(u * 8 * heads * KEY_DIM * 2), 0, whole)

    # ---- loads: the rounded state and the token's rows as fragments, the token's v ----
    a_sb = a_step + I64(STEP_STATE_BF + mA * 16 + lr * 4)
    sb = [ldg("b32", a_sb, (2 * g + d) * BLOCK_BYTES + m * 16) for g in range(8) for d in (0, 1) for m in (0, 8)]
    b = token_rows(lq, lr, a_k, a_q)
    a_vlo = a_v[2] if lr == 1 else a_v[0]
    v_a = ldg_u16(a_vlo + I64(mA * 2)) | (ldg_u16(a_v[1] + I64(mA * 2)) << 16)
    v_b = ldg_u16(a_vlo + I64(mB * 2)) | (ldg_u16(a_v[1] + I64(mB * 2)) << 16)
    a_lg = a_step + I64(STEP_LOG)
    a_be = a_step + I64(STEP_BETA)
    lg_lo = ldg_f32(a_lg + I64(lane * 4))
    lg_hi = ldg_f32(a_lg + I64((lane + 32) * 4))
    owner_lo = (chunk_row + lane) // 3
    owner_hi = (chunk_row + lane + 32) // 3
    lg_rlo = ldg_f32(a_lg + I64(owner_lo * 4))
    lg_rhi = ldg_f32(a_lg + I64(owner_hi * 4))
    be_a = ldg_f32(a_be + I64((chunk_row + mA) * 4))
    be_b = ldg_f32(a_be + I64((chunk_row + mB) * 4))

    # ---- state_bf times the token's rows and q ----
    ks = [zero, zero, zero, zero]
    for g in cutlass.range_constexpr(8):
        ks = mma(sb[4 * g : 4 * g + 4], b[2 * g], b[2 * g + 1], ks)

    # ---- gate sums: the block's token logs and the chunk's row logs, each as two 32-wide scans ----
    x_lo = lg_lo if lane < t else (lg_new if lane == t else zero)
    x_hi = lg_hi if lane + 32 < t else (lg_new if lane + 32 == t else zero)
    tok_raw = scan32(x_lo, lane)
    tok_lo = tok_raw + zero
    tok_hi = scan32(x_hi, lane) + pick(tok_raw, 31)
    tct = pick(tok_lo if t < 32 else tok_hi, t & 31)
    pre_1 = pick(tok_lo, 21)
    pre_2 = pick(tok_hi, 10)
    tcs = sub_rn(tct, zero if c0 == 0 else (pre_1 if c0 == 1 else pre_2))
    leads_lo = chunk_row + lane - owner_lo * 3 == 0
    leads_hi = chunk_row + lane + 32 - owner_hi * 3 == 0
    i_hi = lane + 32
    y_lo = (lg_rlo if leads_lo else lg1) if lane < i0 else (lg_new if lane == i0 else (lg1 if lane <= ihi else zero))
    y_hi = (lg_rhi if leads_hi else lg1) if i_hi < i0 else (lg_new if i_hi == i0 else (lg1 if i_hi <= ihi else zero))
    row_lo = scan32(y_lo, lane)
    row_hi = scan32(y_hi, lane) + pick(row_lo, 31)
    cs_mine = row_lo if warp < 2 else row_hi
    cs_a = pick(cs_mine, mA & 31)
    cs_b = pick(cs_mine, mB & 31)
    cn = []
    for n in cutlass.range_constexpr(STEPS):
        at = cutlass.min(i0 + n, I32(63))
        cn.append(pick(row_lo if at < 32 else row_hi, at & 31))
    cs63 = pick(row_hi, 31)
    d_a = mA - i0
    d_b = mB - i0
    be_a = be_a if mA < i0 else ((betas[0] if d_a == 0 else (betas[1] if d_a == 1 else betas[2])) if mA <= ihi else zero)
    be_b = be_b if mB < i0 else ((betas[0] if d_b == 0 else (betas[1] if d_b == 1 else betas[2])) if mB <= ihi else zero)
    staged()
    nvvm.barrier_cta_sync()

    # ---- the chunk's rows times the token's rows and q ----
    kq0, kq1, kq2, kq3 = zero, zero, zero, zero
    if warp * 16 <= ihi:
        rows = sK.data_ptr()
        for g in cutlass.range_constexpr(8):
            a = frag_rows(rows, warp * 16, 16 * g, lane, KEY_DIM)
            kq0, kq1, kq2, kq3 = mma_m16n8k16_f32(a[0], a[1], a[2], a[3], b[2 * g], b[2 * g + 1], kq0, kq1, kq2, kq3, BF16)

    n_lo = lr * 2
    r_lo = i0 + n_lo
    r_hi = i0 + 1
    cn_lo = cn[2] if lr == 1 else cn[0]

    # ---- Y rows ----
    a_y = a_step + I64(STEP_Y)
    if lr < 2:
        e_lo = ex2(cn_lo)
        e_hi = ex2(cn[1])
        y_a = sub_f16x2(v_a, fp32_to_fp16(mul_rn(ks[0], e_lo), mul_rn(ks[1], e_hi), dtype=BF16), BF16)
        y_b = sub_f16x2(v_b, fp32_to_fp16(mul_rn(ks[2], e_lo), mul_rn(ks[3], e_hi), dtype=BF16), BF16)
        if n_lo < n0:
            stg_u16(a_y + I64((r_lo * 64 + mA) * 2), y_a)
            stg_u16(a_y + I64((r_lo * 64 + mB) * 2), y_b)
            sts_u16(s_y + (r_lo * 64 + swz(r_lo, mA)) * 2, y_a)
            sts_u16(s_y + (r_lo * 64 + swz(r_lo, mB)) * 2, y_b)
        if (lr == 0) and (n0 > 1):
            stg_u16(a_y + I64((r_hi * 64 + mA) * 2), y_a >> 16)
            stg_u16(a_y + I64((r_hi * 64 + mB) * 2), y_b >> 16)
            sts_u16(s_y + (r_hi * 64 + swz(r_hi, mA)) * 2, y_a >> 16)
            sts_u16(s_y + (r_hi * 64 + swz(r_hi, mB)) * 2, y_b >> 16)

    # ---- M rows of the token, the rows in front of it for the prefix product; the readout weights ----
    s_m, s_bo = smem32(sM), smem32(sBo)
    if (lr == 0) and (mA <= ihi):
        m_a = fp32_to_fp16(
            mul_rn(mul_rn(kq0, ex2(sub_rn(cn[0], cs_a))), betas[0]) if mA <= i0 else zero,
            mul_rn(mul_rn(kq1, ex2(sub_rn(cn[1], cs_a))), betas[1]) if mA <= i0 + 1 else zero,
            dtype=BF16,
        )
        m_b = fp32_to_fp16(
            mul_rn(mul_rn(kq2, ex2(sub_rn(cn[0], cs_b))), betas[0]) if mB <= i0 else zero,
            mul_rn(mul_rn(kq3, ex2(sub_rn(cn[1], cs_b))), betas[1]) if mB <= i0 + 1 else zero,
            dtype=BF16,
        )
        _, upper_a = f16x2_to_f32(m_a, dtype=BF16)
        _, upper_b = f16x2_to_f32(m_b, dtype=BF16)
        if mA == i0:
            sScal[M10] = upper_a
        if mB == i0:
            sScal[M10] = upper_b
        front_a = m_a if mA < i0 else blank
        front_b = m_b if mB < i0 else blank
        sts_u16(s_m + mA * 2, front_a)
        sts_u16(s_m + mB * 2, front_b)
        sts_u16(s_m + (64 + mA) * 2, front_a >> 16)
        sts_u16(s_m + (64 + mB) * 2, front_b >> 16)
    if (lr == 1) and (mA <= ihi):
        m2_a = fp32_to_fp16(mul_rn(mul_rn(kq0, ex2(sub_rn(cn[2], cs_a))), betas[2]) if mA <= i0 + 2 else zero, zero, dtype=BF16)
        m2_b = fp32_to_fp16(mul_rn(mul_rn(kq2, ex2(sub_rn(cn[2], cs_b))), betas[2]) if mB <= i0 + 2 else zero, zero, dtype=BF16)
        lower_a, _ = f16x2_to_f32(m2_a, dtype=BF16)
        lower_b, _ = f16x2_to_f32(m2_b, dtype=BF16)
        if mA == i0:
            sScal[M20] = lower_a
        if mB == i0:
            sScal[M20] = lower_b
        if mA == i0 + 1:
            sScal[M21] = lower_a
        if mB == i0 + 1:
            sScal[M21] = lower_b
        sts_u16(s_m + (128 + mA) * 2, m2_a if mA < i0 else blank)
        sts_u16(s_m + (128 + mB) * 2, m2_b if mB < i0 else blank)
        w_a = mul_rn(mul_rn(kq1, ex2(sub_rn(tcs, cs_a))), scale) if mA <= ihi else zero
        w_b = mul_rn(mul_rn(kq3, ex2(sub_rn(tcs, cs_b))), scale) if mB <= ihi else zero
        weights = fp32_to_fp16(w_a, w_b, dtype=BF16)
        sts_u16(s_bo + mA * 2, weights)
        sts_u16(s_bo + mB * 2, weights >> 16)
    nvvm.barrier_cta_sync()

    # ---- the factor's rows of the token: prefix product, then the token's rows in order ----
    p0, p1, p2, p3 = chain(sT.data_ptr(), sM.data_ptr(), groups_front if warp * 16 < i0 else I32(0), warp, lane, zero, zero, zero, zero)
    m10, m20, m21 = sScal[M10], sScal[M20], sScal[M21]
    xs = []
    for j, p_lo, p_hi in ((mA, p0, p1), (mB, p2, p3)):
        front = j < i0
        p_0 = p_lo if front else zero
        p_1 = p_hi if front else zero
        x_0 = rounded(sub_rn(zero, p_0)) if front else (one if j == i0 else zero)
        x_1 = rounded(sub_rn(zero, fma_rn(m10, x_0, p_1))) if j < i0 + 1 else (one if j == i0 + 1 else zero)
        x_0n = pick(x_0, lane ^ 1)
        x_1n = pick(x_1, lane ^ 1)
        x_2 = rounded(sub_rn(zero, fma_rn(m21, x_1n, fma_rn(m20, x_0n, p_0)))) if j < i0 + 2 else (one if j == i0 + 2 else zero)
        xs.append((x_0, x_1, x_2))
    a_t = a_step + I64(STEP_FACTOR)
    s_tb = smem32(sTb)
    if lr == 0:
        t_0 = fp32_to_fp16(xs[0][0], xs[1][0], dtype=BF16)
        t_1 = fp32_to_fp16(xs[0][1], xs[1][1], dtype=BF16)
        stg_u16(a_t + I64((i0 * 64 + mA) * 2), t_0)
        stg_u16(a_t + I64((i0 * 64 + mB) * 2), t_0 >> 16)
        if n0 > 1:
            stg_u16(a_t + I64(((i0 + 1) * 64 + mA) * 2), t_1)
            stg_u16(a_t + I64(((i0 + 1) * 64 + mB) * 2), t_1 >> 16)
        if mA <= ihi:
            tb_0 = fp32_to_fp16(mul_rn(xs[0][0], be_a if mA <= i0 else zero), mul_rn(xs[1][0], be_b if mB <= i0 else zero), dtype=BF16)
            tb_1 = fp32_to_fp16(mul_rn(xs[0][1], be_a if mA <= i0 + 1 else zero), mul_rn(xs[1][1], be_b if mB <= i0 + 1 else zero), dtype=BF16)
            sts_u16(s_tb + mA * 2, tb_0)
            sts_u16(s_tb + mB * 2, tb_0 >> 16)
            sts_u16(s_tb + (64 + mA) * 2, tb_1)
            sts_u16(s_tb + (64 + mB) * 2, tb_1 >> 16)
    if lr == 1:
        t_2 = fp32_to_fp16(xs[0][2], xs[1][2], dtype=BF16)
        if n0 > 2:
            stg_u16(a_t + I64(((i0 + 2) * 64 + mA) * 2), t_2)
            stg_u16(a_t + I64(((i0 + 2) * 64 + mB) * 2), t_2 >> 16)
        if mA <= ihi:
            tb_2 = fp32_to_fp16(mul_rn(xs[0][2], be_a if mA <= i0 + 2 else zero), mul_rn(xs[1][2], be_b if mB <= i0 + 2 else zero), dtype=BF16)
            sts_u16(s_tb + (128 + mA) * 2, tb_2)
            sts_u16(s_tb + (128 + mB) * 2, tb_2 >> 16)
    nvvm.barrier_cta_sync()

    # ---- U rows ----
    u0, u1, u2, u3 = chain(sY.data_ptr(), sTb.data_ptr(), groups_held, warp, lane, zero, zero, zero, zero)
    u = [u0, u1, u2, u3]
    if ihi == 63:
        # the close reads the factor's 64 rows from shared memory
        for n in cutlass.range_constexpr(STEPS):
            if (lr == n // 2) and (n < n0):
                held_row = fp32_to_fp16(xs[0][n], xs[1][n], dtype=BF16)
                sts_u16(s_t + ((i0 + n) * 64 + swz(i0 + n, mA)) * 2, held_row)
                sts_u16(s_t + ((i0 + n) * 64 + swz(i0 + n, mB)) * 2, held_row >> 16)
    a_ub = a_step + I64(STEP_U_BF)
    if lr < 2:
        u_a = fp32_to_fp16(u[0], u[1], dtype=BF16)
        u_b = fp32_to_fp16(u[2], u[3], dtype=BF16)
        if n_lo < n0:
            stg_u16(a_ub + I64((r_lo * 64 + mA) * 2), u_a)
            stg_u16(a_ub + I64((r_lo * 64 + mB) * 2), u_b)
            sts_u16(s_u + (r_lo * 64 + swz(r_lo, mA)) * 2, u_a)
            sts_u16(s_u + (r_lo * 64 + swz(r_lo, mB)) * 2, u_b)
        if (lr == 0) and (n0 > 1):
            stg_u16(a_ub + I64((r_hi * 64 + mA) * 2), u_a >> 16)
            stg_u16(a_ub + I64((r_hi * 64 + mB) * 2), u_b >> 16)
            sts_u16(s_u + (r_hi * 64 + swz(r_hi, mA)) * 2, u_a >> 16)
            sts_u16(s_u + (r_hi * 64 + swz(r_hi, mB)) * 2, u_b >> 16)
    nvvm.barrier_cta_sync()

    qs_a = pick(ks[1], lane ^ 1)
    qs_b = pick(ks[3], lane ^ 1)
    if ihi < 63:
        readout(tidx, qs_a, qs_b, tcs, scale, groups_held, sU, sBo, a_o)
    else:
        if n0 == 3:
            readout(tidx, qs_a, qs_b, tcs, scale, groups_held, sU, sBo, a_o)
            close_chunk(False, tidx, a_step, a_pool, pool_row_bytes, c0, chunk_row, row_lo, row_hi, cs63, a_k, a_q, sT, sY, sK)
        else:
            k1 = close_chunk(True, tidx, a_step, a_pool, pool_row_bytes, c0, chunk_row, row_lo, row_hi, cs63, a_k, a_q, sT, sY, sK)
            # ---- the token's remaining rows open the next chunk at rows 0 .. ----
            rest = I32(3) - n0
            two = rest == 2
            cs_0 = lg1
            cs_1 = lg1 + lg1
            bn = token_rows(lq, lr, a_k, a_q)
            gram = [zero, zero, zero, zero]
            for g in cutlass.range_constexpr(8):
                own = lq < 3
                gram = mma([bn[2 * g] if own else blank, blank, bn[2 * g + 1] if own else blank, blank], bn[2 * g], bn[2 * g + 1], gram)
            # lane 4 a + n // 2 holds row a's product with column n (3: q) in word n % 2
            kq_12 = pick(gram[0], 5)
            qk_1 = pick(gram[1], 5)
            qk_2 = pick(gram[1], 9)
            lower = rounded(mul_rn(mul_rn(kq_12, ex2(sub_rn(cs_1, cs_0))), betas[2]))
            be_0 = betas[1] if two else betas[2]
            be_1 = betas[2]
            # the next chunk's factor rows, by the same substitution from an empty chunk
            row_1 = []
            for j in (mA, mB):
                x_0 = one if j == 0 else zero
                row_1.append(rounded(sub_rn(zero, fma_rn(lower, x_0, zero))) if j < 1 else (one if j == 1 else zero))
            if lr == 0:
                tn_0 = fp32_to_fp16(one if mA == 0 else zero, one if mB == 0 else zero, dtype=BF16)
                stg_u16(a_t + I64(mA * 2), tn_0)
                stg_u16(a_t + I64(mB * 2), tn_0 >> 16)
                if two:
                    tn_1 = fp32_to_fp16(row_1[0], row_1[1], dtype=BF16)
                    stg_u16(a_t + I64((64 + mA) * 2), tn_1)
                    stg_u16(a_t + I64((64 + mB) * 2), tn_1 >> 16)
            x_10 = rounded(sub_rn(zero, fma_rn(lower, one, zero)))
            tb_00 = rounded(mul_rn(one, be_0))
            tb_10 = rounded(mul_rn(x_10, be_0)) if two else zero
            tb_11 = rounded(mul_rn(one, be_1)) if two else zero
            b_u = fp32_to_fp16(tb_00 if lq == 0 else (tb_10 if lq == 1 else zero), tb_11 if lq == 1 else zero, dtype=BF16)
            b_u = b_u if lr == 0 else blank
            # the closed state times the token's remaining rows, Y and U of the next chunk's first rows
            ks_2a = pick(k1[0], lane ^ 1)
            ks_2b = pick(k1[2], lane ^ 1)
            qs_1a = pick(k1[1], lane ^ 1)
            qs_1b = pick(k1[3], lane ^ 1)
            v_2a = pick(v_a, lane ^ 1)
            v_2b = pick(v_b, lane ^ 1)
            e_0 = ex2(cs_0)
            e_1 = ex2(cs_1)
            keep = I32(-1) if two else I32(0xFFFF)
            v_na = (((v_a >> 16) & I32(0xFFFF)) | (v_2a << 16)) if two else (v_2a & I32(0xFFFF))
            v_nb = (((v_b >> 16) & I32(0xFFFF)) | (v_2b << 16)) if two else (v_2b & I32(0xFFFF))
            y_na = sub_f16x2(v_na, fp32_to_fp16(mul_rn(k1[1] if two else ks_2a, e_0), mul_rn(ks_2a, e_1), dtype=BF16), BF16) & keep
            y_nb = sub_f16x2(v_nb, fp32_to_fp16(mul_rn(k1[3] if two else ks_2b, e_0), mul_rn(ks_2b, e_1), dtype=BF16), BF16) & keep
            y_na = y_na if lr == 0 else blank
            y_nb = y_nb if lr == 0 else blank
            u_n = mma([y_na, y_nb, blank, blank], b_u, blank, [zero, zero, zero, zero])
            u_na = fp32_to_fp16(u_n[0], u_n[1], dtype=BF16)
            u_nb = fp32_to_fp16(u_n[2], u_n[3], dtype=BF16)
            if lr == 0:
                stg_u16(a_y + I64(mA * 2), y_na)
                stg_u16(a_y + I64(mB * 2), y_nb)
                stg_u16(a_ub + I64(mA * 2), u_na)
                stg_u16(a_ub + I64(mB * 2), u_nb)
                if two:
                    stg_u16(a_y + I64((64 + mA) * 2), y_na >> 16)
                    stg_u16(a_y + I64((64 + mB) * 2), y_nb >> 16)
                    stg_u16(a_ub + I64((64 + mA) * 2), u_na >> 16)
                    stg_u16(a_ub + I64((64 + mB) * 2), u_nb >> 16)
            tcs_n = sub_rn(tct, pre_1 if c0 == 0 else pre_2)
            gain = ex2(tcs_n)
            w_0 = rounded(mul_rn(mul_rn(qk_1 if two else qk_2, ex2(sub_rn(tcs_n, cs_0))), scale))
            w_1 = rounded(mul_rn(mul_rn(qk_2, ex2(sub_rn(tcs_n, cs_1))), scale)) if two else zero
            b_o = fp32_to_fp16(w_0, w_1, dtype=BF16)
            b_o = b_o if lane == 0 else blank
            acc = [mul_rn(mul_rn(qs_1a, gain), scale) if lr == 0 else zero, zero, mul_rn(mul_rn(qs_1b, gain), scale) if lr == 0 else zero, zero]
            acc = mma([u_na if lr == 0 else blank, u_nb if lr == 0 else blank, blank, blank], b_o, blank, acc)
            for _ in cutlass.range_constexpr(3):
                acc = mma([blank, blank, blank, blank], blank, blank, acc)
            if lr == 0:
                o_pair = fp32_to_fp16(acc[0], acc[2], dtype=BF16)
                stg_u16(a_o + I64(mA * 2), o_pair)
                stg_u16(a_o + I64(mB * 2), o_pair >> 16)


@cute.jit
def token_log(log_gate: cutlass.Constexpr[bool], gate, zero):
    """A token's log2 gate."""
    if cutlass.const_expr(log_gate):
        log = mul_rn(gate, zero + F32(RCP_LN2))
    else:
        log = lg2(add_rn(gate, zero + F32(1e-10)))
    return log


@cute.jit
def drain_rows(tidx, tile, a_step, offset: cutlass.Constexpr[int], held):
    """The first ``held`` rows of a 64 x 64 tile in shared memory to the head's region at ``offset``."""
    row = tidx >> 3
    at = tile + (row * 8 + ((tidx & 7) ^ (row & 7))) * 16
    a_piece = a_step + I64(tidx * 16)
    for u in cutlass.range_constexpr(4):
        if row + 16 * u < held:
            stg_v(a_piece, ld_shared_v4(at + u * 2048, I32), offset + u * 2048)


@cute.jit
def chunk_y(
    heads: cutlass.Constexpr[int],
    lane,
    head,
    column,
    chunk_row,
    held,
    row_lo,
    row_hi,
    a_slot_v,
    a_step,
    sK,
    sY,
    a_lane=None,
    values: cutlass.Constexpr[bool] = True,
):
    """``Y = v - round(state_bf K^T 2^cs)`` of the chunk's rows at the 16 columns from ``column``; +0 behind the held rows.
    ``a_lane``: the state is a summary lane, 64 fp32 rows at that address, rounded here; ``values`` off: its v is +0."""
    lq = lane // 4
    lr = lane % 4
    zero = opaque_f32_zero()
    rows = sK.data_ptr()
    s_y = smem32(sY)
    mA = column + lq
    mB = mA + 8
    if cutlass.const_expr(a_lane is None):
        a_sb = a_step + I64(STEP_STATE_BF + mA * 16 + lr * 4)
        sb = [ldg("b32", a_sb, (2 * g + d) * BLOCK_BYTES + m * 16) for g in range(8) for d in (0, 1) for m in (0, 8)]
    else:
        a_z = a_lane + I64((mA * KEY_DIM + lr * 2) * 4)
        sb = []
        for g in cutlass.range_constexpr(8):
            for d in cutlass.range_constexpr(2):
                for m in cutlass.range_constexpr(2):
                    z2 = ldg_v(2, a_z, (m * 8 * KEY_DIM + (2 * g + d) * 8) * 4, F32)
                    sb.append(fp32_to_fp16(z2[0], z2[1], dtype=BF16))
    for nb in cutlass.range(8, unroll=1):
        n_0 = 8 * nb + 2 * lr
        n_1 = n_0 + 1
        if cutlass.const_expr(values):
            a_v0 = a_slot_v + I64(((chunk_row + n_0) * heads + head) * (VALUE_DIM * 2))
            a_v1 = a_v0 + I64(heads * VALUE_DIM * 2)
            v_a = ldg_u16(a_v0 + I64(mA * 2)) | (ldg_u16(a_v1 + I64(mA * 2)) << 16)
            v_b = ldg_u16(a_v0 + I64(mB * 2)) | (ldg_u16(a_v1 + I64(mB * 2)) << 16)
        else:
            v_a = opaque_i32_zero()
            v_b = opaque_i32_zero()
        k0, k1, k2, k3 = zero, zero, zero, zero
        if 8 * nb < held:
            r = 8 * nb + lane % 8
            for pair in cutlass.range_constexpr(4):
                bt = nvvm.ldmatrix(rows + r * KEY_DIM + swz(r, 32 * pair + (lane // 8) * 8), 4, nvvm.MMALayout.ROW)
                f = 8 * pair
                k0, k1, k2, k3 = mma_m16n8k16_f32(sb[f], sb[f + 1], sb[f + 2], sb[f + 3], bt[0], bt[1], k0, k1, k2, k3, BF16)
                k0, k1, k2, k3 = mma_m16n8k16_f32(sb[f + 4], sb[f + 5], sb[f + 6], sb[f + 7], bt[2], bt[3], k0, k1, k2, k3, BF16)
        cs = row_lo if nb < 4 else row_hi
        e_0 = ex2(pick(cs, n_0 & 31))
        e_1 = ex2(pick(cs, n_1 & 31))
        keep = (I32(0xFFFF) if n_0 < held else I32(0)) | (I32(-65536) if n_1 < held else I32(0))
        y_a = sub_f16x2(v_a, fp32_to_fp16(mul_rn(k0, e_0), mul_rn(k1, e_1), dtype=BF16), BF16) & keep
        y_b = sub_f16x2(v_b, fp32_to_fp16(mul_rn(k2, e_0), mul_rn(k3, e_1), dtype=BF16), BF16) & keep
        sts_u16(s_y + (n_0 * 64 + swz(n_0, mA)) * 2, y_a)
        sts_u16(s_y + (n_1 * 64 + swz(n_1, mA)) * 2, y_a >> 16)
        sts_u16(s_y + (n_0 * 64 + swz(n_0, mB)) * 2, y_b)
        sts_u16(s_y + (n_1 * 64 + swz(n_1, mB)) * 2, y_b >> 16)


@cute.jit
def chunk_minus_m(lane, column, held, row_lo, row_hi, be_lo, be_hi, sK, sM):
    """``-M = -round(K K^T 2^(cs_n - cs_r) beta_n)`` at the 16 columns ``r`` from ``column``, rows ``n > r`` that are held;
    +0 elsewhere."""
    lq = lane // 4
    lr = lane % 4
    zero = opaque_f32_zero()
    rows = sK.data_ptr()
    s_m = smem32(sM)
    mA = column + lq
    mB = mA + 8
    a = [frag_rows(rows, column, 16 * g, lane, KEY_DIM) for g in range(8)]
    cs_r = row_lo if column < 32 else row_hi
    cs_a = pick(cs_r, mA & 31)
    cs_b = pick(cs_r, mB & 31)
    for nb in cutlass.range(8, unroll=1):
        n_0 = 8 * nb + 2 * lr
        n_1 = n_0 + 1
        q0, q1, q2, q3 = zero, zero, zero, zero
        if (8 * nb + 7 > column) and (8 * nb < held):
            r = 8 * nb + lane % 8
            for pair in cutlass.range_constexpr(4):
                bt = nvvm.ldmatrix(rows + r * KEY_DIM + swz(r, 32 * pair + (lane // 8) * 8), 4, nvvm.MMALayout.ROW)
                lo, hi = a[2 * pair], a[2 * pair + 1]
                q0, q1, q2, q3 = mma_m16n8k16_f32(lo[0], lo[1], lo[2], lo[3], bt[0], bt[1], q0, q1, q2, q3, BF16)
                q0, q1, q2, q3 = mma_m16n8k16_f32(hi[0], hi[1], hi[2], hi[3], bt[2], bt[3], q0, q1, q2, q3, BF16)
        cs = row_lo if nb < 4 else row_hi
        be = be_lo if nb < 4 else be_hi
        c_0 = pick(cs, n_0 & 31)
        c_1 = pick(cs, n_1 & 31)
        b_0 = sub_rn(zero, pick(be, n_0 & 31))
        b_1 = sub_rn(zero, pick(be, n_1 & 31))
        m_a = fp32_to_fp16(
            mul_rn(mul_rn(q0, ex2(sub_rn(c_0, cs_a))), b_0) if (mA < n_0) and (n_0 < held) else zero,
            mul_rn(mul_rn(q1, ex2(sub_rn(c_1, cs_a))), b_1) if (mA < n_1) and (n_1 < held) else zero,
            dtype=BF16,
        )
        m_b = fp32_to_fp16(
            mul_rn(mul_rn(q2, ex2(sub_rn(c_0, cs_b))), b_0) if (mB < n_0) and (n_0 < held) else zero,
            mul_rn(mul_rn(q3, ex2(sub_rn(c_1, cs_b))), b_1) if (mB < n_1) and (n_1 < held) else zero,
            dtype=BF16,
        )
        sts_u16(s_m + (n_0 * 64 + swz(n_0, mA)) * 2, m_a)
        sts_u16(s_m + (n_1 * 64 + swz(n_1, mA)) * 2, m_a >> 16)
        sts_u16(s_m + (n_0 * 64 + swz(n_0, mB)) * 2, m_b)
        sts_u16(s_m + (n_1 * 64 + swz(n_1, mB)) * 2, m_b >> 16)


@cute.jit
def chunk_u(tidx, held, sT, sY, sU):
    """``u_bf = round(Y^T (T beta))`` of the held rows into the tile ``sU``; ``sT`` holds the factor times the betas."""
    warp = tidx // 32
    lane = tidx % 32
    lq = lane // 4
    lr = lane % 4
    zero = opaque_f32_zero()
    tile = sT.data_ptr()
    s_u = smem32(sU)
    mA = warp * 16 + lq
    mB = mA + 8
    ya = [frag_cols(sY.data_ptr(), 16 * g, warp * 16, lane, 64) for g in range(4)]
    for nb in cutlass.range(8, unroll=1):
        if 8 * nb < held:
            r = 8 * nb + lane % 8
            c = [zero, zero, zero, zero]
            for pair in cutlass.range_constexpr(2):
                bt = nvvm.ldmatrix(tile + r * 64 + swz(r, 32 * pair + (lane // 8) * 8), 4, nvvm.MMALayout.ROW)
                c = mma(ya[2 * pair], bt[0], bt[1], c)
                c = mma(ya[2 * pair + 1], bt[2], bt[3], c)
            n_0 = 8 * nb + 2 * lr
            n_1 = n_0 + 1
            u_a = fp32_to_fp16(c[0], c[1], dtype=BF16)
            u_b = fp32_to_fp16(c[2], c[3], dtype=BF16)
            sts_u16(s_u + (n_0 * 64 + swz(n_0, mA)) * 2, u_a)
            sts_u16(s_u + (n_1 * 64 + swz(n_1, mA)) * 2, u_a >> 16)
            sts_u16(s_u + (n_0 * 64 + swz(n_0, mB)) * 2, u_b)
            sts_u16(s_u + (n_1 * 64 + swz(n_1, mB)) * 2, u_b >> 16)


@cute.jit
def is_anchor(position):
    """Whether the Int32 token position is a boundary of the anchored schedule (``common/piece_chain.py``)."""
    lo = position % I32(ANCHOR_LO) == I32(0)
    hi = position % I32(ANCHOR_HI) == I32(0)
    return (position >= I32(ANCHOR_HI)) and (lo if position < I32(ANCHOR_SWITCH) else hi)


@cute.jit
def fold_block(
    log_gate: cutlass.Constexpr[bool], heads: cutlass.Constexpr[int], tidx, head, a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_long, sK, sT, sY, sM
):
    """Fold the block whose 64 tokens the slot's tables hold into the head's summary lanes ``h`` and ``m``: each of the
    block's three chunks advances a lane as it advances the state (``fill_chunk``), ``h`` with the block's v rows and the
    two 64-row halves of ``m`` with v = +0, on one chunk factor.  The head's region holds the block's fp32 betas."""
    warp = tidx // 32
    lane = tidx % 32
    zero = opaque_f32_zero()
    blank = opaque_i32_zero()
    whole = blank + I32(16)
    lg1 = token_log(log_gate, zero if cutlass.const_expr(log_gate) else zero + F32(1.0), zero)
    lane_bytes = I64(KEY_DIM * 4)
    c0 = I32(0)
    while c0 < I32(STEPS):
        chunk_row = c0 * 64
        held = I32(64)
        # ---- the chunk's k rows into shared memory ----
        k_row = tidx >> 4
        k_at = smem32(sK) + (k_row * 16 + ((tidx & 15) ^ (k_row & 7))) * 16
        a_held = a_slot_k + I64(((chunk_row + k_row) * heads + head) * (KEY_DIM * 2) + (tidx & 15) * 16)
        for u in cutlass.range_constexpr(8):
            stage16(k_at + u * 2048, a_held + I64(u * 8 * heads * KEY_DIM * 2), 0, whole)
        # ---- the chunk's row logs as two 32-wide scans, the rows' betas ----
        r_lo = chunk_row + lane
        r_hi = r_lo + 32
        owner_lo = r_lo // 3
        owner_hi = r_hi // 3
        lg_lo = token_log(log_gate, (slot_g + I64(owner_lo * heads + head)).load().to(F32), zero)
        lg_hi = token_log(log_gate, (slot_g + I64(owner_hi * heads + head)).load().to(F32), zero)
        y_lo = lg_lo if r_lo - owner_lo * 3 == 0 else lg1
        y_hi = lg_hi if r_hi - owner_hi * 3 == 0 else lg1
        row_lo = scan32(y_lo, lane)
        row_hi = scan32(y_hi, lane) + pick(row_lo, 31)
        be_lo = (slot_beta + I64(r_lo * heads + head)).load().to(F32)
        be_hi = (slot_beta + I64(r_hi * heads + head)).load().to(F32)
        cs63 = pick(row_hi, 31)
        staged()
        nvvm.barrier_cta_sync()
        # ---- two warps: -M, then the factor by rows; the other two: Y of lane h ----
        if warp >= 2:
            chunk_y(heads, lane, head, (warp - 2) * 32, chunk_row, held, row_lo, row_hi, a_slot_v, a_step, sK, sY, a_long + I64(LONG_H))
            chunk_y(heads, lane, head, (warp - 2) * 32 + 16, chunk_row, held, row_lo, row_hi, a_slot_v, a_step, sK, sY, a_long + I64(LONG_H))
        else:
            chunk_minus_m(lane, warp * 16, held, row_lo, row_hi, be_lo, be_hi, sK, sM)
            chunk_minus_m(lane, (I32(3) - warp) * 16, held, row_lo, row_hi, be_lo, be_hi, sK, sM)
            nvvm.barrier_cta_sync(SOLVE_BARRIER, thread_count=64)
            rowwise_inverse_64x64(FactorTile(), sM.data_ptr(), sT.data_ptr(), lane, c0, warp, held)
        nvvm.barrier_cta_sync()
        scale_factor(tidx, a_step, chunk_row, sT)
        nvvm.barrier_cta_sync()
        close_chunk(
            False, tidx, a_step, a_long + I64(LONG_H), lane_bytes, c0, chunk_row, row_lo, row_hi, cs63, [a_step, a_step, a_step], a_step, sT, sY, sK, True
        )
        nvvm.barrier_cta_sync()
        # ---- the two halves of m: Y = +0 - round(m_bf K^T 2^cs) ----
        for half in cutlass.range_constexpr(2):
            a_half = a_long + I64(LONG_M + half * 64 * KEY_DIM * 4)
            chunk_y(heads, lane, head, warp * 16, chunk_row, held, row_lo, row_hi, a_slot_v, a_step, sK, sY, a_half, False)
            nvvm.barrier_cta_sync()
            close_chunk(False, tidx, a_step, a_half, lane_bytes, c0, chunk_row, row_lo, row_hi, cs63, [a_step, a_step, a_step], a_step, sT, sY, sK, True)
            nvvm.barrier_cta_sync()
        c0 = c0 + I32(1)


@cute.jit
def land_boundary(tidx, chained, a_pool, pool_row_bytes, a_step, a_long):
    """The slot reached a boundary of the anchored schedule: the pool row becomes the state behind it, ``x @ m + h`` of
    the piece in front (``chained``; each element four ascending 32-term ``fma`` sums from +0 added to ``h`` in order,
    the state chain's rule) or, behind the first piece, the recurrence's state with a positive zero.  The open piece
    restarts there: ``x`` the pool row, ``h`` zero, ``m`` the identity, and the head's rounded state follows the pool row."""
    zero = opaque_f32_zero()
    row = tidx >> 1
    half = tidx & 1
    a_out = a_pool + I64(row) * pool_row_bytes + I64(half * 64 * 4)
    a_x = a_long + I64(LONG_X + row * KEY_DIM * 4)
    a_h = a_long + I64(LONG_H + (row * KEY_DIM + half * 64) * 4)
    a_m = a_long + I64(LONG_M + half * 64 * 4)
    for group in cutlass.range(16, unroll=1):
        column = I64(group * 16)
        total = list(ldg_v(4, a_h + column, 0, F32))
        kept = ldg_v(4, a_out + column, 0, F32)
        if chained:
            for part in cutlass.range_constexpr(4):
                acc = [zero, zero, zero, zero]
                for kk in cutlass.range(8, unroll=1):
                    k_at = I64((part * 32 + kk * 4) * 4)
                    x4 = ldg_v(4, a_x + k_at, 0, F32)
                    for e in cutlass.range_constexpr(4):
                        m4 = ldg_v(4, a_m + (k_at + I64(e * 4)) * I64(KEY_DIM) + column, 0, F32)
                        acc = [fma_rn(x4[e], m4[i], acc[i]) for i in range(4)]
                total = [add_rn(total[i], acc[i]) for i in range(4)]
        else:
            total = [add_rn(kept[i], zero) for i in range(4)]
        stg_v(a_out + column, total, 0, F32)
    nvvm.barrier_cta_sync()
    # ---- the open piece restarts: x = the pool row, h = 0, m = the identity ----
    for group in cutlass.range(16, unroll=1):
        column = I64(group * 16)
        stg_v(a_x + I64(half * 64 * 4) + column, ldg_v(4, a_out + column, 0, F32), 0, F32)
        stg_v(a_h + column, [zero, zero, zero, zero], 0, F32)
    one = zero + F32(1.0)
    for m_row in cutlass.range(2, unroll=1):
        k_row = row * 2 + m_row
        for group in cutlass.range(16, unroll=1):
            col = half * 64 + group * 4
            unit = [one if col + i == k_row else zero for i in range(4)]
            stg_v(a_long + I64(LONG_M) + I64((k_row * KEY_DIM + col) * 4), unit, 0, F32)
    nvvm.barrier_cta_sync()
    restart(tidx, a_pool, pool_row_bytes, a_step)
    nvvm.barrier_cta_sync()


@cute.jit
def close_block(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    tidx,
    head,
    end,
    a_slot_k,
    a_slot_v,
    slot_g,
    slot_beta,
    a_step,
    a_pool,
    pool_row_bytes,
    a_long,
    sK,
    sT,
    sY,
    sM,
):
    """A block of the slot closed at the Int32 token position ``end`` and its rows are in the slot's tables: past the
    first piece fold it into the summary lanes, and on a boundary bring the pool row and the long region there."""
    if end >= I32(LONG_FROM):
        if end - I32(BLOCK_TOKENS) >= I32(LONG_FROM):
            fold_block(log_gate, heads, tidx, head, a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_long, sK, sT, sY, sM)
        if is_anchor(end):
            land_boundary(tidx, end > I32(LONG_FROM), a_pool, pool_row_bytes, a_step, a_long)


@cute.jit
def fill_chunk(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    tidx,
    head,
    c0,
    rows_held,
    a_slot_k,
    a_slot_v,
    slot_g,
    slot_beta,
    a_step,
    a_pool,
    pool_row_bytes,
    sK,
    sT,
    sY,
    sM,
):
    """Chunk ``c0`` of the open block from the slot's rows and the head's state at the chunk's start: closed when its 64
    rows are held, else its held rows of the factor, Y and ``u_bf`` into the head's region."""
    warp = tidx // 32
    lane = tidx % 32
    zero = opaque_f32_zero()
    blank = opaque_i32_zero()
    chunk_row = c0 * 64
    held = cutlass.min(rows_held - chunk_row, I32(64))

    # ---- the chunk's k rows into shared memory, +0 behind the held rows ----
    whole = blank + I32(16)
    k_row = tidx >> 4
    k_at = smem32(sK) + (k_row * 16 + ((tidx & 15) ^ (k_row & 7))) * 16
    a_held = a_slot_k + I64(((chunk_row + k_row) * heads + head) * (KEY_DIM * 2) + (tidx & 15) * 16)
    for u in cutlass.range_constexpr(8):
        stage16(k_at + u * 2048, a_held + I64(u * 8 * heads * KEY_DIM * 2), 0, whole if k_row + 8 * u < held else blank)

    # ---- the chunk's row logs as two 32-wide scans, the rows' betas ----
    lg1 = token_log(log_gate, zero if cutlass.const_expr(log_gate) else zero + F32(1.0), zero)
    r_lo = chunk_row + lane
    r_hi = r_lo + 32
    owner_lo = r_lo // 3
    owner_hi = r_hi // 3
    lg_lo = token_log(log_gate, (slot_g + I64(owner_lo * heads + head)).load().to(F32), zero)
    lg_hi = token_log(log_gate, (slot_g + I64(owner_hi * heads + head)).load().to(F32), zero)
    y_lo = (lg_lo if r_lo - owner_lo * 3 == 0 else lg1) if lane < held else zero
    y_hi = (lg_hi if r_hi - owner_hi * 3 == 0 else lg1) if lane + 32 < held else zero
    row_lo = scan32(y_lo, lane)
    row_hi = scan32(y_hi, lane) + pick(row_lo, 31)
    be_lo = (slot_beta + I64(r_lo * heads + head)).load().to(F32)
    be_hi = (slot_beta + I64(r_hi * heads + head)).load().to(F32)
    staged()
    nvvm.barrier_cta_sync()

    # ---- two warps: -M, then the factor by rows; the other two: Y ----
    if warp >= 2:
        chunk_y(heads, lane, head, (warp - 2) * 32, chunk_row, held, row_lo, row_hi, a_slot_v, a_step, sK, sY)
        chunk_y(heads, lane, head, (warp - 2) * 32 + 16, chunk_row, held, row_lo, row_hi, a_slot_v, a_step, sK, sY)
    else:
        chunk_minus_m(lane, warp * 16, held, row_lo, row_hi, be_lo, be_hi, sK, sM)
        chunk_minus_m(lane, (I32(3) - warp) * 16, held, row_lo, row_hi, be_lo, be_hi, sK, sM)
        nvvm.barrier_cta_sync(SOLVE_BARRIER, thread_count=64)
        rowwise_inverse_64x64(FactorTile(), sM.data_ptr(), sT.data_ptr(), lane, c0, warp, held)
    nvvm.barrier_cta_sync()

    if held == 64:
        close_chunk(False, tidx, a_step, a_pool, pool_row_bytes, c0, chunk_row, row_lo, row_hi, pick(row_hi, 31), [a_step, a_step, a_step], a_step, sT, sY, sK)
    else:
        # ---- the open chunk's rows of the factor, Y and u_bf; the tile of -M takes u_bf ----
        scale_factor(tidx, a_step, chunk_row, sT, held)
        drain_rows(tidx, smem32(sY), a_step, STEP_Y, held)
        nvvm.barrier_cta_sync()
        chunk_u(tidx, held, sT, sY, sM)
        nvvm.barrier_cta_sync()
        drain_rows(tidx, smem32(sM), a_step, STEP_U_BF, held)


@cute.kernel
def frost_gdp_fill(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = I32(cute.arch.thread_idx()[0])
    bidx = I32(cute.arch.block_idx()[0])
    b = bidx // heads
    head = bidx - b * heads
    tables = slot_tables(heads, heads, heads)
    sK = cutlass.Array(BF16, 64 * KEY_DIM, space=cutlass.AddressSpace.smem, alignment=16)
    sT = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sY = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sM = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    zero = opaque_f32_zero()

    slot = I64(mIdx[b])
    slot_ok = (slot >= I64(0)) and (slot < I64(n_pool))
    row = slot if slot_ok else I64(0)
    a_row = mHeader.iterator.toint() + row * row_bytes
    a_step = a_row + I64(tables.step) + I64(head) * I64(STEP_BYTES)
    a_slot_k = a_row + I64(tables.k)
    a_slot_v = a_row + I64(tables.v)
    a_pool = mPool.iterator.toint() + (row * I64(mPool.stride[0]) + I64(head) * I64(mPool.stride[1])) * I64(4)
    pool_row_bytes = I64(mPool.stride[2]) * I64(4)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // I64(mSlotBeta.element_type.width // 8))
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // I64(mSlotG.element_type.width // 8))
    position = ldg_b64(a_row)
    good = slot_ok and (position >= I64(0)) and (ldg_b64(a_row + I64(8)) == word)
    count = I32(position & I64(BLOCK_TOKENS - 1)) if good else I32(0)
    rows_held = count * STEPS
    if good:
        restart(tidx, a_pool, pool_row_bytes, a_step)
        # the open tokens' logs and the open rows' betas as fp32
        if tidx < count:
            st_global(a_step + I64(STEP_LOG + tidx * 4), token_log(log_gate, (slot_g + I64(tidx * heads + head)).load().to(F32), zero), F32)
        for u in cutlass.range_constexpr(2):
            if tidx + 128 * u < rows_held:
                st_global(a_step + I64(STEP_BETA + (tidx + 128 * u) * 4), (slot_beta + I64((tidx + 128 * u) * heads + head)).load().to(F32), F32)
        nvvm.barrier_cta_sync()

    c0 = I32(0)
    while c0 * I32(64) < rows_held:
        fill_chunk(log_gate, heads, tidx, head, c0, rows_held, a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_pool, pool_row_bytes, sK, sT, sY, sM)
        nvvm.barrier_cta_sync()
        c0 = c0 + I32(1)

    if slot_ok and (tidx == 0):
        stg_b64(a_step + I64(STEP_POSITION), position if good else I64(INVALID_POSITION))


frost_gdp_fill.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.kernel
def frost_gdp_fold(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    mGood: cute.Tensor,
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
) -> None:
    """Behind the forward of a several-token call's open block: where the call closed that block, the slot's tables hold
    its 64 tokens and the pool row its end state; ``close_block`` folds it into the long region."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = I32(cute.arch.thread_idx()[0])
    bidx = I32(cute.arch.block_idx()[0])
    b = bidx // heads
    head = bidx - b * heads
    tables = slot_tables(heads, heads, heads, True)
    sK = cutlass.Array(BF16, 64 * KEY_DIM, space=cutlass.AddressSpace.smem, alignment=16)
    sT = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sY = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sM = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)

    slot = I64(mIdx[b])
    slot_ok = (slot >= I64(0)) and (slot < I64(n_pool))
    row = slot if slot_ok else I64(0)
    a_row = mHeader.iterator.toint() + row * row_bytes
    a_step = a_row + I64(tables.step) + I64(head) * I64(STEP_BYTES)
    a_long = a_row + I64(tables.long) + I64(head) * I64(LONG_BYTES)
    a_slot_k = a_row + I64(tables.k)
    a_slot_v = a_row + I64(tables.v)
    a_pool = mPool.iterator.toint() + (row * I64(mPool.stride[0]) + I64(head) * I64(mPool.stride[1])) * I64(4)
    pool_row_bytes = I64(mPool.stride[2]) * I64(4)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // I64(mSlotBeta.element_type.width // 8))
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // I64(mSlotG.element_type.width // 8))
    position = I64(mPos[b])
    length = I32(mCu[b + I32(1)]) - I32(mCu[b])
    opened = I32(position & I64(BLOCK_TOKENS - 1))
    end = I32(position) - opened + I32(BLOCK_TOKENS)
    closed = (I32(mGood[b]) != I32(0)) and (opened > I32(0)) and (opened + length >= I32(BLOCK_TOKENS)) and (end >= I32(LONG_FROM))
    if closed:
        # the block's betas as fp32, where the factor's scaling reads them
        for u in cutlass.range_constexpr(2):
            if tidx + 128 * u < BLOCK_TOKENS * STEPS:
                st_global(a_step + I64(STEP_BETA + (tidx + 128 * u) * 4), (slot_beta + I64((tidx + 128 * u) * heads + head)).load().to(F32), F32)
        nvvm.barrier_cta_sync()
        close_block(log_gate, heads, tidx, head, end, a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_pool, pool_row_bytes, a_long, sK, sT, sY, sM)


frost_gdp_fold.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def refuse_rows(mO, mCu, b, head, nan):
    """NaN in ``head``'s rows of ``O`` for sequence ``b``, written by the calling thread; nothing where the sequence lies
    outside the call."""
    first_row = I64(mCu[b])
    end_row = I64(mCu[b + I32(1)])
    inside = (first_row >= I64(0)) and (end_row >= first_row) and (end_row <= I64(mO.shape[0]))
    first = first_row.to(I32) if inside else I32(0)
    length = (end_row - first_row).to(I32) if inside else I32(0)
    if length > I32(0):
        a_rows = mO.iterator.toint() + (I64(first) * I64(mO.stride[0]) + I64(head) * I64(mO.stride[1])) * I64(2)
        bits = fp32_to_fp16(nan, nan, dtype=BF16)
        for refused in cutlass.range(length, unroll=1):
            a_row = a_rows + I64(refused) * I64(mO.stride[0]) * I64(2)
            for pair in cutlass.range_constexpr(VALUE_DIM // 2):
                stg("b32", a_row, bits, pair * 4)


@cute.kernel
def frost_gdp_step(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    long_rows: cutlass.Constexpr[bool],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    mO: cute.Tensor,
    row_bytes: cutlass.Int64,
    n_pool: cutlass.Int32,
    word: cutlass.Int64,
    max_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    nan: cutlass.Float32,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = I32(cute.arch.thread_idx()[0])
    bidx = I32(cute.arch.block_idx()[0])
    b = bidx // heads
    head = bidx - b * heads
    tables = slot_tables(heads, heads, heads, long_rows)
    sK = cutlass.Array(BF16, 64 * KEY_DIM, space=cutlass.AddressSpace.smem, alignment=16)
    sT = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sY = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sU = cutlass.Array(BF16, 64 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sM = cutlass.Array(BF16, 8 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sTb = cutlass.Array(BF16, 8 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sBo = cutlass.Array(BF16, 8 * 64, space=cutlass.AddressSpace.smem, alignment=16)
    sScal = cutlass.Array(F32, 8, space=cutlass.AddressSpace.smem, alignment=16)
    zero = opaque_f32_zero()

    slot = I64(mIdx[b])
    # a call of up to SCAN_SEQS sequences: the call's slots are read here, in front of the first use of this one
    n_seqs = I32(mIdx.shape[0])
    lane = tidx % 32
    few = n_seqs <= SCAN_LOADS
    others, named = [], []
    for u in cutlass.range_constexpr(SCAN_LOADS):
        others.append(I32(u) if few else lane + I32(32 * u))
        named.append(I64(mIdx[cutlass.min(others[u], n_seqs - I32(1))]))
    slot_ok = (slot >= I64(0)) and (slot < I64(n_pool))
    twice = I32(0)
    for u in cutlass.range_constexpr(SCAN_LOADS):
        twice = I32(1) if (named[u] == slot) and (others[u] != b) and (others[u] < n_seqs) else twice
    # a thread reads every slot of up to SCAN_LOADS sequences itself; above that a warp shares them out and votes
    if n_seqs > SCAN_LOADS:
        twice = pick(scan32(twice, lane), 31) if n_seqs <= SCAN_SEQS else I32(0)
    row = slot if slot_ok else I64(0)
    a_row = mHeader.iterator.toint() + row * row_bytes
    a_step = a_row + I64(tables.step) + I64(head) * I64(STEP_BYTES)
    a_long = a_row + I64(tables.long) + I64(head) * I64(LONG_BYTES)
    a_slot_k = a_row + I64(tables.k)
    a_slot_v = a_row + I64(tables.v)
    a_pool = mPool.iterator.toint() + (row * I64(mPool.stride[0]) + I64(head) * I64(mPool.stride[1])) * I64(4)
    pool_row_bytes = I64(mPool.stride[2]) * I64(4)
    slot_beta = mSlotBeta.iterator.raw_ptr() + row * (row_bytes // I64(mSlotBeta.element_type.width // 8))
    slot_g = mSlotG.iterator.raw_ptr() + row * (row_bytes // I64(mSlotG.element_type.width // 8))
    held_format = ldg_b64(a_row + I64(8))
    rcp_ln2 = zero + F32(RCP_LN2)
    floor = zero + F32(1e-10)

    total = I32(mO.shape[0])
    position = I64(mPos[b])
    first_row = I64(mCu[b])
    end_row = I64(mCu[b + I32(1)])
    in_call = (first_row >= I64(0)) and (end_row >= first_row) and (end_row <= I64(total))
    first = first_row.to(I32) if in_call else I32(0)
    length = (end_row - first_row).to(I32) if in_call else I32(0)
    held = ldg_b64(a_step + I64(STEP_POSITION))
    in_range = in_call and (position >= I64(0)) and (position + I64(length) <= I64(max_tokens))
    matches = (position == I64(0)) or ((held == position) and (held_format == word))
    good = slot_ok and in_range and matches and (twice == I32(0))
    count = length if good else I32(0)
    start = I32(position & I64(BLOCK_TOKENS - 1))
    if good:
        if (position == I64(0)) and (length > I32(0)):
            restart(tidx, a_pool, pool_row_bytes, a_step)
            if (tidx == 0) and (head == 0):  # a restart ends the window the slot's words tell of
                stg_b64(a_step + I64(tables.window - tables.step), I64(INVALID_POSITION))
            nvvm.barrier_cta_sync()
    else:
        if in_call and (length > I32(0)) and (tidx < 64):
            a_refused = mO.iterator.toint() + (I64(first) * I64(mO.stride[0]) + I64(head) * I64(mO.stride[1])) * I64(2)
            bits = fp32_to_fp16(nan, nan, dtype=BF16)
            for refused in cutlass.range(length, unroll=1):
                stg_u16(a_refused + I64(refused) * I64(mO.stride[0]) * I64(2) + I64(tidx * 2), bits)

    done = I32(0)
    while done < count:
        t = (start + done) & I32(BLOCK_TOKENS - 1)
        block_row = t * 3
        token = first + done
        a_k = [
            mK.iterator.toint() + (I64(token) * I64(mK.stride[0]) + I64(n) * I64(mK.stride[1]) + I64(head) * I64(mK.stride[2])) * I64(2) for n in range(STEPS)
        ]
        a_v = [
            mV.iterator.toint() + (I64(token) * I64(mV.stride[0]) + I64(n) * I64(mV.stride[1]) + I64(head) * I64(mV.stride[2])) * I64(2) for n in range(STEPS)
        ]
        a_q = mQ.iterator.toint() + (I64(token) * I64(mQ.stride[0]) + I64(head) * I64(mQ.stride[1])) * I64(2)
        a_o = mO.iterator.toint() + (I64(token) * I64(mO.stride[0]) + I64(head) * I64(mO.stride[1])) * I64(2)
        gate = mG[token, head].to(F32)
        betas = [mBeta[token, n, head].to(F32) for n in range(STEPS)]
        # the token's rows into the slot's tables
        if tidx < 48:
            nk = tidx // 16
            src_k = a_k[0] if nk == 0 else (a_k[1] if nk == 1 else a_k[2])
            piece_k = ldg_v(4, src_k + I64((tidx % 16) * 16))
            stg_v(a_slot_k + I64(((block_row + nk) * heads + head) * (KEY_DIM * 2) + (tidx % 16) * 16), piece_k)
        if (tidx >= 48) and (tidx < 72):
            nv = (tidx - 48) // 8
            src_v = a_v[0] if nv == 0 else (a_v[1] if nv == 1 else a_v[2])
            piece_v = ldg_v(4, src_v + I64(((tidx - 48) % 8) * 16))
            stg_v(a_slot_v + I64(((block_row + nv) * heads + head) * (VALUE_DIM * 2) + ((tidx - 48) % 8) * 16), piece_v)
        if (tidx >= 72) and (tidx < 75):
            nb = tidx - 72
            (slot_beta + I64((block_row + nb) * heads + head)).store(mBeta[token, nb, head])
        if tidx == 75:
            (slot_g + I64(t * heads + head)).store(mG[token, head])
        if cutlass.const_expr(log_gate):
            lg_new = mul_rn(gate, rcp_ln2)
        else:
            lg_new = lg2(add_rn(gate, floor))
        if tidx == 76:
            st_global(a_step + I64(STEP_LOG) + I64(t * 4), lg_new, F32)
        if (tidx >= 77) and (tidx < 80):
            na = tidx - 77
            st_global(a_step + I64(STEP_BETA) + I64((block_row + na) * 4), betas[0] if na == 0 else (betas[1] if na == 1 else betas[2]), F32)
        token_step(
            log_gate, heads, tidx, head, t, a_k, a_v, a_q, a_o, lg_new, betas, a_slot_k, a_step, a_pool, pool_row_bytes, scale,
            sK, sT, sY, sU, sM, sTb, sBo, sScal,
        )  # fmt: skip
        nvvm.barrier_cta_sync()
        if cutlass.const_expr(long_rows):
            if t == I32(BLOCK_TOKENS - 1):
                # the tile of u_bf takes -M
                close_block(
                    log_gate, heads, tidx, head, I32(position) + done + I32(1), a_slot_k, a_slot_v, slot_g, slot_beta, a_step, a_pool, pool_row_bytes,
                    a_long, sK, sT, sY, sU,
                )  # fmt: skip
        done = done + I32(1)

    if slot_ok and (tidx == 0):
        after = (position + I64(length)) if good else I64(INVALID_POSITION)
        stg_b64(a_step + I64(STEP_POSITION), after)
        if head == 0:
            stg_b64(a_row, after)
            # the other heads' thread blocks read the format word: it changes only with an accepted call
            if good:
                stg_b64(a_row + I64(8), word)
        # a larger call: behind its stores the block leaves its sequence's number, and the later of two on one slot finds the other's
        if n_seqs > SCAN_SEQS:
            claimed = exchange(a_step + I64(STEP_CLAIM), I64(b))
            seen = (claimed >= I64(0)) and (claimed < I64(mIdx.shape[0]))
            other = I32(claimed) if seen else b
            if (other != b) and (I64(mIdx[other]) == slot):
                refuse_rows(mO, mCu, b, head, nan)
                refuse_rows(mO, mCu, other, head, nan)
                stg_b64(a_step + I64(STEP_POSITION), I64(INVALID_POSITION))
                if head == 0:
                    stg_b64(a_row, I64(INVALID_POSITION))


frost_gdp_step.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def step_host(
    fill: cutlass.Constexpr[bool],
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    long_rows: cutlass.Constexpr[bool],
    mPos: Optional[cute.Tensor],
    mCu: Optional[cute.Tensor],
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mQ: Optional[cute.Tensor],
    mK: Optional[cute.Tensor],
    mV: Optional[cute.Tensor],
    mG: Optional[cute.Tensor],
    mBeta: Optional[cute.Tensor],
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    mO: Optional[cute.Tensor],
    row_units: cutlass.Int32,
    n_pool: cutlass.Int32,
    word_lo: cutlass.Int32,
    word_hi: cutlass.Int32,
    max_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    nan: cutlass.Float32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    row_bytes = cutlass.Int64(row_units) * cutlass.Int64(16)
    word = cutlass.Int64(word_hi) * cutlass.Int64(1 << 32) + cutlass.Int64(word_lo)
    if cutlass.const_expr(fill):
        frost_gdp_fill(log_gate, heads, mIdx, mHeader, mSlotBeta, mSlotG, mPool, row_bytes, n_pool, word).launch(
            grid=(num_ctas, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=USE_PDL, min_blocks_per_mp=CTAS_PER_SM
        )
    else:
        rows_k, rows_v, rows_beta = token_major(mK, STEPS, 3), token_major(mV, STEPS, 3), token_major(mBeta, STEPS, 2)
        frost_gdp_step(
            log_gate,
            heads,
            long_rows,
            mPos,
            mCu,
            mIdx,
            mHeader,
            mQ,
            rows_k,
            rows_v,
            mG,
            rows_beta,
            mSlotBeta,
            mSlotG,
            mPool,
            mO,
            row_bytes,
            n_pool,
            word,
            max_tokens,
            scale,
            nan,
        ).launch(grid=(num_ctas, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=USE_PDL, min_blocks_per_mp=CTAS_PER_SM)


@cute.jit
def fold_host(
    log_gate: cutlass.Constexpr[bool],
    heads: cutlass.Constexpr[int],
    mPos: cute.Tensor,
    mCu: cute.Tensor,
    mIdx: cute.Tensor,
    mHeader: cute.Tensor,
    mSlotBeta: cute.Tensor,
    mSlotG: cute.Tensor,
    mPool: cute.Tensor,
    mGood: cute.Tensor,
    row_units: cutlass.Int32,
    n_pool: cutlass.Int32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_fold(log_gate, heads, mPos, mCu, mIdx, mHeader, mSlotBeta, mSlotG, mPool, mGood, cutlass.Int64(row_units) * cutlass.Int64(16), n_pool).launch(
        grid=(num_ctas, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=USE_PDL, min_blocks_per_mp=CTAS_PER_SM
    )


FOLD_BUFFERS = ("positions", "cu_seqlens", "state_indices", "header", "slot_beta", "slot_g", "pool", "good")


def fold_views(buffers):
    return [
        from_dlpack(buffers[name], assumed_align=16 if name in ALIGNED else int(buffers[name].element_size())).mark_layout_dynamic() for name in FOLD_BUFFERS
    ]


def build_fold(buffers, *, log_gate, heads, device, stream):
    """Compile (cached per static config: gate domain, head count, dtypes, ranks, device) the fold launch over ``buffers``
    (``FOLD_BUFFERS``)."""
    disk_key = ("fold", bool(log_gate), int(heads), tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) for name in FOLD_BUFFERS))
    key = (*disk_key, int(device))
    if key not in step_cache:
        step_cache[key] = compile_cached(
            fold_host,
            bool(log_gate),
            int(heads),
            *fold_views(buffers),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_gdp_fold_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
    return step_cache[key]


def run_fold(compiled, buffers, *, row_bytes, n_pool, num_ctas, stream) -> None:
    cpp_launcher.launch(compiled, *(buffers[name] for name in FOLD_BUFFERS), int(row_bytes) // 16, int(n_pool), int(num_ctas), cuda.CUstream(int(stream)))


STEP_BUFFERS = ("positions", "cu_seqlens", "state_indices", "header", "q", "k", "v", "gate", "beta", "slot_beta", "slot_g", "pool", "o")
FILL_ABSENT = ("positions", "cu_seqlens", "q", "k", "v", "gate", "beta", "o")
ALIGNED = ("header", "q", "k", "v", "slot_beta", "slot_g", "pool", "o")


def views(buffers, absent=()):
    placed = []
    for name in STEP_BUFFERS:
        tensor = None if name in absent else buffers[name]
        placed.append(
            None if tensor is None else from_dlpack(tensor, assumed_align=16 if name in ALIGNED else int(tensor.element_size())).mark_layout_dynamic()
        )
    return placed


def build_step(buffers, *, fill, log_gate, heads, device, stream, long_rows=False):
    """Compile (cached per static config: build, gate domain, head count, dtypes, ranks, device) the step or the fill launch
    over ``buffers`` (``STEP_BUFFERS``; the fill reads none of the call's rows).  ``long_rows``: the step over rows of
    the long size, which folds the blocks it closes past the first piece."""
    absent = FILL_ABSENT if fill else ()
    disk_key = (
        bool(fill),
        bool(log_gate),
        int(heads),
        tuple((name, str(buffers[name].dtype), len(buffers[name].shape)) for name in STEP_BUFFERS if name not in absent),
        bool(long_rows),
    )
    key = (*disk_key, int(device))
    if key not in step_cache:
        step_cache[key] = compile_cached(
            step_host,
            bool(fill),
            bool(log_gate),
            int(heads),
            bool(long_rows),
            *views(buffers, absent),
            *([cutlass.Int32(0)] * 5),
            cutlass.Float32(0.0),
            cutlass.Float32(0.0),
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_gdp_fill_f16" if fill else "frost_la_gdp_step_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
    return step_cache[key]


def run_step(compiled, buffers, *, fill, row_bytes, n_pool, word, max_tokens, scale, num_ctas, stream) -> None:
    absent = FILL_ABSENT if fill else ()
    cpp_launcher.launch(
        compiled,
        *(None if name in absent else buffers[name] for name in STEP_BUFFERS),
        int(row_bytes) // 16,
        int(n_pool),
        *word_halves(int(word)),
        int(max_tokens),
        float(scale),
        float("nan"),
        int(num_ctas),
        cuda.CUstream(int(stream)),
    )
