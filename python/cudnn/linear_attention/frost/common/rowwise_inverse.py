# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chunk factor ``T^-1 = (I + strict_lower(M))^-1`` by row-order forward substitution.

Rows go in groups of three (the rows of one token of a three-step product): group ``s`` = 0..21 is rows
``[max(0, 3s - p), min(64, 3s + 3 - p))``, ``p`` the chunk's index modulo 3 (a 64-token block is three 64-row chunks).
For a group starting at row ``r0``:

- ``P[i, j] = sum_k M[i, k] T^-1[k, j]`` over ``k < r0``, as ``mma.sync`` m16n8k16 with fp32 accumulation, the k16
  groups chained in order from +0 with every operand at ``k >= r0`` set to +0; ``P = +0`` for ``j >= r0``.  A k16
  group with no ``k < r0`` adds exact zeros and is skipped, and so is a 16-column block above the k16 group (``T^-1``
  is +0 there).
- for the group's rows ``i`` in order: ``a = P[i, j]``, then ``a = fma.rn(M[i, m], T^-1[m, j], a)`` over the group's
  earlier rows ``m`` in order; ``T^-1[i, j] = round(0 - a)`` for ``j < i``, 1 on the diagonal, +0 above it.

A row's result depends on the rows in front of it and on ``p`` only, never on how many rows follow it in the chunk.

``P`` is computed transposed, ``P^T = T^-1[:, j]^T M[group]^T`` (16 columns ``j`` by 8 rows per MMA; the group's rows
are the first 3 of the 8).  Two warps per tile, split by 16-column blocks (warp ``h`` owns blocks ``h`` and ``h + 2``).
They share the rows of ``M``, so each group's loads finish on a named barrier before either warp overwrites the
group's rows.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16, opaque_f32_zero
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b

GROUP_ROWS = 3
GROUPS = 22


@cute.jit
def keep_below(word, k, r0):
    lo = cutlass.Int32(0x0000FFFF) if k < r0 else cutlass.Int32(0)
    hi = cutlass.Int32(-65536) if k + 1 < r0 else cutlass.Int32(0)
    return word & (lo | hi)


@cute.jit
def finish_entry(a, j, i, zero):
    one = cutlass.Float32(1.0)
    return (zero - a) if j < i else (one if j == i else cutlass.Float32(0.0))


@cute.jit
def fma_rn(a, b, c):
    return cute.arch.inline_ptx("fma.rn.f32 $0, $1, $2, $3;", write_only_types=[cutlass.Float32], read_only_args=[a, b, c])


@cute.jit
def load_entry(base, row, col, BT):
    return (base + row * BT + swizzle_xor_128b(row, col)).load().to(cutlass.Float32)


@cute.jit
def store_entry(base, row, col, BT, v, dt):
    (base + row * BT + swizzle_xor_128b(row, col)).store(v.to(dt))


@cute.jit
def store_upper(cfg, base, lane_idx, half):
    """+0 above the diagonal and 1 on it, in this warp's column blocks."""
    BT = cfg.b_t
    dt = cfg.io_dtype
    for pp in cutlass.range_constexpr(2):
        p = half + 2 * pp
        for rb in cutlass.range_constexpr(4):
            if cutlass.Int32(rb) <= p:
                row = 16 * rb + lane_idx % 16
                c0 = 16 * p + (lane_idx // 16) * 8
                for e in cutlass.range_constexpr(8):
                    col = c0 + e
                    if col >= row:
                        v = cutlass.Float32(1.0) if col == row else cutlass.Float32(0.0)
                        store_entry(base, row, col, BT, v, dt)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def rowwise_inverse_64x64(cfg, base, lane_idx, phase, half, active, bar_id, bar_threads):
    """``base`` (the swizzled 64 x 64 16-bit tile holding ``M``) becomes ``T^-1`` in place.

    Called by both warps of the tile (``half`` 0 / 1) and by every other thread of the named barrier ``bar_id``
    (``active`` False: barrier arrivals only)."""
    BT = cfg.b_t
    dt = cfg.io_dtype
    zero = opaque_f32_zero()
    q4 = lane_idx % 4
    cp = q4 * 2
    jr = lane_idx // 4
    lrow = lane_idx % 16
    lcol = (lane_idx // 16) * 8
    acc = cutlass.Array(cutlass.Float32, 8, alignment=16, space=cutlass.AddressSpace.rmem)
    if active:
        store_upper(cfg, base, lane_idx, half)
    for s in cutlass.range(GROUPS, unroll=1):
        r0 = cutlass.max(cutlass.Int32(GROUP_ROWS) * s - phase, cutlass.Int32(0))
        r1 = cutlass.min(cutlass.Int32(GROUP_ROWS) * s + cutlass.Int32(GROUP_ROWS) - phase, cutlass.Int32(BT))
        m10 = cutlass.Float32(0.0)
        m20 = cutlass.Float32(0.0)
        m21 = cutlass.Float32(0.0)
        if active:
            for i in cutlass.range_constexpr(8):
                acc[i] = zero
            # B = M[r0 + n, k]^T, n = 0..7; rows past the group feed outputs nobody reads.
            brow = (r0 + lane_idx % 8) & cutlass.Int32(BT - 1)
            for gp in cutlass.range_constexpr(2):
                if cutlass.Int32(32 * gp) < r0:
                    b = list(nvvm.ldmatrix(base + brow * BT + swizzle_xor_128b(brow, 32 * gp + (lane_idx // 8) * 8), 4, nvvm.MMALayout.ROW))
                    for gg in cutlass.range_constexpr(2):
                        g = 2 * gp + gg
                        if cutlass.Int32(16 * g) < r0:
                            ka = cutlass.Int32(16 * g) + cp
                            b0 = keep_below(b[2 * gg], ka, r0)
                            b1 = keep_below(b[2 * gg + 1], ka + 8, r0)
                            krow = 16 * g + lrow
                            for pp in cutlass.range_constexpr(2):
                                p = half + 2 * pp
                                if (cutlass.Int32(16) * p < r0) & (p <= cutlass.Int32(g)):
                                    # A = T^-1[k, 16p + j]^T
                                    t = list(nvvm.ldmatrix(base + krow * BT + swizzle_xor_128b(krow, 16 * p + lcol), 4, nvvm.MMALayout.COL))
                                    a0 = keep_below(t[0], ka, r0)
                                    a1 = keep_below(t[2], ka, r0)
                                    a2 = keep_below(t[1], ka + 8, r0)
                                    a3 = keep_below(t[3], ka + 8, r0)
                                    o = 4 * pp
                                    c0, c1, c2, c3 = mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, acc[o], acc[o + 1], acc[o + 2], acc[o + 3], dt)
                                    acc[o] = c0
                                    acc[o + 1] = c1
                                    acc[o + 2] = c2
                                    acc[o + 3] = c3
            ra = cutlass.min(r0 + 1, cutlass.Int32(BT - 1))
            rb2 = cutlass.min(r0 + 2, cutlass.Int32(BT - 1))
            m10 = load_entry(base, ra, r0, BT)
            m20 = load_entry(base, rb2, r0, BT)
            m21 = load_entry(base, rb2, ra, BT)
        nvvm.barrier_cta_sync_aligned(bar_id, thread_count=bar_threads)
        if active:
            # Lane (jr, q4) holds P^T[j, rows 2 q4, 2 q4 + 1] for j = 16p + jr (c0, c1) and + 8 (c2, c3); q4 = 0 finishes
            # rows r0 and r0 + 1, q4 = 1 finishes row r0 + 2 from them.
            for pp in cutlass.range_constexpr(2):
                p = half + 2 * pp
                if cutlass.Int32(16) * p <= r0 + cutlass.Int32(2):
                    for jj in cutlass.range_constexpr(2):
                        o = 4 * pp + 2 * jj
                        j = cutlass.Int32(16) * p + cutlass.Int32(8 * jj) + jr
                        pa = acc[o] if j < r0 else zero
                        pb = acc[o + 1] if j < r0 else zero
                        t0 = finish_entry(pa, j, r0, zero)
                        w0 = fp32_to_fp16(t0, t0, dtype=dt)
                        x0, _ = f16x2_to_f32(w0, dtype=dt)
                        t1 = finish_entry(fma_rn(m10, x0, pb), j, r0 + 1, zero)
                        w01 = fp32_to_fp16(t0, t1, dtype=dt)
                        v = cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, w01, lane_idx ^ 1, 31, kind=nvvm.Shfl.IDX))
                        y0, y1 = f16x2_to_f32(v, dtype=dt)
                        t2 = finish_entry(fma_rn(m21, y1, fma_rn(m20, y0, pa)), j, r0 + 2, zero)
                        w2 = fp32_to_fp16(t2, t2, dtype=dt)
                        x2, _ = f16x2_to_f32(w2, dtype=dt)
                        x0s, x1s = f16x2_to_f32(w01, dtype=dt)
                        if q4 == 0:
                            store_entry(base, r0, j, BT, x0s, dt)
                            if r0 + 1 < r1:
                                store_entry(base, r0 + 1, j, BT, x1s, dt)
                        if q4 == 1:  # noqa: SIM102
                            if r0 + 2 < r1:
                                store_entry(base, r0 + 2, j, BT, x2, dt)
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)
