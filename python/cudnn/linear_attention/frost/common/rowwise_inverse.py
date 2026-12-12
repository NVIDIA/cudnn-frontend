# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chunk factor ``T^-1 = (I + strict_lower(M))^-1`` by row-order forward substitution.

Rows go in groups of three (the rows of one token of a three-step product): group ``s`` = 0..21 is rows
``[max(0, 3s - p), min(64, 3s + 3 - p))``, ``p`` the chunk's index modulo 3 (a 64-token block is three 64-row chunks).
For a group starting at row ``r0``:

- ``P[i, j] = sum_k M[i, k] T^-1[k, j]`` over ``k < r0``, as ``mma.sync`` m16n8k16 with fp32 accumulation, the k16
  groups chained in order from +0; ``P = +0`` for ``j >= r0``.  A k16 group with no ``k < r0`` adds exact zeros and is
  skipped, and so is a 16-column block above the k16 group (``T^-1`` is +0 there).
- for the group's rows ``i`` in order: ``a = P[i, j]``, then ``a = fma.rn(M[i, m], T^-1[m, j], a)`` over the group's
  earlier rows ``m`` in order; ``T^-1[i, j] = round(0 - a)`` for ``j < i``, 1 on the diagonal, +0 above it.

A row's result depends on the rows in front of it and on ``p`` only, never on how many rows follow it in the chunk.

The kernel takes ``-M`` and writes ``T^-1`` into a second tile that starts as +0.  Every sum then carries the other
sign and its result is the entry itself (rounding is symmetric and a zero sum that starts from +0 is +0 under either
sign), and a row at ``k >= r0`` of the k16 group that holds ``r0`` multiplies as +0 without a mask on either operand.
``P`` is computed transposed, ``P^T = T^-1[:, j]^T M[group]^T`` (16 columns ``j`` by 8 rows per MMA; the group's rows
are the first 3 of the 8).  Two warps per tile, split by 16-column blocks (warp ``h`` owns blocks ``h`` and ``3 - h``, about
half of the entries and of the products each): a warp reads ``-M`` and its own columns of ``T^-1`` only, so the two
never wait for each other.  The code of a group is
specialised by the warp's half and by the count of k16 groups below ``r0``.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16, opaque_f32_zero, opaque_i32_zero
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b

GROUP_ROWS = 3
GROUPS = 22


@cute.jit
def fma_rn(a, b, c):
    return cute.arch.inline_ptx("fma.rn.f32 $0, $1, $2, $3;", write_only_types=[cutlass.Float32], read_only_args=[a, b, c])


@cute.jit
def load_entry(base, row, col, BT):
    return (base + row * BT + swizzle_xor_128b(row, col)).load().to(cutlass.Float32)


@cute.jit
def store_entry(base, row, col, BT, v, dt):
    (base + row * BT + swizzle_xor_128b(row, col)).store(v.to(dt))


def blocks_below(half: int, n_k16: int):
    """The warp's 16-column blocks that lie below the k16 group holding ``r0``: they take products."""
    return [p for p in sorted((half, 3 - half)) if p < n_k16]


def has_edge_block(half: int, n_k16: int, blocks: int) -> bool:
    """Whether the block that holds ``r0`` (or follows it) is this warp's."""
    return n_k16 in (half, 3 - half) and n_k16 < blocks


@cute.jit
def group_lower(m_base, r0, BT: cutlass.Constexpr[int]):
    """``-M[r0 + 1, r0]``, ``-M[r0 + 2, r0]``, ``-M[r0 + 2, r0 + 1]``."""
    ra = cutlass.min(r0 + 1, cutlass.Int32(BT - 1))
    rb = cutlass.min(r0 + 2, cutlass.Int32(BT - 1))
    return load_entry(m_base, ra, r0, BT), load_entry(m_base, rb, r0, BT), load_entry(m_base, rb, ra, BT)


@cute.jit
def solve_block(t_base, c, p: cutlass.Constexpr[int], r0, r1, lane_idx, lower, zero, BT: cutlass.Constexpr[int], dt):
    """The group's rows in the 16-column block ``p`` from its ``-P^T`` fragment ``c`` (``None``: +0).  Lane ``(jr, q4)``
    of the fragment holds rows ``2 q4`` and ``2 q4 + 1`` of column ``16p + jr`` (c0, c1) and of column + 8 (c2, c3); lanes
    ``q4`` = 0 and 2 finish rows ``r0`` and ``r0 + 1`` of the two columns, lanes 1 and 3 row ``r0 + 2`` from them."""
    m10, m20, m21 = lower
    q4 = lane_idx % 4
    j = cutlass.Int32(16 * p) + lane_idx // 4 + (cutlass.Int32(8) if q4 >= 2 else cutlass.Int32(0))
    one = cutlass.Float32(1.0)
    pa = zero
    pb = zero
    if cutlass.const_expr(c is not None):
        far_a = nvvm.shfl_sync(0xFFFFFFFF, c[2], lane_idx ^ 2, 31, kind=nvvm.Shfl.IDX)
        far_b = nvvm.shfl_sync(0xFFFFFFFF, c[3], lane_idx ^ 2, 31, kind=nvvm.Shfl.IDX)
        pa = far_a if q4 >= 2 else c[0]
        pb = far_b if q4 >= 2 else c[1]
    t0 = one if j == r0 else pa
    x0, _ = f16x2_to_f32(fp32_to_fp16(t0, t0, dtype=dt), dtype=dt)
    t1 = one if j == r0 + 1 else fma_rn(m10, x0, pb)
    w01 = fp32_to_fp16(t0, t1, dtype=dt)
    y0, y1 = f16x2_to_f32(cutlass.Int32(nvvm.shfl_sync(0xFFFFFFFF, w01, lane_idx ^ 1, 31, kind=nvvm.Shfl.IDX)), dtype=dt)
    t2 = one if j == r0 + 2 else fma_rn(m21, y1, fma_rn(m20, y0, pa))
    even = q4 % 2 == 0
    if even | (r0 + 2 < r1):
        store_entry(t_base, r0 if even else r0 + 2, j, BT, t0 if even else t2, dt)
    if even & (r0 + 1 < r1):
        store_entry(t_base, r0 + 1, j, BT, t1, dt)


@cute.jit
def solve_group(m_base, t_base, n_k16: cutlass.Constexpr[int], half: cutlass.Constexpr[int], r0, r1, lane_idx, zero, BT: cutlass.Constexpr[int], dt):
    """The group at ``r0`` for the warp of ``half``, ``n_k16`` k16 groups below ``r0``."""
    lrow = lane_idx % 16
    lcol = (lane_idx // 16) * 8
    below = blocks_below(half, n_k16)
    edge = has_edge_block(half, n_k16, BT // 16)
    if cutlass.const_expr(len(below) > 0):
        # B = -M[r0 + n, k]^T, n = 0..7; rows past the group feed outputs nobody reads.
        brow = (r0 + lane_idx % 8) & cutlass.Int32(BT - 1)
        b = []
        for gp in cutlass.range_constexpr((n_k16 + 1) // 2):
            b += list(nvvm.ldmatrix(m_base + brow * BT + swizzle_xor_128b(brow, 32 * gp + (lane_idx // 8) * 8), 4, nvvm.MMALayout.ROW))
        acc = [[zero, zero, zero, zero] for _ in below]
        for g in cutlass.range_constexpr(n_k16):
            krow = 16 * g + lrow
            for e in cutlass.range_constexpr(len(below)):
                if cutlass.const_expr(below[e] <= g):
                    # A = T^-1[k, 16p + j]^T
                    t = list(nvvm.ldmatrix(t_base + krow * BT + swizzle_xor_128b(krow, 16 * below[e] + lcol), 4, nvvm.MMALayout.COL))
                    c = acc[e]
                    acc[e] = list(mma_m16n8k16_f32(t[0], t[2], t[1], t[3], b[2 * g], b[2 * g + 1], c[0], c[1], c[2], c[3], dt))
        lower = group_lower(m_base, r0, BT)
        for e in cutlass.range_constexpr(len(below)):
            solve_block(t_base, acc[e], below[e], r0, r1, lane_idx, lower, zero, BT, dt)
        if cutlass.const_expr(edge):
            # block n_k16 holds rows of this group from r0 = 16 n_k16 - 2 on
            if r0 + cutlass.Int32(2) >= cutlass.Int32(16 * n_k16):
                solve_block(t_base, None, n_k16, r0, r1, lane_idx, lower, zero, BT, dt)
    elif cutlass.const_expr(edge):
        if cutlass.const_expr(n_k16 == 0):
            solve_block(t_base, None, n_k16, r0, r1, lane_idx, group_lower(m_base, r0, BT), zero, BT, dt)
        else:
            if r0 + cutlass.Int32(2) >= cutlass.Int32(16 * n_k16):
                solve_block(t_base, None, n_k16, r0, r1, lane_idx, group_lower(m_base, r0, BT), zero, BT, dt)


@cute.jit
def solve_tiers(m_base, t_base, n_k16: cutlass.Constexpr[int], half: cutlass.Constexpr[int], r0, r1, lane_idx, zero, BT: cutlass.Constexpr[int], dt):
    if cutlass.const_expr(16 * n_k16 >= BT):
        solve_group(m_base, t_base, n_k16, half, r0, r1, lane_idx, zero, BT, dt)
    else:
        if r0 <= cutlass.Int32(16 * n_k16):
            solve_group(m_base, t_base, n_k16, half, r0, r1, lane_idx, zero, BT, dt)
        else:
            solve_tiers(m_base, t_base, n_k16 + 1, half, r0, r1, lane_idx, zero, BT, dt)


@cute.jit
def rowwise_inverse_64x64(cfg, m_base, t_base, lane_idx, phase, half, held=None):
    """``T^-1`` of ``M`` into the swizzled 64 x 64 16-bit tile at ``t_base`` from the tile at ``m_base`` that holds
    ``-M``, for the chunk index ``phase`` modulo 3.  Called by both warps of the tile (``half`` 0 / 1) once ``-M`` is
    whole.  ``held``: the chunk's row count; the groups from that row on stay +0."""
    BT = cfg.b_t
    dt = cfg.io_dtype
    zero = opaque_f32_zero()
    blank = opaque_i32_zero()
    for pp in cutlass.range_constexpr(2):
        col = 16 * (half if cutlass.const_expr(pp == 0) else 3 - half) + (lane_idx // 16) * 8
        for rb in cutlass.range_constexpr(BT // 16):
            row = 16 * rb + lane_idx % 16
            nvvm.stmatrix(t_base + row * BT + swizzle_xor_128b(row, col), [blank, blank, blank, blank], nvvm.MMALayout.ROW)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    for s in cutlass.range(GROUPS, unroll=1):
        r0 = cutlass.max(cutlass.Int32(GROUP_ROWS) * s - phase, cutlass.Int32(0))
        r1 = cutlass.min(cutlass.Int32(GROUP_ROWS) * s + cutlass.Int32(GROUP_ROWS) - phase, cutlass.Int32(BT))
        if cutlass.const_expr(held is None):
            if half == 0:
                solve_tiers(m_base, t_base, 0, 0, r0, r1, lane_idx, zero, BT, dt)
            else:
                solve_tiers(m_base, t_base, 0, 1, r0, r1, lane_idx, zero, BT, dt)
        else:
            if r0 < held:
                if half == 0:
                    solve_tiers(m_base, t_base, 0, 0, r0, r1, lane_idx, zero, BT, dt)
                else:
                    solve_tiers(m_base, t_base, 0, 1, r0, r1, lane_idx, zero, BT, dt)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
