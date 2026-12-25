# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Shared tile, reduction, and softmax helpers for the SM90 prefill kernels.

The kernel modules (``f16_three_wg/kernel.py``, ``d64_f16_one_wg/kernel.py``,
``d128_f16_multi_q/kernel.py``) own launch state and scheduling; these helpers are
stateless. The MMA helpers take the tile geometry (C slots, k16 steps, slab
rows) as keywords whose defaults are the D512 kernel's. For local thread
``tid``, C slot ``i`` uses row
``16*(tid//32) + (tid%32)//4 + 8*((i//2)%2)`` and column
``2*(tid%4) + i%2 + 8*(i//4)``. Helpers keep their units, fragment order, and
caller-owned synchronization at the boundary where those details matter.
"""

import math
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims
from cutlass._mlir.dialects import llvm

from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.wgmma import wgmma_m64nNk16_f32, wgmma_m64nNk32_f8_f32, wgmma_smem_desc
from cudnn.sdpa.fwd.config_sm90 import SCALE_POSITIVE, SCALE_ZERO

# The SCHED_LPT_L2 budget, which the SM90 templates import from here: single-sourced in config_sm90, whose D128 planner
# reads it; api_dsl and heuristics keep their own copies.
from cudnn.sdpa.fwd.config_sm90 import SCHED_L2_BUDGET_BYTES  # noqa: E402,F401

# FP64 FLT_MAX used by the positive-scale overflow guards.
FLT_MAX_F64 = 3.4028234663852886e38
# Python-double conversion factors for natural and base-2 logarithms.
LOG2_E = math.log2(math.e)
LN2 = math.log(2.0)


class RolePipelineStates(NamedTuple):
    """The TMA, P-ring, and alpha states carried by one compute role."""

    # Destructure and rebuild these fields in dynamic loops: the DSL tracks
    # loop-carried values by local name, not by attribute writes.

    tma: object
    p: object
    alpha: object


@cute.jit
def wgmma_descriptor(region, mn_major: cutlass.Constexpr = False, slab_rows: cutlass.Constexpr = 64):
    """Build a descriptor for a region of 64-column SW128 slabs.

    K-major Q/K/P use LBO=16 B and ignore ``slab_rows``. MN-major V uses
    LBO = ``slab_rows`` x 128 B, the distance between its 64-column slabs; the
    default 64 rows (8192 B) is the D512 kernel's V tile. Both use SBO=1024 B.
    Hot-loop offsets are 16-byte start-field units and must not carry into
    another descriptor field.
    """
    leading = slab_rows * 128 if cutlass.const_expr(mn_major) else 16
    return wgmma_smem_desc(region, leading_byte_offset=leading, stride_byte_offset=1024)


@cute.jit
def owned_row(tid, row_half: cutlass.Constexpr):
    """Return the m64 C/RS row owned by ``tid`` in row half 0 or 1."""
    return 16 * (tid // cute.arch.WARP_SIZE) + (tid % cute.arch.WARP_SIZE) // 4 + 8 * row_half


@cute.jit
def mma_qk(
    mma_params,
    scores,
    *,
    ab_dtype: cutlass.Constexpr,
    head_tile: cutlass.Constexpr = 512,
    c_slots: cutlass.Constexpr = 32,
    k_steps: cutlass.Constexpr = 0,
    q_slab_rows: cutlass.Constexpr = 64,
    k_slab_rows: cutlass.Constexpr = 64,
    wg_wait: cutlass.Constexpr = 0,
):
    """Compute one 64-row QK tile of ``2 * c_slots`` keys with K-major k16 SS steps over the native contraction.

    ``mma_params`` supplies 16-byte-unit Q/K descriptors over 64-column SW128
    slabs of ``q_slab_rows`` / ``k_slab_rows`` rows. The geometry defaults are
    the D512 template's (64 keys, 64-row Q and K slabs, ``head_tile // 16`` k16
    steps over its native head width); another tile shape passes its own
    ``k_steps`` (non-zero) and slab rows. ``wg_wait=0`` (the default) waits for the
    group, so C is complete when it is stored in ``scores``. ``wg_wait=-1``
    returns right after the commit: ``scores`` then holds registers the
    hardware is still writing, and the caller must run
    ``wgmma_wait_group_sync_aligned`` before anything reads them.
    """
    if cutlass.const_expr(wg_wait not in (-1, 0)):
        raise ValueError(f"mma_qk: wg_wait is 0 (complete C) or -1 (issue only), got {wg_wait}")
    if cutlass.const_expr(q_slab_rows < 64 or k_slab_rows < 2 * c_slots):
        raise ValueError(f"mma_qk: the 64 Q rows and {2 * c_slots} K rows must each fit one slab, got {q_slab_rows} and {k_slab_rows} slab rows")
    q_desc, k_desc = mma_params.q_desc, mma_params.k_desc
    c = cutlass.Vector.from_elements((cutlass.Float32(0.0),) * c_slots, cutlass.Float32)
    # One group keeps the k steps in flight; wg_wait=0 completes C before the store.
    prims.wgmma_fence_aligned()
    for k in cutlass.range_constexpr(head_tile // 16 if k_steps == 0 else k_steps):
        # A k16 step is 32 B (2 units) inside a 64-column slab; every fourth step enters the next slab (rows x 8 units).
        q_offset = (k // 4) * (q_slab_rows * 8) + (k % 4) * 2
        k_offset = (k // 4) * (k_slab_rows * 8) + (k % 4) * 2
        if cutlass.const_expr(ab_dtype.width == 8):
            # FP8: a k32 step is the same 32 bytes, so the offsets above hold with 128 columns per slab.
            c = wgmma_m64nNk32_f8_f32(c, q_desc + q_offset, k_desc + k_offset, ab_dtype, ab_dtype, accumulate=k != 0)
        else:
            c = wgmma_m64nNk16_f32(c, q_desc + q_offset, k_desc + k_offset, ab_dtype, accumulate=k != 0)
    prims.wgmma_commit_group_sync_aligned()
    if cutlass.const_expr(wg_wait == 0):
        prims.wgmma_wait_group_sync_aligned(0)
    scores.store(c)


@cute.jit
def mma_pv(
    mma_params,
    p,
    is_first_kv_tile: cutlass.Constexpr,
    *,
    ab_dtype: cutlass.Constexpr,
    k_steps: cutlass.Constexpr = 4,
    wg_wait: cutlass.Constexpr = 0,
    v_slab_units: cutlass.Constexpr = 0,
):
    """Accumulate P V into the native-width O fragment with ``k_steps`` k16 PV steps (16 keys each).

    ``p`` is ``4 * k_steps`` RS words or a K-major P descriptor (SS, at most
    four steps: one 64-key slab). The default four steps are the D512
    kernel's 64-key tile. ``wg_wait`` is as in :func:`mma_qk`: the default 0
    completes C before the output store; -1 leaves O in flight. ``v_slab_units`` (FP8 only): the descriptor distance
    between V^T's 128-key SW128 slabs, which a tile past 128 keys crosses every four k32 steps.
    """
    if cutlass.const_expr(wg_wait not in (-1, 0)):
        raise ValueError(f"mma_pv: wg_wait is 0 (complete C) or -1 (issue only), got {wg_wait}")
    if cutlass.const_expr(isinstance(p, cutlass.Vector) and p.shape[0] != 4 * k_steps):  # FP8: k32 steps
        raise ValueError(f"mma_pv: RS P needs four words per k16 step, got {p.shape[0]} words for {k_steps} steps")
    if cutlass.const_expr(not isinstance(p, cutlass.Vector) and k_steps > 4):
        raise ValueError(f"mma_pv: an SS P descriptor advances inside one 64-key slab, so at most 4 k16 steps, got {k_steps}")
    output, v_desc = mma_params.o_regs, mma_params.v_desc
    c = output.load(0, output.shape[0])
    prims.wgmma_fence_aligned()
    for k in cutlass.range_constexpr(k_steps):
        a = p[4 * k : 4 * k + 4] if cutlass.const_expr(isinstance(p, cutlass.Vector)) else p + 2 * k
        if cutlass.const_expr(ab_dtype.width == 8):
            # FP8: V^T is K-major (keys contiguous), so a k32 step moves 32 bytes along its 128-key rows; P is E4M3.
            c = wgmma_m64nNk32_f8_f32(
                c, a, v_desc + (k // 4) * v_slab_units + 2 * (k % 4), cutlass.Float8E4M3FN, ab_dtype, accumulate=not is_first_kv_tile or k != 0
            )
        else:
            c = wgmma_m64nNk16_f32(c, a, v_desc + 128 * k, ab_dtype, transpose_b=True, accumulate=not is_first_kv_tile or k != 0)
    prims.wgmma_commit_group_sync_aligned()
    if cutlass.const_expr(wg_wait == 0):
        prims.wgmma_wait_group_sync_aligned(0)
    output.store(c)


@cute.jit
def score_prefix_mask(bound, column_base, inclusive: cutlass.Constexpr = False):
    """Bitmap for this lane's 16 scores below a column bound (optionally inclusive)."""
    # Interleaved columns are base + [0,1,8,9,...,56,57]; clamp to 0..16 bits.
    offset = 1 if cutlass.const_expr(inclusive) else 0
    relative = cute.math.max(bound, column_base - offset) - column_base
    limit = cutlass.Uint32(cute.math.min(relative, 64 - offset) + offset)
    count = (limit >> 3) * 2 + cute.math.min(limit & 7, cutlass.Uint32(2))
    return (cutlass.Uint32(1) << count) - cutlass.Uint32(1)


@cute.jit
def quad_reduce(value: cutlass.Float32, op: cutlass.Constexpr):
    """Reduce each lane's complementary columns across its four-lane quad."""
    assert op in ("max", "min", "sum")
    # Extrema use offsets 2,1; sum keeps SM90's FP32 tree at offsets 1,2.
    for step in cutlass.range_constexpr(2):
        delta = (1 << step) if cutlass.const_expr(op == "sum") else (2 >> step)
        peer = prims.shfl_sync(thread_mask=0xFFFFFFFF, val=value, offset=delta, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY)
        if cutlass.const_expr(op == "max"):
            value = cute.arch.fmax(value, peer)
        elif cutlass.const_expr(op == "min"):
            value = cute.arch.fmin(value, peer)
        else:
            value = value + peer
    return value


@cute.jit
def rescale_output(output, factors: cutlass.Vector):
    """Scale completed O by the factors for row halves 0 and 1."""
    # C slots repeat [row0, row0, row1, row1].
    scale = cutlass.Vector.from_elements((factors[0], factors[0], factors[1], factors[1]) * (output.shape[0] // 4), cutlass.Float32)
    output.store(output.load(0, output.shape[0]) * scale)


@cute.jit
def store_fragment(words: cutlass.Vector, region: cutlass.Array, tid, column0: cutlass.Constexpr = 0, slab_elems: cutlass.Constexpr = 4096):
    """Store one m64 fragment to SW128 slabs with ``stmatrix.x4``, from tile column ``column0`` (a multiple of 16).

    All 128 lanes participate; four packed words per lane cover one 16x16 warp
    tile. Slab ``c`` (head columns 64c .. 64c+63) starts ``slab_elems`` after slab
    ``c - 1``: 4096 for slabs of 64 rows, more when the rows sit inside taller slabs.
    The caller owns conversion, readiness, and proxy publication.
    """
    for block in cutlass.range_constexpr(words.shape[0] // 4):
        lane = tid % cute.arch.WARP_SIZE
        row = 16 * (tid // cute.arch.WARP_SIZE) + lane % 8 + 8 * ((lane // 8) % 2)
        column = column0 + 16 * block + 8 * (lane // 16)
        offset = (column // 64) * slab_elems + row * 64 + swizzle_xor_128b(row, column % 64)
        prims.stmatrix(region.data_ptr() + offset, words[4 * block : 4 * block + 4], prims.MMALayout.ROW)


@cute.jit
def zero_v_tail_rows(region: cutlass.Array, row_lo, tid, dtype: cutlass.Constexpr, columns: cutlass.Constexpr = 256):
    """Zero rows ``[row_lo, 64)`` of one 64-row V half before PV reads it.

    ``region`` contains ``columns // 64`` SW128 slabs (4096 elements each, row ``r`` at
    ``64 * r``). SW128 permutes 16-byte chunks only within a 128-byte row, so whole rows
    are cleared without the swizzle. All 128 lanes cover only the owned half.
    The caller owns the async-proxy fence and the warpgroup barrier before WGMMA.
    """
    zero = cutlass.Vector.from_elements(tuple(dtype(0.0) for _ in range(8)), dtype)
    for step in cutlass.range_constexpr(columns // 16):
        index = step * cute.arch.THREADS_PER_WARPGROUP + tid
        row = (index // 8) % 64
        if row >= row_lo:
            (region.data_ptr() + (index // 512) * 4096 + row * 64 + (index % 8) * 8).store(zero, alignment=16)


@cute.jit
def normalize_row(anchor, scale, scale_log2, total, scale_mode: cutlass.Constexpr):
    """Return inverse row sum and LSE without sink mass; empty rows return ``(0, -inf)``.

    Positive scale keeps the FP32 product when safe and widens the fallback.
    """
    inv, value = cutlass.Float32(0.0), cutlass.Float32(-cutlass.Float32.inf)
    if total > cutlass.Float32(0.0):
        inv = cute.math.rcp(total, approx=True, ftz=True)
        narrow = cutlass.Boolean(False)
        if cutlass.const_expr(scale_mode == SCALE_POSITIVE):
            product = cutlass.Float64(anchor) * cutlass.Float64(scale_log2)
            narrow = (cute.math.abs(product) <= cutlass.Float64(FLT_MAX_F64)) & (cutlass.Float64(scale_log2) <= cutlass.Float64(FLT_MAX_F64))
        if cutlass.const_expr(scale_mode == SCALE_ZERO):
            value = cute.math.log2(total, fastmath=True) * cutlass.Float32(LN2)
        elif narrow:
            value = (anchor * scale_log2 + cute.math.log2(total, fastmath=True)) * cutlass.Float32(LN2)
        else:
            value = cutlass.Float32(
                cutlass.Float64(anchor) * cutlass.Float64(scale) + cutlass.Float64(cute.math.log2(total, fastmath=True)) * cutlass.Float64(LN2)
            )
    return inv, value


@cute.jit
def score_row(anchor, scale, total, scale_mode: cutlass.Constexpr):
    """Return the natural-unit ``(score_max, score_sum_exp)`` of a row; a keyless row returns ``(-inf, 0)``.

    ``anchor`` is the exact raw-score extremum and ``total`` the row's sum of ``exp(scale * (s - anchor))``, so
    ``Stats == score_max + ln(score_sum_exp)``. A zero scale scores every key 0.
    """
    smax, ssum = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    if total > cutlass.Float32(0.0):
        ssum = total
        smax = cutlass.Float32(0.0) if cutlass.const_expr(scale_mode == SCALE_ZERO) else cutlass.Float32(cutlass.Float64(anchor) * cutlass.Float64(scale))
    return smax, ssum


@cute.jit
def normalize_sink_row(anchor, scale, total, row_sink, scale_mode: cutlass.Constexpr):
    """Return inverse mass and LSE after adding a natural-log sink logit.

    Empty rows keep inverse mass zero and return the sink value.
    """
    inv, value = cutlass.Float32(0.0), row_sink
    if total > cutlass.Float32(0.0):
        peak = cutlass.Float64(0.0) if cutlass.const_expr(scale_mode == SCALE_ZERO) else cutlass.Float64(anchor) * cutlass.Float64(scale)
        logit = cutlass.Float64(row_sink)
        top, shrink, extra = peak, cutlass.Float32(1.0), cutlass.Float32(1.0)
        if peak >= logit:
            exponent = cutlass.Float32((logit - peak) * cutlass.Float64(LOG2_E))
            extra = cute.math.exp2(cute.arch.fmax(exponent, cutlass.Float32(-1024.0)), fastmath=True)
        else:
            exponent = cutlass.Float32((peak - logit) * cutlass.Float64(LOG2_E))
            shrink = cute.math.exp2(cute.arch.fmax(exponent, cutlass.Float32(-1024.0)), fastmath=True)
            top = logit
        mass = total * shrink + extra
        inv = shrink * cute.math.rcp(mass, approx=True, ftz=True)
        value = cutlass.Float32(top + cutlass.Float64(cute.math.log2(mass, fastmath=True)) * cutlass.Float64(LN2))
    return inv, value


# FP8 P V: the P words of a k32 step pack C slots in the order ``fp8_p_words`` gives, which reads keys
# ``16 * m + 2 * (t % 4) + {0, 1, 8, 9}`` into A columns ``16 * m + 4 * (t % 4) + {0, 1, 2, 3}``. V^T stores each
# 16-key block in that same order, so P V needs no register shuffle.
def fp8_key_of_column(j: int) -> int:
    """The key that FP8 A / V^T column ``j`` holds inside its 16-key block (host model of the permutation)."""
    block, t, i = j // 16, (j % 16) // 4, j % 4
    return 16 * block + 2 * t + (i % 2) + 8 * (i // 2)


def fp8_p_word_slots(k_steps: int):
    """C slot indices of each FP8 RS A word, four per word, word ``4 * c + 2 * h + r`` of k32 step ``c``."""
    words = []
    for c in range(k_steps):
        for h in range(2):
            for r in range(2):
                m = 2 * c + h
                words.append(tuple(4 * kf + 2 * r + j for kf in (2 * m, 2 * m + 1) for j in range(2)))
    return words


@cute.jit
def fp8_transpose_lane(d0, lane, src_slab_bytes: cutlass.Constexpr[int] = 0):
    """Per-lane, tile-invariant part of :func:`transpose_fp8_unit_at` for the 32-column block at ``d0`` (a multiple of
    32, warp-uniform): ``(src_offset, dst_row_offset, dst_row_mod8, sel_even, sel_odd)``. Hoist it out of the tile loop;
    each unit then costs one add for its source and one xor for its destination chunk. The source V tile holds 128
    head columns per SW128 slab, ``src_slab_bytes`` apart (a head past 128 columns)."""
    m, i = lane // 8, lane % 8
    # Source key key0 + i + 8 (m % 2): key0 is a multiple of 16, so the key's SW128 phase is i.
    src_offset = (d0 // 128) * src_slab_bytes + (i + 8 * (m % 2)) * 128 + (((((d0 % 128) // 16) + (m // 2)) ^ i) * 16)
    row = d0 + 16 * (m // 2) + 2 * i + ((m % 2) ^ (i // 4))
    # The data a lane stores goes to row lane // 4 of each matrix (the address rows above are lane % 8).
    swap = lane // 16
    return (
        cutlass.Int32(src_offset),
        cutlass.Int32(row * 128),
        cutlass.Int32(row % 8),
        cutlass.Int32(0x6420) + swap * 0x1111,
        cutlass.Int32(0x7531) - swap * 0x1111,
    )


@cute.jit
def transpose_fp8_unit_at(
    src_base: cutlass.Int32, dst_base: cutlass.Int32, key0: cutlass.Constexpr[int], lane_part, dst_slab_bytes: cutlass.Constexpr[int] = 16384
):
    """Transpose one 16-key x 32-column block of an FP8 V tile into V^T, one warp, keys in the P V order.

    ``src_base`` addresses a SW128 slab of 128-byte V rows (one key per row); ``dst_base`` the SW128 slabs of 128-key V^T
    rows (one head column per row), ``dst_slab_bytes`` apart. ``key0`` (a multiple of 16) is the block's first key; ``lane_part`` is
    :func:`fp8_transpose_lane` of its column block. ``ldmatrix.trans`` gives each lane two keys of a 16-bit column
    pair, ``prmt`` splits the pair by column and joins keys k, k + 8 so a word holds keys ``2t + {0, 1, 8, 9}``
    (``fp8_key_of_column``), and ``stmatrix`` writes them. A lane in the upper half of a matrix's eight rows swaps
    its two selectors, so each stmatrix matrix covers eight distinct rows mod 8: no bank conflict.
    """
    src_offset, dst_row_offset, dst_row_mod8, sel_even, sel_odd = lane_part
    src = src_base + src_offset + key0 * 128
    dst = dst_base + (key0 // 128) * dst_slab_bytes + dst_row_offset + ((((key0 % 128) // 16) ^ dst_row_mod8) * 16)
    llvm.inline_asm(
        None,
        [cutlass.Int32(v).ir_value() for v in (src, dst, sel_even, sel_odd)],
        "{ .reg .b32 r0, r1, r2, r3, s0, s1, s2, s3;\n"
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {r0, r1, r2, r3}, [$0];\n"
        "prmt.b32 s0, r0, r1, $2; prmt.b32 s1, r0, r1, $3; prmt.b32 s2, r2, r3, $2; prmt.b32 s3, r2, r3, $3;\n"
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$1], {s0, s1, s2, s3}; }",
        "r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def transpose_fp8_unit(src_base: cutlass.Int32, dst_base: cutlass.Int32, key0: cutlass.Constexpr[int], d0, lane):
    """:func:`transpose_fp8_unit_at` with its lane part computed in place."""
    transpose_fp8_unit_at(src_base, dst_base, key0, fp8_transpose_lane(d0, lane))
