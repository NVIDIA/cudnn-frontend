# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared constants and helpers of the MSA attention forward: tile geometry, group location, softmax pieces."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from cudnn.frost.tile_dsl.pointwise import fmax_f32

_TILE = 128


_BOX = 64


_BOX_ELEMS = _TILE * _BOX


_GROUP = 16


_TOKENS = _TILE // _GROUP


# Groups of a window: the planner's unit, 16 groups = 128 tokens of one segment, anchored at the segment's first token.
_WINDOW_GROUPS = 16


_WINDOW_TOKENS = _TOKENS * _WINDOW_GROUPS


_THREADS = 192


_TMEM_COLS = 256


# mbarrier slots of an attention CTA: Q loaded, then two-stage rings of K loaded, V loaded, S ready (scores in TMEM),
# P ready (probabilities back in TMEM, one arrival per softmax warp) and O ready (P @ V accumulated).
_Q_READY, _K_READY, _V_READY, _S_READY, _P_READY, _O_READY = 0, 1, 3, 5, 7, 9


_BARRIERS = 11


_SOFTMAX_WARPS = 4


_LN_2 = 0.6931471805599453


@cute.jit
def _locate(window_idx, cu_q, cu_k, fragments, segments):
    """(first token, segment end, key base, first position, root segment, segment start) of window ``window_idx``; the
    root is the segment whose keys the window's segment reads (its document's first segment).

    Segment ``b``'s windows are numbered from ``cu_q[b] // 128 + b``, so ``total_q // 128 + segments`` indices cover
    every window without reading the offsets on the host; an index past its segment's last window gets a first token
    at or past the segment end.
    """
    left, right = Int32(0), segments
    while left + 1 < right:
        mid = left + (right - left) // 2
        if (cu_q + mid).load() // _WINDOW_TOKENS + mid <= window_idx:
            left = mid
        else:
            right = mid
    start = (cu_q + left).load()
    end = (cu_q + left + 1).load()
    root = (fragments + left).load()
    base = (cu_k + root).load()
    token = start + (window_idx - start // _WINDOW_TOKENS - left) * _WINDOW_TOKENS
    position = (cu_k + left + 1).load() - base - (end - token)
    return token, end, base, position, root, start


@cute.jit
def _descriptor(tile, leading: cutlass.Constexpr):
    return prims.Tcgen05SmemDesc.build(
        start_address=tile,
        leading_byte_offset=leading,
        stride_byte_offset=1024,
        base_offset=0,
        layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        leading_dim_mode=0,
    )


@dsl_user_op
def _pack_bf16(lo, hi, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [lo.ir_value(), hi.ir_value()],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _wait(barrier, phase):
    while not prims.mbarrier_try_wait_parity(barrier, phase):
        pass


def _max3(first, second, third):
    """``max(max(first, second), third)``: the dependent pair ptxas fuses into one ``FMNMX3``."""
    return fmax_f32(fmax_f32(first, second), third)


@cute.jit
def softmax_live_rows(score, visible, scale, origin, mass, width: cutlass.Constexpr = 64):
    packed = cutlass.Array(Int32, width // 2)
    factor = Float32(1.0)
    if cute.arch.vote_any_sync(visible > 0):
        raw = prims.tcgen05_ld("32x32b", score, num=width)
        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
        if visible > 0:
            neg_inf = Float32(float("-inf"))
            full = (visible >= width) & (scale > Float32(0.0))
            logits = cutlass.Array(Float32, width)
            if full:
                for key in cutlass.range_constexpr(width):
                    logits[key] = raw[key]
            else:
                for key in cutlass.range_constexpr(width):
                    logits[key] = Float32(cutlass.select_(key < visible, raw[key] * scale, neg_inf))
            peaks = cutlass.Array(Float32, 4)
            for part in cutlass.range_constexpr(4):
                peaks[part] = neg_inf
            for group in cutlass.range_constexpr(width // 8):
                for part in cutlass.range_constexpr(4):
                    offset = group * 8 + part
                    peaks[part] = _max3(peaks[part], logits[offset], logits[offset + 4])
            mul = Float32(cutlass.select_(full, scale, Float32(1.0)))
            peak = cute.arch.fmax(cute.arch.fmax(peaks[0], peaks[1]), cute.arch.fmax(peaks[2], peaks[3])) * mul
            if peak > origin + Float32(8.0):
                factor = cute.math.exp2(origin - peak, fastmath=True)
                origin = peak
            shift = -Float32(cutlass.select_(origin > neg_inf, origin, Float32(0.0)))
            sum_first, sum_second = Float32(0.0), Float32(0.0)
            sum_third, sum_fourth = Float32(0.0), Float32(0.0)
            for pack in cutlass.range_constexpr(width // 4):
                index = pack * 4
                first, second = cute.arch.fma_packed_f32x2(
                    (logits[index], logits[index + 1]),
                    (mul, mul),
                    (shift, shift),
                )
                third, fourth = cute.arch.fma_packed_f32x2(
                    (logits[index + 2], logits[index + 3]),
                    (mul, mul),
                    (shift, shift),
                )
                first = cute.math.exp2(first, fastmath=True)
                second = cute.math.exp2(second, fastmath=True)
                third = cute.math.exp2(third, fastmath=True)
                fourth = cute.math.exp2(fourth, fastmath=True)
                packed[pack * 2] = _pack_bf16(first, second)
                packed[pack * 2 + 1] = _pack_bf16(third, fourth)
                sum_first, sum_second = cute.arch.add_packed_f32x2((sum_first, sum_second), (first, second))
                sum_third, sum_fourth = cute.arch.add_packed_f32x2((sum_third, sum_fourth), (third, fourth))
            mass = mass * factor + ((sum_first + sum_second) + (sum_third + sum_fourth))
        else:
            for index in cutlass.range_constexpr(width // 2):
                packed[index] = Int32(0)
    else:
        for index in cutlass.range_constexpr(width // 2):
            packed[index] = Int32(0)
    prims.tcgen05_st("32x32b", score, packed.load(vector_size=width // 2))
    return origin, mass, factor
