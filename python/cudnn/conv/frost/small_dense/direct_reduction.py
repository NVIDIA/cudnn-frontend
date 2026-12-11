# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Warp-group reduction for tiny projections and small-spatial convolutions."""

import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as p
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda


@cute.kernel
def direct_reduce(
    X: cute.Tensor,
    W: cute.Tensor,
    B: cute.Tensor,
    SIDE: cute.Tensor,
    Y: cute.Tensor,
    N: cutlass.Constexpr[int],
    HI: cutlass.Constexpr[int],
    WI: cutlass.Constexpr[int],
    CI: cutlass.Constexpr[int],
    CO: cutlass.Constexpr[int],
    HO: cutlass.Constexpr[int],
    WO: cutlass.Constexpr[int],
    R: cutlass.Constexpr[int],
    S: cutlass.Constexpr[int],
    SH: cutlass.Constexpr[int],
    SW: cutlass.Constexpr[int],
    PH: cutlass.Constexpr[int],
    PW: cutlass.Constexpr[int],
    BIAS: cutlass.Constexpr[bool],
    SIDE_SCALE: cutlass.Constexpr[int],
    RELU: cutlass.Constexpr[bool],
    LANES: cutlass.Constexpr[int],
    THREADS: cutlass.Constexpr[int],
    UNROLL: cutlass.Constexpr[bool],
):
    tid = cute.arch.thread_idx()[0]
    bid = cute.arch.block_idx()[0]
    lane = tid % LANES
    out = bid * (THREADS // LANES) + tid // LANES
    oc = out % CO
    m = out // CO
    n = m // (HO * WO)
    oh = m // WO % HO
    ow = m % WO
    xp, wp, bp, sp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), B.iterator.raw_ptr(), SIDE.iterator.raw_ptr(), Y.iterator.raw_ptr()
    acc0, acc1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
    for it in cutlass.range((R * S * CI + 2 * LANES - 1) // (2 * LANES), unroll_full=UNROLL):
        k = it * (2 * LANES) + lane * 2
        kh = k // (S * CI)
        kw = k // CI % S
        c = k % CI
        ih = oh * SH + kh - PH
        iw = ow * SW + kw - PW
        ab, wb = cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(CI % 2 == 0):
            if (n < N) & (kh < R) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI):
                ab = p.load_ext(xp + ((n * HI + ih) * WI + iw) * CI + c, dtype=cutlass.Int32)
                wb = p.load_ext(wp + oc * R * S * CI + k, dtype=cutlass.Int32)
        else:
            a0, a1, w0, w1 = cutlass.Int16(0), cutlass.Int16(0), cutlass.Int16(0), cutlass.Int16(0)
            if (n < N) & (kh < R) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI):
                a0 = p.load_ext(xp + ((n * HI + ih) * WI + iw) * CI + c, dtype=cutlass.Int16)
                w0 = p.load_ext(wp + oc * R * S * CI + k, dtype=cutlass.Int16)
            k1 = k + 1
            kh1 = k1 // (S * CI)
            kw1 = k1 // CI % S
            c1 = k1 % CI
            ih1 = oh * SH + kh1 - PH
            iw1 = ow * SW + kw1 - PW
            if (n < N) & (kh1 < R) & (ih1 >= 0) & (ih1 < HI) & (iw1 >= 0) & (iw1 < WI):
                a1 = p.load_ext(xp + ((n * HI + ih1) * WI + iw1) * CI + c1, dtype=cutlass.Int16)
                w1 = p.load_ext(wp + oc * R * S * CI + k1, dtype=cutlass.Int16)
            ab = cutlass.Vector.from_elements((a0, a1), cutlass.Int16).bitcast(cutlass.Int32)[0]
            wb = cutlass.Vector.from_elements((w0, w1), cutlass.Int16).bitcast(cutlass.Int32)[0]
        av = cutlass.Vector.from_elements((ab,), cutlass.Int32).bitcast(X.element_type)
        wv = cutlass.Vector.from_elements((wb,), cutlass.Int32).bitcast(W.element_type)
        acc0, acc1 = p.fma_packed_f32x2(
            (av[0].to(cutlass.Float32), av[1].to(cutlass.Float32)),
            (wv[0].to(cutlass.Float32), wv[1].to(cutlass.Float32)),
            (acc0, acc1),
            ftz=False,
            rnd=p.FPRoundingMode.RN,
        )
    val = acc0 + acc1
    for offset in cutlass.range_constexpr(5):
        if cutlass.const_expr((1 << offset) < LANES):
            val += cutlass.Float32(p.shfl_sync(0xFFFFFFFF, val, 1 << offset, 31, kind=p.Shfl.BFLY))
    if (lane == 0) & (out < N * HO * WO * CO):
        if cutlass.const_expr(SIDE_SCALE != 0):
            val += p.load_ext(sp + out, dtype=cutlass.Int16).bitcast(Y.element_type).to(cutlass.Float32)
        if cutlass.const_expr(BIAS):
            val += p.load_ext(bp + oc, dtype=cutlass.Int16).bitcast(Y.element_type).to(cutlass.Float32)
        if cutlass.const_expr(RELU):
            val = cute.arch.fmax(val, cutlass.Float32(0.0))
        p.store_ext(val.to(Y.element_type).bitcast(cutlass.Int16), yp + out)


direct_reduce.set_name_prefix("cudnn_small_reduction", remove_cutlass_symbol=True)


class Reduction:
    def __init__(self, shape, lanes, threads, unroll):
        n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert groups == 1 and lanes in (4, 8, 16, 32) and threads in (32, 64, 128, 256)
        self.args = n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, bias, side, relu, lanes, threads, unroll
        self.grid = ((n * ho * wo * co + threads // lanes - 1) // (threads // lanes), 1, 1)
        self.threads = threads

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, b: cute.Tensor, side: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        direct_reduce(x, w, b, side, y, *self.args).launch(grid=self.grid, block=(self.threads, 1, 1), stream=stream)


def make_runner(tensors, shape, config=(32, 128, True)):
    from prototype_contract import validate

    validate(tensors, shape)
    import torch

    def args(t):
        return [from_dlpack(v, assumed_align=16) for v in t]

    compiled = cute.compile(Reduction(shape, *config), *args(tensors), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def run(t):
        compiled(*args(t), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    run.compiled = compiled
    return run
