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
    VEC: cutlass.Constexpr[int],
    ACCS: cutlass.Constexpr[int],
    LANES: cutlass.Constexpr[int],
    THREADS: cutlass.Constexpr[int],
    UNROLL: cutlass.Constexpr[bool],
):
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    bid = cutlass.Uint32(cute.arch.block_idx()[0])
    lane = tid % LANES
    out = bid * (THREADS // LANES) + tid // LANES
    oc = out % CO
    m = out // CO

    xp, wp, bp, sp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), B.iterator.raw_ptr(), SIDE.iterator.raw_ptr(), Y.iterator.raw_ptr()
    bias_value = cutlass.Float32(0.0)
    side_value = cutlass.Float32(0.0)
    if cutlass.const_expr(BIAS):
        bias_value = p.load_ext(bp + oc, dtype=cutlass.Int16).bitcast(Y.element_type).to(cutlass.Float32)
    if cutlass.const_expr(SIDE_SCALE != 0):
        shalf = p.inline_ptx(
            "{ .reg .pred p;setp.ne.u32 p,{$r1},0;mov.b16 {$w0},0;@p ld.global.b16 {$w0},[{$r0}]; }",
            read_only_args=[sp + out, cutlass.Int32(out < N * HO * WO * CO)],
            write_only_types=[cutlass.Int16],
        )
        side_value = shalf.bitcast(Y.element_type).to(cutlass.Float32)
    ITERS: cutlass.Constexpr = (R * S * CI + VEC * LANES - 1) // (VEC * LANES)
    avec = cutlass.Array(cutlass.Int32, ITERS * VEC // 2)
    wvec = cutlass.Array(cutlass.Int32, ITERS * VEC // 2)
    for it in cutlass.range_constexpr(ITERS):
        k = it * (VEC * LANES) + lane * VEC
        nn = m // (HO * WO)
        oh = m // WO % HO
        ow = m % WO
        ih = oh * SH + k // (S * CI) - PH
        iw = ow * SW + k // CI % S - PW
        ci = k % CI
        xoff = ((nn * HI + ih) * WI + iw) * CI + ci
        va = (nn < N) & (k < R * S * CI) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI)
        vw = k < R * S * CI
        if cutlass.const_expr(VEC == 8):
            aa = p.inline_ptx(
                "{ .reg .pred p; setp.ne.u32 p, {$r1},0; mov.b32 {$w0},0;mov.b32 {$w1},0;mov.b32 {$w2},0;mov.b32 {$w3},0; @p ld.global.v4.b32 {{$w0},{$w1},{$w2},{$w3}},[{$r0}]; }",
                read_only_args=[xp + xoff, cutlass.Int32(va)],
                write_only_types=[cutlass.Int32] * 4,
            )
            ww = p.inline_ptx(
                "{ .reg .pred p; setp.ne.u32 p, {$r1},0; mov.b32 {$w0},0;mov.b32 {$w1},0;mov.b32 {$w2},0;mov.b32 {$w3},0; @p ld.global.v4.b32 {{$w0},{$w1},{$w2},{$w3}},[{$r0}]; }",
                read_only_args=[wp + oc * R * S * CI + k, cutlass.Int32(vw)],
                write_only_types=[cutlass.Int32] * 4,
            )
        elif cutlass.const_expr(VEC == 4):
            aa = p.inline_ptx(
                "{ .reg .pred p; setp.ne.u32 p, {$r1},0; mov.b32 {$w0},0;mov.b32 {$w1},0; @p ld.global.v2.b32 {{$w0},{$w1}},[{$r0}]; }",
                read_only_args=[xp + xoff, cutlass.Int32(va)],
                write_only_types=[cutlass.Int32] * 2,
            )
            ww = p.inline_ptx(
                "{ .reg .pred p; setp.ne.u32 p, {$r1},0; mov.b32 {$w0},0;mov.b32 {$w1},0; @p ld.global.v2.b32 {{$w0},{$w1}},[{$r0}]; }",
                read_only_args=[wp + oc * R * S * CI + k, cutlass.Int32(vw)],
                write_only_types=[cutlass.Int32] * 2,
            )
        else:
            av = p.inline_ptx(
                "{ .reg .pred p; setp.ne.u32 p, {$r1},0; mov.b32 {$w0},0; @p ld.global.b32 {$w0},[{$r0}]; }",
                read_only_args=[xp + xoff, cutlass.Int32(va)],
                write_only_types=[cutlass.Int32],
            )
            wv = p.inline_ptx(
                "{ .reg .pred p; setp.ne.u32 p, {$r1},0; mov.b32 {$w0},0; @p ld.global.b32 {$w0},[{$r0}]; }",
                read_only_args=[wp + oc * R * S * CI + k, cutlass.Int32(vw)],
                write_only_types=[cutlass.Int32],
            )
            aa = (av,)
            ww = (wv,)
        for v in cutlass.range_constexpr(VEC // 2):
            avec[it * VEC // 2 + v], wvec[it * VEC // 2 + v] = aa[v], ww[v]
    parts = cutlass.Array(cutlass.Float32, ACCS)
    for a in cutlass.range_constexpr(ACCS):
        parts[a] = p.inline_ptx("mov.b32 {$w0},0;",write_only_types=[cutlass.Float32])
    for v in cutlass.range_constexpr(ITERS * VEC // 2):
        a0: cutlass.Constexpr = (v * 2) % ACCS
        a1: cutlass.Constexpr = (v * 2 + 1) % ACCS
        if cutlass.const_expr(X.element_type == cutlass.BFloat16):
            parts[a0],parts[a1] = p.inline_ptx(
                "{.reg .b16 a,b,c,d;mov.b32 {a,b},{$r0};mov.b32 {c,d},{$r1}; fma.rn.f32.bf16 {$w0},a,c,{$r2};fma.rn.f32.bf16 {$w1},b,d,{$r3};}",
                read_only_args=[avec[v],wvec[v],parts[a0],parts[a1]],write_only_types=[cutlass.Float32,cutlass.Float32])
        else:
            parts[a0],parts[a1] = p.inline_ptx(
                "{.reg .b16 a,b,c,d;mov.b32 {a,b},{$r0};mov.b32 {c,d},{$r1}; fma.rn.f32.f16 {$w0},a,c,{$r2};fma.rn.f32.f16 {$w1},b,d,{$r3};}",
                read_only_args=[avec[v],wvec[v],parts[a0],parts[a1]],write_only_types=[cutlass.Float32,cutlass.Float32])
    val = parts[0] + parts[1]
    if cutlass.const_expr(ACCS == 4):
        val += parts[2] + parts[3]
    for offset in cutlass.range_constexpr(5):
        if cutlass.const_expr((1 << offset) < LANES):
            val += cutlass.Float32(p.shfl_sync(0xFFFFFFFF, val, 1 << offset, 31, kind=p.Shfl.BFLY))
    if cutlass.const_expr(SIDE_SCALE != 0):
        val += side_value
    if cutlass.const_expr(BIAS):
        val += bias_value
    if cutlass.const_expr(RELU):
        val = cute.arch.fmax(val, cutlass.Float32(0.0))
    bits = val.to(Y.element_type).bitcast(cutlass.Int16)
    p.inline_ptx(
        "{ .reg .pred p;setp.ne.u32 p,{$r2},0;@p st.global.b16 [{$r0}],{$r1}; }",
        read_only_args=[yp + out, bits, cutlass.Int32((lane == 0) & (out < N * HO * WO * CO))],
    )


direct_reduce.set_name_prefix("cudnn_conv_tree", remove_cutlass_symbol=True)


class Reduction:
    def __init__(self, shape, lanes, threads, unroll, vec=4, accs=2):
        n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert accs in (2,4)
        assert (
            groups == 1
            and r == s and r in (1,3,5)
            and vec in (2, 4, 8)
            and ci % vec == 0
            and lanes in (1, 2, 4, 8, 16, 32)
            and threads in (32, 64, 128, 256)
        )
        self.args = n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, bias, side, relu, vec, accs, lanes, threads, unroll
        self.grid = ((n * ho * wo * co + threads // lanes - 1) // (threads // lanes), 1, 1)
        self.threads = threads

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, b: cute.Tensor, side: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        direct_reduce(x, w, b, side, y, *self.args).launch(grid=self.grid, block=(self.threads, 1, 1), stream=stream)


def make_runner(tensors, shape, config=(32, 128, True, 4)):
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
