# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Depthwise register reuse using FROST-style CUTLASS experimental primitives."""

from importlib.metadata import version

_dsl_version = version("nvidia-cutlass-dsl")
if tuple(int(p) for p in _dsl_version.split(".")[:2]) < (4, 7):
    raise RuntimeError(f"Depthwise primitives requires nvidia-cutlass-dsl >=4.7.0; installed {_dsl_version}")

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims


@cute.kernel
def depthwise_reuse(
    X: cute.Tensor,
    W: cute.Tensor,
    Y: cute.Tensor,
    N: cutlass.Constexpr[int],
    HI: cutlass.Constexpr[int],
    WI: cutlass.Constexpr[int],
    C: cutlass.Constexpr[int],
    HO: cutlass.Constexpr[int],
    WO: cutlass.Constexpr[int],
    R: cutlass.Constexpr[int],
    S: cutlass.Constexpr[int],
    SH: cutlass.Constexpr[int],
    SW: cutlass.Constexpr[int],
    PH: cutlass.Constexpr[int],
    PW: cutlass.Constexpr[int],
    TH: cutlass.Constexpr[int],
    TW: cutlass.Constexpr[int],
    THREADS: cutlass.Constexpr[int],
    CV: cutlass.Constexpr[int],
    HALF: cutlass.Constexpr[bool],
    PRELOAD: cutlass.Constexpr[bool],
):
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    bid = cutlass.Uint32(cute.arch.block_idx()[0])
    z = bid * THREADS + tid
    nh: cutlass.Constexpr = (HO + TH - 1) // TH
    nw: cutlass.Constexpr = (WO + TW - 1) // TW
    nc: cutlass.Constexpr = C // CV
    c = z % nc * CV
    ow = z // nc % nw * TW
    oh = z // (nc * nw) % nh * TH
    n = z // (nc * nw * nh)
    xp, wp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), Y.iterator.raw_ptr()
    acc = cutlass.Array(cutlass.Float32, TH * TW * CV, alignment=8)
    xs = cutlass.Array(cutlass.Int16 if HALF else cutlass.Float32, (S + (TW - 1) * SW) * CV, alignment=8)
    for i in cutlass.range_constexpr(TH * TW * CV):
        acc[i] = cutlass.Float32(0.0)
    weights = cutlass.Array(cutlass.Int16 if HALF else cutlass.Float32, R * S * CV)
    if cutlass.const_expr(PRELOAD):
        for vc in cutlass.range_constexpr(CV):
            # Odd channels begin at an odd halfword: pair positions 1..8; even channels pair 0..7.
            single: cutlass.Constexpr = 0 if vc % 2 else R * S - 1
            weights[single * CV + vc] = (
                prims.load_ext(wp + (c + vc) * (R * S) + single, dtype=cutlass.Int16).bitcast(W.element_type).bitcast(cutlass.Int16)
                if cutlass.const_expr(HALF)
                else prims.load_ext(wp + (c + vc) * (R * S) + single, dtype=cutlass.Int16).bitcast(W.element_type).to(cutlass.Float32)
            )
            for pair in cutlass.range_constexpr(R * S // 2):
                k: cutlass.Constexpr = pair * 2 + vc % 2
                bits = prims.load_ext(wp + (c + vc) * (R * S) + k, dtype=cutlass.Int32)
                halves = cutlass.Vector.from_elements((bits,), cutlass.Int32).bitcast(W.element_type)
                weights[k * CV + vc], weights[(k + 1) * CV + vc] = (
                    halves[0].bitcast(cutlass.Int16) if cutlass.const_expr(HALF) else halves[0].to(cutlass.Float32)
                ), (halves[1].bitcast(cutlass.Int16) if cutlass.const_expr(HALF) else halves[1].to(cutlass.Float32))
    for ir in cutlass.range_constexpr(R + (TH - 1) * SH):
        ih = oh * SH + ir - PH
        for ix in cutlass.range_constexpr(S + (TW - 1) * SW):
            iw = ow * SW + ix - PW
            # Predicated primitive loads initialize invalid halo lanes to zero without a divergent branch.
            valid = (n < N) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI)
            addr = xp + ((n * HI + ih) * WI + iw) * C + c
            if cutlass.const_expr(CV == 2):
                a = prims.inline_ptx(
                    "{.reg .pred p;setp.ne.u32 p,{$r1},0;mov.b32 {$w0},0;@p ld.global.b32 {$w0},[{$r0}];}",
                    read_only_args=[addr, cutlass.Int32(valid)],
                    write_only_types=[cutlass.Int32],
                )
                halves = cutlass.Vector.from_elements((a,), cutlass.Int32).bitcast(X.element_type)
            elif cutlass.const_expr(CV == 4):
                a, b = prims.inline_ptx(
                    "{.reg .pred p;setp.ne.u32 p,{$r1},0;mov.b32 {$w0},0; mov.b32 {$w1},0; @p ld.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];}",
                    read_only_args=[addr, cutlass.Int32(valid)],
                    write_only_types=[cutlass.Int32, cutlass.Int32],
                )
                halves = cutlass.Vector.from_elements((a, b), cutlass.Int32).bitcast(X.element_type)
            else:
                a, b, c0, d = prims.inline_ptx(
                    "mov.b32 {$w0},0; mov.b32 {$w1},0; mov.b32 {$w2},0; mov.b32 {$w3},0; @{$r1} ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
                    read_only_args=[addr, cutlass.Int32(valid)],
                    write_only_types=[cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32],
                )
                halves = cutlass.Vector.from_elements((a, b, c0, d), cutlass.Int32).bitcast(X.element_type)
            for vc in cutlass.range_constexpr(CV):
                xs[ix * CV + vc] = halves[vc].bitcast(cutlass.Int16) if cutlass.const_expr(HALF) else halves[vc].to(cutlass.Float32)
        for oy in cutlass.range_constexpr(TH):
            if cutlass.const_expr(ir >= oy * SH and ir - oy * SH < R):
                for kx in cutlass.range_constexpr(S):
                    wr = cutlass.Array(cutlass.Int16 if HALF else cutlass.Float32, CV)
                    for vc in cutlass.range_constexpr(CV):
                        if cutlass.const_expr(PRELOAD):
                            wr[vc] = weights[((ir - oy * SH) * S + kx) * CV + vc]
                        else:
                            wr[vc] = (
                                prims.load_ext(wp + ((c + vc) * R + ir - oy * SH) * S + kx, dtype=cutlass.Int16).bitcast(W.element_type).to(cutlass.Float32)
                            )
                    if cutlass.const_expr(CV >= 2):
                        for ox in cutlass.range_constexpr(TW):
                            for vc in cutlass.range_constexpr(CV // 2):
                                i: cutlass.Constexpr = (oy * TW + ox) * CV + vc * 2
                                xi: cutlass.Constexpr = (ox * SW + kx) * CV + vc * 2
                                if cutlass.const_expr(HALF):
                                    if cutlass.const_expr(X.element_type == cutlass.BFloat16):
                                        acc[i], acc[i + 1] = prims.inline_ptx(
                                            "fma.rn.f32.bf16 {$w0},{$r0},{$r2},{$r4}; fma.rn.f32.bf16 {$w1},{$r1},{$r3},{$r5};",
                                            read_only_args=[xs[xi], xs[xi + 1], wr[vc * 2], wr[vc * 2 + 1], acc[i], acc[i + 1]],
                                            write_only_types=[cutlass.Float32, cutlass.Float32],
                                        )
                                    else:
                                        acc[i], acc[i + 1] = prims.inline_ptx(
                                            "fma.rn.f32.f16 {$w0},{$r0},{$r2},{$r4}; fma.rn.f32.f16 {$w1},{$r1},{$r3},{$r5};",
                                            read_only_args=[xs[xi], xs[xi + 1], wr[vc * 2], wr[vc * 2 + 1], acc[i], acc[i + 1]],
                                            write_only_types=[cutlass.Float32, cutlass.Float32],
                                        )
                                else:
                                    acc[i], acc[i + 1] = prims.fma_packed_f32x2(
                                        (xs[xi], xs[xi + 1]), (wr[vc * 2], wr[vc * 2 + 1]), (acc[i], acc[i + 1]), ftz=False, rnd=prims.FPRoundingMode.RN
                                    )
                    else:
                        for ox in cutlass.range_constexpr(TW // 2):
                            i: cutlass.Constexpr = oy * TW + ox * 2
                            acc[i], acc[i + 1] = prims.fma_packed_f32x2(
                                (xs[ox * 2 + kx], xs[ox * 2 + kx + 1]), (wr[0], wr[0]), (acc[i], acc[i + 1]), ftz=False, rnd=prims.FPRoundingMode.RN
                            )
    for oy in cutlass.range_constexpr(TH):
        for ox in cutlass.range_constexpr(TW):
            valid = (n < N) & (oh + oy < HO) & (ow + ox < WO)
            offset = ((n * HO + oh + oy) * WO + ow + ox) * C + c
            outbits = cutlass.Array(cutlass.Int32, CV // 2)
            for vc in cutlass.range_constexpr(CV // 2):
                i: cutlass.Constexpr = (oy * TW + ox) * CV + vc * 2
                outbits[vc] = cutlass.Vector.from_elements((acc[i].to(Y.element_type), acc[i + 1].to(Y.element_type)), Y.element_type).bitcast(cutlass.Int32)[0]
            if cutlass.const_expr(CV == 2):
                prims.inline_ptx(
                    "{.reg .pred p;setp.ne.u32 p,{$r2},0;@p st.global.b32 [{$r0}],{$r1};}", read_only_args=[yp + offset, outbits[0], cutlass.Int32(valid)]
                )
            elif cutlass.const_expr(CV == 4):
                prims.inline_ptx(
                    "{.reg .pred p;setp.ne.u32 p,{$r3},0;@p st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};}",
                    read_only_args=[yp + offset, outbits[0], outbits[1], cutlass.Int32(valid)],
                )
            else:
                prims.inline_ptx(
                    "@{$r5} st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                    read_only_args=[yp + offset, outbits[0], outbits[1], outbits[2], outbits[3], valid],
                )


depthwise_reuse.set_name_prefix("cudnn_depthwise_half_reuse", remove_cutlass_symbol=True)


class Depthwise:
    def __init__(self, shape, th=4, tw=4, threads=128, cv=1, preload=True, half=True):
        n, hi, wi, c, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert cv in (2, 4) and preload
        assert c == co == groups and sh in (1, 2) and sw in (1, 2) and r == s and r in (3, 5)
        assert not (bias or side or relu)
        assert tw in (1, 2, 4)
        assert cv in (2, 4) and c % cv == 0
        self.args = (n, hi, wi, c, ho, wo, r, s, sh, sw, ph, pw, th, tw, threads, cv, half, preload)
        self.grid = (n * ((ho + th - 1) // th) * ((wo + tw - 1) // tw) * (c // cv) + threads - 1) // threads
        self.threads = threads

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        depthwise_reuse(x, w, y, *self.args).launch(grid=(self.grid, 1, 1), block=(self.threads, 1, 1), stream=stream)


def make_runner(tensors, shape, config=(4, 4, 128)):
    from .prototype_contract import validate

    validate(tensors, shape)
    import torch

    launch = Depthwise(shape, *config)
    assert tensors[0].dtype in (torch.float16, torch.bfloat16)
    assert all(t.dtype == tensors[0].dtype for t in (tensors[1], tensors[-1]))
    assert all(t.shape[1] == 1 or t.stride(1) == 1 for t in (tensors[0], tensors[-1]))

    def args(t):
        return [from_dlpack(t[i], assumed_align=16) for i in (0, 1, -1)]

    compiled = cute.compile(launch, *args(tensors), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def run(t):
        compiled(*args(t), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    run.compiled = compiled
    return run
