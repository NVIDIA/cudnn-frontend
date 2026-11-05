# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Flat depthwise primitives with FP32 FMA from half operands; no channel divisibility requirement."""

import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as p
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda


@cute.kernel
def flat(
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
    SH: cutlass.Constexpr[int],
    SW: cutlass.Constexpr[int],
    PH: cutlass.Constexpr[int],
    PW: cutlass.Constexpr[int],
    THREADS: cutlass.Constexpr[int],
    REPEAT: cutlass.Constexpr[int],
):
    tid = cute.arch.thread_idx()[0]
    bid = cute.arch.block_idx()[0]
    xp, wp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), Y.iterator.raw_ptr()
    for rep in cutlass.range_constexpr(REPEAT):
        z = bid * (THREADS * REPEAT) + tid + rep * THREADS
        c = z % C
        ow = z // C % WO
        oh = z // (C * WO) % HO
        n = z // (C * WO * HO)
        acc = p.inline_ptx("mov.b32 {$w0},0;", write_only_types=[cutlass.Float32])
        for kh in cutlass.range_constexpr(R):
            if cutlass.const_expr(HO != 1 or (0 <= kh - PH < HI)):
                ih = oh * SH + kh - PH
                for kw in cutlass.range_constexpr(R):
                    if cutlass.const_expr(WO != 1 or (0 <= kw - PW < WI)):
                        iw = ow * SW + kw - PW
                        valid = (n < N) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI)
                        a = p.inline_ptx(
                            "{ .reg .pred pred;setp.ne.u32 pred,{$r1},0;mov.b16 {$w0},0;@pred ld.global.b16 {$w0},[{$r0}]; }",
                            read_only_args=[xp + ((n * HI + ih) * WI + iw) * C + c, cutlass.Int32(valid)],
                            write_only_types=[cutlass.Int16],
                        )
                        b = p.load_ext(wp + c * R * R + kh * R + kw, dtype=cutlass.Int16)
                        if cutlass.const_expr(X.element_type == cutlass.BFloat16):
                            acc = p.inline_ptx("fma.rn.f32.bf16 {$w0},{$r0},{$r1},{$r2};", read_only_args=[a, b, acc], write_only_types=[cutlass.Float32])
                        else:
                            acc = p.inline_ptx("fma.rn.f32.f16 {$w0},{$r0},{$r1},{$r2};", read_only_args=[a, b, acc], write_only_types=[cutlass.Float32])
        bits = acc.to(Y.element_type).bitcast(cutlass.Int16)
        p.inline_ptx(
            "{ .reg .pred pred;setp.ne.u32 pred,{$r2},0;@pred st.global.b16 [{$r0}],{$r1}; }", read_only_args=[yp + z, bits, cutlass.Int32(z < N * HO * WO * C)]
        )


flat.set_name_prefix("cudnn_depthwise_flat", remove_cutlass_symbol=True)


class Depthwise:
    def __init__(self, shape, threads, repeat):
        n, hi, wi, c, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert c == co == groups and r == s and r in (3, 5) and not (bias or side or relu)
        assert threads in (32, 64, 128, 256) and repeat in (1, 2, 4, 8)
        self.args = n, hi, wi, c, ho, wo, r, sh, sw, ph, pw, threads, repeat
        self.grid = ((n * ho * wo * c + threads * repeat - 1) // (threads * repeat), 1, 1)
        self.threads = threads

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        flat(x, w, y, *self.args).launch(grid=self.grid, block=(self.threads, 1, 1), stream=stream)


def make_runner(tensors, shape, config=(128, 4)):
    from .prototype_contract import validate

    validate(tensors, shape)
    import torch

    def args(t):
        return [from_dlpack(t[i], assumed_align=16) for i in (0, 1, 4)]

    compiled = cute.compile(Depthwise(shape, *config), *args(tensors), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def run(t):
        compiled(*args(t), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    run.compiled = compiled
    return run
