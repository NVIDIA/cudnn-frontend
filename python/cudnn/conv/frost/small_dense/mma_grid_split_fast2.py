# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-channel implicit convolution using FROST-style register MMA primitives."""

from importlib.metadata import version

_dsl_version = version("nvidia-cutlass-dsl")
if tuple(int(x) for x in _dsl_version.split(".")[:2]) < (4, 7):
    raise RuntimeError(f"CUTLASS DSL >=4.7.0 required, installed {_dsl_version}")
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32



@cute.kernel
def finalize(P: cute.Tensor,B: cute.Tensor,SIDE: cute.Tensor,Y: cute.Tensor,M: cutlass.Constexpr[int],CO: cutlass.Constexpr[int],SPLIT: cutlass.Constexpr[int],BIAS: cutlass.Constexpr[bool],SIDE_SCALE: cutlass.Constexpr[int],RELU: cutlass.Constexpr[bool],V: cutlass.Constexpr[int],THREADS: cutlass.Constexpr[int]):
    pos = (cute.arch.block_idx()[0] * THREADS + cute.arch.thread_idx()[0]) * V
    if pos < M * CO:
        bias = cutlass.Array(cutlass.Float32,V)
        side = cutlass.Array(cutlass.Float32,V)
        for i in cutlass.range_constexpr(V):
            bias[i] = cutlass.Float32(0)
            side[i] = cutlass.Float32(0)
        if cutlass.const_expr(BIAS):
            for i in cutlass.range_constexpr(V):
                bias[i] = prims.load_ext(B.iterator.raw_ptr() + pos % CO + i,dtype=cutlass.Int16).bitcast(Y.element_type).to(cutlass.Float32)
        if cutlass.const_expr(SIDE_SCALE != 0):
            for i in cutlass.range_constexpr(V):
                side[i] = prims.load_ext(SIDE.iterator.raw_ptr() + pos + i,dtype=cutlass.Int16).bitcast(Y.element_type).to(cutlass.Float32)
        allp = cutlass.Array(cutlass.Float32,V*SPLIT)
        for sk in cutlass.range_constexpr(SPLIT):
            if cutlass.const_expr(V == 1):
                allp[sk] = prims.load_ext(P.iterator.raw_ptr()+sk*M*CO+pos,dtype=cutlass.Float32)
            else:
                vals = prims.load_ext(P.iterator.raw_ptr()+sk*M*CO+pos,dtype=cutlass.Float32,count=V)
                for i in cutlass.range_constexpr(V):
                    allp[sk*V+i] = vals[i]
        out = cutlass.Array(cutlass.Int16,V)
        for i in cutlass.range_constexpr(V):
            acc = cutlass.Float32(0)
            for sk in cutlass.range_constexpr(SPLIT):
                acc += allp[sk*V+i]
            if cutlass.const_expr(SIDE_SCALE != 0):acc += side[i]
            if cutlass.const_expr(BIAS):acc += bias[i]
            if cutlass.const_expr(RELU):acc = cute.arch.fmax(acc,cutlass.Float32(0))
            out[i] = acc.to(Y.element_type).bitcast(cutlass.Int16)
        if cutlass.const_expr(V == 1):
            prims.store_ext(out[0],Y.iterator.raw_ptr()+pos)
        elif cutlass.const_expr(V == 2):
            vals = cutlass.Vector.from_elements((out[0],out[1]),cutlass.Int16).bitcast(cutlass.Int32)
            prims.store_ext(vals[0],Y.iterator.raw_ptr()+pos)
        else:
            vals = cutlass.Vector.from_elements((out[0],out[1],out[2],out[3]),cutlass.Int16).bitcast(cutlass.Int32)
            prims.store_ext(vals,Y.iterator.raw_ptr()+pos)

finalize.set_name_prefix("cudnn_split_finalize_prefetch_v2",remove_cutlass_symbol=True)


@cute.kernel
def lowc_conv(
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
    WM: cutlass.Constexpr[int],
    WN: cutlass.Constexpr[int],
    TN: cutlass.Constexpr[int],
    TM: cutlass.Constexpr[int],
    SPLIT: cutlass.Constexpr[int],
):
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    lane = tid % 32
    warp = tid // 32
    bx0, by0, sk = cute.arch.block_idx()
    bx, by = cutlass.Uint32(bx0), cutlass.Uint32(by0)
    warp_m, warp_n = warp // WN, warp % WN
    row0 = bx * (16 * WM * TM) + warp_m * 16 + lane // 4
    col0 = by * (8 * WN * TN) + warp_n * 8
    cc = (lane % 4) * 2
    xp, wp, bp, sp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), B.iterator.raw_ptr(), SIDE.iterator.raw_ptr(), Y.iterator.raw_ptr()
    acc = cutlass.Array(cutlass.Float32, TM * TN * 4, alignment=16)
    for i in cutlass.range_constexpr(TM * TN * 4):
        acc[i] = cutlass.Float32(0.0)
    KT: cutlass.Constexpr = (R * S * CI + 16 * SPLIT - 1) // (16 * SPLIT)
    aa = cutlass.Array(cutlass.Int32, KT * TM * 4, alignment=16)
    weights_prefetch = cutlass.Array(cutlass.Int32, KT * TN * 2, alignment=8)
    for kk in cutlass.range_constexpr(KT):
        for mi in cutlass.range_constexpr(TM):
            for i in cutlass.range_constexpr(4):
                m = row0 + mi * WM * 16 + (i % 2) * 8
                k = (sk * KT + kk) * 16 + cc + (i // 2) * 8
                n = m // (HO * WO)
                oh = m // WO % HO
                ow = m % WO
                kh = k // (S * CI)
                kw = k // CI % S
                c = k % CI
                ih = oh * SH + kh - PH
                iw = ow * SW + kw - PW
                av = cutlass.Int32(0)
                if cutlass.const_expr(CI % 2 == 0):
                    if (n < N) & (kh < R) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI):
                        av = prims.load_ext(xp + ((n * HI + ih) * WI + iw) * CI + c, dtype=cutlass.Int32)
                else:
                    half0, half1 = cutlass.Int16(0), cutlass.Int16(0)
                    if (n < N) & (kh < R) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI):
                        half0 = prims.load_ext(xp + ((n * HI + ih) * WI + iw) * CI + c, dtype=cutlass.Int16)
                    k1 = k + 1
                    kh1 = k1 // (S * CI)
                    kw1 = k1 // CI % S
                    c1 = k1 % CI
                    ih1 = oh * SH + kh1 - PH
                    iw1 = ow * SW + kw1 - PW
                    if (n < N) & (kh1 < R) & (ih1 >= 0) & (ih1 < HI) & (iw1 >= 0) & (iw1 < WI):
                        half1 = prims.load_ext(xp + ((n * HI + ih1) * WI + iw1) * CI + c1, dtype=cutlass.Int16)
                    av = cutlass.Vector.from_elements((half0, half1), cutlass.Int16).bitcast(cutlass.Int32)[0]
                aa[kk * TM * 4 + mi * 4 + i] = av
        for ni in cutlass.range_constexpr(TN):
            oc = col0 + ni * WN * 8 + lane // 4
            for i in cutlass.range_constexpr(2):
                k = (sk * KT + kk) * 16 + cc + i * 8
                bv = cutlass.Int32(0)
                if cutlass.const_expr(CI % 2 == 0):
                    if (oc < CO) & (k < R * S * CI):
                        bv = prims.load_ext(wp + oc * (R * S * CI) + k, dtype=cutlass.Int32)
                else:
                    half0, half1 = cutlass.Int16(0), cutlass.Int16(0)
                    if (oc < CO) & (k < R * S * CI):
                        half0 = prims.load_ext(wp + oc * (R * S * CI) + k, dtype=cutlass.Int16)
                    if (oc < CO) & (k + 1 < R * S * CI):
                        half1 = prims.load_ext(wp + oc * (R * S * CI) + k + 1, dtype=cutlass.Int16)
                    bv = cutlass.Vector.from_elements((half0, half1), cutlass.Int16).bitcast(cutlass.Int32)[0]
                weights_prefetch[kk * TN * 2 + ni * 2 + i] = bv
    for kk in cutlass.range_constexpr(KT):
        for mi in cutlass.range_constexpr(TM):
            for ni in cutlass.range_constexpr(TN):
                idx: cutlass.Constexpr = (mi * TN + ni) * 4
                a0, a1, a2, a3 = mma_m16n8k16_f32(
                    aa[kk * TM * 4 + mi * 4],
                    aa[kk * TM * 4 + mi * 4 + 1],
                    aa[kk * TM * 4 + mi * 4 + 2],
                    aa[kk * TM * 4 + mi * 4 + 3],
                    weights_prefetch[kk * TN * 2 + ni * 2],
                    weights_prefetch[kk * TN * 2 + ni * 2 + 1],
                    acc[idx],
                    acc[idx + 1],
                    acc[idx + 2],
                    acc[idx + 3],
                    X.element_type,
                )
                acc[idx], acc[idx + 1], acc[idx + 2], acc[idx + 3] = a0, a1, a2, a3
    for mi in cutlass.range_constexpr(TM):
        for ni in cutlass.range_constexpr(TN):
            for rr in cutlass.range_constexpr(2):
                m = row0 + mi * WM * 16 + rr * 8
                oc = col0 + ni * WN * 8 + cc
                if (m < N * HO * WO) & (oc < CO):
                    idx: cutlass.Constexpr = (mi * TN + ni) * 4 + rr * 2
                    vals = cutlass.Vector.from_elements((acc[idx],acc[idx+1]),cutlass.Float32)
                    prims.store_ext(vals,yp+(sk * N * HO * WO + m)*CO+oc)


lowc_conv.set_name_prefix("cudnn_mma_grid_split_fast_v2", remove_cutlass_symbol=True)


class Conv:
    def __init__(self, shape, wm, wn, tn, tm, split, vec, ethreads):
        n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert groups == 1 and co % 2 == 0 and 1 <= ci <= 512 and r == s and r in (1, 3, 7)
        self.args = (n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, bias, side, relu, wm, wn, tn, tm, split)
        self.grid = ((n * ho * wo + 16 * wm * tm - 1) // (16 * wm * tm), (co + 8 * wn * tn - 1) // (8 * wn * tn), split)
        self.threads = wm * wn * 32
        self.epi = n * ho * wo, co, split, bias, side, relu, vec, ethreads
        self.ethreads=ethreads
        assert co % vec == 0 and vec in (1,2,4)
        self.eg = ((n * ho * wo * co + vec*ethreads - 1) // (vec*ethreads),1,1)
        assert 1 <= split <= (r*s*ci+15)//16

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, b: cute.Tensor, side: cute.Tensor, y: cute.Tensor, part: cute.Tensor, stream: cuda.CUstream):
        lowc_conv(x, w, b, side, part, *self.args).launch(grid=self.grid, block=(self.threads, 1, 1), stream=stream)
        finalize(part,b,side,y,*self.epi).launch(grid=self.eg,block=(self.ethreads,1,1),stream=stream)


def make_runner(tensors, shape, config=(4, 1, 8, 1)):
    from prototype_contract import validate

    validate(tensors, shape)
    import torch

    assert tensors[0].dtype in (torch.float16, torch.bfloat16)
    assert all(t.shape[1] == 1 or t.stride(1) == 1 for t in (tensors[0], tensors[-1]))
    assert tensors[1].is_contiguous(memory_format=torch.channels_last)

    n,hi,wi,ci,co,ho,wo,*_ = shape
    part = torch.empty((config[4],n*ho*wo,co),device=tensors[0].device,dtype=torch.float32)

    def args(t):
        return [from_dlpack(x, assumed_align=16) for x in (*t,part)]

    compiled = cute.compile(Conv(shape, *config), *args(tensors), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def run(t):
        compiled(*args(t), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    run.compiled = compiled
    run.workspace = part
    return run
