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
    PF: cutlass.Constexpr[int],
):
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    lane = tid % 32
    warp = tid // 32
    bx0, by0, _ = cute.arch.block_idx()
    bx, by = cutlass.Uint32(bx0), cutlass.Uint32(by0)
    warp_m, warp_n = warp // WN, warp % WN
    row0 = bx * (16 * WM * TM) + warp_m * 16 + lane // 4
    col0 = by * (8 * WN * TN) + warp_n * 8
    cc = (lane % 4) * 2
    xp, wp, bp, sp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), B.iterator.raw_ptr(), SIDE.iterator.raw_ptr(), Y.iterator.raw_ptr()
    BM: cutlass.Constexpr = 16 * WM * TM
    BN: cutlass.Constexpr = 8 * WN * TN
    THREADS: cutlass.Constexpr = WM * WN * 32
    smout = cutlass.Array(cutlass.Int16, BM * BN, space=cutlass.AddressSpace.smem, alignment=16)
    acc = cutlass.Array(cutlass.Float32, TM * TN * 4, alignment=16)
    for i in cutlass.range_constexpr(TM * TN * 4):
        acc[i] = cutlass.Float32(0.0)
    KT: cutlass.Constexpr = (R * S * CI + 15) // 16
    aa = cutlass.Array(cutlass.Int32, PF * TM * 4, alignment=16)
    weights_prefetch = cutlass.Array(cutlass.Int32, PF * TN * 2, alignment=8)
    for kb in cutlass.range_constexpr((KT + PF - 1) // PF):
        for kl in cutlass.range_constexpr(PF):
            kk = kb * PF + kl
            for mi in cutlass.range_constexpr(TM):
                for i in cutlass.range_constexpr(4):
                    m = row0 + mi * WM * 16 + (i % 2) * 8
                    k = kk * 16 + cc + (i // 2) * 8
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
                    aa[kl * TM * 4 + mi * 4 + i] = av
            for ni in cutlass.range_constexpr(TN):
                oc = col0 + ni * WN * 8 + lane // 4
                for i in cutlass.range_constexpr(2):
                    k = kk * 16 + cc + i * 8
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
                    weights_prefetch[kl * TN * 2 + ni * 2 + i] = bv
        for kl in cutlass.range_constexpr(PF):
            for mi in cutlass.range_constexpr(TM):
                for ni in cutlass.range_constexpr(TN):
                    idx: cutlass.Constexpr = (mi * TN + ni) * 4
                    a0, a1, a2, a3 = mma_m16n8k16_f32(
                        aa[kl * TM * 4 + mi * 4],
                        aa[kl * TM * 4 + mi * 4 + 1],
                        aa[kl * TM * 4 + mi * 4 + 2],
                        aa[kl * TM * 4 + mi * 4 + 3],
                        weights_prefetch[kl * TN * 2 + ni * 2],
                        weights_prefetch[kl * TN * 2 + ni * 2 + 1],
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
                    v0, v1 = acc[idx], acc[idx + 1]
                    if cutlass.const_expr(SIDE_SCALE != 0):
                        sbits = prims.load_ext(sp + m * CO + oc, dtype=cutlass.Int32)
                        ss = cutlass.Vector.from_elements((sbits,), cutlass.Int32).bitcast(X.element_type)
                        v0, v1 = prims.fma_packed_f32x2(
                            (ss[0].to(cutlass.Float32), ss[1].to(cutlass.Float32)),
                            (cutlass.Float32(SIDE_SCALE), cutlass.Float32(SIDE_SCALE)),
                            (v0, v1),
                            ftz=False,
                            rnd=prims.FPRoundingMode.RN,
                        )
                    if cutlass.const_expr(BIAS):
                        bbits = prims.load_ext(bp + oc, dtype=cutlass.Int32)
                        bb = cutlass.Vector.from_elements((bbits,), cutlass.Int32).bitcast(X.element_type)
                        v0, v1 = prims.add_packed_f32x2(
                            (v0, v1), (bb[0].to(cutlass.Float32), bb[1].to(cutlass.Float32)), ftz=False, rnd=prims.FPRoundingMode.RN
                        )
                    if cutlass.const_expr(RELU):
                        v0, v1 = cute.arch.fmax(v0, cutlass.Float32(0.0)), cute.arch.fmax(v1, cutlass.Float32(0.0))
                    packed = cutlass.Vector.from_elements((v0.to(Y.element_type), v1.to(Y.element_type)), Y.element_type).bitcast(cutlass.Int32)[0]
                    local_m = warp_m * 16 + lane // 4 + mi * WM * 16 + rr * 8
                    local_n = warp_n * 8 + ni * WN * 8 + cc
                    prims.store_ext(packed, smout.data_ptr() + local_m * BN + local_n)

    prims.barrier_cta_sync(0)
    for it in cutlass.range_constexpr((BM * BN + THREADS * 8 - 1) // (THREADS * 8)):
        idx = it * THREADS * 8 + tid * 8
        mm = bx * BM + idx // BN
        nn = by * BN + idx % BN
        if (idx < BM * BN) & (mm < N * HO * WO) & (nn < CO):
            bits = prims.load_ext(smout.data_ptr() + idx, dtype=cutlass.Int32, count=4)
            prims.store_ext(bits, yp + mm * CO + nn)


lowc_conv.set_name_prefix("cudnn_lowc_window", remove_cutlass_symbol=True)


class Conv:
    def __init__(self, shape, wm, wn, tn, tm, pf):
        n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert groups == 1 and co % 8 == 0 and 1 <= ci <= 32 and r == s and r in (1, 3, 7)
        self.args = (n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, bias, side, relu, wm, wn, tn, tm, pf)
        self.grid = ((n * ho * wo + 16 * wm * tm - 1) // (16 * wm * tm), (co + 8 * wn * tn - 1) // (8 * wn * tn), 1)
        self.threads = wm * wn * 32

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, b: cute.Tensor, side: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        lowc_conv(x, w, b, side, y, *self.args).launch(grid=self.grid, block=(self.threads, 1, 1), stream=stream)


def make_runner(tensors, shape, config=(4, 1, 8, 1)):
    from prototype_contract import validate

    validate(tensors, shape)
    import torch

    assert tensors[0].dtype in (torch.float16, torch.bfloat16)
    assert all(t.shape[1] == 1 or t.stride(1) == 1 for t in (tensors[0], tensors[-1]))
    assert tensors[1].is_contiguous(memory_format=torch.channels_last)

    def args(t):
        return [from_dlpack(x, assumed_align=16) for x in t]

    compiled = cute.compile(Conv(shape, *config), *args(tensors), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def run(t):
        compiled(*args(t), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    run.compiled = compiled
    return run
