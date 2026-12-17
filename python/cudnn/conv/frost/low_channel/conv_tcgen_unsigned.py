# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parameterized low-channel implicit GEMM using Blackwell tcgen05 primitives."""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cexp
from cutlass.experimental import primitives as p
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda


@cute.kernel
def conv_kernel(
    X: cute.Tensor,
    W: cute.Tensor,
    B: cute.Tensor,
    Y: cute.Tensor,
    SIDE: cute.Tensor,
    TMA_Y: cutlass.GridConstant[cexp.TensorMap],
    N: cutlass.Constexpr[int],
    CI: cutlass.Constexpr[int],
    CO: cutlass.Constexpr[int],
    HI: cutlass.Constexpr[int],
    WI: cutlass.Constexpr[int],
    HO: cutlass.Constexpr[int],
    WO: cutlass.Constexpr[int],
    R: cutlass.Constexpr[int],
    SH: cutlass.Constexpr[int],
    SW: cutlass.Constexpr[int],
    PH: cutlass.Constexpr[int],
    PW: cutlass.Constexpr[int],
    BIAS: cutlass.Constexpr[bool],
    SIDE_SCALE: cutlass.Constexpr[int],
    RELU: cutlass.Constexpr[bool],
    NT: cutlass.Constexpr[int],
    ROW: cutlass.Constexpr[bool],
    BK: cutlass.Constexpr[int],
    MT: cutlass.Constexpr[int],
    CACHE: cutlass.Constexpr[int],
    BARRIER: cutlass.Constexpr[bool],
):
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    if cutlass.const_expr(ROW):
        bx_, brow_, by_ = cute.arch.block_idx()
        bx, brow, by = cutlass.Uint32(bx_), cutlass.Uint32(brow_), cutlass.Uint32(by_)
    else:
        bx_, by_, brow_ = cute.arch.block_idx()
        bx, brow, by = cutlass.Uint32(bx_), cutlass.Uint32(brow_), cutlass.Uint32(by_)
    xp, wp, bp, yp = X.iterator.raw_ptr(), W.iterator.raw_ptr(), B.iterator.raw_ptr(), Y.iterator.raw_ptr()
    sp = SIDE.iterator.raw_ptr()
    sm = cutlass.Array(cutlass.Int16, max(128 * MT * NT, (128 * MT + NT) * BK), space=cutlass.AddressSpace.smem, alignment=1024)
    mb = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    slot = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)
    if tid < 32:
        p.tcgen05_alloc(slot, max(32, NT * MT), group=p.CTAGroup.CTA_1)
        p.tcgen05_relinquish_alloc_permit(group=p.CTAGroup.CTA_1)
    if tid == 0:
        p.mbarrier_init(mb, 1)
    p.fence_mbarrier_init()
    p.barrier_cta_sync(0)
    tmraw = slot.load()
    tm = p.make_tmem_ptr(tmraw, cutlass.Float32)
    SWZ: cutlass.Constexpr = 4 if BK == 32 else 2
    MASK: cutlass.Constexpr = 24 if BK == 32 else 56
    da = p.Tcgen05SmemDesc.build(sm, leading_byte_offset=16, stride_byte_offset=BK * 16, layout=SWZ)
    db = p.Tcgen05SmemDesc.build(sm.subview(128 * MT * BK), leading_byte_offset=16, stride_byte_offset=BK * 16, layout=SWZ)
    instr = p.Tcgen05InstrDesc.build(a_dtype=X.element_type, b_dtype=W.element_type, c_dtype=cutlass.Float32, m_dim=128, n_dim=NT)
    ar = cutlass.Array(cutlass.Int32, 16 * MT * (BK // 32))
    br = cutlass.Array(cutlass.Int32, (NT // 8) * (BK // 32))
    lane_k = (tid % 16) * 2
    for ks in cutlass.range_constexpr(BK // 32):
        kk = (0) * BK + ks * 32 + (tid % 8) * 4
        for j in cutlass.range_constexpr(8 * MT):
            m = bx * (128 * MT) + tid // 8 + j * 16
            if cutlass.const_expr(ROW):
                n = brow // HO
                oh = brow % HO
                ow = m
            else:
                n = m // (HO * WO)
                oh = m // WO % HO
                ow = m % WO
            kh = kk // (R * CI)
            kw = kk // CI % R
            c = kk % CI
            ih = oh * SH + kh - PH
            iw = ow * SW + kw - PW
            a0, a1 = cutlass.Int32(0), cutlass.Int32(0)
            if (n < N) & (ow < WO) & (kh < R) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI):
                bits = p.load_ext(
                    xp + ((n * HI + ih) * WI + iw) * CI + c,
                    dtype=cutlass.Int32,
                    count=2,
                    cache_modifier=p.LoadCacheModifier.CG if CACHE == 1 else p.LoadCacheModifier.CA,
                )
                a0, a1 = bits[0], bits[1]
            ar[ks * 16 * MT + j * 2], ar[ks * 16 * MT + j * 2 + 1] = a0, a1
        for j in cutlass.range_constexpr(NT // 16):
            oc = by * NT + tid // 8 + j * 16
            b0, b1 = cutlass.Int32(0), cutlass.Int32(0)
            if (oc < CO) & (kk < R * R * CI):
                bits = p.load_ext(wp + oc * R * R * CI + kk, dtype=cutlass.Int32, count=2)
                b0, b1 = bits[0], bits[1]
            br[ks * (NT // 8) + j * 2], br[ks * (NT // 8) + j * 2 + 1] = b0, b1
    for kt in cutlass.range_constexpr((R * R * CI + BK - 1) // BK):
        for ks in cutlass.range_constexpr(BK // 32):
            for j in cutlass.range_constexpr(8 * MT):
                row = tid // 8 + j * 16
                dst = (sm.data_ptr() + row * BK + ks * 32 + (tid % 8) * 4).apply_swizzle(cutlass.Swizzle.from_name("s64b" if BK == 32 else "s128b"))
                p.store_ext(cutlass.Vector.from_elements((ar[ks * 16 * MT + j * 2], ar[ks * 16 * MT + j * 2 + 1]), cutlass.Int32), dst)
            for j in cutlass.range_constexpr(NT // 16):
                row = tid // 8 + j * 16
                dst = (sm.data_ptr() + 128 * MT * BK + row * BK + ks * 32 + (tid % 8) * 4).apply_swizzle(
                    cutlass.Swizzle.from_name("s64b" if BK == 32 else "s128b")
                )
                p.store_ext(cutlass.Vector.from_elements((br[ks * (NT // 8) + j * 2], br[ks * (NT // 8) + j * 2 + 1]), cutlass.Int32), dst)
        p.fence_proxy(p.Proxy.ASYNC_SHARED, space=p.SharedSpace.shared_cta)
        p.barrier_cta_sync(0)
        if tid == 0:
            for mt in cutlass.range_constexpr(MT):
                tmt = p.make_tmem_ptr(tmraw + mt * NT, cutlass.Float32)
                for step in cutlass.range_constexpr(BK // 16):
                    p.tcgen05_mma(
                        p.Tcgen05MMAKind.F16, p.CTAGroup.CTA_1, tmt, da + mt * (128 * BK * 2 // 16) + step * 2, db + step * 2, instr, (kt > 0) | (step > 0)
                    )
            p.tcgen05_commit(mb, group=p.CTAGroup.CTA_1)
        # Register loads overlap the asynchronous tensor-core work; shared memory is reused only after its completion.
        if kt + 1 < (R * R * CI + BK - 1) // BK:
            for ks in cutlass.range_constexpr(BK // 32):
                kk = (kt + 1) * BK + ks * 32 + (tid % 8) * 4
                for j in cutlass.range_constexpr(8 * MT):
                    m = bx * (128 * MT) + tid // 8 + j * 16
                    if cutlass.const_expr(ROW):
                        n = brow // HO
                        oh = brow % HO
                        ow = m
                    else:
                        n = m // (HO * WO)
                        oh = m // WO % HO
                        ow = m % WO
                    kh = kk // (R * CI)
                    kw = kk // CI % R
                    c = kk % CI
                    ih = oh * SH + kh - PH
                    iw = ow * SW + kw - PW
                    a0, a1 = cutlass.Int32(0), cutlass.Int32(0)
                    if (n < N) & (ow < WO) & (kh < R) & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI):
                        bits = p.load_ext(
                            xp + ((n * HI + ih) * WI + iw) * CI + c,
                            dtype=cutlass.Int32,
                            count=2,
                            cache_modifier=p.LoadCacheModifier.CG if CACHE == 1 else p.LoadCacheModifier.CA,
                        )
                        a0, a1 = bits[0], bits[1]
                    ar[ks * 16 * MT + j * 2], ar[ks * 16 * MT + j * 2 + 1] = a0, a1
                for j in cutlass.range_constexpr(NT // 16):
                    oc = by * NT + tid // 8 + j * 16
                    b0, b1 = cutlass.Int32(0), cutlass.Int32(0)
                    if (oc < CO) & (kk < R * R * CI):
                        bits = p.load_ext(wp + oc * R * R * CI + kk, dtype=cutlass.Int32, count=2)
                        b0, b1 = bits[0], bits[1]
                    br[ks * (NT // 8) + j * 2], br[ks * (NT // 8) + j * 2 + 1] = b0, b1
        while not p.mbarrier_try_wait_parity(mb, kt % 2, time_limit=10000000):
            pass
        # The next pre-MMA CTA barrier already prevents barrier-phase overrun.
        if cutlass.const_expr(BARRIER):
            p.barrier_cta_sync(0)
    for mt in cutlass.range_constexpr(MT):
        tmr = p.make_tmem_ptr(tmraw + mt * NT + (tid // 32) * (32 << 16), cutlass.Float32)
        vals = p.tcgen05_ld(p.Tcgen05LdStShape.SHAPE_32X32B, tmr, num=NT).bitcast(cutlass.Float32)
        p.tcgen05_wait(p.Tcgen05Wait.LOAD)
        for j in cutlass.range_constexpr(NT // 8):
            packed = cutlass.Array(cutlass.Int32, 4)
            for k in cutlass.range_constexpr(4):
                oc = by * NT + j * 8 + k * 2
                v0, v1 = vals[j * 8 + k * 2], vals[j * 8 + k * 2 + 1]
                m = bx * 128 * MT + mt * 128 + tid
                if cutlass.const_expr(ROW):
                    m += brow * WO
                if (oc < CO) & (m < N * HO * WO):
                    if cutlass.const_expr(SIDE_SCALE != 0):
                        sb = p.load_ext(sp + m * CO + oc, dtype=cutlass.Int32)
                        sv = cutlass.Vector.from_elements((sb,), cutlass.Int32).bitcast(X.element_type)
                        v0, v1 = p.add_packed_f32x2((v0, v1), (sv[0].to(cutlass.Float32), sv[1].to(cutlass.Float32)), ftz=False, rnd=p.FPRoundingMode.RN)
                    if cutlass.const_expr(BIAS):
                        bb = p.load_ext(bp + oc, dtype=cutlass.Int32)
                        bv = cutlass.Vector.from_elements((bb,), cutlass.Int32).bitcast(X.element_type)
                        v0, v1 = p.add_packed_f32x2((v0, v1), (bv[0].to(cutlass.Float32), bv[1].to(cutlass.Float32)), ftz=False, rnd=p.FPRoundingMode.RN)
                if cutlass.const_expr(RELU):
                    v0, v1 = cute.arch.fmax(v0, cutlass.Float32(0.0)), cute.arch.fmax(v1, cutlass.Float32(0.0))
                packed[k] = cutlass.Vector.from_elements((v0.to(Y.element_type), v1.to(Y.element_type)), Y.element_type).bitcast(cutlass.Int32)[0]
            p.store_ext(
                cutlass.Vector.from_elements((packed[0], packed[1], packed[2], packed[3]), cutlass.Int32),
                sm.data_ptr()
                + mt * 128 * NT
                + ((tid * NT * 2 + j * 16) ^ (((tid * NT * 2 + j * 16) >> 3) & (16 if NT == 16 else (48 if NT == 32 else 112)))) // 2,
            )
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
    p.fence_proxy(p.Proxy.ASYNC_SHARED, space=p.SharedSpace.shared_cta)
    p.barrier_cta_sync(0)
    if tid == 0:
        if cutlass.const_expr(ROW):
            p.cp_async_bulk_tensor_global_shared_cta(TMA_Y.get_ptr(), sm, (by * NT, bx * 128 * MT, brow))
        else:
            p.cp_async_bulk_tensor_global_shared_cta(TMA_Y.get_ptr(), sm, (by * NT, bx * 128 * MT))
        p.cp_async_bulk_commit_group()
    if tid < 32:
        p.tcgen05_dealloc(tm, max(32, NT * MT), group=p.CTAGroup.CTA_1)
    if tid == 0:
        p.cp_async_bulk_wait_group(0, read=True)
    p.barrier_cta_sync(0)


conv_kernel.set_name_prefix("cudnn_conv_unsigned", remove_cutlass_symbol=True)


class Conv:
    def __init__(self, shape, bk, mt, nt=32, row=False, cache=0):
        barrier = False
        n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
        assert groups == 1 and ci % 4 == 0 and ci <= 512 and co % 8 == 0 and r == s and r in (1, 3, 7)
        assert bk in (32, 64) and mt in (1, 2)
        assert nt in (16, 32, 64)
        self.nt = nt
        self.output_m = n * ho * wo
        self.co = co
        self.tile_m = 128 * mt
        self.row = row
        self.wo = wo
        self.rows = n * ho
        self.args = n, ci, co, hi, wi, ho, wo, r, sh, sw, ph, pw, bias, side, relu, nt, row, bk, mt, cache, barrier
        self.grid = (
            ((wo + 128 * mt - 1) // (128 * mt), n * ho, (co + nt - 1) // nt) if row else ((n * ho * wo + 128 * mt - 1) // (128 * mt), (co + nt - 1) // nt, 1)
        )

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, b: cute.Tensor, side: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        if cutlass.const_expr(self.row):
            desc = cexp.create_tensor_map_tiled(
                global_address=y.iterator.toint(),
                dtype=y.element_type,
                global_dims=[self.co, self.wo, self.rows],
                global_strides=[self.co // 8, self.co * self.wo // 8],
                box_dims=[self.nt, self.tile_m, 1],
                swizzle=cexp.TensorMapSwizzle.s32b if self.nt == 16 else (cexp.TensorMapSwizzle.s64b if self.nt == 32 else cexp.TensorMapSwizzle.s128b),
            )
        else:
            desc = cexp.create_tensor_map_tiled(
                global_address=y.iterator.toint(),
                dtype=y.element_type,
                global_dims=[self.co, self.output_m],
                global_strides=[self.co // 8],
                box_dims=[self.nt, self.tile_m],
                swizzle=cexp.TensorMapSwizzle.s32b if self.nt == 16 else (cexp.TensorMapSwizzle.s64b if self.nt == 32 else cexp.TensorMapSwizzle.s128b),
            )
        conv_kernel(x, w, b, y, side, desc, *self.args).launch(grid=self.grid, block=(128, 1, 1), stream=stream)


def make_runner(tensors, shape, config=(32, 2, 0, False)):
    from prototype_contract import validate

    validate(tensors, shape)
    import torch

    assert torch.cuda.get_device_capability(tensors[0].device)[0] == 10

    def args(t):
        return [from_dlpack(v, assumed_align=16) for v in t]

    compiled = cute.compile(Conv(shape, *config), *args(tensors), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def run(t):
        compiled(*args(t), cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    run.compiled = compiled
    return run
