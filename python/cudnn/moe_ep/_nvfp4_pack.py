# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared reduction-axis FP4 packing, including direct feature-to-token requantization."""

import cutlass
from cutlass import cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cuda.bindings import driver as cuda
import torch

from cudnn._cutlass_compat import AddressSpace, SmemAllocator
from cudnn.frost.tile_dsl.pointwise import div_rn_f32, opaque_f32_bits
from cudnn.quantize.nvfp4_training.primitives import pack_e2m1_16_rn, pack_e2m1_16_sr, philox4x32_7, raw_amax_16, rht16_inplace, st_global_u32

DEFAULT_RHT_SIGN_MASK = 0xB4D2
from ._math import NVFP4_INVERSE_SPLIT

# Keep FP32 6.0 in a register for div.rn.f32 on CuTeDSL 4.7.
_FP4_MAX_BITS = 0x40C00000


@cute.jit
def _forward_scale(amax, encode, bf16_input: cutlass.Constexpr):
    # Split scaling above NVFP4_INVERSE_SPLIT so encode * rcp_approx(scale) never
    # saturates/overflows before scaling tiny activations, while matching TRT-LLM
    # bit-for-bit across the normal range.
    split_norm = encode > cutlass.Float32(NVFP4_INVERSE_SPLIT)
    pre_scale = cutlass.select_(split_norm, cutlass.Float32(512.0), cutlass.Float32(1.0))
    eff_enc = cutlass.select_(split_norm, encode * cutlass.Float32(1.0 / 512.0), encode)
    if cutlass.const_expr(bf16_input):
        rcp6 = cute.arch.rcp_approx(cutlass.Float32(6.0))
        scaled_max = cutlass.select_(
            split_norm,
            (amax * cutlass.Float32(512.0)) * (eff_enc * rcp6),
            encode * (amax * rcp6),
        )
    else:
        scaled_max = cutlass.select_(
            split_norm,
            (amax * cutlass.Float32(512.0)) * eff_enc * cutlass.Float32(1.0 / 6.0),
            (amax * cutlass.Float32(1.0 / 6.0)) * encode,
        )
    rounded = cutlass.Float32(cute.math.min(scaled_max, cutlass.Float32(448))).to(cutlass.Float8E4M3FN)
    scale = rounded.to(cutlass.Float32)
    inv = cutlass.Float32(0)
    if scale != cutlass.Float32(0):
        inv = cute.arch.fmin(eff_enc * cute.arch.rcp_approx(scale), cutlass.Float32(3.4028234663852886e38))
    return rounded, pre_scale, inv


@cute.jit
def _dequant_e2m1_lut_fill(lut_one, lut_1p5, source_norm, tid):
    """Fill a 128-entry CTA SMEM LUT mapping positive E4M3FN byte -> (bs/norm, 1.5*bs/norm)."""
    bs = tid.to(cutlass.Uint8).bitcast(cutlass.Float8E4M3FN).to(cutlass.Float32)
    lut_one[tid] = div_rn_f32(bs, source_norm)
    lut_1p5[tid] = div_rn_f32(cutlass.Float32(1.5) * bs, source_norm)


@cute.jit
def _dequant_e2m1_block_lut(src_vals, dst_vals, bs_u8, lut_one, lut_1p5, count: cutlass.Constexpr):
    """Dequantize E2M1 FP32 register values using the per-tile E4M3FN division LUT (bitwise identical)."""
    idx = (bs_u8 & cutlass.Uint8(0x7F)).to(cutlass.Int32)
    one = lut_one[idx]
    one_and_half = lut_1p5[idx]
    if (bs_u8 & cutlass.Uint8(0x80)) != cutlass.Uint8(0):
        one = -one
        one_and_half = -one_and_half
    bits = cute.recast_tensor(src_vals, cutlass.Uint32)
    for j in cutlass.range_constexpr(0, count, 2):
        w0 = bits[j]
        w1 = bits[j + 1]
        f0 = cutlass.select_((w0 & cutlass.Uint32(0x00400000)) != cutlass.Uint32(0), one_and_half, one)
        f1 = cutlass.select_((w1 & cutlass.Uint32(0x00400000)) != cutlass.Uint32(0), one_and_half, one)
        p0 = (w0 & cutlass.Uint32(0xFFBFFFFF)).bitcast(cutlass.Float32)
        p1 = (w1 & cutlass.Uint32(0xFFBFFFFF)).bitcast(cutlass.Float32)
        dst_vals[j], dst_vals[j + 1] = cute.arch.mul_packed_f32x2((p0, p1), (f0, f1), rnd="rn", ftz=False)


@cute.jit
def _dequant_e2m1_block(vals, block_scale, source_norm, count: cutlass.Constexpr):
    """Dequantize E2M1 float32 register values in the exact (v * block_scale) / source_norm order."""
    if source_norm == 1.0:
        bs2 = (block_scale, block_scale)
        for j in cutlass.range_constexpr(0, count, 2):
            vals[j], vals[j + 1] = cute.arch.mul_packed_f32x2((vals[j], vals[j + 1]), bs2, rnd="rn", ftz=False)
    elif source_norm >= cutlass.Float32(2.0**-110) and source_norm <= cutlass.Float32(2.0**110):
        # All nonzero E2M1 magnitudes are 1 or 1.5 times a power of two.
        # Every nonzero decoded E4M3/E2M1 product here is normal and finite,
        # so power-of-two scaling commutes with RN.
        one = div_rn_f32(block_scale, source_norm)
        one_and_half = div_rn_f32(1.5 * block_scale, source_norm)
        # E2M1 has only one fraction bit. Clearing it in the FP32
        # representation leaves the signed power of two (or signed zero).
        bits = cute.recast_tensor(vals, cutlass.Uint32)
        for j in cutlass.range_constexpr(0, count, 2):
            w0 = bits[j]
            w1 = bits[j + 1]
            f0 = cutlass.select_((w0 & cutlass.Uint32(0x00400000)) != cutlass.Uint32(0), one_and_half, one)
            f1 = cutlass.select_((w1 & cutlass.Uint32(0x00400000)) != cutlass.Uint32(0), one_and_half, one)
            p0 = (w0 & cutlass.Uint32(0xFFBFFFFF)).bitcast(cutlass.Float32)
            p1 = (w1 & cutlass.Uint32(0xFFBFFFFF)).bitcast(cutlass.Float32)
            vals[j], vals[j + 1] = cute.arch.mul_packed_f32x2((p0, p1), (f0, f1), rnd="rn", ftz=False)
    else:
        for j in cutlass.range_constexpr(count):
            vals[j] = div_rn_f32(vals[j] * block_scale, source_norm)


@cute.jit
def _roundtrip_nvfp4_16(vals, fc1_enc):
    """Apply forward feature-axis NVFP4 quantization+dequantization to a 16-element register vector."""
    amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
    rounded, pre_scale, inv = _forward_scale(amax, fc1_enc, False)
    packed = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
    packed.store(((vals.load() * pre_scale) * inv).to(cutlass.Float4E2M1FN))
    vals.store(packed.load().to(cutlass.Float32))
    _dequant_e2m1_block(vals, rounded.to(cutlass.Float32), fc1_enc, 16)


@cute.jit
def _roundtrip_nvfp4_4lane(av, fc1_enc, *, use_lut=None, lut_one=None, lut_1p5=None):
    """Apply forward 16-element feature-axis NVFP4 round-trip across 4 consecutive warp lanes (4 values/lane)."""
    blk_max = cute.math.abs(av.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
    blk_max = cute.math.max(blk_max, cute.arch.shuffle_sync_bfly(blk_max, offset=1, mask=-1, mask_and_clamp=31))
    blk_max = cute.math.max(blk_max, cute.arch.shuffle_sync_bfly(blk_max, offset=2, mask=-1, mask_and_clamp=31))
    rounded, pre_scale, inv = _forward_scale(blk_max, fc1_enc, False)
    # Float4E2M1FN vectors require 32-bit alignment (8 elements) in CuTeDSL.
    v8 = cute.make_rmem_tensor((8,), cutlass.Float32)
    pre2 = (pre_scale, pre_scale)
    inv2 = (inv, inv)
    for j in cutlass.range_constexpr(0, 4, 2):
        t0, t1 = cute.arch.mul_packed_f32x2((av[j], av[j + 1]), pre2, rnd="rn", ftz=False)
        v8[j], v8[j + 1] = cute.arch.mul_packed_f32x2((t0, t1), inv2, rnd="rn", ftz=False)
        v8[j + 4] = cutlass.Float32(0.0)
        v8[j + 5] = cutlass.Float32(0.0)
    packed = cute.make_rmem_tensor((8,), cutlass.Float4E2M1FN)
    packed.store(v8.load().to(cutlass.Float4E2M1FN))
    deq8 = cute.make_rmem_tensor((8,), cutlass.Float32)
    deq8.store(packed.load().to(cutlass.Float32))
    if cutlass.const_expr(lut_one is not None):
        if use_lut:
            _dequant_e2m1_block_lut(deq8, av, rounded.bitcast(cutlass.Uint8), lut_one, lut_1p5, 4)
        elif fc1_enc == cutlass.Float32(1.0):
            bs = rounded.to(cutlass.Float32)
            bs2 = (bs, bs)
            av[0], av[1] = cute.arch.mul_packed_f32x2((deq8[0], deq8[1]), bs2, rnd="rn", ftz=False)
            av[2], av[3] = cute.arch.mul_packed_f32x2((deq8[2], deq8[3]), bs2, rnd="rn", ftz=False)
        else:
            bs = rounded.to(cutlass.Float32)
            for j in cutlass.range_constexpr(4):
                av[j] = div_rn_f32(deq8[j] * bs, fc1_enc)
    else:
        _dequant_e2m1_block(deq8, rounded.to(cutlass.Float32), fc1_enc, 4)
        for j in cutlass.range_constexpr(4):
            av[j] = deq8[j]


@cute.jit
def _backward_payload(
    values,
    encode,
    scale,
    *,
    sr: cutlass.Constexpr = False,
    rng_state=None,
    c0: cutlass.Uint32 = cutlass.Uint32(0),
    c1: cutlass.Uint32 = cutlass.Uint32(0),
    k1_const: cutlass.Constexpr = 0x13579BDF,
):
    if encode > cutlass.Float32(NVFP4_INVERSE_SPLIT):
        # Keep the reciprocal finite even at the smallest E4M3 scale.
        encode = encode * cutlass.Float32(1.0 / 512.0)
        scale512 = (cutlass.Float32(512.0), cutlass.Float32(512.0))
        for j in cutlass.range_constexpr(0, 16, 2):
            values[j], values[j + 1] = cute.arch.mul_packed_f32x2((values[j], values[j + 1]), scale512, rnd="rn", ftz=False)
    inv = cutlass.Float32(0)
    if scale > 0.0:
        inv = cute.arch.fmin(encode * cute.arch.rcp_approx(scale), cutlass.Float32(3.4028234663852886e38))
    if cutlass.const_expr(sr):
        seed = rng_state[0].bitcast(cutlass.Uint32)
        off = rng_state[1].bitcast(cutlass.Uint32)
        r0, r1, r2, r3 = philox4x32_7(c0, c1, off, cutlass.Uint32(0), seed, k1_const)
        return pack_e2m1_16_sr(values, inv, r0, r1, r2, r3)
    return pack_e2m1_16_rn(values, inv)


class PackTile:
    def __init__(
        self,
        width,
        dtype,
        token_axis,
        dequantize,
        *,
        forward=False,
        tiles=1,
        stochastic_rounding: bool = False,
        rht: bool = False,
        rht_sign_mask: int = DEFAULT_RHT_SIGN_MASK,
        philox_key: int | None = None,
    ):
        self.width = width
        self.tiles = tiles
        self.forward = forward
        self.bf16_input = dtype == torch.bfloat16
        self.token_axis = token_axis
        self.dequantize = dequantize
        self.sr = stochastic_rounding and not forward
        self.rht = rht and token_axis and not forward
        self.rht_sign_mask = rht_sign_mask
        self.philox_key = (0x31415926 if token_axis else 0x27182818) if philox_key is None else int(philox_key)
        self.rows, self.k = (width, 256) if token_axis else (256, width)

        def fake(dt, *shape):
            return make_fake_compact_tensor(dt, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=4)

        self._zero_base = None
        input_type = cutlass.Uint8 if dequantize else cutlass.BFloat16 if dtype == torch.bfloat16 else cutlass.Float32
        self.launch = cute.compile(
            self,
            fake(input_type, tiles * 256, width // 2 if dequantize else width),
            fake(cutlass.Float8E4M3FN, tiles * 256, width // 16) if dequantize else None,
            fake(cutlass.Float32, tiles) if dequantize else None,
            fake(cutlass.Float32, 1),
            fake(cutlass.Int64, tiles * self.rows, self.k // 16),
            fake(cutlass.Float8E4M3FN, tiles * self.rows, self.k // 16),
            fake(cutlass.Int32, 2) if self.sr else None,
            fake(cutlass.Int64, 1) if self.sr else None,
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def quantize(
        self, x: cute.Tensor, source_sf, source_norm, norm: cute.Tensor, payload: cute.Tensor, sf: cute.Tensor, rng_state, tile_base, tile_offset: cutlass.Int32
    ):
        group = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        tile = cute.arch.block_idx()[1]
        if group < self.rows * (self.k // 16):
            if cutlass.const_expr(self.token_axis and self.width % 32 == 0):
                # A warp reads adjacent features of each route. Each lane owns
                # one 16-route reduction, preserving the scalar rounding order.
                row = (group // (32 * 16)) * 32 + group % 32
                block = (group // 32) % 16
            else:
                row = group // (self.k // 16)
                block = group % (self.k // 16)
            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
            for i in cutlass.range_constexpr(16):
                col = block * 16 + i
                r, c = (col, row) if cutlass.const_expr(self.token_axis) else (row, col)
                r += tile * 256
                if cutlass.const_expr(self.dequantize):
                    byte = x[r, c // 2].to(cutlass.Int32)
                    nibble = (byte >> ((c % 2) * 4)) & 15
                    exp = (nibble & 7) >> 1
                    v = (nibble & 1).to(cutlass.Float32) * 0.5
                    if exp != 0:
                        v = ((2 + (nibble & 1)) * (1 << exp)).to(cutlass.Float32) * 0.25
                    if nibble >= 8:
                        v = -v
                    v = v * source_sf[r, c // 16].to(cutlass.Float32)
                    if source_norm[tile] != 1.0:
                        v = div_rn_f32(v, source_norm[tile])
                else:
                    v = x[r, c].to(cutlass.Float32)
                vals[i] = v
            if cutlass.const_expr(self.rht):
                rht16_inplace(vals, self.rht_sign_mask)
            amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
            encode = norm[0]
            if cutlass.const_expr(self.forward):
                rounded, pre_scale, inv = _forward_scale(amax, encode, self.bf16_input)
                packed = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
                packed.store(((vals.load() * pre_scale) * inv).to(cutlass.Float4E2M1FN))
                word = cute.recast_tensor(packed, cutlass.Int64)[0]
            else:
                rounded = cutlass.Float32(cute.math.min(div_rn_f32(amax * encode, opaque_f32_bits(_FP4_MAX_BITS)), cutlass.Float32(448))).to(
                    cutlass.Float8E4M3FN
                )
                global_tile = (tile_base[0].to(cutlass.Int32) + tile_offset + tile) if cutlass.const_expr(self.sr) else (tile_offset + tile)
                word = _backward_payload(
                    vals,
                    encode,
                    rounded.to(cutlass.Float32),
                    sr=self.sr,
                    rng_state=rng_state,
                    c0=group.to(cutlass.Uint32),
                    c1=global_tile.to(cutlass.Uint32),
                    k1_const=self.philox_key,
                )
            row += tile * self.rows
            sf[row, block] = rounded
            payload[row, block] = word

    quantize.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        source_sf,
        source_norm,
        norm: cute.Tensor,
        payload: cute.Tensor,
        sf: cute.Tensor,
        rng_state,
        tile_base,
        tile_offset: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        groups = self.rows * self.k // 16
        self.quantize(x, source_sf, source_norm, norm, payload, sf, rng_state, tile_base, tile_offset).launch(
            grid=((groups + 127) // 128, self.tiles, 1), block=(128, 1, 1), stream=stream
        )

    def run(self, x, norm, data, sf, *, source_sf=None, source_norm=None, rng_state=None, tile_base=None, tile_offset: int = 0):
        base_arg = None
        if self.sr:
            if tile_base is None:
                if self._zero_base is None or self._zero_base.device != x.device:
                    self._zero_base = torch.zeros((1,), dtype=torch.int64, device=x.device)
                base_arg = self._zero_base
            else:
                base_arg = tile_base.reshape(1)
        self.launch(
            x,
            source_sf,
            source_norm,
            norm.reshape(1),
            data.view(torch.int64).view(self.tiles * self.rows, -1),
            sf.view(self.tiles * self.rows, -1),
            rng_state if self.sr else None,
            base_arg,
            int(tile_offset),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


@cute.jit
def _gate_values(g, u, limit: cutlass.Constexpr):
    if cutlass.const_expr(limit is not None):
        g = cute.math.min(g, cutlass.Float32(limit))
        u = cute.math.max(cute.math.min(u, cutlass.Float32(limit)), cutlass.Float32(-limit))
    exponent = cute.math.exp2(g * cutlass.Float32(-1.4426950408889634), fastmath=True)
    sigmoid = cute.arch.rcp_approx(cutlass.Float32(1) + exponent)
    return g, u, sigmoid


@cute.jit
def _swiglu_grad_and_act(g, u, grad, prob, total, limit: cutlass.Constexpr):
    gc, uc, sigmoid = _gate_values(g, u, limit)
    silu = gc * sigmoid
    act = (uc * gc) * sigmoid
    ds = grad * prob
    total += grad * act
    dg = (ds * uc) * (sigmoid + silu * (1.0 - sigmoid))
    du = ds * silu
    if cutlass.const_expr(limit is not None):
        if g > limit:
            dg = cutlass.Float32(0.0)
        if cute.math.abs(u) > limit:
            du = cutlass.Float32(0.0)
    return dg, du, act * prob, total


@cute.jit
def _swiglu_grad_and_act_x2(g0, g1, u0, u1, grad0, grad1, prob, total, limit: cutlass.Constexpr):
    """Vectorized 2-element SwiGLU backward + activation using packed f32x2 ops."""
    gc0, gc1, uc0, uc1 = g0, g1, u0, u1
    if cutlass.const_expr(limit is not None):
        lim = cutlass.Float32(limit)
        gc0 = cute.math.min(g0, lim)
        gc1 = cute.math.min(g1, lim)
        uc0 = cute.math.max(cute.math.min(u0, lim), -lim)
        uc1 = cute.math.max(cute.math.min(u1, lim), -lim)
    neg_log2e = (cutlass.Float32(-1.4426950408889634), cutlass.Float32(-1.4426950408889634))
    eg0, eg1 = cute.arch.mul_packed_f32x2((gc0, gc1), neg_log2e, rnd="rn", ftz=False)
    e0 = cute.math.exp2(eg0, fastmath=True)
    e1 = cute.math.exp2(eg1, fastmath=True)
    d0, d1 = cute.arch.add_packed_f32x2((cutlass.Float32(1.0), cutlass.Float32(1.0)), (e0, e1), rnd="rn", ftz=False)
    sig0 = cute.arch.rcp_approx(d0)
    sig1 = cute.arch.rcp_approx(d1)
    silu0, silu1 = cute.arch.mul_packed_f32x2((gc0, gc1), (sig0, sig1), rnd="rn", ftz=False)
    ug0, ug1 = cute.arch.mul_packed_f32x2((uc0, uc1), (gc0, gc1), rnd="rn", ftz=False)
    act0, act1 = cute.arch.mul_packed_f32x2((ug0, ug1), (sig0, sig1), rnd="rn", ftz=False)
    prob2 = (prob, prob)
    ds0, ds1 = cute.arch.mul_packed_f32x2((grad0, grad1), prob2, rnd="rn", ftz=False)
    ga0, ga1 = cute.arch.mul_packed_f32x2((grad0, grad1), (act0, act1), rnd="rn", ftz=False)
    total = total + ga0 + ga1
    om0, om1 = cute.arch.sub_packed_f32x2((cutlass.Float32(1.0), cutlass.Float32(1.0)), (sig0, sig1), rnd="rn", ftz=False)
    der0, der1 = cute.arch.fma_packed_f32x2((silu0, silu1), (om0, om1), (sig0, sig1), rnd="rn", ftz=False)
    dsu0, dsu1 = cute.arch.mul_packed_f32x2((ds0, ds1), (uc0, uc1), rnd="rn", ftz=False)
    dg0, dg1 = cute.arch.mul_packed_f32x2((dsu0, dsu1), (der0, der1), rnd="rn", ftz=False)
    du0, du1 = cute.arch.mul_packed_f32x2((ds0, ds1), (silu0, silu1), rnd="rn", ftz=False)
    ap0, ap1 = cute.arch.mul_packed_f32x2((act0, act1), prob2, rnd="rn", ftz=False)
    if cutlass.const_expr(limit is not None):
        lim = cutlass.Float32(limit)
        if g0 > lim:
            dg0 = cutlass.Float32(0.0)
        if g1 > lim:
            dg1 = cutlass.Float32(0.0)
        if cute.math.abs(u0) > lim:
            du0 = cutlass.Float32(0.0)
        if cute.math.abs(u1) > lim:
            du1 = cutlass.Float32(0.0)
    return dg0, dg1, du0, du1, ap0, ap1, total


@cute.jit
def _swiglu_grad(g, u, grad, prob, total, limit: cutlass.Constexpr):
    dg, du, _, total = _swiglu_grad_and_act(g, u, grad, prob, total, limit)
    return dg, du, total


class SwiGLUForward:
    def __init__(self, width, limit, device):
        self.width, self.limit = width, limit
        self.result = torch.empty((256, width), dtype=torch.float32, device=device)

        def fake(*shape):
            return make_fake_compact_tensor(cutlass.Float32, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=4)

        self.launch = cute.compile(
            self, fake(256, 2 * width), fake(256), fake(256, width), make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi"
        )

    @cute.kernel
    def kernel(self, pre: cute.Tensor, p: cute.Tensor, result: cute.Tensor):
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        row, col = index // self.width, index % self.width
        g, u, sigmoid = _gate_values(pre[row, col], pre[row, self.width + col], self.limit)
        result[row, col] = ((u * g) * sigmoid) * p[row]

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, pre: cute.Tensor, p: cute.Tensor, result: cute.Tensor, stream: cuda.CUstream):
        self.kernel(pre, p, result).launch(grid=(256 * self.width // 128, 1, 1), block=(128, 1, 1), stream=stream)

    def run(self, pre, p):
        self.launch(pre, p, self.result, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return self.result


class SwiGLUBackward:
    """One CTA per route reduces intermediate-dimension partials in chunk order."""

    def __init__(self, width, limit, device, rows=256, *, record_field=None, fields=0):
        self.width, self.limit = width, limit
        self.rows, self.field = rows, record_field
        self.bound = record_field is not None
        self.chunks = (width + 255) // 256
        self.warps = min(8, self.chunks)
        self.dgu = torch.empty((rows, 2 * width), dtype=torch.float32, device=device)

        def fake(dtype, *shape):
            return make_fake_compact_tensor(dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=4)

        f = cutlass.Float32
        self.launch = cute.compile(
            self,
            fake(cutlass.Int64, fields) if self.bound else fake(f, rows, 2 * width),
            fake(f, rows, width),
            fake(f, rows),
            fake(cutlass.Int64, rows),
            fake(f, rows, 2 * width),
            fake(f, rows),
            fake(cutlass.Int64, 1) if self.bound else None,
            cutlass.Int32(0),
            fake(f, 1) if self.bound else None,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, pre, da, p, slots, dgu, dp, base, offset, divisor):
        row = cute.arch.block_idx()[0]
        warp = cute.arch.thread_idx()[0] // 32
        lane = cute.arch.lane_idx()
        parts = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout(self.chunks), byte_alignment=4)
        valid_row = slots[row] >= cutlass.Int64(0)
        if cutlass.const_expr(self.bound):
            start = (base[0] + offset) * 256 * 2 * self.width
            ptr = cute.make_ptr(cutlass.Float32, pre[self.field], AddressSpace.gmem) + start
            preact = cute.make_tensor(ptr, cute.make_layout((self.rows, 2 * self.width), stride=(2 * self.width, 1)))
        else:
            preact = pre
        for group in cutlass.range_constexpr((self.chunks + self.warps - 1) // self.warps):
            chunk = group * self.warps + warp
            if chunk < self.chunks:
                total = cutlass.Float32(0)
                for col_group in cutlass.range_constexpr(8):
                    col = chunk * 256 + col_group * 32 + lane
                    if col < self.width:
                        dg = cutlass.Float32(0.0)
                        du = cutlass.Float32(0.0)
                        if valid_row:
                            g = preact[row, col]
                            u = preact[row, col + self.width]
                            grad = da[row, col]
                            if cutlass.const_expr(self.bound):
                                if divisor[0] != 1.0:
                                    grad = div_rn_f32(grad, divisor[0])
                            dg, du, total = _swiglu_grad(g, u, grad, p[row], total, self.limit)
                        dgu[row, col] = dg
                        dgu[row, col + self.width] = du
                total = cute.arch.warp_reduction_sum(total)
                if lane == 0:
                    parts[chunk] = total
        cute.arch.sync_threads()
        if cute.arch.thread_idx()[0] == 0:
            result = parts[0]
            for c in cutlass.range_constexpr(1, self.chunks):
                result += parts[c]
            dp[row] = result

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        pre: cute.Tensor,
        da: cute.Tensor,
        p: cute.Tensor,
        slots: cute.Tensor,
        dgu: cute.Tensor,
        dp: cute.Tensor,
        base,
        offset: cutlass.Int32,
        divisor,
        stream: cuda.CUstream,
    ):
        self.kernel(pre, da, p, slots, dgu, dp, base, offset, divisor).launch(grid=(self.rows, 1, 1), block=(self.warps * 32, 1, 1), stream=stream)

    def run(self, pre, da, p, dp, slots, base=None, offset=0, divisor=None):
        self.launch(pre, da, p, slots, self.dgu, dp, base, offset, divisor, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return self.dgu


@cute.jit
def _encode_block(
    values,
    norm,
    *,
    sr: cutlass.Constexpr = False,
    rht: cutlass.Constexpr = False,
    rht_sign_mask: cutlass.Constexpr = DEFAULT_RHT_SIGN_MASK,
    rng_state=None,
    c0: cutlass.Uint32 = cutlass.Uint32(0),
    c1: cutlass.Uint32 = cutlass.Uint32(0),
    k1_const: cutlass.Constexpr = 0x13579BDF,
    precomputed_amax=None,
):
    if cutlass.const_expr(rht):
        rht16_inplace(values, rht_sign_mask)
    if cutlass.const_expr(precomputed_amax is not None):
        maximum = precomputed_amax
    else:
        maximum = cute.math.abs(values.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
    scale = cutlass.Float32(cute.math.min((maximum * norm) * cute.arch.rcp_approx(cutlass.Float32(6.0)), cutlass.Float32(448))).to(cutlass.Float8E4M3FN)
    return _backward_payload(values, norm, scale.to(cutlass.Float32), sr=sr, rng_state=rng_state, c0=c0, c1=c1, k1_const=k1_const), scale


@cute.jit
def _stage_vectors(raw, sm, tid, width: cutlass.Constexpr):
    # Interleave the eight feature groups at 16-byte granularity. Both the
    # producer's vector stores and the transposed reader access adjacent banks.
    for v in cutlass.range_constexpr(16 // width):
        at = tid // 8 * 128 + (v * 8 + tid % 8) * width
        segment = cute.make_tensor(raw.iterator + v * width, cute.make_layout(width))
        cute.autovec_copy(segment, cute.make_tensor((sm.iterator + at).align(16), cute.make_layout(width)))


@cute.jit
def _staged_channel(tid, width: cutlass.Constexpr):
    return (tid // width % 8) * 16 + (tid // (8 * width)) * width + tid % width


class DualPack:
    """Build feature- and token-axis packs from local, peer, or SwiGLU gradient inputs."""

    def __init__(
        self,
        width,
        rows,
        dtype,
        device,
        bindings,
        data_name,
        sf_name,
        *,
        activation=None,
        peers=None,
        masked=False,
        persistent=False,
        stochastic_rounding: bool = False,
        rht_wgrad: bool = False,
        rht_sign_mask: int = DEFAULT_RHT_SIGN_MASK,
        local_pre: bool = False,
        fused_grouped_a: bool = False,
        fused_grouped_out: bool = False,
        windowed_grouped: bool = False,
    ):
        self.masked = masked
        self.persistent = persistent
        self.sr = stochastic_rounding
        self.rht_wgrad = rht_wgrad
        self.rht_sign_mask = rht_sign_mask
        self.local_pre = local_pre
        self.fused_grouped_a = bool(fused_grouped_a and local_pre)
        self.fused_grouped_out = bool(fused_grouped_out)
        self.windowed_grouped = bool(windowed_grouped)
        self.width, self.rows = width, rows
        self.padded_width = (width + 127) // 128 * 128
        self.padded_inner = ((width // 2) + 127) // 128 * 128
        self.data_field = bindings.names.index(data_name)
        self.scale_field = bindings.names.index(sf_name)
        self.fc2_a_field = bindings.names.index("fc2_a") if self.local_pre else -1
        self.fc2_sfa_field = bindings.names.index("fc2_sfa") if self.local_pre else -1
        # Distinct per-(operand, axis) Philox keys so batched dY (fc2_b) and dGU (fc1_b)
        # never reuse identical SR draws when H == 2 * I and I % 256 != 0.
        if data_name == "fc1_b":
            self.philox_feat_key = 0x13579BDF
            self.philox_tok_key = 0x2468ACE0
        else:
            self.philox_feat_key = 0x5A5AA5A5
            self.philox_tok_key = 0xA5A55A5A
        self.dtype = cutlass.BFloat16 if dtype == torch.bfloat16 else cutlass.Float32
        self.vector = 8 if dtype == torch.bfloat16 else 4
        blocks = (width + 63) // 64
        self.payload = torch.empty((rows, width // 2), dtype=torch.uint8, device=device)
        allocate_scales = torch.zeros if width % 64 else torch.empty
        self.sf = allocate_scales((1, rows // 128, blocks, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device)

        def flat(dt, size, align=16):
            return make_fake_compact_tensor(dt, (size,), stride_order=(0,), assumed_align=align)

        rng_fake = make_fake_compact_tensor(cutlass.Int32, (2,), stride_order=(0,), assumed_align=4) if self.sr else None
        elements = rows * width
        if activation is not None:
            self.limit, self.pre_field, fields = activation
            self.chunks = width // 512
            self.partials = torch.empty((rows, self.chunks), dtype=torch.float32, device=device)
            self.fn = cute.compile(
                self.swiglu,
                flat(cutlass.Float32, elements) if self.local_pre else flat(cutlass.Int64, fields),
                flat(cutlass.Float32, elements // 2),
                flat(cutlass.Float32, rows),
                flat(cutlass.Int64, rows, align=8),
                make_fake_compact_tensor(cutlass.Float32, (1,), stride_order=(0,), assumed_align=4),
                flat(cutlass.Float32, 1),
                flat(cutlass.Int64, elements // 16),
                flat(cutlass.Float8E4M3FN, self.sf.numel()),
                flat(cutlass.Int64, bindings.count),
                flat(cutlass.Int64, 2 if masked else 1),
                cutlass.Int32(0),
                flat(cutlass.Float32, rows * self.chunks),
                flat(cutlass.Float32, rows),
                rng_fake,
                flat(cutlass.Int64, rows // 256, align=8) if (self.local_pre or self.fused_grouped_out) else None,
                flat(cutlass.Float32, cute.sym_int(), align=4) if self.local_pre else None,
                flat(cutlass.Float32, cute.sym_int(), align=4) if self.local_pre else None,
                flat(cutlass.Float32, 1, align=4) if self.local_pre else None,
                cutlass.Int32(0),
                flat(cutlass.Int64, cute.sym_int(), align=16) if self.fused_grouped_a else None,
                flat(cutlass.Uint8, cute.sym_int(), align=16) if self.fused_grouped_a else None,
                flat(cutlass.Int64, cute.sym_int(), align=16) if self.fused_grouped_out else None,
                flat(cutlass.Uint8, cute.sym_int(), align=16) if self.fused_grouped_out else None,
                flat(cutlass.Int32, cute.sym_int(), align=4) if (self.fused_grouped_a or self.fused_grouped_out) else None,
                make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )
            return
        peer_args = ()
        if peers is not None:
            ranks, self.tokens, self.top_k = peers
            peer_args = (flat(cutlass.Int64, rows), flat(cutlass.Float32, rows))
        self.fn = cute.compile(
            self,
            flat(self.dtype, elements) if peers is None else flat(cutlass.Int64, ranks),
            flat(cutlass.Float32, 1),
            flat(cutlass.Int64, elements // 16),
            flat(cutlass.Float8E4M3FN, self.sf.numel()),
            flat(cutlass.Int64, bindings.count),
            flat(cutlass.Int64, 2 if masked else 1),
            cutlass.Int32(0),
            cutlass.Int32(1024),
            rng_fake,
            flat(cutlass.Int64, cute.sym_int(), align=16) if self.fused_grouped_out else None,
            flat(cutlass.Uint8, cute.sym_int(), align=16) if self.fused_grouped_out else None,
            flat(cutlass.Int64, rows // 256, align=8) if self.fused_grouped_out else None,
            flat(cutlass.Int32, cute.sym_int(), align=4) if self.fused_grouped_out else None,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            *peer_args,
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def swiglu_pack(
        self,
        pre,
        da,
        prob,
        slots,
        divisor,
        norm,
        feature,
        fs,
        table,
        base,
        offset,
        partials,
        rng_state,
        recomp_experts,
        recomp_alpha,
        recomp_fc1_norm,
        a_norm,
        interleaved_pre: cutlass.Int32,
        grouped_b_data,
        grouped_b_sf,
        grouped_a_data,
        grouped_a_sf,
        group_ends,
    ):
        rb, chunk, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = cute.arch.lane_idx()
        row = rb * 16 + warp
        inner = self.width // 2
        tile_base = base[0] + offset
        if cutlass.const_expr(self.local_pre):
            pre_ptr = pre.iterator + row * self.width
        else:
            pre_ptr = cute.make_ptr(cutlass.Float32, pre[self.pre_field], AddressSpace.gmem)
            pre_ptr = pre_ptr + (tile_base * 256 + row) * self.width
        pitch = 260
        smem = SmemAllocator()
        slabs = 3 if self.local_pre else 2
        sm = smem.allocate_tensor(cutlass.Float32, cute.make_layout(slabs * 16 * pitch), byte_alignment=16)
        if cutlass.const_expr(self.local_pre):
            lut_one = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
            lut_1p5 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        active = True
        if cutlass.const_expr(self.masked):
            active = tile_base + rb // 16 < base[1]
        if active:
            div_val = divisor[0]
            use_inv_div = (div_val != cutlass.Float32(1.0)) & (div_val >= cutlass.Float32(2.0**-110)) & (div_val <= cutlass.Float32(2.0**110))
            inv_div = div_rn_f32(cutlass.Float32(1.0), div_val) if use_inv_div else cutlass.Float32(1.0)
            norm_val = norm[0]
            p_row = prob[row]
            valid_row = slots[row] >= cutlass.Int64(0)
            total = cutlass.Float32(0)
            if cutlass.const_expr(self.local_pre):
                e_tile = recomp_experts[rb // 16].to(cutlass.Int32)
                a_scale = recomp_alpha[e_tile]
                fc1_enc = recomp_fc1_norm[e_tile]
                use_lut = (fc1_enc != cutlass.Float32(1.0)) & (fc1_enc >= cutlass.Float32(2.0**-110)) & (fc1_enc <= cutlass.Float32(2.0**110))
                if use_lut:
                    if tid < 128:
                        _dequant_e2m1_lut_fill(lut_one, lut_1p5, fc1_enc, tid)
                    cute.arch.sync_threads()
            for part in cutlass.range_constexpr(2):
                col = chunk * 256 + part * 128 + lane * 4
                dgv = cute.make_rmem_tensor((4,), cutlass.Float32)
                duv = cute.make_rmem_tensor((4,), cutlass.Float32)
                if cutlass.const_expr(self.local_pre):
                    av = cute.make_rmem_tensor((4,), cutlass.Float32)
                if valid_row:
                    gv = cute.make_rmem_tensor((4,), cutlass.Float32)
                    uv = cute.make_rmem_tensor((4,), cutlass.Float32)
                    dv = cute.make_rmem_tensor((4,), cutlass.Float32)
                    g_col = col
                    u_col = inner + col
                    if cutlass.const_expr(self.local_pre):
                        if interleaved_pre != 0:
                            g_col = (col // 16) * 32 + (col % 16)
                            u_col = g_col + 16
                    cute.autovec_copy(cute.make_tensor((pre_ptr + g_col).align(16), cute.make_layout(4)), gv)
                    cute.autovec_copy(cute.make_tensor((pre_ptr + u_col).align(16), cute.make_layout(4)), uv)
                    cute.autovec_copy(cute.make_tensor((da.iterator + row * inner + col).align(16), cute.make_layout(4)), dv)
                    if cutlass.const_expr(self.local_pre):
                        as2 = (a_scale, a_scale)
                        for j in cutlass.range_constexpr(0, 4, 2):
                            gv[j], gv[j + 1] = cute.arch.mul_packed_f32x2((gv[j], gv[j + 1]), as2, rnd="rn", ftz=False)
                            uv[j], uv[j + 1] = cute.arch.mul_packed_f32x2((uv[j], uv[j + 1]), as2, rnd="rn", ftz=False)
                    if use_inv_div:
                        inv2 = (inv_div, inv_div)
                        dv[0], dv[1] = cute.arch.mul_packed_f32x2((dv[0], dv[1]), inv2, rnd="rn", ftz=False)
                        dv[2], dv[3] = cute.arch.mul_packed_f32x2((dv[2], dv[3]), inv2, rnd="rn", ftz=False)
                    elif div_val != cutlass.Float32(1.0):
                        for j in cutlass.range_constexpr(4):
                            dv[j] = div_rn_f32(dv[j], div_val)
                    for j in cutlass.range_constexpr(0, 4, 2):
                        dg0, dg1, du0, du1, ap0, ap1, total = _swiglu_grad_and_act_x2(
                            gv[j], gv[j + 1], uv[j], uv[j + 1], dv[j], dv[j + 1], p_row, total, self.limit
                        )
                        dgv[j], dgv[j + 1] = dg0, dg1
                        duv[j], duv[j + 1] = du0, du1
                        if cutlass.const_expr(self.local_pre):
                            av[j], av[j + 1] = ap0, ap1
                    if cutlass.const_expr(self.local_pre):
                        _roundtrip_nvfp4_4lane(av, fc1_enc, use_lut=use_lut, lut_one=lut_one, lut_1p5=lut_1p5)
                else:
                    dgv.fill(0.0)
                    duv.fill(0.0)
                    if cutlass.const_expr(self.local_pre):
                        av.fill(0.0)
                at = warp * pitch + part * 128 + lane * 4
                cute.autovec_copy(dgv, cute.make_tensor((sm.iterator + at).align(16), cute.make_layout(4)))
                cute.autovec_copy(duv, cute.make_tensor((sm.iterator + 16 * pitch + at).align(16), cute.make_layout(4)))
                if cutlass.const_expr(self.local_pre):
                    cute.autovec_copy(av, cute.make_tensor((sm.iterator + 32 * pitch + at).align(16), cute.make_layout(4)))
            total = cute.arch.warp_reduction_sum(total)
            if lane == 0:
                partials[row * self.chunks + chunk] = total
            cute.arch.sync_threads()

            # Each quarter CTA packs a 16 x 128 fragment in both directions.
            # dG/dU move from FP32 registers to shared memory without a conversion.
            half = tid // 256
            panel = tid // 128 % 2
            thread = tid % 128
            first_col = half * inner + chunk * 256 + panel * 128
            frag = sm.iterator + half * 16 * pitch + panel * 128
            row = rb * 16 + thread // 8
            col = first_col + thread % 8 * 16
            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
            ptr = frag + thread // 8 * pitch + thread % 8 * 16
            cute.autovec_copy(cute.make_tensor(ptr.align(16), cute.make_layout(16)), vals)
            feat_idx = row * (self.width // 16) + col // 16
            packed, scale = _encode_block(
                vals,
                norm_val,
                sr=self.sr,
                rng_state=rng_state,
                c0=feat_idx.to(cutlass.Uint32),
                c1=(tile_base.to(cutlass.Uint32)),
                k1_const=0x13579BDF,
            )
            feature[feat_idx] = packed
            sf_block = (row // 128) * (self.width // 64) + col // 64
            fs[sf_block * 512 + row % 32 * 16 + (row % 128 // 32) * 4 + col % 64 // 16] = scale
            for j in cutlass.range_constexpr(16):
                vals[j] = cute.arch.load(frag + j * pitch + thread, cutlass.Float32)
            at = ((tile_base + rb // 16) * self.width + first_col + thread) * 16 + rb % 16
            packed, scale = _encode_block(
                vals,
                norm_val,
                sr=self.sr,
                rht=self.rht_wgrad,
                rht_sign_mask=self.rht_sign_mask,
                rng_state=rng_state,
                c0=(at & cutlass.Int64(0xFFFFFFFF)).to(cutlass.Uint32),
                c1=(at >> cutlass.Int64(32)).to(cutlass.Uint32),
                k1_const=0x2468ACE0,
            )
            scale_u8 = scale.bitcast(cutlass.Uint8)
            data_addr = table[self.data_field]
            if data_addr != cutlass.Int64(0):
                data = cute.make_ptr(cutlass.Int64, data_addr, AddressSpace.gmem)
                scales = cute.make_ptr(cutlass.Uint8, table[self.scale_field], AddressSpace.gmem)
                cute.arch.store(data + at, packed)
                cute.arch.store(scales + at, scale_u8)
            if cutlass.const_expr(self.fused_grouped_out):
                g_tile_o = cutlass.Int64(offset + rb // 16) if cutlass.const_expr(self.windowed_grouped) else (tile_base + rb // 16)
                e_o = recomp_experts[rb // 16].to(cutlass.Int32)
                start_o = cutlass.Int32(0)
                if e_o > 0:
                    start_o = group_ends[e_o - 1] // 256
                blocks_o = group_ends[e_o] // 256 - start_o
                col_o = (g_tile_o.to(cutlass.Int32) - start_o) * 16 + (rb % 16)
                ch_o = first_col + thread
                dst_o = cutlass.Int64(start_o) * self.width * 16 + cutlass.Int64(ch_o) * blocks_o * 16 + col_o
                grouped_a_data[dst_o] = packed
                sf_atom_o = cutlass.Int64(ch_o // 128) * blocks_o * 4 + col_o // 4
                swz_o = (ch_o % 32) * 16 + (ch_o % 128 // 32) * 4 + col_o % 4
                sf_idx_o = cutlass.Int64(start_o) * self.padded_width * 16 + sf_atom_o * 512 + swz_o
                grouped_a_sf[sf_idx_o] = scale_u8

            # Fused recompute_fc1: read slab 2 directly (zero extra sync_threads barriers)
            # to emit token-axis fc2_a/fc2_sfa and grouped[1].b.
            if cutlass.const_expr(self.local_pre):
                if tid < 256:
                    ch = chunk * 256 + tid
                    for j in cutlass.range_constexpr(16):
                        vals[j] = sm[32 * pitch + j * pitch + tid]
                    a_packed, a_scale_e4m3 = _encode_block(vals, a_norm[0], rht=self.rht_wgrad, rht_sign_mask=self.rht_sign_mask)
                    a_scale_u8 = a_scale_e4m3.bitcast(cutlass.Uint8)
                    g_tile = tile_base + rb // 16
                    at_a = (g_tile * inner + ch) * 16 + rb % 16
                    fc2_a_addr = table[self.fc2_a_field]
                    if fc2_a_addr != cutlass.Int64(0):
                        fc2_a_ptr = cute.make_ptr(cutlass.Int64, fc2_a_addr, AddressSpace.gmem)
                        fc2_sfa_ptr = cute.make_ptr(cutlass.Uint8, table[self.fc2_sfa_field], AddressSpace.gmem)
                        cute.arch.store(fc2_a_ptr + at_a, a_packed)
                        cute.arch.store(fc2_sfa_ptr + at_a, a_scale_u8)
                    if cutlass.const_expr(self.fused_grouped_a):
                        e_a = recomp_experts[rb // 16].to(cutlass.Int32)
                        start_a = cutlass.Int32(0)
                        if e_a > 0:
                            start_a = group_ends[e_a - 1] // 256
                        blocks_a = group_ends[e_a] // 256 - start_a
                        g_tile_a = cutlass.Int64(offset + rb // 16) if cutlass.const_expr(self.windowed_grouped) else g_tile
                        col_g = (g_tile_a.to(cutlass.Int32) - start_a) * 16 + (rb % 16)
                        dst_a = cutlass.Int64(start_a) * inner * 16 + cutlass.Int64(ch) * blocks_a * 16 + col_g
                        grouped_b_data[dst_a] = a_packed
                        sf_atom = cutlass.Int64(ch // 128) * blocks_a * 4 + col_g // 4
                        swz_a = (ch % 32) * 16 + (ch % 128 // 32) * 4 + col_g % 4
                        sf_idx_a = cutlass.Int64(start_a) * self.padded_inner * 16 + sf_atom * 512 + swz_a
                        grouped_b_sf[sf_idx_a] = a_scale_u8
        elif lane == 0:
            partials[(rb * 16 + warp) * self.chunks + chunk] = 0.0

    swiglu_pack.set_name_prefix("cudnn")

    @cute.kernel
    def finish_dp(self, partials, dp):
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        total = partials[row * self.chunks]
        for c in cutlass.range_constexpr(1, self.chunks):
            total += partials[row * self.chunks + c]
        dp[row] = total

    finish_dp.set_name_prefix("cudnn")

    @cute.jit
    def swiglu(
        self,
        pre: cute.Tensor,
        da: cute.Tensor,
        prob: cute.Tensor,
        slots: cute.Tensor,
        divisor: cute.Tensor,
        norm: cute.Tensor,
        feature: cute.Tensor,
        fs: cute.Tensor,
        table: cute.Tensor,
        base: cute.Tensor,
        offset: cutlass.Int32,
        partials: cute.Tensor,
        dp: cute.Tensor,
        rng_state,
        recomp_experts,
        recomp_alpha,
        recomp_fc1_norm,
        a_norm,
        interleaved_pre: cutlass.Int32,
        grouped_b_data,
        grouped_b_sf,
        grouped_a_data,
        grouped_a_sf,
        group_ends,
        stream: cuda.CUstream,
    ):
        self.swiglu_pack(
            pre,
            da,
            prob,
            slots,
            divisor,
            norm,
            feature,
            fs,
            table,
            base,
            offset,
            partials,
            rng_state,
            recomp_experts,
            recomp_alpha,
            recomp_fc1_norm,
            a_norm,
            interleaved_pre,
            grouped_b_data,
            grouped_b_sf,
            grouped_a_data,
            grouped_a_sf,
            group_ends,
        ).launch(grid=(self.rows // 16, self.chunks, 1), block=(512, 1, 1), stream=stream)
        self.finish_dp(partials, dp).launch(grid=(self.rows // 128, 1, 1), block=(128, 1, 1), stream=stream)

    def run_swiglu(
        self,
        pre,
        da,
        prob,
        slots,
        divisor,
        norm,
        table,
        base,
        offset,
        dp,
        rng_state=None,
        *,
        recomp_experts=None,
        recomp_alpha=None,
        recomp_fc1_norm=None,
        a_norm=None,
        interleaved_pre: bool = False,
        grouped_b=None,
        grouped_a=None,
        group_ends=None,
    ):
        self.fn(
            pre.view(-1) if self.local_pre else pre,
            da.view(-1),
            prob,
            slots.view(-1),
            divisor,
            norm,
            self.payload.view(torch.int64).view(-1),
            self.sf.view(-1),
            table,
            base.reshape(-1),
            offset,
            self.partials.view(-1),
            dp,
            rng_state if self.sr else None,
            recomp_experts if (self.local_pre or self.fused_grouped_out) else None,
            recomp_alpha if self.local_pre else None,
            recomp_fc1_norm if self.local_pre else None,
            a_norm.view(1) if self.local_pre else None,
            1 if (self.local_pre and interleaved_pre) else 0,
            grouped_b.data.view(torch.int64).view(-1) if self.fused_grouped_a else None,
            grouped_b.sf.view(torch.uint8).view(-1) if self.fused_grouped_a else None,
            grouped_a.data.view(torch.int64).view(-1) if self.fused_grouped_out else None,
            grouped_a.sf.view(torch.uint8).view(-1) if self.fused_grouped_out else None,
            group_ends if (self.fused_grouped_a or self.fused_grouped_out) else None,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    def receive(
        self,
        ptrs,
        slots,
        prob,
        packed,
        norm,
        table,
        base,
        offset,
        stream,
        *,
        max_ctas=0,
        rng_state=None,
        grouped_a=None,
        experts=None,
        group_ends=None,
    ):
        payload, sf = packed
        total_jobs = (self.rows // 64) * ((self.width + 127) // 128)
        grid_x = min(total_jobs, max_ctas) if max_ctas > 0 else total_jobs
        self.fn(
            ptrs,
            norm.view(1),
            payload.view(torch.int64).view(-1),
            sf.view(-1),
            table,
            base.reshape(-1),
            offset,
            grid_x,
            rng_state if self.sr else None,
            grouped_a.data.view(torch.int64).view(-1) if self.fused_grouped_out else None,
            grouped_a.sf.view(torch.uint8).view(-1) if self.fused_grouped_out else None,
            experts if self.fused_grouped_out else None,
            group_ends if self.fused_grouped_out else None,
            stream,
            slots,
            prob,
        )

    @cute.kernel
    def kernel(self, x, norm, feature, fs, table, base, offset, rng_state, grouped_a_data, grouped_a_sf, grouped_experts, group_ends, slots, prob):
        tid = cute.arch.thread_idx()[0]
        smem = SmemAllocator()
        sm_stages = [smem.allocate_tensor(self.dtype, cute.make_layout(16 * 128), byte_alignment=16) for _ in range(2)]
        col_blocks = (self.width + 127) // 128
        tile_base = base[0] + offset
        if cutlass.const_expr(self.persistent):
            max_tiles = self.rows // 256
            if cutlass.const_expr(self.masked):
                live_tiles = base[1] - tile_base
                if live_tiles < 0:
                    live_tiles = cutlass.Int64(0)
                if live_tiles > max_tiles:
                    live_tiles = cutlass.Int64(max_tiles)
                limit = live_tiles.to(cutlass.Int32) * (4 * col_blocks)
            else:
                limit = cutlass.Int32(max_tiles * 4 * col_blocks)
            norm_val = norm[0]
            data_addr = table[self.data_field]
            scale_addr = table[self.scale_field]
            job = cute.arch.block_idx()[0]
            while job < limit:
                g4 = job // col_blocks
                col_block = job % col_blocks
                tile_idx = g4 // 4
                col = col_block * 128 + (tid % 8) * 16
                channel = col_block * 128 + _staged_channel(tid, self.vector)
                tok_packed4 = cute.make_rmem_tensor((4,), cutlass.Int64)
                tok_scales4 = cute.make_rmem_tensor((4,), cutlass.Uint8)
                for sub in cutlass.range_constexpr(4):
                    sm = sm_stages[sub % 2]
                    row_block = g4 * 4 + sub
                    row = row_block * 16 + tid // 8
                    vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                    if col < self.width:
                        raw = cute.make_rmem_tensor((16,), self.dtype)
                        if cutlass.const_expr(slots is None):
                            cute.autovec_copy(cute.make_tensor(x.iterator + row * self.width + col, cute.make_layout(16)), raw)
                        else:
                            slot = slots[row]
                            raw.fill(0.0)
                            p = cutlass.Float32(0)
                            if slot >= 0:
                                token = slot // self.top_k
                                peer = x[token // self.tokens]
                                ptr = cute.make_ptr(cutlass.BFloat16, peer, AddressSpace.gmem)
                                src = ptr + token % self.tokens * self.width + col
                                cute.autovec_copy(cute.make_tensor(src.align(16), cute.make_layout(16)), raw)
                                if col == 0:
                                    prob_ptr = cute.make_ptr(cutlass.Float32, peer + self.tokens * self.width * 2, AddressSpace.gmem)
                                    p = cute.arch.load(prob_ptr + slot % (self.top_k * self.tokens), cutlass.Float32)
                            if col == 0:
                                prob[row] = p
                        feat_amax = raw_amax_16(raw, cutlass.BFloat16) if cutlass.const_expr(self.dtype == cutlass.BFloat16) else None
                        vals.store(raw.load().to(cutlass.Float32))
                        feat_idx = row * (self.width // 16) + col // 16
                        packed, scale = _encode_block(
                            vals,
                            norm_val,
                            sr=self.sr,
                            rng_state=rng_state,
                            c0=feat_idx.to(cutlass.Uint32),
                            c1=tile_base.to(cutlass.Uint32),
                            k1_const=self.philox_feat_key,
                            precomputed_amax=feat_amax,
                        )
                        feature[feat_idx] = packed
                        sf_block = (row // 128) * ((self.width + 63) // 64) + col // 64
                        fs[sf_block * 512 + row % 32 * 16 + (row % 128 // 32) * 4 + col % 64 // 16] = scale
                        _stage_vectors(raw, sm, tid, self.vector)
                    cute.arch.sync_threads()
                    if channel < self.width:
                        for j in cutlass.range_constexpr(16):
                            vals[j] = sm[j * 128 + tid].to(cutlass.Float32)
                        at = ((tile_base + tile_idx) * self.width + channel) * 16 + (g4 % 4) * 4 + sub
                        packed, scale = _encode_block(
                            vals,
                            norm_val,
                            sr=self.sr,
                            rht=self.rht_wgrad,
                            rht_sign_mask=self.rht_sign_mask,
                            rng_state=rng_state,
                            c0=(at & cutlass.Int64(0xFFFFFFFF)).to(cutlass.Uint32),
                            c1=(at >> cutlass.Int64(32)).to(cutlass.Uint32),
                            k1_const=self.philox_tok_key,
                        )
                        tok_packed4[sub] = packed
                        tok_scales4[sub] = scale.bitcast(cutlass.Uint8)
                if channel < self.width:
                    at_base = ((tile_base + tile_idx) * self.width + channel) * 16 + (g4 % 4) * 4
                    s4_word = cute.recast_tensor(tok_scales4, cutlass.Uint32)[0]
                    if data_addr != cutlass.Int64(0):
                        data = cute.make_ptr(cutlass.Int64, data_addr, AddressSpace.gmem)
                        scales = cute.make_ptr(cutlass.Uint8, scale_addr, AddressSpace.gmem)
                        cute.autovec_copy(tok_packed4, cute.make_tensor((data + at_base).align(16), cute.make_layout(4)))
                        cute.arch.store(cute.recast_ptr((scales + at_base).align(4), dtype=cutlass.Uint32), s4_word)
                    if cutlass.const_expr(self.fused_grouped_out):
                        g_tile_o = cutlass.Int64(offset + tile_idx) if cutlass.const_expr(self.windowed_grouped) else (tile_base + tile_idx)
                        e_o = grouped_experts[tile_idx].to(cutlass.Int32)
                        start_o = cutlass.Int32(0)
                        if e_o > 0:
                            start_o = group_ends[e_o - 1] // 256
                        blocks_o = group_ends[e_o] // 256 - start_o
                        col_o = (g_tile_o.to(cutlass.Int32) - start_o) * 16 + (g4 % 4) * 4
                        dst_o = cutlass.Int64(start_o) * self.width * 16 + cutlass.Int64(channel) * blocks_o * 16 + col_o
                        cute.autovec_copy(tok_packed4, cute.make_tensor((grouped_a_data.iterator + dst_o).align(16), cute.make_layout(4)))
                        sf_atom_o = cutlass.Int64(channel // 128) * blocks_o * 4 + col_o // 4
                        swz_o = (channel % 32) * 16 + (channel % 128 // 32) * 4
                        sf_idx_o = cutlass.Int64(start_o) * self.padded_width * 16 + sf_atom_o * 512 + swz_o
                        cute.arch.store(cute.recast_ptr((grouped_a_sf.iterator + sf_idx_o).align(4), dtype=cutlass.Uint32), s4_word)
                job += cute.arch.grid_dim()[0]
        else:
            g4, col_block, _ = cute.arch.block_idx()
            tile_idx = g4 // 4
            active = True
            if cutlass.const_expr(self.masked):
                active = tile_base + tile_idx < base[1]
            if active:
                norm_val = norm[0]
                col = col_block * 128 + (tid % 8) * 16
                channel = col_block * 128 + _staged_channel(tid, self.vector)
                tok_packed4 = cute.make_rmem_tensor((4,), cutlass.Int64)
                tok_scales4 = cute.make_rmem_tensor((4,), cutlass.Uint8)
                for sub in cutlass.range_constexpr(4):
                    sm = sm_stages[sub % 2]
                    row_block = g4 * 4 + sub
                    row = row_block * 16 + tid // 8
                    vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                    if col < self.width:
                        raw = cute.make_rmem_tensor((16,), self.dtype)
                        if cutlass.const_expr(slots is None):
                            cute.autovec_copy(cute.make_tensor(x.iterator + row * self.width + col, cute.make_layout(16)), raw)
                        else:
                            # Gather the BF16 source value once into registers for both
                            # pack directions. Padding contributes exactly zero to both.
                            slot = slots[row]
                            raw.fill(0.0)
                            p = cutlass.Float32(0)
                            if slot >= 0:
                                token = slot // self.top_k
                                peer = x[token // self.tokens]
                                ptr = cute.make_ptr(cutlass.BFloat16, peer, AddressSpace.gmem)
                                src = ptr + token % self.tokens * self.width + col
                                cute.autovec_copy(cute.make_tensor(src.align(16), cute.make_layout(16)), raw)
                                if col == 0:
                                    prob_ptr = cute.make_ptr(cutlass.Float32, peer + self.tokens * self.width * 2, AddressSpace.gmem)
                                    p = cute.arch.load(prob_ptr + slot % (self.top_k * self.tokens), cutlass.Float32)
                            if col == 0:
                                prob[row] = p
                        feat_amax = raw_amax_16(raw, cutlass.BFloat16) if cutlass.const_expr(self.dtype == cutlass.BFloat16) else None
                        vals.store(raw.load().to(cutlass.Float32))
                        feat_idx = row * (self.width // 16) + col // 16
                        packed, scale = _encode_block(
                            vals,
                            norm_val,
                            sr=self.sr,
                            rng_state=rng_state,
                            c0=feat_idx.to(cutlass.Uint32),
                            c1=tile_base.to(cutlass.Uint32),
                            k1_const=self.philox_feat_key,
                            precomputed_amax=feat_amax,
                        )
                        feature[feat_idx] = packed
                        sf_block = (row // 128) * ((self.width + 63) // 64) + col // 64
                        fs[sf_block * 512 + row % 32 * 16 + (row % 128 // 32) * 4 + col % 64 // 16] = scale
                        _stage_vectors(raw, sm, tid, self.vector)
                    cute.arch.sync_threads()
                    # Consume shared memory in physical order, then undo the permutation
                    # for the public token-axis payload and scale addresses.
                    if channel < self.width:
                        for j in cutlass.range_constexpr(16):
                            vals[j] = sm[j * 128 + tid].to(cutlass.Float32)
                        at = ((tile_base + tile_idx) * self.width + channel) * 16 + (g4 % 4) * 4 + sub
                        packed, scale = _encode_block(
                            vals,
                            norm_val,
                            sr=self.sr,
                            rht=self.rht_wgrad,
                            rht_sign_mask=self.rht_sign_mask,
                            rng_state=rng_state,
                            c0=(at & cutlass.Int64(0xFFFFFFFF)).to(cutlass.Uint32),
                            c1=(at >> cutlass.Int64(32)).to(cutlass.Uint32),
                            k1_const=self.philox_tok_key,
                        )
                        tok_packed4[sub] = packed
                        tok_scales4[sub] = scale.bitcast(cutlass.Uint8)
                if channel < self.width:
                    at_base = ((tile_base + tile_idx) * self.width + channel) * 16 + (g4 % 4) * 4
                    s4_word = cute.recast_tensor(tok_scales4, cutlass.Uint32)[0]
                    data_addr = table[self.data_field]
                    if data_addr != cutlass.Int64(0):
                        data = cute.make_ptr(cutlass.Int64, data_addr, AddressSpace.gmem)
                        scales = cute.make_ptr(cutlass.Uint8, table[self.scale_field], AddressSpace.gmem)
                        cute.autovec_copy(tok_packed4, cute.make_tensor((data + at_base).align(16), cute.make_layout(4)))
                        cute.arch.store(cute.recast_ptr((scales + at_base).align(4), dtype=cutlass.Uint32), s4_word)
                    if cutlass.const_expr(self.fused_grouped_out):
                        g_tile_o = cutlass.Int64(offset + tile_idx) if cutlass.const_expr(self.windowed_grouped) else (tile_base + tile_idx)
                        e_o = grouped_experts[tile_idx].to(cutlass.Int32)
                        start_o = cutlass.Int32(0)
                        if e_o > 0:
                            start_o = group_ends[e_o - 1] // 256
                        blocks_o = group_ends[e_o] // 256 - start_o
                        col_o = (g_tile_o.to(cutlass.Int32) - start_o) * 16 + (g4 % 4) * 4
                        dst_o = cutlass.Int64(start_o) * self.width * 16 + cutlass.Int64(channel) * blocks_o * 16 + col_o
                        cute.autovec_copy(tok_packed4, cute.make_tensor((grouped_a_data.iterator + dst_o).align(16), cute.make_layout(4)))
                        sf_atom_o = cutlass.Int64(channel // 128) * blocks_o * 4 + col_o // 4
                        swz_o = (channel % 32) * 16 + (channel % 128 // 32) * 4
                        sf_idx_o = cutlass.Int64(start_o) * self.padded_width * 16 + sf_atom_o * 512 + swz_o
                        cute.arch.store(cute.recast_ptr((grouped_a_sf.iterator + sf_idx_o).align(4), dtype=cutlass.Uint32), s4_word)

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        norm: cute.Tensor,
        feature: cute.Tensor,
        fs: cute.Tensor,
        table: cute.Tensor,
        base: cute.Tensor,
        offset: cutlass.Int32,
        grid_x: cutlass.Int32,
        rng_state,
        grouped_a_data,
        grouped_a_sf,
        grouped_experts,
        group_ends,
        stream: cuda.CUstream,
        slots=None,
        prob=None,
    ):
        if cutlass.const_expr(self.persistent):
            self.kernel(x, norm, feature, fs, table, base, offset, rng_state, grouped_a_data, grouped_a_sf, grouped_experts, group_ends, slots, prob).launch(
                grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream
            )
        else:
            self.kernel(x, norm, feature, fs, table, base, offset, rng_state, grouped_a_data, grouped_a_sf, grouped_experts, group_ends, slots, prob).launch(
                grid=(self.rows // 64, (self.width + 127) // 128, 1), block=(128, 1, 1), stream=stream
            )

    def run(self, x, norm, table, base, offset, rng_state=None, *, grouped_a=None, experts=None, group_ends=None):
        total_jobs = (self.rows // 64) * ((self.width + 127) // 128)
        self.fn(
            x.view(-1),
            norm.view(1),
            self.payload.view(torch.int64).view(-1),
            self.sf.view(-1),
            table,
            base.reshape(-1),
            offset,
            total_jobs,
            rng_state if self.sr else None,
            grouped_a.data.view(torch.int64).view(-1) if self.fused_grouped_out else None,
            grouped_a.sf.view(torch.uint8).view(-1) if self.fused_grouped_out else None,
            experts if self.fused_grouped_out else None,
            group_ends if self.fused_grouped_out else None,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


class RepackSaved:
    """Convert a live prefix (or window slice) of forward E2M1 tiles into token-axis and/or GroupedOperand buffers."""

    def __init__(
        self,
        width,
        norm_column,
        *,
        indirect_k: int = 0,
        mask_padding: bool = False,
        rht_wgrad: bool = False,
        rht_sign_mask: int = DEFAULT_RHT_SIGN_MASK,
        fused_grouped: bool = False,
        indirect_ptrs: bool = False,
    ):
        self.width, self.column = width, norm_column
        self.padded_width = (width + 127) // 128 * 128
        self.indirect_k = indirect_k
        self.use_slots = indirect_k > 0 or mask_padding
        self.rht_wgrad = rht_wgrad
        self.rht_sign_mask = rht_sign_mask
        self.fused_grouped = fused_grouped
        self.indirect_ptrs = bool(indirect_ptrs)

        def flat(dt, length, align=8):
            return make_fake_compact_tensor(dt, (length,), stride_order=(0,), assumed_align=align)

        if self.indirect_ptrs:
            self.fn = cute.compile(
                self.launch_indirect,
                flat(cutlass.Int64, 6, align=8),
                flat(cutlass.Int64, cute.sym_int()),
                flat(cutlass.Float32, 1),
                flat(cutlass.Int64, 1),
                flat(cutlass.Int64, 1),
                cutlass.Int32(1),
                flat(cutlass.Int64, cute.sym_int(), align=16) if self.fused_grouped else None,
                flat(cutlass.Uint8, cute.sym_int(), align=16) if self.fused_grouped else None,
                flat(cutlass.Int32, cute.sym_int(), align=4) if self.fused_grouped else None,
                make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )
        else:
            src_groups = cute.sym_int()
            dst_groups = cute.sym_int()
            self.fn = cute.compile(
                self,
                flat(cutlass.Int64, src_groups),
                flat(cutlass.Float8E4M3FN, src_groups),
                flat(cutlass.Int64, dst_groups, align=16),
                flat(cutlass.Uint8, dst_groups, align=16),
                flat(cutlass.Float32, cute.sym_int()),
                flat(cutlass.Int64, cute.sym_int()),
                flat(cutlass.Float32, 1),
                flat(cutlass.Int64, 1),
                flat(cutlass.Int64, cute.sym_int()) if self.use_slots else None,
                flat(cutlass.Int64, cute.sym_int(), align=16) if self.fused_grouped else None,
                flat(cutlass.Uint8, cute.sym_int(), align=16) if self.fused_grouped else None,
                flat(cutlass.Int32, cute.sym_int(), align=4) if self.fused_grouped else None,
                cutlass.Int32(1),
                make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )

    @cute.kernel
    def kernel_indirect(self, ptrs, experts, encode, live, tile_base, max_tiles: cutlass.Int32, ordered, blocked, ends):
        tid = cute.arch.thread_idx()[0]
        groups = (self.width + 127) // 128
        job = cute.arch.block_idx()[0]
        base_tile = tile_base[0].to(cutlass.Int32)
        win_tiles = live[0].to(cutlass.Int32) - base_tile
        if win_tiles > max_tiles:
            win_tiles = max_tiles
        if win_tiles < cutlass.Int32(0):
            win_tiles = cutlass.Int32(0)
        limit = win_tiles * groups
        smem = SmemAllocator()
        sm_stages = [smem.allocate_tensor(cutlass.Float32, cute.make_layout(16 * 128), byte_alignment=16) for _ in range(2)]
        lut_one = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        lut_1p5 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        encode_val = encode[0]
        x_ptr = cute.make_ptr(cutlass.Int64, ptrs[0], AddressSpace.gmem)
        xs_ptr = cute.make_ptr(cutlass.Uint8, ptrs[1], AddressSpace.gmem)
        norms_ptr = cute.make_ptr(cutlass.Float32, ptrs[4], AddressSpace.gmem)
        slots_ptr = cute.make_ptr(cutlass.Int64, ptrs[5], AddressSpace.gmem)
        while job < limit:
            local_tile = job // groups
            tile = base_tile + local_tile
            cb = job % groups
            col = cb * 128 + tid % 8 * 16
            channel = cb * 128 + _staged_channel(tid, 4)
            e_id = experts[tile].to(cutlass.Int32)
            source_norm = cute.arch.load(norms_ptr + e_id * 2 + self.column, cutlass.Float32)
            norm_is_one = source_norm == cutlass.Float32(1.0)
            use_lut = (source_norm != cutlass.Float32(1.0)) & (source_norm >= cutlass.Float32(2.0**-110)) & (source_norm <= cutlass.Float32(2.0**110))
            if use_lut:
                _dequant_e2m1_lut_fill(lut_one, lut_1p5, source_norm, tid)
                cute.arch.sync_threads()
            start = cutlass.Int32(0)
            blocks = cutlass.Int32(0)
            if cutlass.const_expr(self.fused_grouped):
                if e_id > 0:
                    start = ends[e_id - 1] // 256
                blocks = ends[e_id] // 256 - start
            for g4 in range(4):
                tok_packed = cute.make_rmem_tensor((4,), cutlass.Int64)
                tok_scales4 = cute.make_rmem_tensor((4,), cutlass.Uint8)
                for sub in cutlass.range_constexpr(4):
                    sm = sm_stages[sub % 2]
                    rb = g4 * 4 + sub
                    row = tile * 256 + rb * 16 + tid // 8
                    if col < self.width:
                        decoded = cute.make_rmem_tensor((16,), cutlass.Float32)
                        valid_row = cutlass.Boolean(True)
                        src_row = row.to(cutlass.Int64)
                        if cutlass.const_expr(self.use_slots):
                            slot = cute.arch.load(slots_ptr + row, cutlass.Int64)
                            valid_row = slot >= cutlass.Int64(0)
                            if cutlass.const_expr(self.indirect_k > 0):
                                if valid_row:
                                    src_row = slot // cutlass.Int64(self.indirect_k)
                        if valid_row:
                            group = src_row * (self.width // 16) + col // 16
                            raw = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
                            cute.recast_tensor(raw, cutlass.Int64)[0] = cute.arch.load(x_ptr + group, cutlass.Int64)
                            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                            vals.store(raw.load().to(cutlass.Float32))
                            bs_u8 = cute.arch.load(xs_ptr + group, cutlass.Uint8)
                            if norm_is_one:
                                decoded.store(vals.load() * bs_u8.bitcast(cutlass.Float8E4M3FN).to(cutlass.Float32))
                            elif use_lut:
                                _dequant_e2m1_block_lut(vals, decoded, bs_u8, lut_one, lut_1p5, 16)
                            else:
                                bs = bs_u8.bitcast(cutlass.Float8E4M3FN).to(cutlass.Float32)
                                for j in cutlass.range_constexpr(16):
                                    decoded[j] = div_rn_f32(vals[j] * bs, source_norm)
                        else:
                            for j in cutlass.range_constexpr(16):
                                decoded[j] = cutlass.Float32(0.0)
                        _stage_vectors(decoded, sm, tid, 4)
                    cute.arch.sync_threads()
                    if channel < self.width:
                        vals2 = cute.make_rmem_tensor((16,), cutlass.Float32)
                        for j in cutlass.range_constexpr(16):
                            vals2[j] = sm[j * 128 + tid]
                        packed, scale = _encode_block(vals2, encode_val, rht=self.rht_wgrad, rht_sign_mask=self.rht_sign_mask)
                        tok_packed[sub] = packed
                        tok_scales4[sub] = scale.bitcast(cutlass.Uint8)
                if channel < self.width:
                    s4_word = cute.recast_tensor(tok_scales4, cutlass.Uint32)[0]
                    data_addr = ptrs[2]
                    if data_addr != cutlass.Int64(0):
                        data_ptr = cute.make_ptr(cutlass.Int64, data_addr, AddressSpace.gmem)
                        sf_ptr = cute.make_ptr(cutlass.Uint8, ptrs[3], AddressSpace.gmem)
                        out4 = (tile.to(cutlass.Int64) * self.width + channel) * 16 + g4 * 4
                        cute.autovec_copy(tok_packed, cute.make_tensor((data_ptr + out4).align(16), cute.make_layout(4)))
                        cute.arch.store(cute.recast_ptr((sf_ptr + out4).align(4), dtype=cutlass.Uint32), s4_word)
                    if cutlass.const_expr(self.fused_grouped):
                        col_g = (local_tile - start) * 16 + g4 * 4
                        dst = cutlass.Int64(start) * self.width * 16 + cutlass.Int64(channel) * blocks * 16 + col_g
                        cute.autovec_copy(tok_packed, cute.make_tensor((ordered.iterator + dst).align(16), cute.make_layout(4)))
                        sf_atom = cutlass.Int64(channel // 128) * blocks * 4 + col_g // 4
                        swz = (channel % 32) * 16 + (channel % 128 // 32) * 4
                        sf_idx = cutlass.Int64(start) * self.padded_width * 16 + sf_atom * 512 + swz
                        cute.arch.store(cute.recast_ptr((blocked.iterator + sf_idx).align(4), dtype=cutlass.Uint32), s4_word)
            job += cute.arch.grid_dim()[0]

    kernel_indirect.set_name_prefix("cudnn")

    @cute.jit
    def launch_indirect(
        self,
        ptrs: cute.Tensor,
        experts: cute.Tensor,
        encode: cute.Tensor,
        live: cute.Tensor,
        tile_base: cute.Tensor,
        max_tiles: cutlass.Int32,
        ordered,
        blocked,
        ends,
        stream: cuda.CUstream,
    ):
        self.kernel_indirect(ptrs, experts, encode, live, tile_base, max_tiles, ordered, blocked, ends).launch(
            grid=(1024, 1, 1), block=(128, 1, 1), stream=stream
        )

    def run_window(self, ptrs, experts, encode, live, tile_base, max_tiles: int, *, grouped_dst=None, ends=None):
        self.fn(
            ptrs,
            experts,
            encode.view(1),
            live.view(1),
            tile_base.view(1),
            max_tiles,
            grouped_dst.data.view(torch.int64).view(-1) if self.fused_grouped else None,
            grouped_dst.sf.view(torch.uint8).view(-1) if self.fused_grouped else None,
            ends if self.fused_grouped else None,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    @cute.kernel
    def kernel(self, x, xs, data, sf, norms, experts, encode, live, route_slots, ordered, blocked, ends, write_public: cutlass.Int32):
        tid = cute.arch.thread_idx()[0]
        groups = (self.width + 127) // 128
        job = cute.arch.block_idx()[0]
        limit = live[0] * groups
        smem = SmemAllocator()
        sm_stages = [smem.allocate_tensor(cutlass.Float32, cute.make_layout(16 * 128), byte_alignment=16) for _ in range(2)]
        lut_one = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        lut_1p5 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128), byte_alignment=16)
        encode_val = encode[0]
        while job < limit:
            tile = job // groups
            cb = job % groups
            col = cb * 128 + tid % 8 * 16
            channel = cb * 128 + _staged_channel(tid, 4)
            e_id = experts[tile].to(cutlass.Int32)
            source_norm = norms[e_id * 2 + self.column]
            norm_is_one = source_norm == cutlass.Float32(1.0)
            use_lut = (source_norm != cutlass.Float32(1.0)) & (source_norm >= cutlass.Float32(2.0**-110)) & (source_norm <= cutlass.Float32(2.0**110))
            if use_lut:
                _dequant_e2m1_lut_fill(lut_one, lut_1p5, source_norm, tid)
                cute.arch.sync_threads()
            start = cutlass.Int32(0)
            blocks = cutlass.Int32(0)
            if cutlass.const_expr(self.fused_grouped):
                if e_id > 0:
                    start = ends[e_id - 1] // 256
                blocks = ends[e_id] // 256 - start
            for g4 in range(4):
                tok_packed = cute.make_rmem_tensor((4,), cutlass.Int64)
                tok_scales4 = cute.make_rmem_tensor((4,), cutlass.Uint8)
                for sub in cutlass.range_constexpr(4):
                    sm = sm_stages[sub % 2]
                    rb = g4 * 4 + sub
                    row = tile * 256 + rb * 16 + tid // 8
                    if col < self.width:
                        decoded = cute.make_rmem_tensor((16,), cutlass.Float32)
                        valid_row = cutlass.Boolean(True)
                        src_row = row.to(cutlass.Int64)
                        if cutlass.const_expr(self.use_slots):
                            slot = route_slots[row]
                            valid_row = slot >= cutlass.Int64(0)
                            if cutlass.const_expr(self.indirect_k > 0):
                                if valid_row:
                                    src_row = slot // cutlass.Int64(self.indirect_k)
                        if valid_row:
                            group = src_row * (self.width // 16) + col // 16
                            raw = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
                            cute.recast_tensor(raw, cutlass.Int64)[0] = x[group]
                            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                            vals.store(raw.load().to(cutlass.Float32))
                            bs_u8 = xs[group].bitcast(cutlass.Uint8)
                            if norm_is_one:
                                decoded.store(vals.load() * bs_u8.bitcast(cutlass.Float8E4M3FN).to(cutlass.Float32))
                            elif use_lut:
                                _dequant_e2m1_block_lut(vals, decoded, bs_u8, lut_one, lut_1p5, 16)
                            else:
                                bs = bs_u8.bitcast(cutlass.Float8E4M3FN).to(cutlass.Float32)
                                for j in cutlass.range_constexpr(16):
                                    decoded[j] = div_rn_f32(vals[j] * bs, source_norm)
                        else:
                            for j in cutlass.range_constexpr(16):
                                decoded[j] = cutlass.Float32(0.0)
                        _stage_vectors(decoded, sm, tid, 4)
                    cute.arch.sync_threads()
                    if channel < self.width:
                        vals2 = cute.make_rmem_tensor((16,), cutlass.Float32)
                        for j in cutlass.range_constexpr(16):
                            vals2[j] = sm[j * 128 + tid]
                        packed, scale = _encode_block(vals2, encode_val, rht=self.rht_wgrad, rht_sign_mask=self.rht_sign_mask)
                        tok_packed[sub] = packed
                        tok_scales4[sub] = scale.bitcast(cutlass.Uint8)
                if channel < self.width:
                    s4_word = cute.recast_tensor(tok_scales4, cutlass.Uint32)[0]
                    if write_public != 0:
                        out4 = (tile.to(cutlass.Int64) * self.width + channel) * 16 + g4 * 4
                        cute.autovec_copy(tok_packed, cute.make_tensor((data.iterator + out4).align(16), cute.make_layout(4)))
                        cute.arch.store(cute.recast_ptr((sf.iterator + out4).align(4), dtype=cutlass.Uint32), s4_word)
                    if cutlass.const_expr(self.fused_grouped):
                        col_g = (tile - start) * 16 + g4 * 4
                        dst = cutlass.Int64(start) * self.width * 16 + cutlass.Int64(channel) * blocks * 16 + col_g
                        cute.autovec_copy(tok_packed, cute.make_tensor((ordered.iterator + dst).align(16), cute.make_layout(4)))
                        sf_atom = cutlass.Int64(channel // 128) * blocks * 4 + col_g // 4
                        swz = (channel % 32) * 16 + (channel % 128 // 32) * 4
                        sf_idx = cutlass.Int64(start) * self.padded_width * 16 + sf_atom * 512 + swz
                        cute.arch.store(cute.recast_ptr((blocked.iterator + sf_idx).align(4), dtype=cutlass.Uint32), s4_word)
            job += cute.arch.grid_dim()[0]

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        xs: cute.Tensor,
        data: cute.Tensor,
        sf: cute.Tensor,
        norms: cute.Tensor,
        experts: cute.Tensor,
        encode: cute.Tensor,
        live: cute.Tensor,
        route_slots,
        ordered,
        blocked,
        ends,
        write_public: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, xs, data, sf, norms, experts, encode, live, route_slots, ordered, blocked, ends, write_public).launch(
            grid=(1024, 1, 1), block=(128, 1, 1), stream=stream
        )

    def run(self, x, xs, data, sf, norms, experts, encode, live, route_slots=None, grouped_dst=None, ends=None, *, write_public: bool = True):
        self.fn(
            x.view(torch.int64).view(-1),
            xs.view(-1),
            data.view(torch.int64).view(-1),
            sf.view(torch.uint8).view(-1),
            norms.view(-1),
            experts,
            encode.view(1),
            live.view(1),
            route_slots if self.use_slots else None,
            grouped_dst.data.view(torch.int64).view(-1) if self.fused_grouped else None,
            grouped_dst.sf.view(torch.uint8).view(-1) if self.fused_grouped else None,
            ends if self.fused_grouped else None,
            1 if write_public else 0,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


class GatherSwizzleX:
    """Gather saved NVFP4 fc1_a / fc1_sfa for one backward window into contiguous payload + F8_128x4 swizzled scales."""

    def __init__(self, width, rows, device, *, indirect_k: int = 0, masked: bool = False):
        self.width = width
        self.rows = rows
        self.groups = width // 16
        self.sf_blocks = (width + 63) // 64
        self.indirect_k = indirect_k
        self.masked = masked
        self.payload = torch.empty((rows, width // 2), dtype=torch.uint8, device=device)
        alloc_sf = torch.zeros if width % 64 else torch.empty
        self.sf = alloc_sf((1, rows // 128, self.sf_blocks, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device)

        def flat(dt, size, align=8):
            return make_fake_compact_tensor(dt, (size,), stride_order=(0,), assumed_align=align)

        self.fn = cute.compile(
            self,
            flat(cutlass.Int64, 2, align=8),
            flat(cutlass.Int64, rows, align=8),
            flat(cutlass.Int64, rows * self.groups, align=16),
            flat(cutlass.Float8E4M3FN, self.sf.numel(), align=16),
            flat(cutlass.Int64, cute.sym_int(), align=8),
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, src_ptrs, slots, dst_x, dst_sf, base, tile_offset: cutlass.Int32):
        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = cute.arch.lane_idx()
        live_rows = cutlass.Int32(self.rows)
        if cutlass.const_expr(self.masked):
            rem_tiles = (base[1] - (base[0] + cutlass.Int64(tile_offset))).to(cutlass.Int32)
            if rem_tiles < cutlass.Int32(0):
                rem_tiles = cutlass.Int32(0)
            rem_rows = rem_tiles * cutlass.Int32(256)
            if rem_rows < live_rows:
                live_rows = rem_rows

        src_x = cute.make_ptr(cutlass.Int64, src_ptrs[0], AddressSpace.gmem)
        src_sf = cute.make_ptr(cutlass.Uint8, src_ptrs[1], AddressSpace.gmem)
        if cutlass.const_expr(self.groups % 4 == 0):
            src_sf_u32 = cute.make_ptr(cutlass.Uint32, src_ptrs[1], AddressSpace.gmem)
        dst_sf_base = dst_sf.iterator.toint()
        base_row = (base[0] + cutlass.Int64(tile_offset)) * cutlass.Int64(256)
        vec_pairs = self.groups // 2

        row = cute.arch.block_idx()[0] * 4 + warp
        step = cute.arch.grid_dim()[0] * 4
        while row < live_rows:
            slot = slots[row]
            src_row = cutlass.Int64(-1)
            if slot >= cutlass.Int64(0):
                src_row = (slot // cutlass.Int64(self.indirect_k)) if cutlass.const_expr(self.indirect_k > 0) else (base_row + cutlass.Int64(row))
            dst_row_off = cutlass.Int64(row) * cutlass.Int64(self.groups)
            sf_row_block = (row // 128) * self.sf_blocks
            sf_row_sub = (row % 32) * 16 + ((row % 128) // 32) * 4

            # Coalesced 128-bit payload gather/store across all 32 warp lanes (zero sync_threads).
            v = lane
            if src_row >= cutlass.Int64(0):
                src_row_off = src_row * cutlass.Int64(self.groups)
                while v < vec_pairs:
                    pair = cute.make_rmem_tensor((2,), cutlass.Int64)
                    cute.autovec_copy(cute.make_tensor((src_x + src_row_off + cutlass.Int64(v * 2)).align(16), cute.make_layout(2)), pair)
                    cute.autovec_copy(pair, cute.make_tensor((dst_x.iterator + dst_row_off + cutlass.Int64(v * 2)).align(16), cute.make_layout(2)))
                    v += 32
            else:
                zero2 = cute.make_rmem_tensor((2,), cutlass.Int64)
                zero2[0] = cutlass.Int64(0)
                zero2[1] = cutlass.Int64(0)
                while v < vec_pairs:
                    cute.autovec_copy(zero2, cute.make_tensor((dst_x.iterator + dst_row_off + cutlass.Int64(v * 2)).align(16), cute.make_layout(2)))
                    v += 32

            # Coalesced 32-bit scale gather + F8_128x4 swizzled store.
            g4 = lane
            while g4 < self.sf_blocks:
                sf_u32 = cutlass.Uint32(0)
                if src_row >= cutlass.Int64(0):
                    if cutlass.const_expr(self.groups % 4 == 0):
                        sf_u32 = cute.arch.load(src_sf_u32 + src_row * cutlass.Int64(self.sf_blocks) + cutlass.Int64(g4), cutlass.Uint32)
                    else:
                        grp0 = g4 * 4
                        src_base = src_row * cutlass.Int64(self.groups) + cutlass.Int64(grp0)
                        for k_sub in cutlass.range_constexpr(4):
                            if grp0 + k_sub < self.groups:
                                sb = cute.arch.load(src_sf + src_base + cutlass.Int64(k_sub), cutlass.Uint8).to(cutlass.Uint32)
                                sf_u32 = sf_u32 | (sb << cutlass.Uint32(k_sub * 8))
                sf_off = cutlass.Int64((sf_row_block + g4) * 512 + sf_row_sub)
                st_global_u32(dst_sf_base + sf_off, sf_u32)
                g4 += 32
            row += step

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, src_ptrs, slots, dst_x, dst_sf, base, tile_offset: cutlass.Int32, stream: cuda.CUstream):
        grid_x = min(1024, (self.rows + 3) // 4)
        self.kernel(src_ptrs, slots, dst_x, dst_sf, base, tile_offset).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream)

    def run(self, src_ptrs, slots, base, tile_offset: int = 0, *, out=None, stream=None):
        payload, sf = (self.payload, self.sf) if out is None else out
        cu_stream = cuda.CUstream((torch.cuda.current_stream() if stream is None else stream).cuda_stream)
        self.fn(
            src_ptrs,
            slots,
            payload.view(torch.int64).view(-1),
            sf.view(-1),
            base.reshape(-1),
            tile_offset,
            cu_stream,
        )
        return payload, sf


class RecomputePreScaleAndPackA:
    """In-place scale recomputed FC1 preactivations by fc31_alpha and emit token-axis fc2_a / fc2_sfa directly."""

    def __init__(self, inner, rows, limit, bindings, *, rht_wgrad: bool = False, rht_sign_mask: int = DEFAULT_RHT_SIGN_MASK):
        self.inner = inner
        self.rows = rows
        self.limit = limit
        self.rht_wgrad = rht_wgrad
        self.rht_sign_mask = rht_sign_mask
        self.fc2_a_field = bindings.names.index("fc2_a")
        self.fc2_sfa_field = bindings.names.index("fc2_sfa")

        def flat(dt, size, align=16):
            return make_fake_compact_tensor(dt, (size,), stride_order=(0,), assumed_align=align)

        self.fn = cute.compile(
            self,
            flat(cutlass.Float32, rows * 2 * inner),
            flat(cutlass.Float32, rows),
            flat(cutlass.Int64, rows, align=8),
            flat(cutlass.Int64, rows // 256, align=8),
            flat(cutlass.Float32, cute.sym_int(), align=4),
            flat(cutlass.Float32, cute.sym_int(), align=4),
            flat(cutlass.Float32, 1, align=4),
            flat(cutlass.Int64, bindings.count, align=8),
            flat(cutlass.Int64, 2, align=8),
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, pre, prob, slots, experts, alpha, fc1_norm, norm, table, base, offset: cutlass.Int32):
        # 128 threads/CTA process [16 rows x 128 inner cols] (both gate and up halves).
        rb, cb, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        local_r = tid // 8
        local_g = tid % 8
        row = rb * 16 + local_r
        col = cb * 128 + local_g * 16
        tile_idx = rb // 16
        tile_base = base[0] + offset
        sm = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout(16 * 132), byte_alignment=16)

        if tile_base + tile_idx < base[1]:
            e_idx = experts[tile_idx]
            a_val = alpha[e_idx]
            fc1_enc = fc1_norm[e_idx]
            p_val = prob[row]
            valid_row = slots[row] >= cutlass.Int64(0)
            if col < self.inner:
                row_base = row * (2 * self.inner)
                sm_base = local_r * 132 + local_g * 16
                gv = cute.make_rmem_tensor((16,), cutlass.Float32)
                uv = cute.make_rmem_tensor((16,), cutlass.Float32)
                av = cute.make_rmem_tensor((16,), cutlass.Float32)
                if valid_row:
                    cute.autovec_copy(cute.make_tensor((pre.iterator + row_base + col).align(16), cute.make_layout(16)), gv)
                    cute.autovec_copy(cute.make_tensor((pre.iterator + row_base + self.inner + col).align(16), cute.make_layout(16)), uv)
                    for j in cutlass.range_constexpr(16):
                        g = gv[j] * a_val
                        u = uv[j] * a_val
                        gv[j] = g
                        uv[j] = u
                        gc, uc, sig = _gate_values(g, u, self.limit)
                        av[j] = ((uc * gc) * sig) * p_val
                    _roundtrip_nvfp4_16(av, fc1_enc)
                else:
                    gv.fill(0.0)
                    uv.fill(0.0)
                    av.fill(0.0)
                cute.autovec_copy(gv, cute.make_tensor((pre.iterator + row_base + col).align(16), cute.make_layout(16)))
                cute.autovec_copy(uv, cute.make_tensor((pre.iterator + row_base + self.inner + col).align(16), cute.make_layout(16)))
                cute.autovec_copy(av, cute.make_tensor((sm.iterator + sm_base).align(16), cute.make_layout(16)))
            cute.arch.sync_threads()
            ch = cb * 128 + tid
            if ch < self.inner:
                vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                for j in cutlass.range_constexpr(16):
                    vals[j] = sm[j * 132 + tid]
                packed, scale = _encode_block(vals, norm[0], rht=self.rht_wgrad, rht_sign_mask=self.rht_sign_mask)
                at = ((tile_base + tile_idx) * self.inner + ch) * 16 + rb % 16
                fc2_a_ptr = cute.make_ptr(cutlass.Int64, table[self.fc2_a_field], AddressSpace.gmem)
                fc2_sfa_ptr = cute.make_ptr(cutlass.Uint8, table[self.fc2_sfa_field], AddressSpace.gmem)
                cute.arch.store(fc2_a_ptr + at, packed)
                cute.arch.store(fc2_sfa_ptr + at, scale.bitcast(cutlass.Uint8))

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, pre, prob, slots, experts, alpha, fc1_norm, norm, table, base, offset: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(pre, prob, slots, experts, alpha, fc1_norm, norm, table, base, offset).launch(
            grid=(self.rows // 16, (self.inner + 127) // 128, 1), block=(128, 1, 1), stream=stream
        )

    def run(self, pre, prob, slots, experts, alpha, fc1_norm, norm, table, base, offset):
        self.fn(
            pre.view(-1),
            prob,
            slots.view(-1),
            experts,
            alpha,
            fc1_norm,
            norm.view(1),
            table,
            base.reshape(-1),
            offset,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
