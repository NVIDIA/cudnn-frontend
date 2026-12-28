# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SM100+ CuTeDSL primitives for NVFP4 training quantization."""

from __future__ import annotations

import cutlass
from cutlass import cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int64, T, Uint16, Uint32, Uint64, dsl_user_op

DEFAULT_RHT_SIGN_MASK = 0xB4D2
NVFP4_INVERSE_SPLIT = float.fromhex("0x1.fffffep+118")


@dsl_user_op
def cvt_rs_e2m1x4(v3, v2, v1, v0, rbits, *, loc=None, ip=None) -> Uint16:
    """SM100 hardware stochastic-rounding FP32x4 -> packed E2M1x4 (16 bits).

    PTX places the 4th float operand (`v0`) in the lowest nibble [3:0] and the
    1st float operand (`v3`) in the highest nibble [15:12], so passing
    ``(v3, v2, v1, v0)`` yields sequential little-endian memory order.
    """
    res = llvm.inline_asm(
        T.i16(),
        [
            Float32(v3).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Uint32(rbits).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rs.satfinite.e2m1x4.f32 $0, {$1, $2, $3, $4}, $5;",
        "=h,f,f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint16(res)


@dsl_user_op
def cvt_rn_e2m1x8_f32(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None) -> Uint32:
    """SM100 hardware RNE FP32x8 -> packed E2M1x8 (32 bits, little-endian sequential order)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
            Float32(v4).ir_value(loc=loc, ip=ip),
            Float32(v5).ir_value(loc=loc, ip=ip),
            Float32(v6).ir_value(loc=loc, ip=ip),
            Float32(v7).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b8 b0, b1, b2, b3;"
        " cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;"
        " cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;"
        " cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;"
        " cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;"
        " mov.b32 $0, {b0, b1, b2, b3}; }",
        "=r,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def mulhi_u32(a, b, *, loc=None, ip=None) -> Uint32:
    """Unsigned 32x32 -> high 32 bits (`mul.hi.u32`)."""
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
        "mul.hi.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def max_abs_bf16x2(a, b, *, loc=None, ip=None) -> Uint32:
    """Hardware packed BF16x2 abs-max (`max.xorsign.abs.bf16x2`). Clear sign bit before reading final result."""
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
        "max.xorsign.abs.bf16x2 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def max_abs_f16x2(a, b, *, loc=None, ip=None) -> Uint32:
    """Hardware packed FP16x2 abs-max (`max.xorsign.abs.f16x2`). Clear sign bit before reading final result."""
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
        "max.xorsign.abs.f16x2 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def bf16x2_abs_max_to_f32(packed_u32, *, loc=None, ip=None) -> Float32:
    """Extract max(|lo|, |hi|) as non-negative FP32 from packed BF16x2 bits (zero cvt instructions)."""
    res = llvm.inline_asm(
        T.f32(),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 lo, hi; .reg .f32 fl, fh;"
        " shl.b32 lo, $1, 16;"
        " and.b32 lo, lo, 0x7FFF0000;"
        " and.b32 hi, $1, 0x7FFF0000;"
        " mov.b32 fl, lo;"
        " mov.b32 fh, hi;"
        " max.f32 $0, fl, fh; }",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def f16x2_abs_max_to_f32(packed_u32, *, loc=None, ip=None) -> Float32:
    """Extract max(|lo|, |hi|) as non-negative FP32 from packed FP16x2 bits."""
    res = llvm.inline_asm(
        T.f32(),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 clean; .reg .b16 lo, hi; .reg .f32 fl, fh;"
        " and.b32 clean, $1, 0x7FFF7FFF;"
        " mov.b32 {lo, hi}, clean;"
        " cvt.f32.f16 fl, lo;"
        " cvt.f32.f16 fh, hi;"
        " max.f32 $0, fl, fh; }",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def redux_max_u32(val, *, loc=None, ip=None) -> Uint32:
    """Single-instruction 32-thread warp unsigned max (`redux.sync.max.u32`)."""
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(val).ir_value(loc=loc, ip=ip)],
        "redux.sync.max.u32 $0, $1, 0xFFFFFFFF;",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def atomic_max_u32_addr(addr_i64, val, *, loc=None, ip=None) -> None:
    """Global-memory relaxed unsigned 32-bit atomic max (exact for non-negative IEEE-754 FP32 bit patterns)."""
    llvm.inline_asm(
        None,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 %old; atom.relaxed.gpu.global.max.u32 %old, [$0], $1; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atomic_add_u32_acq_rel_addr(addr_i64, val, *, loc=None, ip=None) -> Uint32:
    """Global-memory acquire-release unsigned 32-bit atomic add returning prior value."""
    res = llvm.inline_asm(
        T.i32(),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def ld_u32_relaxed_gpu_addr(addr_i64, *, loc=None, ip=None) -> Uint32:
    """Global-memory relaxed GPU-scope unsigned 32-bit load."""
    res = llvm.inline_asm(
        T.i32(),
        [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.gpu.global.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def st_u32_relaxed_gpu_addr(addr_i64, val, *, loc=None, ip=None) -> None:
    """Global-memory relaxed GPU-scope unsigned 32-bit store."""
    llvm.inline_asm(
        None,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u32(addr_i64, val, *, loc=None, ip=None) -> None:
    """Aligned 4-byte global store (`st.global.u32`)."""
    llvm.inline_asm(
        None,
        [Int64(addr_i64).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v4_u32(addr_i64, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
    """Aligned 16-byte global vector store (`st.global.v4.u32`)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr_i64).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def philox4x32_7(c0: Uint32, c1: Uint32, c2: Uint32, c3: Uint32, k0: Uint32, k1_const: cutlass.Constexpr):
    """7-round Philox4x32 counter-based PRNG returning 4 independent Uint32 words (128 bits)."""
    M0 = Uint32(0xD2511F53)
    M1 = Uint32(0xCD9E8D57)
    x0, x1, x2, x3 = c0, c1, c2, c3
    for r_idx in cutlass.range_constexpr(7):
        hi0 = mulhi_u32(M0, x0)
        lo0 = M0 * x0
        hi1 = mulhi_u32(M1, x2)
        lo1 = M1 * x2
        nx0 = hi1 ^ x1 ^ (k0 + Uint32((r_idx * 0x9E3779B9) & 0xFFFFFFFF))
        nx1 = lo1
        nx2 = hi0 ^ x3 ^ Uint32((k1_const + r_idx * 0xBB67AE85) & 0xFFFFFFFF)
        nx3 = lo0
        x0, x1, x2, x3 = nx0, nx1, nx2, nx3
    return x0, x1, x2, x3


@cute.jit
def raw_amax_16(raw, in_dtype: cutlass.Constexpr) -> Float32:
    """Hardware packed abs-max of 16 elements in BF16/FP16 (or FP32 fallback) without FP32 conversion."""
    if cutlass.const_expr(in_dtype == cutlass.BFloat16):
        u = cute.recast_tensor(raw, Uint32)
        a0 = max_abs_bf16x2(u[0], u[1])
        a1 = max_abs_bf16x2(u[2], u[3])
        a2 = max_abs_bf16x2(u[4], u[5])
        a3 = max_abs_bf16x2(u[6], u[7])
        return bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(a0, a1), max_abs_bf16x2(a2, a3)))
    if cutlass.const_expr(in_dtype == cutlass.Float16):
        u = cute.recast_tensor(raw, Uint32)
        a0 = max_abs_f16x2(u[0], u[1])
        a1 = max_abs_f16x2(u[2], u[3])
        a2 = max_abs_f16x2(u[4], u[5])
        a3 = max_abs_f16x2(u[6], u[7])
        return f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(a0, a1), max_abs_f16x2(a2, a3)))
    return cute.math.abs(raw.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)


@cute.jit
def pack_e2m1_16_sr(values, inv: Float32, r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32) -> Int64:
    """Scale 16 FP32 values by `inv` and stochastically round to one Int64 packed E2M1x16 word."""
    s = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(0, 16, 2):
        s[i], s[i + 1] = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (inv, inv), rnd="rn", ftz=False)
    h0 = cvt_rs_e2m1x4(s[3], s[2], s[1], s[0], r0).to(Uint64)
    h1 = cvt_rs_e2m1x4(s[7], s[6], s[5], s[4], r1).to(Uint64)
    h2 = cvt_rs_e2m1x4(s[11], s[10], s[9], s[8], r2).to(Uint64)
    h3 = cvt_rs_e2m1x4(s[15], s[14], s[13], s[12], r3).to(Uint64)
    word = h0 | (h1 << Uint64(16)) | (h2 << Uint64(32)) | (h3 << Uint64(48))
    return word.bitcast(Int64)


@cute.jit
def pack_e2m1_16_rn(values, inv: Float32) -> Int64:
    """Scale 16 FP32 values by `inv` and round-to-nearest-even to one Int64 packed E2M1x16 word."""
    s = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(0, 16, 2):
        s[i], s[i + 1] = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (inv, inv), rnd="rn", ftz=False)
    lo = cvt_rn_e2m1x8_f32(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]).to(Uint64)
    hi = cvt_rn_e2m1x8_f32(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]).to(Uint64)
    return (lo | (hi << Uint64(32))).bitcast(Int64)


@cute.jit
def rht16_inplace(values, sign_mask: cutlass.Constexpr):
    """In-register orthogonal 16-point Random Hadamard Transform: v <- (1/4) * H_16 * diag(s) * v.

    Since Q = (1/4) * H_16 * diag(s) is orthogonal (Q^T Q = Q Q^T = I_16),
    applying this identically to both GEMM reduction operands preserves inner products:
    (A Q^T)(B Q^T)^T = A B^T.

    Stages 2–4 pair independent FP32 butterflies on SM100+ while preserving
    the scalar operation order and round-to-nearest mode in each lane.
    """
    for i in cutlass.range_constexpr(16):
        if cutlass.const_expr((sign_mask >> i) & 1):
            values[i] = -values[i]
    for base in cutlass.range_constexpr(0, 16, 2):
        a, b = values[base], values[base + 1]
        values[base] = a + b
        values[base + 1] = a - b
    for base in cutlass.range_constexpr(0, 16, 4):
        p0 = (values[base], values[base + 1])
        p1 = (values[base + 2], values[base + 3])
        values[base], values[base + 1] = cute.arch.add_packed_f32x2(p0, p1, rnd="rn", ftz=False)
        values[base + 2], values[base + 3] = cute.arch.sub_packed_f32x2(p0, p1, rnd="rn", ftz=False)
    for base in cutlass.range_constexpr(0, 16, 8):
        for j in cutlass.range_constexpr(0, 4, 2):
            p0 = (values[base + j], values[base + j + 1])
            p1 = (values[base + j + 4], values[base + j + 5])
            values[base + j], values[base + j + 1] = cute.arch.add_packed_f32x2(p0, p1, rnd="rn", ftz=False)
            values[base + j + 4], values[base + j + 5] = cute.arch.sub_packed_f32x2(p0, p1, rnd="rn", ftz=False)
    quarter2 = (Float32(0.25), Float32(0.25))
    for j in cutlass.range_constexpr(0, 8, 2):
        p0 = (values[j], values[j + 1])
        p1 = (values[j + 8], values[j + 9])
        s = cute.arch.add_packed_f32x2(p0, p1, rnd="rn", ftz=False)
        d = cute.arch.sub_packed_f32x2(p0, p1, rnd="rn", ftz=False)
        values[j], values[j + 1] = cute.arch.mul_packed_f32x2(s, quarter2, rnd="rn", ftz=False)
        values[j + 8], values[j + 9] = cute.arch.mul_packed_f32x2(d, quarter2, rnd="rn", ftz=False)


@cute.jit
def scale_index_f8_128x4(row: Int64, group: Int64, groups_per_row_padded: Int64) -> Int64:
    """F8_128x4 swizzled byte offset for logical [row, group]."""
    scale_block = (row >> Int64(7)) * (groups_per_row_padded >> Int64(2)) + (group >> Int64(2))
    return scale_block * Int64(512) + (row & Int64(31)) * Int64(16) + ((row & Int64(127)) >> Int64(5)) * Int64(4) + (group & Int64(3))


@cute.jit
def swiglu_fwd_scalar(g: Float32, u: Float32, has_clamp: cutlass.Constexpr, limit: Float32) -> Float32:
    """SwiGLU forward: ``silu(g) * u`` with optional clamp ``g <= limit, |u| <= limit``."""
    if cutlass.const_expr(has_clamp):
        g = cute.math.min(g, limit)
        u = cute.math.max(cute.math.min(u, limit), -limit)
    sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp2(g * Float32(-1.4426950408889634), fastmath=True))
    return (g * sig) * u


@cute.jit
def swiglu_bwd_scalar(g: Float32, u: Float32, da: Float32, has_clamp: cutlass.Constexpr, limit: Float32):
    """SwiGLU backward: returns ``(dG, dU)`` matching :func:`swiglu_fwd_scalar`."""
    gc = g
    uc = u
    if cutlass.const_expr(has_clamp):
        gc = cute.math.min(g, limit)
        uc = cute.math.max(cute.math.min(u, limit), -limit)
    sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp2(gc * Float32(-1.4426950408889634), fastmath=True))
    silu = gc * sig
    dg = (da * uc) * (sig + silu * (Float32(1.0) - sig))
    du = da * silu
    if cutlass.const_expr(has_clamp):
        if g > limit:
            dg = Float32(0.0)
        if cute.math.abs(u) > limit:
            du = Float32(0.0)
    return dg, du
