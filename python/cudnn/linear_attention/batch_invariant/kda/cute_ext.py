# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/kda/cute_ext.py (2cc98cb7b).

"""Floating-point primitives of the ``kda.bf16.c16`` step kernels.

Extends :class:`cudnn.quantize.batch_invariant.fp_interface.cute.CuteF32` with
the exact inline-PTX instructions emitted by the pinned BT = 16 prefill kernel.
"""

from __future__ import annotations

from cutlass import Float32, Int32
from cutlass._mlir.dialects import arith, llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from cudnn.quantize.batch_invariant.fp_interface.cute import CuteF32


def _asm(result, operands, code: str, constraints: str):
    return llvm.inline_asm(
        result,
        operands,
        code,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _f32_asm(code: str, a, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)], code, "=f,f"))


def _pair_asm(code: str, a, b, cls, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [cls(a).ir_value(loc=loc, ip=ip), cls(b).ir_value(loc=loc, ip=ip)],
            code,
            "=r,f,f" if cls is Float32 else "=r,r,r",
        )
    )


@dsl_user_op
def ex2_approx(a, *, loc=None, ip=None) -> Float32:
    """PTX ``ex2.approx.f32`` (MUFU.EX2), without flush-to-zero."""
    return _f32_asm("ex2.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def rsqrt_approx(a, *, loc=None, ip=None) -> Float32:
    """PTX ``rsqrt.approx.f32`` (MUFU.RSQ)."""
    return _f32_asm("rsqrt.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def tanh_approx(a, *, loc=None, ip=None) -> Float32:
    """PTX ``tanh.approx.f32`` (MUFU.TANH)."""
    return _f32_asm("tanh.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def sub_rn(a, b, *, loc=None, ip=None) -> Float32:
    """PTX ``sub.rn.f32``."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
        )
    )


@dsl_user_op
def cvt_bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    """PTX ``cvt.rn.bf16x2.f32``: ``bf16(lo) | bf16(hi) << 16``, round to nearest even."""
    return _pair_asm("cvt.rn.bf16x2.f32 $0, $1, $2;", hi, lo, Float32, loc, ip)


@dsl_user_op
def cvt_f16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    """PTX ``cvt.rn.f16x2.f32``: ``f16(lo) | f16(hi) << 16``, round to nearest even."""
    return _pair_asm("cvt.rn.f16x2.f32 $0, $1, $2;", hi, lo, Float32, loc, ip)


@dsl_user_op
def cvt_f32_f16(bits, *, loc=None, ip=None) -> Float32:
    """PTX ``cvt.f32.f16`` of the low half of a word: exact."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.u16.u32 h, $1; cvt.f32.f16 $0, h; }",
            "=f,r",
        )
    )


@dsl_user_op
def sub_bf16x2(a, b, *, loc=None, ip=None) -> Int32:
    """PTX ``sub.bf16x2``: the two BF16 differences of a word pair."""
    return _pair_asm("sub.bf16x2 $0, $1, $2;", a, b, Int32, loc, ip)


@dsl_user_op
def mul_bf16x2(a, b, *, loc=None, ip=None) -> Int32:
    """PTX ``mul.bf16x2``: the two BF16 products of a word pair."""
    return _pair_asm("mul.bf16x2 $0, $1, $2;", a, b, Int32, loc, ip)


@dsl_user_op
def bits_as_f32(bits, *, loc=None, ip=None) -> Float32:
    """Reinterpret 32-bit word ``bits`` as binary32."""
    return Float32(arith.bitcast(Float32.mlir_type, Int32(bits).ir_value(loc=loc, ip=ip)))


def bf16_lo_as_f32(bits) -> Float32:
    """Low BF16 of a 32-bit word widened to binary32."""
    return bits_as_f32(Int32(bits) << 16)


def bf16_hi_as_f32(bits) -> Float32:
    """High BF16 of a 32-bit word widened to binary32."""
    return bits_as_f32(Int32(bits) & -65536)


class KdaF32(CuteF32):
    """Shared ``.rn`` FP32 interface plus the ``kda.bf16.c16`` term's instructions."""

    @staticmethod
    def sub(a, b):
        """``sub.rn.f32``."""
        return sub_rn(a, b)

    @staticmethod
    def ex2(a):
        """``ex2.approx.f32`` (no flush-to-zero, matching the prefill kernel)."""
        return ex2_approx(a)

    @staticmethod
    def rsqrt(a):
        """``rsqrt.approx.f32``."""
        return rsqrt_approx(a)

    @staticmethod
    def tanh(a):
        """``tanh.approx.f32``."""
        return tanh_approx(a)

    @staticmethod
    def bf16x2(lo, hi):
        """``cvt.rn.bf16x2.f32``."""
        return cvt_bf16x2(lo, hi)

    @staticmethod
    def f16x2(lo, hi):
        """``cvt.rn.f16x2.f32``."""
        return cvt_f16x2(lo, hi)

    @staticmethod
    def widen_f16(bits):
        """Low FP16 of a word widened to binary32."""
        return cvt_f32_f16(bits)

    @staticmethod
    def sub_bf16x2(a, b):
        """``sub.bf16x2``."""
        return sub_bf16x2(a, b)

    @staticmethod
    def mul_bf16x2(a, b):
        """``mul.bf16x2``."""
        return mul_bf16x2(a, b)

    @staticmethod
    def widen_lo(bits):
        """Low BF16 of a word widened to binary32."""
        return bf16_lo_as_f32(bits)

    @staticmethod
    def widen_hi(bits):
        """High BF16 of a word widened to binary32."""
        return bf16_hi_as_f32(bits)
