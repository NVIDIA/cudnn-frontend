# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The delta-rule residual operand ``Y = beta * (W .* V - projection)`` formed in FP32 from the FP32 MMA projection.

The projection ``K decay @ S`` is already FP32 in TMEM.  ``residual_pair``, ``residual_operand`` and
``residual_from_fp32_and_operand`` form the write-gated value, the residual and the beta scaling in FP32 and round once
into the packed Y operand for both BF16 and FP16 (KDA scales by the per-token ``beta`` with ``W`` equal to one; GDN-2
scales by the per-value write gate ``W`` with beta folded into K decay).  ``gdn_residual_operand`` applies the same
FP32 residual for GDN and GDP in BF16 while keeping packed FP16 subtraction.
Register-only: the caller still owns the projection-ready wait and the packed-Y publication.
"""

import cutlass
import cutlass.cute as cute

from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fadd2, ffma2, fmul2, fp32_to_fp16, sub_f16x2


@cute.jit
def residual_pair(value_word, projection0=None, projection1=None, *, dtype: cutlass.Constexpr):
    """Return two FP32 residuals ``V - projection`` for the backward dBeta accumulation.

    ``value_word`` packs two values of compile-time ``dtype`` (BF16 or FP16).  Supply both FP32 projection components, or
    omit both for a zero-state projection.  Both BF16 and FP16 widen ``value_word`` to FP32 and subtract without an
    intermediate 16-bit cast.
    """
    v0, v1 = f16x2_to_f32(value_word, dtype=dtype)
    if cutlass.const_expr(projection0 is None):
        return v0, v1
    return fadd2(v0, v1, -projection0, -projection1)


@cute.jit
def residual_operand(value_word, projection0=None, projection1=None, beta0=None, beta1=None, *, w_word=None, dtype: cutlass.Constexpr):
    """Pack ``Y = beta * (W .* V - projection)`` for two io-dtype elements.

    ``value_word`` (and ``w_word`` when given) pack two values of compile-time ``dtype``; the projection and beta
    components are FP32 registers.  Omit the projections for a zero state, the betas where beta is already folded into the
    operands (GDN-2, prep-fed KDA), ``w_word`` where there is no write gate (KDA).  Both BF16 and FP16 form the result
    in FP32 and round once into ``dtype``.
    """
    v0, v1 = f16x2_to_f32(value_word, dtype=dtype)
    if cutlass.const_expr(w_word is not None):
        w0, w1 = f16x2_to_f32(w_word, dtype=dtype)
        if cutlass.const_expr(projection0 is None):
            r0, r1 = fmul2(w0, w1, v0, v1)
        else:
            r0, r1 = ffma2(w0, w1, v0, v1, -projection0, -projection1)
    elif cutlass.const_expr(projection0 is None):
        r0, r1 = v0, v1
    else:
        r0, r1 = fadd2(v0, v1, -projection0, -projection1)
    if cutlass.const_expr(beta0 is not None):
        r0, r1 = fmul2(r0, r1, beta0, beta1)
    return fp32_to_fp16(r0, r1, dtype=dtype)


@cute.jit
def residual_from_fp32_and_operand(v0, v1, projection0=None, projection1=None, beta0=None, beta1=None, *, dtype: cutlass.Constexpr):
    """Return ``(diff0, diff1, y_word)`` from pre-unpacked FP32 values ``(v0, v1)``.

    Used by backward paths that hoist FP16 ``cvt.f32.f16`` unpacking before the projection-ready wait to hide
    conversion latency while still forming both the FP32 ``dBeta`` residual and the packed ``Y`` operand once.
    """
    if cutlass.const_expr(projection0 is None):
        diff0, diff1 = v0, v1
    else:
        diff0, diff1 = fadd2(v0, v1, -projection0, -projection1)
    if cutlass.const_expr(beta0 is not None):
        r0, r1 = fmul2(diff0, diff1, beta0, beta1)
    else:
        r0, r1 = diff0, diff1
    return diff0, diff1, fp32_to_fp16(r0, r1, dtype=dtype)


@cute.jit
def gdn_residual_operand(value_word, projection0, projection1, *, dtype: cutlass.Constexpr):
    """Pack the bare GDN/GDP state-update residual ``Y = V - projection`` for two io-dtype elements.

    ``value_word`` packs two values of compile-time ``dtype`` (BF16 or FP16); ``projection0`` and ``projection1``
    are FP32 registers.  BF16 widens ``value_word`` to FP32, subtracts ``projection`` in FP32, and rounds once into
    BF16; FP16 rounds ``projection`` to FP16 and keeps packed FP16 subtraction.
    """
    if cutlass.const_expr(dtype == cutlass.BFloat16):
        return residual_operand(value_word, projection0, projection1, dtype=dtype)
    return sub_f16x2(value_word, fp32_to_fp16(projection0, projection1, dtype=dtype), dtype)
