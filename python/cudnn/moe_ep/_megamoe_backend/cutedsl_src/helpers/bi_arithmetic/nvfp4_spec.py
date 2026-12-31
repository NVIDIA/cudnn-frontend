# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Ordered NVFP4 arithmetic for MegaMoE device code."""

SF_VEC = 16

LOG2_E = 1.4426950408889634

FP32_MAX = 3.4028234663852886e38


def fc1_activation(fp, gate, up, *, alpha=None, weight=None, clamp=None):
    """FP32 dequantization, ordinary SwiGLU and optional early route weight.

    Clamp atoms intentionally differ from the BF16 class: the NVFP4 kernel
    uses ``min.f32`` and ``min.xorsign.abs.f32``, without ``.NaN``.
    """
    if alpha is not None:
        gate = fp.mul(gate, alpha)
        up = fp.mul(up, alpha)
    if clamp is not None:
        limit = fp.const(abs(clamp))
        gate = fp.fmin(gate, limit)
        up = fp.min_xorsign_abs(up, limit)
    exponent = fp.mul(gate, fp.const(-LOG2_E))
    sigmoid = fp.rcp(fp.add(fp.ex2(exponent), fp.const(1.0)))
    result = fp.mul(fp.mul(up, gate), sigmoid)
    if weight is not None:
        result = fp.mul(result, weight)
    return result


def quantization_scale(fp, amax, *, norm=None):
    candidate = fp.mul(amax, fp.const(1.0 / 6.0))
    if norm is not None:
        candidate = fp.mul(candidate, norm)
    return fp.cvt_out(candidate, "e4m3")


def quantization_encoding_scale(fp, scale, *, norm=None):
    scale_rt = fp.widen_e4m3(scale)
    reciprocal = fp.rcp(scale_rt)
    if norm is not None:
        reciprocal = fp.mul(norm, reciprocal)
    reciprocal = fp.fmin(reciprocal, fp.const(FP32_MAX))
    mask = fp.fmin(fp.mul(scale_rt, fp.const(1e30)), fp.const(1.0))
    return fp.mul(reciprocal, mask)


def _quantize_amax_precast(fp, values, amax, norm):
    scale = quantization_scale(fp, amax, norm=norm)
    encoding_scale = quantization_encoding_scale(fp, scale, norm=norm)
    return tuple(fp.mul(v, encoding_scale) for v in values), scale


def block_amax(fp, values):
    if len(values) != SF_VEC:
        raise ValueError("NVFP4 MegaMoE quantization requires exactly 16 values")
    amax = values[0]
    for value in values[1:]:
        amax = fp.max_xorsign_abs(amax, value)
    return fp.abs_bits(amax)


def quantize_block_precast(fp, values, *, norm=None):
    """FC1 block16: return scaled FP32 values and the E4M3 scale.

    The amax is the actual left fold of xorsign-abs maxima, with its sign
    cleared once afterwards. The capped, softly masked approximate reciprocal
    is deliberately not replaced by a correctly rounded division.

    The device caller converts the returned FP32 vector to packed E2M1 using
    the DSL's vector conversion. Scalar sub-byte Numeric values cannot be
    materialized by every supported DSL version.
    """
    return _quantize_amax_precast(fp, values, block_amax(fp, values), norm)


def quantize_block(fp, values, *, norm=None):
    """The full FC1 block16 quantization, including E2M1 RN conversion."""
    scaled, scale = quantize_block_precast(fp, values, norm=norm)
    return tuple(fp.cvt_out(v, "e2m1") for v in scaled), scale


def input_block_amax(fp, values):
    if len(values) != SF_VEC:
        raise ValueError("NVFP4 MegaMoE input quantization requires 16 values")
    amax = fp.const(0.0)
    for value in values:
        amax = fp.fmax(amax, fp.fmax(value, fp.neg(value)))
    return amax


def input_quantize_block_precast(fp, values, *, norm):
    """The fixed input-stage recipe; its amax differs from FC1 quantization."""
    return _quantize_amax_precast(fp, values, input_block_amax(fp, values), norm)


def input_quantize_block(fp, values, *, norm):
    scaled, scale = input_quantize_block_precast(fp, values, norm=norm)
    return tuple(fp.cvt_out(v, "e2m1") for v in scaled), scale


def fc2_output(fp, accumulator, *, alpha=None):
    """Optional per-expert FP32 dequantization followed by BF16 wire storage."""
    if alpha is not None:
        accumulator = fp.mul(accumulator, alpha)
    return fp.cvt_out(accumulator, "bf16")
