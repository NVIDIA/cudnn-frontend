# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Ordered MXFP4 arithmetic for MegaMoE device code."""

BLOCK = 32

HALF = 16

FP32_MAX = 3.4028234663852886e38

MIN_NORMAL = 2.0**-126


def data_format(quant_kind):
    if quant_kind not in ("mxfp4", "mxfp4_mxfp8"):
        raise ValueError("quant_kind must be mxfp4 or mxfp4_mxfp8")
    return "e2m1" if quant_kind == "mxfp4" else "e4m3"


def half_amax(fp, values):
    """FC1: a left fold of xorsign-abs maxima over one logical half-block."""
    if len(values) != HALF:
        raise ValueError("MXFP4 FC1 quantization requires 16 values per half")
    maximum = values[0]
    for value in values[1:]:
        maximum = fp.max_xorsign_abs(maximum, value)
    return fp.abs_bits(maximum)


def input_half_amax(fp, values):
    """Input staging: number maxima from +0, retaining its actual association."""
    if len(values) not in (HALF, BLOCK):
        raise ValueError("MXFP4 input quantization requires 16 or 32 values")
    maximum = fp.const(0.0)
    for value in values:
        maximum = fp.fmax(maximum, fp.fmax(value, fp.neg(value)))
    return maximum


def combine_half_amax(fp, low, high):
    """Both physical owners use logical low-half first, high-half second."""
    return fp.fmax(low, high)


def block_amax(fp, values):
    if len(values) != BLOCK:
        raise ValueError("MXFP4 quantization requires exactly 32 values")
    return combine_half_amax(fp, half_amax(fp, values[:HALF]), half_amax(fp, values[HALF:]))


def input_block_amax(fp, values, quant_kind):
    if len(values) != BLOCK:
        raise ValueError("MXFP4 input quantization requires exactly 32 values")
    data_format(quant_kind)
    if quant_kind == "mxfp4":
        return input_half_amax(fp, values)
    return combine_half_amax(fp, input_half_amax(fp, values[:HALF]), input_half_amax(fp, values[HALF:]))


def quantization_scale_value(fp, amax, quant_kind, *, staging=False):
    limit = 6.0 if data_format(quant_kind) == "e2m1" else 448.0
    candidate = fp.mul(amax, fp.const(1.0 / limit))
    if staging:
        candidate = fp.fmax(candidate, fp.const(MIN_NORMAL))
    # The real epilogue rounds to UE8M0, converts to BF16, then widens FP32.
    # In particular byte zero is 2^-127, rather than a floating-point zero.
    return fp.ue8m0_roundtrip(candidate)


def quantization_encoding_scale(fp, scale_value, *, staging=False):
    encoding = fp.fmin(fp.rcp(scale_value), fp.const(FP32_MAX))
    if not staging:
        mask = fp.fmin(fp.mul(scale_value, fp.const(1e30)), fp.const(1.0))
        encoding = fp.mul(encoding, mask)
    return encoding


def quantize_amax_precast(fp, values, amax, quant_kind, *, staging=False):
    """Return scaled FP32 values and a stored UE8M0 byte, before vector cvt.

    Input staging clamps the candidate scale to the minimum normal FP32 value
    and omits FC1's soft mask. They intentionally name different chains.
    """
    if len(values) not in (HALF, BLOCK):
        raise ValueError("MXFP4 quantization requires 16 or 32 values")
    scale_value = quantization_scale_value(fp, amax, quant_kind, staging=staging)
    stored_scale = fp.cvt_out(scale_value, "ue8m0")
    encoding = quantization_encoding_scale(fp, scale_value, staging=staging)
    return tuple(fp.mul(value, encoding) for value in values), stored_scale


def quantize_half_precast(fp, values, low_amax, high_amax, *, quant_kind):
    if len(values) != HALF:
        raise ValueError("MXFP4 FC1 quantization requires 16 values per half")
    return quantize_amax_precast(fp, values, combine_half_amax(fp, low_amax, high_amax), quant_kind)


def quantize_block_precast(fp, values, quant_kind):
    return quantize_amax_precast(fp, values, block_amax(fp, values), quant_kind)


def input_quantize_block_precast(fp, values, quant_kind):
    return quantize_amax_precast(fp, values, input_block_amax(fp, values, quant_kind), quant_kind, staging=True)
