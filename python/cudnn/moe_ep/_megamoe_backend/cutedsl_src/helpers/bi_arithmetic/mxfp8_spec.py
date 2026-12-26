# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Ordered MXFP8 arithmetic for MegaMoE device code."""

from .mxfp4_spec import combine_half_amax, quantization_encoding_scale as _next_encoding_scale

KINDS = ("mxfp8_e4m3", "mxfp8_e5m2")

BLOCK = 32

MIN_NORMAL = 2.0**-126

FP32_MAX = 3.4028234663852886e38


def data_format(quant_kind):
    if quant_kind not in KINDS:
        raise ValueError("quant_kind must be mxfp8_e4m3 or mxfp8_e5m2")
    return "e4m3" if quant_kind == "mxfp8_e4m3" else "e5m2"


def legacy_fc1_activation(fp, gate, up, *, weight=None, clamp=None):
    if clamp is not None:
        limit = abs(clamp)
        gate = fp.fmin_nan(gate, fp.const(limit))
        up = fp.fmax_nan(fp.fmin_nan(up, fp.const(limit)), fp.const(-limit))
    exponent = fp.mul(gate, fp.const(-1.4426950408889634))
    sigmoid = fp.rcp(fp.add(fp.ex2(exponent), fp.const(1.0)))
    result = fp.mul(fp.mul(sigmoid, gate), up)
    return result if weight is None else fp.mul(result, weight)


def legacy_amax(fp, values):
    """Pin the formerly compiler-selected MAXIMUMF tree, including +0 seed."""
    if len(values) != BLOCK:
        raise ValueError("legacy MXFP8 quantization requires 32 values")
    level = tuple(fp.abs_bits(v) for v in values)
    while len(level) > 1:
        level = tuple(fp.fmax_nan(level[i], level[i + 1]) for i in range(0, len(level), 2))
    return fp.fmax_nan(fp.const(0.0), level[0])


def quantization_scale_value(fp, amax, quant_kind, *, legacy=False, staging=False):
    maximum = 448.0 if data_format(quant_kind) == "e4m3" else 57344.0
    candidate = fp.mul(amax, fp.const(1.0 / maximum))
    if staging:
        candidate = fp.fmax(candidate, fp.const(MIN_NORMAL))
    elif legacy:
        candidate = fp.mul(candidate, fp.const(1.0))
    return fp.ue8m0_roundtrip(candidate)


def quantization_encoding_scale(fp, scale_value, *, legacy=False, staging=False):
    if legacy and not staging:
        return fp.fmin_nan(fp.mul(fp.const(1.0), fp.rcp(scale_value)), fp.const(FP32_MAX))
    return _next_encoding_scale(fp, scale_value, staging=staging)


def legacy_quantize_block_precast(fp, values, *, quant_kind):
    scale = quantization_scale_value(fp, legacy_amax(fp, values), quant_kind, legacy=True)
    encoding = quantization_encoding_scale(fp, scale, legacy=True)
    # The existing legacy epilogue holds FP32 scales and performs its explicit
    # RP UE8M0 store later; the next helper below returns the stored byte.
    return tuple(fp.mul(v, encoding) for v in values), scale


def quantize_half_precast(fp, values, low_amax, high_amax, *, quant_kind):
    if len(values) != 16:
        raise ValueError("MXFP8 next quantization requires 16 values per half")
    scale = quantization_scale_value(fp, combine_half_amax(fp, low_amax, high_amax), quant_kind)
    encoding = quantization_encoding_scale(fp, scale)
    return tuple(fp.mul(v, encoding) for v in values), fp.cvt_out(scale, "ue8m0")


def input_quantize_amax_precast(fp, values, amax, quant_kind, *, normal_scales=True):
    if normal_scales is not True or len(values) not in (16, 32):
        raise ValueError("MXFP8 BI staging requires normal scales and 16 or 32 values")
    scale = quantization_scale_value(fp, amax, quant_kind, staging=True)
    encoding = quantization_encoding_scale(fp, scale, staging=True)
    return tuple(fp.mul(v, encoding) for v in values), fp.cvt_out(scale, "ue8m0")
