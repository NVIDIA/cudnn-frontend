# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Ordered WIRE arithmetic for MegaMoE device code."""

FP32_MAX = 3.4028234663852886e38


def combine_amax(fp, values):
    if len(values) not in (16, 32):
        raise ValueError("combine quantization requires 16 or 32 values")
    maximum = values[0]
    for value in values[1:]:
        maximum = fp.max_xorsign_abs(maximum, value)
    return fp.abs_bits(maximum)


def combine_decode_scale(fp, scale, *, combine_dtype):
    if combine_dtype == "nvfp4":
        return fp.mul(fp.widen(scale), fp.const(1.0 / 6.0))
    if combine_dtype == "mxfp8":
        if hasattr(fp, "widen_ue8m0"):
            return fp.widen_ue8m0(scale)
        return fp.widen(fp.op("cvt.rn.bf16.ue8m0", scale))
    raise ValueError("quantized combine dtype must be nvfp4 or mxfp8")


def combine_decode_value(fp, decoded_value, scale, *, combine_dtype):
    """The caller supplies the exact FP32 widening of an E2M1/E4M3 code."""
    return fp.mul(decoded_value, combine_decode_scale(fp, scale, combine_dtype=combine_dtype))


def combine_quantize_block_precast(fp, values, *, combine_dtype):
    """Logical-hidden-order amax and explicit RN encoding; caller packs data.

    Values are FP32 widenings of FC2's already rounded BF16 wire. The helper
    returns FP32 values for the existing vector RN conversion to E2M1/E4M3
    and the SF Numeric stored by both return carriers.
    """
    size = 16 if combine_dtype == "nvfp4" else 32 if combine_dtype == "mxfp8" else 0
    if len(values) != size:
        raise ValueError("combine block must have 16 NVFP4 or 32 MXFP8 values")
    maximum = combine_amax(fp, values)
    return combine_quantize_amax_precast(fp, values, maximum, combine_dtype=combine_dtype)


def combine_quantize_amax_precast(fp, values, maximum, *, combine_dtype):
    """Scale lane-local values after the canonical shared block amax."""
    if combine_dtype not in ("nvfp4", "mxfp8"):
        raise ValueError("quantized combine dtype must be nvfp4 or mxfp8")
    if combine_dtype == "nvfp4":
        scale = fp.cvt_out(maximum, "bf16")
        decode_scale = combine_decode_scale(fp, scale, combine_dtype=combine_dtype)
    else:
        decode_scale = fp.ue8m0_roundtrip(fp.mul(maximum, fp.const(1.0 / 448.0)))
        scale = fp.cvt_out(decode_scale, "ue8m0")
    encoding = fp.fmin(fp.rcp(decode_scale), fp.const(FP32_MAX))
    mask = fp.fmin(fp.mul(decode_scale, fp.const(1e30)), fp.const(1.0))
    encoding = fp.mul(encoding, mask)
    return tuple(fp.mul(value, encoding) for value in values), scale
