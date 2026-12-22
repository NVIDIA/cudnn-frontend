# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact rational arithmetic for the post-MMA SM120 fixup and epilogue.

The tensor-core step is deliberately opaque here. These functions consume FP32
partial sums and model the ordered chunk fold, optional FP32 alpha multiply, and
one round-to-nearest-even conversion to BF16 or FP16.
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction

MMA_K = 64
FORMATS = {
    "fp32": (23, 127, -126, 127, 31),
    "bf16": (7, 127, -126, 127, 15),
    "f16": (10, 15, -14, 15, 15),
}
NAN_BITS = {"fp32": 0x7FC00000, "bf16": 0x7FC0, "f16": 0x7E00}


def _inf_bits(fmt: str, sign: int) -> int:
    _p, bias, _emin, emax, sp = FORMATS[fmt]
    return (sign << sp) | ((emax + bias + 1) << _p)


def _bits(value: Fraction, fmt: str, sign: int) -> int:
    p, bias, emin, emax, sp = FORMATS[fmt]
    magnitude = abs(value)
    exponent = math.floor(math.log2(float(magnitude)))
    while Fraction(2) ** (exponent + 1) <= magnitude:
        exponent += 1
    while Fraction(2) ** exponent > magnitude:
        exponent -= 1
    quantum_exponent = max(exponent, emin) - p
    quantum = magnitude / Fraction(2) ** quantum_exponent
    rounded = quantum.numerator // quantum.denominator
    remainder = quantum - rounded
    if remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and rounded % 2 == 1):
        rounded += 1
    if rounded == 1 << (p + 1):
        rounded >>= 1
        quantum_exponent += 1
    if rounded < 1 << p:
        return (sign << sp) | rounded
    field = quantum_exponent + p + bias
    if field > emax + bias:
        return _inf_bits(fmt, sign)
    return (sign << sp) | (field << p) | (rounded - (1 << p))


def bits_f32(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def from_bits_f32(value: int) -> float:
    return struct.unpack("<f", struct.pack("<I", value & 0xFFFFFFFF))[0]


def add_f32(left: float, right: float) -> float:
    """Return one IEEE binary32 addition with round-to-nearest-even."""
    if math.isnan(left) or math.isnan(right):
        return float("nan")
    if math.isinf(left) or math.isinf(right):
        if math.isinf(left) and math.isinf(right) and (left < 0) != (right < 0):
            return float("nan")
        return left if math.isinf(left) else right
    if left == 0.0 and right == 0.0:
        both_negative = math.copysign(1.0, left) < 0 and math.copysign(1.0, right) < 0
        return -0.0 if both_negative else 0.0
    exact = Fraction(left) + Fraction(right)
    if exact == 0:
        return 0.0
    return from_bits_f32(_bits(exact, "fp32", int(exact < 0)))


def mul_f32(left: float, right: float) -> float:
    """Return one IEEE binary32 multiplication with round-to-nearest-even."""
    if math.isnan(left) or math.isnan(right):
        return float("nan")
    sign = (math.copysign(1.0, left) < 0) ^ (math.copysign(1.0, right) < 0)
    if math.isinf(left) or math.isinf(right):
        if left == 0.0 or right == 0.0:
            return float("nan")
        return from_bits_f32(_inf_bits("fp32", int(sign)))
    if left == 0.0 or right == 0.0:
        return -0.0 if sign else 0.0
    exact = Fraction(left) * Fraction(right)
    return from_bits_f32(_bits(exact, "fp32", int(exact < 0)))


def cvt_rn(value: float, fmt: str) -> int:
    """Convert an FP32 value to a BF16, FP16, or FP32 bit pattern with RNE."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown output format {fmt!r}")
    if math.isnan(value):
        return NAN_BITS[fmt]
    if math.isinf(value):
        return _inf_bits(fmt, int(value < 0))
    if value == 0.0:
        return int(math.copysign(1.0, value) < 0) << FORMATS[fmt][4]
    return _bits(Fraction(value), fmt, int(value < 0))


def fold_f32(partials) -> float:
    """Fold partials from +0 in their supplied order."""
    accumulator = 0.0
    for partial in partials:
        accumulator = add_f32(accumulator, partial)
    return accumulator


def epilogue_bits(accumulator: float, alpha: float | None, fmt: str) -> int:
    """Apply optional FP32 alpha and one output conversion."""
    value = accumulator if alpha is None else mul_f32(accumulator, alpha)
    return cvt_rn(value, fmt)


def fixup_bits(partials, alpha: float | None, fmt: str) -> int:
    """Predict the output bits from FP32 chunk partials."""
    return epilogue_bits(fold_f32(partials), alpha, fmt)


def chunk_k_ranges(k: int, chunks: int) -> list[tuple[int, int]]:
    """Return ascending K ranges for a valid whole-step chunk schedule."""
    if chunks < 1:
        raise ValueError(f"chunks must be positive, got {chunks}")
    if chunks > 1 and (k % chunks != 0 or (k // chunks) % MMA_K != 0):
        raise ValueError(f"K={k} and chunks={chunks} do not define whole {MMA_K}-element steps")
    per_chunk = k // chunks
    return [(index * per_chunk, (index + 1) * per_chunk) for index in range(chunks)]


def zero_tail_preserves(accumulator: float) -> bool:
    """Return whether IEEE add(acc, +0) preserves the accumulator bits."""
    return bits_f32(add_f32(accumulator, 0.0)) == bits_f32(accumulator)
