# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact reference implementation and host-side math helpers for ``oblivious_uniform``.

Every element at logical global index ``g = offset + i`` is derived exclusively from
``(seed, param_id, g, dtype, low, high)`` via Philox4x32-10:

* For 32-bit and 16-bit floating-point dtypes (``float32``, ``bfloat16``, ``float16``):
  ``group = g >> 2``, ``lane = g & 3``, counter ``(lo32(group), hi32(group), lo32(param_id), hi32(param_id))``,
  key ``(lo32(seed), hi32(seed))``. The 32-bit Philox word ``u = r[lane]`` maps to
  ``u01 = float32(u >> 8) * 2^-24``, ``v = min(fma_rn_f32(u01, float32(high - low), float32(low)), max_val)``,
  and rounds to the target dtype via IEEE-754 round-to-nearest-even.
* For ``float64``:
  ``group = g >> 1``, ``lane = g & 1``, using ``(r0, r1)`` for ``lane == 0`` and
  ``(r2, r3)`` for ``lane == 1`` to construct an exact 53-bit mantissa
  ``bits53 = ((w_hi >> 11) << 32) | w_lo``, ``u01 = float64(bits53) * 2^-53``,
  ``v = min(fma_rn_f64(u01, high - low, low), max_val)``.

This module has no CuTe DSL dependency and no eager PyTorch dependency.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import hashlib
import math
import struct
from fractions import Fraction
from typing import Any

PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10

_U32_MASK = 0xFFFFFFFF
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1

_F32_MAX = 3.4028234663852886e38
_BF16_MAX = 3.3895313892515355e38
_FP16_MAX = 65504.0
_INV_2_24 = 2.0**-24
_INV_2_53 = 2.0**-53

SUPPORTED_DTYPE_TAGS = ("float32", "bfloat16", "float16", "float64")


def _load_libm_fma() -> Any:
    if hasattr(math, "fma"):
        return math.fma
    for name in ("m", "libm.so.6", "libSystem.B.dylib", "ucrtbase"):
        path = ctypes.util.find_library(name) if name == "m" else name
        if not path:
            continue
        try:
            lib = ctypes.CDLL(path)
            fn = lib.fma
            fn.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
            fn.restype = ctypes.c_double
            return fn
        except (OSError, AttributeError):
            continue
    return None


_FMA_F64_IMPL = _load_libm_fma()


def _validate_int64_like(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"oblivious_uniform: {name} must be an int, got {type(value).__name__}.")
    if value < _I64_MIN or value > _U64_MAX:
        raise ValueError(f"oblivious_uniform: {name} must fit in 64 bits ([{_I64_MIN}, {_U64_MAX}]); got {value}.")
    return value & _U64_MASK


def seed_to_uint64(seed: int) -> int:
    """Normalize a signed or unsigned 64-bit integer seed to an unsigned 64-bit integer."""
    return _validate_int64_like(seed, "seed")


@functools.lru_cache(maxsize=1024)
def _hash_param_str_to_signed_i64(param_id: str) -> int:
    digest = hashlib.sha256(param_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "little", signed=False)
    return val - (1 << 64) if val >= (1 << 63) else val


def param_id_to_uint64(param_id: int | str) -> int:
    """Convert a stable parameter identifier (``int`` or ``str``) to a deterministic uint64.

    Strings are UTF-8 encoded and hashed with SHA-256 (first 8 bytes, little-endian),
    independent of ``PYTHONHASHSEED``, platform, or Python version.
    """
    if isinstance(param_id, str):
        return _hash_param_str_to_signed_i64(param_id) & _U64_MASK
    if isinstance(param_id, bool) or not isinstance(param_id, int):
        raise TypeError(f"oblivious_uniform: param_id must be an int or str, got {type(param_id).__name__}.")
    return _validate_int64_like(param_id, "param_id")


def param_id_to_signed_int64(param_id: int | str) -> int:
    """Fast host-side conversion of ``param_id`` directly to signed int64 for kernel launch."""
    t = type(param_id)
    if t is str:
        return _hash_param_str_to_signed_i64(param_id)
    if t is int:
        if _I64_MIN <= param_id <= _I64_MAX:
            return param_id
        if _I64_MAX < param_id <= _U64_MAX:
            return param_id - (1 << 64)
        raise ValueError(f"oblivious_uniform: param_id must fit in 64 bits ([{_I64_MIN}, {_U64_MAX}]); got {param_id}.")
    if isinstance(param_id, str):
        return _hash_param_str_to_signed_i64(str(param_id))
    return uint64_to_signed_int64(param_id_to_uint64(param_id))


def uint64_to_signed_int64(value: int) -> int:
    """Reinterpret a uint64 in ``[0, 2^64 - 1]`` as two's-complement signed int64."""
    return value - (1 << 64) if value >= (1 << 63) else value


def philox4x32_10(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> tuple[int, int, int, int]:
    """Exact 10-round Philox4x32-10 bijection (Salmon et al., SC'11)."""
    c0 &= _U32_MASK
    c1 &= _U32_MASK
    c2 &= _U32_MASK
    c3 &= _U32_MASK
    k0 &= _U32_MASK
    k1 &= _U32_MASK
    for r in range(PHILOX_ROUNDS):
        p0 = PHILOX_M0 * c0
        p1 = PHILOX_M1 * c2
        hi0 = (p0 >> 32) & _U32_MASK
        lo0 = p0 & _U32_MASK
        hi1 = (p1 >> 32) & _U32_MASK
        lo1 = p1 & _U32_MASK
        c0 = (hi1 ^ c1 ^ k0) & _U32_MASK
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & _U32_MASK
        c3 = lo0
        if r < PHILOX_ROUNDS - 1:
            k0 = (k0 + PHILOX_W0) & _U32_MASK
            k1 = (k1 + PHILOX_W1) & _U32_MASK
    return c0, c1, c2, c3


def _f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & _U32_MASK))[0]


def _f64_to_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _bits_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & _U64_MASK))[0]


def _f32_bits_to_bf16_bits(bits: int) -> int:
    """IEEE-754 round-to-nearest-even from FP32 bits to BF16 bits."""
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return ((bits >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def _bf16_bits_to_f32(bf16_bits: int) -> float:
    return _bits_to_f32((bf16_bits & 0xFFFF) << 16)


def _fp16_round(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _fp16_to_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _bits_to_fp16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _cast_f32_to_dtype_value(x_f32: float, dtype_tag: str) -> float:
    if dtype_tag == "float32":
        return x_f32
    if dtype_tag == "bfloat16":
        return _bf16_bits_to_f32(_f32_bits_to_bf16_bits(_f32_to_bits(x_f32)))
    if dtype_tag == "float16":
        return _fp16_round(x_f32)
    raise ValueError(f"Unsupported 32-bit/16-bit dtype tag: {dtype_tag!r}")


def _prev_representable(val: float, dtype_tag: str) -> float:
    """Largest finite value in ``dtype_tag`` strictly less than ``val``."""
    if dtype_tag == "float64":
        return math.nextafter(val, -math.inf)
    if dtype_tag == "float32":
        bits = _f32_to_bits(val)
        if (bits & 0x7FFFFFFF) == 0:
            return _bits_to_f32(0x80000001)
        if bits & 0x80000000:
            return _bits_to_f32(bits + 1)
        return _bits_to_f32(bits - 1)
    if dtype_tag == "bfloat16":
        bits = _f32_bits_to_bf16_bits(_f32_to_bits(val))
        if (bits & 0x7FFF) == 0:
            return _bf16_bits_to_f32(0x8001)
        if bits & 0x8000:
            return _bf16_bits_to_f32(bits + 1)
        return _bf16_bits_to_f32(bits - 1)
    if dtype_tag == "float16":
        bits = _fp16_to_bits(val)
        if (bits & 0x7FFF) == 0:
            return _bits_to_fp16(0x8001)
        if bits & 0x8000:
            return _bits_to_fp16(bits + 1)
        return _bits_to_fp16(bits - 1)
    raise ValueError(f"Unsupported dtype tag: {dtype_tag!r}")


@functools.lru_cache(maxsize=256, typed=True)
def resolve_bounds(low: float, high: float, dtype_tag: str) -> tuple[float, float, float]:
    """Validate ``[low, high)`` and return ``(low_compute, scale_compute, max_val)``.

    Guaranteed invariant: for every valid ``u01`` in ``[0, 1)``,
    ``round_dtype(min(fma(u01, scale_compute, low_compute), max_val))`` lies in
    ``[dtype(low), dtype(high))`` whenever ``dtype(low) < dtype(high)``, or equals
    ``dtype(low)`` when ``dtype(low) == dtype(high)``.
    """
    if isinstance(low, bool) or not isinstance(low, (int, float)):
        raise TypeError(f"oblivious_uniform: low must be a real number, got {type(low).__name__}.")
    if isinstance(high, bool) or not isinstance(high, (int, float)):
        raise TypeError(f"oblivious_uniform: high must be a real number, got {type(high).__name__}.")
    low_f = float(low)
    high_f = float(high)
    if not (math.isfinite(low_f) and math.isfinite(high_f)):
        raise ValueError(f"oblivious_uniform: low and high must be finite; got low={low}, high={high}.")
    if low_f > high_f:
        raise ValueError(f"oblivious_uniform: requires low <= high; got low={low}, high={high}.")

    # Canonicalize signed zero (-0.0 -> +0.0) so bounds caching (which treats -0.0 == +0.0)
    # and PTX min/fma instructions always produce call-order-independent output bytes.
    low_f = low_f + 0.0
    high_f = high_f + 0.0

    if dtype_tag == "float64":
        span = high_f - low_f
        if not math.isfinite(span):
            raise ValueError(f"oblivious_uniform: high - low overflows float64; got low={low}, high={high}.")
        if low_f >= high_f:
            return low_f, 0.0, low_f
        return low_f, span, math.nextafter(high_f, -math.inf) + 0.0

    if dtype_tag == "float32":
        dtype_max = _F32_MAX
    elif dtype_tag == "bfloat16":
        dtype_max = _BF16_MAX
    elif dtype_tag == "float16":
        dtype_max = _FP16_MAX
    else:
        raise ValueError(f"oblivious_uniform: unsupported dtype tag {dtype_tag!r}.")

    if abs(low_f) > dtype_max or abs(high_f) > dtype_max:
        raise ValueError(f"oblivious_uniform: bounds [{low}, {high}] exceed finite range of {dtype_tag} ([{-dtype_max}, {dtype_max}]).")

    span = high_f - low_f
    if not math.isfinite(span) or span > _F32_MAX:
        raise ValueError(f"oblivious_uniform: high - low overflows float32; got low={low}, high={high}.")

    low_f32 = _f32_round(low_f) + 0.0
    high_f32 = _f32_round(high_f) + 0.0
    low_t = _cast_f32_to_dtype_value(low_f32, dtype_tag) + 0.0
    high_t = _cast_f32_to_dtype_value(high_f32, dtype_tag) + 0.0
    if low_t >= high_t:
        return low_t, 0.0, low_t

    scale_f32 = _f32_round(span)
    max_val = _prev_representable(high_t, dtype_tag) + 0.0
    if max_val < low_t:
        max_val = low_t
    return low_f32, scale_f32, max_val


def fma_rn_f32(a: float, b: float, c: float) -> float:
    """Bit-exact IEEE-754 single-precision fused multiply-add via Boldo-Melquiond round-to-odd."""
    ab = a * b  # Exact in FP64: two 24-bit significands have <= 48 bits.
    s = ab + c
    bb = s - ab
    err = (ab - (s - bb)) + (c - bb)
    if err != 0.0 and math.isfinite(s):
        bits = _f64_to_bits(s)
        if (bits & 1) == 0:
            same_sign = (s > 0.0 and err > 0.0) or (s < 0.0 and err < 0.0)
            bits = bits + 1 if same_sign else bits - 1
            s = _bits_to_f64(bits)
    return _f32_round(s)


def fma_rn_f64(a: float, b: float, c: float) -> float:
    """Bit-exact IEEE-754 double-precision fused multiply-add."""
    if _FMA_F64_IMPL is not None:
        return float(_FMA_F64_IMPL(a, b, c))
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def oblivious_uniform_element(
    global_index: int,
    low: float = 0.0,
    high: float = 1.0,
    dtype_tag: str = "float32",
    *,
    seed: int = 0,
    param_id: int | str = 0,
) -> float:
    """Compute one exact element at logical global index ``global_index`` in pure Python."""
    if global_index < 0:
        raise ValueError(f"global_index must be >= 0; got {global_index}.")
    seed_u64 = seed_to_uint64(seed)
    param_u64 = param_id_to_uint64(param_id)
    k0 = seed_u64 & _U32_MASK
    k1 = (seed_u64 >> 32) & _U32_MASK
    p0 = param_u64 & _U32_MASK
    p1 = (param_u64 >> 32) & _U32_MASK
    low_c, scale_c, max_val = resolve_bounds(low, high, dtype_tag)

    if dtype_tag == "float64":
        group = global_index >> 1
        lane = global_index & 1
        r0, r1, r2, r3 = philox4x32_10(group & _U32_MASK, (group >> 32) & _U32_MASK, p0, p1, k0, k1)
        w_hi, w_lo = (r0, r1) if lane == 0 else (r2, r3)
        bits53 = ((w_hi >> 11) << 32) | w_lo
        u01 = float(bits53) * _INV_2_53
        val = fma_rn_f64(u01, scale_c, low_c)
        return val if val < max_val else max_val

    group = global_index >> 2
    lane = global_index & 3
    words = philox4x32_10(group & _U32_MASK, (group >> 32) & _U32_MASK, p0, p1, k0, k1)
    u01 = float(words[lane] >> 8) * _INV_2_24
    val = fma_rn_f32(u01, scale_c, low_c)
    if val > max_val:
        val = max_val
    return _cast_f32_to_dtype_value(val, dtype_tag)


def _philox4x32_10_torch(groups_i64: Any, p0: int, p1: int, k0: int, k1: int) -> tuple[Any, Any, Any, Any]:
    """Vectorized exact Philox4x32-10 in PyTorch int64 arithmetic."""
    import torch

    dev = groups_i64.device
    c0 = groups_i64 & _U32_MASK
    c1 = (groups_i64 >> 32) & _U32_MASK
    c2 = torch.full_like(c0, p0, dtype=torch.int64, device=dev)
    c3 = torch.full_like(c0, p1, dtype=torch.int64, device=dev)
    rk0 = k0
    rk1 = k1
    for r in range(PHILOX_ROUNDS):
        # 32-bit unsigned products fit cleanly in signed int64 when split at 16 bits,
        # avoiding signed int64 overflow for products >= 2^63.
        a0_lo = c0 & 0xFFFF
        a0_hi = c0 >> 16
        m0_lo = PHILOX_M0 & 0xFFFF
        m0_hi = PHILOX_M0 >> 16
        ll0 = a0_lo * m0_lo
        mid0 = a0_hi * m0_lo + a0_lo * m0_hi + (ll0 >> 16)
        lo0 = (ll0 & 0xFFFF) | ((mid0 & 0xFFFF) << 16)
        hi0 = (a0_hi * m0_hi + (mid0 >> 16)) & _U32_MASK

        a1_lo = c2 & 0xFFFF
        a1_hi = c2 >> 16
        m1_lo = PHILOX_M1 & 0xFFFF
        m1_hi = PHILOX_M1 >> 16
        ll1 = a1_lo * m1_lo
        mid1 = a1_hi * m1_lo + a1_lo * m1_hi + (ll1 >> 16)
        lo1 = (ll1 & 0xFFFF) | ((mid1 & 0xFFFF) << 16)
        hi1 = (a1_hi * m1_hi + (mid1 >> 16)) & _U32_MASK

        c0 = (hi1 ^ c1 ^ rk0) & _U32_MASK
        c1 = lo1
        c2 = (hi0 ^ c3 ^ rk1) & _U32_MASK
        c3 = lo0
        if r < PHILOX_ROUNDS - 1:
            rk0 = (rk0 + PHILOX_W0) & _U32_MASK
            rk1 = (rk1 + PHILOX_W1) & _U32_MASK
    return c0, c1, c2, c3


def _fma_rn_f32_torch(a_f64: Any, b_f64: float, c_f64: float) -> Any:
    """Vectorized bit-exact FP32 FMA via FP64 TwoSum + Boldo-Melquiond round-to-odd."""
    import torch

    ab = a_f64 * b_f64
    s = ab + c_f64
    bb = s - ab
    err = (ab - (s - bb)) + (c_f64 - bb)
    bits = s.view(torch.int64)
    needs_nudge = (err != 0.0) & torch.isfinite(s) & ((bits & 1) == 0)
    same_sign = ((s > 0.0) & (err > 0.0)) | ((s < 0.0) & (err < 0.0))
    delta = torch.where(same_sign, torch.ones_like(bits), -torch.ones_like(bits))
    nudged = torch.where(needs_nudge, bits + delta, bits).view(torch.float64)
    return nudged.to(torch.float32)


def oblivious_uniform_reference(
    shape: tuple[int, ...],
    low: float = 0.0,
    high: float = 1.0,
    *,
    dtype: Any = None,
    seed: int = 0,
    param_id: int | str = 0,
    offset: int = 0,
    device: Any = "cpu",
) -> Any:
    """Bit-exact PyTorch reference implementation of :func:`oblivious_uniform`."""
    import torch

    if dtype is None:
        dtype = torch.float32
    dtype_map = {
        torch.float32: "float32",
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
        torch.float64: "float64",
    }
    if dtype not in dtype_map:
        raise TypeError(f"oblivious_uniform_reference: unsupported dtype {dtype}.")
    dtype_tag = dtype_map[dtype]
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"oblivious_uniform_reference: offset must be a non-negative int; got {offset!r}.")

    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel == 0:
        resolve_bounds(low, high, dtype_tag)
        seed_to_uint64(seed)
        param_id_to_uint64(param_id)
        return torch.empty(shape, dtype=dtype, device=device)

    seed_u64 = seed_to_uint64(seed)
    param_u64 = param_id_to_uint64(param_id)
    k0 = seed_u64 & _U32_MASK
    k1 = (seed_u64 >> 32) & _U32_MASK
    p0 = param_u64 & _U32_MASK
    p1 = (param_u64 >> 32) & _U32_MASK
    low_c, scale_c, max_val = resolve_bounds(low, high, dtype_tag)

    dev = torch.device(device)
    if dtype_tag == "float64":
        start_group = offset >> 1
        end_group = (offset + numel - 1) >> 1
        groups = torch.arange(start_group, end_group + 1, dtype=torch.int64, device=dev)
        r0, r1, r2, r3 = _philox4x32_10_torch(groups, p0, p1, k0, k1)
        b0 = ((r0 >> 11) << 32) | r1
        b1 = ((r2 >> 11) << 32) | r3
        bits53 = torch.stack((b0, b1), dim=-1).reshape(-1)
        head = offset & 1
        bits53 = bits53[head : head + numel]
        u01 = bits53.to(torch.float64) * _INV_2_53
        # Evaluate exact IEEE-754 FP64 FMA elementwise on CPU to guarantee zero
        # rounding discrepancy vs hardware fma.rn.f64.
        u01_list = u01.cpu().tolist()
        vals = [min(fma_rn_f64(u, scale_c, low_c), max_val) for u in u01_list]
        return torch.tensor(vals, dtype=torch.float64, device=dev).reshape(shape)

    start_group = offset >> 2
    end_group = (offset + numel - 1) >> 2
    groups = torch.arange(start_group, end_group + 1, dtype=torch.int64, device=dev)
    r0, r1, r2, r3 = _philox4x32_10_torch(groups, p0, p1, k0, k1)
    words = torch.stack((r0, r1, r2, r3), dim=-1).reshape(-1)
    head = offset & 3
    words = words[head : head + numel]
    u01_f64 = (words >> 8).to(torch.float64) * _INV_2_24
    val_f32 = _fma_rn_f32_torch(u01_f64, float(scale_c), float(low_c))
    val_f32 = torch.minimum(val_f32, torch.tensor(max_val, dtype=torch.float32, device=dev))
    return val_f32.to(dtype).reshape(shape)
