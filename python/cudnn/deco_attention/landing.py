# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exp-free E4M3 P from raw log2-domain scores (Q carries the softmax scale): one packed FMA per pair against
2^-139 and a per-row bias lands round(1024 * (s - anchor + p_bias)) on the FP32 subnormal grid, read as an FP16 2^x.
Folding the scale into Q and the anchor into the bias follows TRT-LLM DeCo-Attention (arXiv 2611.32035)."""

import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from cudnn.frost.tile_dsl.pointwise import LAND_BIAS_BITS, LAND_SCALE_BITS, f16x2_sum_to_f32_pair

LAND_SCALE = float.fromhex("0x1p-139")
LAND_BIAS = LAND_BIAS_BITS * float.fromhex("0x1p-149")


def land_bias(shift):
    """Per-row FMA addend: LAND_BIAS - shift * 2^-139, rounded onto the subnormal grid (shift = anchor - p_bias)."""
    return cute.math.fma(-shift, cutlass.Float32(LAND_SCALE), cutlass.Float32(LAND_BIAS))


def _land_e4m3x16(vals, b):
    body = [
        "{ .reg .b64 pa, pz, pA, pB; .reg .b32 z0, z1, w<8>, s<8>; .reg .b16 lo, hi; "
        f"mov.b32 z0, 0f{LAND_SCALE_BITS:08X}; mov.b64 pA, {{z0, z0}}; mov.b64 pB, {{$21, $21}}; "
    ]
    for k in range(8):
        body.append(f"mov.b64 pa, {{${5 + 2 * k}, ${6 + 2 * k}}}; fma.rn.f32x2 pz, pa, pA, pB; mov.b64 {{z0, z1}}, pz; cvt.pack.sat.u16.s32 w{k}, z1, z0; ")
    for j in range(4):
        body.append(f"cvt.rn.satfinite.e4m3x2.f16x2 lo, w{2 * j}; cvt.rn.satfinite.e4m3x2.f16x2 hi, w{2 * j + 1}; mov.b32 ${j}, {{lo, hi}}; ")
    body.append(
        "add.rn.f16x2 s0, w0, w1; add.rn.f16x2 s1, w2, w3; add.rn.f16x2 s2, w4, w5; add.rn.f16x2 s3, w6, w7; "
        "add.rn.f16x2 s4, s0, s1; add.rn.f16x2 s5, s2, s3; add.rn.f16x2 $4, s4, s5; }"
    )
    *words, ssum = inline_ptx("".join(body), write_only_types=[cutlass.Int32] * 5, read_only_args=list(vals) + [b])
    return cutlass.Vector.from_elements(tuple(words), cutlass.Int32), ssum


def land_chunk64(chunk_s, b):
    """16 words of E4M3 P and the FP32 row-sum pair (even, odd lane) of one 64-column chunk of raw log2 scores."""
    groups = [_land_e4m3x16(tuple(cutlass.Float32(chunk_s[16 * g + i]) for i in range(16)), b) for g in (0, 1, 2, 3)]
    words = [w[j] for w, _ in groups for j in (0, 1, 2, 3)]
    sums = [sm for _, sm in groups]
    p01 = f16x2_sum_to_f32_pair(sums[0], sums[1])
    p23 = f16x2_sum_to_f32_pair(sums[2], sums[3])
    pair = cutlass.Vector.from_elements((p01[0] + p23[0], p01[1] + p23[1]), cutlass.Float32)
    return cutlass.Vector.from_elements(tuple(words), cutlass.Int32), pair


def _land_e4m3x16_nosum(vals, b):
    body = [
        "{ .reg .b64 pa, pz, pA, pB; .reg .b32 z0, z1, w<8>; .reg .b16 lo, hi; "
        f"mov.b32 z0, 0f{LAND_SCALE_BITS:08X}; mov.b64 pA, {{z0, z0}}; mov.b64 pB, {{$20, $20}}; "
    ]
    for k in range(8):
        body.append(f"mov.b64 pa, {{${4 + 2 * k}, ${5 + 2 * k}}}; fma.rn.f32x2 pz, pa, pA, pB; mov.b64 {{z0, z1}}, pz; cvt.pack.sat.u16.s32 w{k}, z1, z0; ")
    for j in range(4):
        body.append(f"cvt.rn.satfinite.e4m3x2.f16x2 lo, w{2 * j}; cvt.rn.satfinite.e4m3x2.f16x2 hi, w{2 * j + 1}; mov.b32 ${j}, {{lo, hi}}; ")
    body.append("}")
    words = inline_ptx("".join(body), write_only_types=[cutlass.Int32] * 4, read_only_args=list(vals) + [b])
    return list(words)


def land_chunk64_nosum(chunk_s, b):
    """16 words of E4M3 P of one 64-column chunk of raw log2 scores; the row sum comes from the PV MMA's ones column."""
    words = []
    for g in (0, 1, 2, 3):
        words += _land_e4m3x16_nosum(tuple(cutlass.Float32(chunk_s[16 * g + i]) for i in range(16)), b)
    return cutlass.Vector.from_elements(tuple(words), cutlass.Int32)
