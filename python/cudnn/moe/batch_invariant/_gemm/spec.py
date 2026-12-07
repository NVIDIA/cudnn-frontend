# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dataflow of the dense GEMM classes (bf16; e4m3 / e5m2 with a per-tensor scale).

Per output element (m, n): a single ``fold`` digit over the K-steps of one ``tcgen05.mma`` (16 bf16 elements
per step on ``kind::f16``, 32 fp8 elements on ``kind::f8f6f4``), ``D_{t+1} = MMA(D_t, A[m, step t], B[step t, n])``
from ``D_0 = +0``, then the epilogue chain: for the fp8 classes ``mul.rn(D, alpha)`` with ``alpha = mul.rn(a_scale,
b_scale)``, the two per-tensor fp32 scales of :func:`flashinfer.bmm_fp8` multiplied once on the device, then exactly
one ``cvt.rn`` to the output dtype. ``MMA`` is the opaque hardware K-step; a 32-wide fp8 step is a different
primitive from the 16-wide bf16 step, so the fp8 classes are different terms from the bf16 class at every K. Tile
shapes, 1-/2-CTA MMA, clusters, raster order, swizzle, pipeline depth and the store path are placements that leave
this sequence untouched (verified bitwise on hardware, since no CPU model of the MMA step exists).

Two consistency classes per format:

* ``gemm.<fmt>.kfold``: one fold over all K-steps from +0;
* ``gemm.<fmt>.kchunk[C]``: K cut into ``C`` equal chunks (``C`` a function of the weight shape and the format only,
  never of M: :func:`flashinfer.gemm.batch_invariant.schedule.chunks_for`), each chunk an MMA fold from +0, the
  chunk partials folded in chunk order with ``add.rn`` from +0. A split kernel computes the chunks on different
  CTAs and folds them in a fixup pass; the in-CTA chunk fold computes the same boundaries inside one CTA.

The fp8 classes carry the suffix ``.scaled`` (``gemm.e4m3.kfold.scaled``): the chain multiplies by ``alpha`` once,
after the fold (the fixup applies it for the workspace split; the in-CTA fold after its last chunk).

Each class has a biased variant (``BIAS_NOTE``): the bias of the output column, widened from bf16 to binary32 exactly, is
added once with ``add.rn`` to the fully reduced accumulator before the single ``cvt.rn``; the fold is untouched.

The block-scale fp8 class ``gemm.e4m3.kblock128`` (format key ``e4m3_bs``; :func:`flashinfer.gemm_fp8_nt_groupwise` with
``scale_granularity_mnk = (1, 128, 128)``): the same e4m3 ``mma32`` step, but K is folded in blocks of ``BLOCK_K`` elements
(one fp8 smem stage: 4 steps), each block an ``mma32`` fold from +0, and the block partials are folded in block order from +0
with ``fma.rn(mul.rn(s_a[m, kb], s_b[n // SCALE_BLOCK_N, kb]), P_kb, acc)``: A's fp32 scale of the row's 1x128 block and B's
fp32 scale of the 128x128 weight block, leaves of the fold (:func:`reduction_blockscale`). No chain scalar (the conversion
alone), no split variant. A different term from the per-tensor fp8 fold at every K (Lean ``kblock128_ne_kfold32``).
"""

from __future__ import annotations

FP8_BLOCKSCALE_FMTS = ("e4m3_bs",)

BLOCK_K = 128  # elements of K per scale block: the class constant (scale_granularity_mnk = (1, 128, 128))

NVFP4_FMTS = ("nvfp4", "nvfp4_k128")

MXFP4_FMTS = ("mxfp4", "mxfp4_k128")

MXFP8_FMTS = ("mxfp8", "mxfp8_k64")

MX_MIXED_FMTS = ("mxfp4w8a", "mxfp4w8a_k64")

MX_FMTS = MXFP8_FMTS + MXFP4_FMTS + MX_MIXED_FMTS  # the UE8M0 formats

FP4_FMTS = NVFP4_FMTS + MXFP4_FMTS

BLOCK_SCALED = frozenset(MX_FMTS + NVFP4_FMTS)  # formats whose step takes scale-factor operands (the leaf carries them)

MMA_K_OF = {
    "bf16": 16,
    "e4m3": 32,
    "e5m2": 32,
    "mxfp8": 32,
    "mxfp8_k64": 64,
    "nvfp4": 64,
    "nvfp4_k128": 128,
    "mxfp4": 64,
    "mxfp4_k128": 128,
    "mxfp4w8a": 32,
    "mxfp4w8a_k64": 64,
    "e4m3_bs": 32,
}

MMA_OP_OF = {
    "bf16": "mma_bf16_k16",
    "e4m3": "mma_fp8_k32",
    "e5m2": "mma_fp8_k32",
    "mxfp8": "mma_mxfp8_k32",
    "mxfp8_k64": "mma_mxfp8_k64",
    "nvfp4": "mma_nvfp4_k64",
    "nvfp4_k128": "mma_nvfp4_k128",
    "mxfp4": "mma_mxfp4_k64",
    "mxfp4_k128": "mma_mxfp4_k128",
    "mxfp4w8a": "mma_mxfp4w8a_k32",
    "mxfp4w8a_k64": "mma_mxfp4w8a_k64",
    "e4m3_bs": "mma_fp8_k32",
}

ELEM_BITS_OF = {
    "bf16": 16,
    "e4m3": 8,
    "e5m2": 8,
    "mxfp8": 8,
    "mxfp8_k64": 8,
    "nvfp4": 4,
    "nvfp4_k128": 4,
    "mxfp4": 4,
    "mxfp4_k128": 4,
    "mxfp4w8a": 8,
    "mxfp4w8a_k64": 8,
    "e4m3_bs": 8,
}

A_ELEM_BITS_OF = dict(ELEM_BITS_OF)

B_ELEM_BITS_OF = {**ELEM_BITS_OF, "mxfp4w8a": 4, "mxfp4w8a_k64": 4}

MMA_RATE_OF = {
    "bf16": 1.0,
    "e4m3": 2.0,
    "e5m2": 2.0,
    "mxfp8": 2.0,
    "mxfp8_k64": 2.0,
    "nvfp4": 4.0,
    "nvfp4_k128": 4.0,
    "mxfp4": 4.0,
    "mxfp4_k128": 4.0,
    "mxfp4w8a": 2.0,  # the mixed step runs on the ``kind::mxf8f6f4`` pipeline: the 8-bit kind's rate
    "mxfp4w8a_k64": 2.0,
    "e4m3_bs": 2.0,
}

SF_VEC = {
    "mxfp8": 32,
    "mxfp8_k64": 32,
    "nvfp4": 16,
    "nvfp4_k128": 16,
    "mxfp4": 32,
    "mxfp4_k128": 32,
    "mxfp4w8a": 32,
    "mxfp4w8a_k64": 32,
}  # elements per block scale

SF_FMT = {
    "mxfp8": "e8m0",
    "mxfp8_k64": "e8m0",
    "nvfp4": "e4m3",
    "nvfp4_k128": "e4m3",
    "mxfp4": "e8m0",
    "mxfp4_k128": "e8m0",
    "mxfp4w8a": "e8m0",
    "mxfp4w8a_k64": "e8m0",
}  # the block scale's format

SF_ATOM_ROWS, SF_ATOM_KBLOCKS = 128, 4


def k_granule(in_fmt: str) -> int:
    """The K granule of the body's operand rows: a whole number of block scales and of 16-byte TMA rows of the narrower
    operand (32 elements for every block-scaled format), or 128 elements for the sm_100 mixed class, whose e2m1 weight the
    TMA unpacks into the instruction's 8-bit container in 64-byte (128-element) runs of the global row: the K extent and
    the row stride must be whole runs (``blocks/blockscaled_mx_mixed.py``)."""
    import math

    if in_fmt == "mxfp4w8a":
        return 128
    row = 128 // min(A_ELEM_BITS_OF[in_fmt], B_ELEM_BITS_OF[in_fmt])  # elements per 16-byte row of the narrower operand
    vec = SF_VEC.get(in_fmt, MMA_K_OF[in_fmt])
    return vec * row // math.gcd(vec, row)


def k_steps(K: int, in_fmt: str = "bf16") -> int:
    return -(-K // MMA_K_OF[in_fmt])
