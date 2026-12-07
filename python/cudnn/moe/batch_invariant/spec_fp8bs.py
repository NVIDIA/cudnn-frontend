# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""The block-scale fp8 MoE classes ``moe.e4m3bs.<act>`` (DeepSeek-style fp8: e4m3 experts with one fp32 scale per 128x128
block, e4m3 activations with one fp32 scale per 1x128 block) and ``moe.e4m3bs32.<act>`` (the same recipe on 32x32 weight
blocks and 1x32 activation blocks: ``deepseek_fp8_block_size=32``, the re-blocked TP shards prims-TS serves), and the
quantizer class ``fp8bs.quant`` they are built on (at 128 or 32 elements per scale).

The 32-wide class is the 128-wide class with the block as a parameter: the same chains, bodies and record spaces; its GEMM
core is ``gemm.e4m3.kblock32`` (:func:`reduction_kblock`: ONE ``mma32`` step per block, promoted per step; a different term from
``gemm.e4m3.kblock128`` at the same operands, so a different class and fingerprint), its quantizer the radix-32 instance of the
block digit. The dense block-scale GEMM module keeps the 128-wide class alone; the 32-wide core's term and fingerprint are
declared here (the MoE package's own).

The routing, the activations (:func:`.spec.glu_elem` / :func:`.spec.act_elem`: every typed activation of the layer) and
the combine are the bf16 classes' (:mod:`.spec`). The GEMM folds are the dense block-scale class's
(:mod:`flashinfer.gemm.batch_invariant.spec`: ``gemm.e4m3.kblock128``, the per-tensor fp8 ``mma32`` step folded per
128-element K block and promoted in block order as ``fma.rn(mul.rn(s_a, s_b), P_kb, acc)``) at ``K = H`` and ``K = I``; the
grouped GEMM is a placement of that class. The block scales are the fold's own operands, so GEMM1 is the bf16 class's chain
on the promoted accumulators as they stand (no alpha, no per-token scale, no static scale) and GEMM2 the plain ``cvt_bf16``.

The quantizer class ``fp8bs.quant`` (the activations per token, the intermediate per expanded row, the expert weights per
128x128 block at preparation) is the canon engine's block digit and three chains, declared once here and evaluated by every
placement (the symbolic terms, the exact and the vectorised CPU references, the standalone kernel, the fused GEMM1 epilogue):

* ``amax = fmaxc-tree(fabs(x_e))``, ``e`` in 0..127: one ``pairwise`` digit of radix 128 (:func:`block_reduction`), placed
  ``[(V, reg), (128 / V, lane)]`` by whoever computes it (:func:`block_amax_placement`);
* ``s = fmaxc(div(amax, 448), fp32(1e-12))`` (:func:`scale_term`): the fp32 dequantization scale the GEMM class reads (the
  floor gives a zero block a finite scale: FlashInfer's recipe ``(amax / 448).clamp(1e-12)``);
* ``inv = div(1, s)`` (:func:`inv_term`): the correctly rounded reciprocal, formed once per block;
* ``q = cvt.rn.satfinite.e4m3(mul(x, inv))`` (:func:`quant_elem`): one multiply and the declared saturating conversion per
  element (FlashInfer's torch recipe divides by ``s``; the class multiplies by the reciprocal: one term in every placement).

Every S-expression this module builds is the reference model's (the Lean cases compare them textually:
``lean/BIKernels/FP8BlockQuant.lean`` for the quantizer, ``MoEFp8Bs.lean`` for the class).
"""

from __future__ import annotations

import numbers

from typing import Any

from cudnn.quantize.batch_invariant.canon import Digit
from cudnn.quantize.batch_invariant.fp_interface import exact as fp32

BLOCK = 128

BLOCKS = (128, 32)

E4M3_MAX = 448.0

SCALE_EPS = fp32.to_f32(1e-12)

AMAX_IDENTITY_NOTE = "fmaxc(v, +0) == v for every v >= +0; every leaf is fabs(x) >= +0 and never -0"


def leaf_value(fp: Any, x: Any) -> Any:
    """The reduction leaf: ``fabs(x)`` of the (exactly widened) input element."""
    return fp.fabs(x)


def check_block(block: int) -> int:
    """``deepseek_fp8_block_size`` as one of ``BLOCKS``: an integer, never a truncated or converted value (a fractional
    size has no class)."""
    if type(block) is int and block in BLOCKS:
        return block
    if isinstance(block, bool) or not isinstance(block, numbers.Integral) or block not in BLOCKS:
        raise ValueError(f"fp8bs.quant: deepseek_fp8_block_size must be one of {BLOCKS} (an integer), got {block!r}")
    return int(block)


def elem_digit(block: int = BLOCK) -> Digit:
    return Digit(
        "elem",
        check_block(block),
        "pairwise",
        combine=lambda fp, a, b: fp.fmaxc(a, b),
        identity_note=AMAX_IDENTITY_NOTE,
    )


def scale_term(fp: Any, amax: Any) -> Any:
    """``s = fmaxc(div(amax, 448), 1e-12)``: the block's fp32 dequantization scale (the ``max.f32`` the kernels issue is
    commutative; the canonical S-expression sorts its operands)."""
    return fp.fmaxc(fp.div(amax, fp.const(E4M3_MAX)), fp.const(SCALE_EPS))


def inv_term(fp: Any, s: Any) -> Any:
    """``inv = div(1, s)``: the correctly rounded reciprocal of the block scale, formed once per block."""
    return fp.div(fp.const(1.0), s)


def quant_pre(fp: Any, x: Any, inv: Any) -> Any:
    """``mul(x, inv)``: the value the e4m3 conversion rounds (the fp32 part of :func:`quant_elem`)."""
    return fp.mul(x, inv)


def block_chain(fp: Any, amax: Any):
    """``(s, inv)`` of a block from its amax."""
    s = scale_term(fp, amax)
    return s, inv_term(fp, s)
