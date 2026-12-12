# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""The fp8 per-tensor MoE classes ``moe.e4m3.<act>`` (W8A8): the declared chains around the fp8 GEMM folds.

The routing, the activations (:func:`.spec.glu_pre` / :func:`.spec.ungated_term`: every typed activation of the layer)
and the combine are the bf16 classes' (:mod:`.spec`); this module declares what the quantized class adds:

* the scales. FlashInfer's per-tensor scales are multipliers (``q = cvt(mul(x, m))``: ``hidden_states_scale_global``,
  ``intermediate_scale_global`` and the per-expert weight multipliers of the preparation). The class's dequantization
  scales are their correctly rounded reciprocals ``inv_scale(m) = div(1, m)``, formed once at weight preparation
  (``s_x``, ``s_inter``, ``s_w1[e]``, ``s_w2[e]``); ``w8a8_alpha(s_a, s_w[e]) = mul(s_a, s_w[e])`` is formed on the device per
  (tile, expert), as the dense fp8 class forms its alpha;
* the input quantization ``x_quant_e4m3_elem(x, m_x) = cvt.rn.satfinite.e4m3(mul(x, m_x))``;
* GEMM1's fused quantization: the gated chain ``glu_quant_e4m3_elem = cvt_e4m3(mul(glu_pre(mul(g, alpha), mul(u, alpha)),
  m_inter))`` (the activation on the alpha-scaled fp32 accumulators, no bf16 rounding, one ``mul.rn`` by the intermediate
  multiplier as given, one saturating RNE conversion to e4m3) and the ungated chain ``act_quant_e4m3_elem`` on the single
  accumulator; the activation's scalars (``spec.ACT_PARAMS``) apply to the alpha-scaled, i.e. dequantized, accumulators;
* GEMM2's chain ``scaled_out_elem(acc, alpha2) = cvt_bf16(mul(acc, alpha2))`` with ``alpha2 = mul(s_inter, s_w2[e])``.

The GEMM folds are the dense fp8 class's (:mod:`flashinfer.gemm.batch_invariant.spec`, the opaque ``mma32`` K-step) at
``K = H`` and ``K = I``; the grouped GEMM is a placement of that class. Every S-expression this module builds is the
reference model's (the Lean cases compare them textually, ``lean/BIKernels/MoEFp8.lean``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from cudnn.moe.batch_invariant.spec import glu_pre, ungated_term

E4M3_MAX = 448.0


def w8a8_alpha(fp: Any, s_a: Any, s_w: Any) -> Any:
    """``alpha_e = mul(s_a, s_w[e])``: the fp8 dense class's alpha, formed on the device per (tile, expert)."""
    return fp.mul(s_a, s_w)


def x_quant_e4m3_elem(fp: Any, x: Any, m: Any) -> Any:
    """The input quantization ``cvt.rn.satfinite.e4m3(mul(x, m_x))`` (a caller who hands the backend e4m3 activations has
    done this, or any other, quantization: the class then starts at the bytes)."""
    return fp.cvt_out(fp.mul(x, m), "e4m3")


def glu_quant_pre(
    fp: Any,
    g: Any,
    u: Any,
    alpha: Any,
    act: str = "silu",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """``glu_pre(mul(g, alpha), mul(u, alpha))``: the gated activation of the alpha-scaled accumulator pair in fp32."""
    return glu_pre(fp, fp.mul(g, alpha), fp.mul(u, alpha), act, params)


def glu_quant_e4m3_elem(
    fp: Any,
    g: Any,
    u: Any,
    alpha: Any,
    inv: Any,
    act: str = "silu",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """GEMM1 of the gated W8A8 classes: ``cvt_e4m3(mul(glu_pre(mul(g, alpha), mul(u, alpha)), inv))`` -- the activation on the
    alpha-scaled accumulators in fp32 (no bf16 rounding), one ``mul.rn`` by the intermediate multiplier, one saturating RNE
    conversion to e4m3."""
    return fp.cvt_out(fp.mul(glu_quant_pre(fp, g, u, alpha, act, params), inv), "e4m3")


def act_quant_pre(
    fp: Any,
    acc: Any,
    alpha: Any,
    act: str = "relu2",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """``act(mul(acc, alpha))``: the ungated activation of the alpha-scaled single accumulator in fp32."""
    assert not tuple(params), (act, params)
    return ungated_term(fp, act, fp.mul(acc, alpha))


def act_quant_e4m3_elem(
    fp: Any,
    acc: Any,
    alpha: Any,
    inv: Any,
    act: str = "relu2",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """GEMM1 of the ungated W8A8 classes: ``cvt_e4m3(mul(act(mul(acc, alpha)), inv))`` on the single accumulator."""
    return fp.cvt_out(fp.mul(act_quant_pre(fp, acc, alpha, act, params), inv), "e4m3")


def scaled_out_elem(fp: Any, acc: Any, s: Any, out_fmt: str = "bf16") -> Any:
    """GEMM2 of the W8A8 classes: ``cvt(mul(acc, alpha2))``."""
    return fp.cvt_out(fp.mul(acc, s), out_fmt)
