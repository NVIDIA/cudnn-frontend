# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dataflow of the NVFP4 MoE classes ``moe.nvfp4.<act>`` (W4A4: NVFP4 experts with one per-tensor global scale per
expert and GEMM, per-token NVFP4 activations), on the bf16 classes' routing, permutation and combine (:mod:`.spec`).

Per token ``t``, slot ``r`` with expert ``e`` and the class's per-token quantizer ``Q`` (``nvfp4.quant.pertoken``, the
TransformerEngine recipe of :mod:`flashinfer.batch_invariant.quantization`):

* ``(x4, xsf, pts1) = Q(x_t)``: the input row quantized per token (the row's global scale derived from its amax; ``pts1``
  the returned per-token scale, a multiplier);
* ``g_raw, u_raw``: the raw fp32 accumulators of the dense NVFP4 class on the expert's GEMM1 weight (``gemm.nvfp4.kfold`` /
  ``kfold128``: the block scales applied inside the instruction, no alpha);
* ``s1 = mul(alpha1[e], pts1)`` (:func:`w4a4_row_scale`): the expert's alpha (``1 / global_scale``, as given, the multiplier
  of ``mm_fp4``) times the token's per-token scale, one ``mul.rn`` per (row, expert);
* ``a = cvt_bf16(glu_pre(mul(g_raw, s1), mul(u_raw, s1)))`` (:func:`glu_scaled_elem`): the gated chain of the bf16 class on
  the scaled accumulators, or ``cvt_bf16(act(mul(acc, s1)))`` (:func:`act_scaled_elem`) for the ungated chains;
* ``(a4, asf, pts2) = Q(a)``: the materialised bf16 intermediate quantized per token by the same class (two passes: the
  per-token rule's row amax spans the whole intermediate width, which no GEMM1 tile sees);
* ``y = cvt_bf16(mul(acc2, mul(alpha2[e], pts2)))`` (:func:`scaled_out_elem`) on GEMM2's raw accumulators;
* the bf16 class's slot-order combine.

The W4A4 class therefore *contains* the per-token quantization class at row lengths ``H`` and ``I`` (its fingerprints are
part of this class's) and the dense NVFP4 GEMM classes of the two expert weight shapes (the instruction class per weight
shape by the dense rule, :func:`flashinfer.gemm.batch_invariant.schedule.fp4_class_for`, applied to the two weight shapes by
:func:`.api_fp4.expert_classes`: a function of the shape and the architecture family only, never of the batch; the rule is
a dispatcher function, so it lives outside this module, which the kernels' cache key includes). A chain with an exponential
or a division computes those steps with the part's SFU (:func:`.spec.hw_arith_applies`: ``ex2.approx.ftz`` / ``rcp.approx.ftz``,
deterministic per part; the CPU model holds the part's tables, :mod:`flashinfer.batch_invariant.fp_interface.sfu`). Every
S-expression here is the Lean model's (``MoENvfp4.lean``).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from cudnn.quantize.batch_invariant.fp_interface import exact as fp32
from cudnn.moe.batch_invariant import spec as S

CLASS = "moe.nvfp4"

INTERMEDIATES = ("per_token", "static")

NVFP4_BLOCK = 16

NVFP4_C_SIXTH = fp32.to_f32(1.0 / 6.0)

TE_GS_INV = 1.0 / (448.0 * 6.0)

E4M3_MAX, E2M1_MAX = 448.0, 6.0


def w4a4_row_scale(fp: Any, alpha_e: Any, pts: Any) -> Any:
    """``s = mul(alpha_e, pts_row)``: the expert's alpha (the caller's ``1 / global_scale[e]``, as given, like ``mm_fp4``'s)
    times the row's per-token scale; one ``mul.rn`` per (row, expert), then one ``mul.rn`` per accumulator element."""
    return fp.mul(alpha_e, pts)


def glu_scaled_elem(
    fp: Any,
    g: Any,
    u: Any,
    s: Any,
    act: str = "silu",
    out_fmt: str = "bf16",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """GEMM1 of the gated W4A4 classes: ``cvt_bf16(glu_pre(mul(g, s), mul(u, s)))`` from the two raw accumulators (the
    bf16 class's gated chain ``act`` with its parameters on the scaled pair, its exponential and divisions on the SFU)."""
    return S.glu_elem(
        fp,
        fp.mul(g, s),
        fp.mul(u, s),
        act,
        out_fmt,
        params,
        S.hw_arith_applies(act, True),
    )


def act_scaled_elem(
    fp: Any,
    acc: Any,
    s: Any,
    act: str = "relu2",
    out_fmt: str = "bf16",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """GEMM1 of the ungated W4A4 classes: ``cvt_bf16(act(mul(acc, s)))`` from the single raw accumulator (the row scale
    first, then the bf16 class's ungated chain, its exponential and divisions on the SFU)."""
    return S.act_elem(fp, fp.mul(acc, s), act, out_fmt, params, S.hw_arith_applies(act, False))


def scaled_out_elem(fp: Any, acc: Any, s: Any, out_fmt: str = "bf16") -> Any:
    """GEMM2 of the W4A4 classes: ``cvt_bf16(mul(acc, s))`` with ``s`` the row scale of the intermediate row."""
    return fp.cvt_out(fp.mul(acc, s), out_fmt)


def glu_scaled_pre(
    fp: Any,
    g: Any,
    u: Any,
    s: Any,
    act: str = "silu",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """The fp32 gated value of the W4A4 chain before any rounding: ``glu_pre(mul(g, s), mul(u, s))``."""
    return S.glu_pre(fp, fp.mul(g, s), fp.mul(u, s), act, params, S.hw_arith_applies(act, True))


def act_scaled_pre(
    fp: Any,
    acc: Any,
    s: Any,
    act: str = "relu2",
    params: Sequence[Optional[float]] = (),
) -> Any:
    """The fp32 ungated value of the W4A4 chain before any rounding: ``act(mul(acc, s))``."""
    assert not tuple(params), (act, params)
    return S.ungated_term(fp, act, fp.mul(acc, s), S.hw_arith_applies(act, False))


def nvfp4_block_amax(fp: Any, xs: Sequence[Any]) -> Any:
    """The block amax of 16 values: the adjacent pairwise ``fmaxc`` tree over ``fabs(x)`` (the quantizer's canonical block
    reduction; exact in every association: the max of non-negative values)."""
    vals = [fp.fabs(x) for x in xs]
    assert len(vals) == NVFP4_BLOCK, len(vals)
    while len(vals) > 1:
        vals = [fp.fmaxc(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


def nvfp4_sf_value(fp: Any, amax: Any, gs: Any) -> Any:
    """``sf_f = mul(amax, mul(gs, 1/6))``."""
    return fp.mul(amax, fp.mul(gs, fp.const(NVFP4_C_SIXTH)))


def nvfp4_inv_scale(fp: Any, sf_d: Any, gs: Any) -> Any:
    """``inv = fmin(div(1, mul(sf_d, div(1, gs))), FLT_MAX)``: the quantizer's encode scale, correctly rounded."""
    one = fp.const(1.0)
    return fp.fmin(fp.div(one, fp.mul(sf_d, fp.div(one, gs))), fp.const(fp32.F32_MAX))


def nvfp4_block_chain(fp: Any, amax: Any, gs: Any) -> Tuple[Any, Any]:
    """``(sf_d, inv)`` of a block: the e4m3 scale (as its widened value) and the encode scale."""
    sf_d = fp.cvt_out(nvfp4_sf_value(fp, amax, gs), "e4m3")
    return sf_d, nvfp4_inv_scale(fp, sf_d, gs)


def nvfp4_quant_elem(fp: Any, x: Any, inv: Any) -> Any:
    """``cvt_e2m1(mul(x, inv))``."""
    return fp.cvt_out(fp.mul(x, inv), "e2m1")


def static_block(fp: Any, vals: Sequence[Any], gs: Any) -> Tuple[Any, List[Any]]:
    """One block of the static class's GEMM1 output from its 16 fp32 values and the expert's static scale: ``(sf_d, codes)`` --
    the stored e4m3 scale and the 16 e2m1 values: the per-tensor quantizer's block chain and element chain on the fp32 gated
    values (no bf16 rounding, no row amax)."""
    sf_d, inv = nvfp4_block_chain(fp, nvfp4_block_amax(fp, vals), gs)
    return sf_d, [nvfp4_quant_elem(fp, v, inv) for v in vals]
