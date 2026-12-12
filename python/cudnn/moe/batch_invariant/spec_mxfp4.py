# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dataflow of the MXFP4 MoE classes ``moe.mxfp4.<act>`` (MXFP4 experts x MXFP4 activations: e2m1 elements with one
UE8M0 block scale per 32 elements on both operands, no global scale), on the bf16 classes' routing, permutation and combine
(:mod:`.spec`).

Per token ``t``, slot ``r`` with expert ``e`` and the class's quantizer ``Q`` (``mxfp4.quant``, the MX recipe of
:mod:`flashinfer.batch_invariant.quantization.mx_spec`: one UE8M0 scale per 32-element block, no per-token scale):

* ``(x4, xsf) = Q(x_t)``: the input row quantized per block;
* ``g_raw, u_raw``: the raw fp32 accumulators of the dense MXFP4 class on the expert's GEMM1 weight (``gemm.mxfp4.kfold`` /
  ``kfold128``: the block scales of both operands applied inside the instruction, no alpha);
* ``a = cvt_bf16(glu_pre(g_raw, u_raw))`` (the bf16 class's gated chain :func:`.spec.glu_elem`, or the ungated
  :func:`.spec.act_elem`): the accumulators carry the MX scales already, so the chain is the bf16 class's as it is;
* ``(a4, asf) = Q(a)``: the materialised bf16 intermediate quantized per block by the same class;
* ``y = cvt_bf16(acc2)`` on GEMM2's raw accumulators (the dense MX class's chain at a unit alpha);
* the bf16 class's slot-order combine.

The class therefore *contains* the ``mxfp4.quant`` class (its fingerprint is part of this class's) and the dense MXFP4 GEMM
classes of the two expert weight shapes (the instruction class per part, :func:`flashinfer.gemm.batch_invariant.schedule.mx_class_for`:
a function of the architecture family only, never of the batch). A chain with an exponential or a division computes those
steps with the part's SFU, as the NVFP4 pair's (:func:`.spec.hw_arith_applies`). Every S-expression here is the Lean model's
(``MoEMxfp4.lean``).
"""

from __future__ import annotations

from typing import Optional, Tuple

from cudnn.gemm.batch_invariant._schedule import mx_class_for

CLASS = "moe.mxfp4"

MX_BLOCK = 32


def expert_classes_mx(family: Optional[str]) -> Tuple[str, str]:
    """The MXFP4 instruction class of both expert weights: the part's (``mx_class_for``), the same for GEMM1 and GEMM2."""
    c = mx_class_for("mxfp4", family)
    return c, c
