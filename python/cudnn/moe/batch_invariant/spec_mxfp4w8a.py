# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Canonical dataflow of the mixed MXFP4-weight x MXFP8-activation MoE FFN classes ``moe.mxfp4w8a.<act>``.

The class quantizes the expert weights with the ``mxfp4.quant`` class (e2m1 values, two per byte, one UE8M0 scale per
32-element block) and the activations with the ``mxfp8.quant`` class (e4m3 values, one UE8M0 scale per 32), both of
:mod:`flashinfer.batch_invariant.quantization.mx_spec`, and runs the two GEMMs as grouped placements of the dense MIXED
class of the part (:mod:`flashinfer.gemm.batch_invariant.spec` at ``in_fmt = "mxfp4w8a"`` on SM100 / SM103,
``"mxfp4w8a_k64"`` on SM107: the mixed-format block-scaled step with both operands' block scales inside it). Because the
scales live inside the step, the class has no software scale: GEMM1's epilogue is the bf16 classes' chain on the
dequantised fp32 accumulators (every typed activation of the layer, :func:`.spec.glu_elem` / :func:`.spec.act_elem`),
the intermediate is quantized by the ``mxfp8.quant`` class on the bf16-rounded chain value (fused in the epilogue, or the
standalone pass on the materialised row: the same bytes), GEMM2's epilogue is the plain ``cvt_bf16`` of the accumulator,
and the routing and the slot-order combine are the bf16 classes' (:mod:`.spec`). The chain terms are therefore the MXFP8
MoE classes' word for word; what distinguishes the class is the step (the mixed instruction folds its products in its
own order: the e4m3 x e4m3 class on the e2m1 values re-coded to e4m3 gives different bits, so neither is a placement of
the other) and the experts' quantizer. The fingerprint names both.

The instruction class is a dimension of the specification: the SM107 step folds 64 elements where the SM100 / SM103 step
folds 32 (`gemm.mxfp4w8a.kfold64` vs `gemm.mxfp4w8a.kfold`), so the fingerprint carries the class of each GEMM by name, as
``fingerprint("mm_mxfp8_mxfp4", ...)`` does for the dense class.
"""

from __future__ import annotations

from cudnn.quantize.batch_invariant import mx_spec
from cudnn.moe.batch_invariant._gemm.spec import k_granule

CLASS = "moe.mxfp4w8a"

MX_CLASSES = ("mxfp4w8a", "mxfp4w8a_k64")

BLOCK = mx_spec.BLOCK


def granule_of(in_fmt: str) -> int:
    """The K granule of the class's operand rows: 32 elements on the SM107 class, 128 on the SM100 / SM103 class (the
    TMA's unpacking format of the e2m1 operand reads whole 64-byte runs: the dense mixed class's rule)."""
    assert in_fmt in MX_CLASSES, in_fmt
    return max(BLOCK, k_granule(in_fmt))
