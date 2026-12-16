# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The batch-invariant RMSNorm surface FlashInfer consumes, pinned name by name (host-only: no GPU, no DSL needed).

FlashInfer's batch-invariant RMSNorm (``flashinfer/norm/batch_invariant.py``) names the class of a call without building
a graph, for the fingerprints of its ``batch_invariant`` mode: ``class_for(...).name``, with a ``QuantEpilogue`` for a
quantized output. This module asserts each name resolves from ``cudnn.norm.batch_invariant`` with the parameters and
fields FlashInfer passes, and that every quantization FlashInfer spells names a class, so a rename or a reordered
parameter fails here (python/cudnn/AGENTS.md) instead of in FlashInfer.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from cudnn.norm.batch_invariant import QuantEpilogue, RmsNormClass, class_for

pytestmark = pytest.mark.L0

#: ``class_for``'s parameters FlashInfer passes, in their order, with their defaults (``empty``: required).
CLASS_FOR_PARAMETERS = {
    "hidden": inspect.Parameter.empty,
    "in_dtype": inspect.Parameter.empty,
    "residual": False,
    "quant": None,
    "fp32_sum": False,
    "zero_centered": "",
}
#: ``QuantEpilogue``'s fields FlashInfer passes, in their order.
QUANT_EPILOGUE_FIELDS = ("recipe", "fmt", "factor_op", "leaf_dtype")
#: The quantizations FlashInfer's RMSNorm APIs spell: ``rmsnorm_quant`` (FP8, Y times the reciprocal of the scale),
#: ``rmsnorm_fp4quant`` (NVFP4 over 16 or 32 elements, with or without the global scale, and MXFP4) and
#: ``fused_add_rmsnorm_fp8_block_quant`` (1x128 FP8 of Y in its dtype).
FLASHINFER_QUANTIZATIONS = (
    ("tensor", "e4m3", "mul_rcp", "fp32"),
    ("tensor", "e5m2", "mul_rcp", "fp32"),
    ("nvfp4", "e2m1", "gs", "fp32"),
    ("nvfp4", "e2m1", "", "fp32"),
    ("nvfp4_b32", "e2m1", "gs", "fp32"),
    ("nvfp4_b32", "e2m1", "", "fp32"),
    ("mx", "e2m1", "", "fp32"),
    ("fp8_1x128", "e4m3", "", "bf16"),
    ("fp8_1x128", "e4m3", "", "fp16"),
)


def test_class_for_takes_the_parameters_flashinfer_passes():
    """``class_for``'s leading parameters are those FlashInfer passes, in order, with their defaults; new ones go last."""
    parameters = list(inspect.signature(class_for).parameters.values())[: len(CLASS_FOR_PARAMETERS)]
    assert [p.name for p in parameters] == list(CLASS_FOR_PARAMETERS)
    assert {p.name: p.default for p in parameters} == CLASS_FOR_PARAMETERS


def test_quant_epilogue_takes_the_fields_flashinfer_passes():
    """``QuantEpilogue``'s leading fields are those FlashInfer passes, in order; new ones go last."""
    assert tuple(f.name for f in dataclasses.fields(QuantEpilogue))[: len(QUANT_EPILOGUE_FIELDS)] == QUANT_EPILOGUE_FIELDS


def test_the_documented_class_name():
    """The name of the plain BF16 class of 4096 elements, which FlashInfer's ``class_name`` documents."""
    cls = class_for(4096, "bf16")
    assert isinstance(cls, RmsNormClass)
    assert cls.name == "rmsnorm.bi.v1[bf16,H=4096,V=8,L=128]"


@pytest.mark.parametrize("quantization", FLASHINFER_QUANTIZATIONS, ids=lambda q: "-".join(filter(None, q)))
def test_every_quantization_flashinfer_spells_names_a_class(quantization):
    """Each quantization FlashInfer spells, by keyword, names a class with and without the FP32-sum residual add and the
    zero-centered scale; the quantization shows in the name."""
    quant = QuantEpilogue(**dict(zip(QUANT_EPILOGUE_FIELDS, quantization)))
    plain = class_for(hidden=4096, in_dtype="bf16").name
    names = set()
    for residual in (False, True):
        for zero_centered in ("", "fp32"):
            name = class_for(hidden=4096, in_dtype="bf16", residual=residual, quant=quant, fp32_sum=residual, zero_centered=zero_centered).name
            assert name.startswith(plain[:-1]) and f"quant.{quant.recipe}.{quant.fmt}" in name, name
            names.add(name)
    assert len(names) == 4
