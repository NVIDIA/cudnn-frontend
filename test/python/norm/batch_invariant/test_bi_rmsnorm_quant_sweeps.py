# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every combination of input case and encoding of the quantized-Y checks, of which the L0 files run one per input path
and one per encoding: the per-tensor FP8 exact model, scale values and division codes (``test_bi_rmsnorm_quant.py``),
the block-scaled quantizations against the standalone quantizers (or the model of the NVFP4 chain, or the exact model
of the 1x128 FP8 recipe) and the NVFP4 global scales, over blocks of 16 and of 32 (``test_bi_rmsnorm_block_quant.py``)."""

import pytest

from test_bi_rmsnorm_block_quant import CASES as BLOCK_CASES
from test_bi_rmsnorm_block_quant import FP8_1X128_CASES, GLOBAL_SCALES, RECIPES, check_global_scale, check_standalone_quantizer, sweep
from test_bi_rmsnorm_quant import CASES, ENCODINGS, SCALE_VALUES, check_division_codes, check_exact_model, check_scale_value

pytestmark = pytest.mark.L1


@pytest.mark.parametrize("hidden,dtype", CASES)
@pytest.mark.parametrize("fmt,op,leaf", ENCODINGS)
def test_every_encoding_matches_the_exact_model(bi_device, hidden, dtype, fmt, op, leaf):
    check_exact_model(bi_device, hidden, dtype, fmt, op, leaf)


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_division_codes_across_scales(bi_device, fmt):
    check_division_codes(bi_device, fmt)


@pytest.mark.parametrize("scale_value", SCALE_VALUES[2:])
def test_scale_values(bi_device, scale_value):
    check_scale_value(bi_device, scale_value)


@pytest.mark.parametrize("gs", GLOBAL_SCALES[2:])
def test_global_scale_values(bi_device, gs):
    check_global_scale(bi_device, gs)


@pytest.mark.parametrize("gs", GLOBAL_SCALES)
def test_global_scale_values_over_blocks_of_32(bi_device, gs):
    check_global_scale(bi_device, gs, recipe="nvfp4_b32")


#: Each recipe over its cases and layouts; the existing ids keep their order of terms.
BLOCK_SWEEP = sweep(BLOCK_CASES, RECIPES[:-1], "{layout}-{recipe}-{case}") + sweep(FP8_1X128_CASES, RECIPES[-1:], "{layout}-{recipe}-{case}")


@pytest.mark.parametrize("hidden,dtype,recipe,global_scale,layout", BLOCK_SWEEP)
def test_every_block_quantization_matches_the_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout):
    check_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout)
