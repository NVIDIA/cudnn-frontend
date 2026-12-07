# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every combination of input case and encoding of the quantized-Y checks, of which the L0 files run one per input path
and one per encoding: the per-tensor FP8 exact model (``test_bi_rmsnorm_quant.py``), the E5M2 division codes, and the
block-scaled quantizations against the standalone quantizers (``test_bi_rmsnorm_block_quant.py``)."""

import pytest

from test_bi_rmsnorm_block_quant import CASES as BLOCK_CASES
from test_bi_rmsnorm_block_quant import LAYOUTS, RECIPES, check_standalone_quantizer
from test_bi_rmsnorm_quant import CASES, ENCODINGS, check_division_codes, check_exact_model

pytestmark = pytest.mark.L1


@pytest.mark.parametrize("hidden,dtype", CASES)
@pytest.mark.parametrize("fmt,op,leaf", ENCODINGS)
def test_every_encoding_matches_the_exact_model(bi_device, hidden, dtype, fmt, op, leaf):
    check_exact_model(bi_device, hidden, dtype, fmt, op, leaf)


def test_e5m2_division_codes_across_scales(bi_device):
    check_division_codes(bi_device, "e5m2")


@pytest.mark.parametrize("hidden,dtype", BLOCK_CASES)
@pytest.mark.parametrize("recipe,global_scale", RECIPES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_block_quantization_matches_the_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout):
    check_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout)
