# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every placement of the classes beyond one CTA, of QK-norm classes over a token stride and a head stride, and of
block-scaled quantizations of Y (also with a copy of Y and both scale layouts), computes the class (L0 checks a subset
of each)."""

import pytest
import torch

from bi_rmsnorm_utils import CLUSTER_CLASSES, SCALE_LAYOUTS, assert_placements

pytestmark = pytest.mark.L1

ROWS = 135


@pytest.mark.parametrize("hidden, dtype", CLUSTER_CLASSES)
def test_every_cluster_placement_computes_the_class(bi_device, hidden, dtype):
    from cudnn.norm.batch_invariant._knobs import knob_space

    assert_placements(bi_device, ROWS, hidden, dtype, knob_space)


@pytest.mark.parametrize(
    "hidden, dtype, heads",
    [
        pytest.param(128, torch.bfloat16, 8, id="bf16-8x128"),
        pytest.param(64, torch.float16, 4, id="fp16-4x64"),
        pytest.param(128, torch.float32, 8, id="fp32-8x128"),
    ],
)
def test_every_placement_with_token_and_head_strides(bi_device, hidden, dtype, heads):
    from cudnn.norm.batch_invariant._knobs import knob_space

    assert_placements(bi_device, 17 * heads, hidden, dtype, knob_space, heads=heads)


@pytest.mark.parametrize(
    "hidden, dtype, recipe, residual, copy",
    [
        pytest.param(4096, torch.bfloat16, "nvfp4", False, None, id="bf16-h4096-nvfp4"),
        pytest.param(4096, torch.bfloat16, "nvfp4", True, None, id="bf16-h4096-nvfp4-add"),
        pytest.param(4096, torch.bfloat16, "nvfp4", "fp32", None, id="bf16-h4096-nvfp4-add-fp32-sum"),
        pytest.param(128, torch.bfloat16, "mxfp8", False, None, id="bf16-h128-mxfp8-rows-share-warps"),
        pytest.param(2048, torch.float32, "mxfp4", False, None, id="fp32-h2048-mxfp4"),
        pytest.param(65536, torch.bfloat16, "nvfp4", False, None, id="bf16-h65536-nvfp4-clusters"),
        pytest.param(4096, torch.bfloat16, "nvfp4_b32", True, torch.bfloat16, id="bf16-h4096-nvfp4_b32-add-copy-both-layouts"),
        pytest.param(4096, torch.bfloat16, "nvfp4", "fp32", torch.bfloat16, id="bf16-h4096-nvfp4-add-fp32-sum-copy-both-layouts"),
        pytest.param(160, torch.float16, "nvfp4", False, torch.float16, id="fp16-h160-nvfp4-copy-both-layouts"),
        pytest.param(65536, torch.bfloat16, "nvfp4_b32", False, torch.bfloat16, id="bf16-h65536-nvfp4_b32-clusters-copy-both-layouts"),
        pytest.param(4096, torch.bfloat16, "fp8_1x128", True, None, id="bf16-h4096-fp8-1x128-add"),
        pytest.param(4096, torch.bfloat16, "fp8_1x128", "fp32", torch.bfloat16, id="bf16-h4096-fp8-1x128-add-fp32-sum-copy"),
        pytest.param(128, torch.bfloat16, "fp8_1x128", False, None, id="bf16-h128-fp8-1x128-rows-share-warps"),
        pytest.param(2048, torch.float32, "fp8_1x128", False, None, id="fp32-h2048-fp8-1x128-warp-blocks"),
        pytest.param(65536, torch.bfloat16, "fp8_1x128", False, None, id="bf16-h65536-fp8-1x128-clusters"),
    ],
)
def test_every_placement_of_a_block_scaled_quantization(bi_device, hidden, dtype, recipe, residual, copy):
    """Every placement quantizes to the bytes of the standalone quantizer of the exact Y, or of the model of the NVFP4
    chain or of the 1x128 FP8 recipe (with the residual add, of the exact sum, also written out): the block amax shuffles
    of every lane layout, rows past the end, and the 128x4 padding pass and the column layout's padding rows at every
    grid; with a copy of Y and the scale bytes in both layouts too."""
    from cudnn.norm.batch_invariant._knobs import knob_space

    # FP32 scales have one layout; scale bytes are written in both beside a copy.
    both = copy is not None and SCALE_LAYOUTS[recipe][0] == "128x4"
    assert_placements(bi_device, ROWS, hidden, dtype, knob_space, residual=residual, quant=recipe, copy=copy, both_layouts=both)
