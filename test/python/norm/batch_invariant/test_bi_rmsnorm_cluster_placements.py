# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every placement of the classes beyond one CTA, and of QK-norm classes over a token stride and a head stride, computes
the class (L0 checks a subset of each)."""

import pytest
import torch

from bi_rmsnorm_utils import CLUSTER_CLASSES, assert_placements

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
