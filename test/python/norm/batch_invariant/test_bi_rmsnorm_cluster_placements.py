# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every placement of the classes beyond one CTA computes the class (L0 checks the first and last of each cluster size)."""

import pytest

from bi_rmsnorm_utils import CLUSTER_CLASSES, assert_placements

pytestmark = pytest.mark.L1

ROWS = 135


@pytest.mark.parametrize("hidden, dtype", CLUSTER_CLASSES)
def test_every_cluster_placement_computes_the_class(bi_device, hidden, dtype):
    from cudnn.norm.batch_invariant._knobs import knob_space

    assert_placements(bi_device, ROWS, hidden, dtype, knob_space)
