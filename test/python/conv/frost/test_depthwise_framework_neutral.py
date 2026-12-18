# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cudnn
import pytest
from depthwise_test_utils import FAMILY, assignments
from conv_family_test_utils import assert_framework_neutral_replay
from test_depthwise_numerics import depthwise_lane

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("variant", [0, 2, 3], ids=["half-reuse", "fast", "scalar"])
def test_saved_depthwise_plan_replays_without_torch(monkeypatch, cudnn_handle, depthwise_lane, tmp_path, variant):
    knobs = next(k for k in assignments() if k[cudnn.knob_type.KERNEL_CFG] == variant)
    assert_framework_neutral_replay(FAMILY, monkeypatch, cudnn_handle, tmp_path, build_kwargs=dict(knobs=knobs, dtype=cudnn.data_type.HALF))
