# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved small_dense plans rebuild and replay with no tensor framework installed."""

import cudnn
import pytest
from small_dense_test_utils import FAMILY, TREE_ROWS16_LOAD4, SPLIT16_LOAD1, config_id, knobs_for, require_config, small_dense_runtime
from conv_family_test_utils import assert_framework_neutral_replay

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("config", [TREE_ROWS16_LOAD4, SPLIT16_LOAD1], ids=config_id)
def test_saved_small_dense_plan_replays_without_torch(monkeypatch, cudnn_handle, small_dense_runtime, tmp_path, config):
    require_config(config)
    assert_framework_neutral_replay(
        FAMILY, monkeypatch, cudnn_handle, tmp_path, build_kwargs=dict(knobs=knobs_for(config), dtype=cudnn.data_type.HALF, suffix=("bias", "residual", "relu"))
    )
