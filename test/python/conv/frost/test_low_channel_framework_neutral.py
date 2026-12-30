# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved low_channel plans rebuild and replay with no tensor framework installed."""

import cudnn
import pytest

from cudnn.conv.frost.low_channel_configs import SCHEMA, TCGEN_FLAT
from conv_family_test_utils import assert_framework_neutral_replay
from low_channel_test_utils import FAMILY, REGISTER_MMA, config_id, require_lane

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("config", [REGISTER_MMA, TCGEN_FLAT], ids=config_id)
@pytest.mark.parametrize("suffix", [(), ("bias", "relu")], ids=["plain", "bias-relu"])
def test_saved_low_channel_plan_replays_without_torch(monkeypatch, cudnn_handle, tmp_path, config, suffix):
    require_lane()
    assert_framework_neutral_replay(
        FAMILY,
        monkeypatch,
        cudnn_handle,
        tmp_path,
        build_kwargs=dict(knobs=SCHEMA.to_knobs(config), dtype=cudnn.data_type.HALF, suffix=suffix),
    )
