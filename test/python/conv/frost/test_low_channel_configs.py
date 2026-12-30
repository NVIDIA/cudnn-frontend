# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import cudnn

from low_channel_test_utils import REGISTER_MMA, facts_for
from conv_family_test_utils import assert_config_roundtrip
from cudnn.conv.frost.low_channel_configs import CATALOG, SCHEMA, SELECTOR


@pytest.mark.L0
def test_complete_public_replay_roundtrip():
    facts = facts_for()
    for config in CATALOG:
        knobs = SCHEMA.to_knobs(config)
        assert assert_config_roundtrip(SCHEMA, knobs) == config
        SELECTOR.validate(facts, config)


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("mutation", ["missing", "extra", "bool", "range", "variant"])
def test_malformed_replay_is_rejected(mutation):
    k = cudnn.knob_type
    knobs = SCHEMA.to_knobs(REGISTER_MMA)
    if mutation == "missing":
        knobs.pop(k.WARPS_M)
    elif mutation == "extra":
        knobs[k.ARRAY_SIZE_PER_THREAD] = 1
    elif mutation == "bool":
        knobs[k.WARPS_M] = True
    elif mutation == "range":
        knobs[k.TILE_M] = 999
    else:
        knobs[k.KERNEL_CFG] = 99
    with pytest.raises(ValueError):
        SCHEMA.from_knobs(knobs)


@pytest.mark.L0
@pytest.mark.parametrize("ci,co", [(1, 4), (3, 6), (4, 8), (16, 32), (32, 64)])
@pytest.mark.parametrize("stride", [1, 2])
def test_proposals_are_distinct_and_legal(ci, co, stride):
    facts = facts_for(ci=ci, co=co, stride=stride)
    candidates = SELECTOR.candidates(facts)
    assert 2 <= len(candidates) <= 4
    assert len(set(candidates)) == len(candidates)
    for config in candidates:
        SELECTOR.validate(facts, config)
