# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import cudnn
from depthwise_test_utils import assignments, facts_for

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("knobs", list(assignments()))
def test_explicit_config_roundtrip(knobs):
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    config = SELECTOR.schema.from_knobs(knobs)
    assert SELECTOR.schema.to_knobs(config) == knobs
    assert SELECTOR.schema.from_knobs({int(k): v for k, v in knobs.items()}) == config
    SELECTOR.validate(facts_for(), config)


@pytest.mark.parametrize("stride", [1, 2])
def test_bad_fast_config_is_always_rejected(stride):
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    k = cudnn.knob_type
    config = SELECTOR.schema.from_knobs({k.KERNEL_CFG: 2, k.TILE_ROWS: 8, k.TILE_COLS: 2, k.BLOCK_SIZE: 64, k.LOAD_SIZE: 4})
    with pytest.raises(ValueError):
        SELECTOR.validate(facts_for(stride=stride), config)


@pytest.mark.parametrize("mutation", ["missing", "extra", "bool", "range", "variant"])
def test_malformed_replay_is_rejected(mutation):
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    k = cudnn.knob_type
    knobs = next(assignments())
    if mutation == "missing":
        knobs.pop(k.LOAD_SIZE)
    elif mutation == "extra":
        knobs[k.ARRAY_SIZE_PER_THREAD] = 1
    elif mutation == "bool":
        knobs[k.TILE_ROWS] = True
    elif mutation == "range":
        knobs[k.LOAD_SIZE] = 8
    else:
        knobs[k.KERNEL_CFG] = 99
    with pytest.raises(ValueError):
        SELECTOR.schema.from_knobs(knobs)


@pytest.mark.parametrize("c", [32, 34, 64])
def test_proposals_are_distinct_and_legal(c):
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    facts = facts_for(c=c)
    candidates = SELECTOR.candidates(facts)
    assert 2 <= len(candidates) <= 4
    assert len(set(candidates)) == len(candidates)
    for config in candidates:
        SELECTOR.validate(facts, config)
