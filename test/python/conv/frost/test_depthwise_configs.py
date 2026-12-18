# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import cudnn
from conv_family_test_utils import assert_config_roundtrip
from depthwise_test_utils import FAMILY, assignments, facts_for

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("knobs", list(assignments()))
def test_explicit_config_roundtrip(knobs):
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    config = assert_config_roundtrip(FAMILY.schema, knobs)
    SELECTOR.validate(facts_for(), config)


@pytest.mark.parametrize("stride", [1, 2])
def test_bad_fast_config_is_always_rejected(stride):
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    k = cudnn.knob_type
    config = SELECTOR.schema.from_knobs({k.KERNEL_CFG: 2, k.TILE_ROWS: 8, k.TILE_COLS: 2, k.BLOCK_SIZE: 64, k.LOAD_SIZE: 4})
    with pytest.raises(ValueError):
        SELECTOR.validate(facts_for(stride=stride), config)


@pytest.mark.cpu_only_test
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


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("shape", [dict(h=7), dict(c=64), dict(c=240), dict(n=16), dict(h=127), dict(stride=2), dict(n=8, stride=2), dict(n=8, stride=2, r=5)])
def test_fitted_placement_contract(cc, shape):
    from dataclasses import replace
    from cudnn.conv.frost.depthwise_configs import SELECTOR, _fitted_candidates, legal, measured_placement

    facts = replace(facts_for(**shape), device_cc=cc)
    fitted = _fitted_candidates(facts)
    assert fitted
    for config in fitted:
        assert legal(facts, config)
        assert measured_placement(facts, config)
    unfitted = next(config for knobs in assignments() if (config := SELECTOR.schema.from_knobs(knobs)) not in fitted and legal(facts, config))
    assert not measured_placement(facts, unfitted)


@pytest.mark.parametrize("outside", ["architecture", "channel_tail"])
def test_fitted_placement_refuses_outside_envelope(outside):
    from dataclasses import replace
    from cudnn.conv.frost.depthwise_configs import _fitted_candidates, measured_placement

    facts = facts_for(c=34 if outside == "channel_tail" else 32)
    facts = replace(facts, device_cc=(9, 0) if outside == "architecture" else (10, 0))
    assert all(not measured_placement(facts, config) for config in _fitted_candidates(facts))


@pytest.mark.parametrize(
    "shape",
    [dict(n=1, c=128, h=64, w=64), dict(n=16, c=96, h=127, w=127, r=5, dtype=cudnn.data_type.BFLOAT16)],
    ids=["output_floor", "bf16_channel_region"],
)
def test_sm103_reuses_sm100_size_policy(shape):
    from dataclasses import replace
    from cudnn.conv.frost import placement

    facts = facts_for(**shape)
    # Architecture reuse is a contract; no measured workload winner is pinned.
    assert placement._depthwise_size(replace(facts, device_cc=(10, 3))) == placement._depthwise_size(replace(facts, device_cc=(10, 0)))


def test_depthwise_trails_without_applicable_placement_rules(monkeypatch):
    from dataclasses import replace
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.depthwise_configs import _fitted_candidates

    # Exercise the default contract without pinning a measured workload winner.
    monkeypatch.setattr(placement, "RULES", ())
    facts = replace(facts_for(), device_cc=(10, 0))
    assert all(placement.position("conv_depthwise", facts, config) == placement.TRAIL for config in _fitted_candidates(facts))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("verdict", ["lead", "trail"])
def test_depthwise_first_measured_candidate_transports_size_verdict(monkeypatch, verdict):
    from cudnn.conv.frost import placement

    facts, first, alternate = object(), object(), object()
    seen = []
    monkeypatch.setattr(placement, "measured_placement", lambda f, c: f is facts)
    monkeypatch.setattr(placement, "choose", lambda f: [first, alternate])
    monkeypatch.setattr(placement, "_depthwise_size", lambda f: seen.append(f) or verdict)
    assert placement.position("conv_depthwise", facts, first) == verdict
    assert seen == [facts]
    assert placement.position("conv_depthwise", facts, alternate) == placement.TRAIL
    assert seen == [facts]


@pytest.mark.cpu_only_test
def test_depthwise_unmeasured_candidate_skips_size_policy(monkeypatch):
    from cudnn.conv.frost import placement

    def forbidden(*args):
        pytest.fail("unmeasured candidates must not reach size policy or selection")

    monkeypatch.setattr(placement, "measured_placement", lambda *args: False)
    monkeypatch.setattr(placement, "choose", forbidden)
    monkeypatch.setattr(placement, "_depthwise_size", forbidden)
    assert placement.position("conv_depthwise", object(), object()) == placement.TRAIL
