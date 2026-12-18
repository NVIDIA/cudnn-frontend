# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disabled hook work is an explicit family policy, independent of its name."""

from dataclasses import replace

import pytest
from cudnn.engines import manifest

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def conv_family():
    return next(family for family in manifest.MANIFEST if family.name == "frost_conv_fprop")


def test_only_convolution_declares_disabled_hook_elision():
    assert getattr(conv_family(), "skip_hooks_when_disabled", False)
    assert all(not family.skip_hooks_when_disabled for family in manifest.MANIFEST if family.name != "frost_conv_fprop")


def test_disabled_policy_follows_the_declaration_not_the_family_name(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "0")
    family = replace(conv_family(), name="renamed_fixture")

    def unexpected_import(*args):
        pytest.fail("a disabled family imported its hooks")

    monkeypatch.setattr(manifest, "_resolve", unexpected_import)
    assert manifest.resolve_heuristics(family) is None
    assert manifest.resolve_analyzer(family)(object()) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_other_families_keep_their_declared_hook_resolution(monkeypatch, enabled):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", str(int(enabled)))
    monkeypatch.setattr(manifest, "_resolve", lambda family, ref, what: (family, ref, what))
    for family in manifest.MANIFEST:
        if family.name != "frost_conv_fprop":
            assert manifest.resolve_analyzer(family) == (family, family.analyzer, "analyzer")
            assert manifest.resolve_heuristics(family) == (family, family.heuristics, "heuristics")


def test_graph_unlocked_slot_keeps_hooks_resolvable(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "0")
    family = replace(conv_family(), slots={"fixture": manifest.EngineSlot(0, opt_in=True, unlocked_by=("fixture_attribute",))})
    monkeypatch.setattr(manifest, "_resolve", lambda family, ref, what: (family, ref, what))
    # Without the graph, no resolver may assume the attribute is absent.
    assert family.offered_ids() == {}
    assert manifest.resolve_analyzer(family) == (family, family.analyzer, "analyzer")
    assert manifest.resolve_heuristics(family) == (family, family.heuristics, "heuristics")
