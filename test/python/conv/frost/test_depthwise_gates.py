# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from depthwise_test_utils import FAMILY
from conv_family_test_utils import assert_compiler_floor, assert_decline_before_import, assert_explicit_opt_in

pytestmark = pytest.mark.L0


@pytest.mark.parametrize(
    "scenario,reason",
    [
        ("old", "4.6.2"),
        ("below_floor", "4.7.0"),
        ("missing", "not installed"),
        ("h100", "SM90"),
        ("unsupported", "SM110"),
        ("target", "sm_107a"),
        ("cu12", "CUDA 13"),
    ],
)
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_decline_before_import(monkeypatch, scenario, reason, entry):
    assert_decline_before_import(FAMILY, monkeypatch, scenario, reason, entry)


@pytest.mark.cpu_only_test
def test_depthwise_is_explicit_opt_in(monkeypatch):
    assert_explicit_opt_in(FAMILY, monkeypatch)


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("compiler", [(12, 9), (13, 0), (13, 3), (13, 4)])
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_known_target_requires_architecture_compiler_floor(monkeypatch, cc, compiler, entry):
    assert_compiler_floor(FAMILY, monkeypatch, cc, compiler, entry)
