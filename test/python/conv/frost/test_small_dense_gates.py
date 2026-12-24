# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from small_dense_test_utils import FAMILY
from conv_family_test_utils import assert_explicit_opt_in, assert_decline_before_import, assert_compiler_floor

pytestmark = pytest.mark.L0


@pytest.mark.cpu_only_test
def test_small_dense_is_explicit_opt_in(monkeypatch):
    assert_explicit_opt_in(FAMILY, monkeypatch)


@pytest.mark.parametrize(
    "scenario,reason", [("old", "4.6.2"), ("missing", "not installed"), ("unsupported", "SM110"), ("target", "sm_107a"), ("cu12", "CUDA 13")]
)
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_decline_before_kernel_import(monkeypatch, scenario, reason, entry):
    assert_decline_before_import(FAMILY, monkeypatch, scenario, reason, entry)


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("compiler", [(12, 9), (13, 0), (13, 3), (13, 4)])
@pytest.mark.parametrize("entry", ["check_support", "build_plan"])
def test_architecture_compiler_floor(monkeypatch, cc, compiler, entry):
    assert_compiler_floor(FAMILY, monkeypatch, cc, compiler, entry)
