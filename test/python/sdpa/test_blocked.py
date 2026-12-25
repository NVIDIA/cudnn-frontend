# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``sdpa.blocked``: which tests an entry blocks, and the skip reason it reports.  No kernel runs."""

import pytest

from sdpa import blocked

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


@pytest.fixture
def table(monkeypatch):
    entries = {
        "t[one]": {"sms": ["SM_100", "SM_103"], "cudnn_versions": ["92801"], "reason": "backend returns NaN (#1)"},
        "t[two]": {"cudnn_versions": ["92801"]},
        "t[three]": {"sms": ["SM_80"]},
        "t[four]": {},
    }
    monkeypatch.setattr(blocked, "BLOCKED_TESTS", entries)
    return entries


@pytest.mark.parametrize(
    "gpu_arch,cudnn_ver,expected",
    [
        ("SM_100", "92801", ["t[one]", "t[two]", "t[four]"]),
        ("SM_103", "92801", ["t[one]", "t[two]", "t[four]"]),
        ("SM_100", "92900", ["t[four]"]),  # another cuDNN version: the version-bound entries do not apply
        ("SM_107", "92801", ["t[two]", "t[four]"]),  # an architecture the first entry does not list
        ("SM_80", "93000", ["t[three]", "t[four]"]),
    ],
)
def test_an_entry_blocks_only_its_architectures_and_versions(table, gpu_arch, cudnn_ver, expected):
    assert blocked.fetch_blocked_tests(gpu_arch, cudnn_ver) == expected


def test_the_reason_names_the_fix_it_waits_for(table):
    assert blocked.blocked_reason("t[one]") == "skip until fix: backend returns NaN (#1)"
    assert blocked.blocked_reason("t[two]") == "blocked test: t[two]"  # an entry without a reason keeps the plain form
