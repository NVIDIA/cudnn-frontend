# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX entry lookup distinguishes the two runtime-selected fold specializations."""

import pytest

from frost_test_utils import ptx_entry, ptx_kernel_md5s

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def _entry(name, body="ret;"):
    return f".visible .entry cudnn_kernel_cutlass_{name}()\n{{\n{body}\n}}\n"


@pytest.mark.host_only(80)
def test_shared_fold_specializations_are_both_hashed():
    name = "dkv_reduce_thd_origins_kernel"
    first, second = _entry(name + "_straight"), _entry(name + "_strided", "bra loop;")
    own = _entry("attention_kernel")
    for module in (own + first + second, second + own + first):
        assert set(ptx_kernel_md5s(module)) == {"attention_kernel", name}
        for suffix, body in (("straight", "ret;"), ("strided", "bra loop;")):
            symbol = f"cudnn_kernel_cutlass_{name}_{suffix}"
            entry, instructions = ptx_entry(module, symbol)
            assert entry == symbol and instructions.strip() == body


@pytest.mark.host_only(80)
@pytest.mark.parametrize(
    "text",
    [
        _entry("attention_kernel_a") + _entry("attention_kernel_b"),
        _entry("dkv_reduce_thd_origins_kernel_a") * 2,
        "".join(_entry("dkv_reduce_thd_origins_kernel_" + suffix) for suffix in ("a", "b", "c")),
    ],
)
def test_unexpected_duplicate_entries_remain_errors(text):
    with pytest.raises(AssertionError):
        ptx_kernel_md5s(text)
