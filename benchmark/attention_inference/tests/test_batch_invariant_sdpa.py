# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("torch")
pytest.importorskip("cudnn")
from benchmark.attention_inference import benchmark_batch_invariant_sdpa as bench


@pytest.mark.L0
def test_cases_are_bottom_right_causal_requests():
    """Every case names its own requests, and each request has at least as many keys as queries."""
    cases = bench.default_cases()
    assert len({c.name for c in cases}) == len(cases)
    for case in cases:
        assert case.q_lens and len(case.q_lens) == len(case.kv_lens), case.name
        assert all(0 < q <= kv for q, kv in zip(case.q_lens, case.kv_lens)), case.name


@pytest.mark.L0
def test_unmatched_case_selection_is_an_error(capsys):
    with pytest.raises(SystemExit):
        bench.main(["--cases", "no_such_case"])
    assert "no case matches" in capsys.readouterr().err
