# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The class through ``pygraph.sdpa`` stores FlashInfer's bytes.

The same requests run through a ``BATCH_INVARIANT`` graph and through FlashInfer's ``batch_invariant=True`` paged prefill,
ragged prefill and paged decode wrappers; every row's O and base-2 Stats must match byte for byte. Skipped where FlashInfer
(with its batch-invariant attention) is not installed.
"""

import pytest

from bi_graphs import Problem, assert_rows_equal, dense, flashinfer_rows, requires_class, thd

pytestmark = [requires_class]


def _flashinfer():
    flashinfer = pytest.importorskip("flashinfer")
    try:
        from flashinfer.attention.batch_invariant import wrappers  # noqa: F401
    except ImportError:
        pytest.skip("the installed FlashInfer has no batch-invariant attention")
    return flashinfer


# one request mix per head dim: lengths across the 512-key chunks, a one-token request and a request as long as its keys
_PREFILL = {
    64: (8, 8, [(1000, 3000), (17, 17)]),
    128: (32, 8, [(300, 900), (1, 513), (64, 64)]),
    256: (16, 2, [(129, 2000), (5, 700)]),
}
_DECODE = {
    64: (64, 8, [(1, 9000)]),
    128: (32, 8, [(1, 4000), (1, 70), (1, 1)]),
    256: (8, 1, [(1, 1500), (1, 3)]),
}


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_paged_prefill(D):
    _flashinfer()
    Hq, Hkv, lens = _PREFILL[D]
    p = Problem(D, Hq, Hkv, lens, seed=D)
    assert_rows_equal(flashinfer_rows(p, "paged", page=16), thd(p, page=16, stats_log2=True).launch(p), "THD over paged K/V")


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_ragged_prefill(D):
    _flashinfer()
    Hq, Hkv, lens = _PREFILL[D]
    p = Problem(D, Hq, Hkv, lens, seed=D)
    assert_rows_equal(flashinfer_rows(p, "ragged"), thd(p, stats_log2=True).launch(p), "THD over ragged K/V")


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_paged_decode(D):
    _flashinfer()
    Hq, Hkv, lens = _DECODE[D]
    p = Problem(D, Hq, Hkv, lens, seed=10 + D)
    assert_rows_equal(flashinfer_rows(p, "decode", page=16), dense(p, page=16, stats_log2=True).launch(p), "dense decode over paged K/V")


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_paged_decode_small_pages(D):
    """Pages small enough for the swap-AB body's gather placement."""
    from cudnn.sdpa.batch_invariant.launch import GATHER_PAGE_MAX

    _flashinfer()
    Hq, Hkv, lens = _DECODE[D]
    p = Problem(D, Hq, Hkv, lens, seed=20 + D)
    page = GATHER_PAGE_MAX[D]
    assert_rows_equal(flashinfer_rows(p, "decode", page=page), dense(p, page=page, stats_log2=True).launch(p), f"dense decode, {page}-key pages")


@pytest.mark.L1
@pytest.mark.parametrize("D", [64, 128, 256])
def test_thd_decode(D):
    """THD queries of one and two tokens per request (the swap-AB body) over paged and ragged K/V."""
    _flashinfer()
    Hq, Hkv, _ = _DECODE[D]
    p = Problem(D, Hq, Hkv, [(1, 900), (2, 3000), (1, 1)] if Hq // Hkv <= 4 else [(1, 900), (1, 3000), (1, 1)], seed=30 + D)
    assert_rows_equal(flashinfer_rows(p, "paged", page=16), thd(p, page=16, stats_log2=True).launch(p), "THD decode over paged K/V")
    assert_rows_equal(flashinfer_rows(p, "ragged"), thd(p, stats_log2=True).launch(p), "THD decode over ragged K/V")


@pytest.mark.L1
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize(
    "causal, window, sinks",
    [(True, None, True), (True, 200, False), (True, 200, True), (False, None, False), (False, None, True)],
    ids=["sinks", "window", "window-sinks", "non_causal", "non_causal-sinks"],
)
def test_prefill_members(D, causal, window, sinks):
    """The class's members (sinks, a left window, the non-causal class) on both prefill wrappers."""
    _flashinfer()
    Hq, Hkv, lens = _PREFILL[D]
    p = Problem(D, Hq, Hkv, lens, seed=D)
    kw = dict(causal=causal, window=window, sinks=sinks)
    assert_rows_equal(flashinfer_rows(p, "paged", page=16, **kw), thd(p, page=16, stats_log2=True, **kw).launch(p), "paged")
    assert_rows_equal(flashinfer_rows(p, "ragged", **kw), thd(p, stats_log2=True, **kw).launch(p), "ragged")


@pytest.mark.L1
@pytest.mark.parametrize("D", [64, 128, 256])
def test_decode_with_sinks(D):
    _flashinfer()
    Hq, Hkv, lens = _DECODE[D]
    p = Problem(D, Hq, Hkv, lens, seed=10 + D)
    assert_rows_equal(flashinfer_rows(p, "decode", page=16, sinks=True), dense(p, page=16, sinks=True, stats_log2=True).launch(p), "decode")
