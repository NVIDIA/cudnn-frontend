# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM90 THD queries over paged K/V: graph origins, replay, and split/packed plans."""

import pytest

from frost_test_utils import _SM, requires_dsl
from sdpa.frost.test_sdpa_fwd_paged_thd_origins import test_paged_thd_origins_rebind_and_capture as _check_origins

pytestmark = [requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native SM90")]


@pytest.mark.parametrize(
    "dim,dtype_name,pool_layout,stats_layout,splits,pack_gqa,page",
    [
        pytest.param(128, "bfloat16", "hnd", "token", 1, False, 16, marks=pytest.mark.L0, id="bf16_d128_unsplit"),
        pytest.param(128, "float16", "nhd", "head", 5, True, 16, marks=pytest.mark.L0, id="fp16_d128_split5_packed"),
        pytest.param(256, "bfloat16", "mixed", "token", 3, True, 64, marks=pytest.mark.L0, id="bf16_d256_split3_packed"),
        pytest.param(64, "bfloat16", "hnd", "head", 2, True, 8, marks=pytest.mark.L1, id="bf16_d64_split2_packed"),
        pytest.param(128, "bfloat16", "mixed", "head", 1, True, 128, marks=pytest.mark.L1, id="bf16_d128_packed_page128"),
        pytest.param(256, "float16", "hnd", "token", 1, False, 32, marks=pytest.mark.L1, id="fp16_d256_unsplit"),
        pytest.param((192, 128), "bfloat16", "nhd", "token", 4, True, 16, marks=pytest.mark.L1, id="bf16_d192x128_split4"),
        pytest.param(128, "bfloat16", "hnd", "token", 16, True, 16, marks=pytest.mark.L1, id="bf16_d128_split16_packed"),
    ],
)
def test_origins_rebind_and_capture(dim, dtype_name, pool_layout, stats_layout, splits, pack_gqa, page):
    _check_origins(dim, dtype_name, pool_layout, stats_layout, 1, splits, pack_gqa, page_size=page, kv_bound=1024, allow_sm90=True)


@pytest.mark.parametrize(
    "dim,dtype_name,kv_dtype_name,pool_layout,splits,pack_gqa",
    [
        pytest.param(128, "bfloat16", "float8_e4m3fn", "hnd", 5, True, marks=pytest.mark.L0, id="bf16_e4m3_d128_split5_packed"),
        pytest.param(64, "float16", "float8_e5m2", "nhd", 1, False, marks=pytest.mark.L1, id="fp16_e5m2_d64_unsplit"),
    ],
)
def test_origins_fp8_kv(dim, dtype_name, kv_dtype_name, pool_layout, splits, pack_gqa):
    """Half Q over FP8 K/V pages outside the batch-invariant class."""
    _check_origins(dim, dtype_name, pool_layout, "token", 1, splits, pack_gqa, page_size=16, kv_bound=1024, allow_sm90=True, kv_dtype_name=kv_dtype_name)


@pytest.mark.parametrize(
    "dim,heads,q_bound,splits,pack_gqa",
    [
        pytest.param(128, 16, 1, 8, True, marks=pytest.mark.L0, id="d128_g4_decode_split8_packed"),
        pytest.param(128, 4, 4, 4, False, marks=pytest.mark.L1, id="d128_mha_mtp_split4"),
        pytest.param(128, 12, 4, 4, False, marks=pytest.mark.L1, id="d128_g3_mtp_split4_unpacked"),
        pytest.param(64, 16, 16, 4, True, marks=pytest.mark.L1, id="d64_g4_mtp_split4_packed"),
    ],
)
def test_origins_decode_splits(dim, heads, q_bound, splits, pack_gqa):
    """The decode / MTP splits the SM90 default now proposes (any group, packed or not, D64 on its N64 tile)."""
    _check_origins(dim, "bfloat16", "hnd", "token", 1, splits, pack_gqa, kv_bound=1024, q_bound=q_bound, heads_override=heads, allow_sm90=True)


@pytest.mark.parametrize(
    "dim,heads,q_bound,splits,window",
    [
        pytest.param(128, 20, 100, 2, None, marks=pytest.mark.L0, id="d128_g5_q100_split2"),
        pytest.param(256, 28, 40, 1, None, marks=pytest.mark.L1, id="d256_g7_q40"),
        pytest.param(128, 12, 129, 3, 97, marks=pytest.mark.L1, id="d128_g3_q129_window_split3"),
    ],
)
def test_origins_whole_group_prefill(dim, heads, q_bound, splits, window):
    """Past the MTP band, a group that does not divide the 64-row tile still packs whole over paged K/V (dead tail rows)."""
    _check_origins(dim, "bfloat16", "hnd", "token", 1, splits, True, kv_bound=1024, q_bound=q_bound, heads_override=heads, window_left=window, allow_sm90=True)


@pytest.mark.L1
@pytest.mark.parametrize("splits,sink", [(1, 2.0), (4, -3.0)])
def test_origins_window_and_sink(splits, sink):
    _check_origins(128, "bfloat16", "hnd", "token", 1, splits, True, window_left=97, sink=sink, kv_bound=1024, allow_sm90=True)


@pytest.mark.parametrize(
    "overflow,stats_layout,splits",
    [
        pytest.param("o", "token", 3, marks=pytest.mark.L0, id="split3_o"),
        pytest.param("stats", "head", 3, marks=pytest.mark.L1, id="split3_stats_head"),
        pytest.param("stats", "token", 3, marks=pytest.mark.L1, id="split3_stats_token"),
        pytest.param("o", "head", 1, marks=pytest.mark.L1, id="unsplit_o"),
        pytest.param("stats", "token", 1, marks=pytest.mark.L1, id="unsplit_stats"),
    ],
)
def test_origins_past_bound_output(overflow, stats_layout, splits):
    """A stale O or Stats origin runs the last sequence past its bound view: in-view rows match, the tail is untouched."""
    _check_origins(128, "bfloat16", "hnd", stats_layout, 1, splits, True, kv_bound=1024, allow_sm90=True, overflow=overflow)


@pytest.mark.parametrize("splits", [pytest.param(3, marks=pytest.mark.L0, id="split3"), pytest.param(1, marks=pytest.mark.L1, id="unsplit")])
def test_stale_last_page_tail(splits):
    """NaN K/V rows past kv_len in the last live page never reach O: live rows match the reference."""
    _check_origins(128, "bfloat16", "hnd", "token", 1, splits, True, kv_bound=1024, allow_sm90=True, stale_tail=True)
