# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paged D128 swap-AB lowering with eight (sixteen on cc 10.0) live query columns.

Exercise the public graph and assert the actual compiled geometry. The shared
D256 helper compares O and Stats against an independent dense reference and
checks that execution performs no blocking device-to-host reads.
"""

import pytest
import torch

from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
from test_sdpa_fwd_decode_d256_sm100 import DECODE, _run_graph

pytestmark = [pytest.mark.L0, requires_pre_rubin_blackwell, requires_dsl]
requires_cc100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="sixteen live D128 columns are selected on cc 10.0"
)


@pytest.fixture
def live_column_route(monkeypatch):
    from cudnn.sdpa.fwd import api_dsl

    original = api_dsl.load_template
    observed = []

    def load(*args, **kwargs):
        mod = original(*args, **kwargs)
        observed.append(mod)
        return mod

    monkeypatch.setattr(api_dsl, "load_template", load)
    route = {"cols": 8, "heads": None}
    yield route
    assert observed, "the test did not compile a FROST kernel"
    assert any(
        mod.__file__.endswith("sm100/d256_f16_swap_ab/kernel.py")
        and mod.CFG.TILE_K == mod.CFG.TILE_O == 128
        and mod.N_Q == 16
        and mod.COLS == route["cols"]
        and route["heads"] in (None, mod.HEADS_PER_TILE)
        for mod in observed
    ), "the graph did not execute the D128 live-column route"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "sq,h,kh,d,page,hnd",
    [
        (1, 8, 1, 128, 8, True),
        (1, 16, 2, 128, 16, False),
        (1, 6, 2, 128, 32, True),
        (1, 4, 4, 128, 64, False),
        (2, 8, 2, 128, 16, True),
        (4, 4, 2, 128, 128, False),
        (8, 2, 2, 128, 16, True),
        (1, 8, 1, 80, 16, False),
    ],
    ids=["page8-g8", "nhd-g8", "g3", "mha", "mtp2-g4", "mtp4-g2", "mtp8-mha", "d80-envelope"],
)
def test_live_columns_graph(dtype, sq, h, kh, d, page, hnd, live_column_route):
    _run_graph(
        B=4, H=h, KH=kh, s_q=sq, lens=[513, 129, 1, 0], d=d, page=page, hnd=hnd, dtype=dtype, q_lens=[sq, max(sq - 1, 0), sq, 0], causal_br=True, expect=DECODE
    )


@pytest.mark.parametrize("sq,h,kh,page", [(1, 10, 2, 16), (1, 14, 2, 32), (2, 6, 2, 16)], ids=["g5", "g7", "mtp2-g3"])
def test_live_columns_pack_a_non_dividing_group_whole(sq, h, kh, page, live_column_route):
    """A group sharing no factor with the 16-column tile packs whole within its live columns (dead tail columns), so each
    KV head's pages are read once per launch."""
    live_column_route["heads"] = h // kh
    plan = _run_graph(
        B=4,
        H=h,
        KH=kh,
        s_q=sq,
        lens=[513, 129, 1, 0],
        d=128,
        page=page,
        dtype=torch.bfloat16,
        q_lens=[sq, max(sq - 1, 0), sq, 0],
        causal_br=True,
        expect=DECODE,
    )
    assert plan.knobs.pack_gqa


@pytest.mark.parametrize("feature", ["no_stats", "stats_log2", "sink", "window", "right_band", "deep_split"])
def test_live_columns_graph_features(feature, live_column_route):
    options = {
        "no_stats": dict(stats=False),
        "stats_log2": dict(stats_log2=True),
        "sink": dict(sink=-100.0),
        "window": dict(causal_br=True, window_left=73),
        "right_band": dict(window_right=3),
        "deep_split": dict(sink=True),
    }[feature]
    plan = _run_graph(
        B=3, H=8, KH=1, s_q=1, lens=[4096 if feature == "deep_split" else 513, 0, 129], d=128, page=16, dtype=torch.bfloat16, expect=DECODE, **options
    )
    if feature == "deep_split":
        assert plan.knobs.split_kv > 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "sq,h,kh,page,hnd",
    [(2, 8, 1, 16, True), (4, 8, 2, 64, False), (5, 4, 2, 32, True), (9, 2, 2, 16, False), (16, 1, 1, 16, True)],
    ids=["mtp2-g8", "mtp4-g4", "mtp5-g2", "mtp9-mha", "mtp16-mha"],
)
@requires_cc100
def test_live16_columns_graph(dtype, sq, h, kh, page, hnd, live_column_route):
    live_column_route["cols"] = 16
    _run_graph(
        B=4,
        H=h,
        KH=kh,
        s_q=sq,
        lens=[513, 129, 1, 0],
        d=128,
        page=page,
        hnd=hnd,
        dtype=dtype,
        q_lens=[sq, max(sq - 1, 0), sq, 0],
        causal_br=True,
        expect=DECODE,
    )


@pytest.mark.parametrize("sq,h,kh,page", [(4, 6, 2, 16), (17, 1, 1, 16), (1, 8, 1, 0)], ids=["g3-12rows", "q17", "dense"])
def test_live_columns_keep_existing_routes(sq, h, kh, page):
    _run_graph(B=2, H=h, KH=kh, s_q=sq, lens=[513, 129], d=128, page=page, expect="decode_d128_f16")
