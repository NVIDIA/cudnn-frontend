# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A forward SM100/SM107 prefill leg that is not origin-aware declines a THD graph that binds ragged offsets.

A THD graph always binds ragged offsets and whether they equal prefix(lengths) is runtime data (TE's
``cu_seqlens_padded`` puts gaps between sequences). A leg that addresses sequences at the length prefixes
returns wrong rows for a padded layout with no error, so every plan the heuristic offers must either serve
the padded layout or decline with a typed ``NotImplementedError``.
"""

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_fwd_thd_sm90_offsets as padded

pytestmark = [pytest.mark.L0, requires_pre_rubin_blackwell, requires_dsl]

_LENS_Q, _LENS_KV = [130, 64, 7], [130, 200, 7]
_PADS = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}


def _serve_plan(monkeypatch, index):
    def select(graph, _name):
        if index >= graph.get_execution_plan_count():
            raise IndexError
        graph.select_plan(index)

    monkeypatch.setattr(padded, "_select_engine", select)


@pytest.mark.parametrize("d", [64, 128, 192, 256])
@pytest.mark.parametrize("h,hkv", [(8, 4), (4, 4)], ids=["gqa", "mha"])
@pytest.mark.parametrize("stats", [None, "token_major"])
def test_every_offered_plan_serves_padded_thd_or_declines(monkeypatch, d, h, hkv, stats):
    monkeypatch.setattr(padded, "_D", d)
    served = declined = 0
    index = 0
    while True:
        _serve_plan(monkeypatch, index)
        try:
            packed, stor, geom, _ = padded._run_padded_full(_LENS_Q, _LENS_KV, _PADS, h_q=h, h_kv=hkv, dtype=torch.bfloat16, gap="nan", stats=stats)
        except IndexError:
            break
        except NotImplementedError as e:
            assert "ragged offsets" in str(e), str(e)
            declined += 1
        else:
            padded._check(_LENS_Q, _LENS_KV, packed, stor, geom, "none", stats=stats)
            served += 1
        index += 1
    assert served, "no plan served the padded layout"
