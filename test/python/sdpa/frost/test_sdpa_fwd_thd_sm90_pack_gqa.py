# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PackGQA on ``sdpa_fwd_sm90_d128_multi_q``'s persistent THD path (D128, f16/bf16, non-paged).

The kernel packs ``gcd(G, 64)`` Q heads of one KV head into each 128-row tile, row = token * heads + subhead, so masks,
windows and sequence bounds count tokens while sinks and Stats use each row's own head. Every case runs the graph packed
and unpacked on the same data: both match the reference, and the packed O and Stats equal the unpacked ones byte for
byte (the packed kernel computes each row with the same operations in the same order). Lengths are ragged, padded per
port and include sequences shorter than a packed tile and an empty one.
"""

import pytest
import torch

from frost_test_utils import _SM, requires_dsl

from test_sdpa_fwd_thd_sm90_offsets import _check, _run_padded_full

pytestmark = [requires_dsl, pytest.mark.skipif(_SM != 90, reason="needs an SM90 Hopper GPU, have " + ("none" if _SM is None else f"sm_{_SM}"))]

_Q = [385, 77, 13, 0, 1]
_KV = [421, 302, 96, 5, 1]
_PADS = {"q": [5, 3, 9, 0, 1], "k": [7, 13, 0, 2, 0], "v": [3, 11, 0, 0, 2], "o": [9, 0, 9, 1, 0], "stats": [2, 7, 0, 3, 0]}


def _run(h_q, h_kv, mask, sink, dtype, pack):
    packed, stor, geom, bound = _run_padded_full(
        _Q, _KV, _PADS, h_q=h_q, h_kv=h_kv, d_qk=128, d_v=128, multi_q=True, dtype=dtype, mask=mask, stats="token_major", sink=sink, handles=True, pack_gqa=pack
    )
    _check(_Q, _KV, packed, stor, geom, mask, stats="token_major", sinks=bound.sink)
    return stor


# (h_q, h_kv, mask, sink): heads per tile 2, 4, 8, 32 and a group of 6 that packs 2 of its heads per tile.
_L0 = [(4, 2, "none", False), (8, 2, "causal", False), (16, 2, "causal_br", True), (12, 2, "swa_br", False), (32, 1, "causal", True)]
_L1 = [
    (h_q, h_kv, mask, i % 2 == 1)
    for h_q, h_kv in ((4, 2), (12, 2), (16, 2), (32, 2))
    for i, mask in enumerate(("none", "causal", "causal_br", "swa_br", "band_swa"))
]
_CASES = [pytest.param(c, torch.bfloat16, marks=pytest.mark.L0, id="-".join(map(str, c)) + "-bf16") for c in _L0] + [
    pytest.param(c, torch.float16, marks=pytest.mark.L1, id="-".join(map(str, c)) + "-fp16") for c in _L1
]


@pytest.mark.parametrize("case,dtype", _CASES)
def test_sm90_multi_q_thd_pack_gqa_matches_unpacked_bitwise(case, dtype):
    h_q, h_kv, mask, sink = case
    plain = _run(h_q, h_kv, mask, sink, dtype, pack=False)
    packed = _run(h_q, h_kv, mask, sink, dtype, pack=True)
    for port, view in (("o", torch.int16), ("stats", torch.int32)):
        assert torch.equal(packed[port].view(view), plain[port].view(view)), f"packed {port} bytes differ from unpacked"


@pytest.mark.L0
def test_sm90_multi_q_thd_pack_gqa_declines_odd_group():
    """A group with no even factor has nothing to pack; the pinned plan declines instead of running unpacked."""
    with pytest.raises(Exception, match="PackGQA"):
        _run_padded_full(_Q, _KV, {}, h_q=3, h_kv=1, d_qk=128, d_v=128, multi_q=True, dtype=torch.bfloat16, mask="causal", pack_gqa=True)


@pytest.mark.L0
def test_sm90_multi_q_thd_pack_gqa_declines_score_outputs():
    with pytest.raises(Exception, match="score outputs"):
        _run_padded_full(_Q, _KV, {}, h_q=8, h_kv=2, d_qk=128, d_v=128, multi_q=True, dtype=torch.bfloat16, mask="causal", scores="token_major", pack_gqa=True)
