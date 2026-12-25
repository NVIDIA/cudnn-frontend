# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FROST SM90 THD forward with score_max / score_sum_exp: replay and batch invariance of O and both score outputs.

One sequence keeps its exact Q/K/V while its neighbours change (alone, reordered, duplicated); its O rows and its
score_max / score_sum_exp rows must match the packed run byte for byte, including an empty and a one-token sequence. Forward only: the graph class has no FROST backward.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

from test_sdpa_fwd_thd_sm90_offsets import _D, _run_padded_full

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native SM90")]

# 1100 + 777 tokens at 4 heads fill more than one wave of 64-row units on a 132-SM part; the empty and one-token
# sequences cover the degenerate rows.
_LENS = [1100, 64, 0, 1, 777]


def _data(dtype, d, dv):
    # Keep the 128-row queue above one wave too, so a CTA can process multiple claims.
    heads = 4 if d == _D else 8
    gen = torch.Generator(device="cuda").manual_seed(9081)
    return [{p: torch.randn(n, heads, dv if p == "v" else d, generator=gen, device="cuda", dtype=dtype) for p in ("q", "k", "v")} for n in _LENS]


def _run(data, order, dtype):
    """Outputs per position of ``order``: its O rows and its score rows, taken at the graph's own offsets."""
    lens = [_LENS[i] for i in order]
    inputs = {p: torch.cat([data[i][p] for i in order]) for p in ("q", "k", "v")}
    d, dv = inputs["q"].shape[-1], inputs["v"].shape[-1]
    packed, stor, geom = _run_padded_full(
        lens,
        lens,
        {},
        h_q=inputs["q"].shape[1],
        h_kv=inputs["k"].shape[1],
        mask="causal",
        dtype=dtype,
        stats="token_major",
        scores="token_major",
        inputs=inputs,
        d_qk=d,
        d_v=dv,
        multi_q=d != _D,
    )[:3]
    out = {}
    for pos, n in enumerate(lens):
        o0, s0 = geom["o"][0][pos], geom["stats"][0][pos]
        out[pos] = dict(
            o=stor["o"][o0 : o0 + n].clone(),
            score_max=stor["score_max"][s0 : s0 + n].clone(),
            score_sum_exp=stor["score_sum_exp"][s0 : s0 + n].clone(),
            stats=stor["stats"][s0 : s0 + n].clone(),
        )
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("d,dv", [(_D, _D), (64, 64), (128, 128), (192, 128), (256, 256)])
def test_score_thd_replay_and_batch_invariance(dtype, d, dv):
    data = _data(dtype, d, dv)
    before = snapshot({f"{i}.{p}": t for i, d in enumerate(data) for p, t in d.items()})

    def packed_run():
        return {f"{pos}.{name}": t for pos, outs in _run(data, [0, 1, 2, 3, 4], dtype).items() for name, t in outs.items()}

    assert_replays(packed_run)
    base = _run(data, [0, 1, 2, 3, 4], dtype)
    for name in ("o", "score_max", "score_sum_exp", "stats"):
        assert not torch.isnan(torch.cat([base[p][name].float().flatten() for p in base])).any(), name
    orders = [[4, 3, 2, 1, 0], [1, 1, 4, 0], [0], [1], [3], [4], [2, 3], [0, 2, 4]]
    if d != _D:
        # Cross a warp of nonempty prefix entries and retain an empty sequence.
        orders.append([0, 4] + [1, 3] * 16 + [2])
    for order in orders:
        got = _run(data, order, dtype)
        for pos, sequence in enumerate(order):
            assert_bitwise(snapshot(got[pos]), snapshot(base[sequence]), f"order {order} position {pos} sequence {sequence}")
    assert_bitwise(snapshot({f"{i}.{p}": t for i, d in enumerate(data) for p, t in d.items()}), before, "inputs mutated")
