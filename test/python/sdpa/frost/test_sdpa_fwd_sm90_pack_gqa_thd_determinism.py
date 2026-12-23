# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FROST SM90 D128 persistent THD forward with PackGQA: replay and batch invariance of O and Stats.

One sequence keeps its exact Q/K/V while its neighbours change (alone, reordered, duplicated); its O and Stats rows must
match the packed-batch run byte for byte, including an empty and a one-token sequence. Forward only: the graph class has
no FROST backward.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

from test_sdpa_fwd_thd_sm90_offsets import _run_padded_full

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native SM90")]

# At 16 Q heads over 2 KV heads (8 per tile, 16 tokens per tile) the 1100 + 777 tokens make more packed units than a
# 132-SM part has CTAs, so a CTA claims several; the empty and one-token sequences cover the degenerate rows.
_LENS = [1100, 64, 0, 1, 777]
_H_Q, _H_KV = 16, 2


def _data(dtype):
    gen = torch.Generator(device="cuda").manual_seed(9082)
    heads = {"q": _H_Q, "k": _H_KV, "v": _H_KV}
    return [{p: torch.randn(n, heads[p], 128, generator=gen, device="cuda", dtype=dtype) for p in ("q", "k", "v")} for n in _LENS]


def _run(data, order, dtype, mask, sink):
    """Outputs per position of ``order``: its O and Stats rows, taken at the graph's own offsets."""
    lens = [_LENS[i] for i in order]
    inputs = {p: torch.cat([data[i][p] for i in order]) for p in ("q", "k", "v")}
    _, stor, geom = _run_padded_full(
        lens,
        lens,
        {},
        h_q=_H_Q,
        h_kv=_H_KV,
        mask=mask,
        dtype=dtype,
        stats="token_major",
        inputs=inputs,
        d_qk=128,
        d_v=128,
        multi_q=True,
        sink=sink,
        pack_gqa=True,
    )[:3]
    out = {}
    for pos, n in enumerate(lens):
        o0, s0 = geom["o"][0][pos], geom["stats"][0][pos]
        out[pos] = dict(o=stor["o"][o0 : o0 + n].clone(), stats=stor["stats"][s0 : s0 + n].clone())
    return out


@pytest.mark.parametrize("mask,sink", [("causal", False), ("causal_br", True)], ids=["causal", "causal_br-sink"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_pack_gqa_thd_replay_and_batch_invariance(dtype, mask, sink):
    data = _data(dtype)
    before = snapshot({f"{i}.{p}": t for i, d in enumerate(data) for p, t in d.items()})

    def packed_run():
        return {f"{pos}.{name}": t for pos, outs in _run(data, [0, 1, 2, 3, 4], dtype, mask, sink).items() for name, t in outs.items()}

    assert_replays(packed_run)
    base = _run(data, [0, 1, 2, 3, 4], dtype, mask, sink)
    for name in ("o", "stats"):
        assert not torch.isnan(torch.cat([base[p][name].float().flatten() for p in base])).any(), name
    for order in ([4, 3, 2, 1, 0], [1, 1, 4, 0], [0], [1], [3], [4], [2, 3], [0, 2, 4]):
        got = _run(data, order, dtype, mask, sink)
        for pos, sequence in enumerate(order):
            assert_bitwise(snapshot(got[pos]), snapshot(base[sequence]), f"order {order} position {pos} sequence {sequence}")
    assert_bitwise(snapshot({f"{i}.{p}": t for i, d in enumerate(data) for p, t in d.items()}), before, "inputs mutated")
