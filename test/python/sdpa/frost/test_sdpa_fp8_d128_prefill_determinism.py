# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 d128 prefill (E4M3) without stats: fixed-payload repeatability, batch invariance and agreement with the exact reference.

The stats-less graph is the one whose unmasked tiles take P from the exp2 landing."""

import math

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_fwd_fp8_sm100 as fwd

pytestmark = [pytest.mark.L0, requires_dsl, requires_pre_rubin_blackwell]

_H, _S, _D = 8, 4096, 128  # 256 q-tile pairs: more CTAs than SMs, several kv tiles per row
_MASKS = [
    pytest.param({}, id="dense"),
    pytest.param(dict(use_causal_mask=True), id="causal"),
]


def _source(batch):
    """Per-sequence tensors. Every batch row is a permutation of row 0, so the per-tensor amax, and with it the quantization, is the same for any arrangement."""
    torch.manual_seed(7)
    base = [torch.randn(1, _H, _S, _D, device="cuda") * 0.5 for _ in range(3)]
    rows = [lambda t: t, lambda t: t.flip(2), lambda t: t.roll(257, dims=2)]
    return [torch.cat([rows[i % 3](t) for i in batch], dim=0) for t in base]


def _run(batch, sdpa_kwargs):
    res = fwd._run(
        len(batch),
        _H,
        _H,
        _S,
        _S,
        "e4m3",
        torch.float16,
        scale=1.0 / math.sqrt(_D),
        sdpa_kwargs=sdpa_kwargs,
        stats=False,
        qkv_float=_source(batch),
    )
    return res, {"o": res.output.clone()}


@pytest.mark.parametrize("mask", _MASKS)
def test_fp8_d128_prefill_replays(mask):
    assert_replays(lambda: _run([0], mask)[1])


@pytest.mark.parametrize("mask", _MASKS)
def test_fp8_d128_prefill_batch_invariance(mask):
    alone = snapshot(_run([0], mask)[1])
    for batch, slot in (([0, 1, 2], 0), ([1, 0, 2], 1), ([2, 1, 0, 0], 2)):
        packed = snapshot(_run(batch, mask)[1])
        assert_bitwise({name: value[slot : slot + 1] for name, value in packed.items()}, alone, f"batch {batch} slot {slot}")


@pytest.mark.parametrize("mask", _MASKS)
def test_fp8_d128_prefill_matches_reference(mask):
    res, _ = _run([0], mask)
    fwd._check(res.output, res.reference, torch.float16, "e4m3", res.amax, res.reference_amax)
