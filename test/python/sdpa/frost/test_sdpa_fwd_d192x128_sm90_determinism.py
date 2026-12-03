# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM90 D192/V128 forward (engine 20572) O/Stats repeatability and batch invariance; backward is unsupported.

Fixed plans are compared within one GPU/compiler/runtime. No cross-runtime byte identity is claimed, and no golden is
recorded. The query and key tails are partial tiles of the 128 x 96 tile.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native Hopper")]

_DQK, _DV, _HQ, _HKV, _SQ, _SKV = 192, 128, 16, 4, 300, 389


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
def test_sm90_d192x128_forward_determinism(dtype, causal):
    """Replays with concurrent work, batch reordering and insertion with changed neighbours, and a captured replay: raw
    bytes of O and Stats, plus an independent FP64 reference."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    gen = torch.Generator().manual_seed(2194)
    base = {
        "q": (torch.randn(3, _HQ, _SQ, _DQK, generator=gen) * 0.2).to(dtype).cuda(),
        "k": (torch.randn(3, _HKV, _SKV, _DQK, generator=gen) * 0.2).to(dtype).cuda(),
        "v": (torch.randn(3, _HKV, _SKV, _DV, generator=gen) * 0.2).to(dtype).cuda(),
    }

    def build(order, *, changed_neighbors=False):
        index = torch.tensor(order, dtype=torch.int64, device="cuda")
        tensors = {name: value.index_select(0, index) for name, value in base.items()}
        if changed_neighbors:
            for i, source in enumerate(order):
                if source != 0:
                    for name in ("q", "k", "v"):
                        tensors[name][i].mul_(-0.5)
        tensors["o"] = torch.empty(len(order), _HQ, _SQ, _DV, dtype=dtype, device="cuda")
        tensors["lse"] = torch.empty(len(order), _HQ, _SQ, dtype=torch.float32, device="cuda")
        api = SdpaFwdDslSm90(
            tensors["q"],
            tensors["k"],
            tensors["v"],
            tensors["o"],
            sample_lse=tensors["lse"],
            scale_softmax=_DQK**-0.5,
            is_causal=causal,
        )
        assert api.check_support() and api.flavor == (_DQK, _DV)
        api.compile()
        assert api._k_mod.__file__.replace("\\", "/").endswith("/sm90/d192x128_f16_multi_q/kernel.py")

        def run():
            tensors["o"].fill_(torch.nan)
            tensors["lse"].fill_(torch.nan)
            api.execute(tensors["q"], tensors["k"], tensors["v"], tensors["o"], tensors["lse"])
            return {name: tensors[name] for name in ("o", "lse")}

        return run, tensors

    run, tensors = build([0, 1, 2])
    original = assert_replays(run, repeats=4)
    q, k, v = (tensors[name].double() for name in ("q", "k", "v"))
    ratio = _HQ // _HKV
    scores = (q @ k.repeat_interleave(ratio, 1).transpose(-1, -2)) * _DQK**-0.5
    if causal:
        scores.masked_fill_(torch.arange(_SKV, device="cuda")[None, :] > torch.arange(_SQ, device="cuda")[:, None], -torch.inf)
    reference = scores.softmax(-1) @ v.repeat_interleave(ratio, 1)
    torch.testing.assert_close(original["o"].double(), reference, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(original["lse"].double(), scores.logsumexp(-1), atol=3e-4, rtol=3e-4)
    want = {name: value[:1] for name, value in original.items()}
    for order, changed in [([0], False), ([2, 0, 1], False), ([0, 0, 2, 1], True)]:
        fresh, fresh_tensors = build(order, changed_neighbors=changed)
        actual = assert_replays(fresh, repeats=3)
        for i, source in enumerate(order):
            if source == 0:
                assert_bitwise({name: value[i : i + 1] for name, value in actual.items()}, want, f"batch {order}, changed={changed}, index={i}")
        captured = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(captured, stream=stream):
            fresh()
        torch.cuda.current_stream().wait_stream(stream)
        captured.replay()
        assert_bitwise(snapshot({name: fresh_tensors[name] for name in ("o", "lse")}), actual, "captured replay")
        captured.reset()
