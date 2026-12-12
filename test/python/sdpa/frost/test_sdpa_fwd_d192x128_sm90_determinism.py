# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM90 wide-head forward O/Stats repeatability and batch invariance; backward is unsupported.

Covers the D192/V128 template (engine 20579, 128 x 96 tile) and the multi-Q body's exact D192 and D256 geometries
(engine 20541, 128 x 64 tile under a pinned 128-row tile), each on the record the adapter ships. Fixed plans are compared
within one GPU/compiler/runtime. No cross-runtime byte identity is claimed, and no golden is recorded. The query and key
tails are partial tiles; the ``lengths`` cases give each request its own Q and KV length (live keys around the key tile, a
Q tail inside the 128-row tile) over NaN padding. The ``split3`` case runs the D192/V128 template under ``SPLIT_KV=3``
(empty chunks included) and the shared combine.
"""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native Hopper")]

_HQ, _HKV, _SQ, _SKV = 16, 4, 300, 389
# Per case: head dims, kernel file, pinned knobs, and per-source-request (Q, KV) lengths for the ``lengths`` cases (live
# keys around the key tile); a reordered batch carries each request's own pair.
_GEOMETRIES = {
    "d192x128": ((192, 128), "d192x128_f16_multi_q", {}, ((300, 97), (129, 95), (257, 96))),
    "d192x128_split3": ((192, 128), "d192x128_f16_multi_q", {"split_kv": 3}, ((300, 97), (129, 95), (257, 96))),
    "d192x192": ((192, 192), "d128_f16_multi_q", {"tile_m": 128}, ((300, 65), (129, 63), (257, 128))),
    "d256x256": ((256, 256), "d128_f16_multi_q", {"tile_m": 128}, ((300, 65), (129, 63), (257, 128))),
}


@pytest.mark.parametrize("case", list(_GEOMETRIES))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
@pytest.mark.parametrize("lengths", [False, True], ids=["full", "lengths"])
def test_sm90_wide_forward_determinism(case, dtype, causal, lengths):
    """Replays with concurrent work, batch reordering and insertion with changed neighbours, and a captured replay: raw
    bytes of O and Stats, plus an independent FP64 reference."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    (_DQK, _DV), folder, knobs, _LENGTHS = _GEOMETRIES[case]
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
        if lengths:
            for i, source in enumerate(order):
                q_len, kv_len = _LENGTHS[source]
                tensors["q"][i, :, q_len:] = torch.nan
                tensors["k"][i, :, kv_len:] = torch.nan
                tensors["v"][i, :, kv_len:] = torch.nan
            tensors["q_lens"] = torch.tensor([_LENGTHS[source][0] for source in order], dtype=torch.int32, device="cuda")
            tensors["kv_lens"] = torch.tensor([_LENGTHS[source][1] for source in order], dtype=torch.int32, device="cuda")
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
            seq_q_lens_present=lengths,
            seq_kv_lens_present=lengths,
            **knobs,
        )
        assert api.check_support() and api.flavor == (_DQK, _DV)
        api.compile()
        assert api._k_mod.__file__.replace("\\", "/").endswith(f"/sm90/{folder}/kernel.py")
        workspace = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda") if knobs.get("split_kv", 1) > 1 else None

        def run():
            tensors["o"].fill_(torch.nan)
            tensors["lse"].fill_(torch.nan)
            api.execute(
                tensors["q"],
                tensors["k"],
                tensors["v"],
                tensors["o"],
                tensors["lse"],
                seq_q_lens=tensors.get("q_lens"),
                seq_kv_lens=tensors.get("kv_lens"),
                workspace=workspace,
            )
            return {name: tensors[name] for name in ("o", "lse")}

        return run, tensors

    run, tensors = build([0, 1, 2])
    original = assert_replays(run, repeats=4)
    ratio = _HQ // _HKV
    for i in range(3):
        q_len, kv_len = _LENGTHS[i] if lengths else (_SQ, _SKV)
        q, k, v = tensors["q"][i, :, :q_len].double(), tensors["k"][i, :, :kv_len].double(), tensors["v"][i, :, :kv_len].double()
        scores = (q @ k.repeat_interleave(ratio, 0).transpose(-1, -2)) * _DQK**-0.5
        if causal:
            scores.masked_fill_(torch.arange(kv_len, device="cuda")[None, :] > torch.arange(q_len, device="cuda")[:, None], -torch.inf)
        reference = scores.softmax(-1) @ v.repeat_interleave(ratio, 0)
        torch.testing.assert_close(original["o"][i, :, :q_len].double(), reference, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(original["lse"][i, :, :q_len].double(), scores.logsumexp(-1), atol=3e-4, rtol=3e-4)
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
