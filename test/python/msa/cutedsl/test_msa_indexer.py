# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerics and execution contract of ``cudnn.ops.msa.indexer_forward`` against the fp32 reference."""

import pytest
import torch

from cudnn.ops import msa
from msa.msa_reference import MINIMAX_CP16_LAYOUTS, check_indexer_outputs, generate_indexer_inputs, same_bytes

SEED = 1234


def _inputs(num_index_heads, seed=SEED, **layout):
    return generate_indexer_inputs(num_index_heads, "cuda", seed, **layout)


def _forward(inp, **overrides):
    args = dict(
        qi=inp["qi"],
        ki=inp["ki"],
        cu_seqlens_q=inp["cu_seqlens_q"],
        cu_seqlens_k=inp["cu_seqlens_k"],
        max_seqlen_k=inp["max_seqlen_k"],
        fragment_indices=inp["fragment_indices"],
        softmax_scale=inp["softmax_scale"],
    )
    args.update(overrides)
    return msa.indexer_forward(**args)


def _assert_matches_reference(inp, result):
    shape = (inp["qi"].shape[1], inp["qi"].shape[0], 16)
    assert result["block_ids"].dtype == torch.int32 and result["block_ids"].shape == shape
    assert result["lse"].dtype == torch.float32 and result["lse"].shape == inp["qi"].shape[:2]
    verdict = check_indexer_outputs(inp, result)
    assert all(v["passed"] for v in verdict.values()), verdict


# N(0, 0.2) operands as in the MiniMax tests, and N(0, 1) as in the vLLM tests (``std1_*``).
L0_CASES = {
    "single_4k": (4, dict(docs=[4096])),
    "empty_pack": (4, dict(docs=[0])),
    "tiny_docs": (4, dict(docs=[1, 17, 127, 128, 129, 255, 300, 2047])),
    "dense_regime": (4, dict(docs=[2048, 1000, 1])),
    "empty_segments": (4, dict(docs=[0, 3000, 0, 500, 0])),
    "cp_unaligned_fragments": (4, dict(cp_docs=[[10000, [[1, 130], [3000, 3001], [5000, 7777]]], [600, [[0, 0], [0, 600]]]])),
    "index_heads_1": (1, dict(docs=[3000, 6000])),
    "index_heads_2": (2, dict(docs=[3000, 6000])),
    "index_heads_8": (8, dict(docs=[3000, 6000])),
    "index_heads_16": (16, dict(docs=[3000, 6000])),
    "std1_single_4k": (4, dict(docs=[4096], std=1.0)),
}

L1_CASES = {
    **{f"single_{n // 1024}k_std{std}": (4, dict(docs=[n], std=std)) for n in (8192, 32768) for std in (0.2, 1.0)},
    "cp_deep_fragments": (4, dict(cp_docs=[[36864, [[1024, 2048], [24576, 25600], [35840, 36864]]]])),
    "many_short_docs": (4, dict(docs=[300] * 40 + [5000])),
    **{f"minimax_cp16_{name}": (4, dict(cp_docs=cp_docs)) for name, cp_docs in MINIMAX_CP16_LAYOUTS.items()},
}


@pytest.mark.L0
@pytest.mark.parametrize("case", list(L0_CASES))
def test_indexer_matches_reference(case):
    num_index_heads, layout = L0_CASES[case]
    inp = _inputs(num_index_heads, **layout)
    _assert_matches_reference(inp, _forward(inp))


@pytest.mark.L1
@pytest.mark.parametrize("case", list(L1_CASES))
def test_indexer_matches_reference_sweep(case):
    num_index_heads, layout = L1_CASES[case]
    inp = _inputs(num_index_heads, **layout)
    _assert_matches_reference(inp, _forward(inp))


@pytest.mark.L0
def test_capture_is_sync_free_and_replays_changed_inputs():
    inp = _inputs(4, docs=[2600, 700])
    static = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in inp.items()}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _forward(static)  # compile and warm up outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured = _forward(static)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        changed = _inputs(4, seed=SEED + 1, docs=[2600, 700])
        for name, value in changed.items():
            if isinstance(value, torch.Tensor):
                static[name].copy_(value)
        graph.replay()
        eager = _forward(changed)
        assert same_bytes(captured["block_ids"], eager["block_ids"]) and same_bytes(captured["lse"], eager["lse"])
    finally:
        graph.reset()


@pytest.mark.L0
def test_max_seqlen_k_only_bounds_the_scratch():
    """``max_seqlen_k`` sizes the scratch; without it the bound is ``Tk`` and the outputs are the same bytes."""
    inp = _inputs(4, docs=[3000, 129, 2048])
    tight, default = _forward(inp), _forward(inp, max_seqlen_k=None)
    assert same_bytes(tight["block_ids"], default["block_ids"]) and same_bytes(tight["lse"], default["lse"])
