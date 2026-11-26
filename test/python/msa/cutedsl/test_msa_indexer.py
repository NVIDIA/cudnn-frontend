# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerics and execution contract of ``cudnn.ops.msa.indexer_forward`` against the fp32 reference."""

import pytest
import torch

from cudnn.ops import msa
from msa.msa_reference import check_indexer_outputs, generate_indexer_inputs, indexer_forward_reference, same_bytes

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


def _assert_ascending_then_padding(block_ids):
    """The documented order: selected ids ascending, then -1."""
    valid = block_ids >= 0
    assert not (valid[..., 1:] & ~valid[..., :-1]).any(), "a -1 precedes a selected id"
    increasing = block_ids[..., 1:] > block_ids[..., :-1]
    assert bool((increasing | ~valid[..., 1:]).all()), "selected ids are not strictly ascending"


def _assert_matches_reference(inp, result):
    block_ids, lse = indexer_forward_reference(inp["qi"], inp["ki"], inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"], inp["softmax_scale"])
    assert result["block_ids"].dtype == torch.int32 and result["block_ids"].shape == block_ids.shape
    assert result["lse"].dtype == torch.float32 and result["lse"].shape == lse.shape
    _assert_ascending_then_padding(result["block_ids"])
    verdict = check_indexer_outputs({"block_ids": block_ids, "indexer_lse": lse}, {"block_ids": result["block_ids"], "indexer_lse": result["lse"]})
    assert all(v["passed"] for v in verdict.values()), verdict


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
}

L1_CASES = {
    "single_8k": (4, dict(docs=[8192])),
    "single_32k": (4, dict(docs=[32768])),
    "cp_deep_fragments": (4, dict(cp_docs=[[36864, [[1024, 2048], [24576, 25600], [35840, 36864]]]])),
    "many_short_docs": (4, dict(docs=[300] * 40 + [5000])),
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
