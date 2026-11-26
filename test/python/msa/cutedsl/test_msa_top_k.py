# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``cudnn.ops.msa.top_k_forward`` selects exactly the reference blocks: scores are inputs, so there is no tolerance."""

import pytest
import torch

from cudnn.ops import msa
from msa.msa_reference import generate_top_k_inputs, top_k_forward_reference


def _case(heads, *, seed, **options):
    return generate_top_k_inputs(heads, "cuda", seed, **options)


def _top_k(args, **overrides):
    """``top_k_forward`` on generated inputs; ``max_seqlen_k`` is passed only when an override names it."""
    segments = {name: args[name] for name in ("cu_seqlens_q", "cu_seqlens_k", "fragment_indices")}
    return msa.top_k_forward(args["block_scores"], **segments, **overrides)["block_ids"]


CASES = {
    "single_9k": (4, dict(docs=[9000])),
    "empty_pack": (4, dict(docs=[0])),
    "ties": (4, dict(docs=[5000, 2100], levels=2)),
    "minus_inf": (4, dict(docs=[5000, 300], minus_inf=0.7)),
    "fewer_blocks_than_slots": (4, dict(docs=[1, 127, 128, 129, 1900, 2048])),
    "empty_segments": (4, dict(docs=[0, 3000, 0])),
    "cp_unaligned_fragments": (4, dict(cp_docs=[[10000, [[1, 130], [3000, 3001], [5000, 7777]]], [600, [[0, 0], [0, 600]]]])),
    "spare_blocks": (2, dict(docs=[3000], extra_blocks=5)),
    "heads_1": (1, dict(docs=[4000])),
    "heads_16": (16, dict(docs=[4000])),
}


@pytest.mark.L0
@pytest.mark.parametrize("case", list(CASES))
def test_top_k_matches_reference(case):
    heads, options = CASES[case]
    args = _case(heads, seed=list(CASES).index(case), **options)
    expected = top_k_forward_reference(args["block_scores"], args["cu_seqlens_q"], args["cu_seqlens_k"], args["fragment_indices"])
    block_ids = _top_k(args, max_seqlen_k=args["max_seqlen_k"])
    assert block_ids.dtype == torch.int32 and block_ids.shape == expected.shape
    mismatched = (block_ids != expected).any(dim=2)
    assert not mismatched.any(), f"{int(mismatched.sum())} rows differ; first at {mismatched.nonzero()[0].tolist()}"


@pytest.mark.L0
def test_top_k_many_survivors():
    """Scores within one fp16 step that rise with the block id: every block passes the first bound, and each tightening
    of it drops only the lowest few, so the kernel's late rows (about 780 earlier blocks) tighten it hundreds of times."""
    args = _case(2, seed=13, cp_docs=[[100000, [[99000, 100000]]]])
    scores = args["block_scores"]
    blocks = torch.arange(scores.shape[2], device=scores.device, dtype=torch.float64)
    scores.copy_((1.0 + blocks * 2.5e-7).float().expand_as(scores))
    expected = top_k_forward_reference(scores, args["cu_seqlens_q"], args["cu_seqlens_k"], args["fragment_indices"])
    assert torch.equal(_top_k(args), expected)


@pytest.mark.L0
def test_top_k_strided_heads():
    """Only the block dimension must be contiguous: a [Tq, H, N] score tensor binds through a permuted view."""
    args = _case(4, seed=5, docs=[3000, 700])
    token_major = args["block_scores"].permute(1, 0, 2).contiguous()
    expected = _top_k(args)
    actual = _top_k({**args, "block_scores": token_major.permute(1, 0, 2)})
    assert torch.equal(actual, expected)


@pytest.mark.L0
def test_top_k_capture_and_replay():
    """Sync-free under capture; a replay on changed scores gives the eager bytes, and repeated calls give equal bytes."""
    args = _case(4, seed=11, docs=[3000, 700])
    static = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in args.items()}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _top_k(static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured = _top_k(static)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        changed = _case(4, seed=12, docs=[3000, 700])
        static["block_scores"].copy_(changed["block_scores"])
        graph.replay()
        eager = _top_k(changed)
        assert torch.equal(captured, eager)
        assert torch.equal(_top_k(changed), eager)
    finally:
        graph.reset()
