# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``cudnn.ops.msa.top_k_forward`` selects exactly the reference blocks: scores are inputs, so there is no tolerance."""

import pytest
import torch

from cudnn.frost.buffers import cutedsl_requirement_error
from cudnn.ops import msa
from msa.msa_reference import build_layout, top_k_forward_reference

MSA_COMPUTE_CAPABILITIES = ((10, 0), (10, 3))


@pytest.fixture(autouse=True)
def _msa_gpu():
    if torch.cuda.get_device_capability() not in MSA_COMPUTE_CAPABILITIES:
        pytest.skip("MSA kernels target compute capability 10.0 and 10.3")
    if cutedsl_requirement_error("msa", floor=(4, 8, 0)):
        pytest.skip("MSA kernels need nvidia-cutlass-dsl >= 4.8.0")


def _case(heads, *, seed, levels=None, minus_inf=0.0, extra_blocks=0, **layout):
    """Scores over the blocks of the longest key range. ``levels`` quantizes them to force ties; ``minus_inf`` is the
    fraction of scores set to -inf, which stay selectable when a row has fewer finite candidates than slots."""
    cu_q, cu_k, frag, max_q, max_k = build_layout(**layout)
    tokens, blocks = int(cu_q[-1]), -(-max_k // 128) + extra_blocks
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn((heads, tokens, blocks), generator=gen, device="cuda")
    if levels:
        scores = torch.round(scores * levels) / levels
    if minus_inf:
        scores = scores.masked_fill(torch.rand(scores.shape, generator=gen, device="cuda") < minus_inf, float("-inf"))
    return dict(block_scores=scores, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, fragment_indices=frag, max_seqlen_q=max_q, max_seqlen_k=max_k)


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
    block_ids = msa.top_k_forward(**args)["block_ids"]
    assert block_ids.dtype == torch.int32 and block_ids.shape == expected.shape
    mismatched = (block_ids != expected).any(dim=2)
    assert not mismatched.any(), f"{int(mismatched.sum())} rows differ; first at {mismatched.nonzero()[0].tolist()}"


@pytest.mark.L0
def test_top_k_strided_heads():
    """Only the block dimension must be contiguous: a [Tq, H, N] score tensor binds through a permuted view."""
    args = _case(4, seed=5, docs=[3000, 700])
    token_major = args["block_scores"].permute(1, 0, 2).contiguous()
    expected = msa.top_k_forward(**args)["block_ids"]
    actual = msa.top_k_forward(**{**args, "block_scores": token_major.permute(1, 0, 2)})["block_ids"]
    assert torch.equal(actual, expected)


@pytest.mark.L0
def test_top_k_capture_and_replay():
    """Sync-free under capture; a replay on changed scores gives the eager bytes, and repeated calls give equal bytes."""
    args = _case(4, seed=11, docs=[3000, 700])
    static = {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in args.items()}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        msa.top_k_forward(**static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured = msa.top_k_forward(**static)["block_ids"]
            finally:
                torch.cuda.set_sync_debug_mode("default")
        changed = _case(4, seed=12, docs=[3000, 700])
        static["block_scores"].copy_(changed["block_scores"])
        graph.replay()
        eager = msa.top_k_forward(**changed)["block_ids"]
        assert torch.equal(captured, eager)
        assert torch.equal(msa.top_k_forward(**changed)["block_ids"], eager)
    finally:
        graph.reset()
