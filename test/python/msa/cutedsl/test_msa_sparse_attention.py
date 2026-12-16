# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerics and execution contract of ``cudnn.ops.msa.sparse_attention_forward`` against the fp32 reference."""

import pytest
import torch

from cudnn.ops import msa
from msa.msa_reference import (
    MINIMAX_CP16_LAYOUTS,
    SELECTION_PATTERNS,
    attention_reference,
    check_sparse_attention_outputs,
    generate_attention_inputs,
    generate_indexer_inputs,
    same_bytes,
)

SEED = 1234
# N(0, 1) operands: the element-wise bound of the check is mostly absolute, and N(0, 0.2) operands give outputs of
# about 4e-3, which it would not check.
STD = 1.0


def _inputs(num_q_heads, num_kv_heads, seed=SEED, **layout):
    return generate_attention_inputs(num_q_heads, num_kv_heads, "cuda", seed, **{"std": STD, **layout})


def _forward(inp, **overrides):
    args = dict(
        q=inp["q"],
        k=inp["k"],
        v=inp["v"],
        block_ids=inp["block_ids"],
        cu_seqlens_q=inp["cu_seqlens_q"],
        cu_seqlens_k=inp["cu_seqlens_k"],
        fragment_indices=inp["fragment_indices"],
        softmax_scale=inp["softmax_scale"],
    )
    args.update(overrides)
    return msa.sparse_attention_forward(**args)


def _assert_matches_reference(inp, result):
    assert result["out"].dtype == inp["q"].dtype and result["out"].shape == inp["q"].shape
    assert result["lse"].dtype == torch.float32 and result["lse"].shape == inp["q"].shape[:2]
    verdict = check_sparse_attention_outputs(attention_reference(inp), {"o": result["out"], "lse": result["lse"]})
    assert all(v["passed"] for v in verdict.values()), verdict


# One case per selection pattern and per input property: short documents whose every visible block is selected, padding
# and dead rows, empty segments, queries before their keys, no keys at all, context-parallel fragments sharing keys with
# unaligned boundaries, and 1, 4 and 8 KV heads. L1 sweeps the patterns at 8k and 32k tokens.
L0_CASES = {
    "single_4k_recent": (64, 4, dict(docs=[4096], pattern="recent")),
    "empty_pack": (64, 4, dict(docs=[0])),
    "tiny_docs_b0p99_local_hot4": (64, 4, dict(docs=[1, 17, 127, 128, 129, 255, 300, 2047, 2200], pattern="b0p99_local_hot4")),
    "short_docs_random": (64, 4, dict(docs=[2048, 1000, 1], pattern="random")),
    "empty_segments_b0p99_local_spread": (64, 4, dict(docs=[0, 3000, 0, 500, 0], pattern="b0p99_local_spread")),
    "pad_anywhere_dead_rows_b0p99_local_recent": (64, 4, dict(docs=[5000, 3000], pattern="b0p99_local_recent", pad_anywhere=True, dead_row_ratio=0.05)),
    "cp_unaligned_fragments_evenly_spaced": (
        64,
        4,
        dict(cp_docs=[[10000, [[1, 130], [3000, 3001], [5000, 7777]]], [600, [[0, 0], [0, 600]]]], pattern="evenly_spaced"),
    ),
    "queries_before_keys_random": (64, 4, dict(cp_docs=[[2500, [[-300, 2500]]], [400, [[-500, 400]]]], pattern="random")),
    "no_keys": (64, 4, dict(cp_docs=[[0, [[-300, 0]]]])),
    "hkv_1_first": (16, 1, dict(docs=[3000, 6000], pattern="first")),
    "hkv_8_b0p99_local_spread": (128, 8, dict(docs=[3000, 6000], pattern="b0p99_local_spread")),
}

L1_CASES = {
    **{f"single_{n // 1024}k_{p}": (64, 4, dict(docs=[n], pattern=p)) for n in (8192, 32768) for p in SELECTION_PATTERNS},
    "single_16k_b0p99_local_hot4": (64, 4, dict(docs=[16384], pattern="b0p99_local_hot4")),
    "cp_mixed_pack_b0p99_local_spread": (
        64,
        4,
        dict(cp_docs=[[11772, [[6788, 7812], [10884, 11772]]], [2315, [[1291, 2315]]], [503, [[0, 503]]]], pattern="b0p99_local_spread"),
    ),
    "many_short_docs_random": (64, 4, dict(docs=[300] * 40 + [5000], pattern="random")),
    **{f"minimax_cp16_{name}": (64, 4, dict(cp_docs=cp_docs, pattern="recent")) for name, cp_docs in MINIMAX_CP16_LAYOUTS.items()},
    "minimax_cp16_case17_rank1_b0p99_local_spread": (64, 4, dict(cp_docs=MINIMAX_CP16_LAYOUTS["case17_rank1"], pattern="b0p99_local_spread")),
}


@pytest.mark.L0
@pytest.mark.parametrize("case", list(L0_CASES))
def test_forward_matches_reference(case):
    num_q_heads, num_kv_heads, layout = L0_CASES[case]
    inp = _inputs(num_q_heads, num_kv_heads, **layout)
    _assert_matches_reference(inp, _forward(inp))


@pytest.mark.L1
@pytest.mark.parametrize("case", list(L1_CASES))
def test_forward_matches_reference_sweep(case):
    num_q_heads, num_kv_heads, layout = L1_CASES[case]
    inp = _inputs(num_q_heads, num_kv_heads, **layout)
    _assert_matches_reference(inp, _forward(inp))


# Selections that neighbouring tokens barely share: the kernel moves most blocks from its query-outer walk to key-outer
# gather tiles and merges their partial results. The routing oracle confirms that each case diverts (or, for a
# non-positive scale, that it does not).
DIVERTED_CASES = {
    "random_12k": (64, 4, dict(docs=[12288], pattern="random"), True),
    "dead_rows_random": (64, 4, dict(docs=[11000, 3000], pattern="random", pad_anywhere=True, dead_row_ratio=0.05), True),
    "cp_late_fragments_random": (64, 4, dict(cp_docs=[[14000, [[0, 300], [6000, 6500], [10000, 14000]]], [700, [[0, 700]]]], pattern="random"), True),
    "hkv_1_random": (16, 1, dict(docs=[12288], pattern="random"), True),
    "hkv_8_random": (128, 8, dict(docs=[10000], pattern="random"), True),
    "negative_scale_random": (64, 4, dict(docs=[12288], pattern="random", scale=-0.05), False),
}


@pytest.mark.L0
@pytest.mark.parametrize("case", list(DIVERTED_CASES))
def test_diverted_blocks_match_reference(case):
    from msa.msa_routing_reference import plan_routing

    num_q_heads, num_kv_heads, layout, diverts = DIVERTED_CASES[case]
    layout = dict(layout)
    scale = layout.pop("scale", None)
    inp = _inputs(num_q_heads, num_kv_heads, **layout)
    if scale is not None:
        inp["softmax_scale"] = scale
    tiles = plan_routing(inp["block_ids"], inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"], inp["softmax_scale"]).tiles
    assert (len(tiles) > 0) == diverts, len(tiles)
    _assert_matches_reference(inp, _forward(inp))


@pytest.mark.L1
def test_many_chunks_match_reference(monkeypatch):
    """With one window per pool chunk, a document behind 4096 one-token segments is computed in chunks numbered past
    4096."""
    from cudnn.msa.frost.sm100.attention import kernel

    monkeypatch.setattr(kernel, "pool_windows", lambda kv_heads, windows: 1)
    inp = _inputs(16, 1, docs=[1] * 4096 + [12288], pattern="random")
    _assert_matches_reference(inp, _forward(inp))


@pytest.mark.L0
@pytest.mark.parametrize(
    "layout",
    [dict(docs=[2000, 2000, 2000]), dict(cp_docs=[[32768, [[32760, 32768]]]])],
    ids=["at_most_6144_keys", "fewer_than_9_queries"],
)
def test_packs_that_cannot_divert_allocate_no_pool(layout):
    """Such a pack allocates the schedule's scratch only (under 5 MB here), not the partial-result pool (about 18 MB
    per window with 4 KV heads)."""
    inp = _inputs(64, 4, pattern="random", **layout)
    outputs = dict(out=torch.empty_like(inp["q"]), lse_out=torch.empty(inp["q"].shape[:2], dtype=torch.float32, device="cuda"))
    _forward(inp, **outputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    _forward(inp, **outputs)
    assert torch.cuda.max_memory_allocated() - before < 16 << 20


@pytest.mark.L0
def test_default_fragment_indices_and_scale():
    """Without fragment_indices every segment reads its own keys; the default scale is 128 ** -0.5."""
    inp = _inputs(64, 4, docs=[700, 2500], pattern="b0p99_local_hot4")
    explicit = _forward(inp)
    default = _forward(inp, fragment_indices=None, softmax_scale=None)
    assert same_bytes(explicit["out"], default["out"]) and same_bytes(explicit["lse"], default["lse"])


@pytest.mark.L0
def test_per_head_strided_block_ids_bind_natively():
    """Each KV head's [Tq, 16] rows must be dense; the head stride is free (here: rows of a larger buffer)."""
    inp = _inputs(64, 4, docs=[3000, 1200], pattern="b0p99_local_spread")
    contiguous = _forward(inp)
    tokens = inp["block_ids"].shape[1]
    buffer = torch.full((4, tokens + 5, 16), -1, dtype=torch.int32, device="cuda")
    buffer[:, :tokens] = inp["block_ids"]
    strided = _forward(inp, block_ids=buffer[:, :tokens])
    assert same_bytes(contiguous["out"], strided["out"]) and same_bytes(contiguous["lse"], strided["lse"])


@pytest.mark.L0
def test_metadata_reuse_is_bitwise():
    inp = _inputs(64, 4, docs=[2500, 900], pattern="b0p99_local_hot4")
    first = _forward(inp)
    assert isinstance(first["metadata"], msa.SparseAttentionMetadata)
    again = _forward(inp, metadata=first["metadata"])
    assert same_bytes(first["out"], again["out"]) and same_bytes(first["lse"], again["lse"])


@pytest.mark.L0
def test_indexer_selection_feeds_sparse_attention():
    """With as many index heads as KV heads the selection is a valid sparse_attention_forward block_ids."""
    inp = generate_indexer_inputs(4, "cuda", SEED, docs=[3000, 900])
    block_ids = msa.indexer_forward(inp["qi"], inp["ki"], inp["cu_seqlens_q"], inp["cu_seqlens_k"])["block_ids"]
    tokens = inp["qi"].shape[0]
    q = torch.randn(tokens, 64, 128, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(tokens, 4, 128, dtype=torch.bfloat16, device="cuda")
    result = msa.sparse_attention_forward(
        q,
        kv,
        kv,
        block_ids,
        inp["cu_seqlens_q"],
        inp["cu_seqlens_k"],
    )
    assert torch.isfinite(result["out"].float()).all()
