# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MSA forward replay and batch invariance through the public API.

The forward has no deterministic mode: it is deterministic always. A document's bytes must not depend on the other
documents in the pack, their order or their data. Documents are cut and packed with the reference module's
``split_documents`` / ``join_documents``, which keep the context-parallel fragments of a document together.
"""

import pytest
import torch

from cudnn.ops import msa
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from msa.msa_reference import (
    check_indexer_outputs,
    check_sparse_attention_outputs,
    check_top_k_outputs,
    generate_attention_inputs,
    generate_indexer_inputs,
    generate_top_k_inputs,
    indexer_forward_reference,
    join_documents,
    sparse_attention_forward_reference,
    split_documents,
    top_k_forward_reference,
)

SEED = 20261125

# A pack of documents below, at and above the 2048-key dense regime plus a context-parallel document whose three
# fragments share its keys and start off the 128-key block grid.
DOCS = [129, 2500, 1, 700]
CP_DOCS = [[6000, [[1, 130], [3000, 3001], [4500, 6000]]]]


class _Attention:
    name = "attention"
    per_token, per_key, outputs, head_major = ("q", "block_ids"), ("k", "v"), ("out", "lse"), ("block_ids",)

    @staticmethod
    def inputs(seed, **layout):
        return generate_attention_inputs(64, 4, "cuda", seed, pattern=layout.pop("pattern", "b0_local_hot"), **layout)

    @staticmethod
    def run(inp):
        result = msa.sparse_attention_forward(
            inp["q"],
            inp["k"],
            inp["v"],
            inp["block_ids"],
            inp["cu_seqlens_q"],
            inp["cu_seqlens_k"],
            fragment_indices=inp["fragment_indices"],
            softmax_scale=inp["softmax_scale"],
        )
        return snapshot({"out": result["out"], "lse": result["lse"]})

    @staticmethod
    def check_reference(inp, actual):
        o, lse = sparse_attention_forward_reference(
            inp["q"], inp["k"], inp["v"], inp["block_ids"], inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"], inp["softmax_scale"]
        )
        verdict = check_sparse_attention_outputs({"o": o, "lse": lse}, {"o": actual["out"], "lse": actual["lse"]})
        assert all(v["passed"] for v in verdict.values()), verdict


class _Indexer:
    name = "indexer"
    per_token, per_key, outputs, head_major = ("qi",), ("ki",), ("block_ids", "lse"), ("block_ids",)

    @staticmethod
    def inputs(seed, **layout):
        layout.pop("pattern", None)
        return generate_indexer_inputs(4, "cuda", seed, **layout)

    @staticmethod
    def run(inp):
        result = msa.indexer_forward(
            inp["qi"],
            inp["ki"],
            inp["cu_seqlens_q"],
            inp["cu_seqlens_k"],
            max_seqlen_k=inp["max_seqlen_k"],
            fragment_indices=inp["fragment_indices"],
            softmax_scale=inp["softmax_scale"],
        )
        return snapshot({"block_ids": result["block_ids"], "lse": result["lse"]})

    @staticmethod
    def check_reference(inp, actual):
        block_ids, lse = indexer_forward_reference(
            inp["qi"], inp["ki"], inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"], inp["softmax_scale"]
        )
        verdict = check_indexer_outputs({"block_ids": block_ids, "indexer_lse": lse}, {"block_ids": actual["block_ids"], "indexer_lse": actual["lse"]})
        assert all(v["passed"] for v in verdict.values()), verdict


class _TopK:
    name = "top_k"
    per_token, per_key, outputs, head_major = ("block_scores",), (), ("block_ids",), ("block_scores", "block_ids")
    # Every call gets the same score width, so documents of different lengths pack into one [H, Tq, N] tensor.
    columns = 160

    @staticmethod
    def inputs(seed, **layout):
        layout.pop("pattern", None)
        inp = generate_top_k_inputs(4, "cuda", seed, **layout)
        inp["block_scores"] = torch.nn.functional.pad(inp["block_scores"], (0, _TopK.columns - inp["block_scores"].shape[2]))
        return inp

    @staticmethod
    def run(inp):
        result = msa.top_k_forward(
            inp["block_scores"],
            inp["cu_seqlens_q"],
            inp["cu_seqlens_k"],
            max_seqlen_k=inp["max_seqlen_k"],
            fragment_indices=inp["fragment_indices"],
        )
        return snapshot({"block_ids": result["block_ids"]})

    @staticmethod
    def check_reference(inp, actual):
        expected = top_k_forward_reference(inp["block_scores"], inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"])
        verdict = check_top_k_outputs({"block_ids": expected}, actual)
        assert verdict["block_ids"]["passed"], verdict


OPS = [pytest.param(_Attention, id="attention-fprop"), pytest.param(_Indexer, id="indexer-fprop"), pytest.param(_TopK, id="top_k-fprop")]


def _documents(op, inp):
    """Per-document inputs of one packed call."""
    return split_documents(inp, {}, op.per_token, op.per_key, (), head_major=op.head_major)


def _pack(op, documents, shared):
    return join_documents([d["inputs"] for d in documents], shared, op.per_token, op.per_key, head_major=op.head_major)


def _split_outputs(op, packed, outputs):
    return [s["outputs"] for s in split_documents(packed, outputs, op.per_token, op.per_key, op.outputs, head_major=op.head_major)]


def _tensors(inp):
    return {name: value for name, value in inp.items() if isinstance(value, torch.Tensor)}


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("layout", [dict(docs=DOCS), dict(cp_docs=CP_DOCS)], ids=["docs", "cp-fragments"])
def test_replay(op, layout):
    inp = op.inputs(SEED, **layout)
    before = snapshot(_tensors(inp), allowed_inf={})
    actual = assert_replays(lambda: op.run(inp))
    op.check_reference(inp, actual)
    assert_bitwise(_tensors(inp), before, "inputs changed")


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS)
def test_batch_invariance(op):
    """Each document keeps its bytes alone, reordered, duplicated and packed with the CP document."""
    inp = op.inputs(SEED, docs=DOCS)
    cp = op.inputs(SEED + 1, cp_docs=CP_DOCS)
    documents = _documents(op, inp) + _documents(op, cp)
    full = _pack(op, documents, inp)
    expected = _split_outputs(op, full, op.run(full))
    for order in ((0,), (4,), (1, 0), (4, 3, 2, 1, 0), (2, 4, 2), (0, 0)):
        packed = _pack(op, [documents[i] for i in order], inp)
        actual = _split_outputs(op, packed, op.run(packed))
        for position, index in enumerate(order):
            assert_bitwise(actual[position], expected[index], f"batch {order}, document {index}")


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS)
def test_neighbor_isolation(op):
    """A document's bytes do not depend on its neighbours' data."""
    documents = _documents(op, op.inputs(SEED, docs=DOCS))
    neighbors = _documents(op, op.inputs(SEED + 7, docs=DOCS))
    shared = op.inputs(SEED, docs=DOCS)
    packed = _pack(op, documents, shared)
    expected = _split_outputs(op, packed, op.run(packed))[1]
    changed = [neighbors[0], documents[1], neighbors[2], neighbors[3]]
    for selected, position in ((changed, 1), (list(reversed(changed)), 2)):
        packed = _pack(op, selected, shared)
        assert_bitwise(_split_outputs(op, packed, op.run(packed))[position], expected, "changed neighbour data, fixed target")


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS)
def test_dead_rows_and_empty_segments(op):
    layout = dict(docs=[0, 3000, 0, 500, 0])
    if op is _Attention:
        layout.update(pattern="b0_local_hot", pad_anywhere=True, dead_row_ratio=0.05)
    inp = op.inputs(SEED, **layout)
    actual = assert_replays(lambda: op.run(inp))
    op.check_reference(inp, actual)


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS)
def test_long_pack_batch_invariance(op):
    """Enough work to cross scheduling boundaries: every document keeps the bytes of its standalone call."""
    inp = op.inputs(SEED, docs=[16384, 4096, 4096, 4096, 640])
    expected = _split_outputs(op, inp, assert_replays(lambda: op.run(inp), repeats=4))
    for index, document in enumerate(_documents(op, inp)):
        alone = _pack(op, [document], inp)
        assert_bitwise(op.run(alone), expected[index], f"document {index} alone")


@pytest.mark.L0
@pytest.mark.parametrize("op", OPS)
def test_golden(op):
    inp = op.inputs(SEED, docs=[300, 129])
    actual = assert_replays(lambda: op.run(inp), repeats=3)
    op.check_reference(inp, actual)
    tensors = _tensors(inp)
    if "softmax_scale" in inp:
        tensors["softmax_scale"] = torch.tensor(inp["softmax_scale"], dtype=torch.float64)
    assert_golden(f"msa-{op.name}-fprop", tensors, actual)


@pytest.mark.L0
def test_attention_warm_stress():
    """K/V stages of the two-stage ring are refilled about 30 times per CTA (Rule 11)."""
    from warm_stress import StressCase, assert_warm_stress

    inp = _Attention.inputs(SEED, docs=[4096], pattern="b0_local_hot")
    out = torch.empty_like(inp["q"])
    lse = torch.empty(inp["q"].shape[:2], dtype=torch.float32, device="cuda")

    def launch():
        msa.sparse_attention_forward(
            inp["q"],
            inp["k"],
            inp["v"],
            inp["block_ids"],
            inp["cu_seqlens_q"],
            inp["cu_seqlens_k"],
            fragment_indices=inp["fragment_indices"],
            softmax_scale=inp["softmax_scale"],
            out=out,
            lse_out=lse,
        )

    assert_warm_stress(
        StressCase("MSA attention forward, 4k tokens", launch, {"out": out, "lse": lse}, thread_blocks=4 * (4096 // 8 + 1), refills_per_launch=30)
    )


@pytest.mark.L0
def test_indexer_warm_stress():
    """The three-stage key ring of the scoring kernel is refilled up to about 60 times per work item (Rule 11); 16k
    tokens give more than three work items per SM, the control's geometry."""
    from warm_stress import StressCase, assert_warm_stress

    inp = _Indexer.inputs(SEED, docs=[16384])
    tokens, heads, _ = inp["qi"].shape
    block_ids = torch.empty((heads, tokens, 16), dtype=torch.int32, device="cuda")
    lse = torch.empty((tokens, heads), dtype=torch.float32, device="cuda")

    def launch():
        msa.indexer_forward(
            inp["qi"],
            inp["ki"],
            inp["cu_seqlens_q"],
            inp["cu_seqlens_k"],
            max_seqlen_k=inp["max_seqlen_k"],
            fragment_indices=inp["fragment_indices"],
            softmax_scale=inp["softmax_scale"],
            block_ids_out=block_ids,
            lse_out=lse,
        )

    assert_warm_stress(
        StressCase(
            "MSA indexer forward, 16k tokens", launch, {"block_ids": block_ids, "lse": lse}, thread_blocks=tokens * heads // 128 + 1, refills_per_launch=60
        )
    )
