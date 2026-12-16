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
    attention_reference,
    check_indexer_outputs,
    check_sparse_attention_outputs,
    check_top_k_outputs,
    generate_attention_inputs,
    generate_indexer_inputs,
    generate_top_k_inputs,
    join_documents,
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
        return generate_attention_inputs(64, 4, "cuda", seed, pattern=layout.pop("pattern", "b0p99_local_hot4"), **layout)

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
        verdict = check_sparse_attention_outputs(attention_reference(inp), {"o": actual["out"], "lse": actual["lse"]})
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
            fragment_indices=inp["fragment_indices"],
            softmax_scale=inp["softmax_scale"],
        )
        return snapshot({"block_ids": result["block_ids"], "lse": result["lse"]})

    @staticmethod
    def check_reference(inp, actual):
        verdict = check_indexer_outputs(inp, actual)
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

# Selections that neighbouring tokens barely share: the attention moves most of these blocks from its query-outer walk
# to key-outer gather tiles and merges their partial results (from position 3072 on). Each such case asserts through
# the routing oracle that it diverts. Document 1 of DIVERTED_DOCS is the long one; the CP document's last fragment
# starts past position 3072.
DIVERTED = dict(pattern="random")
DIVERTED_DOCS = [700, 11000, 129, 3000]
DIVERTED_CP_DOCS = [[12000, [[1, 130], [6000, 6001], [9000, 12000]]]]
REGIMES = [pytest.param(param.values[0], {}, id=param.id) for param in OPS] + [pytest.param(_Attention, DIVERTED, id="attention-fprop-diverted")]


def _diverted_pairs(inp):
    from msa.msa_routing_reference import plan_routing

    return plan_routing(inp["block_ids"], inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"], inp["softmax_scale"]).pairs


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
@pytest.mark.parametrize("op, regime", REGIMES)
def test_batch_invariance(op, regime):
    """Each document keeps its bytes alone, reordered, duplicated and packed with the CP document."""
    inp = op.inputs(SEED, docs=DIVERTED_DOCS if regime else DOCS, **regime)
    cp = op.inputs(SEED + 1, cp_docs=DIVERTED_CP_DOCS if regime else CP_DOCS, **regime)
    if regime:
        assert _diverted_pairs(inp) > 0 and _diverted_pairs(cp) > 0
    documents = _documents(op, inp) + _documents(op, cp)
    full = _pack(op, documents, inp)
    expected = _split_outputs(op, full, op.run(full))
    # (1, 4) puts the long document's last windows and the CP document's late fragment in one pool chunk.
    for order in ((0,), (4,), (1, 0), (4, 3, 2, 1, 0), (2, 4, 2), (0, 0), (1, 4)):
        packed = _pack(op, [documents[i] for i in order], inp)
        actual = _split_outputs(op, packed, op.run(packed))
        for position, index in enumerate(order):
            assert_bitwise(actual[position], expected[index], f"batch {order}, document {index}")


@pytest.mark.L0
@pytest.mark.parametrize("op, regime", REGIMES)
def test_neighbor_isolation(op, regime):
    """A document's bytes do not depend on its neighbours' data."""
    docs = DIVERTED_DOCS if regime else DOCS
    shared = op.inputs(SEED, docs=docs, **regime)
    if regime:
        assert _diverted_pairs(shared) > 0
    documents = _documents(op, shared)
    neighbors = _documents(op, op.inputs(SEED + 7, docs=docs, **regime))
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
        layout.update(pattern="b0p99_local_hot4", pad_anywhere=True, dead_row_ratio=0.05)
    inp = op.inputs(SEED, **layout)
    actual = assert_replays(lambda: op.run(inp))
    op.check_reference(inp, actual)


@pytest.mark.L0
@pytest.mark.parametrize("op, regime", REGIMES)
def test_long_pack_batch_invariance(op, regime):
    """Enough work to cross scheduling boundaries: every document keeps the bytes of its standalone call."""
    inp = op.inputs(SEED, docs=[16384, 4096, 4096, 4096, 640], **regime)
    if regime:
        assert _diverted_pairs(inp) > 0
    expected = _split_outputs(op, inp, assert_replays(lambda: op.run(inp), repeats=4))
    for index, document in enumerate(_documents(op, inp)):
        alone = _pack(op, [document], inp)
        assert_bitwise(op.run(alone), expected[index], f"document {index} alone")


@pytest.mark.L0
@pytest.mark.parametrize("op, regime", REGIMES)
def test_golden(op, regime):
    inp = op.inputs(SEED, docs=[8192] if regime else [300, 129], **regime)
    if regime:
        assert _diverted_pairs(inp) > 0
    actual = assert_replays(lambda: op.run(inp), repeats=3)
    op.check_reference(inp, actual)
    tensors = _tensors(inp)
    if "softmax_scale" in inp:
        tensors["softmax_scale"] = torch.tensor(inp["softmax_scale"], dtype=torch.float64)
    assert_golden(f"msa-{op.name}-fprop" + ("-diverted" if regime else ""), tensors, actual)


@pytest.mark.L0
def test_attention_chunk_invariance(monkeypatch):
    """The partial results of diverted blocks go through one pool that serves the windows in chunks: the chunk size
    (here patched far below the memory budget's) does not change a byte."""
    from cudnn.msa.frost.sm100.attention import kernel

    inp = _Attention.inputs(SEED, docs=DIVERTED_DOCS, **DIVERTED)
    assert _diverted_pairs(inp) > 0
    expected = assert_replays(lambda: _Attention.run(inp))
    _Attention.check_reference(inp, expected)
    for windows in (1, 3, 16):
        monkeypatch.setattr(kernel, "pool_windows", lambda kv_heads, total, windows=windows: min(windows, total))
        assert_bitwise(_Attention.run(inp), expected, f"chunks of {windows} windows")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_attention_warm_stress():
    """K/V stages of the two-stage ring are refilled about 30 times per CTA (Rule 11)."""
    from warm_stress import StressCase, assert_warm_stress

    inp = _Attention.inputs(SEED, docs=[4096], pattern="b0p99_local_hot4")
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
        StressCase("MSA attention forward, 4k tokens", launch, {"out": out, "lse": lse}, thread_blocks=4 * (4096 // 128 + 1) * 16, refills_per_launch=30)
    )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_attention_gather_warm_stress():
    """The gather tiles' ring entries are refilled once the epilogue released them, a statistics buffer once the
    epilogue read it, the O buffer once the epilogue loaded it, and a combine stage once every warp of its half stored
    the outputs it computed from the stage (Rule 11): 24k tokens whose neighbours barely share blocks give each CTA
    hundreds of gather tiles and combine tokens per launch."""
    from warm_stress import StressCase, assert_warm_stress

    inp = _Attention.inputs(SEED, docs=[24576], **DIVERTED)
    sms = torch.cuda.get_device_properties(inp["q"].device).multi_processor_count
    tiles = _diverted_pairs(inp) // 8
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

    # The ring holds 32 entries and restarts with every chunk's gather; each further tile of a CTA refills one.
    from cudnn.msa.frost.sm100.attention import kernel

    windows = inp["q"].shape[0] // 128 + 1
    chunks = -(-windows // kernel.pool_windows(inp["k"].shape[1], windows))
    refills = tiles // sms - 32 * chunks
    assert refills > 100, refills
    assert_warm_stress(
        StressCase("MSA attention forward, gather tiles, 24k tokens", launch, {"out": out, "lse": lse}, thread_blocks=sms, refills_per_launch=refills)
    )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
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
