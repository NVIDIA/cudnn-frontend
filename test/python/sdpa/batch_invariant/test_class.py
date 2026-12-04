# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The batch-invariant attention class's rows across the graph forms it serves (SM100 / SM103 / SM107).

A row's O and Stats bits depend on its request's query, keys, values, position, window and head alone. Every graph form
below -- page sizes, HND pages, one or two page tables, ports at independent origins, ragged or dense K/V, the batch it
sits in, the capacity of the launch -- must store the reference form's bytes, which stay within tolerance of an FP64
reference. Rows without a key hold the graph API's empty-row values. The comparisons are raw bytes.
"""

from pathlib import Path

import pytest
import torch

from bi_graphs import Problem, assert_rows_equal, bits, dense, reference, requires_class, thd
from determinism_utils import assert_golden

pytestmark = [requires_class]

LENS = [(1100, 1100), (517, 517), (64, 64), (1, 1)]


def _base(D=128, Hq=8, Hkv=2, lens=LENS, seed=1):
    p = Problem(D, Hq, Hkv, lens, seed=seed)
    return p, thd(p).launch(p)


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_matches_fp64_reference(D):
    p, rows = _base(D)
    exact = reference(p)
    worst_o = max((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in rows.items())
    worst_lse = max((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in rows.items())
    assert worst_o < 2e-2 and worst_lse < 1e-4, (worst_o, worst_lse)


@pytest.mark.L0
@pytest.mark.parametrize("page", [1, 16, 128], ids=lambda x: f"page{x}")
def test_page_sizes_and_layouts(page):
    """Paged K/V at any page size, NHD or HND pages, one or two page tables, ragged and dense K/V: the same bytes."""
    p, ref = _base()
    assert_rows_equal(ref, thd(p, page=page).launch(p), f"paged {page}")
    assert_rows_equal(ref, thd(p, page=page, hnd=True, two_tables=False).launch(p), f"paged {page} HND, one table")
    assert_rows_equal(ref, dense(p, page=page).launch(p), f"dense Q, paged {page}")


@pytest.mark.L1
@pytest.mark.parametrize("page", [2, 4, 8, 32, 64], ids=lambda x: f"page{x}")
def test_more_page_sizes(page):
    p, ref = _base()
    assert_rows_equal(ref, thd(p, page=page, hnd=page % 2 == 0).launch(p), f"paged {page}")


@pytest.mark.L0
def test_independent_origins_and_dense_ports():
    """THD ports at independent, noncompact origins (spare tokens before each sequence, a different count per port and
    int32 offsets) and dense BHSD ports store the compact rows, and no gap row is written."""
    p, ref = _base()
    run = thd(p, page=16, gaps=(3, 5, 7, 2), offsets_dtype=torch.int32)
    assert_rows_equal(ref, run.launch(p), "THD gaps")
    assert run.out["o"][run.gap_rows["o"]].isnan().all() and run.out["stats"][run.gap_rows["stats"]].isnan().all()
    assert_rows_equal(ref, thd(p, gaps=(2, 4, 0, 6)).launch(p), "ragged K/V gaps")
    assert_rows_equal(ref, dense(p).launch(p), "dense")


@pytest.mark.L0
def test_batch_composition():
    """Permuted, isolated and duplicated batches, and a chunked prefill (each chunk over the keys before it), store the
    rows of the full batch."""
    p, ref = _base()
    for order in ([3, 0, 2, 1], [1], [0, 0, 2]):
        q = Problem(p.D, p.Hq, p.Hkv, [p.lens[r] for r in order], seed=0)
        q.q, q.k, q.v = [p.q[r] for r in order], [p.k[r] for r in order], [p.v[r] for r in order]
        rows = thd(q, page=64).launch(q)
        assert_rows_equal({(i, t): ref[(r, t)] for i, r in enumerate(order) for t in range(p.lens[r][0])}, rows, f"batch {order}")
    # request 0 in chunks: tokens [lo, hi) over keys [0, hi)
    for lo, hi in ((0, 300), (300, 512), (512, 1099), (1099, 1100)):
        c = Problem(p.D, p.Hq, p.Hkv, [(hi - lo, hi)], seed=0)
        c.q, c.k, c.v = [p.q[0][lo:hi]], [p.k[0][:hi]], [p.v[0][:hi]]
        rows = dense(c, page=16).launch(c)
        assert_rows_equal({(0, t): ref[(0, lo + t)] for t in range(hi - lo)}, rows, f"chunk [{lo}, {hi})")


@pytest.mark.L0
def test_batch_past_one_planning_round():
    """The requests of the base batch inside a batch of more than a thousand Q tiles (the planner takes them in several
    rounds of its larger CTA) store the rows of the base batch, which the planner takes in one round."""
    p, ref = _base()
    fill = Problem(p.D, p.Hq, p.Hkv, [(2048, 2048)] * 8, seed=5)
    big = Problem(p.D, p.Hq, p.Hkv, p.lens + fill.lens, seed=0)
    big.q, big.k, big.v = p.q + fill.q, p.k + fill.k, p.v + fill.v
    rows = thd(big, page=64).launch(big)
    assert_rows_equal(ref, {key: rows[key] for key in ref}, "base requests among 1100+ Q tiles")


@pytest.mark.parametrize(
    "D",
    [pytest.param(128, marks=pytest.mark.L0), pytest.param(64, marks=pytest.mark.L1), pytest.param(256, marks=pytest.mark.L1)],
)
def test_decode_bodies_store_the_same_bits(D, monkeypatch):
    """A decode batch (one and two query tokens, at most eight rows per unit) stores the same bytes through the row body,
    the swap-AB body and its gather placement over small pages: the bodies are placements."""
    from cudnn.sdpa.batch_invariant import launch

    page = launch.GATHER_PAGE_MAX[D]
    p = Problem(D, 8, 2, [(1, 3000), (2, 700), (1, 1), (2, 513)], seed=7)
    rows = {}
    for body in (launch.BODY_ROW, launch.BODY_SWAPS, launch.BODY_GATHER):
        monkeypatch.setattr(launch, "body_of", lambda shape, body=body: body)
        rows[body] = dense(p, page=page, sinks=True).launch(p)
    assert_rows_equal(rows[launch.BODY_ROW], rows[launch.BODY_SWAPS], "swap-AB body")
    assert_rows_equal(rows[launch.BODY_ROW], rows[launch.BODY_GATHER], "gather placement")


@pytest.mark.L0
def test_stats_base_and_sinks():
    """Base-2 Stats are a placement of the same row (O unchanged); with sinks every member stays within the FP64 bound."""
    p, ref = _base()
    rows2 = thd(p, stats_log2=True).launch(p)
    for key, (o, st) in rows2.items():
        assert torch.equal(bits(o), bits(ref[key][0]))
        assert torch.allclose(st.double() * 0.6931471805599453, ref[key][1].double(), atol=1e-5)
    rows_s = thd(p, page=16, sinks=True, window=200).launch(p)
    exact = reference(p, sinks=True, window=200)
    assert max((o.double() - exact[k][0]).abs().max().item() for k, (o, _) in rows_s.items()) < 2e-2
    assert max((s.double() - exact[k][1]).abs().max().item() for k, (_, s) in rows_s.items()) < 1e-4


@pytest.mark.L0
@pytest.mark.parametrize("sinks", [False, True], ids=["no_sink", "sink"])
def test_rows_without_keys(sinks):
    """A request without keys (a padded decode slot) and the leading rows of a causal request with fewer keys than
    query tokens hold O = +0 and Stats = -inf, or the sink logit; the rows with keys store the trimmed request's bits."""
    D, Hq, Hkv = 128, 8, 2
    p = Problem(D, Hq, Hkv, [(5, 3), (4, 0), (600, 600)], seed=3)
    rows = dense(p, page=16, sinks=sinks).launch(p)
    empty_st = p.sinks if sinks else torch.full((Hq,), float("-inf"), device="cuda")
    for key, (o, st) in rows.items():
        r, i = key
        if (r == 0 and i < 2) or r == 1:
            assert torch.equal(bits(o), bits(torch.zeros_like(o))), key
            assert torch.equal(bits(st), bits(empty_st)), key
    trimmed = Problem(D, Hq, Hkv, [(3, 3)], seed=0)
    trimmed.q, trimmed.k, trimmed.v = [p.q[0][2:]], [p.k[0]], [p.v[0]]
    ref = thd(trimmed, page=16, sinks=sinks).launch(trimmed)
    assert_rows_equal({(0, i + 2): ref[(0, i)] for i in range(3)}, {(0, i): rows[(0, i)] for i in range(2, 5)}, "trimmed rows")


@pytest.mark.L0
def test_capacity_fusing_keeps_bits(monkeypatch):
    """A launch whose split plan does not fit its partials keeps every tile fused: the same bytes."""
    from cudnn.sdpa.batch_invariant import launch

    D, Hq, Hkv = 128, 8, 8
    p = Problem(D, Hq, Hkv, [(1, 40000), (1, 9000)], seed=4)
    ref = dense(p, page=64).launch(p)
    monkeypatch.setattr(launch, "PARTIALS_BYTES_MAX", 4096)
    assert_rows_equal(ref, dense(p, page=64).launch(p), "fused under a tiny partials budget")


@pytest.mark.L0
@pytest.mark.parametrize("D", [64, 128, 256])
def test_golden(D):
    p = Problem(D, 8, 2, [(70, 600), (1, 1300)], seed=21)
    run = thd(p, page=16, sinks=True)
    run.launch(p)
    assert_golden(
        f"batch_invariant_sdpa_fwd_bf16_d{D}",
        {"q": torch.cat(p.q), "k": torch.cat(p.k), "v": torch.cat(p.v), "sinks": p.sinks},
        {"o": run.out["o"], "stats": run.out["stats"]},
        baseline_dir=Path(__file__).with_name("goldens"),
    )
