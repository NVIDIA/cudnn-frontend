# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paged Hopper MLA forward. Compare O and Stats with fixed knobs across batches. Backward is unsupported."""

import pytest
import torch

import test_sdpa_fwd_paged_sm120 as paging
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl, sm90_half_owner

pytestmark = [requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires Hopper")]


@pytest.fixture(autouse=True)
def hopper(monkeypatch):
    monkeypatch.setattr(paging, "sm120_half_owner", lambda d, dv, tile_m=None: sm90_half_owner(d, dv, paged=True))
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


def _case(dtype, *, kh=1, page=64, dims=(576, 512), h=16, sq=4, splits=1, mask="br", explicit_plan=True):
    return paging._case(
        dtype, kh, page, True, False, dims=dims, h=h, sq=sq, mask=mask, split_kv=splits, packed=True, explicit_plan=explicit_plan, independent_tables=True
    )


@pytest.mark.L0
@pytest.mark.parametrize("dtype,splits", [(torch.float16, 1), (torch.bfloat16, 3)])
def test_graph_reference_replay_and_batch_invariance(dtype, splits):
    graph, nodes, source, ws, _, _ = _case(dtype, splits=splits, explicit_plan=False)
    inputs = {name: t for name, t in source.items() if name not in ("o", "stats")}
    before = {name: t.clone() for name, t in inputs.items()}
    variant = {nodes[k]: v for k, v in source.items()}

    def run():
        for name in ("o", "stats"):
            source[name].fill_(torch.nan)
        graph.execute(variant, ws)
        return {"o": source["o"], "lse": source["stats"]}

    expected = assert_replays(run)
    paging._check(source, 64, mask="br")
    owner, knobs = graph.get_engine_and_knobs_at_index(len(graph.plans) - 1)
    assert owner == 20540
    for order in ([0], [1, 0, 0], [0] * 129 + [1]):
        batch = {name: t if name in ("k", "v") else t[order] for name, t in source.items()}
        g, ports, scratch = paging._build_graph(batch, 64, "br", True, False, 64, 64, splits, 0, True)
        g.create_execution_plan(owner, knobs)
        g.select_plan(1)
        g.check_support()
        g.build_plans()
        bindings = {ports[name]: tensor for name, tensor in batch.items()}
        g.execute(bindings, scratch)
        for row, sequence in enumerate(order):
            assert_bitwise({"o": batch["o"][row], "lse": batch["stats"][row]}, {n: t[sequence] for n, t in expected.items()}, "batch member")
        if len(order) == 3:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                g.execute(bindings, scratch)
            batch["ql"][0] = 1
            batch["kl"][0] = 1
            batch["q"][0].zero_()
            batch["o"].fill_(torch.nan)
            batch["stats"].fill_(torch.nan)
            capture.replay()
            paging._check(batch, 64, mask="br")
            assert_bitwise(snapshot({"o": batch["o"][1], "lse": batch["stats"][1]}), {n: t[0] for n, t in expected.items()}, "changed neighbor")
            capture.reset()
    assert_bitwise(inputs, before, "input mutation")


@pytest.mark.L0
@pytest.mark.parametrize("dtype,splits", [(torch.float16, 1), (torch.bfloat16, 3)])
def test_paged_mla_golden(dtype, splits):
    g, nodes, bufs, ws, _, _ = _case(dtype, splits=splits)
    g.execute({nodes[k]: v for k, v in bufs.items()}, ws)
    paging._check(bufs, 64, mask="br")
    inputs = {k: v for k, v in bufs.items() if k not in ("o", "stats")}
    assert_golden(f"sdpa-sm90-paged-mla-{dtype}-split{splits}", inputs, {"o": bufs["o"], "lse": bufs["stats"]})


@pytest.mark.L1
@pytest.mark.parametrize("h,sq,splits,mask", [(8, 1, 3, "none"), (64, 8, 1, "br"), (128, 4, 3, "br")])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_graph_recipe_widths(dtype, h, sq, splits, mask):
    g, nodes, bufs, ws, storage, stats_storage = _case(dtype, h=h, sq=sq, splits=splits, mask=mask)
    g.execute({nodes[k]: v for k, v in bufs.items()}, ws)
    paging._check(bufs, 64, mask=mask)
    assert (storage[..., 512:] == 123).all() and (stats_storage[..., 1::2] == 777).all()


@pytest.mark.L1
def test_split_partials_past_int32_elements(splits=2):
    """The smallest batch whose split partials pass 2**31 elements matches the two-row batch bitwise, its last row included."""
    graph, nodes, source, ws, _, _ = _case(torch.bfloat16, h=128, sq=4, splits=splits)
    graph.execute({nodes[k]: v for k, v in source.items()}, ws)
    paging._check(source, 64, mask="br")
    expected = {"o": source["o"].clone(), "lse": source["stats"].clone()}
    _, h, sq, d_v = source["o"].shape
    # Row 0 has live KV in both splits; the last row's second split starts past the line.
    order = [row % 2 for row in range(2**31 // (splits * h * sq * d_v) + 1)]
    batch = {name: t if name in ("k", "v") else t[order] for name, t in source.items()}
    batch["o"].fill_(torch.nan)
    batch["stats"].fill_(torch.nan)
    g, ports, scratch = paging._build_graph(batch, 64, "br", True, False, 64, 64, splits, 0, True)
    g.execute({ports[name]: tensor for name, tensor in batch.items()}, scratch)
    assert_bitwise({"o": batch["o"], "lse": batch["stats"]}, {n: t[order] for n, t in expected.items()}, "rows past 2**31 partial elements")


@pytest.mark.L1
@pytest.mark.parametrize(
    "changes", [dict(dims=(568, 512)), dict(dims=(576, 504)), dict(kh=2), dict(page=32), dict(h=32), dict(sq=9), dict(mask="br_swa"), dict(mask="band")]
)
def test_rejects_graph_outside_mla_domain(changes):
    with pytest.raises(NotImplementedError, match="D_QK|D576"):
        _case(torch.float16, **changes)


@pytest.mark.L0
def test_probability_ring_refill():
    from warm_stress import StressCase, assert_warm_stress

    _, _, source, _, _, _ = _case(torch.bfloat16, h=128, sq=8)
    order = [0, 1] * 16
    bufs = {name: t if name in ("k", "v") else t[order].contiguous() for name, t in source.items()}
    g, nodes, ws = paging._build_graph(bufs, 64, "br", True, False, 64, 64, 1, 0, True)
    for table in ("kt", "vt"):
        bufs[table].copy_(torch.tensor([1, 2, 3], device="cuda").view(1, 1, 3, 1))
    bufs["kl"].fill_(191)
    variant = {nodes[k]: v for k, v in bufs.items()}

    def launch():
        g.execute(variant, ws)

    launch()
    paging._check({n: t if n in ("k", "v") else t[:2] for n, t in bufs.items()}, 64, mask="br")
    assert_warm_stress(
        StressCase("SM90 paged MLA", launch, {"o": bufs["o"], "lse": bufs["stats"]}, thread_blocks=512, refills_per_launch=1), warm=1000, poisoned=1000
    )
