# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper MLA decode forward, paged and dense K/V. Compare O and Stats with fixed knobs across batches. Backward is unsupported."""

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


def _run_paged(dtype, *, h, page, sq, splits, mask):
    g, nodes, bufs, ws, storage, stats_storage = _case(dtype, h=h, page=page, sq=sq, splits=splits, mask=mask)
    g.execute({nodes[k]: v for k, v in bufs.items()}, ws)
    paging._check(bufs, page, mask=mask)
    assert (storage[..., 512:] == 123).all() and (stats_storage[..., 1::2] == 777).all()


def _run_dense(dtype, *, h, sq, mask, b=3, s_kv=301):
    """Dense (non-paged) K/V with per-request KV lengths through the default plan, against an FP64 reference."""
    import math

    import cudnn

    torch.manual_seed(577)
    q = torch.randn(b, sq, h, 576, device="cuda", dtype=dtype).transpose(1, 2) * 0.3
    k = torch.randn(b, 1, s_kv, 576, device="cuda", dtype=dtype) * 0.3
    v = torch.randn(b, 1, s_kv, 512, device="cuda", dtype=dtype) * 0.3
    kl = torch.tensor([s_kv, 1, 70][:b], device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    ql = torch.full((b, 1, 1, 1), sq, device="cuda", dtype=torch.int32)
    o = torch.full((b, h, sq, 512), 123.0, device="cuda", dtype=dtype)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    ports = {n: g.tensor_like(t, name=n) for n, t in dict(q=q, k=k, v=v, ql=ql, kl=kl).items()}
    extra = dict(diagonal_band_right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT) if mask == "br" else {}
    out, _ = g.sdpa(
        q=ports["q"],
        k=ports["k"],
        v=ports["v"],
        attn_scale=576**-0.5,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=ports["ql"],
        seq_len_kv=ports["kl"],
        **extra,
    )
    out.set_output(True).set_dim(o.shape).set_stride(o.stride())
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    g.build_plans()
    assert g.get_engine_and_knobs_at_index(g._plan_index)[0] == 20540
    ws = torch.empty(g.get_workspace_size() + 16, device="cuda", dtype=torch.uint8)
    g.execute({**{ports[n]: t for n, t in dict(q=q, k=k, v=v, ql=ql, kl=kl).items()}, out: o}, ws)
    for row, length in enumerate(kl.flatten().tolist()):
        scores = q[row].double() @ k[row].double()[..., :length, :].transpose(-1, -2) / math.sqrt(576)
        if mask == "br":
            scores = scores.masked_fill(torch.arange(length, device="cuda")[None, :] > torch.arange(sq, device="cuda")[:, None] + length - sq, float("-inf"))
        expected = torch.softmax(scores, -1).nan_to_num() @ v[row].double()[..., :length, :]
        torch.testing.assert_close(o[row].double(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("layout", ["paged", "dense"])
def test_head_groups_pages_and_dense_kv(layout):
    """Head groups that partially pack the 64-row tile (G 12: three tiles per KV head), 32-row pages and dense K/V."""
    if layout == "paged":
        _run_paged(torch.bfloat16, h=12, page=32, sq=2, splits=3, mask="br")
    else:
        _run_dense(torch.bfloat16, h=48, sq=4, mask="br")


@pytest.mark.L1
@pytest.mark.parametrize("sq,splits,mask", [(1, 3, "none"), (4, 1, "br"), (8, 3, "br")])
@pytest.mark.parametrize("page", [16, 32, 64, 128])
@pytest.mark.parametrize("h", [1, 6, 8, 12, 20, 24, 48, 64, 96, 128, 160])
def test_paged_head_page_sweep(h, page, sq, splits, mask):
    _run_paged(torch.bfloat16, h=h, page=page, sq=sq, splits=splits, mask=mask)


@pytest.mark.L1
@pytest.mark.parametrize("h,sq,splits,mask", [(8, 1, 3, "none"), (64, 8, 1, "br"), (128, 4, 3, "br"), (12, 2, 1, "br"), (96, 1, 3, "none")])
def test_graph_recipe_widths_fp16(h, sq, splits, mask):
    _run_paged(torch.float16, h=h, page=64, sq=sq, splits=splits, mask=mask)


@pytest.mark.L1
@pytest.mark.parametrize("sq,mask", [(1, "none"), (1, "br"), (3, "br"), (8, "br")])
@pytest.mark.parametrize("h", [1, 3, 12, 24, 48, 96, 128, 160])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dense_kv_sweep(dtype, h, sq, mask):
    _run_dense(dtype, h=h, sq=sq, mask=mask)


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


def _strided_copy(t, fill=None):
    out = torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype)
    return out.copy_(t if fill is None else fill(t))


@pytest.mark.L0
@pytest.mark.parametrize("dtype,splits", [(torch.float16, 1), (torch.bfloat16, 3)])
def test_latent_cache_v_aliasing_k_and_fallback(dtype, splits):
    """V as K's first 512 columns under K's page table, then rebound to storage that does not alias K. Each binding
    matches the reference, so a call whose V or V table differs from K's never reads V from K. A copy of K's pool
    runs the separate-V tile on the same values: it, and a replay of the aliased binding, match bitwise."""
    _, _, bufs, _, _, _ = _case(dtype, splits=splits)
    bufs["v"], bufs["vt"] = bufs["k"][..., :512], bufs["kt"]
    g, nodes, ws = paging._build_graph(bufs, 64, "br", True, False, 64, 64, splits, 0, True)
    aliased = dict(bufs)
    separate_pool = _strided_copy(bufs["k"], lambda k: torch.randn_like(k) * 0.3)
    other_table = _strided_copy(bufs["kt"], lambda kt: torch.tensor([[4, 6, -1], [0, 7, -1]], device="cuda", dtype=kt.dtype).view_as(kt))
    bindings = {
        "aliased": aliased,
        "aliased replay": aliased,
        "copied pool": {**aliased, "v": _strided_copy(bufs["k"])[..., :512], "vt": _strided_copy(bufs["kt"])},
        "separate pool": {**aliased, "v": separate_pool[..., :512], "vt": _strided_copy(bufs["kt"])},
        "separate table": {**aliased, "vt": other_table},
    }
    outputs = {}
    for name, binding in bindings.items():
        binding["o"].fill_(torch.nan)
        binding["stats"].fill_(torch.nan)
        g.execute({nodes[k]: v for k, v in binding.items()}, ws)
        paging._check(binding, 64, mask="br")
        outputs[name] = binding["o"].clone()
    assert_bitwise(
        {"aliased replay": outputs["aliased replay"], "copied pool": outputs["copied pool"]},
        {n: outputs["aliased"] for n in ("aliased replay", "copied pool")},
        "V aliasing K",
    )
    order = [1, 0, 0]
    batch = {name: t if name in ("k", "v", "kt", "vt") else t[order] for name, t in aliased.items()}
    batch["kt"] = batch["vt"] = aliased["kt"][order]
    batch["v"] = batch["k"][..., :512]
    reordered, ports, scratch = paging._build_graph(batch, 64, "br", True, False, 64, 64, splits, 0, True)
    reordered.execute({ports[n]: t for n, t in batch.items()}, scratch)
    assert_bitwise({"o": batch["o"]}, {"o": outputs["aliased"][order]}, "batch order")
    assert not torch.equal(outputs["aliased"], outputs["separate pool"])
    assert not torch.equal(outputs["aliased"], outputs["separate table"])


@pytest.mark.L1
@pytest.mark.parametrize("changes", [dict(dims=(568, 512)), dict(dims=(576, 504)), dict(kh=2), dict(sq=9), dict(mask="br_swa"), dict(mask="band")])
def test_rejects_graph_outside_mla_domain(changes):
    with pytest.raises(NotImplementedError, match="D_QK|D576"):
        _case(torch.float16, **changes)


@pytest.mark.L0
@pytest.mark.parametrize("latent", [False, True], ids=["separate_v", "v_aliases_k"])
def test_probability_ring_refill(latent):
    from warm_stress import StressCase, assert_warm_stress

    _, _, source, _, _, _ = _case(torch.bfloat16, h=128, sq=8)
    order = [0, 1] * 16
    bufs = {name: t if name in ("k", "v") else t[order].contiguous() for name, t in source.items()}
    if latent:
        bufs["v"], bufs["vt"] = bufs["k"][..., :512], bufs["kt"]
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
        StressCase(
            f"SM90 paged MLA {'V aliasing K' if latent else 'separate V'}",
            launch,
            {"o": bufs["o"], "lse": bufs["stats"]},
            thread_blocks=512,
            refills_per_launch=1,
        ),
        warm=1000,
        poisoned=1000,
    )
