# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Native Hopper page-pool loads, independent tables and captured rebinding."""

import pytest
import torch

import test_sdpa_fwd_paged_sm120 as paging
from frost_test_utils import _SM, requires_dsl, sm90_half_owner

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native SM90")]


@pytest.fixture(autouse=True)
def native(monkeypatch):
    monkeypatch.setattr(paging, "sm120_half_owner", lambda dq, dv, tile_m=None: sm90_half_owner(dq, dv, paged=True))
    with torch.cuda.stream(torch.cuda.Stream()):
        yield


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "page,dims,mask,packed,splits,sq,sched,heads",
    [
        (8, (128, 128), "none", False, 1, 67, 0, 4),
        (16, (192, 128), "br_swa", True, 3, 5, 1, 4),
        (32, (256, 256), "band", False, 1, 65, 2, 4),
        (64, (512, 512), "br_swa", True, 3, 1, 1, 4),
        (128, (120, 72), "none", False, 1, 67, 0, 4),
        (192, (248, 136), "band", True, 1, 67, 1, 4),
        (256, (384, 320), "none", False, 3, 67, 2, 4),
        (8, (64, 64), "br_swa", False, 1, 1, 0, 4),
        pytest.param(16, (64, 64), "br_swa", True, 3, 1, 0, 16, id="d64-g8-decode"),
    ],
)
def test_paged_replay(dtype, page, dims, mask, packed, splits, sq, sched, heads):
    _paged_replay(dtype, page, dims, mask, packed, splits, sq, sched, heads)


@pytest.mark.parametrize("dtype,kv_dtype", [(torch.bfloat16, torch.float8_e4m3fn), (torch.float16, torch.float8_e5m2)], ids=["bf16-e4m3", "fp16-e5m2"])
@pytest.mark.parametrize(
    "page,dims,mask,packed,splits,sq,sched,heads",
    [(8, (128, 128), "none", False, 1, 67, 0, 4), pytest.param(16, (64, 64), "br_swa", True, 3, 1, 0, 16, id="d64-g8-decode")],
)
def test_paged_replay_fp8_kv(dtype, kv_dtype, page, dims, mask, packed, splits, sq, sched, heads):
    """FP8 K/V under half Q/O on the three-warpgroup body, outside the batch-invariant class."""
    _paged_replay(dtype, page, dims, mask, packed, splits, sq, sched, heads, kv_dtype=kv_dtype)


def _paged_replay(dtype, page, dims, mask, packed, splits, sq, sched, heads, kv_dtype=None):
    g, nodes, bufs, ws, storage, stats_storage = paging._case(
        dtype,
        2,
        page,
        True,
        False,
        dims=dims,
        h=heads,
        mask=mask,
        sink=True,
        packed=packed,
        split_kv=splits,
        sq=sq,
        scheduler=sched,
        stats_log2=True,
        explicit_plan=True,
        independent_tables=True,
        kv_dtype=kv_dtype,
    )
    variant = {nodes[n]: t for n, t in bufs.items()}

    def execute():
        g.execute(variant, ws)

    execute()
    paging._check(bufs, page, mask=mask, stats_log2=True)
    # The native geometry cache must bind new storage, including each table's
    # independent pitches, without recompilation or a Python binder fallback.
    for name, tensor in tuple(bufs.items()):
        if name in ("o", "stats"):
            continue
        fresh = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)
        fresh.copy_(tensor)
        bufs[name] = fresh
        variant[nodes[name]] = fresh
    execute()
    paging._check(bufs, page, mask=mask, stats_log2=True)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.cuda.set_sync_debug_mode("error")
            try:
                execute()
            finally:
                torch.cuda.set_sync_debug_mode("default")
        bufs["kt"][0, 0, 0, 0] = 3
        bufs["vt"][0, 0, 0, 0] = 7
        bufs["kl"][0] = page - 1
        bufs["o"].fill_(float("nan"))
        bufs["stats"].fill_(float("nan"))
        graph.replay()
        paging._check(bufs, page, mask=mask, stats_log2=True)
        assert (storage[..., dims[1] :] == 123).all()
        assert (stats_storage[..., 1::2] == 777).all()
    finally:
        graph.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("dims", [(128, 128), (192, 128), (512, 512)])
def test_batch_replay_and_golden(dtype, dims):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    packed = dtype == torch.bfloat16
    paging.test_sm120_frost_paged_width_determinism(dtype, dims, packed, split_kv=3 if packed else 1, api_type=SdpaFwdDslSm90, arch="sm90")


@pytest.mark.parametrize(
    "dtype,kv_dtype,dims,packed,split",
    [
        (torch.bfloat16, torch.float8_e4m3fn, (128, 128), True, 3),
        (torch.float16, torch.float8_e5m2, (128, 128), False, 1),
        (torch.bfloat16, torch.float8_e4m3fn, (64, 64), False, 1),
    ],
)
def test_batch_replay_and_golden_fp8_kv(dtype, kv_dtype, dims, packed, split):
    """FP8 K/V outside the batch-invariant class: fixed-plan replay, batch-row bits, capture and golden."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    paging.test_sm120_frost_paged_width_determinism(dtype, dims, packed, split_kv=split, kv_dtype=kv_dtype, api_type=SdpaFwdDslSm90, arch="sm90")


def test_paged_admission_and_optional_stats():
    from dataclasses import replace
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs, _sm90_spec, mismatch
    from cudnn.sdpa.graph_analyzer import analyze

    graph, nodes, bufs, ws, _, _ = paging._case(torch.float16, 2, 16, False, True)
    graph.execute({nodes[name]: tensor for name, tensor in bufs.items()}, ws)
    facts, caps = analyze(graph), _sm90_spec().capabilities
    for page in (8, 16, 32, 64, 128, 192, 256):
        assert mismatch(caps, replace(facts, page_size=page), SdpaFwdKnobs(tile_m=64, tile_n=64)) is None
    # THD queries over the pools are admitted; this dense graph's per-batch Stats remain a THD decline of their own.
    assert "dense Q" not in (mismatch(caps, replace(facts, thd=True), SdpaFwdKnobs(tile_m=64, tile_n=64)) or "")
    assert "page_size" in mismatch(caps, replace(facts, page_size=24))
    options = dict(paged_page_size=16, paged_max_seq_len_kv=48, seq_kv_lens_present=True, seq_q_lens_present=True)

    def make(**changes):
        return SdpaFwdDslSm90(bufs["q"], bufs["k"], bufs["v"], bufs["o"], **(options | changes))

    for changes, kind, message in (
        ({"paged_page_size": 24}, NotImplementedError, "page size"),
        ({"seq_kv_lens_present": False}, NotImplementedError, "KV lengths"),
        ({"paged_max_seq_len_kv": None}, ValueError, "paged_max_seq_len_kv"),
    ):
        with pytest.raises(kind, match=message):
            make(**changes).check_support()
    api = make()
    api.check_support()
    api.compile()
    assert api.scratch_workspace_bytes() == 0
    tensors = {name + "_tensor": bufs[name] for name in ("q", "k", "v", "o")}
    metadata = dict(seq_q_lens=bufs["ql"].flatten(), seq_kv_lens=bufs["kl"].flatten())
    with pytest.raises(ValueError, match="both K and V page tables"):
        api.execute(**tensors, **metadata)
    bufs["o"].fill_(float("nan"))
    api.execute(**tensors, **metadata, block_table=bufs["kt"], block_table_v=bufs["vt"])
    # The graph's reference helper checks O independently; its saved Stats are
    # populated once by the graph, while the standalone call omits that output.
    paging._check(bufs, 16)


@pytest.mark.parametrize("right", [None, 512, 513])
def test_whole_group_pack_reads_the_declared_right_bound(right):
    """A declared right bound keeps the divisor pack in the adapter as it does in the planner, also past Q + KV, where the
    canonical band drops it."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90
    from cudnn.sdpa.fwd.config_sm90 import packs_whole_group

    b, hq, hk, sq, skv, d = 1, 12, 2, 1, 512, 256
    q = torch.zeros(b, hq, sq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(b, hk, skv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    o = torch.empty_like(q)
    api = SdpaFwdDslSm90(q, k, v, o, pack_gqa=True, is_causal=right is not None, window_size_right=right)
    api.check_support()
    assert api.params.pack_whole == packs_whole_group(hq // hk, sq, d, d, bool(right))


@pytest.mark.parametrize("dims", [(8, 8), (8, 512), (512, 8)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_standalone_page_head_boundaries(dims, dtype):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    d, dv = dims
    b, h, hk, sq, page = 2, 4, 2, 5, 8
    rng = torch.Generator().manual_seed(9016)
    bufs = {}
    for name, shape in (("q", (b, h, sq, d)), ("k", (7, hk, page, d)), ("v", (7, hk, page, dv))):
        bufs[name] = (torch.randn(shape, generator=rng) * 0.2).to(dtype).cuda()
    bufs.update(
        o=torch.empty((b, h, sq, dv), dtype=dtype, device="cuda"),
        stats=torch.empty((b, h, sq), device="cuda"),
        kt=torch.tensor([[2, 3, 0], [1, -1, -1]], dtype=torch.int32, device="cuda").view(b, 1, 3, 1),
        vt=torch.tensor([[4, 1, 5], [2, -1, -1]], dtype=torch.int32, device="cuda").view(b, 1, 3, 1),
        ql=torch.tensor([sq, 3], dtype=torch.int32, device="cuda"),
        kl=torch.tensor([17, 1], dtype=torch.int32, device="cuda"),
    )
    api = SdpaFwdDslSm90(
        *(bufs[name] for name in ("q", "k", "v", "o", "stats")),
        paged_page_size=page,
        paged_max_seq_len_kv=17,
        seq_q_lens_present=True,
        seq_kv_lens_present=True,
    )
    api.compile()
    api.execute(
        *(bufs[name] for name in ("q", "k", "v", "o", "stats")),
        seq_q_lens=bufs["ql"],
        seq_kv_lens=bufs["kl"],
        block_table=bufs["kt"],
        block_table_v=bufs["vt"],
    )
    paging._check(bufs, page)


@pytest.mark.parametrize("sq,dims,split", [(4, (64, 64), 1), (8, (64, 64), 3), (5, (128, 128), 1)], ids=["d64-q4", "d64-q8-split3", "d128-q5"])
def test_long_cache_decode_trimmed_rows(sq, dims, split):
    """Paged PackGQA decode over caches of ten and seven 64-key tiles, past the K/V ring's slots.

    Request 0 fills every declared Q row of an incomplete packed tile, so its interior tiles run unmasked;
    request 1 keeps one row and its trimmed rows, whose Q is NaN, must stay empty while its KV is live. Rows
    past each request's length in its last live page are NaN.
    """
    torch.manual_seed(29)
    b, kh, h, page = 2, 2, 16, 16
    d_qk, d_v = dims
    lengths = (600, 437)
    pages = -(-max(lengths) // page)
    used = [-(-n // page) for n in lengths]
    capacity = sum(used) + 2
    bufs = {"q": torch.randn(b, sq, h, d_qk, device="cuda", dtype=torch.bfloat16).transpose(1, 2) * 0.3}
    bufs["k"] = torch.randn(capacity, kh, page, d_qk, device="cuda", dtype=torch.bfloat16) * 0.3
    bufs["v"] = torch.randn(capacity, kh, page, d_v, device="cuda", dtype=torch.bfloat16) * 0.3
    for name in ("kt", "vt"):
        ids = torch.randperm(capacity, device="cuda", dtype=torch.int32)
        table = torch.full((b, 1, pages, 1), -1, device="cuda", dtype=torch.int32)
        table[0, 0, : used[0], 0] = ids[: used[0]]
        table[1, 0, : used[1], 0] = ids[used[0] : used[0] + used[1]]
        bufs[name] = table
    for batch, n in enumerate(lengths):
        bufs["k"][int(bufs["kt"][batch, 0, used[batch] - 1, 0]), :, n % page :].fill_(float("nan"))
        bufs["v"][int(bufs["vt"][batch, 0, used[batch] - 1, 0]), :, n % page :].fill_(float("nan"))
    bufs["ql"] = torch.tensor([sq, 1], device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    bufs["q"][1, :, 1:].fill_(float("nan"))
    bufs["kl"] = torch.tensor(lengths, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    bufs["o"] = torch.full((b, sq, h, d_v), 123.0, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    bufs["stats"] = torch.full((b, h, sq), 777.0, device="cuda")
    graph, nodes, ws = paging._build_graph(bufs, page, "br", True, False, 64, 64, split, 0, True)
    graph.execute({nodes[name]: tensor for name, tensor in bufs.items()}, ws)
    paging._check(bufs, page, mask="br")


@pytest.mark.parametrize("h,kh", [(24, 2), (128, 1)])
def test_paged_partial_pack_groups(h, kh):
    graph, nodes, bufs, ws, _, _ = paging._case(
        torch.bfloat16,
        kh,
        16,
        False,
        True,
        h=h,
        dims=(512, 512),
        sq=1,
        packed=True,
        split_kv=3,
        sink=True,
        explicit_plan=True,
        independent_tables=True,
    )
    graph.execute({nodes[name]: tensor for name, tensor in bufs.items()}, ws)
    paging._check(bufs, 16)


@pytest.mark.parametrize(
    "h,kh,dims,sq,split,mask",
    [
        pytest.param(10, 2, (128, 128), 4, 3, "br", id="g5-d128-q4-split3"),
        pytest.param(12, 2, (128, 128), 16, 2, "br", id="g6-d128-q16-two-tiles"),
        pytest.param(20, 2, (128, 128), 8, 1, "br", id="g10-d128-q8-two-tiles"),
        pytest.param(12, 2, (256, 256), 4, 4, "br", id="g6-d256-q4"),
        pytest.param(12, 2, (128, 128), 8, 2, "br_swa", id="g6-d128-q8-window-split2"),
        pytest.param(10, 2, (64, 64), 8, 2, "br", id="g5-d64-q8-split2"),
        pytest.param(20, 2, (64, 64), 4, 1, "br_swa", id="g10-d64-q4-window"),
        pytest.param(10, 2, (128, 128), 2, 3, "br", id="g5-d128-q2-split3"),
        pytest.param(12, 2, (256, 256), 2, 2, "br_swa", id="g6-d256-q2-window"),
        pytest.param(12, 2, (192, 192), 4, 1, "br_swa", id="g6-d192-q4-window"),
        pytest.param(12, 2, (512, 512), 8, 1, "br", id="g6-d512-q8"),
        pytest.param(10, 2, (128, 128), 1, 3, "none", id="g5-d128-q1-split3"),
        pytest.param(12, 2, (256, 256), 1, 2, "br_swa", id="g6-d256-q1-window"),
        pytest.param(24, 2, (64, 64), 1, 1, "none", id="g12-d64-q1"),
    ],
)
def test_paged_whole_group_pack(h, kh, dims, sq, split, mask):
    """A decode / MTP group that does not divide the 64-row tile packs whole at equal head dims, windowed or not; its dead tail rows
    write no O or Stats."""
    graph, nodes, bufs, ws, _, _ = paging._case(
        torch.bfloat16,
        kh,
        16,
        False,
        True,
        h=h,
        dims=dims,
        sq=sq,
        mask=mask,
        packed=True,
        split_kv=split,
        sink=True,
        explicit_plan=True,
        independent_tables=True,
    )
    graph.execute({nodes[name]: tensor for name, tensor in bufs.items()}, ws)
    paging._check(bufs, 16, mask=mask)
