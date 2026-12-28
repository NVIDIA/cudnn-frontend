# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense-Q native D128 paging: physical layouts, replay and batch invariance."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from sm107_half_test_utils import _rubin_only

_CASES = [
    ("bfloat16", "bfloat16", 1, 1, 64),
    ("float16", "float16", 2, 4, 128),
    ("bfloat16", "float8_e4m3fn", 2, 1, 64),
    ("float16", "float8_e5m2", 1, 4, 128),
    ("bfloat16", "bfloat16", 1, 4, 64),
    ("bfloat16", "float8_e4m3fn", 2, 4, 64),
]


def _runner(dtype_name, kv_name, cga, split, tile_n, head_dim=128, value_dim=None, pack=True, num_q_heads=8, shared=False, arch="sm107"):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100
    from cudnn.sdpa.fwd.kernels.sm107 import shared_half_contract

    if arch == "sm107":
        _rubin_only()
    elif torch.cuda.get_device_capability() not in ((10, 0), (10, 3)) or head_dim not in (64, 128, 256) or shared:
        pytest.skip("the SM100 / SM103 D64 / D128 / D256 bodies")
    dtype, kv_dtype = getattr(torch, dtype_name), getattr(torch, kv_name)
    h, kh, sq, d, page, blocks = num_q_heads, 2, 17, head_dim, 16, 17
    dv = d if value_dim is None else value_dim
    rng = torch.Generator().manual_seed(73461)
    q = (torch.randn(5, h, sq, d, generator=rng) * 0.3).to(dtype).cuda()
    # Independent pool layouts and aligned interior head padding.
    k = (torch.randn(89, kh, page, d + 16, generator=rng) * 0.3).to(kv_dtype).cuda()[..., :d]
    v = (torch.randn(89, page, kh, dv + 16, generator=rng) * 0.3).to(kv_dtype).cuda()[..., :dv].transpose(1, 2)
    kt = torch.stack([torch.randperm(89, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    vt = torch.stack([torch.randperm(89, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    ql = torch.tensor([17, 1, 0, 9, 16], device="cuda", dtype=torch.int32)
    kl = torch.tensor([257, 33, 0, 129, 1], device="cuda", dtype=torch.int32)
    sink = torch.linspace(-0.5, 0.5, h, device="cuda")
    source = dict(q=q, k=k, v=v, kt=kt, vt=vt, ql=ql, kl=kl, sink=sink)
    before = {n: t.clone() for n, t in source.items()}
    plans = {}

    def buffers(order):
        index = torch.tensor(order, device="cuda")
        b = len(order)
        # Native descriptors must preserve head padding and the declared BSHD order.
        qb = torch.empty(b, sq, h, d + 8, device="cuda", dtype=dtype)[..., :d].transpose(1, 2)
        qb.copy_(q.index_select(0, index))
        ob_storage = torch.full((b, sq, h, dv + 16), -123.0, device="cuda", dtype=dtype)
        ob = ob_storage[..., :dv].transpose(1, 2)
        return dict(
            q=qb,
            k=k,
            v=v,
            o=ob,
            o_storage=ob_storage,
            lse=torch.empty(b, h, sq, device="cuda"),
            kt=kt.index_select(0, index).t().contiguous().t(),
            vt=vt.index_select(0, index).t().contiguous().t(),
            ql=ql.index_select(0, index),
            kl=kl.index_select(0, index),
            sink=sink,
        )

    def reference(t):
        assert torch.all(t["o_storage"][..., dv:] == -123), "output padding overwritten"
        expected_o = torch.zeros_like(t["o"], device="cpu", dtype=torch.float64)
        expected_lse = torch.full(t["lse"].shape, -torch.inf, dtype=torch.float64)
        for i, (nq, nk) in enumerate(zip(t["ql"].tolist(), t["kl"].tolist())):
            if not nq:
                continue
            qq = t["q"][i, :, :nq].cpu().double()
            kk = t["k"][t["kt"][i].long()].cpu().transpose(0, 1).reshape(kh, page * blocks, d)[:, :nk].double().repeat_interleave(h // kh, 0)
            vv = t["v"][t["vt"][i].long()].cpu().transpose(0, 1).reshape(kh, page * blocks, dv)[:, :nk].double().repeat_interleave(h // kh, 0)
            scores = qq @ kk.transpose(-1, -2) * d**-0.5
            diagonal = torch.arange(nq)[:, None] + nk - nq
            keys = torch.arange(nk)[None, :]
            scores.masked_fill_((keys > diagonal) | (keys < diagonal - 73), -torch.inf)
            all_scores = torch.cat([scores, sink.cpu().double().view(h, 1, 1).expand(h, nq, 1)], -1)
            expected_o[i, :, :nq] = all_scores.softmax(-1)[..., :nk] @ vv
            expected_lse[i, :, :nq] = all_scores.logsumexp(-1)
        torch.testing.assert_close(t["o"].cpu().double(), expected_o, atol=0.003, rtol=0.02)
        torch.testing.assert_close(t["lse"].cpu().double(), expected_lse, atol=0.0006, rtol=0)
        return {n: t[n] for n in ("o", "lse")}

    def prepare(t):
        b = len(t["q"])
        if b not in plans:
            api = SdpaFwdDslSm100(
                t["q"],
                k,
                v,
                t["o"],
                t["lse"],
                is_causal=True,
                causal_bottom_right=True,
                window_size_left=73,
                has_sink=True,
                seq_q_lens_present=True,
                seq_kv_lens_present=True,
                paged_page_size=page,
                paged_max_seq_len_kv=page * blocks,
                paged_table_stride=t["kt"].stride(),
                paged_table_v_stride=t["vt"].stride(),
                cga=cga,
                split_kv=split,
                pack_gqa=pack,
                tile_n=tile_n,
            )
            if shared:
                # The graph lowering attaches the selected shared body the same way.
                api._selected_kernel = shared_half_contract.Geometry(shared_half_contract.SINGLE_Q, head_dim)
            api.check_support()
            api.compile()
            kernel = (
                "d512_f16_2x2/kernel.py"
                if head_dim >= 512
                else {256: "d256_f16_lookahead/kernel.py", 192: "d192_f16_multi_q/kernel.py"}.get(head_dim, "d128_f16_multi_q/kernel.py")
            )
            if arch == "sm100" and head_dim != 256:
                # D64 runs the multi-Q body at either CGA; D128 at CGA 1 is the single-Q body.
                kernel = "d128_f16_multi_q/kernel.py" if cga == 2 or head_dim == 64 else "d128_f16_single_q/kernel.py"
            assert api._k_mod.__file__.endswith("sm100/d128_f16_single_q/kernel.py" if shared else f"{arch}/{kernel}")
            assert api.flavor == (head_dim, dv)
            assert api._k_mod.CFG.PAGED_KV and not api._k_mod.CFG.THD_VARLEN
            assert not pack or api._k_mod.CFG.PACK_G == h // kh
            plans[b] = api
        return plans[b]

    def execute(api, t, ws):
        api.execute(
            t["q"],
            t["k"],
            t["v"],
            t["o"],
            t["lse"],
            sinks=t["sink"],
            seq_q_lens=t["ql"],
            seq_kv_lens=t["kl"],
            block_table=t["kt"],
            block_table_v=t["vt"],
            workspace=ws,
        )

    def run(order, capture=False):
        t = buffers(order)
        api = prepare(t)
        ws = torch.empty(max(1, api.scratch_workspace_bytes()), dtype=torch.uint8, device="cuda")
        t["o"].fill_(torch.nan)
        t["lse"].fill_(torch.nan)
        execute(api, t, ws)
        result = reference(t)
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.cuda.set_sync_debug_mode("error")
                try:
                    execute(api, t, ws)
                finally:
                    torch.cuda.set_sync_debug_mode("default")
            try:
                t["q"].mul_(0.5)
                t["ql"].copy_(t["ql"].flip(0))
                t["kl"].copy_(t["kl"].flip(0))
                t["kt"].copy_(t["kt"].flip(1))
                t["vt"].copy_(t["vt"].flip(1))
                t["o"].fill_(torch.nan)
                t["lse"].fill_(torch.nan)
                ws.fill_(255)
                graph.replay()
                result = reference(t)
            finally:
                torch.cuda.synchronize()
                graph.reset()
        assert_bitwise(source, before, "input bytes")
        return result

    return run, before


# Whole GQA groups that do not divide the 128-row tile (two KV heads). A dead row's row // G names the next
# tile's first token; at G24 (five tokens per tile) that token is live in another CTA, so a dead-row store would race.
_WHOLE_GROUP_CASES = [
    ("float16", "float16", 2, 1, 128, 20),
    ("bfloat16", "bfloat16", 1, 4, 64, 48),
    ("bfloat16", "float8_e4m3fn", 2, 4, 64, 20),
]


@pytest.mark.parametrize("dtype_name,kv_name,cga,split,tile_n", _CASES)
def test_replay_batch_and_golden(dtype_name, kv_name, cga, split, tile_n, head_dim=128, value_dim=None, pack=True, num_q_heads=8, shared=False, arch="sm107"):
    run, inputs = _runner(
        dtype_name, kv_name, cga, split, tile_n, head_dim=head_dim, value_dim=value_dim, pack=pack, num_q_heads=num_q_heads, shared=shared, arch=arch
    )
    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [1] * 64 + [0] + [2] * 64):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({n: actual[n][row : row + 1] for n in target}, target, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    suffix = ("" if pack else "-unpacked") + ("" if num_q_heads == 8 else f"-h{num_q_heads}") + ("-shared-single-q" if shared else "")
    assert_golden(f"sdpa-half-d{head_dim}-dense-paged-{dtype_name}-{kv_name}-cga{cga}-split{split}-n{tile_n}{suffix}", inputs, actual)


@pytest.mark.parametrize("dtype_name,kv_name,cga,split,tile_n,num_q_heads", _WHOLE_GROUP_CASES)
def test_whole_group_replay_batch_and_golden(dtype_name, kv_name, cga, split, tile_n, num_q_heads):
    test_replay_batch_and_golden(dtype_name, kv_name, cga, split, tile_n, num_q_heads=num_q_heads)


@pytest.mark.parametrize("dtype_name,num_q_heads", [("bfloat16", 20), ("float16", 12)], ids=["bf16-g10", "f16-g6"])
def test_d192_whole_group_replay_batch(dtype_name, num_q_heads):
    """The D192/V128 owner packs a whole group that does not divide its tile: replay, batch order and retained capture by raw bytes."""
    run, _ = _runner(dtype_name, dtype_name, 2, 1, 128, head_dim=192, value_dim=128, num_q_heads=num_q_heads)
    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [1] * 64 + [0] + [2] * 64):
        actual = snapshot(run(order))
        for row, sequence in enumerate(order):
            if sequence == 0:
                assert_bitwise({n: actual[n][row : row + 1] for n in target}, target, f"batch row {row}")
    run([0, 1, 2, 3, 4], capture=True)


@pytest.mark.parametrize(
    "dtype_name,kv_name,split,head_dim",
    [("bfloat16", "bfloat16", 4, 128), ("float16", "float8_e4m3fn", 2, 128), ("float16", "float16", 1, 64)],
)
def test_shared_single_q_replay_batch_and_golden(dtype_name, kv_name, split, head_dim):
    """Dense-Q paged graphs at CGA 1 / TILE_N 128 select the shared single-Q body."""
    test_replay_batch_and_golden(dtype_name, kv_name, 1, split, 128, head_dim=head_dim, shared=True)


# SM100 / SM103: the D64 / D128 multi-Q body, whose FP8 K/V runs through the converter warpgroup's raw slots, and the D256
# lookahead pair, which widens FP8 K/V in its load and store warps over unpacked queries.
_SM100_CASES = [
    ("bfloat16", "bfloat16", 2, 1, 128, 128),
    ("bfloat16", "float8_e4m3fn", 2, 1, 128, 128),
    ("float16", "float8_e5m2", 2, 3, 128, 128),
    ("bfloat16", "float8_e4m3fn", 1, 1, 128, 64),
    ("float16", "float8_e5m2", 2, 1, 128, 64),
    ("bfloat16", "float8_e4m3fn", 2, 1, 128, 256),
]


@pytest.mark.parametrize("dtype_name,kv_name,cga,split,tile_n,head_dim", _SM100_CASES)
def test_sm100_replay_batch_and_golden(dtype_name, kv_name, cga, split, tile_n, head_dim):
    test_replay_batch_and_golden(dtype_name, kv_name, cga, split, tile_n, head_dim=head_dim, pack=head_dim != 256, arch="sm100")
