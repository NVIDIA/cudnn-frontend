# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-payload THD batch checks for SM90 paged K/V: replay, packing, reordering and neighbour isolation."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native SM90")]


@pytest.mark.parametrize(
    "dtype_name,d,packed,split_kv,page,h,sq,window",
    [
        ("float16", 128, False, 1, 16, 8, 33, 700),
        ("bfloat16", 128, True, 1, 64, 8, 33, 700),
        ("float16", 128, True, 7, 16, 8, 33, 700),
        ("bfloat16", 256, True, 3, 8, 8, 33, 700),
        ("bfloat16", 64, True, 16, 16, 8, 33, 700),
        # Whole non-dividing groups (an unwindowed MTP envelope): G6 holds ten tokens per tile, so a 16-token sequence spans
        # two tiles and a dead row names the next tile's first live token; G5 packs no divisor at all.
        ("bfloat16", 128, True, 1, 16, 12, 16, None),
        ("float16", 128, True, 3, 16, 10, 16, None),
        ("bfloat16", 128, True, 2, 16, 10, 100, None),
        ("float16", 256, True, 1, 16, 14, 40, None),
    ],
    ids=[
        "fp16-d128-unpacked",
        "bf16-d128-packed",
        "fp16-d128-packed-split7",
        "bf16-d256-packed-split3",
        "bf16-d64-packed-split16",
        "bf16-d128-whole-g6",
        "fp16-d128-whole-g5-split3",
        "bf16-d128-whole-g5-q100-split2",
        "fp16-d256-whole-g7-q40",
    ],
)
def test_thd_batch_and_golden(dtype_name, d, packed, split_kv, page, h, sq, window):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    dtype = getattr(torch, dtype_name)
    kh, blocks = 2, 1024 // page
    pool = 5 * blocks + 9
    rng = torch.Generator().manual_seed(90661)
    q = (torch.randn(5, h, sq, d, generator=rng) * 0.3).to(dtype).cuda()
    k = (torch.randn(pool, kh, page, d, generator=rng) * 0.3).to(dtype).cuda()
    v = (torch.randn(pool, page, kh, d, generator=rng) * 0.3).to(dtype).cuda().transpose(1, 2)
    kt = torch.stack([torch.randperm(pool, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    vt = torch.stack([torch.randperm(pool, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    # Ragged Q over partial pages, an empty sequence, a one-key sequence and a long cache that crosses split spans.
    qlens, klens = [min(n, sq) for n in (33, 9, 0, 1, 16)], [1024, 1, 0, 65, 1000]
    sink = torch.linspace(-0.5, 0.5, h, device="cuda")
    inputs = dict(q=q, k=k, v=v, kt=kt, vt=vt, sink=sink)
    before = snapshot(inputs)
    plans = {}

    def run(order):
        b = len(order)
        lengths = [qlens[i] for i in order]
        kv_lengths = [klens[i] for i in order]
        total = sum(lengths)
        qb = torch.full((b, sq, h, d), torch.nan, device="cuda", dtype=dtype)
        ob = torch.full_like(qb, -123.0)
        lb = torch.full((b, sq, h), -123.0, device="cuda")
        qflat, oflat, lflat = qb.view(-1, h, d), ob.view(-1, h, d), lb.view(-1, h)
        offset = 0
        for sequence, nq in zip(order, lengths):
            qflat[offset : offset + nq].copy_(q[sequence, :, :nq].transpose(0, 1))
            offset += nq
        qbind, obind, lbind = qb.transpose(1, 2), ob.transpose(1, 2), lb.transpose(1, 2)
        index = torch.tensor(order, device="cuda")
        tables = kt.index_select(0, index), vt.index_select(0, index)
        ql = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        kl = torch.tensor(kv_lengths, dtype=torch.int32, device="cuda")
        if b not in plans:
            api = SdpaFwdDslSm90(
                qbind,
                k,
                v,
                obind,
                lbind,
                thd=True,
                is_causal=True,
                causal_bottom_right=True,
                window_size_left=window,
                has_sink=True,
                seq_kv_lens_present=True,
                paged_page_size=page,
                paged_max_seq_len_kv=page * blocks,
                split_kv=split_kv,
                pack_gqa=packed,
            )
            api.check_support()
            api.compile()
            assert api._k_mod.__file__.endswith("sm90/f16_three_wg/kernel.py")
            assert api._k_mod.PARAMS.page_size == page and api._k_mod.PARAMS.thd_varlen and api._k_mod.PARAMS.split_kv == split_kv
            assert api._k_mod.PARAMS.pack_whole == (packed and window is None and 64 % (h // kh) != 0)
            plans[b] = api
        api = plans[b]
        ws = torch.empty(max(1, api.scratch_workspace_bytes()), dtype=torch.uint8, device="cuda")
        qb_before = qb.clone()
        api.execute(qbind, k, v, obind, lflat, sinks=sink, seq_q_lens=ql, seq_kv_lens=kl, block_table=tables[0], block_table_v=tables[1], workspace=ws)
        assert torch.all(oflat[total:] == -123), "packed output capacity tail was written"
        assert torch.all(lflat[total:] == -123), "packed Stats capacity tail was written"
        assert_bitwise({"q": qb}, {"q": qb_before}, "packed Q bytes")
        assert_bitwise(inputs, before, "source bytes")
        offset = 0
        for sequence, nq, nk in zip(order, lengths, kv_lengths):
            if not nq:
                continue
            qq = q[sequence, :, :nq].cpu().double()
            kk = k[kt[sequence].long()].cpu().transpose(0, 1).reshape(kh, page * blocks, d)[:, :nk].double().repeat_interleave(h // kh, 0)
            vv = v[vt[sequence].long()].cpu().transpose(0, 1).reshape(kh, page * blocks, d)[:, :nk].double().repeat_interleave(h // kh, 0)
            scores = qq @ kk.transpose(-1, -2) * d**-0.5
            diagonal = torch.arange(nq)[:, None] + nk - nq
            keys = torch.arange(nk)[None, :]
            scores.masked_fill_((keys > diagonal) | ((keys < diagonal - window) if window else False), -torch.inf)
            all_scores = torch.cat([scores, sink.cpu().double().view(h, 1, 1).expand(h, nq, 1)], -1)
            ref_o = (all_scores.softmax(-1)[..., :nk].nan_to_num() @ vv).transpose(0, 1)
            ref_lse = all_scores.logsumexp(-1).t()
            torch.testing.assert_close(oflat[offset : offset + nq].cpu().double(), ref_o, atol=0.004, rtol=0.02)
            torch.testing.assert_close(lflat[offset : offset + nq].cpu().double(), ref_lse, atol=0.001, rtol=0)
            offset += nq
        return {"o": oflat[:total], "lse": lflat[:total]}

    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [1] * 40 + [0] + [2] * 40):
        actual = snapshot(run(order))
        offset = 0
        for sequence in order:
            nq = qlens[sequence]
            if sequence == 0:
                assert_bitwise({n: actual[n][offset : offset + nq] for n in target}, target, f"packed origin {offset}")
            offset += nq
    neighbour = q[1].clone()
    q[1].neg_()
    before = snapshot(inputs)
    changed = snapshot(run([1, 0, 2]))
    start = qlens[1]
    assert_bitwise({n: changed[n][start : start + qlens[0]] for n in target}, target, "changed neighbour")
    q[1].copy_(neighbour)
    before = snapshot(inputs)
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    tag = (f"-split{split_kv}" if split_kv > 1 else "") + (f"-h{h}" if h != 8 else "")
    assert_golden(f"sdpa-sm90-half-d{d}-thd-paged-{dtype_name}-pack{int(packed)}-page{page}{tag}", inputs, actual)
