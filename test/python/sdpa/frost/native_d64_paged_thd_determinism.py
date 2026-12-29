# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-payload compact THD batch checks for page loads: SM107 native D64, the D512 2x2 and shared D256-envelope bodies, the
SM120 half general tile (``arch="sm120"``), and the SM100 packed split and lookahead bodies at any GQA group (``arch="sm100"``)."""

import math

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from sm107_half_test_utils import _rubin_only


@pytest.mark.parametrize(
    "dtype_name,cga,packed,tile_n",
    [
        ("float16", 1, False, 128),
        ("bfloat16", 2, False, 64),
        ("float16", 2, True, 128),
        ("bfloat16", 1, True, 64),
    ],
)
def test_thd_batch_and_golden(
    dtype_name,
    cga,
    packed,
    tile_n,
    kv_name=None,
    split_kv=1,
    d=64,
    arch="sm107",
    tile_m=None,
    d_v=None,
    stats_log2=False,
    h=8,
    kh=2,
    k_nhd=False,
    device_scale=None,
):
    """``device_scale`` (a float): the plan reads a device-resident FP32 attn_scale holding it, part of the golden's inputs."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100, SdpaFwdDslSm120

    if arch == "sm107":
        _rubin_only()
    # The SM120 packed combine folds the sink into split partials; the SM100 split runs without one.
    with_sink = split_kv == 1 or arch == "sm120"
    dtype = getattr(torch, dtype_name)
    d_v = d_v or d
    kv_dtype = getattr(torch, kv_name or dtype_name)
    sq, page, blocks = 17, 16, 17
    rng = torch.Generator().manual_seed(93612)
    q = (torch.randn(5, h, sq, d, generator=rng) * 0.3).to(dtype).cuda()
    k = (torch.randn(89, kh, page, d, generator=rng) * 0.3).to(kv_dtype).cuda()
    if k_nhd:  # the same values in a token-major pool
        k = k.transpose(1, 2).contiguous().transpose(1, 2)
    v = (torch.randn(89, page, kh, d_v, generator=rng) * 0.3).to(kv_dtype).cuda().transpose(1, 2)
    kt = torch.stack([torch.randperm(89, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    vt = torch.stack([torch.randperm(89, generator=rng)[:blocks] for _ in range(5)]).int().cuda()
    qlens, klens = [17, 9, 0, 1, 16], [257, 1, 0, 33, 129]
    sink = torch.linspace(-0.5, 0.5, h, device="cuda")
    inputs = dict(q=q, k=k, v=v, kt=kt, vt=vt, sink=sink)
    scale = d**-0.5
    if device_scale is not None:
        scale = device_scale
        inputs["attn_scale"] = torch.full((1, 1, 1, 1), device_scale, dtype=torch.float32, device="cuda")
    before = {n: t.clone() for n, t in inputs.items()}
    plans = {}

    def run(order):
        b = len(order)
        lengths = [qlens[i] for i in order]
        kv_lengths = [klens[i] for i in order]
        total = sum(lengths)
        qb = torch.full((b, sq, h, d), torch.nan, device="cuda", dtype=dtype)
        ob = torch.full((b, sq, h, d_v), -123.0, device="cuda", dtype=dtype)
        lb = torch.full((b, sq, h), -123.0, device="cuda")
        qflat, oflat, lflat = qb.view(-1, h, d), ob.view(-1, h, d_v), lb.view(-1, h)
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
            api = (SdpaFwdDslSm120 if arch == "sm120" else SdpaFwdDslSm100)(
                qbind,
                k,
                v,
                obind,
                lbind,
                thd=True,
                is_causal=True,
                causal_bottom_right=True,
                window_size_left=73,
                has_sink=with_sink,
                seq_kv_lens_present=True,
                paged_page_size=page,
                paged_max_seq_len_kv=page * blocks,
                cga=cga,
                split_kv=split_kv,
                pack_gqa=packed,
                tile_n=tile_n,
                stats_log2=stats_log2,
                **({"tile_m": tile_m} if tile_m is not None else {}),
                **({"device_scale": True} if device_scale is not None else {}),
            )
            api.check_support()
            api.compile()
            if arch == "sm120":
                expected = "sm120/d256_f16_all_compute/kernel.py" if min(d, d_v) > 240 else "sm120/f16_general/kernel.py"
                assert api._k_mod.__file__.endswith(expected), api._k_mod.__file__
                assert api._k_mod.PARAMS.page_size == page and api._k_mod.PARAMS.thd_varlen
            else:
                if d in (64, 128) and split_kv > 1:
                    flavor, expected = (d, d), "sm100/d128_f16_single_q/kernel.py"
                elif d == 64:
                    flavor, expected = (64, 64), "sm107/d128_f16_multi_q/kernel.py"
                elif d == 128:
                    flavor, expected = (128, 128), "sm100/d128_f16_multi_q/kernel.py"
                else:
                    flavor, expected = ((512, 512), "sm107/d512_f16_2x2/kernel.py") if d == 512 else ((256, 256), "sm100/d256_f16_lookahead/kernel.py")
                assert api.flavor == flavor
                assert api._k_mod.__file__.endswith(expected)
                assert api._k_mod.CFG.PAGED_KV and api._k_mod.CFG.THD_VARLEN
                if arch == "sm100" and packed:
                    # SM100 packs the whole group, dead tail rows when it does not divide the 128-row tile.
                    assert (api._k_mod.HEADS_PER_TILE, api._k_mod.LIVE_Q_ROWS) == (h // kh, 128 // (h // kh) * (h // kh))
            plans[b] = api
        api = plans[b]
        ws = torch.empty(max(1, api.scratch_workspace_bytes()), dtype=torch.uint8, device="cuda")
        qb_before = qb.clone()
        api.execute(
            qbind,
            k,
            v,
            obind,
            lflat,
            sinks=sink if with_sink else None,
            seq_q_lens=ql,
            seq_kv_lens=kl,
            block_table=tables[0],
            block_table_v=tables[1],
            workspace=ws,
            **({"attn_scale_tensor": inputs["attn_scale"]} if device_scale is not None else {}),
        )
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
            vv = v[vt[sequence].long()].cpu().transpose(0, 1).reshape(kh, page * blocks, d_v)[:, :nk].double().repeat_interleave(h // kh, 0)
            scores = qq @ kk.transpose(-1, -2) * scale
            diagonal = torch.arange(nq)[:, None] + nk - nq
            keys = torch.arange(nk)[None, :]
            scores.masked_fill_((keys > diagonal) | (keys < diagonal - 73), -torch.inf)
            all_scores = torch.cat([scores, sink.cpu().double().view(h, 1, 1).expand(h, nq, 1)], -1) if with_sink else scores
            ref_o = (all_scores.softmax(-1)[..., :nk].nan_to_num() @ vv).transpose(0, 1)
            ref_lse = all_scores.logsumexp(-1).t() * (math.log2(math.e) if stats_log2 else 1.0)
            torch.testing.assert_close(oflat[offset : offset + nq].cpu().double(), ref_o, atol=0.003, rtol=0.02)
            torch.testing.assert_close(lflat[offset : offset + nq].cpu().double(), ref_lse, atol=0.0006, rtol=0)
            offset += nq
        return {"o": oflat[:total], "lse": lflat[:total]}

    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 1, 0], [0, 1, 0, 2, 3], [4, 0, 3], [1] * 64 + [0] + [2] * 64):
        actual = snapshot(run(order))
        offset = 0
        for sequence in order:
            nq = qlens[sequence]
            if sequence == 0:
                assert_bitwise({n: actual[n][offset : offset + nq] for n in target}, target, f"packed origin {offset}")
            offset += nq
    actual = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    storage = f"-{kv_name}" if kv_name is not None else ""
    split_tag = f"-split{split_kv}" if split_kv > 1 else ""
    arch_tag = {"sm107": "", "sm100": f"-sm100-g{h // kh}"}.get(arch, f"-{arch}-m{tile_m}" + (f"-g{h // kh}" if h // kh != 4 else ""))
    width = f"d{d}" if d_v == d else f"d{d}v{d_v}"
    if device_scale is not None:
        arch_tag += f"-device-scale{device_scale:+.4f}"
    if stats_log2:  # the goldens record natural-log Stats; the reference above checks the base
        return
    assert_golden(f"sdpa-half-{width}-thd-paged-{dtype_name}{storage}-cga{cga}-pack{int(packed)}-n{tile_n}{split_tag}{arch_tag}", inputs, actual)


@pytest.mark.parametrize("dtype_name,packed,split_kv", [("float16", False, 2), ("bfloat16", True, 9)])
def test_thd_split_batch_and_golden(dtype_name, packed, split_kv):
    """Fixed split counts preserve O/Stats bytes across ragged batch changes."""
    test_thd_batch_and_golden(dtype_name, 1, packed, 128, split_kv=split_kv)


@pytest.mark.parametrize(
    "dtype_name,d,cga,packed",
    [
        ("bfloat16", 512, None, False),
        ("float16", 512, None, False),
        ("bfloat16", 192, 2, False),
        ("bfloat16", 512, None, True),
        ("float16", 192, 2, True),
    ],
)
def test_wide_thd_batch_and_golden(dtype_name, d, cga, packed):
    """THD queries over page pools on the D512 2x2 body and the shared lookahead at the D192/V192 envelope, packed or not."""
    test_thd_batch_and_golden(dtype_name, cga, packed, 128, d=d)
