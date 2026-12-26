# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Rubin (SM107) f16/bf16 D64 / D128 single-token decode row ``sdpa_fwd_sm107_shared_swap_ab``
(``sm107/shared_f16_swap_ab/contract.py``): the SM100 swap-AB body's native 128-wide rendering, compiled for sm_107a.

Host pins: the heuristics put the row's plan FIRST in the FROST list for S_q 1 decode whose packed rows fit eight
columns, over a page pool or a dense cache declared without per-batch lengths, with the decode-tile split model's split;
placement ranks the row after the backend (``TRAIL_ONLY_ROWS``) until a placement fit says where it leads.
Rubin pins: O / Stats against the fp32 reference at D64 and D128, dense and paged, MHA and packed groups, split and
unsplit, off the 128-key tile and under a sliding window, and the determinism contract at a pinned split (replay, batch order, changed neighbors, inputs preserved).
"""

import math

import pytest
import torch

from frost_test_utils import requires_dsl, requires_rubin
from test_sdpa_fwd_decode_d256_sm100 import _pools, _ref
from test_sdpa_fwd_decode_d256_sm107 import requires_sm107_dsl

NAME = "sdpa_fwd_sm107_shared_swap_ab"
pytestmark = [pytest.mark.L0, requires_dsl]


def _gpu(f):
    return requires_sm107_dsl(requires_rubin(f))


def _offered():
    from cudnn.engines.manifest import MANIFEST

    return next(row for row in MANIFEST if row.name == "frost_sdpa_fwd").offered_ids()


def _facts(*, d, group, s_q=1, paged, padded, sink=False, s_kv=3000, b=4):
    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    kw = dict(
        b=b, h_q=2 * group, h_kv=2, s_q=s_q, s_kv=s_kv, d_qk=d, d_v=d, dtype=cudnn.data_type.BFLOAT16, padded=padded, device_cc=(10, 7), device_sm_count=212
    )
    if paged:
        kw.update(has_paged_kv=True, page_size=64)
    if sink:
        kw.update(has_sink=True)
    return SdpaGraphFacts(**kw)


@pytest.mark.cpu_only_test
def test_swap_ab_leads_the_frost_list_for_single_token_decode():
    """Over (D, group, S_q, cache form): the row's plan leads ``recommend`` exactly in its domain (S_q 1, at most eight packed rows,
    a page pool or an unpadded dense cache, no sink), packed iff there is a group, split by the decode-tile model; outside it the
    row's plan is not first."""
    from cudnn.sdpa.fwd import engines, heuristics

    offered = _offered()
    spec = next(s for s in engines.ENGINE_SPECS if s.name == NAME)
    checked = 0
    for d in (64, 128, 256):
        for group in (1, 2, 4, 8, 16):
            for s_q in (1, 2):
                for paged, padded in ((True, True), (False, False), (False, True)):
                    for sink in (False, True):
                        f = _facts(d=d, group=group, s_q=s_q, paged=paged, padded=padded, sink=sink)
                        plans = heuristics.recommend("A", f, offered)
                        leads = bool(plans) and plans[0].engine_id == offered[NAME]
                        expected = d in (64, 128) and s_q == 1 and group <= 8 and not sink and (paged or not padded)
                        assert leads is expected, (d, group, s_q, paged, padded, sink, plans[:1])
                        if leads:
                            knobs = plans[0].knobs
                            assert engines.mismatch(spec.capabilities, f, knobs) is None
                            assert (knobs.tile_m, knobs.tile_n, knobs.pack_gqa) == (16, 128, group > 1)
                            assert knobs.split_kv >= 1
                        checked += 1
    assert checked == 3 * 5 * 2 * 3 * 2


@pytest.mark.cpu_only_test
def test_swap_ab_split_falls_with_launch_size():
    """The split the row's plan carries never rises as the batch grows over the same cache, and replay drops the launch cost."""
    from cudnn.sdpa.fwd import heuristics

    offered = _offered()
    for d in (64, 128):
        for paged, padded in ((True, True), (False, False)):
            splits = [
                heuristics.recommend("A", _facts(d=d, group=4, paged=paged, padded=padded, b=b, s_kv=16384), offered)[0].knobs.split_kv for b in (1, 4, 16, 64)
            ]
            assert splits == sorted(splits, reverse=True) and splits[0] > 1, (d, paged, splits)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("window", [512, 2048])
def test_swap_ab_split_counts_the_window(window):
    """The body splits the window-narrowed range: over 131072 paged keys a windowed graph splits no further than the window's live
    tiles, and the unwindowed one wider."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics

    offered = _offered()
    full = _facts(d=128, group=8, paged=True, padded=True, b=1, s_kv=131072)
    windowed = replace(full, window_left=window, causal=True, bottom_right=True)
    split = heuristics.recommend("A", windowed, offered)[0].knobs.split_kv
    assert split <= -(-(window + 128) // 128) + 1, split
    assert heuristics.recommend("A", full, offered)[0].knobs.split_kv > split


@pytest.mark.cpu_only_test
def test_swap_ab_trails_the_backend_until_measured():
    """Placement ranks the row after the backend for every graph it serves."""
    from cudnn.sdpa.fwd import engines, heuristics, placement

    offered = _offered()
    spec = next(s for s in engines.ENGINE_SPECS if s.name == NAME)
    for d in (64, 128):
        for group in (1, 4, 8):
            for paged, padded in ((True, True), (False, False)):
                f = _facts(d=d, group=group, paged=paged, padded=padded)
                plan = heuristics.recommend("A", f, offered)[0]
                assert placement.place(spec, f, plan.knobs) == placement.TRAIL, (d, group, paged)


def _execute(q, k, v, lens, *, page, split_kv, padded, seed=0, window_left=None):
    """Execute one decode graph on BSHD ``q`` / ``k`` / ``v`` with the row's plan pinned at ``split_kv``; returns {"o", "lse"}.
    ``padded=False`` declares no per-batch lengths (a dense cache of uniform ``lens``); ``window_left`` adds a bottom-right
    sliding window."""
    import cudnn
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    B, s_q, H, _ = q.shape
    KH, d_v = k.shape[2], v.shape[3]
    dev, dtype = q.device, q.dtype
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    q_gpu = q.transpose(1, 2)
    o_gpu = torch.empty(B, s_q, H, d_v, device=dev, dtype=dtype).transpose(1, 2)
    lse = torch.empty(B, H, s_q, 1, device=dev, dtype=torch.float32)
    seq_q = torch.full((B, 1, 1, 1), s_q, dtype=torch.int32, device=dev)
    seq_kv = torch.tensor(lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    qt = g.tensor_like(q_gpu)
    kw = dict(name="sdpa", q=qt, generate_stats=True, attn_scale=1.0 / math.sqrt(q.shape[3]), use_padding_mask=padded)
    if padded:
        sq_t, sk_t = g.tensor_like(seq_q), g.tensor_like(seq_kv)
        kw.update(seq_len_q=sq_t, seq_len_kv=sk_t)
    if window_left is not None:
        kw.update(use_causal_mask_bottom_right=True, sliding_window_length=window_left + 1)
    if page:
        k_c, v_c, bt = _pools(k, v, page, True, seed)
        tk, tv = g.tensor_like(bt), g.tensor_like(bt)
        kw.update(paged_attention_k_table=tk, paged_attention_v_table=tv, paged_attention_max_seq_len_kv=k.shape[1])
    else:
        k_c, v_c = k.transpose(1, 2), v.transpose(1, 2)
    kt, vt = g.tensor_like(k_c), g.tensor_like(v_c)
    o, st = g.sdpa(k=kt, v=vt, **kw)
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    st.set_output(True).set_dim(lse.shape).set_stride(lse.stride()).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    knobs = SdpaFwdKnobs(sched_policy=0, tile_m=16, tile_n=128, cga=1, pack_gqa=H > KH, split_kv=split_kv)
    g.create_execution_plan(_offered()[NAME], knobs.to_public())
    g.select_plan(g.get_execution_plan_count() - 1)
    g.check_support()
    g.build_plans()
    assert g.get_plan_name_at_index(g.get_execution_plan_count() - 1).startswith(NAME + "[")
    vp = {qt: q_gpu, kt: k_c, vt: v_c, o: o_gpu, st: lse}
    if padded:
        vp.update({sq_t: seq_q, sk_t: seq_kv})
    if page:
        vp.update({tk: bt, tv: bt})
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()
    return {"o": o_gpu.transpose(1, 2).contiguous(), "lse": lse.view(B, H, s_q).clone()}


def _check(out, q, k, v, lens, d, window_left=None):
    ref_o, ref_lse = _ref(q, k, v, lens, None, 1.0 / math.sqrt(d), causal_br=window_left is not None, window_left=window_left)
    torch.testing.assert_close(out["o"].float(), ref_o, atol=3e-2, rtol=0)
    live = ~torch.isinf(ref_lse)
    torch.testing.assert_close(out["lse"][live], ref_lse[live], atol=5e-3, rtol=0)


@_gpu
@pytest.mark.parametrize(
    ("d", "H", "KH", "page", "padded", "split_kv", "dtype", "S", "window_left"),
    [
        (128, 8, 8, 0, False, 1, torch.bfloat16, 2048, None),
        (128, 24, 8, 0, False, 8, torch.bfloat16, 2048, None),
        (128, 16, 2, 0, False, 4, torch.bfloat16, 2000, None),
        (128, 32, 4, 64, True, 4, torch.bfloat16, 2048, None),
        (128, 16, 4, 64, True, 4, torch.bfloat16, 2048, 200),
        (128, 16, 16, 16, True, 1, torch.float16, 2048, None),
        (64, 16, 4, 64, True, 8, torch.float16, 2048, None),
        (64, 8, 8, 0, False, 2, torch.bfloat16, 2048, None),
        (64, 16, 2, 0, False, 4, torch.float16, 1000, 300),
    ],
    ids=[
        "d128_mha_dense",
        "d128_g3_dense_split8",
        "d128_g8_dense_off_tile_split4",
        "d128_g8_paged64_split4",
        "d128_g4_paged64_window_split4",
        "d128_mha_paged16_f16",
        "d64_g4_paged64_split8_f16",
        "d64_mha_dense_split2",
        "d64_g8_dense_off_tile_window_split4_f16",
    ],
)
def test_swap_ab_decode_matches_the_reference(d, H, KH, page, padded, split_kv, dtype, S, window_left):
    torch.manual_seed(5)
    B = 4
    lens = [S, 0, 129, 700] if padded else [S] * B
    q = torch.randn(B, 1, H, d, device="cuda", dtype=dtype)
    k = torch.randn(B, S, KH, d, device="cuda", dtype=dtype)
    v = torch.randn(B, S, KH, d, device="cuda", dtype=dtype)
    out = _execute(q, k, v, lens, page=page, split_kv=split_kv, padded=padded, window_left=window_left)
    _check(out, q, k, v, lens, d, window_left)
    if padded:
        assert (out["o"][1] == 0).all() and torch.isneginf(out["lse"][1]).all(), "the keyless sequence: O := 0, LSE := -inf"


@_gpu
@pytest.mark.parametrize(
    ("page", "split_kv", "padded"),
    [(0, 1, False), (0, 4, False), (64, 1, True), (64, 4, True)],
    ids=["dense", "dense_split4", "paged64", "paged64_split4"],
)
def test_swap_ab_decode_determinism(page, split_kv, padded):
    """The row's plan at a pinned split: bitwise replays with fresh outputs, each sequence's bytes unchanged alone, reordered,
    duplicated and beside changed neighbors, inputs preserved; the fp32 reference checks the values."""
    from determinism_utils import assert_bitwise, assert_replays, snapshot

    torch.manual_seed(11)
    B, H, KH, S, d, dtype = 4, 24, 8, 1100 if padded else 1024, 128, torch.bfloat16
    lens = [1100, 0, 129, 640] if padded else [S] * B
    q = torch.randn(B, 1, H, d, device="cuda", dtype=dtype)
    k = torch.randn(B, S, KH, d, device="cuda", dtype=dtype)
    v = torch.randn(B, S, KH, d, device="cuda", dtype=dtype)
    saved = snapshot(dict(q=q, k=k, v=v))

    def run(order, source_q=q):
        index = torch.tensor(order, device="cuda")
        pick = lambda t: t.index_select(0, index)  # noqa: E731
        return _execute(pick(source_q), pick(k), pick(v), [lens[i] for i in order], page=page, split_kv=split_kv, padded=padded)

    expected = assert_replays(lambda: run(list(range(B))), repeats=3)
    _check(expected, q, k, v, lens, d)
    for order in ([2], [3, 0, 2, 1], [2, 2]):
        index = torch.tensor(order, device="cuda")
        assert_bitwise(snapshot(run(order)), {name: value.index_select(0, index) for name, value in expected.items()}, f"batch order {order}")
    changed_q = q.clone()
    changed_q[1:].mul_(-0.5)
    actual = run(list(range(B)), changed_q)
    assert_bitwise({name: value[:1] for name, value in actual.items()}, {name: value[:1] for name, value in expected.items()}, "changed neighbors")
    assert_bitwise(dict(q=q, k=k, v=v), saved, "inputs preserved")
