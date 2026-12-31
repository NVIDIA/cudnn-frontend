# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paged KV caches on the FROST SM100 f16/bf16 engine (issue #920).

The graph is cuDNN's own paged-cache contract — ``graph.sdpa(..., k=<page pool>,
v=<page pool>, use_padding_mask=True, seq_len_q=, seq_len_kv=,
paged_attention_k_table=, paged_attention_v_table=,
paged_attention_max_seq_len_kv=)`` — served by the SM100 half implementation owners
through the d128 / d192x128 / d256 kernels' ``PAGED_KV`` specialization:
block-table indirection on the K/V TMA loads, HND and NHD page layouts,
per-batch lengths read on device, KV split + combine.  The K and V pools may
differ in row width (d192x128: a 192-wide K pool and a 128-wide V pool); mixed
head dims land on the smallest covering flavor.  The reference gathers each
sequence's pages in torch and runs fp32 attention over the live tokens.
Attention sinks and left sliding windows (bottom-right causal, the decode
spelling) ride the same graph: the sink is an epilogue fold and the window only
moves the first KV tile, so neither touches the paged loader -- but the pair had
never been compiled together.

The second half drives the kernel template directly (like the split-KV suite)
for the geometry the heuristic would not pick on its own: forced splits with
empty ranges, cga1, page sizes across the 128-row tile.
"""

import math
import os

from frost_test_utils import mxfp8_engine_name, mxfp8_engine_names
from frost_test_utils import fp8_engine_names, half_engine_names

import pytest

import torch

from cudnn.frost.compiled_cache import positional_entry

from frost_test_utils import launch_f16, requires_dsl, requires_pre_rubin_blackwell, select_engine, uncached_compile

pytestmark = [requires_pre_rubin_blackwell, requires_dsl]

D = 128


def _ref_rows(q, k_pool, v_pool, block_table, seq_lens, hnd, scale, *, sink=None, window_left=None, causal_br=False, v_hnd=None):
    """q [B, H, S_q, D]; pools in their storage layout; returns (O [B, H, S_q, D_v],
    LSE [B, H, S_q]) fp32 with the kernel's semantics. ``causal_br``: bottom-right
    causal -- row r of batch b has its diagonal at key ``seq_lens[b] - S_q + r``.
    ``window_left``: cuDNN ``diagonal_band_left_bound`` -- visible keys INCLUDING the
    diagonal (FA-style w maps to w + 1). ``sink`` [H] fp32: one extra softmax column
    with V = 0, so a keyless row is O = 0 / LSE = sink (O = 0 / LSE = -inf without one)."""
    v_hnd = hnd if v_hnd is None else v_hnd
    B, H, S_q, d = q.shape
    KH = k_pool.shape[1] if hnd else k_pool.shape[2]
    P = k_pool.shape[2] if hnd else k_pool.shape[1]
    Dv = v_pool.shape[-1]
    out = torch.zeros(B, H, S_q, Dv, device=q.device, dtype=torch.float32)
    lse = torch.full((B, H, S_q), float("-inf"), device=q.device, dtype=torch.float32)
    if sink is not None:
        lse[:] = sink.float().view(1, H, 1)
    for b, L in enumerate(seq_lens.tolist()):
        if L == 0:
            continue
        pages = block_table[b, : (L + P - 1) // P].long()
        k, v = k_pool[pages], v_pool[pages]
        if hnd:
            k = k.permute(0, 2, 1, 3)
        if v_hnd:
            v = v.permute(0, 2, 1, 3)
        k = k.reshape(-1, KH, d)[:L].repeat_interleave(H // KH, dim=1).float()
        v = v.reshape(-1, KH, Dv)[:L].repeat_interleave(H // KH, dim=1).float()
        s = torch.einsum("hrd,lhd->hrl", q[b].float(), k) * scale
        if causal_br or window_left is not None:
            r = torch.arange(S_q, device=q.device).view(S_q, 1)
            c = torch.arange(L, device=q.device).view(1, L)
            diag = L - S_q + r
            masked = torch.zeros(S_q, L, dtype=torch.bool, device=q.device)
            if causal_br:
                masked |= c > diag
            if window_left is not None:
                masked |= c <= diag - window_left
            s = s.masked_fill(masked.unsqueeze(0), float("-inf"))
        if sink is not None:
            s = torch.cat([s, sink.float().view(H, 1, 1).expand(H, S_q, 1)], dim=-1)
            probs = torch.softmax(s, -1)[..., :L]
        else:
            probs = torch.softmax(s, -1).nan_to_num(0.0)
        out[b] = torch.einsum("hrl,lhd->hrd", probs, v)
        lse[b] = torch.logsumexp(s, -1)
    return out, lse


def _ref(q, k_pool, v_pool, block_table, seq_lens, hnd, scale):
    """Decode form of ``_ref_rows``: q [B, H, D] -> (O [B, H, D_v], LSE [B, H]) fp32."""
    out, lse = _ref_rows(q.unsqueeze(2), k_pool, v_pool, block_table, seq_lens, hnd, scale)
    return out[:, :, 0], lse[:, :, 0]


def _pools(B, KH, d, P, max_pages, hnd, dtype, seed=0, d_v=None, *, generator=None, v_hnd=None):
    """Page pools + a scattered block table.  Returns (k_pool, v_pool, k_container,
    v_container, block_table[B, 1, max_pages, 1]) — the containers are the
    [num_pages, H_kv, page_size, D]-dim views the graph declares.  ``d_v``
    (default ``d``) is the V pool's row width: the K and V pools may differ
    (MLA-style d_qk != d_v — the d192x128 flavor's contract)."""
    if generator is None:
        torch.manual_seed(seed)
    dev = "cuda"
    d_v = d if d_v is None else d_v
    num_pages = B * max_pages + 5
    v_hnd = hnd if v_hnd is None else v_hnd
    k_shape = (num_pages, KH, P, d) if hnd else (num_pages, P, KH, d)
    v_shape = (num_pages, KH, P, d_v) if v_hnd else (num_pages, P, KH, d_v)
    k_pool = torch.randn(k_shape, device=dev, dtype=dtype, generator=generator)
    v_pool = torch.randn(v_shape, device=dev, dtype=dtype, generator=generator)
    k_c = k_pool if hnd else k_pool.permute(0, 2, 1, 3)
    v_c = v_pool if v_hnd else v_pool.permute(0, 2, 1, 3)
    bt = torch.randperm(num_pages, device=dev, generator=generator)[: B * max_pages].to(torch.int32).view(B, 1, max_pages, 1).contiguous()
    return k_pool, v_pool, k_c, v_c, bt


def _run_graph(
    B,
    H,
    KH,
    d,
    P,
    max_pages,
    lens,
    hnd,
    *,
    dtype=torch.float16,
    stats=False,
    s_q=1,
    max_seq_len=None,
    want_split=None,
    sink=False,
    window_left=None,
    causal_br=False,
    pack_gqa=None,
    d_v=None,
    want_cga=None,
    lead_split=None,
    v_hnd=None,
    replay=False,
    explicit_knobs=None,
    arch="sm100",
    record=None,
    extra_checks=None,
):
    """Build, pin the FROST engine, execute, compare every Q row against ``_ref_rows``.

    ``sink`` binds a (1, H, 1, 1) fp32 ``sink_token``: ``True`` draws one logit per head
    from randn, a number pins every head to that logit (the underflow regression needs
    -120, far below anything randn draws). ``causal_br`` spells the bottom-right causal
    diagonal (``diagonal_band_right_bound=0``, BOTTOM_RIGHT) and ``window_left`` adds
    ``diagonal_band_left_bound`` to it -- the decode spelling FlashInfer uses (a left
    window alone with BOTTOM_RIGHT has no right bound and the row declines it).
    ``pack_gqa`` pins the packed / unpacked plan. ``d_v`` (default ``d``) is the V
    pool's row width: the K and V pools may differ (MLA-style d_qk != d_v -- the
    d192x128 flavor's contract). ``want_split`` pins the split / unsplit leg.
    ``want_cga`` asserts the cluster width of the plan run and ``lead_split`` the KV
    split the heuristics LED with (checked before any ``want_split`` re-selection)."""
    import cudnn
    import cudnn.sdpa  # noqa: F401 — registers the FROST engines
    from cudnn.sdpa.fwd.engines import engine_name

    dev = "cuda"
    d_v = d if d_v is None else d_v
    scale = 1.0 / math.sqrt(d)
    k_pool, v_pool, k_c, v_c, bt = _pools(B, KH, d, P, max_pages, hnd, dtype, d_v=d_v, v_hnd=v_hnd)
    q_gpu = torch.randn(B, s_q, H, d, device=dev, dtype=dtype).transpose(1, 2)
    o_gpu = torch.empty(B, s_q, H, d_v, device=dev, dtype=dtype).transpose(1, 2)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    slk = seq_lens.view(B, 1, 1, 1)
    slq = torch.full((B, 1, 1, 1), s_q, dtype=torch.int32, device=dev)
    if sink is True:
        sink_gpu = torch.randn(1, H, 1, 1, device=dev, dtype=torch.float32)
    elif sink is False or sink is None:
        sink_gpu = None
    else:
        sink_gpu = torch.full((1, H, 1, 1), float(sink), device=dev, dtype=torch.float32)

    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v = g.tensor_like(q_gpu), g.tensor_like(k_c), g.tensor_like(v_c)
    tk, tv = g.tensor_like(bt), g.tensor_like(bt)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)
    kw = dict(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=stats,
        attn_scale=scale,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_seq_len if max_seq_len is not None else max_pages * P,
    )
    vp = {q: q_gpu, k: k_c, v: v_c, tk: bt, tv: bt, sq_t: slq, sk_t: slk}
    if causal_br:
        kw.update(diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT, diagonal_band_right_bound=0)
    if window_left is not None:
        assert causal_br, "a left window at decode rides the bottom-right causal diagonal (right bound 0)"
        kw["diagonal_band_left_bound"] = window_left
    if sink_gpu is not None:
        snk = g.tensor_like(sink_gpu)
        kw["sink_token"] = snk
        vp[snk] = sink_gpu
    o, st = g.sdpa(**kw)
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    stats_gpu = None
    if stats:
        stats_gpu = torch.empty(B, H, s_q, 1, device=dev, dtype=torch.float32)
        st.set_output(True).set_dim(stats_gpu.shape).set_stride(stats_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    if record is not None:
        assert explicit_knobs is None, "provide a public record or native knobs, not both"
        g.create_execution_plan(*record)
    elif explicit_knobs is None:
        g.create_execution_plans([cudnn.heur_mode.A])
    else:
        from collections.abc import Mapping

        from cudnn.engines.manifest import family_for
        from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

        if isinstance(explicit_knobs, Mapping):
            explicit_knobs = SdpaFwdKnobs.from_public(explicit_knobs)

        explicit_name = engine_name(arch=arch)
        if arch == "sm100":
            explicit_name = {
                (192, 128): "sdpa_fwd_sm100_d192_multi_q",
                (256, 256): "sdpa_fwd_sm100_d256_lookahead",
                (512, 512): "sdpa_fwd_sm100_d512_role_split",
                (576, 512): "sdpa_fwd_sm100_d512_2x2",
            }.get((d, d_v), explicit_name)
            if d == d_v and d in (32, 64, 128):
                # Explicit layout fixtures request the single-Q or multi-Q body directly.
                explicit_name = "sdpa_fwd_sm100_d128_single_q" if explicit_knobs.cga == 1 else "sdpa_fwd_sm100_d128_multi_q"
        if arch == "sm107":
            from cudnn.sdpa.graph_analyzer import analyze
            from cudnn.sdpa.fwd.kernels.sm107.half_flavor_contract import padded_shape

            # Pin the body for the covering tile while retaining logical widths
            # in the graph and numerical reference (including scalar-tail cases).
            facts = analyze(g)
            physical_shape = padded_shape(facts)
            if physical_shape in ((32, 32), (64, 64), (128, 128)):
                explicit_name = "sdpa_fwd_sm107_d128_multi_q"
            elif physical_shape == (192, 128):
                explicit_name = "sdpa_fwd_sm107_d128_multi_q" if facts.has_paged_kv else "sdpa_fwd_sm107_d192_multi_q"
        if arch == "sm107" and (d, d_v) == (256, 256):
            explicit_name = "sdpa_fwd_sm107_d256_swap_ab" if explicit_knobs.tile_m in (16, 32, 64) else "sdpa_fwd_sm107_d256_lookahead"
        if arch == "sm107" and physical_shape in ((512, 512), (576, 512)):
            from dataclasses import replace

            explicit_name = "sdpa_fwd_sm107_d512_2x2"
            explicit_knobs = replace(explicit_knobs, tile_m=64, cga=2 if d == 576 else 4)
        g.create_execution_plan(family_for(g).offered_ids()[explicit_name], explicit_knobs.to_public())
    plan = select_engine(g, half_engine_names(arch), pack_gqa=pack_gqa)
    if lead_split is not None:
        assert plan.knobs.split_kv == lead_split, f"expected the heuristics to lead with split_kv={lead_split}; got {plan.knobs}"
    if want_split is not None:
        names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
        idx = next((i for i, n in enumerate(names) if n.startswith(half_engine_names(arch)) and g.plans[i].knobs.split_kv == want_split), None)
        assert idx is not None, f"no {engine_name(arch=arch)} plan with split_kv={want_split}; knobs={[p.knobs for p in g.plans]}"
        g.select_plan(idx)
        plan = g.plans[idx]
    if want_cga is not None:
        assert plan.knobs.cga == want_cga, f"expected the heuristics to lead with cga={want_cga}; got {plan.knobs}"
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    vp[o] = o_gpu
    if stats:
        vp[st] = stats_gpu
    # Rule 3: the FROST execute path reads the per-batch lengths on device;
    # any blocking D2H here is a bug, not a slow path.
    torch.cuda.set_sync_debug_mode("error")
    try:
        g.execute(vp, ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    sink_ref = sink_gpu.flatten() if sink_gpu is not None else None
    ref_o, ref_lse = _ref_rows(
        q_gpu, k_pool, v_pool, bt.view(B, max_pages), seq_lens, hnd, scale, sink=sink_ref, window_left=window_left, causal_br=causal_br, v_hnd=v_hnd
    )
    out = o_gpu.float()
    assert not torch.isnan(out).any(), "NaN in O"
    torch.testing.assert_close(out, ref_o, atol=2e-2 if dtype == torch.float16 else 1e-1, rtol=0)
    # A keyless row -- every row of an empty sequence, or a row above the bottom-right
    # diagonal (its diagonal key ``L - S_q + r`` is negative; a left window never empties
    # a row whose diagonal key exists) -- has no KV mass: O := 0 exactly, and LSE := -inf
    # without a sink, := sink with one (the sink is then the row's whole mass, whatever
    # its magnitude -- exp(sink - max) underflowing in fp32 must not turn the row into
    # O = NaN / LSE = -inf).
    rows = torch.arange(s_q, device=dev).view(1, s_q)
    keyless = (seq_lens.view(B, 1) - s_q + rows < 0) if causal_br else (seq_lens.view(B, 1) == 0).expand(B, s_q)
    keyless = keyless.view(B, 1, s_q).expand(B, H, s_q)
    if keyless.any():
        assert out[keyless].abs().max().item() == 0.0, "a keyless row must write O := 0"
    if stats:
        got_lse = stats_gpu.view(B, H, s_q)
        torch.testing.assert_close(got_lse[~keyless], ref_lse[~keyless], atol=5e-3, rtol=0)
        if keyless.any():
            if sink_gpu is not None:
                want = sink_gpu.view(1, H, 1).expand(B, H, s_q)
                torch.testing.assert_close(got_lse[keyless], want[keyless], atol=1e-4, rtol=0)
            else:
                assert torch.isneginf(got_lse[keyless]).all(), "a keyless row must write LSE := -inf"
    if replay:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            g.execute(vp, ws)
        q_gpu.normal_()
        k_pool.normal_()
        v_pool.normal_()
        o_gpu.fill_(torch.nan)
        if stats:
            stats_gpu.fill_(torch.nan)
        captured.replay()
        torch.cuda.synchronize()
        ref_o, ref_lse = _ref_rows(
            q_gpu,
            k_pool,
            v_pool,
            bt.view(B, max_pages),
            seq_lens,
            hnd,
            scale,
            sink=sink_ref,
            window_left=window_left,
            causal_br=causal_br,
            v_hnd=v_hnd,
        )
        torch.testing.assert_close(o_gpu.float(), ref_o, atol=2e-2 if dtype == torch.float16 else 1e-1, rtol=0)
        if stats:
            torch.testing.assert_close(stats_gpu.view(B, H, s_q), ref_lse, atol=5e-3, rtol=0)
        captured.reset()
    if extra_checks is not None:
        extra_checks(g, vp, ws)
    return plan


# --- graph API ---------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 128])
@pytest.mark.parametrize("dims", [(128, 128), (192, 128)], ids=["d128", "d192x128"])
def test_paged_graph_matches_reference(dims, hnd, page_size):
    """Mixed lengths incl. 0 and 1, GQA 8:2 (PackGQA), a tile-unaligned tail and a
    length ending exactly on a page/tile boundary; Stats requested.  (192, 128)
    is the native d192x128 flavor: a 192-wide K pool and a 128-wide V pool
    behind separate block tables."""
    d_qk, d_v = dims
    _run_graph(5, 8, 2, d_qk, page_size, -(-1100 // page_size), [300, 77, 0, 1, 1024], hnd, stats=True, d_v=d_v)


@pytest.mark.L0
@pytest.mark.parametrize("dims", [(256, 128), (64, 192), (136, 72)], ids=["d256x128", "d64x192", "d136x72"])
def test_paged_graph_mixed_head_dims_ride_envelopes(dims):
    """Mixed head dims land on the smallest covering flavor — (256, 128) and
    (64, 192) on d256, (136, 72) on d192x128 — with the pools zero-padded by TMA
    past their real widths.  The earlier gate declined every graph with exactly
    one dim above 128 (INVERTED from a decline)."""
    d_qk, d_v = dims
    _run_graph(3, 8, 2, d_qk, 32, 40, [1000, 1, 1279], hnd=d_qk > d_v, stats=True, d_v=d_v)


@pytest.mark.L0
def test_paged_graph_bf16_mha_no_stats():
    _run_graph(3, 8, 8, D, 32, 40, [1000, 1279, 33], hnd=False, dtype=torch.bfloat16)


@pytest.mark.L0
def test_paged_graph_long_kv_heuristic_splits():
    """32k tokens at B=1: a 1-CTA-per-KV-head launch — the split heuristic must
    engage (the padded exclusion is lifted for paged graphs) and the recombined
    LSE must match."""
    plan = _run_graph(1, 8, 1, D, 16, 2048, [32000], hnd=True, stats=True)
    assert plan.knobs.split_kv > 1, plan.knobs


@pytest.mark.L0
@pytest.mark.parametrize("page_size", [16, 128])
def test_paged_graph_ragged_declared_max_heuristic_splits(page_size):
    """FlashInfer's decode spelling: no mask, ``paged_attention_max_seq_len_kv``
    = the caller's TRUE max (4000, not a multiple of the 128-row KV tile),
    tables padded past it. B=2, H_kv=1 is a 4-CTA launch — the split heuristic
    must engage exactly as it does for a 128-multiple max (a paged graph never
    rides the synthesized KV-tail padding that excludes the split on a dense
    mask-free graph), and the recombined O / LSE must match the reference."""
    max_pages = -(-4096 // page_size)
    plan = _run_graph(2, 8, 1, D, page_size, max_pages, [4000, 3000], hnd=True, stats=True, max_seq_len=4000)
    assert plan.knobs.split_kv > 1, plan.knobs


@pytest.mark.L0
def test_paged_graph_declared_max_seq_len_below_table_reach():
    """paged_attention_max_seq_len_kv smaller than max_pages * page_size is the
    common framework case (tables padded to the model's max length)."""
    _run_graph(2, 8, 2, D, 16, 20, [300, 77], hnd=False, max_seq_len=300, stats=True)


@pytest.mark.L0
def test_paged_graph_d64_envelope_large_batch():
    """d=64 rides the d128 kernel zero-padded; B=256 GQA 4:4."""
    torch.manual_seed(3)
    lens = torch.randint(1, 257, (256,)).tolist()
    _run_graph(256, 4, 4, 64, 64, 4, lens, hnd=False)


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
def test_paged_graph_d256(hnd):
    """d=256 selects the d256 f16 flavor; same graph contract, Stats out."""
    _run_graph(3, 8, 2, 256, 32, 40, [1000, 1, 1279], hnd, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_paged_graph_d512(hnd, page_size):
    """d=512 selects the d512 (DSv4-class) f16 flavor, whose TMA-LDG warp is
    role-split across the cga4 cluster: the sub-group 0 CTAs stream the K
    boxes, the sub-group 1 CTAs the V boxes, each through its own block table.
    MQA 8:1 (PackGQA) decode, mixed lengths incl. 0 and 1, a tile-unaligned
    tail and a length ending on a page/tile boundary; Stats requested."""
    _run_graph(5, 8, 1, 512, page_size, -(-1100 // page_size), [300, 77, 0, 1, 1024], hnd, stats=True)


@pytest.mark.L0
def test_paged_graph_d512_envelope_d384():
    """d=384 rides the d512 flavor zero-padded (the (256, 512] envelope); bf16, GQA 8:2."""
    _run_graph(3, 8, 2, 384, 32, 40, [1000, 1, 1279], hnd=False, dtype=torch.bfloat16, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk, d_v", [(256, 512), (512, 256), (512, 128)], ids=["dqk256_dv512", "dqk512_dv256", "dqk512_dv128"])
def test_paged_graph_d512_cross_envelope(d_qk, d_v):
    """One head dim at (or below) the d256 flavor's own width, the other in
    (256, 512]: the paged gate admits the pair (the SELECTED flavor is in
    paged_d_shapes) and the lowering picks the d512 flavor, the smallest
    envelope covering BOTH dims, zero-padding the narrower operand (K boxes
    past d_qk read TMA-OOB zeros; the second V CTA's box past d_v reads zeros
    and its O columns are store-clipped). Evidence that the cross-envelope
    acceptance is correct, not just admitted (review). bf16, GQA 8:2, HND,
    page 32, lengths incl. 0 and a tile-unaligned tail, Stats on."""
    _run_graph(3, 8, 2, d_qk, 32, 40, [1000, 0, 1279], hnd=True, dtype=torch.bfloat16, stats=True, d_v=d_v)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [2, 4])
def test_paged_graph_d512_s_q_up_to_4(s_q):
    """Speculative-decode-shaped S_q in [2, 4] over a d512 paged cache (no
    causal band: every q row attends the whole live KV); GQA 16:2 PackGQA, HND,
    a batch of one live token and one ending past a tile boundary."""
    _run_graph(3, 16, 2, 512, 16, 70, [1000, 1, 1100], hnd=True, s_q=s_q, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("h,kh", [(96, 8), (48, 8)], ids=["g12_packs4", "g6_packs2"])
@pytest.mark.parametrize("s_q", [1, 2, 4, 8])
def test_paged_graph_partial_pack_gqa(hnd, h, kh, s_q):
    """Partial PackGQA: a GQA group that does not divide the 128-row Q tile packs
    its largest divisor that does (G=12 -> 4 heads per token row-group, three
    packed heads per KV head; G=6 -> 2), and the heuristics rank that packed plan
    first on these decode / MTP shapes -- the 96/8 d128 paged decode that ran
    unpacked before (one live row per 512-row cluster, 12x KV re-read).  Bottom-
    right causal at S_q > 1 with Stats out: the packed epilogue scatters LSE
    over the p head rows, the mask predicate is per token, and the KV head is
    packed head // (G / p); a slip in any of the three shows up here.  Lengths
    include a 1-token sequence, so at S_q = 8 seven of its rows are dead.  A
    packed head holds S_q * p <= 32 live rows -- one decode tile's worth -- so
    the lead is the decode tile (cga1) here too."""
    plan = _run_graph(4, h, kh, D, 16, -(-1100 // 16), [300, 77, 1, 1100], hnd, s_q=s_q, causal_br=s_q > 1, stats=True, want_cga=1)
    assert plan.knobs.pack_gqa is True, plan.knobs


@pytest.mark.L0
def test_paged_graph_prefill_shaped_s_q():
    """The same engine serves S_q > 1 over a paged cache (paged prefill / chunked
    prefill); all q rows attend the whole live KV (no causal mask)."""
    import cudnn
    import cudnn.sdpa  # noqa: F401

    B, H, KH, P, max_pages, s_q = 2, 4, 4, 16, 8, 3
    dev, dtype = "cuda", torch.float16
    scale = 1.0 / math.sqrt(D)
    k_pool, v_pool, k_c, v_c, bt = _pools(B, KH, D, P, max_pages, False, dtype)
    q_gpu = torch.randn(B, s_q, H, D, device=dev, dtype=dtype).transpose(1, 2)
    o_gpu = torch.empty(B, s_q, H, D, device=dev, dtype=dtype).transpose(1, 2)
    lens = torch.tensor([100, 128], dtype=torch.int32, device=dev)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v, tk, tv = g.tensor_like(q_gpu), g.tensor_like(k_c), g.tensor_like(v_c), g.tensor_like(bt), g.tensor_like(bt)
    slq = torch.full((B, 1, 1, 1), s_q, dtype=torch.int32, device=dev)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(lens.view(B, 1, 1, 1))
    o, _ = g.sdpa(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=scale,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_pages * P,
    )
    o.set_output(True).set_dim(q_gpu.shape).set_stride(q_gpu.stride())
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, half_engine_names())
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    g.execute({q: q_gpu, k: k_c, v: v_c, tk: bt, tv: bt, sq_t: slq, sk_t: lens.view(B, 1, 1, 1), o: o_gpu}, ws)
    torch.cuda.synchronize()
    for r in range(s_q):
        ref_o, _ = _ref(q_gpu[:, :, r, :], k_pool, v_pool, bt.view(B, max_pages), lens, False, scale)
        torch.testing.assert_close(o_gpu[:, :, r, :].float(), ref_o, atol=2e-2, rtol=0)


# --- attention sink and sliding window at decode ----------------------------
#
# The sink is a per-Q-row epilogue fold (max lifted to max(m, sink), exp(sink -
# max) added to the denominator) and a left window only moves the first KV tile
# the loop visits; neither touches the block-table loader.  PAGED_KV + HAS_SINK
# had never been compiled together before these tests, and the python validator
# used to reject sink_token at s_q == 1 outright (the backend engines' rule).


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 128])
def test_paged_graph_sink(hnd, page_size):
    """Decode with an attention sink over a paged cache: GQA 8:2 (PackGQA), mixed
    lengths incl. 0 and 1 -- a keyless row is O = 0 / LSE = sink -- Stats out."""
    _run_graph(5, 8, 2, D, page_size, -(-1100 // page_size), [300, 77, 0, 1, 1024], hnd, sink=True, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
def test_paged_graph_sink_pack_gqa(pack_gqa):
    """Both GQA row mappings read the per-row sink logit (row_head_idx): pinned
    explicitly rather than left to whichever plan the heuristic ranks first."""
    _run_graph(3, 8, 2, D, 32, 40, [1000, 1279, 33], hnd=True, dtype=torch.bfloat16, sink=True, stats=True, pack_gqa=pack_gqa)


@pytest.mark.L0
@pytest.mark.parametrize("h,kh", [(96, 8), (48, 8)], ids=["g12_packs4", "g6_packs2"])
@pytest.mark.parametrize("s_q", [1, 4])
def test_paged_graph_sink_partial_pack_gqa(h, kh, s_q):
    """Sink + partial PackGQA (#1104): a GQA group that does not divide the 128-row
    tile packs its largest divisor that does (96/8: 4 of the 12 heads per token
    row-group, three packed heads per KV head; 48/8: 2 of 6).  The sink fold reads
    ``sinks[row_head_idx]`` with ``row_head_idx = packed_head * PACK_G + row % PACK_G``
    -- the Q head, not the KV head or the packed head -- and every head draws its own
    logit from randn, so a slip in that mapping moves the live rows' LSE and the
    keyless rows' LSE (= sink) alike.  bf16, page 16, left window 128 under the
    bottom-right diagonal at S_q = 4 (the 1-token sequence leaves three keyless
    rows), the packed plan pinned."""
    plan = _run_graph(
        4,
        h,
        kh,
        D,
        16,
        -(-1100 // 16),
        [300, 77, 1, 1100],
        hnd=True,
        dtype=torch.bfloat16,
        s_q=s_q,
        sink=True,
        window_left=128 if s_q > 1 else None,
        causal_br=s_q > 1,
        stats=True,
        pack_gqa=True,
    )
    assert plan.knobs.pack_gqa is True, plan.knobs


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("s_q", [1, 2])
def test_paged_graph_d256_sink(hnd, s_q):
    """The d256 flavor's PAGED_KV specialization with the sink fold, at S_q = 1 and
    as two-token decode under the bottom-right causal diagonal (a batch with one
    key leaves its first row keyless: LSE = sink)."""
    _run_graph(3, 8, 2, 256, 32, 40, [1000, 1, 1279], hnd, s_q=s_q, sink=True, causal_br=s_q > 1, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("s_q", [1, 4])
def test_paged_graph_d192x128_sink(hnd, s_q):
    """The d192x128 flavor's PAGED_KV specialization with the sink fold: a 192-wide K
    pool and a 128-wide V pool, at S_q = 1 and as a four-token chunk under the
    bottom-right causal diagonal (the one-key batch leaves its first rows keyless:
    LSE = sink).  The sink fold (#1095) and the paged loader (this PR) landed
    separately on this kernel; this is the first graph that compiles them together."""
    _run_graph(3, 8, 2, 192, 32, 40, [1000, 1, 1279], hnd, s_q=s_q, sink=True, causal_br=s_q > 1, stats=True, d_v=128)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [2, 4])
def test_paged_graph_sink_multi_token_causal_br(s_q):
    """S_q in {2, 4} (speculative / multi-token decode) with the bottom-right causal
    diagonal and a sink; a batch shorter than S_q leaves keyless rows (LSE = sink)."""
    _run_graph(4, 8, 2, D, 16, 70, [1000, 1, 129, 0], hnd=False, s_q=s_q, sink=True, causal_br=True, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("window_left", [128, 33], ids=["w128", "w33"])
def test_paged_graph_sliding_window_causal_br(window_left):
    """Left window at decode over a paged cache: the window start lands mid-cache on
    page- and tile-unaligned keys, so the first KV tile the loop visits is read
    through the block table, not from page 0."""
    _run_graph(4, 8, 2, D, 16, 70, [1000, 129, 17, 1100], hnd=True, window_left=window_left, causal_br=True, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [1, 4])
def test_paged_graph_d64_gqa8_sink_sliding_window(s_q):
    """d=64 on the d128 envelope, 64/8 heads (PackGQA, group 8), bf16, page 16,
    sink + left window 128 + bottom-right causal: the decode graph FlashInfer
    builds for a GPT-OSS-class model, at S_q = 1 and as multi-token decode."""
    _run_graph(4, 64, 8, 64, 16, 128, [2048, 1337, 129, 16], hnd=True, s_q=s_q, dtype=torch.bfloat16, sink=True, window_left=128, causal_br=True, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("sink", [-120.0, -5.0, 3.0], ids=["sink_m120", "sink_m5", "sink_p3"])
@pytest.mark.parametrize("d", [128, 256], ids=["d128", "d256"])
def test_paged_graph_keyless_rows_sink_magnitude(d, sink):
    """Review regression (PR #1095): bf16, B = 1, 4/1 heads, paged page 16 HND, a
    128-key cache with ONE live key, S_q = 4 under the bottom-right causal diagonal,
    Stats on, the sink pinned per head.  Three of the four rows have no key, so the
    sink is their whole mass: O := 0, LSE := sink.  The softmax publishes a
    0-substituted row max with total_sum = 0 for such a row; a sink fold that
    COMPUTES the denominator from it gets exp(-120 - 0) = 0 in fp32, i.e. a zero
    denominator -> O = 0 * inf = NaN and LSE = 0 + log(0) = -inf.  -5 does not
    underflow (the fold happens to be right), +3 sits above the substituted max
    (the sink dominates; also right) -- the three pin the row's contract, not one
    arithmetic accident."""
    _run_graph(1, 4, 1, d, 16, 8, [1], hnd=True, dtype=torch.bfloat16, s_q=4, sink=sink, causal_br=True, stats=True)


@pytest.mark.L0
def test_paged_graph_declines_off_contract():
    """Plan-time declines stay plan-time: no engine plan is offered, nothing compiles."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from frost_test_utils import half_engine_names, offers_engine

    def _build(P, d=D, H=8, KH=2, hnd=False, padding=True, sink=False, d_v=None):
        B, max_pages = 2, 8
        dev = "cuda"
        d_v = d if d_v is None else d_v
        _, _, k_c, v_c, bt = _pools(B, KH, d, P, max_pages, hnd, torch.float16, d_v=d_v)
        q_gpu = torch.randn(B, 1, H, d, device=dev, dtype=torch.float16).transpose(1, 2)
        o_gpu = torch.empty(B, 1, H, d_v, device=dev, dtype=torch.float16).transpose(1, 2)
        g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        q, k, v, tk, tv = g.tensor_like(q_gpu), g.tensor_like(k_c), g.tensor_like(v_c), g.tensor_like(bt), g.tensor_like(bt)
        lens = torch.full((B, 1, 1, 1), 10, dtype=torch.int32, device=dev)
        sq_t, sk_t = g.tensor_like(lens), g.tensor_like(lens)
        kw = {}
        if sink:
            kw["sink_token"] = g.tensor(name="sink", dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.FLOAT)
        o, _ = g.sdpa(
            name="sdpa",
            q=q,
            k=k,
            v=v,
            generate_stats=False,
            attn_scale=0.1,
            use_padding_mask=padding,
            seq_len_q=sq_t,
            seq_len_kv=sk_t,
            paged_attention_k_table=tk,
            paged_attention_v_table=tv,
            paged_attention_max_seq_len_kv=max_pages * P,
            **kw,
        )
        o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
        try:
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A])
        except (cudnn.cudnnGraphNotSupportedError, ValueError):
            # Rejected upstream of any engine (the validator: paged needs the
            # padding mask; the backend: page size must be a power of two), so
            # no plan of any kind exists — the FROST row certainly offered none.
            return None
        return g

    def _offers(g):
        return g is not None and any(offers_engine(g, name) for name in half_engine_names("sm100"))

    assert _offers(_build(16))
    # Lifted: paged KV + attention sink at s_q == 1 is offered (the decline
    # "paged KV with an attention sink is not validated" is gone, and the python
    # validator no longer rejects sink_token at s_q == 1).
    assert _offers(_build(16, sink=True)), "paged KV with an attention sink at decode must be offered"
    assert not _offers(_build(48)), "page_size 48 neither divides nor is a multiple of the 128-row tile"
    # The head-dim gate is the SELECTED flavor (Capabilities.paged_d_shapes):
    # d192x128 is wired, and mixed dims that ride the d256 envelope are served
    # (all three INVERTED from declines), and the d512-envelope selections follow.
    assert _offers(_build(16, d=192, d_v=128)), "paged KV is wired on the d192x128 flavor"
    assert _offers(_build(16, d=256, d_v=128)), "(256, 128) rides the d256 envelope"
    assert _offers(_build(16, d=64, d_v=192)), "(64, 192) rides the d256 envelope"
    # Inverted when the d512 flavor was wired (kept, not deleted: a regression to the
    # old decline must fail here); every pair selecting d512 rides it, zero-padded on
    # the narrower side. d=576 (absorbed-MLA d_qk) has no flavor envelope at all.
    assert _offers(_build(16, d=512)), "paged KV is wired on the d512 flavor"
    assert _offers(_build(16, d=512, d_v=128)), "(512, 128) selects the d512 flavor, zero-padded on V"
    assert _offers(_build(16, d=384)), "d=384 rides the d512 flavor envelope"
    assert not _offers(_build(16, d=576)), "no kernel-flavor envelope covers d_qk=576"
    assert not _offers(_build(16, padding=False)), "paged KV requires the padding mask"


# --- pages of 1 / 2 / 4 keys ------------------------------------------------------
#
# Below one 8-row TMA box the single-Q body's TMA-LDG warp (D128) and the swap-AB decode body's gather warps (D128 / D256)
# copy K / V rows with cp.async into the layout the boxes write, so a plan stores the same bytes at page 1 as at page 16.

SMALL_PAGE_CASES = {
    # name: (d, B, H, KH, s_q, lens, hnd, kwargs)
    "decode": (128, 5, 8, 2, 1, [300, 77, 0, 1, 1024], False, dict(stats=True)),
    "mtp_sink": (128, 4, 32, 8, 4, [517, 4, 130, 2049], True, dict(causal_br=True, sink=True, stats=True)),
    "window": (128, 3, 16, 2, 2, [700, 129, 2048], False, dict(causal_br=True, window_left=33)),
    "prefill": (128, 2, 8, 8, 96, [96, 1000], True, dict(causal_br=True, stats=True)),
    "d256_decode": (256, 4, 16, 2, 1, [300, 1, 0, 1500], False, dict(stats=True)),
    "d256_mtp_window": (256, 3, 8, 2, 4, [700, 4, 2048], True, dict(causal_br=True, window_left=100)),
}


def _check_small_pages(page, case):
    d, B, H, KH, s_q, lens, hnd, kw = SMALL_PAGE_CASES[case]
    _run_graph(B, H, KH, d, page, -(-max(lens) // page) + 1, lens, hnd, dtype=torch.bfloat16, s_q=s_q, replay=True, **kw)


@pytest.mark.L0
@pytest.mark.parametrize("case", ["decode", "d256_decode"])
def test_paged_graph_small_pages(case):
    """A page of one key: D128 and D256 decode with Stats, empty and one-key sequences, under CUDA graph replay."""
    _check_small_pages(1, case)


@pytest.mark.L1
@pytest.mark.parametrize("case", list(SMALL_PAGE_CASES))
@pytest.mark.parametrize("page", [1, 2, 4])
def test_paged_graph_small_pages_sweep(page, case):
    """Pages of 1, 2 and 4 keys on decode, multi-token decode with a sink, a sliding window and prefill-shaped rows."""
    _check_small_pages(page, case)


def _small_page_graph(q_gpu, k_pool, v_pool, bt, lens, page, s_q, bt_v=None):
    """The bottom-right causal graph over NHD pools of ``page``-key pages laid out by ``bt`` (V by ``bt_v`` when given); returns
    (graph, variant pack, O)."""
    bt_v = bt if bt_v is None else bt_v
    import cudnn
    import cudnn.sdpa  # noqa: F401

    B, H, d = q_gpu.shape[0], q_gpu.shape[1], q_gpu.shape[-1]
    k_c, v_c = k_pool.permute(0, 2, 1, 3), v_pool.permute(0, 2, 1, 3)
    o_gpu = torch.empty(B, s_q, H, d, device="cuda", dtype=q_gpu.dtype).transpose(1, 2)
    slq = torch.full((B, 1, 1, 1), s_q, dtype=torch.int32, device="cuda")
    slk = torch.tensor(lens, dtype=torch.int32, device="cuda").view(B, 1, 1, 1)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v, tk, tv = g.tensor_like(q_gpu), g.tensor_like(k_c), g.tensor_like(v_c), g.tensor_like(bt), g.tensor_like(bt_v)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)
    o, _ = g.sdpa(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=1.0 / math.sqrt(d),
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=bt.shape[2] * page,
        diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        diagonal_band_right_bound=0,
    )
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    return g, {q: q_gpu, k: k_c, v: v_c, tk: bt, tv: bt_v, sq_t: slq, sk_t: slk, o: o_gpu}, o_gpu


def _execute(g, vp, o, index):
    g.select_plan(index)
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    o.fill_(float("nan"))
    g.execute(vp, ws)
    torch.cuda.synchronize()
    return o.clone()


def _small_page_pair(d, page, s_q, lens, H=32, KH=8):
    """The same requests over page-16 pools and over ``page``-key pools holding the same K / V rows in shuffled pages; the
    table slots past each request's pages point at NaN pages. K and V pages are shuffled independently and bound through
    their own tables. Returns the page-16 and small-page (graph, pack, O)."""
    torch.manual_seed(0)
    B, big = len(lens), 16
    pages16 = -(-max(lens) // big)
    q_gpu = torch.randn(B, s_q, H, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k16 = torch.randn(B * pages16, big, KH, d, device="cuda", dtype=torch.bfloat16)
    v16 = torch.randn_like(k16)
    bt16 = torch.arange(B * pages16, device="cuda", dtype=torch.int32).view(B, 1, pages16, 1)
    per, spare = big // page, 7
    n_small = B * pages16 * per
    k_small = torch.full((n_small + spare, page, KH, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    v_small = torch.full_like(k_small, float("nan"))
    tables = []
    for small, big_pool in ((k_small, k16), (v_small, v16)):
        perm = torch.randperm(n_small + spare, device="cuda")
        small[perm[:n_small]] = big_pool.reshape(-1, page, KH, d)
        table = perm[:n_small].to(torch.int32).view(B, 1, pages16 * per, 1).contiguous()
        for b, n in enumerate(lens):
            table[b, 0, -(-n // page) :, 0] = perm[n_small + b % spare].to(torch.int32)
        tables.append(table)
    small = _small_page_graph(q_gpu, k_small, v_small, tables[0], lens, page, s_q, bt_v=tables[1])
    return _small_page_graph(q_gpu, k16, v16, bt16, lens, big, s_q), small


def _check_small_page_bytes(d, page, s_q):
    """Every FROST plan offered at ``page`` stores the bytes the same plan (engine and knobs) stores at page 16."""
    (ref_g, ref_vp, ref_o), (g, vp, o) = _small_page_pair(d, page, s_q, [1, 517, 2048, 130])
    seen = []
    for i in range(len(g.plans)):
        name = g.get_plan_name_at_index(i)
        if not name.startswith("sdpa_fwd_sm100_"):
            continue
        engine, knobs = g.get_engine_and_knobs_at_index(i)
        got = _execute(g, vp, o, i)
        ref_g.create_execution_plan(engine, knobs)
        want = _execute(ref_g, ref_vp, ref_o, len(ref_g.plans) - 1)
        assert not torch.isnan(got).any(), name
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"page {page}, plan {name}"
        seen.append(name)
    assert seen, f"no FROST plan at page {page}"
    return seen


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
def test_paged_graph_small_pages_keep_the_page16_bytes(d):
    """Decode with eight packed rows: the swap-AB decode body's gather warps, and at D128 the single-Q body's warp gather."""
    seen = _check_small_page_bytes(d, 1, 2)
    assert any(n.startswith("sdpa_fwd_sm100_d256_swap_ab") for n in seen), seen


@pytest.mark.L1
@pytest.mark.parametrize("d, page, s_q", [(128, 2, 2), (128, 4, 2), (256, 4, 2), (128, 1, 64), (128, 4, 300)])
def test_paged_graph_small_pages_keep_the_page16_bytes_sweep(d, page, s_q):
    """Pages of 2 and 4 keys, and prefill-shaped rows on the single-Q body."""
    _check_small_page_bytes(d, page, s_q)


@pytest.mark.L0
@pytest.mark.parametrize("page", [1, 2, 4])
def test_paged_adapter_small_pages_single_q_needs_the_d128_row(page):
    """Standalone planning outside the batch-invariant class: the half single-Q gather copies whole 128-element rows at one
    CTA, so a narrower head and an explicit two-CTA width decline at pages of 1 / 2 / 4 keys; exact D128 is the control."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, s_q, pages = 2, 8, 8, 64, 16

    def _api(d, **kw):
        q = torch.empty(B, s_q, H, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        pool = torch.empty(B * pages, page, KH, d, device="cuda", dtype=torch.bfloat16).permute(0, 2, 1, 3)
        return SdpaFwdDslSm100(
            sample_q=q,
            sample_k=pool,
            sample_v=pool,
            sample_o=torch.empty_like(q),
            seq_kv_lens_present=True,
            seq_q_lens_present=True,
            paged_page_size=page,
            paged_max_seq_len_kv=pages * page,
            **kw,
        )

    assert _api(128).check_support()
    with pytest.raises(NotImplementedError, match="D128/V128"):
        _api(96).check_support()
    with pytest.raises(NotImplementedError, match="gather stage"):
        _api(128, cga=2).check_support()


def _small_page_api(layout, d, s_q, page, *, d_v=None, cga=None, split_kv=None, B=3, H=8, KH=2, pages=24):
    """A standalone BF16 plan over ``page``-key pools, bottom-right causal, dense or compact-THD Q."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    d_v = d if d_v is None else d_v
    thd = layout == "thd"
    q_buf = torch.randn(B, s_q, H, d, device="cuda", dtype=torch.bfloat16)
    o_buf = torch.empty(B, s_q, H, d_v, device="cuda", dtype=torch.bfloat16)
    k_pool = torch.randn(B * pages, page, KH, d, device="cuda", dtype=torch.bfloat16)
    v_pool = torch.randn(B * pages, page, KH, d_v, device="cuda", dtype=torch.bfloat16)
    api = SdpaFwdDslSm100(
        sample_q=q_buf.transpose(1, 2),
        sample_k=k_pool.permute(0, 2, 1, 3),
        sample_v=v_pool.permute(0, 2, 1, 3),
        sample_o=o_buf.transpose(1, 2),
        is_causal=True,
        causal_bottom_right=True,
        seq_kv_lens_present=True,
        seq_q_lens_present=not thd,
        thd=thd,
        max_total_seq_len_q=B * s_q if thd else None,
        paged_page_size=page,
        paged_max_seq_len_kv=pages * page,
        cga=cga,
        split_kv=split_kv,
    )
    return api, q_buf, o_buf, k_pool, v_pool


@pytest.mark.L0
@pytest.mark.parametrize("page", [1, 2, 4, 16])
def test_paged_adapter_small_pages_decline_the_unsplit_thd_multi_q(page):
    """Unsplit THD D128 at one CTA lowers onto the multi-Q body, whose K / V loads are page-sized TMA boxes: pages of 1 / 2 / 4
    keys decline, page 16 is the control."""
    api = _small_page_api("thd", 128, 64, page, cga=1, split_kv=1)[0]
    if page == 16:
        assert api.check_support()
        return
    with pytest.raises(NotImplementedError, match="gather stage"):
        api.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("page", [1, 2, 4])
def test_paged_adapter_small_pages_keep_the_d128_envelope_swap_ab(page):
    """Dense D96 with one query row lowers onto the swap-AB decode body, whose gather predicates each column: accepted."""
    api = _small_page_api("dense", 96, 1, page)[0]
    assert api.check_support()
    from cudnn.sdpa.fwd.api_dsl import _SM100_DECODE_KERNEL_FILES, _sm100_kernel_choice

    assert _sm100_kernel_choice(api.flavor, api.template_params())[0] == _SM100_DECODE_KERNEL_FILES[(256, 256)]


SMALL_PAGE_MATRIX_D = {"d64": (64, 64), "d96": (96, 96), "d128": (128, 128), "d192": (192, 128), "d256": (256, 256)}


@pytest.mark.L1
@pytest.mark.parametrize("s_q", [1, 4, 64])
@pytest.mark.parametrize("dims", list(SMALL_PAGE_MATRIX_D))
@pytest.mark.parametrize("layout", ["dense", "thd"])
def test_paged_adapter_small_pages_admission_matrix(layout, dims, s_q):
    """Every standalone plan accepted at pages of 1 / 2 / 4 keys (any CGA / split request) runs and matches the reference with
    K and V on independent page orders and NaN in every page no table slot reaches; every decline is a support error."""
    from cudnn.sdpa.fwd.api_dsl import _sm100_kernel_choice

    d, d_v = SMALL_PAGE_MATRIX_D[dims]
    B, H, KH, pages = 3, 8, 2, 160
    accepted = []
    for page in (1, 2, 4):
        lens = [s_q + 5, s_q + 77, s_q]
        for cga in (None, 1, 2):
            for split_kv in (None, 2):
                api, q_buf, o_buf, k_pool, v_pool = _small_page_api(layout, d, s_q, page, d_v=d_v, cga=cga, split_kv=split_kv, B=B, H=H, KH=KH, pages=pages)
                try:
                    api.check_support()
                except (NotImplementedError, ValueError):
                    continue
                body = _sm100_kernel_choice(api.flavor, api.template_params())[0]
                torch.manual_seed(page)
                n_live = [-(-n // page) for n in lens]
                tables = []
                for pool in (k_pool, v_pool):
                    perm = torch.randperm(B * pages, device="cuda")
                    table = torch.empty(B, pages, dtype=torch.int32, device="cuda")
                    live = torch.zeros(B * pages, dtype=torch.bool, device="cuda")
                    cur = 0
                    for b, n in enumerate(n_live):
                        table[b, :n] = perm[cur : cur + n].to(torch.int32)
                        live[perm[cur : cur + n]] = True
                        cur += n
                    table[:, :] = torch.where(
                        torch.arange(pages, device="cuda").view(1, -1) < torch.tensor(n_live, device="cuda").view(-1, 1), table, perm[cur].to(torch.int32)
                    )
                    pool[~live] = float("nan")
                    tables.append(table)
                api.compile()
                ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device="cuda", dtype=torch.uint8)
                o_buf.fill_(float("nan"))
                seq_kv = torch.tensor(lens, dtype=torch.int32, device="cuda")
                seq_q = torch.full((B,), s_q, dtype=torch.int32, device="cuda")
                thd = layout == "thd"
                ragged = {}
                if api.thd_decode_leg:
                    # The decode tile's ragged-Q leg takes each sequence's first token row.
                    starts = torch.arange(B + 1, dtype=torch.int32, device="cuda").view(B + 1, 1, 1, 1) * s_q
                    ragged = dict(ragged_q=starts, ragged_o=starts)
                api.execute(
                    q_buf.view(-1, H, d) if thd else q_buf.transpose(1, 2),
                    k_pool.permute(0, 2, 1, 3),
                    v_pool.permute(0, 2, 1, 3),
                    o_buf.view(-1, H, d_v) if thd else o_buf.transpose(1, 2),
                    seq_kv_lens=seq_kv,
                    seq_q_lens=seq_q,
                    block_table=tables[0],
                    block_table_v=tables[1],
                    workspace=ws,
                    **ragged,
                )
                torch.cuda.synchronize()
                v_aligned = torch.zeros_like(v_pool)
                for b, n in enumerate(n_live):
                    v_aligned[tables[0][b, :n].long()] = v_pool[tables[1][b, :n].long()]
                ref, _ = _ref_rows(q_buf.transpose(1, 2), k_pool, v_aligned, tables[0], seq_kv, False, 1.0 / math.sqrt(d), causal_br=True)
                got = o_buf.transpose(1, 2).float()
                tag = f"{layout} {dims} s_q {s_q} page {page} cga {cga} split {split_kv}: {body}"
                assert not torch.isnan(got).any(), tag
                torch.testing.assert_close(got, ref, atol=2e-2, rtol=0, msg=lambda m: f"{tag}\n{m}")
                accepted.append(tag)
    print("\n".join(["accepted:"] + accepted))


@pytest.mark.L0
@pytest.mark.parametrize("body, s_q", [("d256_swap_ab", 1), ("d128_single_q", 64)])
def test_paged_graph_small_pages_under_warm_stress(body, s_q):
    """Page 1: the gather warps refill the K / V ring many times per CTA. Warm launches and launches behind a shared-memory
    poison store the bytes the same plan stores at page 16."""
    import re

    import warm_stress

    lens = [2048, 1999, 1024, 777, 2047, 1500, 64, 2048] * (8 if s_q == 1 else 4)
    (ref_g, ref_vp, ref_o), (g, vp, o) = _small_page_pair(128, 1, s_q, lens)
    index = next((i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(f"sdpa_fwd_sm100_{body}")), None)
    assert index is not None, [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    name = g.get_plan_name_at_index(index)
    engine, knobs = g.get_engine_and_knobs_at_index(index)
    ref_g.create_execution_plan(engine, knobs)
    want = _execute(ref_g, ref_vp, ref_o, len(ref_g.plans) - 1)
    _execute(g, vp, o, index)
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    knob = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", name)}
    B, H, KH = len(lens), o.shape[1], 8
    rows = s_q * (H // KH if knob["PACK_GQA"] else 1)
    case = warm_stress.StressCase(
        name=f"non-BI page-1 gather ({name}, S_q {s_q})",
        launch=lambda: g.execute(vp, ws),
        outputs={"o": o.transpose(1, 2)},
        thread_blocks=B * (KH if knob["PACK_GQA"] else H) * -(-rows // knob["TILE_M"]) * knob["SPLIT_KV"],
        refills_per_launch=2 * (KH if knob["PACK_GQA"] else H) * -(-rows // knob["TILE_M"]) * sum(-(-n // knob["TILE_N"]) for n in lens),
        reference={"o": want.transpose(1, 2).contiguous()},
    )
    warm_stress.assert_warm_stress(case)


# --- decode-shaped launches on the graph path ---------------------------------
#
# S_q * PACK_G <= 128 live Q rows per (batch, packed head) unit: the heuristics
# lead with cga1 -- the d128 decode tile, one CTA per unit (PR #1094) -- on the
# plain scheduler (heuristics._auto_sched_cga / _sched_points); past that, up
# to one cga2 cluster (512 rows), the prefill tile leads on the plain scheduler
# too. These are graph-path runs under paged loads, PackGQA, the bottom-right /
# sliding-window masks and the split model's small-batch choices on either tile;
# test_sdpa_fwd_decode_d128_sm100.py pins the decode tile's own selection.


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_paged_graph_decode_shaped_leads_with_cga1(hnd, page_size):
    """FlashInfer-shaped decode (GQA 32:2, S_q=1, mixed lengths incl. 0 / 1 / a
    page boundary / a tile boundary + 1): the lead plan is the decode tile (cga1)
    + PackGQA on the plain scheduler, Stats out, at every page size."""
    plan = _run_graph(8, 32, 2, D, page_size, -(-4096 // page_size), [4096, 77, 0, 1, 1024, 2000, 4095, 129], hnd, stats=True, want_cga=1)
    assert plan.knobs.pack_gqa is True and plan.knobs.sched_policy == 0, plan.knobs


@pytest.mark.L0
@pytest.mark.parametrize("pack_gqa", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("s_q,window_left", [(2, None), (4, None), (8, 300), (8, 1)], ids=["mtp2", "mtp4", "mtp8_swa300", "mtp8_swa1"])
def test_paged_graph_mtp_bottom_right_cga1(s_q, window_left, pack_gqa):
    """MTP: S_q in [2, 8] bottom-right causal (+ a left sliding window) over the
    paged cache, GQA 32:4, lengths below S_q included (keyless rows are O := 0 /
    LSE := -inf). Both PackGQA legs fit one decode tile (64 packed / 8 unpacked
    rows per unit) and run at cga1 on the plain scheduler."""
    plan = _run_graph(
        6,
        32,
        4,
        D,
        16,
        256,
        [4096, 3, 0, 1, 1000, 4095],
        hnd=False,
        stats=True,
        s_q=s_q,
        causal_br=True,
        window_left=window_left,
        want_cga=1,
        pack_gqa=pack_gqa,
    )
    assert plan.knobs.pack_gqa is pack_gqa and plan.knobs.sched_policy == 0, plan.knobs


@pytest.mark.L0
def test_paged_graph_group_not_dividing_tile_packs_whole_cga1():
    """H/H_kv = 3 shares no factor with the 128-row tile. Its three rows fit the
    paged D128 swap-AB tile's live columns, so the whole group packs into one
    cga1 unit there (a group with a common factor packs its largest divisor on
    the 128-row tile -- partial PackGQA, test_paged_graph_partial_pack_gqa)."""
    plan = _run_graph(4, 24, 8, D, 16, 64, [1000, 1, 0, 1024], hnd=True, dtype=torch.bfloat16, stats=True, want_cga=1)
    assert plan.knobs.pack_gqa is True, plan.knobs


@pytest.mark.L0
def test_paged_graph_prefill_shaped_keeps_cga2():
    """Past one decode tile's 128 rows (S_q=300, MHA) the paged prefill stays on
    the cga2 prefill tile."""
    _run_graph(2, 4, 4, D, 16, 32, [500, 128], hnd=False, s_q=300, want_cga=2)


def _sm_count():
    """SM count of the current device, from the owner the heuristics GPU test
    reads too (test_sdpa_fwd_heuristics's split_kv-by-name case)."""
    from cudnn._device import device_info

    return device_info(torch.cuda.current_device()).sm_count


# The cc 10.0 SM counts the split tests plan for whatever GPU runs them: a 68-SM part, B200 (148; the split model has its own
# decode constants there) and GB200 (152). Planning is host-only, so every lane covers each part's model.
_SM100_SPLIT_PARTS = (68, 148, 152)


def _lead_knobs(B, H, KH, s_kv, *, s_q=1, causal_br=False, dtype=torch.float16, page_size=16, device_cc=None, sm_count=None):
    """The knobs the heuristics lead with for this paged graph: ``recommend`` fed the graph's facts, on the
    given part (default: the device running the test)."""
    import cudnn
    from cudnn.sdpa.fwd.heuristics import recommend
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    facts = SdpaGraphFacts(
        b=B,
        h_q=H,
        h_kv=KH,
        s_q=s_q,
        s_kv=s_kv,
        d_qk=D,
        d_v=D,
        dtype=cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16,
        causal=causal_br,
        bottom_right=causal_br,
        padded=True,
        has_paged_kv=True,
        page_size=page_size,
        wants_stats=True,
        device_cc=device_cc or torch.cuda.get_device_capability(),
        device_sm_count=sm_count or _sm_count(),
    )
    plans = recommend("A", facts, {name: i for i, name in enumerate(half_engine_names())})
    assert plans, "the f16 row must serve this graph"
    return plans[0].knobs


def _device_lead_split(B, H, KH, s_kv, **kw):
    """The KV split the heuristics lead with for this paged graph ON THIS DEVICE. A split is a wave-count decision, so the
    graph tests below run whatever the device leads with and check properties of the lead on each part, not one part's
    number."""
    return _lead_knobs(B, H, KH, s_kv, **kw).split_kv


@pytest.mark.L0
@pytest.mark.parametrize("s_q,cga", [(64, 2), (16, 1)], ids=["chunk64_prefill_tile", "chunk16_decode_tile"])
def test_paged_graph_small_batch_chunk_splits_only_where_the_combine_is_cheap(s_q, cga):
    """b=8, GQA 32:8 (PACK_G=4), bottom-right causal over a 4k paged cache. The S_q=16 chunk (64 rows per unit) rides the
    decode tile; the S_q=64 chunk (256 rows, one cga2 cluster) rides the prefill tile on the plain scheduler -- the
    one-cluster rule -- and its split pays four times the combine rows. On every SM100 part the S_q=64 chunk therefore
    never splits more than the S_q=16 one. Both run the device's lead under the sync-debug guard and check every row,
    keyless ones included."""
    for sms in _SM100_SPLIT_PARTS:
        chunk = {q: _device_lead_split(8, 32, 8, 4096, s_q=q, causal_br=True, device_cc=(10, 0), sm_count=sms) for q in (16, 64)}
        assert chunk[64] <= chunk[16], f"{sms} SMs: the cluster chunk splits more than the decode chunk: {chunk}"
    lead_split = _device_lead_split(8, 32, 8, 4096, s_q=s_q, causal_br=True)
    plan = _run_graph(
        8, 32, 8, D, 16, 256, [4096, 3000, 77, 0, 1, 4095, 129, 2048], hnd=False, stats=True, s_q=s_q, causal_br=True, want_cga=cga, lead_split=lead_split
    )
    assert plan.knobs.pack_gqa is True and plan.knobs.sched_policy == 0, plan.knobs


@pytest.mark.L0
@pytest.mark.parametrize("H,KH,s_kv", [(16, 2, 32768), (64, 4, 4096)], ids=["b1_16_2_32k", "b1_64_4_4k"])
def test_paged_graph_few_unit_long_kv_splits_to_the_latency_floor(H, KH, s_kv):
    """b=1 decode with two or four KV heads: the whole launch is a handful of decode-tile CTAs (cga1), so the wave model
    splits the KV loop across the idle SMs and stops where a finer split's partials cost the lone combine block more than
    the loop saves (choose_split_kv's COMBINE_FLOOR). On every SM100 part the lead splits, keeps the split grid within one
    wave, and never splits a twice-longer cache less. Runs the device's lead under the sync-debug guard and checks O and
    Stats against the fp32 gather reference."""
    for sms in _SM100_SPLIT_PARTS:
        knobs = _lead_knobs(1, H, KH, s_kv, dtype=torch.bfloat16, device_cc=(10, 0), sm_count=sms)
        longer = _device_lead_split(1, H, KH, 2 * s_kv, dtype=torch.bfloat16, device_cc=(10, 0), sm_count=sms)
        units = KH * -(-(H // KH) // knobs.tile_m)
        assert knobs.split_kv > 1, f"{sms} SMs: {units} units over {s_kv} keys left unsplit"
        assert units * knobs.split_kv <= sms, f"{sms} SMs: split {knobs.split_kv} of {units} units spills past one wave"
        assert longer >= knobs.split_kv, f"{sms} SMs: {2 * s_kv} keys split {longer}, fewer than {s_kv} keys' {knobs.split_kv}"
    lead_split = _device_lead_split(1, H, KH, s_kv, dtype=torch.bfloat16)
    plan = _run_graph(1, H, KH, D, 16, s_kv // 16, [s_kv], hnd=False, dtype=torch.bfloat16, stats=True, want_cga=1, lead_split=lead_split)
    assert plan.knobs.pack_gqa is True and plan.knobs.sched_policy == 0, plan.knobs


# --- kernel template, direct -----------------------------------------------
#
# What the graph path's heuristic would not choose on its own: forced split
# counts with EMPTY ranges (more splits than a short batch has tiles), cga1,
# and page sizes on both sides of the tile.  Mirrors test_sdpa_fwd_split_kv_sm100.


_KERNEL_FILES = {
    128: "d128_f16_multi_q/kernel.py",
    192: "d192_f16_multi_q/kernel.py",
    256: "d256_f16_lookahead/kernel.py",
    512: "d512_f16_role_split/kernel.py",
}


def _run_kernel(B, H, KH, P, max_pages, lens, hnd, splits, *, cta_mma=1, dtype=torch.float16, d=128, d_v=None, expect_pack_g=None):
    import cutlass
    import cuda.bindings.driver as cuda_driver

    from cudnn.frost.template_loader import load_template
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm100 import MAKE_CFG, TemplateParams, pack_gqa_group_size
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine as comb

    dev = "cuda"
    d_v = d if d_v is None else d_v
    G = H // KH
    # The d128 / d256 f16 kernels pack the largest divisor of G that divides the
    # 128-row tile (partial PackGQA); 1 means nothing packs and the unpacked path serves.
    pack = pack_gqa_group_size(G, 128, partial=True) > 1
    scale = 1.0 / math.sqrt(d)
    k_pool, v_pool, k_c, v_c, bt4 = _pools(B, KH, d, P, max_pages, hnd, dtype, d_v=d_v)
    bt = bt4.view(B, max_pages)
    q = torch.randn(B, 1, H, d, device=dev, dtype=dtype)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    # kernel view: [num_pages, page_size, H_kv, d] (a permutation of the container)
    k_view, v_view = k_c.permute(0, 2, 1, 3), v_c.permute(0, 2, 1, 3)

    path = os.path.join(os.path.dirname(os.path.abspath(api_dsl.__file__)), "kernels", "sm100", _KERNEL_FILES[d])
    params = TemplateParams(
        dtype_qkv=3 if dtype == torch.float16 else 2,
        seq_kv_lens_present=True,
        paged_kv=True,
        page_size=P,
        split_kv=splits,
        cta_mma=cta_mma,
        pack_gqa=pack,
        qh_per_kh=G if pack else 1,
    )
    if expect_pack_g is not None:
        cfg, _ = MAKE_CFG[d](params)
        assert cfg.PACK_G == expect_pack_g, f"PACK_G={cfg.PACK_G} for G={G}, expected {expect_pack_g}"
    mod = load_template(path, params, tag=f"paged_p{P}_s{splits}_c{cta_mma}_g{G if pack else 1}_{dtype}")
    # The pools' strides in the kernel's [num_pages, page_size, H_kv, d] order carry the layout (HND vs NHD).
    fn = mod.compile(d_qk=d, d_v=d_v, has_lse=True, lse_kind="dense", paged_hnd=k_view.stride(1) < k_view.stride(2))
    # Split partials are fp32 on SM100 (#891); the combine must be compiled for that width.
    from sdpa_split_partial_test_utils import _partial_kwargs, _partial_o_dtype, _partial_tag

    o_p = torch.zeros(splits * B, 1, H, d_v, device=dev, dtype=_partial_o_dtype(splits, dtype))
    lse_p = torch.zeros(splits * B, H, 1, device=dev, dtype=torch.float32)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    launch_f16(
        fn,
        q,
        k_view,
        v_view,
        o_p,
        lse_p,
        torch.zeros(H, dtype=torch.float32, device=dev),
        seq_lens,
        torch.zeros(1, dtype=torch.int64, device=dev),
        (B, H, KH, 1, 0, 0),
        cutlass.Float32(scale * math.log2(math.e)),
        cutlass.Int32(0),
        0,  # seq_q_lens_addr: no per-batch Q lengths
        **_partial_kwargs(splits, o_p),
        block_table_tensor=bt,
        block_table_v_tensor=bt,
        page_size=P,
        stream=stream,
        host=mod._host,
    )
    if splits == 1:
        o_out, lse_out = o_p, lse_p
    else:
        o_out = torch.zeros(B, 1, H, d_v, device=dev, dtype=dtype)
        lse_out = torch.zeros(B, H, 1, device=dev, dtype=torch.float32)
        cfn = positional_entry(comb.compile_ptr(dtype_o="f16" if dtype == torch.float16 else "bf16", has_lse=True, dtype_partial=_partial_tag(splits, dtype)))
        cfn(o_p.data_ptr(), lse_p.data_ptr(), o_out.data_ptr(), lse_out.data_ptr(), (B, H, 1, d_v), splits, o_out.stride(), lse_out.stride(), int(stream))
    torch.cuda.synchronize()
    ref_o, ref_lse = _ref(q[:, 0], k_pool, v_pool, bt, seq_lens, hnd, scale)
    live = seq_lens > 0
    torch.testing.assert_close(o_out[:, 0].float(), ref_o, atol=2e-2 if dtype == torch.float16 else 1e-1, rtol=0)
    torch.testing.assert_close(lse_out.view(B, H)[live], ref_lse[live], atol=5e-3, rtol=0)


@pytest.mark.L0
@pytest.mark.parametrize("page_size", [8, 32, 64, 256])
def test_paged_kernel_page_sizes(page_size):
    """Pages narrower than the tile (several row boxes per tile) and wider than it
    (one box inside the page, runtime row offset)."""
    _run_kernel(2, 8, 2, page_size, -(-1100 // page_size), [1000, 77], hnd=page_size == 256, splits=2, cta_mma=2)


@pytest.mark.L0
def test_paged_kernel_uncached_compile(monkeypatch):
    """The direct launch with the compiled cache off, where ``mod.compile`` returns the DSL's in-process callable."""
    uncached_compile(monkeypatch)
    _run_kernel(2, 8, 2, 8, -(-1100 // 8), [1000, 77], hnd=False, splits=2, cta_mma=2)


@pytest.mark.L0
@pytest.mark.parametrize("splits", [2, 8])
def test_paged_kernel_forced_splits_empty_ranges_cga1(splits):
    """3 batches x 8 heads x 8 splits = 192 CTAs > SM count with [4000, 1, 129]:
    empty split ranges interleaved with live tiles under the persistent scheduler
    at cga1 — the Q/O-alias parity regression this PR fixed (see
    test_split_kv_cga1_empty_splits_multiwave for the dense twin)."""
    _run_kernel(3, 8, 8, 128, 33, [4000, 1, 129], hnd=True, splits=splits, cta_mma=1)


@pytest.mark.L0
@pytest.mark.parametrize("page_size", [16, 128])
def test_paged_kernel_d256(page_size):
    """The d256 (Qwen) f16 flavor carries the same PAGED_KV specialization: cga2
    (K box = 64 rows per CTA), forced 4 splits with one empty range."""
    _run_kernel(2, 8, 2, page_size, -(-1100 // page_size), [1000, 77], hnd=page_size == 16, splits=4, cta_mma=2, d=256)


@pytest.mark.L0
@pytest.mark.parametrize("page_size", [16, 64, 128])
def test_paged_kernel_d512(page_size):
    """The d512 (DSv4) f16 flavor carries the same PAGED_KV specialization on its
    role-split loader: cga4x1 (K box = 64 rows per sub-group-0 CTA, V box = the
    128-row tile over each sub-group-1 CTA's 256 d_v columns), forced 4 splits
    with one empty range."""
    _run_kernel(2, 8, 2, page_size, -(-1100 // page_size), [1000, 77], hnd=page_size == 16, splits=4, cta_mma=2, d=512)


@pytest.mark.L0
@pytest.mark.parametrize("page_size,cta_mma,splits", [(16, 2, 4), (128, 2, 4), (32, 1, 1)], ids=["p16_cga2_split4", "p128_cga2_split4", "p32_cga1"])
def test_paged_kernel_d192_d128(page_size, cta_mma, splits):
    """The d192x128 f16 flavor's PAGED_KV specialization: a 192-wide K pool (three
    128 B D-subtiles per box) and a 128-wide V pool (two) behind separate block
    tables; cga2 (K box = 64 rows per CTA) with 4 forced splits and one empty
    range, and cga1 (K box = 128 rows, STAGES_KV=1) unsplit — d192 split-KV is
    cga2-only by its config rule."""
    _run_kernel(2, 8, 2, page_size, -(-1100 // page_size), [1000, 77], hnd=page_size == 16, splits=splits, cta_mma=cta_mma, d=192, d_v=128)


@pytest.mark.L0
@pytest.mark.parametrize(
    "h,kh,pack_g,d",
    [(6, 2, 1, 128), (10, 2, 1, 128), (24, 2, 4, 128), (12, 2, 2, 128), (24, 2, 4, 256), (256, 1, 128, 128)],
    ids=["g3_unpacked", "g5_unpacked", "g12_packs4", "g6_packs2", "g12_packs4_d256", "g256_packs128"],
)
def test_paged_kernel_gqa_group_not_dividing_tile(h, kh, pack_g, d):
    """A GQA group with no factor in common with the 128-row tile (G=3, G=5) runs
    unpacked (PACK_G = 1); one that shares a factor packs its largest divisor of
    the tile (G=12 -> 4 heads per token row-group, G=6 -> 2) on the d128 and d256
    f16 flavors -- partial PackGQA, ``CfgD128.PACK_G`` / ``CfgD256.PACK_G``.  A
    group LARGER than the tile (256/1 MQA) packs the whole tile, 128 heads of one
    token, two packed heads per KV head -- the G=128 geometry plus the
    PACKED_HEADS_PER_KV division; declined before partial packing."""
    _run_kernel(2, h, kh, 16, 8, [50, 128], hnd=False, splits=1, cta_mma=2, d=d, expect_pack_g=pack_g)


@pytest.mark.L0
def test_paged_adapter_default_width_follows_the_graph_rule():
    """The standalone adapter with no ``cga`` requested defaults to the graph
    heuristics' width (heuristics.select_d128_auto_cga, fed the PACK_G its
    pack_gqa request implies): the decode tile (TILE_CGA_M=1) for a unit of
    S_q * PACK_G <= 128 rows, the cga2 prefill pipeline past it; a requested
    width is honored verbatim. Keeps the adapter and the row's plan lists in
    lockstep (test_paged_adapter_cuda_graph_replay_no_host_sync below then
    runs that default -- the decode tile with a 4-way split -- end to end)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, KH, P, max_pages = 2, 4, 16, 32
    dev, dtype = "cuda", torch.float16
    _, _, k_c, v_c, _ = _pools(B, KH, D, P, max_pages, False, dtype, seed=2)

    def cta_mma(s_q, h, **kw):
        q = torch.empty(B, s_q, h, D, device=dev, dtype=dtype).transpose(1, 2)
        o = torch.empty(B, s_q, h, D, device=dev, dtype=dtype).transpose(1, 2)
        lse = torch.empty(B, h, s_q, device=dev, dtype=torch.float32)
        api = SdpaFwdDslSm100(
            sample_q=q,
            sample_k=k_c,
            sample_v=v_c,
            sample_o=o,
            sample_lse=lse,
            seq_kv_lens_present=True,
            seq_q_lens_present=True,
            paged_page_size=P,
            paged_max_seq_len_kv=max_pages * P,
            **kw,
        )
        api.check_support()
        return api.template_params().cta_mma

    assert cta_mma(1, 16, pack_gqa=True) == 1, "S_q=1, G=4 packed: 4 rows -- the decode tile"
    assert cta_mma(1, 16) == 1, "unpacked: one row per head -- the decode tile"
    assert cta_mma(32, 16, pack_gqa=True) == 1, "32 * 4 = 128 rows: exactly one decode tile"
    assert cta_mma(33, 16, pack_gqa=True) == 2, "33 * 4 = 132 rows overflow it: the prefill pipeline"
    assert cta_mma(33, 16) == 1, "... while 33 unpacked rows per head still fit one decode tile"
    assert cta_mma(300, 4) == 2, "S_q=300 MHA: the prefill pipeline"
    assert cta_mma(1, 16, pack_gqa=True, cga=2) == 2, "a requested width is honored verbatim"


@pytest.mark.L0
def test_paged_adapter_cuda_graph_replay_no_host_sync():
    """The adapter's execute path captured once at fixed B; seq_lens CONTENT
    changes between replays.  ``set_sync_debug_mode("error")`` around the
    captured execute makes any blocking D2H raise (python/cudnn/AGENTS.md
    Rule 3).  The mode is armed INSIDE the capture context: torch's own
    ``CUDAGraph.capture_begin`` / ``capture_end`` synchronize the device, and
    arming it outside them raises on torch's sync, not on the adapter's, and
    leaves the stream capturing with no way to end it (an unusable context)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, max_pages = 8, 16, 4, 16, 64
    dev, dtype = "cuda", torch.float16
    k_pool, v_pool, k_c, v_c, bt4 = _pools(B, KH, D, P, max_pages, False, dtype, seed=1)
    bt = bt4.view(B, max_pages)
    q_gpu = torch.randn(B, 1, H, D, device=dev, dtype=dtype).transpose(1, 2)
    o_gpu = torch.empty(B, 1, H, D, device=dev, dtype=dtype).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)
    seq_lens = torch.full((B,), 1000, dtype=torch.int32, device=dev)
    seq_q = torch.ones(B, dtype=torch.int32, device=dev)
    api = SdpaFwdDslSm100(
        sample_q=q_gpu,
        sample_k=k_c,
        sample_v=v_c,
        sample_o=o_gpu,
        sample_lse=lse,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        paged_page_size=P,
        paged_max_seq_len_kv=max_pages * P,
        split_kv=4,
        pack_gqa=True,
    )
    api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        api.execute(q_gpu, k_c, v_c, o_gpu, lse_tensor=lse, seq_kv_lens=seq_lens, seq_q_lens=seq_q, block_table=bt, workspace=ws)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    try:
        with torch.cuda.graph(g, stream=s):
            torch.cuda.set_sync_debug_mode("error")
            try:
                api.execute(q_gpu, k_c, v_c, o_gpu, lse_tensor=lse, seq_kv_lens=seq_lens, seq_q_lens=seq_q, block_table=bt, workspace=ws)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync_mode)
        scale = 1.0 / math.sqrt(D)
        for new_lens in ([5, 1024, 77, 128, 129, 1, 512, 1000], [1024] * B, [0, 1, 2, 3, 4, 5, 6, 7]):
            seq_lens.copy_(torch.tensor(new_lens, dtype=torch.int32))
            g.replay()
            torch.cuda.synchronize()
            ref_o, ref_lse = _ref(q_gpu[:, :, 0, :], k_pool, v_pool, bt, seq_lens, False, scale)
            live = seq_lens > 0
            torch.testing.assert_close(o_gpu[:, :, 0, :].float(), ref_o, atol=2e-2, rtol=0)
            torch.testing.assert_close(lse.view(B, H)[live], ref_lse[live], atol=5e-3, rtol=0)
    finally:
        g.reset()


# --- THD (ragged) queries over a paged cache: chunked prefill -----------------


def _ref_thd_sequence(q_seq, k_pool, v_pool, pages, L, hnd, scale, causal_window=None, v_hnd=None):
    """One packed sequence's rows against its own pages: ``q_seq`` [S_q, H, d],
    ``pages`` that sequence's block-table row, ``L`` its live KV length.  Full
    attention over the L keys, or (``causal_window`` = W) top-left causal with a
    left window -- row r sees keys r - W <= j <= r.  Returns O [S_q, H, D_v] fp32."""
    v_hnd = hnd if v_hnd is None else v_hnd
    S_q, H, d = q_seq.shape
    KH = k_pool.shape[1] if hnd else k_pool.shape[2]
    P = k_pool.shape[2] if hnd else k_pool.shape[1]
    D_v = v_pool.shape[-1]
    idx = pages[: (L + P - 1) // P].long()
    k, v = k_pool[idx], v_pool[idx]
    if hnd:
        k = k.permute(0, 2, 1, 3)
    if v_hnd:
        v = v.permute(0, 2, 1, 3)
    k = k.reshape(-1, KH, d)[:L].repeat_interleave(H // KH, dim=1).float()
    v = v.reshape(-1, KH, D_v)[:L].repeat_interleave(H // KH, dim=1).float()
    s = torch.einsum("qhd,lhd->hql", q_seq.float(), k) * scale
    if causal_window is not None:
        r = torch.arange(S_q, device=s.device).view(-1, 1)
        j = torch.arange(L, device=s.device).view(1, -1)
        s = s.masked_fill((j > r) | (j < r - causal_window), float("-inf"))
    return torch.einsum("hql,lhd->qhd", torch.softmax(s, -1), v)


def _run_thd_graph(dims, hnd, *, q_lens, kv_lens, H=8, KH=2, P=16, max_pages=20, causal_window=None, pack_gqa=None, v_hnd=None, arch="sm100"):
    """Ragged Q/O (packed [T, H, D] storage + ragged offsets, per-sequence
    ``seq_len_q``) attending K/V page pools through block tables, optionally under
    top-left causal + a left window of ``causal_window`` keys.  Checks every packed
    row against the fp32 reference; returns the pinned plan."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from cudnn.sdpa.fwd.engines import engine_name

    dev, dtype = "cuda", torch.float16
    d, d_v = dims
    B, T, S_max = len(q_lens), sum(q_lens), max(q_lens)
    cu = [0]
    for s in q_lens:
        cu.append(cu[-1] + s)
    scale = 1.0 / math.sqrt(d)
    k_pool, v_pool, k_c, v_c, bt = _pools(B, KH, d, P, max_pages, hnd, dtype, d_v=d_v, v_hnd=v_hnd)
    torch.manual_seed(7)
    q_pk = torch.randn(T, H, d, device=dev, dtype=dtype)
    stride = (S_max * H * d, d, H * d, 1)
    o_stride = (S_max * H * d_v, d_v, H * d_v, 1)
    q_stor = torch.zeros(B * S_max * H * d, device=dev, dtype=dtype)
    q_stor[: T * H * d] = q_pk.reshape(-1)
    q_gpu = q_stor.as_strided((B, H, S_max, d), stride)
    o_stor = torch.zeros(B * S_max * H * d_v, device=dev, dtype=dtype)
    o_gpu = o_stor.as_strided((B, H, S_max, d_v), o_stride)
    slq = torch.tensor(q_lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    slk = torch.tensor(kv_lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    ro = (torch.tensor(cu, dtype=torch.int64, device=dev) * H * d).view(B + 1, 1, 1, 1)
    o_ro = (torch.tensor(cu, dtype=torch.int64, device=dev) * H * d_v).view(B + 1, 1, 1, 1)

    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=cudnn.data_type.HALF, name="q")
    k, v = g.tensor_like(k_c), g.tensor_like(v_c)
    tk, tv = g.tensor_like(bt), g.tensor_like(bt)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)
    qro, oro = g.tensor_like(ro), g.tensor_like(o_ro)
    tq.set_ragged_offset(qro)
    # cuDNN's sliding_window_length counts the diagonal: offset W == length W + 1.
    band = {} if causal_window is None else dict(use_causal_mask=True, sliding_window_length=causal_window + 1)
    o, _ = g.sdpa(
        name="sdpa",
        q=tq,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=scale,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_pages * P,
        **band,
    )
    o.set_output(True).set_dim([B, H, S_max, d_v]).set_stride(list(o_stride))
    o.set_ragged_offset(oro)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    plan = select_engine(g, half_engine_names(arch), pack_gqa=pack_gqa)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    torch.cuda.set_sync_debug_mode("error")
    try:
        g.execute({tq: q_gpu, k: k_c, v: v_c, tk: bt, tv: bt, sq_t: slq, sk_t: slk, qro: ro, oro: o_ro, o: o_gpu}, ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    o_out = o_stor[: T * H * d_v].reshape(T, H, d_v).float()
    assert not torch.isnan(o_out).any(), "NaN in O"
    for b in range(B):
        ref_o = _ref_thd_sequence(q_pk[cu[b] : cu[b + 1]], k_pool, v_pool, bt.view(B, max_pages)[b], kv_lens[b], hnd, scale, causal_window, v_hnd=v_hnd)
        torch.testing.assert_close(o_out[cu[b] : cu[b + 1]], ref_o, atol=2e-2, rtol=0)
    return plan


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("dims", [(128, 128), (192, 128), (512, 512)], ids=["d128", "d192x128", "d512"])
def test_paged_graph_thd_queries(dims, hnd):
    """Ragged Q/O (packed [T, H, D] storage + ragged offsets, per-sequence
    ``seq_len_q``) attending K/V page pools through block tables: each sequence's
    q tokens see its own live KV pages. Only Q/O are ragged — the pools are
    ordinary dense tensors — and the THD scheduler walks the Q units while the
    KV side comes from ``seq_len_kv`` + the tables. On d192x128 and d512 the THD
    setup kernel skips the packed-total K/V descriptor clamp (pool-shaped
    descriptors); d512 runs the role-split flavor's THD path over pools."""
    _run_thd_graph(dims, hnd, q_lens=[37, 130, 5], kv_lens=[300, 77, 129])


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("heads", [(32, 8), (48, 8), (96, 8)])
def test_paged_graph_thd_pack_gqa(hnd, heads):
    """Explicit packed prefill over both page layouts, including partial groups."""
    plan = _run_thd_graph((128, 128), hnd, q_lens=[257, 130, 5], kv_lens=[300, 77, 129], H=heads[0], KH=heads[1], pack_gqa=True)
    assert plan.knobs.pack_gqa is True


# Left-window offset W for the THD + causal cases below.  Wide enough that the
# d192 kernel's one-sided band geometry holds at both cgas (_SWA_ONE_SIDED_GEOMETRY:
# W >= TILES_Q * TOKENS_PER_TILE * CTA_MMA + TILE_N - 2 = 2 * 128 * 2 + 126 = 638 at
# cga2; THD-varlen never packs GQA, so TOKENS_PER_TILE is the full tile), i.e. the
# DENSE THD twin of each case would take the predecoded scheduler.
_THD_SWA_W = 640


@pytest.mark.L0
@pytest.mark.parametrize("heads", [(8, 2), (8, 8)], ids=["gqa", "mha"])
def test_paged_graph_thd_queries_causal_left_window(heads):
    """THD queries over d192x128 pools under top-left causal + a wide left window.
    Dense THD with this band takes the d192 kernel's predecoded scheduler
    (_PREDECODE_THD_SWA_SEGMENTS: the TMA-LDG warp's next-tile KV bounds come from
    decoded SMEM, no eff_seqlen_kv re-resolve on the back-edge); PAGED_KV folds
    it off because the paged loader needs the live page count for every tile, so
    this band walks the plain decode path the d128 / d256 flavors use.  The window
    bites (one sequence longer than W), one sequence has more Q rows than keys,
    and every row keeps at least one key (no dead rows).  GQA rides unpacked:
    the config offers no PackGQA under THD-varlen."""
    H, KH = heads
    _run_thd_graph((192, 128), True, H=H, KH=KH, max_pages=57, q_lens=[900, 130, 45], kv_lens=[850, 200, 45], causal_window=_THD_SWA_W)


@pytest.mark.L0
@pytest.mark.parametrize("cta_mma", [2, 1], ids=["cga2", "cga1"])
def test_paged_kernel_d192_thd_swa_predecode_folds_off(cta_mma):
    """The d192 template's THD + causal + wide-left-window scheduler
    (_PREDECODE_THD_SWA_SEGMENTS) is compiled in for the dense THD flavor and
    folded off under PAGED_KV at the same band -- pinned on the module constants
    so an edit cannot re-enable the predecoded back-edge over pools (d192-only
    interplay: the d128 / d256 flavors have no predecoded THD + SWA path)."""
    from cudnn.frost.template_loader import load_template
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams

    path = os.path.join(os.path.dirname(os.path.abspath(api_dsl.__file__)), "kernels", "sm100", _KERNEL_FILES[192])
    common = dict(dtype_qkv=3, seq_kv_lens_present=True, thd_varlen=True, window_right=0, window_left=_THD_SWA_W, cta_mma=cta_mma)
    dense = load_template(path, TemplateParams(**common), tag=f"thd_swa_dense_c{cta_mma}")
    paged = load_template(path, TemplateParams(paged_kv=True, page_size=16, **common), tag=f"thd_swa_paged_c{cta_mma}")
    assert dense._SWA_ONE_SIDED_GEOMETRY and paged._SWA_ONE_SIDED_GEOMETRY, "the band must be one-sided at this width, or nothing is pinned"
    assert dense._PREDECODE_THD_SWA_SEGMENTS, "dense THD at this band takes the predecoded scheduler"
    assert not paged._PREDECODE_THD_SWA_SEGMENTS, "PAGED_KV must fold the predecoded scheduler off (its back-edge never re-resolves eff_seqlen_kv)"


@pytest.mark.L0
def test_paged_graph_batch_innermost_block_table():
    """Block tables declared batch-innermost — strides (1, ., B, .) on the
    (B, 1, max_pages, 1) tensor, the layout test_mhas_v2's harness builds — bind
    as views: the table strides are part of the compile key, not a contract."""
    import cudnn
    import cudnn.sdpa  # noqa: F401

    dev, dtype = "cuda", torch.float16
    B, H, KH, P, max_pages = 3, 8, 2, 32, 12
    k_pool, v_pool, k_c, v_c, _ = _pools(B, KH, D, P, max_pages, False, dtype)
    num_pages = k_pool.shape[0]
    # linspace(...).reshape(max_pages, 1, B, 1).transpose(0, 2): batch stride 1, page stride B.
    bt = torch.randperm(num_pages, device=dev)[: B * max_pages].to(torch.int32).reshape(max_pages, 1, B, 1).transpose(0, 2)
    assert tuple(bt.stride()) == (1, B, B, 1) or bt.stride()[0] == 1
    q_gpu = torch.randn(B, 1, H, D, device=dev, dtype=dtype).transpose(1, 2)
    o_gpu = torch.empty(B, 1, H, D, device=dev, dtype=dtype).transpose(1, 2)
    lens = torch.tensor([300, 1, 384], dtype=torch.int32, device=dev)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v, tk, tv = g.tensor_like(q_gpu), g.tensor_like(k_c), g.tensor_like(v_c), g.tensor_like(bt), g.tensor_like(bt)
    slq = torch.ones(B, 1, 1, 1, dtype=torch.int32, device=dev)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(lens.view(B, 1, 1, 1))
    o, _ = g.sdpa(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=1.0 / math.sqrt(D),
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_pages * P,
    )
    o.set_output(True).set_dim(q_gpu.shape).set_stride(q_gpu.stride())
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, half_engine_names())
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    g.execute({q: q_gpu, k: k_c, v: v_c, tk: bt, tv: bt, sq_t: slq, sk_t: lens.view(B, 1, 1, 1), o: o_gpu}, ws)
    torch.cuda.synchronize()
    # The reference takes a row-major (B, max_pages) table: materialize the same ids.
    ref_o, _ = _ref(q_gpu[:, :, 0, :], k_pool, v_pool, bt.reshape(B, max_pages).contiguous(), lens, False, 1.0 / math.sqrt(D))
    torch.testing.assert_close(o_gpu[:, :, 0, :].float(), ref_o, atol=2e-2, rtol=0)


# --- per-tensor FP8 pools (sdpa_fp8) -----------------------------------------
#
# The same paged contract on the per-tensor FP8 node: E4M3/E5M2 page pools,
# scalar descale_q/k/v (scale_s/descale_s accepted and ignored), scale_o and an
# Amax_O output, served by ``sdpa_fwd_prefill_sm100_fp8`` through the d128 FP8
# kernel's PAGED_KV specialization (d64 rides its envelope).  The reference is
# sdpa.fp8_ref's kernel-mirroring softmax (fp64) over the pages gathered in torch.
# Dead pool pages -- every page no batch's live range names -- are NaN-filled so a
# kernel that dereferences a dead table slot instead of issuing the TMA-OOB page
# -1 poisons O visibly (0 * NaN == NaN).

_FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
_FP8_MAX = {"e4m3": 448.0, "e5m2": 57344.0}
_FP8_OUT = {"fp16": torch.float16, "bf16": torch.bfloat16, "e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
# The reference's P cast for every body but the swap-AB tile (whose own cast _ref_fp8 models): P * 2**4
# (as is past 128 dims in _ref_fp8) against a running max moved only past 4 log2 units, i.e.
# fp8_ref.compute_ref with s_scale = 2**(4 + 4) (2**(0 + 4) past 128 dims) and rescale_threshold=4. It approximates the kernels,
# whose cast scale (P_CAST_LOG2_SCALE) and lazy-rescale threshold (config_common.rescale_threshold)
# follow the dtype.
_FP8_P_CAST_LOG2_SCALE = 4.0
_FP8_RESCALE_THRESHOLD_LOG2 = 4.0


def _fp8_quant(x, in_key):
    fmax = _FP8_MAX[in_key]
    dq = (x.abs().amax().clamp_min(1e-8) / fmax).item()
    return (x / dq).clamp(-fmax, fmax).to(_FP8[in_key]), dq


def _fp8_cudnn_dtype(torch_dtype):
    import cudnn

    return {
        torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
        torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
        torch.float16: cudnn.data_type.HALF,
        torch.bfloat16: cudnn.data_type.BFLOAT16,
    }[torch_dtype]


def _pools_fp8(B, KH, d, P, max_pages, hnd, in_key, lens, seed=0, v_hnd=None, d_v=None, head_padding=False):
    """FP8 page pools + a scattered block table + per-tensor descales.  Returns
    (k_pool, v_pool, k_container, v_container, block_table[B, 1, max_pages, 1], dk, dv);
    the pools keep their storage layout, the containers are the graph's
    [num_pages, H_kv, page_size, D]-dim views.  Every pool page outside the live
    ranges of ``lens`` is NaN-filled (see the section note): the FROST kernel promises
    a TMA-OOB page -1 for every dead table slot, so a dereferenced dead slot poisons O."""
    torch.manual_seed(seed)
    dev = "cuda"
    num_pages = B * max_pages + 5
    v_hnd = hnd if v_hnd is None else v_hnd
    d_v = d if d_v is None else d_v
    k_width = max(256, d + 16) if head_padding else d
    v_width = max(256, d_v + 16) if head_padding else d_v
    v_shape = (num_pages, KH, P, v_width) if v_hnd else (num_pages, P, KH, v_width)
    shape = (num_pages, KH, P, k_width) if hnd else (num_pages, P, KH, k_width)
    k_pool, dk = _fp8_quant(torch.randn(*shape, device=dev) * 0.5, in_key)
    v_pool, dv = _fp8_quant(torch.randn(*v_shape, device=dev) * 0.5, in_key)
    if head_padding:
        k_pool[..., d:].fill_(float("nan"))
        v_pool[..., d_v:].fill_(float("nan"))
        k_pool, v_pool = k_pool[..., :d], v_pool[..., :d_v]
    bt = torch.randperm(num_pages, device=dev)[: B * max_pages].to(torch.int32).view(B, 1, max_pages, 1).contiguous()
    live = set()
    for b, L in enumerate(lens):
        live.update(bt[b, 0, : (L + P - 1) // P, 0].tolist())
    dead = [p for p in range(num_pages) if p not in live]
    if dead:
        dead_t = torch.tensor(dead, device=dev, dtype=torch.long)
        k_pool[dead_t] = float("nan")
        v_pool[dead_t] = float("nan")
    k_c = k_pool if hnd else k_pool.permute(0, 2, 1, 3)
    v_c = v_pool if v_hnd else v_pool.permute(0, 2, 1, 3)
    return k_pool, v_pool, k_c, v_c, bt, dk, dv


def _gather_pages_fp8(pool, block_table, lens, hnd, P, s_max):
    """pool -> dense [B, KH, s_max, D] fp8 (rows past each length zero-filled, as the
    reference's padding mask expects)."""
    B = block_table.shape[0]
    KH = pool.shape[1] if hnd else pool.shape[2]
    D = pool.shape[-1]
    out = torch.zeros(B, KH, s_max, D, device=pool.device, dtype=torch.float32)
    for b, L in enumerate(lens):
        if L == 0:
            continue
        pages = block_table[b, : (L + P - 1) // P].long()
        x = pool[pages]
        if hnd:
            x = x.permute(0, 2, 1, 3)  # -> [n, P, KH, D]
        out[b, :, :L] = x.reshape(-1, KH, D)[:L].float().permute(1, 0, 2)
    return out.to(pool.dtype)


def _ref_fp8(
    q8,
    k_pool,
    v_pool,
    block_table,
    seq_lens,
    hnd,
    scale,
    dq,
    dk,
    dv,
    in_key,
    s_q,
    s_max,
    *,
    diag_align=None,
    left_bound=None,
    right_bound=None,
    v_hnd=None,
    sinks=None,
    seq_q_lens=None,
    swap_ab=False,
):
    """q8 [B, s_q, H, D] fp8 (BSHD); pools in storage layout.  Returns (O [B, H, s_q, D_v]
    fp32, LSE [B, H, s_q] natural log) from sdpa.fp8_ref.compute_ref in fp64.  The band
    (``left_bound`` / ``right_bound``) and ``diag_align`` are the graph's own spelling;
    bottom-right anchors each batch's diagonal at its ``seq_lens`` entry. ``swap_ab``: the executed plan is the swap-AB tile, and
    the reference casts P as that tile does, P * 2**8 (E4M3, config_common.E4M3_P_CAST_LOG2_SCALE) or P * 2**4 (E5M2), against
    a running max that moves on every 128-key block; the tile's 16- and 32-column units move theirs on every pair of KV tiles
    and its 64-row body lazily (ROWS_LAZY_MAX_LOG2), so the max cadence is approximated.
    Otherwise P is cast as P * 2**4 (``_FP8_P_CAST_LOG2_SCALE``) up to 128 dims and as is above, against a running max moved
    only past ``_FP8_RESCALE_THRESHOLD_LOG2`` log2 units."""
    from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
    from sdpa.fp8_ref import compute_ref

    B = q8.shape[0]
    lens = seq_lens.tolist()
    P = k_pool.shape[2] if hnd else k_pool.shape[1]
    kd = _gather_pages_fp8(k_pool, block_table, lens, hnd, P, s_max)
    vd = _gather_pages_fp8(v_pool, block_table, lens, hnd if v_hnd is None else v_hnd, P, s_max)
    # compute_ref casts P * s_scale * 2**-threshold, so s_scale carries the threshold on top of the cast scale.
    if swap_ab:
        p_cast_log2_scale, threshold = (E4M3_P_CAST_LOG2_SCALE if in_key == "e4m3" else 4.0), 0.0
    else:
        p_cast_log2_scale = _FP8_P_CAST_LOG2_SCALE if max(q8.shape[-1], v_pool.shape[-1]) <= 128 else 0.0
        threshold = _FP8_RESCALE_THRESHOLD_LOG2
    s_scale = 2.0 ** (p_cast_log2_scale + threshold)
    o, lse, _ = compute_ref(
        q8,
        kd.transpose(1, 2),
        vd.transpose(1, 2),
        attn_scale=scale,
        q_descale=dq,
        k_descale=dk,
        v_descale=dv,
        s_scale=s_scale,
        s_descale=1.0 / s_scale,
        torch_itype=_FP8[in_key],
        torch_otype=torch.float16,
        padding=(torch.full((B,), s_q, dtype=torch.int32, device=q8.device) if seq_q_lens is None else seq_q_lens.reshape(B), seq_lens),
        sink_token=sinks.view(1, -1, 1, 1) if sinks is not None else None,
        left_bound=left_bound,
        right_bound=right_bound,
        diag_align=diag_align,
        rescale_threshold=threshold,
        dtype=torch.float64,
        quantize_o=False,
        sink_in_max=False,
    )
    return o.transpose(1, 2), lse.view(B, -1, s_q)


def _check_fp8_o(out, o_ref, out_dt, in_key):
    """The tolerance idiom of test_sdpa_fwd_fp8_sm100._check: the reference casts P the
    way the kernel does, so the residual is the MUFU exp2 (< 0.04); an FP8 O adds its
    own output-code rounding (3x the reference's cast floor)."""
    atol = 4e-2
    if out_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
        floor = (o_ref - o_ref.to(out_dt).float()).abs().max().item()
        atol = max(atol, 3.0 * floor)
    diff = (out.float() - o_ref).abs().max().item()
    assert diff <= atol, f"max|O-ref|={diff:.4f} > {atol:.4f} ({in_key} -> {out_dt})"


def _fp8_lse_atol(d):
    # Match prepared D256's absolute Stats bound, with no relative allowance.
    # The identical-input dense/paged control below pins loader equivalence.
    return 1e-2 if d == 256 else 5e-3


def _run_graph_fp8(
    B,
    H,
    KH,
    d,
    P,
    max_pages,
    lens,
    hnd,
    *,
    in_key="e4m3",
    out_dt=torch.float16,
    stats=True,
    s_q=1,
    max_seq_len=None,
    want_split=None,
    causal=None,
    window_left=None,
    pin=True,
    return_graph=False,
    return_case=False,
    override=False,
    explicit_split=None,
    v_table_layout=None,
    v_hnd=None,
    sinks=None,
    q_lens=None,
    explicit_pack=None,
    explicit_cga=None,
    d_v=None,
    head_padding=False,
    softmax_precision=None,
    amax=True,
    stats_log2=False,
    explicit_swap_ab=None,
    record=None,
):
    """``causal``: None, "top_left" or "bottom_right" -- a causal upper bound (``right_bound=0``)
    with that diagonal alignment; ``window_left``: W adds the left sliding window (``left_bound=W``).
    Both are the sdpa_fp8 band spelling FlashInfer's MTP / SWA decode would use.
    ``pin``: the default pins the FROST fp8 engine's first plan (select_engine); ``False``
    leaves the heuristics' own ranking to the build walk (the default-walk tests below
    assert the row ranked first and served). ``return_graph`` adds the graph to the return value."""
    import cudnn
    import cudnn.sdpa  # noqa: F401 — registers the FROST engines
    from cudnn.sdpa.fwd.engines import engine_name

    cc = torch.cuda.get_device_capability()
    target_engine = fp8_engine_names(arch="sm107" if cc == (10, 7) else "sm120" if cc[0] == 12 else "sm100")
    dev = "cuda"
    scale = 1.0 / math.sqrt(d)
    d_v = d if d_v is None else d_v
    k_pool, v_pool, k_c, v_c, bt, dk, dv = _pools_fp8(B, KH, d, P, max_pages, hnd, in_key, lens, v_hnd=v_hnd, d_v=d_v, head_padding=head_padding)
    mask_kw = {} if softmax_precision is None else dict(softmax_precision=softmax_precision)
    right_bound = 0 if causal is not None else None
    diag_align = cudnn.diagonal_alignment.BOTTOM_RIGHT if causal == "bottom_right" else cudnn.diagonal_alignment.TOP_LEFT
    if causal is not None:
        mask_kw.update(right_bound=right_bound, diagonal_alignment=diag_align)
    if window_left is not None:
        mask_kw.update(left_bound=window_left)
    q8, dq = _fp8_quant(torch.randn(B, s_q, H, d, device=dev) * 0.5, in_key)
    q_gpu = q8.transpose(1, 2)  # BSHD storage, BHSD logical
    if head_padding:
        o_storage = torch.full((B, s_q, H, d_v + 16), 12, device=dev, dtype=out_dt)
        o_gpu = o_storage[..., :d_v].transpose(1, 2)
    else:
        o_gpu = torch.empty(B, s_q, H, d_v, device=dev, dtype=out_dt).transpose(1, 2)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    slk = seq_lens.view(B, 1, 1, 1)
    slq = torch.tensor(q_lens if q_lens is not None else [s_q] * B, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    s_max = max_pages * P

    def _sc(val):
        return torch.tensor([[[[val]]]], dtype=torch.float32, device=dev)

    g = cudnn.pygraph(
        io_data_type=_fp8_cudnn_dtype(_FP8[in_key]),
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    bt_v = bt
    if v_table_layout == "reverse_pool":
        # Reverse the physical V page IDs while preserving each logical token.
        # The FP64 reference still gathers the original unreversed pool.
        v_c = v_c.view(torch.uint8).flip((0,)).view(v_c.dtype)
        bt_v = v_c.shape[0] - 1 - bt
    elif v_table_layout == "strided":
        raw = torch.full((B, 1, max_pages * 2 + 1, 1), -1, device=dev, dtype=torch.int32)
        bt_v = raw[:, :, 1::2, :]
        bt_v.copy_(bt)
    elif v_table_layout == "batch_inner":
        bt_v = bt.transpose(0, 2).contiguous().transpose(0, 2)
    q, k, v = g.tensor_like(q_gpu), g.tensor_like(k_c), g.tensor_like(v_c)
    tk, tv = g.tensor_like(bt), g.tensor_like(bt_v)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)

    def _stns():
        return g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT)

    sink_t = g.tensor_like(sinks) if sinks is not None else None
    if sink_t is not None:
        mask_kw["sink_token"] = sink_t
    dqn, dkn, dvn, dsn, ssn, son = (_stns() for _ in range(6))
    o, st, _amax_s_unused, amx_o = g.sdpa_fp8(  # Amax_S is not requested (the FROST engines decline graphs that declare it)
        q=q,
        k=k,
        v=v,
        descale_q=dqn,
        descale_k=dkn,
        descale_v=dvn,
        descale_s=dsn,
        scale_s=ssn,
        scale_o=son,
        attn_scale=scale,
        generate_stats=stats,
        stats_use_log2=stats_log2,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_seq_len if max_seq_len is not None else s_max,
        **mask_kw,
    )
    o.set_output(True).set_dim(list(o_gpu.shape)).set_stride(list(o_gpu.stride())).set_data_type(_fp8_cudnn_dtype(out_dt))
    lse = None
    if stats:
        lse = torch.empty(B, H, s_q, 1, device=dev, dtype=torch.float32)
        st.set_output(True).set_dim([B, H, s_q, 1]).set_stride(list(lse.stride())).set_data_type(cudnn.data_type.FLOAT)
    amax_o = torch.full((1, 1, 1, 1), float("nan"), device=dev, dtype=torch.float32)
    if amax:
        amx_o.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    if record is None:
        g.create_execution_plans([cudnn.heur_mode.A])
    else:
        g.create_execution_plan(*record)
    if pin:
        select_engine(g, target_engine)
    if want_split is not None:
        names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
        idx = next(
            (i for i, n in enumerate(names) if n.startswith(target_engine) and g.plans[i].knobs.split_kv == want_split),
            None,
        )
        assert idx is not None, f"no {target_engine} plan with split_kv={want_split}; knobs={[p.knobs for p in g.plans]}"
        g.select_plan(idx)
    if explicit_split is not None or explicit_pack is not None or explicit_cga is not None or explicit_swap_ab is not None:
        from dataclasses import replace

        selected = g.plans[g._plan_index]
        knobs = replace(selected.knobs, sched_policy=0)
        if explicit_split is not None:
            fused = knobs.cluster_reduce if explicit_split == (knobs.split_kv or 1) else None
            knobs = replace(knobs, split_kv=explicit_split, cluster_reduce=fused)
        if explicit_pack is not None:
            knobs = replace(knobs, pack_gqa=explicit_pack)
        if explicit_cga is not None:
            knobs = replace(knobs, cga=explicit_cga)
        if explicit_swap_ab is not None:
            knobs = replace(knobs, swap_ab=explicit_swap_ab)
        engine_id = selected.engine_id
        if record is None:
            from cudnn.engines.manifest import family_for
            from cudnn.sdpa import graph_analyzer
            from cudnn.sdpa.fwd.heuristics import select_sm100_small_fp8_geometry
            from cudnn.sdpa.fwd.kernels.sm100.small_fp8_contract import in_domain
            from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import Geometry as SwapAB

            from cudnn.sdpa.fwd.heuristics import select_sm107_small_fp8_geometry
            from cudnn.sdpa.fwd.kernels.sm107.small_fp8_contract import in_domain as in_rubin_domain

            facts = graph_analyzer.analyze(g)
            if in_domain(facts) or in_rubin_domain(facts):
                # Fixture arguments describe a legacy body choice. Resolve them once,
                # then create/replay the canonical fixed implementation record.
                knobs = replace(knobs, tile_m=128)
                if in_rubin_domain(facts):
                    if explicit_cga is None and "swap_ab" in g.get_plan_name_at_index(g._plan_index):
                        # swap-AB's one-CTA knob is not a CGA request for the body the overrides may resolve to.
                        knobs = replace(knobs, cga=None)
                    geometry = select_sm107_small_fp8_geometry(facts, knobs)
                else:
                    geometry = SwapAB(d_flavor=d) if explicit_swap_ab == 1 else select_sm100_small_fp8_geometry(facts, knobs)
                knobs = geometry.canonical_knobs(knobs)
                engine_id = family_for(g).offered_ids()[geometry.implementation]
        g.create_execution_plan(engine_id, knobs.to_public())
        g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    plan = g.plans[g._plan_index]  # the entry that built: the pin, or the walk's first success
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    vp = {
        q: q_gpu,
        k: k_c,
        v: v_c,
        tk: bt,
        tv: bt_v,
        sq_t: slq,
        sk_t: slk,
        o: o_gpu,
        amx_o: amax_o,
        dqn: _sc(dq),
        dkn: _sc(dk),
        dvn: _sc(dv),
        dsn: _sc(1.0),
        ssn: _sc(1.0),
        son: _sc(1.0),
    }
    if not amax:
        vp.pop(amx_o)
    if sink_t is not None:
        vp[sink_t] = sinks
    if stats:
        vp[st] = lse
    # Rule 3: the FROST execute path reads the per-batch lengths and the scales
    # on device; any blocking D2H here is a bug, not a slow path.
    torch.cuda.set_sync_debug_mode("error")
    try:
        g.execute(vp, ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    ref_o, ref_lse = _ref_fp8(
        q8,
        k_pool,
        v_pool,
        bt.view(B, max_pages),
        seq_lens,
        hnd,
        scale,
        dq,
        dk,
        dv,
        in_key,
        s_q,
        s_max,
        diag_align=diag_align,
        left_bound=window_left,
        right_bound=right_bound,
        v_hnd=v_hnd,
        sinks=sinks,
        seq_q_lens=slq,
        swap_ab="swap_ab" in g.get_plan_name_at_index(g._plan_index),
    )
    out = o_gpu.float()
    assert not torch.isnan(out).any(), "NaN in O (a dead page was dereferenced, or a padded row was not masked)"
    _check_fp8_o(out, ref_o, out_dt, in_key)
    live = seq_lens > 0
    if (~live).any():
        assert out[~live].abs().max().item() == 0.0, "empty sequence must write O := 0"
    # A live sequence whose band leaves a q row without any key (bottom-right with
    # seq_len_kv < s_q, or a window past the sequence start) is the reference's -inf
    # row: the kernel must write O := 0 there, not the unmasked row.
    keyless = torch.isinf(ref_lse) & live.view(B, 1, 1)
    if keyless.any():
        assert out[keyless].abs().max().item() == 0.0, "a q row with no unmasked key must write O := 0"
    if sinks is not None:
        rows = torch.arange(s_q, device=dev).view(1, s_q)
        dead_q = rows >= slq.view(B, 1)
        keyless_q = (slk.view(B, 1) == 0).expand(B, s_q)
        if causal == "bottom_right":
            keyless_q = keyless_q | (slk.view(B, 1) - slq.view(B, 1) + rows < 0)
        dead = (dead_q | keyless_q).view(B, 1, s_q).expand(B, H, s_q)
        assert torch.count_nonzero(out[dead]).item() == 0, "trimmed and sink-only rows must write exact zero O"
    # Amax_O is produced in-kernel (atomicMax over the pre-cast fp32 values; the
    # recombined O's under a split), so it matches the fp32 reference for every O dtype.
    if amax:
        assert abs(amax_o.item() - ref_o.abs().max().item()) <= 0.03, f"amax_o {amax_o.item():.4f} vs ref {ref_o.abs().max().item():.4f}"
    if stats:
        got_lse = lse.view(B, H, s_q)
        if stats_log2:
            ref_lse = ref_lse * math.log2(math.e)
        lse_atol = _fp8_lse_atol(256 if max(d, d_v) > 128 else d)
        torch.testing.assert_close(got_lse[live], ref_lse[live], atol=lse_atol, rtol=0)
        if (~live).any():
            torch.testing.assert_close(got_lse[~live], ref_lse[~live], atol=lse_atol, rtol=0)
    if return_case:
        tensors = dict(
            q=q, k=k, v=v, k_table=tk, v_table=tv, seq_q=sq_t, seq_kv=sk_t, o=o, amax_o=amx_o, descale_q=dqn, descale_k=dkn, descale_v=dvn, scale_o=son
        )
        if sink_t is not None:
            tensors["sinks"] = sink_t
        if stats:
            tensors["lse"] = st
        buffers = {name: vp[tensor] for name, tensor in tensors.items() if tensor in vp}
        buffers["amax_o"] = amax_o
        return g, vp, ws, buffers, tensors
    return (plan, g) if return_graph else plan


@pytest.mark.L0
@pytest.mark.parametrize("in_key", ["e4m3", "e5m2"])
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page_size", [8, 16, 128])
def test_paged_graph_fp8_matches_reference(in_key, hnd, page_size):
    """FP8 twin of test_paged_graph_matches_reference: mixed lengths incl. 0 and 1
    (partial last pages, dead pages NaN-filled), GQA 8:2 (PackGQA), a tile-unaligned
    tail and a length ending on a page/tile boundary; Stats and Amax_O out."""
    _run_graph_fp8(5, 8, 2, D, page_size, -(-1100 // page_size), [300, 77, 0, 1, 1024], hnd, in_key=in_key, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("out_key", ["e4m3", "e5m2", "bf16"])
def test_paged_graph_fp8_output_dtypes(out_key):
    """O written as FP8 (the quantized-split path: half partials, one cast in the
    combine, scale_o applied there) or BF16; no Stats (the LSE store compiles out)."""
    _run_graph_fp8(3, 8, 2, D, 32, 40, [1000, 1279, 33], hnd=True, out_dt=_FP8_OUT[out_key], stats=False)


@pytest.mark.L0
def test_paged_graph_fp8_long_kv_heuristic_splits():
    """32k tokens at B=1, H_kv=1: the split heuristic must engage on the FP8 row too
    (paged graphs are exempt from the dense padded exclusion) and the recombined
    LSE and the combine-owned Amax_O must match."""
    plan = _run_graph_fp8(1, 8, 1, D, 16, 2048, [32000], hnd=True, stats=True)
    assert plan.knobs.split_kv > 1, plan.knobs


@pytest.mark.L0
def test_paged_graph_fp8_d64_envelope():
    """d=64 FP8 runs the d128 FP8 kernel file at its native d64 geometry
    (TemplateParams.d_flavor=64, cga1) over pools; MHA 8:8."""
    _run_graph_fp8(4, 8, 8, 64, 64, 4, [200, 1, 256, 77], hnd=False)


@pytest.mark.L0
def test_paged_graph_fp8_prefill_shaped_s_q():
    """S_q > 1 over FP8 pools (paged / chunked prefill with dense Q): every q row
    attends the whole live KV."""
    _run_graph_fp8(2, 4, 4, D, 16, 8, [100, 128], hnd=False, s_q=3)


@pytest.mark.L0
@pytest.mark.parametrize("align", ["top_left", "bottom_right"])
def test_paged_graph_fp8_causal_s_q(align):
    """MTP-shaped S_q=4 over FP8 pools under a causal upper bound.  Bottom-right anchors
    each batch's diagonal at its own KV length (the speculative-decode spelling): the
    sequences shorter than S_q (0, 1) leave whole q rows without a key (O := 0,
    LSE := -inf), 17 and 130 end mid-page / one row into a tile, 4065 fills the last
    page of the table.  Top-left is the paged-prefill spelling (row i sees keys <= i).
    GQA 16:2 (PackGQA), HND pools, page 32, Stats out."""
    _run_graph_fp8(6, 16, 2, D, 32, 128, [0, 1, 17, 130, 1000, 4065], hnd=True, s_q=4, causal=align, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [1, 8], ids=["decode", "mtp"])
def test_paged_graph_fp8_sliding_window(s_q):
    """Left sliding window (W=200) with bottom-right causal over FP8 pools -- the
    SWA-decode spelling.  The window's start crosses page (16) and 128-row tile
    boundaries at every length; 77 is shorter than the window (every key visible),
    0 has no key at all.  NHD pools, GQA 8:2, e5m2 with an FP8 O at S_q=8."""
    out_dt = torch.float8_e4m3fn if s_q == 8 else torch.float16
    in_key = "e5m2" if s_q == 8 else "e4m3"
    _run_graph_fp8(
        5, 8, 2, D, 16, 256, [300, 77, 0, 1024, 4096], hnd=False, s_q=s_q, causal="bottom_right", window_left=200, in_key=in_key, out_dt=out_dt, stats=True
    )


@pytest.mark.L0
def test_paged_graph_fp8_declared_max_seq_len_below_table_reach():
    _run_graph_fp8(2, 8, 2, D, 16, 20, [300, 77], hnd=False, max_seq_len=300)


# --- the default walk: FROST-first on every paged fp8 graph the row accepts --------
#
# FROST engines are opt-in; under the opt-in a row's proposal leads the plan list for
# every graph it serves and the walk builds it -- decode-shaped or prefill-shaped.
# Every other fp8 test in this file pins the plan (select_engine); these leave the
# ranking to the heuristics and assert the row ranked first and served the graph: the
# routing a FlashInfer-shaped caller gets.  The measured gap to the backend's decode
# engine at decode shapes is a kernel follow-up (SUPPORT_MATRIX_TRACKER.md gaps table:
# fp8 d128 decode tile), not an ordering rule.


def _plan_names(g):
    return [g.get_plan_name_at_index(i) for i in range(len(g.plans))]


def _is_frost_fp8(g, index) -> bool:
    from cudnn.sdpa.fwd.engines import engine_name
    from frost_test_utils import _is_plan_for

    return _is_plan_for(g.get_plan_name_at_index(index), fp8_engine_names())


def _assert_frost_fp8_led_and_served(g):
    from cudnn.sdpa.fwd.engines import engine_name

    names = _plan_names(g)
    assert _is_frost_fp8(g, 0), names
    assert g.selected_engine is not None and g.selected_engine.name in fp8_engine_names(), names


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [1, 8, 9, 128], ids=["decode", "mtp", "past_mtp", "chunked_prefill"])
def test_paged_graph_fp8_default_walk_lands_on_frost(s_q):
    """Unpinned: the fp8 row's proposal ranks first and the walk builds it at every
    S_q -- decode, MTP and prefill-shaped alike -- and O / LSE / Amax_O match the fp8
    reference over NaN-filled dead pages (so the row, not the backend, served it)."""
    _, g = _run_graph_fp8(2, 8, 2, D, 16, 8, [128, 77], hnd=False, s_q=s_q, pin=False, return_graph=True)
    _assert_frost_fp8_led_and_served(g)


@pytest.mark.L0
def test_paged_graph_fp8_flashinfer_shaped_decode_default_walk():
    """The FlashInfer-shaped fp8 decode graph with real data over the default walk: B=32,
    64/4 heads (PackGQA), d128, S_q=1, e4m3 pools, bf16 O, NO Stats, empty and one-token
    sequences included -- FROST ranks first and serves it.  This is the row's capability
    win: cuDNN 9.26's backend engine accepts the graph at plan time and fails to build it
    (cudnnFinalize: runtime kernel compilation failure at B=32 without a Stats output;
    B=2 or a Stats output builds), so before this row the graph had no engine at all."""
    lens = [128, 1, 0, 17, 16, 15, 100, 127, 64, 33, 7, 8, 9, 77, 2, 3, 128, 120, 65, 63, 31, 32, 48, 96, 5, 1, 0, 128, 99, 50, 111, 4]
    _, g = _run_graph_fp8(32, 64, 4, D, 16, 8, lens, hnd=False, out_dt=torch.bfloat16, stats=False, pin=False, return_graph=True)
    _assert_frost_fp8_led_and_served(g)


def _build_fp8_paged_graph(P, *, d=D, H=8, KH=2, hnd=False, thd=False, mask_kw=None):
    """An sdpa_fp8 paged graph up to create_execution_plans; None when rejected upstream
    of any engine.  ``thd``: ragged Q/O (ragged offsets) over the same pools; ``mask_kw``:
    extra sdpa_fp8 band / alignment kwargs."""
    import cudnn
    import cudnn.sdpa  # noqa: F401

    B, max_pages, s_q = 2, 8, 4
    dev = "cuda"
    fp8 = torch.float8_e4m3fn
    _, _, k_c, v_c, bt, _, _ = _pools_fp8(B, KH, d, P, max_pages, hnd, "e4m3", [10, 10])
    g = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    if thd:
        stride = (s_q * H * d, d, H * d, 1)
        q = g.tensor(dim=[B, H, s_q, d], stride=list(stride), data_type=cudnn.data_type.FP8_E4M3, name="q")
        ro = g.tensor(dim=[B + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64, name="q_ro")
        q.set_ragged_offset(ro)
        o_shape, o_stride = (B, H, s_q, d), stride
    else:
        q_gpu = torch.zeros(B, s_q, H, d, device=dev, dtype=fp8).transpose(1, 2)
        q = g.tensor_like(q_gpu)
        o_shape, o_stride = tuple(q_gpu.shape), tuple(q_gpu.stride())
    k, v, tk, tv = g.tensor_like(k_c), g.tensor_like(v_c), g.tensor_like(bt), g.tensor_like(bt)
    lens = torch.full((B, 1, 1, 1), 10, dtype=torch.int32, device=dev)
    sq_t, sk_t = g.tensor_like(lens), g.tensor_like(lens)

    def _stns():
        return g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT)

    dqn, dkn, dvn, dsn, ssn, son = (_stns() for _ in range(6))
    o, _, _, amx_o = g.sdpa_fp8(
        q=q,
        k=k,
        v=v,
        descale_q=dqn,
        descale_k=dkn,
        descale_v=dvn,
        descale_s=dsn,
        scale_s=ssn,
        scale_o=son,
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_pages * P,
        **(mask_kw or {}),
    )
    o.set_output(True).set_dim(list(o_shape)).set_stride(list(o_stride)).set_data_type(cudnn.data_type.HALF)
    if thd:
        oro = g.tensor(dim=[B + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64, name="o_ro")
        o.set_ragged_offset(oro)
    amx_o.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    try:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
    except (cudnn.cudnnGraphNotSupportedError, ValueError):
        return None
    return g


@pytest.mark.L0
def test_paged_graph_fp8_declines_off_contract():
    """D128/D256 serve dense or THD queries over FP8 pools. THD D64/D512
    and off-contract page sizes remain plan-time declines."""
    from cudnn.sdpa.fwd.engines import engine_name
    from frost_test_utils import offers_engine

    def _offers(g, d=D):
        owner = {
            256: "sdpa_fwd_sm100_d256_fp8_single_q",
            512: "sdpa_fwd_sm100_d512_fp8_role_split",
        }.get(d, fp8_engine_names())
        return g is not None and offers_engine(g, owner)

    assert _offers(_build_fp8_paged_graph(16))
    assert _offers(_build_fp8_paged_graph(128, hnd=True))
    assert not _offers(_build_fp8_paged_graph(48)), "page_size 48 neither divides nor is a multiple of the 128-row tile"
    assert _offers(_build_fp8_paged_graph(16, d=256), d=256)
    assert _offers(_build_fp8_paged_graph(16, d=512), d=512)
    assert not _offers(_build_fp8_paged_graph(16, d=512, thd=True), d=512), "paged D512 FP8 requires dense Q"
    for d in (128, 256):
        assert _offers(_build_fp8_paged_graph(16, d=d, thd=True), d=d)
    assert not _offers(_build_fp8_paged_graph(16, d=64, thd=True), d=64), "THD requires an exact native FP8 width"
    # Masks ride the same row: a causal bound (either alignment) and a left window are
    # offered.  Bottom-right alignment is a property of the band's diagonal: with no band
    # at all it is inert (the analyzer records an unmasked graph, which is offered); with a
    # left window but no causal upper bound there is no diagonal to anchor, and the row
    # declines ("bottom-right alignment requires a causal upper bound").
    import cudnn

    br = cudnn.diagonal_alignment.BOTTOM_RIGHT
    assert _offers(_build_fp8_paged_graph(16, mask_kw=dict(right_bound=0, diagonal_alignment=br)))
    assert _offers(_build_fp8_paged_graph(16, mask_kw=dict(right_bound=0, left_bound=64, diagonal_alignment=br)))
    assert _offers(_build_fp8_paged_graph(16, mask_kw=dict(right_bound=0, left_bound=64)))
    assert _offers(_build_fp8_paged_graph(16, mask_kw=dict(diagonal_alignment=br)))
    g_br_window_only = _build_fp8_paged_graph(16, mask_kw=dict(left_bound=64, diagonal_alignment=br))
    assert g_br_window_only is not None and not offers_engine(g_br_window_only, fp8_engine_names()), "bottom-right alignment requires a causal upper bound"
    # The f16/bf16 engine never sees an sdpa_fp8 graph: its row is a different quantization family.
    assert not offers_engine(_build_fp8_paged_graph(16), engine_name())


# Every d128 / d192x128 / d256 kernel file WITHOUT the PAGED_KV specialization, with the
# dtype code its family takes (0 = E4M3 for the quantized files, 2 = BF16 for f16/bf16)
# and the CTA-MMA topology its config accepts before the module body runs (the quantized
# d192x128 / d256 kernels are probed at cga1); the guard under test is the module's own.
_PAGED_UNWIRED_KERNELS = [
    ("sm100/d512_f16_2x2/kernel.py", 2, 2),
    ("sm107/d192_mxfp8_multi_q/kernel.py", 0, 2),
    ("sm107/d256_f16_lookahead/kernel.py", 2, 2),
    ("sm107/d512_mxfp8_role_split/kernel.py", 0, 2),
]


@pytest.mark.L0
@pytest.mark.parametrize("rel, dtype_qkv, cta_mma", _PAGED_UNWIRED_KERNELS, ids=[k[0].replace("/", "_") for k in _PAGED_UNWIRED_KERNELS])
def test_paged_unwired_kernels_refuse_paged_params(rel, dtype_qkv, cta_mma):
    """config_sm100._validate_params no longer keys the paged backstop off the dtype
    family (per-tensor FP8 d128 is wired now, MXFP8 shares its dtype codes) and names
    the d192 flavor for the f16/bf16 kernel, so each d128 / d192x128 / d256 / d512 kernel
    file WITHOUT the PAGED_KV specialization -- the d192x128 / d512 FP8 flavors, the
    d512 2x2-datapath twin, the SM107 d256 half sibling and the SM107 d192x128 / d512 MXFP8
    siblings (the SM107 d128 / d256 MXFP8 and per-tensor FP8 siblings carry their own
    PAGED_KV loader) -- must refuse a paged TemplateParams itself, at module scope
    (or in its config backstop) -- never load its dense K/V descriptors over a page pool."""
    from cudnn.frost.template_loader import load_template
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams

    path = os.path.join(os.path.dirname(os.path.abspath(api_dsl.__file__)), "kernels", *rel.split("/"))
    params = TemplateParams(dtype_qkv=dtype_qkv, dtype_o=2, seq_kv_lens_present=True, paged_kv=True, page_size=16, cta_mma=cta_mma)
    with pytest.raises(ValueError, match="paged_kv is not wired"):
        load_template(path, params, tag=f"paged_unwired_probe_{rel.replace('/', '_')}")


@pytest.mark.L0
@pytest.mark.parametrize("fp8", [False, True], ids=["f16", "fp8"])
def test_paged_adapter_sm107_device_contract(monkeypatch, fp8):
    """Native half D128 and per-tensor FP8 D128 accept dense-Q page pools on cc 10.7."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, max_pages = 2, 8, 2, 16, 8
    dev = "cuda"
    if fp8:
        _, _, k_c, v_c, _, _, _ = _pools_fp8(B, KH, D, P, max_pages, False, "e4m3", [10] * B)
        q_gpu = torch.zeros(B, 1, H, D, device=dev, dtype=torch.float8_e4m3fn).transpose(1, 2)
        o_gpu = torch.empty(B, 1, H, D, device=dev, dtype=torch.float16).transpose(1, 2)
        extra = dict(pertensor_fp8=True, dtype_o=torch.float16)
    else:
        _, _, k_c, v_c, _ = _pools(B, KH, D, P, max_pages, False, torch.float16)
        q_gpu = torch.zeros(B, 1, H, D, device=dev, dtype=torch.float16).transpose(1, 2)
        o_gpu = torch.empty_like(q_gpu)
        extra = {}
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)

    def _api():
        return SdpaFwdDslSm100(
            sample_q=q_gpu,
            sample_k=k_c,
            sample_v=v_c,
            sample_o=o_gpu,
            sample_lse=lse,
            seq_kv_lens_present=True,
            seq_q_lens_present=True,
            paged_page_size=P,
            paged_max_seq_len_kv=max_pages * P,
            **extra,
        )

    _api().check_support()  # the real SM100 device: accepted
    # Model compiler support for this synthetic device independently of the
    # worker's release DSL; this test checks the paged capability boundary.
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 7))
    assert _api().check_support()


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
def test_paged_adapter_fp8_cuda_graph_replay_no_host_sync_and_plan_time_key(d):
    """FP8 twin of test_paged_adapter_cuda_graph_replay_no_host_sync (Rule 3), plus
    Rule 4: one compiled artifact serves a bigger pool and a wider block table
    (num_pages / max_pages are dynamic extents), so the SECOND execute takes no
    cute.compile at all -- the prepared compiler cache sees no new miss."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, max_pages = 8, 16, 4, 16, 64
    dev, in_key = "cuda", "e4m3"
    lens0 = [1000] * B
    k_pool, v_pool, k_c, v_c, bt4, dk, dv = _pools_fp8(B, KH, d, P, max_pages, False, in_key, [max_pages * P] * B, seed=1)
    bt = bt4.view(B, max_pages)
    q8, dq = _fp8_quant(torch.randn(B, 1, H, d, device=dev) * 0.5, in_key)
    q_gpu = q8.transpose(1, 2)
    o_gpu = torch.empty(B, 1, H, d, device=dev, dtype=torch.float16).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)
    amax = torch.zeros(1, device=dev, dtype=torch.float32)
    seq_lens = torch.tensor(lens0, dtype=torch.int32, device=dev)
    seq_q = torch.ones(B, dtype=torch.int32, device=dev)
    dqt, dkt, dvt, sot = (torch.tensor([x], dtype=torch.float32, device=dev) for x in (dq, dk, dv, 1.0))
    api = SdpaFwdDslSm100(
        sample_q=q_gpu,
        sample_k=k_c,
        sample_v=v_c,
        sample_o=o_gpu,
        sample_lse=lse,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        paged_page_size=P,
        paged_max_seq_len_kv=max_pages * P,
        split_kv=4,
        pack_gqa=True,
        pertensor_fp8=True,
        dtype_o=torch.float16,
    )
    api.check_support()
    api.compile()
    assert api._k_mod.CFG.TILE_K == api._k_mod.CFG.TILE_O == d
    assert api._k_mod.CFG.PAGED_KV
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)
    ex = dict(
        lse_tensor=lse,
        seq_kv_lens=seq_lens,
        seq_q_lens=seq_q,
        block_table=bt,
        workspace=ws,
        descale_q=dqt,
        descale_k=dkt,
        descale_v=dvt,
        scale_o=sot,
        amax_o=amax,
    )
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        api.execute(q_gpu, k_c, v_c, o_gpu, **ex)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        with torch.cuda.graph(g, stream=s):
            torch.cuda.set_sync_debug_mode("error")
            try:
                api.execute(q_gpu, k_c, v_c, o_gpu, **ex)
            finally:
                torch.cuda.set_sync_debug_mode(prev_sync_mode)
        scale = 1.0 / math.sqrt(d)
        for new_lens in ([5, 1024, 77, 128, 129, 1, 512, 1000], [1024] * B, [0, 1, 2, 3, 4, 5, 6, 7]):
            seq_lens.copy_(torch.tensor(new_lens, dtype=torch.int32))
            g.replay()
            torch.cuda.synchronize()
            ref_o, ref_lse = _ref_fp8(q8, k_pool, v_pool, bt, seq_lens, False, scale, dq, dk, dv, in_key, 1, max_pages * P)
            live = seq_lens > 0
            _check_fp8_o(o_gpu.float(), ref_o, torch.float16, in_key)
            torch.testing.assert_close(lse.view(B, H)[live], ref_lse.view(B, H)[live], atol=_fp8_lse_atol(d), rtol=0)
        # Rule 4: a WIDER block table (more max_pages than the plan saw -- the static KV
        # maximum the kernel derives grows with it) over the same declared pool binds
        # the same artifact: no new compile() miss.  The extra slots are dead (never
        # dereferenced: every length stays within the first max_pages pages).
        info_before = api._k_mod.compile_prepared.cache_info()
        wide_pages = max_pages + 24
        bt2 = torch.zeros(B, wide_pages, dtype=torch.int32, device=dev)
        bt2[:, :max_pages] = bt
        lens2 = torch.tensor([1000, 1024, 77, 0, 1, 640, 999, 300], dtype=torch.int32, device=dev)
        api.execute(
            q_gpu,
            k_c,
            v_c,
            o_gpu,
            lse_tensor=lse,
            seq_kv_lens=lens2,
            seq_q_lens=seq_q,
            block_table=bt2,
            workspace=ws,
            descale_q=dqt,
            descale_k=dkt,
            descale_v=dvt,
            scale_o=sot,
            amax_o=amax,
        )
        torch.cuda.synchronize()
        assert api._k_mod.compile_prepared.cache_info().misses == info_before.misses, "max_pages leaked into the compile key"
        ref_o, ref_lse = _ref_fp8(q8, k_pool, v_pool, bt2, lens2, False, scale, dq, dk, dv, in_key, 1, wide_pages * P)
        live = lens2 > 0
        _check_fp8_o(o_gpu.float(), ref_o, torch.float16, in_key)
        torch.testing.assert_close(lse.view(B, H)[live], ref_lse.view(B, H)[live], atol=_fp8_lse_atol(d), rtol=0)
    finally:
        g.reset()


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
def test_paged_adapter_fp8_rejects_unequal_table_extents(d):
    """Direct API: K and V block tables of different page-axis extents are declined
    by name in execute() before any launch (the kernel compiles both tables on one
    dynamic extent and reads its KV maximum from the K table); equal extents --
    a separate V table of the same width -- execute and match the reference.
    The graph path declines the same mismatch in graph_analyzer."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, max_pages = 8, 16, 4, 16, 64
    dev, in_key = "cuda", "e4m3"
    lens = [1000, 1024, 77, 0, 1, 640, 999, 300]
    k_pool, v_pool, k_c, v_c, bt4, dk, dv = _pools_fp8(B, KH, d, P, max_pages, False, in_key, [max_pages * P] * B, seed=1)
    bt = bt4.view(B, max_pages)
    q8, dq = _fp8_quant(torch.randn(B, 1, H, d, device=dev) * 0.5, in_key)
    q_gpu = q8.transpose(1, 2)
    o_gpu = torch.empty(B, 1, H, d, device=dev, dtype=torch.float16).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)
    amax = torch.zeros(1, device=dev, dtype=torch.float32)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    seq_q = torch.ones(B, dtype=torch.int32, device=dev)
    dqt, dkt, dvt, sot = (torch.tensor([x], dtype=torch.float32, device=dev) for x in (dq, dk, dv, 1.0))
    api = SdpaFwdDslSm100(
        sample_q=q_gpu,
        sample_k=k_c,
        sample_v=v_c,
        sample_o=o_gpu,
        sample_lse=lse,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        paged_page_size=P,
        paged_max_seq_len_kv=max_pages * P,
        split_kv=4,
        pack_gqa=True,
        pertensor_fp8=True,
        dtype_o=torch.float16,
    )
    api.check_support()
    api.compile()
    assert api._k_mod.CFG.TILE_K == api._k_mod.CFG.TILE_O == d
    assert api._k_mod.CFG.PAGED_KV
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)
    ex = dict(lse_tensor=lse, seq_kv_lens=seq_lens, seq_q_lens=seq_q, workspace=ws, descale_q=dqt, descale_k=dkt, descale_v=dvt, scale_o=sot, amax_o=amax)
    # Reject: a V table 24 pages wider than the K table (both otherwise valid).
    bt_wide = torch.zeros(B, max_pages + 24, dtype=torch.int32, device=dev)
    bt_wide[:, :max_pages] = bt
    with pytest.raises(ValueError, match="same page-axis extent"):
        api.execute(q_gpu, k_c, v_c, o_gpu, block_table=bt, block_table_v=bt_wide, **ex)
    with pytest.raises(ValueError, match="same page-axis extent"):
        api.execute(q_gpu, k_c, v_c, o_gpu, block_table=bt_wide, block_table_v=bt, **ex)
    # Accept: a distinct V table of the SAME extent (a copy) binds and computes.
    api.execute(q_gpu, k_c, v_c, o_gpu, block_table=bt, block_table_v=bt.clone(), **ex)
    torch.cuda.synchronize()
    scale = 1.0 / math.sqrt(d)
    ref_o, ref_lse = _ref_fp8(q8, k_pool, v_pool, bt, seq_lens, False, scale, dq, dk, dv, in_key, 1, max_pages * P)
    live = seq_lens > 0
    _check_fp8_o(o_gpu.float(), ref_o, torch.float16, in_key)
    torch.testing.assert_close(lse.view(B, H)[live], ref_lse.view(B, H)[live], atol=_fp8_lse_atol(d), rtol=0)


@pytest.mark.L0
def test_paged_adapter_fp8_compile_key_canonicalizes_the_logical_kv_maximum():
    """Rule 4 across PLANS: the paged kernel ignores compile-time skv (its KV maximum is
    the block table's dynamic page axis), so separately constructed paged fp8 plans that
    differ only in paged_attention_max_seq_len_kv -- 96, then 128, then 96 again (page 32:
    3 / 4 / 3 pages) -- share ONE compiled artifact: the second and third compile() add no
    miss to the template's compile cache and return the same callable. Eligible dense D128
    fp8-to-half plans use the prepared pointer entry: 96 / 128 / 96 share its artifact and
    expose no legacy tensor compiler. Each dense plan executes and
    checks O/LSE against its own extent, including the extra KV tail at 128."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100
    from sdpa.fp8_ref import compute_ref

    B, H, KH, P = 3, 8, 2, 32
    dev, in_key = "cuda", "e4m3"
    generator = torch.Generator(device=dev).manual_seed(10)
    q_gpu = _fp8_quant(torch.randn(B, 1, H, D, device=dev, generator=generator) * 0.5, in_key)[0].transpose(1, 2)
    o_gpu = torch.empty(B, 1, H, D, device=dev, dtype=torch.float16).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)
    _, _, k_c, v_c, _, _, _ = _pools_fp8(B, KH, D, P, 4, False, in_key, [4 * P] * B, seed=2)

    def paged_plan(max_kv):
        api = SdpaFwdDslSm100(
            sample_q=q_gpu,
            sample_k=k_c,
            sample_v=v_c,
            sample_o=o_gpu,
            sample_lse=lse,
            seq_kv_lens_present=True,
            seq_q_lens_present=True,
            paged_page_size=P,
            paged_max_seq_len_kv=max_kv,
            pertensor_fp8=True,
            dtype_o=torch.float16,
        )
        api.check_support()
        api.compile()
        return api

    first = paged_plan(96)
    misses = first._k_mod.compile_prepared.cache_info().misses
    for max_kv in (128, 96):
        api = paged_plan(max_kv)
        assert api._k_mod is first._k_mod, "the same template module serves every paged fp8 d128 plan of this shape"
        assert (
            api._k_mod.compile_prepared.cache_info().misses == misses
        ), f"paged_attention_max_seq_len_kv={max_kv} minted a new compile: the logical KV maximum leaked into the paged compile key"
        assert api._compiled_kernel is first._compiled_kernel, max_kv

    def dense_plan(s_kv):
        generator = torch.Generator(device=dev).manual_seed(1847 + s_kv)
        k = (torch.randn(B, s_kv, KH, D, device=dev, generator=generator) * 0.5).to(torch.float8_e4m3fn).transpose(1, 2)
        v = torch.randn(B, s_kv, KH, D, device=dev, generator=generator) * 0.5
        # A distinct final tile makes a stale 96-key binding visible at extent 128.
        v[:, 96:] += 2.0
        v = v.to(torch.float8_e4m3fn).transpose(1, 2)
        api = SdpaFwdDslSm100(
            sample_q=q_gpu, sample_k=k, sample_v=v, sample_o=o_gpu, sample_lse=lse, seq_kv_lens_present=True, pertensor_fp8=True, dtype_o=torch.float16
        )
        api.check_support()
        api.compile()
        lens = torch.tensor([s_kv, s_kv - 17, s_kv - 32], device=dev, dtype=torch.int32)
        workspace = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)
        o_gpu.fill_(float("nan"))
        lse.fill_(float("nan"))
        api.execute(q_gpu, k, v, o_gpu, lse_tensor=lse, seq_kv_lens=lens, workspace=workspace)
        # The kernel rounds its unnormalized probabilities to FP8 before PV.
        # A full-precision softmax reference can exceed the bound even when both
        # binders launch identical kernels (the amplified final V tile exposes it).
        p_scale = 2.0 ** (_FP8_P_CAST_LOG2_SCALE + _FP8_RESCALE_THRESHOLD_LOG2)
        ref_o, ref_lse, _ = compute_ref(
            q_gpu.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_scale=1.0 / math.sqrt(D),
            q_descale=1.0,
            k_descale=1.0,
            v_descale=1.0,
            s_scale=p_scale,
            s_descale=1.0 / p_scale,
            torch_itype=_FP8[in_key],
            torch_otype=torch.float16,
            padding=(torch.ones(B, device=dev, dtype=torch.int32), lens),
            rescale_threshold=_FP8_RESCALE_THRESHOLD_LOG2,
            dtype=torch.float64,
            quantize_o=False,
            sink_in_max=False,
        )
        _check_fp8_o(o_gpu.float(), ref_o.transpose(1, 2).float(), torch.float16, in_key)
        torch.testing.assert_close(lse, ref_lse.view(B, H, 1).float(), atol=5e-3, rtol=0)
        return api

    dense_96 = dense_plan(96)
    assert dense_96._prepared_fp8 and dense_96._dense_spec is not None
    assert not hasattr(dense_96._k_mod, "compile"), "the retired tensor compiler must remain absent"
    prepared_misses = dense_96._k_mod.compile_prepared.cache_info().misses
    for max_kv in (128, 96):
        api = dense_plan(max_kv)
        assert api._prepared_fp8 and api._dense_spec is not None
        assert api._k_mod is dense_96._k_mod
        assert api._k_mod.compile_prepared.cache_info().misses == prepared_misses, "runtime KV extents must not specialize the prepared artifact"
        assert api._compiled_kernel is dense_96._compiled_kernel, max_kv


# --- MXFP8 pools (sdpa_mxfp8) --------------------------------------------------
#
# The same paged contract on the block-scale node. The descales are page pools too
# (descale_k [num_pages, H_kv, page_size, D/32], descale_v [num_pages, H_kv, page_size/32, D],
# F8_128x4-reordered, so page_size % 128 == 0) and page with K/V through the same block
# tables. Reference: dequantize the pools, gather the live tokens, fp32 attention. Dead pool
# pages are NaN-filled as in the fp8 section.

D_MXFP8 = 256
_BLOCK = 32
_CUDNN_ITYPE = {"e4m3": "FP8_E4M3", "e5m2": "FP8_E5M2"}
_CUDNN_OTYPE = {torch.float16: "HALF", torch.bfloat16: "BFLOAT16", torch.float8_e4m3fn: "FP8_E4M3", torch.float8_e5m2: "FP8_E5M2"}


def _quantize(t, b, h, s, d, fp8, *, columnwise):
    """-> (fp8 data, SF bytes, per-element dequant scale, SF graph dims); ``columnwise`` scales along S (V), else D (Q/K)."""
    from sdpa.mxfp8_quant import quantize_to_mxfp8

    d_scale_pad = -(-(-(-d // _BLOCK)) // 4) * 4
    s_scale_pad = -(-(-(-s // _BLOCK)) // 4) * 4
    data_d, dq_d, sf_d, data_s, dq_s, sf_s = quantize_to_mxfp8(t, b, h, s, d, _BLOCK, fp8, with_ref=True)
    if columnwise:
        return data_s, sf_s, dq_s.reshape(b, h, s, d), (b, h, s_scale_pad, d_scale_pad * _BLOCK)
    return data_d, sf_d, dq_d.reshape(b, h, s, d), (b, h, s_scale_pad * _BLOCK, d_scale_pad)


def _ref_mxfp8(qd, kd_pool, vd_pool, bt_k, bt_v, seq_lens, scale, *, causal_br=False, window_left=None, sinks=None):
    """fp32 attention over each sequence's live tokens -> (O, LSE); an empty sequence gives O := 0 / LSE := -inf."""
    B, H, s_q, d_qk = qd.shape
    KH, P = kd_pool.shape[1], kd_pool.shape[2]
    d_v = vd_pool.shape[-1]
    dev = qd.device
    out = torch.zeros(B, H, s_q, d_v, device=dev, dtype=torch.float32)
    lse = torch.full((B, H, s_q), float("-inf"), device=dev, dtype=torch.float32)
    for b, L in enumerate(seq_lens.tolist()):
        if L == 0:
            continue
        n = (L + P - 1) // P
        k = kd_pool[bt_k[b, :n].long()].permute(1, 0, 2, 3).reshape(KH, -1, d_qk)[:, :L].repeat_interleave(H // KH, dim=0)
        v = vd_pool[bt_v[b, :n].long()].permute(1, 0, 2, 3).reshape(KH, -1, d_v)[:, :L].repeat_interleave(H // KH, dim=0)
        s = torch.einsum("hqd,hld->hql", qd[b], k) * scale
        i = torch.arange(s_q, device=dev).view(s_q, 1)
        j = torch.arange(L, device=dev).view(1, L)
        diag = L - s_q if causal_br else 0
        if causal_br:
            s = s.masked_fill(j > i + diag, float("-inf"))
        if window_left is not None:  # cuDNN left bound: keys at rel <= diag - W are out
            s = s.masked_fill(j - i <= diag - window_left, float("-inf"))
        if sinks is not None:  # a virtual column with no V row
            s = torch.cat([s, sinks.view(H, 1, 1).expand(H, s_q, 1)], -1)
            p = torch.softmax(s, -1)[..., :L]
        else:
            p = torch.softmax(s, -1)
        out[b] = torch.einsum("hql,hld->hqd", p, v)
        lse[b] = torch.logsumexp(s, -1)
    return out, lse


def _table(num_pages, B, max_pages, *, batch_inner=False):
    perm = torch.randperm(num_pages, device="cuda")[: B * max_pages].to(torch.int32)
    if batch_inner:  # strides (1, ., B, .): the layout test_mhas_v2's harness builds
        return perm.reshape(max_pages, 1, B, 1).transpose(0, 2)
    return perm.view(B, 1, max_pages, 1).contiguous()


def _pools_mxfp8(B, KH, P, max_pages, hnd, fp8, *, d_qk=D_MXFP8, d_v=D_MXFP8, seed=0, separate_v=False, batch_inner=False):
    """Quantized page pools (container views), SF bytes, dequantized pools and block tables (V's own when ``separate_v``)."""
    torch.manual_seed(seed)
    dev = "cuda"
    num_pages = B * max_pages + 5
    Kf = torch.randn(num_pages, KH, P, d_qk, device=dev) * 0.5
    Vf = torch.randn(num_pages, KH, P, d_v, device=dev) * 0.5
    K8, sfk, dqk, sfk_dims = _quantize(Kf, num_pages, KH, P, d_qk, fp8, columnwise=False)
    V8, sfv, dqv, sfv_dims = _quantize(Vf, num_pages, KH, P, d_v, fp8, columnwise=True)
    if hnd:
        k_c, v_c = K8, V8
    else:
        k_c = K8.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
        v_c = V8.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    bt_k = _table(num_pages, B, max_pages, batch_inner=batch_inner)
    bt_v = _table(num_pages, B, max_pages, batch_inner=batch_inner) if separate_v else bt_k
    return dict(
        k_c=k_c,
        v_c=v_c,
        sfk_g=sfk.view(torch.uint8).reshape(sfk_dims),
        sfv_g=sfv.view(torch.uint8).reshape(sfv_dims),
        kd=K8.float() * dqk,
        vd=V8.float() * dqv,
        bt_k=bt_k,
        bt_v=bt_v,
        num_pages=num_pages,
    )


def _poison_dead_pages(pools, lens, P, d_v):
    """NaN every page a block table names past its sequence's live pages (data 0x7F/0xFF, SF 0xFF = E8M0 NaN):
    the kernel promises TMA-OOB page -1 there, so dereferencing a dead slot poisons O through 0 * NaN."""
    num_pages, KH = pools["num_pages"], pools["k_c"].shape[1]
    m = P // 128
    planes = -(-d_v // 128)
    sfv_flat = pools["sfv_g"].view(-1)
    groups = num_pages * KH * m
    for tbl, data, sf, is_v in ((pools["bt_k"], pools["k_c"], pools["sfk_g"], False), (pools["bt_v"], pools["v_c"], pools["sfv_g"], True)):
        tbl2 = tbl.squeeze(1).squeeze(-1)
        for b, L in enumerate(lens):
            for page in tbl2[b, -(-L // P) :].tolist():
                data[page] = float("nan")
                if is_v:  # V SF is plane-major across the pool: group = (page*KH + head)*m + tile
                    for plane in range(planes):
                        g0 = (page * KH) * m
                        sfv_flat[(plane * groups + g0) * 512 : (plane * groups + g0 + KH * m) * 512] = 0xFF
                else:
                    sf[page] = 0xFF


def _build_mxfp8(
    B,
    H,
    KH,
    P,
    max_pages,
    lens,
    hnd,
    *,
    in_key="e4m3",
    out_dt=torch.bfloat16,
    stats=False,
    s_q=1,
    causal_br=False,
    window_left=None,
    sink=False,
    separate_v=False,
    batch_inner=False,
    max_seq_len="default",
    d_qk=D_MXFP8,
    d_v=D_MXFP8,
    poison_dead_pages=True,
    q_bhsd=False,
    mixed_layout=False,
    attn_scale=None,
):
    """-> (graph, variant pack, O, Stats, amax, reference inputs).  ``attn_scale`` None = 1 / sqrt(d_qk)."""
    import cudnn

    dev = "cuda"
    fp8 = _FP8[in_key]
    scale = 1.0 / math.sqrt(d_qk) if attn_scale is None else float(attn_scale)
    pools = _pools_mxfp8(B, KH, P, max_pages, hnd, fp8, d_qk=d_qk, d_v=d_v, separate_v=separate_v, batch_inner=batch_inner)
    if mixed_layout:  # HND K pool next to an NHD V pool
        pools["v_c"] = pools["v_c"].permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3) if hnd else pools["v_c"].contiguous()
    if poison_dead_pages:
        _poison_dead_pages(pools, lens, P, d_v)
    Qf = torch.randn(B, H, s_q, d_qk, device=dev) * 0.5
    Q8, sfq, dqq, sfq_dims = _quantize(Qf, B, H, s_q, d_qk, fp8, columnwise=False)
    Qb = Q8.contiguous() if q_bhsd else Q8.permute(0, 2, 1, 3).contiguous().transpose(1, 2)
    Ob = torch.empty(B, s_q, H, d_v, device=dev, dtype=out_dt).transpose(1, 2)
    sfq_g = sfq.view(torch.uint8).reshape(sfq_dims)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    slk = seq_lens.view(B, 1, 1, 1)
    slq = torch.full((B, 1, 1, 1), s_q, dtype=torch.int32, device=dev)
    amax = torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32)

    itype = getattr(cudnn.data_type, _CUDNN_ITYPE[in_key])
    g = cudnn.pygraph(io_data_type=itype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v = g.tensor_like(Qb), g.tensor_like(pools["k_c"]), g.tensor_like(pools["v_c"])

    def _sf(dims):
        return g.tensor(
            dim=list(dims),
            stride=[dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1],
            data_type=cudnn.data_type.FP8_E8M0,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )

    dq, dk, dv = _sf(sfq_dims), _sf(pools["sfk_g"].shape), _sf(pools["sfv_g"].shape)
    tk, tv = g.tensor_like(pools["bt_k"]), g.tensor_like(pools["bt_v"])
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)
    sinks = torch.randn(1, H, 1, 1, device=dev) if sink else None
    kw = {}
    if sink:
        kw["sink_token"] = g.tensor_like(sinks)
    if window_left is not None:
        kw["diagonal_band_left_bound"] = window_left
    if max_seq_len is not None:
        kw["paged_attention_max_seq_len_kv"] = max_pages * P if max_seq_len == "default" else max_seq_len
    kw.update({"seq_len_q": sq_t, "seq_len_kv": sk_t})
    o, st, amax_o = g.sdpa_mxfp8(
        q=q,
        k=k,
        v=v,
        descale_q=dq,
        descale_k=dk,
        descale_v=dv,
        attn_scale=scale,
        generate_stats=stats,
        use_causal_mask_bottom_right=causal_br,
        use_padding_mask=True,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        **kw,
    )
    o.set_output(True).set_dim(list(Ob.shape)).set_stride(list(Ob.stride())).set_data_type(getattr(cudnn.data_type, _CUDNN_OTYPE[out_dt]))
    amax_o.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    stats_gpu = None
    if stats:
        stats_gpu = torch.empty(B, H, s_q, 1, device=dev, dtype=torch.float32)
        st.set_output(True).set_dim(list(stats_gpu.shape)).set_stride(list(stats_gpu.stride())).set_data_type(cudnn.data_type.FLOAT)
    vp = {
        q: Qb,
        k: pools["k_c"],
        v: pools["v_c"],
        dq: sfq_g,
        dk: pools["sfk_g"],
        dv: pools["sfv_g"],
        tk: pools["bt_k"],
        tv: pools["bt_v"],
        sq_t: slq,
        sk_t: slk,
        o: Ob,
        amax_o: amax,
    }
    if stats:
        vp[st] = stats_gpu
    if sink:
        vp[kw["sink_token"]] = sinks
    ref_in = dict(
        qd=Q8.float() * dqq,
        kd_pool=pools["kd"],
        vd_pool=pools["vd"],
        bt_k=pools["bt_k"].squeeze(1).squeeze(-1),
        bt_v=pools["bt_v"].squeeze(1).squeeze(-1),
        seq_lens=seq_lens,
        scale=scale,
        causal_br=causal_br,
        window_left=window_left,
        sinks=sinks,
    )
    return g, vp, Ob, stats_gpu, amax, ref_in


def _check_o(out, ref_o, out_dt, in_key):
    atol = 7e-2 if in_key == "e5m2" else 5e-2
    if out_dt in (torch.float8_e4m3fn, torch.float8_e5m2):  # gauge against the fp8 output-quantization floor
        floor = (ref_o - ref_o.to(out_dt).float()).abs().max().item()
        atol = max(atol, 3.0 * floor)
    torch.testing.assert_close(out, ref_o, atol=atol, rtol=0)
    return atol


def _run_graph_mxfp8(B, H, KH, P, max_pages, lens, hnd, *, want_split=None, **build_kw):
    import cudnn
    import cudnn.sdpa  # noqa: F401 — registers the FROST engines
    from cudnn.sdpa.fwd.engines import engine_name

    g, vp, Ob, stats_gpu, amax, ref_in = _build_mxfp8(B, H, KH, P, max_pages, lens, hnd, **build_kw)
    name = mxfp8_engine_name("sm100", build_kw.get("d_qk", 256), build_kw.get("d_v", 256))
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    plan = select_engine(g, name)
    if want_split is not None:  # select a split plan explicitly: correctness does not ride the heuristic ranking
        names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
        wanted = (lambda s: s > 1) if want_split is True else (lambda s: s == want_split)
        idx = next((i for i, n in enumerate(names) if n.startswith(name) and wanted(g.plans[i].knobs.split_kv)), None)
        assert idx is not None, f"no {name} plan with split_kv={want_split}; knobs={[p.knobs for p in g.plans]}"
        g.select_plan(idx)
        plan = g.plans[idx]
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    # Rule 3: any blocking D2H in the FROST execute path is a bug.
    torch.cuda.set_sync_debug_mode("error")
    try:
        g.execute(vp, ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    ref_o, ref_lse = _ref_mxfp8(**ref_in)
    out = Ob.float()
    assert not torch.isnan(out).any(), "NaN in O"
    atol = _check_o(out, ref_o, build_kw.get("out_dt", torch.bfloat16), build_kw.get("in_key", "e4m3"))
    assert abs(amax.item() - ref_o.abs().max().item()) <= atol, f"amax {amax.item()} vs ref {ref_o.abs().max().item()}"
    live = ref_in["seq_lens"] > 0
    if (~live).any():
        assert out[~live].abs().max().item() == 0.0, "empty sequence must write O := 0"
    if stats_gpu is not None:
        # Same Stats tolerance as the dense MXFP8 suite (fp8 P / exp2 emulation).
        got_lse = stats_gpu.view(B, H, -1)
        torch.testing.assert_close(got_lse[live], ref_lse[live], atol=atol, rtol=3e-2)
        if (~live).any():
            assert torch.isinf(got_lse[~live]).all() and (got_lse[~live] < 0).all(), "empty sequence must write LSE := -inf"
    return plan


# --- decode ------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page_size", [128, 256])
def test_paged_mxfp8_graph_matches_reference(hnd, page_size):
    """Decode: mixed lengths incl. 0 and 1, GQA 8:2, tile-unaligned tails, Stats."""
    _run_graph_mxfp8(5, 8, 2, page_size, -(-1100 // page_size), [300, 77, 0, 1, 1024], hnd, stats=True)


@pytest.mark.L0
@pytest.mark.parametrize("window_left", [128, 33], ids=["w128", "w33"])
def test_paged_mxfp8_graph_sliding_window_causal_br(window_left):
    _run_graph_mxfp8(3, 8, 2, 128, 8, [1000, 40, 513], False, s_q=4, causal_br=True, window_left=window_left, stats=True)


@pytest.mark.L0
def test_paged_mxfp8_graph_separate_v_table():
    """K and V pools behind different block tables (the graph's two-table contract)."""
    _run_graph_mxfp8(3, 8, 2, 128, 6, [500, 130, 700], False, stats=True, separate_v=True)


@pytest.mark.L0
def test_paged_mxfp8_graph_batch_innermost_block_table():
    """Block tables declared batch-innermost (strides (1, ., B, .)) bind as views."""
    _run_graph_mxfp8(3, 8, 2, 128, 6, [500, 130, 700], False, batch_inner=True)


@pytest.mark.L0
def test_paged_mxfp8_graph_all_empty_batch():
    """Every sequence empty: O := 0 and LSE := -inf, nothing is loaded."""
    _run_graph_mxfp8(3, 8, 2, 128, 4, [0, 0, 0], False, stats=True)


@pytest.mark.L0
def test_paged_mxfp8_graph_declared_max_seq_len_below_table_reach():
    _run_graph_mxfp8(2, 8, 2, 128, 16, [1000, 1500], False, max_seq_len=1536)


# --- prefill-shaped -----------------------------------------------------------


@pytest.mark.L0
def test_paged_mxfp8_graph_prefill_shaped_s_q():
    """Chunked prefill: S_q > 1 with the chunk at the end of each sequence (bottom-right causal)."""
    _run_graph_mxfp8(2, 4, 2, 128, 8, [700, 300], False, s_q=64, causal_br=True, stats=True)


# --- split-KV / scale ---------------------------------------------------------


@pytest.mark.L0
def test_paged_mxfp8_graph_split_kv():
    """A KV split over pools (8k tokens, one KV head), selected explicitly: the fp32 partials recombine through the shared combine."""
    plan = _run_graph_mxfp8(1, 4, 1, 128, 64, [8000], False, stats=True, want_split=True)
    assert plan.knobs.split_kv > 1


# --- direct adapter: CUDA-graph replay ---------------------------------------


@pytest.mark.L0
def test_paged_mxfp8_adapter_cuda_graph_replay_no_host_sync():
    """Captured once at fixed B; seq_lens CONTENT changes between replays. The
    sync-debug mode is armed INSIDE the capture (torch's own capture_begin/end synchronize)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, max_pages = 8, 16, 4, 128, 16
    dev = "cuda"
    fp8 = _FP8["e4m3"]
    pools = _pools_mxfp8(B, KH, P, max_pages, False, fp8, seed=1)
    Qf = torch.randn(B, H, 1, D_MXFP8, device=dev) * 0.5
    Q8, sfq, dqq, sfq_dims = _quantize(Qf, B, H, 1, D_MXFP8, fp8, columnwise=False)
    Qb = Q8.permute(0, 2, 1, 3).contiguous().transpose(1, 2)
    sfq_g = sfq.view(torch.uint8).reshape(sfq_dims)
    Ob = torch.empty(B, 1, H, D_MXFP8, device=dev, dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)
    amax = torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32)
    seq_lens = torch.full((B,), 1000, dtype=torch.int32, device=dev)
    seq_q = torch.ones(B, dtype=torch.int32, device=dev)
    bt = pools["bt_k"].view(B, max_pages)
    api = SdpaFwdDslSm100(
        sample_q=Qb,
        sample_k=pools["k_c"],
        sample_v=pools["v_c"],
        sample_o=Ob,
        sample_lse=lse,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        dtype_o=torch.bfloat16,
        paged_page_size=P,
        paged_max_seq_len_kv=max_pages * P,
        split_kv=4,
        sample_amax_o=amax,
    )
    api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)

    def run():
        api.execute(
            Qb,
            pools["k_c"],
            pools["v_c"],
            Ob,
            lse_tensor=lse,
            seq_kv_lens=seq_lens,
            seq_q_lens=seq_q,
            sf_q=sfq_g,
            sf_k=pools["sfk_g"],
            sf_v=pools["sfv_g"],
            amax_o=amax,
            block_table=bt,
            workspace=ws,
        )

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        run()
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    try:
        prev = torch.cuda.get_sync_debug_mode()
        with torch.cuda.graph(cg, stream=s):
            torch.cuda.set_sync_debug_mode("error")
            try:
                run()
            finally:
                torch.cuda.set_sync_debug_mode(prev)
        scale = 1.0 / math.sqrt(D_MXFP8)
        for new_lens in ([5, 1024, 77, 128, 129, 1, 512, 1000], [2048] * B, [0, 1, 2, 3, 4, 5, 6, 7]):
            seq_lens.copy_(torch.tensor(new_lens, dtype=torch.int32))
            cg.replay()
            torch.cuda.synchronize()
            ref_o, ref_lse = _ref_mxfp8(Q8.float() * dqq, pools["kd"], pools["vd"], bt, bt, seq_lens, scale)
            live = seq_lens > 0
            torch.testing.assert_close(Ob.float(), ref_o, atol=5e-2, rtol=0)
            torch.testing.assert_close(lse.view(B, H, 1)[live], ref_lse[live], atol=5e-2, rtol=3e-2)
    finally:
        cg.reset()


@pytest.mark.L0
def test_paged_mxfp8_graph_e5m2_sink_swa():
    """The paged loader composes with the loader-independent features (E5M2 in, fp8 out, sink, sliding window)."""
    _run_graph_mxfp8(3, 8, 2, 128, 9, [1000, 1, 513], False, in_key="e5m2", out_dt=torch.float8_e4m3fn, stats=True, sink=True, window_left=300)


@pytest.mark.L0
def test_paged_mxfp8_graph_sink_persistent_tiles_repeat():
    """More clusters than the device holds resident, so CTAs walk several tiles. The next tile's
    prologue parks SF_Q/K in O_0's TMEM head, which the epilogue (slower with a sink) must read first."""
    for _ in range(8):
        _run_graph_mxfp8(10, 32, 8, 128, 8, [400, 1, 1024, 17, 3] * 2, True, stats=True, s_q=512, causal_br=True, sink=True, d_qk=128, d_v=128)


@pytest.mark.L0
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param((128, 128), id="d128"),
        pytest.param((192, 128), id="d192x128"),
        pytest.param((512, 512), id="d512"),
    ],
)
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
def test_paged_mxfp8_graph_other_flavors(dims, hnd):
    d_qk, d_v = dims
    _run_graph_mxfp8(3, 8, 2, 128, 6, [700, 2, 129], hnd, d_qk=d_qk, d_v=d_v, stats=True, s_q=2, causal_br=True)  # L >= s_q: no keyless rows


@pytest.mark.L0
@pytest.mark.parametrize("dims", [(128, 128), (256, 256), (192, 128), (512, 512)], ids=["d128", "d256", "d192x128", "d512"])
def test_paged_mxfp8_adapter_sm107_device_contract(monkeypatch, dims):
    """check_support on a mocked cc 10.7 device: MXFP8 pools are ACCEPTED on d128 / d256 (the cc 10.7 row's
    paged_d_shapes -- the sm107 d128 / d256 MXFP8 kernels carry their own PAGED_KV loader) and declined on
    d192x128 / d512 by the Rubin paged clause; the same adapter accepts every flavor on the real SM100 device.
    The DSL's sm_107a model is monkeypatched (as the f16 twin does), so the paged capability boundary itself
    is what is checked, not the worker's release DSL."""
    from cudnn.frost import buffers
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    d_qk, d_v = dims
    B, H, KH, P, max_pages = 2, 8, 2, 128, 4
    dev = "cuda"
    pools = _pools_mxfp8(B, KH, P, max_pages, False, _FP8["e4m3"], d_qk=d_qk, d_v=d_v)
    Qb = torch.zeros(B, 1, H, d_qk, device=dev, dtype=torch.float8_e4m3fn).transpose(1, 2)
    Ob = torch.empty(B, 1, H, d_v, device=dev, dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)

    def _api():
        return SdpaFwdDslSm100(
            sample_q=Qb,
            sample_k=pools["k_c"],
            sample_v=pools["v_c"],
            sample_o=Ob,
            sample_lse=lse,
            seq_kv_lens_present=True,
            seq_q_lens_present=True,
            dtype_o=torch.bfloat16,
            paged_page_size=P,
            paged_max_seq_len_kv=max_pages * P,
        )

    _api().check_support()  # the real SM100 device: every flavor
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 7))
    if dims in ((128, 128), (256, 256)):
        try:
            _api().check_support()
        except NotImplementedError as e:  # an unrelated mocked-device decline fails visibly with its own text
            assert "Rubin paged KV" not in str(e), e
            raise
    else:
        with pytest.raises(NotImplementedError, match=r"Rubin paged KV.*MXFP8 D128/D256"):
            _api().check_support()


@pytest.mark.L0
def test_paged_mxfp8_adapter_rejects_unequal_table_extents():
    """Direct API: K and V block tables of different page-axis extents are declined by name in
    execute() (the kernel compiles both tables on one dynamic extent and reads its KV maximum
    from the K table); equal extents execute. The graph path declines the same mismatch in
    graph_analyzer."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, max_pages = 2, 8, 2, 128, 4
    dev = "cuda"
    fp8 = _FP8["e4m3"]
    pools = _pools_mxfp8(B, KH, P, max_pages, False, fp8, seed=1)
    Q8, sfq, _, sfq_dims = _quantize(torch.randn(B, H, 1, D_MXFP8, device=dev) * 0.5, B, H, 1, D_MXFP8, fp8, columnwise=False)
    Qb = Q8.permute(0, 2, 1, 3).contiguous().transpose(1, 2)
    Ob = torch.empty(B, 1, H, D_MXFP8, device=dev, dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty(B, H, 1, device=dev, dtype=torch.float32)
    amax = torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32)
    bt = pools["bt_k"].view(B, max_pages)
    api = SdpaFwdDslSm100(
        sample_q=Qb,
        sample_k=pools["k_c"],
        sample_v=pools["v_c"],
        sample_o=Ob,
        sample_lse=lse,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        dtype_o=torch.bfloat16,
        paged_page_size=P,
        paged_max_seq_len_kv=max_pages * P,
    )
    api.check_support()
    api.compile()
    ex = dict(
        lse_tensor=lse,
        seq_kv_lens=torch.full((B,), 300, dtype=torch.int32, device=dev),
        seq_q_lens=torch.ones(B, dtype=torch.int32, device=dev),
        sf_q=sfq.view(torch.uint8).reshape(sfq_dims),
        sf_k=pools["sfk_g"],
        sf_v=pools["sfv_g"],
        amax_o=amax,
        workspace=torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8),
    )
    wider = torch.cat([bt, bt[:, :2]], dim=1).contiguous()  # a V table two pages wider, otherwise valid
    with pytest.raises(ValueError, match="same page-axis extent"):
        api.execute(Qb, pools["k_c"], pools["v_c"], Ob, block_table=bt, block_table_v=wider, **ex)
    api.execute(Qb, pools["k_c"], pools["v_c"], Ob, block_table=bt, block_table_v=bt.clone(), **ex)
    torch.cuda.synchronize()
    assert not torch.isnan(Ob.float()).any()


# --- declines -----------------------------------------------------------------


@pytest.mark.L0
def test_paged_mxfp8_graph_declines_off_contract():
    """Plan-time declines stay plan-time: no MXFP8 engine plan is offered, nothing compiles."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from frost_test_utils import offers_engine
    from cudnn.sdpa.fwd.engines import engine_name

    def _plans(P, **kw):
        g, *_ = _build_mxfp8(2, 8, 2, P, 4, [100, 200], False, **kw)
        try:
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A])
        except (cudnn.cudnnGraphNotSupportedError, ValueError):
            return None
        return g

    def _offers(g):
        return g is not None and offers_engine(g, mxfp8_engine_names())

    assert _offers(_plans(128))
    assert not _offers(_plans(64)), "F8_128x4 pools hold whole 128-row SF atoms: page_size 64 is off-contract"
    assert not _offers(_plans(128, d_qk=64, d_v=64)), "MXFP8 is exact-native: no d64 envelope"
    assert _offers(_plans(128, q_bhsd=True, s_q=4)), "BHSD Q/O bind natively when s_q > 1 too"
    assert _offers(_plans(128, mixed_layout=True)), "K and V layout kinds are independent"


@pytest.mark.L0
@pytest.mark.parametrize("k_hnd,v_hnd", [(False, True), (True, False)])
@pytest.mark.parametrize("kh", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "d,d_v,cga,s_q,split",
    [
        (64, 64, 1, 3, 2),
        (128, 128, 1, 3, 2),
        (128, 128, 2, 3, 1),
        (192, 128, 2, 3, 1),
        (256, 256, 2, 33, 1),
        (256, 256, 2, 3, 2),
        (512, 512, 4, 3, 1),
    ],
)
def test_paged_independent_pool_layouts(k_hnd, v_hnd, kh, dtype, d, d_v, cga, s_q, split):
    """Each pool keeps its own strides, including ambiguous singleton head layouts."""
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    _run_graph(
        2,
        8,
        kh,
        d,
        16,
        16,
        [251, 129],
        k_hnd,
        d_v=d_v,
        dtype=dtype,
        stats=True,
        s_q=s_q,
        pack_gqa=False,
        causal_br=True,
        v_hnd=v_hnd,
        replay=True,
        explicit_knobs=SdpaFwdKnobs(sched_policy=0, tile_m=128, tile_n=128, cga=cga, pack_gqa=False, split_kv=split),
    )


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("dims", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_paged_thd_independent_pool_layouts(hnd, dims):
    _run_thd_graph(dims, hnd, v_hnd=not hnd, q_lens=[37, 130, 5], kv_lens=[300, 77, 129], pack_gqa=False)


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("in_key", ["e4m3", "e5m2"])
@pytest.mark.parametrize("split", [1, 2])
def test_paged_fp8_independent_pool_layouts(hnd, d, in_key, split):
    _run_graph_fp8(3, 8, 2, d, 16, 20, [300, 0, 129], hnd, v_hnd=not hnd, in_key=in_key, stats=True, s_q=3, explicit_split=split, causal="bottom_right")


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("dims", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_paged_mxfp8_independent_pool_layouts(hnd, dims):
    _run_graph_mxfp8(3, 8, 2, 128, 3, [257, 0, 129], hnd, d_qk=dims[0], d_v=dims[1], stats=True, s_q=3, mixed_layout=True, separate_v=True)


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("in_key", ["e4m3", "e5m2"])
@pytest.mark.parametrize(
    "s_q,H,KH,pack,hnd,P,out_key,stats,causal",
    [
        (1, 8, 2, True, True, 16, "bf16", True, "bottom_right"),
        (9, 8, 2, False, False, 128, "fp16", True, "top_left"),
        (17, 16, 2, True, False, 16, "e4m3", False, "bottom_right"),
        (3, 8, 8, False, True, 256, "e5m2", True, None),
    ],
)
def test_paged_graph_fp8_sink(d, in_key, s_q, H, KH, pack, hnd, P, out_key, stats, causal, split=1):
    """Sink epilogue composes with paged loading, including trimmed and keyless Q.

    Both FP8 flavors, independent K/V layouts, packed/unpacked GQA, MHA and
    multiple Q tiles are exercised. Each head's sink has a different magnitude.
    """
    sinks = torch.linspace(-120.0, 120.0, H, device="cuda", dtype=torch.float32).view(1, H, 1, 1)
    _run_graph_fp8(
        5,
        H,
        KH,
        d,
        P,
        -(-513 // P),
        [513, 127, 257, 0, 1],
        hnd,
        in_key=in_key,
        out_dt=_FP8_OUT[out_key],
        stats=stats,
        s_q=s_q,
        causal=causal,
        window_left=128,
        explicit_split=split,
        explicit_pack=pack,
        v_hnd=not hnd,
        sinks=sinks,
        q_lens=[s_q, max(1, s_q // 2), 0, s_q, s_q],
    )


@pytest.mark.L0
@pytest.mark.parametrize("d,cga", [(64, 1), (128, 1), (128, 2), (256, 1)])
def test_paged_graph_fp8_sink_rebind_replay(d, cga, split=1):
    """A retained graph reads changed lengths, sinks and table contents on device.

    Rebinding the graph uses new allocations; poisoning O/Stats/Amax before
    replay ensures the capture actually writes every output, including dead rows.
    """
    import cudnn

    B, H, KH, P, pages, s_q = 4, 8, 2, 16, 20, 4
    sinks = torch.linspace(-12.0, 12.0, H, device="cuda").view(1, H, 1, 1)
    g, vp, ws, buffers, tensors = _run_graph_fp8(
        B,
        H,
        KH,
        d,
        P,
        pages,
        [320] * B,
        True,
        s_q=s_q,
        causal="bottom_right",
        window_left=128,
        explicit_split=split,
        explicit_cga=cga,
        sinks=sinks,
        return_case=True,
    )
    # Independent storage for every operand, retaining each declared stride.
    vp = {tensor: value.clone(memory_format=torch.preserve_format) for tensor, value in vp.items()}
    buffers = {name: vp[tensor] for name, tensor in tensors.items()}
    stream = torch.cuda.Stream()
    handle = cudnn.create_handle()
    cudnn.set_stream(handle, stream.cuda_stream)
    captured = torch.cuda.CUDAGraph()
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            g.execute(vp, ws, handle=handle)
        stream.synchronize()
        with torch.cuda.graph(captured, stream=stream):
            g.execute(vp, ws, handle=handle)
        for lens, qlens, sink_value in [([1, 0, 129, 257], [4, 4, 0, 2], -120.0), ([320, 127, 0, 17], [1, 4, 4, 0], 120.0)]:
            buffers["seq_kv"].copy_(torch.tensor(lens, device="cuda", dtype=torch.int32).view(B, 1, 1, 1))
            buffers["seq_q"].copy_(torch.tensor(qlens, device="cuda", dtype=torch.int32).view(B, 1, 1, 1))
            buffers["sinks"].fill_(sink_value)
            buffers["k_table"].copy_(buffers["k_table"].roll(1, dims=2))
            buffers["v_table"].copy_(buffers["k_table"])
            ref_o, ref_lse = _ref_fp8(
                buffers["q"].transpose(1, 2),
                buffers["k"],
                buffers["v"],
                buffers["k_table"].view(B, pages),
                buffers["seq_kv"].view(B),
                True,
                1.0 / math.sqrt(d),
                buffers["descale_q"].item(),
                buffers["descale_k"].item(),
                buffers["descale_v"].item(),
                "e4m3",
                s_q,
                pages * P,
                diag_align=cudnn.diagonal_alignment.BOTTOM_RIGHT,
                left_bound=128,
                right_bound=0,
                sinks=buffers["sinks"],
                seq_q_lens=buffers["seq_q"],
            )
            for name in ("o", "lse", "amax_o"):
                buffers[name].fill_(float("nan"))
            torch.cuda.set_sync_debug_mode("error")
            try:
                captured.replay()
            finally:
                torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            _check_fp8_o(buffers["o"].float(), ref_o, torch.float16, "e4m3")
            torch.testing.assert_close(buffers["lse"].view(B, H, s_q), ref_lse, atol=_fp8_lse_atol(d), rtol=0)
            assert abs(buffers["amax_o"].item() - ref_o.abs().max().item()) <= 0.03
    finally:
        captured.reset()
        cudnn.destroy_handle(handle)


@pytest.mark.L0
@pytest.mark.parametrize(
    "page_size,hnd,q_tokens,pack,split,cga",
    [(16, False, 1, True, 1, 1), (8, True, 2, False, 1, 2), (128, False, 8, True, 2, 2)],
)
def test_paged_graph_fp8_d192_mimo(page_size, hnd, q_tokens, pack, split, cga):
    """Exercise both unequal-width pools with scattered pages, dead slots and a partial final page."""
    sink = torch.linspace(-3, 3, 64, device="cuda").view(1, 64, 1, 1) if q_tokens == 8 else None
    plan = _run_graph_fp8(
        3,
        64,
        4,
        192,
        page_size,
        -(-273 // page_size),
        [273, 129, 0],
        hnd,
        v_table_layout="reverse_pool",
        sinks=sink,
        window_left=129 if sink is not None else None,
        d_v=128,
        v_hnd=not hnd,
        s_q=q_tokens,
        out_dt=torch.float8_e4m3fn,
        causal="bottom_right",
        explicit_pack=pack,
        explicit_split=split,
        explicit_cga=cga,
    )
    assert plan.engine_id == 20525


@pytest.mark.L0
@pytest.mark.parametrize("page_size,hnd,split", [(8, False, 1), (64, True, 2), (128, False, 1), (256, True, 2)])
def test_paged_graph_fp8_d256_page_boundaries(page_size, hnd, split):
    """Rank-5 dimension slabs keep their tile pitch across short/long pages."""
    _run_graph_fp8(
        5,
        8,
        2,
        256,
        page_size,
        -(-513 // page_size),
        [513, 129, 128, 1, 0],
        hnd,
        v_hnd=not hnd,
        s_q=17,
        stats=True,
        causal="bottom_right",
        window_left=200,
        explicit_split=split,
        explicit_cga=1,
        explicit_pack=True,
        q_lens=[17, 3, 0, 17, 17],
    )


@pytest.mark.L1
@pytest.mark.parametrize("d,h,s_q", [(128, 8, 1), (256, 8, 1), (256, 2, 4)])
def test_paged_graph_fp8_swap_ab_right_band_near_int32_keys(d, h, s_q):
    """A bottom-right right band of a cache close to 2**31 keys keeps each row's window on the swap-AB tile: the band's last key
    (row + diagonal + right bound) saturates at INT32_MAX instead of wrapping and masking the whole row. The block table points
    every logical page at four physical pages, so the cache costs a 64 MiB table. test_sdpa_fwd_fp8_sm100.py runs it on cc 10.7."""
    import cudnn
    from cudnn.sdpa import graph_analyzer  # noqa: F401 — importing cudnn.sdpa registers the FROST engines

    P, NP, left, right = 128, 4, 64, 256
    s_kv = 2**31 - P  # the last row's band edge q + (s_kv - s_q) + right passes INT32_MAX
    B, KH, dev = 1, 1, "cuda"
    q8, dq = _fp8_quant(torch.randn(B, s_q, h, d, device=dev) * 0.5, "e4m3")
    k_pool, dk = _fp8_quant(torch.randn(NP, P, KH, d, device=dev) * 0.5, "e4m3")
    v_pool, dv = _fp8_quant(torch.randn(NP, P, KH, d, device=dev) * 0.5, "e4m3")
    k_c, v_c = k_pool.permute(0, 2, 1, 3), v_pool.permute(0, 2, 1, 3)
    bt = (torch.arange(s_kv // P, device=dev) % NP).to(torch.int32).view(B, 1, -1, 1)
    slq = torch.full((B, 1, 1, 1), s_q, dtype=torch.int32, device=dev)
    slk = torch.full((B, 1, 1, 1), s_kv, dtype=torch.int32, device=dev)
    q_gpu = q8.transpose(1, 2)
    o_gpu = torch.empty(B, s_q, h, d, device=dev, dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.empty(B, h, s_q, 1, device=dev, dtype=torch.float32)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v, tk, sq_t, sk_t = (g.tensor_like(x) for x in (q_gpu, k_c, v_c, bt, slq, slk))
    scales = [g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT) for _ in range(6)]
    names = ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o")
    o, st, _, _ = g.sdpa_fp8(
        q=q,
        k=k,
        v=v,
        **dict(zip(names, scales)),
        attn_scale=1.0 / math.sqrt(d),
        generate_stats=True,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tk,
        paged_attention_max_seq_len_kv=s_kv,
        diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        left_bound=left,
        right_bound=right,
    )
    o.set_output(True).set_dim(list(o_gpu.shape)).set_stride(list(o_gpu.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim(list(lse.shape)).set_stride(list(lse.stride())).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    arch = "sm107" if torch.cuda.get_device_capability() == (10, 7) else "sm100"
    select_engine(g, fp8_engine_names(arch=arch))
    name = g.get_plan_name_at_index(g._plan_index)
    assert f"sdpa_fwd_{arch}_d128_fp8_swap_ab" in name, name
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    one = torch.ones(1, 1, 1, 1, device=dev)
    descales = [one * dq, one * dk, one * dv, one, one, one]
    g.execute({q: q_gpu, k: k_c, v: v_c, tk: bt, sq_t: slq, sk_t: slk, o: o_gpu, st: lse, **dict(zip(scales, descales))}, ws)
    torch.cuda.synchronize()
    for row in range(s_q):
        keys = torch.arange(s_kv - s_q + row - left + 1, min(s_kv, s_kv - s_q + row + right + 1), device=dev)  # the band, in the sequence
        kw = k_pool[bt.view(-1)[keys // P].long(), keys % P, 0].double() * dk
        vw = v_pool[bt.view(-1)[keys // P].long(), keys % P, 0].double() * dv
        s = (q8[0, row].double() * dq) @ kw.T / math.sqrt(d)
        torch.testing.assert_close(lse[0, :, row, 0].double(), torch.logsumexp(s, dim=1), atol=_fp8_lse_atol(d), rtol=0)
        _check_fp8_o(o_gpu[0, :, row].float(), (torch.softmax(s, dim=1) @ vw).float(), torch.bfloat16, "e4m3")


@pytest.mark.L0
def test_paged_graph_fp8_d256_matches_dense_arithmetic():
    """Independent paged loads preserve the D256 single-Q body's arithmetic exactly (pinned: paged decode of this shape leads
    with the swap-AB tile, whose running-max cadence differs)."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from cudnn.sdpa.fwd.kernels.sm100.d256_fp8_single_q.contract import NAME, Geometry

    single_q = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[NAME]
    record = (single_q, Geometry().canonical_knobs(SdpaFwdKnobs(pack_gqa=False, split_kv=1, sched_policy=0)).to_public())
    sinks = torch.linspace(-120.0, 120.0, 8, device="cuda").view(1, 8, 1, 1)
    _, _, _, bufs, _ = _run_graph_fp8(
        5,
        8,
        8,
        256,
        256,
        3,
        [513, 127, 257, 0, 1],
        True,
        in_key="e4m3",
        out_dt=torch.float8_e5m2,
        s_q=3,
        window_left=128,
        explicit_split=1,
        explicit_pack=False,
        v_hnd=False,
        sinks=sinks,
        q_lens=[3, 1, 0, 3, 3],
        return_case=True,
        record=record,
    )
    table, lengths = bufs["k_table"].view(5, 3), bufs["seq_kv"].view(5)
    # Both containers have logical PHND axes, regardless of physical storage.
    k, v = (_gather_pages_fp8(bufs[n], table, lengths.tolist(), True, 256, 768).transpose(1, 2).contiguous().transpose(1, 2) for n in ("k", "v"))
    o, lse, amax = torch.empty_like(bufs["o"]), torch.empty_like(bufs["lse"].squeeze(-1)), torch.empty_like(bufs["amax_o"])
    api = SdpaFwdDslSm100(
        sample_q=bufs["q"],
        sample_k=k,
        sample_v=v,
        sample_o=o,
        sample_lse=lse,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        has_sink=True,
        window_size_left=128,
        pertensor_fp8=True,
        dtype_o=o.dtype,
        sched_policy=0,
        cga=1,
        pack_gqa=False,
        split_kv=1,
    )
    api.check_support()
    api.compile()
    assert api._k_mod.CFG.TILE_K == 256 and not api._k_mod.CFG.PAGED_KV
    ws = torch.empty(max(1, api.scratch_workspace_bytes()), device="cuda", dtype=torch.uint8)
    api.execute(
        bufs["q"],
        k,
        v,
        o,
        lse_tensor=lse,
        sinks=sinks,
        seq_kv_lens=lengths,
        seq_q_lens=bufs["seq_q"].view(5),
        workspace=ws,
        descale_q=bufs["descale_q"],
        descale_k=bufs["descale_k"],
        descale_v=bufs["descale_v"],
        scale_o=bufs["scale_o"],
        amax_o=amax,
    )
    torch.testing.assert_close(o.float(), bufs["o"].float(), atol=0, rtol=0)
    torch.testing.assert_close(lse, bufs["lse"].squeeze(-1), atol=0, rtol=0)
    torch.testing.assert_close(amax, bufs["amax_o"], atol=0, rtol=0)


@pytest.mark.L0
@pytest.mark.parametrize("page_size,pack,split,has_sink", [(16, True, 1, True), (256, False, 2, False)])
def test_paged_graph_fp8_d256_persistent_batch_lengths(page_size, pack, split, has_sink):
    """Later work on a persistent CTA must load its new batch's live pages."""
    sinks = torch.linspace(-120.0, 120.0, 32, device="cuda").view(1, 32, 1, 1) if has_sink else None
    _run_graph_fp8(
        10,
        32,
        8,
        256,
        page_size,
        -(-513 // page_size),
        [513, 0, 1, 129, 256] * 2,
        pack,
        v_hnd=not pack,
        s_q=257,
        stats=True,
        causal="bottom_right",
        window_left=256,
        explicit_split=split,
        explicit_cga=1,
        explicit_pack=pack,
        q_lens=[257, 1, 0, 17, 257] * 2,
        sinks=sinks,
    )


@pytest.mark.L0
@pytest.mark.parametrize(
    "page_size,s_q,split,pack,in_key,out_dt,causal,window",
    [
        (8, 1, 1, True, "e4m3", torch.bfloat16, None, None),
        (16, 2, 4, True, "e4m3", torch.float8_e4m3fn, "bottom_right", None),
        (32, 16, 1, False, "e5m2", torch.float16, "top_left", 64),
        (64, 16, 4, False, "e5m2", torch.float8_e5m2, "bottom_right", 128),
        (128, 257, 1, True, "e4m3", torch.bfloat16, "bottom_right", 256),
        (256, 2, 4, True, "e4m3", torch.bfloat16, None, None),
    ],
)
def test_paged_graph_fp8_d512_boundaries(page_size, s_q, split, pack, in_key, out_dt, causal, window):
    """Empty batches, partial pages and later persistent tiles use live page counts."""
    _run_graph_fp8(
        5,
        8,
        2,
        512,
        page_size,
        -(-513 // page_size),
        [513, 0, 1, 129, 256],
        pack,
        in_key=in_key,
        out_dt=out_dt,
        s_q=s_q,
        explicit_split=split,
        explicit_pack=pack,
        causal=causal,
        window_left=window,
        v_hnd=not pack,
        q_lens=[s_q, 1, 0, min(2, s_q), s_q],
        sinks=torch.linspace(-3, 3, 8, device="cuda").view(1, 8, 1, 1) if page_size in (16, 128) else None,
    )


@pytest.mark.L0
@pytest.mark.parametrize("hnd,split", [(False, 1), (True, 4)])
def test_paged_graph_fp8_d512_head_envelope(hnd, split):
    _run_graph_fp8(
        3,
        4,
        2,
        384,
        16,
        17,
        [257, 0, 129],
        hnd,
        d_v=320,
        out_dt=torch.bfloat16,
        s_q=2,
        explicit_split=split,
        explicit_pack=True,
        head_padding=True,
    )
