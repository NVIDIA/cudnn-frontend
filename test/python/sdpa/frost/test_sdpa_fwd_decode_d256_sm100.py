# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The d256 DECODE tile of the FROST SM100 f16/bf16 engine (sm100/d256_f16_swap_ab/kernel.py).

Decode-shaped d256 graphs (S_q x packed heads <= 16 rows,
``config_sm100.D256_DECODE_ROUTED_MAX_Q_ROWS``) lower onto the swap-AB tile --
KV tokens on the MMA M axis, the packed Q rows on N -- instead of the 256-row
prefill tile.  Same graph contract, explicit D256 implementation engines:
every test here pins the engine with ``select_engine`` and additionally asserts
WHICH template served the plan through the executor's ``kernel_template`` (a
decline or a fallback to the prefill tile fails instead of passing on the wrong
kernel).  The reference is an fp32 torch softmax over the dense K/V the pools
were built from.

Coverage: paged (page 16/32/64/128, NHD/HND) and dense padded caches, mixed
lengths incl. 0 and 1, PackGQA 8:1 / 16:1 / 32:2 and MHA, MTP bottom-right
causal at S_q 2 (8:1) and 4 (4:1) with per-batch Q lengths (dense padded-Q
trim), sliding window, right band, sink, Stats natural and base-2, fp16 and
bf16, the decode split policy (the serving shape leads unsplit with the split
as the runner-up plan; a small batch splits) plus forced splits with empty
ranges, CUDA-graph replay under ``set_sync_debug_mode("error")`` (Rule 3), the
32-column tile (N_Q = 32: explicitly selectable, and automatically routed
for the existing wide-launch domain), and routing boundaries including THD
queries, which stay on the prefill implementation. D128 paged units with at most eight live query rows use
this body's physical D128 envelope and half-width softmax group.
"""

import math

import pytest

import torch

from cudnn.frost.compiled_cache import positional_entry

from frost_test_utils import _is_plan_for, launch_f16, requires_dsl, requires_pre_rubin_blackwell, select_engine

pytestmark = [requires_pre_rubin_blackwell, requires_dsl]

D = 256
DECODE = "decode_d256_f16"
PREFILL = "prefill_d256_f16"


def _ref(q, k, v, lens, q_lens, scale, *, causal_br=False, window_left=None, window_right=None, sinks=None):
    """fp32 reference.  q [B, S_q, H, d]; k/v [B, S, KH, d] dense; per-batch KV
    lengths ``lens`` and Q lengths ``q_lens`` (rows past them: O := 0, LSE := -inf).
    Returns O [B, S_q, H, d_v] and the natural-log LSE [B, H, S_q]."""
    B, Sq, H, _ = q.shape
    KH = k.shape[2]
    G = H // KH
    dev = q.device
    if causal_br and window_right is None:
        window_right = 0  # bottom-right causal: the band's right edge is the diagonal itself
    O = torch.zeros(B, Sq, H, v.shape[3], dtype=torch.float32, device=dev)
    LSE = torch.full((B, H, Sq), float("-inf"), dtype=torch.float32, device=dev)
    for b in range(B):
        L = int(lens[b])
        Lq = int(q_lens[b]) if q_lens is not None else Sq
        if L == 0:
            if sinks is not None:
                LSE[b] = sinks.view(H, 1).expand(H, Sq)
                LSE[b, :, Lq:] = float("-inf")
            continue
        kk = k[b, :L].float().repeat_interleave(G, dim=1)
        vv = v[b, :L].float().repeat_interleave(G, dim=1)
        s = torch.einsum("qhd,khd->hqk", q[b].float(), kk) * scale
        key = torch.arange(L, device=dev).view(1, 1, L)
        qi = torch.arange(Sq, device=dev).view(1, Sq, 1)
        diag = (L - Lq) if causal_br else 0
        mask = torch.zeros(1, Sq, L, dtype=torch.bool, device=dev)
        if window_right is not None:
            mask |= key > qi + diag + window_right
        if window_left is not None:
            mask |= key < qi + diag - window_left
        s = s.masked_fill(mask, float("-inf"))
        s_ext = torch.cat([s, sinks.view(H, 1, 1).expand(H, Sq, 1)], dim=-1) if sinks is not None else s
        m = s_ext.amax(-1, keepdim=True)
        dead = torch.isinf(m) & (m < 0)
        m = torch.where(dead, torch.zeros_like(m), m)
        p = torch.exp(s_ext - m)
        l = p.sum(-1, keepdim=True)
        o = torch.einsum("hqk,khd->qhd", p[..., :L] / l.clamp_min(1e-30), vv)
        lse = (m + torch.log(l.clamp_min(1e-30))).squeeze(-1)
        lse = torch.where(dead.squeeze(-1), torch.full_like(lse, float("-inf")), lse)
        o = torch.where(dead.squeeze(-1).t().unsqueeze(-1), torch.zeros_like(o), o)
        o[Lq:] = 0
        lse[:, Lq:] = float("-inf")
        O[b] = o
        LSE[b] = lse
    return O, LSE


def _pools(k_dense, v_dense, P, hnd, seed=0):
    """Scatter dense [B, S, KH, d] K and [B, S, KH, d_v] V into page pools (scattered block table).
    Returns the containers the graph declares ([num_pages, KH, P, d] dims; HND
    compact or NHD storage through the strides) and the (B, 1, max_pages, 1) table."""
    B, S, KH, d = k_dense.shape
    dev, dtype = k_dense.device, k_dense.dtype
    max_pages = -(-S // P)
    num_pages = B * max_pages + 5
    g = torch.Generator(device="cpu").manual_seed(seed)
    bt = torch.randperm(num_pages, generator=g)[: B * max_pages].to(torch.int32).view(B, max_pages).to(dev)
    pad = max_pages * P - S
    dv = v_dense.shape[3]
    kp = torch.nn.functional.pad(k_dense, (0, 0, 0, 0, 0, pad)).view(B, max_pages, P, KH, d)
    vp = torch.nn.functional.pad(v_dense, (0, 0, 0, 0, 0, pad)).view(B, max_pages, P, KH, dv)
    if hnd:
        k_pool = torch.zeros(num_pages, KH, P, d, device=dev, dtype=dtype)
        v_pool = torch.zeros(num_pages, KH, P, dv, device=dev, dtype=dtype)
        k_pool[bt.view(-1).long()] = kp.view(-1, P, KH, d).permute(0, 2, 1, 3)
        v_pool[bt.view(-1).long()] = vp.view(-1, P, KH, dv).permute(0, 2, 1, 3)
        k_c, v_c = k_pool, v_pool
    else:
        k_pool = torch.zeros(num_pages, P, KH, d, device=dev, dtype=dtype)
        v_pool = torch.zeros(num_pages, P, KH, dv, device=dev, dtype=dtype)
        k_pool[bt.view(-1).long()] = kp.view(-1, P, KH, d)
        v_pool[bt.view(-1).long()] = vp.view(-1, P, KH, dv)
        k_c, v_c = k_pool.permute(0, 2, 1, 3), v_pool.permute(0, 2, 1, 3)
    return k_c, v_c, bt.view(B, 1, max_pages, 1).contiguous()


def _served_by(graph, plan_index):
    """The template file stem that serves the built plan (``kernel_template``
    on the FROST executor, see engines.lower_dsl_prefill)."""
    return graph._compiled_plans[plan_index]._compiled.kernel_template


def _run_graph(
    *,
    B,
    H,
    KH,
    s_q,
    lens,
    d=D,
    page=16,
    hnd=True,
    dtype=torch.float16,
    stats=True,
    stats_log2=False,
    causal_br=False,
    window_left=None,
    window_right=None,
    sink=False,
    q_lens=None,
    expect=DECODE,
    seed=0,
    split_kv=None,
    graph_kwargs=None,
    explicit_q_tile=None,
    d_v=None,
):
    """Build cuDNN's paged (``page`` > 0) or dense padded SDPA graph, pin the
    FROST engine (its first entry: the heuristics' own choice, split included --
    or, with ``split_kv``, its ranked entry carrying that split, a runner-up
    when the heuristics lead elsewhere), assert the serving template, execute
    under the D2H detector and compare O / Stats against :func:`_ref`.
    ``d_v``: V / O width when it differs from ``d`` (D192/V128 rides the D256 tile). Returns the pinned plan."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from cudnn.sdpa.fwd.engines import engine_name

    torch.manual_seed(seed)
    dev = "cuda"
    S = max(max(lens), 1)
    scale = 1.0 / math.sqrt(d)
    q_gpu = torch.randn(B, s_q, H, d, device=dev, dtype=dtype).transpose(1, 2)  # BHSD strides over a BSHD buffer
    k_dense = torch.randn(B, S, KH, d, device=dev, dtype=dtype)
    d_v = d if d_v is None else d_v
    v_dense = torch.randn(B, S, KH, d_v, device=dev, dtype=dtype)
    o_gpu = torch.empty(B, s_q, H, d_v, device=dev, dtype=dtype).transpose(1, 2)
    seq_kv = torch.tensor(lens, dtype=torch.int32, device=dev)
    seq_q = torch.tensor(q_lens if q_lens is not None else [s_q] * B, dtype=torch.int32, device=dev)
    # ``sink``: False = no sink, True = random logits, a number = that logit on every head.
    sinks = None if sink is False else (torch.randn(H, device=dev) * 2.0 if sink is True else torch.full((H,), float(sink), device=dev))

    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, **(graph_kwargs or {}))
    q = g.tensor_like(q_gpu)
    kw = dict(name="sdpa", generate_stats=stats, attn_scale=scale, use_padding_mask=True, stats_use_log2=stats_log2)
    if page:
        k_c, v_c, bt = _pools(k_dense, v_dense, page, hnd, seed)
        k, v = g.tensor_like(k_c), g.tensor_like(v_c)
        tk, tv = g.tensor_like(bt), g.tensor_like(bt)
        kw.update(paged_attention_k_table=tk, paged_attention_v_table=tv, paged_attention_max_seq_len_kv=S)
    else:
        k_c, v_c = k_dense.transpose(1, 2), v_dense.transpose(1, 2)  # BHSD view of the BSHD buffers
        k, v = g.tensor_like(k_c), g.tensor_like(v_c)
    slq, slk = seq_q.view(B, 1, 1, 1), seq_kv.view(B, 1, 1, 1)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)
    kw.update(q=q, k=k, v=v, seq_len_q=sq_t, seq_len_kv=sk_t)
    if causal_br:
        kw["use_causal_mask_bottom_right"] = True
    elif window_right is not None:
        kw["use_causal_mask"] = window_right == 0
        if window_right > 0:
            kw["diagonal_band_right_bound"] = window_right
    if window_left is not None:
        kw["sliding_window_length"] = window_left + 1
    sink_t = None
    if sinks is not None:
        sink_gpu = sinks.view(1, H, 1, 1).contiguous()
        sink_t = g.tensor_like(sink_gpu)
        kw["sink_token"] = sink_t
    o, st = g.sdpa(**kw)
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    stats_gpu = None
    if stats:
        stats_gpu = torch.empty(B, H, s_q, 1, device=dev, dtype=torch.float32)
        st.set_output(True).set_dim(stats_gpu.shape).set_stride(stats_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import LOOKAHEAD, SWAP_AB

    if 128 < d <= 256 or (d == 512 and expect == DECODE):
        selected_name = SWAP_AB if expect == DECODE else LOOKAHEAD
    elif 64 < d <= 128:
        selected_name = SWAP_AB if expect == DECODE else "sdpa_fwd_sm100_d128_single_q" if expect == "decode_d128_f16" else "sdpa_fwd_sm100_d128_multi_q"
    elif 0 < d <= 64:
        selected_name = "sdpa_fwd_sm100_d64_quadrant" if expect == "decode_d64_f16_quadrant" else "sdpa_fwd_sm100_d128_single_q"
    else:
        selected_name = engine_name()
    if explicit_q_tile is not None:
        from cudnn.engines.manifest import MANIFEST

        engine_id = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[selected_name]
        g.create_execution_plan(
            engine_id,
            {
                cudnn.knob_type.TILE_M: explicit_q_tile,
                cudnn.knob_type.TILE_N: 128,
                cudnn.knob_type.TILE_CGA_M: 1 if expect == DECODE else 2,
                cudnn.knob_type.SCHED_POLICY: 0,
                cudnn.knob_type.PACK_GQA: 0,
                cudnn.knob_type.SPLIT_KV: split_kv or 1,
            },
        )
        g.select_plan(g.get_execution_plan_count() - 1)
        plan = g.plans[g._plan_index]
    else:
        plan = select_engine(g, selected_name)
    if split_kv is not None and explicit_q_tile is None:
        names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
        idx = next((i for i, n in enumerate(names) if _is_plan_for(n, selected_name) and g.plans[i].knobs.split_kv == split_kv), None)
        assert idx is not None, f"no {selected_name} entry with split_kv={split_kv}; plans={names}"
        g.select_plan(idx)
        plan = g.plans[idx]
    idx = g._plan_index
    g.check_support()
    g.build_plans()
    assert _served_by(g, idx) == expect, f"plan {g.get_plan_name_at_index(idx)} served by {_served_by(g, idx)}, expected {expect}"
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    vp = {q: q_gpu, k: k_c, v: v_c, sq_t: slq, sk_t: slk, o: o_gpu}
    if page:
        vp.update({tk: bt, tv: bt})
    if stats:
        vp[st] = stats_gpu
    if sinks is not None:
        vp[sink_t] = sink_gpu
    # Rule 3: the execute path reads the per-batch lengths and page tables on
    # device; any blocking D2H here is a bug, not a slow path.
    torch.cuda.set_sync_debug_mode("error")
    try:
        g.execute(vp, ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    ref_o, ref_lse = _ref(
        q_gpu.transpose(1, 2), k_dense, v_dense, lens, q_lens, scale, causal_br=causal_br, window_left=window_left, window_right=window_right, sinks=sinks
    )
    out = o_gpu.transpose(1, 2).float()
    assert not torch.isnan(out).any(), "NaN in O"
    torch.testing.assert_close(out, ref_o, atol=2e-2 if dtype == torch.float16 else 5e-2, rtol=0)
    dead = torch.isinf(ref_lse)
    if dead.any():
        assert out.transpose(1, 2)[dead].abs().max().item() == 0.0, "dead rows must write O := 0"
    if stats:
        got_lse = stats_gpu.view(B, H, s_q)
        exp_lse = ref_lse * (1.4426950408889634 if stats_log2 else 1.0)
        torch.testing.assert_close(got_lse[~dead], exp_lse[~dead], atol=5e-3, rtol=0)
        if dead.any():
            assert torch.isinf(got_lse[dead]).all() and (got_lse[dead] < 0).all(), "dead rows must write LSE := -inf"
    if explicit_q_tile is not None:
        # Rebuild the declaration in a fresh graph using only the public
        # engine/knob record. No selected-plan or adapter state is inherited.
        engine_id, public = g.get_engine_and_knobs_at_index(idx)
        g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, **(graph_kwargs or {}))
        replay_kw = dict(kw)
        replay_vp = {}
        for port in ("q", "k", "v", "seq_len_q", "seq_len_kv", "paged_attention_k_table", "paged_attention_v_table", "sink_token"):
            if port in kw:
                buffer = vp[kw[port]]
                tensor = g.tensor_like(buffer)
                replay_kw[port] = tensor
                replay_vp[tensor] = buffer
        replay_o, replay_stats = g.sdpa(**replay_kw)
        replay_o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
        replay_vp[replay_o] = o_gpu
        if stats:
            replay_stats.set_output(True).set_dim(stats_gpu.shape).set_stride(stats_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
            replay_vp[replay_stats] = stats_gpu
        vp = replay_vp
        g.validate()
        g.build_operation_graph()
        g.create_execution_plan(engine_id, public)
        g.select_plan(0)
        g.check_support()
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
        assert _served_by(g, g._plan_index) == expect
        metadata = g._compiled_plans[g._plan_index]._compiled.implementation_config
        assert metadata["query_tile"] == explicit_q_tile
        assert metadata["cga"] == (1 if expect == DECODE else 2)
        expected_o = o_gpu.clone()
        expected_stats = stats_gpu.clone() if stats else None
        handle = cudnn.create_handle()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        cudnn.set_stream(handle, capture_stream.cuda_stream)
        captured = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    g.execute(vp, ws, handle=handle)
            capture_stream.synchronize()
            with torch.cuda.graph(captured, stream=capture_stream):
                previous_sync_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    g.execute(vp, ws, handle=handle)
                finally:
                    torch.cuda.set_sync_debug_mode(previous_sync_mode)
            v_c.mul_(0.5)
            o_gpu.fill_(float("nan"))
            if stats:
                stats_gpu.fill_(float("nan"))
            captured.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(o_gpu, expected_o * 0.5, atol=2e-3, rtol=5e-3)
            if stats:
                torch.testing.assert_close(stats_gpu, expected_stats, atol=0, rtol=0)
        finally:
            torch.cuda.synchronize()
            cudnn.destroy_handle(handle)
    return plan


# --- accept: the decode tile serves the contract ------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("hnd", [False, True], ids=["NHD", "HND"])
@pytest.mark.parametrize("page", [16, 32, 64, 128])
def test_decode_graph_paged_page_sizes(page, hnd):
    """Qwen3.5-shaped 32/2 (PackGQA 16:1) decode over pages of every admitted
    size: mixed lengths incl. 0 and 1, a tile-unaligned tail, a length ending on
    a page/tile boundary; Stats out."""
    _run_graph(B=5, H=32, KH=2, s_q=1, lens=[300, 77, 0, 1, 1024], page=page, hnd=hnd)


@pytest.mark.L0
@pytest.mark.parametrize(("H", "KH"), [(8, 1), (16, 1), (32, 2), (16, 4), (4, 4)], ids=["8to1", "16to1", "32to2", "16to4", "mha"])
def test_decode_graph_head_groups(H, KH):
    """PackGQA 8:1 and 16:1 (one and two tokens per 16-row tile at S_q = 1),
    32:2, a 4-wide group, and MHA (one row per unit)."""
    _run_graph(B=3, H=H, KH=KH, s_q=1, lens=[1000, 129, 640], page=32, dtype=torch.bfloat16)


@pytest.mark.L0
@pytest.mark.parametrize(("s_q", "H"), [(2, 16), (4, 8)], ids=["sq2_8to1", "sq4_4to1"])
def test_decode_graph_mtp_bottom_right(s_q, H):
    """MTP: S_q in {2, 4} bottom-right causal over a paged cache, packed 8:1 and
    4:1 (16 rows either way: two and four tokens per 16-row tile), with
    per-batch Q lengths below S_q (dense padded-Q trim: O := 0 / LSE := -inf
    past them, and the diagonal anchored at seq_len_kv[b] - seq_len_q[b]).
    S_q = 4 at 8:1 (32 rows) is a routing-boundary case below."""
    _run_graph(B=3, H=H, KH=2, s_q=s_q, lens=[700, 130, 5], q_lens=[s_q, max(1, s_q - 1), 0], page=16, causal_br=True)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("H", "KH", "s_q", "page", "causal_br", "dtype"),
    [
        (64, 4, 4, 16, True, torch.bfloat16),
        (64, 8, 2, 64, True, torch.float16),
        (40, 5, 5, 32, True, torch.bfloat16),
        (64, 8, 8, 16, False, torch.bfloat16),
        (16, 16, 3, 32, True, torch.float16),
    ],
    ids=["g16_sq4_paged16", "g8_sq2_paged64_f16", "g8_sq5_paged32", "g8_sq8_nomask", "mha_sq3_f16"],
)
def test_decode_graph_d192_v128_mtp_rides_the_d256_envelope(H, KH, s_q, page, causal_br, dtype):
    """Paged D192/V128 MTP with at most 64 packed rows leads with the swap-AB tile at its real widths (TMA zero-fills K/Q past 192,
    the epilogue stores 128 V columns): packed on a 16-row tile up to 16 rows and a 32-row tile past them, unpacked only for MHA;
    O / Stats match the fp32 reference, including a keyless sequence and short Q lengths."""
    G = H // KH
    q_lens = [s_q, max(1, s_q - 1), s_q, 0] if causal_br else None
    plan = _run_graph(B=4, H=H, KH=KH, s_q=s_q, lens=[1500, 0, 129, 640], q_lens=q_lens, d=192, d_v=128, page=page, dtype=dtype, causal_br=causal_br)
    assert plan.knobs.pack_gqa == (G > 1)
    assert plan.knobs.tile_m == (16 if s_q * G <= 16 else 32)


@pytest.mark.L0
@pytest.mark.parametrize(("H", "KH", "dtype"), [(64, 8, torch.bfloat16), (16, 16, torch.float16)], ids=["g8", "mha_f16"])
def test_decode_graph_d192_v128_single_token_rides_the_d256_envelope(H, KH, dtype):
    """Paged D192/V128 single-token decode leads with the swap-AB tile from the contract's KV-work bound (b * h_kv * s_kv): the
    16-row tile, packed unless MHA; O / Stats match the fp32 reference, including a keyless sequence."""
    lens = [8192 if KH == 16 else 4096, 0, 129, 640]
    plan = _run_graph(B=4, H=H, KH=KH, s_q=1, lens=lens, d=192, d_v=128, page=16, dtype=dtype, causal_br=True)
    assert plan.knobs.pack_gqa == (H > KH)
    assert plan.knobs.tile_m == 16


def _d192_mtp_execute(q, k, v, lens, *, page, split_kv):
    """Execute one paged D192/V128 bottom-right MTP graph on BSHD tensors with the packed swap-AB plan pinned at ``split_kv``;
    returns {"o", "lse"}."""
    import cudnn
    from cudnn.engines.manifest import family_for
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
    k_c, v_c, bt = _pools(k, v, page, True)
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    qt, kt, vt, tk, tv = (g.tensor_like(t) for t in (q_gpu, k_c, v_c, bt, bt))
    sq_t, sk_t = g.tensor_like(seq_q), g.tensor_like(seq_kv)
    o, st = g.sdpa(
        name="sdpa",
        q=qt,
        k=kt,
        v=vt,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(q.shape[3]),
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        use_causal_mask_bottom_right=True,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=k.shape[1],
    )
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    st.set_output(True).set_dim(lse.shape).set_stride(lse.stride()).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    tile_m = 16 if s_q * (H // KH) <= 16 else 32
    knobs = SdpaFwdKnobs(sched_policy=0, tile_m=tile_m, tile_n=128, cga=1, pack_gqa=H > KH, split_kv=split_kv)
    g.create_execution_plan(family_for(g).offered_ids(g)["sdpa_fwd_sm100_d256_swap_ab"], knobs.to_public())
    g.select_plan(g.get_execution_plan_count() - 1)
    g.check_support()
    g.build_plans()
    assert _served_by(g, g._plan_index) == DECODE
    vp = {qt: q_gpu, kt: k_c, vt: v_c, o: o_gpu, st: lse, sq_t: seq_q, sk_t: seq_kv, tk: bt, tv: bt}
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()
    return {"o": o_gpu.transpose(1, 2).contiguous(), "lse": lse.view(B, H, s_q).clone()}


@pytest.mark.L0
@pytest.mark.parametrize("split_kv", [1, 4], ids=["unsplit", "split4"])
@pytest.mark.parametrize(("s_q", "S"), [(4, 1100), (1, 32768)], ids=["mtp", "decode"])
def test_decode_graph_d192_v128_mtp_determinism(split_kv, s_q, S):
    """The packed D192/V128 swap-AB plan (64/4 heads; S_q 4: 64 rows on the 32-row tile; S_q 1 over a 32k cache, so every batch subset stays above the KV-work bound: the 16-row tile;
    page 16) at a pinned split: bitwise
    replays with fresh outputs under concurrent work, each sequence's bytes unchanged alone, reordered, duplicated and beside
    changed neighbors, inputs preserved; the fp32 reference checks the values."""
    from determinism_utils import assert_bitwise, assert_replays, snapshot

    torch.manual_seed(11)
    B, H, KH, dtype = 4, 64, 4, torch.bfloat16
    lens = [S, 0, 129, 640]
    q = torch.randn(B, s_q, H, 192, device="cuda", dtype=dtype)
    k = torch.randn(B, S, KH, 192, device="cuda", dtype=dtype)
    v = torch.randn(B, S, KH, 128, device="cuda", dtype=dtype)
    saved = snapshot(dict(q=q, k=k, v=v))

    def run(order, source_q=q):
        index = torch.tensor(order, device="cuda")
        pick = lambda t: t.index_select(0, index)  # noqa: E731
        return _d192_mtp_execute(pick(source_q), pick(k), pick(v), [lens[i] for i in order], page=16, split_kv=split_kv)

    expected = assert_replays(lambda: run(list(range(B))), repeats=3)
    ref_o, ref_lse = _ref(q, k, v, lens, None, 1.0 / math.sqrt(192), causal_br=True)
    live = ~torch.isinf(ref_lse)
    torch.testing.assert_close(expected["o"].float(), ref_o, atol=5e-2, rtol=0)
    torch.testing.assert_close(expected["lse"][live], ref_lse[live], atol=5e-3, rtol=0)
    for order in ([2], [3, 0, 2, 1], [2, 2]):
        index = torch.tensor(order, device="cuda")
        assert_bitwise(snapshot(run(order)), {name: value.index_select(0, index) for name, value in expected.items()}, f"batch order {order}")
    changed_q = q.clone()
    changed_q[1:].mul_(-0.5)
    actual = run(list(range(B)), changed_q)
    assert_bitwise({name: value[:1] for name, value in actual.items()}, {name: value[:1] for name, value in expected.items()}, "changed neighbors")
    assert_bitwise(dict(q=q, k=k, v=v), saved, "inputs preserved")


@pytest.mark.L0
def test_decode_graph_sliding_window_bottom_right():
    """Sliding window (left bound) on the bottom-right diagonal, S_q = 1."""
    _run_graph(B=2, H=32, KH=2, s_q=1, lens=[700, 130], page=16, causal_br=True, window_left=200)


@pytest.mark.L0
def test_decode_graph_right_band_dense():
    """Top-left causal widened by a right band on a dense padded cache, S_q = 2."""
    _run_graph(B=2, H=8, KH=2, s_q=2, lens=[300, 129], page=0, window_right=100)


@pytest.mark.L0
def test_decode_graph_sink_dense():
    """Attention sink folded once per Q row over a dense padded cache (S_q = 2,
    8:1 packing: the 16-row tile); a keyless batch keeps the sink's finite LSE
    and O := 0."""
    _run_graph(B=3, H=16, KH=2, s_q=2, lens=[700, 0, 300], page=0, sink=True)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [1, 2])
def test_decode_graph_sink_paged(s_q):
    """The sink fold over a paged cache (page 16), at S_q = 1 -- served since
    #1095 lifted the validator's sink-at-decode rule and the row's paged + sink
    decline -- and S_q = 2; the block-table loader and the epilogue fold had not
    been compiled together on this tile before.  A keyless batch keeps the
    sink's finite LSE and O := 0."""
    _run_graph(B=3, H=16, KH=2, s_q=s_q, lens=[700, 0, 300], page=16, sink=True)


@pytest.mark.L0
@pytest.mark.parametrize("sink_logit", [-100.0, -1000.0, -2.0], ids=["sink_-100", "sink_-1000", "sink_-2_control"])
def test_decode_graph_sink_keyless_rows_keep_the_sink_logit(sink_logit):
    """A row with no live key and a sink has exactly one softmax column, so its
    LSE is the sink logit itself and O := 0 -- for the empty batch (KV length 0)
    and for the bottom-right row a one-key batch masks entirely alike.  Pinned
    with finite sinks far below zero (the #1109 review's repro): folding the
    sink against the exp2 0-substitute (a keyless row's max is -inf) charged a
    phantom logit 0 and exp(sink) underflowed to LSE = -inf at -100; -2 is the
    control that passed either way."""
    _run_graph(B=3, H=16, KH=2, s_q=2, lens=[0, 1, 128], page=0, sink=sink_logit, causal_br=True)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["f16", "bf16"])
def test_decode_graph_stats_log2(dtype):
    """Base-2 Stats (stats_use_log2) on the decode tile, both half dtypes."""
    _run_graph(B=2, H=32, KH=2, s_q=1, lens=[700, 130], page=16, dtype=dtype, stats_log2=True)


@pytest.mark.L0
def test_decode_graph_dense_padded_no_stats():
    _run_graph(B=2, H=32, KH=2, s_q=1, lens=[1000, 77], page=0, stats=False, dtype=torch.bfloat16)


@pytest.mark.L0
def test_decode_graph_serving_shape_leads_unsplit_with_the_split_as_runner_up():
    """b=32 x 2 KV heads over 4096 keys (Qwen3.5 serving) at S_q=1: the LEADING
    plan does not split -- split 2 measured 8 % slower than unsplit on B200 once
    the native binder removed the host-launch cost the model used to charge --
    and the captured caller's split-2 plan is the runner-up, reachable by
    select_plan.  Both run and match the reference.
    The literal splits are the 148-SM fit (test_split_kv_heuristic pins the
    policy); on another part the plans must still agree with the model."""
    from cudnn.sdpa.fwd.heuristics import choose_decode_tile_split_kv

    sm = torch.cuda.get_device_properties(0).multi_processor_count
    shape = dict(B=32, H=32, KH=2, s_q=1, lens=[4096] * 32, page=16, stats=False, dtype=torch.bfloat16)
    lead = _run_graph(**shape)
    assert lead.knobs.split_kv == choose_decode_tile_split_kv(units=64, kv_tiles=32, sm_count=sm, device_cc=(10, 0)), lead.knobs
    captured = choose_decode_tile_split_kv(units=64, kv_tiles=32, sm_count=sm, launch_cost=0.0, device_cc=(10, 0))
    runner = _run_graph(**shape, split_kv=captured)
    assert runner.knobs.split_kv == captured, runner.knobs
    if sm == 148:
        assert (lead.knobs.split_kv, runner.knobs.split_kv) == (1, 2), (lead.knobs, runner.knobs)
    # The same shape one token wider (S_q=2 bottom-right: 32 packed rows) is
    # the 32-column tile's, which is NOT routed: on B200 it ran 90 us unsplit
    # and 96-103 us eager / 58 us replay split 2 against the prefill tile's
    # 66 / 66 us, so the prefill tile and its own (unsplit) model serve it.
    mtp = _run_graph(B=32, H=32, KH=2, s_q=2, lens=[4096] * 32, page=16, stats=False, dtype=torch.bfloat16, causal_br=True, expect=PREFILL)
    if sm == 148:
        assert mtp.knobs.split_kv == 1, mtp.knobs
    # Its 16-row sibling (Qwen3-Next 16/2: 8:1 packing at S_q=2) is decode-shaped
    # and follows the serving shape's policy: unsplit lead, split-2 runner-up.
    mtp16 = _run_graph(B=32, H=16, KH=2, s_q=2, lens=[4096] * 32, page=16, stats=False, dtype=torch.bfloat16, causal_br=True)
    assert mtp16.knobs.split_kv == choose_decode_tile_split_kv(units=64, kv_tiles=32, sm_count=sm, device_cc=(10, 0)), mtp16.knobs


@pytest.mark.L0
def test_decode_graph_serving_shape_leads_with_the_split_when_replay_is_expected():
    """The serving shape on a graph created with is_cuda_graph_replay_expected=True:
    the captured caller's optimum (split 2 on a 148-SM part) LEADS and the
    eager-safe unsplit plan follows as a runner-up, reachable by select_plan.
    The hint changes no numerics: both plans run and match the reference."""
    from cudnn.sdpa.fwd.heuristics import choose_decode_tile_split_kv

    sm = torch.cuda.get_device_properties(0).multi_processor_count
    shape = dict(B=32, H=32, KH=2, s_q=1, lens=[4096] * 32, page=16, stats=False, dtype=torch.bfloat16, graph_kwargs=dict(is_cuda_graph_replay_expected=True))
    lead = _run_graph(**shape)
    captured = choose_decode_tile_split_kv(units=64, kv_tiles=32, sm_count=sm, launch_cost=0.0, device_cc=(10, 0))
    assert lead.knobs.split_kv == captured, lead.knobs
    eager = choose_decode_tile_split_kv(units=64, kv_tiles=32, sm_count=sm, device_cc=(10, 0))
    runner = _run_graph(**shape, split_kv=eager)
    assert runner.knobs.split_kv == eager, runner.knobs
    if sm == 148:
        assert (lead.knobs.split_kv, runner.knobs.split_kv) == (2, 1), (lead.knobs, runner.knobs)


@pytest.mark.L0
def test_decode_graph_small_batch_splits_and_recombines():
    """b=8 x 2 KV heads is 16 units: unsplit they would stream 32 tiles each on
    16 of the SMs, so the decode model splits (8 ways on a 148-SM part: 128
    CTAs, and the GPU saving covers the second launch) and the recombined
    O / LSE over mixed lengths match."""
    from cudnn.sdpa.fwd.heuristics import choose_decode_tile_split_kv

    sm = torch.cuda.get_device_properties(0).multi_processor_count
    plan = _run_graph(B=8, H=32, KH=2, s_q=1, lens=[4096, 4000, 129, 1, 2048, 4096, 300, 77], page=16, dtype=torch.bfloat16)
    assert plan.knobs.split_kv == choose_decode_tile_split_kv(units=16, kv_tiles=32, sm_count=sm, device_cc=(10, 0)), plan.knobs
    if sm == 148:
        assert plan.knobs.split_kv == 8, plan.knobs


@pytest.mark.L0
def test_decode_graph_sink_small_batch_splits_and_recombines():
    """b=8 x 2 KV heads WITH per-head sinks: the decode model splits a sink graph
    like a sink-free one (the tile's partials are sink-free and the combine
    folds the sink once), and O / LSE over mixed lengths including an empty
    batch match the virtual-column reference."""
    plan = _run_graph(B=8, H=32, KH=2, s_q=1, lens=[4096, 4000, 129, 0, 2048, 4096, 300, 77], page=16, sink=True, dtype=torch.bfloat16)
    assert plan.knobs.split_kv > 1, plan.knobs


@pytest.mark.L0
@pytest.mark.parametrize("sink_logit", [-100.0, -2.0], ids=["sink_-100", "sink_-2"])
def test_decode_graph_sink_deep_split_keyless_rows(sink_logit):
    """A deep split next to a sink: the 0- and 129-key batches leave most split
    ranges empty, and a keyless row's splits are ALL dead, so the combine must
    land on LSE = sink exactly (not -inf) with O := 0 -- for a sink far below
    zero as well."""
    plan = _run_graph(B=3, H=32, KH=2, s_q=1, lens=[4096, 0, 129], page=16, sink=sink_logit)
    assert plan.knobs.split_kv >= 2, plan.knobs


@pytest.mark.L0
def test_decode_graph_deep_split_empty_ranges():
    """Six units over a 4096-key table: the decode rule splits 16 ways (96 CTAs on
    a 148-SM part), so the 1- and 129-key batches leave most split ranges empty
    next to live ones; those must yield -inf / 0 partials the combine ignores."""
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    plan = _run_graph(B=3, H=32, KH=2, s_q=1, lens=[4096, 1, 129], page=16)
    assert plan.knobs.split_kv >= (8 if sm >= 96 else 2), plan.knobs


# --- reject / routing boundary: everything else stays on the prefill tiles ------


@pytest.mark.L0
def test_decode_q_tile_rule():
    """The routing rule: 16 rows ride the decode tile; the 32-column tile is a
    valid config (D256_DECODE_MAX_Q_ROWS) the adapter selects only for a launch
    big enough to be HBM-bound (test_decode_q_tile_rule_wide_launch)."""
    from cudnn.sdpa.fwd.config_sm100 import D256_DECODE_MAX_Q_ROWS, D256_DECODE_ROUTED_MAX_Q_ROWS, decode_d256_q_tile

    assert (D256_DECODE_ROUTED_MAX_Q_ROWS, D256_DECODE_MAX_Q_ROWS) == (16, 32)
    assert decode_d256_q_tile(1, 16) == 16
    assert decode_d256_q_tile(1, 12) == 16  # a group that does not divide the tile still fits it
    assert decode_d256_q_tile(2, 8) == 16
    assert decode_d256_q_tile(16, 1) == 16
    # (16, 32] rows: the 32-column tile, which a small launch does not take -- the prefill tile serves these.
    assert decode_d256_q_tile(2, 16) == 0
    assert decode_d256_q_tile(1, 32) == 0
    assert decode_d256_q_tile(17, 1) == 0
    assert decode_d256_q_tile(32, 1) == 0
    assert decode_d256_q_tile(3, 16) == 0
    assert decode_d256_q_tile(33, 1) == 0
    assert decode_d256_q_tile(1, 64) == 0
    assert decode_d256_q_tile(0, 16) == 0


@pytest.mark.L0
def test_decode_q_tile_rule_wide_launch():
    """A launch big enough to be HBM-bound rides the 32-column tile for the (16, 32]
    row counts the 16-column tile cannot take; one token unit at most on this line."""
    from cudnn.sdpa.fwd.config_sm100 import decode_d256_q_tile

    assert decode_d256_q_tile(2, 16, wide_launch=True) == 32
    assert decode_d256_q_tile(1, 32, wide_launch=True) == 32
    assert decode_d256_q_tile(4, 8, wide_launch=True) == 32
    assert decode_d256_q_tile(17, 1, wide_launch=True) == 32
    assert decode_d256_q_tile(2, 12, wide_launch=True) == 32  # 24 rows
    assert decode_d256_q_tile(1, 16, wide_launch=True) == 16  # what fits the narrow tile keeps it
    assert decode_d256_q_tile(3, 16, wide_launch=True) == 0  # two token units: not admitted on this line
    assert decode_d256_q_tile(33, 1, wide_launch=True) == 0
    assert decode_d256_q_tile(1, 64, wide_launch=True) == 0
    assert decode_d256_q_tile(0, 16, wide_launch=True) == 0
    assert decode_d256_q_tile(2, 16) == 0 and decode_d256_q_tile(2, 16, wide_launch=False) == 0


@pytest.mark.L0
def test_decode_wide_launch_boundary():
    """The launch size the Blackwell line's wide-tile route starts at: units (batch x
    KV-head groups) and the 128-key KV tiles they stream, never a windowed graph."""
    from cudnn.sdpa.fwd.config_sm100 import D256_WIDE_DECODE_MIN_KV_TILES, D256_WIDE_DECODE_MIN_UNITS, d256_wide_decode_launch

    assert (D256_WIDE_DECODE_MIN_UNITS, D256_WIDE_DECODE_MIN_KV_TILES) == (8, 4096)
    assert d256_wide_decode_launch(8, 1, 65536)  # 8 units x 512 tiles
    assert d256_wide_decode_launch(8, 1, 65535)  # the tail tile counts
    assert d256_wide_decode_launch(4, 2, 65536)  # units = batch x groups
    assert d256_wide_decode_launch(128, 2, 2048)  # 256 units x 16 tiles
    assert not d256_wide_decode_launch(8, 1, 65408)  # 511 tiles: 4088 in all
    assert not d256_wide_decode_launch(7, 1, 1 << 24)  # too few units however long the KV
    assert not d256_wide_decode_launch(1, 2, 1 << 24)
    assert not d256_wide_decode_launch(32, 2, 2048)  # 64 units x 16 tiles
    assert not d256_wide_decode_launch(32, 2, 4096)  # 64 units x 32 tiles
    assert not d256_wide_decode_launch(128, 2, 131072, windowed=True)
    assert not d256_wide_decode_launch(0, 2, 65536) and not d256_wide_decode_launch(8, 0, 65536) and not d256_wide_decode_launch(8, 1, 0)


@pytest.mark.L0
@pytest.mark.parametrize(("page", "sink"), [(0, False), (64, False), (64, True)], ids=["dense", "paged", "paged_sink"])
def test_decode_graph_wide_tile_routed_launch(page, sink):
    """A launch past the wide-tile boundary (8 units x 64K keys) lowers its S_q = 4
    step at 8:1 (32 packed rows) onto the 32-column decode tile and matches the
    reference: mixed lengths including a one-key row and a tile-unaligned tail, and
    per-batch query lengths down to a row with no live query (with a sink too: the
    padded rows stay O := 0 / LSE := -inf, the live ones fold the sink logit)."""
    plan = _run_graph(
        B=8,
        H=8,
        KH=1,
        s_q=4,
        lens=[65536, 40000, 1, 129, 65000, 777, 33333, 20000],
        q_lens=[4, 3, 4, 2, 4, 1, 4, 0],
        page=page,
        causal_br=True,
        sink=sink,
    )
    # The public record and the build-time geometry assertion now carry N_Q;
    # the adapter no longer calls a policy helper for this selected engine.
    assert (plan.knobs.tile_m, plan.knobs.cga) == (32, 1)


@pytest.mark.L0
@pytest.mark.parametrize(
    "case",
    [
        dict(B=8, H=32, KH=2, s_q=1, lens=[4096, 4000, 129, 0, 2048, 4096, 300, 77], q_lens=[1, 0, 1, 1, 1, 1, 1, 1], page=16, sink=0.7),
        dict(B=4, H=16, KH=2, s_q=2, lens=[4096, 600, 0, 129], q_lens=[2, 1, 0, 2], page=16, causal_br=True, sink=True),
        dict(B=2, H=32, KH=2, s_q=3, lens=[16384, 9000], q_lens=[3, 1], page=16, causal_br=True, sink=0.7, expect=PREFILL),
        dict(B=3, H=8, KH=2, s_q=2, lens=[600, 77, 0], q_lens=[2, 1, 0], page=16, sink=0.7, d=128, expect=DECODE, split_kv=2),
        dict(B=3, H=8, KH=2, s_q=2, lens=[600, 77, 0], q_lens=[2, 1, 0], page=16, sink=0.7, d=64, expect="decode_d64_f16_quadrant", split_kv=2),
    ],
    ids=["d256_decode_empty_batch", "d256_decode_mtp2_trim", "d256_prefill_tile_trim", "d128_decode_split2", "d64_decode_split2"],
)
def test_split_sink_keeps_padded_query_rows_dead(case):
    """Through the graph API on a SPLIT plan with a sink: a batch entry with no live query (Q length 0) or a row past its batch's Q length
    keeps O := 0 / LSE := -inf, while a VALID row with no key in range (the empty-cache batch) lands on O := 0 / LSE := sink -- the split
    partials of the two are the same (every split dead), so the combine takes the per-batch Q lengths.  The d256 and d128 / d64 decode
    tiles and the d256 prefill tile (S_q x G = 48 rows) all feed it, with an auto-selected or a pinned split."""
    plan = _run_graph(dtype=torch.bfloat16, **case)
    assert plan.knobs.split_kv > 1, plan.knobs


@pytest.mark.L0
def test_decode_routing_boundary():
    """S_q x G past the routed tile stays on the prefill d256 tile -- including
    the (16, 32] rows the compiled 32-column tile could take (an eager
    regression: 90 us unsplit / 96-103 us split against the prefill tile's 66 us
    at the b=32 serving shape on B200) -- and d128 stays on its own flavor's
    templates (its decode tile since PR #1094; THD queries:
    test_decode_routing_boundary_thd_queries)."""
    _run_graph(B=2, H=32, KH=2, s_q=2, lens=[700, 130], page=16, causal_br=True, expect=PREFILL)  # 32 packed rows: the S_q=2 MTP step at 16:1
    _run_graph(B=2, H=32, KH=1, s_q=1, lens=[700, 130], page=16, expect=PREFILL)  # 32 packed rows at S_q=1
    _run_graph(B=2, H=16, KH=2, s_q=4, lens=[700, 130], page=16, causal_br=True, expect=PREFILL)  # 32 packed rows at 8:1
    _run_graph(B=2, H=4, KH=4, s_q=17, lens=[700, 130], page=16, expect=PREFILL)  # 17 MHA rows
    _run_graph(B=2, H=32, KH=2, s_q=3, lens=[700, 130], page=16, expect=PREFILL)  # 48 packed rows
    # D128 paged units with at most eight live rows share the swap-AB body,
    # with native D128 geometry and half-width softmax work.
    _run_graph(B=2, H=8, KH=2, s_q=1, lens=[700, 130], d=128, page=16, expect=DECODE)
    _run_graph(B=2, H=64, KH=1, s_q=1, lens=[300, 130], page=16, expect=PREFILL)  # 64 packed rows


def _skip_unless_d512_part():
    """The D512 swap-AB route is measured and routed on cc 10.0 only."""
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("D512 on the swap-AB tile is routed on cc 10.0 only")


D512_L0 = [
    dict(B=1, H=8, KH=1, s_q=1, lens=[9000], dtype=torch.bfloat16),
    dict(B=3, H=16, KH=2, s_q=2, lens=[700, 130, 5], causal_br=True),
]
D512_L1 = [
    dict(B=3, H=16, KH=1, s_q=1, lens=[700, 130, 5]),
    dict(B=3, H=8, KH=1, s_q=1, lens=[700, 0, 129], sink=True),
    dict(B=3, H=8, KH=1, s_q=1, lens=[700, 130, 5], window_left=200, causal_br=True),
    dict(B=3, H=8, KH=1, s_q=1, lens=[700, 130, 5], stats_log2=True),
    dict(B=3, H=8, KH=1, s_q=1, lens=[700, 130, 5], hnd=False, page=64),
    dict(B=2, H=4, KH=4, s_q=1, lens=[700, 130]),
    dict(B=2, H=2, KH=1, s_q=8, lens=[700, 130], causal_br=True, dtype=torch.bfloat16),
]


@pytest.mark.L0
@pytest.mark.parametrize("case", D512_L0, ids=["bf16-g8-q1-deep-split", "fp16-g8-q2-mtp"])
def test_d512_decode_graph(case):
    """Paged exact-D512 decode rides the swap-AB tile: each 128-key K/V tile fills two 256-wide ring slots."""
    _skip_unless_d512_part()
    plan = _run_graph(d=512, expect=DECODE, **case)
    if case["lens"] == [9000]:
        assert plan.knobs.split_kv > 1, plan.knobs


@pytest.mark.L1
@pytest.mark.parametrize("case", D512_L1, ids=["g16", "sink-empty", "window", "stats-log2", "nhd-page64", "mha", "mtp8-g2"])
def test_d512_decode_graph_features(case):
    _skip_unless_d512_part()
    _run_graph(d=512, expect=DECODE, **case)


def _d512_graph(*, B, H, KH, s_q, page, S=640):
    """A D512 decode graph, validated and lowered, with no plans."""
    import cudnn
    import cudnn.sdpa  # noqa: F401

    d = 512
    q_gpu = torch.empty(B, s_q, H, d, device="cuda", dtype=torch.float16).transpose(1, 2)
    if page:
        pool = torch.empty(B * S // page, KH, page, d, device="cuda", dtype=torch.float16)
        k_c = v_c = pool
    else:
        k_c = v_c = torch.empty(B, S, KH, d, device="cuda", dtype=torch.float16).transpose(1, 2)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    lens = torch.full((B, 1, 1, 1), S, dtype=torch.int32, device="cuda")
    kw = dict(q=g.tensor_like(q_gpu), k=g.tensor_like(k_c), v=g.tensor_like(v_c), attn_scale=d**-0.5, use_padding_mask=True, generate_stats=False)
    kw.update(seq_len_q=g.tensor_like(lens), seq_len_kv=g.tensor_like(lens))
    if page:
        bt = torch.zeros(B, 1, S // page, 1, dtype=torch.int32, device="cuda")
        kw.update(paged_attention_k_table=g.tensor_like(bt), paged_attention_v_table=g.tensor_like(bt), paged_attention_max_seq_len_kv=S)
    if s_q > 1:
        kw["use_causal_mask_bottom_right"] = True
    o, _ = g.sdpa(name="sdpa", **kw)
    o.set_output(True).set_dim(q_gpu.shape).set_stride(q_gpu.stride())
    g.validate()
    g.build_operation_graph()
    return g


def _d512_plan_names(*, B, H, KH, s_q, page, S=640):
    """The ranked plan names of a D512 decode graph (built, not executed)."""
    import cudnn

    g = _d512_graph(B=B, H=H, KH=KH, s_q=s_q, page=page, S=S)
    g.create_execution_plans([cudnn.heur_mode.A])
    return [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]


@pytest.mark.L0
@pytest.mark.parametrize("B", [65535, 65536])
def test_d512_decode_batch_past_grid_y(B):
    """The swap-AB tile launches batch on gridDim.y; past 65535 the role-split body's flat LPT grid serves the graph."""
    _skip_unless_d512_part()
    names = _d512_plan_names(B=B, H=1, KH=1, s_q=1, page=16, S=16)
    assert any("d256_swap_ab" in n for n in names) == (B <= 65535), names
    assert B <= 65535 or any("d512_role_split" in n and "SCHED_POLICY=1" in n for n in names), names


@pytest.mark.L0
@pytest.mark.parametrize(
    "B,H,d,served",
    [(65535, 1, 512, True), (65536, 1, 512, False), (2, 1, 384, False), (2, 8, 512, True)],
    ids=["b65535", "b65536", "d384", "g8"],
)
def test_d512_standalone_swap_ab_scope(B, H, d, served):
    """The standalone adapter lowers onto the D512 swap-AB tile only for exact D512/V512 and batch within gridDim.y;
    elsewhere it keeps the role-split launch and an explicit cga=1 is declined."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    _skip_unless_d512_part()
    P = 16
    q = torch.empty(B, 1, H, d, device="cuda", dtype=torch.float16).transpose(1, 2)
    pool = torch.empty(B, 1, P, d, device="cuda", dtype=torch.float16)

    def api(**extra):
        a = SdpaFwdDslSm100(
            sample_q=q,
            sample_k=pool,
            sample_v=pool,
            sample_o=torch.empty_like(q),
            seq_kv_lens_present=True,
            paged_page_size=P,
            paged_max_seq_len_kv=P,
            pack_gqa=True,
            **extra,
        )
        a.check_support()
        return a

    assert bool(api()._d512_swap_ab_live_columns(H)) == served
    if served:
        api(cga=1)
    else:
        with pytest.raises(ValueError, match="cga"):
            api(cga=1)


@pytest.mark.L0
@pytest.mark.parametrize("H", [6, 8])
def test_d512_pinned_pack_gqa_group(H):
    """A pinned PACK_GQA=1 swap-AB record serves a KV-head group dividing the 16-row tile and is refused at admission
    otherwise."""
    import cudnn

    _skip_unless_d512_part()
    g = _d512_graph(B=2, H=H, KH=1, s_q=1, page=16)
    g.create_execution_plans([cudnn.heur_mode.A])
    i = next(i for i in range(g.get_execution_plan_count()) if "d256_swap_ab" in g.get_plan_name_at_index(i))
    engine_id, knobs = g.get_engine_and_knobs_at_index(i)
    knobs = {**knobs, cudnn.knob_type.PACK_GQA: 1}
    pinned = _d512_graph(B=2, H=H, KH=1, s_q=1, page=16)
    if 16 % H:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="divides its 16-row tile"):
            pinned.create_execution_plan(engine_id, knobs)
            pinned.check_support()
            pinned.build_plans()
        return
    pinned.create_execution_plan(engine_id, knobs)
    pinned.check_support()
    pinned.build_plans()
    assert "PACK_GQA=1" in pinned.get_plan_name_at_index(0)


@pytest.mark.L0
@pytest.mark.parametrize(
    "B,H,KH,s_q,page,served",
    [(2, 8, 1, 1, 16, True), (2, 8, 1, 2, 16, True), (2, 8, 1, 1, 0, False), (2, 8, 1, 1, 4, False), (2, 8, 1, 3, 16, False)],
    ids=["paged-q1", "paged-mtp2", "dense", "page4", "24-rows"],
)
def test_d512_decode_routing_boundary(B, H, KH, s_q, page, served):
    """Paged D512 decode with at most sixteen packed rows over pages of at least 8 keys is offered on the packed swap-AB
    tile; dense K/V, smaller pages and wider packed launches keep the wide-head prefill bodies (24 packed rows may
    still run unpacked, 3 rows per CTA)."""
    _skip_unless_d512_part()
    names = _d512_plan_names(B=B, H=H, KH=KH, s_q=s_q, page=page)
    assert any("d256_swap_ab" in n and "PACK_GQA=1" in n for n in names) == served, names


@pytest.mark.L0
def test_d512_decode_split_model_shape():
    """The D512 tile's split pricing: a power of two within the cache's tiles; a launch just past one wave of SMs splits
    rather than paying a second wave; a launch of several full waves stays whole; a small launch over a deep cache splits deep."""
    from cudnn.sdpa.fwd.heuristics import choose_d512_decode_split_kv as choose

    sm = 148
    for units, tiles in ((1, 1), (2, 12), (sm + 12, 16), (40, 1563), (8 * sm, 32)):
        s = choose(units=units, kv_tiles=tiles, sm_count=sm)
        assert s >= 1 and s & (s - 1) == 0 and s <= max(1, tiles), (units, tiles, s)
    assert choose(units=sm + 12, kv_tiles=32, sm_count=sm) > 1
    assert choose(units=8 * sm, kv_tiles=32, sm_count=sm) == 1
    assert choose(units=2, kv_tiles=1024, sm_count=sm) >= 16
    assert choose(units=2, kv_tiles=1024, sm_count=sm, launch_cost=1e9) == 1


@pytest.mark.L0
@pytest.mark.parametrize("splits", [1, 2])
def test_decode_kernel_two_column_groups(splits):
    """The 32-column tile (N_Q = 32: two softmax column groups, 8 softmax warps
    over the same 128 TMEM lanes) compiles and computes correctly but is not
    routed (config_sm100.D256_DECODE_ROUTED_MAX_Q_ROWS; the graph tests above
    pin those shapes on the prefill tile).  This drives the template directly
    through the adapter's module loader -- S_q = 2 x 16:1 packing = 32 rows over
    a paged cache, unsplit and split 2 with the partials recombined -- so the
    path stays tested until its per-CTA issue rate is fixed and it is routed."""
    import cutlass
    import cuda.bindings.driver as cuda_driver

    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine as comb
    from sdpa_split_partial_test_utils import _partial_kwargs, _partial_o_dtype, _partial_tag

    B, H, KH, P, s_q = 3, 32, 2, 16, 2
    lens = [700, 130, 5]
    dev, dtype = "cuda", torch.float16
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(5)
    S = max(lens)
    q = torch.randn(B, s_q, H, D, device=dev, dtype=dtype)  # compact BSHD, the template's Q contract
    k_dense = torch.randn(B, S, KH, D, device=dev, dtype=dtype)
    v_dense = torch.randn(B, S, KH, D, device=dev, dtype=dtype)
    k_c, v_c, bt4 = _pools(k_dense, v_dense, P, True, seed=5)
    bt = bt4.view(B, -1)
    k_view, v_view = k_c.permute(0, 2, 1, 3), v_c.permute(0, 2, 1, 3)  # [num_pages, page_size, H_kv, d]
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)

    params = TemplateParams(
        dtype_qkv=3, seq_kv_lens_present=True, paged_kv=True, page_size=P, split_kv=splits, pack_gqa=True, qh_per_kh=H // KH, decode_q_tile=32
    )
    mod = _load_sm100_kernel_module((D, D), params)
    assert (mod.CFG.N_Q, mod.CFG.SOFTMAX_WARPS, mod.COL_GROUPS) == (32, 8, 2)
    fn = mod.compile(d_qk=D, d_v=D, has_lse=True, paged_hnd=True)
    o_p = torch.zeros(splits * B, s_q, H, D, device=dev, dtype=_partial_o_dtype(splits, dtype))
    lse_p = torch.zeros(splits * B, H, s_q, device=dev, dtype=torch.float32)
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
        (B, H, KH, s_q, 0, 0),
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
        o_out = torch.zeros(B, s_q, H, D, device=dev, dtype=dtype)
        lse_out = torch.zeros(B, H, s_q, device=dev, dtype=torch.float32)
        cfn = positional_entry(comb.compile_ptr(dtype_o="f16", has_lse=True, dtype_partial=_partial_tag(splits, dtype)))
        cfn(o_p.data_ptr(), lse_p.data_ptr(), o_out.data_ptr(), lse_out.data_ptr(), (B, H, s_q, D), splits, o_out.stride(), lse_out.stride(), int(stream))
    torch.cuda.synchronize()
    ref_o, ref_lse = _ref(q, k_dense, v_dense, lens, None, scale)
    torch.testing.assert_close(o_out.float(), ref_o, atol=2e-2, rtol=0)
    torch.testing.assert_close(lse_out, ref_lse, atol=5e-3, rtol=0)


@pytest.mark.L0
def test_decode_routing_boundary_thd_queries():
    """Ragged (THD) queries -- packed [T, H, d] Q/O storage with ragged offsets,
    here one token per sequence -- over a paged cache stay on the prefill d256
    tile (the decode tile has no THD scheduler); the graph still runs under the
    D2H detector and matches the reference."""
    import cudnn
    import cudnn.sdpa  # noqa: F401
    from cudnn.sdpa.fwd.engines import engine_name

    dev, dtype = "cuda", torch.float16
    B, H, KH, P = 3, 32, 2, 16
    lens = [700, 130, 5]
    S = max(lens)
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(3)
    k_dense = torch.randn(B, S, KH, D, device=dev, dtype=dtype)
    v_dense = torch.randn(B, S, KH, D, device=dev, dtype=dtype)
    k_c, v_c, bt = _pools(k_dense, v_dense, P, True, seed=3)
    q_pk = torch.randn(B, H, D, device=dev, dtype=dtype)  # T = B tokens, one per sequence
    stride = (H * D, D, H * D, 1)  # (B, H, S_max=1, d) over the packed [T, H, d] storage
    q_gpu = q_pk.view(-1).as_strided((B, H, 1, D), stride)
    o_stor = torch.zeros(B * H * D, device=dev, dtype=dtype)
    o_gpu = o_stor.as_strided((B, H, 1, D), stride)
    slq = torch.ones(B, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    slk = torch.tensor(lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    ro = (torch.arange(B + 1, dtype=torch.int64, device=dev) * H * D).view(B + 1, 1, 1, 1)

    g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, H, 1, D], stride=list(stride), data_type=cudnn.data_type.HALF, name="q")
    k, v = g.tensor_like(k_c), g.tensor_like(v_c)
    tk, tv = g.tensor_like(bt), g.tensor_like(bt)
    sq_t, sk_t = g.tensor_like(slq), g.tensor_like(slk)
    qro, oro = g.tensor_like(ro), g.tensor_like(ro)
    tq.set_ragged_offset(qro)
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
        paged_attention_max_seq_len_kv=S,
    )
    o.set_output(True).set_dim([B, H, 1, D]).set_stride(list(stride))
    o.set_ragged_offset(oro)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import LOOKAHEAD

    select_engine(g, LOOKAHEAD)
    idx = g._plan_index
    g.check_support()
    g.build_plans()
    assert _served_by(g, idx) == PREFILL, f"plan {g.get_plan_name_at_index(idx)} served by {_served_by(g, idx)}, expected {PREFILL}"
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    torch.cuda.set_sync_debug_mode("error")
    try:
        g.execute({tq: q_gpu, k: k_c, v: v_c, tk: bt, tv: bt, sq_t: slq, sk_t: slk, qro: ro, oro: ro, o: o_gpu}, ws)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    ref_o, _ = _ref(q_pk.view(B, 1, H, D), k_dense, v_dense, lens, None, scale)
    torch.testing.assert_close(o_stor.view(B, 1, H, D).float(), ref_o, atol=2e-2, rtol=0)


@pytest.mark.L0
def test_decode_prefill_backstop_rejects_decode_record():
    """A TemplateParams carrying decode_q_tile must never reach a prefill template."""
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams, make_cfg_d256, make_cfg_d256_decode

    params = TemplateParams(decode_q_tile=16, seq_kv_lens_present=True)
    with pytest.raises(ValueError, match="decode_q_tile"):
        make_cfg_d256(params)
    with pytest.raises(ValueError, match="decode_q_tile"):
        make_cfg_d256_decode(TemplateParams())
    with pytest.raises(ValueError, match="THD"):
        make_cfg_d256_decode(TemplateParams(decode_q_tile=16, thd_varlen=True, seq_kv_lens_present=True))
    with pytest.raises(ValueError, match="fit the Q tile"):
        make_cfg_d256_decode(TemplateParams(decode_q_tile=16, pack_gqa=True, qh_per_kh=32))
    # A paged record with a degenerate page size is a ValueError like every other
    # rejected record, not a ZeroDivisionError out of the divisibility test.
    for page in (0, 3, 48):
        with pytest.raises(ValueError, match="page_size must be a positive multiple of 8"):
            make_cfg_d256_decode(TemplateParams(decode_q_tile=16, paged_kv=True, page_size=page, seq_kv_lens_present=True))
    cfg, _ = make_cfg_d256_decode(params)
    assert cfg.N_Q == 16 and cfg.TILE_N == 128 and cfg.STAGES_KV == 3
    # The 32-column tile is a valid record (compiled, template-tested), only unrouted.
    wide, _ = make_cfg_d256_decode(TemplateParams(decode_q_tile=32, seq_kv_lens_present=True))
    assert (wide.N_Q, wide.SOFTMAX_WARPS, wide.TOTAL_WARPS, wide.P_SWZ_BYTES) == (32, 8, 10, 64)
    # FP8 K/V storage: the batch-invariant D256 converter form only. Any other record carrying it would compile the half
    # ring over FP8 bytes.
    from cudnn.sdpa.fwd.config_fp8_decode_common import TemplateParamsDecode

    bi = dict(decode_q_tile=16, seq_kv_lens_present=True, batch_invariant=1, paged_kv=True, page_size=64, decode_head_dim=256, decode_live_columns=8)
    for bad in (
        dict(decode_q_tile=16, seq_kv_lens_present=True, dtype_kv=0),
        dict(bi, decode_head_dim=128, dtype_kv=0),
        dict(bi, key_mask=1, dtype_kv=1),
        dict(bi, dtype_kv=0, kv_scale_th=1, o_scale=1),
        dict(bi, kv_scale_th=1),
        dict(bi, dtype_kv=4, kv_scale_th=1),
        dict(bi, o_scale=1),
    ):
        with pytest.raises(ValueError, match="(FP8|low-bit) K/V"):
            make_cfg_d256_decode(TemplateParamsDecode(**bad))
    fp8, _ = make_cfg_d256_decode(TemplateParamsDecode(**bi, dtype_kv=1, o_scale=1))
    assert (fp8.DTYPE_KV, fp8.CONVERT_WARPS, fp8.RAW_STAGES, fp8.STAGES_KV, fp8.TOTAL_WARPS, fp8.O_SCALE) == (1, 4, 5, 2, 10, 1)
    th, _ = make_cfg_d256_decode(TemplateParamsDecode(**bi, dtype_kv=0, kv_scale_th=1))
    assert (th.DTYPE_KV, th.KV_SCALE_TH, th.O_SCALE) == (0, 1, 0)
    nv, _ = make_cfg_d256_decode(TemplateParamsDecode(**bi, dtype_kv=4, v_sf_swizzle=1))
    assert (nv.DTYPE_KV, nv.V_SF_SWIZZLED, nv.CONVERT_WARPS) == (4, 1, 4)
    # Pages below 8 keys: the TMA warp's three copy warps fill the raw slots. The 32-row tile (low-bit K/V only, 16 live columns
    # per softmax group) keeps four raw slots.
    small, _ = make_cfg_d256_decode(TemplateParamsDecode(**dict(bi, page_size=4), dtype_kv=0))
    assert (small.COPY_WARPS, small.RAW_STAGES) == (3, 5)
    wide_fp8, _ = make_cfg_d256_decode(TemplateParamsDecode(**dict(bi, decode_q_tile=32, decode_live_columns=16), dtype_kv=1))
    assert (wide_fp8.N_Q, wide_fp8.RAW_STAGES) == (32, 4)
    for bad in (dict(bi, decode_q_tile=32, decode_live_columns=16), dict(bi, decode_q_tile=32, dtype_kv=1)):
        with pytest.raises(ValueError, match="32-row tile"):
            make_cfg_d256_decode(TemplateParamsDecode(**bad))


@pytest.mark.L0
def test_decode_adapter_cuda_graph_replay_no_host_sync():
    """The adapter's execute path captured once at fixed B; seq_lens CONTENT
    changes between replays (Rule 3, same protocol as the paged suite's twin)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    B, H, KH, P, S = 8, 32, 2, 16, 1024
    dev, dtype = "cuda", torch.float16
    torch.manual_seed(2)
    k_dense = torch.randn(B, S, KH, D, device=dev, dtype=dtype)
    v_dense = torch.randn(B, S, KH, D, device=dev, dtype=dtype)
    k_c, v_c, bt4 = _pools(k_dense, v_dense, P, False, seed=2)
    bt = bt4.view(B, -1)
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
        paged_max_seq_len_kv=S,
        split_kv=4,
        pack_gqa=True,
    )
    api.check_support()
    api.compile()
    assert api.kernel_template == DECODE
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device=dev, dtype=torch.uint8)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        api.execute(q_gpu, k_c, v_c, o_gpu, lse_tensor=lse, seq_kv_lens=seq_lens, seq_q_lens=seq_q, block_table=bt, workspace=ws)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        prev = torch.cuda.get_sync_debug_mode()
        with torch.cuda.graph(g, stream=s):
            torch.cuda.set_sync_debug_mode("error")
            try:
                api.execute(q_gpu, k_c, v_c, o_gpu, lse_tensor=lse, seq_kv_lens=seq_lens, seq_q_lens=seq_q, block_table=bt, workspace=ws)
            finally:
                torch.cuda.set_sync_debug_mode(prev)
        scale = 1.0 / math.sqrt(D)
        for new_lens in ([5, 1024, 77, 128, 129, 1, 512, 1000], [1024] * B, [0, 1, 2, 3, 4, 5, 6, 7]):
            seq_lens.copy_(torch.tensor(new_lens, dtype=torch.int32))
            g.replay()
            torch.cuda.synchronize()
            ref_o, ref_lse = _ref(q_gpu.transpose(1, 2), k_dense, v_dense, new_lens, None, scale)
            live = ~torch.isinf(ref_lse)
            torch.testing.assert_close(o_gpu.transpose(1, 2).float(), ref_o, atol=2e-2, rtol=0)
            torch.testing.assert_close(lse.view(B, H, 1)[live], ref_lse[live], atol=5e-3, rtol=0)
    finally:
        g.reset()


@pytest.mark.L0
@pytest.mark.parametrize("q_tile,expect", [(16, DECODE), (32, DECODE), (128, PREFILL)])
@pytest.mark.parametrize("page", [0, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [256, 224], ids=["native", "envelope"])
def test_explicit_d256_body_does_not_reselect_for_query_extent(q_tile, expect, page, dtype, d):
    # N16/N32 remain explicit even where default policy chooses lookahead.
    # The helper checks O/Stats, changed-input CUDA Graph replay and no D2H.
    _run_graph(B=2, H=4, KH=4, s_q=33, lens=[257, 130], d=d, page=page, dtype=dtype, expect=expect, explicit_q_tile=q_tile)


@pytest.mark.L0
class TestClusterReduce:
    """The split tile's in-launch reduction (CLUSTER_K_REDUCE), collected from this architecture entry."""

    import sdpa_decode_cluster_reduce_sm100 as _checks

    test_reduction_matches_reference_and_two_launch_bytes = staticmethod(_checks.test_reduction_matches_reference_and_two_launch_bytes)
    test_byte_identity_element_budget = staticmethod(_checks.test_byte_identity_element_budget)
    test_two_chunks_follow_the_split_order = staticmethod(_checks.test_two_chunks_follow_the_split_order)
    test_stale_partials_are_never_read = staticmethod(_checks.test_stale_partials_are_never_read)
    test_batch_invariance = staticmethod(_checks.test_batch_invariance)
    test_replay_capture_and_golden = staticmethod(_checks.test_replay_capture_and_golden)
    test_warm_refill_stress = staticmethod(_checks.test_warm_refill_stress)
    test_every_launch_reduces_its_own_partials = staticmethod(_checks.test_every_launch_reduces_its_own_partials)
    test_default_plan_takes_the_form_inside_the_recorded_bound = staticmethod(_checks.test_default_plan_takes_the_form_inside_the_recorded_bound)
    test_explicit_record_outside_the_form_is_declined = staticmethod(_checks.test_explicit_record_outside_the_form_is_declined)
    test_standalone_request_outside_the_form_is_declined = staticmethod(_checks.test_standalone_request_outside_the_form_is_declined)
    test_python_frame_refuses_an_unaligned_workspace = staticmethod(_checks.test_python_frame_refuses_an_unaligned_workspace)
    test_d128_reduction_matches_reference_and_two_launch_bytes = staticmethod(_checks.test_d128_reduction_matches_reference_and_two_launch_bytes)
    test_d128_byte_identity_element_budget = staticmethod(_checks.test_d128_byte_identity_element_budget)
    test_d128_batch_invariance_and_replay = staticmethod(_checks.test_d128_batch_invariance_and_replay)
    test_d128_swap_ab_reduction_matches_reference_and_two_launch_bytes = staticmethod(
        _checks.test_d128_swap_ab_reduction_matches_reference_and_two_launch_bytes
    )
    test_d128_swap_ab_byte_identity_element_budget = staticmethod(_checks.test_d128_swap_ab_byte_identity_element_budget)
    test_d128_swap_ab_batch_invariance_and_replay = staticmethod(_checks.test_d128_swap_ab_batch_invariance_and_replay)
