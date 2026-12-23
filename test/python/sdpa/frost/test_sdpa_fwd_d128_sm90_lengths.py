# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper multi-Q (D128, D192, D256) and D192/V128 device lengths, including changes after graph capture."""

import pytest
import torch

from frost_test_utils import _SM, requires_dsl
from test_sdpa_fwd_d128_sm90 import _plan as _plan_d128
from test_sdpa_fwd_dsl_sm100 import _bhsd
from test_utils import torch_fork_set_rng

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires Hopper")]

# Each dedicated template's exact (D_QK, D_V); D192/V128 runs a 128 x 96 tile, so its key tails differ from D128's. The
# multi-Q body serves D128 on its own and D192/D256 under a pinned 128-row tile (config_sm90.FLAVOR_PINNED_ONLY).
_SHAPES = {"d128": (128, 128), "d192x128": (192, 128), "d192": (192, 192), "d256": (256, 256)}
_MULTI_Q = ("d128", "d192", "d256")


def _inputs(shape, b, h_q, h_kv, s_q, s_kv, dtype):
    d_qk, d_v = _SHAPES[shape]
    return _bhsd(b, h_q, s_q, d_qk, dtype), _bhsd(b, h_kv, s_kv, d_qk, dtype), _bhsd(b, h_kv, s_kv, d_v, dtype)


def _plan(shape, q, k, v, *, stats=False, variant=None, **kw):
    """One compiled plan of ``shape``'s template over NaN-filled O (and Stats), at scale 1/sqrt(D_QK) unless given."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    kw.setdefault("scale_softmax", q.shape[-1] ** -0.5)
    if shape in _MULTI_Q:
        if shape != "d128":
            kw.setdefault("tile_m", 128)
        return _plan_d128(q, k, v, stats=stats, variant=variant, **kw)
    assert variant is None, "the D192/V128 template has one switch record"
    b, h_q, s_q, _ = q.shape
    o = torch.full((b, s_q, h_q, v.shape[-1]), float("nan"), dtype=q.dtype, device="cuda").transpose(1, 2)
    lse = torch.full((b, h_q, s_q), float("nan"), dtype=torch.float32, device="cuda") if stats else None
    api = SdpaFwdDslSm90(q, k, v, o, sample_lse=lse, **kw)
    assert api.check_support() and api.flavor == _SHAPES[shape], api.flavor
    api.compile()
    return api, o, lse


def _reference(q, k, v, q_lengths, kv_lengths, mask, scale=None):
    """FP32 attention on each live request, with declared padding written explicitly."""
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    out = torch.zeros(*q.shape[:3], v.shape[-1], dtype=q.dtype, device=q.device)
    stats = torch.full(q.shape[:3], -float("inf"), dtype=torch.float32, device=q.device)
    for batch, (qlen, klen) in enumerate(zip(q_lengths, kv_lengths)):
        if not qlen or not klen:
            continue
        keys = k[batch, :, :klen].float().repeat_interleave(q.shape[1] // k.shape[1], dim=0)
        values = v[batch, :, :klen].float().repeat_interleave(q.shape[1] // v.shape[1], dim=0)
        scores = (q[batch, :, :qlen].float() @ keys.transpose(-1, -2)) * scale
        if mask != "none":
            rows = torch.arange(qlen, device=q.device).view(-1, 1)
            cols = torch.arange(klen, device=q.device).view(1, -1)
            scores.masked_fill_(cols > rows + (klen - qlen if mask == "br" else 0), -float("inf"))
        stats[batch, :, :qlen] = torch.logsumexp(scores, dim=-1)
        out[batch, :, :qlen] = (torch.softmax(scores, dim=-1).nan_to_num() @ values).to(out.dtype)
    return out, stats


@pytest.mark.parametrize("shape", list(_SHAPES))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask", ["none", "tl", "br"])
@pytest.mark.parametrize("lengths", ["kv", "both"])
@torch_fork_set_rng(seed=1729)
def test_d128_runtime_lengths_replay(shape, dtype, mask, lengths):
    # A whole declared Q tile must still mask a partial *runtime* Q tile.
    sq, skv = 256, 385
    q, k, v = _inputs(shape, 4, 4, 2, sq, skv, dtype)
    originals = tuple(t.clone() for t in (q, k, v))
    q_lens = torch.full((4,), sq, dtype=torch.int32, device="cuda") if lengths in ("q", "both") else None
    kv_lens = torch.full((4,), skv, dtype=torch.int32, device="cuda") if lengths in ("kv", "both") else None
    api, o, stats = _plan(
        shape,
        q,
        k,
        v,
        stats=True,
        is_causal=mask != "none",
        causal_bottom_right=mask == "br",
        seq_q_lens_present=q_lens is not None,
        seq_kv_lens_present=kv_lens is not None,
    )
    assert not api.params.persistent and not api.params.causal_walk and not api.params.causal_claim
    assert api.scratch_workspace_bytes() == 0

    def execute():
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=stats, seq_q_lens=q_lens, seq_kv_lens=kv_lens)

    previous_debug = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        execute()
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug)
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        execute()
    try:
        for q_values, kv_values in (
            ([sq] * 4, [skv] * 4),
            ([0, 65, 127, sq], [skv, 0, 31, skv - 1]),
            ([sq, 129, 0, 1], [0, 1, skv, 129]),
            ([95, sq, 129, 97], [95, 96, 97, 193]),
        ):
            if q_lens is not None:
                q_lens.copy_(torch.tensor(q_values, dtype=torch.int32, device="cuda"))
            else:
                q_values = [sq] * 4
            if kv_lens is not None:
                kv_lens.copy_(torch.tensor(kv_values, dtype=torch.int32, device="cuda"))
            else:
                kv_values = [skv] * 4
            for tensor, original in zip((q, k, v), originals):
                tensor.copy_(original)
            v.add_(0.125)
            # Padding is unread storage and may contain NaNs. Masking P alone
            # does not prevent a zero probability times a padded NaN V value.
            for batch, (qlen, klen) in enumerate(zip(q_values, kv_values)):
                q[batch, :, qlen:] = float("nan")
                k[batch, :, klen:] = float("nan")
                v[batch, :, klen:] = float("nan")
            o.fill_(float("nan"))
            stats.fill_(float("nan"))
            captured.replay()
            torch.cuda.current_stream().synchronize()
            expected_o, expected_stats = _reference(q, k, v, q_values, kv_values, mask)
            torch.testing.assert_close(o, expected_o, atol=5e-2, rtol=3e-2)
            torch.testing.assert_close(stats, expected_stats, atol=2e-2, rtol=2e-2)
    finally:
        captured.reset()


@pytest.mark.parametrize("shape", list(_SHAPES))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [None, 0.0, -0.125], ids=["rsqrt_d", "zero", "negative"])
@torch_fork_set_rng(seed=1731)
def test_d128_lengths_without_stats_on_partial_q_tail(shape, dtype, scale):
    # Declared Q > KV is legal with lengths. Bottom-right causal has fully
    # masked leading rows, a whole empty Q tile, and a partial declared tail.
    sq, skv = 257, 129
    q, k, v = _inputs(shape, 4, 4, 2, sq, skv, dtype)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    q_values, kv_values = [sq, 129, 0, 65], [skv, 0, skv, 31] if shape in _MULTI_Q else [97, 96, 95, 31]
    q_lens = torch.tensor(q_values, dtype=torch.int32, device="cuda")
    kv_lens = torch.tensor(kv_values, dtype=torch.int32, device="cuda")
    for batch, (qlen, klen) in enumerate(zip(q_values, kv_values)):
        q[batch, :, qlen:] = float("nan")
        k[batch, :, klen:] = float("nan")
        v[batch, :, klen:] = float("nan")
    api, o, stats = _plan(
        shape,
        q,
        k,
        v,
        variant="v1" if shape in _MULTI_Q else None,
        is_causal=True,
        causal_bottom_right=True,
        scale_softmax=scale,
        seq_q_lens_present=True,
        seq_kv_lens_present=True,
    )
    assert stats is None and api.scratch_workspace_bytes() == 0
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=q_lens, seq_kv_lens=kv_lens)
    expected, _ = _reference(q, k, v, q_values, kv_values, "br", scale)
    torch.testing.assert_close(o, expected, atol=5e-2, rtol=3e-2)


# Per-batch Q and KV lengths around each template's key tile (128 for D128, 64 for D192/D256, 96 for D192/V128) and its
# 128-row Q tile; the D128 lengths also straddle every 64-key edge.
_TAILS = {
    "d128": (
        [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 512, 257, 129],
        [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 383, 384, 385, 65, 129],
    ),
    "d192x128": (
        [0, 1, 95, 96, 97, 127, 128, 129, 191, 192, 193, 511, 512, 512, 257, 129],
        [0, 1, 95, 96, 97, 127, 191, 192, 193, 287, 288, 289, 384, 385, 65, 97],
    ),
}
_TAILS["d192"] = _TAILS["d256"] = _TAILS["d128"]


@pytest.mark.parametrize("shape", list(_SHAPES))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch_fork_set_rng(seed=1733)
def test_d128_v_tail_rendezvous_repeated_replay(shape, dtype):
    """Both Q warpgroups must see the cleared V tail before PV, through ring refills."""
    q_values, kv_values = _TAILS[shape]
    q, k, v = _inputs(shape, 16, 8, 2, 512, 385, dtype)
    q_lens = torch.tensor(q_values, dtype=torch.int32, device="cuda")
    kv_lens = torch.tensor(kv_values, dtype=torch.int32, device="cuda")
    for batch, (qlen, klen) in enumerate(zip(q_values, kv_values)):
        q[batch, :, qlen:] = float("nan")
        k[batch, :, klen:] = float("nan")
        v[batch, :, klen:] = float("nan")
    api, o, stats = _plan(shape, q, k, v, stats=True, seq_q_lens_present=True, seq_kv_lens_present=True)

    def execute():
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=stats, seq_q_lens=q_lens, seq_kv_lens=kv_lens)

    execute()
    expected_o, expected_stats = _reference(q, k, v, q_values, kv_values, "none")
    torch.testing.assert_close(o, expected_o, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(stats, expected_stats, atol=2e-2, rtol=2e-2)
    first_o, first_stats = o.clone(), stats.clone()
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(captured):
            execute()
        for _ in range(8):
            o.fill_(float("nan"))
            stats.fill_(float("nan"))
            for _ in range(16):
                captured.replay()
            torch.testing.assert_close(o, first_o, atol=0, rtol=0)
            torch.testing.assert_close(stats, first_stats, atol=0, rtol=0)
    finally:
        captured.reset()


# Ragged THD lengths: a sequence under one 64-row warpgroup, one ending on a Q tile, ones crossing the 128-key tile and the
# batch-invariant class's 512-key chunk, and a KV-only tail.
_THD_Q, _THD_KV = (37, 128, 300, 530), (37, 400, 300, 700)


def _thd_plan(sample, *, bi, causal):
    """A pinned 128 x 128 THD plan over the declared envelope, with packed Stats."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    q, k = sample
    api = SdpaFwdDslSm90(
        q,
        k,
        k,
        q,
        sample_lse=torch.empty(q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32, device="cuda").transpose(1, 2),
        thd=True,
        cu_seq_q_lens=True,
        cu_seq_kv_lens=True,
        tile_m=128,
        tile_n=128,
        batch_invariant=bi,
        is_causal=causal,
        causal_bottom_right=causal,
        scale_softmax=128**-0.5,
    )
    assert api.check_support() and api.flavor == (128, 128), api.flavor
    api.compile()
    return api


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bi, mask", [(False, "br"), (True, "none"), (True, "br")], ids=["plain-br", "bi-none", "bi-br"])
@torch_fork_set_rng(seed=1737)
def test_d128_thd_per_sequence(dtype, bi, mask):
    """Packed THD on the 128 x 128 tile matches an FP64 reference per sequence, with bottom-right causal anchored per
    sequence; under the batch-invariant class each sequence's O and Stats bytes equal that sequence run alone, dense and
    uniform, on the same tile."""
    h_q, h_kv, d = 4, 2, 128
    causal = mask == "br"
    cu_q, cu_k = (torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda") for lens in (_THD_Q, _THD_KV))
    q = torch.randn(int(cu_q[-1]), h_q, d, dtype=dtype, device="cuda")
    # A NaN capacity tail of one full tile past cu_k[-1]: the last sequence's final tile must not read it (under BI a
    # masked p = 0 times NaN would poison O).
    k, v = (
        torch.cat([torch.randn(int(cu_k[-1]), h_kv, d, dtype=dtype, device="cuda"), torch.full((128, h_kv, d), float("nan"), dtype=dtype, device="cuda")])
        for _ in range(2)
    )
    bhsd = lambda t: t.permute(1, 0, 2).unsqueeze(0)  # noqa: E731
    o = torch.full_like(q, float("nan"))
    stats = torch.full((q.shape[0], h_q), float("nan"), dtype=torch.float32, device="cuda")  # token-major packed (T, H) Stats
    envelope = (_bhsd(len(_THD_Q), h_q, max(_THD_Q), d, dtype), _bhsd(len(_THD_Q), h_kv, max(_THD_KV), d, dtype))
    api = _thd_plan(envelope, bi=bi, causal=causal)
    workspace = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    api.execute(
        q_tensor=bhsd(q), k_tensor=bhsd(k), v_tensor=bhsd(v), o_tensor=bhsd(o), lse_tensor=stats, seq_q_lens=cu_q, seq_kv_lens=cu_k, workspace=workspace
    )
    torch.cuda.synchronize()
    for i, (qlen, klen) in enumerate(zip(_THD_Q, _THD_KV)):
        rows, keys = slice(int(cu_q[i]), int(cu_q[i + 1])), slice(int(cu_k[i]), int(cu_k[i + 1]))
        qs, ks, vs = (bhsd(t[r]).contiguous() for t, r in ((q, rows), (k, keys), (v, keys)))
        scores = (qs.double() @ ks.double().repeat_interleave(h_q // h_kv, 1).transpose(-1, -2)) * d**-0.5
        if causal:
            scores.masked_fill_(torch.ones(qlen, klen, dtype=torch.bool, device="cuda").triu(klen - qlen + 1), -float("inf"))
        expected = torch.softmax(scores, -1) @ vs.double().repeat_interleave(h_q // h_kv, 1)
        torch.testing.assert_close(bhsd(o[rows]).double(), expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(stats[rows].t().unsqueeze(0).double(), torch.logsumexp(scores, -1), atol=1e-3, rtol=1e-4)
        if bi:
            alone, o_alone, stats_alone = _plan(
                "d128", qs, ks, vs, stats=True, tile_m=128, tile_n=128, batch_invariant=True, is_causal=causal, causal_bottom_right=causal
            )
            alone.execute(q_tensor=qs, k_tensor=ks, v_tensor=vs, o_tensor=o_alone, lse_tensor=stats_alone)
            torch.cuda.synchronize()
            assert torch.equal(bhsd(o[rows]).contiguous().view(torch.int16), o_alone.contiguous().view(torch.int16)), i
            assert torch.equal(stats[rows].t().unsqueeze(0).contiguous().view(torch.int32), stats_alone.contiguous().view(torch.int32)), i


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128), (256, 256)])
@torch_fork_set_rng(seed=1741)
def test_d128_thd_graph_engine_pin(dtype, d, dv):
    """A graph-API THD declaration (ragged offsets, per-sequence lengths, bottom-right causal) pinned to the public D128
    engine at TILE_M = 128 builds and matches an FP64 reference per sequence; unpinned, the same graph's first plan is
    not that engine (THD placement on it is pin-only)."""
    import cudnn
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs

    h_q, h_kv = 4, 2
    b, s_q, s_kv = len(_THD_Q), max(_THD_Q), max(_THD_KV)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    cu = {n: torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda") for n, lens in (("q", _THD_Q), ("kv", _THD_KV))}
    q = torch.randn(int(cu["q"][-1]), h_q, d, dtype=dtype, device="cuda")
    k, v = (torch.randn(int(cu["kv"][-1]), h_kv, width, dtype=dtype, device="cuda") for width in (d, dv))
    o = q.new_full((q.shape[0], h_q, dv), float("nan"))
    stats = torch.full((q.shape[0], h_q, 1), float("nan"), dtype=torch.float32, device="cuda")
    d128_id = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()["sdpa_fwd_sm90_d128_multi_q"]

    def graph(pin):
        g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        vp = {}

        def ragged(node, per_token, which):
            ro = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
            node.set_ragged_offset(ro)
            vp[ro] = (cu[which] * per_token).contiguous()

        nodes = {}
        for name, heads, seq, which in (("q", h_q, s_q, "q"), ("k", h_kv, s_kv, "kv"), ("v", h_kv, s_kv, "kv")):
            width = dv if name == "v" else d
            nodes[name] = g.tensor(dim=[b, heads, seq, width], stride=[seq * heads * width, width, heads * width, 1], data_type=io)
            ragged(nodes[name], heads * width, which)
        vp.update({nodes["q"]: q, nodes["k"]: k, nodes["v"]: v})
        lens = {}
        for name, values in (("q", _THD_Q), ("kv", _THD_KV)):
            lens[name] = g.tensor(dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
            vp[lens[name]] = torch.tensor(values, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        out, st = g.sdpa(
            q=nodes["q"],
            k=nodes["k"],
            v=nodes["v"],
            attn_scale=d**-0.5,
            generate_stats=True,
            use_padding_mask=True,
            seq_len_q=lens["q"],
            seq_len_kv=lens["kv"],
            use_causal_mask_bottom_right=True,
        )
        out.set_output(True).set_dim([b, h_q, s_q, dv]).set_stride([s_q * h_q * dv, dv, h_q * dv, 1])
        ragged(out, h_q * dv, "q")
        st.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([b, h_q, s_q, 1]).set_stride([s_q * h_q, 1, h_q, 1])
        ragged(st, h_q, "q")
        vp.update({out: o, st: stats})
        g.validate()
        g.build_operation_graph()
        if pin:
            g.create_execution_plan(d128_id, SdpaFwdKnobs(tile_m=128, cga=1, pack_gqa=False, split_kv=1))
            g.select_plan(len(g.plans) - 1)
        else:
            g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()
        return g, vp

    auto, _ = graph(pin=False)
    assert auto.get_engine_and_knobs_at_index(0)[0] != d128_id
    g, vp = graph(pin=True)
    assert g.get_engine_and_knobs_at_index(g._plan_index)[0] == d128_id
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for i, (qlen, klen) in enumerate(zip(_THD_Q, _THD_KV)):
        rows, keys = slice(int(cu["q"][i]), int(cu["q"][i + 1])), slice(int(cu["kv"][i]), int(cu["kv"][i + 1]))
        qs, ks, vs = (t[r].permute(1, 0, 2).double() for t, r in ((q, rows), (k, keys), (v, keys)))
        scores = (qs @ ks.repeat_interleave(h_q // h_kv, 0).transpose(-1, -2)) * d**-0.5
        scores.masked_fill_(torch.ones(qlen, klen, dtype=torch.bool, device="cuda").triu(klen - qlen + 1), -float("inf"))
        expected = torch.softmax(scores, -1) @ vs.repeat_interleave(h_q // h_kv, 0)
        torch.testing.assert_close(o[rows].permute(1, 0, 2).double(), expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(stats[rows, :, 0].t().double(), torch.logsumexp(scores, -1), atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [64, 128, 256])
@torch_fork_set_rng(seed=1743)
def test_d128_thd_override_replay(dtype, d):
    """Rebind a large declaration across waves, then replay a captured launch with changed device lengths."""
    import cudnn
    from test_sdpa_prepared_thd import _buffers, _pack, _reference, _thd_graph, _Tripwire

    hq, hk = 8, 2
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g, tensors = _thd_graph(
        4096, 65536, 65536, hq, hk, d, dtype=io, ragged_batch_stride=hq * d, override_enabled=True, explicit_engine="sdpa_fwd_sm90_d128_multi_q"
    )
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    uids = [tensors[n].get_uid() for n in ("q", "k", "v", "o", "stats", "cu_q", "cu_kv", "off_q", "off_kv", "off_lse")]

    def bind(b, ql, kl):
        buf = _buffers(b, ql, kl, hq, hk, d, seed=b, dtype=dtype)
        buf["o"].fill_(float("nan"))
        buf["lse"].fill_(float("nan"))
        vp = _pack(tensors, buf)
        shapes = [[b, hq, ql, d], [b, hk, kl, d], [b, hk, kl, d], [b, hq, ql, d], [b, hq, ql, 1]] + [[b + 1, 1, 1, 1]] * 5
        strides = [[s * h * w, w, h * w, 1] for _, h, s, w in shapes]
        return buf, lambda: g.execute(vp, ws, override_uids=uids, override_shapes=shapes, override_strides=strides)

    def check(buf, b, ql, kl):
        ref, lse = _reference(buf, b, ql, kl, hq, hk, d)
        torch.testing.assert_close(buf["o"].float(), ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(buf["lse"], lse, atol=1e-3, rtol=1e-3)

    with _Tripwire():
        large, run = bind(13, 257, 265)
        run()
        check(large, 13, 257, 265)
        expected = [large[n].clone() for n in ("o", "lse")]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        small, other = bind(1, 17, 65)
        other()
        check(small, 1, 17, 65)
        q, kv = large["cu_q"].clone(), large["cu_kv"].clone()
        large["cu_q"].zero_()
        for name in ("o", "lse"):
            large[name].fill_(7)
        graph.replay()
        assert (large["o"] == 7).all() and (large["lse"] == 7).all()
        large["cu_q"].copy_(q)
        large["cu_kv"].zero_()
        graph.replay()
        assert (large["o"] == 0).all() and torch.isneginf(large["lse"]).all()
        large["cu_kv"].copy_(kv)
        graph.replay()
        for name, ref in zip(("o", "lse"), expected):
            assert torch.equal(large[name].view(torch.uint8), ref.view(torch.uint8))
        graph.reset()
        big, invalid = bind(4097, 1, 1)
        big["o"].fill_(7)
        with pytest.raises(ValueError, match="prepared for"):
            invalid()
        assert (big["o"] == 7).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sm90_thd_hn_override_replay(dtype):
    from test_sdpa_prepared_thd import _check_hn_capture

    _check_hn_capture(dtype, False, 128, "sdpa_fwd_sm90_d128_multi_q", "sm90")


def test_sm90_thd_hn_unit_pitch_override():
    """A single packed token has unit H and S strides. Rebinding head pitch must leave padding untouched."""
    import cudnn
    from test_sdpa_prepared_thd import _buffers, _pack, _reference, _thd_graph

    g, tensors = _thd_graph(
        1, 2, 64, 2, 2, 128, override_enabled=True, stats_head_stride=1, explicit_engine="sdpa_fwd_sm90_d128_multi_q", max_total_seq_len_q=1
    )
    assert cudnn.behavior_note.SUPPORTS_SDPA_STATS_STRIDE_OVERRIDE in g.get_behavior_notes()
    workspace = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
    buf = _buffers(1, 1, 64, 2, 2, 128)
    buf["off_lse"] = buf["cu_q"]
    storage = torch.full((2, 4), -12345.0, device="cuda")
    buf["lse"] = storage
    g.execute(
        _pack(tensors, buf),
        workspace,
        override_uids=[tensors["stats"].get_uid()],
        override_shapes=[[1, 2, 1, 1]],
        override_strides=[[8, 4, 1, 1]],
    )
    _, expected = _reference(buf, 1, 1, 64, 2, 2, 128)
    torch.testing.assert_close(storage[:, :1].T, expected, atol=1e-3, rtol=1e-3)
    assert (storage[:, 1:] == -12345.0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True], ids=["none", "br"])
@pytest.mark.parametrize("storage", ["declared", "run_sized"])
@pytest.mark.parametrize("d", [128, 192, 256])
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "lengths"])
@torch_fork_set_rng(seed=2309)
def test_d128_dense_override_stays_inside_the_live_extent(dtype, causal, storage, d, padded):
    """A dense graph with shape overrides runs the multi-Q owner on the live (b, s_q, s_kv): every live row matches the
    reference and no element past the live extent is read into O or written, in declared or run-sized storage. With
    per-batch lengths, padding inside the live extent holds NaN and must not be read either."""
    import cudnn

    B, hq, hk, S = 4, 8, 2, 512
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    sentinel, guard = -7.0, 1 << 16

    def bshd(b, h, s):
        return [s * h * d, d, h * d, 1]

    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=True)
    q = g.tensor(dim=(B, hq, S, d), stride=bshd(B, hq, S), data_type=io).set_uid(1)
    k = g.tensor(dim=(B, hk, S, d), stride=bshd(B, hk, S), data_type=io).set_uid(2)
    v = g.tensor(dim=(B, hk, S, d), stride=bshd(B, hk, S), data_type=io).set_uid(3)
    lens = {}
    if padded:
        for uid in (6, 7):
            lens[uid] = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32).set_uid(uid)
    o, lse = g.sdpa(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_causal_mask_bottom_right=causal,
        **(dict(use_padding_mask=True, seq_len_q=lens[6], seq_len_kv=lens[7]) if padded else {}),
    )
    o.set_uid(4).set_output(True).set_dim([B, hq, S, d]).set_stride(bshd(B, hq, S)).set_data_type(io)
    lse.set_uid(5).set_output(True).set_dim([B, hq, S, 1]).set_stride([hq * S, S, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    assert "sdpa_fwd_sm90_d128_multi_q" in g.get_plan_name_at_index(0), g.get_plan_name_at_index(0)
    g.build_plan_at_index(0)

    for b, sq, skv in ((B, S, S), (2, 300, 300), (3, 200, 457), (1, 1, 257), (2, 129, 300)):
        live = {n: torch.randn(b, s, h, d, device="cuda", dtype=dtype) * 0.5 for n, s, h in (("q", sq, hq), ("k", skv, hk), ("v", skv, hk))}
        q_lengths = [max(sq - 37 * i, 0) if padded else sq for i in range(b)]
        kv_lengths = [max(skv - 53 * i, 1) if padded else skv for i in range(b)]
        for i, (ql, kl) in enumerate(zip(q_lengths, kv_lengths)):
            live["q"][i, ql:] = float("nan")
            live["k"][i, kl:] = float("nan")
            live["v"][i, kl:] = float("nan")
        bufs = {}
        for name, s_live, h, fill in (("q", sq, hq, float("nan")), ("k", skv, hk, float("nan")), ("v", skv, hk, float("nan")), ("o", sq, hq, sentinel)):
            if storage == "declared":
                full = torch.full((B, S, h, d), fill, device="cuda", dtype=dtype)
                view, stride = full[:b, :s_live], bshd(B, h, S)
            else:
                full = torch.full((b * s_live * h * d + guard,), fill, device="cuda", dtype=dtype)
                view, stride = full[: b * s_live * h * d].view(b, s_live, h, d), bshd(b, h, s_live)
            if name in live:
                view.copy_(live[name])
            bufs[name] = (full, view, stride)
        stats = torch.full((b, hq, sq, 1), sentinel, device="cuda", dtype=torch.float32)
        shapes = [[b, hq, sq, d], [b, hk, skv, d], [b, hk, skv, d], [b, hq, sq, d], [b, hq, sq, 1]]
        strides = [bufs[n][2] for n in ("q", "k", "v", "o")] + [[hq * sq, sq, 1, 1]]
        overrides = dict(override_uids=[1, 2, 3, 4, 5], override_shapes=shapes, override_strides=strides)
        pack = {i + 1: bufs[n][1].permute(0, 2, 1, 3) for i, n in enumerate(("q", "k", "v", "o"))}
        pack[5] = stats
        if padded:
            for uid, values in ((6, q_lengths), (7, kv_lengths)):
                pack[uid] = torch.tensor(values, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
                overrides["override_uids"].append(uid)
                overrides["override_shapes"].append([b, 1, 1, 1])
                overrides["override_strides"].append([1, 1, 1, 1])
        ws = torch.empty(max(g.get_workspace_size_plan_at_index(0), 1), device="cuda", dtype=torch.uint8)
        g.execute_plan_at_index(pack, ws, 0, **overrides)
        torch.cuda.synchronize()

        ref, ref_stats = _reference(*(live[n].transpose(1, 2) for n in ("q", "k", "v")), q_lengths, kv_lengths, "br" if causal else "none")
        torch.testing.assert_close(bufs["o"][1].transpose(1, 2).float(), ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(stats[..., 0], ref_stats, atol=1e-3, rtol=1e-3)
        full = bufs["o"][0]
        untouched = torch.cat([full[:b, sq:].flatten(), full[b:].flatten()]) if storage == "declared" else full[b * sq * hq * d :]
        assert (untouched == sentinel).all(), f"b={b} s_q={sq} s_kv={skv}: wrote past the live extent"
