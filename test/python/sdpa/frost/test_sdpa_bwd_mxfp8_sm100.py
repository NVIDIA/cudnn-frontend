# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``sdpa_bwd_sm100_mxfp8``: the SM100 d=256 block-scale MXFP8 backward.

Every capability the row claims gets an ACCEPT test that runs the engine
end-to-end through the graph API (``sdpa_mxfp8_backward``) against the repo's
MXFP8 backward reference (``sdpa.mxfp8_ref.compute_ref_backward``, the same
oracle the cuDNN-backend MXFP8 tests use), and every capability it declines
gets a REJECT test that asserts the decline through the row's own
``mismatch()``.

The engine is a chain (SF repack -> dQ kernel -> fused dK/dV kernel), so the
accept tests are graph-level: the seams (scale-factor layouts, GQA head order,
LSE convention, workspace hand-off between the two kernels) are exactly where
a unit test of one launch would not look.
"""

from __future__ import annotations

import math

import pytest
import torch

from frost_test_utils import requires_bwd_engine_row, requires_dsl

import cudnn

# Levels are per test (pytest accumulates function and module markers, so a
# module-wide L0 would keep an L1 test inside `-m L0`): every test is L0 except
# the long-sequence case.
pytestmark = [requires_bwd_engine_row("sdpa_bwd_sm100_mxfp8"), requires_dsl]

_ENGINE = "sdpa_bwd_sm100_mxfp8"


def _skip_d256_on_rubin(d=None, rubin=False):
    """On cc 10.7 the row serves the kernel pair heads; ``sdpa_bwd_sm107_mxfp8`` serves D256 there (``rubin``: the caller
    pins that row, see ``_plan_index``)."""
    if not rubin and (_D if d is None else d) == 256 and torch.cuda.get_device_capability() == (10, 7):
        pytest.skip("cc 10.7: D256 MXFP8 backward is sdpa_bwd_sm107_mxfp8's")


_D = 256
_BLOCK = 32
_OUT = {"bf16": torch.bfloat16, "fp16": torch.float16}
_OUT_CUDNN = {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float16: cudnn.data_type.HALF}


def _cdiv(a, b):
    return (a + b - 1) // b


def _bshd_stride(shape):
    """cuDNN declares logical BHSD; the engine needs BSHD-physical storage."""
    b, h, s, d = shape
    return [s * h * d, d, h * d, 1]


def _to_bshd(t_bhsd):
    """[B,H,S,D] (any storage) -> a [B,H,S,D] view over BSHD-physical memory."""
    return t_bhsd.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)


def _quantize(t, b, h, s, d):
    """Rowwise + columnwise MXFP8 of a [b,h,s,d] fp32 tensor, as the producer
    (TE-equivalent torch quantizer) hands them to cuDNN: fp8 payloads in the
    natural orientation, per-element dequant scales for the reference, and the
    F8_128x4-swizzled E8M0 bytes for the graph."""
    from sdpa.mxfp8_quant import quantize_to_mxfp8

    d8, sf_d_ref, sf_d_swz, s8, sf_s_ref, sf_s_swz = quantize_to_mxfp8(t, b, h, s, d, _BLOCK, torch.float8_e4m3fn, with_ref=True)
    return dict(
        row=_to_bshd(d8),
        col=_to_bshd(s8),
        sf_row_ref=sf_d_ref,
        sf_col_ref=sf_s_ref,
        sf_row=sf_d_swz.contiguous(),
        sf_col=sf_s_swz.contiguous(),
    )


def _sf_dims(b, h, s, d):
    """Graph dims of the rowwise (scales along D) and columnwise (along S)
    F8_128x4 scale tensors, cuDNN's padding rules (rows to 128, blocks to 4)."""
    row = (b, h, _cdiv(s, 128) * 128, _cdiv(_cdiv(d, _BLOCK), 4) * 4)
    col = (b, h, _cdiv(_cdiv(s, _BLOCK), 4) * 4, _cdiv(d, 128) * 128)
    return row, col


def _build_graph(
    b,
    hq,
    hkv,
    sq,
    skv,
    d=_D,
    out_dt=torch.bfloat16,
    scale=None,
    fp8=cudnn.data_type.FP8_E4M3,
    grad_dt=None,
    stride_fn=_bshd_stride,
    declare_amax=False,
    with_sink=False,
    seq_len_dims=None,
    dv=None,
    runtime_scale=False,
    sf_v_dims=None,
    **sdpa_kwargs,
):
    """An ``sdpa_mxfp8_backward`` graph over BSHD-physical tensors (``dv`` = D_V, default D_QK). ``runtime_scale`` declares
    attn_scale as a pass-by-value FP32 tensor (returned as ``t["attn_scale"]``). Returns the graph, its named tensors, and
    the (dQ, dK, dV, amax...) outputs."""
    dv = d if dv is None else dv
    io_half = _OUT_CUDNN[out_dt]
    grad_half = _OUT_CUDNN[grad_dt] if grad_dt is not None else io_half
    g = cudnn.pygraph(io_data_type=fp8, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    shq, shk, shv, sho = (b, hq, sq, d), (b, hkv, skv, d), (b, hkv, skv, dv), (b, hq, sq, dv)
    t = {}
    for name, sh in (("q", shq), ("q_T", shq), ("k", shk), ("k_T", shk), ("v", shv), ("dO", sho), ("dO_T", sho)):
        t[name] = g.tensor(name=name, dim=list(sh), stride=stride_fn(sh), data_type=fp8)
    for name in ("o_f16", "dO_f16"):
        t[name] = g.tensor(name=name, dim=list(sho), stride=stride_fn(sho), data_type=io_half)
    t["stats"] = g.tensor(name="stats", dim=[b, hq, sq, 1], stride=[hq * sq, sq, 1, 1], data_type=cudnn.data_type.FLOAT)
    q_row, q_col = _sf_dims(b, hq, sq, d)
    k_row, k_col = _sf_dims(b, hkv, skv, d)
    v_row = _sf_dims(b, hkv, skv, dv)[0] if sf_v_dims is None else sf_v_dims
    do_row, do_col = _sf_dims(b, hq, sq, dv)
    for name, dims in (
        ("sf_q", q_row),
        ("sf_q_T", q_col),
        ("sf_k", k_row),
        ("sf_k_T", k_col),
        ("sf_v", v_row),
        ("sf_dO", do_row),
        ("sf_dO_T", do_col),
    ):
        t[name] = g.tensor(
            name=name,
            dim=list(dims),
            stride=[dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1],
            data_type=cudnn.data_type.FP8_E8M0,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )
    if with_sink:
        t["sink"] = g.tensor(name="sink", dim=[1, hq, 1, 1], stride=[hq, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
        t["dsink"] = g.tensor(name="dsink", dim=[1, hq, 1, 1], stride=[hq, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
        sdpa_kwargs["sink_token"] = t["sink"]
        sdpa_kwargs["dSink_token"] = t["dsink"]
    if seq_len_dims is not None:
        t["seq_len_q"] = g.tensor(name="seq_len_q", dim=list(seq_len_dims), stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        t["seq_len_kv"] = g.tensor(name="seq_len_kv", dim=list(seq_len_dims), stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        sdpa_kwargs["seq_len_q"] = t["seq_len_q"]
        sdpa_kwargs["seq_len_kv"] = t["seq_len_kv"]
    if runtime_scale:
        t["attn_scale"] = g.tensor(name="attn_scale", dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
        sdpa_kwargs["attn_scale"] = t["attn_scale"]
    elif scale is not None:
        sdpa_kwargs["attn_scale"] = scale
    outs = g.sdpa_mxfp8_backward(
        name="bwd",
        q=t["q"],
        q_T=t["q_T"],
        k=t["k"],
        k_T=t["k_T"],
        v=t["v"],
        o_f16=t["o_f16"],
        dO_f16=t["dO_f16"],
        dO=t["dO"],
        dO_T=t["dO_T"],
        stats=t["stats"],
        descale_q=t["sf_q"],
        descale_q_T=t["sf_q_T"],
        descale_k=t["sf_k"],
        descale_k_T=t["sf_k_T"],
        descale_v=t["sf_v"],
        descale_dO=t["sf_dO"],
        descale_dO_T=t["sf_dO_T"],
        **sdpa_kwargs,
    )
    dq, dk, dv, amax_dq, amax_dk, amax_dv = outs
    for out, sh in ((dq, shq), (dk, shk), (dv, shv)):
        out.set_output(True).set_data_type(grad_half).set_dim(list(sh)).set_stride(stride_fn(sh))
    # The op returns the amax ports unconditionally and validate() wants their
    # dims; they stay virtual (not requested) unless declare_amax.
    for name, a in zip(("amax_dQ", "amax_dK", "amax_dV"), (amax_dq, amax_dk, amax_dv)):
        a.set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        if declare_amax is True or (declare_amax and name in declare_amax):
            a.set_output(True)
    if with_sink:
        t["dsink"].set_output(True)
    g.validate()
    g.build_operation_graph()
    return g, t, (dq, dk, dv, amax_dq, amax_dk, amax_dv)


def _plan_index(g, name=_ENGINE):
    from cudnn.sdpa.bwd.kernels.sm100 import quantized_contract

    if name == quantized_contract.MXFP8_ROW:
        # The row delegates both bodies: the graph is offered under the explicit engine its declaration selects.
        from cudnn.sdpa import graph_analyzer as ga

        facts = ga.analyze(g)
        name = quantized_contract.select_mxfp8(facts)
        if tuple(facts.device_cc) == (10, 7) and facts.d_qk == 256:
            name = "sdpa_bwd_sm107_mxfp8"
    for i in range(g.get_execution_plan_count()):
        pn = g.get_plan_name_at_index(i)
        if pn == name or pn.startswith(name + "["):
            return i
    return None


def _spread_block_scales(x, k):
    """``x`` [b, h, s, d] times 2^e, e drawn from [-k, k] per (token, 32-wide D block): the along-D block scales follow e and
    the along-S ones the maximum over 32 tokens, so both orientations vary and differ from each other."""
    b, h, s, d = x.shape
    e = torch.randint(-k, k + 1, (b, h, s, _cdiv(d, _BLOCK)), device=x.device).float()
    return x * torch.pow(2.0, e).repeat_interleave(_BLOCK, 3)[..., :d]


def _run(
    b=1,
    hq=2,
    hkv=None,
    sq=256,
    skv=256,
    out_dt=torch.bfloat16,
    causal=False,
    omit_scale=False,
    seed=0,
    repeat_outputs=0,
    d=None,
    dv=None,
    pin=True,
    first=None,
    scale_value=None,
    runtime_scale=False,
    stats_scale=None,
    scale_spread=0,
    **sdpa_kwargs,
):
    """Quantize random operands, build the graph, pin the engine (``pin=False``: take the default walk; ``"backend"``: the
    cuDNN backend's first plan), execute,
    and check dQ/dK/dV against the MXFP8 backward reference with ``assert_mxfp8_bwd_grads`` (``dv`` = D_V, default D_QK). ``scale_value`` replaces
    1/sqrt(d) as the graph's attn_scale, declared as a pass-by-value tensor under ``runtime_scale``; ``stats_scale`` is the
    scale of the forward that produced O and Stats (default: the graph's). ``scale_spread`` = k multiplies Q, K, V and dO
    by ``_spread_block_scales``, so their E8M0 block scales differ across blocks in both orientations (randn data alone
    gives nearly one scale per tensor)."""
    from sdpa.mxfp8 import assert_mxfp8_bwd_grads
    from sdpa.mxfp8_ref import compute_ref, compute_ref_backward

    _skip_d256_on_rubin(d, rubin=runtime_scale or scale_value is not None)
    torch.manual_seed(seed)
    hkv = hq if hkv is None else hkv
    d, dev = (_D if d is None else d), "cuda"
    dv = d if dv is None else dv
    scale = 1.0 / math.sqrt(d) if scale_value is None else float(scale_value)
    q, dO = torch.randn(b, hq, sq, d, device=dev), torch.randn(b, hq, sq, dv, device=dev)
    if omit_scale:  # attn_scale off the graph = no scaling (1.0); pre-scaled Q keeps the logits in their usual range
        q, scale = q * scale, 1.0
    k, v = torch.randn(b, hkv, skv, d, device=dev), torch.randn(b, hkv, skv, dv, device=dev)
    if scale_spread:
        q, k, v, dO = (_spread_block_scales(x, scale_spread) for x in (q, k, v, dO))
    Q, K, V, DO = (_quantize(x, b, h, s, dd) for x, h, s, dd in ((q, hq, sq, d), (k, hkv, skv, d), (v, hkv, skv, dv), (dO, hq, sq, dv)))

    right = 0 if causal else None
    align = cudnn.diagonal_alignment.TOP_LEFT if causal else None
    left = sdpa_kwargs.get("left_bound")
    o_ref, stats = compute_ref(
        Q["row"],
        K["row"],
        V["col"],
        Q["sf_row_ref"],
        K["sf_row_ref"],
        V["sf_col_ref"],
        scale if stats_scale is None else stats_scale,
        output_type=out_dt,
        left_bound=left,
        right_bound=right,
        diag_align=align,
    )
    o_f16 = _to_bshd(o_ref.to(out_dt))
    dO_f16 = _to_bshd(dO.to(out_dt))
    reference_backward = lambda **hooks: compute_ref_backward(  # noqa: E731
        Q["row"],
        Q["col"],
        K["row"],
        K["col"],
        V["row"],
        o_f16,
        dO_f16,
        DO["row"],
        DO["col"],
        scale,
        Q["sf_row_ref"],
        Q["sf_col_ref"],
        K["sf_row_ref"],
        K["sf_col_ref"],
        V["sf_row_ref"],
        DO["sf_row_ref"],
        DO["sf_col_ref"],
        torch_otype=out_dt,
        left_bound=left,
        right_bound=right,
        diag_align=align,
        stats=stats,
        **hooks,
    )[:3]
    dq_r, dk_r, dv_r = reference_backward()
    exact = reference_backward(quantize_ds=False, quantize_p=False)

    if causal:
        sdpa_kwargs["use_causal_mask"] = True
    g, t, (dq_t, dk_t, dv_t, *_amax) = _build_graph(
        b, hq, hkv, sq, skv, d, dv=dv, out_dt=out_dt, scale=None if omit_scale else scale, runtime_scale=runtime_scale, **sdpa_kwargs
    )
    g.create_execution_plans([cudnn.heur_mode.A])
    if first is not None:
        assert _plan_index(g, first) == 0, g.get_plan_name_at_index(0)
    if pin == "backend":
        idx = next((i for i in range(g.get_execution_plan_count()) if g.get_plan_name_at_index(i).startswith("eng")), None)
        if idx is None:
            pytest.skip("the cuDNN backend offers no plan for this graph")
        g.select_plan(idx)
    elif pin:
        idx = _plan_index(g)
        assert idx is not None, f"{_ENGINE} not offered; plans = {[g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]}"
        g.select_plan(idx)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    dq = _to_bshd(torch.zeros(b, hq, sq, d, device=dev, dtype=out_dt))
    dk = _to_bshd(torch.zeros(b, hkv, skv, d, device=dev, dtype=out_dt))
    dv = _to_bshd(torch.zeros(b, hkv, skv, dv, device=dev, dtype=out_dt))
    pack = {
        t["q"]: Q["row"],
        t["q_T"]: Q["col"],
        t["k"]: K["row"],
        t["k_T"]: K["col"],
        t["v"]: V["row"],
        t["o_f16"]: o_f16,
        t["dO_f16"]: dO_f16,
        t["dO"]: DO["row"],
        t["dO_T"]: DO["col"],
        t["stats"]: stats.contiguous(),
        t["sf_q"]: Q["sf_row"],
        t["sf_q_T"]: Q["sf_col"],
        t["sf_k"]: K["sf_row"],
        t["sf_k_T"]: K["sf_col"],
        t["sf_v"]: V["sf_row"],
        t["sf_dO"]: DO["sf_row"],
        t["sf_dO_T"]: DO["sf_col"],
        dq_t: dq,
        dk_t: dk,
        dv_t: dv,
    }
    if runtime_scale:
        pack[t["attn_scale"]] = torch.tensor([scale], dtype=torch.float32)
    g.execute(pack, ws)
    torch.cuda.synchronize()
    assert_mxfp8_bwd_grads((dq, dk, dv), (dq_r, dk_r, dv_r), exact, (skv, sq, sq))

    if repeat_outputs:
        grads = (dq, dk, dv)
        expected = tuple(x.clone() for x in grads)
        replay = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(replay, stream=torch.cuda.current_stream()):
                g.execute(pack, ws)
            for i in range(repeat_outputs):
                # A zero-initialized output hides stores skipped for fully masked
                # KV tiles. Exercise both non-finite and finite previous contents,
                # and both eager and captured execution for each sentinel.
                for x in grads:
                    x.fill_(float("nan") if i % 4 < 2 else 123.0)
                if i % 2:
                    replay.replay()
                else:
                    g.execute(pack, ws)
                torch.cuda.synchronize()
                for got, ref in zip(grads, expected):
                    torch.testing.assert_close(got.view(torch.int16), ref.view(torch.int16), rtol=0, atol=0)
                if causal and skv > sq:
                    for got in (dk, dv):
                        tail = got[:, :, sq:, :]
                        torch.testing.assert_close(tail, torch.zeros_like(tail), rtol=0, atol=0)
        finally:
            replay.reset()

    # Reuse the independently checked case for prepared-binding regressions.
    from types import SimpleNamespace

    refs = dict(t, dq=dq_t, dk=dk_t, dv=dv_t)
    return SimpleNamespace(
        graph=g, refs=refs, pack=pack, workspace=ws, expected=tuple(x.clone() for x in (dq, dk, dv)), reference=(dq_r, dk_r, dv_r), scale=scale
    )


# --------------------------------------------------------------------------- #
# ACCEPT -- every capability the row claims                                    #
# --------------------------------------------------------------------------- #


@pytest.mark.L0
@pytest.mark.parametrize("out", list(_OUT), ids=list(_OUT))
def test_dense(out):
    _run(out_dt=_OUT[out])


@pytest.mark.L0
@pytest.mark.parametrize("pin", [True, "backend"], ids=["row", "backend"])
@pytest.mark.parametrize("d", [256, 128])
def test_nonuniform_block_scales(d, pin):
    """Q / K / V / dO block scales spread over 2^[-4, 4] (``_spread_block_scales``).  A kernel that reads V's along-S (forward)
    scales for dP, or any scale from the wrong axis, is exact under one scale per tensor and fails here."""
    _run(d=d, hq=4, hkv=2, sq=512, skv=512, causal=True, scale_spread=4, pin=pin)


@pytest.mark.L0
def test_default_attn_scale():
    """attn_scale is optional on the graph; omitting it means no scaling (1.0), the backend's meaning."""
    _run(omit_scale=True)


@pytest.mark.L0
def test_causal():
    _run(causal=True)


@pytest.mark.L0
def test_gqa():
    _run(hq=4, hkv=2)


@pytest.mark.L0
def test_mqa():
    _run(hq=4, hkv=1)


@pytest.mark.L0
def test_batch_and_heads():
    """Multiple (batch, head) planes: the columnwise scale factors interleave
    head planes inside each 128-row D tile at d=256 (see the repack module);
    a single plane cannot catch a wrong plane stride."""
    _run(b=2, hq=2, hkv=2, sq=256, skv=384, out_dt=torch.float16)


@pytest.mark.L0
def test_ragged_tails():
    """S_q and S_kv that are not tile multiples: the kernels mask the tail."""
    _run(sq=129, skv=160)


@pytest.mark.L0
@pytest.mark.L0
@pytest.mark.parametrize("skv", [160, 96])
def test_ragged_kv_only(skv):
    """Aligned S_q with a ragged S_kv (including a sub-tile one) runs on the
    window-mask path: the KV tail is covered by the kv trip count and masked
    there, so the residual mask is only needed for a Q-side tail."""
    _run(hq=2, hkv=1, sq=256, skv=skv)


@pytest.mark.L0
def test_ragged_tails_causal_gqa():
    _run(hq=4, hkv=2, sq=129, skv=160, causal=True)


@pytest.mark.L0
def test_q_tile_boundary_causal():
    _run(hq=8, hkv=2, sq=257, skv=256, causal=True)


@pytest.mark.L0
def test_decode_shaped():
    """S_q == 1: the dQ kernel narrows its store to one element."""
    _run(sq=1, skv=128)


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(256, 256), (128, 128), (192, 128), (64, 64)], ids=["d256", "d128", "d192x128", "d64"])
def test_deterministic_flag(d, dv):
    """Both kernels own their output tiles (no atomics), so the row honors
    use_deterministic_algorithm; the result must be bitwise stable."""
    _run(d=d, dv=dv, use_deterministic_algorithm=True)


@pytest.mark.L0
def test_fp16_delta_product_does_not_overflow(monkeypatch):
    """O * dO = 256 * 256 overflows FP16, so the delta preprocessing must widen before the product (review on #2637). One query
    sees one key (top-left causal, S_q 1): with Q = K = 0 and V = dO = 256, dQ = dK = 0 and dV = 256 at that key, 0 elsewhere.
    The opt-in flag offers the chain; the backend declines D256, so the walk selects it."""
    from sdpa.mxfp8_ref import compute_ref

    _skip_d256_on_rubin()
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    b, h, sq, skv, d, dev = 1, 2, 1, 128, _D, "cuda"
    scale, out_dt = 1.0 / math.sqrt(d), torch.float16
    q, k = torch.zeros(b, h, sq, d, device=dev), torch.zeros(b, h, skv, d, device=dev)
    v, dO = torch.full((b, h, skv, d), 256.0, device=dev), torch.full((b, h, sq, d), 256.0, device=dev)
    Q, K, V, DO = (_quantize(x, b, h, s, d) for x, s in ((q, sq), (k, skv), (v, skv), (dO, sq)))
    o_ref, stats = compute_ref(
        Q["row"], K["row"], V["col"], Q["sf_row_ref"], K["sf_row_ref"], V["sf_col_ref"], scale,
        output_type=out_dt, right_bound=0, diag_align=cudnn.diagonal_alignment.TOP_LEFT,
    )  # fmt: skip
    g, t, (dq_t, dk_t, dv_t, *_amax) = _build_graph(b, h, h, sq, skv, out_dt=out_dt, scale=scale, use_causal_mask=True)
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    g.build_plans()
    assert g.selected_engine is not None and g.selected_engine.name == "sdpa_bwd_sm100_d256_mxfp8", g.selected_engine
    grads = [_to_bshd(torch.full(shape, float("nan"), device=dev, dtype=out_dt)) for shape in ((b, h, sq, d), (b, h, skv, d), (b, h, skv, d))]
    pack = {
        t[n]: x for n, x in (("q", Q["row"]), ("q_T", Q["col"]), ("k", K["row"]), ("k_T", K["col"]), ("v", V["row"]), ("dO", DO["row"]), ("dO_T", DO["col"]))
    }
    pack.update({t[n]: s for n, s in (("sf_q", Q["sf_row"]), ("sf_q_T", Q["sf_col"]), ("sf_k", K["sf_row"]), ("sf_k_T", K["sf_col"]))})
    pack.update({t["sf_v"]: V["sf_row"], t["sf_dO"]: DO["sf_row"], t["sf_dO_T"]: DO["sf_col"], t["stats"]: stats.contiguous()})
    pack.update({t["o_f16"]: _to_bshd(o_ref.to(out_dt)), t["dO_f16"]: _to_bshd(dO.to(out_dt)), dq_t: grads[0], dk_t: grads[1], dv_t: grads[2]})
    g.execute(pack, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()
    dq, dk, dv = (x.float() for x in grads)
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert dq.abs().max().item() == 0 and dk.abs().max().item() == 0
    assert torch.equal(dv[:, :, 0], torch.full_like(dv[:, :, 0], 256.0)) and dv[:, :, 1:].abs().max().item() == 0


@pytest.mark.L0
def test_default_planning_serves_d256(monkeypatch):
    """Flag unset, nothing pinned: the backend declines D256 (9.24 through 9.30), so the walk reaches the trailing
    D256 chain (20625) and its gradients pass the reference."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    run = _run(hq=8, hkv=2, sq=257, skv=256, causal=True, pin=False)
    engine = run.graph.selected_engine
    assert engine is not None and engine.name == "sdpa_bwd_sm100_d256_mxfp8", engine


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128)], ids=["d128", "d192"])
def test_default_planning_keeps_backend_widths_on_the_backend(monkeypatch, d, dv):
    """Control for the D256 case: where the backend plans, default planning still selects it."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, *_ = _build_graph(1, 2, 2, 256, 256, d=d, dv=dv, scale=d**-0.5)
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    g.build_plans()
    assert g.selected_engine is None, g.selected_engine.name


@pytest.mark.L0
@pytest.mark.parametrize("out", list(_OUT))
@pytest.mark.parametrize("persistent", [False, True], ids=["nonpersistent", "persistent"])
@pytest.mark.parametrize("b,hq,hkv,sq,skv", [(2, 32, 2, 384, 512), (4, 4, 4, 256, 384), (2, 8, 2, 96, 257), (4, 32, 16, 384, 512)])
def test_fully_masked_kv_tiles_overwrite_outputs(monkeypatch, out, persistent, b, hq, hkv, sq, skv):
    """Empty causal KV tiles own zero gradients, not the previous buffer data.

    The graph adapter normally selects non-persistent scheduling. Force the
    kernel constructor flag here to cover the CLC zero-trip path as well.
    """
    from cudnn.sdpa.bwd.kernels.sm100.d256_mxfp8.dq import BlackwellFmhaBackwardDQ256
    from cudnn.sdpa.bwd.kernels.sm100.d256_mxfp8.dkdv import BlackwellFmhaBackwardDKDV256

    def with_schedule(init):
        def wrapped(self, *args, **kwargs):
            kwargs["is_persistent"] = persistent
            init(self, *args, **kwargs)

        return wrapped

    for cls in (BlackwellFmhaBackwardDQ256, BlackwellFmhaBackwardDKDV256):
        monkeypatch.setattr(cls, "__init__", with_schedule(cls.__init__))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(b=b, hq=hq, hkv=hkv, sq=sq, skv=skv, out_dt=_OUT[out], causal=True, seed=142, repeat_outputs=64)
    stream.synchronize()


@pytest.mark.L0
@pytest.mark.parametrize("out", list(_OUT), ids=list(_OUT))
def test_dense_d128(out):
    _run(d=128, out_dt=_OUT[out])


@pytest.mark.L0
def test_causal_gqa_d128():
    _run(d=128, hq=8, hkv=2, sq=257, skv=256, causal=True)


@pytest.mark.L0
def test_ragged_tails_d128():
    _run(d=128, hq=2, hkv=1, sq=200, skv=160)


@pytest.mark.L0
def test_batch_and_heads_d128():
    _run(d=128, b=2, hq=4, hkv=2, sq=384, skv=512, out_dt=torch.float16)


@pytest.mark.L0
@pytest.mark.parametrize("out", list(_OUT), ids=list(_OUT))
def test_dense_d64(out):
    _run(d=64, out_dt=_OUT[out])


@pytest.mark.L0
def test_causal_gqa_d64():
    _run(d=64, hq=8, hkv=2, sq=257, skv=256, causal=True)


@pytest.mark.L0
@pytest.mark.parametrize("d,window", [(64, 128), (64, 64), (128, 128)])
def test_window_pair(d, window):
    _run(d=d, hq=2, hkv=2, sq=512, skv=512, causal=True, left_bound=window)


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128)])
def test_window_last_query_row_keeps_one_key(d, dv):
    _run(d=d, dv=dv, hq=2, hkv=2, sq=255, skv=128, causal=True, left_bound=128)


@pytest.mark.L0
@pytest.mark.parametrize("out", list(_OUT), ids=list(_OUT))
def test_dense_d192x128(out):
    _run(d=192, dv=128, out_dt=_OUT[out])


@pytest.mark.L0
def test_causal_gqa_d192x128():
    _run(d=192, dv=128, hq=8, hkv=2, sq=257, skv=256, causal=True)


@pytest.mark.L0
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="the default walk leads with the pair inside the cc 10.0 / 10.3 lead box only",
)
@pytest.mark.parametrize("d,hq,hkv,left", [(128, 8, 2, None), (64, 4, 2, 127)], ids=["d128-gqa-causal", "d64-window"])
def test_default_walk_replays_bitwise(monkeypatch, d, hq, hkv, left):
    """With the FROST opt-in unset, the default walk runs these graphs on the pair (heuristics._sm100_quantized_leads);
    dQ / dK / dV must replay bitwise."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    kw = {} if left is None else dict(left_bound=left)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(d=d, hq=hq, hkv=hkv, sq=1024, skv=1024, causal=True, pin=False, first=_ENGINE, repeat_outputs=8, **kw)
    stream.synchronize()


@pytest.mark.L0
def test_causal_empty_kv_tiles_d192x128():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(d=192, dv=128, b=4, hq=32, hkv=8, sq=256, skv=1024, causal=True, repeat_outputs=64)
    stream.synchronize()


@pytest.mark.L0
def test_ragged_tails_d192x128():
    _run(d=192, dv=128, hq=2, hkv=1, sq=200, skv=160)


@pytest.mark.L0
def test_batch_and_heads_d192x128():
    _run(d=192, dv=128, b=2, hq=4, hkv=2, sq=384, skv=512, out_dt=torch.float16)


@pytest.mark.L0
def test_window_d192x128():
    _run(d=192, dv=128, hq=2, hkv=2, sq=512, skv=512, causal=True, left_bound=128)


@pytest.mark.L0
def test_window_ragged_d64():
    _run(d=64, hq=4, hkv=2, sq=300, skv=300, causal=True, left_bound=100)


@pytest.mark.L1
def test_long_causal():
    _run(b=1, hq=2, hkv=2, sq=2048, skv=2048, causal=True)


@pytest.mark.L0
def test_workspace_accounts_for_repack_buffers():
    """The SF repack buffers are carved from the caller's workspace; the plan
    must ask for them (a too-small request would corrupt memory, not fail)."""
    _skip_d256_on_rubin()
    b, hq, sq = 1, 2, 256
    g, _t, _outs = _build_graph(b, hq, hq, sq, sq, scale=1.0 / math.sqrt(_D))
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = _plan_index(g)
    assert idx is not None
    g.select_plan(idx)
    g.check_support()
    g.build_plans()
    from cudnn.sdpa.bwd.kernels.sm100.d256_mxfp8.sf_repack import SF_LAYOUT_SFA, SF_LAYOUT_SFB, repack_geometry

    l = b * hq
    # 4 rowwise-A + 5 rowwise/columnwise-B + 2 columnwise-B buffers (see _sf_plan)
    sfa = repack_geometry(sq, _D // 32, l, SF_LAYOUT_SFA)[3]
    sfb = repack_geometry(sq, _D // 32, l, SF_LAYOUT_SFB)[3]
    sfb_t = repack_geometry(_D, sq // 32, l, SF_LAYOUT_SFB)[3]
    assert g.get_workspace_size() >= 4 * sfa + 4 * sfb + 3 * sfb_t


# --------------------------------------------------------------------------- #
# REJECT -- every capability the row declines                                  #
# --------------------------------------------------------------------------- #


def _decline_reason(**kw):
    """Why this engine declines the graph, or None if it would serve it. Asks the
    row's own ``mismatch()`` (the plan list also holds backend plans, which
    confound "my engine is absent")."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS, mismatch

    knobs = kw.pop("knobs", None)
    b, hq, hkv = kw.pop("b", 1), kw.pop("hq", 2), kw.pop("hkv", 2)
    sq, skv, d = kw.pop("sq", 256), kw.pop("skv", 256), kw.pop("d", _D)
    scale = kw.pop("scale", 1.0 / math.sqrt(d))
    from cudnn.sdpa.bwd.kernels.sm100 import quantized_contract

    try:
        g, _t, _outs = _build_graph(b, hq, hkv, sq, skv, d, scale=scale, **kw)
    except (cudnn.cudnnGraphNotSupportedError, RuntimeError) as e:
        return f"frontend refused the graph: {e}"
    facts = ga.analyze(g)
    if facts is None:
        return "analyzer did not recognise the graph"
    # The row delegates both bodies: its verdict for a graph is the selected explicit engine's.
    name = quantized_contract.select_mxfp8(facts) if _ENGINE == quantized_contract.MXFP8_ROW else _ENGINE
    spec = next(s for s in ENGINE_SPECS if s.name == name)
    return mismatch(spec.capabilities, facts, knobs)


@pytest.mark.L0
def test_accepts_the_claimed_dense_graph():
    """Sanity for the reject tests: the plain graph IS served."""
    _skip_d256_on_rubin()
    assert _decline_reason() is None


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(32, 32), (192, 192), (512, 512), (128, 64), (256, 128)])
def test_reject_other_head_dims(d, dv):
    """Exact (64, 64), (128, 128), (192, 128) and (256, 256) only: the SF plumbing has no envelope story."""
    assert _decline_reason(d=d, dv=dv) is not None


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128)])
def test_accepts_the_pair_graphs(d, dv):
    assert _decline_reason(d=d, dv=dv) is None
    assert _decline_reason(d=d, dv=dv, use_causal_mask=True, left_bound=64) is None


@pytest.mark.L0
def test_reject_e5m2_payloads():
    assert _decline_reason(fp8=cudnn.data_type.FP8_E5M2) is not None


@pytest.mark.L0
def test_reject_gradient_dtype_mismatch():
    """o_f16/dO_f16/dQ/dK/dV share one half dtype; the kernels have one element type."""
    assert _decline_reason(out_dt=torch.bfloat16, grad_dt=torch.float16) is not None


@pytest.mark.L0
def test_reject_bottom_right_causal():
    assert _decline_reason(use_causal_mask_bottom_right=True) is not None


@pytest.mark.L0
def test_reject_right_band_widening():
    assert _decline_reason(right_bound=16) is not None


@pytest.mark.L0
def test_reject_sliding_window():
    """The two-CTA d=256 chain has no window arm."""
    assert _decline_reason(use_causal_mask=True, left_bound=64) is not None


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128)])
def test_reject_non_positive_scale_on_the_pair(d, dv):
    for scale in (-0.125, 0.0, float("inf")):
        reason = _decline_reason(d=d, dv=dv, sq=128, skv=128, use_causal_mask=True, scale=scale)
        assert reason is not None and ("positive attn_scale" in reason or "attn_scale = 0" in reason), reason
    assert _decline_reason(d=d, dv=dv, sq=128, skv=128, use_causal_mask=True, scale=0.125) is None


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128)])
def test_reject_window_with_keyless_query_rows(d, dv):
    reason = _decline_reason(d=d, dv=dv, sq=512, skv=128, use_causal_mask=True, left_bound=128)
    assert reason is not None and "keeps a key" in reason, reason
    assert _decline_reason(d=d, dv=dv, sq=255, skv=128, use_causal_mask=True, left_bound=128) is None


@pytest.mark.L0
def test_reject_padding_mask():
    assert _decline_reason(use_padding_mask=True, seq_len_dims=(1, 1, 1, 1)) is not None


@pytest.mark.L0
def test_reject_amax_outputs():
    """The kernels write half gradients and never produce amax_dQ/dK/dV; a graph
    asking for one would otherwise get garbage in that buffer."""
    assert _decline_reason(declare_amax=True) is not None


@pytest.mark.L0
def test_reject_sink():
    assert _decline_reason(with_sink=True) is not None


@pytest.mark.L0
def test_reject_non_bshd_layout():
    """The kernels derive their head/batch strides from BSHD-compact storage; a
    BHSD-contiguous graph is declined, not staged (Hard Rule 2)."""

    def bhsd(sh):
        b, h, s, d = sh
        return [h * s * d, s * d, d, 1]

    assert _decline_reason(stride_fn=bhsd) is not None


@pytest.mark.L0
def test_reject_gqa_ratio_not_integer():
    assert _decline_reason(hq=6, hkv=4) is not None


@pytest.mark.L0
def test_reject_foreign_tiles():
    from cudnn.sdpa.bwd.engines import SdpaBwdKnobs

    assert _decline_reason(knobs=SdpaBwdKnobs(tile_m=64)) is not None


@pytest.mark.L0
def test_half_row_declines_mxfp8_graph():
    """The half-precision d512 row must not claim an MXFP8 backward (it used to
    hard-decline every quantized graph; now the family match does it)."""
    _skip_d256_on_rubin()
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS, mismatch

    g, _t, _outs = _build_graph(1, 2, 2, 256, 256, scale=1.0 / math.sqrt(_D))
    facts = ga.analyze(g)
    assert facts is not None and facts.is_mxfp8 and facts.is_backward
    from cudnn.sdpa.bwd.kernels.sm100 import quantized_contract

    owner = quantized_contract.select_mxfp8(facts)
    for spec in ENGINE_SPECS:
        if spec.name not in (_ENGINE, owner):
            assert mismatch(spec.capabilities, facts) is not None, spec.name


@pytest.mark.L0
def test_capabilities_match_what_is_implemented():
    """The row must not claim anything the adapter would refuse at build."""
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _ENGINE)
    c = spec.capabilities
    assert c.is_mxfp8 and not c.is_fp8
    assert c.d == frozenset({64, 128, 192, 256}) and c.dqk_ge_dv and not c.d_envelope
    assert c.dtypes == frozenset({cudnn.data_type.FP8_E4M3})
    assert c.out_dtypes == frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16})
    assert c.causal and c.gqa and c.deterministic
    assert c.swa and not (c.bottom_right or c.right_band_widening or c.padded or c.thd or c.cu_seq_len)
    assert not (c.bias or c.dbias or c.sink or c.dsink or c.amax_dgrad)
    assert c.layouts == frozenset({"bshd"})
    assert c.tile_ms == frozenset({128}) and c.tile_ns == frozenset({128})
    assert c.sm_lo == 100 and c.sm_hi == 107


@pytest.mark.L0
def test_engine_is_registered_and_opt_in():
    from cudnn.engines.manifest import MANIFEST

    fam = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd")
    assert _ENGINE in fam.slots
    assert fam.slots[_ENGINE].opt_in, "new engines stay opt-in until they earn arch coverage + benchmarks"


# Architecture CI entry for the shared exact-D512 block-scale contract.
import d512_mxfp8_bwd_checks as d512_mx_checks


@pytest.mark.L0
class TestD512Mxfp8Backward:
    @pytest.fixture
    def d512_mx(self, monkeypatch):
        from cudnn.frost.buffers import cutedsl_state
        from cudnn.sdpa.bwd.d512_fp8_contract import environment_error

        error = environment_error(torch.cuda.get_device_capability(), cutedsl_state()[1])
        if error is not None:
            pytest.skip(error)
        import sys

        mx = sys.modules[__name__]
        monkeypatch.setattr(mx, "_ENGINE", "sdpa_bwd_d512_mxfp8")
        original = mx._plan_index
        monkeypatch.setattr(mx, "_plan_index", lambda graph: original(graph, "sdpa_bwd_d512_mxfp8"))
        return mx

    test_graph_numerics = staticmethod(d512_mx_checks.test_graph_numerics)
    test_declines_unsupported = staticmethod(d512_mx_checks.test_declines_unsupported)
    test_replay_batch_and_golden = staticmethod(d512_mx_checks.test_replay_batch_and_golden)
    test_default_planning_serves_d512 = staticmethod(d512_mx_checks.test_default_planning_serves_d512)


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("sq,causal", [(257, True), (257, False), (264, True)])
def test_delta_workspace_padding_does_not_feed_dkdv(d, sq, causal):
    """The dKdV TMA sees the eight-row scratch extent, including Q-tail padding."""
    case = _run(d=d, hq=8, hkv=2, sq=sq, skv=256, causal=causal)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    replay = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(replay, stream=stream):
            case.graph.execute(case.pack, case.workspace)
        torch.cuda.current_stream().wait_stream(stream)
        for captured in (False, True):
            for sentinel in (0, 255, 127):
                case.workspace.fill_(sentinel)
                for name in ("dq", "dk", "dv"):
                    case.pack[case.refs[name]].fill_(float("nan"))
                if captured:
                    replay.replay()
                else:
                    case.graph.execute(case.pack, case.workspace)
                torch.cuda.synchronize()
                for name, expected in zip(("dq", "dk", "dv"), case.expected):
                    actual = case.pack[case.refs[name]]
                    assert not actual.isnan().any(), f"{name}: scratch pattern {sentinel}, captured={captured} contaminated the gradient"
                    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    finally:
        replay.reset()


@pytest.mark.L0
@pytest.mark.parametrize(
    "cc,d,dv,served", [((10, 7), 128, 128, True), ((10, 7), 192, 128, True), ((10, 7), 64, 64, True), ((10, 7), 256, 256, False), ((10, 0), 256, 256, True)]
)
def test_cc107_serves_the_pair_heads_only(monkeypatch, cc, d, dv, served):
    """On cc 10.7 the row takes the kernel pair heads; D256 stays with the native ``sdpa_bwd_sm107_mxfp8`` row."""
    from cudnn.frost import buffers
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd import engines

    monkeypatch.setattr(ga, "_device_cc", lambda: cc)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    reason = _decline_reason(d=d, dv=dv)
    assert (reason is None) == served, reason
    if not served:
        assert "sdpa_bwd_sm107_mxfp8" in reason
