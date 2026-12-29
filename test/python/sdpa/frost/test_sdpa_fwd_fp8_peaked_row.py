# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E4M3 forward bodies keep the small-probability tail of a long peaked row and
do not saturate under lazy online-softmax rescaling.

Each row in ``test_e4m3_peaked_row_keeps_tail_mass`` has two keys at logit +10 over a flat tail of
zero logits; V marks the anchors in column 0 and the tail in column 1, so the exact O[..., 1] is
the tail's probability mass. Every tail P is e^-10 of the row max, which an E4M3 cast with too
small a bias rounds to zero.

``test_mxfp8_peaked_row_stepped_max_does_not_saturate`` and
``test_mxfp8_peaked_row_stepped_max_repeatability`` exercise the SM100/SM103 dynamic UE8M0
``tmem_SF_P`` shift path across D64, D128, D192/V128, D256, and D512 (both 256-column V/O slices)
for integer scale shifts k in {1, 2, 3, 4}, verifying accuracy against closed-form FP64
probabilities and raw-byte replay repeatability of O, Stats (LSE), and Amax_O across fresh
allocations and concurrent side-stream GPU load. ``d512_mxfp8_retained_p`` serves only a single
128-key window (``window_left=128``), so multi-tile lazy-rescale skipping is unreachable there;
SM107 MXFP8 retains its static 0.75-bit threshold and is unchanged.
"""

import importlib
import math
from unittest.mock import patch

import pytest
import torch

from determinism_utils import assert_replays
from frost_test_utils import _SM, make_dense_stats, requires_blackwell, requires_dsl, requires_pre_rubin_blackwell

pytestmark = [requires_blackwell, requires_dsl]

_ARCH = "sm107" if _SM == 107 else "sm100"
_S_KV = 16384
_ANCHOR_LOGIT = 10.0
# Per-tensor FP8 and MXFP8 forward bodies with an E4M3 P cast, by arch line. d512_mxfp8_retained_p serves
# one 128-key window only, so no multi-tile row reaches it.
_BODIES = {
    "sm100": [
        ("fp8", "d128_fp8_multi_q", 128, 128),
        ("fp8", "d128_fp8_dual_kv", 128, 128),
        ("fp8", "d128_fp8_swap_ab", 128, 128),
        ("fp8", "d192_fp8_multi_q", 192, 128),
        ("fp8", "d256_fp8_single_q", 256, 256),
        ("fp8", "d512_fp8_role_split", 512, 512),
        ("mxfp8", "d128_mxfp8_multi_q", 64, 64),
        ("mxfp8", "d128_mxfp8_multi_q", 128, 128),
        ("mxfp8", "d192_mxfp8_multi_q", 192, 128),
        ("mxfp8", "d256_mxfp8_single_q", 256, 256),
        ("mxfp8", "d512_mxfp8_slice_recompute", 512, 512),
    ],
    "sm107": [
        ("fp8", "d128_fp8_multi_q", 128, 128),
        ("fp8", "d128_fp8_swap_ab", 128, 128),
        ("fp8", "d192_fp8_multi_q", 192, 128),
        ("fp8", "d256_fp8_single_q", 256, 256),
        ("fp8", "d512_fp8_role_split", 512, 512),
        ("mxfp8", "d128_mxfp8_multi_q", 128, 128),
        ("mxfp8", "d192_mxfp8_multi_q", 192, 128),
        ("mxfp8", "d256_mxfp8_single_q", 256, 256),
        ("mxfp8", "d512_mxfp8_role_split", 512, 512),
    ],
}

# Exact E4M3 dyadic sub-peak ratios relative to _ANCHOR_LOGIT = 10.0 nats (14.4270 bits).
# Each delta = (1 - sub_ratio) * 10 * log2(e) lands inside one integer shift bucket k = ceil(delta)
# while exceeding log2(448 / 256) = 0.8074 bits so an unshifted 2^8 E4M3 P cast would saturate:
#   15/16 -> +0.902 bits (shift 1, 2x), 14/16 -> +1.803 bits (shift 2, 4x),
#   13/16 -> +2.705 bits (shift 3, 8x), 12/16 -> +3.607 bits (shift 4, 16x).
_STEPPED_SUB_RATIOS = [
    pytest.param(0.9375, id="shift1"),
    pytest.param(0.875, id="shift2"),
    pytest.param(0.8125, id="shift3"),
    pytest.param(0.75, id="shift4"),
]


def _body_id(body: str, d_qk: int) -> str:
    return f"{body}_d{d_qk}" if body == "d128_mxfp8_multi_q" and d_qk == 64 else body


def _peaked(s_q, d_qk, d_v):
    q = torch.zeros(1, 1, s_q, d_qk, device="cuda")
    k = torch.zeros(1, 1, _S_KV, d_qk, device="cuda")
    v = torch.zeros(1, 1, _S_KV, d_v, device="cuda")
    q[..., 0] = 1
    v[..., 1] = 1
    for anchor in (0, _S_KV - 1):
        k[:, :, anchor, 0] = 1
        v[:, :, anchor, :] = 0
        v[:, :, anchor, 0] = 1
    return q, k, v


def _pin(body, d_qk=128):
    """A graph selector that builds exactly this body's unsplit plan (a KV split hides the loss in its anchor-free splits)."""
    import cudnn
    from cudnn.engines.manifest import family_for
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from frost_test_utils import select_engine

    contract = importlib.import_module(f"cudnn.sdpa.fwd.kernels.{_ARCH}.{body}.contract")
    geom_cls = getattr(contract, "Geometry", None)
    if geom_cls is not None:
        geom = geom_cls(d_flavor=64, cga=1) if d_qk == 64 else geom_cls()
        name = geom.implementation
    else:
        geom = None
        name = contract.NAME

    def select(graph, *_, **__):
        try:
            select_engine(graph, name, split_kv=1)
            return
        except AssertionError:
            pass
        knobs = geom.canonical_knobs(SdpaFwdKnobs(split_kv=1)).to_public() if geom is not None else {cudnn.knob_type.SPLIT_KV: 1}
        graph.create_execution_plan(family_for(graph).offered_ids()[name], knobs)
        graph.select_plan(graph.get_execution_plan_count() - 1)

    return select


@pytest.mark.L0
@pytest.mark.parametrize("api,body,d_qk,d_v", [pytest.param(*row, id=_body_id(row[1], row[2])) for row in _BODIES.get(_ARCH, [])])
def test_e4m3_peaked_row_keeps_tail_mass(api, body, d_qk, d_v):
    if api == "fp8":
        import test_sdpa_fwd_fp8_sm100 as harness

        # Eight query rows fit every body, the eight-column swap-AB decode tile included.
        q, k, v = _peaked(8, d_qk, d_v)
        with patch.object(harness, "_select_engine", _pin(body, d_qk)):
            out = harness._run(1, 1, 1, 8, _S_KV, "e4m3", torch.bfloat16, scale=_ANCHOR_LOGIT, sdpa_kwargs={}, qkv_float=(q, k, v), d_qk=d_qk, d_v=d_v)[0]
    else:
        import test_sdpa_fwd_mxfp8_sm100 as harness

        q, k, v = _peaked(_S_KV, d_qk, d_v)
        out = harness._run(
            1, 1, 1, _S_KV, "e4m3", torch.bfloat16, scale=_ANCHOR_LOGIT, sdpa_kwargs={}, qkv_float=(q, k, v), d_qk=d_qk, d_v=d_v, pick=_pin(body, d_qk)
        ).output
    tail = (_S_KV - 2) / (2 * math.exp(_ANCHOR_LOGIT) + _S_KV - 2)
    out = out.float()
    assert (out[..., 1] - tail).abs().max().item() <= 0.05, f"tail mass {out[..., 1].mean().item():.4f}, exact {tail:.4f}"
    assert (out[..., 0] - (1 - tail)).abs().max().item() <= 0.05


@pytest.mark.L0
@requires_pre_rubin_blackwell
@pytest.mark.parametrize(
    "body,d_qk,d_v",
    [pytest.param(b, dqk, dv, id=_body_id(b, dqk)) for api, b, dqk, dv in _BODIES["sm100"] if api == "mxfp8"],
)
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "top_left_causal"])
@pytest.mark.parametrize("sub_ratio", _STEPPED_SUB_RATIOS)
def test_mxfp8_peaked_row_stepped_max_does_not_saturate(body, d_qk, d_v, causal, sub_ratio):
    """Tiles whose row max rises by 0.90..3.61 bits (shifts k in {1, 2, 3, 4}) skip O rescaling
    without saturating E4M3 P, across both output halves (including D512 columns 256..511).
    """
    import test_sdpa_fwd_mxfp8_sm100 as harness

    s = 2048
    hi = d_v // 2  # Second half of V/O (columns 256..511 on D512 slice 1)
    q = torch.zeros(1, 1, s, d_qk, device="cuda")
    k = torch.zeros(1, 1, s, d_qk, device="cuda")
    v = torch.zeros(1, 1, s, d_v, device="cuda")
    q[..., 0] = 1.0
    # Default tail rows: slice 0 col 2 = 1.0, second-half slice col hi + 1 = 0.5
    v[..., 2] = 1.0
    v[..., hi + 1] = 0.5
    # Tile 0 sub-peak anchor (key 0): slice 0 col 0 = 1.0, second-half slice col hi + 2 = 0.5
    k[:, :, 0, 0] = sub_ratio
    v[:, :, 0, :] = 0.0
    v[:, :, 0, 0] = 1.0
    v[:, :, 0, hi + 2] = 0.5
    # Tile 1 peak anchor (key 128): slice 0 col 1 = 1.0, second-half slice col hi = 1.0
    k[:, :, 128, 0] = 1.0
    v[:, :, 128, :] = 0.0
    v[:, :, 128, 1] = 1.0
    v[:, :, 128, hi] = 1.0

    sdpa_kwargs = {"use_causal_mask": True} if causal else {}
    res = harness._run(
        1,
        1,
        1,
        s,
        "e4m3",
        torch.bfloat16,
        scale=_ANCHOR_LOGIT,
        sdpa_kwargs=sdpa_kwargs,
        qkv_float=(q, k, v),
        d_qk=d_qk,
        d_v=d_v,
        return_lse=True,
        pick=_pin(body, d_qk),
    )
    # Rows >= 256 in top-left causal see both anchor keys (0 and 128) plus (row - 1) tail keys.
    out = res.output.float()[0, 0, -128:]
    lse = res.stats.float()[0, 0, -128:].reshape(-1)
    row_idx = torch.arange(s - 128, s, device="cuda", dtype=torch.float64)
    n_tail = (row_idx - 1.0) if causal else torch.full_like(row_idx, float(s - 2))
    w0 = math.exp(sub_ratio * _ANCHOR_LOGIT)
    w1 = math.exp(_ANCHOR_LOGIT)
    denom = w0 + w1 + n_tail
    ref_c0 = (w0 / denom).float()
    ref_c1 = (w1 / denom).float()
    ref_c2 = (n_tail / denom).float()
    ref_lse = torch.log(denom).float()

    # First V/O slice (columns 0..2)
    assert (out[:, 0] - ref_c0).abs().max().item() <= 0.03, f"sub-peak mass {out[:, 0].mean().item():.4f} vs {ref_c0.mean().item():.4f}"
    assert (out[:, 1] - ref_c1).abs().max().item() <= 0.03, f"peak mass {out[:, 1].mean().item():.4f} vs {ref_c1.mean().item():.4f} (E4M3 saturated?)"
    assert (out[:, 2] - ref_c2).abs().max().item() <= 0.03, f"tail mass {out[:, 2].mean().item():.4f} vs {ref_c2.mean().item():.4f}"
    # Independent second V/O slice (columns hi..hi+2; columns 256..258 on D512 slice 1)
    assert (out[:, hi] - ref_c1).abs().max().item() <= 0.03, f"slice-1 peak {out[:, hi].mean().item():.4f} vs {ref_c1.mean().item():.4f}"
    assert (out[:, hi + 1] - 0.5 * ref_c2).abs().max().item() <= 0.03, f"slice-1 tail {out[:, hi + 1].mean().item():.4f} vs {(0.5 * ref_c2).mean().item():.4f}"
    assert (
        out[:, hi + 2] - 0.5 * ref_c0
    ).abs().max().item() <= 0.03, f"slice-1 sub-peak {out[:, hi + 2].mean().item():.4f} vs {(0.5 * ref_c0).mean().item():.4f}"
    assert (lse - ref_lse).abs().max().item() <= 2e-2, f"LSE max err {(lse - ref_lse).abs().max().item():.4e}"


@pytest.mark.L0
@requires_pre_rubin_blackwell
@pytest.mark.parametrize(
    "body,d_qk,d_v",
    [pytest.param(b, dqk, dv, id=_body_id(b, dqk)) for api, b, dqk, dv in _BODIES["sm100"] if api == "mxfp8"],
)
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "top_left_causal"])
def test_mxfp8_peaked_row_stepped_max_repeatability(body, d_qk, d_v, causal):
    """L0 raw-byte repeatability across fresh buffers and concurrent GPU work when a row walks
    consecutive dynamic UE8M0 SF_P shifts k = 0, 1, 2, 3, 4 across tiles 0..4 without O rescaling.
    """
    import cudnn
    from mxfp8_test_reference import _quantize

    b_sz, h_q, h_kv, s = 2, 2, 1, 1024
    hi = d_v // 2
    gen = torch.Generator(device="cpu").manual_seed(20263165 + d_qk * 17 + int(causal))
    qf = (torch.randn(b_sz, h_q, s, d_qk, generator=gen) * 0.35).cuda()
    kf = (torch.randn(b_sz, h_kv, s, d_qk, generator=gen) * 0.35).cuda()
    vf = (torch.randn(b_sz, h_kv, s, d_v, generator=gen) * 0.35).cuda()

    # Batch 0 walks all 4 intermediate/max dynamic UE8M0 shifts (k = 1, 2, 3, 4) across tiles 1..4
    # above tile 0's running max (0.75 * 10 = 7.5 nats), with independent signals in both V halves.
    ladder = (0.75, 0.8125, 0.875, 0.9375, 1.0)
    qf[0] = 0.0
    qf[0, :, :, 0] = 1.0
    kf[0] = 0.0
    vf[0] = 0.0
    vf[0, :, :, 5] = 1.0
    vf[0, :, :, hi + 5] = 0.5
    for idx, ratio in enumerate(ladder):
        key = idx * 128
        kf[0, 0, key, 0] = ratio
        vf[0, 0, key, :] = 0.0
        vf[0, 0, key, idx] = 1.0
        vf[0, 0, key, hi + idx] = 0.5 if (idx % 2) else 1.0

    q8, sfq, _, (sqp, dsc) = _quantize(qf, b_sz, h_q, s, d_qk, torch.float8_e4m3fn, columnwise=False)
    k8, sfk, _, (skp, _) = _quantize(kf, b_sz, h_kv, s, d_qk, torch.float8_e4m3fn, columnwise=False)
    v8, sfv, _, (ssc, dvp) = _quantize(vf, b_sz, h_kv, s, d_v, torch.float8_e4m3fn, columnwise=True)

    def _bshd(x8):
        return x8.permute(0, 2, 1, 3).contiguous().transpose(1, 2)

    qb, kb, vb = _bshd(q8), _bshd(k8), _bshd(v8)
    sfq_g = sfq.view(torch.uint8).reshape(b_sz, h_q, sqp, dsc)
    sfk_g = sfk.view(torch.uint8).reshape(b_sz, h_kv, skp, dsc)
    sfv_g = sfv.view(torch.uint8).reshape(b_sz, h_kv, ssc, dvp)

    o_proto = torch.empty(b_sz, s, h_q, d_v, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    lse_proto = make_dense_stats(b_sz, h_q, s, "contiguous")

    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    qt = g.tensor_like(qb)
    kt = g.tensor_like(kb)
    vt = g.tensor_like(vb)

    def _sf(dims):
        return g.tensor(
            dim=list(dims),
            stride=[dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1],
            data_type=cudnn.data_type.FP8_E8M0,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )

    dq = _sf((b_sz, h_q, sqp, dsc))
    dk = _sf((b_sz, h_kv, skp, dsc))
    dv = _sf((b_sz, h_kv, ssc, dvp))
    sdpa_kw = {"use_causal_mask": True} if causal else {}
    ot, st, amax_t = g.sdpa_mxfp8(q=qt, k=kt, v=vt, descale_q=dq, descale_k=dk, descale_v=dv, attn_scale=_ANCHOR_LOGIT, generate_stats=True, **sdpa_kw)
    ot.set_output(True).set_dim(list(o_proto.shape)).set_stride(list(o_proto.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim([b_sz, h_q, s, 1]).set_stride(list(lse_proto.stride())).set_data_type(cudnn.data_type.FLOAT)
    amax_t.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _pin(body, d_qk)(g)
    g.check_support()
    g.build_plans()
    ws_bytes = g.get_workspace_size()

    def _run_once():
        ob = torch.full((b_sz, s, h_q, d_v), 60000.0, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        lse_b = make_dense_stats(b_sz, h_q, s, "contiguous")
        lse_b.fill_(12345.0)
        amax_b = torch.full((1, 1, 1, 1), -1.0, device="cuda", dtype=torch.float32)
        ws = torch.full((max(1, ws_bytes),), 0xA5, device="cuda", dtype=torch.uint8)
        g.execute({qt: qb, kt: kb, vt: vb, dq: sfq_g, dk: sfk_g, dv: sfv_g, ot: ob, st: lse_b, amax_t: amax_b}, ws)
        return {"o": ob, "lse": lse_b, "amax": amax_b}

    snap = assert_replays(_run_once, repeats=4)

    # Also verify batch 0's 5-step ladder rows against closed-form FP64 probabilities across both slices.
    out0 = snap["o"].float()[0, 0, -128:]
    lse0 = snap["lse"].float()[0, 0, -128:, 0]
    row_idx = torch.arange(s - 128, s, device="cuda", dtype=torch.float64)
    n_tail = (row_idx - 4.0) if causal else torch.full_like(row_idx, float(s - len(ladder)))
    weights = [math.exp(r * _ANCHOR_LOGIT) for r in ladder]
    denom = sum(weights) + n_tail
    for idx, w in enumerate(weights):
        ref_p = (w / denom).float()
        hi_scale = 0.5 if (idx % 2) else 1.0
        assert (out0[:, idx] - ref_p).abs().max().item() <= 0.03
        assert (out0[:, hi + idx] - hi_scale * ref_p).abs().max().item() <= 0.03
    ref_tail = (n_tail / denom).float()
    assert (out0[:, 5] - ref_tail).abs().max().item() <= 0.03
    assert (out0[:, hi + 5] - 0.5 * ref_tail).abs().max().item() <= 0.03
    assert (lse0 - torch.log(denom).float()).abs().max().item() <= 2e-2
