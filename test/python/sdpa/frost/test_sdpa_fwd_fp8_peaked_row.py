# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""E4M3 forward bodies keep the small-probability tail of a long peaked row.

Each row has two keys at logit +10 over a flat tail of zero logits; V marks the anchors in column 0
and the tail in column 1, so the exact O[..., 1] is the tail's probability mass. Every tail P is
e^-10 of the row max, which an E4M3 cast with too small a bias rounds to zero.
"""

import importlib
import math
from unittest.mock import patch

import pytest
import torch

from frost_test_utils import _SM, requires_blackwell, requires_dsl

pytestmark = [requires_blackwell, requires_dsl]

_ARCH = "sm107" if _SM == 107 else "sm100"
_S_KV = 16384
_ANCHOR_LOGIT = 10.0
# Per-tensor FP8 and MXFP8 forward bodies with an E4M3 P cast, by arch line. d512_mxfp8_retained_p serves
# one 128-key window only, so no long row reaches it.
_BODIES = {
    "sm100": [
        ("fp8", "d128_fp8_multi_q", 128, 128),
        ("fp8", "d128_fp8_dual_kv", 128, 128),
        ("fp8", "d128_fp8_swap_ab", 128, 128),
        ("fp8", "d192_fp8_multi_q", 192, 128),
        ("fp8", "d256_fp8_single_q", 256, 256),
        ("fp8", "d512_fp8_role_split", 512, 512),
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


def _pin(body):
    """A graph selector that builds exactly this body's unsplit plan (a KV split hides the loss in its anchor-free splits)."""
    import cudnn
    from cudnn.engines.manifest import family_for
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from frost_test_utils import select_engine

    contract = importlib.import_module(f"cudnn.sdpa.fwd.kernels.{_ARCH}.{body}.contract")
    geometry = getattr(contract, "Geometry", None)
    name = geometry().implementation if geometry is not None else contract.NAME

    def select(graph, *_, **__):
        try:
            select_engine(graph, name, split_kv=1)
            return
        except AssertionError:
            pass
        knobs = geometry().canonical_knobs(SdpaFwdKnobs(split_kv=1)).to_public() if geometry is not None else {cudnn.knob_type.SPLIT_KV: 1}
        graph.create_execution_plan(family_for(graph).offered_ids()[name], knobs)
        graph.select_plan(graph.get_execution_plan_count() - 1)

    return select


@pytest.mark.L0
@pytest.mark.parametrize("api,body,d_qk,d_v", [pytest.param(*row, id=row[1]) for row in _BODIES.get(_ARCH, [])])
def test_e4m3_peaked_row_keeps_tail_mass(api, body, d_qk, d_v):
    if api == "fp8":
        import test_sdpa_fwd_fp8_sm100 as harness

        # Eight query rows fit every body, the eight-column swap-AB decode tile included.
        q, k, v = _peaked(8, d_qk, d_v)
        with patch.object(harness, "_select_engine", _pin(body)):
            out = harness._run(1, 1, 1, 8, _S_KV, "e4m3", torch.bfloat16, scale=_ANCHOR_LOGIT, sdpa_kwargs={}, qkv_float=(q, k, v), d_qk=d_qk, d_v=d_v)[0]
    else:
        import test_sdpa_fwd_mxfp8_sm100 as harness

        q, k, v = _peaked(_S_KV, d_qk, d_v)
        with patch.object(harness, "_select_engine", _pin(body)):
            out = harness._run(1, 1, 1, _S_KV, "e4m3", torch.bfloat16, scale=_ANCHOR_LOGIT, sdpa_kwargs={}, qkv_float=(q, k, v), d_qk=d_qk, d_v=d_v).output
    tail = (_S_KV - 2) / (2 * math.exp(_ANCHOR_LOGIT) + _S_KV - 2)
    out = out.float()
    assert (out[..., 1] - tail).abs().max().item() <= 0.05, f"tail mass {out[..., 1].mean().item():.4f}, exact {tail:.4f}"
    assert (out[..., 0] - (1 - tail)).abs().max().item() <= 0.05


@pytest.mark.L0
@pytest.mark.parametrize(
    "body,d_qk,d_v",
    [pytest.param(b, dqk, dv, id=b) for api, b, dqk, dv in _BODIES.get(_ARCH, []) if api == "mxfp8"],
)
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "top_left_causal"])
def test_mxfp8_peaked_row_stepped_max_does_not_saturate(body, d_qk, d_v, causal):
    """A tile whose row max rises by <= 4 bits (2.5 nats: +7.5 -> +10.0) skips O rescaling without saturating E4M3 P.

    Tile 0 holds a sub-peak key at logit +7.5 (V col 0 = 1), tile 1 holds the peak key at logit +10.0
    (V col 1 = 1, +3.61 bits above tile 0: inside the 4-bit lazy-rescale window, where an unscaled 2^8
    E4M3 P cast would saturate 2^11.61 = 3130 down to 448), and the remaining keys sit at logit 0.0
    (V col 2 = 1). Dynamic UE8M0 SF_P shifts tile 1's P cast into range while keeping O, tail mass, and
    Stats (LSE) accurate across both dense and top-left causal paths (incl. D256/D512 FUSED_CORR_SPLIT_P).
    """
    import test_sdpa_fwd_mxfp8_sm100 as harness

    s = 4096
    sub_ratio = 0.75  # 0.75 * 10.0 = +7.5 nats (+10.82 bits) vs peak +10.0 nats (+14.43 bits)
    q = torch.zeros(1, 1, s, d_qk, device="cuda")
    k = torch.zeros(1, 1, s, d_qk, device="cuda")
    v = torch.zeros(1, 1, s, d_v, device="cuda")
    q[..., 0] = 1.0
    v[..., 2] = 1.0
    k[:, :, 0, 0] = sub_ratio
    v[:, :, 0, :] = 0.0
    v[:, :, 0, 0] = 1.0
    k[:, :, 128, 0] = 1.0
    v[:, :, 128, :] = 0.0
    v[:, :, 128, 1] = 1.0

    sdpa_kwargs = {"use_causal_mask": True} if causal else {}
    with patch.object(harness, "_select_engine", _pin(body)):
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
        )
    # Rows >= 256 in top-left causal see both anchor keys (0 and 128) plus (row - 1) tail keys.
    out = res.output.float()[0, 0, -128:]
    lse = res.stats.float()[0, 0, -128:]
    row_idx = torch.arange(s - 128, s, device="cuda", dtype=torch.float64)
    n_tail = (row_idx - 1.0) if causal else torch.full_like(row_idx, float(s - 2))
    w0 = math.exp(sub_ratio * _ANCHOR_LOGIT)
    w1 = math.exp(_ANCHOR_LOGIT)
    denom = w0 + w1 + n_tail
    ref_c0 = (w0 / denom).float()
    ref_c1 = (w1 / denom).float()
    ref_c2 = (n_tail / denom).float()
    ref_lse = torch.log(denom).float()

    assert (out[:, 0] - ref_c0).abs().max().item() <= 0.03, f"sub-peak mass {out[:, 0].mean().item():.4f} vs {ref_c0.mean().item():.4f}"
    assert (out[:, 1] - ref_c1).abs().max().item() <= 0.03, f"peak mass {out[:, 1].mean().item():.4f} vs {ref_c1.mean().item():.4f} (E4M3 saturated?)"
    assert (out[:, 2] - ref_c2).abs().max().item() <= 0.03, f"tail mass {out[:, 2].mean().item():.4f} vs {ref_c2.mean().item():.4f}"
    assert (lse - ref_lse).abs().max().item() <= 2e-2, f"LSE max err {(lse - ref_lse).abs().max().item():.4e}"
