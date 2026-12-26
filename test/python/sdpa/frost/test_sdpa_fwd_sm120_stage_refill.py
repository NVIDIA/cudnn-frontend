# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise SM120 general forward K/V stage reuse under warm and poisoned launches."""

import math

import pytest
import torch

from frost_test_utils import requires_blackwell_geforce, requires_dsl
from warm_stress import StressCase, assert_warm_stress

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group("gpu_exclusive"), requires_blackwell_geforce, requires_dsl]


@pytest.mark.parametrize("kind", ["half", "fp8", "mxfp8"])
def test_sm120_general_stage_refill(kind):
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120

    b, h, sq, sk, d = 8, 8, 256, 512, 128
    qf = torch.zeros((b, sq, h, d), device="cuda")
    kf = torch.zeros((b, sk, h, d), device="cuda")
    vf = torch.empty_like(kf)
    qf[..., 0] = 1
    signs = torch.where(torch.arange(d, device="cuda") % 2 == 0, 1.0, -1.0)
    values = (1, 2, 3, 11)
    for tile, value in enumerate(values):
        rows = slice(tile * 128, (tile + 1) * 128)
        kf[:, rows, :, 0] = tile
        vf[:, rows] = value * signs

    bindings = {}
    if kind == "mxfp8":
        from test_sdpa_fwd_mxfp8_sm120 import _bshd, _quantize

        operands = [
            _quantize(x.transpose(1, 2).contiguous(), torch.float8_e4m3fn, columnwise=columnwise) for x, columnwise in ((qf, False), (kf, False), (vf, True))
        ]
        q, k, v = (_bshd(op.data) for op in operands)
        bindings = dict(sf_q=operands[0].sf, sf_k=operands[1].sf, sf_v=operands[2].sf)
        for op, original in zip(operands, (qf, kf, vf)):
            torch.testing.assert_close(op.dequant, original.transpose(1, 2), atol=0, rtol=0)
    else:
        dtype = torch.float16 if kind == "half" else torch.float8_e4m3fn
        q, k, v = (x.to(dtype).transpose(1, 2) for x in (qf, kf, vf))
        if kind == "fp8":
            one = torch.ones(1, device="cuda")
            bindings = dict(descale_q=one, descale_k=one, descale_v=one)

    out_storage = torch.empty((b, sq, h, d), device="cuda", dtype=torch.float16)
    out = out_storage.transpose(1, 2)
    kwargs = dict(pertensor_fp8=kind == "fp8")
    if kind != "half":
        kwargs["has_amax_o"] = False
    api = SdpaFwdDslSm120(
        sample_q=q, sample_k=k, sample_v=v, sample_o=out, tile_m=128, tile_n=128, pack_gqa=False, split_kv=1, scale_softmax=math.log(2), **kwargs
    )
    assert api.check_support()
    api.compile()
    assert api._k_mod.TEMPLATE_NAME == "prefill_" + kind.replace("half", "f16")
    workspace = torch.empty(max(api.scratch_workspace_bytes(), 1), device="cuda", dtype=torch.uint8)

    def launch():
        api.execute(q, k, v, out, workspace=workspace, **bindings)

    # Each tile has a constant logit of tile * log(2), so its weight is 2**tile.
    mean = sum((2**tile) * value for tile, value in enumerate(values)) / sum(2**tile for tile in range(len(values)))
    expected = torch.empty_like(out_storage)
    expected.copy_(mean * signs)
    launch()
    torch.testing.assert_close(out_storage, expected, atol=0, rtol=0)
    assert_warm_stress(
        StressCase(
            f"SM120 {kind} general TMA K/V refill",
            launch,
            {"out": out_storage},
            thread_blocks=b * h * (sq // 128),
            refills_per_launch=sk // 128 - 1,
            reference={"out": expected},
        )
    )
