# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 short dense queries use a smaller CTA without overriding knobs."""

import pytest
import torch

from cudnn.api_base import TensorDesc
from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80
from cudnn.sdpa.fwd.config_sm80 import TemplateParams, validate_params

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


@pytest.mark.parametrize(
    "sq,d,dv,thd,tile_m,expected",
    [
        (1, 128, 128, False, None, (64, 4)),
        (8, 128, 128, False, None, (64, 4)),
        (64, 128, 128, False, None, (64, 4)),
        (65, 128, 128, False, None, (64, 4)),
        (96, 128, 128, False, None, (64, 4)),
        (128, 128, 128, False, None, (64, 4)),
        (129, 128, 128, False, None, (128, 8)),
        (8, 128, 128, False, 128, (128, 8)),
        (129, 128, 128, False, 64, (64, 4)),
        (8, 96, 80, False, None, (128, 8)),
        (8, 96, 80, False, 64, (64, 4)),
        (8, 64, 64, False, None, (128, 4)),
        (1, 192, 128, False, None, (64, 4)),
        (8, 192, 128, False, None, (64, 4)),
        (64, 192, 128, False, None, (64, 4)),
        (65, 192, 128, False, None, (128, 8)),
        (8, 192, 128, False, 128, (128, 8)),
        (129, 192, 128, False, 64, (64, 4)),
        (8, 136, 128, False, None, (128, 8)),
        (8, 136, 128, False, 64, (64, 4)),
        (8, 192, 128, True, None, (128, 8)),
        (8, 192, 128, True, 64, (64, 4)),
        (1, 256, 256, False, None, (64, 4)),
        (8, 256, 256, False, None, (64, 4)),
        (64, 256, 256, False, None, (64, 4)),
        (65, 256, 256, False, None, (64, 4)),
        (96, 256, 256, False, None, (64, 4)),
        (128, 256, 256, False, None, (64, 4)),
        (129, 256, 256, False, None, (128, 8)),
        (8, 256, 256, False, 128, (128, 8)),
        (129, 256, 256, False, 64, (64, 4)),
        (8, 248, 200, False, None, (128, 8)),
        (8, 248, 200, False, 64, (64, 4)),
        (8, 256, 256, True, None, (128, 8)),
        (8, 256, 256, True, 64, (64, 4)),
        (8, 128, 128, True, None, (128, 8)),
        (8, 128, 128, True, 64, (64, 4)),
    ],
)
def test_declared_geometry_and_explicit_tile(sq, d, dv, thd, tile_m, expected, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    descs = {}
    for role, h, s, width in (("q", 8, sq, d), ("k", 2, 257, d), ("v", 2, 257, dv), ("o", 8, sq, dv)):
        descs[role] = TensorDesc(
            dtype=torch.bfloat16,
            shape=(2, h, s, width),
            stride=(s * h * width, width, h * width, 1),
            stride_order=(3, 1, 2, 0),
            device=torch.device("cuda:0"),
            name=role,
        )
    api = SdpaFwdDslSm80(
        **{"sample_" + role: desc for role, desc in descs.items()},
        tile_m=tile_m,
        thd=thd,
        seq_kv_lens_present=thd,
        max_total_seq_len_q=2 * sq if thd else None,
        max_total_seq_len_kv=514 if thd else None,
    )
    assert api.check_support()
    assert (api.kernel_tile_m, api.kernel_num_warps) == expected
    assert api.kernel_tile_n == (32 if d == dv == 256 and not thd and sq <= 128 and expected[0] == 64 else 64)
    validate_params(
        TemplateParams(
            d_qk=api.flavor_d_qk,
            d_v=api.flavor_d_v,
            tile_m=api.kernel_tile_m,
            num_warps=api.kernel_num_warps,
            tile_n=api.kernel_tile_n,
        )
    )


@pytest.mark.parametrize("dims", [(64, 64), (128, 128), (192, 128), (256, 256)])
@pytest.mark.parametrize("tile_m,warps", [(64, 4), (128, 8)])
def test_32_key_tile_serves_small_head_envelopes(dims, tile_m, warps):
    validate_params(TemplateParams(d_qk=dims[0], d_v=dims[1], tile_m=tile_m, num_warps=warps, tile_n=32))


@pytest.mark.parametrize("dims", [(512, 512), (576, 512)])
def test_wide_heads_take_16_or_32_key_tiles_only(dims):
    validate_params(TemplateParams(d_qk=dims[0], d_v=dims[1], tile_m=32, num_warps=4, tile_n=32))
    with pytest.raises(ValueError, match="tile_n must be one of"):
        validate_params(TemplateParams(d_qk=dims[0], d_v=dims[1], tile_m=32, num_warps=4, tile_n=64))


@pytest.mark.parametrize(
    "cc,sq,group,pack_gqa,window,expected",
    [
        ((8, 0), 1, 8, True, None, (32, 2)),
        ((8, 0), 4, 8, True, None, (32, 2)),
        ((8, 0), 4, 16, True, None, (64, 4)),
        ((8, 0), 8, 16, True, None, (128, 4)),
        ((8, 0), 4, 8, False, None, (128, 4)),
        ((8, 0), 4, 8, True, 127, (128, 4)),
        ((8, 6), 4, 8, True, None, (128, 4)),
    ],
)
def test_a100_packed_d64_decode_tile_holds_the_packed_rows(cc, sq, group, pack_gqa, window, expected, monkeypatch):
    """A100 paged d64 PackGQA decode runs the smallest 32 / 64-row tile that holds S_q x group; other parts, unpacked or windowed
    graphs, and more rows keep the flavor tile."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cc)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    b, hk, d, page, pages = 2, 2, 64, 16, 8
    h = hk * group
    dev = torch.device("cuda:0")

    def desc(name, shape, stride):
        order = tuple(sorted(range(len(shape)), key=lambda i: stride[i]))
        return TensorDesc(dtype=torch.bfloat16, shape=shape, stride=stride, stride_order=order, device=dev, name=name)

    q = desc("q", (b, h, sq, d), (sq * h * d, d, h * d, 1))
    o = desc("o", (b, h, sq, d), (sq * h * d, d, h * d, 1))
    # page pools in NHD storage, viewed (pages, H_kv, page, D)
    k = desc("k", (b * pages, hk, page, d), (page * hk * d, d, hk * d, 1))
    v = desc("v", (b * pages, hk, page, d), (page * hk * d, d, hk * d, 1))
    api = SdpaFwdDslSm80(
        q,
        k,
        v,
        o,
        pack_gqa=pack_gqa,
        is_causal=sq > 1,
        causal_bottom_right=sq > 1,
        window_size_left=window,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        paged_page_size=page,
        paged_max_seq_len_kv=page * pages,
        paged_table_stride=(pages, 1),
        paged_table_v_stride=(pages, 1),
    )
    assert api.check_support()
    assert (api.kernel_tile_m, api.kernel_num_warps) == expected
