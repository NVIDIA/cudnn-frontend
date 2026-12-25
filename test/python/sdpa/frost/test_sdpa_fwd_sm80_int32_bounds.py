# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 forward declines graphs whose per-CTA row and key bounds would wrap the kernels' Int32 arithmetic."""

import itertools

import pytest

from cudnn.sdpa.fwd.config_sm80 import int32_bounds_overflow
from cudnn.sdpa.native_sm80 import SM80_ROW_PARTS
from frost_test_utils import _SM, requires_dsl

_I32_MIN, _I32_MAX = -(2**31), 2**31 - 1


def _kernel_terms(s_q, s_kv, g, tile_m, tile_n, *, causal, swa, bottom_right, band_right, window):
    """Every Int32 intermediate the SM80 forward kernels form at the first and last query tiles, over the extreme per-batch lengths."""
    q_row_base = (-(-s_q * g // tile_m) - 1) * tile_m
    q_last = (q_row_base + tile_m - 1) // g
    terms = [q_row_base + tile_m - 1, s_q * g, s_q * g + tile_m - 1, s_kv + tile_n - 1]
    for br_base in (s_kv, -s_q) if bottom_right else (0,):
        if causal:
            terms += [br_base + band_right, q_last + 1 + br_base + band_right + tile_n - 1]
        if swa:
            terms += [br_base - window, q_last + br_base + 1 - window + tile_n - 1]
    return terms


def _declines(s_q, s_kv, g, tile_m, tile_n, *, causal, swa, bottom_right, band_right, window):
    return (
        int32_bounds_overflow(s_q, s_kv, g, tile_m, tile_n, masked=causal or swa, bottom_right=bottom_right, band_right=band_right, window=window) is not None
    )


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_admitted_graphs_keep_every_kernel_bound_in_int32():
    near_max = (_I32_MAX - 200, _I32_MAX - 191, _I32_MAX - 190, _I32_MAX - 64, _I32_MAX - 63, _I32_MAX - 47, _I32_MAX)
    grid = itertools.product(
        (1, 65, 128, 129, 2**20, 2**28 - 16, 2**28 - 15, 2**28 - 1, 2**28, 2**28 + 1, 2**30, _I32_MAX),
        (1, 4096, 2**30, *near_max),
        (1, 8),
        ((128, 64), (64, 32), (32, 16), (128, 128)),
        ((False, False, False), (True, False, False), (True, False, True), (False, True, False), (False, True, True), (True, True, True)),
        (0, 1000),
        (0, 255, 2**30),
    )
    admitted = 0
    for s_q, s_kv, g, (tile_m, tile_n), (causal, swa, br), band, window in grid:
        kw = dict(causal=causal, swa=swa, bottom_right=br, band_right=band if causal else 0, window=window if swa else 0)
        if not _declines(s_q, s_kv, g, tile_m, tile_n, **kw):
            admitted += 1
            terms = _kernel_terms(s_q, s_kv, g, tile_m, tile_n, **kw)
            assert all(_I32_MIN <= t <= _I32_MAX for t in terms), (s_q, s_kv, g, tile_m, tile_n, kw)
    assert admitted > 0


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_bottom_right_causal_declines_exactly_where_its_bound_wraps():
    kw = dict(causal=True, swa=False, bottom_right=True, band_right=0, window=0)
    last_ok = next(s for s in range(_I32_MAX - 64, 0, -1) if not _declines(65, s, 1, 128, 64, **kw))
    assert max(_kernel_terms(65, last_ok, 1, 128, 64, **kw)) <= _I32_MAX
    assert max(_kernel_terms(65, last_ok + 1, 1, 128, 64, **kw)) > _I32_MAX
    assert _declines(65, _I32_MAX - 47, 1, 128, 64, **kw)
    assert not _declines(65, last_ok + 1, 1, 128, 64, **dict(kw, bottom_right=False))


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_packed_rows_decline_exactly_where_the_store_bound_wraps():
    kw = dict(causal=False, swa=False, bottom_right=False, band_right=0, window=0)
    last_ok = next(s for s in range(2**28, 0, -1) if not _declines(s, 1, 8, 128, 64, **kw))
    assert max(_kernel_terms(last_ok, 1, 8, 128, 64, **kw)) <= _I32_MAX
    assert max(_kernel_terms(last_ok + 1, 1, 8, 128, 64, **kw)) > _I32_MAX
    assert _declines(2**28, 1, 8, 128, 64, **kw)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in {10 * a + b for a, b in SM80_ROW_PARTS}, reason="requires the SM80 forward adapter's parts")
@pytest.mark.parametrize("bottom_right", [False, True])
def test_paged_live_kv_near_int32_declines_bottom_right_causal(bottom_right):
    import torch

    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80

    def desc(t, name):
        return TensorDesc(
            dtype=t.dtype,
            shape=tuple(t.shape),
            stride=tuple(t.stride()),
            stride_order=tuple(sorted(range(t.dim()), key=lambda i: t.stride(i))),
            device=t.device,
            name=name,
        )

    b, h, s_q, d, page = 1, 4, 65, 128, 64
    s_kv = _I32_MAX - 63
    npages = -(-s_kv // page)
    q = torch.empty(b, s_q, h, d, dtype=torch.float16, device="cuda").permute(0, 2, 1, 3)
    o = torch.empty_like(q)
    k = torch.empty(4, h, page, d, dtype=torch.float16, device="cuda")
    v = torch.empty_like(k)
    lse = torch.empty(b, h, s_q, dtype=torch.float32, device="cuda")
    api = SdpaFwdDslSm80(
        desc(q, "q"),
        desc(k, "k"),
        desc(v, "v"),
        desc(o, "o"),
        sample_lse=desc(lse, "lse"),
        is_causal=True,
        causal_bottom_right=bottom_right,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
        paged_page_size=page,
        paged_max_seq_len_kv=s_kv,
        paged_table_stride=(npages, 1),
        paged_table_v_stride=(npages, 1),
    )
    if bottom_right:
        with pytest.raises(NotImplementedError, match="Int32"):
            api.check_support()
    else:
        assert api.check_support()
