# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``sdpa_bwd_sm107_d256_f16_4x1`` THD with independent physical origins (padded THD: ``cu_seqlens_padded``, gaps poisoned).

Every port sits at its own physical origin and the gaps hold NaN / large values, so a read or write at the length prefixes
fails. The payloads, poisoning and checks are the SM100 D256 suite's (``test_sdpa_bwd_thd_d256_sm100``); the FP64
per-sequence reference is ``test_sdpa_bwd_thd_sm107``'s.
"""

import pytest
import torch

import cudnn
import test_sdpa_bwd_thd_d256_sm100 as origins
from frost_test_utils import requires_dsl, requires_rubin
from test_sdpa_bwd_thd_sm107 import _ENGINE, _thd_case

pytestmark = [pytest.mark.L0, requires_dsl]


@requires_rubin
@pytest.mark.parametrize("dt,token_major", [(torch.bfloat16, True), (torch.float16, False)], ids=["bf16-token-stats", "fp16-head-stats"])
@pytest.mark.parametrize("hq,hkv", [(2, 2), (8, 2)], ids=["mha", "gqa"])
@pytest.mark.parametrize(
    "causal,bottom_right,window_left",
    [(False, False, None), (True, False, None), (True, True, None), (True, True, 129)],
    ids=["unmasked", "top-left", "bottom-right", "window"],
)
def test_graph_independent_origins(dt, token_major, hq, hkv, causal, bottom_right, window_left):
    """Every port at its own physical origin with poisoned gaps: a read or write at the length prefixes instead fails."""

    p = origins.make_payload(
        dt, token_major, (257, 93, 128), (383, 129, 267), 0, False, hq=hq, hkv=hkv, causal=causal, bottom_right=bottom_right, window_left=window_left
    )
    g, execute = origins.make_graph(p, token_major, engine=_ENGINE)
    p["ws"] = torch.empty(g.get_workspace_size(), dtype=torch.uint8, device="cuda")
    p["snapshots"] = origins.snapshots(p)
    origins.poison(p)
    execute(p)
    torch.cuda.synchronize()
    origins.check(p)


@requires_rubin
@pytest.mark.parametrize("dt,token_major", [(torch.bfloat16, True), (torch.float16, False)], ids=["bf16-token-stats", "fp16-head-stats"])
@pytest.mark.parametrize("surface", ["standalone", "graph"])
def test_origins_rebind_and_replay(monkeypatch, cudnn_handle, dt, token_major, surface):
    """New origins on a prepared plan take effect without a recompile, across reused head-chunk scratch."""
    from cudnn.sdpa.bwd.kernels.sm107.d256_f16_4x1.host import SdpaBwdDslSm107D256FourByOne

    saved_stream = cudnn.get_stream(cudnn_handle)
    try:
        origins.check_origins_rebind_and_replay(
            monkeypatch, dt, token_major, surface, cudnn_handle=cudnn_handle, api_type=SdpaBwdDslSm107D256FourByOne, engine=_ENGINE
        )
    finally:
        cudnn.set_stream(cudnn_handle, saved_stream)


@requires_rubin
@pytest.mark.parametrize("dt,token_major", [(torch.bfloat16, True), (torch.float16, False)], ids=["bf16-token-stats", "fp16-head-stats"])
@pytest.mark.parametrize("hq,hkv", [(2, 2), (8, 2)], ids=["mha", "gqa"])
def test_graph_origins_change_addresses_only(monkeypatch, dt, token_major, hq, hkv):
    """The same sequences at other physical origins give the same gradient bytes, and a neighbour's changed dO leaves them
    untouched: the origins move addresses, never the arithmetic or the work split."""

    real_case = _thd_case
    monkeypatch.setattr(origins.checks, "_thd_case", lambda *a, seed=None, **kw: real_case(*a, seed=19, **kw))
    lq, lk = (257, 93, 128), (383, 129, 267)

    def run(phase, scale_neighbour):
        p = origins.make_payload(dt, token_major, lq, lk, phase, False, hq=hq, hkv=hkv)
        if scale_neighbour:
            start, n = p["starts"]["do"][1], lq[1]
            p["data"]["do"][0, start : start + n] *= 2
        g, execute = origins.make_graph(p, token_major, engine=_ENGINE)
        p["ws"] = torch.empty(g.get_workspace_size(), dtype=torch.uint8, device="cuda")
        origins.poison(p)
        execute(p)
        torch.cuda.synchronize()
        lens = {"dq": lq, "dk": lk, "dv": lk}
        return {port: [p["data"][port][0, s : s + n].clone() for s, n in zip(p["starts"][port], lens[port])] for port in lens}

    base, moved, neighbour = run(0, False), run(1, False), run(1, True)
    for port in base:
        for i, want in enumerate(base[port]):
            assert torch.equal(moved[port][i].view(torch.int16), want.view(torch.int16)), f"{port}[{i}] changed with its origin"
            if i != 1:
                assert torch.equal(neighbour[port][i].view(torch.int16), want.view(torch.int16)), f"{port}[{i}] changed with its neighbour"
        assert not torch.equal(neighbour[port][1], base[port][1]), f"{port}[1] ignored its own dO"
