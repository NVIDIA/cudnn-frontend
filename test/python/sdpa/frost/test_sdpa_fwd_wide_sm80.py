# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wide SM80 forward retains dense, paged and independent-origin contracts."""

import pytest
import torch

from frost_test_utils import _SM, requires_dsl
from test_sdpa_fwd_origins_sm80 import test_independent_origins_rebind_replay as _origins
from test_sdpa_fwd_paged_sm80 import test_native_paged_adapter_rebind_replay as _paged
from test_sdpa_fwd_single_q_sm80 import test_dense_single_q_rebind_replay as _single_q
from test_sdpa_sm80_padding_nan import test_runtime_padding_nan_rebind_replay as _padding

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 80, reason="requires native SM80")]

_DIMS = [(512, 512), (576, 512), (288, 384), (520, 504)]
_POINTS = [
    (512, 512, 16, "HND", "NHD", "none"),
    (576, 512, 64, "NHD", "HND", "causal"),
    (288, 384, 128, "HND", "HND", "br_swa"),
    (520, 504, 16, "NHD", "NHD", "br_swa"),
]


@pytest.mark.parametrize("d,dv", _DIMS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_wide_dense_padding(d, dv, dtype, causal, cudnn_handle):
    _padding(d, dv, dtype, 33, 65, causal, cudnn_handle)


@pytest.mark.parametrize("d,dv", _DIMS[:2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["plain", "features", "o_only"])
def test_wide_single_q(d, dv, dtype, mode, cudnn_handle, monkeypatch):
    _single_q(d, dv, dtype, mode, cudnn_handle, monkeypatch)


@pytest.mark.parametrize("point", _POINTS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_wide_paged_rebind_replay(point, dtype, thd, graph_mode, cudnn_handle, monkeypatch):
    _paged(point, dtype, thd, graph_mode, cudnn_handle, monkeypatch, case_index=8 + _POINTS.index(point))


@pytest.mark.parametrize("d,dv", _DIMS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("token_major", [False, True])
def test_wide_thd_origins(d, dv, dtype, token_major, cudnn_handle, monkeypatch):
    _origins(d, dv, dtype, token_major, cudnn_handle, monkeypatch)


def _mla_decode(q, k, v, kl, split, cudnn_handle):
    import cudnn
    from cudnn.engines.manifest import family_for

    b, h, sq, _ = q.shape
    o = torch.full((b, h, sq, 512), float("nan"), device="cuda", dtype=q.dtype)
    ql = torch.full((b, 1, 1, 1), sq, device="cuda", dtype=torch.int32)
    io = cudnn.data_type.HALF if q.dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, handle=cudnn_handle)
    ports = {n: g.tensor_like(t, name=n) for n, t in dict(q=q, k=k, v=v, ql=ql, kl=kl).items()}
    out, _ = g.sdpa(
        q=ports["q"],
        k=ports["k"],
        v=ports["v"],
        attn_scale=576**-0.5,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=ports["ql"],
        seq_len_kv=ports["kl"],
    )
    out.set_output(True).set_dim(o.shape).set_stride(o.stride())
    g.validate()
    g.build_operation_graph()
    knobs = {cudnn.knob_type.PACK_GQA: 1, cudnn.knob_type.SPLIT_KV: split, cudnn.knob_type.TILE_CGA_M: 1, cudnn.knob_type.SCHED_POLICY: 0}
    g.create_execution_plan(family_for(g).offered_ids()["sdpa_fwd_sm80_wide_cooperative"], knobs)
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    ws = torch.empty(g.get_workspace_size() + 16, device="cuda", dtype=torch.uint8)
    g.execute({**{ports[n]: t for n, t in dict(q=q, k=k, v=v, ql=ql, kl=kl).items()}, out: o}, ws, handle=cudnn_handle)
    torch.cuda.synchronize()
    return o


@pytest.mark.parametrize("split", [1, 3])
def test_wide_packed_tile_replay_batch_order_and_reference(split, cudnn_handle, monkeypatch):
    """64 packed MLA rows take the 64 x 32 tile by default: replay and batch reordering match bytewise, and O matches FP64."""
    import math

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80

    from determinism_utils import assert_bitwise

    tiles = []
    original = SdpaFwdDslSm80.check_support

    def record(api):
        result = original(api)
        tiles.append((api.kernel_tile_m, api.kernel_tile_n, api.kernel_num_warps))
        return result

    monkeypatch.setattr(SdpaFwdDslSm80, "check_support", record)
    torch.manual_seed(576)
    b, h, s_kv = 3, 64, 301
    q = torch.randn(b, h, 1, 576, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(b, 1, s_kv, 576, device="cuda", dtype=torch.bfloat16) * 0.3
    v = k[..., :512]
    kl = torch.tensor([s_kv, 1, 70], device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    first = _mla_decode(q, k, v, kl, split, cudnn_handle)
    assert tiles[-1] == (64, 32, 8)
    assert_bitwise({"o": _mla_decode(q, k, v, kl, split, cudnn_handle)}, {"o": first}, "replay")
    order = [2, 0, 0, 1]
    k2 = k[order].contiguous()
    reordered = _mla_decode(q[order].contiguous(), k2, k2[..., :512], kl[order].contiguous(), split, cudnn_handle)
    assert_bitwise({"o": reordered}, {"o": first[order]}, "batch order")
    for row, length in enumerate(kl.flatten().tolist()):
        scores = q[row].double() @ k[row].double()[..., :length, :].transpose(-1, -2) / math.sqrt(576)
        torch.testing.assert_close(first[row].double(), torch.softmax(scores, -1) @ v[row].double()[..., :length, :], atol=2e-2, rtol=2e-2)
