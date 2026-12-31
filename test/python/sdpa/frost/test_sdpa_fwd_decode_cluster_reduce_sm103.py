# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward-only SM103 D128 single-Q distributed shared memory reduction with a fixed split count."""

import math
from itertools import accumulate

import pytest
import torch

import cudnn
from cudnn.engines.manifest import family_for
from determinism_utils import assert_bitwise, assert_replays
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
from sdpa_decode_cluster_reduce_sm100 import D128_SINGLE_Q, _d128_record
from test_sdpa_fwd_paged_sm100 import _pools, _ref_rows

pytestmark = [pytest.mark.L0, requires_pre_rubin_blackwell, requires_dsl]


@pytest.mark.parametrize(
    "thd,split_kv_runtime",
    [(True, False), (False, False), (True, True)],
    ids=["uneven-thd", "dense-with-sink", "uneven-thd-reject-runtime-split"],
)
def test_d128_dsm_paged_log2_replay(thd, split_kv_runtime):
    """Pin a 16-CTA cluster. Exercise all peers, a partial last page, idle peers and a row with no keys."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("D128 single-Q uses DSM on SM103")

    b, h, hk, d, qcap, kcap, page = 4, 8, 2, 128, 9, 2304, 16
    scale = 1 / math.sqrt(d)
    lengths = (qcap, 0, 4, 3) if thd else (qcap,) * b
    offsets = [0, *accumulate(lengths)]
    rng = torch.Generator(device="cuda").manual_seed(181)
    kp, vp, k, v, table = _pools(b, hk, d, page, kcap // page, False, torch.bfloat16, generator=rng)
    q = torch.randn(offsets[-1], h, d, dtype=torch.bfloat16, device="cuda", generator=rng)
    kv = torch.tensor([2049, 0, 129, 0], dtype=torch.int32, device="cuda")
    bufs = dict(k=k, v=v, tk=table, tv=torch.stack((table, torch.zeros_like(table)), dim=-1)[..., 0], kv=kv.view(b, 1, 1, 1))
    if thd:
        cu = torch.tensor(offsets, device="cuda", dtype=torch.int32).view(b + 1, 1, 1, 1)
        bufs.update(cu=cu, offset=cu * h * d, stats_offset=cu * h)
    else:
        bufs.update(sq=torch.full_like(bufs["kv"], qcap), sink=torch.linspace(3, 9, h, device="cuda").view(1, h, 1, 1))

    io = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    t = {name: g.tensor_like(buf) for name, buf in bufs.items()}
    bufs["q"] = q if thd else q.view(b, qcap, h, d).transpose(1, 2)
    bufs["o"] = torch.empty_like(bufs["q"])
    if thd:
        t["q"] = g.tensor(dim=[b, h, qcap, d], stride=[qcap * h * d, d, h * d, 1], data_type=io).set_ragged_offset(t["offset"])
    else:
        t["q"] = g.tensor_like(bufs["q"])
    t["o"], t["lse"] = g.sdpa(
        q=t["q"],
        k=t["k"],
        v=t["v"],
        generate_stats=True,
        stats_use_log2=True,
        sink_token=t.get("sink"),
        attn_scale=scale,
        use_causal_mask_bottom_right=True,
        use_padding_mask=True,
        cu_seq_len_q=t.get("cu"),
        seq_len_q=t.get("sq"),
        seq_len_kv=t["kv"],
        paged_attention_k_table=t["tk"],
        paged_attention_v_table=t["tv"],
        paged_attention_max_seq_len_kv=kcap,
        implementation=cudnn.attention_implementation.UNIFIED,
    )
    t["o"].set_output(True).set_dim([b, h, qcap, d]).set_stride([qcap * h * d, d, h * d, 1])
    t["lse"].set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([b, h, qcap, 1])
    if thd:
        t["o"].set_ragged_offset(t["offset"])
        t["lse"].set_stride([qcap * h, 1, h, 1]).set_ragged_offset(t["stats_offset"])
        bufs["lse"] = torch.empty(offsets[-1], h, device="cuda", dtype=torch.float32)
    else:
        bufs["lse"] = torch.empty(b, h, qcap, 1, device="cuda", dtype=torch.float32)
        t["lse"].set_stride(bufs["lse"].stride())

    g.validate()
    g.build_operation_graph()
    record = _d128_record(16, reduce=True)
    if split_kv_runtime:
        record[cudnn.knob_type.SPLIT_KV_RUNTIME] = 1
    g.create_execution_plan(family_for(g).offered_ids(g)[D128_SINGLE_Q], record)
    g.select_plan(0)
    g.check_support()
    if split_kv_runtime:
        with pytest.raises(NotImplementedError, match="SPLIT_KV_RUNTIME=1.*CLUSTER_K_REDUCE=1"):
            g.build_plans()
        return
    g.build_plans()
    name = g.get_plan_name_at_index(0)
    assert D128_SINGLE_Q in name and "CLUSTER_K_REDUCE=1" in name and "SPLIT_KV=16" in name, name
    # Only the THD setup needs scratch. A global FP32 partial-O slab alone would exceed 2 MiB.
    assert g.get_workspace_size() <= (16384 if thd else 0)
    pack = {t[key]: buf for key, buf in bufs.items()}
    outputs = {key: bufs[key] for key in ("o", "lse")}

    def run():
        for buf in outputs.values():
            buf.fill_(torch.nan)
        g.execute(pack, torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8))
        return outputs

    expected = assert_replays(run)
    for i, nq in enumerate(lengths):
        if not nq:
            continue
        rows = slice(offsets[i], offsets[i + 1])
        sink = None if thd else bufs["sink"].flatten()
        ref_o, ref_s = _ref_rows(q[rows].transpose(0, 1)[None], kp, vp, table[i : i + 1, 0, :, 0], kv[i : i + 1], False, scale, sink=sink, causal_br=True)
        got_o = bufs["o"][rows].transpose(0, 1) if thd else bufs["o"][i]
        got_s = bufs["lse"][rows].T if thd else bufs["lse"][i, :, :, 0]
        torch.testing.assert_close(got_o.float(), ref_o[0], atol=1.2e-2, rtol=1.2e-2)
        torch.testing.assert_close(got_s, ref_s[0] * math.log2(math.e), atol=1e-3, rtol=1e-3)

    ws = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture):
            g.execute(pack, ws)
        for buf in outputs.values():
            buf.fill_(torch.nan)
        capture.replay()
        assert_bitwise(outputs, expected, "DSM CUDA graph replay")
    finally:
        capture.reset()


@pytest.mark.parametrize("thd", [False, True], ids=["dense-with-sink", "uneven-thd"])
def test_d128_dsm_device_attn_scale(thd):
    """Verify SM103 DSM CLUSTER_K_REDUCE=1 compiles and executes via _host_dsm_rt with a device-resident FP32 attn_scale tensor
    across positive, negative, and zero runtime scales."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("D128 single-Q uses DSM on SM103")
    if thd and not getattr(cudnn._compiled_module._SdpaThdBinder, "supports_device_attn_scale", False):
        pytest.skip("native THD binder in this build predates supports_device_attn_scale")

    b, h, hk, d, qcap, kcap, page = 3, 8, 2, 128, 7, 1536, 16
    lengths = (qcap, 0, 4) if thd else (qcap,) * b
    offsets = [0, *accumulate(lengths)]
    rng = torch.Generator(device="cuda").manual_seed(20261231)
    kp, vp, k, v, table = _pools(b, hk, d, page, kcap // page, False, torch.bfloat16, generator=rng)
    q = torch.randn(offsets[-1], h, d, dtype=torch.bfloat16, device="cuda", generator=rng)
    kv = torch.tensor([1025, 0, 193], dtype=torch.int32, device="cuda")
    scale_buf = torch.tensor([1.0 / math.sqrt(d)], dtype=torch.float32, device="cuda").view(1, 1, 1, 1)

    bufs = dict(
        k=k,
        v=v,
        tk=table,
        tv=torch.stack((table, torch.zeros_like(table)), dim=-1)[..., 0],
        kv=kv.view(b, 1, 1, 1),
        attn_scale=scale_buf,
    )
    if thd:
        cu = torch.tensor(offsets, device="cuda", dtype=torch.int32).view(b + 1, 1, 1, 1)
        bufs.update(cu=cu, offset=cu * h * d, stats_offset=cu * h)
    else:
        bufs.update(sq=torch.full_like(bufs["kv"], qcap), sink=torch.linspace(-1.0, 2.5, h, device="cuda").view(1, h, 1, 1))

    io = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    t = {name: g.tensor_like(buf) for name, buf in bufs.items()}
    bufs["q"] = q if thd else q.view(b, qcap, h, d).transpose(1, 2)
    bufs["o"] = torch.empty_like(bufs["q"])
    if thd:
        t["q"] = g.tensor(dim=[b, h, qcap, d], stride=[qcap * h * d, d, h * d, 1], data_type=io).set_ragged_offset(t["offset"])
    else:
        t["q"] = g.tensor_like(bufs["q"])
    t["o"], t["lse"] = g.sdpa(
        q=t["q"],
        k=t["k"],
        v=t["v"],
        generate_stats=True,
        stats_use_log2=True,
        sink_token=t.get("sink"),
        attn_scale=t["attn_scale"],
        use_causal_mask_bottom_right=True,
        use_padding_mask=True,
        cu_seq_len_q=t.get("cu"),
        seq_len_q=t.get("sq"),
        seq_len_kv=t["kv"],
        paged_attention_k_table=t["tk"],
        paged_attention_v_table=t["tv"],
        paged_attention_max_seq_len_kv=kcap,
        implementation=cudnn.attention_implementation.UNIFIED,
    )
    t["o"].set_output(True).set_dim([b, h, qcap, d]).set_stride([qcap * h * d, d, h * d, 1])
    t["lse"].set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([b, h, qcap, 1])
    if thd:
        t["o"].set_ragged_offset(t["offset"])
        t["lse"].set_stride([qcap * h, 1, h, 1]).set_ragged_offset(t["stats_offset"])
        bufs["lse"] = torch.empty(offsets[-1], h, device="cuda", dtype=torch.float32)
    else:
        bufs["lse"] = torch.empty(b, h, qcap, 1, device="cuda", dtype=torch.float32)
        t["lse"].set_stride(bufs["lse"].stride())

    g.validate()
    g.build_operation_graph()
    g.create_execution_plan(family_for(g).offered_ids(g)[D128_SINGLE_Q], _d128_record(8, reduce=True))
    g.select_plan(0)
    g.check_support()
    g.build_plans()
    name = g.get_plan_name_at_index(0)
    assert D128_SINGLE_Q in name and "CLUSTER_K_REDUCE=1" in name and "SPLIT_KV=8" in name, name

    pack = {t[key]: buf for key, buf in bufs.items()}
    outputs = {key: bufs[key] for key in ("o", "lse")}

    for scale_val in (1.0 / math.sqrt(d), -1.0 / math.sqrt(d), 0.0):
        scale_buf.fill_(scale_val)

        def run():
            for buf in outputs.values():
                buf.fill_(torch.nan)
            g.execute(pack, torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8))
            return outputs

        assert_replays(run)
        for i, nq in enumerate(lengths):
            if not nq:
                continue
            rows = slice(offsets[i], offsets[i + 1])
            sink = None if thd else bufs["sink"].flatten()
            ref_o, ref_s = _ref_rows(
                q[rows].transpose(0, 1)[None], kp, vp, table[i : i + 1, 0, :, 0], kv[i : i + 1], False, scale_val, sink=sink, causal_br=True
            )
            got_o = bufs["o"][rows].transpose(0, 1) if thd else bufs["o"][i]
            got_s = bufs["lse"][rows].T if thd else bufs["lse"][i, :, :, 0]
            torch.testing.assert_close(got_o.float(), ref_o[0], atol=1.2e-2, rtol=1.2e-2)
            torch.testing.assert_close(got_s, ref_s[0] * math.log2(math.e), atol=1e-3, rtol=1e-3)
