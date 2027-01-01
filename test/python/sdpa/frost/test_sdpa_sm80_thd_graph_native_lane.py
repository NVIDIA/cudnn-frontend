# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80-row graph THD execute binds the normalized variant pack natively and keeps the adapter's refusals."""

import math

import pytest
import torch

from cudnn.sdpa.native_sm80 import SM80_ROW_PARTS
from frost_test_utils import requires_dsl

pytestmark = [requires_dsl, pytest.mark.skipif(torch.cuda.get_device_capability() not in SM80_ROW_PARTS, reason="requires an SM80-row part")]

H, HK, D, PAGE = 8, 2, 128, 16


def _graph(q_lens, kv_lens, *, stats=False, sink=False, max_kv=None):
    """A FlashInfer-shaped paged THD prefill graph planned on the open-source engines (bottom-right causal)."""
    import cudnn

    b = len(q_lens)
    sq, skv = max(q_lens), max(kv_lens) if max_kv is None else max_kv
    pages = (skv + PAGE - 1) // PAGE
    g = torch.Generator(device="cuda").manual_seed(11)
    total_q = sum(q_lens)
    q = (torch.randn(1, total_q, H, D, generator=g, device="cuda", dtype=torch.bfloat16) * 0.5).view(-1)
    o = torch.full((total_q * H * D,), 7.0, device="cuda", dtype=torch.bfloat16)
    k_pool = torch.randn(b * pages, HK, PAGE, D, generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    v_pool = torch.randn(b * pages, HK, PAGE, D, generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    table = torch.randperm(b * pages, generator=g, device="cuda").to(torch.int32).view(b, 1, pages, 1)
    tok = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int64)
    buffers = dict(
        q=q,
        o=o,
        k=k_pool,
        v=v_pool,
        table=table,
        seq_q=torch.tensor(q_lens, dtype=torch.int32, device="cuda").view(b, 1, 1, 1),
        seq_kv=torch.tensor(kv_lens, dtype=torch.int32, device="cuda").view(b, 1, 1, 1),
        q_off=(tok * H * D).view(-1, 1, 1, 1).cuda(),
        stats_off=(tok * H).view(-1, 1, 1, 1).cuda(),
    )
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    bshd = (sq * H * D, D, H * D, 1)
    t = {}
    t["q"] = graph.tensor(dim=(b, H, sq, D), stride=bshd, data_type=cudnn.data_type.BFLOAT16)
    t["k"] = graph.tensor_like(k_pool)
    t["v"] = graph.tensor_like(v_pool)
    for name in ("table", "seq_q", "seq_kv", "q_off", "stats_off"):
        t[name] = graph.tensor_like(buffers[name])
    t["q"].set_ragged_offset(t["q_off"])
    kwargs = dict(
        name="sdpa",
        q=t["q"],
        k=t["k"],
        v=t["v"],
        generate_stats=stats,
        attn_scale=1.0 / math.sqrt(D),
        use_padding_mask=True,
        seq_len_q=t["seq_q"],
        seq_len_kv=t["seq_kv"],
        paged_attention_k_table=t["table"],
        paged_attention_v_table=t["table"],
        paged_attention_max_seq_len_kv=skv,
        diagonal_band_right_bound=0,
        diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
    )
    if sink:
        buffers["sink"] = torch.randn(1, H, 1, 1, generator=g, device="cuda", dtype=torch.float32)
        t["sink"] = kwargs["sink_token"] = graph.tensor_like(buffers["sink"])
    out, st = graph.sdpa(**kwargs)
    out.set_output(True).set_dim((b, H, sq, D)).set_stride(bshd).set_ragged_offset(t["q_off"])
    t["o"] = out
    if stats:
        buffers["stats"] = torch.full((total_q * H,), 7.0, device="cuda", dtype=torch.float32)
        st.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim((b, H, sq, 1)).set_stride((sq * H, 1, H, 1)).set_ragged_offset(t["stats_off"])
        t["stats"] = st
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.OPENSOURCE])
    graph.check_support()
    graph.build_plans()
    name = graph.get_plan_name_at_index(graph._plan_index)
    if "sm80" not in name and "prefill" not in name:
        pytest.skip(f"no SM80 FROST plan serves this graph ({name})")
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    pack = {t[n]: buffers[n] for n in t}
    return graph, pack, buffers, workspace, t


def _reference(buffers, q_lens, kv_lens, sink=False):
    b = len(q_lens)
    pages = buffers["table"].shape[2]
    q = buffers["q"].view(-1, H, D).double()
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], H, dtype=torch.float64, device=q.device)
    start = 0
    for i in range(b):
        nq, nk = q_lens[i], kv_lens[i]
        rows = buffers["table"][i, 0, :, 0].long()
        k = buffers["k"][rows].permute(0, 2, 1, 3).reshape(pages * PAGE, HK, D)[:nk].double().repeat_interleave(H // HK, 1)
        v = buffers["v"][rows].permute(0, 2, 1, 3).reshape(pages * PAGE, HK, D)[:nk].double().repeat_interleave(H // HK, 1)
        qi = q[start : start + nq]
        logits = torch.einsum("qhd,khd->hqk", qi, k) / math.sqrt(D)
        row = torch.arange(nq, device=q.device)[:, None] + (nk - nq)
        logits.masked_fill_(torch.arange(nk, device=q.device)[None, :] > row, -torch.inf)
        if sink:
            s = buffers["sink"].view(H, 1, 1).double().expand(H, nq, 1)
            full = torch.cat([logits, s], -1)
            p = torch.softmax(full, -1)[..., :nk]
            lse[start : start + nq] = torch.logsumexp(full, -1).t()
        else:
            p = torch.softmax(logits, -1)
            lse[start : start + nq] = torch.logsumexp(logits, -1).t()
        out[start : start + nq] = torch.einsum("hqk,khd->qhd", p, v)
        start += nq
    return out, lse


def _execute(graph, pack, workspace, ordered, **kwargs):
    """graph.execute by uid map, or in FlashInfer's ordered form (buffers listed with their tensor_uids)."""
    if ordered:
        return graph.execute(list(pack.values()), workspace, tensor_uids=[k.get_uid() for k in pack], **kwargs)
    return graph.execute(pack, workspace, **kwargs)


@pytest.fixture
def frost_opt_in(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")


@pytest.mark.L0
@pytest.mark.parametrize("ordered", [False, True], ids=["uid_map", "ordered"])
@pytest.mark.parametrize("q_lens,kv_lens,stats,sink", [((32, 17), (1024, 300), False, False), ((24, 24), (256, 256), True, True)])
def test_graph_thd_execute_binds_natively(frost_opt_in, monkeypatch, cudnn_handle, q_lens, kv_lens, stats, sink, ordered):
    """The eager graph execute never enters the adapter's per-call Python binder, and the ordered form never enters the
    graph's Python normalizer; the output still matches float64."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80

    graph, pack, buffers, workspace, _ = _graph(q_lens, kv_lens, stats=stats, sink=sink)

    def refuse(*args, **kwargs):
        raise AssertionError("the graph THD execute re-entered the Python adapter binder")

    monkeypatch.setattr(SdpaFwdDslSm80, "_execute_thd", refuse)
    if ordered:
        # Neither the Python normalizer nor the completion of a native read the binder handed back.
        monkeypatch.setattr(graph, "_normalize_ordered", refuse)
        monkeypatch.setattr(graph, "_finish_ordered", refuse)
    for _ in range(2):  # the second call binds through the indices the first prepared
        _execute(graph, pack, workspace, ordered, handle=cudnn_handle)
    torch.cuda.synchronize()
    ref, ref_lse = _reference(buffers, q_lens, kv_lens, sink=sink)
    torch.testing.assert_close(buffers["o"].view(-1, H, D).double(), ref, atol=2e-2, rtol=2e-2)
    if stats:
        torch.testing.assert_close(buffers["stats"].view(-1, H).double(), ref_lse, atol=1e-3, rtol=1e-3)


_REFUSALS = {
    # case: (graph tensor, replacement buffer from the graph's own buffers, token the refusal names)
    "seq_q_int64": ("seq_q", lambda b: b["seq_q"].to(torch.int64), "int32|seq"),
    "seq_kv_too_long": ("seq_kv", lambda b: torch.cat([b["seq_kv"].view(-1)] * 2), "seq|len"),
    "seq_q_strided": ("seq_q", lambda b: torch.stack([b["seq_q"].view(-1)] * 2, 1)[:, 0], "seq|contiguous"),
    "seq_q_expanded_dim1": ("seq_q", lambda b: b["seq_q"].view(2, 1).expand(2, 2), "seq|len|contiguous"),
    "seq_q_expanded_dim0": ("seq_q", lambda b: b["seq_q"].view(1, 2).expand(2, 2), "seq|len|contiguous"),
    "seq_kv_transposed": ("seq_kv", lambda b: torch.cat([b["seq_kv"].view(-1)] * 2).view(2, 2).t(), "seq|len|contiguous"),
    "q_misaligned": ("q", lambda b: torch.empty(b["q"].numel() + 1, dtype=torch.bfloat16, device="cuda")[1:], "align"),
    "stats_undersized": ("stats", lambda b: b["stats"][:-H], "Stats|storage"),
    "sink_float16": ("sink", lambda b: b["sink"].to(torch.float16), "sink|float32"),
}


@pytest.mark.L0
@pytest.mark.parametrize("ordered", [False, True], ids=["uid_map", "ordered"])
@pytest.mark.parametrize("case", [*_REFUSALS, "workspace_misaligned", "workspace_undersized", "workspace_none", "workspace_cpu"])
def test_graph_thd_execute_keeps_refusals(frost_opt_in, cudnn_handle, case, ordered):
    """Each refusal of the adapter's binder still fires through graph.execute, in both call forms, before any launch."""
    graph, pack, buffers, workspace, t = _graph((32, 17), (1024, 300), stats=case == "stats_undersized", sink=case == "sink_float16")
    if case == "workspace_misaligned":
        workspace, match = torch.empty(workspace.numel() + 8, dtype=torch.uint8, device="cuda")[8:], "workspace|align"
    elif case == "workspace_undersized":
        workspace, match = workspace[:-16], "workspace"
    elif case == "workspace_none":
        workspace, match = None, "workspace"
    elif case == "workspace_cpu":
        workspace, match = torch.empty(workspace.numel(), dtype=torch.uint8, device="cpu"), "workspace|device"
    else:
        name, replace, match = _REFUSALS[case]
        pack[t[name]] = replace(buffers)
    o_before = buffers["o"].clone()
    with pytest.raises((ValueError, RuntimeError), match=match):
        _execute(graph, pack, workspace, ordered, handle=cudnn_handle)
    torch.cuda.synchronize()
    assert torch.equal(buffers["o"], o_before), "a refused execute must not launch"


@pytest.mark.L0
def test_graph_thd_execute_refuses_a_table_view_shorter_than_declared(frost_opt_in, cudnn_handle):
    """A bound buffer must expose its declared span: the page table view, not the allocation behind it, bounds the reads
    (the same storage rule as the other prepared SDPA lanes)."""
    graph, pack, buffers, workspace, t = _graph((32, 17), (1024, 300))
    pack[t["table"]] = buffers["table"].view(-1)[:-1]
    o_before = buffers["o"].clone()
    with pytest.raises(ValueError, match="table"):
        graph.execute(pack, workspace, handle=cudnn_handle)
    assert torch.equal(buffers["o"], o_before)


@pytest.mark.L0
def test_graph_thd_execute_refuses_a_bare_address_stats(frost_opt_in, cudnn_handle):
    """Stats capacity bounds the split combine's row stores, so a Stats without an observed span is refused."""
    graph, pack, buffers, workspace, t = _graph((32, 17), (1024, 300), stats=True)
    pack[t["stats"]] = buffers["stats"].data_ptr()
    o_before = buffers["o"].clone()
    with pytest.raises(ValueError, match="Stats"):
        graph.execute(pack, workspace, handle=cudnn_handle)
    assert torch.equal(buffers["o"], o_before)


@pytest.mark.L0
def test_graph_thd_execute_refuses_an_undersized_page_pool(frost_opt_in, cudnn_handle):
    graph, pack, buffers, workspace, t = _graph((32, 17), (1024, 300))
    pack[t["k"]] = buffers["k"].view(-1)[:-8]
    o_before = buffers["o"].clone()
    with pytest.raises(ValueError, match="storage"):
        graph.execute(pack, workspace, handle=cudnn_handle)
    assert torch.equal(buffers["o"], o_before)


@pytest.mark.L0
@pytest.mark.parametrize("ordered", [False, True], ids=["uid_map", "ordered"])
def test_graph_thd_execute_takes_an_integer_workspace(frost_opt_in, monkeypatch, cudnn_handle, ordered):
    """An integer workspace address (capacity the caller's responsibility) runs the same launch as the tensor. It carries
    no extent, so the ordered form completes it on the Python path."""
    graph, pack, buffers, workspace, t = _graph((32, 17), (1024, 300), stats=True)
    finished = []
    finish = graph._finish_ordered
    monkeypatch.setattr(graph, "_finish_ordered", lambda *a, **k: finished.append(1) or finish(*a, **k))
    _execute(graph, pack, workspace, ordered, handle=cudnn_handle)
    torch.cuda.synchronize()
    expected = buffers["o"].clone(), buffers["stats"].clone()
    buffers["o"].fill_(7.0)
    buffers["stats"].fill_(7.0)
    assert not finished, "a tensor workspace binds natively"
    _execute(graph, pack, workspace.data_ptr(), ordered, handle=cudnn_handle)
    torch.cuda.synchronize()
    assert len(finished) == int(ordered)
    assert torch.equal(buffers["o"], expected[0]) and torch.equal(buffers["stats"], expected[1])


@pytest.mark.L0
@pytest.mark.parametrize("ordered", [False, True], ids=["uid_map", "ordered"])
def test_graph_thd_execute_refuses_overrides(frost_opt_in, cudnn_handle, ordered):
    graph, pack, buffers, workspace, t = _graph((32, 17), (1024, 300))
    q = t["q"]
    with pytest.raises(ValueError, match="override"):
        _execute(
            graph, pack, workspace, ordered, handle=cudnn_handle, override_uids=[q.get_uid()], override_shapes=[q.get_dim()], override_strides=[q.get_stride()]
        )
