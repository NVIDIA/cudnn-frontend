# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The bf16 batch-invariant attention class through the public functions: the three operations agree bit for bit on every
token, a token's bits do not depend on its batch, and the outputs and LSE match an independent fp32 reference; the LSE and
sink members, the window, the non-causal class, multi-token decode, null requests, both KV layouts and the stream contract.

Raw-byte equality throughout for the invariance and agreement checks; the reference comparison is a separate tolerance check.
"""

import pytest
import torch

import cudnn

from attention_problem import (
    LOG2E,
    Problem,
    assert_close_to_reference,
    assert_same_bits,
    reference,
    run_decode_last,
    run_prefill_paged,
    run_prefill_ragged,
)

HEAD_DIMS = [64, 128, 256]


def _decode_plan(pr: Problem, **kw):
    return cudnn.ops.decode_paged_plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        num_qo_heads=pr.Hq,
        num_kv_heads=pr.Hkv,
        head_dim=pr.D,
        page_size=pr.page,
        **kw,
    )


@pytest.mark.L0
@pytest.mark.parametrize("D", HEAD_DIMS, ids=[f"d{d}" for d in HEAD_DIMS])
def test_three_operations_agree_and_match_the_reference(bi_device, D):
    # requests that cross the 512-key chunks and a page boundary, a one-token request and one without query rows
    pr = Problem([3, 17, 1, 0, 40], [10, 1300, 5, 7, 40], D=D, seed=D)
    paged = run_prefill_paged(pr, return_lse=True, lse_base="ln")
    ragged = run_prefill_ragged(pr, return_lse=True, lse_base="ln")
    assert_same_bits(ragged["out"], paged["out"], "ragged vs paged out")
    assert_same_bits(ragged["lse"], paged["lse"], "ragged vs paged lse")
    keep = [r for r, ql in enumerate(pr.q_lens) if ql]
    dec_pr = pr.subset(keep)
    decode = run_decode_last(dec_pr, return_lse=True, lse_base="ln")
    last = pr.last_rows()[keep]
    assert_same_bits(decode["out"], paged["out"][last], "decode vs prefill last rows")
    assert_same_bits(decode["lse"], paged["lse"][last], "decode vs prefill last-row lse")
    ref_out, ref_lse = reference(pr)
    assert_close_to_reference(paged["out"], ref_out, f"d{D} paged prefill", pr)
    torch.testing.assert_close(paged["lse"], ref_lse, atol=1e-3, rtol=1e-4)


@pytest.mark.L0
def test_a_token_does_not_depend_on_its_batch(bi_device):
    big = Problem([5, 1, 33, 2, 64, 7], [3100, 9, 640, 2, 64, 1025], seed=3)
    full = run_prefill_paged(big)["out"]
    full_dec = run_decode_last(big)["out"]
    neighbours = Problem([9, 4, 12], [700, 4, 2000], seed=11)
    for order in ([0], [4], [5, 2, 0], [2, 2, 3], [1, 0, 3, 2, 5, 4]):
        sub = big.subset(order, seed=len(order))
        got = run_prefill_paged(sub)["out"]
        got_dec = run_decode_last(sub)["out"]
        for i, r in enumerate(order):
            assert_same_bits(got[sub.rows_of(i)], full[big.rows_of(r)], f"order {order}: request {r} prefill")
            assert_same_bits(got_dec[i], full_dec[r], f"order {order}: request {r} decode")
    # the same requests next to other data, and in a batch of many requests (another unit split and grid)
    mixed = big.subset([0, 2]).joined(neighbours)
    got = run_prefill_paged(mixed)["out"]
    for i, r in enumerate([0, 2]):
        assert_same_bits(got[mixed.rows_of(i)], full[big.rows_of(r)], f"request {r} next to other neighbours")
    crowd = big.subset([0] + [3] * 63, seed=5)
    got = run_decode_last(crowd)["out"]
    assert_same_bits(got[0], full_dec[0], "request 0 in a batch of 64 decode requests")
    assert_same_bits(got[1:], full_dec[3].expand_as(got[1:]), "duplicated decode requests")


@pytest.mark.L0
def test_chunked_prefill_and_token_by_token_decode_reproduce_one_shot(bi_device):
    whole = Problem([700], [700], seed=5)
    once = run_prefill_paged(whole)["out"]
    for lo, hi in ((0, 200), (200, 513), (513, 697)):
        chunk = whole.subset([0])
        chunk.q_lens, chunk.kv_lens = [hi - lo], [hi]
        chunk.q = whole.q[lo:hi]
        chunk.k_req, chunk.v_req = [whole.k_req[0][:hi]], [whole.v_req[0][:hi]]
        chunk._build_layouts(torch.Generator().manual_seed(hi))
        assert_same_bits(run_prefill_paged(chunk)["out"], once[lo:hi], f"chunk [{lo}, {hi})")
        assert_same_bits(run_prefill_ragged(chunk)["out"], once[lo:hi], f"ragged chunk [{lo}, {hi})")
    for pos in (697, 698, 699):
        step = whole.subset([0])
        step.q_lens, step.kv_lens = [1], [pos + 1]
        step.q = whole.q[pos : pos + 1]
        step.k_req, step.v_req = [whole.k_req[0][: pos + 1]], [whole.v_req[0][: pos + 1]]
        step._build_layouts(torch.Generator().manual_seed(pos))
        assert_same_bits(run_decode_last(step)["out"][0], once[pos], f"decode step {pos}")


@pytest.mark.L0
def test_lse_member(bi_device):
    pr = Problem([4, 30, 1], [600, 30, 1], seed=7)
    plain = run_prefill_paged(pr)
    assert plain["lse"] is None
    ln = run_prefill_paged(pr, return_lse=True, lse_base="ln")
    lg2 = run_prefill_paged(pr, return_lse=True, lse_base="log2")
    hn = torch.empty(pr.Hq, sum(pr.q_lens), dtype=torch.float32, device=bi_device)
    hn_res = run_prefill_paged(pr, return_lse=True, lse_base="log2", lse_layout="HN", lse=hn)
    for res in (ln, lg2, hn_res):
        assert_same_bits(res["out"], plain["out"], "out with and without the LSE")
    assert hn_res["lse"].data_ptr() == hn.data_ptr()
    assert_same_bits(hn, lg2["lse"].t().contiguous(), "HN layout is the copy of NH")
    _, ref_lse = reference(pr)
    torch.testing.assert_close(ln["lse"], ref_lse, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(lg2["lse"], ref_lse * LOG2E, atol=1e-3, rtol=1e-4)
    # the same out and lse in the decode operation
    dec = run_decode_last(pr, return_lse=True, lse_base="log2")
    assert_same_bits(dec["lse"], lg2["lse"][pr.last_rows()], "decode lse")


@pytest.mark.L0
def test_sink_member(bi_device):
    pr = Problem([6, 1, 20], [800, 3, 20], seed=9)
    sinks = (torch.randn(pr.Hq, generator=torch.Generator().manual_seed(1)) * 2).float().to(bi_device)
    res = run_prefill_paged(pr, plan_kw=dict(has_sinks=True), sinks=sinks, return_lse=True, lse_base="ln")
    ref_out, ref_lse = reference(pr, sinks=sinks)
    assert_close_to_reference(res["out"], ref_out, "sinks", pr)
    torch.testing.assert_close(res["lse"], ref_lse, atol=1e-3, rtol=1e-4)
    rag = run_prefill_ragged(pr, sinks=sinks, return_lse=True, lse_base="ln")
    assert_same_bits(rag["out"], res["out"], "ragged sinks")
    dec = run_decode_last(pr, sinks=sinks)
    assert_same_bits(dec["out"], res["out"][pr.last_rows()], "decode sinks")
    with pytest.raises(cudnn.sdpa.batch_invariant.BatchInvariantUnsupportedError, match="sinks"):
        run_prefill_paged(pr, plan_kw=dict(has_sinks=True))


@pytest.mark.L0
def test_sliding_window(bi_device):
    pr = Problem([8, 1, 50], [900, 60, 50], seed=13)
    res = run_prefill_paged(pr, plan_kw=dict(window_left=100))
    ref_out, _ = reference(pr, window_left=100)
    assert_close_to_reference(res["out"], ref_out, "window 100", pr)
    dec = run_decode_last(pr, plan_kw=dict(window_left=100))
    assert_same_bits(dec["out"], res["out"][pr.last_rows()], "decode window")
    rag = run_prefill_ragged(pr, plan_kw=dict(window_left=100))
    assert_same_bits(rag["out"], res["out"], "ragged window")


@pytest.mark.L0
def test_non_causal_class_and_multi_token_decode(bi_device):
    q_len = 4
    pr = Problem([q_len] * 3, [700, 4, 33], seed=17)
    nc = run_prefill_paged(pr, plan_kw=dict(causal=False), return_lse=True)
    ref_out, _ = reference(pr, causal=False)
    assert_close_to_reference(nc["out"], ref_out, "non-causal", pr)
    assert_same_bits(run_prefill_ragged(pr, plan_kw=dict(causal=False))["out"], nc["out"], "ragged non-causal")
    k, v = pr.cache()
    for causal in (False, True):
        plan = _decode_plan(pr, q_len_per_req=q_len, causal=causal)
        dec = cudnn.ops.decode_paged_forward(pr.q.view(3, q_len, pr.Hq, pr.D), k, v, plan, return_lse=True)
        want = nc if not causal else run_prefill_paged(pr, return_lse=True)
        assert_same_bits(dec["out"], want["out"], f"multi-token decode causal={causal}")
        assert_same_bits(dec["lse"], want["lse"], f"multi-token decode lse causal={causal}")


@pytest.mark.L0
def test_null_decode_requests(bi_device):
    pr = Problem([1, 1, 1], [40, 0, 9], seed=19)
    res = run_decode_last(pr, return_lse=True, lse_base="ln")
    assert torch.count_nonzero(res["out"][1]) == 0
    assert torch.isneginf(res["lse"][1]).all()
    full = Problem([1, 1, 1], [40, 0, 9], seed=19).subset([0, 2])
    assert_same_bits(run_decode_last(full)["out"], res["out"][[0, 2]], "null request neighbours")
    sinks = torch.linspace(-1, 1, pr.Hq, device=bi_device)
    with_sinks = run_decode_last(pr, sinks=sinks, return_lse=True, lse_base="log2")
    assert torch.count_nonzero(with_sinks["out"][1]) == 0
    # the sink step on the empty state: the LSE of the sink alone, fp32(sink * fp32(log2 e)) in base 2
    assert_same_bits(with_sinks["lse"][1], sinks * torch.tensor(LOG2E, dtype=torch.float32), "null request with sinks")


@pytest.mark.L0
def test_hnd_layout_and_page_sizes(bi_device):
    pr = Problem([5, 1, 19], [300, 70, 19], seed=23)
    nhd = run_prefill_paged(pr)["out"]
    assert_same_bits(run_prefill_paged(pr, "HND")["out"], nhd, "paged HND")
    assert_same_bits(run_prefill_ragged(pr, "HND")["out"], nhd, "ragged HND")
    assert_same_bits(run_decode_last(pr, "HND")["out"], nhd[pr.last_rows()], "decode HND")
    for page in (1, 128):
        other = pr.subset(range(3))
        other.page = page
        other._build_layouts(torch.Generator().manual_seed(page))
        assert_same_bits(run_prefill_paged(other)["out"], nhd, f"page size {page}")


@pytest.mark.L0
def test_current_stream_output_buffer_and_no_host_sync(bi_device):
    pr = Problem([3, 9], [500, 9], seed=29)
    want = run_prefill_paged(pr)["out"]
    plan = cudnn.ops.prefill_paged_plan(
        pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, num_qo_heads=pr.Hq, num_kv_heads=pr.Hkv, head_dim=pr.D, page_size=pr.page
    )
    k, v = pr.cache()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    out = torch.full_like(pr.q, float("nan"))
    with torch.cuda.stream(side):
        torch.cuda._sleep(1 << 22)  # the launch must queue behind this on the side stream, not run on the default stream
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan)  # warm
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            res = cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, out=out)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.current_stream().wait_stream(side)
    assert res["out"] is out
    assert_same_bits(out, want, "side-stream forward")


@pytest.mark.L0
def test_unsplit_plan_in_a_small_workspace_has_the_same_bits(bi_device):
    pr = Problem([1] * 4, [4000, 30, 2200, 7], seed=31)
    split = run_decode_last(pr)["out"]
    tiny = torch.empty(16, dtype=torch.uint8, device=bi_device)
    fused = run_decode_last(pr, plan_kw=dict(workspace=tiny))["out"]
    assert_same_bits(fused, split, "unsplit units in a 16-byte workspace")
