# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed launches (``cuda_graph=True``) of the paged operations: one CUDA-graph capture of the forward, then a replan per
batch into the same tables and page-table buffers; every replay has the bits of an eager plan of that batch."""

from typing import List, Sequence

import pytest
import torch

import cudnn
from attention_problem import E4M3, Problem, assert_same_bits


def _csr(pr: Problem, reqs: Sequence[int]):
    """The page-table triple of the requests ``reqs`` of ``pr`` (their pages in ``pr``'s pool)."""
    indptr, indices, last = [0], [], []
    for r in reqs:
        pages = pr.kv_indices[int(pr.kv_indptr[r]) : int(pr.kv_indptr[r + 1])].tolist()
        indices += pages
        indptr.append(indptr[-1] + len(pages))
        last.append(int(pr.kv_last[r]))
    i32 = dict(dtype=torch.int32)
    return torch.tensor(indptr, **i32), torch.tensor(indices, **i32), torch.tensor(last, **i32)


def _buffers(device, slots: int, pages: int, with_qo: bool):
    i32 = dict(dtype=torch.int32, device=device)
    bufs = dict(
        kv_indptr_buffer=torch.zeros(slots + 1, **i32),
        kv_indices_buffer=torch.zeros(pages, **i32),
        kv_last_page_len_buffer=torch.zeros(slots, **i32),
    )
    if with_qo:
        bufs["qo_indptr_buffer"] = torch.zeros(slots + 1, **i32)
    return bufs


def _decode_batches() -> List[List[int]]:
    # four slots; request 6 has no pages (a padded slot)
    return [[0, 1, 2, 3], [4, 0, 6, 5], [7, 7, 1, 2]]


@pytest.mark.L0
@pytest.mark.parametrize("fmt", [pytest.param(torch.bfloat16, id="bf16"), pytest.param(E4M3, id="e4m3", marks=pytest.mark.L1)])
def test_decode_fixed_launch_replays_every_replan(bi_device, fmt):
    pool = Problem([1] * 8, [100, 1700, 3, 40, 600, 2, 0, 1024], kv_dtype=fmt, seed=61)
    k, v = pool.cache()
    kw = dict(num_qo_heads=pool.Hq, num_kv_heads=pool.Hkv, head_dim=pool.D, page_size=pool.page, kv_data_type=pool.plan_kv_dtype)
    bufs = _buffers(bi_device, 4, 256, with_qo=False)
    batches = _decode_batches()
    plan = cudnn.ops.decode_paged_plan(*_csr(pool, batches[0]), cuda_graph=True, **bufs, **kw)
    q_static = torch.zeros(4, pool.Hq, pool.D, dtype=torch.bfloat16, device=bi_device)
    out_static = torch.zeros_like(q_static)
    lse_static = torch.zeros(4, pool.Hq, dtype=torch.float32, device=bi_device)
    rows = pool.last_rows()
    q_static.copy_(pool.q[rows[batches[0]]])
    run = lambda: cudnn.ops.decode_paged_forward(q_static, k, v, plan, out=out_static, lse=lse_static, return_lse=True, **pool.scales())  # noqa: E731
    run()  # warm: compiles, and freezes the launch's run options
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run()
        for reqs in batches:
            plan.replan(**dict(zip(("kv_indptr", "kv_indices", "kv_last_page_len"), _csr(pool, reqs))))
            q_static.copy_(pool.q[rows[reqs]])
            graph.replay()
            eager_plan = cudnn.ops.decode_paged_plan(*_csr(pool, reqs), **kw)
            want = cudnn.ops.decode_paged_forward(q_static.clone(), k, v, eager_plan, return_lse=True, **pool.scales())
            assert_same_bits(out_static, want["out"], f"replay of batch {reqs}")
            assert_same_bits(lse_static, want["lse"], f"replay lse of batch {reqs}")
    finally:
        graph.reset()
    with pytest.raises(ValueError, match="batch size of a fixed launch"):
        plan.replan(**dict(zip(("kv_indptr", "kv_indices", "kv_last_page_len"), _csr(pool, [0, 1]))))


@pytest.mark.L0
def test_prefill_fixed_launch_replays_every_replan(bi_device):
    pool = Problem([5, 40, 1, 7, 0, 64], [700, 40, 1300, 7, 9, 64], seed=67)
    k, v = pool.cache()
    kw = dict(num_qo_heads=pool.Hq, num_kv_heads=pool.Hkv, head_dim=pool.D, page_size=pool.page)
    bufs = _buffers(bi_device, 3, 256, with_qo=True)
    batches = [[0, 1, 2], [3, 4, 5], [2, 0, 4]]
    cap = 96

    def qo_of(reqs):
        return torch.tensor([0] + torch.tensor([pool.q_lens[r] for r in reqs]).cumsum(0).tolist(), dtype=torch.int32)

    def q_of(reqs):
        return torch.cat([pool.q[pool.rows_of(r)] for r in reqs])

    plan = cudnn.ops.prefill_paged_plan(qo_of(batches[0]), *_csr(pool, batches[0]), cuda_graph=True, max_total_num_rows=cap, **bufs, **kw)
    q_static = torch.zeros(cap, pool.Hq, pool.D, dtype=torch.bfloat16, device=bi_device)
    out_static = torch.zeros_like(q_static)
    q0 = q_of(batches[0])
    q_static[: q0.shape[0]].copy_(q0)
    run = lambda: cudnn.ops.prefill_paged_forward(q_static, k, v, plan, out=out_static)  # noqa: E731
    run()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run()
        for reqs in batches:
            plan.replan(qo_indptr=qo_of(reqs), **dict(zip(("kv_indptr", "kv_indices", "kv_last_page_len"), _csr(pool, reqs))))
            q = q_of(reqs)
            q_static[: q.shape[0]].copy_(q)
            graph.replay()
            eager_plan = cudnn.ops.prefill_paged_plan(qo_of(reqs), *_csr(pool, reqs), **kw)
            want = cudnn.ops.prefill_paged_forward(q, k, v, eager_plan)["out"]
            assert_same_bits(out_static[: q.shape[0]], want, f"replay of batch {reqs}")
    finally:
        graph.reset()
    with pytest.raises(ValueError, match="request slots of a fixed launch"):
        plan.replan(qo_indptr=qo_of([0, 1]), **dict(zip(("kv_indptr", "kv_indices", "kv_last_page_len"), _csr(pool, [0, 1]))))
    with pytest.raises(ValueError, match="exceed the 96 rows"):
        plan.replan(qo_indptr=qo_of([1, 5, 1]), **dict(zip(("kv_indptr", "kv_indices", "kv_last_page_len"), _csr(pool, [1, 5, 1]))))


@pytest.mark.L1
def test_prefill_fixed_launch_with_custom_masks(bi_device):
    pool = Problem([5, 30, 3], [600, 30, 900], seed=71)
    k, v = pool.cache()
    kw = dict(num_qo_heads=pool.Hq, num_kv_heads=pool.Hkv, head_dim=pool.D, page_size=pool.page)
    bufs = _buffers(bi_device, 2, 256, with_qo=True)
    mask_buf = torch.zeros(1 << 20, dtype=torch.uint8, device=bi_device)
    g = torch.Generator().manual_seed(3)

    def batch(reqs):
        qo = torch.tensor([0] + torch.tensor([pool.q_lens[r] for r in reqs]).cumsum(0).tolist(), dtype=torch.int32)
        mask = torch.cat([(torch.rand(pool.q_lens[r] * pool.kv_lens[r], generator=g) < 0.5) for r in reqs]).to(bi_device)
        q = torch.cat([pool.q[pool.rows_of(r)] for r in reqs])
        return qo, mask, q

    qo, mask, q = batch([0, 1])
    plan = cudnn.ops.prefill_paged_plan(
        qo, *_csr(pool, [0, 1]), custom_mask=mask, cuda_graph=True, max_total_num_rows=64, custom_mask_buffer=mask_buf, **bufs, **kw
    )
    q_static = torch.zeros(64, pool.Hq, pool.D, dtype=torch.bfloat16, device=bi_device)
    out_static = torch.zeros_like(q_static)
    q_static[: q.shape[0]].copy_(q)
    run = lambda: cudnn.ops.prefill_paged_forward(q_static, k, v, plan, out=out_static)  # noqa: E731
    run()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            run()
        for reqs in ([0, 1], [2, 0], [1, 2]):
            qo, mask, q = batch(reqs)
            plan.replan(qo_indptr=qo, custom_mask=mask, **dict(zip(("kv_indptr", "kv_indices", "kv_last_page_len"), _csr(pool, reqs))))
            q_static[: q.shape[0]].copy_(q)
            graph.replay()
            eager = cudnn.ops.prefill_paged_plan(qo, *_csr(pool, reqs), custom_mask=mask, **kw)
            assert_same_bits(out_static[: q.shape[0]], cudnn.ops.prefill_paged_forward(q, k, v, eager)["out"], f"masked replay {reqs}")
    finally:
        graph.reset()
