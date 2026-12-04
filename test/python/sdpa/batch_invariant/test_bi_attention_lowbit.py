# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The low-bit KV classes of the batch-invariant attention: fp8 caches with per-tensor scales (e4m3, e5m2), fp8 caches with
one scale per token and KV head, and the packed NVFP4 cache with its e4m3 block scales (linear or 4-token-swizzled V scales).
Each class: the three operations agree bit for bit, a token's bits do not depend on its batch, and the outputs match an fp32
reference over the dequantized cache."""

import pytest
import torch

import cudnn
from cudnn.sdpa.batch_invariant import BatchInvariantUnsupportedError

from attention_problem import (
    E4M3,
    E5M2,
    Problem,
    assert_close_to_reference,
    assert_same_bits,
    reference,
    run_decode_last,
    run_prefill_paged,
    run_prefill_ragged,
)

FORMATS = [
    pytest.param(E4M3, id="e4m3", marks=pytest.mark.L0),
    pytest.param(E5M2, id="e5m2", marks=pytest.mark.L0),
    pytest.param("e4m3th", id="e4m3_token_head", marks=pytest.mark.L0),
    pytest.param("e5m2th", id="e5m2_token_head", marks=pytest.mark.L1),
    pytest.param("nvfp4", id="nvfp4", marks=pytest.mark.L0),
]


@pytest.mark.parametrize("fmt", FORMATS)
def test_lowbit_classes_agree_are_invariant_and_match_the_reference(bi_device, fmt):
    pr = Problem([3, 21, 1, 40], [10, 1100, 5, 40], kv_dtype=fmt, seed=31)
    paged = run_prefill_paged(pr, return_lse=True, lse_base="ln")
    assert_same_bits(run_prefill_ragged(pr)["out"], paged["out"], f"{fmt}: ragged vs paged")
    assert_same_bits(run_decode_last(pr)["out"], paged["out"][pr.last_rows()], f"{fmt}: decode vs prefill")
    sub = pr.subset([3, 1, 1])
    got = run_prefill_paged(sub)["out"]
    for i, r in enumerate([3, 1, 1]):
        assert_same_bits(got[sub.rows_of(i)], paged["out"][pr.rows_of(r)], f"{fmt}: request {r} in another batch")
    ref_out, ref_lse = reference(pr)
    assert_close_to_reference(paged["out"], ref_out, f"{fmt} paged prefill", pr)
    torch.testing.assert_close(paged["lse"], ref_lse, atol=2e-3, rtol=1e-4)


@pytest.mark.L1
@pytest.mark.parametrize("fmt", [E4M3, "nvfp4"], ids=["e4m3", "nvfp4"])
def test_lowbit_members_and_layouts(bi_device, fmt):
    """The sink member, the window and the HND layout of a per-tensor-scale class."""
    pr = Problem([6, 1, 20], [700, 3, 20], kv_dtype=fmt, seed=37)
    sinks = torch.linspace(-2, 2, pr.Hq, device=bi_device)
    res = run_prefill_paged(pr, sinks=sinks, plan_kw=dict(window_left=64))
    ref_out, _ = reference(pr, sinks=sinks, window_left=64)
    assert_close_to_reference(res["out"], ref_out, f"{fmt}: sinks and window", pr)
    assert_same_bits(run_prefill_paged(pr, "HND", sinks=sinks, plan_kw=dict(window_left=64))["out"], res["out"], f"{fmt}: HND")
    assert_same_bits(run_decode_last(pr, sinks=sinks, plan_kw=dict(window_left=64))["out"], res["out"][pr.last_rows()], f"{fmt}: decode")


@pytest.mark.L0
def test_per_tensor_scales_are_operands(bi_device):
    """A device scale tensor and a Python number of the same value are one input; another value is another term."""
    pr = Problem([2, 9], [300, 9], kv_dtype=E4M3, seed=41)
    want = run_prefill_paged(pr)["out"]
    plan = cudnn.ops.prefill_paged_plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        num_qo_heads=pr.Hq,
        num_kv_heads=pr.Hkv,
        head_dim=pr.D,
        page_size=pr.page,
        kv_data_type=E4M3,
    )
    k, v = pr.cache()
    ks = torch.tensor([pr.k_scale], dtype=torch.float32, device=bi_device)
    vs = torch.tensor([pr.v_scale], dtype=torch.float32, device=bi_device)
    assert_same_bits(cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, k_scale=ks, v_scale=vs)["out"], want, "tensor scales")
    other = cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, k_scale=pr.k_scale * 2, v_scale=pr.v_scale)["out"]
    assert not torch.equal(other, want)
    with pytest.raises(BatchInvariantUnsupportedError, match="k_scale"):
        cudnn.ops.prefill_paged_forward(pr.q, k, v, plan, k_scale=torch.ones(2, device=bi_device), v_scale=1.0)


def _swizzle_v_sf(sf: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Linear NVFP4 block scales ``(pages, page, Hkv, S)`` of a paged NHD cache in the 4-token swizzle: the scale of block ``s``
    of the token at page offset ``t`` is stored at token ``(t // 4) * 4 + s // (S / 4)``, block ``(s % (S / 4)) * 4 + t % 4`` of
    the same page and head. Only the scales of the ``live`` ``(pages, page)`` tokens are written; every other byte is stale."""
    x = sf.transpose(1, 2)  # (pages, Hkv, page, S)
    pages, heads, n, s_blocks = x.shape
    per = s_blocks // 4
    t = torch.arange(n, device=x.device)[:, None]
    s = torch.arange(s_blocks, device=x.device)[None, :]
    ts, ss = (t // 4) * 4 + s // per, (s % per) * 4 + t % 4
    out = torch.randint(0x20, 0x48, x.shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(5)).to(x.device)
    written = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
    written[:, :, ts, ss] = live[:, None, :, None].expand(pages, heads, n, s_blocks)
    swz = torch.empty_like(x)
    swz[:, :, ts, ss] = x
    return torch.where(written, swz, out).transpose(1, 2).contiguous()


@pytest.mark.L1
def test_nvfp4_swizzled_v_scales_are_the_linear_cache(bi_device):
    pr = Problem([30, 1, 7], [1501, 2503, 770], kv_dtype="nvfp4", seed=43)
    assert any(int(n) % 4 for n in pr.kv_last)
    want = run_prefill_paged(pr)["out"]
    live = torch.zeros(pr.k_pool.shape[0], pr.page, dtype=torch.bool, device=bi_device)
    for r in range(len(pr.kv_lens)):
        pages = pr.kv_indices[int(pr.kv_indptr[r]) : int(pr.kv_indptr[r + 1])].long().to(bi_device)
        live[pages] = True
        live[pages[-1], int(pr.kv_last[r]) :] = False
    k_sf, v_sf = pr.cache_sf()
    v_swz = _swizzle_v_sf(v_sf, live)
    for op, rows in (("prefill_paged", slice(None)), ("decode_paged", pr.last_rows())):
        kw = dict(num_qo_heads=pr.Hq, num_kv_heads=pr.Hkv, head_dim=pr.D, page_size=pr.page, kv_data_type=torch.uint8, v_sf_swizzled=True)
        if op == "prefill_paged":
            plan = cudnn.ops.prefill_paged_plan(pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, **kw)
            q = pr.q
        else:
            plan = cudnn.ops.decode_paged_plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, **kw)
            q = pr.q[pr.last_rows()].contiguous()
        k, v = pr.cache()
        got = getattr(cudnn.ops, f"{op}_forward")(q, k, v, plan, kv_cache_sf=(k_sf, v_swz), **pr.scales())["out"]
        assert_same_bits(got, want[rows], f"{op}: swizzled V scales")


def _plan(pr: Problem, **kw):
    return cudnn.ops.prefill_paged_plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        num_qo_heads=pr.Hq,
        num_kv_heads=pr.Hkv,
        head_dim=pr.D,
        page_size=kw.pop("page_size", pr.page),
        **kw,
    )


@pytest.mark.L0
def test_lowbit_refusals(bi_device):
    fp4 = Problem([2, 3], [40, 9], kv_dtype="nvfp4", seed=47)
    plan = _plan(fp4, kv_data_type=torch.uint8)
    with pytest.raises(BatchInvariantUnsupportedError, match="without kv_cache_sf"):
        cudnn.ops.prefill_paged_forward(fp4.q, *fp4.cache(), plan, **fp4.scales())
    with pytest.raises(BatchInvariantUnsupportedError, match="v_sf_swizzled"):
        _plan(fp4, kv_data_type=torch.uint8, page_size=2, v_sf_swizzled=True)
    th = Problem([2, 3], [40, 9], kv_dtype="e4m3th", seed=47)
    plan = _plan(th, kv_data_type=E4M3, use_token_head_sf=True)
    with pytest.raises(BatchInvariantUnsupportedError, match="k_scale=2.0"):
        cudnn.ops.prefill_paged_forward(th.q, *th.cache(), plan, kv_cache_sf=th.cache_sf(), k_scale=2.0)
    with pytest.raises(BatchInvariantUnsupportedError, match="kv_cache_sf"):
        cudnn.ops.prefill_paged_forward(th.q, *th.cache(), plan)
