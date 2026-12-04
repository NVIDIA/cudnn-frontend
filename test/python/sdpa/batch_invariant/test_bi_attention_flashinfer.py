# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Byte equality with FlashInfer's ``batch_invariant=True`` attention wrappers: a rollout through FlashInfer and the same
tokens through the cuDNN functions store the same output and LSE bytes. Skipped when FlashInfer (with the batch-invariant
attention class) is not installed."""

import inspect

import pytest
import torch

from attention_problem import E4M3, Problem, assert_same_bits, run_decode_last, run_prefill_paged, run_prefill_ragged

try:
    import flashinfer
except ModuleNotFoundError as exc:
    if exc.name != "flashinfer":
        raise
    pytest.skip("FlashInfer is required for the parity tests", allow_module_level=True)

if "batch_invariant" not in inspect.signature(flashinfer.BatchDecodeWithPagedKVCacheWrapper.__init__).parameters:
    pytest.skip("this FlashInfer has no batch-invariant attention class", allow_module_level=True)

pytestmark = pytest.mark.L0


def _workspace(device):
    return torch.empty(128 << 20, dtype=torch.uint8, device=device)


def _plan_kw(pr: Problem):
    return dict(q_data_type=torch.bfloat16, kv_data_type=pr.plan_kv_dtype)


def _fi_prefill_paged(pr: Problem, *, causal=True, window_left=-1, custom_mask=None, **run_kw):
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_workspace(pr.q.device), "NHD", batch_invariant=True)
    w.plan(
        pr.qo_indptr.to(pr.q.device),
        pr.kv_indptr.to(pr.q.device),
        pr.kv_indices.to(pr.q.device),
        pr.kv_last.to(pr.q.device),
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=causal,
        window_left=window_left,
        custom_mask=custom_mask,
        **_plan_kw(pr),
    )
    return w.run(pr.q, pr.cache(), kv_cache_sf=pr.cache_sf(), **pr.scales(), **run_kw)


def _fi_prefill_ragged(pr: Problem, **run_kw):
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(_workspace(pr.q.device), "NHD", batch_invariant=True)
    w.plan(pr.qo_indptr.to(pr.q.device), pr.kv_indptr_rag.to(pr.q.device), pr.Hq, pr.Hkv, pr.D, causal=True, **_plan_kw(pr))
    k, v = pr.ragged()
    return w.run(pr.q, k, v, **pr.scales(), **run_kw)


def _fi_decode(pr: Problem, **run_kw):
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(_workspace(pr.q.device), "NHD", batch_invariant=True)
    w.plan(
        pr.kv_indptr.to(pr.q.device),
        pr.kv_indices.to(pr.q.device),
        pr.kv_last.to(pr.q.device),
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        **_plan_kw(pr),
    )
    return w.run(pr.q[pr.last_rows()].contiguous(), pr.cache(), kv_cache_sf=pr.cache_sf(), **pr.scales(), **run_kw)


@pytest.mark.parametrize("D", [64, 128, 256], ids=["d64", "d128", "d256"])
def test_bf16_parity(bi_device, D):
    pr = Problem([3, 17, 1, 40], [10, 1300, 5, 40], D=D, seed=101)
    fi_out, fi_lse = _fi_prefill_paged(pr, return_lse=True)
    ours = run_prefill_paged(pr, return_lse=True)
    assert_same_bits(ours["out"], fi_out, "paged prefill out")
    assert_same_bits(ours["lse"], fi_lse, "paged prefill lse")
    assert_same_bits(run_prefill_ragged(pr)["out"], _fi_prefill_ragged(pr), "ragged prefill out")
    assert_same_bits(run_decode_last(pr)["out"], _fi_decode(pr), "decode out")


def test_members_parity(bi_device):
    pr = Problem([6, 1, 20], [800, 3, 20], seed=103)
    sinks = torch.linspace(-1.5, 2.0, pr.Hq, device=bi_device)
    fi_out, fi_lse = _fi_prefill_paged(pr, window_left=64, return_lse=True, sinks=sinks)
    ours = run_prefill_paged(pr, plan_kw=dict(window_left=64), return_lse=True, sinks=sinks)
    assert_same_bits(ours["out"], fi_out, "window + sinks out")
    assert_same_bits(ours["lse"], fi_lse, "window + sinks lse")
    nc = Problem([4, 4], [300, 9], seed=107)
    assert_same_bits(run_prefill_paged(nc, plan_kw=dict(causal=False))["out"], _fi_prefill_paged(nc, causal=False), "non-causal")


def test_custom_mask_parity(bi_device):
    pr = Problem([5, 40], [700, 40], seed=109)
    g = torch.Generator().manual_seed(2)
    mask = torch.cat([torch.rand(q * k, generator=g) < 0.5 for q, k in zip(pr.q_lens, pr.kv_lens)]).to(bi_device)
    assert_same_bits(run_prefill_paged(pr, plan_kw=dict(custom_mask=mask))["out"], _fi_prefill_paged(pr, custom_mask=mask), "custom mask")


@pytest.mark.parametrize("fmt", [E4M3, "e4m3th", "nvfp4"], ids=["e4m3", "e4m3_token_head", "nvfp4"])
def test_lowbit_parity(bi_device, fmt):
    pr = Problem([3, 21, 1], [10, 1100, 5], kv_dtype=fmt, seed=113)
    fi_kw = dict(use_token_head_sf=True) if pr.token_head else {}
    if fi_kw:
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_workspace(bi_device), "NHD", batch_invariant=True)
        w.plan(
            pr.qo_indptr.to(bi_device),
            pr.kv_indptr.to(bi_device),
            pr.kv_indices.to(bi_device),
            pr.kv_last.to(bi_device),
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
            causal=True,
            use_token_head_sf=True,
            **_plan_kw(pr),
        )
        fi_out = w.run(pr.q, pr.cache(), kv_cache_sf=pr.cache_sf())
    else:
        fi_out = _fi_prefill_paged(pr)
    assert_same_bits(run_prefill_paged(pr)["out"], fi_out, f"{fmt} paged prefill")
    if not fi_kw:
        assert_same_bits(run_decode_last(pr)["out"], _fi_decode(pr), f"{fmt} decode")
