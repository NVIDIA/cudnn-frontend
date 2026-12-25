# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch
from determinism_utils import assert_bitwise, assert_replays

from cudnn.flex_attention import FlexAttentionBwd, FlexAttentionFwd, create_mask_plan, flex_attn_func
from cudnn.flex_attention.runtime.arch import SUPPORTED_ARCHES


def _current_arch() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def _require_supported_arch() -> int:
    arch = _current_arch()
    if arch not in SUPPORTED_ARCHES:
        pytest.skip("Flex Attention requires SM90, SM100, or SM103")
    return arch


def _make_intervals_mask(endpoints: torch.Tensor, seqlen_k: int) -> torch.Tensor:
    """Materialize boolean [Hmask, total_q, Sk] visibility mask from odd nfunc endpoints."""
    hmask, nfunc, total_q = endpoints.shape
    k_idx = torch.arange(seqlen_k, device=endpoints.device, dtype=torch.int32)[None, None, :]
    mask = k_idx < endpoints[:, 0, :, None]
    for idx in range(1, nfunc, 2):
        lo = endpoints[:, idx, :, None]
        hi = endpoints[:, idx + 1, :, None]
        mask = mask | ((k_idx >= lo) & (k_idx < hi))
    return mask


def _fixed_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    endpoints: torch.Tensor,
    dout: torch.Tensor,
    dlse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seqlen_q, num_q_heads, head_dim = q.shape
    seqlen_k = k.shape[1]
    group = num_q_heads // k.shape[2]
    q_ref = q.detach().float().requires_grad_()
    k_ref = k.detach().float().requires_grad_()
    v_ref = v.detach().float().requires_grad_()
    k_exp = k_ref.repeat_interleave(group, dim=2)
    v_exp = v_ref.repeat_interleave(group, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q_ref, k_exp) / math.sqrt(head_dim)
    vis = _make_intervals_mask(endpoints, seqlen_k).view(endpoints.shape[0], batch, seqlen_q, seqlen_k).permute(1, 0, 2, 3)
    if vis.shape[1] == 1:
        vis = vis.expand(batch, num_q_heads, seqlen_q, seqlen_k)
    scores = scores.masked_fill(~vis, float("-inf"))
    has_any = vis.any(dim=-1, keepdim=True)
    lse_ref = torch.logsumexp(scores, dim=-1)
    safe_scores = torch.where(has_any, scores, torch.zeros_like(scores))
    probs = torch.where(has_any, torch.softmax(safe_scores, dim=-1), torch.zeros_like(scores))
    out_ref = torch.einsum("bhqk,bkhd->bqhd", probs, v_exp)
    if dlse is not None:
        loss = (out_ref * dout.float()).sum() + (torch.where(has_any.squeeze(-1), lse_ref, torch.zeros_like(lse_ref)) * dlse.float()).sum()
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(loss, (q_ref, k_ref, v_ref))
    else:
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.float())
    return out_ref, lse_ref, dq_ref, dk_ref, dv_ref


def _varlen_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    endpoints: torch.Tensor,
    q_lengths: tuple[int, ...],
    k_lengths: tuple[int, ...],
    dout: torch.Tensor,
    dlse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    group = num_q_heads // k.shape[1]
    q_ref = q.detach().float().requires_grad_()
    k_ref = k.detach().float().requires_grad_()
    v_ref = v.detach().float().requires_grad_()
    out_parts = []
    lse_parts = []
    q_off = 0
    k_off = 0
    for q_len, k_len in zip(q_lengths, k_lengths):
        q_s = q_ref[q_off : q_off + q_len]
        k_s = k_ref[k_off : k_off + k_len].repeat_interleave(group, dim=1)
        v_s = v_ref[k_off : k_off + k_len].repeat_interleave(group, dim=1)
        ep_s = endpoints[:, :, q_off : q_off + q_len]
        vis = _make_intervals_mask(ep_s, k_len)
        if vis.shape[0] == 1:
            vis = vis.expand(num_q_heads, q_len, k_len)
        scores = torch.einsum("qhd,khd->hqk", q_s, k_s) / math.sqrt(head_dim)
        scores = scores.masked_fill(~vis, float("-inf"))
        has_any = vis.any(dim=-1, keepdim=True)
        lse_s = torch.logsumexp(scores, dim=-1)
        safe_scores = torch.where(has_any, scores, torch.zeros_like(scores))
        probs = torch.where(has_any, torch.softmax(safe_scores, dim=-1), torch.zeros_like(scores))
        out_parts.append(torch.einsum("hqk,khd->qhd", probs, v_s))
        lse_parts.append(lse_s)
        q_off += q_len
        k_off += k_len
    out_ref = torch.cat(out_parts, dim=0)
    lse_ref = torch.cat(lse_parts, dim=1)
    if dlse is not None:
        finite_lse = torch.where(torch.isfinite(lse_ref), lse_ref, torch.zeros_like(lse_ref))
        loss = (out_ref * dout.float()).sum() + (finite_lse * dlse.float()).sum()
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(loss, (q_ref, k_ref, v_ref))
    else:
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.float())
    return out_ref, lse_ref, dq_ref, dk_ref, dv_ref


def _make_causal_endpoints(batch: int, seqlen_q: int, seqlen_k: int, device: torch.device) -> torch.Tensor:
    row = torch.arange(1, seqlen_q + 1, device=device, dtype=torch.int32).clamp(max=seqlen_k)
    return row.repeat(batch).view(1, 1, batch * seqlen_q).contiguous()


def _make_multi_interval_endpoints(q_lengths: tuple[int, ...], k_lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Build nfunc=3 (prefix sink + sliding window) endpoints that leave empty KV tiles."""
    parts = []
    for q_len, k_len in zip(q_lengths, k_lengths):
        q_idx = torch.arange(q_len, device=device, dtype=torch.int32)
        f0 = torch.minimum(q_idx + 1, torch.full_like(q_idx, min(16, k_len)))
        f2 = (q_idx + 1).clamp(max=min(k_len, max(16, k_len - 32)))
        f1 = torch.maximum(f0, (f2 - 48).clamp(min=0))
        parts.append(torch.stack((f0, f1, f2), dim=0))
    return torch.cat(parts, dim=1).unsqueeze(0).contiguous()


def _assert_bitwise_equal(first: torch.Tensor, second: torch.Tensor) -> None:
    assert first.shape == second.shape
    assert first.dtype == second.dtype
    assert torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8))


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    ("dtype", "hq", "hkv", "head_dim", "head_dim_v", "seqlen_q", "seqlen_k", "deterministic", "with_dlse"),
    [
        pytest.param(torch.bfloat16, 8, 2, 128, 128, 257, 260, False, True, marks=pytest.mark.L0, id="bf16_g4_d128_dlse"),
        pytest.param(torch.float16, 16, 2, 128, 128, 193, 256, False, False, marks=pytest.mark.L1, id="fp16_g8_d128"),
        pytest.param(torch.bfloat16, 8, 4, 64, 64, 131, 135, False, True, marks=pytest.mark.L1, id="bf16_g2_d64_dlse"),
        pytest.param(torch.bfloat16, 8, 2, 192, 128, 130, 260, False, False, marks=pytest.mark.L1, id="bf16_g4_d192_dv128"),
        pytest.param(torch.bfloat16, 8, 2, 72, 72, 130, 130, False, False, marks=pytest.mark.L1, id="bf16_g4_d72"),
        pytest.param(torch.bfloat16, 8, 2, 128, 128, 257, 260, True, False, marks=pytest.mark.L0, id="bf16_g4_d128_det"),
    ],
)
def test_pack_gqa_bwd_fixed_matches_fp32_reference(dtype, hq, hkv, head_dim, head_dim_v, seqlen_q, seqlen_k, deterministic, with_dlse):
    arch = _require_supported_arch()
    if arch == 90 and head_dim != head_dim_v:
        pytest.skip("SM90 GQA backward requires head_dim == head_dim_v")

    torch.manual_seed(3101)
    batch = 2
    q = (0.5 * torch.randn((batch, seqlen_q, hq, head_dim), device="cuda", dtype=dtype)).requires_grad_()
    k = (0.5 * torch.randn((batch, seqlen_k, hkv, head_dim), device="cuda", dtype=dtype)).requires_grad_()
    v = (0.5 * torch.randn((batch, seqlen_k, hkv, head_dim_v), device="cuda", dtype=dtype)).requires_grad_()
    dout = 0.5 * torch.randn((batch, seqlen_q, hq, head_dim_v), device="cuda", dtype=dtype)
    dlse = 0.25 * torch.randn((batch, hq, seqlen_q), device="cuda", dtype=torch.float32) if with_dlse else None
    endpoints = _make_causal_endpoints(batch, seqlen_q, seqlen_k, q.device)

    plan = create_mask_plan(endpoints, q, k, v, pack_gqa=(True if hq // hkv > 4 else None), build_backward=True)
    assert plan.metadata.bwd_pack_gqa is True

    out, lse = flex_attn_func(q, k, v, mask_plan=plan, return_lse=True, deterministic=deterministic)
    if with_dlse:
        loss = (out.float() * dout.float()).sum() + (lse * dlse).sum()
        dq, dk, dv = torch.autograd.grad(loss, (q, k, v))
    else:
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref = _fixed_reference(q, k, v, endpoints, dout, dlse)
    tol = 3e-2 if dtype == torch.float16 else 5e-2
    torch.testing.assert_close(out.float(), out_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(lse, lse_ref, atol=3e-2, rtol=3e-2)
    for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
        torch.testing.assert_close(actual.float(), reference, atol=tol, rtol=tol)

    if deterministic:
        out2 = flex_attn_func(q, k, v, mask_plan=plan, deterministic=True)
        dq2, dk2, dv2 = torch.autograd.grad(out2, (q, k, v), dout)
        for first, second in ((dq, dq2), (dk, dk2), (dv, dv2)):
            _assert_bitwise_equal(first, second)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    ("hq", "hkv", "deterministic"),
    [
        pytest.param(8, 2, False, marks=pytest.mark.L0, id="varlen_g4"),
        pytest.param(16, 2, False, marks=pytest.mark.L1, id="varlen_g8"),
        pytest.param(8, 2, True, marks=pytest.mark.L0, id="varlen_g4_det"),
    ],
)
def test_pack_gqa_bwd_varlen_matches_fp32_reference(hq, hkv, deterministic):
    _require_supported_arch()

    torch.manual_seed(3102)
    head_dim = 128
    q_lengths = (131, 65, 195)
    k_lengths = (160, 96, 280)
    q = (0.5 * torch.randn((sum(q_lengths), hq, head_dim), device="cuda", dtype=torch.bfloat16)).requires_grad_()
    k = (0.5 * torch.randn((sum(k_lengths), hkv, head_dim), device="cuda", dtype=torch.bfloat16)).requires_grad_()
    v = (0.5 * torch.randn((sum(k_lengths), hkv, head_dim), device="cuda", dtype=torch.bfloat16)).requires_grad_()
    dout = 0.5 * torch.randn_like(q)
    dlse = 0.25 * torch.randn((hq, sum(q_lengths)), device="cuda", dtype=torch.float32)

    cu_q = torch.tensor((0, *torch.cumsum(torch.tensor(q_lengths), 0).tolist()), device="cuda", dtype=torch.int32)
    cu_k = torch.tensor((0, *torch.cumsum(torch.tensor(k_lengths), 0).tolist()), device="cuda", dtype=torch.int32)
    endpoints = _make_multi_interval_endpoints(q_lengths, k_lengths, q.device)

    plan = create_mask_plan(
        endpoints,
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
        pack_gqa=(True if hq // hkv > 4 else None),
        build_backward=True,
    )
    assert plan.metadata.bwd_pack_gqa is True
    # Plan owns cloned prefixes and folded cu_seqlens_q_bwd; mutating caller tensors must not affect it.
    cu_q.zero_()
    cu_k.zero_()

    out, lse = flex_attn_func(q, k, v, mask_plan=plan, return_lse=True, deterministic=deterministic)
    loss = (out.float() * dout.float()).sum() + (lse * dlse).sum()
    dq, dk, dv = torch.autograd.grad(loss, (q, k, v))

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref = _varlen_reference(q, k, v, endpoints, q_lengths, k_lengths, dout, dlse)
    torch.testing.assert_close(out.float(), out_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(lse, lse_ref, atol=3e-2, rtol=3e-2)
    for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
        torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)

    if deterministic:
        out2, lse2 = flex_attn_func(q, k, v, mask_plan=plan, return_lse=True, deterministic=True)
        loss2 = (out2.float() * dout.float()).sum() + (lse2 * dlse).sum()
        dq2, dk2, dv2 = torch.autograd.grad(loss2, (q, k, v))
        for first, second in ((dq, dq2), (dk, dk2), (dv, dv2)):
            _assert_bitwise_equal(first, second)


@pytest.mark.L0
@pytest.mark.parametrize("sq, expected_packing", [(8159, True), (8184, False)])
def test_pack_gqa_bwd_padded_dq_bound(sq, expected_packing):
    from torch._subclasses.fake_tensor import FakeTensorMode

    _require_supported_arch()
    # Compact Q fits Int32 in both cases. Per-sequence tile padding can
    # push only the flattened, packed dQ accumulator over the limit.
    with FakeTensorMode():
        batch, sk = 512, 128
        q = torch.empty((batch * sq, 4, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.empty((batch * sk, 1, 128), dtype=q.dtype, device=q.device)
        mask = torch.full((1, 1, batch * sq), sk, dtype=torch.int32, device=q.device)
        offsets = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        kwargs = dict(cu_seqlens_q=offsets * sq, cu_seqlens_k=offsets * sk, max_seqlen_q=sq, max_seqlen_k=sk, build_backward=True)
        plan = create_mask_plan(mask, q, k, k, **kwargs)
        assert plan.metadata.pack_gqa
        assert plan.metadata.bwd_pack_gqa is expected_packing
        if not expected_packing:
            with pytest.raises(ValueError, match="pack_gqa=True.*dQ"):
                create_mask_plan(mask, q, k, k, pack_gqa=True, **kwargs)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    ("head_dim", "head_dim_v"),
    [
        pytest.param(48, 48, marks=pytest.mark.L0),
        pytest.param(64, 48, marks=pytest.mark.L1),
        pytest.param(48, 64, marks=pytest.mark.L1),
        pytest.param(64, 64, marks=pytest.mark.L1),
    ],
)
def test_pack_gqa_bwd_varlen_direct_stores(head_dim, head_dim_v):
    if _require_supported_arch() == 90:
        pytest.skip("The direct TMEM epilogue is specific to Blackwell")

    torch.manual_seed(3106)
    q = 0.5 * torch.randn((128, 4, head_dim), dtype=torch.bfloat16, device="cuda")
    k = 0.5 * torch.randn((128, 1, head_dim), dtype=q.dtype, device=q.device)
    v = 0.5 * torch.randn((128, 1, head_dim_v), dtype=q.dtype, device=q.device)
    dout = 0.5 * torch.randn((128, 4, head_dim_v), dtype=q.dtype, device=q.device)
    cu = torch.tensor([0, 128], dtype=torch.int32, device=q.device)
    endpoints = torch.full((1, 1, 128), 128, dtype=torch.int32, device=q.device)
    plan = create_mask_plan(endpoints, q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=128, max_seqlen_k=128, build_backward=True)
    assert plan.metadata.bwd_pack_gqa
    out, lse, *refs = _varlen_reference(q, k, v, endpoints, (128,), (128,), dout)
    sentinel = 1232
    grads = [torch.full_like(t, sentinel) for t in (q, k, v)]
    args = (q, k, v, out.to(q.dtype), dout, lse, *grads, plan)
    bwd = FlexAttentionBwd(*args)
    assert bwd.check_support()
    bwd.compile()
    workspace = torch.empty(bwd.workspace_size, dtype=torch.uint8, device=q.device)
    bwd.execute(*args, workspace=workspace)
    assert [torch.count_nonzero(g == sentinel).item() for g in grads] == [0, 0, 0]
    for actual, reference in zip(grads, refs):
        torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_pack_gqa_varlen_d48_determinism(dtype):
    if _require_supported_arch() == 90:
        pytest.skip("The direct TMEM epilogue is specific to Blackwell")

    torch.manual_seed(3107)
    lengths = (257, 37, 37, 0)
    samples = [tuple(0.5 * torch.randn((n, h, 48), device="cuda", dtype=dtype) for h in (4, 1, 1, 4)) for n in lengths]

    def run(order):
        sizes = [lengths[i] for i in order]
        q, k, v, dout = (torch.cat(parts) for parts in zip(*(samples[i] for i in order)))
        cu = torch.tensor([0, *sizes], device=q.device).cumsum(0, dtype=torch.int32)
        mask = torch.cat([torch.full((n,), n, device=q.device, dtype=torch.int32) for n in sizes]).view(1, 1, -1)
        plan = create_mask_plan(mask, q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(sizes), max_seqlen_k=max(sizes), build_backward=True)
        assert plan.metadata.bwd_pack_gqa
        inputs = (q.requires_grad_(), k.requires_grad_(), v.requires_grad_())
        out, lse = flex_attn_func(*inputs, mask_plan=plan, return_lse=True, deterministic=True)
        dq, dk, dv = torch.autograd.grad(out, inputs, dout)
        return {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv}

    expected = assert_replays(lambda: run((0,)))
    q, k, v, dout = samples[0]
    n = lengths[0]
    mask = torch.full((1, 1, n), n, dtype=torch.int32, device=q.device)
    refs = _varlen_reference(q, k, v, mask, (n,), (n,), dout)
    for name, ref in zip(("out", "lse", "dq", "dk", "dv"), refs):
        torch.testing.assert_close(expected[name].float(), ref, atol=5e-2, rtol=5e-2)
    for order in ((0, 1), (1, 0), (2, 0), (0, 3, 1, 0)):
        results = run(order)
        start = 0
        for i in order:
            if i == 0:
                sample = {name: value.narrow(1 if name == "lse" else 0, start, n) for name, value in results.items()}
                assert_bitwise(sample, expected, f"{order} at {start}")
            start += lengths[i]


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.L1
@pytest.mark.parametrize(
    ("hq", "hkv", "hmask", "pack_gqa"),
    [
        (8, 2, 8, None),  # head-dependent mask
        (6, 2, 1, None),  # non-power-of-two G=3
        (8, 2, 1, False),  # explicit opt-out
    ],
)
def test_pack_gqa_bwd_fallbacks_match_fp32_reference(hq, hkv, hmask, pack_gqa):
    _require_supported_arch()

    torch.manual_seed(3103)
    batch, seqlen, head_dim = 1, 160, 128
    q = (0.5 * torch.randn((batch, seqlen, hq, head_dim), device="cuda", dtype=torch.bfloat16)).requires_grad_()
    k = (0.5 * torch.randn((batch, seqlen, hkv, head_dim), device="cuda", dtype=torch.bfloat16)).requires_grad_()
    v = (0.5 * torch.randn((batch, seqlen, hkv, head_dim), device="cuda", dtype=torch.bfloat16)).requires_grad_()
    dout = 0.5 * torch.randn_like(q)
    base = torch.arange(1, seqlen + 1, device="cuda", dtype=torch.int32)
    if hmask == 1:
        endpoints = base.view(1, 1, seqlen).contiguous()
    else:
        rows = [base.clamp(max=max(16, seqlen - 8 * head)) for head in range(hmask)]
        endpoints = torch.stack(rows, dim=0).unsqueeze(1).contiguous()

    plan = create_mask_plan(endpoints, q, k, v, pack_gqa=pack_gqa, build_backward=True)
    assert plan.metadata.bwd_pack_gqa is False

    out = flex_attn_func(q, k, v, mask_plan=plan)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    _, _, dq_ref, dk_ref, dv_ref = _fixed_reference(q, k, v, endpoints, dout)
    for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
        torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.L1
@pytest.mark.parametrize("is_varlen", [False, True])
def test_pack_gqa_bwd_workspace_sync_plan_reuse_and_cuda_graph(is_varlen):
    _require_supported_arch()

    torch.manual_seed(3104)
    hq, hkv, head_dim = 8, 2, 128
    if is_varlen:
        q_lengths = (128, 192)
        k_lengths = (128, 256)
        q = 0.5 * torch.randn((sum(q_lengths), hq, head_dim), device="cuda", dtype=torch.bfloat16)
        k = 0.5 * torch.randn((sum(k_lengths), hkv, head_dim), device="cuda", dtype=torch.bfloat16)
        v = 0.5 * torch.randn((sum(k_lengths), hkv, head_dim), device="cuda", dtype=torch.bfloat16)
        cu_q = torch.tensor((0, q_lengths[0], sum(q_lengths)), device="cuda", dtype=torch.int32)
        cu_k = torch.tensor((0, k_lengths[0], sum(k_lengths)), device="cuda", dtype=torch.int32)
        ep1 = torch.cat([torch.arange(1, ql + 1, device="cuda", dtype=torch.int32).clamp(max=kl) for ql, kl in zip(q_lengths, k_lengths)]).view(1, 1, -1)
        ep2 = _make_multi_interval_endpoints(q_lengths, k_lengths, q.device)
        plan_kwargs = {"cu_seqlens_q": cu_q, "cu_seqlens_k": cu_k, "max_seqlen_q": max(q_lengths), "max_seqlen_k": max(k_lengths)}
        lse_shape = (hq, sum(q_lengths))
    else:
        batch, seqlen_q, seqlen_k = 2, 256, 256
        q = 0.5 * torch.randn((batch, seqlen_q, hq, head_dim), device="cuda", dtype=torch.bfloat16)
        k = 0.5 * torch.randn((batch, seqlen_k, hkv, head_dim), device="cuda", dtype=torch.bfloat16)
        v = 0.5 * torch.randn((batch, seqlen_k, hkv, head_dim), device="cuda", dtype=torch.bfloat16)
        ep1 = _make_causal_endpoints(batch, seqlen_q, seqlen_k, q.device)
        ep2 = torch.full_like(ep1, seqlen_k)
        plan_kwargs = {}
        lse_shape = (batch, hq, seqlen_q)

    plan_packed = create_mask_plan(ep1, q, k, v, pack_gqa=True, build_backward=True, **plan_kwargs)
    plan_packed_alt = create_mask_plan(ep2, q, k, v, pack_gqa=True, build_backward=True, **plan_kwargs)
    plan_native = create_mask_plan(ep1, q, k, v, pack_gqa=False, build_backward=True, **plan_kwargs)
    assert plan_packed.metadata.bwd_pack_gqa is True
    assert plan_native.metadata.bwd_pack_gqa is False

    out = torch.empty_like(q)
    lse = torch.empty(lse_shape, dtype=torch.float32, device="cuda")
    fwd = FlexAttentionFwd(q, k, v, out, plan_packed, lse)
    assert fwd.check_support()
    fwd.compile()
    fwd_ws = torch.empty((fwd.workspace_size,), dtype=torch.uint8, device="cuda")
    fwd.execute(q, k, v, out, plan_packed, lse, workspace=fwd_ws)

    do = 0.5 * torch.randn_like(out)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    bwd_packed = FlexAttentionBwd(q, k, v, out, do, lse, dq, dk, dv, plan_packed)
    assert bwd_packed.check_support()
    bwd_packed.compile()

    bwd_native = FlexAttentionBwd(q, k, v, out, do, lse, dq, dk, dv, plan_native)
    assert bwd_native.check_support()
    bwd_native.compile()

    # Virtual-row pack_gqa eliminates dk_accum and dv_accum from workspace.
    specs = {name: shape for name, shape, _ in bwd_packed._compiled_kernel.workspace_specs}
    assert specs["dk_accum"] is None
    assert specs["dv_accum"] is None
    assert bwd_packed.workspace_size < bwd_native.workspace_size

    ws = torch.empty((bwd_packed.workspace_size,), dtype=torch.uint8, device="cuda")
    # Zero D2H syncs during execute().
    torch.cuda.synchronize()
    previous_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        bwd_packed.execute(q, k, v, out, do, lse, dq, dk, dv, plan_packed, workspace=ws)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync_mode)
    torch.cuda.synchronize()

    if is_varlen:
        _, _, dq_ref, dk_ref, dv_ref = _varlen_reference(q, k, v, ep1, q_lengths, k_lengths, do)
    else:
        _, _, dq_ref, dk_ref, dv_ref = _fixed_reference(q, k, v, ep1, do)
    for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
        torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)

    # Plan reuse on same geometry with a different mask pattern.
    out_alt = torch.empty_like(q)
    lse_alt = torch.empty_like(lse)
    fwd.execute(q, k, v, out_alt, plan_packed_alt, lse_alt, workspace=fwd_ws)
    bwd_packed.execute(q, k, v, out_alt, do, lse_alt, dq, dk, dv, plan_packed_alt, workspace=ws)
    if is_varlen:
        _, _, dq_alt, dk_alt, dv_alt = _varlen_reference(q, k, v, ep2, q_lengths, k_lengths, do)
    else:
        _, _, dq_alt, dk_alt, dv_alt = _fixed_reference(q, k, v, ep2, do)
    for actual, reference in ((dq, dq_alt), (dk, dk_alt), (dv, dv_alt)):
        torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)

    # CUDA Graph capture and replay.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            bwd_packed.execute(q, k, v, out, do, lse, dq, dk, dv, plan_packed, workspace=ws)
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
                torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)
        do.mul_(0.5)
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
            torch.testing.assert_close(actual.float(), reference * 0.5, atol=5e-2, rtol=5e-2)
    finally:
        graph.reset()


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.L2
def test_pack_gqa_bwd_noncontiguous_bhsd_input():
    _require_supported_arch()

    torch.manual_seed(3105)
    batch, seqlen, hq, hkv, head_dim = 2, 160, 8, 2, 128
    q = (0.5 * torch.randn((batch, hq, seqlen, head_dim), device="cuda", dtype=torch.bfloat16)).transpose(1, 2).requires_grad_()
    k = (0.5 * torch.randn((batch, hkv, seqlen, head_dim), device="cuda", dtype=torch.bfloat16)).transpose(1, 2).requires_grad_()
    v = (0.5 * torch.randn((batch, hkv, seqlen, head_dim), device="cuda", dtype=torch.bfloat16)).transpose(1, 2).requires_grad_()
    dout = (0.5 * torch.randn((batch, hq, seqlen, head_dim), device="cuda", dtype=torch.bfloat16)).transpose(1, 2)
    endpoints = _make_causal_endpoints(batch, seqlen, seqlen, q.device)

    plan = create_mask_plan(endpoints, q, k, v, pack_gqa=True, build_backward=True)
    assert plan.metadata.bwd_pack_gqa is True

    out = flex_attn_func(q, k, v, mask_plan=plan)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    _, _, dq_ref, dk_ref, dv_ref = _fixed_reference(q, k, v, endpoints, dout)
    for actual, reference in ((dq, dq_ref), (dk, dk_ref), (dv, dv_ref)):
        torch.testing.assert_close(actual.float(), reference, atol=5e-2, rtol=5e-2)
