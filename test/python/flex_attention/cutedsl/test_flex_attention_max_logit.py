# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from collections import OrderedDict

import pytest
import torch

from cudnn.flex_attention import FlexAttentionFwd, create_mask_plan, flex_attn_func
from cudnn.flex_attention.runtime.arch import SUPPORTED_ARCHES

pytestmark = [pytest.mark.L1, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


@pytest.fixture(autouse=True)
def supported_arch():
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor not in SUPPORTED_ARCHES:
        pytest.skip("Flex Attention requires SM90, SM100, or SM103")


def _case(*, varlen=False, head_dim=64, dtype=torch.bfloat16, pack_gqa=True, variant=None, requires_grad=False):
    torch.manual_seed(1041)
    q_lengths = (137, 71) if varlen else (137, 137)
    k_lengths = (271, 163) if varlen else (271, 271)
    hq, hkv = 4, 2
    dv = 128 if head_dim == 192 else head_dim
    q_shape = (sum(q_lengths), hq, head_dim) if varlen else (2, q_lengths[0], hq, head_dim)
    k_shape = (sum(k_lengths), hkv, head_dim) if varlen else (2, k_lengths[0], hkv, head_dim)
    q = torch.randn(q_shape, device="cuda", dtype=dtype, requires_grad=requires_grad)
    k = torch.randn(k_shape, device="cuda", dtype=dtype, requires_grad=requires_grad)
    v = torch.randn((*k_shape[:-1], dv), device="cuda", dtype=dtype, requires_grad=requires_grad)
    # Per-head masks: include empty rows, a wholly empty head, and multiple KV tiles.
    ends = torch.cat([torch.arange(n, device="cuda", dtype=torch.int32).mul(3).clamp(max=nk) for n, nk in zip(q_lengths, k_lengths)])
    endpoints = ends.view(1, 1, -1).repeat(1 if pack_gqa else hq, 1, 1)
    if not pack_gqa:
        endpoints[0].zero_()
        endpoints[1, :, ::3] = 0
    kwargs = {}
    if varlen:
        kwargs = dict(
            cu_seqlens_q=torch.tensor((0, q_lengths[0], sum(q_lengths)), device="cuda", dtype=torch.int32),
            cu_seqlens_k=torch.tensor((0, k_lengths[0], sum(k_lengths)), device="cuda", dtype=torch.int32),
            max_seqlen_q=max(q_lengths),
            max_seqlen_k=max(k_lengths),
        )
    plan = create_mask_plan(endpoints, q, k, v, pack_gqa=pack_gqa, build_backward=requires_grad, _fwd_variant=variant, **kwargs)
    return q, k, v, plan, endpoints, q_lengths, k_lengths


def _reference(q, k, endpoints, q_lengths, k_lengths, scale, splits=None):
    q_flat = q.detach().reshape(-1, q.shape[-2], q.shape[-1]).double()
    k_flat = k.detach().reshape(-1, k.shape[-2], k.shape[-1]).double()

    def boundaries(axis, b, n):
        cuts = [] if axis is None else (axis[b] if axis.ndim == 2 else axis).tolist()
        return [0, *(min(c, n) for c in cuts), n]

    q_cuts, k_cuts = splits or (None, None)
    shape = (len(boundaries(q_cuts, 0, 0)) - 1, len(boundaries(k_cuts, 0, 0)) - 1, q.shape[-2])
    result = torch.full(shape, -torch.inf, dtype=torch.float64, device=q.device)
    qo = ko = 0
    for b, (nq, nk) in enumerate(zip(q_lengths, k_lengths)):
        keys = k_flat[ko : ko + nk].repeat_interleave(q.shape[-2] // k.shape[-2], dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_flat[qo : qo + nq], keys) * scale
        cols = torch.arange(nk, device=q.device)[None, None, :]
        ends = endpoints[:, :, qo : qo + nq, None]
        visible = cols < ends[:, 0]
        for i in range(1, ends.shape[1], 2):
            visible |= (cols >= ends[:, i]) & (cols < ends[:, i + 1])
        scores.masked_fill_(~visible, -torch.inf)
        qs, ks = boundaries(q_cuts, b, nq), boundaries(k_cuts, b, nk)
        for u, (lo, hi) in enumerate(zip(qs, qs[1:])):
            for v, (left, right) in enumerate(zip(ks, ks[1:])):
                if lo < hi and left < right:
                    result[u, v] = torch.maximum(result[u, v], scores[:, lo:hi, left:right].amax(dim=(1, 2)))
        qo += nq
        ko += nk
    return result.float() if splits is not None else result[0, 0].float()


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("pack_gqa", [False, True])
@pytest.mark.parametrize(
    "head_dim,variant,dtype",
    [
        (64, "qstage1_1cta", torch.float16),
        (128, "qstage2_1cta", torch.bfloat16),
        (192, "qstage1_2cta", torch.bfloat16),
        (256, "qstage1_1cta", torch.float16),
        (256, "qstage1_2cta", torch.bfloat16),
    ],
)
def test_max_logit_matches_masked_reference(varlen, pack_gqa, head_dim, variant, dtype):
    if torch.cuda.get_device_capability()[0] == 9:
        if variant != "qstage1_1cta":
            pytest.skip("SM100-specific forward variant")
        variant = None
    if head_dim == 256 and pack_gqa and torch.cuda.get_device_capability()[0] == 10:
        pytest.skip("SM100 hd256 requires unpacked GQA")
    case = _case(varlen=varlen, head_dim=head_dim, dtype=dtype, pack_gqa=pack_gqa, variant=variant)
    q, k, v, plan, endpoints, q_lengths, k_lengths = case
    for scale in (1 / math.sqrt(head_dim), 0.0):
        reference = _reference(q, k, endpoints, q_lengths, k_lengths, scale)
        for return_lse in (False, True):
            result = flex_attn_func(q, k, v, mask_plan=plan, softmax_scale=scale, return_lse=return_lse, return_max_logit=True)
            max_logit = result[-1]
            assert max_logit.shape == (q.shape[-2],)
            assert max_logit.dtype == torch.float32
            assert not max_logit.requires_grad
            torch.testing.assert_close(max_logit, reference, atol=1e-4, rtol=1e-4)
            if scale != 0:
                baseline = flex_attn_func(q, k, v, mask_plan=plan, softmax_scale=scale)
                torch.testing.assert_close(result[0], baseline, atol=5e-3, rtol=5e-3)


def test_max_logit_preallocated_stream_capture_and_reuse(monkeypatch):
    q, k, v, plan, endpoints, q_lengths, k_lengths = _case()
    out = torch.empty_like(q)
    maximum = torch.empty((q.shape[-2],), dtype=torch.float32, device=q.device)
    api = FlexAttentionFwd(q, k, v, out, plan, sample_max_logit=maximum)
    api.check_support()
    api.compile()
    workspace = torch.empty((api.workspace_size,), dtype=torch.uint8, device=q.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def execute():
        api.execute(q, k, v, out, plan, workspace=workspace, current_stream=stream, max_logit_tensor=maximum)

    execute()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        execute()
    # A high stale value must not survive the reduction on a reused output buffer.
    maximum.fill_(float("inf"))
    q.mul_(0.25)
    graph.replay()
    torch.cuda.synchronize()
    reference = _reference(q, k, endpoints, q_lengths, k_lengths, 1 / math.sqrt(q.shape[-1]))
    torch.testing.assert_close(maximum, reference, atol=1e-4, rtol=1e-4)

    def unexpected(*args, **kwargs):
        raise AssertionError("execute must not allocate or compile")

    import cudnn.flex_attention.execution as execution

    with monkeypatch.context() as patch:
        for name in ("empty", "zeros", "empty_like", "zeros_like"):
            original = getattr(torch, name)

            def checked_allocation(*args, _original=original, **kwargs):
                result = _original(*args, **kwargs)
                if result.is_cuda:
                    unexpected()
                return result

            patch.setattr(torch, name, checked_allocation)
        patch.setattr(execution, "_compile_flex_attn_fwd", unexpected)
        torch.cuda.set_sync_debug_mode("error")
        try:
            execute()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    stream.synchronize()
    torch.testing.assert_close(maximum, reference, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("bad_output", ["shape", "dtype", "stride"])
def test_max_logit_descriptor_validation(bad_output):
    q, k, v, plan, *_ = _case()
    maximum = torch.empty((4,), device=q.device, dtype=torch.float32)
    if bad_output == "shape":
        maximum = maximum.view(2, 2)
    elif bad_output == "dtype":
        maximum = maximum.half()
    else:
        maximum = torch.empty((8,), device=q.device, dtype=torch.float32)[::2]
    api = FlexAttentionFwd(q, k, v, torch.empty_like(q), plan, sample_max_logit=maximum)
    with pytest.raises(ValueError, match="max_logit"):
        api.check_support()


def test_max_logit_runtime_presence_and_scale_validation():
    q, k, v, plan, *_ = _case()
    out = torch.empty_like(q)
    maximum = torch.empty((4,), device=q.device, dtype=torch.float32)
    for enabled in (False, True):
        api = FlexAttentionFwd(q, k, v, out, plan, sample_max_logit=maximum if enabled else None)
        api.compile()
        workspace = torch.empty((api.workspace_size,), dtype=torch.uint8, device=q.device)
        with pytest.raises(ValueError, match="max_logit presence"):
            api.execute(q, k, v, out, plan, workspace=workspace, max_logit_tensor=None if enabled else maximum)
        if enabled:
            with pytest.raises(ValueError, match="non-negative"):
                api.execute(q, k, v, out, plan, workspace=workspace, max_logit_tensor=maximum, softmax_scale=-0.5)


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("partitioned", [False, True], ids=["global", "split"])
def test_max_logit_does_not_change_backward(varlen, partitioned):
    q, k, v, plan, *_ = _case(varlen=varlen, requires_grad=True, pack_gqa=False)
    splits = (q.new_tensor([25], dtype=torch.int32), q.new_tensor([7, 129], dtype=torch.int32)) if partitioned else None
    out, lse, maximum = flex_attn_func(q, k, v, mask_plan=plan, return_lse=True, return_max_logit=True, max_logit_splits=splits)
    assert maximum.grad_fn is None and not maximum.requires_grad
    dout, dlse = torch.randn_like(out), torch.randn_like(lse)
    actual = torch.autograd.grad((out, lse), (q, k, v), (dout, dlse))
    out, lse = flex_attn_func(q, k, v, mask_plan=plan, return_lse=True)
    expected = torch.autograd.grad((out, lse), (q, k, v), (dout, dlse))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("empty", [False, True])
def test_max_logit_signed_scores_and_fully_masked_attention(empty):
    q = torch.ones((2, 65, 4, 64), dtype=torch.bfloat16, device="cuda")
    k = torch.full((2, 257, 2, 64), -2.0, dtype=q.dtype, device=q.device)
    v = torch.ones_like(k)
    # Mask out a large positive score: the signed maximum must stay negative.
    k[:, -1].fill_(100.0)
    endpoints = torch.full((1, 1, 130), 0 if empty else 256, dtype=torch.int32, device=q.device)
    plan = create_mask_plan(endpoints, q, k, v, build_backward=False)
    for scale in (0.25, 0.0):
        out, maximum = flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, softmax_scale=scale)
        expected = torch.full_like(maximum, -torch.inf if empty else -128.0 * scale)
        torch.testing.assert_close(maximum, expected, atol=0, rtol=0)
        if empty:
            torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)


@pytest.mark.parametrize("return_max_logit", [False, True])
def test_qstage2_empty_tile_clears_nan_tmem(return_max_logit):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Q-stage 2 is an SM100/SM103 pipeline")
    q = torch.ones((2, 137, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.ones((2, 271, 2, 128), device=q.device, dtype=q.dtype)
    v = torch.ones_like(k)
    ends = torch.full((1, 1, 274), 271, device=q.device, dtype=torch.int32)
    options = dict(pack_gqa=False, build_backward=False, _fwd_variant="qstage2_1cta")
    full = create_mask_plan(ends, q, k, v, **options)
    empty = create_mask_plan(torch.zeros_like(ends), q, k, v, **options)
    kwargs = dict(return_max_logit=True) if return_max_logit else {}
    # TMEM survives CTA reuse. Multiplying its old NaNs by zero cannot clear it.
    v.fill_(float("nan"))
    flex_attn_func(q, k, v, mask_plan=full, **kwargs)
    v.fill_(1)
    result = flex_attn_func(q, k, v, mask_plan=empty, **kwargs)
    out = result[0] if return_max_logit else result
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)
    if return_max_logit:
        assert torch.isneginf(result[1]).all()


@pytest.mark.parametrize("head_dim,variant", [(64, "qstage1_1cta"), (128, "qstage2_1cta"), (192, "qstage1_2cta"), (256, "qstage1_1cta"), (256, "qstage1_2cta")])
@pytest.mark.parametrize("varlen", [False, True])
def test_max_logit_splits_reference(head_dim, variant, varlen):
    if torch.cuda.get_device_capability()[0] == 9:
        if variant != "qstage1_1cta":
            pytest.skip("SM100-specific forward variant")
        variant = None
    q, k, v, _, endpoints, ql, kl = _case(varlen=varlen, head_dim=head_dim, pack_gqa=False, variant=variant)
    # Include a gap between two visible intervals and a fully masked head.
    endpoints = torch.cat((endpoints.clamp(max=23), endpoints.clamp(max=129), endpoints), dim=1)
    options = {}
    if varlen:

        def prefix(lengths):
            return torch.tensor([0, lengths[0], sum(lengths)], device=q.device, dtype=torch.int32)

        options = dict(cu_seqlens_q=prefix(ql), cu_seqlens_k=prefix(kl), max_seqlen_q=max(ql), max_seqlen_k=max(kl))
    plan = create_mask_plan(endpoints, q, k, v, pack_gqa=False, build_backward=False, _fwd_variant=variant, **options)
    cut = torch.tensor([[63], [139]], device=q.device, dtype=torch.int32)
    cases = [
        (cut.new_tensor([65]), cut),
        (cut, cut.new_tensor([0, 17, 17, 65, 129, 400])),
        (None, cut.new_tensor([23])),
        (cut.new_tensor([37]), None),
        (cut[:, :0], cut.new_empty(0)),
        (None, None),
    ]
    for splits in cases:
        for scale in (0.0, 0.25):
            out, lse, actual = flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, return_lse=True, max_logit_splits=splits, softmax_scale=scale)
            expected = _reference(q, k, endpoints, ql, kl, scale, splits)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            assert not actual.requires_grad
            if scale:
                baseline, baseline_lse, maximum = flex_attn_func(q, k, v, mask_plan=plan, return_lse=True, return_max_logit=True, softmax_scale=scale)
                torch.testing.assert_close(actual.amax(dim=(0, 1)), maximum, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(out, baseline, atol=5e-3, rtol=5e-3)
                torch.testing.assert_close(lse, baseline_lse, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("visible_keys", [256, 231], ids=["full", "masked"])
def test_single_cut_inside_score_tile(visible_keys):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("This case selects a Blackwell forward kernel")
    n, heads, dim = 256, 2, 64
    q = torch.zeros((1, n, heads, dim), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    q[:, :65, :, 0], q[:, 65:, :, 0] = 1, 2
    ramp = torch.arange(-128, 128, device=q.device, dtype=q.dtype)
    k[0, :, 0, 0], k[0, :, 1, 0] = ramp, -ramp
    endpoints = torch.full((1, 1, n), visible_keys, device=q.device, dtype=torch.int32)
    plan = create_mask_plan(endpoints, q, k, v, build_backward=False, _fwd_variant="qstage1_2cta")

    # Opposite slopes expose the exact column chosen on either side of the cut.
    q_cut = q.new_tensor([65], dtype=torch.int32)
    for offset in (1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127):
        splits = (q_cut, q_cut.new_tensor([128 + offset]))
        _, maximum = flex_attn_func(q, k, v, mask_plan=plan, softmax_scale=0.125, return_max_logit=True, max_logit_splits=splits)
        expected = _reference(q, k, endpoints, [n], [n], 0.125, splits)
        torch.testing.assert_close(maximum, expected, atol=0, rtol=0)


@pytest.mark.parametrize("k_cuts", [[17, 17, 65], [0, 13, 17, 17, 65, 129, 400]])
def test_partitioned_maxima_with_packed_heads(k_cuts):
    q, k, v, plan, endpoints, q_lengths, k_lengths = _case(varlen=True, pack_gqa=True)
    # A boundary inside a warp separates lanes that own the same query head.
    q_cuts = torch.tensor([[3, 41], [1, 9]], device=q.device, dtype=torch.int32)
    splits = (q_cuts, q_cuts.new_tensor(k_cuts))
    _, maxima = flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, max_logit_splits=splits)
    expected = _reference(q, k, endpoints, q_lengths, k_lengths, 1 / math.sqrt(q.shape[-1]), splits)
    torch.testing.assert_close(maxima, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("axis", ["q", "k"])
def test_max_logit_per_sample_single_cut_cold_compile(axis, monkeypatch):
    from cudnn.flex_attention import dispatch, execution

    q, k, v, plan, endpoints, q_lengths, k_lengths = _case(varlen=True)
    cuts = torch.tensor([[23, 69]], device=q.device, dtype=torch.int32).T
    assert cuts.is_contiguous() and cuts.stride() == (1, 2)
    splits = (cuts, None) if axis == "q" else (None, cuts)

    # A cached kernel would bypass descriptor construction for the transposed view.
    monkeypatch.setattr(execution, "_FWD_CACHE", OrderedDict())
    monkeypatch.setattr(dispatch._flex_attn_fwd, "compile_cache", {})
    _, maxima = flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, max_logit_splits=splits)
    expected = _reference(q, k, endpoints, q_lengths, k_lengths, 1 / math.sqrt(q.shape[-1]), splits)
    torch.testing.assert_close(maxima, expected, atol=1e-4, rtol=1e-4)


def test_max_logit_splits_graph_replay(monkeypatch):
    q, k, v, plan, ends, ql, kl = _case(varlen=True, head_dim=64, pack_gqa=True)
    qcuts = torch.tensor([17], dtype=torch.int32, device=q.device)
    kcuts = torch.tensor([[17, 31]], dtype=torch.int32, device=q.device).T
    splits = (qcuts, kcuts)
    maxima = torch.empty((2, 2, q.shape[-2]), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    api = FlexAttentionFwd(q, k, v, out, plan, sample_max_logit=maxima, sample_max_logit_splits=splits)
    api.compile()
    workspace = torch.empty(api.workspace_size, device=q.device, dtype=torch.uint8)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def execute(cuts=splits):
        api.execute(q, k, v, out, plan, workspace=workspace, current_stream=stream, max_logit_tensor=maxima, max_logit_splits=cuts)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("execution with new cut points recompiled the kernel")

    monkeypatch.setattr("cudnn.flex_attention.execution._compile_flex_attn_fwd", unexpected_compile)
    replacements = (qcuts + 42, kcuts + 91)
    stream.wait_stream(torch.cuda.current_stream())
    execute(replacements)
    torch.cuda.current_stream().wait_stream(stream)
    expected = _reference(q, k, ends, ql, kl, 1 / math.sqrt(q.shape[-1]), replacements)
    torch.testing.assert_close(maxima, expected, atol=1e-4, rtol=1e-4)
    stream.wait_stream(torch.cuda.current_stream())
    execute()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            execute()
        for boundary in (112, 0):
            qcuts.fill_(boundary)
            kcuts.fill_(boundary)
            maxima.fill_(torch.inf)
            graph.replay()
            expected = _reference(q, k, ends, ql, kl, 1 / math.sqrt(q.shape[-1]), splits)
            torch.testing.assert_close(maxima, expected, atol=1e-4, rtol=1e-4)
    finally:
        graph.reset()


def test_max_logit_splits_validation():
    q, k, v, plan, *_ = _case()
    cut = torch.zeros(1, device=q.device, dtype=torch.int32)
    with pytest.raises(ValueError, match="max_logit"):
        flex_attn_func(q, k, v, mask_plan=plan, max_logit_splits=(cut, cut))
    for cuts in ([1], [], (1,)):
        with pytest.raises(TypeError, match="q_splits"):
            flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, max_logit_splits=(cuts, cut))
        with pytest.raises(TypeError, match="k_splits"):
            flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, max_logit_splits=(cut, cuts))
    for invalid in (
        torch.zeros(1, device="cpu", dtype=torch.int32),
        torch.zeros(1, device=q.device),
        torch.zeros(3, 1, device=q.device, dtype=torch.int32),
        torch.arange(6, device=q.device, dtype=torch.int32)[::2],
    ):
        with pytest.raises(ValueError, match="k_splits"):
            flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, max_logit_splits=(None, invalid))


def test_max_logit_splits_disjoint_sparse_blocks():
    # Whole K tiles between the first interval and the last one are absent from the plan.
    q = torch.ones((1, 139, 2, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.full((1, 701, 1, 64), 100.0, device=q.device, dtype=q.dtype)
    k[:, :128].fill_(-2.0)
    k[:, 641:699].fill_(-1.0)
    v = torch.ones_like(k)
    endpoints = torch.tensor([128, 641, 699], device=q.device, dtype=torch.int32).view(1, 3, 1).expand(1, 3, q.shape[1]).contiguous()
    plan = create_mask_plan(endpoints, q, k, v, build_backward=False)
    q_cut = q.new_tensor([73], dtype=torch.int32)
    for cuts, values in (([512], [-16.0, -8.0]), ([128, 640, 641, 699], [-16.0, -torch.inf, -torch.inf, -8.0, -torch.inf])):
        _, maxima = flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True, max_logit_splits=(q_cut, q_cut.new_tensor(cuts)))
        reference = torch.tensor(values, device=q.device).view(1, -1, 1).expand(2, -1, 2)
        torch.testing.assert_close(maxima, reference, atol=0, rtol=0)
