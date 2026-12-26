# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import inspect
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from test_utils import torch_fork_set_rng

from deepseek_sparse_attention.cutedsl.dsa_utils import (
    _require_sm100_indexer,
    _require_fp4_indexer,
    _require_sm90,
    _require_sm100 as _require_sm100_family,
    dsa_init,
    expand_mxfp8_scale,
    indexer_scale_format,
    make_empty_indexer_scale,
    make_random_indexer_input,
    pack_mxfp8_scales_thd,
    quantize_e2m1,
    quantize_fp8_1x128,
    with_dsa_indexer_forward_params,
)
from deepseek_sparse_attention.cutedsl.dsa_reference import (
    check_ref_compressed_topk,
    check_ref_indexer_forward,
    ref_indexer_forward,
)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_DSA_indexer_forward_api_is_split_from_top_k():
    try:
        from cudnn import DSA
        import cudnn.deepseek_sparse_attention as dsa
        import cudnn.deepseek_sparse_attention.indexer_forward as indexer_forward
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    dense_parameters = inspect.signature(DSA.indexer_forward_wrapper).parameters
    fused_parameters = inspect.signature(DSA.indexer_forward_top_k_wrapper).parameters
    compressed_only = {
        "top_k",
        "return_softmax",
        "softmax_out",
        "microbatch_rows",
        "topk_indices_global",
        "cand_buffer",
        "out_indices",
        "out_logits",
        "cand_batch_offsets",
        "deterministic",
    }

    assert compressed_only.isdisjoint(dense_parameters)
    assert "is_compressed_logits" not in dense_parameters
    assert "is_compressed_logits" not in fused_parameters
    assert tuple(fused_parameters)[:4] == ("q", "k", "w", "top_k")
    assert compressed_only <= fused_parameters.keys()
    assert "indexer_forward_top_k_wrapper" in dsa.__all__
    assert "indexer_forward_top_k_wrapper" in indexer_forward.__all__
    assert DSA.indexer_forward_top_k_wrapper is indexer_forward.indexer_forward_top_k_wrapper
    assert "IndexerForwardTopKPlan" in dsa.__all__
    assert "prepare_indexer_forward_top_k" in indexer_forward.__all__
    assert DSA.IndexerForwardTopKPlan is indexer_forward.IndexerForwardTopKPlan
    assert DSA.prepare_indexer_forward_top_k is indexer_forward.prepare_indexer_forward_top_k


@pytest.mark.L0
def test_DSA_prepared_indexer_plan_rejects_non_sm90_architecture():
    """Keep the first prepared plan restricted to its validated architecture."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() == (9, 0):
        pytest.skip("a non-SM90 CUDA device is required")
    from cudnn import DSA

    q = torch.empty((1, 64, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.empty((1, 1, 128), dtype=torch.bfloat16, device="cuda")
    w = torch.empty((1, 64), dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    offsets = torch.zeros(2, dtype=torch.int64, device="cuda")
    plan = DSA.IndexerForwardTopKPlan(q, k, w, cu, cu, offsets, top_k=1, max_seqlen_q=1, max_seqlen_k=1, max_candidate_count=0)
    with pytest.raises(RuntimeError, match="supports SM90 only"):
        plan.check_support()


def _allocate_inputs(cfg, weight_dtype=torch.bfloat16):
    b = cfg["b"]
    s_q = cfg["s_q"]
    s_k = cfg["s_kv"]
    d = cfg["head_dim"]
    qhpkv = cfg["qhead_per_kv_head"]
    h_kv = cfg["h_kv"]
    h_q = h_kv * qhpkv

    q = torch.randn(b, s_q, h_q, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(b, s_k, h_kv, d, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(b, s_q, h_q, dtype=torch.bfloat16, device="cuda")
    if weight_dtype == torch.float32:
        # A coherent sub-BF16 offset makes silent downcasting observable in scores.
        w = (w.abs() + 1).float() + 2**-10
    return q, k, w


def _require_sm100():
    from cudnn.tensor_adapter import has_tcgen05

    if not torch.cuda.is_available() or not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("SM100+ GPU required")


def _sm100_mqa_inputs(b, s_q, s_k, h_q=64, d=128):
    device = torch.device("cuda")
    q = torch.randn(b, s_q, h_q, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(b, s_k, 1, d, dtype=torch.bfloat16, device=device)
    w = torch.randn(b, s_q, h_q, dtype=torch.bfloat16, device=device)
    return q, k, w


@torch_fork_set_rng(seed=2026)
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["w-bf16", "w-fp32"])
@pytest.mark.parametrize(
    "s_q,s_k,h_q,ratio,offset",
    [
        pytest.param(17, 257, 32, 1, 257, marks=pytest.mark.L0, id="partial-tiles"),
        pytest.param(2049, 2053, 32, 1, 2053, marks=pytest.mark.L1, id="persistent-reuse"),
        pytest.param(17, 257, 64, 4, 0, marks=pytest.mark.L0, id="empty-causal-tiles"),
    ],
)
def test_DSA_indexer_forward_per_head_publication(s_q, s_k, h_q, ratio, offset, weight_dtype):
    """Run under racecheck: numerical parity alone does not detect an unordered W handoff."""
    _require_sm100_family()
    try:
        from cudnn import DSA
    except ImportError:
        return pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    q = torch.randn(1, s_q, h_q, 128, device="cuda", dtype=torch.bfloat16) / 128**0.5
    k = torch.randn(1, s_k, 1, 128, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(1, s_q, h_q, device="cuda", dtype=torch.float32) / h_q**0.5).to(weight_dtype)
    offsets = torch.full((1,), offset, device="cuda", dtype=torch.int32)

    # Bound the FP64 oracle's [B, Q, H, K] intermediates independently of the
    # persistent kernel workload. Chunk i starts at global query offset+i.
    expected = torch.empty(1, s_q, s_k, device="cuda", dtype=torch.float32)
    for first in range(0, s_q, 32):
        expected[:, first : first + 32] = ref_indexer_forward(
            q[:, first : first + 32],
            k,
            w[:, first : first + 32],
            ratio,
            q_causal_offsets=offsets + first,
            compute_dtype=torch.float64,
        )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        actual = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, q_causal_offsets=offsets)["scores"]
    torch.cuda.current_stream().wait_stream(side)
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=2e-5)

    repeated = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, q_causal_offsets=offsets)["scores"]
    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)

    w.neg_()
    changed = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, q_causal_offsets=offsets)["scores"]
    expected = torch.where(torch.isneginf(expected), expected, -expected)
    torch.testing.assert_close(changed, expected, atol=5e-5, rtol=2e-5)
    return None


def _allocation_count() -> int:
    torch.cuda.synchronize()
    return torch.cuda.memory_stats()["allocation.all.allocated"]


_PLACEHOLDER_POOL_NAMES = (
    "_denom_placeholder_cache",
    "_denom_placeholder_cache_lock",
    "_get_fwd_denom_placeholder",
    "_get_fwd_unified_denom_placeholder",
    "_return_output",
)


@pytest.mark.L0
@torch_fork_set_rng(seed=21)
def test_denom_slot_compiled_out(compile_allocates_nothing):
    """Forward compiles compute_lse=False with denom=None (Rule 8, R3): no module-level placeholder pool, no per-execute allocation."""
    _require_sm100()
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_forward import _compressed_top_k_sm100 as compressed_impl
        from cudnn.deepseek_sparse_attention.indexer_forward import _interface as dense_impl
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    for module in (dense_impl, compressed_impl):
        for name in _PLACEHOLDER_POOL_NAMES:
            assert not hasattr(module, name), f"{module.__name__}.{name} still exists"

    b, s_q, s_k, ratio = 1, 128, 512, 4
    q, k, w = _sm100_mqa_inputs(b, s_q, s_k)
    out = torch.empty(b, s_q, s_k, dtype=torch.float32, device=q.device)
    api = DSA.IndexerForward(q, k, w, out, ratio=ratio)
    assert api.check_support()
    compile_allocates_nothing(api)
    api.execute(q, k, w, out)  # the kernel compiles lazily on the first execute
    before = _allocation_count()
    for _ in range(3):
        api.execute(q, k, w, out)
    assert _allocation_count() == before
    check_ref_indexer_forward(q, k, w, out, ratio)


@pytest.mark.L0
@torch_fork_set_rng(seed=23)
def test_padded_out_is_bound_directly(compile_allocates_nothing):
    """S_k % 4 != 0: the (B, S_q, ceil4(S_k)) allocation is bound through its [..., :S_k] view; no staging, no copy-back, tail untouched."""
    _require_sm100()
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_forward import _interface as dense_impl
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    b, s_q, s_k, ratio = 2, 1000, 1001, 1
    s_k_padded = 1004
    q, k, w = _sm100_mqa_inputs(b, s_q, s_k)
    sentinel = 12345.0
    out = torch.full((b, s_q, s_k_padded), sentinel, dtype=torch.float32, device=q.device)
    api = DSA.IndexerForward(q, k, w, out, ratio=ratio)
    assert api.check_support()
    compile_allocates_nothing(api)
    api.execute(q, k, w, out)
    before = _allocation_count()
    for _ in range(3):
        api.execute(q, k, w, out)
    assert _allocation_count() == before
    check_ref_indexer_forward(q, k, w, out[..., :s_k], ratio)
    assert torch.equal(out[..., s_k:], torch.full_like(out[..., s_k:], sentinel))

    # The strict entry the plan binds: a contiguous (B, S_q, 1001) buffer has 4004-byte rows, not bindable; out is required.
    plain = torch.empty(b, s_q, s_k, dtype=torch.float32, device=q.device)
    with pytest.raises(ValueError, match="16-byte-aligned"):
        dense_impl._indexer_fwd_bound(q, k, w, ratio=ratio, out=plain)
    with pytest.raises(ValueError, match="requires out"):
        dense_impl._indexer_fwd_bound(q, k, w, ratio=ratio)

    # The convenience entry (imported by Megatron-LM without out=) keeps develop's torch-op contract.
    scores = dense_impl.indexer_fwd(q, k, w, ratio=ratio)
    assert scores.shape == (b, s_q, s_k) and scores.is_contiguous()
    check_ref_indexer_forward(q, k, w, scores, ratio)
    got = dense_impl.indexer_fwd(q, k, w, ratio=ratio, out=plain)
    assert got is plain and torch.equal(plain, scores), "an unbindable caller out is staged and copied back"

    scores = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio)["scores"]
    assert scores.shape == (b, s_q, s_k) and scores.is_contiguous(), "the wrapper's default result keeps the torch-op layout"
    check_ref_indexer_forward(q, k, w, scores, ratio)


@pytest.mark.L0
@torch_fork_set_rng(seed=29)
def test_wrapper_ragged_k_out_layouts():
    """S_k % 4 != 0 at the torch-op layer (the plan binds only a padded-stride view): the default result is
    contiguous; a caller's contiguous ``out`` is filled and returned (identity kept, staged + copied back);
    a caller's padded-stride view is bound directly; a wrong shape is refused; a non-default stream works."""
    _require_sm100()
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    b, s_q, s_k, ratio = 2, 64, 1001, 1
    q, k, w = _sm100_mqa_inputs(b, s_q, s_k)
    dev = q.device
    reference = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio)["scores"]
    assert reference.is_contiguous()
    check_ref_indexer_forward(q, k, w, reference, ratio)

    plain = torch.full((b, s_q, s_k), -7.0, dtype=torch.float32, device=dev)
    got = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, out=plain)["scores"]
    assert got is plain and torch.equal(plain, reference)

    padded = torch.full((b, s_q, 1004), -7.0, dtype=torch.float32, device=dev)
    view = padded[..., :s_k]
    got = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, out=view)["scores"]
    assert got is view and torch.equal(view, reference)
    assert torch.equal(padded[..., s_k:], torch.full_like(padded[..., s_k:], -7.0)), "the pad columns are never written"

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        strided_out = torch.empty(b, s_q, 2 * s_k, dtype=torch.float32, device=dev)[..., ::2]
        got = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, out=strided_out, stream=side.cuda_stream)["scores"]
    torch.cuda.synchronize()
    assert got is strided_out and torch.equal(strided_out, reference)

    with pytest.raises(ValueError, match="out must have shape"):
        DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, out=torch.empty(b, s_q, 1004, dtype=torch.float32, device=dev))


@pytest.mark.L0
@torch_fork_set_rng(seed=27)
def test_check_support_declines_non_unit_innermost_stride():
    """check_support() declines strided Q/K/W and a non-contiguous padded Out (Rule 2 / R5); the wrapper keeps its documented .contiguous() convenience."""
    _require_sm100()
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_forward import _interface as dense_impl
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    b, s_q, s_k, h_q, d, ratio = 1, 64, 256, 64, 128, 4
    q, k, w = _sm100_mqa_inputs(b, s_q, s_k, h_q=h_q, d=d)
    device = q.device
    out = torch.empty(b, s_q, s_k, dtype=torch.float32, device=device)

    q_t = torch.randn(b, s_q, d, h_q, dtype=torch.bfloat16, device=device).transpose(2, 3)
    k_t = torch.randn(b, d, s_k, 1, dtype=torch.bfloat16, device=device).permute(0, 2, 3, 1)
    w_t = torch.randn(b, h_q, s_q, dtype=torch.bfloat16, device=device).transpose(1, 2)
    for tensor, expected_shape in ((q_t, q.shape), (k_t, k.shape), (w_t, w.shape)):
        assert tensor.shape == expected_shape and tensor.stride(-1) != 1

    for args in ((q_t, k, w), (q, k_t, w), (q, k, w_t)):
        with pytest.raises(NotImplementedError, match="unit innermost stride"):
            DSA.IndexerForward(*args, out, ratio=ratio).check_support()
    out_strided = torch.empty(b, s_q, s_k + 4, dtype=torch.float32, device=device)[..., :s_k]
    with pytest.raises(NotImplementedError, match="contiguous"):
        DSA.IndexerForward(q, k, w, out_strided, ratio=ratio).check_support()

    with pytest.raises(ValueError, match="unit innermost stride"):
        dense_impl._indexer_fwd_bound(q_t, k, w, ratio=ratio, out=out)
    check_ref_indexer_forward(q_t, k, w, dense_impl.indexer_fwd(q_t, k, w, ratio=ratio), ratio)

    scores = DSA.indexer_forward_wrapper(q_t, k, w, ratio=ratio)["scores"]
    check_ref_indexer_forward(q_t, k, w, scores, ratio)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_dsa_indexer_forward_params
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["w-bf16", "w-fp32"])
def test_DSA_indexer_forward_wrapper(
    dtype,
    acc_dtype,
    head_dim,
    qhead_per_kv_head,
    ratio,
    request,
    weight_dtype,
    monkeypatch,
):
    try:
        from cudnn import DSA
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    cfg = dsa_init(
        request=request,
        dtype=dtype,
        acc_dtype=acc_dtype,
        head_dim=head_dim,
        qhead_per_kv_head=qhead_per_kv_head,
        ratio=ratio,
        s_q_default=256,
        s_kv_default=512,
        min_compute_capability=90,
    )
    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("Indexer forward requires Hopper or Blackwell")
    if torch.cuda.get_device_capability()[0] == 9 and qhead_per_kv_head < 16:
        pytest.skip("the SM90 indexer forward serves qhead_per_kv_head 16 / 32 / 64; the 4 / 8 groups are SM100-family cells")
    q, k, w = _allocate_inputs(cfg, weight_dtype)
    q_causal_offsets = torch.full((cfg["b"],), 4, dtype=torch.int32, device=q.device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    from cudnn.deepseek_sparse_attention.indexer_forward import _interface, _interface_sm90

    interface = _interface_sm90 if torch.cuda.get_device_capability()[0] == 9 else _interface
    monkeypatch.setattr(interface, "_compile_cache", {})
    other_dtype = torch.float32 if weight_dtype == torch.bfloat16 else torch.bfloat16
    # Exercise both cache-population orders at fixed Q/K shape, then reuse the first.
    for weights in (w, w.to(other_dtype), w):
        result = DSA.indexer_forward_wrapper(
            q,
            k,
            weights,
            ratio=ratio,
            qhead_per_kv_head=qhead_per_kv_head,
            q_causal_offsets=q_causal_offsets,
            stream=stream,
        )
        if not cfg["skip_ref"]:
            check_ref_indexer_forward(q, k, weights, result["scores"], ratio, q_causal_offsets=q_causal_offsets, compute_dtype=torch.float64)
    if weight_dtype == torch.float32 and not cfg["skip_ref"]:
        rounded = ref_indexer_forward(q, k, w.bfloat16(), ratio, q_causal_offsets=q_causal_offsets, compute_dtype=torch.float64)
        assert not torch.allclose(result["scores"], rounded, atol=1e-4, rtol=1e-4)


@pytest.mark.L0
@torch_fork_set_rng(seed=13)
def test_DSA_indexer_forward_wrapper_qh16_causal_block_boundary():
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    if major not in (9, 10):
        pytest.skip("Requires Hopper or Blackwell")
    sm90 = major == 9  # return_lse: only the SM90 dense path exposes LSE
    device = torch.device("cuda")
    b, s_q, s_k, h_q, h_kv, d = 1, 8, 128, 16, 1, 128
    ratio = 4
    q = torch.randn(b, s_q, h_q, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(b, s_k, h_kv, d, dtype=torch.bfloat16, device=device)
    w = torch.randn(b, s_q, h_q, dtype=torch.bfloat16, device=device)
    q_causal_offsets = torch.tensor([252], dtype=torch.int32, device=device)

    result = DSA.indexer_forward_wrapper(
        q,
        k,
        w,
        ratio=ratio,
        qhead_per_kv_head=h_q,
        q_causal_offsets=q_causal_offsets,
        return_lse=sm90,
    )
    scores = result["scores"]
    torch.cuda.synchronize()

    # The causal limit moves from 63 to 64 inside the CTA. In particular,
    # k=63 is masked for q=0..2, then becomes valid at q=3.
    assert bool(torch.isneginf(scores[0, :3, 63]).all())
    assert bool(torch.isfinite(scores[0, 3:, 63]).all())
    assert bool(torch.isneginf(scores[0, :7, 64]).all())
    assert bool(torch.isfinite(scores[0, 7, 64]))
    check_ref_indexer_forward(
        q,
        k,
        w,
        scores,
        ratio,
        q_causal_offsets=q_causal_offsets,
    )
    if not sm90:
        return
    scores_ref = ref_indexer_forward(
        q,
        k,
        w,
        ratio,
        q_causal_offsets=q_causal_offsets,
    )
    torch.testing.assert_close(
        result["lse"],
        torch.logsumexp(scores_ref, dim=-1),
        atol=5e-3,
        rtol=5e-3,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=5)
@pytest.mark.parametrize("h_q", [4, 64], ids=["qh4", "qh64"])
@pytest.mark.parametrize("precision", ["bf16", "mxfp8", "mxfp4", "nvfp4"])
def test_DSA_indexer_forward_wrapper_zero_key_query_tail(precision, h_q):
    """The geometry the trailing-query rule admits at its edge: a query shorter than one compressed block (S_q 3 at ratio 4)
    has NO compressed key yet (S_k 0). The dense wrapper returns the empty (B, S_q, 0) scores -- nothing to score, nothing
    compiled or launched, the empty buffer has no row stride to hold to the 16-byte rule -- the compressed top-k wrapper
    returns its padded result (-1 indices, -inf logits) for the same input, and one query token more (S_q 4 = a complete
    block with no key) is still refused by name."""
    DSA = pytest.importorskip("cudnn.deepseek_sparse_attention", reason="Environment not supported: cudnn[cutedsl] not installed").DSA
    _require_sm100_indexer(precision)
    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    device = "cuda"
    b, s_q, s_k, d, ratio, top_k = 1, 3, 0, 128, 4, 8

    def inputs(s, seed):
        q, _, q_scale_logical = make_random_indexer_input(precision, (b, s, h_q, d), device=device, seed=seed)
        w = torch.rand(b, s, h_q, dtype=torch.bfloat16, device=device)
        kwargs = {} if precision == "bf16" else dict(q_scale=scale_utils.pack_q_scale_bshd(q_scale_logical, qhead_per_kv_head=h_q))
        return q, w, kwargs

    k_full, _, _ = make_random_indexer_input(precision, (b, 1, 1, d), device=device, seed=7)
    k = k_full[:, :s_k].contiguous()
    common = dict(ratio=ratio, qhead_per_kv_head=h_q, precision=precision)
    if precision != "bf16":
        common["k_scale"] = make_empty_indexer_scale(precision, (b, s_k), d, device=device)

    q, w, q_kwargs = inputs(s_q, 11)
    scores = DSA.indexer_forward_wrapper(q, k, w, **common, **q_kwargs)["scores"]
    torch.cuda.synchronize()
    assert tuple(scores.shape) == (b, s_q, 0)
    assert scores.dtype == torch.float32 and scores.is_cuda

    topk = DSA.indexer_forward_top_k_wrapper(q, k, w, top_k=top_k, return_softmax=False, **common, **q_kwargs)
    torch.cuda.synchronize()
    assert tuple(topk["indices"].shape) == (b, s_q, top_k)
    assert bool((topk["indices"] == -1).all()) and bool(torch.isneginf(topk["logits"]).all())

    q4, w4, q4_kwargs = inputs(ratio, 13)
    with pytest.raises(ValueError, match=r"must be <= seqlen_k \* ratio \+ \(ratio - 1\)"):
        DSA.indexer_forward_wrapper(q4, k, w4, **common, **q4_kwargs)


@pytest.mark.L0
@torch_fork_set_rng(seed=14)
@pytest.mark.parametrize("h_q", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("ratio", [1, 4])
@pytest.mark.parametrize(
    "recompute,weight_dtype",
    [(False, torch.bfloat16), (False, torch.float32), (True, torch.bfloat16)],
    ids=["forward-w-bf16", "forward-w-fp32", "recompute-w-bf16"],
)
def test_DSA_indexer_forward_wrapper_thd_varlen_tails(h_q, ratio, recompute, weight_dtype):
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("Requires Hopper or Blackwell")
    if recompute and torch.cuda.get_device_capability()[0] == 9:
        pytest.skip("Dense score recompute declines THD on SM90 (BSHD-native kernel); see test_DSA_dense_score_recompute.py")
    if h_q < 16 and torch.cuda.get_device_capability()[0] == 9:
        pytest.skip("the SM90 indexer forward serves qhead_per_kv_head 16 / 32 / 64")
    device = torch.device("cuda")
    shapes = [(1, 1), (3, 7), (7, 67), (11, 70)]
    h_kv, d = 1, 128
    q_lengths = [s_q for s_q, _ in shapes]
    k_lengths = [s_k for _, s_k in shapes]
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(q_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    cu_seqlens_k = torch.tensor(
        [0, *torch.tensor(k_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    total_q, total_k = int(cu_seqlens_q[-1]), int(cu_seqlens_k[-1])
    q = torch.randn(total_q, h_q, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(total_k, h_kv, d, dtype=torch.bfloat16, device=device)
    w = torch.randn(total_q, h_q, dtype=torch.bfloat16, device=device)
    if weight_dtype == torch.float32:
        w = (w.abs() + 1).float() + 2**-10
    q_causal_offsets = torch.tensor(
        [0, 0, *[s_k * ratio - s_q for s_q, s_k in shapes[2:]]],
        dtype=torch.int32,
        device=device,
    )

    wrapper = DSA.dense_indexer_score_recompute_wrapper if recompute else DSA.indexer_forward_wrapper
    forward_lse = not recompute and torch.cuda.get_device_capability()[0] == 9
    options = {} if recompute else {"return_lse": forward_lse}
    result = wrapper(
        q,
        k,
        w,
        ratio=ratio,
        qhead_per_kv_head=h_q,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
        q_causal_offsets=q_causal_offsets,
        **options,
    )
    scores = result["out"] if recompute else result["scores"]
    lse = result["denom"] if recompute else result.get("lse")
    torch.cuda.synchronize()

    cu_q_host = cu_seqlens_q.tolist()
    cu_k_host = cu_seqlens_k.tolist()
    max_seqlen_k = max(k_lengths)
    for batch, (_, s_k) in enumerate(shapes):
        q0, q1 = cu_q_host[batch : batch + 2]
        k0, k1 = cu_k_host[batch : batch + 2]
        check_ref_indexer_forward(
            q[q0:q1].unsqueeze(0),
            k[k0:k1].unsqueeze(0),
            w[q0:q1].unsqueeze(0),
            scores[q0:q1, :s_k].unsqueeze(0),
            ratio,
            q_causal_offsets=q_causal_offsets[batch : batch + 1],
            compute_dtype=torch.float64,
        )
        scores_ref = ref_indexer_forward(
            q[q0:q1].unsqueeze(0),
            k[k0:k1].unsqueeze(0),
            w[q0:q1].unsqueeze(0),
            ratio,
            q_causal_offsets=q_causal_offsets[batch : batch + 1],
        ).squeeze(0)
        if lse is not None:
            torch.testing.assert_close(
                lse[q0:q1],
                torch.logsumexp(scores_ref, dim=-1),
                atol=5e-3,
                rtol=5e-3,
            )
        if s_k < max_seqlen_k:
            assert bool(torch.isneginf(scores[q0:q1, s_k:]).all())


@pytest.mark.L0
def test_DSA_indexer_forward_wrapper_mxfp8_requires_mqa():
    """Verify that MXFP8 indexer forward rejects non-MQA inputs."""
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    from cudnn.tensor_adapter import has_tcgen05

    if not torch.cuda.is_available() or not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("MXFP8 indexer forward requires SM100+")

    from cudnn.deepseek_sparse_attention.utils.sm100.mxfp8_scale_utils import make_scale_cu_seqlens_padded
    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    device = torch.device("cuda")
    b, s_q, s_k, h_q, h_kv, d = 1, 128, 32, 128, 2, 128
    qhead_per_kv_head = h_q // h_kv
    q = torch.zeros((b, s_q, h_q, d), dtype=torch.float8_e4m3fn, device=device)
    k = torch.zeros((b, s_k, h_kv, d), dtype=torch.float8_e4m3fn, device=device)
    w = torch.ones((b, s_q, h_q), dtype=torch.bfloat16, device=device)
    q_scale_logical = torch.ones((b, s_q, h_q, d // 32), device=device).to(torch.float8_e8m0fnu)
    k_scale_logical = torch.ones((b, s_k, h_kv, d // 32), device=device).to(torch.float8_e8m0fnu)
    q_scale = scale_utils.pack_q_scale_bshd(q_scale_logical, qhead_per_kv_head)
    k_scale = scale_utils.pack_k_scale_bshd(k_scale_logical)
    common = {
        "qhead_per_kv_head": qhead_per_kv_head,
        "precision": "mxfp8",
        "q_scale": q_scale,
        "k_scale": k_scale,
    }

    with pytest.raises(ValueError, match="requires n_heads_kv=1"):
        DSA.indexer_forward_wrapper(q, k, w, **common)

    cu_q = torch.tensor([0, s_q], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, s_k], dtype=torch.int32, device=device)
    cu_q_scale = make_scale_cu_seqlens_padded(cu_q, token_alignment=2)
    cu_k_scale = make_scale_cu_seqlens_padded(cu_k, token_alignment=128)
    with pytest.raises(ValueError, match="requires n_heads_kv=1"):
        DSA.indexer_forward_wrapper(
            q[0],
            k[0],
            w[0],
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=s_q,
            max_seqlen_k=s_k,
            cu_seqlens_q_scale_padded=cu_q_scale,
            cu_seqlens_k_scale_padded=cu_k_scale,
            **common,
        )


@torch_fork_set_rng(seed=21)
@pytest.mark.parametrize("precision", ["bf16", "mxfp8", "mxfp4", "nvfp4"])
@pytest.mark.parametrize(
    "qhead_per_kv_head,b_default,s_q_default,s_kv_default,ratio,offsets",
    [
        pytest.param(64, 1, 128, 128, 4, (16,), marks=pytest.mark.L0, id="qh64"),
        pytest.param(32, 1, 5, 128, 4, (16,), marks=pytest.mark.L0, id="qh32_query_tail"),
        pytest.param(32, 1, 5, 128, 1, (16,), marks=pytest.mark.L0, id="qh32_ratio1_query_tail"),
        # S_q = ratio * S_k + ratio - 1: the last ratio - 1 query rows trail the last complete block and see all S_k keys.
        pytest.param(64, 1, 131, 32, 4, (0,), marks=pytest.mark.L0, id="qh64_ratio4_query_past_last_block"),
        # Two batches exercise the packed-scale L index; batch 0 reaches the S_k=200 tail (one full, one partial KV block).
        pytest.param(64, 2, 64, 200, 1, (136, 100), marks=pytest.mark.L1, id="qh64_ratio1_b2_key_tail"),
        # Three KV blocks fill one split (one TMA barrier, three TMEM accumulators); 2.5 blocks leave a partial split.
        pytest.param(64, 1, 128, 384, 4, (1408,), marks=pytest.mark.L0, id="qh64_ratio4_three_kv_blocks"),
        pytest.param(32, 1, 40, 320, 1, (280,), marks=pytest.mark.L1, id="qh32_ratio1_three_kv_blocks"),
        # More query tiles than SMs: persistent CTAs carry the split / W ring phases across tiles, and 2..4 KV blocks per
        # tile end on full and partial splits.
        pytest.param(64, 1, 1024, 512, 4, (1024,), marks=pytest.mark.L1, id="qh64_ratio4_persistent_mixed_blocks"),
        # Small head groups pack 128 // group query tokens per tile. Per-batch offsets: the first sequence's first rows
        # see no key and the last sequence's last row sees every key, across a key tail.
        pytest.param(4, 3, 37, 200, 4, (0, 300, 763), marks=pytest.mark.L0, id="qh4_b3_key_tail"),
        pytest.param(8, 3, 37, 200, 4, (0, 300, 763), marks=pytest.mark.L0, id="qh8_b3_key_tail"),
        pytest.param(16, 1, 64, 96, 2, (128,), marks=pytest.mark.L1, id="qh16_ratio2"),
    ],
)
def test_DSA_indexer_forward_wrapper_matches_dequant_reference(
    request,
    precision,
    qhead_per_kv_head,
    b_default,
    s_q_default,
    s_kv_default,
    ratio,
    offsets,
):
    """SM100 dense and compressed BF16 / MXFP8 / MXFP4 / NVFP4 scores match an FP32 reference on the (dequantized) inputs, across
    the tile geometries of the case table (query / key tails, full and partial KV splits, persistent multi-tile CTAs,
    small head groups)."""
    DSA = pytest.importorskip("cudnn.deepseek_sparse_attention", reason="Environment not supported: cudnn[cutedsl] not installed").DSA
    cuda = pytest.importorskip("cuda.bindings.driver", reason="Environment not supported: cudnn[cutedsl] not installed")
    _require_sm100_indexer(precision)

    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    cfg = dsa_init(
        request=request,
        head_dim=128,
        qhead_per_kv_head=qhead_per_kv_head,
        ratio=ratio,
        min_compute_capability=100,
        b_default=b_default,
        s_q_default=s_q_default,
        s_kv_default=s_kv_default,
    )

    b = cfg["b"]
    s_q = cfg["s_q"]
    s_k = cfg["s_kv"]
    d = cfg["head_dim"]
    qhpkv = cfg["qhead_per_kv_head"]
    h_kv = cfg["h_kv"]
    h_q = h_kv * qhpkv
    device = "cuda"

    q, q_deq, q_scale_logical = make_random_indexer_input(precision, (b, s_q, h_q, d), device=device, seed=201)
    k, k_deq, k_scale_logical = make_random_indexer_input(precision, (b, s_k, h_kv, d), device=device, seed=203)
    w = torch.randn(b, s_q, h_q, dtype=torch.bfloat16, device=device).abs() * 0.1
    q_causal_offsets = torch.tensor([offsets[i % len(offsets)] for i in range(b)], dtype=torch.int32, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    common = dict(
        ratio=cfg["ratio"],
        qhead_per_kv_head=qhpkv,
        q_causal_offsets=q_causal_offsets,
        precision=precision,
        stream=stream,
    )
    if precision != "bf16":
        common.update(
            q_scale=scale_utils.pack_q_scale_bshd(q_scale_logical, qhead_per_kv_head=qhpkv),
            k_scale=scale_utils.pack_k_scale_bshd(k_scale_logical),
        )

    result = DSA.indexer_forward_wrapper(q, k, w, **common)
    torch.cuda.synchronize()

    check_ref_indexer_forward(
        q_deq,
        k_deq,
        w,
        result["scores"],
        cfg["ratio"],
        q_causal_offsets=q_causal_offsets,
        atol=1e-3,
        rtol=1e-3,
    )

    compressed = DSA.indexer_forward_top_k_wrapper(q, k, w, top_k=min(32, s_k), topk_indices_global=False, **common)
    torch.cuda.synchronize()
    check_ref_compressed_topk(
        result["scores"],
        compressed["indices"],
        compressed["logits"],
        min(32, s_k),
        atol=1e-4,
        rtol=1e-4,
    )


_IDX = "test_DSA_indexer_forward.py"
_DENSE = "test_DSA_dense_score_recompute.py"


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("tool", ["racecheck", "synccheck"])
@pytest.mark.parametrize(
    "target,case",
    [
        # Indexer score: BF16, MXFP8, MXFP4 and NVFP4 kernels, including the persistent W handoff.
        pytest.param(
            _IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh64_ratio4_persistent_mixed_blocks-bf16]", id="idx-bf16-h64-persistent"
        ),
        pytest.param(_IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh4_b3_key_tail-mxfp8]", id="idx-mxfp8-h4-key-tail"),
        pytest.param(
            _IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh64_ratio4_persistent_mixed_blocks-mxfp8]", id="idx-mxfp8-h64-persistent"
        ),
        pytest.param(_IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh4_b3_key_tail-mxfp4]", id="idx-mxfp4-h4-empty-tail"),
        pytest.param(
            _IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh64_ratio4_persistent_mixed_blocks-mxfp4]", id="idx-mxfp4-h64-persistent"
        ),
        pytest.param(_IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh4_b3_key_tail-nvfp4]", id="idx-nvfp4-h4-empty-tail"),
        pytest.param(
            _IDX, "test_DSA_indexer_forward_wrapper_matches_dequant_reference[qh64_ratio4_persistent_mixed_blocks-nvfp4]", id="idx-nvfp4-h64-persistent"
        ),
        # Attention score: BF16 and MXFP8 with more tiles than SMs, so CTAs reuse the LSE slot and the reduce scratch, at
        # two and one queries per tile.
        pytest.param(
            _DENSE, "test_DSA_dense_score_recompute_wrapper_matches_dequant_reference[attention_qh64_persistent_kv_clamp-bf16]", id="attn-bf16-h64-persistent"
        ),
        pytest.param(
            _DENSE, "test_DSA_dense_score_recompute_wrapper_matches_dequant_reference[attention_d512_qh128_persistent-bf16]", id="attn-bf16-d512-persistent"
        ),
        pytest.param(_DENSE, "test_DSA_dense_score_recompute_wrapper_matches_dequant_reference[attention_qh128_key_tail-mxfp8]", id="attn-mxfp8-key-tail"),
        pytest.param(
            _DENSE, "test_DSA_dense_score_recompute_wrapper_matches_dequant_reference[attention_d512_qh128_persistent-mxfp8]", id="attn-mxfp8-d512-persistent"
        ),
    ],
)
def test_DSA_score_sm100_sanitizer(target, case, tool):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    toolkit_sanitizer = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "compute-sanitizer"
    sanitizer = str(toolkit_sanitizer) if toolkit_sanitizer.is_file() and os.access(toolkit_sanitizer, os.X_OK) else shutil.which("compute-sanitizer")
    if sanitizer is None:
        sanitizer = next((str(p) for p in sorted(Path("/usr/local").glob("cuda*/bin/compute-sanitizer"))), None)
    if sanitizer is None:
        pytest.skip("compute-sanitizer is not installed")
    test_timeout = float(os.environ.get("CUDNN_TEST_TIMEOUT", "1500"))
    timeout = min(300.0, 0.6 * test_timeout) if test_timeout > 0 else 300.0
    child = f"import faulthandler,sys; faulthandler.dump_traceback_later({timeout * 0.9!r}); import pytest; sys.exit(pytest.main(sys.argv[1:]))"
    cmd = [
        sanitizer,
        "--tool",
        tool,
        "--report-api-errors",
        "no",
        "--error-exitcode",
        "9",
        "--print-limit",
        "10",
        sys.executable,
        "-u",
        "-c",
        child,
        f"{Path(__file__).with_name(target).resolve()}::{case}",
        "-n0",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "-q",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        os.killpg(proc.pid, signal.SIGKILL)
        rest, _ = proc.communicate()
        prior = exc.output.decode(errors="replace") if isinstance(exc.output, bytes) else (exc.output or "")
        raise AssertionError(f"{tool} timed out after {timeout}s\n{prior}{rest}") from None
    assert proc.returncode == 0, out[-8000:]
    assert "1 passed" in out, out[-8000:]
    summary = "ERROR SUMMARY: 0 errors" if tool == "synccheck" else "0 errors, 0 warnings"
    assert summary in out, out[-8000:]


@torch_fork_set_rng(seed=23)
@pytest.mark.parametrize("precision", ["mxfp8", "mxfp4", "nvfp4"])
@pytest.mark.parametrize(
    "h_q",
    [
        pytest.param(64, marks=pytest.mark.L0, id="qh64"),
        pytest.param(32, marks=pytest.mark.L1, id="qh32"),
        pytest.param(4, marks=pytest.mark.L1, id="qh4"),
    ],
)
def test_DSA_indexer_forward_wrapper_thd_block_scaled_compact_padded_scales(precision, h_q):
    """THD MXFP8 / MXFP4 / NVFP4 scores with 256-token padded scale spans match an FP32 reference on the dequantized inputs."""
    DSA = pytest.importorskip("cudnn.deepseek_sparse_attention", reason="Environment not supported: cudnn[cutedsl] not installed").DSA
    cuda = pytest.importorskip("cuda.bindings.driver", reason="Environment not supported: cudnn[cutedsl] not installed")
    _require_sm100_indexer(precision)

    device = torch.device("cuda")
    shapes = [(127, 32), (129, 64)]
    ratio, h_kv, d = 4, 1, 128
    q_lengths = [s_q for s_q, _ in shapes]
    k_lengths = [s_k for _, s_k in shapes]
    cu_q = torch.tensor([0, *torch.tensor(q_lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, *torch.tensor(k_lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
    total_q, total_k = int(cu_q[-1]), int(cu_k[-1])
    max_q, max_k = max(q_lengths), max(k_lengths)

    q, q_deq, q_scale_logical = make_random_indexer_input(precision, (total_q, h_q, d), device=device, seed=207)
    k, k_deq, k_scale_logical = make_random_indexer_input(precision, (total_k, h_kv, d), device=device, seed=209)
    w = torch.randn(total_q, h_q, dtype=torch.bfloat16, device=device).abs() * 0.1
    q_scale, k_scale, cu_q_scale, cu_k_scale = pack_mxfp8_scales_thd(
        q_scale_logical,
        k_scale_logical,
        cu_q,
        cu_k,
        h_q // h_kv,
        q_alignment=256,
        k_alignment=256,
    )
    expected_scale_prefix = torch.tensor([0, 256, 512], dtype=torch.int32, device=device)
    assert torch.equal(cu_q_scale, expected_scale_prefix)
    assert torch.equal(cu_k_scale, expected_scale_prefix)
    q_causal_offsets = torch.tensor([1, 17], dtype=torch.int32, device=device)

    result = DSA.indexer_forward_wrapper(
        q,
        k,
        w,
        ratio=ratio,
        qhead_per_kv_head=h_q // h_kv,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        q_causal_offsets=q_causal_offsets,
        precision=precision,
        q_scale=q_scale,
        k_scale=k_scale,
        cu_seqlens_q_scale_padded=cu_q_scale,
        cu_seqlens_k_scale_padded=cu_k_scale,
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()

    assert result["scores"].shape == (total_q, max_k)
    cu_q_host, cu_k_host = cu_q.tolist(), cu_k.tolist()
    for batch, (_, s_k) in enumerate(shapes):
        q0, q1 = cu_q_host[batch : batch + 2]
        k0, k1 = cu_k_host[batch : batch + 2]
        check_ref_indexer_forward(
            q_deq[q0:q1].unsqueeze(0),
            k_deq[k0:k1].unsqueeze(0),
            w[q0:q1].unsqueeze(0),
            result["scores"][q0:q1, :s_k].unsqueeze(0),
            ratio,
            q_causal_offsets=q_causal_offsets[batch : batch + 1],
            atol=1e-3,
            rtol=1e-3,
        )


@pytest.mark.L0
@torch_fork_set_rng(seed=25)
@pytest.mark.parametrize("precision", ["mxfp4", "nvfp4"])
def test_DSA_indexer_forward_wrapper_fp4_scale_group_routing(precision):
    """Q/K data confined to one scale group is scaled by that group's scales, for each group: the four 32-value E8M0 groups
    of MXFP4 (two per MMA, selected by scale id) and the eight 16-value E4M3 groups of NVFP4 (four per MMA, one TMEM column
    per MMA)."""
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_sm100_indexer(precision)
    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    fmt = indexer_scale_format(precision)
    vec = fmt.sf_vec_size
    device = "cuda"
    h_q, d, s_q, s_k, ratio = 64, 128, 128, 128, 4
    groups = d // vec
    # Every (Q group, K group) pair has a distinct scale product: the K scales span less than the ratio between
    # consecutive Q scales, so each Q group's products lie in their own range.  A scale read from the wrong group moves
    # the score, and data read from the wrong group is zero and zeroes it.  The E4M3 scales carry mantissa bits
    # (1.25, 1.5, 1.75 x 2^e), which an exponent-only read would drop.
    if precision == "mxfp4":
        q_values = torch.ldexp(torch.ones(groups, device=device), torch.tensor([-6.0, -2.0, 2.0, 6.0], device=device))
        k_values = torch.ldexp(torch.ones(groups, device=device), torch.tensor([-1.0, 0.0, 1.0, 2.0], device=device))
    else:
        q_values = 1.5 * torch.ldexp(torch.ones(groups, device=device), 2.0 * torch.arange(-3.0, groups - 3.0, device=device))
        k_values = torch.tensor([1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5], device=device)
    products = (q_values[:, None] * k_values[None, :]).flatten()
    assert products.unique().numel() == products.numel(), "every (Q group, K group) scale product must be distinct"
    q_scale_logical = q_values.expand(1, s_q, h_q, groups).contiguous().to(fmt.scale_dtype)
    k_scale_logical = k_values.expand(1, s_k, 1, groups).contiguous().to(fmt.scale_dtype)
    assert torch.equal(q_scale_logical[0, 0, 0].float(), q_values) and torch.equal(k_scale_logical[0, 0, 0].float(), k_values)
    q_scale = scale_utils.pack_q_scale_bshd(q_scale_logical, qhead_per_kv_head=h_q)
    k_scale = scale_utils.pack_k_scale_bshd(k_scale_logical)
    w = torch.rand(1, s_q, h_q, dtype=torch.bfloat16, device=device) + 0.5
    q_causal_offsets = torch.tensor([ratio * s_k - s_q], dtype=torch.int32, device=device)

    for group in range(groups):
        # Non-negative data: no head's dot product is hidden by the ReLU.
        in_group = (torch.arange(d, device=device) // vec == group).float()
        q_full = torch.rand(1, s_q, h_q, d, device=device) * 6 * in_group * expand_mxfp8_scale(q_scale_logical, d, vec)
        k_full = torch.rand(1, s_k, 1, d, device=device) * 6 * in_group * expand_mxfp8_scale(k_scale_logical, d, vec)
        q, q_deq = quantize_e2m1(q_full, q_scale_logical, vec)
        k, k_deq = quantize_e2m1(k_full, k_scale_logical, vec)

        result = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, q_causal_offsets=q_causal_offsets, precision=precision, q_scale=q_scale, k_scale=k_scale)
        torch.cuda.synchronize()

        scores = result["scores"]
        assert bool((scores[torch.isfinite(scores)] > 0).all()), f"group {group}: a visible score is zero"
        check_ref_indexer_forward(q_deq, k_deq, w, scores, ratio, q_causal_offsets=q_causal_offsets, atol=1e-3, rtol=1e-3)


@pytest.mark.L0
@torch_fork_set_rng(seed=27)
@pytest.mark.parametrize("precision", ["mxfp4", "nvfp4"])
def test_DSA_indexer_forward_fp4_two_k_chunks(monkeypatch, precision):
    """64-wide K chunks split the 128 head dim in two: each chunk's K=64 MMA reads its own scales -- MXFP4 the next pair of
    E8M0 scale ids, NVFP4 the next E4M3 TMEM column -- and the second chunk accumulates at its K-phase offset (the H64
    forward builds 128-wide chunks by default)."""
    DSA = pytest.importorskip("cudnn.deepseek_sparse_attention", reason="Environment not supported: cudnn[cutedsl] not installed").DSA
    _require_sm100_indexer(precision)
    from cudnn.deepseek_sparse_attention.indexer_forward import _interface
    from cudnn.deepseek_sparse_attention.score_recompute import _block_scaled
    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    constructed = []
    fmt = _block_scaled.BLOCK_SCALED_FORMATS[precision]

    class NarrowKChunk(fmt.kernel_cls):
        def __init__(self, *args, **kwargs):
            constructed.append(kwargs)
            super().__init__(*args, **{**kwargs, "k_block_size": 64})

    monkeypatch.setitem(_block_scaled.BLOCK_SCALED_FORMATS, precision, dataclasses.replace(fmt, kernel_cls=NarrowKChunk))
    monkeypatch.setattr(_interface, "_compile_cache", {})

    device = "cuda"
    h_q, d, s_q, s_k, ratio = 64, 128, 128, 384, 4
    q, q_ref, q_scale_logical = make_random_indexer_input(precision, (1, s_q, h_q, d), device=device, seed=211)
    k, k_ref, k_scale_logical = make_random_indexer_input(precision, (1, s_k, 1, d), device=device, seed=213)
    q_scale = scale_utils.pack_q_scale_bshd(q_scale_logical, qhead_per_kv_head=h_q)
    k_scale = scale_utils.pack_k_scale_bshd(k_scale_logical)
    w = torch.randn(1, s_q, h_q, dtype=torch.bfloat16, device=device).abs() * 0.1
    q_causal_offsets = torch.tensor([ratio * s_k - s_q], dtype=torch.int32, device=device)

    result = DSA.indexer_forward_wrapper(q, k, w, ratio=ratio, q_causal_offsets=q_causal_offsets, precision=precision, q_scale=q_scale, k_scale=k_scale)
    torch.cuda.synchronize()
    assert constructed, f"the {precision.upper()} indexer did not build the 64-wide K-chunk kernel"
    check_ref_indexer_forward(q_ref, k_ref, w, result["scores"], ratio, q_causal_offsets=q_causal_offsets, atol=1e-3, rtol=1e-3)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_DSA_indexer_forward_imports_without_block_scaled_torch_dtypes():
    """The indexer still imports, and names the missing dtypes, on a torch without E8M0 or packed FP4 (NVFP4's E4M3 scale
    dtype is always present)."""
    import os
    import subprocess
    import sys

    cudnn = pytest.importorskip("cudnn", reason="Environment not supported: cudnn[cutedsl] not installed")
    _block_scaled = pytest.importorskip(
        "cudnn.deepseek_sparse_attention.score_recompute._block_scaled", reason="Environment not supported: cudnn[cutedsl] not installed"
    )
    package_root = os.path.dirname(os.path.dirname(cudnn.__file__))
    # The cudnn directory the indexer was imported from; a conftest may have put a source tree ahead of the installed
    # package on cudnn.__path__.
    source_cudnn = os.path.dirname(os.path.dirname(os.path.dirname(_block_scaled.__file__)))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))}
    script = (
        "import torch\n"
        "for name in ('float8_e8m0fnu', 'float4_e2m1fn_x2'):\n"
        "    if hasattr(torch, name):\n"
        "        delattr(torch, name)\n"
        "import cudnn\n"
        f"if {source_cudnn!r} not in cudnn.__path__:\n"
        f"    cudnn.__path__.insert(0, {source_cudnn!r})\n"
        "from cudnn.deepseek_sparse_attention.score_recompute import _block_scaled\n"
        f"assert _block_scaled.__file__ == {_block_scaled.__file__!r}, _block_scaled.__file__\n"
        "import cudnn.deepseek_sparse_attention.indexer_forward\n"
        "assert _block_scaled.validate_indexer_precision('bf16') == 'bf16'\n"
        "for precision, dtypes in (('mxfp8', ('float8_e8m0fnu',)), ('mxfp4', ('float4_e2m1fn_x2', 'float8_e8m0fnu')), ('nvfp4', ('float4_e2m1fn_x2',))):\n"
        "    try:\n"
        "        _block_scaled.validate_indexer_precision(precision)\n"
        "    except NotImplementedError as exc:\n"
        "        assert all(dtype in str(exc) for dtype in dtypes), exc\n"
        "    else:\n"
        "        raise AssertionError(precision)\n"
        "print('ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600, env=env)
    if proc.returncode != 0 and "No module named 'cutlass'" in proc.stderr:
        pytest.skip("requires CuTe DSL")
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stderr[-2000:]


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("block_scale", [1.0, 0.125, 4.0])
@pytest.mark.parametrize("sf_vec_size,scale_dtype", [(32, "float8_e8m0fnu"), (16, "float8_e4m3fn")], ids=["mxfp4", "nvfp4"])
def test_quantize_e2m1_rounds_ties_to_even(block_scale, sf_vec_size, scale_dtype):
    """``quantize_e2m1`` rounds signed E2M1 midpoints to the even code and saturates at 6, one scale per ``sf_vec_size``
    elements (E8M0 per 32 for MXFP4, E4M3 per 16 for NVFP4)."""
    if getattr(torch, "float4_e2m1fn_x2", None) is None or getattr(torch, scale_dtype, None) is None:
        pytest.skip(f"requires torch.float4_e2m1fn_x2 and torch.{scale_dtype}")
    values = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.75, -5.0, 0.3, -2.9, 0.0, 6.0, 0.1, -0.1])
    rounded = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -1.0, -4.0, 0.5, -3.0, 0.0, 6.0, 0.0, -0.0])
    # Two groups, the second with twice the scale: each is quantized against its own scale.
    group_scales = torch.tensor([block_scale, 2 * block_scale])
    x = torch.cat([values, -values])[:sf_vec_size].repeat(2) * group_scales.repeat_interleave(sf_vec_size)
    packed, dequantized = quantize_e2m1(x.unsqueeze(0), group_scales.unsqueeze(0).to(getattr(torch, scale_dtype)), sf_vec_size)
    expected = torch.cat([rounded, -rounded])[:sf_vec_size].repeat(2) * group_scales.repeat_interleave(sf_vec_size)
    assert torch.equal(dequantized, expected.unsqueeze(0))
    codes = packed.view(torch.uint8)
    assert codes.shape == (1, sf_vec_size)
    # Element 2i in the low nibble: 0.25 -> code 0 (low), 0.75 -> 1.0 = code 2 (high).
    assert int(codes[0, 0]) == 0x20


@pytest.mark.L0
@pytest.mark.parametrize("precision", ["mxfp4", "nvfp4"])
def test_DSA_indexer_forward_wrapper_fp4_rejects_mismatched_inputs(precision):
    """MXFP4 / NVFP4 inputs that break the contract are refused on the host, including the other packed-FP4 format's scale
    dtype and scale vector size; the format's own sf_vec_size, spelled out, is accepted like the default."""
    DSA = pytest.importorskip("cudnn.deepseek_sparse_attention", reason="Environment not supported: cudnn[cutedsl] not installed").DSA
    _require_sm100_indexer(precision)

    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    fmt = indexer_scale_format(precision)
    other = indexer_scale_format("nvfp4" if precision == "mxfp4" else "mxfp4")
    device = "cuda"
    b, s_q, s_k, h_q, d = 1, 8, 128, 64, 128
    q, _, q_scale_logical = make_random_indexer_input(precision, (b, s_q, h_q, d), device=device, seed=1)
    k, _, k_scale_logical = make_random_indexer_input(precision, (b, s_k, 1, d), device=device, seed=2)
    w = torch.rand(b, s_q, h_q, dtype=torch.bfloat16, device=device)
    q_scale = scale_utils.pack_q_scale_bshd(q_scale_logical, qhead_per_kv_head=h_q)
    k_scale = scale_utils.pack_k_scale_bshd(k_scale_logical)
    common = dict(precision=precision, q_scale=q_scale, k_scale=k_scale)

    q_e4m3 = torch.zeros(b, s_q, h_q, d, dtype=torch.float8_e4m3fn, device=device)
    k_e4m3 = torch.zeros(b, s_k, 1, d, dtype=torch.float8_e4m3fn, device=device)
    for wrapper, options in ((DSA.indexer_forward_wrapper, {}), (DSA.indexer_forward_top_k_wrapper, {"top_k": 16})):
        with pytest.raises(TypeError, match="requires q and k to be torch.float4_e2m1fn_x2"):
            wrapper(q_e4m3, k_e4m3, w, **options, **common)
        with pytest.raises(TypeError, match=f"requires q_scale and k_scale to be {fmt.scale_dtype}"):
            wrapper(q, k, w, **options, **{**common, "k_scale": k_scale.view(other.scale_dtype)})
        with pytest.raises(ValueError, match=f"requires sf_vec_size={fmt.sf_vec_size}"):
            wrapper(q, k, w, sf_vec_size=other.sf_vec_size, **options, **common)
        wrapper(q, k, w, sf_vec_size=fmt.sf_vec_size, **options, **common)
        with pytest.raises(ValueError, match="requires n_heads_kv=1"):
            wrapper(q, torch.cat([k, k], dim=2), w, **options, **common)
    with pytest.raises(TypeError, match="w to be torch.bfloat16"):
        DSA.indexer_forward_wrapper(q, k, w.float(), **common)
    with pytest.raises(ValueError, match="q_scale packed shape"):
        DSA.indexer_forward_wrapper(q, k, w, **{**common, "q_scale": k_scale})
    with pytest.raises(NotImplementedError, match="microbatch_rows"):
        DSA.indexer_forward_top_k_wrapper(q, k, w, top_k=16, microbatch_rows=8, **common)
    # S_q = 8 trails ratio * S_k = 4 by more than ratio - 1 tokens.
    with pytest.raises(ValueError, match=r"must be <= seqlen_k \* ratio \+ \(ratio - 1\)"):
        DSA.indexer_forward_wrapper(q, k[:, :1], w, ratio=4, **common)
    with pytest.raises(ValueError, match=r"must be <= seqlen_k \* ratio \+ \(ratio - 1\)"):
        DSA.indexer_forward_top_k_wrapper(q, k[:, :1], w, top_k=16, ratio=4, **common)
    # An unpacked last dim (head_dim, not head_dim // 2) is reported by its packed width, not as a scale or head_dim mismatch.
    q_wide, k_wide = (torch.cat([t.view(torch.uint8)] * 2, dim=-1).view(t.dtype) for t in (q, k))
    with pytest.raises(ValueError, match="stored as q/k last dim 64"):
        DSA.indexer_forward_wrapper(q_wide, k_wide, w, **common)
    with pytest.raises(ValueError, match="stored as q/k last dim 64"):
        DSA.indexer_forward_top_k_wrapper(q_wide, k_wide, w, top_k=16, **common)
    with pytest.raises(ValueError, match=r"q last dim \(64\) != k last dim \(128\)"):
        DSA.indexer_forward_wrapper(q, k_wide, w, **common)


@pytest.mark.L0
def test_DSA_indexer_forward_wrapper_rejects_mismatched_qk_last_dim():
    """BF16 Q/K whose last dims differ are refused on the host, in BSHD and THD."""
    DSA = pytest.importorskip("cudnn.deepseek_sparse_attention", reason="Environment not supported: cudnn[cutedsl] not installed").DSA
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family GPU required")

    device = "cuda"
    q = torch.randn(1, 8, 64, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, 32, 1, 64, dtype=torch.bfloat16, device=device)
    w = torch.randn(1, 8, 64, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match=r"q last dim \(128\) != k last dim \(64\)"):
        DSA.indexer_forward_wrapper(q, k, w, ratio=4)
    cu_q = torch.tensor([0, 8], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 32], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=r"q last dim \(128\) != k last dim \(64\)"):
        DSA.indexer_forward_wrapper(q[0], k[0], w[0], ratio=4, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=8, max_seqlen_k=32)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("precision", ["mxfp8", "mxfp4", "nvfp4"])
def test_DSA_indexer_forward_wrapper_sm90_rejects_block_scaled_precisions(monkeypatch, precision):
    """On SM90 a block-scaled precision, in either case, fails the SM90 precision check, and its scale prefixes are SM100-only."""
    api = pytest.importorskip("cudnn.deepseek_sparse_attention.indexer_forward.api", reason="Environment not supported: cudnn[cutedsl] not installed")

    monkeypatch.setattr(api, "device_major", lambda: 9)
    q = torch.zeros(1, 8, 64, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16)
    w = torch.zeros(1, 8, 64, dtype=torch.bfloat16)
    for name in (precision, precision.upper()):
        with pytest.raises(ValueError, match="precision must be 'bf16' or 'fp8'"):
            api.indexer_forward_wrapper(q, k, w, precision=name)
    prefix = torch.zeros(2, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="Block-scale padded cu_seqlens are only supported on SM100"):
        api.indexer_forward_wrapper(q, k, w, precision=precision, cu_seqlens_q_scale_padded=prefix, cu_seqlens_k_scale_padded=prefix)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("precision", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("gate", ["dsl_floor", "dsl_target", "arch_map"])
def test_require_fp4_indexer_skips_on_an_unsupported_dsl(monkeypatch, gate, precision):
    """``_require_fp4_indexer`` skips, not errors, below the CuTe DSL floor, on a DSL without the GPU target, or off
    the DSA arch map; it refuses a precision that is not packed FP4."""
    if getattr(torch, "float4_e2m1fn_x2", None) is None:
        pytest.skip("requires torch.float4_e2m1fn_x2")
    from cudnn.frost import buffers
    from cudnn.deepseek_sparse_attention.utils import compiler

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    if gate == "dsl_floor":
        monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.6.2")))
        expected = "requires nvidia-cutlass-dsl >= .*; found 4.6.2"
    elif gate == "dsl_target":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
        monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0rc1")))
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: False)
        expected = "SM107 requires a CuTe DSL build supporting sm_107a; found nvidia-cutlass-dsl 4.8.0rc1"
    else:
        monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))

        def unmapped_gpu():
            raise RuntimeError("Unsupported GPU compute capability (10, 9) for DSA CuTe kernels.")

        monkeypatch.setattr(compiler, "gpu_arch_flag", unmapped_gpu)
        expected = "Unsupported GPU compute capability"
    with pytest.raises(pytest.skip.Exception, match=expected):
        _require_fp4_indexer(precision)
    with pytest.raises(ValueError, match="not a packed-FP4 indexer precision"):
        _require_fp4_indexer("mxfp8")


@pytest.mark.L0
@torch_fork_set_rng(seed=12)
@pytest.mark.parametrize("qhead_per_kv_head", [32, 64])
def test_DSA_indexer_forward_wrapper_fp8_sm90_matches_dequant_reference(request, qhead_per_kv_head):
    try:
        from cudnn import DSA
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    _require_sm90()
    cfg = dsa_init(
        request=request,
        head_dim=128,
        qhead_per_kv_head=qhead_per_kv_head,
        ratio=4,
        min_compute_capability=90,
        b_default=1,
        s_q_default=128,
        s_kv_default=128,
    )

    b = cfg["b"]
    s_q = cfg["s_q"]
    s_k = cfg["s_kv"]
    d = cfg["head_dim"]
    qhpkv = cfg["qhead_per_kv_head"]
    h_kv = cfg["h_kv"]
    h_q = h_kv * qhpkv
    device = "cuda"

    q_ref = torch.randn(b, s_q, h_q, d, dtype=torch.bfloat16, device=device)
    k_ref = torch.randn(b, s_k, h_kv, d, dtype=torch.bfloat16, device=device)
    w = torch.randn(b, s_q, h_q, dtype=torch.bfloat16, device=device).abs() * 0.1
    q, q_scale = quantize_fp8_1x128(q_ref)
    k, k_scale = quantize_fp8_1x128(k_ref)
    q_deq = q.float() * q_scale.unsqueeze(-1)
    k_deq = k.float() * k_scale.unsqueeze(-1)
    q_causal_offsets = torch.full((b,), 16, dtype=torch.int32, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    result = DSA.indexer_forward_wrapper(
        q,
        k,
        w,
        ratio=cfg["ratio"],
        qhead_per_kv_head=qhpkv,
        q_causal_offsets=q_causal_offsets,
        precision="fp8",
        q_scale=q_scale,
        k_scale=k_scale,
        return_lse=True,
        stream=stream,
    )
    torch.cuda.synchronize()

    scores_ref = ref_indexer_forward(
        q_deq,
        k_deq,
        w,
        cfg["ratio"],
        q_causal_offsets=q_causal_offsets,
    )
    check_ref_indexer_forward(
        q_deq,
        k_deq,
        w,
        result["scores"],
        cfg["ratio"],
        q_causal_offsets=q_causal_offsets,
        atol=2e-3,
        rtol=2e-3,
    )
    lse_ref = torch.logsumexp(scores_ref, dim=-1)
    assert torch.equal(torch.isfinite(result["lse"]), torch.isfinite(lse_ref))
    finite_lse = torch.isfinite(lse_ref)
    torch.testing.assert_close(
        result["lse"][finite_lse],
        lse_ref[finite_lse],
        atol=5e-3,
        rtol=5e-3,
    )


@pytest.mark.L0
@torch_fork_set_rng(seed=15)
def test_DSA_indexer_forward_wrapper_fp8_sm90_thd_matches_dequant_reference():
    try:
        from cudnn import DSA
        from cuda.bindings import driver as cuda
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    _require_sm90()
    device = torch.device("cuda")
    shapes = [(5, 67), (7, 70)]
    ratio, h_q, h_kv, d = 4, 32, 1, 128
    q_lengths = [s_q for s_q, _ in shapes]
    k_lengths = [s_k for _, s_k in shapes]
    cu_q = torch.tensor(
        [0, *torch.tensor(q_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(k_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    total_q, total_k = int(cu_q[-1]), int(cu_k[-1])

    q_ref = torch.randn(total_q, h_q, d, dtype=torch.bfloat16, device=device)
    k_ref = torch.randn(total_k, h_kv, d, dtype=torch.bfloat16, device=device)
    w = torch.randn(total_q, h_q, dtype=torch.bfloat16, device=device).abs() * 0.1
    q, q_scale = quantize_fp8_1x128(q_ref)
    k, k_scale = quantize_fp8_1x128(k_ref)
    q_deq = q.float() * q_scale.unsqueeze(-1)
    k_deq = k.float() * k_scale.unsqueeze(-1)
    q_causal_offsets = torch.tensor(
        [s_k * ratio - s_q for s_q, s_k in shapes],
        dtype=torch.int32,
        device=device,
    )

    result = DSA.indexer_forward_wrapper(
        q,
        k,
        w,
        ratio=ratio,
        qhead_per_kv_head=h_q,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(k_lengths),
        q_causal_offsets=q_causal_offsets,
        precision="fp8",
        q_scale=q_scale,
        k_scale=k_scale,
        return_lse=True,
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()

    assert result["scores"].shape == (total_q, max(k_lengths))
    assert result["lse"].shape == (total_q,)
    cu_q_host, cu_k_host = cu_q.tolist(), cu_k.tolist()
    for batch, (_, s_k) in enumerate(shapes):
        q0, q1 = cu_q_host[batch : batch + 2]
        k0, k1 = cu_k_host[batch : batch + 2]
        scores_ref = ref_indexer_forward(
            q_deq[q0:q1].unsqueeze(0),
            k_deq[k0:k1].unsqueeze(0),
            w[q0:q1].unsqueeze(0),
            ratio,
            q_causal_offsets=q_causal_offsets[batch : batch + 1],
        ).squeeze(0)
        torch.testing.assert_close(
            result["scores"][q0:q1, :s_k],
            scores_ref,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            result["lse"][q0:q1],
            torch.logsumexp(scores_ref, dim=-1),
            atol=5e-3,
            rtol=5e-3,
        )
        if s_k < max(k_lengths):
            assert bool(torch.isneginf(result["scores"][q0:q1, s_k:]).all())


@pytest.mark.L0
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["w-bf16", "w-fp32"])
def test_DSA_indexer_forward_class_head_weight_contract(monkeypatch, weight_dtype):
    from cudnn import DSA
    from cudnn.deepseek_sparse_attention.indexer_forward import api

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("IndexerForward class API requires Blackwell")
    q = torch.empty(1, 1, 64, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(1, 4, 1, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.empty(1, 1, 64, dtype=weight_dtype, device="cuda")
    out = torch.empty(1, 1, 4, dtype=torch.float32, device="cuda")
    plan = DSA.IndexerForward(q, k, w, out, ratio=1, qhead_per_kv_head=64)
    plan.compile()

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("Mismatched head-weight dtype must be rejected before launch")

    with monkeypatch.context() as patched:
        patched.setattr(api, "indexer_fwd_sm100", unexpected_launch)
        wrong_dtype = torch.float32 if weight_dtype == torch.bfloat16 else torch.bfloat16
        with pytest.raises(ValueError, match="W dtype mismatch"):
            plan.execute(q, k, w.to(wrong_dtype), out)

    if weight_dtype == torch.float32:
        from cudnn.deepseek_sparse_attention.indexer_forward import _interface

        strided_w = torch.empty(1, 1, 128, dtype=weight_dtype, device="cuda")[..., ::2]
        with pytest.raises(NotImplementedError, match="stride"):
            DSA.IndexerForward(q, k, strided_w, out, ratio=1).check_support()

        def unexpected_normalization(*args, **kwargs):
            raise AssertionError("Unsupported FP32 W stride must be rejected before normalization")

        monkeypatch.setattr(_interface, "_maybe_contiguous", unexpected_normalization)
        with pytest.raises(NotImplementedError, match="stride"):
            DSA.indexer_forward_wrapper(q, k, strided_w, ratio=1)
        with pytest.raises(NotImplementedError, match="stride"):
            DSA.indexer_forward_top_k_wrapper(q, k, strided_w, top_k=1, ratio=1)


@pytest.mark.L1
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("heads", [32, 64])
@torch_fork_set_rng(seed=71)
def test_sm100_indexer_forward_tmem_exit(heads, precision, monkeypatch, tmp_path):
    """Score-only readers must join even when the last tile has no splits."""
    import re

    _require_sm100_indexer(precision)
    from cudnn import DSA
    from cudnn.deepseek_sparse_attention.indexer_forward import _interface as interface
    from deepseek_sparse_attention.cutedsl import mxfp8_scale_reference as scale_utils

    cache = {}
    options = interface.compile_options
    monkeypatch.setattr(interface, "_compile_cache", cache)
    monkeypatch.setattr(interface, "compile_options", lambda: options(f'--keep-ptx --dump-dir="{tmp_path}"'))

    # The scheduler visits the fully masked tile last. The other tile reads a
    # single BF16 block or a single block-scaled split.
    rows = 128 // heads
    q, q_ref, qs = make_random_indexer_input(precision, (1, 2 * rows, heads, 128), device="cuda", seed=71)
    k, k_ref, ks = make_random_indexer_input(precision, (1, 128, 1, 128), device="cuda", seed=72)
    w = torch.randn((1, 2 * rows, heads), dtype=torch.bfloat16, device="cuda") * 0.1
    offsets = torch.tensor([-rows], dtype=torch.int32, device="cuda")
    scales = {}
    if precision == "mxfp8":
        scales = dict(q_scale=scale_utils.pack_q_scale_bshd(qs, qhead_per_kv_head=heads), k_scale=scale_utils.pack_k_scale_bshd(ks))
    scores = DSA.indexer_forward_wrapper(q, k, w, ratio=1, q_causal_offsets=offsets, precision=precision, **scales)["scores"]
    assert torch.isneginf(scores[:, :rows]).all()
    check_ref_indexer_forward(q_ref, k_ref, w, scores, 1, q_causal_offsets=offsets, atol=1e-3, rtol=1e-3)

    # Check the leader's notification against the barrier waited on by the
    # deallocating warp. The earlier empty-slot arrivals protect reuse only.
    (kernel,) = cache.values()
    ptx = kernel.__ptx__.split(".visible .entry", 1)[1]
    mma, free, _ = ptx.partition("tcgen05.dealloc")
    assert free
    address = re.findall(r"mbarrier\.try_wait[^;\[]*\[([^\]]+)\]", mma)[-1]
    _, wait, tail = ptx.rpartition("tcgen05.wait::ld")
    assert wait
    notify = re.search(r"mbarrier\.arrive[^;\[]*\[" + re.escape(address) + r"\]", tail)
    assert notify and re.search(r"\bbarrier(?:\.cta)?\.sync\s", tail[: notify.start()])
