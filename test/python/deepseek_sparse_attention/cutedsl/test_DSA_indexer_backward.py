# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict
import inspect
import math
import os
import subprocess
import sys
import threading

import pytest
import torch
import torch.nn.functional as F

from test_utils import assert_bitwise_runs, torch_fork_set_rng

from cudnn.api_base import ws_align
from deepseek_sparse_attention.cutedsl.dsa_utils import dsa_init, with_dsa_indexer_backward_params, _require_sm90, _require_sm100
from deepseek_sparse_attention.cutedsl.dsa_reference import (
    _indexer_predict_distribution,
    check_ref_indexer_backward,
)


def _allocate(cfg, sm_scale: float):
    b = cfg["b"]
    s_q = cfg["s_q"]
    s_k = cfg["s_kv"]
    d = cfg["head_dim"]
    h = cfg["qhead_per_kv_head"]
    topk = cfg["topk"]
    device = "cuda"

    index_q = torch.randn(b, s_q, h, d, dtype=torch.bfloat16, device=device)
    weights = torch.randn(b, s_q, h, dtype=torch.bfloat16, device=device)
    index_k = torch.randn(b, s_k, d, dtype=torch.bfloat16, device=device)

    topk_k = min(topk, s_k)
    topk_indices = torch.stack([torch.stack([torch.randperm(s_k, device=device)[:topk_k] for _ in range(s_q)]) for _ in range(b)]).to(torch.int32)
    if topk_k < topk:
        pad = torch.full((b, s_q, topk - topk_k), -1, dtype=torch.int32, device=device)
        topk_indices = torch.cat([topk_indices, pad], dim=-1)

    # ``index_score`` is the predict distribution the kernel consumes. It
    # must be consistent with ``(index_q, weights, index_k)`` under the
    # forward scoring math; otherwise the kernel's grad_signal will be
    # computed for a predict that doesn't match the reference's
    # autograd-through-the-forward computation.
    with torch.no_grad():
        index_score = _indexer_predict_distribution(
            index_q.float(),
            index_k.float(),
            weights.float(),
            topk_indices,
            sm_scale,
        ).contiguous()

    # Target distribution — keep random so the KL grad is non-trivial.
    attn_score = (
        torch.softmax(
            torch.randn(b, s_q, topk, device=device),
            dim=-1,
        )
        .float()
        .contiguous()
    )

    return index_q, weights, index_k, attn_score, index_score, topk_indices


def _require_indexer_backward_gpu():
    """Skip unless the current GPU runs the sm90 or sm100 kernels."""
    from cudnn.deepseek_sparse_attention.indexer_backward.deterministic_dk_sm100 import INDEXER_BACKWARD_SM100_CAPABILITIES

    if not torch.cuda.is_available():
        pytest.skip("IndexerBackward requires a CUDA GPU")
    capability = torch.cuda.get_device_capability()
    if capability[0] != 9 and capability not in INDEXER_BACKWARD_SM100_CAPABILITIES:
        pytest.skip(f"IndexerBackward requires SM90 or capability in {INDEXER_BACKWARD_SM100_CAPABILITIES}, found {capability}")


# A non-unit softmax scale exercises the kernels' sm_scale fold (SM100 folds it
# into dS; sm_scale == 1 is bit-identical either way) and keeps it runtime-only:
# both values share one compiled kernel per shape.
_SM_SCALE_PARAMS = pytest.mark.parametrize("sm_scale", [1.0, 128**-0.5], ids=["sm_scale_1", "sm_scale_rsqrt_d"])

# The analytic grad-signal reference leaves a noise floor well below these
# bounds, while a mis-applied sm_scale (or a dropped/doubled fold) measures far
# outside them; the helper's loose defaults would not catch a 1.2x scale error.
_REF_TOL = dict(cos_min=0.99, rms_rel_max=0.02)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@with_dsa_indexer_backward_params
@_SM_SCALE_PARAMS
def test_DSA_indexer_backward_wrapper(
    sm_scale,
    dtype,
    acc_dtype,
    head_dim,
    qhead_per_kv_head,
    block_I,
    request,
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
        block_I=block_I,
        min_compute_capability=90,
        s_q_default=128,
        s_kv_default=512,
    )
    _require_indexer_backward_gpu()
    # Configure loss_coeff and grad_loss so the kernel's internal
    # grad_scale = (loss_coeff / (B * S_q)) * grad_loss equals 1.0 — then
    # the reference (which uses a unit grad_scale) and the kernel agree.
    b_cfg = cfg["b"]
    s_q_cfg = cfg["s_q"]
    loss_coeff = float(b_cfg * s_q_cfg)
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")
    grad_scale_expected = loss_coeff / (b_cfg * s_q_cfg)  # = 1.0

    (
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_indices,
    ) = _allocate(cfg, sm_scale=sm_scale)
    torch_stream = torch.cuda.Stream()
    stream = cuda.CUstream(torch_stream.cuda_stream)

    # The score-grad stage overwrites attn_score but treats index_score as
    # read-only. Keep pre-call copies for both reference input and the
    # preservation check.
    attn_score_ref = attn_score.clone()
    index_score_ref = index_score.clone()
    torch_stream.wait_stream(torch.cuda.current_stream())
    # Every parametrized shape is inside the supported envelope on the gated
    # architectures, so a raise here is a regression, not a skip.
    result = DSA.indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_indices,
        sm_scale=sm_scale,
        loss_coeff=loss_coeff,
        grad_loss=grad_loss,
        block_I=block_I,
        stream=stream,
    )
    torch_stream.synchronize()

    assert torch.equal(index_score, index_score_ref)

    d_index_q = result["d_index_q"]
    d_weights = result["d_weights"]
    d_index_k = result["d_index_k"]

    assert d_index_q.shape == index_q.shape
    assert d_weights.shape == weights.shape
    assert d_index_k.shape == index_k.shape
    assert torch.isfinite(d_index_q.float()).all()
    assert torch.isfinite(d_weights.float()).all()
    assert torch.isfinite(d_index_k.float()).all()

    if not cfg["skip_ref"]:
        check_ref_indexer_backward(
            index_q,
            weights,
            index_k,
            attn_score_ref,
            index_score_ref,
            topk_indices,
            d_index_q,
            d_weights,
            d_index_k,
            sm_scale=sm_scale,
            grad_scale=grad_scale_expected,
            **_REF_TOL,
        )


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
@_SM_SCALE_PARAMS
def test_DSA_indexer_backward_wrapper_compact_h32(sm_scale):
    """SM100 keeps the public tensors at H32 while using an internal M64 tile."""
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_sm100()

    cfg = {
        "b": 1,
        "s_q": 128,
        "s_kv": 512,
        "head_dim": 128,
        "qhead_per_kv_head": 32,
        "topk": 512,
    }
    index_q, weights, index_k, attn_score, index_score, topk_indices = _allocate(cfg, sm_scale=sm_scale)
    attn_score_ref = attn_score.clone()
    index_score_ref = index_score.clone()

    # Back the compact outputs with canary tails. The internal M64 dQ tile
    # must be clipped by the H32 tensor map, and dW must predicate heads 32:64.
    guard_elems = 256
    guard_value = 23.0
    dq_storage = torch.full((index_q.numel() + guard_elems,), guard_value, dtype=index_q.dtype, device=index_q.device)
    dw_storage = torch.full((weights.numel() + guard_elems,), guard_value, dtype=weights.dtype, device=weights.device)
    d_index_q = dq_storage[: index_q.numel()].view_as(index_q)
    d_weights = dw_storage[: weights.numel()].view_as(weights)
    d_index_k = torch.empty_like(index_k, dtype=torch.float32)

    result = DSA.indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_indices,
        sm_scale=sm_scale,
        loss_coeff=float(cfg["b"] * cfg["s_q"]),
        grad_loss=torch.ones((), dtype=torch.float32, device=index_q.device),
        block_I=128,
        d_index_q=d_index_q,
        d_weights=d_weights,
        d_index_k=d_index_k,
    )

    assert result["d_index_q"] is d_index_q
    assert result["d_weights"] is d_weights
    assert result["d_index_k"] is d_index_k
    torch.testing.assert_close(dq_storage[index_q.numel() :], torch.full_like(dq_storage[index_q.numel() :], guard_value), rtol=0.0, atol=0.0)
    torch.testing.assert_close(dw_storage[weights.numel() :], torch.full_like(dw_storage[weights.numel() :], guard_value), rtol=0.0, atol=0.0)
    check_ref_indexer_backward(
        index_q,
        weights,
        index_k,
        attn_score_ref,
        index_score_ref,
        topk_indices,
        d_index_q,
        d_weights,
        d_index_k,
        sm_scale=sm_scale,
        grad_scale=1.0,
        **_REF_TOL,
    )


_ARCH_ERROR = (RuntimeError, "IndexerBackward requires SM90 or capability in")


def _envelope_case(capability, error=None, *, id, deterministic=False, dsl=None, h=64, d=128, block_I=128, topk=128, sm_scale=1.0):
    # ``dsl`` patches the installed CuTe DSL: "old" (below the runtime floor),
    # "sm107a" / "no_sm107a" (with / without the SM107 target).
    if dsl is None and capability == (10, 7):
        dsl = "sm107a"
    return pytest.param(capability, deterministic, dsl, h, d, block_I, topk, sm_scale, error, id=id)


@pytest.mark.L0
@pytest.mark.parametrize(
    "capability,deterministic,dsl,h,d,block_I,topk,sm_scale,error",
    [
        # Admitted: SM90 H64 and deterministic H32; SM100/SM103/SM107 H64 and compact H32; deterministic on both families.
        _envelope_case((9, 0), id="sm90-h64"),
        _envelope_case((9, 0), deterministic=True, id="deterministic-sm90"),
        _envelope_case((9, 0), deterministic=True, h=32, topk=512, id="deterministic-sm90-h32-topk512"),
        _envelope_case((10, 0), id="sm100-h64"),
        _envelope_case((10, 0), h=32, id="sm100-h32"),
        _envelope_case((10, 3), id="sm103-h64"),
        _envelope_case((10, 7), id="sm107-h64"),
        _envelope_case((10, 3), deterministic=True, id="deterministic-sm103"),
        _envelope_case((10, 7), deterministic=True, id="deterministic-sm107"),
        # Architecture: SM90 and the validated SM100-family devices only.
        _envelope_case((8, 0), _ARCH_ERROR, id="sm80"),
        _envelope_case((11, 0), _ARCH_ERROR, id="sm110"),
        _envelope_case((12, 0), _ARCH_ERROR, id="sm120"),
        # Rule 7: a DSL below the runtime floor, or without sm_107a on SM107, is declined by version.
        _envelope_case((10, 0), (RuntimeError, r"IndexerBackward requires nvidia-cutlass-dsl >= [\d.]+; found 4\.6\.2"), dsl="old", id="old-dsl"),
        _envelope_case((10, 7), (RuntimeError, "SM107 requires a CuTe DSL build supporting sm_107a"), dsl="no_sm107a", id="sm107-no-sm107a-dsl"),
        # Tile shapes the kernels build: H (TCGEN05 / WGMMA M), D, block_I, whole top-k blocks.
        _envelope_case((9, 0), (ValueError, "SM90 IndexerBackward requires H=64"), h=32, id="sm90-h32"),
        _envelope_case((9, 0), (ValueError, "SM90 IndexerBackward requires H=64"), h=128, id="sm90-h128"),
        _envelope_case((10, 0), (ValueError, "requires H=32 or H=64"), h=48, id="sm100-h48"),
        _envelope_case((10, 0), (ValueError, "requires H=32 or H=64"), h=128, id="sm100-h128"),
        _envelope_case((10, 0), (ValueError, "requires D=128"), d=64, id="d64"),
        _envelope_case((10, 0), (ValueError, "requires block_I=128"), block_I=64, id="block_i64"),
        _envelope_case((10, 0), (ValueError, "multiple of block_I"), topk=192, id="topk192"),
        # The relu gate reads the scaled score, so only a finite positive scale is served.
        _envelope_case((10, 0), (ValueError, "finite sm_scale > 0"), sm_scale=0.0, id="sm_scale_zero"),
        _envelope_case((10, 0), (ValueError, "finite sm_scale > 0"), sm_scale=-0.5, id="sm_scale_negative"),
        _envelope_case((10, 0), (ValueError, "finite sm_scale > 0"), sm_scale=float("nan"), id="sm_scale_nan"),
    ],
)
def test_DSA_indexer_backward_check_support_envelope(monkeypatch, capability, deterministic, dsl, h, d, block_I, topk, sm_scale, error):
    """check_support admits exactly what the kernels serve natively and declines
    everything else -- architecture, DSL version, tile shape, sm_scale -- with a
    clean error before ``attn_score`` is touched. Capability and DSL version are
    patched, so every case runs on any CUDA device."""
    try:
        from cudnn import DSA
        import cudnn.frost.buffers as buffers
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to build IndexerBackward tensor descriptors")

    b, s_q, s_k = 1, 2, 256
    attn_score = torch.randn((b, s_q, topk), dtype=torch.float32, device="cuda")
    plan = DSA.IndexerBackward(
        sample_index_q=torch.empty((b, s_q, h, d), dtype=torch.bfloat16, device="cuda"),
        sample_weights=torch.empty((b, s_q, h), dtype=torch.bfloat16, device="cuda"),
        sample_index_k=torch.empty((b, s_k, d), dtype=torch.bfloat16, device="cuda"),
        sample_d_index_q=torch.empty((b, s_q, h, d), dtype=torch.bfloat16, device="cuda"),
        sample_d_weights=torch.empty((b, s_q, h), dtype=torch.bfloat16, device="cuda"),
        sample_d_index_k=torch.empty((b, s_k, d), dtype=torch.bfloat16, device="cuda"),
        sample_attn_score=attn_score,
        sample_index_score=torch.empty((b, s_q, topk), dtype=torch.float32, device="cuda"),
        sample_topk_indices=torch.empty((b, s_q, topk), dtype=torch.int32, device="cuda"),
        sm_scale=sm_scale,
        block_I=block_I,
        deterministic=deterministic,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    if dsl == "old":
        monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.6.2")))
    elif dsl in ("sm107a", "no_sm107a"):
        monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: dsl == "sm107a")

    attn_before = attn_score.clone()
    if error is None:
        assert plan.check_support()
    else:
        with pytest.raises(error[0], match=error[1]):
            plan.check_support()
    assert torch.equal(attn_score, attn_before)


@pytest.mark.L0
def test_DSA_indexer_backward_packed_shapes_reuse_compilation(monkeypatch):
    """GitHub #1188: packed training changes (B, Sq, Sk) every step; once a TopK bucket's
    kernels are compiled, new shapes must run without compiling again."""
    _require_sm100()
    try:
        import cutlass.cute as cute
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    def forbidden_compile(*args, **kwargs):
        raise AssertionError("indexer backward recompiled for a new packed shape")

    for i, (s_q, s_kv) in enumerate([(64, 1024), (160, 3072), (96, 2048)]):
        cfg = dict(b=1, s_q=s_q, s_kv=s_kv, head_dim=128, qhead_per_kv_head=64, topk=512)
        index_q, weights, index_k, attn_score, index_score, topk_indices = _allocate(cfg, sm_scale=1.0)
        attn_score_ref, index_score_ref = attn_score.clone(), index_score.clone()
        result = DSA.indexer_backward_wrapper(
            index_q,
            weights,
            index_k,
            attn_score,
            index_score,
            topk_indices,
            sm_scale=1.0,
            loss_coeff=float(s_q),
            grad_loss=torch.ones((), dtype=torch.float32, device="cuda"),
            block_I=128,
        )
        torch.cuda.synchronize()
        check_ref_indexer_backward(
            index_q,
            weights,
            index_k,
            attn_score_ref,
            index_score_ref,
            topk_indices,
            result["d_index_q"],
            result["d_weights"],
            result["d_index_k"],
            sm_scale=1.0,
            grad_scale=1.0,
        )
        if i == 0:
            monkeypatch.setattr(cute, "compile", forbidden_compile)


@pytest.mark.L1
@torch_fork_set_rng(seed=1706)
def test_DSA_indexer_backward_deterministic_packed_shapes_reuse_compilation(monkeypatch):
    """Deterministic producer artifacts key plane policy and tile facts, not
    changing packed B/Sq/Sk extents.  The second shape also makes every default
    producer CTA consume at least three rows."""
    _require_indexer_backward_gpu()
    try:
        import cutlass.cute as cute
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    def forbidden_compile(*args, **kwargs):
        raise AssertionError("deterministic indexer backward recompiled for a new packed shape")

    for i, (b, s_q, s_kv) in enumerate([(1, 7, 128), (2, 193, 257)]):
        cfg = dict(b=b, s_q=s_q, s_kv=s_kv, head_dim=128, qhead_per_kv_head=64, topk=128)
        index_q, weights, index_k, attn_score, index_score, topk_indices = _allocate(cfg, sm_scale=1.0)
        attn_score_ref, index_score_ref = attn_score.clone(), index_score.clone()
        result = DSA.indexer_backward_wrapper(
            index_q,
            weights,
            index_k,
            attn_score,
            index_score,
            topk_indices,
            sm_scale=1.0,
            loss_coeff=float(b * s_q),
            grad_loss=torch.ones((), dtype=torch.float32, device="cuda"),
            block_I=128,
            deterministic=True,
        )
        torch.cuda.synchronize()
        check_ref_indexer_backward(
            index_q,
            weights,
            index_k,
            attn_score_ref,
            index_score_ref,
            topk_indices,
            result["d_index_q"],
            result["d_weights"],
            result["d_index_k"],
            sm_scale=1.0,
            grad_scale=1.0,
            **_REF_TOL,
        )
        if i == 0:
            monkeypatch.setattr(cute, "compile", forbidden_compile)


# ===========================================================================
# Regression coverage for the output/plan-signature validation on the default
# indexer backward (SM100/SM90):
#   * illegal output dtypes raise BEFORE kernel 1 overwrites attn_score;
#   * wrong-rank / wrong-shape / non-contiguous plans are rejected up front;
#   * a direct plan or a cached wrapper plan reused with a mismatched
#     shape/stride signature raises (no fail-dirty);
#   * an fp32 d_index_k buffer is zeroed internally (result independent of the
#     buffer's incoming contents).
# The validation lives in the arch-independent plan/wrapper layer; the runs
# are pinned to SM100, the arch this suite's default kernels are built on.
# ===========================================================================

_IDXBWD_CFG = {
    "b": 1,
    "s_q": 128,
    "s_kv": 512,
    "head_dim": 128,
    "qhead_per_kv_head": 64,
    "topk": 512,
}
_IDXBWD_SM_SCALE = 1.0


def _import_dsa():
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    return DSA


def _idxbwd_inputs():
    """Deterministic inputs + a grad_loss/loss_coeff pair giving grad_scale=1."""
    (
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_indices,
    ) = _allocate(_IDXBWD_CFG, sm_scale=_IDXBWD_SM_SCALE)
    loss_coeff = float(_IDXBWD_CFG["b"] * _IDXBWD_CFG["s_q"])  # grad_scale = 1.0
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")
    return index_q, weights, index_k, attn_score, index_score, topk_indices, loss_coeff, grad_loss


def _assert_rejected_before_mutation(check, call, attn_score, index_score, match=None):
    """``call`` raises ValueError (matching ``match`` when given) and leaves both score buffers untouched.

    Kernel 1 overwrites ``attn_score`` in place, so a check that runs after
    it is fail-dirty even when it raises; ``index_score`` is read-only.
    """
    snapshots = (attn_score.clone(), index_score.clone())
    with pytest.raises(ValueError, match=match):
        call()
    torch.cuda.synchronize()
    for name, buffer, before in zip(("attn_score", "index_score"), (attn_score, index_score), snapshots):
        assert torch.equal(buffer, before), f"{name} mutated before the {check} (fail-dirty)"


@pytest.mark.L0
@pytest.mark.parametrize(
    "case",
    [
        # Output dtypes the kernel cannot produce faithfully (wrapper, cache miss).
        "dtype_fp32_d_index_q",
        "dtype_fp32_d_weights",
        "dtype_fp16_d_weights",
        "dtype_fp16_d_index_k",
        # Shapes inconsistent with index_q (wrapper cache miss; directly-built plan).
        "shape_d_weights_wrapper",
        "shape_attn_score_plan",
        # A non-compact index_k: K/dK are addressed with a hard-coded (D, 1) stride.
        "noncontiguous_index_k_plan",
        "noncontiguous_index_k_wrapper",
        # Wrong ranks raise a clean error instead of a tuple-unpack failure.
        "ndim_index_q_wrapper",
        "ndim_index_k_wrapper",
        "ndim_topk_indices_wrapper",
        "ndim_index_q_plan",
        # Runtime tensors that differ from the compiled plan's descriptors.
        "execute_shape_attn_score",
        "execute_noncontiguous_attn_score",
        "execute_noncontiguous_d_weights",
        "cache_hit_noncontiguous_attn_score",
    ],
)
@torch_fork_set_rng(seed=0)
def test_DSA_indexer_backward_rejects_malformed_tensors_before_mutation(case):
    """Malformed tensors -- illegal output dtypes, inconsistent shapes or ranks,
    non-compact layouts, and runtime tensors that differ from a compiled plan
    (directly built or a wrapper cache hit) -- raise ValueError before kernel 1
    overwrites ``attn_score``; ``index_score`` is read-only throughout."""
    _require_sm100()
    DSA = _import_dsa()
    iq, w, ik, attn, idx, tk, loss_coeff, grad_loss = _idxbwd_inputs()
    b, s_q, h, _ = iq.shape
    topk = tk.shape[-1]
    common = dict(sm_scale=_IDXBWD_SM_SCALE, loss_coeff=loss_coeff, grad_loss=grad_loss, block_I=128)

    def wrapper_call(index_q=iq, index_k=ik, attn_score=attn, topk_indices=tk, **outputs):
        return lambda: DSA.indexer_backward_wrapper(index_q, w, index_k, attn_score, idx, topk_indices, **common, **outputs)

    def build_plan(**samples):
        kwargs = dict(
            sample_index_q=iq,
            sample_weights=w,
            sample_index_k=ik,
            sample_d_index_q=torch.empty_like(iq),
            sample_d_weights=torch.empty_like(w),
            sample_d_index_k=torch.empty_like(ik),
            sample_attn_score=attn,
            sample_index_score=idx,
            sample_topk_indices=tk,
        )
        kwargs.update(samples)
        return DSA.IndexerBackward(**kwargs, sm_scale=_IDXBWD_SM_SCALE, block_I=128)

    match = None
    if case.startswith("dtype_"):
        field, dtype = {
            "dtype_fp32_d_index_q": ("d_index_q", torch.float32),
            # The kernel's dW store rounds the fp32 accumulator to bf16, so an
            # fp32 buffer would silently carry bf16 precision.
            "dtype_fp32_d_weights": ("d_weights", torch.float32),
            "dtype_fp16_d_weights": ("d_weights", torch.float16),
            "dtype_fp16_d_index_k": ("d_index_k", torch.float16),
        }[case]
        like = {"d_index_q": iq, "d_weights": w, "d_index_k": ik}[field]
        call = wrapper_call(**{field: torch.empty_like(like, dtype=dtype)})
    elif case == "shape_d_weights_wrapper":
        call = wrapper_call(d_weights=torch.empty(b, s_q, h + 1, dtype=torch.bfloat16, device=iq.device))
    elif case == "shape_attn_score_plan":
        call = build_plan(sample_attn_score=torch.empty(b, s_q, topk + 1, dtype=torch.float32, device=iq.device)).check_support
    elif case == "noncontiguous_index_k_plan":
        call = build_plan(sample_index_k=_noncontiguous_like(ik)).check_support
    elif case == "noncontiguous_index_k_wrapper":
        call = wrapper_call(index_k=_noncontiguous_like(ik))
    elif case == "ndim_index_q_wrapper":
        call, match = wrapper_call(index_q=iq[:, :, 0]), "index_q must be 4D"
    elif case == "ndim_index_k_wrapper":
        call, match = wrapper_call(index_k=ik[0]), "index_k must be 3D"
    elif case == "ndim_topk_indices_wrapper":
        call, match = wrapper_call(topk_indices=tk[0]), "topk_indices must be 3D"
    elif case == "ndim_index_q_plan":
        call, match = (lambda: build_plan(sample_index_q=iq[:, :, 0])), "sample_index_q must be 4D"
    elif case.startswith("execute_"):
        plan = build_plan()
        assert plan.check_support()
        plan.compile()
        ws = _workspace_for(plan)
        dq, dw, dk = torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik)
        if case == "execute_shape_attn_score":
            # An extra top-k column holding meaningful data.
            attn = torch.softmax(torch.randn(b, s_q, topk + 1, device=iq.device), dim=-1).float()
        elif case == "execute_noncontiguous_attn_score":
            attn = _noncontiguous_like(attn)
        else:
            dw = _noncontiguous_like(dw)
        call = lambda: plan.execute(iq, w, ik, dq, dw, dk, attn, idx, tk, grad_loss, loss_coeff=loss_coeff, workspace=ws)
    else:
        assert case == "cache_hit_noncontiguous_attn_score"
        # A first contiguous call populates the wrapper cache; the second has the
        # identical key but a strided attn_score, which the cached plan's
        # execute-time signature check must reject.
        DSA.indexer_backward_wrapper(iq, w, ik, attn.clone(), idx.clone(), tk, **common)
        torch.cuda.synchronize()
        attn = _noncontiguous_like(attn)
        call = wrapper_call(attn_score=attn)

    _assert_rejected_before_mutation(case, call, attn, idx, match=match)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_DSA_indexer_backward_d_index_k_output_semantics():
    """An fp32 d_index_k is the accumulator itself and is zeroed inside execute
    (the dK epilogue atomic-adds), so its incoming contents do not leak into the
    result. A bf16 d_index_k accumulates in private column-permuted scratch that
    the trailing cast un-permutes, and holds the same gradient column for column."""
    _require_sm100()
    DSA = _import_dsa()
    iq, w, ik, attn, idx, tk, loss_coeff, grad_loss = _idxbwd_inputs()
    common = dict(sm_scale=_IDXBWD_SM_SCALE, loss_coeff=loss_coeff, grad_loss=grad_loss, block_I=128)

    def run(d_index_k):
        return DSA.indexer_backward_wrapper(iq, w, ik, attn.clone(), idx.clone(), tk, d_index_k=d_index_k, **common)["d_index_k"]

    dk_fp32 = run(torch.zeros_like(ik, dtype=torch.float32)).clone()
    dk_poisoned = run(torch.full_like(ik, 999.0, dtype=torch.float32))
    dk_bf16 = run(torch.empty_like(ik, dtype=torch.bfloat16))
    torch.cuda.synchronize()

    assert torch.isfinite(dk_poisoned).all()
    assert dk_fp32.abs().amax() > 0
    # Only the FP32 atomic order differs between runs (~1e-3); a surviving 999.0
    # offset would mean the buffer was not zeroed.
    max_diff = (dk_poisoned.double() - dk_fp32.double()).abs().max().item()
    assert max_diff < 1.0, f"fp32 d_index_k not zeroed internally: max|poisoned - zeroed| = {max_diff:.3e}"
    # A wrong column order would move whole values, far outside one bf16 rounding step.
    assert dk_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(dk_bf16.float(), dk_fp32.to(torch.bfloat16).float(), rtol=2**-7, atol=1e-3 * dk_fp32.abs().amax().item())


def _workspace_for(plan, device="cuda"):
    """The caller-owned scratch a plan carves at execute (R2): ``None`` when it needs none."""
    nbytes = plan.scratch_workspace_bytes()
    return torch.empty(nbytes, dtype=torch.uint8, device=device) if nbytes else None


def _noncontiguous_like(sample):
    """A tensor with ``sample``'s shape/dtype/device but a strided (non-dense)
    layout, so its stride differs from a contiguous descriptor's."""
    padded = torch.empty(*sample.shape, 2, dtype=sample.dtype, device=sample.device)
    view = padded[..., 0]
    assert view.shape == sample.shape and not view.is_contiguous()
    view.copy_(sample)
    return view


# ===========================================================================
# Rule 8 detectors (python/cudnn/AGENTS.md R2 / R9): the plan owns no device
# memory. The fp32 dK accumulator behind a bf16 d_index_k is carved from the
# caller's workspace; execute() allocates nothing and never blocks the host.
# ===========================================================================


def _build_plan(DSA, dk_dtype, inputs, deterministic=False):
    """A checked IndexerBackward plus its output buffers (bf16 dW: the kernel
    stores dW in bf16 only)."""
    iq, w, ik, attn, idx, tk, _, _ = inputs
    outputs = (torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik, dtype=dk_dtype))
    plan = DSA.IndexerBackward(
        sample_index_q=iq,
        sample_weights=w,
        sample_index_k=ik,
        sample_d_index_q=outputs[0],
        sample_d_weights=outputs[1],
        sample_d_index_k=outputs[2],
        sample_attn_score=attn,
        sample_index_score=idx,
        sample_topk_indices=tk,
        sm_scale=_IDXBWD_SM_SCALE,
        block_I=128,
        deterministic=deterministic,
    )
    assert plan.check_support()
    return plan, outputs


@pytest.mark.L0
@pytest.mark.parametrize(
    "deterministic,dk_dtype",
    [(False, torch.bfloat16), (False, torch.float32), (True, torch.bfloat16)],
    ids=["bf16_d_index_k", "fp32_d_index_k", "deterministic"],
)
@torch_fork_set_rng(seed=0)
def test_execute_allocates_nothing_and_never_synchronizes(monkeypatch, deterministic, dk_dtype, compile_allocates_nothing):
    """R11 + R9: ``compile()`` builds every kernel the plan launches, from fake
    operands and without allocating; ``execute()`` then never compiles (so a
    build failure cannot surface after kernel 1 has overwritten ``attn_score``),
    and with the caller's workspace three warm executes leave the torch caching
    allocator's allocation count unchanged. The rule8_detector conftest hook
    arms ``torch.cuda.set_sync_debug_mode("error")`` around every execute, so a
    host sync fails the test too."""
    try:
        import cutlass.cute as cute
        from cudnn.deepseek_sparse_attention.indexer_backward import deterministic_dk_sm100, indexer_backward_sm100, indexer_backward_sm90
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_indexer_backward_gpu()
    DSA = _import_dsa()
    inputs = _idxbwd_inputs()
    iq, w, ik, attn, idx, tk, loss_coeff, grad_loss = inputs
    plan, (dq, dw, dk) = _build_plan(DSA, dk_dtype, inputs, deterministic=deterministic)
    ws = _workspace_for(plan)
    if deterministic or dk_dtype == torch.bfloat16:
        assert ws is not None, "this configuration carves scratch and must declare it"

    # Fresh caches, so the build must happen in this plan's compile() rather
    # than be inherited from an earlier test.
    for module in (indexer_backward_sm100, indexer_backward_sm90):
        monkeypatch.setattr(module, "_compile_cache", {})
        monkeypatch.setattr(module, "_score_grad_cute_cache", {})
    monkeypatch.setattr(deterministic_dk_sm100, "_compile_cache", {})
    real_compile = cute.compile
    compiles = []

    def counting_compile(*args, **kwargs):
        compiles.append(type(args[0]).__name__)
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(cute, "compile", counting_compile)
    compile_allocates_nothing(plan)
    expected = 3 if deterministic else 2
    assert len(compiles) == expected, f"compile() built {compiles}, expected {expected} kernels"

    def forbidden_compile(*args, **kwargs):
        raise AssertionError(f"execute() compiled {type(args[0]).__name__}; compile() must have built it")

    monkeypatch.setattr(cute, "compile", forbidden_compile)

    # kernel 1 overwrites attn_score: one pristine copy per execute, all made
    # before the allocation accounting starts
    attns = [attn.clone() for _ in range(4)]

    def run(aq):
        plan.execute(iq, w, ik, dq, dw, dk, aq, idx, tk, grad_loss, loss_coeff=loss_coeff, workspace=ws)

    # warm the torch-side caches outside the accounting window
    run(attns[0])
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    for aq in attns[1:]:
        run(aq)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations, "IndexerBackward.execute allocated device memory (Rule 8, R2)"
    for name, t in (("d_index_q", dq), ("d_weights", dw), ("d_index_k", dk)):
        assert torch.isfinite(t.float()).all(), f"{name} contains NaN/Inf"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_bf16_d_index_k_requires_workspace():
    """A bf16 d_index_k needs the ``B * S_k * D`` fp32 accumulator:
    ``scratch_workspace_bytes()`` says so,
    ``execute(workspace=None)`` raises the WorkspaceCarver error before kernel 1
    overwrites attn_score, and an undersized buffer is rejected the same way.
    An fp32 d_index_k needs no scratch at all."""
    _require_indexer_backward_gpu()
    DSA = _import_dsa()
    inputs = _idxbwd_inputs()
    iq, w, ik, attn, idx, tk, loss_coeff, grad_loss = inputs
    b, s_k, d = ik.shape

    plan, (dq, dw, dk) = _build_plan(DSA, torch.bfloat16, inputs)
    plan.compile()
    expected = ws_align(b * s_k * d * 4)
    assert plan.scratch_workspace_bytes() == expected

    aq = attn.clone()
    aq_pre = aq.clone()
    with pytest.raises(ValueError, match=r"requires a \d+-byte workspace"):
        plan.execute(iq, w, ik, dq, dw, dk, aq, idx, tk, grad_loss, loss_coeff=loss_coeff, workspace=None)
    short = torch.empty(expected - 128, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match=r"requires a \d+-byte workspace"):
        plan.execute(iq, w, ik, dq, dw, dk, aq, idx, tk, grad_loss, loss_coeff=loss_coeff, workspace=short)
    torch.cuda.synchronize()
    assert torch.equal(aq, aq_pre), "missing workspace must be rejected before kernel 1 mutates attn_score (fail-dirty)"

    plan32, (dq32, dw32, dk32) = _build_plan(DSA, torch.float32, inputs)
    plan32.compile()
    assert plan32.scratch_workspace_bytes() == 0
    plan32.execute(iq, w, ik, dq32, dw32, dk32, attn.clone(), idx, tk, grad_loss, loss_coeff=loss_coeff)
    torch.cuda.synchronize()
    assert torch.isfinite(dk32).all()


@pytest.mark.parametrize(
    "dk_dtype,repeats,topk_indices_global",
    [
        pytest.param(torch.float32, 3, False, marks=pytest.mark.L0, id="fp32-dk-local-ids"),
        pytest.param(torch.float32, 3, True, marks=pytest.mark.L0, id="fp32-dk-global-ids"),
        pytest.param(torch.bfloat16, 3, False, marks=pytest.mark.L1, id="bf16-dk-local-ids"),
        pytest.param(torch.float32, 1000, False, marks=pytest.mark.L2, id="fp32-dk-repeat1000"),
    ],
)
@torch_fork_set_rng(seed=1701)
def test_DSA_indexer_backward_deterministic_contract(dk_dtype, repeats, topk_indices_global):
    """The opt-in path owns/reset its exact scratch and reproduces every
    output bitwise across the fixed producer-grid boundary."""
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_backward.deterministic_dk_sm100 import (
            NUM_DK_PRODUCER_CTAS,
            NUM_DK_PLANES,
            deterministic_dk_workspace_bytes,
        )
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_indexer_backward_gpu()

    cfg = dict(b=2, s_q=NUM_DK_PRODUCER_CTAS // 2 + 1, s_kv=257, head_dim=128, qhead_per_kv_head=64, topk=512)
    index_q, weights, index_k, attn_source, index_score, topk_indices = _allocate(cfg, sm_scale=1.0)
    reference_topk_indices = topk_indices
    if topk_indices_global:
        batch_offsets = torch.arange(cfg["b"], dtype=torch.int32, device="cuda").view(cfg["b"], 1, 1) * cfg["s_kv"]
        topk_indices = torch.where(topk_indices >= 0, topk_indices + batch_offsets, topk_indices)
    attn = attn_source.clone()
    d_index_q = torch.empty_like(index_q)
    d_weights = torch.empty_like(weights, dtype=torch.bfloat16)
    d_index_k = torch.empty_like(index_k, dtype=dk_dtype)
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")
    plan = DSA.IndexerBackward(
        sample_index_q=index_q,
        sample_weights=weights,
        sample_index_k=index_k,
        sample_d_index_q=d_index_q,
        sample_d_weights=d_weights,
        sample_d_index_k=d_index_k,
        sample_attn_score=attn,
        sample_index_score=index_score,
        sample_topk_indices=topk_indices,
        sm_scale=1.0,
        block_I=128,
        topk_indices_global=topk_indices_global,
        deterministic=True,
    )
    assert plan.check_support()
    plan.compile()
    expected = deterministic_dk_workspace_bytes(cfg["b"], cfg["s_kv"], cfg["head_dim"])
    assert expected == ws_align(NUM_DK_PLANES * cfg["b"] * cfg["s_kv"] * cfg["head_dim"] * 4)
    assert plan.scratch_workspace_bytes() == expected
    workspace = torch.empty(expected, dtype=torch.uint8, device="cuda")

    # Workspace validation is fail-clean: score scratch has not been touched.
    attn.copy_(attn_source)
    with pytest.raises(ValueError, match="workspace"):
        plan.execute(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            attn,
            index_score,
            topk_indices,
            grad_loss,
            loss_coeff=float(cfg["b"] * cfg["s_q"]),
            workspace=workspace[:-1],
        )
    torch.testing.assert_close(attn, attn_source, rtol=0.0, atol=0.0)

    def run():
        attn.copy_(attn_source)
        workspace.fill_(0xA5)
        d_index_q.fill_(float("nan"))
        d_weights.fill_(float("nan"))
        d_index_k.fill_(float("nan"))
        plan.execute(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            attn,
            index_score,
            topk_indices,
            grad_loss,
            loss_coeff=float(cfg["b"] * cfg["s_q"]),
            workspace=workspace,
        )
        torch.cuda.synchronize()
        return tuple(t.clone() for t in (d_index_q, d_weights, d_index_k, attn))

    reference = run()
    for repeat in range(repeats):
        actual = run()
        for name, actual_tensor, reference_tensor in zip(("d_index_q", "d_weights", "d_index_k", "grad_signal"), actual, reference):
            assert torch.equal(actual_tensor, reference_tensor), f"{name} changed at repeat {repeat}"

    check_ref_indexer_backward(
        index_q,
        weights,
        index_k,
        attn_source,
        index_score,
        reference_topk_indices,
        reference[0],
        reference[1],
        reference[2],
        sm_scale=1.0,
        grad_scale=1.0,
    )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("dk_dtype", [torch.bfloat16, torch.float32], ids=["bf16-dk", "fp32-dk"])
def test_sm90_deterministic_h32_topk512(dk_dtype):
    """Replay compact H32 with invalid block IDs; packing must preserve each gradient."""
    _require_indexer_backward_gpu()
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("SM90 compact H32 kernel")
    from determinism_utils import assert_golden, assert_replays
    from deepseek_sparse_attention.cutedsl.test_DSA_indexer_determinism import backward_reference, backward_run, backward_sample, batch, check_batch

    samples = [backward_sample("sparse", queries=5, keys=521, heads=32, topk=512, invalid=True, seed=91 + i) for i in range(2)]
    inputs = batch(samples)

    def run(values):
        return backward_run(values, "sparse", dk_dtype, global_indices=True)

    actual = assert_replays(lambda: run(inputs))
    backward_reference(inputs, actual, "sparse")
    check_batch(samples, run)
    assert_golden(f"dsa-indexer-sm90-h32-topk512-{str(dk_dtype).removeprefix('torch.')}", inputs, actual)


def _sm90_dk_destination_case(s_q, dk_dtype, *, deterministic=False):
    from warm_stress import StressCase

    _require_sm90()
    DSA = _import_dsa()
    s_kv, topk, block_I = 4096, 2048, 128
    index_q = torch.ones((1, s_q, 64, 128), dtype=torch.bfloat16, device="cuda")
    index_k = index_q.new_ones((1, s_kv, 128))
    weights = torch.zeros_like(index_q[..., 0])
    weights[..., 0] = 1
    key_ids = torch.randperm(s_kv, device=index_q.device)[:topk]
    topk_indices = key_ids.int().expand(1, s_q, topk).contiguous()

    # Only head 0 contributes, so each selected key gets index_score - target.
    # Tiles i and i + 3 reuse the same index buffer. Exactly one has nonzero dK.
    dk_by_slot = torch.zeros((topk // block_I, block_I), dtype=torch.float32, device=index_q.device)
    dk_by_slot[::2, ::2] = -0.5 / topk
    dk_by_slot[::2, 1::2] = 0.5 / topk
    dk_by_slot = dk_by_slot.flatten()
    index_score = torch.full((1, s_q, topk), 1.0 / topk, dtype=torch.float32, device=index_q.device)
    target = index_score - dk_by_slot
    attn_score = torch.empty_like(target)
    grad_loss = index_score.new_ones(())

    expected = {
        "d_index_q": torch.zeros_like(index_q),
        "d_weights": torch.zeros_like(weights),
        "d_index_k": torch.zeros_like(index_k, dtype=dk_dtype),
    }
    expected["d_index_k"][0, key_ids] = dk_by_slot[:, None].to(dk_dtype)
    grads = {name: torch.empty_like(value) for name, value in expected.items()}

    def launch():
        attn_score.copy_(target)
        DSA.indexer_backward_wrapper(
            index_q,
            weights,
            index_k,
            attn_score,
            index_score,
            topk_indices,
            grad_loss,
            block_I=block_I,
            deterministic=deterministic,
            **grads,
        )

    return StressCase(
        name="SM90 indexer backward dK destination rows",
        launch=launch,
        outputs={**grads, "attn_score": attn_score},
        reference={**expected, "attn_score": (index_score - target) / s_q},
        thread_blocks=s_q,
        refills_per_launch=topk // block_I - 3,
    )


@pytest.mark.L0
@pytest.mark.parametrize(
    "deterministic,dk_dtype",
    [(False, torch.bfloat16), (True, torch.float32)],
    ids=["ordinary-bf16-dk", "deterministic-fp32-dk"],
)
@torch_fork_set_rng(seed=77)
def test_sm90_indexer_backward_dk_destination_rows(deterministic, dk_dtype):
    case = _sm90_dk_destination_case(2, dk_dtype, deterministic=deterministic)
    case.launch()
    torch.testing.assert_close(case.outputs, case.reference, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@torch_fork_set_rng(seed=77)
def test_sm90_indexer_backward_dk_destination_rows_warm_refill():
    from warm_stress import assert_warm_stress

    assert_warm_stress(_sm90_dk_destination_case(512, torch.float32))


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    "h,b,s_q,s_kv,topk,dk_planes,dk_dtype,topk_indices_global",
    [
        pytest.param(32, 1, 3, 384, 384, 96, torch.float32, False, marks=pytest.mark.L0, id="h32-private-fold-topk384"),
        # Compact H32: with 96 planes, 194 rows make producer zero revisit its plane twice.
        pytest.param(32, 2, 97, 512, 512, 96, torch.float32, False, marks=pytest.mark.L0, id="h32-topk512-fp32-local-ids"),
        pytest.param(32, 2, 97, 512, 512, 96, torch.bfloat16, True, marks=pytest.mark.L0, id="h32-topk512-bf16-global-ids"),
        pytest.param(32, 2, 97, 2048, 2048, 96, torch.float32, True, marks=pytest.mark.L0, id="h32-topk2048-fp32-global-ids"),
        # Larger compile-time grids; the last case has one more row than planes,
        # so plane zero is reused before the fixed-order reducer converts it.
        pytest.param(64, 1, 128, 128, 128, 128, torch.float32, False, marks=pytest.mark.L1, id="planes128-single-row-stripe"),
        pytest.param(64, 1, 148, 128, 128, 148, torch.float32, False, marks=pytest.mark.L1, id="planes148-single-row-stripe"),
        pytest.param(64, 1, 149, 128, 128, 148, torch.bfloat16, False, marks=pytest.mark.L1, id="planes148-bf16-reused-plane"),
        # Pin the deterministic dW strategy boundary: topk384 keeps the
        # private-slot fold; topk512 selects the lane-quad fold and crosses a
        # 96-plane wave boundary.
        pytest.param(64, 1, 2, 512, 384, 96, torch.float32, False, marks=pytest.mark.L1, id="dw-private-fold-topk384"),
        pytest.param(64, 1, 97, 512, 512, 96, torch.float32, False, marks=pytest.mark.L1, id="dw-quad-fold-topk512-multi-wave"),
        # Large top-k and repeated producer-row handoffs (193 rows over 96 planes).
        pytest.param(64, 1, 2, 1024, 1024, 96, torch.float32, False, marks=pytest.mark.L1, id="short-topk1024"),
        pytest.param(64, 1, 2, 2048, 2048, 96, torch.float32, False, marks=pytest.mark.L1, id="short-topk2048"),
        pytest.param(64, 1, 193, 2048, 896, 96, torch.float32, False, marks=pytest.mark.L1, id="multi-wave-topk896"),
        pytest.param(64, 1, 193, 2048, 2048, 96, torch.float32, False, marks=pytest.mark.L1, id="multi-wave-topk2048"),
    ],
)
@torch_fork_set_rng(seed=1711)
def test_DSA_indexer_backward_deterministic_reproducible_and_correct(h, b, s_q, s_kv, topk, dk_planes, dk_dtype, topk_indices_global):
    """Deterministic execution reproduces every output bit across runs and matches
    the reference, over compact H32, the larger plane grids (exact scratch size),
    large top-k and repeated producer handoffs. Canary tails check that the M64
    tile never escapes the compact H32 dQ/dW stores."""
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_backward.deterministic_dk_sm100 import deterministic_dk_workspace_bytes
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_indexer_backward_gpu()

    cfg = dict(b=b, s_q=s_q, s_kv=s_kv, head_dim=128, qhead_per_kv_head=h, topk=topk)
    index_q, weights, index_k, attn_source, index_score, topk_indices = _allocate(cfg, sm_scale=1.0)
    reference_topk_indices = topk_indices
    if topk_indices_global:
        batch_offsets = torch.arange(b, dtype=torch.int32, device="cuda").view(b, 1, 1) * s_kv
        topk_indices = torch.where(topk_indices >= 0, topk_indices + batch_offsets, topk_indices)
    attn = attn_source.clone()
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")

    guard_elems = 256
    guard_value = 23.0
    dq_storage = torch.full((index_q.numel() + guard_elems,), guard_value, dtype=index_q.dtype, device=index_q.device)
    dw_storage = torch.full((weights.numel() + guard_elems,), guard_value, dtype=weights.dtype, device=weights.device)
    d_index_q = dq_storage[: index_q.numel()].view_as(index_q)
    d_weights = dw_storage[: weights.numel()].view_as(weights)
    d_index_k = torch.empty_like(index_k, dtype=dk_dtype)
    workspace_bytes = deterministic_dk_workspace_bytes(b, s_kv, 128, dk_planes)
    assert workspace_bytes == ws_align(dk_planes * b * s_kv * 128 * 4)
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")

    def run():
        attn.copy_(attn_source)
        workspace.fill_(0xA5)
        for output in (d_index_q, d_weights, d_index_k):
            output.fill_(float("nan"))
        DSA.indexer_backward_wrapper(
            index_q,
            weights,
            index_k,
            attn,
            index_score,
            topk_indices,
            grad_loss=grad_loss,
            # loss_coeff / (B * S_q) == 1.0 matches the reference's unit grad_scale.
            loss_coeff=float(b * s_q),
            d_index_q=d_index_q,
            d_weights=d_weights,
            d_index_k=d_index_k,
            workspace=workspace,
            deterministic=True,
            deterministic_dk_planes=dk_planes,
            topk_indices_global=topk_indices_global,
        )
        return tuple(t.clone() for t in (d_index_q, d_weights, d_index_k, attn))

    assert_bitwise_runs(run, label=f"H{h} topk={topk} planes={dk_planes} {dk_dtype=} {topk_indices_global=}")
    torch.testing.assert_close(dq_storage[index_q.numel() :], torch.full_like(dq_storage[index_q.numel() :], guard_value), rtol=0.0, atol=0.0)
    torch.testing.assert_close(dw_storage[weights.numel() :], torch.full_like(dw_storage[weights.numel() :], guard_value), rtol=0.0, atol=0.0)
    check_ref_indexer_backward(
        index_q,
        weights,
        index_k,
        attn_source,
        index_score,
        reference_topk_indices,
        d_index_q,
        d_weights,
        d_index_k,
        sm_scale=1.0,
        grad_scale=1.0,
        **_REF_TOL,
    )


@pytest.mark.L0
@pytest.mark.parametrize("layout", ["alias_index_q", "alias_d_index_k", "disjoint_tail"])
@torch_fork_set_rng(seed=1704)
def test_DSA_indexer_backward_deterministic_workspace_overlap(layout):
    """The live plane scratch cannot overlap a read or write operand -- rejected
    before launch, with the operand and ``attn_score`` untouched -- while a
    disjoint tail of the same allocation is a valid operand."""
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_backward.deterministic_dk_sm100 import deterministic_dk_workspace_bytes
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_indexer_backward_gpu()

    cfg = dict(b=1, s_q=96, s_kv=128, head_dim=128, qhead_per_kv_head=64, topk=128)
    index_q, weights, index_k, attn_score, index_score, topk_indices = _allocate(cfg, sm_scale=1.0)
    d_index_q = torch.empty_like(index_q)
    d_weights = torch.empty_like(weights)
    d_index_k = torch.empty_like(index_k)
    required = deterministic_dk_workspace_bytes(cfg["b"], cfg["s_kv"], cfg["head_dim"])
    q_bytes = index_q.numel() * index_q.element_size()

    if layout == "disjoint_tail":
        workspace = torch.empty(required + q_bytes, dtype=torch.uint8, device="cuda")
        operand = workspace[required:].view(index_q.dtype).view_as(index_q)
        operand.copy_(index_q)
        index_q = operand
    else:
        workspace = torch.empty(required, dtype=torch.uint8, device="cuda")
        target = index_q if layout == "alias_index_q" else d_index_k
        operand = workspace[: target.numel() * target.element_size()].view(target.dtype).view_as(target)
        if layout == "alias_index_q":
            operand.copy_(index_q)
            index_q = operand
        else:
            operand.zero_()
            d_index_k = operand

    plan = DSA.IndexerBackward(
        index_q,
        weights,
        index_k,
        d_index_q,
        d_weights,
        d_index_k,
        attn_score,
        index_score,
        topk_indices,
        deterministic=True,
    )

    class LaunchIntercepted(Exception):
        pass

    def launch_tripwire(*args, **kwargs):
        raise LaunchIntercepted

    plan._compiled_kernel = launch_tripwire
    attn_before = attn_score.clone()
    operand_before = operand.clone()

    def execute():
        plan.execute(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            attn_score,
            index_score,
            topk_indices,
            torch.ones((), dtype=torch.float32, device="cuda"),
            loss_coeff=float(cfg["s_q"]),
            workspace=workspace,
        )

    if layout == "disjoint_tail":
        # Validation passes and execution reaches the (intercepted) kernel.
        with pytest.raises(LaunchIntercepted):
            execute()
    else:
        aliased_name = layout.removeprefix("alias_")
        with pytest.raises(ValueError, match=rf"workspace must not overlap {aliased_name}"):
            execute()
        assert torch.equal(attn_score, attn_before)
        assert torch.equal(operand, operand_before)


@pytest.mark.L0
def test_DSA_indexer_backward_deterministic_rejects_invalid_policy_early(monkeypatch):
    """Invalid plane selections and an empty fixed-owner grid are rejected before
    any tensor is used: by the wrapper, the factory and the plan, and for an empty
    query before the wrapper allocates its outputs."""
    try:
        from cudnn import DSA
        from cudnn.deepseek_sparse_attention.indexer_backward.deterministic_dk_sm100 import deterministic_dk_producer_ctas
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm100 import indexer_backward_sm100
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm90 import indexer_backward_sm90
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
        return

    args = (None,) * 7
    for value in (0, 95, 97, 149, 96.0, True, None):
        with pytest.raises(ValueError, match="deterministic_dk_planes must be one of"):
            DSA.indexer_backward_wrapper(*args, deterministic=True, deterministic_dk_planes=value)
    with pytest.raises(ValueError, match="only configurable when deterministic=True"):
        DSA.indexer_backward_wrapper(*args, deterministic=False, deterministic_dk_planes=128)
    for total_rows in (0, -1):
        with pytest.raises(ValueError, match="at least one query row"):
            deterministic_dk_producer_ctas(total_rows)
    with pytest.raises(ValueError, match="only configurable when deterministic=True"):
        indexer_backward_sm100(1, 1, 128, 64, 128, 128, deterministic=False, deterministic_dk_planes=128)
    with pytest.raises(ValueError, match="only configurable when deterministic=True"):
        indexer_backward_sm90(1, 1, 128, 64, 128, 128, deterministic=False, deterministic_dk_planes=128)
    with pytest.raises(ValueError, match="at least one query row"):
        indexer_backward_sm100(1, 0, 128, 64, 128, 128, deterministic=True)

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to build IndexerBackward tensor descriptors")
    b, s_q, s_k, h, d, topk = 1, 0, 128, 64, 128, 128
    index_q = torch.empty((b, s_q, h, d), dtype=torch.bfloat16, device="cuda")
    weights = torch.empty((b, s_q, h), dtype=torch.bfloat16, device="cuda")
    index_k = torch.empty((b, s_k, d), dtype=torch.bfloat16, device="cuda")
    attn_score = torch.empty((b, s_q, topk), dtype=torch.float32, device="cuda")
    index_score = torch.empty_like(attn_score)
    topk_indices = torch.empty((b, s_q, topk), dtype=torch.int32, device="cuda")
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")
    plan = DSA.IndexerBackward(
        index_q,
        weights,
        index_k,
        torch.empty_like(index_q),
        torch.empty_like(weights),
        torch.empty_like(index_k),
        attn_score,
        index_score,
        topk_indices,
        deterministic=True,
    )
    with pytest.raises(ValueError, match="at least one query row"):
        plan.check_support()

    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda *args, **kwargs: pytest.fail("output allocation happened before deterministic row validation"),
    )
    with pytest.raises(ValueError, match="at least one query row"):
        DSA.indexer_backward_wrapper(
            index_q,
            weights,
            index_k,
            attn_score,
            index_score,
            topk_indices,
            grad_loss,
            deterministic=True,
        )


@pytest.mark.L1
@pytest.mark.parametrize("s_q", [7, 17, 97], ids=["short-grid", "uneven-grid", "multi-wave-grid"])
@torch_fork_set_rng(seed=1703)
def test_DSA_indexer_backward_deterministic_cuda_graph(s_q):
    """Short, uneven, and multi-wave warmed plans with fixed scratch are replay-safe."""
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")
    _require_indexer_backward_gpu()

    cfg = dict(b=1, s_q=s_q, s_kv=128, head_dim=128, qhead_per_kv_head=64, topk=128)
    index_q, weights, index_k, attn_source, index_score, topk_indices = _allocate(cfg, sm_scale=1.0)
    attn = attn_source.clone()
    d_index_q = torch.empty_like(index_q)
    d_weights = torch.empty_like(weights, dtype=torch.bfloat16)
    d_index_k = torch.empty_like(index_k, dtype=torch.float32)
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")
    plan = DSA.IndexerBackward(
        sample_index_q=index_q,
        sample_weights=weights,
        sample_index_k=index_k,
        sample_d_index_q=d_index_q,
        sample_d_weights=d_weights,
        sample_d_index_k=d_index_k,
        sample_attn_score=attn,
        sample_index_score=index_score,
        sample_topk_indices=topk_indices,
        deterministic=True,
    )
    assert plan.check_support()
    plan.compile()
    workspace = torch.empty(plan.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")

    def launch():
        plan.execute(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            attn,
            index_score,
            topk_indices,
            grad_loss,
            loss_coeff=float(cfg["s_q"]),
            workspace=workspace,
        )

    # Compile every lazy kernel before capture.
    attn.copy_(attn_source)
    launch()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            attn.copy_(attn_source)
            launch()
        torch.cuda.synchronize()
        expected = tuple(t.clone() for t in (d_index_q, d_weights, d_index_k, attn))

        for repeat in range(3):
            workspace.fill_(0xA5)
            d_index_q.fill_(float("nan"))
            d_weights.fill_(float("nan"))
            d_index_k.fill_(float("nan"))
            attn.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            for name, actual, reference in zip(("d_index_q", "d_weights", "d_index_k", "grad_signal"), (d_index_q, d_weights, d_index_k, attn), expected):
                assert torch.equal(actual, reference), f"graph replay changed {name} at repeat {repeat}"
    finally:
        graph.reset()


# The frozen ``develop`` positional-or-keyword parameter order of
# ``indexer_backward_wrapper``. Legacy positional callers depend on this exact
# order; newer options are appended keyword-only so they never perturb a
# positional binding.
_DEVELOP_POSITIONAL_PARAMS = [
    "index_q",
    "weights",
    "index_k",
    "attn_score",
    "index_score",
    "topk_indices",
    "grad_loss",
    "sm_scale",
    "loss_coeff",
    "block_I",
    "topk_indices_global",
    "d_index_q",
    "d_weights",
    "d_index_k",
    "stream",
]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_DSA_indexer_backward_keyword_only_signatures():
    """The newer options are keyword-only. In ``indexer_backward_wrapper`` they
    follow the develop parameter list, so a develop-era positional call keeps
    binding ``d_index_q``/``d_weights``/``d_index_k``/``stream`` correctly. In
    ``IndexerBackward`` they follow ``topk_indices_global``, the slot that used
    to hold the removed ``backend`` selector, so a stale positional backend
    string raises ``TypeError`` instead of binding to ``deterministic``."""
    try:
        from cudnn import DSA
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    sig = inspect.signature(DSA.indexer_backward_wrapper)
    params = sig.parameters

    positional = [
        name
        for name, p in params.items()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.POSITIONAL_ONLY,
        )
    ]
    assert positional == _DEVELOP_POSITIONAL_PARAMS, f"positional parameter order must match develop exactly; got {positional}"

    assert params["workspace"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["deterministic"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["deterministic"].default is False
    assert params["deterministic_dk_planes"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["deterministic_dk_planes"].default == 96
    keyword_only = [name for name, parameter in params.items() if parameter.kind is inspect.Parameter.KEYWORD_ONLY]
    assert keyword_only == ["workspace", "deterministic", "deterministic_dk_planes"]

    # A legacy positional call in develop order binds the trailing tensors to
    # d_index_q/d_weights/d_index_k/stream.
    sentinels = [object() for _ in _DEVELOP_POSITIONAL_PARAMS]
    bound = sig.bind(*sentinels)
    for name, value in zip(_DEVELOP_POSITIONAL_PARAMS, sentinels):
        assert bound.arguments[name] is value

    # The keyword-only options are reachable only by keyword: a 16th
    # positional arg is a TypeError.
    with pytest.raises(TypeError):
        sig.bind(*(sentinels + [object()]))
    bound_deterministic = sig.bind(*sentinels, deterministic=True)
    assert bound_deterministic.arguments["deterministic"] is True
    bound_planes = sig.bind(*sentinels, deterministic=True, deterministic_dk_planes=148)
    assert bound_planes.arguments["deterministic_dk_planes"] == 148

    plan_sig = inspect.signature(DSA.IndexerBackward.__init__)
    plan_params = plan_sig.parameters
    plan_positional = [name for name, p in plan_params.items() if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert plan_positional == [
        "self",
        "sample_index_q",
        "sample_weights",
        "sample_index_k",
        "sample_d_index_q",
        "sample_d_weights",
        "sample_d_index_k",
        "sample_attn_score",
        "sample_index_score",
        "sample_topk_indices",
        "sm_scale",
        "block_I",
        "topk_indices_global",
    ]
    assert [name for name, p in plan_params.items() if p.kind is inspect.Parameter.KEYWORD_ONLY] == ["deterministic", "deterministic_dk_planes"]
    with pytest.raises(TypeError):
        plan_sig.bind(*[object() for _ in plan_positional], "default")


@pytest.mark.L1
def test_DSA_indexer_backward_sm100_persistent_short_topk_dispatch_threshold():
    """Use persistence only once a CTA can amortize setup across rows, for global
    and local top-k ids alike."""
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("SM100+ required")

    try:
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm100 import IndexerBackwardSm100
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    for topk in (128, 256, 384):
        short = IndexerBackwardSm100(
            128,
            heads=64,
            block_I=128,
            topk=topk,
            total_rows=sm_count,
            persistent_grid_size=sm_count,
            topk_indices_global=True,
        )
        long = IndexerBackwardSm100(
            128,
            heads=64,
            block_I=128,
            topk=topk,
            total_rows=sm_count + 1,
            persistent_grid_size=sm_count,
            topk_indices_global=True,
        )
        assert not short.use_persistent
        assert long.use_persistent
        assert not short.use_cross_row_persistent
        assert long.use_cross_row_persistent
    # Local ids share the Gather4 path, so they keep the same dispatch: only
    # the short-row TopK=512 bucket runs cross-row persistent.
    for topk in (512, 1024, 2048):
        kernel = IndexerBackwardSm100(
            128,
            heads=64,
            block_I=128,
            topk=topk,
            total_rows=sm_count + 1,
            persistent_grid_size=sm_count,
            topk_indices_global=False,
        )
        assert kernel.use_cross_row_persistent is (topk == 512)


@pytest.mark.L1
@pytest.mark.parametrize("topk", [128, 256, 384, 512])
def test_DSA_indexer_backward_sm100_score_grad_packed_rows_and_fused_dk_zero(topk):
    """Packed tail rows preserve score math and clear the FP32 dK scratch."""
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("SM100+ required")

    try:
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm100 import indexer_backward_sm100
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20260826 + topk)
    batch, seqlen_q, seqlen_k, heads, head_dim = 2, 151, max(512, topk), 64, 128
    target = torch.softmax(
        torch.randn((batch, seqlen_q, topk), device=device, dtype=torch.float32, generator=generator),
        dim=-1,
    )
    predict = torch.softmax(
        torch.randn((batch, seqlen_q, topk), device=device, dtype=torch.float32, generator=generator),
        dim=-1,
    )
    target[:, ::23, ::31] = 0.0
    predict[:, ::29, ::37] = 0.0
    grad_loss = torch.tensor([0.7], device=device, dtype=torch.float32)
    grad_scale = 0.13
    actual = target.clone()
    d_index_k_f32 = torch.full(
        (batch, seqlen_k, head_dim),
        7.0,
        device=device,
        dtype=torch.float32,
    )

    kernel = indexer_backward_sm100(
        batch,
        seqlen_q,
        seqlen_k,
        heads,
        head_dim,
        topk,
        sm_scale=head_dim**-0.5,
        block_I=128,
        topk_indices_global=True,
    )
    kernel.score_grad(
        actual,
        predict,
        grad_loss,
        grad_scale,
        dIndexK_f32=d_index_k_f32,
    )
    torch.cuda.synchronize()

    clip_probability_min = math.exp(-100.0)
    grad = -target.clamp_min(clip_probability_min) * (predict >= clip_probability_min) * (grad_scale * grad_loss.item())
    expected = grad - predict * grad.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(d_index_k_f32, torch.zeros_like(d_index_k_f32), rtol=0.0, atol=0.0)


@pytest.mark.L1
@pytest.mark.parametrize("topk", [128, 256, 384])
def test_DSA_indexer_backward_sm100_score_grad_pdl_full_pipeline_matches_serial(topk):
    """PDL prologue overlap remains ordered across back-to-back calls."""
    from cudnn.tensor_adapter import has_tcgen05

    if not has_tcgen05(torch.cuda.get_device_capability()[0]):
        pytest.skip("SM100+ required")

    try:
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm100 import indexer_backward_sm100
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20260827 + topk)
    batch, seqlen_q, seqlen_k, heads, head_dim = 1, 149, 512, 64, 128
    index_q = torch.randn((batch, seqlen_q, heads, head_dim), device=device, dtype=torch.bfloat16, generator=generator)
    index_k = torch.randn((batch, seqlen_k, head_dim), device=device, dtype=torch.bfloat16, generator=generator)
    weights = torch.randn((batch, seqlen_q, heads), device=device, dtype=torch.bfloat16, generator=generator).abs().mul_(0.1)
    topk_indices = torch.randint(0, seqlen_k, (batch, seqlen_q, topk), device=device, dtype=torch.int32, generator=generator)
    target = torch.softmax(torch.randn((batch, seqlen_q, topk), device=device, dtype=torch.float32, generator=generator), dim=-1)
    predict = torch.softmax(torch.randn((batch, seqlen_q, topk), device=device, dtype=torch.float32, generator=generator), dim=-1)
    grad_loss = torch.tensor([0.7], device=device, dtype=torch.float32)
    grad_scale = 0.13
    clip_probability_min = math.exp(-100.0)
    grad = -target.clamp_min(clip_probability_min) * (predict >= clip_probability_min) * (grad_scale * grad_loss.item())
    grad_signal = (grad - predict * grad.sum(dim=-1, keepdim=True)).contiguous()

    kernel = indexer_backward_sm100(
        batch,
        seqlen_q,
        seqlen_k,
        heads,
        head_dim,
        topk,
        sm_scale=head_dim**-0.5,
        block_I=128,
        topk_indices_global=True,
    )
    d_index_q_ref = torch.empty_like(index_q)
    d_weights_ref = torch.empty_like(weights)
    d_index_k_ref_f32 = torch.zeros_like(index_k, dtype=torch.float32)
    kernel.gemm_only(
        index_q,
        weights,
        index_k,
        d_index_q_ref,
        d_weights_ref,
        d_index_k_ref_f32,
        grad_signal,
        topk_indices,
    )
    d_index_k_ref = d_index_k_ref_f32.to(torch.bfloat16)

    d_index_q = torch.empty_like(index_q)
    d_weights = torch.empty_like(weights)
    d_index_k = torch.empty_like(index_k)
    # bf16 d_index_k: the factory carves its fp32 accumulator from the caller's workspace (R2)
    workspace = torch.empty(ws_align(d_index_k.numel() * 4), dtype=torch.uint8, device=device)
    for _ in range(2):
        kernel(
            index_q,
            weights,
            index_k,
            d_index_q,
            d_weights,
            d_index_k,
            target.clone(),
            predict,
            topk_indices,
            grad_loss,
            grad_scale,
            workspace=workspace,
        )
    torch.cuda.synchronize()

    for name, actual, expected in (
        ("dQ", d_index_q, d_index_q_ref),
        ("dW", d_weights, d_weights_ref),
        ("dK", d_index_k, d_index_k_ref),
    ):
        assert torch.isfinite(actual.float()).all(), f"{name} contains NaN/Inf"
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2, msg=lambda msg, name=name: f"{name}: {msg}")


@pytest.mark.L1
@pytest.mark.parametrize(
    "topk,topk_indices_global",
    [
        pytest.param(topk, topk_indices_global, id=f"{'global' if topk_indices_global else 'local'}-{topk}")
        for topk_indices_global in (True, False)
        for topk in (128, 256, 384, 512, 1024)
    ],
)
@pytest.mark.parametrize("seqlen_q", [17, 151])
@pytest.mark.parametrize("dk_column_permuted", [False, True], ids=["dk-natural", "dk-permuted"])
def test_DSA_indexer_backward_gemm_matches_reference(
    dk_column_permuted,
    seqlen_q,
    topk,
    topk_indices_global,
):
    """Run kernel 2 (GEMM) alone on a given grad signal and check it against an
    independent reference: invalid, out-of-range and duplicate IDs, local and
    global IDs, and SM100's persistent and one-row-per-CTA grids plus both dK
    accumulation layouts (SM90 has only the natural layout)."""
    _require_indexer_backward_gpu()
    is_sm90 = torch.cuda.get_device_capability()[0] == 9
    if is_sm90 and dk_column_permuted:
        pytest.skip("the column-permuted dK layout is SM100-only")

    try:
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm100 import dk_column_permuted_view, indexer_backward_sm100
        from cudnn.deepseek_sparse_attention.indexer_backward.indexer_backward_sm90 import indexer_backward_sm90
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20260825 + topk + int(topk_indices_global))
    batch, seqlen_k, heads, head_dim = 2, 512, 64, 128
    sm_scale = head_dim**-0.5
    index_q = torch.randn((batch, seqlen_q, heads, head_dim), device=device, dtype=torch.bfloat16, generator=generator)
    index_k = torch.randn((batch, seqlen_k, head_dim), device=device, dtype=torch.bfloat16, generator=generator)
    weights = torch.randn((batch, seqlen_q, heads), device=device, dtype=torch.bfloat16, generator=generator).abs().mul_(0.1)
    local_ids = torch.randint(0, seqlen_k, (batch, seqlen_q, topk), device=device, dtype=torch.int32, generator=generator)
    local_ids[:, ::17, ::19] = -1
    valid = local_ids >= 0
    batch_offsets = torch.arange(batch, device=device, dtype=torch.int32)[:, None, None] * seqlen_k
    global_ids = torch.where(valid, local_ids + batch_offsets, local_ids)
    if topk_indices_global:
        kernel_ids = global_ids.clone()
        kernel_ids[0, 1, 3] = batch * seqlen_k
    else:
        kernel_ids = local_ids.clone()
        kernel_ids[0, 1, 3] = seqlen_k
    local_ids[0, 1, 3] = -1
    global_ids[0, 1, 3] = -1
    valid[0, 1, 3] = False
    grad_signal = torch.randn((batch, seqlen_q, topk), device=device, dtype=torch.float32, generator=generator)

    d_index_q = torch.empty_like(index_q)
    d_weights = torch.empty_like(weights)
    d_index_k = torch.zeros_like(index_k, dtype=torch.float32)
    factory = indexer_backward_sm90 if is_sm90 else indexer_backward_sm100
    kernel = factory(
        batch,
        seqlen_q,
        seqlen_k,
        heads,
        head_dim,
        topk,
        sm_scale=sm_scale,
        block_I=128,
        topk_indices_global=topk_indices_global,
    )
    layout = {} if is_sm90 else dict(dk_column_permuted=dk_column_permuted)
    kernel.gemm_only(index_q, weights, index_k, d_index_q, d_weights, d_index_k, grad_signal, kernel_ids, **layout)
    torch.cuda.synchronize()
    if dk_column_permuted:
        d_index_k_natural = torch.empty_like(d_index_k)
        dk_column_permuted_view(d_index_k_natural).copy_(d_index_k.view(*d_index_k.shape[:-1], 8, 4, 2, 2))
        d_index_k = d_index_k_natural

    safe_ids = local_ids.clamp(min=0).long()
    selected_k = torch.gather(
        index_k[:, None].expand(-1, seqlen_q, -1, -1),
        2,
        safe_ids[..., None].expand(-1, -1, -1, head_dim),
    ).float()
    scores = torch.einsum("bqhd,bqtd->bqht", index_q.float(), selected_k) * sm_scale
    d_scores = grad_signal[:, :, None, :] * weights.float()[:, :, :, None] * ((scores > 0) & valid[:, :, None, :])
    d_index_q_ref = torch.einsum("bqht,bqtd->bqhd", d_scores, selected_k) * sm_scale
    d_weights_ref = (grad_signal[:, :, None, :] * torch.relu(scores) * valid[:, :, None, :]).sum(dim=-1)
    d_index_k_ref = torch.zeros_like(index_k, dtype=torch.float32)
    d_index_k_contrib = torch.einsum("bqht,bqhd->bqtd", d_scores, index_q.float()) * sm_scale
    d_index_k_ref.view(-1, head_dim).index_add_(
        0,
        global_ids.clamp(min=0).reshape(-1).long(),
        d_index_k_contrib.reshape(-1, head_dim),
    )

    for name, actual, expected in (
        ("dQ", d_index_q.float(), d_index_q_ref),
        ("dW", d_weights.float(), d_weights_ref),
        ("dK", d_index_k, d_index_k_ref),
    ):
        actual_flat = actual.flatten()
        expected_flat = expected.flatten()
        cosine = F.cosine_similarity(actual_flat, expected_flat, dim=0).item()
        rms_relative = ((actual_flat - expected_flat).square().mean().sqrt() / expected_flat.square().mean().sqrt().clamp_min(1e-12)).item()
        assert torch.isfinite(actual_flat).all(), f"{name} contains NaN/Inf"
        assert cosine >= 0.99, f"{name} cosine={cosine:.6f}"
        assert rms_relative <= 0.02, f"{name} RMS-relative error={rms_relative:.6f}"


# ===========================================================================
# Dynamic-shape plan reuse, bounded thread-safe LRU cache, Rule 1/3/4/5/7/8
# contracts for sparse IndexerBackward.
# ===========================================================================


def _compile_sparse_plan(DSA, inputs, dk_dtype=torch.bfloat16, *, sm_scale=1.0, deterministic=False, planes=96, skip_check=False):
    iq, w, ik, attn, idx, tk = inputs
    outs = (torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik, dtype=dk_dtype))
    plan = DSA.IndexerBackward(iq, w, ik, *outs, attn, idx, tk, sm_scale=sm_scale, block_I=128, deterministic=deterministic, deterministic_dk_planes=planes)
    if not skip_check:
        assert plan.check_support()
    plan.compile()
    return plan, outs


def _run_exact_indexer_backward(DSA, inputs, grad_loss, *, sm_scale, loss_coeff, dk_dtype, deterministic):
    iq, w, ik, attn, idx, tk = inputs
    attn_copy = attn.clone()
    plan, (dq, dw, dk) = _compile_sparse_plan(DSA, (iq, w, ik, attn_copy, idx, tk), dk_dtype, sm_scale=sm_scale, deterministic=deterministic)
    ws = _workspace_for(plan, device=iq.device)
    if ws is not None:
        ws.fill_(0xA5)
    plan.execute(iq, w, ik, dq, dw, dk, attn_copy, idx, tk, grad_loss, loss_coeff=loss_coeff, workspace=ws)
    torch.cuda.synchronize(iq.device)
    return dq, dw, dk, attn_copy


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_DSA_indexer_backward_old_dsl_fails_before_kernel_import():
    """Rule 7: importing api.py, building a plan, querying scratch_workspace_bytes,
    and declining an old CuTe DSL in check_support() must never import kernel modules."""
    import cudnn

    pkg_root = os.path.dirname(os.path.dirname(os.path.realpath(cudnn.__file__)))
    child_code = """
from dataclasses import replace
import re, sys, torch
import cudnn.frost.buffers as buffers
from cudnn.deepseek_sparse_attention.indexer_backward import api

FORBIDDEN = tuple(f"cudnn.deepseek_sparse_attention.indexer_backward.{m}" for m in (
    "indexer_backward_sm100", "indexer_backward_sm90", "dense_indexer_backward_sm100", "dense_indexer_backward_sm90"
))
assert not any(m in sys.modules for m in FORBIDDEN)

class _BlockKernelImports:
    def find_spec(self, fullname, path, target=None):
        if fullname in FORBIDDEN:
            raise AssertionError(f"Rule 7 violation: imported {fullname} before DSL version gate")
        return None

sys.meta_path.insert(0, _BlockKernelImports())
iq = torch.empty((2, 8, 64, 128), dtype=torch.bfloat16, device="meta")
w = torch.empty((2, 8, 64), dtype=torch.bfloat16, device="meta")
ik = torch.empty((2, 256, 128), dtype=torch.bfloat16, device="meta")
sc = torch.empty((2, 8, 128), dtype=torch.float32, device="meta")
tk = torch.empty((2, 8, 128), dtype=torch.int32, device="meta")
plan = api.IndexerBackward(iq, w, ik, torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik), sc, sc, tk)
assert 0 < plan.scratch_workspace_bytes() < plan.scratch_workspace_bytes(4, 512)
for attr in ("iq_desc", "w_desc", "ik_desc", "diq_desc", "dw_desc", "dik_desc", "attn_desc", "idx_score_desc", "topk_desc"):
    setattr(plan, attr, replace(getattr(plan, attr), device=torch.device("cuda:0")))
torch.cuda.get_device_capability = lambda device=None: (10, 0)
buffers.cutedsl_state = lambda: (True, ("nvidia-cutlass-dsl", "4.6.2"))
try:
    plan.check_support()
except RuntimeError as exc:
    assert re.search(r"IndexerBackward requires nvidia-cutlass-dsl >= [\\d.]+; found 4\\.6\\.2", str(exc)), str(exc)
else:
    raise AssertionError("check_support() did not decline old CuTe DSL")
"""
    env = {**os.environ, "PYTHONPATH": f"{pkg_root}{os.pathsep}{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else pkg_root}
    proc = subprocess.run([sys.executable, "-c", child_code], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"subprocess failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_DSA_indexer_backward_scratch_workspace_bytes_contract():
    """scratch_workspace_bytes sizes construction sample or runtime (batch, seqlen_k) and rejects invalid values."""
    DSA = _import_dsa()
    b, s_q, s_k, h, d, topk = 2, 16, 256, 64, 128, 128
    iq = torch.empty((b, s_q, h, d), dtype=torch.bfloat16, device="meta")
    w = torch.empty((b, s_q, h), dtype=torch.bfloat16, device="meta")
    ik = torch.empty((b, s_k, d), dtype=torch.bfloat16, device="meta")
    sc = torch.empty((b, s_q, topk), dtype=torch.float32, device="meta")
    tk = torch.empty((b, s_q, topk), dtype=torch.int32, device="meta")

    def make_plan(dk_dtype, *, deterministic=False, planes=96):
        dik = torch.empty_like(ik, dtype=dk_dtype)
        return DSA.IndexerBackward(
            iq, w, ik, torch.empty_like(iq), torch.empty_like(w), dik, sc, sc, tk, deterministic=deterministic, deterministic_dk_planes=planes
        )

    plan_bf16, plan_fp32 = make_plan(torch.bfloat16), make_plan(torch.float32)
    assert plan_bf16.scratch_workspace_bytes() == ws_align(b * s_k * d * 4)
    assert plan_bf16.scratch_workspace_bytes(3, 512) == ws_align(3 * 512 * d * 4)
    assert plan_bf16.scratch_workspace_bytes(batch=3) == ws_align(3 * s_k * d * 4)
    assert plan_bf16.scratch_workspace_bytes(seqlen_k=512) == ws_align(b * 512 * d * 4)
    assert (plan_fp32.scratch_workspace_bytes(), plan_fp32.scratch_workspace_bytes(4, 1024), plan_fp32.scratch_workspace_bytes(batch=4)) == (0, 0, 0)

    for dk_dtype in (torch.bfloat16, torch.float32):
        for planes in (96, 128, 148):
            p = make_plan(dk_dtype, deterministic=True, planes=planes)
            assert p.scratch_workspace_bytes() == ws_align(planes * b * s_k * d * 4)
            assert p.scratch_workspace_bytes(1, 384) == ws_align(planes * 384 * d * 4)
            assert p.scratch_workspace_bytes(batch=3) == ws_align(planes * 3 * s_k * d * 4)
            assert p.scratch_workspace_bytes(seqlen_k=1024) == ws_align(planes * b * 1024 * d * 4)

    for p in (plan_bf16, plan_fp32, make_plan(torch.float32, deterministic=True)):
        for field in ("batch", "seqlen_k"):
            for bad in (0, -1, True, False, 1.5):
                with pytest.raises(ValueError):
                    p.scratch_workspace_bytes(**{field: bad})


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_DSA_indexer_backward_cache_lru_plain_dict_and_thread_safety(monkeypatch):
    """Wrapper cache is a bounded thread-safe LRU (256) with plain-dict monkeypatch compatibility."""
    try:
        from cudnn.deepseek_sparse_attention.indexer_backward import api
    except ImportError:
        pytest.skip("Environment not supported: cudnn[cutedsl] not installed")

    assert api._CACHE_MAXSIZE == 256 and isinstance(api._cache_of_IndexerBackwardObjects, OrderedDict)
    cache = OrderedDict()
    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", cache)
    for idx in range(260):
        api._sparse_cache_put(idx, f"plan-{idx}")
    assert len(cache) == 256 and list(cache.keys())[:2] == [4, 5] and api._sparse_cache_get(0) is None
    assert api._sparse_cache_get(4) == "plan-4"
    api._sparse_cache_put(260, "plan-260")
    assert len(cache) == 256 and 4 in cache and 5 not in cache and list(cache.keys())[-2:] == [4, 260]

    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", {})
    api._sparse_cache_put("k1", "v1")
    assert api._sparse_cache_get("k1") == "v1" and api._sparse_cache_get("missing") is None

    monkeypatch.setattr(api, "_CACHE_MAXSIZE", 32)
    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", OrderedDict())
    errors = []

    def worker(tid: int):
        try:
            for step in range(300):
                api._sparse_cache_put((tid, step % 48), step)
                api._sparse_cache_get((tid, (step - 1) % 48))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(api._cache_of_IndexerBackwardObjects) <= 32


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True], ids=["fast", "det"])
@pytest.mark.parametrize("dk_dtype", [torch.bfloat16, torch.float32], ids=["bf16_dk", "fp32_dk"])
@torch_fork_set_rng(seed=2026)
def test_DSA_indexer_backward_dynamic_shapes_reuse_one_plan(monkeypatch, deterministic, dk_dtype):
    """Wrapper cache and direct IndexerBackward plans reuse one compiled specialization across
    distinct (B, S_q, S_k) shapes with zero recompile, zero allocations, and zero D2H sync."""
    _require_indexer_backward_gpu()
    DSA = _import_dsa()
    import cutlass.cute as cute
    from cudnn.deepseek_sparse_attention.indexer_backward import api

    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", OrderedDict())
    topk, sm_scale = 512, 128**-0.5
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")

    def forbidden_compile(*args, **kwargs):
        raise AssertionError("IndexerBackward recompiled for a shape in the same specialization")

    def verify(inputs, dq, dw, dk, attn_out, lc, mult):
        iq, w, ik, attn_src, idx, tk = inputs
        check_ref_indexer_backward(iq, w, ik, attn_src, idx, tk, dq, dw, dk, sm_scale=sm_scale, grad_scale=mult, **_REF_TOL)
        if deterministic:
            ref = _run_exact_indexer_backward(DSA, inputs, grad_loss, sm_scale=sm_scale, loss_coeff=lc, dk_dtype=dk_dtype, deterministic=True)
            for got, exp in zip((dq, dw, dk, attn_out), ref):
                assert torch.equal(got, exp)

    for i, (b, s_q, s_k, mult) in enumerate([(1, 1, 256, 1.0), (1, 17, 512, 2.0), (2, 64, 384, 0.5), (3, 33, 640, 1.5)]):
        iq, w, ik, attn, idx, tk = _allocate(dict(b=b, s_q=s_q, s_kv=s_k, head_dim=128, qhead_per_kv_head=64, topk=topk), sm_scale=sm_scale)
        attn_ref, idx_ref = attn.clone(), idx.clone()
        lc = float(b * s_q) * mult
        dk = torch.empty_like(ik, dtype=dk_dtype)
        res = DSA.indexer_backward_wrapper(
            iq, w, ik, attn, idx, tk, grad_loss, sm_scale=sm_scale, loss_coeff=lc, block_I=128, d_index_k=dk, deterministic=deterministic
        )
        torch.cuda.synchronize()
        assert len(api._cache_of_IndexerBackwardObjects) == 1 and torch.equal(idx, idx_ref)
        verify((iq, w, ik, attn_ref, idx_ref, tk), res["d_index_q"], res["d_weights"], res["d_index_k"], attn, lc, mult)
        if i == 0:
            monkeypatch.setattr(cute, "compile", forbidden_compile)

    sample = _allocate(dict(b=1, s_q=1, s_kv=256, head_dim=128, qhead_per_kv_head=64, topk=topk), sm_scale=sm_scale)
    plan, _ = _compile_sparse_plan(DSA, sample, dk_dtype, sm_scale=sm_scale, deterministic=deterministic)
    direct_specs = [(1, 1, 256, 1.0, True), (2, 33, 384, 2.0, False), (1, 97, 512, 0.5, False)]
    max_ws = max(plan.scratch_workspace_bytes(b, s_k) for b, _, s_k, _, _ in direct_specs)
    workspace = torch.empty(max_ws, dtype=torch.uint8, device="cuda") if max_ws else None

    bundles = []
    for b, s_q, s_k, mult, non_canonical_unit in direct_specs:
        iq, w, ik, attn_src, idx, tk = _allocate(dict(b=b, s_q=s_q, s_kv=s_k, head_dim=128, qhead_per_kv_head=64, topk=topk), sm_scale=sm_scale)
        if non_canonical_unit:
            iq, w = torch.as_strided(iq, iq.shape, (1, 1, 128, 1)), torch.as_strided(w, w.shape, (1, 1, 1))
            assert iq.is_contiguous() and w.is_contiguous()
        outs = (torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik, dtype=dk_dtype))
        bundles.append((iq, w, ik, *outs, attn_src.clone(), attn_src, idx, tk, float(b * s_q) * mult, mult))

    iq0, w0, ik0, dq0, dw0, dk0, _, attn0_src, idx0, tk0, lc0, _ = bundles[0]
    plan.execute(iq0, w0, ik0, dq0, dw0, dk0, attn0_src.clone(), idx0, tk0, grad_loss, loss_coeff=lc0, workspace=workspace)
    torch.cuda.synchronize()

    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for iq, w, ik, dq, dw, dk, attn_buf, _, idx, tk, lc, _ in bundles:
            plan.execute(iq, w, ik, dq, dw, dk, attn_buf, idx, tk, grad_loss, loss_coeff=lc, workspace=workspace)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
    torch.cuda.synchronize()

    for iq, w, ik, dq, dw, dk, attn_buf, attn_src, idx, tk, lc, mult in bundles:
        verify((iq, w, ik, attn_src, idx, tk), dq, dw, dk, attn_buf, lc, mult)


@pytest.mark.L0
@torch_fork_set_rng(seed=2027)
def test_DSA_indexer_backward_sm100_persistent_regime_separation(monkeypatch):
    """SM100 non-deterministic short-topk separates B*S_q <= sm_count and > sm_count specializations."""
    _require_sm100()
    DSA = _import_dsa()
    from cudnn.deepseek_sparse_attention.indexer_backward import api

    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", OrderedDict())
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")

    def make_inputs(b: int, s_q: int):
        return _allocate(dict(b=b, s_q=s_q, s_kv=512, head_dim=128, qhead_per_kv_head=64, topk=256), sm_scale=1.0)

    for expected_entries, shapes in ((1, ((1, 16), (1, sm_count))), (2, ((1, sm_count + 1), (2, sm_count)))):
        for b, s_q in shapes:
            iq, w, ik, attn, idx, tk = make_inputs(b, s_q)
            attn_ref, idx_ref = attn.clone(), idx.clone()
            out = DSA.indexer_backward_wrapper(iq, w, ik, attn, idx, tk, grad_loss, loss_coeff=float(b * s_q), block_I=128)
            torch.cuda.synchronize()
            assert len(api._cache_of_IndexerBackwardObjects) == expected_entries
            check_ref_indexer_backward(
                iq, w, ik, attn_ref, idx_ref, tk, out["d_index_q"], out["d_weights"], out["d_index_k"], sm_scale=1.0, grad_scale=1.0, **_REF_TOL
            )

    short_in, long_in = make_inputs(1, 16), make_inputs(1, sm_count + 1)
    short_plan, _ = _compile_sparse_plan(DSA, short_in, torch.float32)
    short_direct, _ = _compile_sparse_plan(DSA, short_in, torch.float32, skip_check=True)
    long_plan, _ = _compile_sparse_plan(DSA, long_in, torch.float32)

    def exec_on(plan, inputs, lc):
        iq, w, ik, attn, idx, tk = inputs
        return lambda: plan.execute(
            iq, w, ik, torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik, dtype=torch.float32), attn, idx, tk, grad_loss, loss_coeff=lc
        )

    for label, p in (("short_on_long", short_plan), ("direct_compile_short_on_long", short_direct)):
        _assert_rejected_before_mutation(label, exec_on(p, long_in, float(sm_count + 1)), long_in[3], long_in[4], match="persistent")
    _assert_rejected_before_mutation("long_on_short", exec_on(long_plan, short_in, 16.0), short_in[3], short_in[4], match="persistent")


@pytest.mark.L0
@torch_fork_set_rng(seed=2028)
def test_DSA_indexer_backward_wrapper_lru_eviction(monkeypatch):
    """Wrapper cache evicts least-recently-used specializations past _CACHE_MAXSIZE."""
    _require_indexer_backward_gpu()
    DSA = _import_dsa()
    from cudnn.deepseek_sparse_attention.indexer_backward import api

    monkeypatch.setattr(api, "_CACHE_MAXSIZE", 2)
    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", OrderedDict())
    iq, w, ik, attn_src, idx, tk = _allocate(dict(b=1, s_q=8, s_kv=128, head_dim=128, qhead_per_kv_head=64, topk=128), sm_scale=1.0)
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")

    for s in (1.0, 0.5, 0.25):
        DSA.indexer_backward_wrapper(iq, w, ik, attn_src.clone(), idx, tk, grad_loss, sm_scale=s, loss_coeff=8.0, block_I=128)
    cache = api._cache_of_IndexerBackwardObjects
    assert len(cache) == 2 and all(any(v in k for k in cache) for v in (0.5, 0.25)) and not any(1.0 in k for k in cache)

    for s in (0.5, 0.125):
        DSA.indexer_backward_wrapper(iq, w, ik, attn_src.clone(), idx, tk, grad_loss, sm_scale=s, loss_coeff=8.0, block_I=128)
    assert len(cache) == 2 and all(any(v in k for k in cache) for v in (0.5, 0.125)) and not any(0.25 in k for k in cache)


@pytest.mark.L0
@torch_fork_set_rng(seed=2029)
def test_DSA_indexer_backward_execute_rejects_rule1_and_runtime_errors_before_mutation():
    """execute() rejects Rule 1 negative/zero views, misalignment, undersized or aliased workspace, and cross-device buffers cleanly."""
    _require_indexer_backward_gpu()
    DSA = _import_dsa()
    inputs = _allocate(dict(b=1, s_q=8, s_kv=256, head_dim=128, qhead_per_kv_head=64, topk=128), sm_scale=1.0)
    iq, w, ik, attn, idx, tk = inputs
    plan, (dq, dw, dk) = _compile_sparse_plan(DSA, inputs)
    ws = _workspace_for(plan)
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")

    names = ("index_q", "weights", "index_k", "d_index_q", "d_weights", "d_index_k", "attn_score", "index_score", "topk_indices", "grad_loss")

    def call(**ov):
        kw = {**dict(zip(names, (iq, w, ik, dq, dw, dk, attn, idx, tk, grad_loss))), "loss_coeff": 8.0, "workspace": ws, **ov}
        return lambda: plan.execute(**kw)

    if hasattr(torch, "_neg_view"):
        _assert_rejected_before_mutation("neg_iq", call(index_q=torch._neg_view(iq)), attn, idx, match="is_neg")
        _assert_rejected_before_mutation("neg_gl", call(grad_loss=torch._neg_view(grad_loss)), attn, idx, match="is_neg")
        _assert_rejected_before_mutation(
            "neg_ws", call(workspace=torch._neg_view(torch.empty(ws.numel(), dtype=torch.int8, device=iq.device))), attn, idx, match="is_neg"
        )
    if hasattr(torch, "_efficientzerotensor"):
        _assert_rejected_before_mutation(
            "zt_iq", call(index_q=torch._efficientzerotensor(iq.shape, dtype=iq.dtype, device=iq.device)), attn, idx, match="zero tensor"
        )
        _assert_rejected_before_mutation(
            "zt_ws", call(workspace=torch._efficientzerotensor((ws.numel(),), dtype=torch.uint8, device=iq.device)), attn, idx, match="zero tensor"
        )

    misaligned_iq = torch.empty(iq.numel() + 1, dtype=iq.dtype, device=iq.device)[1:].view_as(iq)
    _assert_rejected_before_mutation("misaligned_iq", call(index_q=misaligned_iq), attn, idx, match="16-byte aligned")

    b_iq, b_w, b_ik, b_attn, b_idx, b_tk = _allocate(dict(b=1, s_q=8, s_kv=512, head_dim=128, qhead_per_kv_head=64, topk=128), sm_scale=1.0)
    _assert_rejected_before_mutation(
        "undersized_runtime_ws",
        lambda: plan.execute(
            b_iq, b_w, b_ik, torch.empty_like(b_iq), torch.empty_like(b_w), torch.empty_like(b_ik), b_attn, b_idx, b_tk, grad_loss, loss_coeff=8.0, workspace=ws
        ),
        b_attn,
        b_idx,
        match=r"requires a \d+-byte workspace",
    )
    aliased_dk = ws[: dk.numel() * dk.element_size()].view(dk.dtype).view_as(dk)
    _assert_rejected_before_mutation("nondet_ws_alias_dk", call(d_index_k=aliased_dk), attn, idx, match="overlap")
    _assert_rejected_before_mutation("cpu_weights", call(weights=w.cpu()), attn, idx, match="device|cuda")
    _assert_rejected_before_mutation("cpu_workspace", call(workspace=ws.cpu()), attn, idx, match="device|cuda")


@pytest.mark.L0
@torch_fork_set_rng(seed=2030)
def test_DSA_indexer_backward_side_stream_execution():
    """Rule 5: direct reused plan execute() and indexer_backward_wrapper run on a non-default CUDA stream without host sync."""
    _require_indexer_backward_gpu()
    DSA = _import_dsa()
    from cuda.bindings import driver as cuda

    sample = _allocate(dict(b=1, s_q=8, s_kv=256, head_dim=128, qhead_per_kv_head=64, topk=512), sm_scale=1.0)
    plan, _ = _compile_sparse_plan(DSA, sample)
    iq, w, ik, attn, idx, tk = _allocate(dict(b=2, s_q=24, s_kv=384, head_dim=128, qhead_per_kv_head=64, topk=512), sm_scale=1.0)
    attn_ref, idx_ref = attn.clone(), idx.clone()
    dq, dw, dk = torch.empty_like(iq), torch.empty_like(w), torch.empty_like(ik)
    ws = torch.empty(plan.scratch_workspace_bytes(2, 384), dtype=torch.uint8, device="cuda")
    grad_loss = torch.ones((), dtype=torch.float32, device="cuda")

    side = torch.cuda.Stream()
    side_handle = cuda.CUstream(side.cuda_stream)
    side.wait_stream(torch.cuda.current_stream())
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        plan.execute(iq, w, ik, dq, dw, dk, attn, idx, tk, grad_loss, loss_coeff=48.0, current_stream=side_handle, workspace=ws)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    side.synchronize()
    check_ref_indexer_backward(iq, w, ik, attn_ref, idx_ref, tk, dq, dw, dk, sm_scale=1.0, grad_scale=1.0, **_REF_TOL)

    attn2 = attn_ref.clone()
    side.wait_stream(torch.cuda.current_stream())
    out = DSA.indexer_backward_wrapper(iq, w, ik, attn2, idx_ref, tk, grad_loss, sm_scale=1.0, loss_coeff=48.0, block_I=128, stream=side_handle)
    side.synchronize()
    check_ref_indexer_backward(iq, w, ik, attn_ref, idx_ref, tk, out["d_index_q"], out["d_weights"], out["d_index_k"], sm_scale=1.0, grad_scale=1.0, **_REF_TOL)


@pytest.mark.L0
@torch_fork_set_rng(seed=2031)
def test_DSA_indexer_backward_multi_gpu_device_separation(monkeypatch):
    """Rule 4 & 5: caches isolate CUDA devices, restore current device, and reject cross-GPU buffers cleanly."""
    _require_indexer_backward_gpu()
    if torch.cuda.device_count() < 2:
        pytest.skip("Multi-GPU separation test requires at least 2 CUDA GPUs")
    DSA = _import_dsa()
    from cudnn.deepseek_sparse_attention.indexer_backward import api

    monkeypatch.setattr(api, "_cache_of_IndexerBackwardObjects", OrderedDict())
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    cfg = dict(b=1, s_q=16, s_kv=256, head_dim=128, qhead_per_kv_head=64, topk=128)
    torch.cuda.set_device(dev0)
    with torch.cuda.device(dev0):
        in0 = _allocate(cfg, sm_scale=1.0)
    with torch.cuda.device(dev1):
        in1 = _allocate(cfg, sm_scale=1.0)
    iq0, w0, ik0, attn0, idx0, tk0 = in0
    iq1, w1, ik1, attn1, idx1, tk1 = in1
    attn0_ref, idx0_ref, attn1_ref, idx1_ref = attn0.clone(), idx0.clone(), attn1.clone(), idx1.clone()
    gl0, gl1 = torch.ones((), dtype=torch.float32, device=dev0), torch.ones((), dtype=torch.float32, device=dev1)

    out0 = DSA.indexer_backward_wrapper(iq0, w0, ik0, attn0, idx0, tk0, gl0, loss_coeff=16.0, block_I=128)
    assert torch.cuda.current_device() == 0 and len(api._cache_of_IndexerBackwardObjects) == 1
    out1 = DSA.indexer_backward_wrapper(iq1, w1, ik1, attn1, idx1, tk1, gl1, loss_coeff=16.0, block_I=128)
    assert torch.cuda.current_device() == 0 and len(api._cache_of_IndexerBackwardObjects) == 2
    torch.cuda.synchronize(dev0)
    torch.cuda.synchronize(dev1)
    check_ref_indexer_backward(
        iq0, w0, ik0, attn0_ref, idx0_ref, tk0, out0["d_index_q"], out0["d_weights"], out0["d_index_k"], sm_scale=1.0, grad_scale=1.0, **_REF_TOL
    )
    check_ref_indexer_backward(
        iq1, w1, ik1, attn1_ref, idx1_ref, tk1, out1["d_index_q"], out1["d_weights"], out1["d_index_k"], sm_scale=1.0, grad_scale=1.0, **_REF_TOL
    )

    attn1_direct = attn1_ref.clone()
    plan1, (dq1, dw1, dk1) = _compile_sparse_plan(DSA, (iq1, w1, ik1, attn1_direct, idx1_ref, tk1))
    assert torch.cuda.current_device() == 0
    ws1 = _workspace_for(plan1, device=dev1)
    plan1.execute(iq1, w1, ik1, dq1, dw1, dk1, attn1_direct, idx1_ref, tk1, gl1, loss_coeff=16.0, workspace=ws1)
    assert torch.cuda.current_device() == 0
    torch.cuda.synchronize(dev1)
    check_ref_indexer_backward(iq1, w1, ik1, attn1_ref, idx1_ref, tk1, dq1, dw1, dk1, sm_scale=1.0, grad_scale=1.0, **_REF_TOL)

    plan0, (dq0, dw0, dk0) = _compile_sparse_plan(DSA, (iq0, w0, ik0, attn0_ref.clone(), idx0_ref, tk0))
    ws0, attn0_chk = _workspace_for(plan0, device=dev0), attn0_ref.clone()
    _assert_rejected_before_mutation(
        "cross_gpu_weights",
        lambda: plan0.execute(iq0, w1, ik0, dq0, dw0, dk0, attn0_chk, idx0_ref, tk0, gl0, loss_coeff=16.0, workspace=ws0),
        attn0_chk,
        idx0_ref,
        match="device|cuda",
    )
    _assert_rejected_before_mutation(
        "cross_gpu_workspace",
        lambda: plan0.execute(iq0, w0, ik0, dq0, dw0, dk0, attn0_chk, idx0_ref, tk0, gl0, loss_coeff=16.0, workspace=ws1),
        attn0_chk,
        idx0_ref,
        match="device|cuda",
    )
