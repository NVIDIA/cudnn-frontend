# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the "CUDNN" torch.nn.attention provider (cudnn.torch).

Two surfaces, both served by the cuDNN *Python* API after activation:

- vanilla ``F.scaled_dot_product_attention`` under
  ``sdpa_kernel([SDPBackend.CUDNN_ATTENTION])`` — fwd + autograd bwd, checked
  against the fp32 math backend with the stock flash backend's error on the
  same inputs as the rounding yardstick (same-precision kernels differ only
  in accumulation order, so cuDNN passes within 3x of flash's error);
- ``torch.nn.attention.varlen.varlen_attn`` — fwd + bwd against a
  per-sequence fp32 dense reference, including GQA, causal sliding windows
  (which the in-tree cuDNN varlen branch rejects), and non-contiguous
  kv-interleaved K/V views (the layout users produce by slicing a fused KV
  projection).

The engine Router picks the serving plan (FROST OSS kernels or cuDNN-backend
engines) per configuration — these tests pass on either route.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cudnn  # noqa: F401

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)
if torch.cuda.get_device_capability()[0] < 8:
    pytest.skip("cuDNN SDPA (FP16 / BF16) requires SM80 or newer", allow_module_level=True)

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.varlen import AuxRequest, varlen_attn
except ImportError:
    pytest.skip("torch.nn.attention.varlen required (torch >= 2.13)", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

import cudnn.torch as provider  # noqa: E402
from cudnn.torch import sdpa_provider  # noqa: E402
from sdpa.torch._provider_test_utils import assert_public_rejection, cudnn_rejection_reasons, error_beyond_tolerance, provider_varlen  # noqa: E402

# Public calls follow the installed Torch selector. The separate operator
# parameter keeps FE numerical coverage on architectures/GQA/windows that
# Torch's public selector cannot yet send to cuDNN.


@pytest.fixture(autouse=True)
def _activate_provider():
    overrides = provider.install_sdpa_overrides()
    yield
    overrides.remove()


def math_ref(q, k, v, is_causal, scale, enable_gqa=False):
    """fp32 math-backend reference, differentiable."""
    q_, k_, v_ = (t.detach().float().requires_grad_(True) for t in (q, k, v))
    with sdpa_kernel([SDPBackend.MATH]):
        o = F.scaled_dot_product_attention(q_, k_, v_, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    return o, q_, k_, v_


DENSE_CASES = [
    # B, Hq, Hkv, Sq, Skv, D, dtype, is_causal, scale, enable_gqa, bshd
    pytest.param(2, 8, 8, 512, 512, 128, torch.bfloat16, False, None, False, False, id="bf16-plain"),
    pytest.param(2, 8, 8, 512, 512, 128, torch.bfloat16, True, None, False, False, id="bf16-causal"),
    pytest.param(2, 8, 8, 512, 512, 128, torch.float16, True, None, False, False, id="fp16-causal"),
    pytest.param(2, 16, 4, 512, 512, 128, torch.bfloat16, True, None, True, False, id="gqa"),
    pytest.param(1, 8, 8, 1024, 2048, 64, torch.bfloat16, True, None, False, False, id="cross-seqlen-d64"),
    pytest.param(2, 8, 8, 512, 512, 128, torch.float16, True, 0.05, False, False, id="custom-scale"),
    pytest.param(2, 8, 8, 512, 512, 128, torch.bfloat16, True, None, False, True, id="bshd-projection"),
    pytest.param(2, 16, 4, 1024, 1024, 128, torch.bfloat16, True, None, True, True, id="bshd-gqa"),
]


@pytest.mark.L0
@pytest.mark.parametrize("B,Hq,Hkv,Sq,Skv,D,dtype,is_causal,scale,enable_gqa,bshd", DENSE_CASES)
def test_sdpa_dense_parity(B, Hq, Hkv, Sq, Skv, D, dtype, is_causal, scale, enable_gqa, bshd):
    torch.manual_seed(0)
    if bshd:  # realistic transformer layout: (B,S,H,D) projections viewed as BHSD
        q = torch.randn(B, Sq, Hq, D, dtype=dtype, device="cuda").transpose(1, 2).requires_grad_(True)
        k = torch.randn(B, Skv, Hkv, D, dtype=dtype, device="cuda").transpose(1, 2).requires_grad_(True)
        v = torch.randn(B, Skv, Hkv, D, dtype=dtype, device="cuda").transpose(1, 2).requires_grad_(True)
    else:
        q = torch.randn(B, Hq, Sq, D, dtype=dtype, device="cuda", requires_grad=True)
        k = torch.randn(B, Hkv, Skv, D, dtype=dtype, device="cuda", requires_grad=True)
        v = torch.randn(B, Hkv, Skv, D, dtype=dtype, device="cuda", requires_grad=True)

    # Dense: BOTH directions run on the python API now that cudnn::sdpa_bwd
    # serves dense. The C++ worker keeps only what the op declines (bias,
    # dropout, padded), so bwd_cpp must NOT move here.
    fwd_before, bwd_before = provider.calls["fwd"], provider.calls["bwd"]
    cpp_before = provider.calls["bwd_cpp"]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    grad_o = torch.randn_like(o)
    o.backward(grad_o)
    assert provider.calls["fwd"] == fwd_before + 1, "provider fwd did not intercept"
    assert provider.calls["bwd"] == bwd_before + 1, "provider bwd did not intercept"
    assert provider.calls["bwd_cpp"] == cpp_before, "dense backward fell back to the C++ worker"
    assert o.grad_fn.__class__.__name__.startswith("ScaledDotProductCudnnAttention"), o.grad_fn

    o_ref, q_ref, k_ref, v_ref = math_ref(q, k, v, is_causal, scale, enable_gqa)
    o_ref.backward(grad_o.float())

    # Rounding yardstick: the stock flash backend's error on identical inputs.
    qf, kf, vf = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        o_fa = F.scaled_dot_product_attention(qf, kf, vf, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    o_fa.backward(grad_o)

    def err(a, b):
        return (a.float() - b).abs().max().item()

    floor = {torch.bfloat16: 1e-2, torch.float16: 2e-3}[dtype]
    for name, ours, flash in (
        ("o", err(o, o_ref), err(o_fa, o_ref)),
        ("dq", err(q.grad, q_ref.grad), err(qf.grad, q_ref.grad)),
        ("dk", err(k.grad, k_ref.grad), err(kf.grad, k_ref.grad)),
        ("dv", err(v.grad, v_ref.grad), err(vf.grad, v_ref.grad)),
    ):
        assert ours <= max(3 * flash, floor), f"{name}: cudnn err {ours:.4f} vs flash {flash:.4f}"


def _attn_mask(form, B, H, S):
    keep = torch.ones(B, 1, 1, S, dtype=torch.bool, device="cuda")
    keep[0, ..., S - 96 :] = False
    upper = torch.ones(S, S, dtype=torch.bool, device="cuda").triu(1)
    return {
        "key_padding": lambda: keep,
        "key_padding_expanded": lambda: keep.expand(B, H, S, S),
        "causal_2d": lambda: torch.zeros(S, S, device="cuda").masked_fill_(upper, float("-inf")),
        "additive_4d": lambda: (torch.randn(B, 1, S, S, device="cuda") * 0.5).to(torch.bfloat16),
    }[form]()


def _masked_parity(mask, expected_calls):
    B, H, S, D = mask.shape[0] if mask.dim() == 4 else 2, 8, mask.shape[-1], 64
    q, k, v = (torch.randn(B, S, H, D, dtype=torch.bfloat16, device="cuda").transpose(1, 2).requires_grad_(True) for _ in range(3))
    before = dict(provider.calls)
    try:
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    except RuntimeError as error:
        if "No available kernel" in str(error):
            pytest.skip("this torch does not select cuDNN for the mask")
        raise
    grad_o = torch.randn_like(o)
    o.backward(grad_o)
    assert {name: n - before[name] for name, n in provider.calls.items() if n != before[name]} == expected_calls

    q_ref, k_ref, v_ref = (t.detach().float().requires_grad_(True) for t in (q, k, v))
    with sdpa_kernel([SDPBackend.MATH]):
        o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, attn_mask=mask if mask.dtype == torch.bool else mask.float())
    o_ref.backward(grad_o.float())
    for ours, want in ((o, o_ref), (q.grad, q_ref.grad), (k.grad, k_ref.grad), (v.grad, v_ref.grad)):
        assert (ours.detach().float() - want.detach()).abs().max().item() < 2.5e-2


@pytest.mark.L0
@pytest.mark.parametrize("form", ["key_padding", "key_padding_expanded", "causal_2d", "additive_4d"])
def test_attn_mask_runs_on_python_api(form):
    torch.manual_seed(0)
    _masked_parity(_attn_mask(form, 2, 8, 512), {"fwd": 1, "bwd": 1})


@pytest.mark.L0
def test_attn_mask_without_a_python_plan_runs_the_cpp_worker(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(sdpa_provider, "_dense_mask", lambda *args: None)
    _masked_parity(_attn_mask("additive_4d", 2, 8, 512), {"fwd_cpp": 1, "bwd_cpp": 1})


@pytest.mark.L0
def test_deterministic_request_never_reaches_the_cpp_worker(monkeypatch):
    """The C++ worker has no deterministic cuDNN plan: a deterministic request alerts instead of running it."""
    q, k, v = (torch.randn(1, 2, 128, 64, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    lse = torch.zeros(1, 2, 128, dtype=torch.float32, device="cuda")
    seed = torch.zeros((), dtype=torch.int64, device="cuda")
    before = dict(provider.calls)
    was = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(RuntimeError, match="deterministic"):
            sdpa_provider._bwd(q, q, k, v, q, lse, seed, seed, None, None, None, 128, 128, 0.1, False)
    finally:
        torch.use_deterministic_algorithms(was[0], warn_only=was[1])
    assert provider.calls == before, "a deterministic request reached the C++ worker"
    # warn_only: the alert is a warning and the call goes on to the worker.
    monkeypatch.setattr(torch.ops.aten, "_cudnn_attention_backward", lambda *args, **kwargs: "worker")
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with pytest.warns(UserWarning, match="deterministic"):
            assert sdpa_provider._bwd(q, q, k, v, q, lse, seed, seed, None, None, None, 128, 128, 0.1, False) == "worker"
    finally:
        torch.use_deterministic_algorithms(was[0], warn_only=was[1])


@pytest.mark.L0
def test_worker_build_failure_is_recorded_per_configuration_and_thread(monkeypatch):
    """A configuration whose graph build raised is not sent again from that thread. Another configuration, another
    thread, an execution error and an out-of-memory error reach the worker."""
    import threading

    monkeypatch.setattr(sdpa_provider, "_worker_failures", threading.local())
    entered = []
    build = "cuDNN Frontend error: no plan"

    def failing(kind, message):
        def call():
            entered.append(message)
            raise kind(message)

        return call

    for _ in range(3):
        with pytest.raises(RuntimeError, match="no plan"):
            sdpa_provider._worker("bwd", ("a",), failing(RuntimeError, build))
    assert entered == [build]
    for name, config in (("bwd", ("b",)), ("fwd", ("a",))):
        with pytest.raises(RuntimeError, match="no plan"):
            sdpa_provider._worker(name, config, failing(RuntimeError, build))
    assert len(entered) == 3

    other_thread = []
    thread = threading.Thread(target=lambda: other_thread.append(sdpa_provider._worker("bwd", ("a",), lambda: 7)))
    thread.start()
    thread.join()
    assert other_thread == [7]

    for kind, message in ((RuntimeError, "cuDNN SDPA execution failed with error code 3"), (torch.OutOfMemoryError, "CUDA out of memory")):
        entered.clear()
        for _ in range(2):
            with pytest.raises(kind):
                sdpa_provider._worker("fwd", ("c",), failing(kind, message))
        assert len(entered) == 2
    assert sdpa_provider._worker("fwd", ("c",), lambda: 7) == 7


_UNBUILDABLE_BIAS_CHILD = """
import faulthandler, sys
faulthandler.enable()
import torch
import cudnn
import cudnn.torch as provider
from cudnn.torch import sdpa_provider

assert cudnn.__file__ == sys.argv[1], cudnn.__file__
overrides = provider.install_sdpa_overrides()  # kept: the registrations live as long as the handle
B, H, S, D = 2, 4, 64, 100  # a head dim no cuDNN plan serves, with an attention bias
gen = torch.Generator().manual_seed(0)
q, k, v, o = (torch.randn(B, H, S, D, generator=gen).to("cuda", torch.bfloat16) for _ in range(4))
bias = torch.randn(B, 1, S, S, generator=gen).to("cuda", torch.bfloat16)
lse = torch.randn(B, H, S, 1, generator=gen).to("cuda")
zero = torch.zeros((), dtype=torch.long, device="cuda")
calls = {
    "fwd": lambda: torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, bias, True, 0.0, False, False),
    "bwd": lambda: torch.ops.aten._scaled_dot_product_cudnn_attention_backward(o, q, k, v, o, lse, zero, zero, bias, None, None, S, S, 0.0, False),
}
for name, call in calls.items():
    messages = []
    for _ in range(3):
        try:
            call()
        except RuntimeError as error:
            messages.append(str(error))
    assert len(messages) == 3 and len(set(messages)) == 1, (name, messages)
assert sdpa_provider.calls["fwd_cpp"] == 3 and sdpa_provider.calls["bwd_cpp"] == 3, sdpa_provider.calls
print("EVERY_CALL_RAISED")
"""


@pytest.mark.L0
def test_unbuildable_bias_configuration_raises_on_every_call():
    """An attention bias no plan serves: the second and third identical calls raise as the first did, forward and backward."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c", _UNBUILDABLE_BIAS_CHILD, cudnn.__file__], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and "EVERY_CALL_RAISED" in result.stdout, f"rc={result.returncode}\n{result.stdout[-1500:]}\n{result.stderr[-3000:]}"


@pytest.mark.L0
def test_per_key_mask_detection():
    keep = torch.ones(2, 1, 1, 64, dtype=torch.bool, device="cuda")
    for mask, batches in ((keep.expand(2, 4, 32, 64), 2), (keep[:1].expand(2, 1, 32, 64), 1), (keep.expand(2, 1, 1, 64), 2)):
        vector = sdpa_provider._per_key(mask)
        assert tuple(vector.shape) == (batches, 1, 1, 64) and vector.data_ptr() == keep.data_ptr()
    assert sdpa_provider._per_key(torch.zeros(2, 1, 32, 64, device="cuda")) is None
    assert sdpa_provider._per_key(torch.zeros(2, 4, 1, 64, device="cuda")) is None


def ref_varlen(q, k, v, cu_q, cu_kv, is_causal, window_left=-1, window_right=-1):
    """Per-sequence fp32 dense reference; returns (out, q_ref, k_ref, v_ref). The diagonal of a causal or windowed
    mask ends at the last query and the last key of each sequence, where Flash anchors it."""
    qr, kr, vr = (t.detach().float().requires_grad_(True) for t in (q, k, v))
    Hq, Hkv = q.shape[1], k.shape[1]
    outs = []
    for i in range(cu_q.numel() - 1):
        aq, bq = int(cu_q[i]), int(cu_q[i + 1])
        ak, bk = int(cu_kv[i]), int(cu_kv[i + 1])
        qi = qr[aq:bq].transpose(0, 1).unsqueeze(0)
        ki = kr[ak:bk].transpose(0, 1).unsqueeze(0)
        vi = vr[ak:bk].transpose(0, 1).unsqueeze(0)
        if Hq != Hkv:
            ki = ki.repeat_interleave(Hq // Hkv, dim=1)
            vi = vi.repeat_interleave(Hq // Hkv, dim=1)
        s = torch.einsum("bhqd,bhkd->bhqk", qi, ki) * q.shape[-1] ** -0.5
        Sq, Skv = qi.shape[2], ki.shape[2]
        ii = torch.arange(Sq, device=q.device).view(-1, 1) + (Skv - Sq)
        jj = torch.arange(Skv, device=q.device).view(1, -1)
        mask = torch.zeros(Sq, Skv, dtype=torch.bool, device=q.device)
        if is_causal:
            mask |= jj > ii
        if window_left >= 0:
            mask |= jj < (ii - window_left)  # FA2: window (w, 0) attends [i-w, i]
        if window_right >= 0:
            mask |= jj > (ii + window_right)  # FA2: window (_, r) attends up to i+r
        s = s.masked_fill(mask, float("-inf"))
        outs.append(torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s, dim=-1), vi)[0].transpose(0, 1))
    out = torch.cat(outs)
    return out, qr, kr, vr


VARLEN_CASES = [
    # Hq, Hkv, D, lens, window, enable_gqa, kv_packed
    pytest.param(8, 8, 128, [333, 128, 512, 47], (-1, 0), False, False, id="causal"),
    pytest.param(8, 8, 128, [256, 384], (-1, -1), False, False, id="non-causal"),
    pytest.param(16, 4, 128, [200, 312, 96], (-1, 0), True, False, id="gqa"),
    pytest.param(8, 8, 128, [400, 288], (128, 0), False, False, id="window-128"),
    pytest.param(8, 8, 128, [400, 288], (4, 0), False, False, id="window-4-tight"),
    # Bands that admit FUTURE columns. Before window_right these fell through
    # _varlen_supported to the flash kernels, so the `calls["fwd"]` assertion
    # below is what pins them onto the cuDNN python path.
    pytest.param(8, 8, 128, [400, 288], (-1, 64), False, False, id="window-right-only"),
    pytest.param(8, 8, 128, [333, 128, 512, 47], (128, 32), False, False, id="window-asymmetric"),
    pytest.param(8, 8, 64, [512, 512], (-1, 0), False, False, id="d64"),
    pytest.param(
        8,
        8,
        128,
        [333, 128, 512, 47],
        (-1, 0),
        False,
        True,
        id="kv-interleaved",
    ),
]


@pytest.mark.L0
@pytest.mark.parametrize("Hq,Hkv,D,lens,window,enable_gqa,kv_packed", VARLEN_CASES)
@pytest.mark.parametrize("entrypoint", ["public", "provider"])
def test_varlen_attn(Hq, Hkv, D, lens, window, enable_gqa, kv_packed, entrypoint):
    torch.manual_seed(0)
    lens_t = torch.tensor(lens, device="cuda")
    cu = torch.nn.functional.pad(lens_t.cumsum(0), (1, 0)).to(torch.int32)
    T, mx = int(cu[-1]), int(lens_t.max())
    q = torch.randn(T, Hq, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    if kv_packed:  # non-contiguous k/v views of one buffer (token stride 2*H*D)
        kv = torch.randn(T, 2, Hkv, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        k, v = kv[:, 0], kv[:, 1]
    else:
        k = torch.randn(T, Hkv, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        v = torch.randn(T, Hkv, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)

    fwd0, bwd0 = provider.calls["fwd"], provider.calls["bwd"]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        if entrypoint == "provider":
            out, lse = provider_varlen(q, k, v, cu, cu, mx, mx, window, enable_gqa)
        else:
            reasons = cudnn_rejection_reasons(q, k, v, cu, cu, mx, list(window), enable_gqa)

            def public_call():
                return varlen_attn(q, k, v, cu, cu, mx, mx, window_size=window, enable_gqa=enable_gqa, return_aux=AuxRequest(lse=True))

            if reasons:
                assert_public_rejection(reasons, public_call)
                return
            out, lse = public_call()
    grad = torch.randn_like(out)
    out.backward(grad)
    assert provider.calls["fwd"] == fwd0 + 1 and provider.calls["bwd"] == bwd0 + 1, "provider did not intercept"

    is_causal = window[1] == 0
    ref, qr, kr, vr = ref_varlen(q, k, v, cu, cu, is_causal, window[0], window[1])
    ref.backward(grad.float())
    if kv_packed:
        pairs = {"dk": (kv.grad[:, 0], kr.grad), "dv": (kv.grad[:, 1], vr.grad)}
    else:
        pairs = {"dk": (k.grad, kr.grad), "dv": (v.grad, vr.grad)}
    pairs.update(o=(out, ref), dq=(q.grad, qr.grad))

    # dk/dv accumulate Hq/Hkv gradient groups in bf16 — error grows ~sqrt(group)
    # (stock flash shows the same inflation on GQA).
    group = Hq // Hkv
    tol = {"o": 2.5e-2, "dq": 2.5e-2, "dk": 2.5e-2 * group**0.5, "dv": 2.5e-2 * group**0.5}
    for name, (got, want) in pairs.items():
        excess, worst = error_beyond_tolerance(got, want, tol[name])
        assert excess < 0, f"{name}: err {worst:.4f} tol {tol[name]:.4f}"


@pytest.mark.L0
@pytest.mark.parametrize("window", [(-1, 0), (64, 0), (32, 16)], ids=["causal", "window-64", "window-asymmetric"])
def test_varlen_diagonal_ends_at_the_last_query_and_key(window):
    """Sequences with fewer queries than keys: forward and gradients follow the mask anchored at each sequence's end."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    lens_q, lens_k = [200, 77, 129], [333, 300, 129]
    cu_q, cu_k = (torch.nn.functional.pad(torch.tensor(n, device="cuda").cumsum(0), (1, 0)).to(torch.int32) for n in (lens_q, lens_k))
    q = torch.randn(sum(lens_q), 8, 128, dtype=torch.bfloat16, device="cuda", generator=gen, requires_grad=True)
    k = torch.randn(sum(lens_k), 8, 128, dtype=torch.bfloat16, device="cuda", generator=gen, requires_grad=True)
    v = torch.randn(sum(lens_k), 8, 128, dtype=torch.bfloat16, device="cuda", generator=gen, requires_grad=True)
    fwd0, bwd0 = provider.calls["fwd"], provider.calls["bwd"]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        out, _ = provider_varlen(q, k, v, cu_q, cu_k, max(lens_q), max(lens_k), window)
    grad = torch.randn(out.shape, dtype=out.dtype, device="cuda", generator=gen)
    out.backward(grad)
    assert provider.calls["fwd"] == fwd0 + 1 and provider.calls["bwd"] == bwd0 + 1, "provider did not intercept"
    ref, qr, kr, vr = ref_varlen(q, k, v, cu_q, cu_k, window[1] == 0, window[0], window[1])
    ref.backward(grad.float())
    for name, got, want in (("o", out, ref), ("dq", q.grad, qr.grad), ("dk", k.grad, kr.grad), ("dv", v.grad, vr.grad)):
        error = (got.float() - want).abs().max().item()
        assert error < 2.5e-2 * max(want.abs().max().item(), 1.0), f"{name}: err {error:.4f}"


@pytest.mark.L0
def test_varlen_backward_does_not_sync():
    """The varlen backward must not read cu_seqlens to host.

    It used to repad the packed LSE with `for i in range(B): int(cu_seq_q[i])`
    — 2*B blocking D2H copies before the kernel even launched, turning an
    async-launch API synchronous and blocking stream capture
    (python/cudnn/AGENTS.md Rule 3). The conversion is device-side now;
    CUDA's sync-debug mode turns any regression into an error.
    """
    torch.manual_seed(0)
    H, D = 8, 128
    lens_t = torch.tensor([128, 96, 200], device="cuda")
    cu = torch.nn.functional.pad(lens_t.cumsum(0), (1, 0)).to(torch.int32)
    T, mx = int(cu[-1]), int(lens_t.max())
    q, k, v = (torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda", requires_grad=True) for _ in range(3))

    bwd0 = provider.calls["bwd"]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        out, _ = provider_varlen(q, k, v, cu, cu, mx, mx)
    grad = torch.randn_like(out)

    # Any blocking D2H inside the backward raises here.
    torch.cuda.set_sync_debug_mode("error")
    try:
        out.backward(grad)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert provider.calls["bwd"] == bwd0 + 1, "provider did not serve the backward"
    assert q.grad is not None and k.grad is not None and v.grad is not None


@pytest.mark.L0
@pytest.mark.parametrize("case", ["causal", "gqa", "no_sync"])
def test_varlen_backward_uses_prepared_stats(case, monkeypatch):
    """The backward hands packed Stats on where the backend reads them ragged, and repads them with the prepared
    conversion elsewhere; the Torch conversion serves neither."""
    from cudnn.sdpa import packed_lse
    from cudnn.sdpa.fwd import torch_op
    from sdpa.torch.test_packed_lse import _require_prepared

    _require_prepared()
    calls = []
    original = packed_lse._plan

    def plan(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(packed_lse, "_plan", plan)
    monkeypatch.setattr(packed_lse, "_torch_repad", lambda *a, **k: pytest.fail("ordinary provider backward used Torch Stats conversion"))
    if case == "no_sync":
        test_varlen_backward_does_not_sync()
    else:
        test_varlen_attn(*next(param.values for param in VARLEN_CASES if param.id == case), entrypoint="provider")
    if torch_op._bwd_reads_ragged_stats(torch.device("cuda")):
        assert not calls, "provider backward repadded Stats the backend reads ragged"
    else:
        assert calls, "provider backward did not launch the prepared Stats conversion"


@pytest.mark.L0
def test_d256_direct_aten_op():
    """d=256: torch's C++ fused_sdp_choice still gates cuDNN to head_dim<=128,
    so F.sdpa cannot reach it — but the python path serves it through the aten
    op directly (what a fixed selection gate would dispatch to)."""
    # Plan-time gates first, before any allocation (same floors as
    # test_torch_ops.py's module gate): older stacks skip cleanly here rather
    # than via a broad exception net below.
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("cuDNN SDPA requires sm80+")
    if cudnn.backend_version() < 90600:
        pytest.skip("requires cuDNN >= 9.6")
    torch.manual_seed(0)
    q = torch.randn(2, 4, 384, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    k, v = torch.randn_like(q, requires_grad=True), torch.randn_like(q, requires_grad=True)
    # Both directions must be servable: the forward may build while the
    # BACKWARD graph is rejected at validate() (e.g. Ampere's native support
    # surface caps the backward at d<=128 and runs before FROST routing, so
    # the graph never reaches an OSS engine that could serve d=256 — #864).
    # The frontend signals that with cudnnGraphNotSupportedError (a plain
    # Exception, not a RuntimeError). A RuntimeError is a skip ONLY when it
    # is the engine-selection rejection itself; anything else (allocation
    # failures, autograd regressions) must surface as a failure.
    try:
        out = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False)
        o = out[0]
        o.backward(torch.ones_like(o))
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"no engine serves d=256 fwd+bwd on this arch: {str(e).splitlines()[0][:80]}")
    except RuntimeError as e:
        msg = str(e).splitlines()[0]
        if any(t in msg.lower() for t in ("not supported", "unsupported", "no valid engine", "no engine")):
            pytest.skip(f"no engine serves d=256 fwd+bwd on this arch: {msg[:80]}")
        raise
    o_ref, q_ref, _, _ = math_ref(q, k, v, False, None)
    o_ref.backward(torch.ones_like(o_ref))
    assert (o.float() - o_ref).abs().max().item() < 0.05
    assert (q.grad.float() - q_ref.grad).abs().max().item() < 0.5


@pytest.mark.L0
def test_varlen_attn_out_writes_into_out(monkeypatch):
    """`_varlen_attn_out` declares the caller's `out` as O: the op writes it in place (no O copy afterwards)."""
    from cudnn.torch import sdpa_provider as sp

    torch.manual_seed(0)
    lens = [200, 312, 96]
    H, D = 8, 128
    lens_t = torch.tensor(lens, device="cuda")
    cu = torch.nn.functional.pad(lens_t.cumsum(0), (1, 0)).to(torch.int32)
    T, mx = int(cu[-1]), int(lens_t.max())
    q, k, v = (torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    impl, returned = sp._cudnn_ops._sdpa_fwd_impl, []

    def spy(*args, **kwargs):
        returned.append(impl(*args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(sp._cudnn_ops, "_sdpa_fwd_impl", spy)
    out = torch.empty(T, H, D, dtype=torch.bfloat16, device="cuda")
    lse = sp._varlen_fwd_out(out, q, k, v, cu, cu, mx, mx, is_causal=True)
    assert returned and returned[0][0].data_ptr() == out.data_ptr(), "O must be written into `out` itself"
    ref_o, ref_lse, _ = sp._varlen_fwd(q, k, v, cu, cu, mx, mx, is_causal=True)
    assert torch.equal(out, ref_o) and torch.equal(lse, ref_lse)


def _varlen_inputs(lens, H, D):
    lens_t = torch.tensor(lens, device="cuda")
    cu = torch.nn.functional.pad(lens_t.cumsum(0), (1, 0)).to(torch.int32)
    T, mx = int(cu[-1]), int(lens_t.max())
    q, k, v = (torch.randn(T, H, D, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    return q, k, v, cu, T, mx


@pytest.mark.L0
@pytest.mark.parametrize("alias", ["k", "v"])
def test_varlen_attn_out_aliasing_an_input_is_not_written_in_place(alias):
    """An `out` that IS an input (out=K / out=V) must not be written while the kernels read it (review on #2003)."""
    from cudnn.torch import sdpa_provider as sp

    torch.manual_seed(0)
    q, k, v, cu, T, mx = _varlen_inputs([2048, 4096], 4, 64)
    ref_o, ref_lse, _ = sp._varlen_fwd(q, k, v, cu, cu, mx, mx, is_causal=True)
    out = k if alias == "k" else v
    lse = sp._varlen_fwd_out(out, q, k, v, cu, cu, mx, mx, is_causal=True)
    assert torch.equal(out, ref_o) and torch.equal(lse, ref_lse)


@pytest.mark.L0
@pytest.mark.parametrize("strides", [(257, 64, 1), (260, 65, 1)])
def test_varlen_attn_out_with_an_undeclarable_pitch_falls_back(strides):
    """An aligned-base `out` whose outer pitch is not a 16-byte multiple cannot be declared; it gets the
    allocate-then-copy path instead of a descriptor rejection (review on #2003)."""
    from cudnn.torch import sdpa_provider as sp

    torch.manual_seed(0)
    H, D = 4, 64
    q, k, v, cu, T, mx = _varlen_inputs([128, 256], H, D)
    ref_o, ref_lse, _ = sp._varlen_fwd(q, k, v, cu, cu, mx, mx, is_causal=True)
    out = torch.empty(T * strides[0] + 64, dtype=torch.bfloat16, device="cuda").as_strided((T, H, D), strides)
    lse = sp._varlen_fwd_out(out, q, k, v, cu, cu, mx, mx, is_causal=True)
    assert torch.equal(out, ref_o) and torch.equal(lse, ref_lse)


# Runs in a fresh interpreter where cutlass and tvm_ffi, the CuTe DSL runtime, cannot be imported.
_WITHOUT_CUTEDSL = """
import json, sys
class _NoCuteDsl:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("cutlass", "tvm_ffi"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, _NoCuteDsl())

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import cudnn.torch as provider

overrides = provider.install_sdpa_overrides()
torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
out.backward(torch.ones_like(out))
grads = [t.grad.float() for t in (q, k, v)]
ref_q, ref_k, ref_v = (t.detach().float().requires_grad_(True) for t in (q, k, v))
with sdpa_kernel([SDPBackend.MATH]):
    ref = F.scaled_dot_product_attention(ref_q, ref_k, ref_v, is_causal=True)
ref.backward(torch.ones_like(ref))
overrides.remove()
pairs = [(out.float(), ref)] + [(g, r.grad) for g, r in zip(grads, (ref_q, ref_k, ref_v))]
errors = [((a - b).abs().max() / b.abs().max()).item() for a, b in pairs]
print("@@" + json.dumps({"calls": dict(provider.sdpa_provider.calls), "errors": errors, "cutlass": "cutlass" in sys.modules}))
"""


@pytest.mark.L0
def test_sdpa_is_served_without_the_cutedsl_runtime():
    """Without nvidia-cutlass-dsl and apache-tvm-ffi, the cuDNN backend engines serve; FROST declines instead of failing."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(cudnn.__file__).parents[1]), os.environ.get("PYTHONPATH", "")]))
    run = subprocess.run([sys.executable, "-c", _WITHOUT_CUTEDSL], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    result = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("@@"))[2:])
    assert result["calls"]["fwd"] == 1 and result["calls"]["bwd"] == 1, result
    assert max(result["errors"]) < 2e-2, result  # relative to the largest reference value
    assert not result["cutlass"], result


@pytest.mark.L0
def test_dense_no_lse_returns_none_stats_and_distinct_philox():
    """compute_log_sumexp=False omits the empty stats tensor and returns distinct int64 CUDA philox scalars."""
    torch.manual_seed(0)
    q = torch.randn(1, 14, 1, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, False, 0.0, False, False)
    o_ref, _, _, _ = math_ref(q, k, v, False, None, enable_gqa=True)
    assert (out[0].float() - o_ref).abs().max().item() < 2.5e-2
    assert out[1] is None
    for idx in (6, 7):
        assert out[idx].shape == () and out[idx].dtype == torch.int64 and out[idx].device == q.device
    assert out[6] is not out[7]
    assert out[6].data_ptr() != out[7].data_ptr()
    out[6].fill_(1)
    out[7].fill_(2)
    assert out[6].item() == 1 and out[7].item() == 2
    out_lse = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False, False)
    assert (out_lse[0].float() - o_ref).abs().max().item() < 2.5e-2
    assert out_lse[1].shape == (1, 14, 1, 1) and out_lse[1].dtype == torch.float32 and torch.isfinite(out_lse[1]).all()


@pytest.mark.L0
def test_dense_provider_torch_compile_fwd_and_bwd():
    """Bypassing the inner custom-op dispatcher keeps torch.compile tracing and autograd intact."""
    torch.manual_seed(0)

    @torch.compile
    def run_sdpa(q, k, v):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        o_inf = run_sdpa(q, k, v)
    o_ref, q_ref, k_ref, v_ref = math_ref(q, k, v, True, None)
    assert (o_inf.float() - o_ref).abs().max().item() < 2.5e-2
    o_tr = run_sdpa(q, k, v)
    grad_o = torch.randn_like(o_tr)
    o_tr.backward(grad_o)
    o_ref.backward(grad_o.float())
    for got, want in ((q.grad, q_ref.grad), (k.grad, k_ref.grad), (v.grad, v_ref.grad)):
        assert (got.float() - want).abs().max().item() < 2.5e-2


@pytest.mark.L0
def test_dense_provider_cuda_graph_replay_and_no_sync():
    """Dense forward captures and replays on changed inputs without host synchronization."""
    torch.manual_seed(0)
    q = torch.randn(1, 14, 1, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 2, 128, 64, device="cuda", dtype=torch.bfloat16)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
        _ = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(captured), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        q.copy_(torch.randn_like(q))
        v.copy_(torch.randn_like(v))
        captured.replay()
        torch.cuda.synchronize()
    finally:
        captured.reset()
    o_ref, _, _, _ = math_ref(q, k, v, False, None, enable_gqa=True)
    assert (out.float() - o_ref).abs().max().item() < 2.5e-2
    prev_sync_debug_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
            _ = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_debug_mode)


@pytest.mark.L0
def test_handle_restreams_on_stream_switch():
    """Switching torch's current stream across public SDPA calls re-binds the cached handle cleanly."""
    from cudnn.sdpa.fwd import torch_op

    torch.manual_seed(0)
    side = torch.cuda.Stream()
    default_stream = torch.cuda.current_stream().cuda_stream
    q0 = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
        o_def = F.scaled_dot_product_attention(q0, k0, v0)
    handle = torch_op._tls.handles[q0.device]
    assert handle.stream == default_stream
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
        q1 = torch.randn_like(q0)
        k1 = torch.randn_like(k0)
        v1 = torch.randn_like(v0)
        o_side = F.scaled_dot_product_attention(q1, k1, v1)
        assert torch_op._tls.handles[q0.device] is handle
        assert handle.stream == side.cuda_stream != default_stream
    side.synchronize()
    q2 = torch.randn_like(q0)
    k2 = torch.randn_like(k0)
    v2 = torch.randn_like(v0)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
        o_back = F.scaled_dot_product_attention(q2, k2, v2)
    assert torch_op._tls.handles[q0.device] is handle
    assert handle.stream == default_stream
    for (q, k, v), got in (((q0, k0, v0), o_def), ((q1, k1, v1), o_side), ((q2, k2, v2), o_back)):
        o_ref, _, _, _ = math_ref(q, k, v, False, None)
        assert (got.float() - o_ref).abs().max().item() < 2.5e-2


@pytest.mark.L0
@pytest.mark.parametrize(
    "shape,enable_gqa",
    [
        pytest.param((1, 14, 2, 1, 512, 64), True, id="decode-gqa"),
        pytest.param((1, 8, 8, 256, 256, 128), False, id="prefill-mha"),
    ],
)
def test_zero_workspace_executes_without_allocation(monkeypatch, shape, enable_gqa):
    """Zero-workspace graphs pass workspace=None to pygraph.execute without allocating a 1-byte placeholder."""
    B, Hq, Hkv, Sq, Skv, D = shape
    torch.manual_seed(0)
    q = torch.randn(B, Hq, Sq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, Skv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, Skv, D, device="cuda", dtype=torch.bfloat16)
    orig_execute = cudnn.pygraph.execute
    recorded = []

    def spy_execute(self, *args, **kwargs):
        ws_arg = args[1] if len(args) > 1 else kwargs.get("workspace")
        recorded.append((self.get_workspace_size(), ws_arg))
        return orig_execute(self, *args, **kwargs)

    monkeypatch.setattr(cudnn.pygraph, "execute", spy_execute)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.no_grad():
        o = F.scaled_dot_product_attention(q, k, v, enable_gqa=enable_gqa)
    assert recorded == [(0, None)], f"expected single 0-byte execute with workspace=None, got {recorded}"
    o_ref, _, _, _ = math_ref(q, k, v, False, None, enable_gqa=enable_gqa)
    assert (o.float() - o_ref).abs().max().item() < 2.5e-2
