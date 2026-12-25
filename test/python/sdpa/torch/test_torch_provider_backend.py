# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The varlen overrides honor the backend varlen_attn selected.

Later torch versions pass that choice to the ``torch_attn`` varlen ops as a
trailing ``backend`` argument. The provider serves a call only if it selected
cuDNN and the cuDNN python path supports it; everything else must reach torch's
own op body: flash when flash was selected, torch's C++ cuDNN path otherwise.
"""

import re

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.varlen import varlen_attn, varlen_attn_out
except ImportError:
    pytest.skip("torch.nn.attention.varlen with varlen_attn_out required", allow_module_level=True)

from cudnn.torch import sdpa_provider  # noqa: E402
from sdpa.torch._provider_test_utils import assert_public_rejection, cudnn_rejection_reasons  # noqa: E402


def _schema_has_backend(op):
    # Read from torch's schema text, not through the provider's detector, so a detector regression fails here.
    return re.search(r"\bbackend\b", str(op._schema)) is not None


if not _schema_has_backend(torch.ops.torch_attn._varlen_attn.default):
    pytest.skip("this torch's varlen ops take no backend argument", allow_module_level=True)

FLASH = [SDPBackend.FLASH_ATTENTION]
CUDNN = [SDPBackend.CUDNN_ATTENTION]
_OUT_SELECTS_BACKEND = _schema_has_backend(torch.ops.torch_attn._varlen_attn_out.default)


@pytest.fixture
def overrides():
    handle = sdpa_provider.install_sdpa_overrides()
    yield handle
    handle.remove()


def _inputs(lens=(128, 256), H=4, D=64, dtype=torch.bfloat16):
    torch.manual_seed(0)
    lens_t = torch.tensor(lens, device="cuda")
    cu = torch.nn.functional.pad(lens_t.cumsum(0), (1, 0)).to(torch.int32)
    T, mx = int(cu[-1]), int(lens_t.max())
    q, k, v = (torch.randn(T, H, D, dtype=dtype, device="cuda", requires_grad=True) for _ in range(3))
    return q, k, v, cu, mx


def _calls_since(before):
    return {key: n - before[key] for key, n in sdpa_provider.calls.items() if n != before[key]}


def _attn(backends, **kwargs):
    q, k, v, cu, mx = _inputs()
    before = dict(sdpa_provider.calls)
    with sdpa_kernel(backends):
        out = varlen_attn(q, k, v, cu, cu, mx, mx, window_size=(-1, 0), **kwargs)
    out.backward(torch.ones_like(out))
    return out, _calls_since(before)


class _Op:
    def __init__(self, schema):
        self._schema = torch._C.parse_schema(schema)


@pytest.mark.L0
@pytest.mark.parametrize("op", ["_varlen_attn", "_varlen_attn_out", "_varlen_attn_backward"])
def test_backend_detector_matches_the_schema(op):
    op = getattr(torch.ops.torch_attn, op).default
    assert sdpa_provider._has_backend_arg(op) == _schema_has_backend(op)


@pytest.mark.L0
def test_backend_detector_finds_backend_before_trailing_arguments():
    trailing = _Op("torch_attn::f(Tensor q, str? backend=None, bool return_lse=False, Tensor? grad_lse=None) -> Tensor")
    assert sdpa_provider._has_backend_arg(trailing)
    assert not sdpa_provider._has_backend_arg(_Op("torch_attn::f(Tensor q, bool is_causal=False) -> Tensor"))


@pytest.mark.L0
def test_selected_cudnn_is_served(overrides):
    q, k, v, cu, mx = _inputs()
    reasons = cudnn_rejection_reasons(q, k, v, cu, cu, mx, [-1, 0])
    if reasons:
        with sdpa_kernel(CUDNN):
            assert_public_rejection(reasons, lambda: varlen_attn(q, k, v, cu, cu, mx, mx, window_size=(-1, 0)))
        return
    _, served = _attn(CUDNN)
    assert served == {"fwd": 1, "bwd": 1}


@pytest.mark.L0
def test_selected_cudnn_returning_lse_is_served(overrides):
    # Later schemas append return_lse after backend; the override must still take the call.
    try:
        from torch.nn.attention.varlen import AuxRequest
    except ImportError:
        pytest.skip("varlen_attn has no return_aux")
    q, k, v, cu, mx = _inputs()
    reasons = cudnn_rejection_reasons(q, k, v, cu, cu, mx, [-1, 0])
    if reasons:
        pytest.skip(f"torch's selector rejects cuDNN here: {reasons}")
    before = dict(sdpa_provider.calls)
    with torch.no_grad(), sdpa_kernel(CUDNN):
        out, lse = varlen_attn(q, k, v, cu, cu, mx, mx, window_size=(-1, 0), return_aux=AuxRequest(lse=True))
    assert _calls_since(before) == {"fwd": 1}
    assert lse.shape == (q.shape[1], q.shape[0])
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()


@pytest.mark.L0
def test_selected_flash_is_passed_to_torch(overrides):
    out, served = _attn(FLASH)
    assert served == {"fwd_torch": 1, "bwd_torch": 1}
    overrides.remove()
    expected, _ = _attn(FLASH)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("backends, expected", [(CUDNN, {"fwd": 1}), (FLASH, {"fwd_torch": 1})], ids=["cudnn", "flash"])
def test_out_variant_honors_the_selection(overrides, backends, expected):
    q, k, v, cu, mx = _inputs()
    with torch.no_grad():
        out = torch.full_like(q, float("nan"))
        before = dict(sdpa_provider.calls)
        with sdpa_kernel(backends):
            if not _OUT_SELECTS_BACKEND and backends == CUDNN:
                with pytest.raises(RuntimeError, match="only supports.*FLASH_ATTENTION"):
                    varlen_attn_out(out, q, k, v, cu, cu, mx, mx, window_size=(-1, 0))
                assert not _calls_since(before)
                assert torch.isnan(out).all(), "rejected out call wrote the output"
                return
            reasons = cudnn_rejection_reasons(q, k, v, cu, cu, mx, [-1, 0]) if backends == CUDNN else []
            if reasons:
                assert_public_rejection(reasons, lambda: varlen_attn_out(out, q, k, v, cu, cu, mx, mx, window_size=(-1, 0)))
                assert torch.isnan(out).all(), "rejected out call wrote the output"
                return
            varlen_attn_out(out, q, k, v, cu, cu, mx, mx, window_size=(-1, 0))
        assert _calls_since(before) == (expected if _OUT_SELECTS_BACKEND else {})
        with sdpa_kernel(backends):
            ref = varlen_attn(q, k, v, cu, cu, mx, mx, window_size=(-1, 0))
    torch.testing.assert_close(out, ref, rtol=0, atol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_selected_cudnn_config_the_python_path_declines_runs_torchs_cudnn(overrides, monkeypatch, dtype):
    # The cuDNN python path does not serve seqused_k; torch's C++ cuDNN path
    # does. The call must stay on cuDNN rather than drop to flash.
    q, k, v, cu, mx = _inputs(dtype=dtype)
    seqused_k = (cu[1:] - cu[:-1]).to(torch.int32)
    native = torch.ops.aten._cudnn_attention_forward
    native_calls = []

    def record_native(*args, **kwargs):
        native_calls.append(kwargs)
        return native(*args, **kwargs)

    monkeypatch.setattr(torch.ops.aten, "_cudnn_attention_forward", record_native)
    before = dict(sdpa_provider.calls)
    with torch.no_grad(), sdpa_kernel(CUDNN):
        # A full window is admitted by both old and new Torch KV-cache selectors.
        reasons = cudnn_rejection_reasons(q, k, v, cu, cu, mx, [-1, -1], seqused_k=seqused_k)

        def public_call():
            return varlen_attn(q, k, v, cu, cu, mx, mx, window_size=(-1, -1), seqused_k=seqused_k)

        if reasons:
            assert_public_rejection(reasons, public_call)
            assert not native_calls, "a rejected call reached the native cuDNN operator"
            return
        actual = public_call()
    assert _calls_since(before) == {"fwd_torch": 1}
    assert len(native_calls) == 1, "fallback did not execute Torch's cuDNN operator exactly once"
    torch.testing.assert_close(native_calls[0]["seqused_k"], seqused_k, rtol=0, atol=0)
    assert torch.isfinite(actual).all()
    overrides.remove()
    with torch.no_grad(), sdpa_kernel(CUDNN):
        expected = public_call()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
