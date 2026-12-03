# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paged KV (``block_table`` + ``seqused_k``) and ``num_splits`` through the torch varlen provider.

Forward only: Torch rejects paged arguments when a gradient is needed. Each served call is checked against a
per-sequence fp32 reference that gathers the pages and anchors the causal diagonal at the end of each KV cache.
"""

import math

import pytest
import torch

import cudnn

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)
if torch.cuda.get_device_capability()[0] < 8:
    pytest.skip("cuDNN SDPA (FP16 / BF16) requires SM80 or newer", allow_module_level=True)

try:
    import importlib

    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch_varlen = importlib.import_module("torch.nn.attention.varlen")
except ImportError:
    pytest.skip("torch.nn.attention.varlen required (torch >= 2.13)", allow_module_level=True)

import cudnn.torch as provider  # noqa: E402
from cudnn.torch import sdpa_provider  # noqa: E402

_VARLEN = torch.ops.torch_attn._varlen_attn.default
if not sdpa_provider._has_backend_arg(_VARLEN):
    pytest.skip("paged varlen through the provider needs a torch whose varlen ops carry `backend`", allow_module_level=True)
_CUDNN = SDPBackend.CUDNN_ATTENTION.value
# Transitional Torch versions select a backend for _varlen_attn but keep _varlen_attn_out Flash-only (no override).
_OUT_SELECTS = sdpa_provider._has_backend_arg(torch.ops.torch_attn._varlen_attn_out.default)
_needs_out = pytest.mark.skipif(not _OUT_SELECTS, reason="this torch's varlen_attn_out has no `backend` (Flash-only)")


def _split(call):
    """Positional varlen arguments (query ... max_k) and the paged keywords."""
    names = ("query", "key", "value", "cu_seq_q", "cu_seq_k", "max_q", "max_k")
    return [call[n] for n in names], {n: v for n, v in call.items() if n not in names}


def _varlen(call, **kw):
    args, paged = _split(call)
    return torch.ops.torch_attn._varlen_attn(*args, **paged, **kw, backend=_CUDNN)


def _varlen_out(out, call, **kw):
    args, paged = _split(call)
    return torch.ops.torch_attn._varlen_attn_out(out, *args, **paged, **kw, backend=_CUDNN)


@pytest.fixture(autouse=True)
def overrides():
    handle = provider.install_sdpa_overrides()
    yield handle
    handle.remove()


def _paged_inputs(lens_q, lens_k, Hq, Hkv, D, page, seed=0):
    """Scattered pages, a table with spare columns, and THD queries (the last ``lens_q[i]`` positions of sequence i)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pages = [math.ceil(n / page) for n in lens_k]
    max_pages = max(pages) + 1
    num_pages = sum(pages) + 3
    order = torch.randperm(num_pages, generator=gen).tolist()
    table = torch.zeros(len(lens_k), max_pages, dtype=torch.int32)
    for i, n in enumerate(pages):
        table[i, :n] = torch.tensor(order[:n])
        order = order[n:]
    k_pool = torch.randn(num_pages, page, Hkv, D, generator=gen).to("cuda", torch.bfloat16)
    v_pool = torch.randn(num_pages, page, Hkv, D, generator=gen).to("cuda", torch.bfloat16)
    q = torch.randn(sum(lens_q), Hq, D, generator=gen).to("cuda", torch.bfloat16)
    cu_q = torch.tensor([0] + lens_q, dtype=torch.int32).cumsum(0, dtype=torch.int32).cuda()
    return dict(
        query=q, key=k_pool, value=v_pool, cu_seq_q=cu_q, cu_seq_k=None, max_q=max(lens_q), max_k=max(lens_k),
        seqused_k=torch.tensor(lens_k, dtype=torch.int32, device="cuda"), block_table=table.cuda(),
    )  # fmt: skip


def _reference(call, window):
    q, k_pool, v_pool, table = call["query"], call["key"], call["value"], call["block_table"]
    cu, lens_k = call["cu_seq_q"].tolist(), call["seqused_k"].tolist()
    page, group = k_pool.shape[1], q.shape[1] // k_pool.shape[2]
    outs = []
    for i, n in enumerate(lens_k):
        rows = table[i, : math.ceil(n / page)].long()
        k = k_pool[rows].flatten(0, 1)[:n].float().repeat_interleave(group, 1)
        v = v_pool[rows].flatten(0, 1)[:n].float().repeat_interleave(group, 1)
        qi = q[cu[i] : cu[i + 1]].float()
        s = torch.einsum("qhd,khd->hqk", qi, k) / math.sqrt(q.shape[-1])
        pos = torch.arange(n - qi.shape[0], n, device=q.device)[:, None]  # bottom-right: query j sits at the cache end
        col = torch.arange(n, device=q.device)[None, :]
        mask = torch.zeros_like(s[0], dtype=torch.bool)
        if window[1] >= 0:
            mask |= col > pos + window[1]
        if window[0] >= 0:
            mask |= col < pos - window[0]
        outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(s.masked_fill(mask, float("-inf")), -1), v))
    return torch.cat(outs)


PAGED_CASES = [
    # lens_q, lens_k, Hq, Hkv, D, page, window
    pytest.param([1, 1, 1, 1], [700, 33, 1024, 129], 16, 2, 128, 64, (-1, 0), id="decode-gqa-d128"),
    pytest.param([1, 1, 1], [300, 1000, 64], 8, 8, 256, 128, (-1, 0), id="decode-d256"),
    pytest.param([96, 7, 200], [600, 7, 1200], 16, 4, 128, 64, (-1, 0), id="prefill-on-cache"),
    pytest.param([1, 64, 1], [500, 900, 90], 8, 2, 128, 128, (-1, 0), id="mixed"),
    pytest.param([128, 128], [640, 256], 8, 8, 128, 64, (127, 0), id="sliding-window"),
]


@pytest.mark.L0
@pytest.mark.parametrize("lens_q,lens_k,Hq,Hkv,D,page,window", PAGED_CASES)
@pytest.mark.parametrize("variant", ["fwd", "out"])
def test_paged_varlen_is_served(lens_q, lens_k, Hq, Hkv, D, page, window, variant, overrides):
    call = _paged_inputs(lens_q, lens_k, Hq, Hkv, D, page)
    common = dict(is_causal=window[1] == 0, window_size=list(window), enable_gqa=Hq != Hkv)
    reasons = overrides.varlen_rejection_reasons(**call, **common)
    if reasons:
        pytest.skip(f"no cuDNN plan on this GPU: {reasons}")
    fwd0 = provider.calls["fwd"]
    if variant == "out" and not _OUT_SELECTS:
        pytest.skip("this torch's varlen_attn_out has no `backend` (Flash-only)")
    if variant == "fwd":
        out, lse, _ = _varlen(call, **common)
    else:
        out = torch.full_like(call["query"], float("nan"))
        lse = _varlen_out(out, call, **common)
    assert provider.calls["fwd"] == fwd0 + 1, "the provider did not serve the paged call"
    assert lse.shape == (Hq, call["query"].shape[0]) and lse.dtype == torch.float32
    err = (out.float() - _reference(call, window)).abs().max().item()
    assert err < 2e-2, f"max abs error {err:.4f}"


@pytest.mark.L0
def test_paged_decode_runs_as_dense_queries(monkeypatch):
    """One query per sequence is declared as (B, H, 1, D) with per-sequence ones, not as packed THD."""
    seen = []
    pick = sdpa_provider._varlen_fwd_call

    def spy(*a, **kw):
        seen.append(pick(*a, **kw))
        return seen[-1]

    monkeypatch.setattr(sdpa_provider, "_varlen_fwd_call", spy)
    call = _paged_inputs([1, 1, 1], [100, 300, 64], 8, 8, 128, 64)
    fwd0 = provider.calls["fwd"]
    _varlen(call, is_causal=True, window_size=[-1, 0])
    q, _, _, kwargs, dense_q = seen[-1]
    assert provider.calls["fwd"] == fwd0 + 1
    assert dense_q and q.shape == (3, 8, 1, 128) and "cu_seqlens_q" not in kwargs and kwargs["seq_len_q"].tolist() == [1, 1, 1]


@pytest.mark.L0
def test_warm_decode_makes_its_query_lengths_once(overrides, monkeypatch):
    """Deciding to serve allocates nothing; only the executed call makes the per-call lengths."""
    call = _paged_inputs([1, 1, 1], [100, 300, 64], 8, 8, 128, 64)
    common = dict(is_causal=True, window_size=[-1, 0])
    if overrides.varlen_rejection_reasons(**call, **common):
        pytest.skip("no cuDNN plan on this GPU")
    _varlen(call, **common)
    made, ones = [], sdpa_provider._ones
    monkeypatch.setattr(sdpa_provider, "_ones", lambda *a: made.append(1) or ones(*a))
    _varlen(call, **common)
    assert len(made) == 1, f"{len(made)} length tensors for one decode call"


@pytest.mark.L0
def test_paged_decode_replays_under_cuda_graph_capture(overrides):
    """No host sync: a captured decode step replays with new lengths, tables and queries written in place."""
    call = _paged_inputs([1, 1], [200, 50], 8, 8, 128, 64)
    common = dict(is_causal=True, window_size=[-1, 0])
    if overrides.varlen_rejection_reasons(**call, **common):
        pytest.skip("no cuDNN plan on this GPU")
    _varlen(call, **common)  # build outside capture
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            out, _, _ = _varlen(call, **common)
        nxt = _paged_inputs([1, 1], [201, 7], 8, 8, 128, 64, seed=1)  # same table width
        for name in ("query", "key", "value", "seqused_k", "block_table"):
            call[name].copy_(nxt[name])
        graph.replay()
        torch.cuda.synchronize()
    finally:
        graph.reset()
    err = (out.float() - _reference(call, (-1, 0))).abs().max().item()
    assert err < 2e-2, f"max abs error {err:.4f}"


@pytest.mark.L0
@pytest.mark.parametrize(
    "change,token",
    [
        (dict(num_splits=4), "num_splits"),
        (dict(block_table=None), "seqused_k"),
        (dict(needs_backward=True), "inference-only"),
    ],
    ids=["num-splits-4", "seqused-without-table", "backward"],
)
def test_paged_rejection_reasons_name_the_argument(change, token, overrides):
    call = {**_paged_inputs([1, 1], [64, 64], 8, 8, 128, 64), **change}
    reasons = overrides.varlen_rejection_reasons(**call, is_causal=True, window_size=[-1, 0])
    assert any(token in r for r in reasons), reasons


@pytest.mark.L0
def test_declined_paged_call_runs_the_replaced_kernel(monkeypatch):
    """A call the provider declines goes to the kernel it replaced, never served differently from what was asked."""
    passed_on = []
    monkeypatch.setattr(sdpa_provider, "_varlen_fwd_flash", lambda *a: passed_on.append(a[-1]) or (a[0], None, None))
    call = _paged_inputs([1, 1], [64, 64], 8, 8, 128, 64)
    fwd0 = provider.calls["fwd"]
    args, paged = _split(call)
    sdpa_provider._varlen_fwd(*args, **paged, is_causal=True, window_size=[-1, 0], num_splits=4)
    assert passed_on == [4] and provider.calls["fwd"] == fwd0


@pytest.mark.L0
def test_num_splits_one_serves_batch_invariant_plans_or_declines(overrides):
    """``num_splits=1`` asks for batch invariance: served by a BATCH_INVARIANT plan, or declined, never served by an
    ordinary plan. Composition change must not move a sequence's bytes."""
    call = _paged_inputs([1, 1, 1], [700, 33, 1024], 8, 8, 128, 64)
    common = dict(is_causal=True, window_size=[-1, 0], num_splits=1)
    reasons = overrides.varlen_rejection_reasons(**call, **common)
    if reasons:
        assert any("BATCH_INVARIANT" in r or "batch" in r.lower() or "plan" in r for r in reasons), reasons
        return
    out, _, _ = _varlen(call, **common)
    alone = dict(call, query=call["query"][2:], cu_seq_q=call["cu_seq_q"][:2] - call["cu_seq_q"][0], max_q=1, max_k=1024)
    alone.update(seqused_k=call["seqused_k"][2:], block_table=call["block_table"][2:])
    alone, _, _ = _varlen(alone, **common)
    assert torch.equal(alone.view(torch.int16), out[2:].view(torch.int16)), "batch composition changed the bytes"


@pytest.mark.L0
def test_paged_op_has_no_backward():
    call = _paged_inputs([1, 1], [64, 64], 8, 8, 128, 64)
    q = call["query"].view(2, 1, 8, 128).transpose(1, 2).detach().requires_grad_(True)
    try:
        o, _ = torch.ops.cudnn.sdpa_fwd(
            q, call["key"], call["value"], 128**-0.5, is_causal=True, causal_bottom_right=True,
            seq_len_q=torch.ones(2, dtype=torch.int32, device="cuda"), seq_len_kv=call["seqused_k"],
            block_table=call["block_table"], return_lse=False,
        )  # fmt: skip
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"no cuDNN plan on this GPU: {e}")
    else:
        with pytest.raises(NotImplementedError, match="block_table"):
            o.sum().backward()


@pytest.mark.L0
def test_pool_size_is_part_of_the_graph_identity(overrides, monkeypatch):
    """Pools that differ only in page count share strides; the larger one's table addresses pages the smaller lacks,
    so it needs its own graph (a plan bounded by the declared pool would read zeros there)."""
    from cudnn.sdpa.fwd import torch_op

    call = _paged_inputs([1, 1, 1], [300, 64, 200], 8, 2, 128, 64)
    common = dict(is_causal=True, window_size=[-1, 0], enable_gqa=True)
    if overrides.varlen_rejection_reasons(**call, **common):
        pytest.skip("no cuDNN plan on this GPU")
    n = call["key"].shape[0]
    grown = dict(call, block_table=call["block_table"] + n)
    grown.update(key=torch.cat([torch.zeros_like(call["key"]), call["key"]]), value=torch.cat([torch.zeros_like(call["value"]), call["value"]]))
    built, build = [], torch_op._build_graph
    monkeypatch.setattr(torch_op, "_build_graph", lambda *a, **kw: built.append(1) or build(*a, **kw))
    for c in (call, grown):
        out, _, _ = _varlen(c, **common)
        err = (out.float() - _reference(c, (-1, 0))).abs().max().item()
        assert err < 2e-2, f"{c['key'].shape[0]} pages: max abs error {err:.4f}"
    assert len(built) == 1, "the grown pool reused the smaller pool's graph"


@pytest.mark.L0
def test_paged_k_width_must_match_q():
    call = _paged_inputs([1, 1], [64, 64], 8, 8, 128, 64)
    q = call["query"].view(2, 1, 8, 128).transpose(1, 2)
    with pytest.raises(ValueError, match="D_qk"):
        torch.ops.cudnn.sdpa_fwd(
            q, call["key"][..., :64].contiguous(), call["value"], 128**-0.5, is_causal=True, causal_bottom_right=True,
            seq_len_q=torch.ones(2, dtype=torch.int32, device="cuda"), seq_len_kv=call["seqused_k"],
            block_table=call["block_table"], return_lse=False,
        )  # fmt: skip


@pytest.mark.L0
def test_fake_eligibility_probe_leaves_eager_decode_intact(overrides):
    """An eligibility probe under fake tensors (as torch.compile traces) must not leave state an eager call reuses."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    call = _paged_inputs([1, 1, 1, 1, 1], [100, 300, 64, 9, 700], 8, 8, 128, 64)
    common = dict(is_causal=True, window_size=[-1, 0])
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fake = {n: mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for n, t in call.items()}
        overrides.varlen_rejection_reasons(**fake, **common)
    if overrides.varlen_rejection_reasons(**call, **common):
        pytest.skip("no cuDNN plan on this GPU")
    out, _, _ = _varlen(call, **common)
    err = (out.float() - _reference(call, (-1, 0))).abs().max().item()
    assert err < 2e-2, f"max abs error {err:.4f}"


@pytest.mark.L0
def test_unsupported_config_cache_keeps_no_call_frames():
    """A config no plan serves is remembered, but repeated rejections must not keep earlier calls' inputs alive."""
    import gc
    import weakref

    from cudnn.sdpa.fwd import torch_op

    class Payload:
        pass

    key, refs = ("test-unsupported", object()), []

    def build():
        refs.append(weakref.ref(payload := Payload()))
        raise cudnn.cudnnGraphNotSupportedError(f"no plan for {payload!r}")

    def call():
        refs.append(weakref.ref(payload := Payload()))  # noqa: F841 (a frame local, as a caller's tensors are)
        torch_op._cached_graph(key, build)

    try:
        for _ in range(3):
            with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="no plan"):
                call()
        gc.collect()
        assert len(refs) == 4 and all(r() is None for r in refs), "a rejected call's locals are still referenced"
    finally:
        torch_op._unsupported.pop(key, None)


@pytest.mark.L0
@_needs_out
def test_public_paged_decode_reaches_the_provider(overrides):
    """``varlen_attn_out`` with a KV cache under ``sdpa_kernel(CUDNN_ATTENTION)``: when Torch's own selector admits
    the call, the provider serves it; when it does not, Torch rejects it before the provider sees it."""
    call = _paged_inputs([1, 1, 1], [300, 1000, 64], 8, 8, 128, 64)
    args, paged = _split(call)
    reasons = torch_varlen._cudnn_rejection_reasons(
        call["query"], call["key"], call["value"], call["cu_seq_q"], None, call["max_q"], [-1, 0], **paged
    )  # fmt: skip
    out = torch.empty_like(call["query"])
    fwd0 = provider.calls["fwd"]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        if reasons:
            with pytest.raises(RuntimeError, match="CUDNN_ATTENTION"):
                torch_varlen.varlen_attn_out(out, *args, window_size=(-1, 0), **paged)
            assert provider.calls["fwd"] == fwd0
            return
        torch_varlen.varlen_attn_out(out, *args, window_size=(-1, 0), **paged)
    assert provider.calls["fwd"] == fwd0 + 1
    err = (out.float() - _reference(call, (-1, 0))).abs().max().item()
    assert err < 2e-2, f"max abs error {err:.4f}"
