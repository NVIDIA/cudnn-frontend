# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Length-churning dense SDPA buckets its lengths: few plans, unchanged numerics, LRU graph cache."""

import pytest
import torch

import cudnn
from sdpa.torch.test_torch_ops import ref_attention, ref_masked, TOL

if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)
if torch.cuda.get_device_capability()[0] < 8 or cudnn.backend_version() < 90600:
    pytest.skip("cuDNN SDPA requires sm80+ and cuDNN >= 9.6", allow_module_level=True)

from cudnn.sdpa.fwd import seq_bucket, torch_op  # noqa: E402

B, HQ, HK, D = 2, 8, 2, 64
SCALE = D**-0.5
# Distinct lengths, all above the bucketing floor, spread over three ladder rungs.
LENGTHS = (130, 141, 150, 163, 170, 181, 190, 197, 203, 211)


@pytest.fixture(autouse=True)
def fresh_state():
    with torch_op._graph_cache_lock:
        torch_op._graph_cache.clear()
    seq_bucket._seen.clear()
    yield


def _qkv(s, s_kv=None):
    s_kv = s if s_kv is None else s_kv
    mk = lambda h, n: torch.randn(B, n, h, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2) * 0.5  # BSHD storage, BHSD view
    return mk(HQ, s), mk(HK, s_kv), mk(HK, s_kv)


def _fwd_sizes():
    return _sizes("sdpa_fwd")


def _sizes(kind):
    return sorted({(key[6], key[7]) for key in torch_op._graph_cache if key[0] == kind})


def _warm(**kwargs):
    """Arm bucketing for the dense causal-free class: more distinct lengths than the churn threshold."""
    for s in LENGTHS[:6]:
        torch.ops.cudnn.sdpa_fwd(*_qkv(s), SCALE, **kwargs)


@pytest.mark.L0
def test_ladder_is_monotone_and_bounded():
    prev = 0
    for s in range(1, 8193):
        b = seq_bucket.bucket(s)
        assert b >= s and b % seq_bucket._MIN_STEP == 0
        assert b >= prev and seq_bucket.bucket(b) == b
        if s >= 512:
            assert b - s <= s // 7  # at most ~12.5% padding once the rungs exceed the minimum step
        prev = b
    assert len({seq_bucket.bucket(s) for s in range(1024, 2048)}) <= 9  # 8 rungs plus the next octave edge


@pytest.mark.L0
def test_a_churning_class_stops_recording_lengths():
    decisions = [seq_bucket.churning(("cls",), (s, s)) for s in range(64, 64 + 1000)]
    assert decisions == [False] * seq_bucket._CHURN_THRESHOLD + [True] * (1000 - seq_bucket._CHURN_THRESHOLD)
    assert len(seq_bucket._seen[("cls",)]) == seq_bucket._CHURN_THRESHOLD + 1


@pytest.mark.L0
def test_causal_fwd_bwd_buckets_plans_and_matches_reference():
    torch.manual_seed(0)
    for s in LENGTHS:
        q, k, v = (t.detach().requires_grad_() for t in _qkv(s))
        o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)
        do = torch.randn_like(o)
        o.backward(do)
        assert o.shape == (B, HQ, s, D) and lse.shape == (B, HQ, s, 1)
        qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
        ref = ref_attention(qr, kr, vr, SCALE, is_causal=True)
        ref.backward(do.float())
        for name, got, want in (("o", o, ref), ("dq", q.grad, qr.grad), ("dk", k.grad, kr.grad), ("dv", v.grad, vr.grad)):
            assert (got.float() - want).abs().max().item() < TOL * max(want.abs().max().item(), 1.0), name
        assert q.grad.shape == q.shape and q.grad.stride() == torch.empty_like(q).stride()
    sizes = _fwd_sizes()
    assert len(sizes) < len(LENGTHS)
    assert all(sq == seq_bucket.bucket(sq) for sq, _ in sizes[-2:]), "after the churn threshold every plan is a ladder rung"
    bwd = [key for key in torch_op._graph_cache if key[0] == "sdpa_bwd_dense"]
    assert len(bwd) < len(LENGTHS)


@pytest.mark.L0
@pytest.mark.parametrize("variant", ["non_causal", "bottom_right", "right_window"])
def test_forward_masks_the_padding_when_the_diagonal_is_not_top_left(variant):
    kwargs = {
        "non_causal": {},
        "bottom_right": dict(is_causal=True, causal_bottom_right=True),
        "right_window": dict(window_left=32, window_right=8),
    }[variant]
    torch.manual_seed(1)
    for s in LENGTHS:
        s_kv = s + 7
        q, k, v = _qkv(s, s_kv)
        o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, return_lse=True, **kwargs)
        ref, ref_lse = ref_attention(
            q,
            k,
            v,
            SCALE,
            bottom_right=kwargs.get("causal_bottom_right", False),
            **{n: x for n, x in kwargs.items() if n != "causal_bottom_right"},
            return_lse=True,
        )
        assert (o.float() - ref).abs().max().item() < TOL, (variant, s)
        assert (lse[..., 0] - ref_lse.reshape(B, HQ, s)).abs().max().item() < 5e-2, (variant, s)
    assert len(_fwd_sizes()) < len(LENGTHS)


@pytest.mark.L0
def test_causal_with_more_queries_than_keys_still_matches_reference():
    torch.manual_seed(2)
    for s in LENGTHS:  # the first calls are the warm-up that arms bucketing; the later ones run at a bucket
        q, k, v = (t.detach().requires_grad_() for t in _qkv(s, s - 65))
        o = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)[0]
        do = torch.randn_like(o)
        o.backward(do)
        qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
        ref = ref_attention(qr, kr, vr, SCALE, is_causal=True)
        ref.backward(do.float())
        for name, got, want in (("o", o, ref), ("dq", q.grad, qr.grad), ("dk", k.grad, kr.grad), ("dv", v.grad, vr.grad)):
            assert (got.float() - want).abs().max().item() < TOL * max(want.abs().max().item(), 1.0), (name, s)
    assert len(_fwd_sizes()) < len(LENGTHS)


@pytest.mark.L0
def test_one_sided_seq_len_is_rejected_before_bucketing():
    for s in LENGTHS[:6]:  # arm bucketing for this class
        torch.ops.cudnn.sdpa_fwd(*_qkv(s), SCALE)
    q, k, v = _qkv(205)
    with pytest.raises(ValueError, match="seq_len_q"):
        torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, seq_len_kv=torch.full((B,), 205, dtype=torch.int32, device="cuda"))


@pytest.mark.L0
@pytest.mark.parametrize("operand", ["bias", "kv_mask"])
def test_masked_calls_run_exact_cold_and_after_churn(operand):
    torch.manual_seed(3)
    for warmed in (False, True):
        if warmed:
            _warm()
        s = 229 + warmed
        q, k, v = _qkv(s)
        add = (torch.randn(B, 1, s, s, device="cuda") * 0.5) if operand == "bias" else torch.zeros(B, 1, 1, s, device="cuda")
        if operand == "kv_mask":
            add[0, ..., s - 40 :] = float("-inf")
        mask = add.to(torch.bfloat16)
        try:
            o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, return_lse=True, **{operand: mask})
        except cudnn.cudnnGraphNotSupportedError:
            raise pytest.skip.Exception(f"no engine serves {operand} on this device") from None
        grad = torch.randn_like(o)
        k_x, v_x = (t.repeat_interleave(HQ // HK, dim=1).detach().requires_grad_() for t in (k, v))  # ref_masked is MHA-only
        ref, rdq, rdk, rdv = ref_masked(q, k_x, v_x, SCALE, mask, grad)
        rdk, rdv = (g.unflatten(1, (HK, HQ // HK)).sum(2) for g in (rdk, rdv))
        assert (o.float() - ref).abs().max().item() < TOL, (operand, warmed)
        assert (s, s) in _fwd_sizes()
        if operand == "bias":
            dq, dk, dv = torch.ops.cudnn.sdpa_bwd(grad, q, k, v, o, lse, SCALE, bias=mask)
            for got, want in ((dq, rdq), (dk, rdk), (dv, rdv)):
                assert (got.float() - want).abs().max().item() < TOL, warmed
            assert (s, s) in _sizes("sdpa_bwd_dense")


@pytest.mark.L0
def test_reproducibility_flags_keep_the_exact_shape_after_churn():
    torch.manual_seed(4)
    _warm(is_causal=True)
    s = 231
    q, k, v = _qkv(s)
    try:
        o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True, batch_invariant=True)
    except (cudnn.cudnnGraphNotSupportedError, NotImplementedError, ValueError):
        o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)  # batch-invariant not served here
    else:
        assert (s, s) in _fwd_sizes()
    for _ in range(6):  # arm the backward class too
        torch.ops.cudnn.sdpa_bwd(torch.randn_like(o), q, k, v, o, lse, SCALE, is_causal=True)
    for s2 in LENGTHS[:6]:
        q2, k2, v2 = _qkv(s2)
        o2, lse2 = torch.ops.cudnn.sdpa_fwd(q2, k2, v2, SCALE, is_causal=True, return_lse=True)
        torch.ops.cudnn.sdpa_bwd(torch.randn_like(o2), q2, k2, v2, o2, lse2, SCALE, is_causal=True)
    s = 233
    q, k, v = _qkv(s)
    o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)
    torch.ops.cudnn.sdpa_bwd(torch.randn_like(o), q, k, v, o, lse, SCALE, is_causal=True, is_deterministic=True)
    assert (s, s) in _sizes("sdpa_bwd_dense")


@pytest.mark.L0
def test_warm_call_keeps_the_cold_shape_contract():
    _warm(is_causal=True)
    q, k, v = _qkv(235)
    with pytest.raises(ValueError):
        torch.ops.cudnn.sdpa_fwd(q, k, v[:, :, :220], SCALE, is_causal=True)
    o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)
    assert lse.stride() == torch.empty(lse.shape).stride(), "LSE keeps the fake kernel's contiguous layout"
    assert (235, 235) not in _fwd_sizes(), "this call ran at a bucket"


@pytest.mark.L0
def test_warm_backward_keeps_the_cold_shape_contract():
    q, k, v = _qkv(235)
    o, lse = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)
    short = torch.randn_like(o)[:, :, :234]
    with pytest.raises((ValueError, RuntimeError)) as cold:
        torch.ops.cudnn.sdpa_bwd(short, q, k, v, o, lse, SCALE, is_causal=True)
    for s in LENGTHS[:6]:  # arm the backward class
        q2, k2, v2 = _qkv(s)
        o2, lse2 = torch.ops.cudnn.sdpa_fwd(q2, k2, v2, SCALE, is_causal=True, return_lse=True)
        torch.ops.cudnn.sdpa_bwd(torch.randn_like(o2), q2, k2, v2, o2, lse2, SCALE, is_causal=True)
    with pytest.raises(type(cold.value)):
        torch.ops.cudnn.sdpa_bwd(short, q, k, v, o, lse, SCALE, is_causal=True)


@pytest.mark.L0
def test_unservable_padded_shape_falls_back_to_the_exact_plan(monkeypatch):
    """No plan for the bucket: the call still returns the exact-shape result (fwd and bwd)."""
    refused = []

    def refuse_padded(impl, binder):
        def spy(*args, **kwargs):
            s = binder(args, kwargs)["q"].shape[2]
            if s not in LENGTHS:
                refused.append((impl.__name__, s))
                raise cudnn.cudnnGraphNotSupportedError("no plan for the padded shape")
            return impl(*args, **kwargs)

        return spy

    monkeypatch.setattr(torch_op, "_sdpa_fwd_impl", refuse_padded(torch_op._sdpa_fwd_impl, torch_op._SDPA_FWD_ARGS))
    monkeypatch.setattr(torch_op, "_sdpa_bwd_impl", refuse_padded(torch_op._sdpa_bwd_impl, torch_op._SDPA_BWD_ARGS))
    torch.manual_seed(5)
    for s in LENGTHS:
        q, k, v = (t.detach().requires_grad_() for t in _qkv(s))
        o = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)[0]
        do = torch.randn_like(o)
        o.backward(do)
        qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
        ref = ref_attention(qr, kr, vr, SCALE, is_causal=True)
        ref.backward(do.float())
        for name, got, want in (("o", o, ref), ("dq", q.grad, qr.grad), ("dk", k.grad, kr.grad), ("dv", v.grad, vr.grad)):
            assert got.shape == want.shape and (got.float() - want).abs().max().item() < TOL * max(want.abs().max().item(), 1.0), (name, s)
    assert {name for name, _ in refused} == {"_sdpa_fwd_impl", "_sdpa_bwd_impl"}, "the bucketed path was tried in both directions"
    assert {sq for sq, _ in _fwd_sizes()} <= set(LENGTHS) and {sq for sq, _ in _sizes("sdpa_bwd_dense")} <= set(LENGTHS)


@pytest.mark.L0
def test_wrapper_binds_arguments_like_the_signature():
    bind = torch_op._SDPA_FWD_ARGS
    q, k, v, t = object(), object(), object(), object()

    def expected(args, kwargs):
        bound = bind.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)

    forms = [
        ((q, k, v, SCALE), {}),
        ((q, k, v, SCALE, True), {"return_lse": False, "bias": t}),
        ((q, k, v), {"attn_scale": SCALE, "kv_mask": t}),
        ((), {"q": q, "k": k, "v": v, "attn_scale": SCALE}),
        (tuple(expected((q, k, v, SCALE), {}).values()), {}),
    ]
    for args, kwargs in forms:
        assert bind(args, kwargs) == expected(args, kwargs)
    for args, kwargs in (((q, k, v), {}), ((q, k, v, SCALE), {"q": q}), ((q, k, v, SCALE), {"nope": 1}), ((q,) * 30, {})):
        with pytest.raises(TypeError):
            bind(args, kwargs)


@pytest.mark.L0
def test_kill_switch_and_small_shapes_keep_exact_plans(monkeypatch):
    monkeypatch.setenv(seq_bucket.SEQ_BUCKET_ENV, "0")
    for s in LENGTHS:
        torch.ops.cudnn.sdpa_fwd(*_qkv(s), SCALE, is_causal=True)
    assert len(_fwd_sizes()) == len(LENGTHS)
    monkeypatch.delenv(seq_bucket.SEQ_BUCKET_ENV)
    torch_op._graph_cache.clear()
    seq_bucket._seen.clear()
    small = (33, 35, 37, 39, 41, 43, 45)
    for s in small:
        torch.ops.cudnn.sdpa_fwd(*_qkv(s), SCALE, is_causal=True)
    assert {sq for sq, _ in _fwd_sizes()} == set(small)


@pytest.mark.L0
def test_repeated_epochs_build_no_new_plans():
    """Revisiting the same lengths (epoch 2, 3, ...) reuses the bucket plans: the plan count stays bounded by the ladder."""

    def epoch():
        for s in LENGTHS:
            q, k, v = (t.detach().requires_grad_() for t in _qkv(s))
            o = torch.ops.cudnn.sdpa_fwd(q, k, v, SCALE, is_causal=True, return_lse=True)[0]
            o.backward(torch.randn_like(o))

    epoch()
    plans = set(torch_op._graph_cache)
    for _ in range(3):
        epoch()
    assert set(torch_op._graph_cache) == plans


@pytest.mark.L0
def test_graph_cache_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(torch_op, "_GRAPH_CACHE_MAX", 3)
    for key in "abc":
        torch_op._cached_graph(key, lambda key=key: (key, 0, None))
    torch_op._cached_graph("a", lambda: pytest.fail("a is cached"))  # refresh a: b is now the oldest
    torch_op._cached_graph("d", lambda: ("d", 0, None))
    assert list(torch_op._graph_cache) == ["c", "a", "d"]
