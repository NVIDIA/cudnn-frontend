# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cc 10.7 half backward below (256, 256): admission of the D256-geometry envelope row, its gradients and replay."""

import math

import pytest
import torch

from frost_test_utils import requires_dsl, requires_rubin
from test_sdpa_bwd_d192_sm100 import check_backward_replay_and_rebind
from test_sdpa_bwd_dsl_sm107 import _check, _decline_reason

pytestmark = [pytest.mark.L0, requires_dsl]
_ENGINE = "sdpa_bwd_sm107_d256_envelope"


def _padded_sequence_pitch(shape):
    """BSHD rows one element apart: nonoverlapping, with a sequence pitch that is not a multiple of 8 elements."""
    b, h, s, d = shape
    return [s * (h * d + 1), d, h * d + 1, 1]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("engine,cc,d,dv", [(_ENGINE, (10, 7), 128, 128), ("sdpa_bwd_sm100_d256", (10, 0), 64, 128)])
def test_dense_pitch_is_checked_at_admission(monkeypatch, engine, cc, d, dv):
    """A dense port whose sequence pitch is not 16-byte aligned is declined by the row, before lowering."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    assert _decline_reason(monkeypatch, engine=engine, cc=cc, d=d, d_v=dv, hq=1) is None
    reason = _decline_reason(monkeypatch, engine=engine, cc=cc, d=d, d_v=dv, hq=1, stride_fn={"q": _padded_sequence_pitch})
    assert reason is not None and "16-byte outer pitches" in reason, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "d,dv,served",
    [
        (8, 8, True),
        (64, 64, True),
        (128, 128, True),
        (160, 160, True),
        (192, 192, True),
        (256, 128, True),
        (64, 128, True),
        (248, 256, True),
        (192, 128, False),
        (256, 256, False),
        (264, 264, False),
        (512, 512, False),
    ],
)
@pytest.mark.parametrize("thd", [False, True])
def test_envelope_pair_admission(monkeypatch, d, dv, served, thd):
    """Every pair up to 256 in multiples of 8 except the two that have a body of their own on this line."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    reason = _decline_reason(monkeypatch, engine=_ENGINE, d=d, d_v=dv, thd=thd)
    assert (reason is None) == served, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (12, 0)])
def test_other_architectures_decline(monkeypatch, cc):
    assert _decline_reason(monkeypatch, engine=_ENGINE, cc=cc, d=64, d_v=64) is not None


@pytest.mark.cpu_only_test
def test_decode_declines_before_lowering(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    reason = _decline_reason(monkeypatch, engine=_ENGINE, d=64, d_v=64, sq=1)
    assert reason is not None and "decode" in reason, reason


@pytest.mark.cpu_only_test
def test_dense_bias_is_admitted_and_a_packed_bias_declines(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: None)
    assert _decline_reason(monkeypatch, engine=_ENGINE, d=64, d_v=64, bias=True) is None
    assert _decline_reason(monkeypatch, engine=_ENGINE, d=64, d_v=64, thd=True, bias=True) is not None


@pytest.mark.cpu_only_test
def test_slot_is_offered_behind_the_backend_and_listed_last():
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS
    from cudnn.sdpa.bwd.heuristics import TRAIL_ONLY_ROWS, _lists_last

    slot = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd").slots[_ENGINE]
    assert not slot.opt_in and slot.slot == 38
    assert _ENGINE in TRAIL_ONLY_ROWS
    # Rows native to a pair list ahead of the envelope.
    assert _lists_last(next(s for s in ENGINE_SPECS if s.name == _ENGINE), None)


@requires_rubin
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d,dv", [(8, 8), (64, 64), (96, 96), (160, 160), (192, 192), (256, 128), (64, 128)])
@pytest.mark.parametrize(
    "sq,sk,hk,causal,br,left",
    [(256, 512, 4, False, False, None), (257, 385, 2, True, True, None), (257, 513, 1, True, False, 128)],
    ids=["mha", "gqa-tail-br", "mqa-window"],
)
def test_dense_rebind_and_replay(monkeypatch, dt, d, dv, sq, sk, hk, causal, br, left):
    from cudnn.sdpa.bwd.kernels.sm100.d256_f16_2x2.host_sm100 import SdpaBwdDslSm107D256Envelope

    check_backward_replay_and_rebind(
        monkeypatch, dt, sq, sk, hk, causal, br, left, None, d=d, dv=dv, deterministic=True, api_type=SdpaBwdDslSm107D256Envelope, engine=_ENGINE
    )


@requires_rubin
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("contract", ["zero-scale", "zero-scale-mask-free", "batch-pitch"])
def test_dense_declared_contracts(monkeypatch, dt, contract):
    from cudnn.sdpa.bwd.kernels.sm100.d256_f16_2x2.host_sm100 import SdpaBwdDslSm107D256Envelope

    masked = contract != "zero-scale-mask-free"
    check_backward_replay_and_rebind(
        monkeypatch,
        dt,
        257,
        385,
        2,
        masked,
        masked,
        None,
        None,
        d=96,
        dv=96,
        deterministic=True,
        api_type=SdpaBwdDslSm107D256Envelope,
        engine=_ENGINE,
        scale=0.0 if contract.startswith("zero-scale") else None,
        batch_pitch=contract == "batch-pitch",
    )


def _operator_case(monkeypatch, check, **kwargs):
    """Run ``torch.ops.cudnn.sdpa_bwd`` on a fresh graph cache and require that this row served it."""
    from cudnn.sdpa.fwd import torch_op

    monkeypatch.setattr(torch_op, "_graph_cache", {})
    monkeypatch.setattr(torch_op, "_unsupported", {})
    got = torch.ops.cudnn.sdpa_bwd(**kwargs)
    torch.cuda.synchronize()
    graph, _, _ = next(value for key, value in torch_op._graph_cache.items() if key[0].startswith("sdpa_bwd"))
    assert graph.get_plan_name_at_index(graph._plan_index).split("[")[0] == _ENGINE
    check(got)


@requires_rubin
@pytest.mark.parametrize("layout", ["bshd", "bhsd-contiguous"])
@pytest.mark.parametrize("bias_form", ["none", "per-cell", "per-key", "fully-masked-rows"])
def test_operator_dense_layouts_and_additive_bias(monkeypatch, layout, bias_form):
    b, hq, hkv, sq, sk, d, dt = 2, 4, 2, 257, 384, 96, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(3)

    def draw(s, h):
        x = torch.randn(b, s, h, d, generator=gen).to("cuda", dt).permute(0, 2, 1, 3)
        return x.contiguous() if layout == "bhsd-contiguous" else x

    q, do, k, v = draw(sq, hq), draw(sq, hq), draw(sk, hkv), draw(sk, hkv)
    bias = None
    if bias_form == "per-cell":
        bias = (torch.randn(1, 1, sq, sk, generator=gen) * 0.5).to("cuda", dt)
    elif bias_form == "per-key":
        bias = (torch.randn(b, 1, 1, sk, generator=gen) * 0.5).to("cuda", dt).expand(b, 1, sq, sk)
    elif bias_form == "fully-masked-rows":
        bias = (torch.randn(1, 1, sq, sk, generator=gen) * 0.5).to("cuda", dt)
        bias[:, :, :64] = float("-inf")  # O = 0 and LSE = -inf: no gradient from these rows
    q64, k64, v64 = (t.double().requires_grad_(True) for t in (q, k, v))
    group = hq // hkv
    scores = q64 @ k64.repeat_interleave(group, 1).transpose(-1, -2) / math.sqrt(d)
    if bias is not None:
        scores = scores + bias.double()
    dead = scores.isneginf().all(-1, keepdim=True)
    p = torch.softmax(scores.masked_fill(dead, 0.0), -1).masked_fill(dead, 0.0)
    o64 = p @ v64.repeat_interleave(group, 1)
    want = torch.autograd.grad(o64, (q64, k64, v64), do.double())
    o = torch.empty_like(do).copy_(o64.detach())
    lse = torch.logsumexp(scores.detach(), -1, keepdim=True).float().contiguous()

    def check(got):
        for name, g, w in zip(("dQ", "dK", "dV"), got, want):
            _check(name, g, w, dt)

    _operator_case(monkeypatch, check, grad_out=do, q=q, k=k, v=v, o=o, lse=lse, attn_scale=1 / math.sqrt(d), bias=bias)


@requires_rubin
@pytest.mark.parametrize(
    "d,dv,causal,deterministic",
    [(96, 96, False, False), (160, 160, True, False), (64, 128, True, False), (96, 96, True, True)],
    ids=["d96-mask-free", "d160-causal", "d64x128-causal", "d96-causal-deterministic"],
)
def test_operator_packed_backward(monkeypatch, d, dv, causal, deterministic):
    lens, hq, hkv, dt = [200, 77, 129], 4, 2, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(5)
    total = sum(lens)
    cu = torch.tensor([0, lens[0], lens[0] + lens[1], total], dtype=torch.int32, device="cuda")
    q, do = (torch.randn(total, hq, w, generator=gen).to("cuda", dt) for w in (d, dv))
    k, v = (torch.randn(total, hkv, w, generator=gen).to("cuda", dt) for w in (d, dv))
    q64, k64, v64 = (t.double().requires_grad_(True) for t in (q, k, v))
    outs, lses, start = [], [], 0
    for n in lens:
        qs = q64[start : start + n].transpose(0, 1)
        ks = k64[start : start + n].transpose(0, 1).repeat_interleave(hq // hkv, 0)
        vs = v64[start : start + n].transpose(0, 1).repeat_interleave(hq // hkv, 0)
        scores = qs @ ks.transpose(1, 2) / math.sqrt(d)
        if causal:
            scores = scores.masked_fill(torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
        outs.append((torch.softmax(scores, -1) @ vs).transpose(0, 1))
        lses.append(torch.logsumexp(scores, -1).transpose(0, 1))
        start += n
    o64 = torch.cat(outs)
    want = torch.autograd.grad(o64, (q64, k64, v64), do.double())

    def check(got):
        for name, g, w in zip(("dQ", "dK", "dV"), got, want):
            _check(name, g, w, dt)

    _operator_case(
        monkeypatch, check, grad_out=do, q=q, k=k, v=v, o=o64.detach().to(dt), lse=torch.cat(lses).detach().float().unsqueeze(-1).contiguous(),
        attn_scale=1 / math.sqrt(d), is_causal=causal, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max(lens), max_seqlen_kv=max(lens),
        is_deterministic=deterministic,
    )  # fmt: skip
