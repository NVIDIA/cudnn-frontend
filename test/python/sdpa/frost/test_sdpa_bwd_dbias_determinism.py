# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dBias through the public ``sdpa_backward`` graph on the FROST rows that serve it: the two-subgroup body on cc 10.0 / 10.3 /
10.7 (``sdpa_bwd_sm100_f16_two_subgroup``) and the fused body on cc 12.0 / 12.1 (``sdpa_bwd_sm120_f16_fused``).

Every case checks dQ, dK, dV and dBias against an FP64 reference. The deterministic cases also check raw bytes across
replays, a sequence alone, reordered and duplicated batches and a changed neighbour, then the golden. A broadcast
``(1, H, S_q, S_kv)`` bias reduces dBias over the batch, so its deterministic form is served at B = 1 only.
"""

import math

import pytest
import torch

from frost_test_utils import _SM, requires_dsl

_OWNER = {
    100: "sdpa_bwd_sm100_f16_two_subgroup",
    103: "sdpa_bwd_sm100_f16_two_subgroup",
    107: "sdpa_bwd_sm100_f16_two_subgroup",
    120: "sdpa_bwd_sm120_f16_fused",
    121: "sdpa_bwd_sm120_f16_fused",
}
pytestmark = [
    requires_dsl,
    pytest.mark.skipif(_SM not in _OWNER, reason="requires cc 10.0, 10.3, 10.7, 12.0 or 12.1"),
]

_HQ, _HKV, _S = 4, 2, 257


@pytest.fixture(autouse=True)
def _enable_frost(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")


def _bshd(b, h, s, d, dt, gen):
    """A [B, H, S, D] view over BSHD storage."""
    return torch.randn(b, s, h, d, generator=gen).to("cuda", dt).permute(0, 2, 1, 3)


def _empty_like_bshd(x):
    b, h, s, d = x.shape
    return torch.empty(b, s, h, d, device="cuda", dtype=x.dtype).permute(0, 2, 1, 3)


def _reference64(q, k, v, do, bias, scale, causal):
    """FP64 O, natural-log Stats and (dQ, dK, dV, per-batch dBias) on the storage-rounded operands."""
    g = q.shape[1] // k.shape[1]
    q64, k64, v64, do64 = (x.double() for x in (q, k, v, do))
    kx, vx = (x.repeat_interleave(g, dim=1) for x in (k64, v64))
    s = (q64 @ kx.transpose(-1, -2)) * scale + bias.double()
    if causal:
        s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse.unsqueeze(-1))
    o = p @ vx
    dbias = p * (do64 @ vx.transpose(-1, -2) - (o * do64).sum(-1, keepdim=True))
    dq = scale * dbias @ kx
    b, hkv = k.shape[:2]
    dk = (scale * dbias.transpose(-1, -2) @ q64).view(b, hkv, g, *k.shape[2:]).sum(2)
    dv = (p.transpose(-1, -2) @ do64).view(b, hkv, g, k.shape[2], v.shape[3]).sum(2)
    return o, lse, dq, dk, dv, dbias


def _make(b, d, dt, bias_b, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, do = (_bshd(b, _HQ, _S, d, dt, gen) for _ in range(2))
    k, v = (_bshd(b, _HKV, _S, d, dt, gen) for _ in range(2))
    bias = torch.randn(bias_b, _HQ, _S, _S, generator=gen).to("cuda", dt)
    return dict(q=q, k=k, v=v, do=do, bias=bias)


def _run(t, *, scale, causal, deterministic, dbias_dtype):
    """Build, pin and execute the part's owner on ``t`` (q, k, v, o, do, stats, bias); returns fresh gradient buffers."""
    import cudnn
    from frost_test_utils import select_engine

    io = cudnn.data_type.HALF if t["q"].dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    out = dict(dq=_empty_like_bshd(t["q"]), dk=_empty_like_bshd(t["k"]), dv=_empty_like_bshd(t["v"]))
    out["dbias"] = torch.empty_like(t["bias"], dtype=dbias_dtype)
    for x in out.values():
        x.fill_(float("nan"))
    ports = {n: graph.tensor_like(x, name=n) for n, x in t.items()}
    ports["dbias"] = graph.tensor_like(out["dbias"], name="dBias")
    kw = dict(attn_scale=scale, bias=ports["bias"], dBias=ports["dbias"])
    if causal:
        kw["use_causal_mask"] = True
    if deterministic:
        kw["use_deterministic_algorithm"] = True
    grads = graph.sdpa_backward(name="bwd", q=ports["q"], k=ports["k"], v=ports["v"], o=ports["o"], dO=ports["do"], stats=ports["stats"], **kw)
    for port, name in zip(grads, ("dq", "dk", "dv")):
        port.set_output(True).set_dim(list(out[name].shape)).set_stride(list(out[name].stride()))
        ports[name] = port
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    select_engine(graph, _OWNER[_SM])
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine is not None and graph.selected_engine.name == _OWNER[_SM]
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    graph.execute({ports[n]: x for n, x in {**t, **out}.items()}, workspace)
    torch.cuda.synchronize()
    return out


def _with_forward(inputs, scale, causal):
    """Add O and Stats computed once in FP64, so every batch arrangement slices the same bytes."""
    o, lse, *ref = _reference64(inputs["q"], inputs["k"], inputs["v"], inputs["do"], inputs["bias"], scale, causal)
    t = dict(inputs)
    t["o"] = _empty_like_bshd(inputs["do"]).copy_(o)
    t["stats"] = lse.float().unsqueeze(-1).contiguous()
    return t, ref


def _check(name, got, want, dt):
    assert torch.isfinite(got.float()).all(), f"{name}: non-finite"
    err = (got.double() - want).abs().max().item() / want.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(got.double().flatten(), want.flatten(), dim=0).item()
    assert cos > 0.9995 and err < (2e-2 if dt == torch.float16 else 4e-2), f"{name}: cos {cos:.6f}, max rel err {err:.3e}"


def _check_reference(out, ref, dt, causal, broadcast):
    dq, dk, dv, dbias = ref
    if broadcast:
        dbias = dbias.sum(0, keepdim=True)
    for name, want in (("dq", dq), ("dk", dk), ("dv", dv), ("dbias", dbias)):
        _check(name, out[name], want, dt)
    if causal:
        assert torch.count_nonzero(torch.triu(out["dbias"], diagonal=1)) == 0, "dBias above the causal diagonal"


@pytest.mark.L0
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "d,bias_b,causal,dbias_fp32",
    [(64, 2, True, False), (128, 2, False, True), (128, 1, True, False)],
    ids=["d64-bhss-causal", "d128-bhss-fp32-dbias", "d128-1hss-causal"],
)
def test_dbias_matches_fp64(dt, d, bias_b, causal, dbias_fp32):
    """Non-deterministic mode: a per-batch and a broadcast bias over two batch entries, with a partial tile."""
    scale = 1 / math.sqrt(d)
    t, ref = _with_forward(_make(2, d, dt, bias_b, seed=d + bias_b), scale, causal)
    out = _run(t, scale=scale, causal=causal, deterministic=False, dbias_dtype=torch.float32 if dbias_fp32 else dt)
    _check_reference(out, ref, dt, causal, broadcast=bias_b == 1)


def _slice(t, rows):
    """The batch entries ``rows`` of every operand, in the same storage layout as the full batch."""
    out = {}
    for n, x in t.items():
        picked = x[rows]
        out[n] = _empty_like_bshd(picked).copy_(picked) if n in ("q", "k", "v", "o", "do") else picked.contiguous()
    return out


@pytest.mark.L0
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("d,causal", [(64, True), (128, False)], ids=["d64-causal", "d128"])
def test_dbias_deterministic_replay_batch_and_golden(dt, d, causal):
    """A per-batch bias over three entries: replay, a sequence alone, reordered, duplicated and a changed neighbour keep every
    gradient's bytes; the FP64 reference and the golden check the values."""
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

    scale = 1 / math.sqrt(d)
    inputs = _make(3, d, dt, 3, seed=11 + d)
    t, ref = _with_forward(inputs, scale, causal)

    def run(rows):
        return _run(_slice(t, rows), scale=scale, causal=causal, deterministic=True, dbias_dtype=dt)

    full = assert_replays(lambda: run([0, 1, 2]), repeats=3)
    _check_reference(full, ref, dt, causal, broadcast=False)
    for label, rows in (("alone", [1]), ("reordered", [2, 0, 1]), ("duplicated", [1, 1, 0])):
        got = snapshot(run(rows))
        assert_bitwise(got, {n: x[rows] for n, x in full.items()}, label)

    changed = dict(inputs)
    changed.update({n: x.clone() for n, x in inputs.items()})
    gen = torch.Generator(device="cpu").manual_seed(99)
    for n in ("q", "k", "v", "do", "bias"):
        changed[n][0] = torch.randn(changed[n][0].shape, generator=gen).to("cuda", dt)
    t_changed, _ = _with_forward(changed, scale, causal)
    got = _run(t_changed, scale=scale, causal=causal, deterministic=True, dbias_dtype=dt)
    assert_bitwise({n: x[1:] for n, x in snapshot(got).items()}, {n: x[1:] for n, x in full.items()}, "changed neighbour")

    name = f"sdpa-bwd-dbias-{_OWNER[_SM]}-{str(dt).split('.')[-1]}-d{d}-bhss-{'causal' if causal else 'nomask'}"
    assert_golden(name, t, full)


@pytest.mark.L0
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_dbias_broadcast_deterministic_replay_at_one_batch(dt):
    """A broadcast bias in deterministic mode at B = 1 (the only batch it serves): replay bytes, the reference and the golden."""
    from determinism_utils import assert_golden, assert_replays

    d, scale = 128, 1 / math.sqrt(128)
    t, ref = _with_forward(_make(1, d, dt, 1, seed=31), scale, True)
    full = assert_replays(lambda: _run(t, scale=scale, causal=True, deterministic=True, dbias_dtype=dt), repeats=3)
    _check_reference(full, ref, dt, True, broadcast=True)
    assert_golden(f"sdpa-bwd-dbias-{_OWNER[_SM]}-{str(dt).split('.')[-1]}-d{d}-1hss-b1-causal", t, full)
