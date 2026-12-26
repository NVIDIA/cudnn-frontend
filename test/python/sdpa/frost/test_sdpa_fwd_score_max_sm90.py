# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-query score maxima for Hopper MLA prefill, including closed-backend parity."""

import math

import cudnn
import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires SM90")]
ENGINE = 20540


def _plan(q, k, v, *, backend=False, stats=False, causal=False, scale, sink=None, lengths=None, pack_gqa=False, bias=None, engine_id=ENGINE):
    b, h, sq, _ = q.shape
    dtype = cudnn.data_type.BFLOAT16 if q.dtype == torch.bfloat16 else cudnn.data_type.HALF
    fp32 = cudnn.data_type.FLOAT
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=fp32, compute_data_type=fp32)
    tq, tk, tv = [g.tensor_like(t) for t in (q, k, v)]
    maximum = torch.empty((b, sq, h, 1), device=q.device, dtype=torch.float32).transpose(1, 2)
    tm = g.tensor_like(maximum).set_output(True)
    pack = {tq: q, tk: k, tv: v, tm: maximum}
    kw = {}
    if backend:
        # The composite softmax supports max and sum together without Stats even on older BE versions.
        denominator = torch.empty_like(maximum)
        ts = g.tensor_like(denominator).set_output(True)
        kw["score_sum_exp"] = ts
        pack[ts] = denominator
    if bias is not None:
        tbias = g.tensor_like(bias)
        kw["bias"] = tbias
        pack[tbias] = bias
    if sink is not None:
        tsink = g.tensor_like(sink)
        kw["sink_token"] = tsink
        pack[tsink] = sink
    if lengths is not None:
        tq_len, tkv_len = [g.tensor_like(t) for t in lengths]
        kw.update(use_padding_mask=True, seq_len_q=tq_len, seq_len_kv=tkv_len)
        pack[tq_len], pack[tkv_len] = lengths
    to, tlse = g.sdpa(q=tq, k=tk, v=tv, generate_stats=stats, score_max=tm, attn_scale=scale, use_causal_mask=causal, **kw)
    o = torch.empty((b, sq, h, v.size(-1)), device=q.device, dtype=q.dtype).transpose(1, 2)
    to.set_output(True).set_dim(o.shape).set_stride(o.stride())
    pack[to] = o
    outputs = {"O": o, "score_max": maximum}
    if stats:
        lse = torch.empty_like(maximum)
        tlse.set_output(True).set_dim(lse.shape).set_stride(lse.stride()).set_data_type(fp32)
        pack[tlse] = outputs["Stats"] = lse
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    if backend:
        indices = [i for i, plan in enumerate(g.plans) if plan.cpp_index is not None]
    elif engine_id == 20541:
        g.create_execution_plan(engine_id, {cudnn.knob_type.TILE_M: 128, cudnn.knob_type.TILE_N: 64})
        indices = [len(g.plans) - 1]
    else:
        indices = [i for i, plan in enumerate(g.plans) if plan.engine_id == engine_id]
    assert indices, f"missing {'backend' if backend else engine_id} plan: {g.plans}"
    if pack_gqa:
        engine, knobs = g.get_engine_and_knobs_at_index(indices[0])
        g.create_execution_plan(engine, {**knobs, cudnn.knob_type.PACK_GQA: 1})
        g.select_plan(len(g.plans) - 1)
    else:
        g.select_plan(indices[0])
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(1, g.get_workspace_size()), device=q.device, dtype=torch.uint8)

    def run(*, score_max=None):
        g.execute(pack if score_max is None else {**pack, tm: score_max}, ws)

    return run, outputs


def _inputs(dtype, *, sq=128, sk=192, d_qk=192, d_v=128):
    gen = torch.Generator(device="cuda").manual_seed(847)
    return tuple(torch.randn(2, s, 4, d, dtype=dtype, device="cuda", generator=gen).transpose(1, 2) for s, d in ((sq, d_qk), (sk, d_qk), (sk, d_v)))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_mla_score_max_matches_backend(dtype, causal):
    q, k, v = _inputs(dtype)
    scale = 1 / math.sqrt(192)
    run, out = _plan(q, k, v, causal=causal, scale=scale)
    run()
    scores = (q.double() @ k.double().transpose(-1, -2)) * scale
    if causal:
        scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    ref = scores.amax(-1, keepdim=True).float()
    torch.testing.assert_close(out["score_max"], ref, rtol=1e-5, atol=1e-4)
    if cudnn.backend_version() < 91801:
        pytest.skip("MLA score-output reference qualified on cuDNN 9.18.1+")
    run_be, be = _plan(q, k, v, backend=True, causal=causal, scale=scale)
    run_be()
    torch.testing.assert_close(out["score_max"], be["score_max"], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(out["O"], be["O"], rtol=2e-2, atol=8e-3)
    delta = (out["score_max"] - be["score_max"]).abs()
    print(f"{dtype} causal={causal} score_max vs BE: max_abs={delta.max().item():.8g} mean_abs={delta.mean().item():.8g}")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale,causal", [(0.0, True), (-0.125, False), (0.125, True)])
def test_row_split_mla_matches_three_wg_bitwise(dtype, scale, causal):
    q, k, v = _inputs(dtype, sq=193, sk=257)
    # Exercise both warpgroup halves, a partial query tile and one key beyond a four-tile KV walk.
    options = dict(scale=scale, causal=causal, stats=True)
    reference, expected = _plan(q, k, v, **options)
    reference()
    run, outputs = _plan(q, k, v, engine_id=20541, **options)
    run()
    assert_bitwise(outputs, snapshot(expected), "row-split MLA")
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture):
            run()
        k.neg_()
        reference()
        for tensor in outputs.values():
            tensor.fill_(float("nan"))
        capture.replay()
        assert_bitwise(outputs, snapshot(expected), "row-split MLA replay after K update")
    finally:
        capture.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_row_split_score_max_rebinds_strides_and_address(dtype):
    q, k, v = _inputs(dtype, sq=129, sk=191)
    run, out = _plan(q, k, v, scale=0.125, engine_id=20541, stats=True)
    run()
    expected = out["score_max"].clone()
    out["score_max"].fill_(float("nan"))
    for _ in range(2):
        storage = torch.full((*q.shape[:3], 2), -1234.0, device=q.device)
        rebound = storage[..., 1:]
        run(score_max=rebound)
        assert_bitwise({"max": rebound}, {"max": expected}, "fresh strided score_max")
        assert (storage[..., 0] == -1234.0).all()
    b, h, sq = q.shape[:3]
    # A contiguous capacity buffer uses the graph's declared BSH layout.
    extra = torch.full((b + 1, sq, h), -1234.0, device=q.device)
    run(score_max=extra)
    assert_bitwise({"max": extra[:b].transpose(1, 2)}, {"max": expected[..., 0]}, "larger score_max capacity")
    assert (extra[b:] == -1234.0).all()
    with pytest.raises((ValueError, RuntimeError), match="score_max"):
        run(score_max=rebound[:, :, :-1])
    assert out["score_max"].isnan().all()
    with pytest.raises((ValueError, RuntimeError), match="alias"):
        run(score_max=rebound[:, :1].expand_as(rebound))


@pytest.mark.parametrize("width", [64, 128])
def test_exact_head_width_uses_three_wg_score_store(width):
    q, k, v = (t[..., :width].contiguous() for t in _inputs(torch.float16, sq=65, sk=129))
    run, out = _plan(q, k, v, scale=0.125)
    run()
    ref = (q.double() @ k.double().transpose(-1, -2)).amax(-1, keepdim=True) * 0.125
    torch.testing.assert_close(out["score_max"], ref.float(), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(("packed", "d_qk", "d_v"), [(False, 192, 128), (True, 192, 128), (False, 64, 64)], ids=["mla_bias", "mla_packed_gqa", "d64_bias"])
def test_score_max_composition(packed, d_qk, d_v):
    q, k, v = _inputs(torch.float16, sq=67, sk=128, d_qk=d_qk, d_v=d_v)
    scale = -0.125
    bias = None
    if packed:
        k, v = k[:, ::2], v[:, ::2]
    else:
        bias = torch.linspace(-2, 3, k.size(2), device=q.device).expand(1, 1, q.size(2), -1).contiguous()
    run, out = _plan(q, k, v, stats=True, causal=True, scale=scale, pack_gqa=packed, bias=bias)
    run()
    groups = q.size(1) // k.size(1)
    scores = (q.double() @ k.double().repeat_interleave(groups, dim=1).transpose(-1, -2)) * scale
    if bias is not None:
        scores += bias
    scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    torch.testing.assert_close(out["score_max"], scores.amax(-1, keepdim=True).float(), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(out["Stats"], scores.logsumexp(-1, keepdim=True).float(), rtol=1e-5, atol=1e-4)
    ref_o = scores.softmax(-1) @ v.double().repeat_interleave(groups, dim=1)
    torch.testing.assert_close(out["O"], ref_o.to(q.dtype), rtol=2e-2, atol=8e-3)


@pytest.mark.parametrize("scale", [0.0, -0.125])
@pytest.mark.skipif(cudnn.backend_version() < 91300, reason="graph validation with sinks requires cuDNN 9.13+")
def test_mla_score_max_replay(scale, monkeypatch):
    import cutlass.cute as cute

    q, k, v = _inputs(torch.bfloat16, sq=67, sk=129)
    lengths = tuple(torch.tensor(x, dtype=torch.int32, device="cuda").reshape(2, 1, 1, 1) for x in ([64, 67], [0, 123]))
    sink = torch.tensor([-2.0, -1.0, 0.0, 1.0], device="cuda").reshape(1, 4, 1, 1)
    run, out = _plan(q, k, v, stats=True, scale=scale, sink=sink, lengths=lengths)
    run()

    def forbidden(*args, **kwargs):
        pytest.fail("prepared execution recompiled the score-max kernel")

    monkeypatch.setattr(cute, "compile", forbidden)
    first = snapshot(out, allowed_inf={"score_max": -torch.inf, "Stats": -torch.inf})
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture):
            run()
        for t in out.values():
            t.fill_(float("nan"))
        capture.replay()
        assert_bitwise(out, first, "score_max fixed-input replay")
        k.neg_()
        capture.replay()
        scores = (q.double() @ k.double().transpose(-1, -2)) * scale
        scores[0] = -torch.inf
        scores[1, :, :, 123:] = -torch.inf
        ref = torch.maximum(scores.amax(-1, keepdim=True), sink)
        ref[0, :, 64:] = -torch.inf
        torch.testing.assert_close(out["score_max"], ref.float(), atol=1e-4, rtol=1e-5)
    finally:
        capture.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mla_score_max_batch_invariance(dtype):
    inputs = _inputs(dtype, sq=65, sk=129)

    def evaluate(operands):
        run, out = _plan(*operands, scale=0.125)
        run()
        return snapshot(out)

    batch = evaluate(inputs)
    solo = evaluate(tuple(t[1:] for t in inputs))
    assert_bitwise(solo, {name: value[1:] for name, value in batch.items()}, "sequence alone")
    order = [1, 0, 1]
    mixed = evaluate(tuple(t[order] for t in inputs))
    assert_bitwise(mixed, {name: value[order] for name, value in batch.items()}, "reordered and duplicated")


def test_standalone_score_max_declines_fp8_kv():
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    q, k, v = _inputs(torch.float16, d_qk=128)
    k, v = (torch.empty_like(t, dtype=torch.float8_e4m3fn) for t in (k, v))
    maximum = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    plan = SdpaFwdDslSm90(q, k, v, torch.empty_like(q), sample_score_max=maximum, scale_softmax=0.125)
    with pytest.raises(NotImplementedError, match="score outputs"):
        plan.check_support()


def test_standalone_score_max_rebinds_scale_and_storage(monkeypatch):
    import cutlass.cute as cute
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    q, k, v = _inputs(torch.float16)
    o = torch.empty_like(v[:, :, : q.size(2)])
    maximum = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    plan = SdpaFwdDslSm90(q, k, v, o, sample_score_max=maximum, scale_softmax=0.125)
    plan.check_support()
    plan.compile()
    monkeypatch.setattr(cute, "compile", lambda *a, **kw: pytest.fail("runtime scale or output pointer triggered a compile"))
    ref = (q.double() @ k.double().transpose(-1, -2)).amax(-1).float()
    with pytest.raises(ValueError, match="score_max_tensor is required"):
        plan.execute(q, k, v, o)
    for scale in (0.125, 0.25):
        storage = torch.full((*maximum.shape, 2), -1234.0, device=q.device)
        out_max = storage[..., 1:2]
        plan.execute(q, k, v, o, scale_softmax=scale, score_max_tensor=out_max)
        torch.testing.assert_close(out_max[..., 0], ref * scale, rtol=1e-5, atol=1e-4)
        assert (storage[..., 0] == -1234.0).all()
    b, h, sq = maximum.shape
    extra = torch.full((b + 1, h, sq + 2), -1234.0, device=q.device)
    plan.execute(q, k, v, o, scale_softmax=0.125, score_max_tensor=extra)
    torch.testing.assert_close(extra[:b, :, :sq], ref * 0.125, rtol=1e-5, atol=1e-4)
    assert (extra[b:] == -1234.0).all() and (extra[:, :, sq:] == -1234.0).all()
    with pytest.raises(ValueError, match="score_max_tensor"):
        plan.execute(q, k, v, o, score_max_tensor=maximum.flatten())
    with pytest.raises(ValueError, match="alias"):
        plan.execute(q, k, v, o, score_max_tensor=maximum[:, :1].expand_as(maximum))
