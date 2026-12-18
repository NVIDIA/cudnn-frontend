# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A runtime attn_scale on the D256 MXFP8 backward rows.

The graph declares attn_scale as a pass-by-value FP32 (1, 1, 1, 1) tensor, the form TransformerEngine binds. The row serving
D256 on the device runs the case: ``sdpa_bwd_sm100_d256_mxfp8`` on cc 10.0 / 10.3 and ``sdpa_bwd_sm107_mxfp8`` on cc 10.7.
The harness is the SM100 suite's (``test_sdpa_bwd_mxfp8_sm100._run``).
"""

import math

import pytest
import torch

import cudnn
import test_sdpa_bwd_mxfp8_sm100 as mx100
from frost_test_utils import requires_dsl

pytestmark = [requires_dsl]

_D = 256
_SCALES = (_D**-0.5, 2 * _D**-0.5, -(_D**-0.5), 0.0)
_CASE = dict(hq=8, hkv=2, sq=257, skv=256, causal=True, d=_D)


def _require_d256_row():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("the D256 MXFP8 backward rows are SM100 / SM103 / SM107")


def _bits(run):
    return tuple(x.view(torch.int16) for x in run.expected)


def _uniform_case(scale, sf_qk=188, s=128):
    """Q = K = E4M3 1.0 under E8M0 block scale 2^(sf_qk - 127), V = O = 0, dO = 1, Stats = ln(S): non-causal attention at
    attn_scale 0 is uniform, so dQ = dK = 0 and dV = 1 exactly. ``sf_qk`` 188 puts the raw dot at 256 * 2^122 = 2^130, beyond
    FP32. Returns the built graph, its pack and workspace, the (dQ, dK, dV) buffers and the attn_scale tensor."""
    dev, d = "cuda", _D
    g, t, (dq_t, dk_t, dv_t, *_amax) = mx100._build_graph(1, 1, 1, s, s, d, runtime_scale=True)
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = mx100._plan_index(g)
    assert idx is not None, [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
    g.select_plan(idx)
    g.check_support()
    g.build_plans()
    ops = {n: mx100._quantize(torch.ones(1, 1, s, d, device=dev), 1, 1, s, d) for n in ("q", "k", "v", "dO")}
    for n, x in ops.items():
        x["row"].view(torch.uint8).fill_(0 if n == "v" else 0x38)
        x["col"].view(torch.uint8).fill_(0 if n == "v" else 0x38)
        for sf in ("sf_row", "sf_col"):
            x[sf].view(torch.uint8).fill_(sf_qk if n in ("q", "k") else 127)
    zeros = mx100._to_bshd(torch.zeros(1, 1, s, d, device=dev, dtype=torch.bfloat16))
    grads = tuple(mx100._to_bshd(torch.full((1, 1, s, d), float("nan"), device=dev, dtype=torch.bfloat16)) for _ in range(3))
    pack = {
        t["q"]: ops["q"]["row"], t["q_T"]: ops["q"]["col"], t["k"]: ops["k"]["row"], t["k_T"]: ops["k"]["col"], t["v"]: ops["v"]["row"],
        t["o_f16"]: zeros, t["dO_f16"]: mx100._to_bshd(torch.ones(1, 1, s, d, device=dev, dtype=torch.bfloat16)),
        t["dO"]: ops["dO"]["row"], t["dO_T"]: ops["dO"]["col"],
        t["stats"]: torch.full((1, 1, s, 1), math.log(s), device=dev),
        t["sf_q"]: ops["q"]["sf_row"], t["sf_q_T"]: ops["q"]["sf_col"], t["sf_k"]: ops["k"]["sf_row"], t["sf_k_T"]: ops["k"]["sf_col"],
        t["sf_v"]: ops["v"]["sf_row"], t["sf_dO"]: ops["dO"]["sf_row"], t["sf_dO_T"]: ops["dO"]["sf_col"],
        dq_t: grads[0], dk_t: grads[1], dv_t: grads[2],
        t["attn_scale"]: torch.tensor([scale], dtype=torch.float32),
    }  # fmt: skip
    ws = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    return g, pack, ws, grads, t["attn_scale"]


@pytest.mark.L0
@pytest.mark.parametrize("scale", _SCALES, ids=lambda x: f"{x:+.4f}")
def test_runtime_attn_scale_matches_static(scale):
    """The plan reads the scale at execute: it reproduces the MXFP8 reference at any finite value (negative and zero included)
    and is bit-identical to the plan of a graph that declares the same value."""
    _require_d256_row()
    runtime = mx100._run(scale_value=scale, runtime_scale=True, **_CASE)
    if scale == 0.0:  # a static zero is declined by the SM100 row; the runtime plan is checked against the reference (exact zero dQ / dK)
        return
    static = mx100._run(scale_value=scale, **_CASE)
    for got, ref in zip(_bits(runtime), _bits(static)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.L0
def test_runtime_attn_scale_follows_the_value_at_every_execute():
    """One built plan, three values: each execute reads the scale bound at that call. O and Stats stay those of the first
    scale, so the result is the backward at the new scale over fixed inputs, and matches the static plan of that value."""
    _require_d256_row()
    first, *later = _SCALES[:3]
    run = mx100._run(scale_value=first, runtime_scale=True, **_CASE)
    scale_t = run.refs["attn_scale"]
    outs = [run.pack[run.refs[name]] for name in ("dq", "dk", "dv")]
    for scale in later:
        run.pack[scale_t] = torch.tensor([scale], dtype=torch.float32)
        for out in outs:
            out.fill_(float("nan"))
        run.graph.execute(run.pack, run.workspace)
        torch.cuda.synchronize()
        static = mx100._run(scale_value=scale, stats_scale=first, **_CASE)
        for name, out, ref in zip(("dQ", "dK", "dV"), outs, _bits(static)):
            assert not torch.isnan(out).any(), f"scale {scale}: {name} has NaN"
            torch.testing.assert_close(out.view(torch.int16), ref, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("sf_qk", [127, 188], ids=["unit_scores", "overflowed_scores"])
def test_runtime_zero_scale_is_uniform_attention(sf_qk):
    """At attn_scale 0 the scores do not enter P, even when the block-scaled Q.K overflows FP32: dQ = dK = 0, dV = 1."""
    _require_d256_row()
    g, pack, ws, (dq, dk, dv), _ = _uniform_case(0.0, sf_qk=sf_qk)
    g.execute(pack, ws)
    torch.cuda.synchronize()
    for name, got, want in (("dQ", dq, 0.0), ("dK", dk, 0.0), ("dV", dv, 1.0)):
        torch.testing.assert_close(got.float(), torch.full_like(got.float(), want), rtol=0, atol=0, msg=name)


@pytest.mark.L0
@pytest.mark.parametrize("scale", [3e38, -3e38], ids=["pos", "neg"])
def test_attn_scale_beyond_the_exponent_range_is_refused(scale):
    """|attn_scale| * log2(e) must stay finite in FP32: a larger runtime value is refused at execute, a static one is not served."""
    _require_d256_row()
    g, pack, ws, _, scale_t = _uniform_case(1.0, sf_qk=127)
    pack[scale_t] = torch.tensor([scale], dtype=torch.float32)
    with pytest.raises(Exception, match=r"log2\(e\)"):
        g.execute(pack, ws)
    try:
        static, *_ = mx100._build_graph(1, 1, 1, 128, 128, _D, scale=scale)
        static.create_execution_plans([cudnn.heur_mode.A])
    except cudnn.cudnnGraphNotSupportedError:
        return
    assert mx100._plan_index(static) is None


@pytest.mark.L1
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
@pytest.mark.parametrize("hkv", [8, 4, 2, 1], ids=lambda h: f"hq8_hkv{h}")
@pytest.mark.parametrize("scale", _SCALES[:3], ids=lambda x: f"{x:+.4f}")
def test_runtime_attn_scale_matrix(scale, hkv, causal):
    """MHA and GQA 2 / 4 / 8 over ragged tiles: the runtime plan matches the reference, replays bitwise (eager and CUDA graph,
    over NaN and finite stale outputs), and is bit-identical to the static plan of the same value."""
    _require_d256_row()
    case = dict(b=2, hq=8, hkv=hkv, sq=257, skv=320, causal=causal, d=_D, repeat_outputs=4)
    stream = torch.cuda.Stream()  # CUDA graph capture needs a non-default stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runtime = mx100._run(scale_value=scale, runtime_scale=True, **case)
        static = mx100._run(scale_value=scale, **case)
    stream.synchronize()
    for got, ref in zip(_bits(runtime), _bits(static)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("scale", _SCALES, ids=lambda x: f"{x:+.4f}")
def test_runtime_attn_scale_thd_matches_static_on_rubin(scale):
    """The packed (THD) graph on cc 10.7 reads the runtime scale too, at any sign: it matches the reference and is bit-identical
    to the static graph of the same value."""
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("THD MXFP8 backward is served on cc 10.7 only")
    import test_sdpa_bwd_thd_mxfp8_sm107 as thd

    lens = ((300, 128, 200), (300, 128, 200))
    static = thd._run_mx_graph(*lens, h=4, hkv=2, use_causal_mask=True, scale=scale)
    runtime = thd._run_mx_graph(*lens, h=4, hkv=2, use_causal_mask=True, scale=scale, runtime_scale=True)
    for name, a, b in zip(("dQ", "dK", "dV"), runtime.outs[0], static.outs[0]):
        torch.testing.assert_close(a.view(torch.int16), b.view(torch.int16), rtol=0, atol=0, msg=name)


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128)], ids=["d128", "d192"])
def test_runtime_attn_scale_on_the_kernel_pair_is_positive_only(d, dv):
    """The pair heads compile a finite positive scale: a positive runtime value is bit-identical to the plan of a graph that
    declares it, and a value <= 0 is refused at execute, naming attn_scale."""
    _require_d256_row()
    case = dict(hq=8, hkv=2, sq=257, skv=256, causal=True, d=d, dv=dv)
    scale = 0.125  # FP32-exact: the static graph and the runtime tensor carry the same value
    runtime = mx100._run(scale_value=scale, runtime_scale=True, **case)
    static = mx100._run(scale_value=scale, **case)
    for got, ref in zip(_bits(runtime), _bits(static)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    for bad in (-scale, 0.0):
        with pytest.raises(ValueError, match="attn_scale"):
            mx100._run(scale_value=bad, runtime_scale=True, **case)
