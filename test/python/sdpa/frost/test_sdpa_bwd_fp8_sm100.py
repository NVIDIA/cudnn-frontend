# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""``sdpa_bwd_sm100_d128_fp8``: dense D64 / D128 per-tensor FP8 backward on SM100 / SM103 / SM107."""

import functools
import math

import cudnn
import pytest
import torch

import d512_fp8_bwd_checks
import test_sdpa_bwd_fp8_sm107 as _rubin
from frost_test_utils import requires_bwd_engine_row, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl]

_ENGINE = "sdpa_bwd_sm100_d128_fp8"
_D = 128
_SM100_CC = (10, 0)
_SM103_CC = (10, 3)
_GRAD_DTYPES = [torch.float8_e4m3fn, torch.bfloat16]
_SM107_CC = (10, 7)
requires_pair = requires_bwd_engine_row("sdpa_bwd_sm100_d128_fp8_pair")
requires_accumulation = requires_bwd_engine_row("sdpa_bwd_sm100_d128_fp8_accumulation")


@pytest.fixture
def sm100_row(monkeypatch):
    """Point the Rubin fp8 suite's helpers at this row's D128 body, which the row delegates to the pair engine."""
    monkeypatch.setattr(_rubin, "_ENGINE", "sdpa_bwd_sm100_d128_fp8_pair")
    monkeypatch.setattr(_rubin, "_D", _D)
    return _rubin


@pytest.fixture
def sm100_row_d64(monkeypatch):
    """The same row at head dimension 64, which it delegates to the accumulation engine."""
    monkeypatch.setattr(_rubin, "_ENGINE", "sdpa_bwd_sm100_d128_fp8_accumulation")
    monkeypatch.setattr(_rubin, "_D", 64)
    return _rubin


def _spec():
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    spec = next((s for s in ENGINE_SPECS if s.name == _ENGINE), None)
    assert spec is not None
    return spec


def _mismatch(monkeypatch, cc=_SM100_CC, row=False, **kw):
    """The row's verdict for the graph's own body: the explicit engine its declaration selects (``row=True``: the row)."""
    from cudnn.sdpa.bwd import engines
    from cudnn.sdpa.bwd.kernels.sm100 import quantized_contract

    monkeypatch.setattr(_rubin, "_D", _D)
    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.1")))
    monkeypatch.setattr(engines, "cutedsl_too_old", lambda v: False)
    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda cc: None)
    g = _rubin._build_graph(**{"d": _D, **kw})
    facts = g._facts_for(engines.ga.analyze)
    facts = facts.__class__(**{**facts.__dict__, "device_cc": cc}) if hasattr(facts, "__dict__") else facts
    if row:
        return engines.mismatch(_spec().capabilities, facts)
    owner = engines.legal_implementations(_spec().capabilities, facts)[0]
    return engines.mismatch(next(s for s in engines.ENGINE_SPECS if s.name == owner).capabilities, facts)


@pytest.mark.cpu_only_test
def test_engine_is_registered():
    c = _spec().capabilities
    assert c.is_fp8 and not c.is_mxfp8
    assert c.d == frozenset({64, 128}) and not c.d_envelope and not c.dqk_ge_dv
    assert c.dtypes == frozenset({cudnn.data_type.FP8_E4M3})
    assert c.out_dtypes == frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16})
    assert c.amax_dgrad and c.causal and c.gqa and c.swa and c.deterministic and not c.bottom_right and c.thd and c.thd_ragged_offsets
    assert (c.sm_lo, c.sm_hi) == (100, 107)
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    specs = {spec.name: spec.capabilities for spec in ENGINE_SPECS}
    assert specs["sdpa_bwd_sm100_d128_fp8_pair"].deterministic and not specs["sdpa_bwd_sm100_d128_fp8_accumulation"].deterministic


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [_SM100_CC, _SM103_CC], ids=["sm100", "sm103"])
def test_row_admits_dense_d128_e4m3(monkeypatch, cc):
    assert _mismatch(monkeypatch, cc=cc) is None
    assert _mismatch(monkeypatch, cc=cc, row=True) == "this graph is owned by the explicit implementation engine sdpa_bwd_sm100_d128_fp8_pair"
    assert _mismatch(monkeypatch, cc=cc, d=64, row=True) == "this graph is owned by the explicit implementation engine sdpa_bwd_sm100_d128_fp8_accumulation"
    assert _mismatch(monkeypatch, cc=cc, d=64) is None
    assert _mismatch(monkeypatch, cc=cc, d=64, left_bound=127) is None
    assert _mismatch(monkeypatch, cc=cc, causal=False) is None
    assert _mismatch(monkeypatch, cc=cc, grad_dtypes=(cudnn.data_type.BFLOAT16,) * 3) is None
    assert _mismatch(monkeypatch, cc=cc, d=64, hkv=1, grad_dtypes=(cudnn.data_type.BFLOAT16,) * 3) is None
    assert _mismatch(monkeypatch, cc=cc, grad_dtypes=(cudnn.data_type.HALF,) * 3) is None
    assert _mismatch(monkeypatch, cc=cc, request_amax=()) is None


@pytest.mark.cpu_only_test
def test_cc107_admits_both_bodies(monkeypatch):
    assert _mismatch(monkeypatch, cc=_SM107_CC) is None
    assert _mismatch(monkeypatch, cc=_SM107_CC, hkv=1, grad_dtypes=(cudnn.data_type.BFLOAT16,) * 3) is None
    assert _mismatch(monkeypatch, cc=_SM107_CC, d=64) is None
    assert _mismatch(monkeypatch, cc=_SM107_CC, d=64, left_bound=127) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [_SM100_CC, _SM103_CC, _SM107_CC], ids=["sm100", "sm103", "sm107"])
def test_deterministic_request_takes_the_pair(monkeypatch, cc):
    from cudnn.sdpa import graph_analyzer
    from cudnn.sdpa.bwd.kernels.sm100 import quantized_contract

    for kw in (
        dict(),
        dict(hkv=1),
        dict(causal=False, grad_dtypes=(cudnn.data_type.BFLOAT16,) * 3),
        dict(d=64),
        dict(d=64, hkv=2, left_bound=127),
        dict(d=64, hkv=1, grad_dtypes=(cudnn.data_type.HALF,) * 3),
        dict(d=64, s=255, skv=128, left_bound=128),
    ):
        assert _mismatch(monkeypatch, cc=cc, deterministic=True, **kw) is None, kw
    for kw in (dict(d=_D), dict(d=64), dict(d=64, left_bound=127)):
        facts = _rubin._build_graph(deterministic=True, **kw)._facts_for(graph_analyzer.analyze)
        assert quantized_contract.select_d128_fp8(facts) == quantized_contract.D128_FP8_PAIR, kw


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "kw,needle",
    [
        (dict(d=256), "serves D in [64, 128]"),
        (dict(cc=(11, 0)), "requires SM100"),
        (dict(cc=(12, 0)), "requires SM100"),
        (dict(hkv=3), "GQA"),
        (dict(left_bound=64), "sliding window at d64 only"),
        (dict(deterministic=True, d=64, s=256, skv=128, left_bound=128), "every query row keeps a key"),
        (dict(bottom_right=True), "bottom-right"),
        (dict(d=64, hkv=1, grad_dtypes=(cudnn.data_type.HALF,) * 3, s=256, skv=128, left_bound=64), "FP16 gradients"),
    ],
    ids=["d256", "sm110", "sm120", "gqa", "window", "deterministic-window-empty-query-tile", "bottom-right", "fp16-grouped-d64"],
)
def test_row_declines(monkeypatch, kw, needle):
    reason = _mismatch(monkeypatch, **kw)
    assert reason is not None and needle.lower() in reason.lower(), reason


@pytest.mark.parametrize("cc", [_SM100_CC, _SM103_CC, _SM107_CC], ids=["sm100", "sm103", "sm107"])
@pytest.mark.parametrize(
    "kw,legal",
    [
        (dict(d=64), ("accumulation", "pair")),
        (dict(d=64, hkv=2, left_bound=127), ("accumulation", "pair")),
        (dict(d=64, hkv=1, grad_dtypes=(cudnn.data_type.HALF,) * 3), ("pair",)),
        (dict(d=64, s=256, skv=128, left_bound=128), ("accumulation",)),
    ],
    ids=["d64", "d64-gqa-window", "d64-mqa-fp16", "window-empty-query-tile"],
)
def test_unspecified_request_keeps_the_pair(monkeypatch, cc, kw, legal):
    """Determinism unspecified is no constraint: the pair stays a candidate wherever it serves the deterministic request,
    behind the accumulation default, and alone where the accumulation body cannot take the graph."""
    from cudnn.sdpa.bwd import engines

    monkeypatch.setattr(_rubin, "_D", _D)
    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.1")))
    monkeypatch.setattr(engines, "cutedsl_too_old", lambda v: False)
    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda cc: None)
    facts = _rubin._build_graph(**{"d": _D, **kw})._facts_for(engines.ga.analyze)
    facts = facts.__class__(**{**facts.__dict__, "device_cc": cc})
    owners = tuple(f"sdpa_bwd_sm100_d128_fp8_{body}" for body in legal)
    assert engines.legal_implementations(_spec().capabilities, facts) == owners
    specs = {spec.name: spec for spec in engines.ENGINE_SPECS}
    for owner in ("sdpa_bwd_sm100_d128_fp8_accumulation", "sdpa_bwd_sm100_d128_fp8_pair"):
        assert (engines.mismatch(specs[owner].capabilities, facts) is None) == (owner in owners), owner


@requires_pair
@pytest.mark.parametrize("grad_dtype", _GRAD_DTYPES, ids=["e4m3", "bf16"])
def test_dense(sm100_row, grad_dtype):
    sm100_row._run_fp8(b=1, hq=2, sq=512, skv=512, causal=False, grad_dtype=grad_dtype).check()


@requires_pair
@pytest.mark.parametrize("grad_dtype", _GRAD_DTYPES, ids=["e4m3", "bf16"])
def test_causal(sm100_row, grad_dtype):
    sm100_row._run_fp8(b=2, hq=3, sq=768, skv=768, causal=True, grad_dtype=grad_dtype).check()


@requires_pair
@pytest.mark.parametrize("sq,skv", [(768, 1280), (500, 500), (257, 129), (129, 1), (1, 300)], ids=["rect", "500", "257x129", "129x1", "1x300"])
def test_non_tile_multiple_seqlens(sm100_row, sq, skv):
    sm100_row._run_fp8(b=1, hq=2, sq=sq, skv=skv, causal=False).check()
    sm100_row._run_fp8(b=1, hq=2, sq=sq, skv=skv, causal=True).check()


@requires_pair
@pytest.mark.parametrize("request_amax", [(), ("amax_dP",), ("amax_dQ", "amax_dV")], ids=["none", "dP", "dQ-dV"])
def test_amax_subsets(sm100_row, request_amax):
    sm100_row._run_fp8(b=1, hq=2, sq=512, skv=640, causal=True, request_amax=request_amax).check()


@requires_pair
def test_repeated_launches_are_bitwise(sm100_row):
    run = sm100_row._run_fp8(b=1, hq=4, sq=1024, skv=1024, causal=True, runs=3, poison=float("nan")).check()
    for later in run.outs[1:]:
        for name in ("dQ", "dK", "dV"):
            assert torch.equal(run.outs[0][name].view(torch.int8), later[name].view(torch.int8)), name
    for later in run.amax[1:]:
        for name, value in run.amax[0].items():
            assert torch.equal(value, later[name]), name


@requires_pair
@pytest.mark.parametrize("grad_dtype", _GRAD_DTYPES, ids=["e4m3", "bf16"])
@pytest.mark.parametrize("hq,hkv,causal", [(4, 2, False), (4, 2, True), (8, 1, True), (16, 2, False)], ids=["r2-dense", "r2-causal", "r8-mqa", "r8-dense"])
def test_gqa(sm100_row, hq, hkv, causal, grad_dtype):
    sm100_row._run_fp8(b=2, hq=hq, hkv=hkv, sq=640, skv=512, causal=causal, grad_dtype=grad_dtype).check()


@requires_pair
def test_gqa_repeated_launches_are_bitwise(sm100_row):
    run = sm100_row._run_fp8(b=1, hq=8, hkv=2, sq=1024, skv=1024, causal=True, runs=2, poison=float("nan")).check()
    for name in ("dQ", "dK", "dV"):
        assert torch.equal(run.outs[0][name].view(torch.int8), run.outs[1][name].view(torch.int8)), name
    for name, value in run.amax[0].items():
        assert torch.equal(value, run.amax[1][name]), name


@requires_pair
def test_negative_scale_declined_at_check():
    from cudnn.sdpa.bwd.api_dsl_sm100_d128_fp8 import SdpaBwdDslSm100D128Fp8

    b, h, s = 1, 2, 256

    def bshd(width, dtype):
        return torch.empty(b, s, h, width, dtype=dtype, device="cuda").permute(0, 2, 1, 3)

    stats = torch.empty(b, h, s, 1, dtype=torch.float32, device="cuda")
    samples = {n: bshd(_D, torch.float8_e4m3fn) for n in ("q", "k", "v", "o", "do")}
    samples.update(stats=stats, **{n: bshd(_D, torch.bfloat16) for n in ("dq", "dk", "dv")})

    def api(scale):
        return SdpaBwdDslSm100D128Fp8(**{"sample_" + n: t for n, t in samples.items()}, is_causal=True, scale_softmax=scale)

    assert api(0.1).check_support()
    with pytest.raises(NotImplementedError, match="finite and positive"):
        api(-0.1).check_support()


@requires_accumulation
@pytest.mark.parametrize("scale", [0.0, -0.125], ids=["zero", "negative"])
def test_execute_time_non_positive_scale_is_refused(scale):
    """A plan compiled at a positive scale refuses a zero or negative scale at execute instead of writing non-finite
    gradients: this body serves positive scales only."""
    from cudnn.sdpa.bwd.api_dsl_sm100_d128_fp8 import SdpaBwdDslSm100D128Fp8
    from cudnn.sdpa.bwd.kernels.sm100.prepared_d128_accum_fp8_host import FP8_SCALARS

    b, h, s, d = 1, 2, 256, 64

    def bshd(dtype):
        return torch.randn(b, s, h, d, device="cuda").to(dtype).permute(0, 2, 1, 3)

    t = {n: bshd(torch.float8_e4m3fn) for n in ("q", "k", "v", "o", "do")}
    t.update(stats=torch.zeros(b, h, s, 1, dtype=torch.float32, device="cuda"), **{n: bshd(torch.bfloat16) for n in ("dq", "dk", "dv")})
    api = SdpaBwdDslSm100D128Fp8(**{"sample_" + n: x for n, x in t.items()}, is_causal=True, scale_softmax=0.125)
    assert api.check_support()
    api.compile()
    workspace = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    scalars = {n: torch.ones(1, dtype=torch.float32, device="cuda") for n in FP8_SCALARS}
    for n in ("dq", "dk", "dv"):
        t[n].fill_(0.0)
    with pytest.raises(ValueError, match="positive"):
        api.execute(*(t[n] for n in ("q", "k", "v", "o", "do", "stats", "dq", "dk", "dv")), scale_softmax=scale, workspace=workspace, **scalars)
    torch.cuda.synchronize()
    for n in ("dq", "dk", "dv"):
        assert torch.isfinite(t[n].float()).all(), n


@requires_pair
def test_explicit_attn_scale(sm100_row):
    sm100_row._run_fp8(b=1, hq=2, sq=384, skv=512, causal=True, attn_scale=0.5 / math.sqrt(_D)).check()


@requires_accumulation
@pytest.mark.parametrize("grad_dtype", _GRAD_DTYPES, ids=["e4m3", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
def test_d64(sm100_row_d64, grad_dtype, causal):
    sm100_row_d64._run_fp8(b=2, hq=3, sq=640, skv=512, causal=causal, grad_dtype=grad_dtype).check()


@requires_accumulation
@pytest.mark.parametrize("sq,skv", [(500, 500), (257, 129), (129, 1)], ids=["500", "257x129", "129x1"])
def test_d64_non_tile_multiple_seqlens(sm100_row_d64, sq, skv):
    sm100_row_d64._run_fp8(b=1, hq=2, sq=sq, skv=skv, causal=False).check()
    sm100_row_d64._run_fp8(b=1, hq=2, sq=sq, skv=skv, causal=True).check()


@requires_accumulation
def test_d64_gqa_amax_bitwise(sm100_row_d64):
    run = sm100_row_d64._run_fp8(b=1, hq=8, hkv=2, sq=1024, skv=1024, causal=True, runs=2, poison=float("nan")).check()
    for name in ("dQ", "dK", "dV"):
        assert torch.equal(run.outs[0][name].view(torch.int8), run.outs[1][name].view(torch.int8)), name
    for name, value in run.amax[0].items():
        assert torch.equal(value, run.amax[1][name]), name


@requires_accumulation
@pytest.mark.parametrize("grad_dtype", _GRAD_DTYPES, ids=["e4m3", "bf16"])
@pytest.mark.parametrize(
    "causal,left", [(True, 127), (False, 127), (True, 300), (True, 32)], ids=["causal-w128", "window-only-w128", "causal-w301", "causal-w33"]
)
def test_d64_sliding_window(sm100_row_d64, grad_dtype, causal, left):
    sm100_row_d64._run_fp8(b=2, hq=2, sq=1024, skv=1024, causal=causal, left=left, grad_dtype=grad_dtype).check()


@requires_accumulation
@pytest.mark.parametrize("hq,hkv", [(4, 4), (8, 2)], ids=["mha", "gqa"])
def test_d64_sliding_window_repeated_launches_are_bitwise(sm100_row_d64, hq, hkv):
    run = sm100_row_d64._run_fp8(b=2, hq=hq, hkv=hkv, sq=2048, skv=2048, causal=True, left=127, runs=3, poison=float("nan")).check()
    for later in run.outs[1:]:
        for name in ("dQ", "dK", "dV"):
            assert torch.equal(run.outs[0][name].view(torch.int8), later[name].view(torch.int8)), name
    for later in run.amax[1:]:
        for name, value in run.amax[0].items():
            assert torch.equal(value, later[name]), name


@requires_accumulation
def test_d64_sliding_window_gqa_ragged(sm100_row_d64):
    sm100_row_d64._run_fp8(b=1, hq=4, hkv=2, sq=700, skv=900, causal=True, left=127).check()


@requires_pair
@pytest.mark.parametrize("grad_dtype", _GRAD_DTYPES, ids=["e4m3", "bf16"])
@pytest.mark.parametrize(
    "d,left,hq,hkv,causal,sq",
    [
        (128, None, 4, 4, False, 640),
        (128, None, 8, 2, True, 1000),
        (128, None, 8, 1, False, 2100),
        (64, 127, 4, 4, True, 640),
        (64, 127, 8, 2, True, 1000),
        (64, None, 4, 4, False, 640),
    ],
    ids=["mha-dense", "gqa-causal-offtile", "mqa-wan-length", "d64-window", "d64-window-gqa-offtile", "d64-dense"],
)
def test_deterministic_pair(sm100_row, monkeypatch, d, left, hq, hkv, causal, sq, grad_dtype):
    """A deterministic graph runs the pair, D64 and windowed included: the oracle, then three launches with identical
    gradient and amax bytes."""
    monkeypatch.setattr(sm100_row, "_D", d)
    run = sm100_row._run_fp8(b=2, hq=hq, hkv=hkv, sq=sq, skv=sq, causal=causal, left=left, grad_dtype=grad_dtype, runs=3, deterministic=True).check()
    for outs, amax in zip(run.outs[1:], run.amax[1:]):
        for name, value in run.outs[0].items():
            assert torch.equal(value.view(torch.uint8), outs[name].view(torch.uint8)), name
        for name, value in run.amax[0].items():
            assert torch.equal(value.view(torch.uint8), amax[name].view(torch.uint8)), name


@requires_pair
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
@pytest.mark.parametrize("d", [128, 64], ids=["d128", "d64-window"])
def test_deterministic_pair_replay_batch_and_golden(sm100_row, monkeypatch, d, dtype):
    """The shared quantized replay / batch-isolation / golden check on the pair: unwindowed at D128, windowed at D64. Its
    oracle run is deterministic too, since a D64 graph reaches the pair only by that request."""
    monkeypatch.setattr(sm100_row, "_D", d)
    monkeypatch.setattr(sm100_row, "_run_fp8", functools.partial(sm100_row._run_fp8, deterministic=True))
    if d == 128:
        monkeypatch.setattr(sm100_row, "_REPLAY_LEFT", None, raising=False)
    d512_fp8_bwd_checks.test_replay_batch_and_golden(sm100_row, dtype)


@requires_pair
@pytest.mark.parametrize(
    "hkv,left,grad_dtype",
    [(None, None, torch.float8_e4m3fn), (1, None, torch.float16), (2, 127, torch.bfloat16)],
    ids=["d64-e4m3", "d64-mqa-fp16", "d64-gqa-window-bf16"],
)
def test_unspecified_pair_replays_the_deterministic_bytes(monkeypatch, hkv, left, grad_dtype):
    """The pair engine pinned on a graph that does not request determinism runs the pair, not the accumulation body the
    declaration would default to, and writes the bytes a deterministic request gets."""
    monkeypatch.setattr(_rubin, "_ENGINE", "sdpa_bwd_sm100_d128_fp8_pair")
    monkeypatch.setattr(_rubin, "_D", 64)
    runs = {
        det: _rubin._run_fp8(b=1, hq=4, hkv=hkv, sq=512, skv=512, causal=True, left=left, grad_dtype=grad_dtype, deterministic=det).check()
        for det in (False, True)
    }
    for name in ("dQ", "dK", "dV"):
        assert torch.equal(runs[False].outs[0][name].view(torch.uint8), runs[True].outs[0][name].view(torch.uint8)), name


def _pair_facts(monkeypatch, sms=148, **kw):
    """The engines module and the graph's facts as an SM100 part with ``sms`` SMs sees them."""
    from cudnn.sdpa.bwd import engines

    monkeypatch.setattr(engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.1")))
    monkeypatch.setattr(engines, "cutedsl_too_old", lambda v: False)
    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda cc: None)
    facts = _rubin._build_graph(**{"d": 64, **kw})._facts_for(engines.ga.analyze)
    return engines, facts.__class__(**{**facts.__dict__, "device_cc": _SM100_CC, "device_sm_count": sms})


@pytest.mark.cpu_only_test
def test_pair_split_knob_domain(monkeypatch):
    """``SPLIT_K_SLC`` on the pair: a member of the domain dividing H_q / H_kv, and above 1 only on dense unwindowed D64."""
    engines, facts = _pair_facts(monkeypatch, h=8, hkv=1)
    caps = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm100_d128_fp8_pair").capabilities
    knobs = engines.SdpaBwdKnobs.from_public({cudnn.knob_type.SPLIT_K_SLC: 8})
    assert knobs.split_k == 8 and knobs.to_public() == {cudnn.knob_type.SPLIT_K_SLC: 8}
    for split in (1, 2, 4, 8):
        assert engines.mismatch(caps, facts, engines.SdpaBwdKnobs(split_k=split)) is None, split
    assert "split_k" in engines.mismatch(caps, facts, engines.SdpaBwdKnobs(split_k=3))
    assert "divide" in engines.mismatch(caps, facts, engines.SdpaBwdKnobs(split_k=16))
    for kw in (dict(d=_D, h=8, hkv=1), dict(h=8, hkv=1, left_bound=127)):
        engines, facts = _pair_facts(monkeypatch, **kw)
        assert engines.mismatch(caps, facts, engines.SdpaBwdKnobs(split_k=1)) is None, kw
        assert "D64" in engines.mismatch(caps, facts, engines.SdpaBwdKnobs(split_k=2)), kw


@pytest.mark.cpu_only_test
def test_pair_lists_its_default_split(monkeypatch):
    """The pair's plan entry spells the split its lowering would pick: a divisor of H_q / H_kv that does not grow with the
    batch or the key length, 1 without an SM count; no knob where the graph has no split axis."""
    from cudnn.sdpa.bwd import heuristics
    from cudnn.sdpa.bwd.kernels.sm100.quantized_contract import FP8_PAIR_SPLITS, fp8_pair_split

    spec = next(s for s in _pair_facts(monkeypatch)[0].ENGINE_SPECS if s.name == "sdpa_bwd_sm100_d128_fp8_pair")
    _, facts = _pair_facts(monkeypatch, b=1, h=32, hkv=1, s=1024)
    split = heuristics.default_knobs(spec, facts).split_k
    assert split > 1 and split in FP8_PAIR_SPLITS and 32 % split == 0
    assert split == fp8_pair_split(1, 1, 32, 1024, facts.causal, 148)
    for ratio in (1, 2, 4, 8, 16, 32):
        for causal in (False, True):
            last = None
            for b, skv in ((1, 128), (1, 1024), (4, 1024), (16, 4096), (64, 16384)):
                split = fp8_pair_split(b, 1, ratio, skv, causal, 148)
                assert split in FP8_PAIR_SPLITS and ratio % split == 0
                assert last is None or split <= last
                last = split
            assert fp8_pair_split(1, 1, ratio, 1024, causal, None) == 1
    for kw in (dict(d=_D, h=32, hkv=1), dict(h=32, hkv=1, left_bound=127)):
        _, facts = _pair_facts(monkeypatch, **kw)
        assert heuristics.default_knobs(spec, facts) is None, kw


@pytest.mark.cpu_only_test
def test_pair_default_split_is_batch_free_under_batch_invariance(monkeypatch):
    """A graph that requests batch invariance gets one default split for every batch size (the batch-1 split), so its bytes
    never rest on two splits happening to agree; without the request the default follows the batch."""
    import dataclasses

    from cudnn.sdpa.bwd import heuristics
    from cudnn.sdpa.bwd.kernels.sm100.quantized_contract import fp8_pair_split

    engines, facts = _pair_facts(monkeypatch, b=1, h=32, hkv=1, s=1024)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_bwd_sm100_d128_fp8_pair")
    for causal in (False, True):
        listed = {}
        for b in (1, 4, 16, 64):
            bi = dataclasses.replace(facts, b=b, causal=causal, batch_invariant=True)
            listed[b] = heuristics.default_knobs(spec, bi).split_k
            assert fp8_pair_split(b, 1, 32, 1024, causal, 148, batch_invariant=True) == listed[b]
        assert set(listed.values()) == {fp8_pair_split(1, 1, 32, 1024, causal, 148)}, listed
        following = {b: heuristics.default_knobs(spec, dataclasses.replace(facts, b=b, causal=causal)).split_k for b in (1, 64)}
        assert following[64] < following[1], following


@requires_pair
@pytest.mark.parametrize(
    "hkv,causal,split,grad_dtype",
    [(1, True, 8, torch.float8_e4m3fn), (2, False, 2, torch.float16), (1, False, 4, torch.bfloat16)],
    ids=["mqa-causal-s8-e4m3", "gqa-s2-fp16", "mqa-s4-bf16"],
)
def test_pair_head_split(monkeypatch, hkv, causal, split, grad_dtype):
    """A pinned head split: the oracle, repeat launches with identical bytes, and dQ / amax_dQ bytes equal to split 1 (dQ does
    not split)."""
    monkeypatch.setattr(_rubin, "_ENGINE", "sdpa_bwd_sm100_d128_fp8_pair")
    monkeypatch.setattr(_rubin, "_D", 64)
    runs = {k: _rubin._run_fp8(b=2, hq=8, hkv=hkv, sq=300, skv=300, causal=causal, grad_dtype=grad_dtype, runs=2, split_k=k).check() for k in (1, split)}
    run = runs[split]
    for name, value in run.outs[0].items():
        assert torch.equal(value.view(torch.uint8), run.outs[1][name].view(torch.uint8)), name
    for name, value in run.amax[0].items():
        assert torch.equal(value.view(torch.uint8), run.amax[1][name].view(torch.uint8)), name
    assert torch.equal(runs[1].outs[0]["dQ"].view(torch.uint8), run.outs[0]["dQ"].view(torch.uint8))
    if "dQ" in run.amax[0]:
        assert torch.equal(runs[1].amax[0]["dQ"], run.amax[0]["dQ"])


@requires_pair
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
def test_deterministic_pair_split_replay_and_batch(sm100_row, monkeypatch, dtype):
    """The shared replay / batch-isolation check on an unwindowed D64 graph with ``SPLIT_K_SLC`` = 2 pinned on every batch
    size: its bytes do not depend on the batch at a pinned split. No golden is recorded for this configuration."""
    monkeypatch.setattr(sm100_row, "_D", 64)
    monkeypatch.setattr(sm100_row, "_REPLAY_LEFT", None, raising=False)
    monkeypatch.setattr(sm100_row, "_SPLIT_K", 2, raising=False)
    monkeypatch.setattr(sm100_row, "_GOLDEN", False, raising=False)
    monkeypatch.setattr(sm100_row, "_run_fp8", functools.partial(sm100_row._run_fp8, deterministic=True))
    d512_fp8_bwd_checks.test_replay_batch_and_golden(sm100_row, dtype)


@requires_pair
@requires_accumulation
@pytest.mark.parametrize(
    "engine,hkv,grad_dtype,deterministic",
    [
        ("sdpa_bwd_sm100_d128_fp8_pair", 1, torch.float16, True),
        ("sdpa_bwd_sm100_d128_fp8_pair", 1, torch.float16, False),
        ("sdpa_bwd_sm100_d128_fp8_pair", None, torch.float8_e4m3fn, True),
        ("sdpa_bwd_sm100_d128_fp8_accumulation", 1, torch.bfloat16, False),
        ("sdpa_bwd_sm100_d128_fp8_accumulation", None, torch.bfloat16, False),
    ],
    ids=["pair-gqa-fp16-det", "pair-gqa-fp16", "pair-mha-e4m3-det", "accumulation-gqa-bf16", "accumulation-mha-bf16"],
)
def test_window_wider_than_the_sequence_binds_nothing(monkeypatch, engine, hkv, grad_dtype, deterministic):
    """A left bound near 2**31 masks no score at S = 64, as a bound of 64 does: the gradients match the reference and the
    bound-64 bytes (an unclamped window wrapped the dK / dV key range and left them zero)."""
    monkeypatch.setattr(_rubin, "_ENGINE", engine)
    monkeypatch.setattr(_rubin, "_D", 64)
    runs = {}
    for left in (64, 2**31 - 200):
        runs[left] = _rubin._run_fp8(b=1, hq=4, hkv=hkv, sq=64, skv=64, causal=True, left=left, grad_dtype=grad_dtype, deterministic=deterministic).check()
    for name in ("dQ", "dK", "dV"):
        assert torch.equal(runs[64].outs[0][name].view(torch.uint8), runs[2**31 - 200].outs[0][name].view(torch.uint8)), name
