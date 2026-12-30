# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU-free unit tests for the SDPA facts analyzer and per-engine capability probes."""

from __future__ import annotations

import math

import cudnn
import pytest
import torch

from cudnn.sdpa import band
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.bwd import engines as bwd_engines
from cudnn.sdpa.fwd import engines


from frost_test_utils import SM80_BODY_TRAIL_ROWS  # noqa: E402


def _eligible(graph, knobs=None):
    """Names of the FROST SDPA engines whose caps match this graph.

    ``knobs`` is passed straight to the probe: graph.set_engine_knobs() was
    removed with the monkey-patch dispatch layer, and a knob request is a
    property of a PLAN (engines.base.PlanConfig.knobs), not of the graph.
    """
    return {s.name for s in engines.ENGINE_SPECS if engines.analyze_for(s, graph, knobs)[1] is None} - SM80_BODY_TRAIL_ROWS


def _sm100_half_owner(graph):
    """Concrete owner used by these capability tests; keep retired rows visible as failures."""
    from cudnn.sdpa.fwd.kernels.sm100.half_flavor_contract import padded_shape

    f = ga.analyze(graph)
    if f is not None and f.device_cc in ((10, 0), (10, 3)):
        return {
            (32, 32): "sdpa_fwd_sm100_d128_multi_q",
            (64, 64): "sdpa_fwd_sm100_d128_multi_q",
            (128, 128): "sdpa_fwd_sm100_d128_multi_q",
            (192, 128): "sdpa_fwd_sm100_d192_multi_q",
            (256, 256): "sdpa_fwd_sm100_d256_lookahead",
            (512, 512): "sdpa_fwd_sm100_d512_role_split",
            (576, 512): "sdpa_fwd_sm100_d512_2x2",
        }.get(padded_shape(f), engines.engine_name())
    return engines.engine_name()


def _sm100_fp8_owner(facts):
    """Capability owner, independent of performance ranking among valid bodies."""
    from cudnn.sdpa.fwd.kernels.sm100.fp8_flavor_contract import padded_shape

    if facts.device_cc in ((10, 0), (10, 3)):
        return {
            (64, 64): "sdpa_fwd_sm100_d128_fp8_multi_q",
            (128, 128): "sdpa_fwd_sm100_d128_fp8_multi_q",
            (192, 128): "sdpa_fwd_sm100_d192_fp8_multi_q",
            (256, 256): "sdpa_fwd_sm100_d256_fp8_single_q",
            (512, 512): "sdpa_fwd_sm100_d512_fp8_role_split",
        }.get(padded_shape(facts), engines.engine_name(fp8=True))
    return engines.engine_name(fp8=True)


# The default pytest.ini addopts is `-m L0`; mark the whole module so it runs.
pytestmark = pytest.mark.L0

B, H, S, D = 2, 8, 256, 512
DIMS = (B, H, S, D)
STRIDES = (S * H * D, D, H * D, 1)
DTYPE = cudnn.data_type.HALF


@pytest.fixture(autouse=True)
def _fake_sm100(monkeypatch):
    """Fake an SM100 device so the device-family gate passes without a real GPU."""
    monkeypatch.setattr(ga, "_device_cc", lambda: (10, 0))
    # Keep all device facts synthetic: an unmocked SM-count probe initializes
    # the CUDA driver on CPU hosts, once for every candidate and graph.
    monkeypatch.setattr(ga, "_device_sm_count", lambda: 148)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))
    # Pure capability tests also construct Rubin facts on non-Rubin DSL builds.
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)


def _mk_graph(**kwargs) -> cudnn.pygraph:
    return cudnn.pygraph(
        io_data_type=DTYPE,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        **kwargs,
    )


def _mk_qkv(g: cudnn.pygraph, d: int = D):
    dims = (B, H, S, d)
    strides = (S * H * d, d, H * d, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    return q, k, v, dims, strides


def _finish_output(o, dims, strides, dtype=DTYPE):
    """Set O's dims/stride/dtype directly, standing in for build_operation_graph()."""
    o.set_output(True).set_dim(dims).set_stride(strides)
    o.set_data_type(dtype)


def _facts(graph):
    facts = ga.analyze(graph)
    assert facts is not None, "expected a single SDPA node on the graph"
    assert facts.invalid is None, facts.invalid
    return facts


@pytest.mark.cpu_only_test
def test_engines_registered():
    """The family ships in the library's static engine table, with an id block
    wide enough for every spec (ids are identity and never move)."""
    from cudnn.engines import MANIFEST, is_python_engine

    (row,) = [r for r in MANIFEST if r.factory == "FrostSdpaFwdEngines"]
    assert is_python_engine(row.engine_id)
    assert row.id_end - row.engine_id >= len(engines.ENGINE_SPECS)
    assert engines.engine_name() == "sdpa_fwd_prefill_sm100"
    assert engines.engine_name(arch="sm107", fp8=True) == "sdpa_fwd_prefill_sm107_fp8"


@pytest.mark.cpu_only_test
def test_cuda_graph_replay_hint_is_a_fact():
    """pygraph(is_cuda_graph_replay_expected=True) reaches the facts as
    ``cuda_graph_replay``; the default is False, and the hint never leaves the
    python side (the backend graph kwargs do not carry it)."""
    for expected, kwargs in ((True, dict(is_cuda_graph_replay_expected=True)), (False, {})):
        g = _mk_graph(**kwargs)
        q, k, v, dims, strides = _mk_qkv(g)
        o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
        _finish_output(o, dims, strides)
        assert _facts(g).cuda_graph_replay is expected
        assert "is_cuda_graph_replay_expected" not in g._cpp_graph_kwargs


@pytest.mark.cpu_only_test
def test_single_sdpa_node_found():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
    _finish_output(o, dims, strides)
    node = ga._single_sdpa_node(g)
    assert node is not None
    rec = ga._record_from_node(node)
    assert rec["q"] is q and rec["k"] is k and rec["v"] is v
    assert rec["o"] is o
    assert rec["use_causal_mask"] is True
    assert rec["attn_scale"] == 0.1


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("attn_scale, expected", [(None, 1.0), (0.1, 0.1), (0.0, 0.0)], ids=["omitted", "explicit", "zero"])
def test_omitted_attn_scale_is_no_scaling(attn_scale, expected):
    """An omitted attn_scale is 1.0, as the backend lowers it (no scale multiply). None would reach the adapters, whose
    None default is 1/sqrt(d)."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    kw = {} if attn_scale is None else {"attn_scale": attn_scale}
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, generate_stats=False, **kw)
    _finish_output(o, dims, strides)
    facts = _facts(g)
    assert facts.scale == expected and not facts.dynamic_scale


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("by_value", [True, False], ids=["pass_by_value", "device"])
def test_tensor_attn_scale_is_runtime(by_value):
    """A tensor attn_scale is a runtime scale: the facts keep the tensor, and only the pass-by-value FP32 scalar (read on the
    host at execute, the form TransformerEngine binds) is servable without a device sync."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    scale = g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=by_value, name="scale")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=scale, generate_stats=False)
    _finish_output(o, dims, strides)
    facts = _facts(g)
    assert facts.dynamic_scale and facts.scale is None and facts.scale_t is scale
    reason = ga.runtime_scale_decline(facts)
    assert (reason is None) == by_value, reason


@pytest.mark.cpu_only_test
def test_constant_attn_scale_is_static():
    """A graph constant (tensor_scalar) embeds its value: a static scale like a literal."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=g.tensor_scalar(0.125, cudnn.data_type.FLOAT), generate_stats=False)
    _finish_output(o, dims, strides)
    facts = _facts(g)
    assert facts.scale == 0.125 and not facts.dynamic_scale and facts.scale_t is None


def test_runtime_scale_buffer_is_host_only():
    """The tensor-resolved lane reads a host scalar and refuses a device buffer rather than syncing on it."""
    assert ga.read_runtime_scale_buffer(torch.tensor([0.25], dtype=torch.float32)) == 0.25
    assert ga.read_runtime_scale_buffer(-0.5) == -0.5
    with pytest.raises(ValueError, match="attn_scale"):
        ga.read_runtime_scale_buffer(float("nan"))
    if torch.cuda.device_count():
        with pytest.raises(ValueError, match="attn_scale"):
            ga.read_runtime_scale_buffer(torch.ones(1, device="cuda"))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("attn_scale", [0.1, 0.0], ids=["nonzero", "zero"])
def test_zero_attn_scale_declined_where_the_kernel_cannot_run_it(attn_scale):
    """The SM100 forward kernels turn a zero scale into 0 * -inf on masked scores (#1435), so the row declines it and the
    backend serves the graph."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=attn_scale, generate_stats=False)
    _finish_output(o, dims, strides)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _sm100_half_owner(g))
    reason = engines.analyze_for(spec, g, None)[1]
    if attn_scale:
        assert reason is None, reason
    else:
        assert reason is not None and "attn_scale = 0" in reason, reason


@pytest.mark.cpu_only_test
def test_zero_attn_scale_claims():
    """The rows claiming zero_scale are those qualified at zero scale on GPU, masked and unmasked: SM80 / SM90 forward
    (score_sign / SCALE_ZERO) and the SM80 / SM89 / SM90 / SM100 / SM107 / SM120 backward families. A new row claims it only with that qualification."""
    fwd = {s.name for s in engines.ENGINE_SPECS if s.capabilities.zero_scale}
    bwd = {s.name for s in bwd_engines.ENGINE_SPECS if s.capabilities.zero_scale}
    assert fwd == {
        "sdpa_fwd_prefill_sm80",
        "sdpa_fwd_sm80_f16_k_prefetch",
        "sdpa_fwd_sm80_d256_kv_prefetch",
        "sdpa_fwd_sm80_wide_cooperative",
        "sdpa_fwd_sm90_d64_one_wg",
        "sdpa_fwd_sm90_f16_three_wg",
        "sdpa_fwd_sm90_d128_multi_q",
        "sdpa_fwd_sm90_d192x128_multi_q",
        "sdpa_fwd_prefill_sm80_later_parts",
    }
    assert bwd == {
        "sdpa_bwd_sm80",
        "sdpa_bwd_sm89",
        "sdpa_bwd_sm89_f16_d64",
        "sdpa_bwd_sm90",
        "sdpa_bwd_sm80_f16_d64",
        "sdpa_bwd_sm80_f16_two_subgroup",
        "sdpa_bwd_sm100",
        "sdpa_bwd_sm100_d512_role_split",
        "sdpa_bwd_sm100_d512_2x2",
        "sdpa_bwd_sm107",
        "sdpa_bwd_sm107_d256_f16_4x1",
        "sdpa_bwd_sm107_d256_f16_2x2",
        "sdpa_bwd_sm107_fp8",
        "sdpa_bwd_sm107_mxfp8",
        "sdpa_bwd_sm100_d256",
        "sdpa_bwd_sm107_d512",
        "sdpa_bwd_sm107_d192",
        "sdpa_bwd_sm107_d256_envelope",
        "sdpa_bwd_sm90_f16_two_subgroup",
        "sdpa_bwd_sm100_f16_two_subgroup",
        "sdpa_bwd_sm120",
        "sdpa_bwd_sm120_f16_fused",
        "sdpa_bwd_sm120_f16_two_subgroup",
    }


@pytest.mark.cpu_only_test
def test_probe_accepts_dsv4_causal():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
    _finish_output(o, dims, strides)
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("opt_in", [False, True])
def test_sm80_override_admits_the_bounded_dense_plan_and_declines_the_rest(monkeypatch, opt_in):
    """The K-prefetch engine admits a dense half-precision override graph without compiling, declines every feature its
    bounded plan does not bind, and the default ranking puts it ahead of the backend."""
    from dataclasses import replace
    from unittest.mock import Mock

    from cudnn.engines.base import PlanConfig
    from cudnn.engines.heuristics import rank
    from cudnn.sdpa.fwd.engine import FrostSdpaFwdEngine

    monkeypatch.setattr(ga, "_device_cc", lambda: (8, 0))
    if opt_in:
        monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    else:
        monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm80_f16_k_prefetch")
    lower = Mock(side_effect=AssertionError("capability checking must not compile"))
    engine = FrostSdpaFwdEngine(replace(spec, lower=lower), 20546)
    graph = _mk_graph(is_override_shape_enabled=True)
    q, k, v, dims, strides = _mk_qkv(graph, d=128)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    engine.check_support(graph)
    facts = _facts(graph)
    assert engines._prepared_decline_reason(spec.capabilities, facts, 1) is None
    assert engines._prepared_decline_reason(spec.capabilities, facts, 2) is not None
    for change in (
        dict(thd=True),
        dict(has_paged_kv=True, padded=True, page_size=16),
        dict(padded=True),
        dict(has_bias=True),
        dict(has_sink=True),
        dict(window_left=64),
        dict(is_fp8=True),
    ):
        assert engines._prepared_decline_reason(spec.capabilities, replace(facts, **change), 1) is not None, change
    backend = [PlanConfig(7, {}, mode=cudnn.heur_mode.A)]
    ranked = rank(graph, [engine], backend, [cudnn.heur_mode.A])
    assert [p.engine_id for p in ranked][-1] == 7 and ranked[0].engine_id == 20546, ranked
    lower.assert_not_called()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d", [128, 256, 512])
@pytest.mark.parametrize("opt_in", [False, True])
def test_sm120_override_admits_prepared_and_declines_legacy_routes(monkeypatch, d, opt_in):
    """SM120 half and per-tensor FP8 plans admit overrides; legacy routes decline."""
    from dataclasses import replace
    from unittest.mock import Mock

    from cudnn.sdpa.fwd.engine import FrostSdpaFwdEngine

    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    if opt_in:
        monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    else:
        monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    from cudnn.sdpa.fwd.heuristics import sm100_legacy_policy_spec

    owner = "sdpa_fwd_sm120_d512_paired" if d == 512 else engines.engine_name(arch="sm120")
    # Exact half tiles span two TILE_M-named owners; the row's policy domain states the combined contract.
    spec = sm100_legacy_policy_spec(owner) if d in (128, 256) else next(s for s in engines.ENGINE_SPECS if s.name == owner)
    lower = Mock(side_effect=AssertionError("capability checking must not compile"))
    engine = FrostSdpaFwdEngine(replace(spec, lower=lower), 20511)
    graph = _mk_graph(is_override_shape_enabled=True)
    q, k, v, dims, strides = _mk_qkv(graph, d=d)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    engine.check_support(graph)
    lower.assert_not_called()
    facts = _facts(graph)
    assert engines._prepared_decline_reason(spec.capabilities, facts, 1) is None
    assert engines._prepared_decline_reason(spec.capabilities, facts, 2) is None
    assert engines._prepared_decline_reason(spec.capabilities, replace(facts, thd=True), 1) is None
    fp8 = replace(facts, is_fp8=True)
    assert engines._prepared_decline_reason(spec.capabilities, fp8, 1) is None
    assert engines._prepared_decline_reason(spec.capabilities, fp8, 2) is None
    # Prepared binding serves half through D256 and the D512 envelope;
    # concrete tiles distinguish unsplit small prefill from decode and D512.
    paged = replace(facts, has_paged_kv=True, padded=True, page_size=16)
    assert engines._prepared_decline_reason(spec.capabilities, paged, 1) is None
    assert engines._prepared_decline_reason(spec.capabilities, paged, 2) is None
    if d <= 128:
        # Tile-only knobs keep the default unsplit value (None) legal.
        assert engines.mismatch(spec.capabilities, paged, engines.SdpaFwdKnobs(tile_m=64)) is None
        assert engines.mismatch(spec.capabilities, paged, engines.SdpaFwdKnobs(tile_m=64, split_kv=2)) is None
    if d <= 256:
        assert engines.mismatch(spec.capabilities, paged, engines.SdpaFwdKnobs(tile_m=16, split_kv=2)) is None
    if d == 256:
        # The D256 template pages unsplit prefill tiles; mixed FP8 pages there stay on the decode tile.
        assert engines.mismatch(spec.capabilities, paged, engines.SdpaFwdKnobs(tile_m=64, tile_n=64, split_kv=1)) is None
        assert engines.mismatch(spec.capabilities, paged, engines.SdpaFwdKnobs(tile_m=64, tile_n=64, split_kv=2)) is not None
    if d == 512:
        for split in (1, 3):
            assert engines.mismatch(spec.capabilities, paged, engines.SdpaFwdKnobs(tile_m=64, tile_n=32, split_kv=split)) is None
        for dims in ((256, 512), (512, 256), (513, 512), (257, 512)):
            assert engines._prepared_decline_reason(spec.capabilities, replace(paged, d_qk=dims[0], d_v=dims[1]), 1) is not None
    # THD queries over the paged pool bind on the half prefill tiles through D256, not the D512 envelopes.
    thd_paged = engines._prepared_decline_reason(spec.capabilities, replace(paged, thd=True), 1)
    assert (thd_paged is None) == (d <= 256), thd_paged
    if d == 128:
        assert engines._prepared_decline_reason(spec.capabilities, replace(paged, thd=True, d_qk=192), 1) is None
    for change in (dict(is_fp8=True), dict(is_mxfp8=True)):
        assert engines._prepared_decline_reason(spec.capabilities, replace(paged, **change), 1) is not None, change
    if d <= 256:
        # Per-tensor FP8 pools, under dense or THD queries, bind on the FP8 row's general tiles, not on a half row.
        fp8_caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == engines.engine_name(arch="sm120", fp8=True))
        fp8_thd = replace(paged, is_fp8=True, dtype=cudnn.data_type.FP8_E4M3, thd=True)
        assert engines._prepared_decline_reason(fp8_caps, replace(paged, is_fp8=True, dtype=cudnn.data_type.FP8_E4M3), 1) is None
        assert engines._prepared_decline_reason(fp8_caps, fp8_thd, 1) is None
        assert engines._prepared_decline_reason(spec.capabilities, fp8_thd, 1) is not None
        assert engines._prepared_decline_reason(fp8_caps, replace(paged, thd=True), 1) is not None
    assert engines._prepared_decline_reason(spec.capabilities, replace(facts, is_mxfp8=True), 1) is not None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d", [128, 256])
def test_override_filter_preserves_compatible_split_candidates(monkeypatch, d):
    """Both split and unsplit plans enforce the declared native layout contract."""
    from cudnn.sdpa.fwd import heuristics

    graph = _mk_graph(is_override_shape_enabled=True)
    q, k, v, dims, strides = _mk_qkv(graph, d=d)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    # Native-only admission rejects an unaligned pitch before proposing plans.
    output_strides = (H * S * (d + 1), S * (d + 1), d + 1, 1)
    _finish_output(o, dims, output_strides)
    facts = _facts(graph)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _sm100_half_owner(graph))
    unsplit = engines.SdpaFwdKnobs(sched_policy=0, tile_m=128, tile_n=128, cga=2, pack_gqa=False, split_kv=1)
    from dataclasses import replace

    split = replace(unsplit, split_kv=2)
    assert "16-byte" in engines.analyze_for(spec, graph)[1]
    assert engines.analyze_for(spec, graph, unsplit)[1] is not None
    assert engines.analyze_for(spec, graph, split)[1] is not None
    monkeypatch.setattr(heuristics, "_knob_sets", lambda *_: [unsplit, split])
    plans = heuristics.recommend("A", facts, {spec.name: 20511})
    assert plans == []
    # Restore a TMA-bindable output: both contracts become eligible, regardless of ranking.
    o.set_stride(strides)
    fresh = ga.analyze(graph)
    assert engines.mismatch(spec.capabilities, fresh, unsplit) is None
    assert engines.mismatch(spec.capabilities, fresh, split) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("feature", ["mxfp8", "bias"])
def test_prepared_override_capability_declines_legacy_features(feature):
    """The same pure predicate serves candidate filtering and runtime executor selection."""
    from dataclasses import replace

    graph = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(graph, d=128)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    facts = _facts(graph)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == engines.engine_name())
    changed = dict(mxfp8=dict(is_mxfp8=True), bias=dict(has_bias=True))[feature]
    assert engines._prepared_decline_reason(caps, facts, 1) is None
    # The predicate's bias branch is the ROW's prepared bias binder: a row without one (``bias_d_shapes`` None) declines a bias on the
    # prepared path; the resident-block rows (the SM107 row, and the SM100 row since its small-tile port) bind the bias through the
    # prepared binder, so their own capabilities admit it here and the head-dim envelope is ``_bias_arm_decline``'s decision.
    legacy_caps = replace(caps, bias_d_shapes=None) if feature == "bias" else caps
    assert engines._prepared_decline_reason(legacy_caps, replace(facts, **changed), 1) is not None
    if feature == "bias" and caps.bias_d_shapes is not None:
        assert engines._prepared_decline_reason(caps, replace(facts, **changed), 1) is None
        assert engines._bias_arm_decline(caps, replace(facts, **changed), None) is None  # the 128-wide tile reads the bias from global memory
        assert engines._bias_arm_decline(caps, replace(facts, d_qk=512, d_v=512, **changed), None) is not None  # d 512 is outside the row's bias shapes
    # A mask-free S_kv off the KV tile masks its tail in-kernel, so overrides keep the prepared launch (#1425).
    assert engines._prepared_decline_reason(caps, replace(facts, s_kv=129), 1) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype_o", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2])
@pytest.mark.parametrize("feature", ["supported", "head_dim", "paged", "split", "block_scaled_output", "gate", "sm107", "sm108", "sm119"])
@pytest.mark.parametrize("arch", ["sm100", "sm120"])
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_override_capability_envelope(dtype_o, feature, d_qk, d_v, arch):
    """Prepared binding supports existing FP8 head envelopes and SM100 page pools."""
    from dataclasses import replace

    graph = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(graph, d=128)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    facts = replace(_facts(graph), is_fp8=True, dtype=cudnn.data_type.FP8_E4M3, dtype_o=dtype_o, d_qk=d_qk, d_v=d_v)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == engines.engine_name(arch=arch, fp8=True))
    changed = dict(
        supported={},
        head_dim=dict(d_qk=112, d_v=112),
        paged=dict(has_paged_kv=True),
        split={},
        block_scaled_output=dict(o_block_scale=32),
        gate=dict(has_epilogue_gate=True),
        sm107=dict(device_cc=(10, 7)),
        sm108=dict(device_cc=(10, 8)),
        sm119=dict(device_cc=(11, 9)),
    )[feature]
    if feature in ("sm107", "sm108", "sm119"):
        caps = replace(caps, sm_lo=107, sm_hi=119)
    if feature == "paged":
        table = graph.tensor(dim=(B, 1, 8, 1), stride=(8, 8, 1, 1), data_type=cudnn.data_type.INT32)
        changed.update(paged_k_table_t=table, paged_v_table_t=table)
    reason = engines._prepared_decline_reason(caps, replace(facts, **changed), 2 if feature == "split" else 1)
    if feature in ("supported", "split", "head_dim", "sm107", "paged"):
        assert reason is None
    else:
        assert reason is not None
        assert "prepared" in reason
    if arch == "sm120" and feature == "paged":
        # The prepared binder represents the tables at every width; the general FP8 tiles page through D256 and the D512 tile does not.
        paged = replace(facts, **changed, padded=True, page_size=16, device_cc=(12, 0))
        if (d_qk, d_v) == (512, 512):
            d512 = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm120_d512_fp8_paired")
            assert "paged" in engines.mismatch(d512, paged)
        else:
            general = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm120_fp8_general")
            reason = engines.mismatch(general, paged)
            assert reason is None or "paged" not in reason, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("d,dv", [(64, 64), (112, 96), (384, 320)])
def test_prepared_fp8_dense_envelopes_do_not_expand_thd(d, dv):
    from dataclasses import replace

    graph = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(graph, d=128)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    facts = replace(_facts(graph), is_fp8=True, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, d_qk=d, d_v=dv, thd=True)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == _sm100_fp8_owner(facts))
    assert "packed native-tile leg" in engines.mismatch(caps, facts)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype_o", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2])
@pytest.mark.parametrize("padding", [8, 16])
def test_prepared_fp8_output_stride_uses_output_element_width(dtype_o, padding):
    """Eight-element padding meets half TMA alignment, but not FP8 alignment."""
    fp8 = cudnn.data_type.FP8_E4M3
    graph = _mk_graph(is_override_shape_enabled=True)
    q, k, v, dims, _ = _mk_qkv(graph, d=128)
    for tensor in (q, k, v):
        tensor.set_data_type(fp8)
    scales = {
        name: graph.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name=name)
        for name in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o")
    }
    o, _, _, _ = graph.sdpa_fp8(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, **scales)
    pitch = 128 + padding
    _finish_output(o, dims, (S * H * pitch, pitch, H * pitch, 1), dtype=dtype_o)
    facts = _facts(graph)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _sm100_fp8_owner(facts))
    knobs = engines.SdpaFwdKnobs(sched_policy=0, tile_m=128, tile_n=128, cga=2, pack_gqa=False, split_kv=1)
    supported = padding == 16 or dtype_o in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
    reason = engines._prepared_decline_reason(spec.capabilities, facts, 1)
    assert (reason is None) == supported
    assert (engines.analyze_for(spec, graph, knobs)[1] is None) == supported


@pytest.mark.cpu_only_test
def test_probe_accepts_bf16():
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    dims = (B, H, S, D)
    strides = (S * H * D, D, H * D, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides, dtype=cudnn.data_type.BFLOAT16)
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_uncoverable_head_dim():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=520)  # beyond the largest (d512) envelope
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_misaligned_head_dim():
    # Envelope zero-padding requires d % 8 == 0 (TMA 16-byte global-stride rule
    # at 2 bytes/elem); d=60 is covered by every flavor but misaligned.
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=60)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_envelope_covers_small_head_dim():
    # Non-exact d=56 uses the D64 covering geometry of the explicit bodies.
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=56)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    elig = _eligible(g)
    assert engines.engine_name() not in elig
    assert elig == {"sdpa_fwd_sm100_d128_multi_q", "sdpa_fwd_sm100_d128_single_q"}
    ordered = [s.name for s in engines.ENGINE_SPECS if s.name in elig]
    assert ordered[0] == "sdpa_fwd_sm100_d128_single_q"


@pytest.mark.cpu_only_test
def test_probe_envelope_mixed_dims_pick_covering_flavor():
    # Exact (d_qk=192, d_v=128) uses its explicit native owner; the legacy
    # envelope row delegates this domain instead of offering a duplicate.
    g = _mk_graph()
    d_qk, d_v = 192, 128
    q = g.tensor(dim=(B, H, S, d_qk), stride=(S * H * d_qk, d_qk, H * d_qk, 1), data_type=DTYPE, name="q")
    k = g.tensor(dim=(B, H, S, d_qk), stride=(S * H * d_qk, d_qk, H * d_qk, 1), data_type=DTYPE, name="k")
    v = g.tensor(dim=(B, H, S, d_v), stride=(S * H * d_v, d_v, H * d_v, 1), data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, (B, H, S, d_v), (S * H * d_v, d_v, H * d_v, 1))
    elig = _eligible(g)
    owner = _sm100_half_owner(g)
    assert owner in elig
    assert engines.engine_name() not in elig
    ordered = [s.name for s in engines.ENGINE_SPECS if s.name in elig]
    assert ordered[0] == owner


@pytest.mark.cpu_only_test
def test_d192_fp8_sink_dtype_support():
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d192_fp8_multi_q")

    def facts(dtype, *, sink):
        return ga.SdpaGraphFacts(
            b=1,
            h_q=8,
            h_kv=8,
            s_q=256,
            s_kv=256,
            d_qk=192,
            d_v=128,
            dtype=dtype,
            dtype_o=cudnn.data_type.HALF,
            is_fp8=True,
            has_sink=sink,
            device_cc=(10, 0),
        )

    assert engines.mismatch(spec.capabilities, facts(cudnn.data_type.FP8_E4M3, sink=True)) is None
    assert engines.mismatch(spec.capabilities, facts(cudnn.data_type.FP8_E5M2, sink=False)) is None
    assert engines.mismatch(spec.capabilities, facts(cudnn.data_type.FP8_E5M2, sink=True)) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("device_cc, expected", [((7, 0), set()), ((8, 0), {"sdpa_fwd_sm80_wide_cooperative"})])
def test_probe_rejects_wrong_device_family(monkeypatch, device_cc, expected):
    monkeypatch.setattr(ga, "_device_cc", lambda: device_cc)
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    # SM80 now supports this D512 graph; engines for other families must decline.
    assert _eligible(g) == expected


@pytest.mark.cpu_only_test
def test_probe_rejects_bias():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    bias = g.tensor(dim=(1, H, S, S), stride=(H * S * S, S * S, S, 1), data_type=cudnn.data_type.FLOAT, name="bias")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, bias=bias)
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_alibi():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_alibi_mask=True)
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("stats_use_log2", [False, True])
def test_probe_stats_log2_keeps_eligibility(stats_use_log2):
    """A base-2 Stats request (stats_use_log2) is a plan-time epilogue specialization
    of every FROST forward kernel, so the fact is recorded and the graph stays eligible
    in both bases."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, stats = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=True, stats_use_log2=stats_use_log2)
    _finish_output(o, dims, strides)
    _finish_output(stats, (B, H, S, 1), (H * S, S, 1, 1), cudnn.data_type.FLOAT)
    assert _facts(g).has_stats_log2 is stats_use_log2
    assert _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_second_op_on_graph():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    r = g.relu(input=o, name="r")
    r.set_output(True).set_dim(dims).set_stride(strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_padding_mask_without_seq_len_kv():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_padding_mask=True)
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_seq_len_q_with_padding_mask():
    # padding_mask requires a seq_len_q companion; the engine accepts it (KV-only trim).
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_kv=seq_kv,
        seq_len_q=seq_q,
    )
    _finish_output(o, dims, strides)
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_non_int32_seq_len():
    """The kernels consume per-batch lengths as int32 directly — no implicit
    cast anywhere on the execute path — so an int64 seq_len is ineligible."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="seq_kv64")
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_kv=seq_kv,
    )
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_bottom_right_with_padded_seq_len_q():
    # The kernels anchor the BR diagonal at the per-batch
    # (seq_len_q[b], seq_len_kv[b]) corner, so dense padding with per-batch
    # seq_len_q is served (it used to be gated while the diagonal was anchored
    # at the global S_q).
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        use_causal_mask_bottom_right=True,
        use_padding_mask=True,
        seq_len_kv=seq_kv,
        seq_len_q=seq_q,
    )
    _finish_output(o, dims, strides)
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_seq_len_q_without_padding_mask():
    # Bare seq_len_q is per-batch Q trimming, which the kernel has no path for.
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        seq_len_q=seq_q,
    )
    _finish_output(o, dims, strides)
    assert not _eligible(g)


def _mk_thd_qkvo(g, *, mask_kwargs, d: int = D):
    """Build a ragged (THD) sdpa graph with the given mask kwargs."""
    dims = (B, H, S, d)
    strides = (S * H * d, d, H * d, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    ro = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="ro")
    q.set_ragged_offset(ro)
    k.set_ragged_offset(ro)
    v.set_ragged_offset(ro)
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="sq")
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="skv")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_padding_mask=True, seq_len_q=seq_q, seq_len_kv=seq_kv, **mask_kwargs)
    o.set_output(True).set_dim(dims).set_stride(strides)
    o.set_data_type(DTYPE)
    o.set_ragged_offset(ro)


@pytest.mark.cpu_only_test
def test_probe_accepts_thd_top_left_causal():
    g = _mk_graph()
    _mk_thd_qkvo(g, mask_kwargs=dict(use_causal_mask=True))
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_thd_bottom_right():
    # The SM100 kernels anchor the THD bottom-right diagonal at each sequence's
    # own (seq_len_q[b], seq_len_kv[b]) via the cu_seqlen metadata.
    g = _mk_graph()
    _mk_thd_qkvo(g, mask_kwargs=dict(use_causal_mask_bottom_right=True))
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_thd_stats():
    """The SM100 epilogue writes cuDNN's ragged Stats directly (token-major
    or head-major packed LSE), so THD + generate_stats is eligible."""
    g = _mk_graph()
    dims = (B, H, S, D)
    strides = (S * H * D, D, H * D, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    ro = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="ro")
    q.set_ragged_offset(ro)
    k.set_ragged_offset(ro)
    v.set_ragged_offset(ro)
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="sq")
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="skv")
    o, stats = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=True,
        use_causal_mask=True,
        use_padding_mask=True,
        seq_len_q=seq_q,
        seq_len_kv=seq_kv,
    )
    _finish_output(o, dims, strides)
    o.set_ragged_offset(ro)
    assert stats is not None
    stats.set_output(True).set_dim((B, H, S, 1)).set_stride((S * H, 1, H, 1))
    stats.set_data_type(cudnn.data_type.FLOAT)
    stats_ro = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="stats_ro")
    stats.set_ragged_offset(stats_ro)
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_right_band_widening():
    # diagonal_band_right_bound > 0 lowers as MASK_CAUSAL with a compile-time
    # BAND_RIGHT diagonal offset.
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, diagonal_band_right_bound=16)
    _finish_output(o, dims, strides)
    assert _sm100_half_owner(g) in _eligible(g)
    facts = ga.analyze(g)
    assert facts.right_band_widening and facts.right_bound == 16 and not facts.causal


@pytest.mark.cpu_only_test
def test_probe_rejects_negative_right_band():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    try:
        o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, diagonal_band_right_bound=-4)
    except (RuntimeError, ValueError):
        return  # the pygraph binding may reject it before the probe ever runs
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_bad_sink_shape():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    bad_sink = g.tensor(dim=(1, H, 2, 1), stride=(2 * H, 2, 1, 1), data_type=cudnn.data_type.FLOAT, name="badsink")
    try:
        o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, sink_token=bad_sink)
    except TypeError:
        pytest.skip("this cuDNN wheel's sdpa() binding predates sink_token")
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_rejects_non_fp32_sink():
    """The kernels consume fp32 sink logits directly — no implicit cast anywhere
    on the execute path — so a non-fp32 sink token is ineligible up front."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    bad_sink = g.tensor(dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.BFLOAT16, name="bf16sink")
    try:
        o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, sink_token=bad_sink)
    except TypeError:
        pytest.skip("this cuDNN wheel's sdpa() binding predates sink_token")
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_resolve_causal_plus_swa():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        use_causal_mask=True,
        sliding_window_length=128,
    )
    _finish_output(o, dims, strides)
    cfg = _facts(g)
    assert cfg.causal is True
    assert cfg.bottom_right is False
    # cuDNN's sliding_window_length is a length; Frost's swa_window is an offset
    # (length - 1), so 128 maps to 127.
    assert cfg.window_left == 127


@pytest.mark.cpu_only_test
def test_resolve_plain_swa_no_causal():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, sliding_window_length=64)
    _finish_output(o, dims, strides)
    cfg = _facts(g)
    assert cfg.causal is False
    assert cfg.window_left == 63


@pytest.mark.cpu_only_test
def test_resolve_causal_bottom_right():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask_bottom_right=True)
    _finish_output(o, dims, strides)
    cfg = _facts(g)
    assert cfg.causal is True
    assert cfg.bottom_right is True


@pytest.mark.cpu_only_test
def test_resolve_padding_mask_with_seq_len_kv():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_padding_mask=True, seq_len_kv=seq_kv)
    _finish_output(o, dims, strides)
    cfg = _facts(g)
    assert cfg.padded is True
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("materialize", [True, False])
def test_resolve_generate_stats(materialize):
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, stats = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=True)
    _finish_output(o, dims, strides)
    if materialize:
        stats.set_output(True).set_dim((B, H, S, 1)).set_stride((H * S, S, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    cfg = _facts(g)
    assert cfg.wants_stats is materialize
    assert cfg.stats_t is (stats if materialize else None)


@pytest.mark.cpu_only_test
def test_probe_rejects_bottom_right_swa_only():
    # Kernel gap: CAUSAL_BOTTOM_RIGHT requires MASK_CAUSAL; BOTTOM_RIGHT
    # alignment with only a left band has no causal bit.
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        diagonal_band_left_bound=64,
        diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
    )
    _finish_output(o, dims, strides)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_ragged_skv_via_synth_padding():
    # KV tail (S_kv % 128 != 0) with no covering mask: the f16 rows opt into
    # skv_tail_via_padding — the adapter compiles the padded mask against the
    # scalar S_kv (kv_tail_mask, #1425).
    g = _mk_graph()
    s_kv = 300
    q = g.tensor(dim=(B, H, S, D), stride=(S * H * D, D, H * D, 1), data_type=DTYPE, name="q")
    k = g.tensor(dim=(B, H, s_kv, D), stride=(s_kv * H * D, D, H * D, 1), data_type=DTYPE, name="k")
    v = g.tensor(dim=(B, H, s_kv, D), stride=(s_kv * H * D, D, H * D, 1), data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, (B, H, S, D), (S * H * D, D, H * D, 1))
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_probe_accepts_ragged_skv_with_top_left_causal():
    # Top-left causal with S_q <= S_kv provably masks the KV tail columns.
    g = _mk_graph()
    s_kv = 300
    q = g.tensor(dim=(B, H, S, D), stride=(S * H * D, D, H * D, 1), data_type=DTYPE, name="q")
    k = g.tensor(dim=(B, H, s_kv, D), stride=(s_kv * H * D, D, H * D, 1), data_type=DTYPE, name="k")
    v = g.tensor(dim=(B, H, s_kv, D), stride=(s_kv * H * D, D, H * D, 1), data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
    _finish_output(o, (B, H, S, D), (S * H * D, D, H * D, 1))
    assert _sm100_half_owner(g) in _eligible(g)


def _mk_eligible_graph():
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
    _finish_output(o, dims, strides)
    return g


@pytest.mark.cpu_only_test
def test_knob_request_within_domain_keeps_engine_eligible():
    g = _mk_eligible_graph()
    assert _sm100_half_owner(g) in _eligible(g, engines.SdpaFwdKnobs(sched_policy=0, tile_m=128, tile_n=128, cga=4))


@pytest.mark.cpu_only_test
def test_knob_request_outside_domain_rejects_engine():
    # A value no row's domain contains: honored or ineligible, never degraded.
    g = _mk_eligible_graph()
    assert not _eligible(g, engines.SdpaFwdKnobs(sched_policy=99))


def _mk_softmax_precision_graph(precision):
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True, softmax_precision=precision)
    _finish_output(o, dims, strides)
    return g


@pytest.mark.cpu_only_test
def test_softmax_precision_is_an_op_attribute_not_a_knob():
    """sdpa(softmax_precision=) is numerics-changing, so it is a graph FACT the
    capability rows gate on — not a tuning axis an autotuner could pick."""
    import cudnn as _c

    assert "softmax_precision" not in engines.SdpaFwdKnobs.__dataclass_fields__
    # FLOAT is the pipeline every row runs: same eligibility as no request.
    assert _eligible(_mk_softmax_precision_graph(_c.data_type.FLOAT)) == _eligible(_mk_eligible_graph())
    # HALF exists only in the per-tensor-FP8 SM107 arm; a bf16 graph declines everywhere.
    g_half = _mk_softmax_precision_graph(_c.data_type.HALF)
    assert ga.analyze(g_half).softmax_precision == _c.data_type.HALF
    assert not _eligible(g_half)
    # Anything else is a malformed request, reported on the facts.
    g_bad = _mk_softmax_precision_graph(_c.data_type.DOUBLE)
    assert "softmax_precision must be" in (ga.analyze(g_bad).invalid or "")
    assert not _eligible(g_bad)
    # The attribute never reaches the cuDNN backend: a SET value makes the node backend-unlowerable --
    # an explicit FLOAT included (it selects the f32 pipeline ON the python engines; None leaves the
    # engine choice open, as Attention.md documents).
    assert g_half._unlowerable_node() is not None
    assert _mk_softmax_precision_graph(_c.data_type.FLOAT)._unlowerable_node() is not None
    assert _mk_softmax_precision_graph(None)._unlowerable_node() is None
    # serialize() is the backend format, which has no field for the attribute:
    # refused rather than emitted as (and later executed as) the f32 pipeline.
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="serialize"):
        g_half.serialize()


def _mk_prefolded_graph(flag, attn_scale=None):
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    kw = {} if attn_scale is None else {"attn_scale": attn_scale}
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, generate_stats=False, use_causal_mask=True, attn_scale_prefolded=flag, **kw)
    _finish_output(o, dims, strides)
    return g


@pytest.mark.cpu_only_test
def test_attn_scale_prefolded_is_an_op_attribute_not_a_knob(monkeypatch):
    """sdpa(attn_scale_prefolded=True) states a contract on Q (it already carries attn_scale * log2 e,
    the engine applies no softmax scale), so it is a graph FACT the capability rows gate on -- never
    a tuning axis, and never degraded to the scaled chain (that would scale twice)."""
    import dataclasses

    monkeypatch.setattr(ga, "_device_cc", lambda: (10, 7))  # the rows that carry the arm are the cc 10.7 ones
    specs = {s.name: s for s in engines.ENGINE_SPECS}
    assert "attn_scale_prefolded" not in engines.SdpaFwdKnobs.__dataclass_fields__
    g = _mk_prefolded_graph(True)
    facts = _facts(g)
    assert facts.attn_scale_prefolded is True and facts.scale is None and not facts.dynamic_scale
    # Served by the rows claiming the arm for the SELECTED flavor (the cc 10.7 half row at d512 here), by no other.
    served = _eligible(g)
    assert {"sdpa_fwd_sm107_d512_role_split", "sdpa_fwd_sm107_d512_2x2"} <= served
    assert all(specs[n].capabilities.attn_scale_prefolded_d_shapes is not None for n in served), served
    # False is the default: the same eligibility as no request, and the node stays backend-lowerable.
    g_false = _mk_prefolded_graph(False)
    assert ga.analyze(g_false).attn_scale_prefolded is False
    assert _eligible(g_false) == _eligible(_mk_prefolded_graph(None))
    assert g_false._unlowerable_node() is None
    # True: the backend has no field for it -> backend-unlowerable, serialize() refused (as softmax_precision).
    assert g._unlowerable_node() is not None
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="serialize"):
        g.serialize()
    # attn_scale alongside the fold is a malformed request (the scale would be applied twice or dropped).
    g_bad = _mk_prefolded_graph(True, attn_scale=0.1)
    assert "leave attn_scale unset" in (ga.analyze(g_bad).invalid or "")
    assert not _eligible(g_bad)
    # ... keyed on the kwarg being PASSED, not on its value: an explicit 1.0 is still a double-scale request, while
    # an omitted attn_scale (which _extract_facts reports as the backend's 1.0) is the fold's contract.
    assert "leave attn_scale unset" in (ga.analyze(_mk_prefolded_graph(True, attn_scale=1.0)).invalid or "")
    assert ga.analyze(_mk_prefolded_graph(False)).scale == 1.0
    assert "must be a bool" in (ga.analyze(_mk_prefolded_graph("yes")).invalid or "")
    # Bool-likes from config files are coerced on both halves of the contract: 0 is unset (lowerable,
    # same eligibility), 1 is the fold (python engines only).
    g_zero, g_one = _mk_prefolded_graph(0), _mk_prefolded_graph(1)
    assert g_zero._unlowerable_node() is None and ga.analyze(g_zero).attn_scale_prefolded is False
    assert g_one._unlowerable_node() is not None and ga.analyze(g_one).attn_scale_prefolded is True
    # Forward-only: the backward recomputes P from the forward's unscaled contract, so a backward
    # node that sets either attribute is a malformed request (python-only there too, never a pybind
    # TypeError), and no backward row serves it.
    g_bwd = _mk_bwd_graph(attn_scale_prefolded=True)
    assert g_bwd._unlowerable_node() is not None
    assert "forward-only" in (ga.analyze(g_bwd).invalid or "")
    assert not _eligible(g_bwd)
    g_bwd_half = _mk_bwd_graph(softmax_precision=cudnn.data_type.HALF)
    assert g_bwd_half._unlowerable_node() is not None and "forward-only" in (ga.analyze(g_bwd_half).invalid or "")
    # ... while every false-valued default representation leaves a backward graph exactly as it was: lowerable,
    # valid, and with the same eligibility as no attribute at all (the flag is normalized before the check).
    import numpy as np

    plain_bwd = _mk_bwd_graph()
    for falsy in (None, False, 0, np.bool_(False)):
        g_bwd_default = _mk_bwd_graph(attn_scale_prefolded=falsy)
        assert g_bwd_default._unlowerable_node() is None, repr(falsy)
        assert ga.analyze(g_bwd_default).invalid == ga.analyze(plain_bwd).invalid, repr(falsy)
        assert _eligible(g_bwd_default) == _eligible(plain_bwd), repr(falsy)
    assert "must be a bool" in (ga.analyze(_mk_bwd_graph(attn_scale_prefolded="yes")).invalid or "")
    # the forward side accepts the numpy representations the same way
    assert ga.analyze(_mk_prefolded_graph(np.bool_(True))).attn_scale_prefolded is True
    assert ga.analyze(_mk_prefolded_graph(np.bool_(False))).attn_scale_prefolded is False
    # Row claims: the MXFP8 and half rows carry the arm in every flavor; per-tensor FP8 never does (the
    # kernel folds descale_q * descale_k into the softmax scale, so the fold is a contract fork there).
    every = frozenset({(128, 128), (192, 128), (256, 256), (512, 512)})
    assert specs["sdpa_fwd_prefill_sm107"].capabilities.attn_scale_prefolded_d_shapes == every | {(576, 512)}
    assert specs["sdpa_fwd_prefill_sm107_mxfp8"].capabilities.attn_scale_prefolded_d_shapes == every | {(64, 64)}
    fp8 = specs["sdpa_fwd_sm107_d512_fp8_role_split"].capabilities
    assert fp8.attn_scale_prefolded_d_shapes is None
    fp8_facts = ga.SdpaGraphFacts(
        b=B,
        h_q=H,
        h_kv=H,
        s_q=S,
        s_kv=S,
        d_qk=D,
        d_v=D,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.HALF,
        is_fp8=True,
        device_cc=(10, 7),
        causal=True,
        scale=None,
        attn_scale_prefolded=True,
    )
    assert "not wired" in engines.mismatch(fp8, fp8_facts)
    ordinary_fp8 = dataclasses.replace(fp8_facts, attn_scale_prefolded=False, scale=1.0)
    assert engines.mismatch(fp8, ordinary_fp8) is None
    assert "owned by" in engines.mismatch(specs["sdpa_fwd_prefill_sm107_fp8"].capabilities, ordinary_fp8)
    # Routing declines on a claiming row: the paged-KV bodies and the single-CTA half THD legs apply the
    # scale in-kernel (api_dsl._load_sm100_kernel_module), so the fold must never reach them.
    half = specs["sdpa_fwd_sm107_d512_2x2"].capabilities
    assert engines.mismatch(half, facts) is None
    assert "paged" in engines.mismatch(half, dataclasses.replace(facts, has_paged_kv=True))
    thd192 = dataclasses.replace(facts, thd=True, d_qk=192, d_v=128)
    assert engines.mismatch(specs["sdpa_fwd_prefill_sm107"].capabilities, thd192, engines.SdpaFwdKnobs(cga=1)) is not None


@pytest.mark.cpu_only_test
def test_knob_request_lpt_sched_is_in_domain():
    # The SM100 rows advertise all three scheduler policies (the static/CLC
    # remap serves them); an explicit LPT request stays eligible.
    g = _mk_eligible_graph()
    assert _sm100_half_owner(g) in _eligible(g, engines.SdpaFwdKnobs(sched_policy=1))


@pytest.mark.cpu_only_test
def test_knob_request_unsupported_tile_rejects_engine():
    g = _mk_eligible_graph()
    assert not _eligible(g, engines.SdpaFwdKnobs(tile_n=64))


@pytest.mark.cpu_only_test
def test_knob_request_unsupported_q_tile_rejects_engine():
    g = _mk_eligible_graph()
    assert not _eligible(g, engines.SdpaFwdKnobs(tile_m=32))


@pytest.mark.cpu_only_test
def test_knob_request_wrong_vocabulary_rejects_engine():
    # A different op's knob object must not silently pass.
    g = _mk_eligible_graph()
    assert not _eligible(g, object())


@pytest.mark.cpu_only_test
def test_knob_request_none_fields_are_no_preference():
    g = _mk_eligible_graph()
    assert _sm100_half_owner(g) in _eligible(g, engines.SdpaFwdKnobs())


def _mk_gqa_graph(h_q, h_kv, d=128):
    """Causal GQA graph (BSHD-physical strides) for the pack_gqa knob tests."""
    g = _mk_graph()
    dims_q, strides_q = (B, h_q, S, d), (S * h_q * d, d, h_q * d, 1)
    dims_kv, strides_kv = (B, h_kv, S, d), (S * h_kv * d, d, h_kv * d, 1)
    q = g.tensor(dim=dims_q, stride=strides_q, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims_kv, stride=strides_kv, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims_kv, stride=strides_kv, data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
    _finish_output(o, dims_q, strides_q)
    return g


@pytest.mark.cpu_only_test
def test_knob_request_pack_gqa_eligible_on_gqa():
    # The f16 SM100 rows declare pack_gqas={False, True}; a dense GQA graph
    # with a power-of-2 group admits the packed request.
    g = _mk_gqa_graph(8, 2)
    assert _sm100_half_owner(g) in _eligible(g, engines.SdpaFwdKnobs(pack_gqa=True))


@pytest.mark.cpu_only_test
def test_knob_request_pack_gqa_on_mha_is_identity():
    # MHA: G == 1 compiles the identity (bit-exact unpacked fold), so an
    # explicit pack_gqa=True is honorable and the engine stays eligible.
    g = _mk_eligible_graph()
    assert _sm100_half_owner(g) in _eligible(g, engines.SdpaFwdKnobs(pack_gqa=True))


@pytest.mark.cpu_only_test
def test_knob_request_pack_gqa_no_pow2_group_packs_whole_on_the_single_q_tile_only():
    # GQA ratios 3 and 5 share no factor with tile_m (128): only the D128 single-Q
    # decode tile packs them, whole (dead tail rows); every other owner declines.
    for h_q, h_kv in ((6, 2), (10, 2)):
        assert _eligible(_mk_gqa_graph(h_q, h_kv), engines.SdpaFwdKnobs(pack_gqa=True)) == {"sdpa_fwd_sm100_d128_single_q"}


@pytest.mark.cpu_only_test
def test_knob_request_pack_gqa_partial_group_on_wired_flavors_only():
    # Partial PackGQA (Capabilities.pack_gqa_partial_d_shapes): a ratio that
    # shares a factor with tile_m but does not divide it packs that factor on
    # the d128 and d256 f16 flavors (G=12 -> 4 heads per row group, G=6 -> 2) ...
    for h_q, h_kv in ((24, 2), (12, 2)):
        assert _sm100_half_owner(_mk_gqa_graph(h_q, h_kv)) in _eligible(_mk_gqa_graph(h_q, h_kv), engines.SdpaFwdKnobs(pack_gqa=True))
        assert "sdpa_fwd_sm100_d256_lookahead" in _eligible(_mk_gqa_graph(h_q, h_kv, d=256), engines.SdpaFwdKnobs(pack_gqa=True))
    # ... while the d512 flavor keeps the full-ratio contract (its kernel packs
    # HEADS_PER_TILE = G), so the same request is declined there.
    assert not _eligible(_mk_gqa_graph(24, 2, d=512), engines.SdpaFwdKnobs(pack_gqa=True))
    assert _sm100_half_owner(_mk_gqa_graph(32, 2, d=512)) in _eligible(_mk_gqa_graph(32, 2, d=512), engines.SdpaFwdKnobs(pack_gqa=True))
    # A group larger than the tile (256/1 MQA) packs the whole tile (p = 128,
    # two packed heads per KV head) on the partial flavors; declined on d512.
    assert _sm100_half_owner(_mk_gqa_graph(256, 1)) in _eligible(_mk_gqa_graph(256, 1), engines.SdpaFwdKnobs(pack_gqa=True))
    assert not _eligible(_mk_gqa_graph(256, 1, d=512), engines.SdpaFwdKnobs(pack_gqa=True))


@pytest.mark.cpu_only_test
def test_pack_gqa_partial_d_shapes_in_lockstep_with_the_adapter():
    # The standalone adapter (api_dsl.SdpaFwdDslSm100.check_support) mirrors
    # Capabilities.pack_gqa_partial_d_shapes as a module tuple because the
    # adapter has no engine row in hand when it validates a knob request.  Pin
    # the two together so the gate cannot drift: the f16 SM100 row declares
    # exactly the adapter's flavors. Native SM107 admits D64, paged D192/V128, D512 and D576/V512;
    # native SM107 D128 uses a shared route predicate because dense CGA1 still
    # requires whole groups. Native SM90 D128/D256/D512 and exact paged D576/V512 admit gcd-based subgroups.
    # SM120 wide half flavors admit larger groups as subgroups; quantized gates are unchanged.
    from cudnn.sdpa.fwd.api_dsl import _SM100_PARTIAL_PACK_GQA_FLAVORS

    by_name = {s.name: s.capabilities for s in engines.ENGINE_SPECS}
    assert by_name[engines.engine_name()].pack_gqa_partial_d_shapes == frozenset(_SM100_PARTIAL_PACK_GQA_FLAVORS)
    assert frozenset(_SM100_PARTIAL_PACK_GQA_FLAVORS) == frozenset({(128, 128), (256, 256), (576, 512)})
    native_sm107 = engines.engine_name(arch="sm107")
    assert by_name[native_sm107].pack_gqa_partial_d_shapes == frozenset({(64, 64), (192, 128), (512, 512), (576, 512)})
    native_sm90 = "sdpa_fwd_sm90_f16_three_wg"
    assert by_name[native_sm90].pack_gqa_partial_d_shapes == frozenset({(128, 128), (256, 256), (512, 512), (576, 512)})
    # The SM90 batch-invariant class runs the three-WG body, so it packs as that row does.
    sm90_bi = "sdpa_fwd_sm90_bi"
    assert by_name[sm90_bi].pack_gqa_partial_d_shapes == by_name[native_sm90].pack_gqa_partial_d_shapes
    # The SM100 class runs the single-Q body, so it packs as that row does.
    sm100_bi = "sdpa_fwd_sm100_bi"
    assert by_name[sm100_bi].pack_gqa_partial_d_shapes == by_name["sdpa_fwd_sm100_d128_single_q"].pack_gqa_partial_d_shapes
    assert by_name["sdpa_fwd_sm100_bi_lookahead"].pack_gqa_partial_d_shapes == by_name["sdpa_fwd_sm100_d256_lookahead"].pack_gqa_partial_d_shapes
    # The Rubin class's D256 placement runs the same lookahead body.
    assert by_name["sdpa_fwd_sm107_bi_lookahead"].pack_gqa_partial_d_shapes == by_name["sdpa_fwd_sm100_bi_lookahead"].pack_gqa_partial_d_shapes
    assert by_name["sdpa_fwd_sm100_bi_multi_q"].pack_gqa_partial_d_shapes == by_name["sdpa_fwd_sm100_d128_multi_q"].pack_gqa_partial_d_shapes
    # The Rubin class runs the shared single-Q body, so it packs as that row does.
    sm107_bi = "sdpa_fwd_sm107_bi"
    assert by_name[sm107_bi].pack_gqa_partial_d_shapes == by_name["sdpa_fwd_sm107_shared_single_q"].pack_gqa_partial_d_shapes
    # The SM120 class runs the general body, so it packs as that row does.
    sm120_bi = "sdpa_fwd_sm120_bi"
    assert by_name[sm120_bi].pack_gqa_partial_d_shapes == by_name["sdpa_fwd_sm120_f16_general"].pack_gqa_partial_d_shapes
    native_sm120 = engines.engine_name(arch="sm120")
    assert by_name[native_sm120].pack_gqa_partial_d_shapes == frozenset({(512, 512), (576, 512)})
    assert by_name["sdpa_fwd_sm120_d512_paired"].pack_gqa_partial_d_shapes == frozenset({(512, 512), (576, 512)})
    assert by_name["sdpa_fwd_sm100_d256_lookahead"].pack_gqa_partial_d_shapes == frozenset({(256, 256)})
    assert by_name["sdpa_fwd_sm100_d512_2x2"].pack_gqa_partial_d_shapes == frozenset({(576, 512)})
    assert by_name["sdpa_fwd_sm100_d512_role_split"].pack_gqa_partial_d_shapes is None
    assert by_name["sdpa_fwd_sm107_d512_role_split"].pack_gqa_partial_d_shapes is None
    assert by_name["sdpa_fwd_sm107_d512_2x2"].pack_gqa_partial_d_shapes == frozenset({(512, 512), (576, 512)})
    small_half_owners = ("sdpa_fwd_sm100_d128_multi_q", "sdpa_fwd_sm100_d128_single_q", "sdpa_fwd_sm100_d64_quadrant")
    for name, shapes in zip(small_half_owners, ({(128, 128)}, {(128, 128)}, set())):
        caps = by_name[name]
        # A fixed owner may inherit shared feature declarations, but only its
        # own head shapes can reach that feature's admission check.
        assert caps.pack_gqa_partial_d_shapes & caps.d_shapes == shapes
    sm107_half_owners = tuple(s.name for s in engines.ENGINE_SPECS if s.capabilities.implementation in engines._SM107_HALF_IMPLEMENTATIONS)
    for name in sm107_half_owners:
        assert by_name[name].pack_gqa_partial_d_shapes == by_name[native_sm107].pack_gqa_partial_d_shapes
    no_partial_owners = ("sdpa_fwd_sm100_d192_multi_q", "sdpa_fwd_sm100_bi_quad", "sdpa_fwd_sm107_bi_quad")
    for name in no_partial_owners:
        assert by_name[name].pack_gqa_partial_d_shapes == frozenset()
    others = {
        name: caps.pack_gqa_partial_d_shapes
        for name, caps in by_name.items()
        if name
        not in (
            engines.engine_name(),
            "sdpa_fwd_sm100_d256_lookahead",
            "sdpa_fwd_sm100_bi_lookahead",
            "sdpa_fwd_sm100_bi_multi_q",
            "sdpa_fwd_sm107_bi_lookahead",
            "sdpa_fwd_sm107_bi_swap",
            "sdpa_fwd_sm100_d512_2x2",
            native_sm107,
            "sdpa_fwd_sm107_d512_2x2",
            native_sm90,
            sm90_bi,
            sm100_bi,
            sm107_bi,
            sm120_bi,
            native_sm120,
            "sdpa_fwd_sm120_d512_paired",
            *small_half_owners,
            *sm107_half_owners,
            *no_partial_owners,
            "sdpa_fwd_sm120_d256_all_compute",
            "sdpa_fwd_sm120_decode_key_group",
            "sdpa_fwd_sm120_f16_general",
        )
    }
    assert all(v is None for v in others.values()), others


@pytest.mark.cpu_only_test
def test_capabilities_positional_prefix_is_append_only():
    # Capabilities evolves APPEND-ONLY (the contract stated above
    # pack_gqa_d_shapes): a positional construction written against an older
    # field order must keep binding the same fields.  Prove it the way it
    # breaks -- construct positionally in the pre-partial-PackGQA order with
    # thd_padded_stats=True and check nothing rebinds (inserted mid-class, the
    # True landed on pack_gqa_partial_d_shapes, thd_padded_stats fell back to
    # False and the flavor membership test raised TypeError on a bool) -- then
    # pin the legacy tail and the new field's place after it.
    import dataclasses

    fields = {f.name: f for f in dataclasses.fields(engines.Capabilities)}
    names = list(fields)
    required = {"sm_lo": 100, "sm_hi": 100, "phase": "prefill", "d_shapes": frozenset({(128, 128)})}

    def legacy_value(name):
        f = fields[name]
        if name == "thd_padded_stats":
            return True
        if f.default is not dataclasses.MISSING:
            return f.default
        if f.default_factory is not dataclasses.MISSING:
            return f.default_factory()
        return required[name]

    appended = (
        "pack_gqa_partial_d_shapes",
        "paged_d_shapes",
        "thd_pack_gqa_d_shapes",
        "zero_scale",
        "attn_scale_prefolded_d_shapes",
        "score_stats_d_shapes",
        "dense_only_d_shapes",
        "bias_d_shapes",
        "bias_io_dtype_only",
        "kv_mask",
        "kv_mask_dtypes",
        "tile_ns_by_d_shape",
        "pack_gqa_requires_divisible",
        "thd_excluded_d_shapes",
    )
    legacy_order = (
        "sm_lo",
        "sm_hi",
        "phase",
        "d_shapes",
        "d_pad_multiple",
        "thd_d_shapes",
        "d_envelope_floors",
        "dtypes",
        "is_mxfp8",
        "is_fp8",
        "out_dtypes",
        "o_block_scales",
        "bias",
        "dropout",
        "score_mod",
        "paged_kv",
        "alibi",
        "block_mask",
        "rng_dump",
        "score_max",
        "score_sum_exp",
        "dynamic_scale",
        "unfuse_fma",
        "stats_log2",
        "seq_q_trim",
        "right_band_widening",
        "causal",
        "bottom_right",
        "swa",
        "padded",
        "sink",
        "sink_dtypes",
        "stats",
        "lse_optional",
        "thd",
        "cu_seq_len",
        "padded_stats",
        "decode",
        "single_wave_only",
        "skv_tail_via_padding",
        "layouts",
        "skv_tile",
        "sched_policies",
        "tile_ms",
        "tile_ns",
        "cgas",
        "sched_policies_by_d_shape",
        "cgas_by_d_shape",
        "split_cgas_by_d_shape",
        "pack_gqas",
        "split_kv_supported",
        "split_d_shapes",
        "softmax_precisions",
        "pack_gqa_d_shapes",
        "thd_padded_stats",
        "epilogue_gate",
        "epilogue_gate_d_shapes",
        "epilogue_gate_dtypes",
    )
    assert names[: len(legacy_order)] == list(legacy_order), names
    caps = engines.Capabilities(*[legacy_value(n) for n in legacy_order])
    assert caps.thd_padded_stats is True
    assert caps.dense_cu_seq_len is False
    assert names.index("dense_cu_seq_len") > names.index("cluster_reduces")
    assert caps.pack_gqa_partial_d_shapes is None
    assert caps.paged_d_shapes is None
    assert caps.thd_pack_gqa_d_shapes == frozenset()
    assert caps.score_stats_d_shapes is None
    assert caps.dense_only_d_shapes == frozenset()
    assert caps.bias_d_shapes is None and caps.bias_io_dtype_only is False and caps.kv_mask is False and caps.kv_mask_dtypes == frozenset()
    assert caps.tile_ns_by_d_shape == ()
    assert caps.pack_gqa_requires_divisible is True
    assert caps.zero_scale is False
    assert caps.attn_scale_prefolded_d_shapes is None
    assert caps.tile_ms_by_d_shape == ()
    assert caps.epilogue_gate is False
    assert engines.pack_gqa_partial(caps, ga.SdpaGraphFacts(d_qk=128, d_v=128)) is False

    legacy_tail = ["pack_gqa_d_shapes", "thd_padded_stats", "epilogue_gate", "epilogue_gate_d_shapes", "epilogue_gate_dtypes"]
    start = names.index("pack_gqa_d_shapes")
    assert names[start : start + len(legacy_tail)] == legacy_tail, names[start:]
    # ... and every later field is appended after it, in the order it landed (the zero-scale and pre-folded-scale fields,
    # then the resident-bias / kv_mask fields of the Rubin small tiles and their per-shape TILE_N domain, then the PackGQA
    # divisibility rule). The canonical band set and independent-pool capability are appended in that order.
    first_appended = start + len(legacy_tail)
    assert names[first_appended : first_appended + len(appended)] == list(appended), names[start:]
    # Pin this historical segment while permitting future fields after it.
    band_start = names.index("band")
    band_segment = ["band", "independent_paged_pool_counts", "warp_spec_cfgs"]
    assert names[band_start : band_start + len(band_segment)] == band_segment, names[band_start:]
    assert caps.warp_spec_cfgs == frozenset({0})
    # The per-d-shape Q tile domain is appended after warp_spec_cfgs. Pin its own segment, permitting future fields after
    # it.
    flavor_start = names.index("tile_ms_by_d_shape")
    flavor_segment = ["tile_ms_by_d_shape"]
    assert flavor_start > names.index("warp_spec_cfgs"), names
    assert names[flavor_start : flavor_start + len(flavor_segment)] == flavor_segment, names[flavor_start:]

    # Positional construction in the PRE-BAND order (every row's spelling before the canonical model landed) still binds every
    # field, and the appended band set is DERIVED from those flags rather than shadowing them.  The row built here carries the
    # pre-band defaults, so its claim is unmasked-only.
    pre_band_order = names[: names.index("band")]
    pre_band = engines.Capabilities(*[legacy_value(n) for n in pre_band_order])
    assert pre_band.sm_lo == 100 and pre_band.d_shapes == frozenset({(128, 128)})
    assert pre_band.causal is False and pre_band.swa is False
    assert pre_band.band == band.BandSupport.unmasked_only()

    # ... and the row's claim is exactly the legacy flags' mapping (the normalization layer is one-directional: flags in,
    # canonical set out).
    assert pre_band.band == band.BandSupport.from_legacy_flags(
        causal=pre_band.causal,
        bottom_right=pre_band.bottom_right,
        swa=pre_band.swa,
        right_band_widening=pre_band.right_band_widening,
    )

    bwd_names = [f.name for f in dataclasses.fields(bwd_engines.Capabilities)]
    bwd_start = bwd_names.index("bottom_right_s_q_multiple")
    assert bwd_names[bwd_start : bwd_start + 8] == [
        "bottom_right_s_q_multiple",
        "thd_head_stride",
        "zero_scale",
        "thd_ragged_offsets",
        "compact_bshd",
        "declaration_check",
        "independent_head_dims",
        "band",
    ], bwd_names
    assert bwd_names[bwd_start + 8 : bwd_start + 10] == ["thd_tile_ms", "thd_tile_ns"], bwd_names


# ---------------------------------------------------------------------------------------------------------------------------------
# The forward bias and the per-key kv_mask: what the ANALYZER accepts as facts and rejects as malformed (``invalid``), and the typed
# declines of the one row that serves them (the Rubin f16/bf16 32- / 64-wide tiles) against every other row.  GPU-free.
# ---------------------------------------------------------------------------------------------------------------------------------

_SM107_F16_ROW = "sdpa_fwd_sm107_d128_multi_q"
_SM107_PAIR_ROW = "sdpa_fwd_sm107_small_batch_pair"


def _mk_small_d_graph(d: int = 32, *, s_q: int = 256, s_kv: int = 256, dtype=cudnn.data_type.BFLOAT16, bias=None, kv_mask=None, **sdpa_kwargs):
    """A dense (B, H, S, d) forward graph at a small head dim with an optional ``bias`` / ``kv_mask`` tensor spec
    (``(dims, strides, data_type)``); the O geometry is set directly (``_finish_output``)."""
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    dims_q, dims_kv = (B, H, s_q, d), (B, H, s_kv, d)
    q = g.tensor(dim=dims_q, stride=(s_q * H * d, d, H * d, 1), data_type=dtype, name="q")
    k = g.tensor(dim=dims_kv, stride=(s_kv * H * d, d, H * d, 1), data_type=dtype, name="k")
    v = g.tensor(dim=dims_kv, stride=(s_kv * H * d, d, H * d, 1), data_type=dtype, name="v")
    kw = dict(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, **sdpa_kwargs)
    if bias is not None:
        kw["bias"] = g.tensor(dim=bias[0], stride=bias[1], data_type=bias[2], name="bias")
    if kv_mask is not None:
        kw["kv_mask"] = g.tensor(dim=kv_mask[0], stride=kv_mask[1], data_type=kv_mask[2], name="kv_mask")
    o, _ = g.sdpa(**kw)
    _finish_output(o, dims_q, (s_q * H * d, d, H * d, 1), dtype=dtype)
    return g


def _compact(dims):
    """Compact (row-major) strides of ``dims``."""
    st, acc = [], 1
    for n in reversed(dims):
        st.append(acc)
        acc *= n
    return tuple(reversed(st))


_BIAS_ACCEPT = {
    "per_head [1, H, S, S]": ((1, H, S, S), _compact((1, H, S, S))),
    "per_batch_head [B, H, S, S]": ((B, H, S, S), _compact((B, H, S, S))),
    "head_broadcast [1, 1, S, S]": ((1, 1, S, S), _compact((1, 1, S, S))),
    "batch_head_broadcast [B, 1, S, S]": ((B, 1, S, S), _compact((B, 1, S, S))),
    # one row shared by every query: TransformerEngine's 111s post-scale bias and a per-batch key padding bias
    "key_row [1, 1, 1, S]": ((1, 1, 1, S), _compact((1, 1, 1, S))),
    "per_batch_key_row [B, 1, 1, S]": ((B, 1, 1, S), _compact((B, 1, 1, S))),
    "per_batch_head_key_row [B, H, 1, S]": ((B, H, 1, S), _compact((B, H, 1, S))),
    # the strided OUTER axes: a [B, S_q, H, S_kv]-physical bias (the head stride below the row stride) and a padded row stride
    "outer_permuted [B, S_q, H, S_kv]-physical": ((B, H, S, S), (S * H * S, S, H * S, 1)),
    "padded_row_stride": ((1, H, S, S), (H * S * (S + 64), S * (S + 64), S + 64, 1)),
}


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", list(_BIAS_ACCEPT))
def test_fwd_bias_is_described_as_facts_in_every_broadcast_form_and_outer_layout(name):
    """The analyzer DESCRIBES a well-formed forward bias (every broadcast form, any outer stride order, a padded row
    stride) -- dims, strides and dtype as facts, never a judgment; a permuted outer layout is a fact the rows judge, not a
    reshape the analyzer performs."""
    dims, strides = _BIAS_ACCEPT[name]
    facts = _facts(_mk_small_d_graph(bias=(dims, strides, cudnn.data_type.BFLOAT16)))
    assert facts.has_bias and facts.bias_dim == dims and facts.bias_stride == strides and facts.bias_dtype == cudnn.data_type.BFLOAT16
    assert facts.bias_t is not None


_BIAS_REJECT = {
    "rank_3": ((H, S, S), _compact((H, S, S))),
    "rank_5": ((1, 1, H, S, S), _compact((1, 1, H, S, S))),
    "wrong_s_kv": ((1, H, S, S // 2), _compact((1, H, S, S // 2))),
    "wrong_s_q": ((1, H, S // 2, S), _compact((1, H, S // 2, S))),
    "batch_not_1_or_B": ((B + 1, H, S, S), _compact((B + 1, H, S, S))),
    "heads_not_1_or_H": ((1, H - 1, S, S), _compact((1, H - 1, S, S))),
}


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", list(_BIAS_REJECT))
def test_fwd_bias_of_another_rank_or_score_extent_is_invalid_for_every_engine(name):
    """A forward bias that is not ``[1|B, 1|H_q, 1|S_q, S_kv]`` is malformed for EVERY engine (plan risk 9: the validation the graph
    layer lacked): ``invalid`` names the bias, and no FROST row is eligible."""
    dims, strides = _BIAS_REJECT[name]
    g = _mk_small_d_graph(bias=(dims, strides, cudnn.data_type.BFLOAT16))
    facts = ga.analyze(g)
    assert facts is not None and facts.invalid is not None and "bias" in facts.invalid, (name, facts.invalid)
    assert not _eligible(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "dtype_name, dt",
    [("bool", cudnn.data_type.BOOLEAN), ("bf16", cudnn.data_type.BFLOAT16), ("fp32", cudnn.data_type.FLOAT), ("fp16", cudnn.data_type.HALF)],
)
def test_kv_mask_is_described_with_its_dtype_and_makes_the_node_python_only(dtype_name, dt):
    """``kv_mask`` is a python-only ``sdpa`` input: described with dims / strides / dtype (BOOLEAN = the bit word; a 16-bit or
    fp32 tensor = the additive per-key vector) and the node is python-engines-only once bound (the backend has no field); it is
    the ONE python-only ``sdpa`` input registered, and a graph without it reads ``has_kv_mask`` False."""
    from cudnn import _pygraph

    assert _pygraph._CAPTURED_OPS["sdpa"]["python_only_in_kwargs"] == ("kv_mask", "descale_k", "descale_v", "key_mask", "block_descale_k", "block_descale_v")
    assert _facts(_mk_small_d_graph()).has_kv_mask is False
    for dims in ((B, 1, 1, S), (1, 1, 1, S)):
        g = _mk_small_d_graph(kv_mask=(dims, _compact(dims), dt))
        assert g._unlowerable_node() is not None
        facts = _facts(g)
        assert facts.has_kv_mask and facts.kv_mask_dim == dims and facts.kv_mask_dtype == dt and facts.kv_mask_stride[3] == 1
    # a padded batch stride is a fact too (the rows judge its alignment)
    facts = _facts(_mk_small_d_graph(kv_mask=((B, 1, 1, S), (S + 64, S + 64, S + 64, 1), dt)))
    assert facts.kv_mask_stride[0] == S + 64


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dims", [(B, 1, 1, S // 2), (B, H, 1, S), (B, 1, S, S), (B + 1, 1, 1, S), (B, S)], ids=["s_kv", "heads", "rows", "batch", "rank2"])
def test_kv_mask_of_another_shape_is_invalid(dims):
    g = _mk_small_d_graph(kv_mask=(dims, _compact(dims), cudnn.data_type.BOOLEAN))
    facts = ga.analyze(g)
    assert facts is not None and facts.invalid is not None and "kv_mask" in facts.invalid, facts.invalid


def _sm107_f16_caps():
    return {s.name: s.capabilities for s in engines.ENGINE_SPECS}[_SM107_F16_ROW]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "name, bias, kv_mask, reason",
    [
        ("fp32 bias on the io-dtype-only row", ((1, H, S, S), _compact((1, H, S, S)), cudnn.data_type.FLOAT), None, "bias dtype"),
        ("non-16-byte outer bias stride", ((1, H, S, S), (H * S * (S + 4), S * (S + 4), S + 4, 1), cudnn.data_type.BFLOAT16), None, "16-byte"),
        ("bias key dim not contiguous", ((1, H, S, S), (H * S * S, S * S, 1, S), cudnn.data_type.BFLOAT16), None, "contiguous"),
        ("kv_mask key dim not contiguous", None, ((B, 1, 1, S), (S, S, S, 2), cudnn.data_type.BOOLEAN), "contiguous"),
        ("fp16 additive kv_mask on a bf16 graph", None, ((B, 1, 1, S), _compact((B, 1, 1, S)), cudnn.data_type.HALF), "Q/K/V dtype"),
        ("additive kv_mask batch stride not 16-byte", None, ((B, 1, 1, S), (S + 4, S + 4, S + 4, 1), cudnn.data_type.BFLOAT16), "16-byte"),
        ("int8 kv_mask", None, ((B, 1, 1, S), _compact((B, 1, 1, S)), cudnn.data_type.INT8), "kv_mask dtype"),
    ],
)
def test_sm107_small_tile_row_declines_the_bias_and_kv_mask_typed(monkeypatch, name, bias, kv_mask, reason):
    """Every decline of the serving row is TYPED (a reason string from ``mismatch``), and no other FROST row picks the graph up
    (an fp32 bias is a typed decline on these rows -- plan D-5; the backend may serve it, the kv_mask forms nobody else)."""
    _rubin(monkeypatch)
    g = _mk_small_d_graph(bias=bias, kv_mask=kv_mask)
    facts = _facts(g)
    why = engines.mismatch(_sm107_f16_caps(), facts)
    assert why is not None and reason in why, (name, why)
    assert not _eligible(g), name


@pytest.mark.cpu_only_test
def test_sm107_small_tile_row_accepts_the_bias_and_kv_mask_in_their_served_forms(monkeypatch):
    """The accept side of the same row: every broadcast form, the permuted / padded outer bias layouts, the bool word and the
    additive bf16 / fp32 vectors (with a 16-byte padded batch stride), alone and together."""
    _rubin(monkeypatch)
    caps = _sm107_f16_caps()
    for name, (dims, strides) in _BIAS_ACCEPT.items():
        g = _mk_small_d_graph(bias=(dims, strides, cudnn.data_type.BFLOAT16))
        assert engines.mismatch(caps, _facts(g)) is None, name
        assert _SM107_F16_ROW in _eligible(g), name
    for dt in (cudnn.data_type.BOOLEAN, cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT):
        for strides in (_compact((B, 1, 1, S)), (S + 64, S + 64, S + 64, 1)):
            g = _mk_small_d_graph(kv_mask=((B, 1, 1, S), strides, dt))
            assert engines.mismatch(caps, _facts(g)) is None, (dt, strides)
            assert _eligible(g) == {_SM107_F16_ROW}, (dt, strides)
    g = _mk_small_d_graph(
        bias=((1, H, S, S), _compact((1, H, S, S)), cudnn.data_type.BFLOAT16), kv_mask=((B, 1, 1, S), _compact((B, 1, 1, S)), cudnn.data_type.BFLOAT16)
    )
    assert _eligible(g) == {_SM107_F16_ROW, _SM107_PAIR_ROW}, "both fixed work items serve this broadcast bias"
    # The fp32 vector WITH the bias: its 128-wide rendering spills on the softmax role (MEASURED -- the rendering pins of
    # test_sdpa_bias_tile_n_additive_sm107.py), so the form is served at TILE_N 64 only: the knob-less probe accepts (the heuristics pick
    # 64 for it, heuristics._resident_arm_tile_n), the TILE_N 64 knob accepts, an EXPLICIT 128 is a typed decline naming the two routes.
    g = _mk_small_d_graph(
        bias=((1, H, S, S), _compact((1, H, S, S)), cudnn.data_type.BFLOAT16), kv_mask=((B, 1, 1, S), _compact((B, 1, 1, S)), cudnn.data_type.FLOAT)
    )
    assert engines.mismatch(caps, _facts(g)) is None
    assert _eligible(g) == {_SM107_F16_ROW, _SM107_PAIR_ROW}
    assert engines.mismatch(caps, _facts(g), engines.SdpaFwdKnobs(tile_n=64)) is None
    why = engines.mismatch(caps, _facts(g), engines.SdpaFwdKnobs(tile_n=128))
    assert why is not None and "TILE_N 64" in why and "fp32" in why, why
    from cudnn.sdpa.fwd import heuristics as heur

    spec = next(s for s in engines.ENGINE_SPECS if s.name == _SM107_F16_ROW)
    assert heur._resident_arm_tile_n(spec, _facts(g), 128) == 64, "the heuristics' pick for the form"
    plain = _mk_small_d_graph(bias=((1, H, S, S), _compact((1, H, S, S)), cudnn.data_type.BFLOAT16))
    assert (
        heur._resident_arm_tile_n(spec, _facts(plain), 128) == 128
    ), "a bias alone at two kv tiles keeps the wide tile on the 32-wide tile (its one-batch-entry item streams there)"
    one_tile = _mk_small_d_graph(s_q=128, s_kv=128, bias=((1, H, 128, 128), _compact((1, H, 128, 128)), cudnn.data_type.BFLOAT16))
    assert (
        heur._resident_arm_tile_n(spec, _facts(one_tile), 128) == 64
    ), "a bias alone at one kv tile takes the narrow tile (the measured width table: +24..+35 %)"
    # A Q/K/V/O layout the prepared launch cannot bind zero-copy (a 72-byte head stride) with a resident-arm operand bound: the row
    # declines at plan time (the staging-copy executor carries neither the bias nor the kv_mask -- it used to fail at EXECUTE time).
    g = _mk_small_d_graph(kv_mask=((B, 1, 1, S), _compact((B, 1, 1, S)), cudnn.data_type.BOOLEAN))
    f = _facts(g)
    assert engines._resident_arm_layout_decline(f) is None, "a compact BSHD-physical graph binds without a copy"
    d, dt = 32, cudnn.data_type.BFLOAT16
    pad = cudnn.pygraph(io_data_type=dt, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    st = (S * H * (d + 4), d + 4, H * (d + 4), 1)  # a head stride of d + 4 bf16 = 72 bytes: BSHD-physical, not a 16-byte multiple
    pq = pad.tensor(dim=(B, H, S, d), stride=st, data_type=dt, name="q")
    pk = pad.tensor(dim=(B, H, S, d), stride=st, data_type=dt, name="k")
    pv = pad.tensor(dim=(B, H, S, d), stride=st, data_type=dt, name="v")
    pm = pad.tensor(dim=(B, 1, 1, S), stride=_compact((B, 1, 1, S)), data_type=cudnn.data_type.BOOLEAN, name="kv_mask")
    po, _ = pad.sdpa(name="s", q=pq, k=pk, v=pv, attn_scale=0.1, generate_stats=False, kv_mask=pm)
    _finish_output(po, (B, H, S, d), (S * H * d, d, H * d, 1), dtype=dt)
    why = engines.mismatch(caps, _facts(pad))
    assert why is not None and "q:" in why and "16-byte" in why, why


@pytest.mark.cpu_only_test
def test_additive_kv_mask_needs_a_whole_granule_extent(monkeypatch):
    """An additive vector is read as 16-byte granules: S_kv % 8 != 0 is a typed decline for it while the bool word (byte loads,
    an in-range clamp per key) serves the same S_kv."""
    _rubin(monkeypatch)
    caps = _sm107_f16_caps()
    s = 100
    add = _mk_small_d_graph(s_q=s, s_kv=s, kv_mask=((B, 1, 1, s), _compact((B, 1, 1, s)), cudnn.data_type.BFLOAT16))
    why = engines.mismatch(caps, _facts(add))
    assert why is not None and "% 8" in why, why
    word = _mk_small_d_graph(s_q=s, s_kv=s, kv_mask=((B, 1, 1, s), _compact((B, 1, 1, s)), cudnn.data_type.BOOLEAN))
    assert engines.mismatch(caps, _facts(word)) is None


@pytest.mark.cpu_only_test
def test_tile_n_knob_domain_is_per_flavor_on_the_sm107_f16_row(monkeypatch):
    """The TILE_N knob: 64 and 128 on the 32- / 64-wide tiles (``tile_ns_by_d_shape``), 64 and 128 on the native d128 prefill rendering of the
    same file; 256 is outside every flavor's domain (refused by the TMEM predicate at two sub-tiles) -- a typed decline, never
    a silently degraded width."""
    _rubin(monkeypatch)
    caps = _sm107_f16_caps()
    for d, ok in ((32, {64, 128}), (64, {64, 128}), (128, {64, 128})):
        g = _mk_small_d_graph(d=d)
        facts = _facts(g)
        assert engines.effective_tile_ns(caps, facts) == frozenset(ok), d
        for tile_n in (64, 128, 256):
            why = engines.mismatch(caps, facts, engines.SdpaFwdKnobs(tile_n=tile_n))
            assert (why is None) == (tile_n in ok), (d, tile_n, why)
            if why is not None:
                assert "tile_n" in why
    assert min(caps.tile_ns) == 128, "the heuristics' default width stays 128 (min of the row-wide floor)"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("policy", [0, 1])
def test_rubin_d192_unsplit_cta_does_not_require_split_workspace_bound(monkeypatch, dtype, policy):
    from dataclasses import replace
    from types import SimpleNamespace

    _rubin(monkeypatch)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm107_shared_single_q")
    facts = ga.SdpaGraphFacts(
        b=4096,
        h_q=32,
        h_kv=8,
        s_q=128,
        s_kv=65536,
        d_qk=192,
        d_v=128,
        dtype=dtype,
        dtype_o=dtype,
        causal=True,
        bottom_right=True,
        padded=True,
        thd=True,
        device_cc=(10, 7),
        shape_overrides=True,
    )
    unsplit = engines.SdpaFwdKnobs(cga=1, split_kv=1, tile_n=128, pack_gqa=False, sched_policy=policy)
    assert engines.mismatch(caps, facts, unsplit) is None
    pair_caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d192_multi_q")
    assert engines.mismatch(pair_caps, facts, replace(unsplit, cga=2)) is None
    assert engines.mismatch(caps, facts, replace(unsplit, cga=2)) is not None
    # No partial workspace is needed by the unsplit plan. Split plans still
    # require the caller's bound, and unrelated unsupported features stay out.
    assert not engines.thd_split_domain(caps, facts)
    assert engines.mismatch(caps, facts, replace(unsplit, split_kv=2)) is not None
    for unsupported in (
        replace(facts, has_epilogue_gate=True),
        replace(facts, stats_t=SimpleNamespace(ragged_offset=None)),
    ):
        assert engines.mismatch(caps, unsupported, unsplit) is not None
    bounded = replace(facts, max_total_seq_len_q=128)
    assert engines.thd_split_domain(caps, bounded)
    assert engines.mismatch(caps, bounded, unsplit) is None
    assert facts.max_total_seq_len_q is None and facts.shape_overrides


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("h_q,h_kv", [(32, 8), (48, 8), (96, 8), (256, 1)])
def test_thd_pack_gqa_admission_agrees_with_adapter(monkeypatch, cc, dtype, h_q, h_kv):
    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd import api_dsl, config_sm100

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: cc)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    facts = ga.SdpaGraphFacts(
        b=3,
        h_q=h_q,
        h_kv=h_kv,
        s_q=513,
        s_kv=1025,
        d_qk=128,
        d_v=128,
        dtype=io,
        dtype_o=io,
        causal=True,
        bottom_right=True,
        padded=True,
        thd=True,
        device_cc=cc,
    )
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    assert engines.mismatch(caps, facts, engines.SdpaFwdKnobs(cga=2, split_kv=1, pack_gqa=True)) is None

    def desc(heads, tokens):
        return TensorDesc(
            dtype=dtype,
            shape=(3, heads, tokens, 128),
            stride=(tokens * heads * 128, 128, heads * 128, 1),
            stride_order=(3, 1, 2, 0),
            device="cuda:0",
        )

    q, k = desc(h_q, 513), desc(h_kv, 1025)
    api = api_dsl.SdpaFwdDslSm100(
        q,
        k,
        k,
        q,
        is_causal=True,
        causal_bottom_right=True,
        seq_kv_lens_present=True,
        cu_seq_q_lens=True,
        cu_seq_kv_lens=True,
        thd=True,
        cga=2,
        split_kv=1,
        pack_gqa=True,
    )
    assert api.check_support()
    cfg, _ = config_sm100.make_cfg_d128(api.template_params())
    assert cfg.PACK_GQA == cfg.THD_VARLEN == 1
    assert cfg.PACK_G == math.gcd(h_q // h_kv, 128)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "group,cga,split,dim,accepted",
    [
        (6, 2, 1, 128, True),
        (12, 2, 1, 128, True),
        (24, None, 1, 128, True),
        (3, 2, 1, 128, True),
        (6, 1, 1, 128, True),
        (6, 1, 2, 128, False),
        (6, 2, 2, 128, False),
        (6, 2, 1, 256, False),
    ],
)
def test_sm107_paged_partial_pack_admission_agrees_with_adapter(monkeypatch, dtype, group, cga, split, dim, accepted):
    """The graph checker and the adapter carrying the route's Rubin body admit the same paged packed-group domain."""
    from cudnn.api_base import TensorDesc
    from cudnn.frost import buffers
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.kernels.sm107.d128_f16_multi_q import config as multi_q

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 7))
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    facts = ga.SdpaGraphFacts(
        b=3,
        h_q=group * 2,
        h_kv=2,
        s_q=513,
        s_kv=640,
        d_qk=dim,
        d_v=dim,
        dtype=io,
        dtype_o=io,
        causal=True,
        thd=True,
        has_paged_kv=True,
        padded=True,
        page_size=16,
        device_cc=(10, 7),
    )
    caps = next(
        s.capabilities for s in engines.ENGINE_SPECS if s.name == ("sdpa_fwd_sm107_d128_multi_q" if dim == 128 else "sdpa_fwd_sm107_shared_d256_lookahead")
    )
    knobs = engines.SdpaFwdKnobs(cga=cga, split_kv=split, pack_gqa=True)
    reason = engines.mismatch(caps, facts, knobs)
    assert (reason is None) == accepted, reason

    def desc(heads, tokens):
        return TensorDesc(dtype, (3, heads, tokens, dim), (tokens * heads * dim, dim, heads * dim, 1), (3, 1, 2, 0), "cuda:0")

    q, k = desc(group * 2, 513), desc(2, 16)
    api = api_dsl.SdpaFwdDslSm100(
        q,
        k,
        k,
        q,
        is_causal=True,
        seq_kv_lens_present=True,
        cu_seq_q_lens=True,
        thd=True,
        cga=cga,
        split_kv=split,
        pack_gqa=True,
        paged_page_size=16,
        paged_max_seq_len_kv=640,
    )
    if dim == 128:
        # The graph route attaches the Rubin body before admission; a bare adapter compiles the shared SM100 body.
        api._selected_kernel = engines.select_sm107_half_geometry(facts, knobs)
    if accepted:
        assert api.check_support()
        cfg, _ = multi_q.make_cfg_d128(api.template_params())
        assert cfg.PACK_G == group
        assert cfg.PACK_GQA and cfg.PAGED_KV and cfg.THD_VARLEN
    else:
        with pytest.raises((ValueError, NotImplementedError), match="PackGQA|split"):
            api.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("group,cga", [(5, 2), (96, 2), (10, 1)])
def test_sm107_whole_group_policy_matches_selected_config(monkeypatch, group, cga):
    """The Rubin half policy row models the pack the selected multi-Q config launches: the same group at every S_q, offered
    by default while S_q fits one cluster's tokens (``TILE_M // PACK_G`` per slab, as the kernel's grid counts them)."""
    from cudnn.api_base import TensorDesc
    from cudnn.frost import buffers
    from cudnn.sdpa.fwd import api_dsl
    from cudnn.sdpa.fwd.heuristics import _pack_gqa_eligible, _pack_gqa_group, _requires_divisible, _split_launch
    from cudnn.sdpa.fwd.kernels.sm107.d128_f16_multi_q import config as multi_q

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 7))

    def facts(s_q, thd):
        io = cudnn.data_type.BFLOAT16
        return ga.SdpaGraphFacts(
            b=3 if thd else 2,
            h_q=group,
            h_kv=1,
            s_q=s_q,
            s_kv=640 if thd else 4096,
            d_qk=128,
            d_v=128,
            dtype=io,
            dtype_o=io,
            causal=True,
            thd=thd,
            has_paged_kv=True,
            padded=True,
            page_size=16,
            device_cc=(10, 7),
        )

    def desc(heads, tokens):
        return TensorDesc(torch.bfloat16, (3, heads, tokens, 128), (tokens * heads * 128, 128, heads * 128, 1), (3, 1, 2, 0), "cuda:0")

    api = api_dsl.SdpaFwdDslSm100(
        desc(group, 513),
        desc(1, 16),
        desc(1, 16),
        desc(group, 513),
        is_causal=True,
        seq_kv_lens_present=True,
        cu_seq_q_lens=True,
        thd=True,
        cga=cga,
        split_kv=1,
        pack_gqa=True,
        paged_page_size=16,
        paged_max_seq_len_kv=640,
    )
    api._selected_kernel = engines.select_sm107_half_geometry(facts(513, True), engines.SdpaFwdKnobs(cga=cga, split_kv=1, pack_gqa=True))
    assert api.check_support()
    cfg, _ = multi_q.make_cfg_d128(api.template_params())
    tokens = cfg.TILES_Q * (cfg.TILE_M // cfg.PACK_G) * cfg.CTA_MMA
    row = engines.sm100_legacy_policy_spec("sdpa_fwd_prefill_sm107").capabilities
    for s_q in (tokens, tokens + 1):
        decode = facts(s_q, False)
        assert _pack_gqa_group(row, decode, 128, True, 1) == cfg.PACK_G == group, s_q
        assert _requires_divisible(row, decode, engines.SdpaFwdKnobs(cga=cga, split_kv=1)) == (s_q > tokens), s_q
        if math.gcd(group, 128) == 1:
            assert _pack_gqa_eligible(row, decode, 128, 1, cga) == (s_q == tokens), s_q
        if cga == 2:
            # At cga1 the split cost keeps the 128-row tile its constants were fitted with, for every group.
            assert _split_launch(row, decode, 128, 128, cga, group).q_tiles == (1 if s_q == tokens else 2), s_q


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("paged,pack_gqa", [(False, True), (False, False), (True, True), (True, False)])
def test_packed_thd_split_adapter_declines_nonpaged_pack_gqa(monkeypatch, dtype, paged, pack_gqa):
    """Standalone admission must reject D192 packing before kernel compilation."""
    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))

    def desc(heads, tokens, width):
        return TensorDesc(dtype, (2, heads, tokens, width), (tokens * heads * width, width, heads * width, 1), (3, 1, 2, 0), "cuda:0")

    width = 128 if paged else 192
    api = SdpaFwdDslSm100(
        desc(8, 128, width),
        desc(2, 16 if paged else 512, width),
        desc(2, 16 if paged else 512, 128),
        desc(8, 128, 128),
        seq_kv_lens_present=True,
        cu_seq_q_lens=True,
        cu_seq_kv_lens=not paged,
        thd=True,
        cga=1,
        split_kv=2,
        pack_gqa=pack_gqa,
        paged_page_size=16 if paged else 0,
        paged_max_seq_len_kv=512 if paged else None,
    )
    if pack_gqa and not paged:
        with pytest.raises(NotImplementedError, match="THD PackGQA"):
            api.check_support()
    else:
        assert api.check_support()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "changed,knobs",
    [
        ({"device_cc": (10, 7), "attn_scale_prefolded": True}, {"cga": 1}),
        ({"device_cc": (10, 7), "attn_scale_prefolded": True}, {}),
        ({"d_qk": 64, "d_v": 64}, {"tile_n": 64}),
        ({"d_qk": 256, "d_v": 256}, {}),
        ({"h_q": 8 * 129}, {}),
        ({"dtype": cudnn.data_type.FP8_E4M3}, {}),
        ({}, {"cga": 1}),
        ({}, {"split_kv": 2}),
    ],
)
def test_thd_pack_gqa_unsupported_flavors_decline(changed, knobs):
    from dataclasses import replace

    facts = ga.SdpaGraphFacts(
        b=3,
        h_q=32,
        h_kv=8,
        s_q=513,
        s_kv=1025,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.HALF,
        dtype_o=cudnn.data_type.HALF,
        causal=True,
        padded=True,
        thd=True,
        device_cc=(10, 0),
    )
    request = dict(cga=2, split_kv=1, pack_gqa=True)
    request.update(knobs)
    assert all(engines.mismatch(s.capabilities, replace(facts, **changed), engines.SdpaFwdKnobs(**request)) is not None for s in engines.ENGINE_SPECS)


@pytest.mark.cpu_only_test
def test_knob_request_pack_gqa_false_always_eligible():
    # Running unpacked is trivially honorable — on MHA graphs too.
    assert _sm100_half_owner(_mk_eligible_graph()) in _eligible(_mk_eligible_graph(), engines.SdpaFwdKnobs(pack_gqa=False))
    assert _sm100_half_owner(_mk_gqa_graph(8, 2)) in _eligible(_mk_gqa_graph(8, 2), engines.SdpaFwdKnobs(pack_gqa=False))


@pytest.mark.cpu_only_test
def test_knob_request_pack_gqa_outside_domain_rejects_row():
    # The mxfp8/SM80 rows keep the default {False} domain, so an explicit
    # packed request must never make them eligible; the packable set is
    # pinned exactly by test_pack_gqa_capability_domains.
    g = _mk_gqa_graph(8, 2)
    eligible = _eligible(g, engines.SdpaFwdKnobs(pack_gqa=True))
    assert eligible <= {s.name for s in engines.ENGINE_SPECS if True in s.capabilities.pack_gqas}, eligible


# ---------------------------------------------------------------------------
# SM120 engine row (sdpa_fwd_prefill_sm120) — same probes under a faked
# SM120/SM121 device. Executable coverage lives in test_sdpa_fwd_dsl_sm120.py.
# ---------------------------------------------------------------------------

_SM120 = engines.engine_name(arch="sm120")
_SM120_PAIRED = "sdpa_fwd_sm120_d512_paired"
# The SM120 half row and its implementation engines: eligibility probes accept any of them.
_SM120_HALF_FAMILY = frozenset(s.name for s in engines.ENGINE_SPECS if s.capabilities.sm_lo == 120 and cudnn.data_type.HALF in s.capabilities.dtypes)


def _sm120_half(d_qk, d_v):
    """The SM120 half engine that owns these head dims: wide heads (exact or padded) run the paired engine."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd.kernels.sm120.d512_f16_paired import contract as paired

    return _SM120_PAIRED if paired.padded_shape(SimpleNamespace(d_qk=d_qk, d_v=d_v)) is not None else _SM120


def _mk_sm120_graph(d: int = 128, *, d_v: int | None = None, **sdpa_kwargs):
    """Build a dense fp16 BSHD graph with independent Q/K and V/O dimensions."""
    g = _mk_graph()
    q_dims, q_strides = (B, H, S, d), (S * H * d, d, H * d, 1)
    d_v = d if d_v is None else d_v
    dims, strides = (B, H, S, d_v), (S * H * d_v, d_v, H * d_v, 1)
    q = g.tensor(dim=q_dims, stride=q_strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=q_dims, stride=q_strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, **sdpa_kwargs)
    _finish_output(o, dims, strides)
    return g


def _mk_dense_stats_graph(stats_stride, *, stats_dim=(B, H, S, 1), stats_dtype=cudnn.data_type.FLOAT):
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=128)
    o, stats = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=True)
    _finish_output(o, dims, strides)
    assert stats is not None
    stats.set_output(True).set_dim(stats_dim).set_stride(stats_stride)
    stats.set_data_type(stats_dtype)
    return g


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_causal_swa_on_both_minors(monkeypatch):
    for cc in ((12, 0), (12, 1)):
        monkeypatch.setattr(ga, "_device_cc", lambda cc=cc: cc)
        elig = _eligible(_mk_sm120_graph(use_causal_mask=True, sliding_window_length=64))
        assert _SM120_HALF_FAMILY & elig
        assert not any("sm100" in name for name in elig)


@pytest.mark.cpu_only_test
def test_probe_rejects_requested_amax_s():
    # The FP8 kernels no longer compute Amax_S; a graph that DECLARES the
    # output (set_output(True), non-virtual) must go elsewhere. The port the
    # op returns unconditionally does NOT count (is_virtual stays True).
    import math

    g = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    dims, strides = (B, H, S, 128), (S * H * 128, 128, H * 128, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="v")
    sc = [g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT) for _ in range(6)]
    kw = dict(
        q=q,
        k=k,
        v=v,
        descale_q=sc[0],
        descale_k=sc[1],
        descale_v=sc[2],
        descale_s=sc[3],
        scale_s=sc[4],
        scale_o=sc[5],
        attn_scale=1.0 / math.sqrt(128),
        generate_stats=False,
        use_causal_mask=True,
    )

    def build(request_amax_s):
        gg = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        qq = gg.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="q")
        kk = gg.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="k")
        vv = gg.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="v")
        ss = [gg.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT) for _ in range(6)]
        o, _stats, amx_s, amx_o = gg.sdpa_fp8(
            q=qq,
            k=kk,
            v=vv,
            descale_q=ss[0],
            descale_k=ss[1],
            descale_v=ss[2],
            descale_s=ss[3],
            scale_s=ss[4],
            scale_o=ss[5],
            attn_scale=1.0 / math.sqrt(128),
            generate_stats=False,
            use_causal_mask=True,
        )
        _finish_output(o, dims, strides, dtype=cudnn.data_type.HALF)
        amx_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
        if request_amax_s:
            amx_s.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
        return gg

    fp8_name = _sm100_fp8_owner(_facts(build(request_amax_s=False)))
    assert fp8_name in _eligible(build(request_amax_s=False))
    assert fp8_name not in _eligible(build(request_amax_s=True))


@pytest.mark.cpu_only_test
def test_probe_accepts_bottom_right_with_swa():
    # The band shifts wholesale with the diagonal: the SM100 kernels apply the
    # same causal_diag offset to the SWA lower limit as to the causal upper one.
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask_bottom_right=True, sliding_window_length=64)
    _finish_output(o, dims, strides)
    assert _sm100_half_owner(g) in _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_bottom_right_with_swa(monkeypatch):
    # BR + SWA is served on both families now; this pins the SM120 row's claim.
    kwargs = dict(use_causal_mask_bottom_right=True, sliding_window_length=64)
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(**kwargs))


@pytest.mark.cpu_only_test
def test_sm120_probe_rejects_on_sm100_family():
    # The autouse fixture fakes (10, 0); the SM120 row must stay ineligible.
    assert not _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph())


@pytest.mark.cpu_only_test
def test_sm120_probe_head_dim_envelope(monkeypatch):
    # d_envelope: any multiple of 8 up to the 256 cap is served via TMA
    # zero-padding; only sub-8 alignment (TMA 16-byte global-stride rule)
    # stays ineligible. Both dimensions in (256, 512] use the d512 envelope.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=192))
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=136))  # multiple of 8, not of 16: padded onto the D144 tile
    assert not _eligible(_mk_sm120_graph(d=132))  # multiple of 4, not of 8
    assert _SM120_PAIRED in _eligible(_mk_sm120_graph(d=512))
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=504))
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=264))
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=496))


@pytest.mark.cpu_only_test
def test_sm120_probe_full_d512_envelope_pairs(monkeypatch):
    """Every 8-aligned Q/K and V/O pair in (256, 512] is independently eligible."""
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    for d_qk in range(264, 513, 8):
        for d_v in range(264, 513, 8):
            assert _sm120_half(d_qk, d_v) in _eligible(_mk_sm120_graph(d=d_qk, d_v=d_v)), (d_qk, d_v)
    for d_qk, d_v in ((256, 512), (512, 256), (248, 264), (264, 248), (260, 264), (264, 260), (584, 512), (512, 520)):
        assert not _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=d_qk, d_v=d_v)), (d_qk, d_v)


@pytest.mark.cpu_only_test
def test_sm120_probe_d576_envelope_pairs(monkeypatch):
    """D576/V512 is a half-only extension; independent eight-aligned widths."""
    from cudnn.sdpa.fwd.config_sm120 import pick_flavor, smem_bytes
    from types import SimpleNamespace

    native = cudnn._pybind_module._SdpaDenseBinder
    flags = {name: getattr(native, name) for name in dir(native) if name.startswith("supports_")}
    flags["supports_d576_envelope"] = True
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaDenseBinder", SimpleNamespace(**flags))
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    for d_qk in range(520, 577, 8):
        for d_v in range(264, 513, 8):
            assert _sm120_half(d_qk, d_v) in _eligible(_mk_sm120_graph(d=d_qk, d_v=d_v)), (d_qk, d_v)
            assert pick_flavor(d_qk, d_v, False) == (576, 512)
            assert pick_flavor(d_qk, d_v, True) is None
            assert smem_bytes(d_qk, d_v, 64, 32) == 98328
    for d_qk, d_v in ((576, 256), (584, 512), (576, 520), (516, 512)):
        assert not _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=d_qk, d_v=d_v)), (d_qk, d_v)
    flags.pop("supports_d576_envelope")
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaDenseBinder", SimpleNamespace(**flags))
    assert not _SM120_HALF_FAMILY & _eligible(_mk_sm120_graph(d=520, d_v=504))
    assert _SM120_PAIRED in _eligible(_mk_sm120_graph(d=576, d_v=512))


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_right_band_widening(monkeypatch):
    # diagonal_band_right_bound > 0 is served by the SM120 row (the causal
    # machinery with a widened diagonal); the SM100 rows keep rejecting it.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    for align in (cudnn.diagonal_alignment.TOP_LEFT, cudnn.diagonal_alignment.BOTTOM_RIGHT):
        g = _mk_graph()
        q, k, v, dims, strides = _mk_qkv(g, d=128)
        o, _ = g.sdpa(
            name="s",
            q=q,
            k=k,
            v=v,
            attn_scale=0.1,
            generate_stats=False,
            diagonal_band_right_bound=16,
            diagonal_alignment=align,
        )
        _finish_output(o, dims, strides)
        assert _SM120_HALF_FAMILY & _eligible(g), align


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_ragged_skv_without_padding_or_causal(monkeypatch):
    # No KV-tail rule on the SM120 row (skv_tile=0): the kernel's first
    # (masked) step always covers the rightmost — and therefore any partial —
    # KV tile, so a dense unmasked graph with S_kv % 128 != 0 is served
    # natively. The SM100 f16 row keeps rejecting this shape.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    s_kv, d = 300, 128
    q = g.tensor(dim=(B, H, S, d), stride=(S * H * d, d, H * d, 1), data_type=DTYPE, name="q")
    k = g.tensor(dim=(B, H, s_kv, d), stride=(s_kv * H * d, d, H * d, 1), data_type=DTYPE, name="k")
    v = g.tensor(dim=(B, H, s_kv, d), stride=(s_kv * H * d, d, H * d, 1), data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, (B, H, S, d), (S * H * d, d, H * d, 1))
    assert _SM120_HALF_FAMILY & _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_mixed_head_dims(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    d_qk, d_v = 192, 128
    g = _mk_graph()
    q = g.tensor(dim=(B, H, S, d_qk), stride=(S * H * d_qk, d_qk, H * d_qk, 1), data_type=DTYPE, name="q")
    k = g.tensor(dim=(B, H, S, d_qk), stride=(S * H * d_qk, d_qk, H * d_qk, 1), data_type=DTYPE, name="k")
    v = g.tensor(dim=(B, H, S, d_v), stride=(S * H * d_v, d_v, H * d_v, 1), data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True)
    _finish_output(o, (B, H, S, d_v), (S * H * d_v, d_v, H * d_v, 1))
    assert _SM120_HALF_FAMILY & _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_stats_output(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _SM120_HALF_FAMILY & _eligible(_mk_dense_stats_graph((H * S, S, 1, 1)))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    ("cc", "engine"),
    [
        (
            (8, 0),
            frozenset({engines.engine_name(arch="sm80"), "sdpa_fwd_sm80_f16_k_prefetch", "sdpa_fwd_sm80_d256_kv_prefetch", "sdpa_fwd_sm80_wide_cooperative"}),
        ),
        ((10, 0), frozenset({"sdpa_fwd_sm100_d128_multi_q"})),
        ((12, 0), _SM120_HALF_FAMILY),
    ],
    ids=["sm80", "sm100", "sm120"],
)
def test_fwd_probe_accepts_strided_stats(monkeypatch, cc, engine):
    monkeypatch.setattr(ga, "_device_cc", lambda: cc)
    # B is innermost, then H, then S; the extra two head rows leave a gap
    # between adjacent S positions.
    stats_stride = (1, B, (H + 2) * B, 1)
    assert engine & _eligible(_mk_dense_stats_graph(stats_stride))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    ("cc", "engine"),
    [
        (
            (8, 0),
            frozenset({engines.engine_name(arch="sm80"), "sdpa_fwd_sm80_f16_k_prefetch", "sdpa_fwd_sm80_d256_kv_prefetch", "sdpa_fwd_sm80_wide_cooperative"}),
        ),
        ((10, 0), frozenset({"sdpa_fwd_sm100_d128_multi_q"})),
        ((12, 0), _SM120_HALF_FAMILY),
    ],
    ids=["sm80", "sm100", "sm120"],
)
@pytest.mark.parametrize("stats_stride", [(0, S, 1, 1), (1, 1, 1, 1)], ids=["broadcast", "overlapping"])
def test_fwd_probe_rejects_aliasing_stats(monkeypatch, cc, engine, stats_stride):
    monkeypatch.setattr(ga, "_device_cc", lambda: cc)
    assert not engine & _eligible(_mk_dense_stats_graph(stats_stride))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    ("stats_dim", "stats_stride", "stats_dtype", "reason"),
    [
        ((B, H, S, 1), (H * S, S, 1, 1), cudnn.data_type.HALF, "stats must be fp32"),
        ((B, H, S), (H * S, S, 1), cudnn.data_type.FLOAT, "stats must be (B, H_q, S_q, 1)"),
    ],
    ids=["dtype", "shape"],
)
def test_fwd_probe_rejects_invalid_stats_metadata(monkeypatch, stats_dim, stats_stride, stats_dtype, reason):
    monkeypatch.setattr(ga, "_device_cc", lambda: (10, 0))
    facts = ga.analyze(_mk_dense_stats_graph(stats_stride, stats_dim=stats_dim, stats_dtype=stats_dtype))
    capabilities = next(spec.capabilities for spec in engines.ENGINE_SPECS if spec.name == "sdpa_fwd_sm100_d128_multi_q")
    assert reason in engines.mismatch(capabilities, facts)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_padded_stats(monkeypatch):
    """Padding + generate_stats needs the per-batch seq_len_q LSE trim."""
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=128)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
    o, stats = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=True,
        use_padding_mask=True,
        seq_len_q=seq_q,
        seq_len_kv=seq_kv,
    )
    _finish_output(o, dims, strides)
    assert stats is not None
    stats.set_output(True).set_dim((B, H, S, 1)).set_stride((H * S, S, 1, 1))
    stats.set_data_type(cudnn.data_type.FLOAT)
    assert _SM120_HALF_FAMILY & _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_sink(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=128)
    sink = g.tensor(dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="sink")
    try:
        o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, sink_token=sink)
    except TypeError:
        pytest.skip("this cuDNN wheel's sdpa() binding predates sink_token")
    _finish_output(o, dims, strides)
    assert _SM120_HALF_FAMILY & _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_thd(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    _mk_thd_qkvo(g, mask_kwargs=dict(use_causal_mask=True), d=128)
    assert _SM120_HALF_FAMILY & _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_thd_bottom_right(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    _mk_thd_qkvo(g, mask_kwargs=dict(use_causal_mask_bottom_right=True), d=128)
    assert _SM120_HALF_FAMILY & _eligible(g)


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_thd_stats(monkeypatch):
    """The SM120 epilogue writes cuDNN's token-major ragged Stats directly,
    so THD + generate_stats is eligible."""
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    dims = (B, H, S, 128)
    strides = (S * H * 128, 128, H * 128, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    ro = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="ro")
    q.set_ragged_offset(ro)
    k.set_ragged_offset(ro)
    v.set_ragged_offset(ro)
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="sq")
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="skv")
    o, stats = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=True,
        use_causal_mask=True,
        use_padding_mask=True,
        seq_len_q=seq_q,
        seq_len_kv=seq_kv,
    )
    _finish_output(o, dims, strides)
    o.set_ragged_offset(ro)
    assert stats is not None
    stats.set_output(True).set_dim((B, H, S, 1)).set_stride((S * H, 1, H, 1))
    stats.set_data_type(cudnn.data_type.FLOAT)
    stats_ro = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="stats_ro")
    stats.set_ragged_offset(stats_ro)
    assert _SM120_HALF_FAMILY & _eligible(g)


def _mk_thd_cu_graph(*, extra_seq_len=False):
    """Ragged (THD) graph carrying the cu_seq_len_q/kv (B+1,) prefix-sum form."""
    g = _mk_graph()
    dims = (B, H, S, D)
    strides = (S * H * D, D, H * D, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    ro = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="ro")
    q.set_ragged_offset(ro)
    k.set_ragged_offset(ro)
    v.set_ragged_offset(ro)
    cu_q = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="cu_q")
    cu_kv = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="cu_kv")
    kw = dict(cu_seq_len_q=cu_q, cu_seq_len_kv=cu_kv)
    if extra_seq_len:
        skv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="skv")
        kw["seq_len_kv"] = skv
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True, use_padding_mask=True, **kw)
    _finish_output(o, dims, strides)
    o.set_ragged_offset(ro)
    return g


@pytest.mark.cpu_only_test
def test_probe_accepts_thd_cu_seq_len():
    """THD with the (B+1,) cu_seq_len prefix-sum form (cuDNN 9.24+) is served:
    the lowering derives per-batch lengths host-side from its inherent tolist
    round-trip."""
    assert _sm100_half_owner(_mk_thd_cu_graph()) in _eligible(_mk_thd_cu_graph())


@pytest.mark.cpu_only_test
def test_probe_rejects_thd_cu_plus_seq_len():
    """Both forms on one side is ambiguous (the backend has its own
    precedence, which the python engines do not replicate) — declined."""
    assert not _eligible(_mk_thd_cu_graph(extra_seq_len=True))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("side", ["cu_seq_len_q", "cu_seq_len_kv"])
def test_cu_seq_len_is_declined(side):
    """cu_seq_len_* (cuDNN 9.24+) are prefix sums — a different contract from
    seq_len_* and from ragged_offset, and these kernels implement neither.
    Reading such a graph as plain padded silently produced wrong output: 14.9%
    of O on test_sdpa_mixed_seq_len_forms_L0[cu_q_brcm].

    A FACT, not a verdict: ``invalid`` means malformed-for-everyone, so putting
    this there would also bar the engine that eventually implements it."""
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=128)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
    cu = g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name=side)
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_kv=seq_kv,
        seq_len_q=seq_q,
        **{side: cu},
    )
    _finish_output(o, dims, strides)
    facts = ga.analyze(g)
    assert facts.invalid is None, facts.invalid
    assert facts.has_cu_seq_len
    assert not _eligible(g), "no engine may claim a graph carrying cu_seq_len"


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_padding_mask_with_seq_lens(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=128)
    seq_kv = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
    seq_q = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
    o, _ = g.sdpa(
        name="s",
        q=q,
        k=k,
        v=v,
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_kv=seq_kv,
        seq_len_q=seq_q,
    )
    _finish_output(o, dims, strides)
    assert _SM120_HALF_FAMILY & _eligible(g)


def _mk_sm120_layout_graph(strides, d=128):
    g = _mk_graph()
    dims = (B, H, S, d)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    return g


@pytest.mark.cpu_only_test
def test_sm120_probe_accepts_dense_flex_layouts(monkeypatch):
    # Same dense_flex envelope as the SM100 rows: any B/H/S order with the head
    # dim innermost — the adapter normalizes to compact BSHD (one copy when the
    # caller's layout is not already BSHD-physical).
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    d = 128
    bhsd_contig = (H * S * d, S * d, d, 1)
    assert _SM120_HALF_FAMILY & _eligible(_mk_sm120_layout_graph(bhsd_contig))
    # Head dim NOT innermost (S innermost instead) is outside dense_flex.
    s_innermost = (H * S * d, S * d, 1, S)
    assert not _eligible(_mk_sm120_layout_graph(s_innermost))


@pytest.mark.cpu_only_test
def test_sm120_knob_domains(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_sm120_graph(use_causal_mask=True)
    assert _SM120_HALF_FAMILY & _eligible(g, engines.SdpaFwdKnobs(tile_m=64, tile_n=64, cga=1))
    assert not _eligible(g, engines.SdpaFwdKnobs(cga=2))
    # All three scheduler policies are in the SM120 domain (static-grid
    # remap); a value outside the vocabulary still declines.
    assert _SM120_HALF_FAMILY & _eligible(g, engines.SdpaFwdKnobs(sched_policy=1))
    assert not _eligible(g, engines.SdpaFwdKnobs(sched_policy=99))
    # split_kv: the SM120 row WIRES the split path (inline chunking + the
    # shared combine), which is a boolean gate — the kernel has no upper bound
    # on the split count, so 8 is admissible too. WHICH splits get proposed is
    # split_kv_candidates' device-derived ladder, not a per-row domain. A
    # non-count still declines.
    assert _SM120_HALF_FAMILY & _eligible(g, engines.SdpaFwdKnobs(split_kv=1))
    assert _SM120_HALF_FAMILY & _eligible(g, engines.SdpaFwdKnobs(split_kv=4))
    assert _SM120_HALF_FAMILY & _eligible(g, engines.SdpaFwdKnobs(split_kv=8))
    assert not _eligible(g, engines.SdpaFwdKnobs(split_kv=0))


# ---------------------------------------------------------------------------
# SDPA_BWD: facts extraction + sdpa_bwd_sm120 probe gating. Executable
# coverage lives in test_sdpa_bwd_dsl_sm120.py.
# ---------------------------------------------------------------------------

_BWD_ENGINE = "sdpa_bwd_sm120"
_BWD_FUSED = "sdpa_bwd_sm120_f16_fused"  # the row's dense body for D_QK <= 256
_BWD_D = 64


def _bwd_eligible(graph, knobs=None):
    """Names of the FROST SDPA-backward engines whose caps match this graph."""
    return {s.name for s in bwd_engines.ENGINE_SPECS if bwd_engines.analyze_for(s, graph, knobs)[1] is None} - SM80_BODY_TRAIL_ROWS


def _bshd_strides(h: int, s: int, d: int) -> tuple[int, int, int, int]:
    return (s * h * d, d, h * d, 1)


def _mk_bwd_graph(
    d: int = _BWD_D,
    h_kv: int = H,
    s_q: int = S,
    s_kv: int = S,
    kv_transposed_view: bool = False,
    stats_stride: tuple | None = None,
    grad_strides: tuple | None = None,
    bias: bool = False,
    dbias: bool = False,
    sink: bool = False,
    dsink: bool = False,
    seq_lens: str | None = None,  # "kv" / "both" (padding mask) or "q_only"
    **bwd_kwargs,
):
    g = _mk_graph()
    q_dims, q_strides = (B, H, s_q, d), _bshd_strides(H, s_q, d)
    kv_dims, kv_strides = (B, h_kv, s_kv, d), _bshd_strides(h_kv, s_kv, d)
    if kv_transposed_view:
        # Mimic the post-build_operation_graph state: the backward node's K/V
        # ports are rewritten to transposed (B, H, D, S) views of the same
        # canonical BSHD buffer.
        kv_dims = (B, h_kv, d, s_kv)
        kv_strides = (s_kv * h_kv * d, d, 1, h_kv * d)
    q = g.tensor(dim=q_dims, stride=q_strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=kv_dims, stride=kv_strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=kv_dims, stride=kv_strides, data_type=DTYPE, name="v")
    o = g.tensor(dim=q_dims, stride=_bshd_strides(H, s_q, d), data_type=DTYPE, name="o")
    do = g.tensor(dim=q_dims, stride=_bshd_strides(H, s_q, d), data_type=DTYPE, name="dO")
    stats = g.tensor(
        dim=(B, H, s_q, 1),
        stride=stats_stride or (H * s_q, s_q, 1, 1),
        data_type=cudnn.data_type.FLOAT,
        name="stats",
    )
    if bias:
        bias_t = g.tensor(dim=(1, H, s_q, s_kv), stride=(H * s_q * s_kv, s_q * s_kv, s_kv, 1), data_type=DTYPE, name="bias")
        bwd_kwargs.update(bias=bias_t)
    if dbias:
        dbias_t = g.tensor(dim=(1, H, s_q, s_kv), stride=(H * s_q * s_kv, s_q * s_kv, s_kv, 1), data_type=DTYPE, name="dBias")
        bwd_kwargs.update(dBias=dbias_t)
    if sink:
        sink_t = g.tensor(dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="sink")
        bwd_kwargs.update(sink_token=sink_t)
    if dsink:
        dsink_t = g.tensor(dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="dSink")
        bwd_kwargs.update(dSink_token=dsink_t)
    if seq_lens in ("kv", "both"):
        seq_kv_t = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_kv")
        bwd_kwargs.update(use_padding_mask=True, seq_len_kv=seq_kv_t)
    if seq_lens in ("both", "q_only"):
        seq_q_t = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_q")
        bwd_kwargs.update(seq_len_q=seq_q_t)
    dq, dk, dv = g.sdpa_backward(name="sb", q=q, k=k, v=v, o=o, dO=do, stats=stats, attn_scale=0.125, **bwd_kwargs)
    _finish_output(dq, q_dims, grad_strides or _bshd_strides(H, s_q, d))
    _finish_output(dk, (B, h_kv, s_kv, d), grad_strides or _bshd_strides(h_kv, s_kv, d))
    _finish_output(dv, (B, h_kv, s_kv, d), grad_strides or _bshd_strides(h_kv, s_kv, d))
    return g


@pytest.mark.cpu_only_test
def test_bwd_engines_registered():
    from cudnn.engines import MANIFEST, is_python_engine

    (row,) = [r for r in MANIFEST if r.factory == "FrostSdpaBwdEngines"]
    assert is_python_engine(row.engine_id)
    assert row.id_end - row.engine_id >= len(bwd_engines.ENGINE_SPECS)
    assert bwd_engines.engine_name() == _BWD_ENGINE


@pytest.mark.cpu_only_test
def test_bwd_facts_extracted():
    g = _mk_bwd_graph(use_causal_mask=True)
    facts = _facts(g)
    assert facts.is_backward
    assert facts.causal and not facts.bottom_right
    assert facts.right_bound == 0
    assert not facts.deterministic and not facts.has_dbias and not facts.has_dsink
    assert (facts.b, facts.h_q, facts.h_kv, facts.s_q, facts.s_kv, facts.d_qk, facts.d_v) == (B, H, H, S, S, _BWD_D, _BWD_D)
    assert facts.dtype == cudnn.data_type.HALF and facts.uniform_dtype  # facts speak cudnn.data_type, not torch
    assert facts.bshd_layout
    for ref in (facts.do_t, facts.dq_t, facts.dk_t, facts.dv_t, facts.stats_t):
        assert ref is not None
    assert facts.scale == 0.125


@pytest.mark.cpu_only_test
def test_bwd_facts_kv_transposed_view_canonicalized():
    # After build_operation_graph the bwd node's K/V ports describe transposed
    # (B, H, D, S) views; the analyzer canonicalizes dims AND strides back so
    # geometry and the BSHD layout gate hold before and after the native build.
    facts = _facts(_mk_bwd_graph(kv_transposed_view=True))
    assert (facts.s_kv, facts.d_qk) == (S, _BWD_D)
    assert facts.bshd_layout
    # port_layouts (what bwd lowering consumes) has the rewrite undone too.
    ports = {name: (dim, stride) for name, dim, stride in facts.port_layouts}
    assert ports["k"] == ((B, H, S, _BWD_D), _bshd_strides(H, S, _BWD_D))
    assert ports["v"] == ((B, H, S, _BWD_D), _bshd_strides(H, S, _BWD_D))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph())
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(use_causal_mask=True))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(s_q=S // 2, use_causal_mask_bottom_right=True))
    for d in (32, 128):
        assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(d=d))


@pytest.mark.cpu_only_test
def test_bwd_probe_rejects_forward_graph(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(g, d=_BWD_D)
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    assert not _bwd_eligible(g)
    # ... and symmetrically, the forward engines decline a backward graph.
    assert not _eligible(_mk_bwd_graph())


@pytest.mark.cpu_only_test
def test_bwd_probe_gqa(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(h_kv=H // 2))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(h_kv=1))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(h_kv=H // 2, use_deterministic_algorithm=True))
    # H_q must be a multiple of H_kv
    assert not _bwd_eligible(_mk_bwd_graph(h_kv=3))


@pytest.mark.cpu_only_test
def test_bwd_probe_rejects_unsupported_head_dim(monkeypatch):
    # Eight-aligned native envelopes cover widths through 512.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert not _bwd_eligible(_mk_bwd_graph(d=100))
    assert not _bwd_eligible(_mk_bwd_graph(d=520))
    for width in (264, 504, 512):
        assert "sdpa_bwd_sm120_f16_two_subgroup" in _bwd_eligible(_mk_bwd_graph(d=width))


@pytest.mark.cpu_only_test
def test_bwd_probe_causal_notches(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(s_q=S // 2, use_causal_mask=True))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(s_q=2 * S, use_causal_mask=True))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(s_q=2 * S, use_causal_mask_bottom_right=True))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(use_causal_mask=True, sliding_window_length=64))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(sliding_window_length=64))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(s_q=S // 2, use_causal_mask_bottom_right=True, sliding_window_length=64))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts_right_band_widening(monkeypatch):
    # diagonal_band_right_bound > 0 lowers as causal with a right offset.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    import cudnn

    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(diagonal_band_right_bound=16))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(s_q=S // 2, diagonal_band_right_bound=16, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts_deterministic(monkeypatch):
    # use_deterministic_algorithm is served by the ordered-relay dQ path.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(use_deterministic_algorithm=True))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts_padding_mask(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(seq_lens="kv"))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(seq_lens="both"))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(seq_lens="both", use_causal_mask_bottom_right=True))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(seq_lens="both", use_causal_mask=True, sliding_window_length=64))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(seq_lens="both", use_deterministic_algorithm=True))


@pytest.mark.cpu_only_test
def test_bwd_probe_rejects_seq_len_q_without_padding_mask(monkeypatch):
    # Bare seq_len_q is per-batch Q trimming, which the kernel has no path for.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert not _bwd_eligible(_mk_bwd_graph(seq_lens="q_only"))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts_sink(monkeypatch):
    # dSink without the sink input is rejected.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(sink=True))
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(sink=True, dsink=True, use_causal_mask=True))
    assert not _bwd_eligible(_mk_bwd_graph(dsink=True))


@pytest.mark.cpu_only_test
def test_bwd_probe_rejects_deterministic_broadcast_dbias(monkeypatch):
    # A batch-broadcast bias reduces dBias over B through unordered atomics.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert not _bwd_eligible(_mk_bwd_graph(bias=True, dbias=True, use_deterministic_algorithm=True))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts_dense_flex_layouts(monkeypatch):
    # Same dense_flex envelope as the forward rows: any B/H/S order with the
    # head dim innermost; the declared strides are served natively.
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    bhsd_contig = (H * S * _BWD_D, S * _BWD_D, _BWD_D, 1)
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(grad_strides=bhsd_contig))
    # Head dim NOT innermost (S innermost instead) is outside dense_flex.
    s_innermost = (H * S * _BWD_D, S * _BWD_D, 1, S)
    assert not _bwd_eligible(_mk_bwd_graph(grad_strides=s_innermost))


@pytest.mark.cpu_only_test
def test_bwd_probe_accepts_strided_stats(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    # Padded stats strides bind natively (baked into the compiled kernel).
    assert _BWD_FUSED in _bwd_eligible(_mk_bwd_graph(stats_stride=(2 * H * S, 2 * S, 2, 1)))


@pytest.mark.cpu_only_test
def test_bwd_knob_domains(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    g = _mk_bwd_graph()
    # In-domain requests are eligible (final per-head-dim feasibility is the
    # kernel constructor's, at build).
    assert _BWD_FUSED in _bwd_eligible(g, bwd_engines.SdpaBwdKnobs(tile_m=64, tile_n=128))
    assert _BWD_FUSED in _bwd_eligible(g, bwd_engines.SdpaBwdKnobs())  # all-None = no preference
    # Out-of-domain values are rejected.
    assert not _bwd_eligible(g, bwd_engines.SdpaBwdKnobs(tile_m=48))
    assert not _bwd_eligible(g, bwd_engines.SdpaBwdKnobs(tile_n=32))
    # Another operation's vocabulary is rejected wholesale.
    assert not _bwd_eligible(g, engines.SdpaFwdKnobs(tile_m=64))


@pytest.mark.cpu_only_test
def test_bwd_mismatch_reason_strings(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    caps = bwd_engines.ENGINE_SPECS[0].capabilities
    reason = bwd_engines.mismatch(caps, _facts(_mk_bwd_graph(d=100)))
    assert reason is not None and "100" in reason
    reason = bwd_engines.mismatch(caps, _facts(_mk_bwd_graph(use_causal_mask=True, use_alibi_mask=True)))
    assert reason is not None and "ALiBi" in reason
    reason = bwd_engines.mismatch(caps, _facts(_mk_bwd_graph()), engines.SdpaFwdKnobs(tile_m=64))
    assert reason is not None and "knob" in reason
    reason = bwd_engines.mismatch(caps, _facts(_mk_bwd_graph()), bwd_engines.SdpaBwdKnobs(tile_m=48))
    assert reason is not None and "tile_m=48" in reason
    reason = bwd_engines.mismatch(caps, _facts(_mk_bwd_graph()), bwd_engines.SdpaBwdKnobs(tile_m=64, tile_n=128))
    assert reason == f"this graph is owned by the explicit implementation engine {_BWD_FUSED}"
    fused = next(spec.capabilities for spec in bwd_engines.ENGINE_SPECS if spec.name == _BWD_FUSED)
    assert bwd_engines.mismatch(fused, _facts(_mk_bwd_graph()), bwd_engines.SdpaBwdKnobs(tile_m=64, tile_n=128)) is None


# ---------------------------------------------------------------------------
# The SM80 backward row (sdpa_bwd_sm80): its envelope covers exactly the
# features the SM120 row's kernel rejects.
# ---------------------------------------------------------------------------

_BWD_SM80 = "sdpa_bwd_sm80"
# The row's bodies: plain dense MHA D64 on whole tiles, and everything else.
_BWD_SM80_D64, _BWD_SM80_TWO_SUBGROUP = "sdpa_bwd_sm80_f16_d64", "sdpa_bwd_sm80_f16_two_subgroup"


@pytest.mark.cpu_only_test
def test_bwd_sm80_probe_accepts_the_sm120_rejections(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (8, 0))
    assert _bwd_eligible(_mk_bwd_graph()) == {_BWD_SM80_D64}
    assert _BWD_SM80_TWO_SUBGROUP in _bwd_eligible(_mk_bwd_graph(use_causal_mask=True))
    assert _BWD_SM80_TWO_SUBGROUP in _bwd_eligible(_mk_bwd_graph(h_kv=H // 2))  # GQA
    assert _BWD_SM80_TWO_SUBGROUP in _bwd_eligible(_mk_bwd_graph(use_deterministic_algorithm=True))
    # Flavor envelope: any head dim <= 256 (no multiple-of-16 rule) and
    # top-left causal with S_q != S_kv.
    assert _BWD_SM80_TWO_SUBGROUP in _bwd_eligible(_mk_bwd_graph(d=96))
    assert _BWD_SM80_TWO_SUBGROUP in _bwd_eligible(_mk_bwd_graph(use_causal_mask=True, s_q=S // 2))
    assert _BWD_SM80 not in _bwd_eligible(_mk_bwd_graph(d=96))  # every body is delegated


@pytest.mark.cpu_only_test
def test_bwd_sm80_probe_rejections(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (8, 0))
    assert _bwd_eligible(_mk_bwd_graph(s_q=1))  # a single-query graph runs the two-subgroup body
    assert not _bwd_eligible(_mk_bwd_graph(d=257))  # beyond the qwen (256, 256) envelope


@pytest.mark.cpu_only_test
def test_bwd_sm80_probe_rejects_off_arch(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (12, 0))
    assert _BWD_SM80 not in _bwd_eligible(_mk_bwd_graph())


@pytest.mark.cpu_only_test
def test_bwd_dsink_fact():
    d = 128
    g = _mk_graph()
    dims = (B, H, S, d)
    strides = (S * H * d, d, H * d, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="v")
    o = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="o")
    do = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="dO")
    stats = g.tensor(dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=cudnn.data_type.FLOAT, name="stats")
    sink = g.tensor(dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="sink")
    dsink = g.tensor(dim=(1, H, 1, 1), stride=(H, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="dsink")
    dq, dk, dv = g.sdpa_backward(q=q, k=k, v=v, o=o, dO=do, stats=stats, attn_scale=0.5, use_causal_mask=True, sink_token=sink, dSink_token=dsink)
    for t in (dq, dk, dv):
        _finish_output(t, dims, strides)
    facts = _facts(g)
    assert facts.has_sink and facts.has_dsink
    assert facts.sink_t is not None and facts.dsink_t is not None


# --- paged KV caches (issue #920) -------------------------------------------


def _mk_paged_graph(*, d=128, d_v=None, page_size=16, max_pages=8, hnd=True, padding=True, max_seq_len=None, one_table=False, sink=False):
    """cuDNN's paged-cache contract: K/V page pools [num_pages, H_kv, page_size, D]
    (HND compact, or NHD storage declared via strides) + (B, 1, max_pages, 1)
    int32 block tables + per-batch lengths. ``d_v`` (default ``d``) is the V
    pool's row width: the two pools may differ (MLA-style d_qk != d_v). ``sink``
    adds the (1, H, 1, 1) fp32 sink_token (a decode graph: s_q = 1)."""
    g = _mk_graph()
    b, h, kh = B, H, 2
    d_v = d if d_v is None else d_v
    q = g.tensor(dim=(b, h, 1, d), stride=(h * d, d, d, 1), data_type=DTYPE, name="q")
    num_pages = b * max_pages

    def _pool_strides(dd):
        return (kh * page_size * dd, page_size * dd, dd, 1) if hnd else (page_size * kh * dd, dd, kh * dd, 1)

    k = g.tensor(dim=(num_pages, kh, page_size, d), stride=_pool_strides(d), data_type=DTYPE, name="k")
    v = g.tensor(dim=(num_pages, kh, page_size, d_v), stride=_pool_strides(d_v), data_type=DTYPE, name="v")
    tk = g.tensor(dim=(b, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=cudnn.data_type.INT32, name="tk")
    tv = tk if one_table else g.tensor(dim=(b, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=cudnn.data_type.INT32, name="tv")
    slq = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="slq")
    slk = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="slk")
    kw = dict(paged_attention_k_table=tk, paged_attention_v_table=tv)
    if max_seq_len is not None:
        kw["paged_attention_max_seq_len_kv"] = max_seq_len
    if sink:
        kw["sink_token"] = g.tensor(dim=(1, h, 1, 1), stride=(h, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="sink")
    o, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_padding_mask=padding, seq_len_q=slq, seq_len_kv=slk, **kw)
    _finish_output(o, (b, h, 1, d_v), (h * d_v, d_v, d_v, 1))
    return g


@pytest.mark.cpu_only_test
def test_paged_facts_hnd_and_nhd():
    for hnd in (True, False):
        facts = _facts(_mk_paged_graph(hnd=hnd))
        assert facts.has_paged_kv and facts.page_size == 16
        assert facts.s_kv == 8 * 16 and facts.h_kv == 2 and facts.padded
        assert tuple(facts.paged_k_table_t.get_dim()) == (B, 1, 8, 1)
        assert facts.paged_k_table_t is not None and facts.paged_v_table_t is not None
        assert _sm100_half_owner(_mk_paged_graph(hnd=hnd)) in _eligible(_mk_paged_graph(hnd=hnd))


@pytest.mark.cpu_only_test
def test_paged_facts_declared_max_seq_len_and_single_table():
    facts = _facts(_mk_paged_graph(max_seq_len=100, one_table=True))
    assert facts.s_kv == 100
    assert facts.paged_k_table_t is facts.paged_v_table_t
    assert _sm100_half_owner(_mk_paged_graph(max_seq_len=100, one_table=True)) in _eligible(_mk_paged_graph(max_seq_len=100, one_table=True))


@pytest.mark.cpu_only_test
def test_paged_probe_declines():
    assert not _eligible(_mk_paged_graph(page_size=48)), "page_size must divide 128 or be a multiple of it"
    assert _sm100_half_owner(_mk_paged_graph(d=192)) in _eligible(_mk_paged_graph(d=192)), "d=192 rides the d256 flavor envelope"
    # Inverted when the d512 flavor was wired (kept, not deleted); d=384 rides its (256, 512]
    # envelope, (512, 128) selects d512 zero-padded on V, d=576 (absorbed MLA) has no envelope.
    assert _sm100_half_owner(_mk_paged_graph(d=512)) in _eligible(_mk_paged_graph(d=512)), "paged KV is wired on the d512 flavor"
    assert _sm100_half_owner(_mk_paged_graph(d=512, d_v=128)) in _eligible(
        _mk_paged_graph(d=512, d_v=128)
    ), "(512, 128) selects the d512 flavor, zero-padded on V"
    assert _sm100_half_owner(_mk_paged_graph(d=384)) in _eligible(_mk_paged_graph(d=384)), "d=384 rides the d512 flavor envelope"
    assert not _eligible(_mk_paged_graph(d=576)), "no kernel-flavor envelope covers d_qk=576"
    assert not _eligible(_mk_paged_graph(padding=False)), "paged KV needs the padding mask (per-batch KV lengths)"
    # Lifted decline: the sink is an epilogue fold, orthogonal to the paged loader.
    facts = _facts(_mk_paged_graph(sink=True))
    assert facts.has_paged_kv and facts.has_sink and facts.s_q == 1
    assert _sm100_half_owner(_mk_paged_graph(sink=True)) in _eligible(_mk_paged_graph(sink=True)), "paged KV with an attention sink at decode is served"
    facts = ga.analyze(_mk_paged_graph(max_seq_len=8 * 16 + 1))
    assert facts.invalid is not None, "a declared max S_kv beyond the block table's reach is invalid"


@pytest.mark.cpu_only_test
def test_paged_mixed_head_dims_are_served():
    """The head-dim gate tests the flavor the lowering SELECTS
    (``Capabilities.paged_d_shapes``), not the raw dims: (192, 128) is the
    native d192x128 flavor, (256, 128) / (64, 192) / (136, 72) ride the d256 and
    d192x128 envelopes. The previous "exactly one dim > 128" approximation
    declined all of them (INVERTED from a decline)."""
    for d_qk, d_v in ((192, 128), (256, 128), (64, 192), (136, 72)):
        assert _sm100_half_owner(_mk_paged_graph(d=d_qk, d_v=d_v)) in _eligible(_mk_paged_graph(d=d_qk, d_v=d_v)), f"paged ({d_qk}, {d_v}) must be served"


def _mk_paged_graph_fp8(*, d=128, page_size=16, max_pages=8, hnd=True, thd=False):
    """The same paged contract on the per-tensor FP8 node (scalar descales, Amax_O
    out); ``thd``: ragged Q/O (ragged offsets) over the pools."""
    fp8 = cudnn.data_type.FP8_E4M3
    g = cudnn.pygraph(io_data_type=fp8, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    b, h, kh, s_q = B, H, 2, 4
    q = g.tensor(dim=(b, h, s_q, d), stride=(s_q * h * d, d, h * d, 1), data_type=fp8, name="q")
    if thd:
        q.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="q_ro"))
    num_pages = b * max_pages
    strides = (kh * page_size * d, page_size * d, d, 1) if hnd else (page_size * kh * d, d, kh * d, 1)
    k = g.tensor(dim=(num_pages, kh, page_size, d), stride=strides, data_type=fp8, name="k")
    v = g.tensor(dim=(num_pages, kh, page_size, d), stride=strides, data_type=fp8, name="v")
    tk = g.tensor(dim=(b, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=cudnn.data_type.INT32, name="tk")
    tv = g.tensor(dim=(b, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=cudnn.data_type.INT32, name="tv")
    slq = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="slq")
    slk = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="slk")

    def _sc(name):
        return g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name=name)

    o, _stats, _amax_s, amax_o = g.sdpa_fp8(
        name="s",
        q=q,
        k=k,
        v=v,
        descale_q=_sc("dq"),
        descale_k=_sc("dk"),
        descale_v=_sc("dv"),
        descale_s=_sc("ds"),
        scale_s=_sc("ss"),
        scale_o=_sc("so"),
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=slq,
        seq_len_kv=slk,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
    )
    _finish_output(o, (b, h, s_q, d), (s_q * h * d, d, h * d, 1), dtype=cudnn.data_type.HALF)
    if thd:
        o.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="o_ro"))
    amax_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    return g


@pytest.mark.cpu_only_test
def test_paged_fp8_probe_accepts_and_declines():
    """Paged per-tensor FP8 admits native D128/D256 with dense or THD Q.
    D64 and aligned D256 envelope heads serve dense Q only. Off-contract pages remain declined, and the
    f16/bf16 row never serves an sdpa_fp8 graph."""
    legacy = engines.engine_name(fp8=True)
    rows = {spec.name: spec.capabilities for spec in engines.ENGINE_SPECS}
    for d in (64, 128, 192, 224, 256):
        for hnd in (True, False):
            graph = _mk_paged_graph_fp8(d=d, hnd=hnd)
            facts = _facts(graph)
            assert facts.has_paged_kv and facts.is_fp8 and facts.padded and facts.page_size == 16
            owner = _sm100_fp8_owner(facts)
            eligible = _eligible(graph)
            assert owner in eligible and engines.engine_name() not in eligible
            if owner != legacy:
                assert legacy not in eligible
            assert engines._selected_d_shape(rows[owner], facts) == ((d, d) if d <= 128 else (256, 256))
    graph = _mk_paged_graph_fp8(page_size=128)
    assert _sm100_fp8_owner(_facts(graph)) in _eligible(graph)
    for graph in (_mk_paged_graph_fp8(d=225), _mk_paged_graph_fp8(page_size=48)):
        assert not _eligible(graph), "retain head-alignment and page-size declines"
    for d in (128, 256):
        for hnd in (True, False):
            graph = _mk_paged_graph_fp8(d=d, hnd=hnd, thd=True)
            eligible = _eligible(graph)
            assert _sm100_fp8_owner(_facts(graph)) in eligible and legacy not in eligible
    for d in (64, 192, 224):
        assert not _eligible(_mk_paged_graph_fp8(d=d, thd=True))


@pytest.mark.cpu_only_test
def test_paged_quantized_rows_mismatch_reasons():
    """The row-level reasons, by field: the SM100 MXFP8 row admits F8_128x4 pools at
    page_size % 128 only, the Rubin per-tensor FP8 row admits dense-query D512 pools,
    and the SM100 FP8 row's paged sub-gates name
    THD and unsupported asymmetric head dimensions."""

    def paged_facts(**kw):
        base = dict(
            b=2,
            h_q=8,
            h_kv=2,
            s_q=1,
            s_kv=128,
            d_qk=128,
            d_v=128,
            dtype=cudnn.data_type.FP8_E4M3,
            dtype_o=cudnn.data_type.HALF,
            has_paged_kv=True,
            page_size=16,
            padded=True,
            device_cc=(10, 0),
        )
        base.update(kw)
        return ga.SdpaGraphFacts(**base)

    spec = {s.name: s for s in engines.ENGINE_SPECS}
    legacy_fp8 = spec[engines.engine_name(fp8=True)].capabilities
    fp8 = spec["sdpa_fwd_sm100_d128_fp8_multi_q"].capabilities
    legacy_mxfp8 = spec[engines.engine_name(mxfp8=True)].capabilities
    mxfp8 = spec["sdpa_fwd_sm100_d128_mxfp8_multi_q"].capabilities
    legacy_fp8_rubin = spec[engines.engine_name(arch="sm107", fp8=True)].capabilities
    fp8_rubin = spec["sdpa_fwd_sm107_d512_fp8_role_split"].capabilities
    assert fp8.paged_kv and mxfp8.paged_kv and fp8_rubin.paged_kv
    assert fp8_rubin.paged_d_shapes == frozenset({(512, 512)})
    assert engines.mismatch(fp8, paged_facts(is_fp8=True)) is None
    assert engines.mismatch(fp8, paged_facts(is_fp8=True, d_qk=64, d_v=64)) is None
    assert "multiple of 128" in engines.mismatch(mxfp8, paged_facts(is_mxfp8=True))
    assert "owned by the explicit implementation engines" in engines.mismatch(legacy_mxfp8, paged_facts(is_mxfp8=True, page_size=128))
    rubin_small = spec["sdpa_fwd_sm107_d128_fp8_multi_q"].capabilities
    small_envelope = paged_facts(is_fp8=True, device_cc=(10, 7), d_qk=96, d_v=96)
    assert "owned by" in engines.mismatch(legacy_fp8_rubin, small_envelope)
    assert engines.mismatch(rubin_small, small_envelope) is None  # the D128 multi-Q body pages its envelopes
    assert engines.mismatch(rubin_small, paged_facts(is_fp8=True, device_cc=(10, 7), d_qk=96, d_v=96, has_paged_kv=False)) is None
    assert "D512/V512 per-tensor FP8 envelope" in engines.mismatch(fp8_rubin, paged_facts(is_fp8=True, device_cc=(10, 7)))
    rubin_d512 = paged_facts(is_fp8=True, device_cc=(10, 7), d_qk=512, d_v=512)
    assert engines.mismatch(fp8_rubin, rubin_d512) is None
    assert "owned by" in engines.mismatch(legacy_fp8_rubin, rubin_d512)
    assert "native per-tensor D128/D256 on SM100/SM103" in engines.mismatch(fp8_rubin, paged_facts(is_fp8=True, device_cc=(10, 7), d_qk=512, d_v=512, thd=True))
    fp8_d256 = spec["sdpa_fwd_sm100_d256_fp8_single_q"].capabilities
    for cc in ((10, 0), (10, 3)):
        for d in (128, 256):
            facts = paged_facts(is_fp8=True, thd=True, d_qk=d, d_v=d, device_cc=cc)
            assert engines.mismatch(fp8_d256 if d == 256 else fp8, facts) is None
            if d == 256:
                assert "owned by the explicit implementation engines" in engines.mismatch(legacy_fp8, facts)
    assert "dense-only" in engines.mismatch(fp8, paged_facts(is_fp8=True, thd=True, d_qk=64, d_v=64))
    fp8_d512 = spec["sdpa_fwd_sm100_d512_fp8_role_split"].capabilities
    assert "native per-tensor D128/D256" in engines.mismatch(fp8_d512, paged_facts(is_fp8=True, thd=True, d_qk=512, d_v=512))
    # D192/V192 selects the D256 envelope. D192/V128 has its own dense-query paged owner.
    d256_facts = paged_facts(is_fp8=True, d_qk=256, d_v=256)
    assert engines.mismatch(fp8_d256, d256_facts) is None
    assert "owned by the explicit implementation engines" in engines.mismatch(legacy_fp8, d256_facts)
    envelope = paged_facts(is_fp8=True, d_qk=192, d_v=192)
    assert engines.mismatch(fp8_d256, envelope) is None
    assert "owned by" in engines.mismatch(legacy_fp8, envelope)
    fp8_d192 = spec["sdpa_fwd_sm100_d192_fp8_multi_q"].capabilities
    d192_facts = paged_facts(is_fp8=True, d_qk=192, d_v=128)
    assert "owned by the explicit implementation engines" in engines.mismatch(legacy_fp8, d192_facts)
    assert engines.mismatch(fp8_d192, d192_facts) is None
    assert "native per-tensor D128/D256" in engines.mismatch(fp8_d192, paged_facts(is_fp8=True, d_qk=192, d_v=128, thd=True))
    for d in (64, 128):
        sink_facts = paged_facts(is_fp8=True, has_sink=True, d_qk=d, d_v=d)
        assert engines.mismatch(fp8, sink_facts) is None
        split_knobs = engines.SdpaFwdKnobs(sched_policy=0, tile_m=128, tile_n=128, cga=1, pack_gqa=False, split_kv=2)
        assert engines.mismatch(fp8, paged_facts(is_fp8=True, d_qk=d, d_v=d), split_knobs) is None
        assert engines.mismatch(fp8, sink_facts, split_knobs) is None
    # Block-scaled O (#1088) over pools: epilogue and loader are independent, but the pair is not validated.
    assert "block-scaled O" in engines.mismatch(fp8, paged_facts(is_fp8=True, dtype_o=cudnn.data_type.FP8_E4M3, o_block_scale=32))
    assert "block-scaled O" in engines.mismatch(mxfp8, paged_facts(is_mxfp8=True, page_size=128, dtype_o=cudnn.data_type.FP8_E4M3, o_block_scale=32))
    assert "page_size" in engines.mismatch(fp8, paged_facts(is_fp8=True, page_size=48))
    assert "use_padding_mask" in engines.mismatch(fp8, paged_facts(is_fp8=True, padded=False))


@pytest.mark.cpu_only_test
def test_paged_split_kv_is_proposed_on_a_decode_launch(monkeypatch):
    """The padded exclusion on split-KV is lifted for paged graphs: a B=2, H_kv=2
    decode launch over 128k tokens must be offered a split plan."""
    monkeypatch.setattr(ga, "_device_sm_count", lambda: 148)
    from cudnn.sdpa.fwd.heuristics import _knob_sets

    g = _mk_paged_graph(page_size=128, max_pages=1024)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _sm100_half_owner(g))
    facts = _facts(g)
    knob_sets = _knob_sets(spec, facts)
    assert any(k.split_kv and k.split_kv > 1 for k in knob_sets), knob_sets


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("max_seq_len", [4000, 4001, 16641])
def test_paged_split_kv_is_proposed_with_a_ragged_declared_max(monkeypatch, max_seq_len):
    """A declared ``paged_attention_max_seq_len_kv`` that is NOT a multiple of
    the 128-row KV tile (FlashInfer passes its true max verbatim, e.g. 4000)
    must not cost the paged decode launch its split: the per-batch lengths
    bound the walk on device, so a paged graph never rides the synthesized
    KV-tail padding that excludes the split on a mask-free dense graph. The
    heuristic must still propose a split on the same B=2, H_kv=2 launch (tables
    padded past the declared max, as frameworks do), and a pinned split must
    still pass the knob probe."""
    monkeypatch.setattr(ga, "_device_sm_count", lambda: 148)
    from cudnn.sdpa.fwd.heuristics import _knob_sets

    g = _mk_paged_graph(page_size=16, max_pages=-(-max_seq_len // 16) + 6, max_seq_len=max_seq_len)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _sm100_half_owner(g))
    facts = _facts(g)
    assert facts.s_kv == max_seq_len and facts.s_kv % 128 != 0 and facts.padded and facts.has_paged_kv
    knob_sets = _knob_sets(spec, facts)
    assert any(k.split_kv and k.split_kv > 1 for k in knob_sets), knob_sets
    assert _sm100_half_owner(g) in _eligible(g, engines.SdpaFwdKnobs(split_kv=2))


@pytest.mark.cpu_only_test
def test_packed_layout_ignores_the_batch_stride_a_ragged_tensor_never_reads():
    """FlashInfer declares its packed THD Q/O with the batch stride equal to the
    token stride (h * d): not BSHD-physical over all four axes, but every
    sequence base comes from the ragged offsets, so only the (H, S, D) order
    the THD lowering addresses has to hold."""
    from cudnn.sdpa.graph_analyzer import bshd_layout_ok, packed_layout_ok

    b, h, s, d = 2, 8, 87, 128
    flashinfer_q = ((b, h, s, d), (h * d, d, h * d, 1))
    assert not bshd_layout_ok(*flashinfer_q) and packed_layout_ok(*flashinfer_q)
    dense_bshd = ((b, h, s, d), (s * h * d, d, h * d, 1))
    assert bshd_layout_ok(*dense_bshd) and packed_layout_ok(*dense_bshd)
    bhsd = ((b, h, s, d), (h * s * d, s * d, d, 1))  # heads outside tokens: not the packed order
    assert not packed_layout_ok(*bhsd)
    assert packed_layout_ok((1, h, s, d), (h * d, d, h * d, 1))  # b == 1 wildcards as before


# ---------------------------------------------------------------------------
# Epilogue-gate tail: sdpa(virtual O_v) -> sigmoid(G) -> mul(O_v, s)  (PR-A)
#
# The analyzer recognises EXACTLY this three-node shape (cudnn._sdpa_tail),
# records it as FACTS (has_epilogue_gate, the G ref, its dtype, shape-ok, the
# virtual O_v's dtype and declaration state) and rebinds ``o_t`` to the mul
# output.  The rows judge: only the Rubin d256 rows claim it, at exact dims.
# ---------------------------------------------------------------------------

_D256 = 256


def _mk_gated_graph(
    *,
    d=_D256,
    dtype=DTYPE,
    intermediate=cudnn.data_type.FLOAT,
    mul_order="o_first",
    declare_o_v=True,
    o_v_dtype=None,
    gate_dims=None,
    sdpa_kwargs=None,
    gate_strides=None,
):
    """(graph, tensors) for the gate tail; ``o`` (the mul output) is the REAL output.
    ``gate_strides`` overrides G's BSHD layout (None = compact BSHD for ``gate_dims``)."""
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=intermediate, compute_data_type=cudnn.data_type.FLOAT)
    dims = (B, H, S, d)
    strides = (S * H * d, d, H * d, 1)
    q = g.tensor(dim=dims, stride=strides, data_type=dtype, name="q")
    k = g.tensor(dim=dims, stride=strides, data_type=dtype, name="k")
    v = g.tensor(dim=dims, stride=strides, data_type=dtype, name="v")
    gdims = tuple(gate_dims) if gate_dims is not None else dims
    gstrides = tuple(gate_strides) if gate_strides is not None else _bshd_strides(*gdims[1:])  # default: G rides O's BSHD layout
    gate = g.tensor(dim=gdims, stride=gstrides, data_type=dtype, name="gate")
    o_v, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False, use_causal_mask=True, **(sdpa_kwargs or {}))
    if declare_o_v:
        o_v.set_dim(dims).set_stride(strides)
    if o_v_dtype is not None:
        o_v.set_data_type(o_v_dtype)
    s = g.sigmoid(input=gate, name="sig")
    o = g.mul(a=o_v, b=s, name="gated") if mul_order == "o_first" else g.mul(a=s, b=o_v, name="gated")
    _finish_output(o, dims, strides, dtype=dtype)
    return g, dict(q=q, k=k, v=v, gate=gate, o_v=o_v, s=s, o=o)


def _rubin(monkeypatch):
    monkeypatch.setattr(ga, "_device_cc", lambda: (10, 7))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("mul_order", ["o_first", "s_first"])
@pytest.mark.parametrize("intermediate", [cudnn.data_type.FLOAT, None], ids=["intermediate-FLOAT", "intermediate-inherits-io"])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16], ids=["fp16", "bf16"])
def test_gate_tail_is_recognised(monkeypatch, mul_order, intermediate, dtype):
    """The three-node tail is ONE sdpa graph to the analyzer: ``has_epilogue_gate``,
    ``epilogue_gate_t`` IS the graph's G, ``o_t`` IS the mul output (the kernel
    writes the real O; O_v / s are never bound), in either mul operand order and
    with or without an explicit FLOAT intermediate dtype (plan S7 Q7: O_v may be
    FLOAT or Q's dtype -- the kernel gates the fp32 pre-cast accumulator either
    way).  Only the Rubin f16 row is eligible at d=256 on cc10.7; at d=128 no
    row is, and the reason names the gate."""
    _rubin(monkeypatch)
    g, ts = _mk_gated_graph(mul_order=mul_order, intermediate=intermediate, dtype=dtype)
    facts = _facts(g)
    assert facts.has_epilogue_gate is True
    assert facts.epilogue_gate_t is ts["gate"]
    assert facts.epilogue_gate_dtype == dtype
    assert facts.epilogue_gate_shape_ok is True
    assert facts.epilogue_gate_layout_ok is True, "a compact BSHD G is TMA-loadable zero-copy"
    assert facts.o_t is ts["o"], "the REAL O is the mul output"
    assert facts.o_t is not ts["o_v"]
    assert facts.sdpa_o_virtual_declared is True
    assert facts.sdpa_o_virtual_dtype in (None, cudnn.data_type.FLOAT, dtype)
    assert facts.q_t is ts["q"] and facts.d_qk == facts.d_v == _D256 and facts.causal is True
    assert ga._single_sdpa_node(g) is not None, "the sdpa node is still reachable through the single-node accessor"
    assert _eligible(g) == {"sdpa_fwd_sm107_d256_lookahead", "sdpa_fwd_sm107_d256_swap_ab"}
    # The 4-node SdpaBinding must demand G and never O_v / s.
    assert "gate" in ga.SdpaBinding.__dataclass_fields__

    g128, _ = _mk_gated_graph(d=128, mul_order=mul_order, intermediate=intermediate, dtype=dtype)
    assert _facts(g128).has_epilogue_gate is True
    assert not _eligible(g128)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == _SM107_F16_ROW)
    _, why = engines.analyze_for(spec, g128)
    assert why is not None and "epilogue" in why, why
    # The same tail on the SM100 line (the autouse cc) is declined by every row.
    monkeypatch.setattr(ga, "_device_cc", lambda: (10, 0))
    g100, _ = _mk_gated_graph(mul_order=mul_order, intermediate=intermediate, dtype=dtype)
    assert not _eligible(g100)


@pytest.mark.cpu_only_test
def test_gate_tail_o_v_dtype_decision(monkeypatch):
    """O_v carries whatever dtype the IR gives a virtual (the intermediate dtype
    at validate(); None before): FLOAT and Q's dtype are ACCEPTED, anything else
    is declined by message -- the kernel gates the fp32 pre-cast accumulator and
    never materialises O_v, so only those two describe the math it does."""
    _rubin(monkeypatch)
    for ok in (None, cudnn.data_type.FLOAT, cudnn.data_type.HALF):
        g, _ = _mk_gated_graph(o_v_dtype=ok)
        assert _facts(g).sdpa_o_virtual_dtype == ok
        assert _eligible(g) == {"sdpa_fwd_sm107_d256_lookahead", "sdpa_fwd_sm107_d256_swap_ab"}, ok
    g, _ = _mk_gated_graph(o_v_dtype=cudnn.data_type.BFLOAT16)
    assert not _eligible(g)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d256_lookahead")
    assert "virtual O" in engines.analyze_for(spec, g)[1]


def _malformed_cases():
    """(id, builder) -> a graph the tail matcher must NOT fuse, or fuse-then-decline."""

    def non_virtual_o_v():
        g, ts = _mk_gated_graph()
        ts["o_v"].set_output(True)  # a REAL O_v: two outputs, nothing to fuse
        return g

    def sigmoid_of_o_v_times_g():
        g = _mk_graph()
        q, k, v, dims, strides = _mk_qkv(g, d=_D256)
        gate = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="gate")
        o_v, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
        o_v.set_dim(dims).set_stride(strides)
        o = g.mul(a=g.sigmoid(input=o_v), b=gate)
        _finish_output(o, dims, strides)
        return g

    def g_produced_by_a_node():
        # G = the sdpa node's own Stats: three nodes, but G is not a graph INPUT.
        g = _mk_graph()
        q, k, v, dims, strides = _mk_qkv(g, d=_D256)
        o_v, stats = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=True)
        o_v.set_dim(dims).set_stride(strides)
        o = g.mul(a=o_v, b=g.sigmoid(input=stats))
        _finish_output(o, dims, strides)
        return g

    def sigmoid_output_is_an_output():
        g, ts = _mk_gated_graph()
        ts["s"].set_output(True).set_dim((B, H, S, _D256)).set_stride((S * H * _D256, _D256, H * _D256, 1))
        return g

    def second_sdpa():
        g, ts = _mk_gated_graph()
        o2, _ = g.sdpa(name="s2", q=ts["q"], k=ts["k"], v=ts["v"], attn_scale=0.1, generate_stats=False)
        _finish_output(o2, (B, H, S, _D256), (S * H * _D256, _D256, H * _D256, 1))
        return g

    def relu_tail():
        g, ts = _mk_gated_graph()
        r = g.relu(input=ts["o"], name="r")
        r.set_output(True).set_dim((B, H, S, _D256)).set_stride((S * H * _D256, _D256, H * _D256, 1))
        return g

    def mul_by_g_without_sigmoid():
        g = _mk_graph()
        q, k, v, dims, strides = _mk_qkv(g, d=_D256)
        gate = g.tensor(dim=dims, stride=strides, data_type=DTYPE, name="gate")
        o_v, _ = g.sdpa(name="s", q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
        o_v.set_dim(dims).set_stride(strides)
        _finish_output(g.mul(a=o_v, b=gate), dims, strides)
        return g

    return [
        ("non-virtual-o_v", non_virtual_o_v),
        ("sigmoid(o_v)*g", sigmoid_of_o_v_times_g),
        ("g-produced-by-a-node", g_produced_by_a_node),
        ("s-marked-output", sigmoid_output_is_an_output),
        ("second-sdpa", second_sdpa),
        ("relu-tail", relu_tail),
        ("mul-without-sigmoid", mul_by_g_without_sigmoid),
    ]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("case", [pytest.param(b, id=i) for i, b in _malformed_cases()])
def test_gate_tail_rejects_malformed_shapes(monkeypatch, case):
    """Anything that is not EXACTLY the tail is "not ours": analyze() returns
    None (the graph is not a single sdpa forward), so no FROST row is eligible
    and the classic path serves it."""
    _rubin(monkeypatch)
    g = case()
    assert ga.analyze(g) is None
    assert not _eligible(g)


@pytest.mark.cpu_only_test
def test_gate_tail_declines_a_broadcast_g_and_an_undeclared_o_v(monkeypatch):
    """Two LEGAL graphs (a broadcasting pointwise mul; a virtual O_v the user did
    not declare) that the tail matcher DOES recognise and every row then
    declines BY MESSAGE -- never facts.invalid, so the backend still serves them."""
    _rubin(monkeypatch)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d256_lookahead")
    g, ts = _mk_gated_graph(gate_dims=(B, 1, S, _D256))
    facts = _facts(g)
    assert facts.has_epilogue_gate is True and facts.epilogue_gate_shape_ok is False
    assert not _eligible(g)
    assert "shape" in engines.analyze_for(spec, g)[1]
    g, ts = _mk_gated_graph(declare_o_v=False)
    facts = _facts(g)
    assert facts.has_epilogue_gate is True and facts.sdpa_o_virtual_declared is False
    assert not _eligible(g)
    assert "set_dim" in engines.analyze_for(spec, g)[1]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "gate_strides,accepted",
    [((H * S * _D256, S * _D256, _D256, 1), True), ((S * H * 260, 260, H * 260, 1), False)],
    ids=["head-major", "unaligned-head-stride"],
)
def test_gate_tail_uses_native_dense_stride_contract(monkeypatch, gate_strides, accepted):
    """Aligned head-major gates bind directly; unaligned pitches decline early."""
    _rubin(monkeypatch)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d256_lookahead")
    g, ts = _mk_gated_graph(gate_strides=gate_strides)
    facts = _facts(g)
    assert facts.has_epilogue_gate is True and facts.epilogue_gate_t is ts["gate"]
    assert facts.epilogue_gate_shape_ok is True
    assert facts.epilogue_gate_layout_ok is accepted
    reason = engines.analyze_for(spec, g)[1]
    assert (reason is None) is accepted
    if not accepted:
        assert "zero-copy" in reason
    assert _eligible(_mk_gated_graph()[0]) == {"sdpa_fwd_sm107_d256_lookahead", "sdpa_fwd_sm107_d256_swap_ab"}


@pytest.mark.cpu_only_test
def test_virtual_amax_o_is_not_a_fact():
    """``sdpa_fp8`` RETURNS its Amax_O port unconditionally; only a real
    (set_output(True), non-virtual) tensor is a requested output.  A virtual one
    used to enter SdpaBinding and make the plan demand a buffer nobody has
    ("missing buffers" at execute) -- and it is what has_amax_o=False folds out."""
    import math

    dims, strides = (B, H, S, 128), (S * H * 128, 128, H * 128, 1)

    def build(request_amax_o):
        gg = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        qq = gg.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="q")
        kk = gg.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="k")
        vv = gg.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="v")
        ss = [gg.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT) for _ in range(6)]
        o, _stats, _amx_s, amx_o = gg.sdpa_fp8(
            q=qq,
            k=kk,
            v=vv,
            descale_q=ss[0],
            descale_k=ss[1],
            descale_v=ss[2],
            descale_s=ss[3],
            scale_s=ss[4],
            scale_o=ss[5],
            attn_scale=1.0 / math.sqrt(128),
            generate_stats=False,
            use_causal_mask=True,
        )
        _finish_output(o, dims, strides, dtype=cudnn.data_type.HALF)
        if request_amax_o:
            amx_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
        return gg, amx_o

    g, amx_o = build(request_amax_o=False)
    assert amx_o.is_virtual
    facts = _facts(g)
    assert facts.amax_o_t is None, "a virtual Amax_O is not a requested output"
    assert _sm100_fp8_owner(_facts(g)) in _eligible(g), "and its absence declines nothing"
    g, amx_o = build(request_amax_o=True)
    assert _facts(g).amax_o_t is amx_o
    assert _sm100_fp8_owner(_facts(g)) in _eligible(g)


def test_mxfp8_virtual_amax_o_is_inferred_and_not_a_fact():
    """``sdpa_mxfp8`` infers O / Stats / Amax_O dims the way ``sdpa_fp8`` does
    (PR-B S9): an UNREQUESTED Amax_O -- virtual, never ``set_dim``'d -- passes
    validate() (it used to fail the IR-level Tensor.validate() with
    "dims not set" unless the caller declared the port it never asked for) and
    is not a fact (``amax_o_t is None``), which is what has_amax_o=False folds
    out.  The inference is PROVISIONAL: a caller's explicit set_dim / set_stride
    on every output survives validate() byte-for-byte (a non-row-major Stats
    layout is the witness), and a requested Amax_O is still the fact.  The
    LOWERING mechanism is pinned too, because it was mis-stated once: the
    sdpa-family arm of ``_lower_to_cpp`` pushes whatever dim/stride the IR
    carries, inferred or user-set (only ``push_output_attrs`` is
    user-assigned-only), so C++ receives the virtual ``[1, 1, 1, 1]`` scalar
    -- the state ``sdpa_fp8`` has always produced -- not an undimensioned port."""
    d = 256
    dims, bshd = (B, H, S, d), (S * H * d, d, H * d, 1)
    stats_dims, stats_bsh1 = (B, H, S, 1), (S * H, 1, H, 1)  # deliberately NOT row-major
    e8m0, f8_128x4 = cudnn.data_type.FP8_E8M0, cudnn.tensor_reordering.F8_128x4

    def build(*, request_amax_o):
        gg = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        qq = gg.tensor(dim=dims, stride=bshd, data_type=cudnn.data_type.FP8_E4M3, name="q")
        kk = gg.tensor(dim=dims, stride=bshd, data_type=cudnn.data_type.FP8_E4M3, name="k")
        vv = gg.tensor(dim=dims, stride=bshd, data_type=cudnn.data_type.FP8_E4M3, name="v")

        def sf(sd):  # F8_128x4 scale-factor tensors: Q/K rowwise [B,H,S,d/32], V columnwise [B,H,S/32,d]
            return gg.tensor(dim=list(sd), stride=[sd[1] * sd[2] * sd[3], sd[2] * sd[3], sd[3], 1], data_type=e8m0, reordering_type=f8_128x4)

        o, stats, amx_o = gg.sdpa_mxfp8(
            q=qq,
            k=kk,
            v=vv,
            descale_q=sf((B, H, S, d // 32)),
            descale_k=sf((B, H, S, d // 32)),
            descale_v=sf((B, H, S // 32, d)),
            attn_scale=1.0 / math.sqrt(d),
            generate_stats=True,
            use_causal_mask=True,
        )
        # Builder-time inference (graph-input dims are known): the three ports carry provisional dims.
        assert list(o.dim) == list(dims) and list(stats.dim) == list(stats_dims) and list(amx_o.dim) == [1, 1, 1, 1]
        assert amx_o.is_virtual and stats.is_virtual and o.is_virtual
        # The caller declares what it requests -- O and Stats -- exactly as the block / harness do.
        _finish_output(o, dims, bshd, dtype=cudnn.data_type.HALF)
        stats.set_output(True).set_dim(stats_dims).set_stride(stats_bsh1).set_data_type(cudnn.data_type.FLOAT)
        if request_amax_o:
            amx_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
        return gg, o, stats, amx_o

    mxfp8_name = "sdpa_fwd_sm100_d256_mxfp8_single_q"

    # (a) every output declared explicitly, Amax_O requested: validate() passes, nothing is overridden.
    g, o, stats, amx_o = build(request_amax_o=True)
    g.validate()
    assert g._lowered_graph is None, "an mxfp8 graph a FROST row serves validates natively"
    assert tuple(o.stride) == bshd and tuple(stats.stride) == stats_bsh1, "explicit set_stride must survive the inference"
    assert tuple(o.dim) == dims and tuple(stats.dim) == stats_dims and tuple(amx_o.dim) == (1, 1, 1, 1)
    assert not amx_o.is_virtual
    facts = _facts(g)
    assert facts.amax_o_t is amx_o and facts.is_mxfp8
    assert mxfp8_name in _eligible(g)

    # (b) Amax_O left virtual and UNSET: validate() passes on the inferred [1,1,1,1]; it is not a fact.
    g, o, stats, amx_o = build(request_amax_o=False)
    g.validate()
    assert g._lowered_graph is None
    assert amx_o.is_virtual and list(amx_o.dim) == [1, 1, 1, 1] and list(amx_o.stride) == [1, 1, 1, 1]
    assert not amx_o.dim_assigned and not amx_o.stride_assigned, "inferred, not user-assigned (a set_dim/set_stride would flip these)"
    assert tuple(o.stride) == bshd and tuple(stats.stride) == stats_bsh1
    facts = _facts(g)
    assert facts.amax_o_t is None, "a virtual Amax_O is not a requested output"
    assert facts.is_mxfp8
    assert mxfp8_name in _eligible(g), "and its absence declines nothing"
    # (c) What the classic backend would receive (device-free: lowering builds the C++ graph, it does
    # not validate it): the sdpa-family lowering pushes the IR's dim/stride whether inferred or
    # user-set, so the undeclared Amax_O lands in C++ as a dimensioned VIRTUAL scalar -- the same
    # state sdpa_fp8 has always produced -- and the user's O / Stats layout arrives byte-for-byte.
    g._lower_to_cpp()
    cpp_amax, cpp_o, cpp_stats = (g._cpp_tensors[t.uid] for t in (amx_o, o, stats))
    assert cpp_amax.get_is_virtual() and list(cpp_amax.get_dim()) == [1, 1, 1, 1] and list(cpp_amax.get_stride()) == [1, 1, 1, 1]
    assert not cpp_o.get_is_virtual() and tuple(cpp_o.get_dim()) == dims and tuple(cpp_o.get_stride()) == bshd
    assert tuple(cpp_stats.get_dim()) == stats_dims and tuple(cpp_stats.get_stride()) == stats_bsh1


@pytest.mark.cpu_only_test
def test_override_admission_does_not_load_tensor_or_compiler(monkeypatch):
    """Planning is graph metadata arithmetic, including explicit override-capable plans."""
    import builtins

    graph = _mk_graph(is_override_shape_enabled=True)
    q, k, v, dims, strides = _mk_qkv(graph, d=128)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    facts = _facts(graph)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "cutlass", "cuda") or name.endswith("api_dsl") or name.endswith("prepared"):
            raise AssertionError(f"planning imported a lowering dependency: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for split in (1, 2):
        knobs = engines.SdpaFwdKnobs(sched_policy=0, tile_m=128, tile_n=128, cga=2, pack_gqa=False, split_kv=split)
        assert engines.mismatch(spec.capabilities, facts, knobs) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("entry", ["graph", "standalone"])
@pytest.mark.parametrize("v_stride", [(8, 1), (17, 2), (1, B)])
@pytest.mark.parametrize("split", [1, 4])
def test_fp8_paged_prepared_table_stride_admission(v_stride, split, entry):
    from dataclasses import replace
    from types import SimpleNamespace
    import torch
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    graph = _mk_paged_graph()
    facts = _facts(graph)
    facts.paged_v_table_t.set_stride((v_stride[0], 1, v_stride[1], 1))
    facts = replace(_facts(graph), is_fp8=True, dtype=cudnn.data_type.FP8_E4M3, shape_overrides=True)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == _sm100_fp8_owner(facts))
    if entry == "graph":
        reason = engines._prepared_decline_reason(caps, facts, split)
        assert reason is None
        return

    q = SimpleNamespace(shape=(B, H, 1, 128), stride=(H * 128, 128, H * 128, 1), dtype=torch.float8_e4m3fn)
    o = SimpleNamespace(shape=q.shape, stride=q.stride, dtype=torch.bfloat16)
    api = SimpleNamespace(
        _fp8=True,
        _pertensor=True,
        _device_cc=(10, 0),
        _o_dtype=lambda: torch.bfloat16,
        o_block_scale=0,
        gate_desc=None,
        paged=True,
        thd=False,
        split_kv=split,
        q_desc=q,
        o_desc=o,
        paged_table_stride=(8, 1),
        paged_table_v_stride=v_stride,
    )
    api._prepared_operand_layout = lambda desc: SdpaFwdDslSm100._prepared_operand_layout(api, desc)
    assert SdpaFwdDslSm100._can_prepare_fp8(api)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "thd,override,split,accepted",
    [(False, False, 1, True), (False, False, 4, True), (False, True, 1, False), (True, True, 1, True), (True, False, 1, True), (True, True, 4, False)],
)
@pytest.mark.parametrize("rubin_cc", [(10, 7), (10, 8), (11, 9)])
def test_prepared_mxfp8_override_contract(thd, override, split, accepted, rubin_cc):
    from dataclasses import replace

    graph = _mk_graph()
    q, k, v, dims, strides = _mk_qkv(graph, d=128)
    o, _ = graph.sdpa(q=q, k=k, v=v, attn_scale=0.1, generate_stats=False)
    _finish_output(o, dims, strides)
    facts = replace(_facts(graph), is_mxfp8=True, thd=thd, shape_overrides=override)
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == engines.engine_name(mxfp8=True))
    reason = engines._prepared_decline_reason(caps, facts, split)
    assert (reason is None) == accepted, reason
    if accepted:
        for changed in (dict(o_block_scale=32), dict(has_epilogue_gate=True)):
            assert engines._prepared_decline_reason(caps, replace(facts, **changed), split) is not None
    # The Rubin row's prepared MXFP8 contract: device cc 10.7 only; on cc 10.7 it accepts exactly what the
    # SM100 row accepts (dense split rides the d128 body with half outputs; THD split declines).
    rubin = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == engines.engine_name(arch="sm107", mxfp8=True))
    rubin_facts = replace(facts, device_cc=rubin_cc)
    rubin_accepts = rubin_cc == (10, 7) and accepted
    if rubin_accepts and split > 1:
        for changed in (dict(d_qk=192), dict(dtype_o=cudnn.data_type.FP8_E4M3)):
            assert engines._prepared_decline_reason(rubin, replace(rubin_facts, **changed), split) is not None, changed
    rubin_reason = engines._prepared_decline_reason(rubin, rubin_facts, split)
    assert (rubin_reason is None) == rubin_accepts, (thd, override, split, rubin_cc, rubin_reason)


# --- paged MXFP8 (block-scale pools behind the block tables) ------------------

MXFP8_ENGINE = "sdpa_fwd_sm100_d256_mxfp8_single_q"


def _mk_paged_mxfp8(*, page=128, max_pages=8, d=256, kh=2, s_q=1, thd=False, v_nhd=False, q_bhsd=False, dtype=cudnn.data_type.FP8_E4M3, q_unaligned=False):
    """sdpa_mxfp8 over HND page pools + pool-shaped descales."""
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    num_pages = B * max_pages + 3
    q_dims = (B, H, s_q, d)
    q_strides = (H * s_q * d, s_q * d, d, 1) if q_bhsd else (s_q * H * d, d, H * d, 1)
    if q_unaligned:
        q_strides = (H * s_q * (d + 1), s_q * (d + 1), d + 1, 1)
    pool_dims = (num_pages, kh, page, d)
    hnd = (kh * page * d, page * d, d, 1)
    nhd = (page * kh * d, d, kh * d, 1)
    q = g.tensor(dim=q_dims, stride=q_strides, data_type=dtype, name="q")
    k = g.tensor(dim=pool_dims, stride=hnd, data_type=dtype, name="k")
    v = g.tensor(dim=pool_dims, stride=nhd if v_nhd else hnd, data_type=dtype, name="v")

    def sf(dims):
        return g.tensor(
            dim=dims,
            stride=(dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1),
            data_type=cudnn.data_type.FP8_E8M0,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )

    dq = sf((B, H, 128, d // 32))
    dk = sf((num_pages, kh, page, d // 32))
    dv = sf((num_pages, kh, page // 32, d))
    i32 = cudnn.data_type.INT32
    tk = g.tensor(dim=(B, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=i32, name="tk")
    tv = g.tensor(dim=(B, 1, max_pages, 1), stride=(max_pages, max_pages, 1, 1), data_type=i32, name="tv")
    sq_t = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32, name="sq")
    sk_t = g.tensor(dim=(B, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32, name="sk")
    if thd:  # ragged Q/O: packed tokens + (B+1,) offsets
        q.set_ragged_offset(g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32, name="qro"))
    o, _, amax_o = g.sdpa_mxfp8(
        q=q,
        k=k,
        v=v,
        descale_q=dq,
        descale_k=dk,
        descale_v=dv,
        attn_scale=0.1,
        generate_stats=False,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=sk_t,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=max_pages * page,
    )
    _finish_output(o, q_dims, q_strides, cudnn.data_type.BFLOAT16)
    if thd:
        o.set_ragged_offset(g.tensor(dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32, name="oro"))
    amax_o.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    return g


def _mxfp8_reason(g, name=None):
    from frost_test_utils import mxfp8_engine_name

    facts = _facts(g)
    name = name or mxfp8_engine_name("sm100", facts.d_qk, facts.d_v)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == name)
    return engines.analyze_for(spec, g)[1]


@pytest.mark.cpu_only_test
def test_paged_mxfp8_probe_accepts_and_declines():
    """Facts of an MXFP8 graph over F8_128x4 pools, and the row's plan-time gates."""
    g = _mk_paged_mxfp8()
    facts = _facts(g)
    assert facts.is_mxfp8 and facts.has_paged_kv and facts.page_size == 128 and facts.s_kv == 8 * 128
    assert tuple(facts.sf_k_t.get_dim()) == (B * 8 + 3, 2, 128, 8)
    assert tuple(facts.sf_v_t.get_dim()) == (B * 8 + 3, 2, 4, 256)
    assert MXFP8_ENGINE in _eligible(g)
    for kw in (dict(page=256), dict(d=128)):
        assert _mxfp8_reason(_mk_paged_mxfp8(**kw)) is None, kw
    # Exact D512 has explicit owners; paged KV carries per-batch lengths, so output-slice recompute serves it.
    assert "owned by" in _mxfp8_reason(_mk_paged_mxfp8(d=512), "sdpa_fwd_prefill_sm100_mxfp8")
    assert _mxfp8_reason(_mk_paged_mxfp8(d=512), "sdpa_fwd_sm100_d512_mxfp8_slice_recompute") is None
    # a page holds whole 128-row SF atoms
    reason = _mxfp8_reason(_mk_paged_mxfp8(page=64))
    assert reason is not None and "multiple of 128" in reason, reason
    reason = _mxfp8_reason(_mk_paged_mxfp8(thd=True))
    assert reason is not None and "THD" in reason, reason
    assert _mxfp8_reason(_mk_paged_mxfp8(q_bhsd=True, s_q=4)) is None
    reason = _mxfp8_reason(_mk_paged_mxfp8(q_unaligned=True, s_q=4))
    assert reason is not None and "16-byte outer-stride alignment" in reason, reason


@pytest.mark.cpu_only_test
def test_paged_mxfp8_accepts_mixed_pool_layouts():
    g = _mk_paged_mxfp8(v_nhd=True)
    facts = _facts(g)
    assert facts.is_mxfp8 and facts.has_paged_kv
    assert MXFP8_ENGINE in _eligible(g)


# ---------------------------------------------------------------------------
# The per-tensor FP8 backward node (sdpa_fp8_backward, NodeType.SDPA_FP8_BWD):
# the facts of cuDNN's fp8-backward contract, the manifest anchor, and the C++
# node's d_qk == d_v == 256 admission on Rubin -- the graph prerequisites of a
# per-tensor FP8 d256 backward row.  No row claims the node yet, so every
# probe must DECLINE it by message (never raise, never return None).
# ---------------------------------------------------------------------------

_FP8 = cudnn.data_type.FP8_E4M3
_FP8_BWD_D = 256
# Every scalar of cuDNN's sdpa_fp8_backward, in the op's positional order, and
# the analyzer fact each one lands on.
_FP8_BWD_SCALAR_FACTS = {
    "descale_q": "descale_q_t",
    "descale_k": "descale_k_t",
    "descale_v": "descale_v_t",
    "descale_o": "descale_o_t",
    "descale_dO": "descale_do_t",
    "descale_s": "descale_s_t",
    "descale_dP": "descale_dp_t",
    "scale_s": "scale_s_t",
    "scale_dQ": "scale_dq_t",
    "scale_dK": "scale_dk_t",
    "scale_dV": "scale_dv_t",
    "scale_dP": "scale_dp_t",
}
_FP8_BWD_SCALARS = tuple(_FP8_BWD_SCALAR_FACTS)
_FP8_BWD_AMAX_FACTS = {"amax_dQ": "amax_dq_t", "amax_dK": "amax_dk_t", "amax_dV": "amax_dv_t", "amax_dP": "amax_dp_t"}
_FP8_BWD_AMAX = tuple(_FP8_BWD_AMAX_FACTS)


def _mk_fp8_bwd_graph(d=_FP8_BWD_D, *, h_kv=H, o_dtype=_FP8, grad_dtypes=(_FP8, _FP8, _FP8), request_amax=(), drop=(), sm_version=None, **bwd_kwargs):
    """cuDNN's ``sdpa_fp8_backward`` at head dim ``d``: FP8 Q/K/V/O/dO, fp32
    Stats, the twelve (1, 1, 1, 1) fp32 descales / scales, dQ/dK/dV in
    ``grad_dtypes``.  ``request_amax`` names the amax outputs declared real,
    ``drop`` the scalars passed as None.  ``sm_version`` is forwarded to the
    C++ graph, whose pre_validate then skips the device query -- a host-side
    fake device.  Returns ``(graph, {port: tensor})``."""
    g = cudnn.pygraph(io_data_type=_FP8, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, sm_version=sm_version)
    q_dims, q_strides = (B, H, S, d), _bshd_strides(H, S, d)
    kv_dims, kv_strides = (B, h_kv, S, d), _bshd_strides(h_kv, S, d)
    ts = dict(
        q=g.tensor(dim=q_dims, stride=q_strides, data_type=_FP8, name="q"),
        k=g.tensor(dim=kv_dims, stride=kv_strides, data_type=_FP8, name="k"),
        v=g.tensor(dim=kv_dims, stride=kv_strides, data_type=_FP8, name="v"),
        o=g.tensor(dim=q_dims, stride=q_strides, data_type=o_dtype, name="o"),
        dO=g.tensor(dim=q_dims, stride=q_strides, data_type=_FP8, name="dO"),
        stats=g.tensor(dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=cudnn.data_type.FLOAT, name="stats"),
    )
    for name in _FP8_BWD_SCALARS:
        ts[name] = None if name in drop else g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name=name)
    outs = g.sdpa_fp8_backward(name="fb", attn_scale=1.0 / math.sqrt(d), **ts, **bwd_kwargs)
    ts.update(zip(("dQ", "dK", "dV") + _FP8_BWD_AMAX, outs))
    for name, dims, strides, dt in (
        ("dQ", q_dims, q_strides, grad_dtypes[0]),
        ("dK", kv_dims, kv_strides, grad_dtypes[1]),
        ("dV", kv_dims, kv_strides, grad_dtypes[2]),
    ):
        _finish_output(ts[name], dims, strides, dtype=dt)
    for name in request_amax:
        _finish_output(ts[name], (1, 1, 1, 1), (1, 1, 1, 1), dtype=cudnn.data_type.FLOAT)
    return g, ts


@pytest.mark.cpu_only_test
def test_fp8_bwd_node_is_an_sdpa_backward_graph():
    """SDPA_FP8_BWD is one of the analyzer's node types and names the backward
    family in the manifest.  Both were missing: ``analyze`` returned None and
    ``family_for`` classified the graph as nobody's, so no backward row could
    ever have been probed against it."""
    from cudnn.engines import manifest

    g, _ = _mk_fp8_bwd_graph()
    assert ga._single_sdpa_node(g) is not None
    assert cudnn.NodeType.SDPA_FP8_BWD in ga._SDPA_NODE_TYPES
    assert manifest._ANCHOR_NODE_TO_FAMILY["SDPA_FP8_BWD"] == "frost_sdpa_bwd"
    assert manifest.family_for(g).name == "frost_sdpa_bwd"


@pytest.mark.cpu_only_test
def test_fp8_bwd_facts_extracted():
    g, ts = _mk_fp8_bwd_graph(use_causal_mask=True)
    facts = _facts(g)
    assert facts.is_backward and facts.is_fp8 and not facts.is_mxfp8
    assert (facts.b, facts.h_q, facts.h_kv, facts.s_q, facts.s_kv, facts.d_qk, facts.d_v) == (B, H, H, S, S, _FP8_BWD_D, _FP8_BWD_D)
    assert facts.dtype == _FP8 and facts.uniform_dtype
    assert facts.dtype_o == _FP8 and facts.uniform_out_dtype, "dtype_o is the GRADIENT dtype on the fp8 backward"
    assert facts.causal and facts.right_bound == 0 and not facts.bottom_right
    assert facts.bshd_layout and facts.dense_layout
    assert facts.scale == pytest.approx(1.0 / math.sqrt(_FP8_BWD_D))
    for port, fact in (
        ("q", "q_t"),
        ("k", "k_t"),
        ("v", "v_t"),
        ("o", "o_t"),
        ("dO", "do_t"),
        ("stats", "stats_t"),
        ("dQ", "dq_t"),
        ("dK", "dk_t"),
        ("dV", "dv_t"),
    ):
        assert getattr(facts, fact) is ts[port], port
    # Every scalar of the contract is a fact, by identity.
    for port, fact in _FP8_BWD_SCALAR_FACTS.items():
        assert getattr(facts, fact) is ts[port], port
    # The op RETURNS its amax ports unconditionally; undeclared ones are not facts.
    for fact in _FP8_BWD_AMAX_FACTS.values():
        assert getattr(facts, fact) is None, fact
    assert not facts.has_amax_dgrad
    # Forward-only per-tensor FP8 refs stay unset.
    assert facts.scale_o_t is None and facts.amax_s_t is None and facts.amax_o_t is None and facts.sf_o_t is None and facts.o_block_scale == 0
    assert (facts.sf_q_t, facts.sf_k_t, facts.sf_v_t) == (None, None, None), "scalar descales are not block-scale SF tensors"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("requested", [_FP8_BWD_AMAX, ("amax_dP",), ("amax_dV",)], ids=["all-four", "dP-only", "dV-only"])
def test_fp8_bwd_requested_amax_outputs_are_facts(requested):
    """Only a set_output(True) amax is a requested output (the Amax_S / Amax_O
    convention); ``has_amax_dgrad`` folds all four, amax_dP included."""
    g, ts = _mk_fp8_bwd_graph(request_amax=requested)
    facts = _facts(g)
    for port, fact in _FP8_BWD_AMAX_FACTS.items():
        assert getattr(facts, fact) is (ts[port] if port in requested else None), port
    assert facts.has_amax_dgrad


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("missing", _FP8_BWD_SCALARS)
def test_fp8_bwd_missing_scalar_is_invalid(missing):
    """Every one of the twelve is a REQUIRED positional of the op (C++ builder and
    pybind alike), so a graph without one is malformed for every engine --
    ``invalid``, naming the op and the port."""
    g, _ = _mk_fp8_bwd_graph(drop=(missing,))
    facts = ga.analyze(g)
    assert facts is not None and facts.invalid is not None
    assert "sdpa_fp8_backward" in facts.invalid and missing in facts.invalid


@pytest.mark.cpu_only_test
def test_fp8_bwd_dtype_facts():
    bf16 = cudnn.data_type.BFLOAT16
    # Half gradients (what the backend allows on Blackwell): dtype_o follows dQ.
    facts = _facts(_mk_fp8_bwd_graph(grad_dtypes=(bf16, bf16, bf16))[0])
    assert facts.dtype == _FP8 and facts.uniform_dtype and facts.dtype_o == bf16 and facts.uniform_out_dtype
    # One gradient off: the triple is not uniform.
    facts = _facts(_mk_fp8_bwd_graph(grad_dtypes=(_FP8, bf16, _FP8))[0])
    assert facts.dtype_o == _FP8 and not facts.uniform_out_dtype
    # O is an FP8 PAYLOAD (it carries descale_o): a half O breaks payload
    # uniformity, not the gradient side.
    facts = _facts(_mk_fp8_bwd_graph(o_dtype=bf16)[0])
    assert not facts.uniform_dtype and facts.dtype_o == _FP8 and facts.uniform_out_dtype
    # GQA is geometry, as on every backward.
    facts = _facts(_mk_fp8_bwd_graph(h_kv=H // 4)[0])
    assert (facts.h_q, facts.h_kv) == (H, H // 4)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 7), (10, 0), (10, 3), (12, 0), (8, 0)], ids=["sm107", "sm100", "sm103", "sm120", "sm80"])
def test_fp8_bwd_every_other_row_declines_by_message(monkeypatch, cc):
    """SM100/103, SM107 and SM120 each serve D256 per-tensor FP8 backward;
    every other backward row and every forward row declines with a reason.
    A row in the device's SM range reaches the quantization-family gate.
    """
    monkeypatch.setattr(ga, "_device_cc", lambda: cc)
    g, _ = _mk_fp8_bwd_graph(use_causal_mask=True)
    facts = _facts(g)
    served = {
        (10, 0): {"sdpa_bwd_d512_fp8", "sdpa_bwd_sm100_d256_fp8"},
        (10, 3): {"sdpa_bwd_d512_fp8", "sdpa_bwd_sm100_d256_fp8"},
        (10, 7): {"sdpa_bwd_sm107_fp8"},
        (12, 0): {"sdpa_bwd_sm120_fp8"},
    }.get(cc, set())
    assert _bwd_eligible(g) == served and not _eligible(g)
    sm = cc[0] * 10 + cc[1]
    for spec in bwd_engines.ENGINE_SPECS:
        reason = bwd_engines.mismatch(spec.capabilities, facts)
        if spec.name in served:
            assert reason is None, (spec.name, reason)
            continue
        assert isinstance(reason, str) and reason, spec.name
        if spec.capabilities.sm_lo <= sm <= spec.capabilities.sm_hi and not spec.capabilities.is_fp8:
            assert "serves only" in reason, (spec.name, reason)
    for spec in engines.ENGINE_SPECS:
        assert "forward" in (engines.mismatch(spec.capabilities, facts) or ""), spec.name


@pytest.mark.cpu_only_test
def test_fp8_bwd_graph_validates_natively_with_a_frost_candidate():
    """With FROST on (the suite's autouse opt-in), the family anchor is what
    routes validate() to the python-native validator -- which already covered
    SDPA_FP8_BWD -- and defers the backend's verdict to planning.  That deferral
    is the mechanism by which a frontend-only row can serve a graph the installed
    backend has no plan for."""
    g, _ = _mk_fp8_bwd_graph(use_causal_mask=True)
    g.validate()
    assert g._lowered_graph is None


@pytest.mark.parametrize(
    "d, sm_version, admitted",
    [
        (256, 107, True),
        (256, 110, True),
        (256, 119, True),
        (256, 120, False),
        (256, 100, False),
        (256, 103, False),
        (128, 107, True),
        (128, 100, True),
    ],
    ids=["d256-sm107", "d256-sm110", "d256-sm119", "d256-sm120", "d256-sm100", "d256-sm103", "d128-sm107", "d128-sm100"],
)
def test_fp8_bwd_d256_admitted_by_the_cpp_node_on_rubin(monkeypatch, d, sm_version, admitted):
    """The C++ node (``sdpa_fp8_bwd.h`` pre_validate_node) admits per-tensor FP8
    d_qk == d_v == 256 on the Rubin line ONLY -- SM 10.7-11.9, the range of the
    one row that serves it (``sdpa_bwd_sm107_fp8``) -- for the frontend engines,
    spelled like the MXFP8 d256 exemption; below Rubin AND on SM120 the classic
    ``hidden_dim`` decline stands (an unbounded ``>= 107`` admitted SM120 and
    failed late in create_execution_plans -- CodeRabbit on #1212), and d <= 128
    is unchanged everywhere.  Host-side: the
    pygraph's ``sm_version`` pre-sets the C++ context, so
    populate_sm_version_from_device() never queries a device.  The graph gets no
    python candidate so validate() takes the classic eager C++ path -- with one it
    would defer the backend's verdict to planning (previous test).  The env flag
    alone no longer withholds the family: sdpa_bwd_sm100 is offered by default."""
    from cudnn._pygraph import pygraph

    monkeypatch.setattr(pygraph, "_candidate_engines", lambda self: [])
    g, _ = _mk_fp8_bwd_graph(d=d, sm_version=sm_version, request_amax=_FP8_BWD_AMAX, use_causal_mask=True)
    if admitted:
        g.validate()
        assert g._lowered_graph is not None, "classic path: the C++ graph validated the node"
    else:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="hidden_dim"):
            g.validate()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "shape,thd,admitted",
    [((576, 512), False, True), ((576, 512), True, True), ((568, 512), False, False), ((576, 504), False, False), ((384, 256), True, True)],
)
def test_native_d576_admission_preserves_other_head_envelopes(shape, thd, admitted):
    from dataclasses import replace

    facts = replace(_facts(_mk_eligible_graph()), d_qk=shape[0], d_v=shape[1], thd=thd)
    owner = "sdpa_fwd_sm100_d512_2x2" if facts.d_qk > 512 else "sdpa_fwd_sm100_d512_role_split"
    spec = next(s for s in engines.ENGINE_SPECS if s.name == owner)
    reason = engines.mismatch(spec.capabilities, facts, engines.SdpaFwdKnobs(cga=2 if facts.d_qk > 512 else 4, pack_gqa=False))
    assert (reason is None) == admitted, reason


@pytest.mark.cpu_only_test
def test_native_d576_thd_requires_matching_native_extension(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    facts = replace(_facts(_mk_eligible_graph()), d_qk=576, d_v=512, thd=True)
    caps = next(
        s.capabilities
        for s in engines.ENGINE_SPECS
        if s.name
        == (
            "sdpa_fwd_sm100_d512_2x2" if facts.d_qk == 576 else "sdpa_fwd_sm100_d512_role_split" if facts.d_qk == facts.d_v == 512 else "sdpa_fwd_prefill_sm100"
        )
    )
    knobs = engines.SdpaFwdKnobs(cga=2, pack_gqa=False)
    assert engines.mismatch(caps, facts, knobs) is None
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", SimpleNamespace(supports_physical_origins=True))
    reason = engines.mismatch(caps, facts, knobs)
    assert "native D576x512 THD requires the matching" in reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("shape,admitted", [((576, 512), True), ((512, 512), False)])
def test_native_d576_dense_padding_split_admission(shape, admitted):
    from dataclasses import replace

    facts = replace(_facts(_mk_eligible_graph()), d_qk=shape[0], d_v=shape[1], padded=True)
    caps = next(
        s.capabilities
        for s in engines.ENGINE_SPECS
        if s.name
        == (
            "sdpa_fwd_sm100_d512_2x2" if facts.d_qk == 576 else "sdpa_fwd_sm100_d512_role_split" if facts.d_qk == facts.d_v == 512 else "sdpa_fwd_prefill_sm100"
        )
    )
    reason = engines.mismatch(caps, facts, engines.SdpaFwdKnobs(cga=2 if shape[0] == 576 else 4, split_kv=4, pack_gqa=False))
    assert (reason is None) == admitted, reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("splits", [2, 5])
def test_native_d576_thd_split_admission(monkeypatch, cc, packed, splits):
    from dataclasses import replace

    facts = replace(_facts(_mk_eligible_graph()), device_cc=cc, d_qk=576, d_v=512, thd=True, stats_t=None)
    caps = next(
        s.capabilities
        for s in engines.ENGINE_SPECS
        if s.name
        == (
            "sdpa_fwd_sm100_d512_2x2" if facts.d_qk == 576 else "sdpa_fwd_sm100_d512_role_split" if facts.d_qk == facts.d_v == 512 else "sdpa_fwd_prefill_sm100"
        )
    )
    reason = engines.mismatch(caps, facts, engines.SdpaFwdKnobs(cga=2, split_kv=splits, pack_gqa=packed))
    assert reason is None, reason

    from cudnn.api_base import TensorDesc
    from cudnn.sdpa.fwd import api_dsl, config_sm100

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: cc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(api_dsl, "_device_sm_count", lambda device: 148)

    def desc(heads, tokens, width):
        return TensorDesc(torch.bfloat16, (3, heads, tokens, width), (tokens * heads * width, width, heads * width, 1), (3, 1, 2, 0), "cuda:0")

    api = api_dsl.SdpaFwdDslSm100(
        desc(24, 256, 576),
        desc(2, 384, 576),
        desc(2, 384, 512),
        desc(24, 256, 512),
        thd=True,
        cga=2,
        split_kv=splits,
        pack_gqa=packed,
        seq_kv_lens_present=True,
        cu_seq_q_lens=True,
        cu_seq_kv_lens=True,
    )
    assert api.check_support()
    cfg = config_sm100.make_cfg_d512_2x2(api.template_params(), cga_m=2)[0]
    assert cfg.THD_VARLEN and cfg.SPLIT_KV == splits
    assert cfg.TILE_K == 576 and cfg.TILE_O == 512
    bounded_override = replace(facts, shape_overrides=True, max_total_seq_len_q=None)
    assert engines.mismatch(caps, bounded_override, engines.SdpaFwdKnobs(cga=2, split_kv=splits, pack_gqa=packed)) is None


@pytest.mark.cpu_only_test
def test_native_d576_thd_split_requires_matching_extension(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    facts = replace(_facts(_mk_eligible_graph()), d_qk=576, d_v=512, thd=True, stats_t=None)
    caps = next(
        s.capabilities
        for s in engines.ENGINE_SPECS
        if s.name
        == (
            "sdpa_fwd_sm100_d512_2x2" if facts.d_qk == 576 else "sdpa_fwd_sm100_d512_role_split" if facts.d_qk == facts.d_v == 512 else "sdpa_fwd_prefill_sm100"
        )
    )
    knobs = engines.SdpaFwdKnobs(cga=2, split_kv=5, pack_gqa=True)
    assert engines.mismatch(caps, facts, knobs) is None
    # Preserve every parent extension capability; omit only this new ABI.
    previous_features = {
        name: getattr(cudnn._pybind_module._SdpaThdBinder, name)
        for name in dir(cudnn._pybind_module._SdpaThdBinder)
        if name.startswith("supports_") and name != "supports_native_d576_packed_split"
    }
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", SimpleNamespace(**previous_features))
    assert "native D576x512 THD split requires the matching" in engines.mismatch(caps, facts, knobs)
    # The unsplit parent remains supported by this older extension.
    assert engines.mismatch(caps, facts, engines.SdpaFwdKnobs(cga=2, split_kv=1, pack_gqa=True)) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("sink", [False, True])
def test_native_d576_thd_split_scope(paged, sink):
    from dataclasses import replace

    graph = _mk_paged_graph(d=576, d_v=512, sink=sink) if paged else _mk_eligible_graph()
    facts = replace(_facts(graph), d_qk=576, d_v=512, thd=True, stats_t=None, has_sink=sink)
    caps = next(
        s.capabilities
        for s in engines.ENGINE_SPECS
        if s.name
        == (
            "sdpa_fwd_sm100_d512_2x2" if facts.d_qk == 576 else "sdpa_fwd_sm100_d512_role_split" if facts.d_qk == facts.d_v == 512 else "sdpa_fwd_prefill_sm100"
        )
    )
    knobs = engines.SdpaFwdKnobs(cga=2, split_kv=5, pack_gqa=True)
    assert engines.mismatch(caps, facts, knobs) is None
    assert engines.mismatch(caps, facts, replace(knobs, cga=1)) is not None
    assert engines.mismatch(caps, replace(facts, has_epilogue_gate=True), knobs) is not None
    assert not engines.thd_split_domain(caps, replace(facts, shape_overrides=True, max_total_seq_len_q=facts.b * facts.s_q + 1))


@pytest.mark.cpu_only_test
def test_paged_independent_pool_counts_are_capability_gated(monkeypatch):
    graph = _mk_paged_graph()
    original = _facts(graph)
    for node in (original.q_t, original.o_t):
        node.set_dim((B, H, 8, 128)).set_stride((8 * H * 128, 128, H * 128, 1))
    dims = tuple(original.v_t.get_dim())
    original.v_t.set_dim((dims[0] + 3, *dims[1:]))
    monkeypatch.setattr(ga, "_device_cc", lambda: (8, 0))
    facts = _facts(graph)
    assert engines.mismatch(engines._sm80_f16_k_prefetch_spec().capabilities, facts) is None
    from dataclasses import replace

    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    assert "equal K/V" in engines.mismatch(caps, replace(facts, device_cc=(10, 0)))
    original.v_t.set_dim((dims[0], dims[1], dims[2] * 2, dims[3]))
    assert ga.analyze(graph).invalid is not None


@pytest.mark.cpu_only_test
def test_direct_batch_invariant_facts_name_the_decode_class():
    """Facts built with batch_invariant=True and no class are the decode-optimized class: the BI rows admit and recommend
    them; the prefill-optimized class is declined by a decode-only row."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics

    dt = cudnn.data_type.BFLOAT16
    facts = ga.SdpaGraphFacts(
        b=2, h_q=8, h_kv=8, s_q=600, s_kv=600, d_qk=128, d_v=128, dtype=dt, dtype_o=dt, causal=True, bottom_right=True, device_cc=(10, 0), batch_invariant=True
    )
    assert facts.bi_class == ga.BI_DECODE_OPTIMIZED
    spec = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_bi")
    assert engines.mismatch(spec.capabilities, facts) is None
    assert heuristics.recommend("A", facts, {spec.name: 20572})
    quad = next(s for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_sm100_bi_quad")
    assert "batch-invariant class" in engines.mismatch(quad.capabilities, replace(facts, d_qk=64, d_v=64, bi_class=ga.BI_PREFILL_OPTIMIZED))
