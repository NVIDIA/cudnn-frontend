# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDPA-forward family's backend planning guard (``sdpa/fwd/backend_guard.py``, declared through
``manifest.EngineFamily.backend_guard``): on cc 10.7 the cuDNN backend crashes the process while planning (9.26 / 9.27:
the heuristics) or building (9.28: the plan build) a single-query MXFP8 graph without a sink token, so planning records a
backend decline instead of asking.  Host-only: the
facts are synthetic, or the device is modelled as cc 10.7 with the sm_107a DSL target (``rubin_host``, the way
test_sdpa_fwd_heuristics.py::sm107_metadata_target models it), and nothing is ever built or executed."""

import math
import os

import pytest

import cudnn
from cudnn._pygraph import cudnn_graph_not_supported, pygraph
from cudnn.engines import manifest
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID, is_python_engine
from cudnn.sdpa import graph_analyzer
from cudnn.sdpa.fwd.backend_guard import SQ1_MXFP8_PLANNING_CRASH_FIXED_IN, backend_guard
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts
from frost_test_utils import requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl]

_ROW = "sdpa_fwd_sm107_d128_mxfp8_multi_q"  # the cc 10.7 owner of the D128 graphs below
_GUARD = "backend crashes the process while planning or building single-query MXFP8 SDPA graphs on cc 10.0 / 10.3 / 10.7"
_TAIL = "the backend is not consulted for this graph"
_FAMILY = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd")


def _facts(**over):
    base = dict(
        b=4,
        h_q=8,
        h_kv=2,
        s_q=1,
        s_kv=2048,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.BFLOAT16,
        is_mxfp8=True,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    base.update(over)
    return SdpaGraphFacts(**base)


@pytest.fixture
def crashing_backend(monkeypatch):
    """A cuDNN 9.26.0 backend -- below any SQ1_MXFP8_PLANNING_CRASH_FIXED_IN that may be recorded, so the guard is armed --
    modelled on any host.  The guard reads ``cudnn.backend_version()`` at call time and the CI lanes run a newer cuDNN (9.28)
    than the login box (9.26), so every test of the ARMED guard pins the version instead of inheriting the installed
    library's: the day a fix version is recorded these tests keep describing the armed regime (test_version_bound covers the
    boundary itself)."""
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92600)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.26.0")


@pytest.fixture
def rubin_host(crashing_backend, monkeypatch):
    """A cc 10.7 device with the sm_107a DSL target, the cuDNN 9.26 backend of ``crashing_backend`` and the flag deleted,
    modelled on any host."""
    from cudnn.frost import buffers

    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (10, 7))
    monkeypatch.setattr(graph_analyzer, "_device_sm_count", lambda: 216)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)


def _mxfp8_graph(b=4, hq=8, hk=2, sq=1, skv=2048, d=128, dv=128, bshd=True, stats=False, sink=False, unaligned_k=False):
    """A dense graph.sdpa_mxfp8 forward declared as test/python/sdpa/mxfp8.py declares it (BSHD or BHSD strides)."""
    ceil_div = lambda a, m: -(-a // m)  # noqa: E731
    itype = cudnn.data_type.FP8_E4M3
    g = pygraph(io_data_type=itype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    d_scale_pad = ceil_div(ceil_div(d, 32), 4) * 4
    dv_pad = ceil_div(dv, 128) * 128
    s_q_pad, s_kv_pad, s_kv_scale_pad = ceil_div(sq, 128) * 128, ceil_div(skv, 128) * 128, ceil_div(ceil_div(skv, 32), 4) * 4

    def sf(dims, name):
        return g.tensor(
            dim=dims,
            stride=(dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1),
            data_type=cudnn.data_type.FP8_E8M0,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
            name=name,
        )

    q_stride = (sq * hq * d, d, hq * d, 1) if bshd else (hq * sq * d, sq * d, d, 1)
    o_stride = (sq * hq * dv, dv, hq * dv, 1) if bshd else (hq * sq * dv, sq * dv, dv, 1)
    k_stride = (skv * hk * d, d, hk * d, 1) if bshd else (hk * skv * d, skv * d, d, 1)
    if unaligned_k:
        k_stride = (hk * skv * (d + 1), skv * (d + 1), d + 1, 1)
    v_stride = (skv * hk * dv, dv, hk * dv, 1) if bshd else (hk * skv * dv, skv * dv, dv, 1)
    q = g.tensor(dim=(b, hq, sq, d), stride=q_stride, data_type=itype, name="q")
    k = g.tensor(dim=(b, hk, skv, d), stride=k_stride, data_type=itype, name="k")
    v = g.tensor(dim=(b, hk, skv, dv), stride=v_stride, data_type=itype, name="v")
    kw = dict(
        q=q,
        k=k,
        v=v,
        descale_q=sf((b, hq, s_q_pad, d_scale_pad), "sf_q"),
        descale_k=sf((b, hk, s_kv_pad, d_scale_pad), "sf_k"),
        descale_v=sf((b, hk, s_kv_scale_pad, dv_pad), "sf_v"),
        attn_scale=1.0 / math.sqrt(d),
        generate_stats=stats,
    )
    if sink:
        kw["sink_token"] = g.tensor(dim=(1, hq, 1, 1), stride=(hq, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name="sink")
    o, st, amax = g.sdpa_mxfp8(**kw)
    o.set_output(True).set_dim((b, hq, sq, dv)).set_stride(o_stride).set_data_type(cudnn.data_type.BFLOAT16)
    if stats:
        st.set_output(True).set_dim((b, hq, sq, 1)).set_stride((hq * sq, sq, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    amax.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    return g


def _plan_names(g):
    return [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]


# --- the pure function on synthetic facts ---------------------------------------------------------------------------


@pytest.mark.cpu_only_test
def test_guard_names_the_backend_and_the_reason_on_the_measured_domain(crashing_backend):
    reason = backend_guard(None, _facts())
    assert reason is not None
    assert _GUARD in reason and _TAIL in reason and "cuDNN 9.26.0 " in reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(),
        dict(wants_stats=True),
        dict(thd=True, padded=True),
        dict(dtype_o=cudnn.data_type.HALF),
        dict(dtype_o=cudnn.data_type.FP8_E4M3),
        dict(dtype=cudnn.data_type.FP8_E5M2),
        dict(bshd_layout=False),
        dict(causal=True, right_bound=0),
        dict(b=1, h_q=1, h_kv=1, s_kv=128),
        dict(d_qk=256, d_v=256),
        dict(d_qk=192, d_v=128),
        dict(device_cc=(10, 0), device_sm_count=148),
        dict(device_cc=(10, 3), device_sm_count=148),
    ],
    ids=lambda over: ",".join(f"{k}={v}" for k, v in over.items()) or "base",
)
def test_every_single_query_mxfp8_graph_without_a_sink_is_guarded(crashing_backend, over):
    """The measured crash domain: dense and THD, Stats on or off, every O dtype, both inputs, every head dim alike, on cc 10.7
    and on cc 10.0 / 10.3 (the SM100 decode emitter)."""
    assert backend_guard(None, _facts(**over)) is not None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=2),
        dict(s_q=8),
        dict(s_q=4096),
        dict(has_sink=True),
        dict(has_paged_kv=True, page_size=128, padded=True),
        dict(device_cc=(9, 0)),
        dict(device_cc=(10, 8)),
        dict(device_cc=(12, 0)),
        dict(device_cc=None),
        dict(is_mxfp8=False, is_fp8=True),
        dict(is_mxfp8=False, dtype=cudnn.data_type.BFLOAT16, dtype_o=None),
        dict(is_backward=True),
        dict(invalid="malformed"),
    ],
    ids=lambda over: ",".join(f"{k}={v}" for k, v in over.items()),
)
def test_one_deviation_from_the_domain_lets_the_backend_be_consulted(crashing_backend, over):
    """Outside the measured domain the backend is queried as usual -- with the guard ARMED (a crashing backend), so the
    deviation is what lets it through: more than one query row, a sink token (the backend plans), paged pools (the
    backend's own C++ validate declines them first), another device, per-tensor FP8 or half graphs, backward graphs,
    malformed graphs."""
    assert backend_guard(None, _facts(**over)) is None


@pytest.mark.cpu_only_test
def test_no_facts_no_guard():
    assert backend_guard(None, None) is None


@pytest.mark.cpu_only_test
def test_version_bound(monkeypatch):
    """The recorded fix version is the exact boundary: armed one below it, lifted at it; while none is recorded no version
    number lifts the guard (the installed library's own version decides for a real graph)."""
    if SQ1_MXFP8_PLANNING_CRASH_FIXED_IN is None:
        # Every known build crashes: a future version number does not lift the guard until one is measured clean.
        monkeypatch.setattr(cudnn, "backend_version", lambda: 99999)
        assert backend_guard(None, _facts()) is not None
    else:
        monkeypatch.setattr(cudnn, "backend_version", lambda: SQ1_MXFP8_PLANNING_CRASH_FIXED_IN)
        assert backend_guard(None, _facts()) is None
        monkeypatch.setattr(cudnn, "backend_version", lambda: SQ1_MXFP8_PLANNING_CRASH_FIXED_IN - 1)
        assert backend_guard(None, _facts()) is not None


@pytest.mark.cpu_only_test
def test_manifest_declares_the_guard_for_the_sdpa_forward_family():
    assert manifest.resolve_backend_guard(_FAMILY) is backend_guard
    assert all(manifest.resolve_backend_guard(f) is None for f in manifest.MANIFEST if f.name != "frost_sdpa_fwd")


# --- the planning sequence on real graphs (host-only: nothing is built) ---------------------------------------------


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("bshd", [False, True])
def test_native_single_query_graph_plans_on_the_row_without_lowering_the_backend(rubin_host, monkeypatch, bshd):
    """The guarded graph plans on the FROST row alone: no C++ lowering happens (the tripwire would fail the test), the
    plan list holds the row's python plans only, and the guard's text is recorded as the backend's decline."""
    monkeypatch.setattr(pygraph, "_lower_backend_graph", lambda self: pytest.fail("the backend must not be lowered for a guarded graph"))
    g = _mxfp8_graph(bshd=bshd)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    names = _plan_names(g)
    assert names and all(n == _ROW or n.startswith(_ROW + "[") for n in names), names
    assert all(is_python_engine(p.engine_id) for p in g.plans)
    assert g._lowered_graph is None
    assert _GUARD in str(g._backend_declined) and _TAIL in str(g._backend_declined)


@pytest.mark.cpu_only_test
def test_unaligned_single_query_graph_declines_with_the_guard_text(rubin_host, monkeypatch):
    """A graph the row does not serve (unaligned K) and the guarded backend is not asked about: a typed decline whose text
    carries the guard's reason, with no C++ lowering on the way."""
    monkeypatch.setattr(pygraph, "_lower_backend_graph", lambda self: pytest.fail("the backend must not be lowered for a guarded graph"))
    g = _mxfp8_graph(bshd=False, unaligned_k=True)
    g.validate()
    g.build_operation_graph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert _GUARD in str(exc.value) and _TAIL in str(exc.value), str(exc.value)
    # ... and the row's own reason, both sides in one message.
    assert "python engines declined:" in str(exc.value) and f"{_ROW}: k: native dense forward" in str(exc.value), str(exc.value)
    assert g._lowered_graph is None


@pytest.mark.cpu_only_test
def test_sink_single_query_graph_consults_the_backend(rubin_host, monkeypatch):
    """The guard's one exception, a sink token: the backend is lowered and queried as for any graph (the stub stands in
    for it and declines, so the row's plans are what remains)."""
    lowered = []

    def stub(self):
        lowered.append(True)
        raise cudnn_graph_not_supported("stub backend: declined")

    monkeypatch.setattr(pygraph, "_lower_backend_graph", stub)
    g = _mxfp8_graph(sink=True)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert lowered, "a sink graph is outside the guard's domain: the backend must be consulted"
    assert all(is_python_engine(p.engine_id) for p in g.plans)
    assert "stub backend: declined" in str(g._backend_declined)


@pytest.mark.cpu_only_test
def test_multi_query_graph_consults_the_backend(rubin_host, monkeypatch):
    lowered = []

    def stub(self):
        lowered.append(True)
        raise cudnn_graph_not_supported("stub backend: declined")

    monkeypatch.setattr(pygraph, "_lower_backend_graph", stub)
    g = _mxfp8_graph(sq=8)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert lowered


# --- the paths outside the planning sequence that create backend plans (host-only: nothing is built) ---------------


@pytest.mark.cpu_only_test
def test_explicit_backend_pin_on_a_guarded_graph_is_a_typed_decline(rubin_host, monkeypatch):
    """create_execution_plan(<backend engine id>, knobs) -- a replayed backend record -- on a guarded graph: the C++
    engine-config path crashes exactly as the heuristics query does (rc 139 measured on the board), so the append
    refuses with the guard's text before any C++ lowering; the plan list is unchanged and the row's plans still serve."""
    monkeypatch.setattr(pygraph, "_lower_backend_graph", lambda self: pytest.fail("the backend must not be lowered for a guarded graph"))
    g = _mxfp8_graph()
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    before = list(g.plans)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc:
        g.create_execution_plan(16, {})  # the backend's eng16 record, as the sibling s_q == 8 contract reports it
    assert _GUARD in str(exc.value) and _TAIL in str(exc.value), str(exc.value)
    assert list(g.plans) == before and g._lowered_graph is None
    assert _GUARD in str(g._backend_declined)
    assert all(is_python_engine(p.engine_id) for p in g.plans)


@pytest.mark.cpu_only_test
def test_late_backend_lowering_on_a_guarded_graph_is_a_typed_decline(rubin_host, monkeypatch):
    """A classic query that lowers the backend late and runs its heuristics (_lower_backend_plan) refuses on a guarded
    graph instead of running the crashing query."""
    monkeypatch.setattr(pygraph, "_lower_backend_graph", lambda self: pytest.fail("the backend must not be lowered for a guarded graph"))
    g = _mxfp8_graph()
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=_GUARD):
        g._lower_backend_plan()
    assert g._lowered_graph is None


@pytest.mark.cpu_only_test
def test_a_guarded_graph_whose_row_fails_to_build_names_the_guard_in_the_exhaustion_error(rubin_host, monkeypatch):
    """When every FROST plan of a guarded graph declines at BUILD, the exhaustion error carries the recorded backend
    decline (the guard's reason) next to the build failures, so the reader sees why no backend plan was on the list."""
    from cudnn.sdpa.fwd.engine import FrostSdpaFwdEngine

    def declining_build(self, graph, cfg, ctx):
        raise NotImplementedError(f"{self.name}: stub build decline")

    monkeypatch.setattr(pygraph, "_lower_backend_graph", lambda self: pytest.fail("the backend must not be lowered for a guarded graph"))
    monkeypatch.setattr(FrostSdpaFwdEngine, "build_plan", declining_build)
    g = _mxfp8_graph()
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc:
        g.build_plans()
    msg = str(exc.value)
    assert "no plan in the list could be built" in msg and "stub build decline" in msg and _GUARD in msg, msg


# ---------------------------------------------------------------------------------------------- backend engine guard
# The native SM100 / SM107 forward engines (10, 18) build O from the K buffer when d_qk <= 128 < d_v
# (NVIDIA/cudnn-frontend#2401). sdpa/fwd/backend_guard.py::backend_engine_guard keeps those two engines off such graphs
# on every backend from 9.23.1 until a recorded fix; the backend's SM80 engine (8) serves them.

from cudnn.sdpa.fwd import backend_guard as _bg  # noqa: E402


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("dims", [(128, 256), (64, 256), (128, 192)])
def test_wide_v_engine_guard_arms_on_blackwell_from_9_23_1(monkeypatch, cc, dims):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92301)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.23.1")
    facts = _facts(d_qk=dims[0], d_v=dims[1], dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, device_cc=cc, s_q=512)
    excluded = _bg.backend_engine_guard(None, facts)
    assert sorted(excluded) == [10, 18]
    assert all("#2401" in reason for reason in excluded.values())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(d_qk=128, d_v=128),  # d_v within the K buffer's width
        dict(d_qk=192, d_v=256),  # d_qk past 128: the chunk loop stages V in smem_K, which the descriptor names
        dict(d_qk=256, d_v=128),
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=True),
    ],
)
def test_wide_v_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    base = dict(d_qk=128, d_v=256, dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, device_cc=(10, 0), s_q=512)
    assert _bg.backend_engine_guard(None, _facts(**{**base, **over})) == {}


@pytest.mark.cpu_only_test
def test_wide_v_engine_guard_version_bounds(monkeypatch):
    facts = _facts(d_qk=128, d_v=256, dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, device_cc=(10, 0), s_q=512)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92300)  # 9.23.0.39 measured correct
    assert _bg.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(_bg, "WIDE_V_WRONG_O_FIXED_IN", 93100)
    assert _bg.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "WIDE_V_WRONG_O_FIXED_IN", 93101)
    assert sorted(_bg.backend_engine_guard(None, facts)) == [10, 18]


@pytest.mark.cpu_only_test
def test_wide_v_engine_guard_is_declared_by_the_forward_family():
    assert manifest.resolve_backend_engine_guard(_FAMILY) is _bg.backend_engine_guard


def _wide_v_graph():
    import torch

    b, hq, hkv, s, dqk, dv = 2, 16, 4, 1024, 128, 256
    gen = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(b, hq, s, dqk, device="cuda", generator=gen).to(torch.bfloat16)
    k = torch.randn(b, hkv, s, dqk, device="cuda", generator=gen).to(torch.bfloat16)
    v = torch.randn(b, hkv, s, dv, device="cuda", generator=gen).to(torch.bfloat16)
    o = torch.empty(b, hq, s, dv, device="cuda", dtype=torch.bfloat16)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q, K, V = g.tensor_like(q), g.tensor_like(k), g.tensor_like(v)
    O, _ = g.sdpa(q=Q, k=K, v=V, attn_scale=1 / math.sqrt(dqk), use_causal_mask=True, generate_stats=False)
    O.set_output(True).set_dim(o.size()).set_stride(o.stride())
    g.validate()
    g.build_operation_graph()
    r = hq // hkv
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(r, 1), v.float().repeat_interleave(r, 1), is_causal=True, scale=1 / math.sqrt(dqk)
    )
    return g, {Q: q, K: k, V: v, O: o}, o, ref


def _run_plan(g, pack, index):
    import torch

    g.select_plan(index)
    g.check_support()
    g.build_plans()
    g.execute(pack, torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()


def _requires_wide_v_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the wide-V engine guard covers cc 10.x devices")
    if cudnn.backend_version() < _bg.WIDE_V_WRONG_O_SINCE:
        pytest.skip(f"cuDNN {cudnn.backend_version()} predates the defect (9.23.1)")


def test_wide_v_graph_never_offers_the_wrong_engines_and_its_default_is_right(monkeypatch):
    _requires_wide_v_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _wide_v_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    armed = bool(_bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze)))
    offered = [int(p.engine_id) for p in g.plans if not is_python_engine(p.engine_id)]
    if armed:
        assert not set(offered) & set(_bg.WIDE_V_WRONG_O_ENGINES), offered
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="#2401"):
            g.create_execution_plan(10, {})
    _run_plan(g, pack, 0)
    assert (o.float() - ref).abs().max().item() < 0.05


def test_wide_v_guard_withholds_the_opensource_delegate(monkeypatch):
    """OPENSOURCE in the heuristics adds a delegating entry that lets C++ pick from its own list, engines 10 / 18
    included. An armed guard withholds it, and every backend plan offered returns the right O."""
    _requires_wide_v_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _wide_v_graph()
    g.create_execution_plans([cudnn.heur_mode.OPENSOURCE, cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    if not _bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze)):
        pytest.skip(f"the wide-V guard is not armed on cuDNN {cudnn.backend_version()}")
    backend = [i for i, p in enumerate(g.plans) if not is_python_engine(p.engine_id)]
    assert backend and all(int(g.plans[i].engine_id) != BACKEND_HEURISTIC_ENGINE_ID for i in backend)
    for index in backend:
        _run_plan(g, pack, index)
        assert (o.float() - ref).abs().max().item() < 0.05, g.get_plan_name_at_index(index)


def test_wide_v_engine_guard_is_current(monkeypatch):
    """Detector for WIDE_V_WRONG_O_FIXED_IN: with the guard lifted, the installed backend's engine 10 / 18 plans for the
    dense causal 128/256 graph run against torch's fp32 SDPA. While no fix version is recorded they must still be wrong (a
    right O fails with the version to record); at or above a recorded version they must be right."""
    _requires_wide_v_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.WIDE_V_WRONG_O_FIXED_IN
    monkeypatch.setattr(_bg, "WIDE_V_WRONG_O_FIXED_IN", 0)  # lift the guard
    g, pack, o, ref = _wide_v_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    native = [i for i, p in enumerate(g.plans) if int(p.engine_id) in _bg.WIDE_V_WRONG_O_ENGINES]
    if not native:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers neither engine 10 nor 18 for this graph")
    errors = []
    for index in native:
        _run_plan(g, pack, index)
        errors.append((int(g.plans[index].engine_id), (o.float() - ref).abs().max().item()))
    wrong = any(err > 0.05 for _, err in errors)
    if recorded is None:
        assert wrong, (
            f"cuDNN {cudnn.backend_version()} engines {errors} return the right O: record WIDE_V_WRONG_O_FIXED_IN = "
            f"{cudnn.backend_version()} in sdpa/fwd/backend_guard.py"
        )
    elif cudnn.backend_version() >= recorded:
        assert not wrong, f"cuDNN {cudnn.backend_version()} engines {errors} at or above the recorded fix {recorded}"


# ------------------------------------------------------------------------------------------------ single-query FP8 guard
# On cc 10.0 / 10.3 the backend returns O = 0 and an infinite Stats row for a dense single-query per-tensor FP8 forward
# graph when every score of a row is far below zero (9.21.1.3 through 9.25.0.15). sdpa/fwd/backend_guard.py keeps the
# backend off those graphs below FP8_SQ1_WRONG_O_FIXED_IN; FROST serves them.

_FP8 = dict(is_mxfp8=False, is_fp8=True, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, device_sm_count=148)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("s_kv", [128, 257, 4096])
@pytest.mark.parametrize("over", [{}, dict(causal=True, right_bound=0)], ids=["no_mask", "causal"])
def test_fp8_single_query_guard_arms_below_9_25_1(monkeypatch, cc, d, s_kv, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92400)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.24.0")
    reason = backend_guard(None, _facts(**_FP8, device_cc=cc, d_qk=d, d_v=d, s_kv=s_kv, **over))
    assert reason is not None and "single-query per-tensor FP8" in reason and reason.endswith(_TAIL), reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=2),
        dict(padded=True),
        dict(has_paged_kv=True),
        dict(d_qk=256, d_v=256),
        dict(d_qk=128, d_v=64),
        dict(device_cc=(10, 7)),
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=True),
        dict(is_fp8=False, dtype=cudnn.data_type.BFLOAT16),
    ],
)
def test_fp8_single_query_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92400)
    assert backend_guard(None, _facts(**{**_FP8, "device_cc": (10, 0), **over})) is None


@pytest.mark.cpu_only_test
def test_fp8_single_query_guard_version_bound(monkeypatch):
    facts = _facts(**_FP8, device_cc=(10, 0))
    for version, armed in ((92101, True), (92400, True), (92500, True), (92501, False), (93000, False)):
        monkeypatch.setattr(cudnn, "backend_version", lambda version=version: version)
        monkeypatch.setattr(cudnn, "backend_version_string", lambda version=version: str(version))
        assert (backend_guard(None, facts) is not None) == armed, version


def _requires_fp8_sq1_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.FP8_SQ1_WRONG_O_DEVICES:
        pytest.skip("the single-query FP8 guard covers cc 10.0 / 10.3 devices")


def _fp8_sq1_graph(d, s_kv, stats):
    """A dense single-query E4M3 graph with every score far below zero (Q = -8, K = 2, V = 1, scale 1/8): O must be 1 and
    Stats ln(s_kv) - 2 d."""
    import torch
    from sdpa.fp8 import GraphFwdUid as U, generate_graph_fwd

    b, h = 2, 4
    g = generate_graph_fwd(cudnn.data_type.FP8_E4M3, cudnn.data_type.BFLOAT16, b, h, h, h, 1, s_kv, d, d, 0.125, 0, generate_stats=stats)
    g.validate()
    g.build_operation_graph()
    fp8 = lambda shape, value: torch.full(shape, value, device="cuda").to(torch.float8_e4m3fn).transpose(1, 2)  # noqa: E731
    pack = {
        int(U.q): fp8((b, 1, h, d), -8.0),
        int(U.k): fp8((b, s_kv, h, d), 2.0),
        int(U.v): fp8((b, s_kv, h, d), 1.0),
        int(U.o): torch.full((b, 1, h, d), float("nan"), device="cuda", dtype=torch.bfloat16).transpose(1, 2),
        int(U.o_amax): torch.empty(1, device="cuda"),
    }
    if stats:
        pack[int(U.stats)] = torch.full((b, h, 1, 1), float("nan"), device="cuda")
    for uid in (U.q_descale, U.k_descale, U.v_descale, U.s_scale, U.s_descale, U.o_scale):
        pack[int(uid)] = torch.ones(1, device="cuda")

    def error():
        o_err = (pack[int(U.o)].float() - 1).abs().max().item()
        lse_err = (pack[int(U.stats)] - (math.log(s_kv) - 2 * d)).abs().max().item() if stats else 0.0
        return max(o_err, lse_err) if math.isfinite(o_err) and math.isfinite(lse_err) else math.inf

    return g, pack, error


_FP8_SQ1_CONTRACTS = [(128, 257, True), (64, 1000, True), (128, 4096, False), (64, 16384, True)]


@pytest.mark.parametrize("d,s_kv,stats", _FP8_SQ1_CONTRACTS)
def test_fp8_single_query_default_is_right(monkeypatch, d, s_kv, stats):
    """Whatever the installed backend, the default walk returns the right O and Stats for the trigger graph."""
    import torch

    _requires_fp8_sq1_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, error = _fp8_sq1_graph(d, s_kv, stats)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    if cudnn.backend_version() < _bg.FP8_SQ1_WRONG_O_FIXED_IN:
        assert g.selected_engine is not None, "the guard is armed, yet the backend serves the graph"
    g.execute(pack, torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()
    assert error() < 0.05, (g.selected_engine and g.selected_engine.name, error())


def test_fp8_single_query_guard_is_current(monkeypatch):
    """Detector for FP8_SQ1_WRONG_O_FIXED_IN: with the guard lifted, the installed backend's first buildable plan runs the
    trigger contracts. Below the recorded fix at least one must be wrong (all right fails with the version to record); at
    or above it every one must be right."""
    import torch

    _requires_fp8_sq1_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.FP8_SQ1_WRONG_O_FIXED_IN
    monkeypatch.setattr(_bg, "FP8_SQ1_WRONG_O_FIXED_IN", 0)  # lift the guard
    errors = {}
    for d, s_kv, stats in _FP8_SQ1_CONTRACTS:
        g, pack, error = _fp8_sq1_graph(d, s_kv, stats)
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        for index in (i for i, p in enumerate(g.plans) if not is_python_engine(p.engine_id)):
            try:
                g.build_plan_at_index(index)
            except cudnn.cudnnGraphNotSupportedError:
                continue
            g.execute_plan_at_index(pack, torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), device="cuda", dtype=torch.uint8), index=index)
            torch.cuda.synchronize()
            errors[(d, s_kv, stats, g.get_plan_name_at_index(index))] = error()
            break
    if not errors:
        pytest.skip(f"cuDNN {cudnn.backend_version()} builds no backend plan for the trigger contracts")
    wrong = any(err > 0.05 for err in errors.values())
    if cudnn.backend_version() < recorded:
        assert wrong, f"cuDNN {cudnn.backend_version()} returns the right O and Stats on {errors}: lower FP8_SQ1_WRONG_O_FIXED_IN"
    else:
        assert not wrong, f"cuDNN {cudnn.backend_version()} at or above the recorded fix {recorded}: {errors}"


# ------------------------------------------------------------------------- FP8 THD one-token decode guard at d <= 64
# On cc 10.0 / 10.7 the backend ignores the even-numbered keys among the first 128 of every sequence for a per-tensor FP8
# forward graph with THD queries of one token, d_qk <= 64 and no GQA (9.29, 9.30.0.38; fixed in 9.30.0.39, which reports the
# same 93000). sdpa/fwd/backend_guard.py declines those graphs below FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN.

_FP8_THD_SQ1 = dict(_FP8, device_cc=(10, 0), s_q=1, s_kv=256, d_qk=64, d_v=64, h_q=8, h_kv=8, thd=True, padded=True)
_FP8_THD_SQ1_GUARD = "backend ignores keys for per-tensor FP8 SDPA forward with THD queries of one token per sequence"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("d", [32, 64])
@pytest.mark.parametrize("over", [{}, dict(has_paged_kv=True), dict(h_q=1, h_kv=1)], ids=["nonpaged", "paged", "one_head"])
def test_fp8_thd_one_token_small_d_guard_arms(monkeypatch, cc, d, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.30.0")
    reason = backend_guard(None, _facts(**{**_FP8_THD_SQ1, "device_cc": cc, "d_qk": d, "d_v": d, **over}))
    assert reason is not None and _FP8_THD_SQ1_GUARD in reason and reason.endswith(_TAIL), reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(h_kv=2),
        dict(s_q=2),
        dict(thd=False, padded=False),
        dict(d_qk=96, d_v=96),
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(is_fp8=False, dtype=cudnn.data_type.BFLOAT16),
        dict(is_backward=True),
    ],
)
def test_fp8_thd_one_token_small_d_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert backend_guard(None, _facts(**{**_FP8_THD_SQ1, **over})) is None


@pytest.mark.cpu_only_test
def test_fp8_thd_one_token_small_d_guard_version_bound(monkeypatch):
    facts = _facts(**_FP8_THD_SQ1)
    for version, armed in ((92400, True), (92900, True), (93000, True), (93001, False), (93100, False)):
        monkeypatch.setattr(cudnn, "backend_version", lambda version=version: version)
        monkeypatch.setattr(cudnn, "backend_version_string", lambda version=version: str(version))
        assert (backend_guard(None, facts) is not None) == armed, version


def _requires_fp8_thd_sq1_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.FP8_THD_SQ1_SMALL_D_WRONG_O_DEVICES:
        pytest.skip("the FP8 THD one-token guard covers cc 10.0 / 10.3 / 10.7 devices")


def _fp8_thd_sq1_graph(d, page, pos, b=4, h=8, s_kv=256):
    """THD E4M3 graph, one query token per sequence, one dominant key at ``pos`` of every sequence (K = 8, V = 1 there, 0
    elsewhere, Q = 1): O must be 1. ``page`` > 0 pages K/V into pools of that many rows."""
    import torch
    from sdpa.fp8 import GraphFwdUid as U, generate_graph_fwd

    g = generate_graph_fwd(cudnn.data_type.FP8_E4M3, cudnn.data_type.BFLOAT16, b, h, h, h, 1, s_kv, d, d, d**-0.5, page, is_ragged=True)
    g.validate()
    g.build_operation_graph()
    q = torch.ones(b, 1, h, d, device="cuda")
    k = torch.zeros(b, s_kv, h, d, device="cuda")
    v = torch.zeros(b, s_kv, h, d, device="cuda")
    k[:, pos], v[:, pos] = 8.0, 1.0
    if page:  # pools (blocks, H, page, D); sequence i owns blocks [i * n, (i + 1) * n)
        n = s_kv // page
        k, v = (x.reshape(b, n, page, h, d).permute(0, 1, 3, 2, 4).reshape(b * n, h, page, d).contiguous().transpose(1, 2) for x in (k, v))
    o = torch.full((b, 1, h, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(b + 1, device="cuda", dtype=torch.int64)
    pack = {
        int(U.q): q.to(torch.float8_e4m3fn).transpose(1, 2),
        int(U.k): k.to(torch.float8_e4m3fn).transpose(1, 2),
        int(U.v): v.to(torch.float8_e4m3fn).transpose(1, 2),
        int(U.o): o.transpose(1, 2),
        int(U.stats): torch.empty(b, 1, h, 1, device="cuda").transpose(1, 2),
        int(U.o_amax): torch.empty(1, device="cuda"),
        int(U.q_seq_len): torch.ones(b, dtype=torch.int32, device="cuda"),
        int(U.kv_seq_len): torch.full((b,), s_kv, dtype=torch.int32, device="cuda"),
        int(U.q_ragged_offset): rows * h * d,
        int(U.o_ragged_offset): rows * h * d,
        int(U.stats_ragged_offset): rows * h,
    }
    if page:
        table = torch.arange(b * (s_kv // page), dtype=torch.int32, device="cuda").reshape(b, 1, -1, 1)
        pack[int(U.k_block_table)] = pack[int(U.v_block_table)] = table
    else:
        pack[int(U.k_ragged_offset)] = pack[int(U.v_ragged_offset)] = rows * s_kv * h * d
    for uid in (U.q_descale, U.k_descale, U.v_descale, U.s_scale, U.s_descale, U.o_scale):
        pack[int(uid)] = torch.ones(1, device="cuda")
    return g, pack, lambda: (o.float() - 1).abs().max().item()


_FP8_THD_SQ1_CONTRACTS = [(64, 0, 2), (32, 0, 64), (64, 32, 2)]


@pytest.mark.parametrize("d,page,pos", _FP8_THD_SQ1_CONTRACTS)
def test_fp8_thd_one_token_small_d_default_never_runs_a_wrong_backend_plan(monkeypatch, d, page, pos):
    """Below the bound the guarded graph declines with the guard's reason (no FROST row serves it); at or above it, the
    default walk returns the right O."""
    import torch

    _requires_fp8_thd_sq1_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, error = _fp8_thd_sq1_graph(d, page, pos)
    if cudnn.backend_version() < _bg.FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=_FP8_THD_SQ1_GUARD):
            g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            g.check_support()
            g.build_plans()
        return
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    g.execute(pack, torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()
    assert error() < 0.05, error()


def test_fp8_thd_one_token_small_d_guard_is_current(monkeypatch):
    """Detector for FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN: with the guard lifted, the installed backend's first buildable plan
    runs the trigger contracts. Below 9.30.0 at least one must be wrong; at or above the recorded bound every one must be
    right. A 9.30.0 build is either (.38 wrong, .39 right, both report 93000), so it is reported, not asserted."""
    import torch

    _requires_fp8_thd_sq1_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN
    monkeypatch.setattr(_bg, "FP8_THD_SQ1_SMALL_D_WRONG_O_FIXED_IN", 0)  # lift the guard
    errors = {}
    for d, page, pos in _FP8_THD_SQ1_CONTRACTS:
        g, pack, error = _fp8_thd_sq1_graph(d, page, pos)
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        for index in (i for i, p in enumerate(g.plans) if not is_python_engine(p.engine_id)):
            try:
                g.build_plan_at_index(index)
            except cudnn.cudnnGraphNotSupportedError:
                continue
            g.execute_plan_at_index(pack, torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), device="cuda", dtype=torch.uint8), index=index)
            torch.cuda.synchronize()
            errors[(d, page, pos, g.get_plan_name_at_index(index))] = error()
            break
    if not errors:
        pytest.skip(f"cuDNN {cudnn.backend_version()} builds no backend plan for the trigger contracts")
    wrong = any(err > 0.05 for err in errors.values())
    print(f"cuDNN {cudnn.backend_version()}: {'wrong' if wrong else 'right'} {errors}")
    if cudnn.backend_version() < 93000:
        assert wrong, f"cuDNN {cudnn.backend_version()} returns the right O on {errors}: the guard's domain or bound is stale"
    elif cudnn.backend_version() >= recorded:
        assert not wrong, f"cuDNN {cudnn.backend_version()} at or above the recorded bound {recorded}: {errors}"


# ------------------------------------------------------------------------------------ paged THD decode engine-10 guard
# The native SM100 / SM107 forward engines (10, and 18 on cc 10.7) return a wrong O for a paged d128 forward with THD
# queries of one token per sequence (declared S_q = 1); sdpa/fwd/backend_guard.py keeps them off those graphs until a
# recorded fix.

_PAGED_THD_DECODE = dict(
    dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, device_cc=(10, 0), s_q=1, s_kv=1024,
    thd=True, padded=True, has_paged_kv=True, h_kv=8,
)  # fmt: skip


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((10, 0), {10}), ((10, 3), {10}), ((10, 7), {10, 18})])
@pytest.mark.parametrize("h_q", [8, 16, 32])
def test_paged_thd_decode_engine_guard_arms(monkeypatch, cc, engines, h_q):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.30.0")
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", None)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    excluded = _bg.backend_engine_guard(None, _facts(**{**_PAGED_THD_DECODE, "device_cc": cc, "h_q": h_q}))
    assert set(excluded) == engines and all("one token per sequence" in excluded[e] for e in engines)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(s_q=2),  # a sequence with two queries: engine 10 is right
        dict(has_paged_kv=False),
        dict(d_qk=64, d_v=64),
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(device_cc=(10, 7), d_qk=64, d_v=64),
        dict(is_backward=True),
    ],
)
def test_paged_thd_decode_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert _bg.backend_engine_guard(None, _facts(**{**_PAGED_THD_DECODE, **over})) == {}


_PAGED_DENSE_DECODE = dict(_PAGED_THD_DECODE, thd=False, padded=True, h_q=32, h_kv=1, d_qk=128, d_v=128, s_kv=700)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((10, 0), {10}), ((10, 3), {10}), ((10, 7), {10, 18})])
@pytest.mark.parametrize("h_q, d, s_kv", [(17, 128, 257), (32, 128, 700), (64, 96, 4096), (32, 72, 700)])
def test_paged_dense_decode_engine_guard_arms(monkeypatch, cc, engines, h_q, d, s_kv):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.30.0")
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", None)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    over = dict(device_cc=cc, h_q=h_q, h_kv=1, d_qk=d, d_v=d, s_kv=s_kv)
    excluded = _bg.backend_engine_guard(None, _facts(**{**_PAGED_DENSE_DECODE, **over}))
    assert set(excluded) == engines and all("dense GQA" in excluded[e] for e in engines)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(h_q=16),  # GQA ratio 16: the kernel keeps two or more KV stages
        dict(h_q=8, h_kv=8),
        dict(d_qk=64, d_v=64),
        dict(s_kv=256),  # no sequence reaches a third KV tile
        dict(s_q=2),
        dict(has_paged_kv=False),
        dict(device_cc=(9, 0)),
        dict(is_backward=True),
        dict(dtype=cudnn.data_type.FLOAT),
    ],
)
def test_paged_dense_decode_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert _bg.backend_engine_guard(None, _facts(**{**_PAGED_DENSE_DECODE, **over})) == {}


@pytest.mark.cpu_only_test
def test_paged_dense_decode_engine_guard_version_bound(monkeypatch):
    facts = _facts(**_PAGED_DENSE_DECODE)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", 93100)
    assert _bg.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", 93101)
    assert list(_bg.backend_engine_guard(None, facts)) == [10]


@pytest.mark.cpu_only_test
def test_paged_thd_decode_engine_guard_version_bound(monkeypatch):
    facts = _facts(**_PAGED_THD_DECODE)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", 93100)
    assert _bg.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", 93101)
    assert list(_bg.backend_engine_guard(None, facts)) == [10]


@pytest.mark.cpu_only_test
def test_paged_decode_fixed_in_is_scoped_to_recovered_device(monkeypatch):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    for graph in (_PAGED_THD_DECODE, _PAGED_DENSE_DECODE):
        assert sorted(_bg.backend_engine_guard(None, _facts(**{**graph, "device_cc": (10, 0)}))) == [10]
        assert sorted(_bg.backend_engine_guard(None, _facts(**{**graph, "device_cc": (10, 3)}))) == [10]
        assert sorted(_bg.backend_engine_guard(None, _facts(**{**graph, "device_cc": (10, 7)}))) == [10, 18]

    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    for graph in (_PAGED_THD_DECODE, _PAGED_DENSE_DECODE):
        assert _bg.backend_engine_guard(None, _facts(**{**graph, "device_cc": (10, 0)})) == {}
        assert _bg.backend_engine_guard(None, _facts(**{**graph, "device_cc": (10, 3)})) == {}
        assert _bg.backend_engine_guard(None, _facts(**{**graph, "device_cc": (10, 7)})) == {}


# (device cc, backend version // 100) whose shipped build returns the right O while the guard deliberately stays on.
_PAGED_DECODE_GUARDED_DESPITE_FIX = {
    ((10, 0), 930): "9.30.0.26 returns the right O but the 9.30.0.22 development build, which also reports 9.30.0, does not",
    ((10, 3), 930): "right on 9.30 (#3421), guard kept through 9.30.x because not every build reporting 9.30.0 was measured",
    ((10, 7), 930): "9.30.0.26 returns the right O but the 9.30.0.22 development build, which also reports 9.30.0, does not",
}


def _skip_if_guarded_despite_fix(device_cc, recorded, errors):
    """Below a recorded cutoff, right plans are expected only where the guard is kept on deliberately."""
    right = {plan: err for plan, err in errors.items() if err <= 0.02}
    if not right:
        return
    version = cudnn.backend_version()
    reason = _PAGED_DECODE_GUARDED_DESPITE_FIX.get((tuple(device_cc), version // 100))
    assert reason, f"cuDNN {version} plans {right} are right below the cutoff {recorded}: move the cutoff or record why the guard stays"
    pytest.skip(f"expected fixed but guarded on cc {device_cc[0]}.{device_cc[1]} below {recorded}: {reason}")


_PAGED_PAGE1_DECODE = dict(_PAGED_DENSE_DECODE, h_q=32, h_kv=8, s_kv=4096, page_size=1)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((10, 0), {10}), ((10, 3), {10}), ((10, 7), {10, 18})])
@pytest.mark.parametrize("h_q, h_kv, d, s_kv", [(32, 8, 128, 4096), (32, 2, 128, 1024), (64, 4, 128, 8192), (32, 8, 64, 4096)])
def test_paged_page1_decode_engine_guard_arms(monkeypatch, cc, engines, h_q, h_kv, d, s_kv):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.29.0")
    over = dict(device_cc=cc, h_q=h_q, h_kv=h_kv, d_qk=d, d_v=d, s_kv=s_kv)
    excluded = _bg.backend_engine_guard(None, _facts(**{**_PAGED_PAGE1_DECODE, **over}))
    assert set(excluded) == engines and all("page size 1" in excluded[e] for e in engines)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(page_size=2),  # page size 2 / 4 / 16 are right on the same engines
        dict(page_size=16),
        dict(s_q=2),
        dict(has_paged_kv=False),
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=True),
        dict(dtype=cudnn.data_type.FLOAT),
    ],
)
def test_paged_page1_decode_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert _bg.backend_engine_guard(None, _facts(**{**_PAGED_PAGE1_DECODE, **over})) == {}


@pytest.mark.cpu_only_test
def test_paged_page1_decode_engine_guard_version_bound(monkeypatch):
    facts = _facts(**_PAGED_PAGE1_DECODE)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert list(_bg.backend_engine_guard(None, facts)) == [10]
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(_bg, "PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN", 93100)
    assert _bg.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN", 93101)
    assert list(_bg.backend_engine_guard(None, facts)) == [10]


@pytest.mark.cpu_only_test
def test_paged_page1_decode_recovery_keeps_the_dense_gqa_guard(monkeypatch):
    # A page-1 graph that also meets the dense GQA >= 17 rule stays guarded by that rule once only the page-1 cutoff is recorded.
    facts = _facts(**dict(_PAGED_DENSE_DECODE, page_size=1, device_cc=(10, 7)))
    # Pin both cutoffs: the dense-GQA rule stays unfixed and only the page-1 cutoff moves.
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", None)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    monkeypatch.setattr(_bg, "PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN", None)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert "page size 1" in _bg.backend_engine_guard(None, facts)[10]
    monkeypatch.setattr(_bg, "PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN", 93000)
    page1 = _bg.backend_engine_guard(None, facts)
    page2 = _bg.backend_engine_guard(None, _facts(**dict(_PAGED_DENSE_DECODE, page_size=2, device_cc=(10, 7))))
    assert set(page1) == set(page2) == {10, 18}
    assert all("page size 1" not in why for why in page1.values())


def _rel_err(o, ref):
    """max |O - ref| / rms(ref): a right O is ~0.01 here, a wrong one 2.8-6.9."""
    return ((o.float() - ref).abs().max() / ref.pow(2).mean().sqrt()).item()


def _paged_page1_decode_graph(b=2, hq=32, hkv=8, d=128, kv=1024):
    """bf16 dense queries (B, Hq, 1, D) over a page-size-1 paged cache (HND pools, shuffled page ids), padding mask only."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(0)
    k = torch.randn(b * kv, hkv, 1, d, device="cuda", generator=gen).to(torch.bfloat16)
    v = torch.randn(b * kv, hkv, 1, d, device="cuda", generator=gen).to(torch.bfloat16)
    q = torch.randn(b, hq, d, device="cuda", generator=gen).to(torch.bfloat16)
    o = torch.empty_like(q)
    table = torch.randperm(b * kv, device="cuda", generator=gen).view(b, 1, kv, 1).to(torch.int32)
    len_q = torch.ones(b, 1, 1, 1, device="cuda", dtype=torch.int32)
    len_kv = torch.full((b, 1, 1, 1), kv, device="cuda", dtype=torch.int32)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q = g.tensor(name="q", dim=[b, hq, 1, d], stride=[hq * d, d, hq * d, 1], data_type=cudnn.data_type.BFLOAT16)
    K, V, TK, TV, LQ, LKV = (g.tensor_like(t) for t in (k, v, table, table, len_q, len_kv))
    O, _ = g.sdpa(
        q=Q, k=K, v=V, attn_scale=d**-0.5, generate_stats=False, use_padding_mask=True, seq_len_q=LQ, seq_len_kv=LKV,
        paged_attention_k_table=TK, paged_attention_v_table=TV, paged_attention_max_seq_len_kv=kv,
    )  # fmt: skip
    O.set_output(True).set_dim([b, hq, 1, d]).set_stride([hq * d, d, hq * d, 1])
    g.validate()
    g.build_operation_graph()
    refs = []
    for i in range(b):
        rows = table[i, 0, :, 0].long()
        ki, vi = k[rows, :, 0].float(), v[rows, :, 0].float()  # [kv, Hkv, D]
        qi = q[i].float().view(hkv, hq // hkv, d)
        s = torch.einsum("grd,kgd->grk", qi, ki) * d**-0.5
        refs.append(torch.einsum("grk,kgd->grd", torch.softmax(s, -1), vi).reshape(hq, d))
    pack = {Q: q.view(b, hq, 1, d), K: k, V: v, TK: table, TV: table, LQ: len_q, LKV: len_kv, O: o.view(b, hq, 1, d)}
    return g, pack, o, torch.stack(refs)


def test_paged_page1_decode_never_offers_the_wrong_engines_and_its_default_is_right(monkeypatch):
    _requires_paged_thd_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _paged_page1_decode_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = _bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze))
    assert bool(excluded) == (_bg.PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN is None or cudnn.backend_version() < _bg.PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN)
    assert not set(excluded) & {int(p.engine_id) for p in g.plans}
    _run_plan(g, pack, 0)
    assert _rel_err(o, ref) < 0.5


def test_paged_page1_decode_engine_guard_is_current(monkeypatch):
    """Detector for PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN: with the guard lifted, every guarded plan the backend builds must
    still be wrong while no fix is recorded, and right at or above a recorded version."""
    import torch

    _requires_paged_thd_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN
    monkeypatch.setattr(_bg, "PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN", 0)  # lift the guard
    g, pack, o, ref = _paged_page1_decode_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    guarded = set(_bg.PAGED_THD_SQ1_WRONG_O_ENGINES[torch.cuda.get_device_capability()])
    errors = {}
    for index in [i for i, p in enumerate(g.plans) if int(p.engine_id) in guarded]:
        try:
            _run_plan(g, pack, index)
        except cudnn.cudnnGraphNotSupportedError:
            continue
        errors[g.get_plan_name_at_index(index)] = _rel_err(o, ref)
    if not errors:
        pytest.skip(f"cuDNN {cudnn.backend_version()} builds none of the guarded engines for this graph")
    if recorded is None:
        right = {plan: err for plan, err in errors.items() if err <= 0.5}
        assert (
            not right
        ), f"cuDNN {cudnn.backend_version()} plans {right} return the right O at page size 1 (all: {errors}): record PAGED_PAGE1_SQ1_WRONG_O_FIXED_IN"
    elif cudnn.backend_version() >= recorded:
        assert all(err < 0.5 for err in errors.values()), f"cuDNN {cudnn.backend_version()} errors {errors} at or above the recorded fix {recorded}"


def _paged_thd_decode_graph():
    """bf16 d128, 4 sequences of one query each over a paged cache (page 64, KV 700 / 1000 / 300 / 64), bottom-right causal."""
    import torch

    lens, hq, hkv, d, page = [700, 1000, 300, 64], 8, 8, 128, 64
    b, width = len(lens), max(-(-n // page) for n in lens)
    gen = torch.Generator(device="cuda").manual_seed(0)
    k = torch.randn(b * width + 3, page, hkv, d, device="cuda", generator=gen).to(torch.bfloat16)
    v = torch.randn(b * width + 3, page, hkv, d, device="cuda", generator=gen).to(torch.bfloat16)
    q = torch.randn(b, hq, d, device="cuda", generator=gen).to(torch.bfloat16)
    o = torch.empty_like(q)
    table = torch.randperm(b * width + 3, device="cuda", generator=gen)[: b * width].view(b, 1, width, 1).to(torch.int32)
    len_q = torch.ones(b, 1, 1, 1, device="cuda", dtype=torch.int32)
    len_kv = torch.tensor(lens, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    rq = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(b + 1, 1, 1, 1) * (hq * d)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q = g.tensor(name="q", dim=[b, hq, 1, d], stride=[hq * d, d, hq * d, 1], data_type=cudnn.data_type.BFLOAT16)
    RQ, RO = g.tensor_like(rq), g.tensor_like(rq)
    Q.set_ragged_offset(RQ)
    kd, vd = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)  # [num_pages, H_kv, page, D]
    K, V, TK, TV, LQ, LKV = (g.tensor_like(t) for t in (kd, vd, table, table, len_q, len_kv))
    O, _ = g.sdpa(
        q=Q, k=K, v=V, attn_scale=d**-0.5, generate_stats=False, use_causal_mask_bottom_right=True, use_padding_mask=True,
        seq_len_q=LQ, seq_len_kv=LKV, paged_attention_k_table=TK, paged_attention_v_table=TV, paged_attention_max_seq_len_kv=width * page,
    )  # fmt: skip
    O.set_output(True).set_dim([b, hq, 1, d]).set_stride([hq * d, d, hq * d, 1]).set_ragged_offset(RO)
    g.validate()
    g.build_operation_graph()
    refs = []
    for i, n in enumerate(lens):
        rows = table[i, 0, : -(-n // page), 0].long()
        ki, vi = k[rows].flatten(0, 1)[:n].float(), v[rows].flatten(0, 1)[:n].float()
        s = torch.einsum("hd,khd->hk", q[i].float(), ki) * d**-0.5
        refs.append(torch.einsum("hk,khd->hd", torch.softmax(s, -1), vi))
    pack = {Q: q, K: kd, V: vd, TK: table, TV: table, LQ: len_q, LKV: len_kv, RQ: rq, RO: rq, O: o}
    return g, pack, o, torch.stack(refs)


def _requires_paged_thd_decode_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.PAGED_THD_SQ1_WRONG_O_DEVICES:
        pytest.skip("the paged THD decode engine guard covers cc 10.0 / 10.3 / 10.7 devices")


def test_paged_thd_decode_never_offers_the_wrong_engines_and_its_default_is_right(monkeypatch):
    _requires_paged_thd_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _paged_thd_decode_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = _bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze))
    assert not set(excluded) & {int(p.engine_id) for p in g.plans}
    _run_plan(g, pack, 0)
    assert (o.float() - ref).abs().max().item() < 0.02


def test_paged_thd_decode_engine_guard_is_current(monkeypatch):
    """Detector for the paged-decode fixed-in cutoff: with the guard lifted, every plan of the device's guarded engines
    that the installed backend offers and builds runs the graph above against an fp32 reference. While no device fix is
    recorded each must still be wrong; at or above a recorded version each must be right."""
    import torch

    _requires_paged_thd_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    device_cc = torch.cuda.get_device_capability()
    recorded = _bg._paged_thd_sq1_fixed_in(device_cc)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", 0)  # lift the guard
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    g, pack, o, ref = _paged_thd_decode_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    guarded = set(_bg.PAGED_THD_SQ1_WRONG_O_ENGINES[torch.cuda.get_device_capability()])
    errors = {}  # plan name (engine and knobs) -> max |O - ref|, for every guarded plan that builds
    for index in [i for i, p in enumerate(g.plans) if int(p.engine_id) in guarded]:
        try:
            _run_plan(g, pack, index)
        except cudnn.cudnnGraphNotSupportedError:
            continue
        errors[g.get_plan_name_at_index(index)] = (o.float() - ref).abs().max().item()
    if not errors:
        pytest.skip(f"cuDNN {cudnn.backend_version()} builds none of the guarded engines for this graph")
    if recorded is None:
        right = {plan: err for plan, err in errors.items() if err <= 0.02}
        assert not right, (
            f"cuDNN {cudnn.backend_version()} plans {right} return the right O (all: {errors}): record the device cutoff in "
            f"PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE, or the shared PAGED_THD_SQ1_WRONG_O_FIXED_IN if all devices recovered, "
            f"narrowed to the recovered engines / devices if only some recovered"
        )
    elif cudnn.backend_version() >= recorded:
        assert all(err < 0.02 for err in errors.values()), f"cuDNN {cudnn.backend_version()} errors {errors} at or above the recorded fix {recorded}"
    else:
        _skip_if_guarded_despite_fix(device_cc, recorded, errors)


def _paged_dense_decode_graph(kv=700):
    """bf16 d128, 4 sequences of one dense query (B, 32, 1, 128) over a paged cache with one KV head (page 64, KV ``kv``)."""
    import torch

    lens, hq, hkv, d, page = [kv, kv - 90, kv - 400 if kv > 500 else kv, kv], 32, 1, 128, 64
    b, width = len(lens), max(-(-n // page) for n in lens)
    gen = torch.Generator(device="cuda").manual_seed(0)
    k = torch.randn(b * width + 3, page, hkv, d, device="cuda", generator=gen).to(torch.bfloat16)
    v = torch.randn(b * width + 3, page, hkv, d, device="cuda", generator=gen).to(torch.bfloat16)
    q = torch.randn(b, hq, d, device="cuda", generator=gen).to(torch.bfloat16)
    o = torch.empty_like(q)
    table = torch.randperm(b * width + 3, device="cuda", generator=gen)[: b * width].view(b, 1, width, 1).to(torch.int32)
    len_q = torch.ones(b, 1, 1, 1, device="cuda", dtype=torch.int32)
    len_kv = torch.tensor(lens, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q = g.tensor(name="q", dim=[b, hq, 1, d], stride=[hq * d, d, d, 1], data_type=cudnn.data_type.BFLOAT16)
    kd, vd = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)  # [num_pages, H_kv, page, D]
    K, V, TK, TV, LQ, LKV = (g.tensor_like(t) for t in (kd, vd, table, table, len_q, len_kv))
    O, _ = g.sdpa(
        q=Q, k=K, v=V, attn_scale=d**-0.5, generate_stats=False, use_causal_mask_bottom_right=True, use_padding_mask=True,
        seq_len_q=LQ, seq_len_kv=LKV, paged_attention_k_table=TK, paged_attention_v_table=TV, paged_attention_max_seq_len_kv=width * page,
    )  # fmt: skip
    O.set_output(True).set_dim([b, hq, 1, d]).set_stride([hq * d, d, d, 1])
    g.validate()
    g.build_operation_graph()
    refs = []
    for i, n in enumerate(lens):
        rows = table[i, 0, : -(-n // page), 0].long()
        ki, vi = k[rows].flatten(0, 1)[:n].float().expand(n, hq, d), v[rows].flatten(0, 1)[:n].float().expand(n, hq, d)
        s = torch.einsum("hd,khd->hk", q[i].float(), ki) * d**-0.5
        refs.append(torch.einsum("hk,khd->hd", torch.softmax(s, -1), vi))
    pack = {Q: q.view(b, hq, 1, d), K: kd, V: vd, TK: table, TV: table, LQ: len_q, LKV: len_kv, O: o.view(b, hq, 1, d)}
    return g, pack, o, torch.stack(refs)


def test_paged_dense_decode_never_offers_the_wrong_engines_and_its_default_is_right(monkeypatch):
    import torch

    _requires_paged_thd_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _paged_dense_decode_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = _bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze))
    fixed_in = _bg._paged_thd_sq1_fixed_in(torch.cuda.get_device_capability())
    assert bool(excluded) == (fixed_in is None or cudnn.backend_version() < fixed_in)
    assert not set(excluded) & {int(p.engine_id) for p in g.plans}
    _run_plan(g, pack, 0)
    assert (o.float() - ref).abs().max().item() < 0.02


def test_paged_dense_decode_engine_guard_is_current(monkeypatch):
    """Dense-Q detector for the paged-decode fixed-in cutoff; both query layouts must agree per device."""
    import torch

    _requires_paged_thd_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    device_cc = torch.cuda.get_device_capability()
    recorded = _bg._paged_thd_sq1_fixed_in(device_cc)
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN", 0)  # lift the guard
    monkeypatch.setattr(_bg, "PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE", {})
    g, pack, o, ref = _paged_dense_decode_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    guarded = set(_bg.PAGED_THD_SQ1_WRONG_O_ENGINES[torch.cuda.get_device_capability()])
    errors = {}
    for index in [i for i, p in enumerate(g.plans) if int(p.engine_id) in guarded]:
        try:
            _run_plan(g, pack, index)
        except cudnn.cudnnGraphNotSupportedError:
            continue
        errors[g.get_plan_name_at_index(index)] = (o.float() - ref).abs().max().item()
    if not errors:
        pytest.skip(f"cuDNN {cudnn.backend_version()} builds none of the guarded engines for this graph")
    if recorded is None:
        right = {plan: err for plan, err in errors.items() if err <= 0.02}
        wrong = {plan: err for plan, err in errors.items() if err > 0.02}
        # A device-scoped entry still requires both layouts to agree on this device; other devices retain their guards.
        assert not (
            right and wrong
        ), f"cuDNN {cudnn.backend_version()}: mixed result, plans {right} right but {wrong} wrong; do not record PAGED_THD_SQ1_WRONG_O_FIXED_IN"
        assert (
            not right
        ), f"cuDNN {cudnn.backend_version()}: every guarded plan {right} is right on this device for dense Q; candidate for a device-scoped PAGED_THD_SQ1_WRONG_O_FIXED_IN_BY_DEVICE entry once the THD detector agrees on this device"
    elif cudnn.backend_version() >= recorded:
        assert all(err < 0.02 for err in errors.values()), f"cuDNN {cudnn.backend_version()} errors {errors} at or above the recorded fix {recorded}"
    else:
        _skip_if_guarded_despite_fix(device_cc, recorded, errors)


# ------------------------------------------------------------------------------- mixed-ragged decode engine guard
# The native and composite SM100 / SM107 forward engines return a wrong O for some sequences of a GQA decode graph with
# dense Q / O and ragged K / V; sdpa/fwd/backend_guard.py keeps them off those graphs until a recorded fix.

_MIXED_RAGGED_DECODE = dict(
    dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, device_cc=(10, 0), s_q=1, s_kv=4096,
    h_q=32, h_kv=8, thd=False, mixed_qkv_ragged=True, padded=True,
)  # fmt: skip


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((10, 0), {10, 3}), ((10, 3), {10, 3}), ((10, 7), {18, 10, 16, 3})])
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF])
@pytest.mark.parametrize("d", [64, 128])
def test_mixed_ragged_decode_engine_guard_arms(monkeypatch, cc, engines, dtype, d):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.29.0")
    facts = _facts(**{**_MIXED_RAGGED_DECODE, "device_cc": cc, "dtype": dtype, "dtype_o": dtype, "d_qk": d, "d_v": d})
    excluded = _bg.backend_engine_guard(None, facts)
    assert set(excluded) == engines and all("dense Q / O and ragged K / V" in excluded[e] for e in engines)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(mixed_qkv_ragged=False, thd=True),  # all ragged: right
        dict(mixed_qkv_ragged=False, thd=False, padded=False),  # all dense
        dict(thd=True),  # ragged Q, dense K / V: the backend takes the ragged grid
        dict(s_q=2),
        dict(h_q=8),  # MHA: right
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=True),
    ],
)
def test_mixed_ragged_decode_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert _bg.backend_engine_guard(None, _facts(**{**_MIXED_RAGGED_DECODE, **over})) == {}


@pytest.mark.cpu_only_test
def test_mixed_ragged_decode_engine_guard_version_bound(monkeypatch):
    facts = _facts(**_MIXED_RAGGED_DECODE)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(_bg, "MIXED_RAGGED_DECODE_FIXED_IN", 93100)
    assert _bg.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "MIXED_RAGGED_DECODE_FIXED_IN", 93101)
    assert sorted(_bg.backend_engine_guard(None, facts)) == [3, 10]


def _mixed_ragged_decode_graph(implementation=None, b=64, d=128):
    """bf16 decode (d128 unless given), 32 / 8 heads: Q / O dense (B, H, 1, D), K / V packed with int32 ragged offsets, KV 900-4096.
    ``implementation``: a cudnn.attention_implementation name, or None for the default."""
    import torch

    hq, hkv, s_kv = 32, 8, 4096
    lens = torch.randint(900, s_kv + 1, (b,), generator=torch.Generator().manual_seed(5)).tolist()
    total = sum(lens)
    gen = torch.Generator(device="cuda").manual_seed(2)
    q = torch.randn(b, hq, d, device="cuda", generator=gen).to(torch.bfloat16)
    k = torch.randn(total, hkv, d, device="cuda", generator=gen).to(torch.bfloat16)
    v = torch.randn(total, hkv, d, device="cuda", generator=gen).to(torch.bfloat16)
    o = torch.empty_like(q)
    offsets = (torch.tensor([0] + lens, device="cuda").cumsum(0) * (hkv * d)).to(torch.int32).view(b + 1, 1, 1, 1)
    len_q = torch.ones(b, 1, 1, 1, device="cuda", dtype=torch.int32)
    len_kv = torch.tensor(lens, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q = g.tensor(name="q", dim=[b, hq, 1, d], stride=[hq * d, d, hq * d, 1], data_type=cudnn.data_type.BFLOAT16)
    kv_stride = [s_kv * hkv * d, d, hkv * d, 1]
    K = g.tensor(name="k", dim=[b, hkv, s_kv, d], stride=kv_stride, data_type=cudnn.data_type.BFLOAT16)
    V = g.tensor(name="v", dim=[b, hkv, s_kv, d], stride=kv_stride, data_type=cudnn.data_type.BFLOAT16)
    RK, RV, LQ, LKV = (g.tensor_like(t) for t in (offsets, offsets, len_q, len_kv))
    K.set_ragged_offset(RK)
    V.set_ragged_offset(RV)
    O, _ = g.sdpa(
        q=Q, k=K, v=V, attn_scale=d**-0.5, generate_stats=False, use_padding_mask=True, seq_len_q=LQ, seq_len_kv=LKV,
        max_total_seq_len_kv=total, **({"implementation": getattr(cudnn.attention_implementation, implementation)} if implementation else {}),
    )  # fmt: skip
    O.set_output(True).set_dim([b, hq, 1, d]).set_stride([hq * d, d, hq * d, 1])
    g.validate()
    g.build_operation_graph()
    refs, start = [], 0
    for n in lens:
        ki = k[start : start + n].float().repeat_interleave(hq // hkv, 1)
        vi = v[start : start + n].float().repeat_interleave(hq // hkv, 1)
        start += n
        refs.append(torch.einsum("hk,khd->hd", torch.softmax(torch.einsum("hd,khd->hk", q[len(refs)].float(), ki) * d**-0.5, -1), vi))
    pack = {Q: q, K: k, V: v, RK: offsets, RV: offsets, LQ: len_q, LKV: len_kv, O: o}
    return g, pack, o, torch.stack(refs)


def _wrong_sequences(g, pack, o, ref, index, runs):
    """Per run, how many sequences of plan ``index`` miss the reference by more than 0.01 (right plans: < 1e-3)."""
    import torch

    g.build_plan_at_index(index)
    ws = torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), device="cuda", dtype=torch.uint8)
    counts = []
    for _ in range(runs):
        o.fill_(float("nan"))
        g.execute_plan_at_index(pack, ws, index=index)
        torch.cuda.synchronize()
        counts.append(int((~((o.float() - ref).abs().amax(dim=(1, 2)) < 0.01)).sum()))
    return counts


def _requires_mixed_ragged_decode_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.MIXED_RAGGED_DECODE_WRONG_O_DEVICES:
        pytest.skip("the mixed-ragged decode engine guard covers cc 10.0 / 10.3 / 10.7 devices")


@pytest.mark.parametrize("implementation", [None, "COMPOSITE"])
def test_mixed_ragged_decode_never_offers_the_wrong_engines_and_its_default_is_right(monkeypatch, implementation):
    _requires_mixed_ragged_decode_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _mixed_ragged_decode_graph(implementation)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = _bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze))
    assert not set(excluded) & {int(p.engine_id) for p in g.plans}
    fixed_in = _bg.MIXED_RAGGED_DECODE_FIXED_IN
    assert bool(excluded) == (fixed_in is None or cudnn.backend_version() < fixed_in)
    assert _wrong_sequences(g, pack, o, ref, 0, runs=10) == [0] * 10, g.get_plan_name_at_index(0)


@pytest.mark.parametrize("implementation, d", [(None, 128), ("COMPOSITE", 64)])
def test_mixed_ragged_decode_engine_guard_is_current(monkeypatch, implementation, d):
    """Detector for MIXED_RAGGED_DECODE_FIXED_IN: with the guard lifted, every plan of the device's guarded engines that the
    installed backend offers and builds (default implementation at d128; COMPOSITE at d64, engine 3's d64 defect) runs the graph above 40 times (the wrong sequences vary from run to run, and on some
    builds most runs are right). While no
    fix version is recorded each must still be wrong in some run (all right fails, naming the plans to record); at or above
    a recorded version each must be right in every run. Run it on a full-size part: on a 68-SM cc 10.0 part every run of
    engine 10 was right on a build where full-size parts are wrong."""
    import torch

    _requires_mixed_ragged_decode_device()
    # Some guarded plans stall on this graph instead of returning (cc 10.0 / 10.3 on 9.28, cc 10.3 on later builds), which
    # hangs the process: this runs only on request, on a device nothing else is using.
    if os.environ.get("CUDNN_FE_TEST_LIFT_STALLING_GUARDS") != "1":
        pytest.skip("lifts a guard over plans that can stall: set CUDNN_FE_TEST_LIFT_STALLING_GUARDS=1 to run")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.MIXED_RAGGED_DECODE_FIXED_IN
    monkeypatch.setattr(_bg, "MIXED_RAGGED_DECODE_FIXED_IN", 0)  # lift the guard
    g, pack, o, ref = _mixed_ragged_decode_graph(implementation, d=d)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    guarded = set(_bg.MIXED_RAGGED_DECODE_WRONG_O_ENGINES[torch.cuda.get_device_capability()])
    wrong = {}  # plan name (engine and knobs) -> wrong sequences per run, for every guarded plan that builds
    ran = set()  # engine ids of the plans that ran
    for index in [i for i, p in enumerate(g.plans) if int(p.engine_id) in guarded]:
        try:
            wrong[g.get_plan_name_at_index(index)] = _wrong_sequences(g, pack, o, ref, index, runs=40)
        except cudnn.cudnnGraphNotSupportedError:
            continue
        ran.add(int(g.plans[index].engine_id))
    # D64 fails on engine 3 only: when the backend offers it, the detector must have run it.
    if any(int(p.engine_id) == 3 for p in g.plans):
        assert 3 in ran, f"engine 3 is offered but no engine 3 plan ran (ran: {sorted(ran)})"
    if not wrong:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers none of the guarded engines {sorted(guarded)} for this graph")
    if recorded is None:
        right = [plan for plan, counts in wrong.items() if not any(counts)]
        assert not right, (
            f"cuDNN {cudnn.backend_version()} plans {right} return the right O in every run (all: {wrong}): record "
            f"MIXED_RAGGED_DECODE_FIXED_IN, narrowed to the recovered engines / devices if only some recovered"
        )
    elif cudnn.backend_version() >= recorded:
        assert not any(any(counts) for counts in wrong.values()), f"cuDNN {cudnn.backend_version()} {wrong} at or above the recorded fix {recorded}"


# ------------------------------------------------------------------------- SM90 ragged score-output engine-9 guard
# The native SM90 forward engine (9) fails NVRTC for ragged f16 / bf16 SDPA with score_max / score_sum_exp
# (NVIDIA/cudnn-frontend#3085); sdpa/fwd/backend_guard.py keeps engine 9 off those graphs until a recorded fix.

_SM90_RAGGED_SCORE = dict(
    dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, device_cc=(9, 0), s_q=1024, s_kv=1024,
    thd=True, padded=True, has_score_max=True, has_score_sum_exp=True, d_qk=192, d_v=128, h_kv=4, h_q=4,
)  # fmt: skip


def _pin_versions(monkeypatch, backend, compiled=None):
    monkeypatch.setattr(cudnn, "backend_version", lambda: backend)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: f"{backend // 10000}.{backend // 100 % 100}.0")
    monkeypatch.setattr(cudnn._pybind_module, "_compiled_cudnn_version", backend if compiled is None else compiled, raising=False)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF], ids=["bf16", "fp16"])
@pytest.mark.parametrize("outputs", [dict(), dict(has_score_sum_exp=False), dict(has_score_max=False)], ids=["both", "max", "sum_exp"])
def test_sm90_ragged_score_engine_guard_arms(monkeypatch, outputs, dtype):
    _pin_versions(monkeypatch, 92800)
    excluded = _bg.backend_engine_guard(None, _facts(**{**_SM90_RAGGED_SCORE, **outputs, "dtype": dtype, "dtype_o": dtype}))
    assert list(excluded) == [_bg.SM90_RAGGED_SCORE_NVRTC_ENGINE] and "#3085" in excluded[9]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "backend, compiled, implementation, engine",
    [
        (92800, 92800, "AUTO", 9),  # the unified node takes the score outputs: global ids
        (92000, 92000, "AUTO", 2),  # 9.20: AUTO lowers as COMPOSITE, so the backend's own ids
        (92800, 92000, "AUTO", 2),  # an extension built against 9.20 headers lowers AUTO as COMPOSITE too
        (92800, 92800, "COMPOSITE", 2),
        (92800, 92800, "UNIFIED", 9),
    ],
)
def test_sm90_ragged_score_engine_guard_follows_the_lowered_implementation(monkeypatch, backend, compiled, implementation, engine):
    from types import SimpleNamespace

    _pin_versions(monkeypatch, backend, compiled)
    node = SimpleNamespace(params={"implementation": getattr(cudnn.attention_implementation, implementation)})
    monkeypatch.setattr(graph_analyzer, "_single_sdpa_node", lambda graph: node)
    assert list(_bg._sm90_ragged_score_engine_guard(object(), _facts(**_SM90_RAGGED_SCORE))) == [engine]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(thd=False),  # dense graphs build
        dict(has_score_max=False, has_score_sum_exp=False),  # ragged Stats-only builds
        dict(device_cc=(10, 0)),
        dict(dtype=cudnn.data_type.FP8_E4M3),
        dict(is_backward=True),
    ],
)
def test_sm90_ragged_score_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    _pin_versions(monkeypatch, 92800)  # inside the affected range, where the unmodified graph is excluded
    assert list(_bg.backend_engine_guard(None, _facts(**_SM90_RAGGED_SCORE))) == [_bg.SM90_RAGGED_SCORE_NVRTC_ENGINE]
    assert _bg.backend_engine_guard(None, _facts(**{**_SM90_RAGGED_SCORE, **over})) == {}


@pytest.mark.cpu_only_test
def test_sm90_ragged_score_engine_guard_version_bounds(monkeypatch):
    facts = _facts(**_SM90_RAGGED_SCORE)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 91900)  # 9.19.0.56 measured to build
    assert _bg._sm90_ragged_score_engine_guard(None, facts) == {}
    _pin_versions(monkeypatch, 92999)
    assert list(_bg._sm90_ragged_score_engine_guard(None, facts)) == [_bg.SM90_RAGGED_SCORE_NVRTC_ENGINE]
    _pin_versions(monkeypatch, _bg.SM90_RAGGED_SCORE_NVRTC_FIXED_IN)
    assert _bg._sm90_ragged_score_engine_guard(None, facts) == {}
    _pin_versions(monkeypatch, 93100)
    monkeypatch.setattr(_bg, "SM90_RAGGED_SCORE_NVRTC_FIXED_IN", 93100)
    assert _bg._sm90_ragged_score_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "SM90_RAGGED_SCORE_NVRTC_FIXED_IN", 93101)
    assert list(_bg._sm90_ragged_score_engine_guard(None, facts)) == [_bg.SM90_RAGGED_SCORE_NVRTC_ENGINE]


def _sm90_ragged_score_graph(implementation=None):
    """bf16 THD, 2 sequences [256, 768], 4 heads, d192 x 128, causal + padding, Max / SumExp with Stats-style ragged offsets."""
    import torch

    s, h, dq, dv, lens = 1024, 4, 192, 128, [256, 768]
    prefix = torch.tensor([0, lens[0], s], device="cuda", dtype=torch.int64)
    bf16 = torch.bfloat16
    q = torch.randn(1, s, h, dq, device="cuda", dtype=bf16).transpose(1, 2)
    k, v = torch.randn_like(q), torch.randn(1, s, h, dv, device="cuda", dtype=bf16).transpose(1, 2)
    length = torch.tensor(lens, device="cuda", dtype=torch.int32).view(2, 1, 1, 1)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    pack = {}

    def ragged(t, width, dim, output=False):
        a = g.tensor_like(t).set_dim((2, h, s, dim))
        off = (prefix * h * width).view(3, 1, 1, 1)
        oa = g.tensor_like(off)
        a.set_ragged_offset(oa)
        pack[a], pack[oa] = t, off
        return a.set_output(True) if output else a

    Q, K, V = ragged(q, dq, dq), ragged(k, dq, dq), ragged(v, dv, dv)
    L = g.tensor_like(length)
    pack[L] = length
    aux = {}
    for name in ("score_max", "score_sum_exp"):
        t = torch.empty(1, s, h, 1, device="cuda", dtype=torch.float32).transpose(1, 2)
        aux[name] = ragged(t, 1, 1, output=True)
    O, _ = g.sdpa(
        q=Q, k=K, v=V, generate_stats=False, attn_scale=dq**-0.5, use_causal_mask=True, use_padding_mask=True,
        seq_len_q=L, seq_len_kv=L, **aux, **({} if implementation is None else {"implementation": implementation}),
    )  # fmt: skip
    o = torch.empty(1, s, h, dv, device="cuda", dtype=bf16).transpose(1, 2)
    O.set_output(True).set_dim((2, h, s, dv)).set_stride(o.stride())
    off = (prefix * h * dv).view(3, 1, 1, 1)
    oa = g.tensor_like(off)
    O.set_ragged_offset(oa)
    pack[O], pack[oa] = o, off
    g.validate()
    g.build_operation_graph()
    return g, pack


def _requires_sm90_ragged_score_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the SM90 ragged score-output guard covers cc 9.0 devices")
    if cudnn.backend_version() < _bg.SM90_RAGGED_SCORE_NVRTC_SINCE:
        pytest.skip(f"cuDNN {cudnn.backend_version()} predates the defect (9.20.0)")


@pytest.mark.parametrize("implementation", ["AUTO", "COMPOSITE"])
def test_sm90_ragged_score_graph_never_offers_the_failing_engine_and_builds(monkeypatch, implementation):
    """A graph lowered as UNIFIED lists global engine ids (the failing engine is 9), one lowered as COMPOSITE the backend's
    own (the same engine is 2); AUTO lowers as COMPOSITE before 9.21. Other guards may drop more engines on some versions."""
    _requires_sm90_ragged_score_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack = _sm90_ragged_score_graph(getattr(cudnn.attention_implementation, implementation))
    excluded = g._backend_engine_exclusions()
    fixed = _bg.SM90_RAGGED_SCORE_NVRTC_FIXED_IN is not None and cudnn.backend_version() >= _bg.SM90_RAGGED_SCORE_NVRTC_FIXED_IN
    composite = implementation == "COMPOSITE" or min(cudnn.backend_version(), cudnn._pybind_module._compiled_cudnn_version) < 92100
    failing = _bg.SM90_RAGGED_SCORE_NVRTC_COMPOSITE_ENGINE if composite else _bg.SM90_RAGGED_SCORE_NVRTC_ENGINE
    if not fixed:
        assert failing in excluded, excluded  # possibly under another guard's reason (zero-KV drops 9 below 9.25)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert not set(excluded) & {int(p.engine_id) for p in g.plans}
    _run_plan(g, pack, 0)


def test_sm90_ragged_score_engine_guard_is_current(monkeypatch):
    """Detector for SM90_RAGGED_SCORE_NVRTC_FIXED_IN: with the guard lifted, the installed backend's engine-9 plans are
    built for the graph above. While no fix version is recorded every one must still fail NVRTC (any that builds fails the
    test, a partial recovery included); at or above a recorded version every one must build."""
    _requires_sm90_ragged_score_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.SM90_RAGGED_SCORE_NVRTC_FIXED_IN
    monkeypatch.setattr(_bg, "SM90_RAGGED_SCORE_NVRTC_FIXED_IN", 0)  # lift the guard
    g, pack = _sm90_ragged_score_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    engine = _bg.SM90_RAGGED_SCORE_NVRTC_COMPOSITE_ENGINE if _bg._composite_implementation(g) else _bg.SM90_RAGGED_SCORE_NVRTC_ENGINE
    native = [i for i, p in enumerate(g.plans) if int(p.engine_id) == engine]
    if not native:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers no engine {engine} plan for this graph")
    failed = []
    for index in native:
        try:
            _run_plan(g, pack, index)
        except cudnn.cudnnGraphNotSupportedError:
            failed.append(index)
    if recorded is None:
        built = [i for i in native if i not in failed]
        assert not built, (
            f"cuDNN {cudnn.backend_version()} builds engine {engine} plans {built} (plans {failed} still fail): the guard drops every such plan, "
            f"so narrow it to the failing plans or record SM90_RAGGED_SCORE_NVRTC_FIXED_IN"
        )
    elif cudnn.backend_version() >= recorded:
        assert not failed, f"cuDNN {cudnn.backend_version()} engine {engine} plans {failed} fail at or above the recorded fix {recorded}"


# --- per-tensor FP8 paged d128 decode with a BF16 O (NVIDIA/cudnn-frontend#3303) ----------------------------------------

_FP8_PAGED_DECODE = dict(
    b=1, h_q=8, h_kv=1, s_q=1, s_kv=2048, d_qk=128, d_v=128, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16,
    is_fp8=True, is_mxfp8=False, has_paged_kv=True, padded=True, page_size=64, device_cc=(10, 0), device_sm_count=148,
)  # fmt: skip


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("over", [{}, dict(h_q=32, h_kv=8, b=32, s_kv=4096), dict(s_kv=131072, page_size=16)])
def test_fp8_paged_bf16_o_engine_guard_arms_below_9_25_1(monkeypatch, cc, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92400)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.24.0")
    excluded = _bg.backend_engine_guard(None, _facts(**{**_FP8_PAGED_DECODE, **over, "device_cc": cc}))
    assert set(excluded) == set(_bg.FP8_PAGED_SQ1_BF16_O_WRONG_ENGINES)
    assert all("cuDNN 9.24.0 engine" in r and "BF16 O" in r for r in excluded.values())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(dtype_o=cudnn.data_type.HALF),
        dict(dtype_o=cudnn.data_type.FP8_E4M3),
        dict(is_fp8=False, is_mxfp8=True),
        dict(s_q=2),
        dict(has_paged_kv=False, page_size=0),
        dict(thd=True),
        dict(d_qk=64, d_v=64),
        dict(device_cc=(10, 7), device_sm_count=216),
        dict(device_cc=(9, 0), device_sm_count=132),
    ],
)
def test_fp8_paged_bf16_o_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92400)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.24.0")
    assert _bg.backend_engine_guard(None, _facts(**{**_FP8_PAGED_DECODE, **over})) == {}


@pytest.mark.cpu_only_test
def test_fp8_paged_bf16_o_engine_guard_version_bound(monkeypatch):
    facts = _facts(**_FP8_PAGED_DECODE)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.25.x")
    monkeypatch.setattr(cudnn, "backend_version", lambda: _bg.FP8_PAGED_SQ1_BF16_O_FIXED_IN - 1)
    assert set(_bg.backend_engine_guard(None, facts)) == set(_bg.FP8_PAGED_SQ1_BF16_O_WRONG_ENGINES)
    monkeypatch.setattr(cudnn, "backend_version", lambda: _bg.FP8_PAGED_SQ1_BF16_O_FIXED_IN)
    assert _bg.backend_engine_guard(None, facts) == {}


def _fp8_paged_decode_graph(b, hq, hkv, s_kv, page):
    """Per-tensor E4M3 Q / K / V (unit descales), d128, one query per sequence over a head-major page pool, BF16 O + Amax_O,
    and the fp32 reference of O."""
    import torch

    d, f8 = 128, torch.float8_e4m3fn
    gen = torch.Generator(device="cuda").manual_seed(1234)
    width = -(-s_kv // page)
    pool = b * width + 1

    def fill(shape):
        return (torch.randn(shape, device="cuda", generator=gen) * 2).to(f8)

    k, v = fill((pool, hkv, page, d)), fill((pool, hkv, page, d))
    q = fill((b, 1, hq, d)).transpose(1, 2)  # BSHD physical, [B, H_q, 1, D] logical
    table = torch.randperm(pool, device="cuda", generator=gen)[: b * width].view(b, 1, width, 1).to(torch.int32)
    len_q = torch.ones(b, 1, 1, 1, device="cuda", dtype=torch.int32)
    len_kv = torch.full((b, 1, 1, 1), s_kv, device="cuda", dtype=torch.int32)
    ones = [torch.ones(1, 1, 1, 1, device="cuda") for _ in range(6)]
    g = pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q, K, V, TK, TV, LQ, LKV = (g.tensor_like(t) for t in (q, k, v, table, table, len_q, len_kv))
    S = [g.tensor_like(t) for t in ones]
    O, _, _, AMAX = g.sdpa_fp8(
        q=Q, k=K, v=V, descale_q=S[0], descale_k=S[1], descale_v=S[2], scale_s=S[3], descale_s=S[4], scale_o=S[5],
        generate_stats=False, attn_scale=d**-0.5, use_padding_mask=True, seq_len_q=LQ, seq_len_kv=LKV,
        paged_attention_k_table=TK, paged_attention_v_table=TV, paged_attention_max_seq_len_kv=s_kv,
    )  # fmt: skip
    o = torch.empty(b, 1, hq, d, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    O.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    AMAX.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    refs = []
    for i in range(b):
        rows = table[i, 0, :, 0].long()
        ki = k[rows].float().permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :s_kv].repeat_interleave(hq // hkv, 0)
        vi = v[rows].float().permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :s_kv].repeat_interleave(hq // hkv, 0)
        s = q[i].float() @ ki.transpose(1, 2) * d**-0.5
        refs.append(torch.softmax(s, -1) @ vi)
    pack = {Q: q, K: k, V: v, TK: table, TV: table, LQ: len_q, LKV: len_kv, O: o, AMAX: torch.zeros(1, 1, 1, 1, device="cuda")}
    pack.update(dict(zip(S, ones)))
    return g, pack, o, torch.stack(refs)


def _rel_rms(o, ref):
    return ((o.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("b, hq, hkv, s_kv, page", [(1, 8, 1, 2048, 64), (1, 32, 2, 131072, 16), (32, 32, 8, 4096, 16)])
def test_fp8_paged_bf16_o_offers_no_wrong_backend_plan(monkeypatch, b, hq, hkv, s_kv, page):
    """#3303's cells: every backend plan this graph offers, and its default plan, return O within FP8 rounding of an fp32
    reference. Without the guard, cuDNN 9.24.0.43 (engine 3) and 9.25.0.15 (engine 10) are off by rel_rms 10-161."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.FP8_PAGED_SQ1_BF16_O_DEVICES:
        pytest.skip("the FP8 paged BF16-O engine guard covers cc 10.0 / 10.3 devices")
    if cudnn.backend_version() >= _bg.FP8_PAGED_SQ1_BF16_O_FIXED_IN:
        pytest.skip(f"cuDNN {cudnn.backend_version()} is not affected (fixed in 9.25.1.1)")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _fp8_paged_decode_graph(b, hq, hkv, s_kv, page)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    errors = {}
    for index, plan in enumerate(g.plans):
        if is_python_engine(int(plan.engine_id)) and index > 0:
            continue  # the backend's plans, plus the default (plan 0) whatever it is
        try:
            _run_plan(g, pack, index)
        except cudnn.cudnnGraphNotSupportedError:
            continue
        errors[g.get_plan_name_at_index(index)] = _rel_rms(o, ref)
    assert errors, "no plan built"
    assert all(err < 0.05 for err in errors.values()), f"cuDNN {cudnn.backend_version()}: rel_rms per plan {errors}"


# ------------------------------------------------------------------------- FP8 THD d192 x 128 hang engine guard
# The backend's per-tensor FP8 forward hangs the GPU for packed (THD) d_qk 192 / d_v 128 graphs on cc 10.0 / 10.7 (every
# build up to 9.30.0.38; fixed in 9.30.0.39, which reports the same 93000). sdpa/fwd/backend_guard.py keeps the unified
# engines and their composite counterparts off those graphs below FP8_THD_D192_HANG_FIXED_IN; FROST serves them. The GPU
# tests below only list plans, or execute the default walk the guard has already cleared: nothing here launches a guarded plan.

_FP8_THD_D192 = dict(
    b=2, h_q=16, h_kv=16, s_q=512, s_kv=512, d_qk=192, d_v=128, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16,
    is_fp8=True, is_mxfp8=False, thd=True, padded=True, device_cc=(10, 0), device_sm_count=148,
)  # fmt: skip


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((10, 0), {10, 3}), ((10, 3), {10, 3}), ((10, 7), {18, 10, 16, 3})])
@pytest.mark.parametrize(
    "over",
    [{}, dict(s_q=4, s_kv=4096), dict(h_q=32, h_kv=4, s_q=256, s_kv=2048), dict(s_q=1), dict(dtype_o=cudnn.data_type.FP8_E4M3)],
    ids=["prefill", "mtp", "gqa", "one_token", "e4m3_o"],
)
def test_fp8_thd_d192_hang_engine_guard_arms(monkeypatch, cc, engines, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.30.0")
    excluded = _bg.backend_engine_guard(None, _facts(**{**_FP8_THD_D192, **over, "device_cc": cc}))
    assert set(excluded) == engines and all("hangs the GPU" in excluded[e] and "otherwise the graph is declined" in excluded[e] for e in engines)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(d_qk=128, d_v=128),
        dict(d_qk=192, d_v=192),
        dict(thd=False, padded=False),
        dict(has_paged_kv=True, page_size=64),
        dict(thd=False, mixed_qkv_ragged=True),
        dict(mixed_qkv_ragged=True),  # ragged Q, dense K / V: not packed
        dict(is_fp8=False, dtype=cudnn.data_type.BFLOAT16),
        dict(is_fp8=False, is_mxfp8=True),
        dict(is_backward=True),
        dict(device_cc=(9, 0), device_sm_count=132),
        dict(device_cc=(12, 0), device_sm_count=188),
    ],
)
def test_fp8_thd_d192_hang_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.30.0")
    assert _bg.backend_engine_guard(None, _facts(**{**_FP8_THD_D192, **over})) == {}


@pytest.mark.cpu_only_test
def test_fp8_thd_d192_hang_engine_guard_version_bound(monkeypatch):
    facts = _facts(**_FP8_THD_D192)
    for version, armed in ((92400, True), (92900, True), (93000, True), (93001, False), (93100, False)):
        monkeypatch.setattr(cudnn, "backend_version", lambda version=version: version)
        monkeypatch.setattr(cudnn, "backend_version_string", lambda version=version: str(version))
        assert bool(_bg.backend_engine_guard(None, facts)) == armed, version


def _requires_fp8_thd_d192_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.FP8_THD_D192_HANG_DEVICES:
        pytest.skip("the FP8 THD d192 hang guard covers cc 10.0 / 10.3 / 10.7 devices")


def _fp8_thd_d192_graph(b, hq, hkv, sq, skv, implementation=None, cu_seq_len=True):
    """Packed per-tensor E4M3 forward, d_qk 192 / d_v 128, every request ``sq`` queries over ``skv`` keys, bottom-right
    causal, BF16 O + Amax_O, and the fp32 reference of O. Lengths come as cu_seq_len tensors, or as per-request seq_len
    tensors (``cu_seq_len=False``; the form COMPOSITE plans)."""
    import torch

    d, dv, f8 = 192, 128, torch.float8_e4m3fn
    gen = torch.Generator(device="cuda").manual_seed(192)
    q = (torch.randn(b * sq, hq, d, device="cuda", generator=gen) * 0.5).to(f8)
    k = (torch.randn(b * skv, hkv, d, device="cuda", generator=gen) * 0.5).to(f8)
    v = (torch.randn(b * skv, hkv, dv, device="cuda", generator=gen) * 0.5).to(f8)
    o = torch.empty(b * sq, hq, dv, device="cuda", dtype=torch.bfloat16)
    cq = torch.arange(0, b * sq + 1, sq, device="cuda", dtype=torch.int32).view(-1, 1, 1, 1)
    ckv = torch.arange(0, b * skv + 1, skv, device="cuda", dtype=torch.int32).view(-1, 1, 1, 1)
    scales = [torch.full((1, 1, 1, 1), x, device="cuda") for x in (1.0, 1.0, 1.0, 448.0, 1.0 / 448.0, 1.0)]
    g = pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    ragged = {}

    def packed(h, s, width, offsets):
        t = g.tensor(dim=[b, h, s, width], stride=[h * width * s, width, h * width, 1], data_type=cudnn.data_type.FP8_E4M3)
        r = g.tensor_like(offsets)
        ragged[r] = offsets
        return t.set_ragged_offset(r).set_ragged_offset_multiplier(h * width)

    Q, K, V = packed(hq, sq, d, cq), packed(hkv, skv, d, ckv), packed(hkv, skv, dv, ckv)
    if cu_seq_len:
        lengths = {"cu_seq_len_q": cq, "cu_seq_len_kv": ckv}
    else:
        lengths = {
            "seq_len_q": torch.full((b, 1, 1, 1), sq, device="cuda", dtype=torch.int32),
            "seq_len_kv": torch.full((b, 1, 1, 1), skv, device="cuda", dtype=torch.int32),
        }
    L = {name: g.tensor_like(t) for name, t in lengths.items()}
    S = [g.tensor_like(t) for t in scales]
    O, _, _, AMAX = g.sdpa_fp8(
        q=Q, k=K, v=V, descale_q=S[0], descale_k=S[1], descale_v=S[2], scale_s=S[3], descale_s=S[4], scale_o=S[5],
        generate_stats=False, attn_scale=d**-0.5, use_padding_mask=True, **L,
        use_causal_mask_bottom_right=True, **({"implementation": getattr(cudnn.attention_implementation, implementation)} if implementation else {}),
    )  # fmt: skip
    O.set_output(True).set_dim([b, hq, sq, dv]).set_stride([hq * dv * sq, dv, hq * dv, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    RO = g.tensor_like(cq)
    ragged[RO] = cq
    O.set_ragged_offset(RO).set_ragged_offset_multiplier(hq * dv)
    AMAX.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    qf = q.float().view(b, sq, hq, d).transpose(1, 2)
    kf = k.float().view(b, skv, hkv, d).transpose(1, 2).repeat_interleave(hq // hkv, 1)
    vf = v.float().view(b, skv, hkv, dv).transpose(1, 2).repeat_interleave(hq // hkv, 1)
    keep = torch.ones(sq, skv, device="cuda", dtype=torch.bool).tril(skv - sq)
    ref = torch.softmax((qf @ kf.transpose(-1, -2) * d**-0.5).masked_fill(~keep, float("-inf")), -1) @ vf
    pack = {Q: q, K: k, V: v, O: o, AMAX: torch.zeros(1, 1, 1, 1, device="cuda")}
    pack.update({L[name]: t for name, t in lengths.items()})
    pack.update(ragged)
    pack.update(dict(zip(S, scales)))
    return g, pack, o, ref.transpose(1, 2).reshape(b * sq, hq, dv)


_FP8_THD_D192_CONTRACTS = [(2, 8, 8, 256, 256), (4, 16, 16, 4, 1024), (2, 16, 4, 64, 512)]


@pytest.mark.parametrize("implementation, cu_seq_len", [(None, True), (None, False), ("UNIFIED", True), ("COMPOSITE", False)])
@pytest.mark.parametrize("b, hq, hkv, sq, skv", _FP8_THD_D192_CONTRACTS)
def test_fp8_thd_d192_never_offers_the_hanging_engines(monkeypatch, implementation, cu_seq_len, b, hq, hkv, sq, skv):
    """Plans only (nothing is built or executed): below the bound no guarded engine is listed."""
    _requires_fp8_thd_d192_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, *_ = _fp8_thd_d192_graph(b, hq, hkv, sq, skv, implementation, cu_seq_len)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = _bg.backend_engine_guard(g, g._facts_for(graph_analyzer.analyze))
    fixed_in = _bg.FP8_THD_D192_HANG_FIXED_IN
    assert bool(excluded) == (fixed_in is None or cudnn.backend_version() < fixed_in)
    listed = {int(p.engine_id) for p in g.plans}
    assert not set(excluded) & listed, sorted(listed)
    assert listed, "no plan listed"


@pytest.mark.parametrize("b, hq, hkv, sq, skv", _FP8_THD_D192_CONTRACTS)
def test_fp8_thd_d192_default_is_right(monkeypatch, b, hq, hkv, sq, skv):
    """The default plan (FROST below the bound) returns O within FP8 rounding of an fp32 reference."""
    _requires_fp8_thd_d192_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _fp8_thd_d192_graph(b, hq, hkv, sq, skv)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    if cudnn.backend_version() < _bg.FP8_THD_D192_HANG_FIXED_IN:
        assert is_python_engine(int(g.plans[0].engine_id)), g.get_plan_name_at_index(0)
    _run_plan(g, pack, 0)
    assert _rel_rms(o, ref) < 0.05, (g.get_plan_name_at_index(0), _rel_rms(o, ref))


# ------------------------------------------------------------------------------- non-positive attn_scale engine guard
# The native forward engines of cc 9.0 and cc 10.x return a non-finite O for a half graph with attn_scale <= 0 wherever a
# score is masked. sdpa/fwd/backend_guard.py keeps them off such graphs, and off every graph with a device-resident
# attn_scale (its sign is unknown while planning); the backend's engine 8 and FROST serve them.

_NONPOSITIVE_SCALE = dict(
    dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=False, s_q=512, s_kv=512, causal=True, right_bound=0, scale=0.0
)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((9, 0), {9}), ((10, 0), {10}), ((10, 3), {10}), ((10, 7), {18, 10})])
@pytest.mark.parametrize("scale", [0.0, -0.1])
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF])
def test_nonpositive_scale_engine_guard_arms(monkeypatch, cc, engines, scale, dtype):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.29.0")
    facts = _facts(**{**_NONPOSITIVE_SCALE, "device_cc": cc, "scale": scale, "dtype": dtype, "dtype_o": dtype})
    excluded = _bg.backend_engine_guard(None, facts)
    assert set(excluded) == engines and all("attn_scale <= 0" in excluded[e] for e in engines)


def _scale_tensor(by_value):
    from unittest.mock import Mock

    t = Mock(**{"get_data_type.return_value": cudnn.data_type.FLOAT, "get_dim.return_value": [1, 1, 1, 1]})
    t.get_is_pass_by_value.return_value = by_value
    return t


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engines", [((9, 0), {9}), ((10, 0), {10}), ((10, 3), {10}), ((10, 7), {18, 10})])
@pytest.mark.parametrize("causal", [True, False])
def test_nonpositive_scale_engine_guard_arms_on_a_device_scale(monkeypatch, cc, engines, causal):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.30.0")
    runtime = dict(scale=None, dynamic_scale=True, scale_t=_scale_tensor(by_value=False), causal=causal, right_bound=0 if causal else None)
    excluded = _bg.backend_engine_guard(None, _facts(**{**_NONPOSITIVE_SCALE, "device_cc": cc, **runtime}))
    assert set(excluded) == engines and all("device-resident attn_scale" in excluded[e] for e in engines)
    assert _bg.nonpositive_scale_guarded(_facts(**{**_NONPOSITIVE_SCALE, "device_cc": cc, **runtime}))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(scale=0.1),
        dict(scale=None, dynamic_scale=True, scale_t=_scale_tensor(by_value=True)),  # pass-by-value: execute checks it
        dict(device_cc=(8, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=True),
        dict(is_mxfp8=True, dtype=cudnn.data_type.FP8_E4M3),
        dict(is_fp8=True, dtype=cudnn.data_type.FP8_E4M3),
    ],
)
def test_nonpositive_scale_engine_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert _bg._nonpositive_scale_engine_guard(None, _facts(**{**_NONPOSITIVE_SCALE, "device_cc": (10, 0), **over})) == {}


@pytest.mark.cpu_only_test
def test_nonpositive_scale_engine_guard_version_bound(monkeypatch):
    facts = _facts(**{**_NONPOSITIVE_SCALE, "device_cc": (10, 0)})
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(_bg, "NONPOSITIVE_SCALE_NAN_FIXED_IN", 93100)
    assert _bg._nonpositive_scale_engine_guard(None, facts) == {}
    monkeypatch.setattr(_bg, "NONPOSITIVE_SCALE_NAN_FIXED_IN", 93101)
    assert set(_bg._nonpositive_scale_engine_guard(None, facts)) == {10}


def _requires_nonpositive_scale_device():
    import torch

    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in _bg.NONPOSITIVE_SCALE_NAN_ENGINES:
        pytest.skip("the non-positive attn_scale engine guard covers cc 9.0 and cc 10.x devices")


def _nonpositive_scale_graph(scale, device=False):
    """Dense causal bf16 forward whose last key tile is partial, at ``scale`` (a device-resident FP32 tensor with ``device``);
    the reference is torch's fp32 SDPA."""
    import torch

    b, h, s, d = 2, 4, 777, 128
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(b, h, s, d, device="cuda", generator=gen).to(torch.bfloat16) for _ in range(3))
    o = torch.full((b, h, s, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    Q, K, V = g.tensor_like(q), g.tensor_like(k), g.tensor_like(v)
    pack = {Q: q, K: k, V: v}
    attn_scale = scale
    if device:
        attn_scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=False)
        pack[attn_scale] = torch.full((1, 1, 1, 1), scale, device="cuda", dtype=torch.float32)
    O, _ = g.sdpa(q=Q, k=K, v=V, attn_scale=attn_scale, use_causal_mask=True, generate_stats=False)
    O.set_output(True).set_dim(o.size()).set_stride(o.stride())
    pack[O] = o
    g.validate()
    g.build_operation_graph()
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True, scale=scale)
    return g, pack, o, ref


def _nonpositive_scale_wrong(o, ref):
    import torch

    return (not bool(torch.isfinite(o).all())) or (o.float() - ref).abs().max().item() > 0.05


@pytest.mark.parametrize("scale", [0.0, -0.1], ids=["zero", "negative"])
def test_nonpositive_scale_graph_never_offers_the_native_engines_and_every_backend_plan_is_right(monkeypatch, scale):
    _requires_nonpositive_scale_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _nonpositive_scale_graph(scale)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = _bg._nonpositive_scale_engine_guard(g, g._facts_for(graph_analyzer.analyze))
    backend = [i for i, p in enumerate(g.plans) if not is_python_engine(p.engine_id)]
    if excluded:
        assert not {int(g.plans[i].engine_id) for i in backend} & set(excluded)
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="attn_scale <= 0"):
            g.create_execution_plan(next(iter(excluded)), {})
    assert backend, "the backend's other engines serve this graph"
    for index in backend:
        o.fill_(float("nan"))
        _run_plan(g, pack, index)
        assert not _nonpositive_scale_wrong(o, ref), g.get_plan_name_at_index(index)


@pytest.mark.parametrize("scale", [0.0, -0.1], ids=["zero", "negative"])
def test_device_scale_default_walk_is_right(monkeypatch, scale):
    """A device-resident attn_scale <= 0: the default walk offers none of the native engines, and its first plan returns
    the right O."""
    _requires_nonpositive_scale_device()
    import torch

    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, o, ref = _nonpositive_scale_graph(scale, device=True)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    engines = set(_bg.NONPOSITIVE_SCALE_NAN_ENGINES[tuple(torch.cuda.get_device_capability())])
    if _bg.NONPOSITIVE_SCALE_NAN_FIXED_IN is None or cudnn.backend_version() < _bg.NONPOSITIVE_SCALE_NAN_FIXED_IN:
        assert not {int(p.engine_id) for p in g.plans} & engines, [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    _run_plan(g, pack, 0)
    assert not _nonpositive_scale_wrong(o, ref), g.get_plan_name_at_index(0)


def test_nonpositive_scale_engine_guard_is_current(monkeypatch):
    """Detector for NONPOSITIVE_SCALE_NAN_FIXED_IN: with the guard lifted, the installed backend's native engine plans run
    the masked graph at attn_scale 0 and -0.1. At or above a recorded fix version every one must be right; below it every
    one must be wrong. On cc 9.0 engine 9's result follows earlier work in the same process (the same plans are wrong or
    right depending on which tests ran before), so there a wrong plan confirms the defect and all right skips."""
    _requires_nonpositive_scale_device()
    import torch

    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.NONPOSITIVE_SCALE_NAN_FIXED_IN
    monkeypatch.setattr(_bg, "NONPOSITIVE_SCALE_NAN_FIXED_IN", 0)  # lift the guard
    engines = _bg.NONPOSITIVE_SCALE_NAN_ENGINES[tuple(torch.cuda.get_device_capability())]
    outcomes = []
    for scale in (0.0, -0.1):
        g, pack, o, ref = _nonpositive_scale_graph(scale)
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        for index in [i for i, p in enumerate(g.plans) if int(p.engine_id) in engines]:
            o.fill_(float("nan"))
            try:
                _run_plan(g, pack, index)
            except RuntimeError as error:
                message = str(error)
                if "SDPA requires a finite, positive attention scale" in message and "CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND" in message:
                    continue
                raise
            outcomes.append((scale, int(g.plans[index].engine_id), _nonpositive_scale_wrong(o, ref)))
    if not outcomes:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers no executable guarded plans from engines {engines} for this graph")
    wrong = [outcome for outcome in outcomes if outcome[2]]
    if recorded is None or cudnn.backend_version() < recorded:
        if tuple(torch.cuda.get_device_capability()) == (9, 0):
            if not wrong:
                pytest.skip(f"cuDNN {cudnn.backend_version()} (scale, engine, wrong) {outcomes}: not reproduced in this process state")
        else:
            assert len(wrong) == len(outcomes), (
                f"cuDNN {cudnn.backend_version()} (scale, engine, wrong) {outcomes}: some native plans return the right O; narrow the "
                f"guard to the wrong ones or record NONPOSITIVE_SCALE_NAN_FIXED_IN = {cudnn.backend_version()} in sdpa/fwd/backend_guard.py"
            )
    else:
        assert not wrong, f"cuDNN {cudnn.backend_version()} (scale, engine, wrong) {outcomes} at or above the recorded fix {recorded}"


# --------------------------------------------------------------------------------------------- dense override guard
# Below the 9.30.0.38 release the backend's engines read the unused Q/K/V rows of a dense half-precision graph with
# execute-time shape overrides and write O past the live extent (cc 8.x, 9.0 and 10.x; mask-free graphs on cc 10.x are
# outside). sdpa/fwd/backend_guard.py keeps the backend off those graphs below DENSE_OVERRIDE_WRONG_O_FIXED_IN, so the
# graph runs on a FROST plan, or is refused where none serves it, instead of being answered wrongly.

_OVERRIDE = dict(
    is_mxfp8=False, dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16, s_q=512, s_kv=512, device_cc=(8, 0),
    device_sm_count=108, shape_overrides=True,
)  # fmt: skip


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (8, 7), (8, 9), (9, 0), (10, 0), (10, 3)])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("over", [{}, dict(causal=True, right_bound=0)], ids=["no_mask", "causal"])
def test_dense_override_guard_arms_below_9_30(monkeypatch, cc, d, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.29.0")
    reason = backend_guard(None, _facts(**{**_OVERRIDE, "device_cc": cc, "d_qk": d, "d_v": d, **over}))
    if cc in _bg.DENSE_OVERRIDE_WRONG_O_CAUSAL_ONLY and not over:
        assert reason is None
        return
    assert reason is not None and "execute-time shape overrides" in reason and reason.endswith(_TAIL), reason


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(shape_overrides=False),
        dict(thd=True, padded=True),
        dict(padded=True),
        dict(has_paged_kv=True),
        dict(window_left=127, causal=True, right_bound=0),
        dict(has_bias=True),
        dict(has_dropout=True),
        dict(has_sink=True),
        dict(device_cc=(7, 5)),
        dict(device_cc=(12, 0)),
        dict(device_cc=(10, 0)),  # mask-free on cc 10.x: FROST declines it there
        dict(device_cc=(10, 3)),
        dict(is_backward=True),
    ],
)
def test_dense_override_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert backend_guard(None, _facts(**{**_OVERRIDE, **over})) is None


@pytest.mark.cpu_only_test
def test_dense_override_guard_version_bound(monkeypatch):
    facts = _facts(**_OVERRIDE)
    for version, armed in ((92400, True), (92900, True), (93000, False), (93100, False)):
        monkeypatch.setattr(cudnn, "backend_version", lambda version=version: version)
        monkeypatch.setattr(cudnn, "backend_version_string", lambda version=version: str(version))
        assert (backend_guard(None, facts) is not None) == armed, version


def _requires_dense_override_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _bg.DENSE_OVERRIDE_WRONG_O_DEVICES:
        pytest.skip("the dense override guard covers cc 8.x, 9.0 and 10.x devices")


# (d, mask, live b, live s_q, live s_kv) under a B 4, S 512 declaration: below the declaration in batch, length or both.
_OVERRIDE_RUNS = [(64, "none", 2, 300, 300), (64, "tl", 2, 300, 129), (128, "br", 3, 200, 457), (128, "none", 4, 512, 384)]


def _dense_override_graph(d, mask):
    g = pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=True)  # fmt: skip
    B, hq, hk, S = 4, 8, 2, 512
    dims = lambda h: dict(dim=(B, h, S, d), stride=(S * h * d, d, h * d, 1), data_type=cudnn.data_type.BFLOAT16)  # noqa: E731
    q, k, v = (g.tensor(**dims(h)).set_uid(uid) for uid, h in ((1, hq), (2, hk), (3, hk)))
    masks = dict(none={}, tl=dict(use_causal_mask=True), br=dict(use_causal_mask_bottom_right=True))
    o, _ = g.sdpa(name="sdpa", q=q, k=k, v=v, generate_stats=False, attn_scale=d**-0.5, **masks[mask])
    o.set_uid(4).set_output(True).set_dim([B, hq, S, d]).set_stride([S * hq * d, d, hq * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    return g, (B, hq, hk, S)


def _run_dense_override(g, declared, d, mask, b, s_q, s_kv, index=None, finite_tail=False):
    """Run ``g`` at the live extent on declaration-sized buffers whose unused rows hold NaN, or with ``finite_tail`` large
    finite values; the max error of the live O."""
    import torch

    B, hq, hk, S = declared
    gen = torch.Generator(device="cuda").manual_seed(7)
    tail_gen = torch.Generator(device="cuda").manual_seed(11)

    def tail(h):
        if finite_tail:
            return (torch.randn(B, S, h, d, device="cuda", generator=tail_gen) * 30.0).to(torch.bfloat16)
        return torch.full((B, S, h, d), float("nan"), device="cuda", dtype=torch.bfloat16)

    full = {n: tail(h) for n, h in (("q", hq), ("k", hk), ("v", hk))}
    full["o"] = torch.full((B, S, hq, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    live = {n: torch.randn(b, s, h, d, device="cuda", generator=gen).to(torch.bfloat16) * 0.5 for n, s, h in (("q", s_q, hq), ("k", s_kv, hk), ("v", s_kv, hk))}
    for n, t in live.items():
        full[n][:b, : t.shape[1]] = t
    pack = {uid: full[n][:b, :s].permute(0, 2, 1, 3) for uid, n, s in ((1, "q", s_q), (2, "k", s_kv), (3, "v", s_kv), (4, "o", s_q))}
    over = dict(
        override_uids=[1, 2, 3, 4],
        override_shapes=[[b, h, s, d] for h, s in ((hq, s_q), (hk, s_kv), (hk, s_kv), (hq, s_q))],
        override_strides=[[S * h * d, d, h * d, 1] for h in (hq, hk, hk, hq)],
    )
    if index is None:
        g.execute(pack, torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8), **over)
    else:
        ws = torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), device="cuda", dtype=torch.uint8)
        g.execute_plan_at_index(pack, ws, index, **over)
    torch.cuda.synchronize()
    attn_mask = None
    if mask != "none":
        i, j = torch.arange(s_q, device="cuda")[:, None], torch.arange(s_kv, device="cuda")[None, :]
        attn_mask = j <= i if mask == "tl" else j <= i + (s_kv - s_q)
    q, k, v = (live[n].float().transpose(1, 2) for n in ("q", "k", "v"))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=d**-0.5, enable_gqa=True)
    err = (full["o"][:b, :s_q].float().transpose(1, 2) - ref).abs().max().item()
    return err if math.isfinite(err) else math.inf


@pytest.mark.parametrize("d,mask,b,s_q,s_kv", _OVERRIDE_RUNS)
def test_dense_override_default_is_right(monkeypatch, d, mask, b, s_q, s_kv):
    """Whatever the installed backend, the default walk leads with a FROST plan where one serves the graph and returns the
    right live O over NaN tails, or refuses the run; with the guard armed no backend plan is offered, and a graph no FROST
    plan serves is a typed decline."""
    _requires_dense_override_device()
    import torch

    if mask == "none" and tuple(torch.cuda.get_device_capability()) in _bg.DENSE_OVERRIDE_WRONG_O_CAUSAL_ONLY:
        pytest.skip("mask-free override graphs on cc 10.x are outside the guard")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    armed = cudnn.backend_version() < _bg.DENSE_OVERRIDE_WRONG_O_FIXED_IN
    g, declared = _dense_override_graph(d, mask)
    try:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as error:
        assert armed and "execute-time shape overrides" in str(error)
        return
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    if armed:
        assert all(is_python_engine(p.engine_id) for p in g.plans), names
    if any(is_python_engine(p.engine_id) for p in g.plans):
        assert is_python_engine(g.plans[0].engine_id), names
    g.check_support()
    g.build_plans()
    try:
        err = _run_dense_override(g, declared, d, mask, b, s_q, s_kv)
    except ValueError as error:
        assert is_python_engine(g.plans[0].engine_id) and "S_kv" in str(error), str(error)  # a FROST plan refuses the run
        return
    assert err < 0.05


def test_dense_override_guard_is_current(monkeypatch):
    """Detector for DENSE_OVERRIDE_WRONG_O_FIXED_IN: with the guard lifted, every backend plan runs the trigger runs over large
    finite tails (a NaN-only failure would be a padding-content contract, not a wrong O). Below the recorded fix at least one
    must be wrong (all right fails with the version to record); at or above it every one must be right."""
    _requires_dense_override_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = _bg.DENSE_OVERRIDE_WRONG_O_FIXED_IN
    monkeypatch.setattr(_bg, "DENSE_OVERRIDE_WRONG_O_FIXED_IN", 0)  # lift the guard
    errors = {}
    for d, mask, b, s_q, s_kv in _OVERRIDE_RUNS:
        g, declared = _dense_override_graph(d, mask)
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        for index in (i for i, p in enumerate(g.plans) if not is_python_engine(p.engine_id)):
            try:
                g.build_plan_at_index(index)
            except cudnn.cudnnGraphNotSupportedError:
                continue
            errors[(d, mask, b, s_q, s_kv, g.get_plan_name_at_index(index))] = _run_dense_override(g, declared, d, mask, b, s_q, s_kv, index, finite_tail=True)
    if not errors:
        pytest.skip(f"cuDNN {cudnn.backend_version()} builds no backend plan for the trigger graphs")
    wrong = {k: v for k, v in errors.items() if v > 0.05}
    if cudnn.backend_version() < recorded:
        assert wrong, f"cuDNN {cudnn.backend_version()} returns the right O on {errors}: lower DENSE_OVERRIDE_WRONG_O_FIXED_IN"
    else:
        assert not wrong, f"cuDNN {cudnn.backend_version()} at or above the recorded fix {recorded}: {wrong}"
