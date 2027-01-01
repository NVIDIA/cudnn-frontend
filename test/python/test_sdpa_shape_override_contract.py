# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute-time shape overrides on the unified SDPA forward engine.

A graph declares the largest extent it will ever be asked for
(``is_override_shape_enabled=True``); each ``execute`` then names the extent this
run actually uses through ``override_uids`` / ``override_shapes`` /
``override_strides``. The declaration is what the heuristic sees at build time,
so the plan is chosen for the declared class rather than for the run.

The measured override window and strict xfails are scoped to the SM89 Ada
compute capability (cc 8.9) with cuDNN 9.26.0 and the selected native plan --
the plan is pinned and asserted, so the window cannot silently move with the
heuristics. The window was measured on an L20 and reproduces on an L40S (same cc,
same backend, same plan); the gate deliberately does not name a board, so any
cc 8.9 part with that backend runs it. They are observations, not portable shape
guarantees. Other configurations still exercise the declared-shape smoke and
malformed override-triple checks. The oversized probe has physical storage for
every row it names, even though the graph declaration remains smaller.

The contract under test belongs to the native backend, and on parts where a
Python DSL engine also claims the graph the default selection picks that engine
(SM120 ranks ``sdpa_fwd_prefill_sm120`` ahead of ``eng8``), so every case pins a
backend plan explicitly and skips a part that has none. Without the pin the
portable cases would fail on those parts for a reason that has nothing to do
with overrides.

The reference is FP64 over the same FP16 inputs. A served run measures ~3e-4
(FP16 storage); a mis-served run is O(1) wrong, so the tolerance is not what
decides these tests.
"""

import math

import pytest
import torch

import cudnn
from cudnn._pygraph import pygraph
from cudnn.engines import is_python_engine
from cudnn.sdpa.fwd import backend_guard

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

pytestmark = [pytest.mark.L0, pytest.mark.skipif(cudnn.backend_version() < 92300, reason="override workspace queries need cuDNN >= 9.23")]

_MEASURED_PREFILL_PLAN = "eng8_k24=1_k27=0_k38=0_k40=3_k41=1"
_MEASURED_DECODE_PLAN = "eng8_k24=1_k27=0_k38=0_k40=2_k41=1"

B, H, D = 1, 4, 64
S_MAX = 256
DT = cudnn.data_type.HALF
_SCALE = 1.0 / math.sqrt(D)
_ATOL = 5e-3


def skip_if_backend_guards_dense_overrides():
    """Skip a test that pins a backend plan on a dense half-precision forward graph with shape overrides where
    ``backend_guard`` keeps the backend off such graphs (cc 8.x below the recorded fix)."""
    fixed_in = backend_guard.DENSE_OVERRIDE_WRONG_O_FIXED_IN
    if torch.cuda.get_device_capability() in backend_guard.DENSE_OVERRIDE_WRONG_O_DEVICES and (fixed_in is None or cudnn.backend_version() < fixed_in):
        pytest.skip(f"cuDNN {cudnn.backend_version()} is not consulted for dense shape-override graphs on this part (backend_guard)")


def _reference(q, k, v, causal):
    """FP64 reference over the *already quantized* inputs (no cuDNN, no helper)."""
    qf, kf, vf = q.double(), k.double(), v.double()
    scores = (qf @ kf.transpose(-1, -2)) * _SCALE
    if causal:
        n, m = scores.shape[-2], scores.shape[-1]
        scores = scores.masked_fill(torch.triu(torch.ones(n, m, dtype=torch.bool, device=scores.device), 1), float("-inf"))
    return (torch.softmax(scores, dim=-1) @ vf).float()


class OverrideCase:
    """One override-enabled graph with independently sized physical storage."""

    def __init__(self, *, s_max=S_MAX, s_kv_max=None, causal=False, stats=False, storage_rows=None, measured=True):
        if measured and (torch.cuda.get_device_capability() != (8, 9) or cudnn.backend_version() != 92600):
            pytest.skip("override window measured on cc 8.9 (SM89) with cuDNN 9.26.0")
        skip_if_backend_guards_dense_overrides()
        s_kv_max = s_max if s_kv_max is None else s_kv_max
        self.causal = causal
        self.stats = stats
        self.s_max = s_max
        self.s_kv_max = s_kv_max
        self.q_rows = s_max if storage_rows is None else storage_rows
        self.kv_rows = s_kv_max if storage_rows is None else storage_rows
        g = pygraph(
            io_data_type=DT,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            is_override_shape_enabled=True,
        )
        self.graph = g
        self.q = g.tensor(name="q", dim=[B, H, s_max, D], stride=[H * s_max * D, s_max * D, D, 1], data_type=DT)
        self.k = g.tensor(name="k", dim=[B, H, s_kv_max, D], stride=[H * s_kv_max * D, s_kv_max * D, D, 1], data_type=DT)
        self.v = g.tensor(name="v", dim=[B, H, s_kv_max, D], stride=[H * s_kv_max * D, s_kv_max * D, D, 1], data_type=DT)
        if stats:
            self.o, self.st = g.sdpa(self.q, self.k, self.v, use_causal_mask=causal, attn_scale=_SCALE, generate_stats=True)
            self.st.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        else:
            self.o, self.st = g.sdpa(self.q, self.k, self.v, generate_stats=False, use_causal_mask=causal, attn_scale=_SCALE)
        self.o.set_output(True).set_data_type(DT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        backend = [index for index, plan in enumerate(g.plans) if not is_python_engine(plan.engine_id)]
        if not backend:
            pytest.skip("no native backend plan claims the override graph on this part")
        g.select_plan(backend[0])
        try:
            g.check_support()
        except cudnn.cudnnGraphNotSupportedError as error:
            pytest.skip(f"native plan does not support this graph: {error}")
        g.build_plans()
        self.backend_evidence()
        if measured:
            name = g.get_plan_name_at_index(g._plan_index)
            expected = _MEASURED_DECODE_PLAN if s_max == 1 else _MEASURED_PREFILL_PLAN
            if name != expected:
                pytest.skip(f"override window not measured for selected plan {name}")
        self.workspace = torch.empty(max(int(g.get_workspace_size()), 1), dtype=torch.uint8, device="cuda")
        self.bufs = self.new_buffers()

    def new_buffers(self):
        """Storage covers the declaration and, for the invalid-geometry probe, the override."""
        return (
            torch.randn(B, H, self.q_rows, D, dtype=torch.float16, device="cuda"),
            torch.randn(B, H, self.kv_rows, D, dtype=torch.float16, device="cuda"),
            torch.randn(B, H, self.kv_rows, D, dtype=torch.float16, device="cuda"),
            torch.full((B, H, self.q_rows, D), float("nan"), dtype=torch.float16, device="cuda"),
            torch.full((B, H, self.q_rows), float("nan"), dtype=torch.float32, device="cuda"),
        )

    def execute(self, s_q, s_kv, *, bufs=None, override=True):
        qt, kt, vt, ot, stt = self.bufs if bufs is None else bufs
        data = {self.q: qt, self.k: kt, self.v: vt, self.o: ot}
        kwargs = {}
        if override:
            q_geom, kv_geom = [B, H, s_q, D], [B, H, s_kv, D]
            q_stride = list(qt.stride())
            kv_stride = list(kt.stride())
            uids = [self.q.get_uid(), self.k.get_uid(), self.v.get_uid(), self.o.get_uid()]
            shapes = [q_geom, kv_geom, kv_geom, q_geom]
            strides = [q_stride, kv_stride, kv_stride, q_stride]
            if self.stats:
                data[self.st] = stt
                uids.append(self.st.get_uid())
                shapes.append([B, H, s_q])
                strides.append(list(stt.stride()))
            kwargs = dict(override_uids=uids, override_shapes=shapes, override_strides=strides)
        self.workspace = torch.empty(self.graph.get_workspace_size(**kwargs), dtype=torch.uint8, device="cuda")
        self.graph.execute(data, self.workspace, **kwargs)
        torch.cuda.synchronize()
        return ot[:, :, :s_q].float(), (stt[:, :, :s_q].double() if self.stats else None)

    def assert_served(self, s_q, s_kv, *, got=None, bufs=None):
        qt, kt, vt = (self.bufs if bufs is None else bufs)[:3]
        o_actual, st_actual = self.execute_result if got is None else got
        ref = _reference(qt[:, :, :s_q], kt[:, :, :s_kv], vt[:, :, :s_kv], self.causal)
        torch.testing.assert_close(o_actual, ref, atol=_ATOL, rtol=1e-2)
        if self.stats:
            assert torch.isfinite(st_actual).all(), "Stats carries a non-finite value on a served override"
            ref_lse = torch.logsumexp((qt[:, :, :s_q].double() @ kt[:, :, :s_kv].double().transpose(-1, -2)) * _SCALE, dim=-1)
            torch.testing.assert_close(st_actual, ref_lse, atol=1e-3, rtol=1e-3)

    def backend_evidence(self):
        assert self.graph.selected_engine is None
        assert self.graph._lowered_graph is not None
        assert self.graph._cpp_plans_created and self.graph._is_built


@pytest.mark.parametrize(
    "error, expected",
    [(cudnn.cudnnGraphNotSupportedError, pytest.skip.Exception), (RuntimeError, RuntimeError)],
    ids=["unsupported-plan-skips", "other-errors-propagate"],
)
def test_native_plan_support_failure(monkeypatch, error, expected):
    def reject_support(graph):
        raise error("native support probe")

    skip_if_backend_guards_dense_overrides()
    monkeypatch.setattr(pygraph, "check_support", reject_support)
    with pytest.raises(expected, match="native support probe"):
        OverrideCase(measured=False)


@pytest.fixture
def case():
    return OverrideCase(measured=False)


# ---------------------------------------------------------------------------
# The legal window
# ---------------------------------------------------------------------------


def test_declared_shape_runs_without_any_override(case):
    """Smoke: the declared graph is correct before an override is involved."""
    got = case.execute(S_MAX, S_MAX, override=False)
    case.backend_evidence()
    ref = _reference(case.bufs[0], case.bufs[1], case.bufs[2], case.causal)
    torch.testing.assert_close(got[0], ref, atol=_ATOL, rtol=1e-2)


@pytest.mark.parametrize("s_actual", [64, 128, 192, 256], ids=lambda s: f"s{s}")
def test_non_causal_override_on_the_tile_grid_is_served(s_actual):
    """Non-causal overrides are served at multiples of the plan's Q tile."""
    case = OverrideCase()
    got = case.execute(s_actual, s_actual)
    case.backend_evidence()
    case.assert_served(s_actual, s_actual, got=got)


@pytest.mark.parametrize("s_actual", [2, 33, 64, 96, 128], ids=lambda s: f"s{s}")
def test_causal_override_serves_measured_lengths(s_actual):
    """The causal class does not need tile alignment: 33 and 96 are served here."""
    case = OverrideCase(causal=True)
    got = case.execute(s_actual, s_actual)
    case.backend_evidence()
    case.assert_served(s_actual, s_actual, got=got)


def test_stats_geometry_follows_the_override():
    """With generate_stats the Stats/LSE geometry is overridden together with O."""
    case = OverrideCase(stats=True)
    got = case.execute(64, 64)
    case.backend_evidence()
    case.assert_served(64, 64, got=got)


def test_decode_graph_overrides_its_kv_extent():
    """A decode-shaped graph (s_q = 1) serves an override of its KV extent."""
    case = OverrideCase(s_max=1, s_kv_max=S_MAX)
    got = case.execute(1, 64)
    case.backend_evidence()
    case.assert_served(1, 64, got=got)


def test_two_extents_on_one_plan_and_a_rebind_to_fresh_buffers():
    """Shape A, then B on the same plan, then a second buffer set.

    The second run must answer for its own buffers and leave the first buffers'
    results untouched: neither the pointer set nor the geometry of the first run
    may be remembered.
    """
    case = OverrideCase()
    first = case.execute(64, 64)
    case.assert_served(64, 64, got=first)

    # The second extent is larger, so it legitimately rewrites the first rows;
    # what must NOT happen is the second run answering from the first run's
    # baked-in geometry, which _assert_served checks above.
    second = case.execute(128, 128)
    case.assert_served(128, 128, got=second)
    keep = case.bufs[3].clone()

    # A third run on FRESH buffers must leave this buffer set exactly as it was.
    fresh = case.new_buffers()
    third = case.execute(64, 64, bufs=fresh)
    case.assert_served(64, 64, got=third, bufs=fresh)
    torch.testing.assert_close(case.bufs[3][:, :, :128], keep[:, :, :128], atol=0, rtol=0)
    assert torch.isnan(case.bufs[3][:, :, 128:]).all(), "the fresh-buffer run wrote into this buffer set"
    case.backend_evidence()


def test_the_declared_class_decides_the_plan_not_the_run(capsys):
    """Observation: two declarations run the same actual shape on their own plans.

    No speed assertion. The point is that the plan is chosen at build time from
    the declaration and the run does not reselect one, which is why bucketing is
    the caller's policy rather than something the override does.
    """
    observations = []
    for declared in (64, S_MAX):
        case = OverrideCase(s_max=declared, s_kv_max=declared)
        selected_index = case.graph._plan_index
        selected_name = case.graph.get_plan_name_at_index(selected_index)
        got = case.execute(64, 64, override=declared != 64)
        assert case.graph._plan_index == selected_index
        assert case.graph.get_plan_name_at_index(selected_index) == selected_name
        case.assert_served(64, 64, got=got)
        names = [case.graph.get_plan_name_at_index(i) for i in range(case.graph.get_execution_plan_count())]
        observations.append((declared, names))
    with capsys.disabled():
        print(f"\nplans per declared extent: {observations}")
    assert all(names for _, names in observations), observations
    # The declaration is what the heuristic sees, and the plans exist before any
    # override does, which is why a run cannot reselect one. On this device the
    # list happens to be identical for 64 and 256 rows; the 128/256 engine flip
    # in the issue is an SM100/SM107 observation and is not generalized here.


# ---------------------------------------------------------------------------
# Boundaries the tree does not reject
# ---------------------------------------------------------------------------


def test_prefill_to_decode_is_rejected_by_the_backend():
    """A declared prefill graph cannot cross the s_q == 1 boundary.

    The engine classes differ, and the backend answers with
    ``CUDNN_STATUS_NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE`` instead of serving a
    wrong answer. The assertion is on the status code, so a stride, buffer or
    layout failure does not pass this test.
    """
    case = OverrideCase()
    with pytest.raises(Exception) as excinfo:
        case.execute(1, 1)
    assert "NOT_SUPPORTED_INVALID_DYNAMIC_SHAPE" in str(excinfo.value), str(excinfo.value)


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="L20/cuDNN 9.26 eng8 accepts an override beyond the declaration")
def test_override_beyond_the_declared_extent_is_rejected():
    case = OverrideCase(storage_rows=320)
    with pytest.raises(Exception):
        case.execute(320, 320)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="non-causal s_kv override off the plan's KV tile attends the tile's padding rows, silently wrong "
    "(measured with s_q == s_kv: s=96 max|dO| 8.1e-01, s=160 4.9e-01) while the same shape declared outright is correct (#1567)",
)
def test_non_causal_override_off_the_tile_grid_is_served():
    # s_q stays on the grid so only the KV override can fail this case.
    case = OverrideCase()
    got = case.execute(64, 96)
    case.assert_served(64, 96, got=got)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="override_strides are accepted but not used: the kernel reads and writes with the declared BHSD strides, "
    "so BSHD buffers at the declared shape are silently wrong (measured max|dO| 8.1e-01) (#1570)",
)
def test_override_strides_for_another_layout_are_honored():
    case = OverrideCase()
    q, k, v = (torch.randn(B, S_MAX, H, D, dtype=torch.float16, device="cuda").permute(0, 2, 1, 3) for _ in range(3))
    o = torch.full((B, S_MAX, H, D), float("nan"), dtype=torch.float16, device="cuda").permute(0, 2, 1, 3)
    bufs = (q, k, v, o, case.bufs[4])
    got = case.execute(S_MAX, S_MAX, bufs=bufs)
    case.assert_served(S_MAX, S_MAX, got=got, bufs=bufs)


def test_override_triple_must_name_the_same_tensors():
    """A short or mismatched override triple is refused before anything runs."""
    case = OverrideCase(measured=False)
    geom = [B, H, 64, D]
    stride = [H * S_MAX * D, S_MAX * D, D, 1]
    qt, kt, vt, ot, _ = case.bufs
    with pytest.raises(Exception) as excinfo:
        case.graph.execute(
            {case.q: qt, case.k: kt, case.v: vt, case.o: ot},
            case.workspace,
            override_uids=[case.q.get_uid()],
            override_shapes=[geom, geom],
            override_strides=[stride, stride],
        )
    # The frontend's own length check does not run on this path (overrides go
    # straight to the backend uid-map overload), so the caller sees the backend
    # finalize error: same contract, backend-level wording.
    message = str(excinfo.value)
    assert "override_uids_count" in message or "same size" in message, message
    assert "BAD_PARAM" in message or "same size" in message, message


# ---------------------------------------------------------------------------
# StreamK decode (#3224)
# ---------------------------------------------------------------------------


def _is_streamk_decode(name):
    """The unified (eng8) or composite (eng1) streamK decode config. cuDNN 9.23+ names it STREAM_K 1 (k38=1); 9.21 and
    9.22 name it KERNEL_CFG 35 (k24=35)."""
    knobs = name.split("_")[1:]
    return name.startswith(("eng8_", "eng1_")) and ("k38=1" in knobs or "k24=35" in knobs)


# The default implementation lowers to the unified engine; the composite one has the same streamK decode config.
_IMPLEMENTATIONS = pytest.mark.parametrize("implementation", [None, cudnn.attention_implementation.COMPOSITE], ids=["default", "composite"])


@_IMPLEMENTATIONS
@pytest.mark.parametrize("causal_bottom_right", [False, True], ids=["unmasked", "causal_bottom_right"])
def test_streamk_decode_config_is_declined_under_overrides(causal_bottom_right, implementation):
    """The streamK decode config splits KV by the declared s_kv and ignores an execute-time override (#3224: max abs
    error ~0.5 on every cuDNN from 9.21 to 9.30). It must not build; every config that builds serves the override.
    A bottom-right causal band masks nothing on one query row and the expansion drops it (band_masks_nothing), so that
    graph reaches the backend unmasked as well."""
    skip_if_backend_guards_dense_overrides()
    b, h_q, h_kv, d, s_kv_max, s_kv = 2, 8, 2, 128, 4096, 1024
    dt = cudnn.data_type.BFLOAT16
    g = pygraph(
        io_data_type=dt,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=True,
    )
    kv_dim, kv_stride = [b, h_kv, s_kv_max, d], [h_kv * s_kv_max * d, s_kv_max * d, d, 1]
    q_t = g.tensor(name="q", dim=[b, h_q, 1, d], stride=[h_q * d, d, d, 1], data_type=dt)
    k_t = g.tensor(name="k", dim=kv_dim, stride=kv_stride, data_type=dt)
    v_t = g.tensor(name="v", dim=kv_dim, stride=kv_stride, data_type=dt)
    impl = {} if implementation is None else {"implementation": implementation}
    o_t, _ = g.sdpa(q_t, k_t, v_t, generate_stats=False, attn_scale=1.0 / math.sqrt(d), use_causal_mask_bottom_right=causal_bottom_right, **impl)
    o_t.set_output(True).set_data_type(dt)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])

    q = torch.randn(b, h_q, 1, d, dtype=torch.bfloat16, device="cuda")
    k, v = (torch.randn(*kv_dim, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    kr, vr = (x[:, :, :s_kv].repeat_interleave(h_q // h_kv, dim=1).double() for x in (k, v))
    ref = (torch.softmax(q.double() @ kr.transpose(-1, -2) / math.sqrt(d), dim=-1) @ vr).float()
    geom = [b, h_kv, s_kv, d]
    override = dict(override_uids=[k_t.get_uid(), v_t.get_uid()], override_shapes=[geom, geom], override_strides=[kv_stride] * 2)

    served, declined = {}, []
    for index, plan in enumerate(g.plans):
        if is_python_engine(plan.engine_id):
            continue
        name = g.get_plan_name_at_index(index)
        try:
            g.build_plan_at_index(index)
        except Exception:
            declined.append(name)
            continue
        o = torch.full((b, h_q, 1, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        ws = torch.empty(max(int(g.get_workspace_size_plan_at_index(index, **override)), 1), dtype=torch.uint8, device="cuda")
        g.execute_plan_at_index({q_t: q, k_t: k, v_t: v, o_t: o}, ws, index, **override)
        torch.cuda.synchronize()
        served[name] = (o.float() - ref).abs().max().item()
    assert served, f"no native plan served the override decode graph (declined: {declined})"
    assert not [n for n in served if _is_streamk_decode(n)], served
    bad = {n: err for n, err in served.items() if not err <= 1e-2}
    assert not bad, f"wrong output under an s_kv override: {bad}"


def _streamk_decode_plan_without_the_flag(implementation):
    """Build the streamK decode config on a graph that omits is_override_shape_enabled, so nothing declines it."""
    b, h_q, h_kv, d, s_kv_max, s_kv = 2, 8, 2, 128, 4096, 1024
    dt = cudnn.data_type.BFLOAT16
    g = pygraph(io_data_type=dt, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    kv_dim, kv_stride = [b, h_kv, s_kv_max, d], [h_kv * s_kv_max * d, s_kv_max * d, d, 1]
    q_t = g.tensor(name="q", dim=[b, h_q, 1, d], stride=[h_q * d, d, d, 1], data_type=dt)
    k_t = g.tensor(name="k", dim=kv_dim, stride=kv_stride, data_type=dt)
    v_t = g.tensor(name="v", dim=kv_dim, stride=kv_stride, data_type=dt)
    impl = {} if implementation is None else {"implementation": implementation}
    o_t, _ = g.sdpa(q_t, k_t, v_t, generate_stats=False, attn_scale=1.0 / math.sqrt(d), **impl)
    o_t.set_output(True).set_data_type(dt)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    streamk = [i for i in range(g.get_execution_plan_count()) if _is_streamk_decode(g.get_plan_name_at_index(i))]
    if not streamk:
        pytest.skip("the heuristics offer no streamK decode config here")
    g.build_plan_at_index(streamk[0])

    q = torch.randn(b, h_q, 1, d, dtype=torch.bfloat16, device="cuda")
    k, v = (torch.randn(*kv_dim, dtype=torch.bfloat16, device="cuda") for _ in range(2))

    def reference(n):
        kr, vr = (x[:, :, :n].repeat_interleave(h_q // h_kv, dim=1).double() for x in (k, v))
        return (torch.softmax(q.double() @ kr.transpose(-1, -2) / math.sqrt(d), dim=-1) @ vr).float()

    geom = [b, h_kv, s_kv, d]
    override = dict(override_uids=[k_t.get_uid(), v_t.get_uid()], override_shapes=[geom, geom], override_strides=[kv_stride] * 2)
    o = torch.full((b, h_q, 1, d), float("nan"), dtype=torch.bfloat16, device="cuda")
    pack = {q_t.get_uid(): q, k_t.get_uid(): k, v_t.get_uid(): v, o_t.get_uid(): o}
    return g, streamk[0], pack, o, override, reference(s_kv_max)


def _assert_declared_runs_and_override_is_refused(run, o, override, ref_declared):
    # The inputs and the NaN fill were enqueued on Torch's stream; the handle may run on another one.
    torch.cuda.synchronize()
    run({})
    torch.cuda.synchronize()
    assert (o.float() - ref_declared).abs().max().item() <= 1e-2
    with pytest.raises(Exception, match="#3224"):
        run(override)


@_IMPLEMENTATIONS
def test_streamk_decode_plan_refuses_overrides_without_the_flag(implementation):
    """A graph that omits is_override_shape_enabled still accepts overrides at execute, so the build-time decline
    does not see it (H100, cuDNN 9.28.1: max abs error 0.44 at s_kv 1024 of 4096)."""
    g, index, pack, o, override, ref = _streamk_decode_plan_without_the_flag(implementation)
    ws = torch.empty(max(int(g.get_workspace_size_plan_at_index(index)), 1 << 24), dtype=torch.uint8, device="cuda")
    _assert_declared_runs_and_override_is_refused(lambda kw: g.execute_plan_at_index(pack, ws, index, **kw), o, override, ref)


@_IMPLEMENTATIONS
def test_restored_streamk_decode_plan_refuses_overrides(cudnn_handle, implementation):
    """A restored plan skips candidate selection; execute refuses an override on it. The backend bytes are the same
    as a plan saved before #3224 (H100, cuDNN 9.28.1: such a plan restored here served s_kv 1024 with error 0.16)."""
    g, index, pack, o, override, ref = _streamk_decode_plan_without_the_flag(implementation)
    restored = pygraph(is_override_shape_enabled=True)
    restored.deserialize(cudnn_handle, g.serialize())
    ws = torch.empty(max(int(restored.get_workspace_size()), 1 << 24), dtype=torch.uint8, device="cuda")
    _assert_declared_runs_and_override_is_refused(lambda kw: restored.execute(pack, ws, handle=cudnn_handle, **kw), o, override, ref)
