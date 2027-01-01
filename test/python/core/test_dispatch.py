# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the unified dispatch: ranking + the BaseEngine contract.

These run without a GPU: they exercise pygraph -> heuristics -> ONE ranked plan
list -> engine-id dispatch, using throwaway engines defined in this file. This
is the CI-safe proof that the unification contract works end to end.

The stand-in engines here do NO arithmetic. What a dispatch test can prove is
that the walk reached the engine, handed it the graph and the caller's buffers,
and let it write the output; checking the result against ``torch.matmul``
proves torch, not dispatch, and puts a torch reference implementation of matmul
inside a dispatch test.

There is ONE plan list: the python engines that claim the graph (injected here
through the same ``engines/manifest.py`` production uses) and the backend's own
ranked entries, ordered by ``engines.heuristics.rank``. Which of those
participate depends on the machine, so every assertion below addresses a plan
by NAME or engine id and pins it with ``select_plan()`` — never by a hard-coded
absolute index.
"""

import pytest

torch = pytest.importorskip("torch")

from cudnn._pygraph import pygraph
from cudnn.engines import BaseEngine, is_backend_engine, is_python_engine
from cudnn.engines.engine_ids import FAMILY_BLOCK, PYTHON_ENGINE_ID_BASE
from cudnn.engines.base import resolve_node_buffers
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID
from cudnn.graph_types import NodeType

pytestmark = pytest.mark.L0

# A family block no shipped family uses, for the fakes below. Test engines are
# offered the same way real ones are -- through the manifest -- because that is
# now the only way a python engine exists.
_FAKE = PYTHON_ENGINE_ID_BASE + 9_000


# ---------------------------------------------------------------------------
# The stand-in engine: claims a matmul (+ a few pointwise) graph and records
# what dispatch handed it. No arithmetic -- see the module docstring.
# ---------------------------------------------------------------------------
MARK = 42.0  # a value nothing but StubEngine writes


class StubEngine(BaseEngine):
    """Accepts MATMUL plus a few POINTWISE modes, wherever the buffers live.

    ``execute`` marks every output buffer it was given and records the ports it
    resolved, so a test can assert that the walk reached this engine and that
    ``resolve_node_buffers`` handed it the caller's storage — the two things
    dispatch is responsible for. No GPU, no JIT.
    """

    name = "stub"
    engine_id = _FAKE + 0

    _POINTWISE = frozenset(("relu", "add", "bias", "mul"))

    def __init__(self):
        self.seen = []  # one (node name, {port: buffer or None}) per node executed

    def check_support(self, graph):
        for node in graph.nodes:
            if node.node_type == NodeType.MATMUL:
                continue
            if node.node_type == NodeType.POINTWISE and node.params.get("mode") in self._POINTWISE:
                if all(k == "mode" for k in node.params):
                    continue  # scalar attributes (clips, slopes) not modelled
            raise NotImplementedError(f"stub: unsupported node {node.node_type.name}")

    def execute(self, graph, uid_to_data, ctx=None):
        buffers = resolve_node_buffers(graph, uid_to_data)
        for node in graph.nodes:
            nb = buffers[node]
            self.seen.append((node.name, {port: nb.inputs.get(port) for port in node.inputs}))
            for port in node.outputs:
                dst = nb.outputs.get(port)
                if dst is not None:  # a virtual intermediate has no storage
                    dst.fill_(MARK)


def _marked(t):
    """Whether ``t`` holds what StubEngine.execute writes, and only that."""
    return bool(torch.equal(t, torch.full_like(t, MARK)))


def _plan_names(g):
    return [g.get_plan_name_at_index(i) for i in range(len(g.plans))]


def _python_indices(g):
    return [i for i, p in enumerate(g.plans) if is_python_engine(p.engine_id)]


def _index_of(g, name):
    """Index of the ranked entry named ``name`` (``name[knobs]`` also matches)."""
    for i, n in enumerate(_plan_names(g)):
        if n == name or n.startswith(f"{name}["):
            return i
    raise AssertionError(f"no plan named {name!r} in {_plan_names(g)}")


def _pin(g, name):
    """Plan (if needed) and pin the entry named ``name``.

    The ranked list also carries the backend's own plans wherever cuDNN accepts
    the graph, and those rank first today — a CPU test must say which entry it
    means instead of relying on position.
    """
    if not g._planning_done:
        g.create_execution_plans()
    g.select_plan(_index_of(g, name))
    return g


@pytest.mark.cpu_only_test
def test_the_ranked_list_carries_claiming_engines_and_the_backend(monkeypatch):
    """The ranked list carries the python engines that CLAIM the graph, merged
    with the backend's own entries; a declining engine is absent."""

    class Declines(BaseEngine):
        name = "declines"
        engine_id = _FAKE + 50

        def check_support(self, graph):
            raise NotImplementedError("nope")

        def execute(self, graph, tensor_data, ctx=None):
            raise AssertionError("should not run")

    class Accepts(BaseEngine):
        name = "accepts"
        engine_id = _FAKE + 10

        def execute(self, graph, tensor_data, ctx=None):
            pass

    g = pygraph()
    a = g.tensor(dim=[4, 8], name="A")
    b = g.tensor(dim=[8, 4], name="B")
    g.matmul(a, b, name="mm")
    _offer(monkeypatch, Accepts(), Declines())

    from cudnn.engines import heuristics

    plans = heuristics.rank(g, g._candidate_engines(), g.backend_plan_entries())
    ids = [p.engine_id for p in plans]
    assert _FAKE + 10 in ids  # the supporting python engine
    assert _FAKE + 50 not in ids  # the declining one never joins
    # one flat id space: every entry is either a python or a backend engine, and
    # today's placeholder ranking puts the backend's entries first.
    assert all(is_python_engine(i) or is_backend_engine(i) for i in ids)
    assert ids[-1] == _FAKE + 10


def test_a_pinned_python_plan_runs_and_writes_the_callers_buffer(monkeypatch):
    """The end of the walk: pin -> build -> execute reaches the python engine,
    which writes the tensor the caller passed in the variant pack."""
    g = pygraph()
    eng = StubEngine()
    _offer(monkeypatch, eng)

    C = g.matmul(torch.randn(2, 3, 4), torch.randn(2, 4, 5), name="mm")
    c = torch.zeros(2, 3, 5)

    _pin(g, "stub")
    g.execute({C: c})

    assert g.selected_engine is not None
    assert g.selected_engine.name == "stub"
    assert _marked(c)


@pytest.mark.parametrize("override_field", ["override_uids", "override_shapes", "override_strides", "complete"])
def test_uid_map_plan_rejects_runtime_overrides_before_execute(monkeypatch, override_field):
    """A legacy executor cannot receive geometry overrides; never silently drop them."""
    g = pygraph(is_override_shape_enabled=True)
    eng = StubEngine()
    _offer(monkeypatch, eng)
    out = g.matmul(torch.ones(2, 2), torch.ones(2, 2))
    _pin(g, "stub")
    g.build_plans()
    result = torch.full((2, 2), -1.0)
    overrides = {"override_uids": [out.get_uid()], "override_shapes": [[1, 2]], "override_strides": [[2, 1]]}
    with pytest.raises(ValueError, match="does not support execute-time shape or stride overrides"):
        g.execute({out: result}, **(overrides if override_field == "complete" else {override_field: overrides[override_field]}))
    assert not eng.seen
    assert torch.equal(result, torch.full_like(result, -1.0))
    g.execute({out: result})
    assert _marked(result)


def test_python_plan_without_context_rejects_one(monkeypatch):
    """A context passed to a plan that reports none raises instead of being dropped."""
    g = pygraph()
    eng = StubEngine()
    _offer(monkeypatch, eng)
    C = g.matmul(torch.randn(2, 3, 4), torch.randn(2, 4, 5), name="mm")
    c = torch.zeros(2, 3, 5)
    _pin(g, "stub")
    g.build_plans()
    assert g.get_context_size() == 0
    with pytest.raises(ValueError, match="context"):
        g.execute({C: c}, context=torch.empty(16, dtype=torch.uint8))
    assert not eng.seen
    g.execute({C: c})
    assert _marked(c)


def test_variant_pack_plan_receives_runtime_overrides(monkeypatch):
    """The legacy guard must preserve the normalized-plan execution contract."""
    from unittest.mock import Mock

    from cudnn.engines import CompiledPlan

    seen = []

    class Plan(CompiledPlan):
        takes_variant_pack = True

        def execute(self, graph, pack, ctx):
            seen.append(pack)

    g = pygraph(is_override_shape_enabled=True)
    eng = StubEngine()
    monkeypatch.setattr(eng, "build_plan", lambda graph, plan, ctx=None: Plan())
    _offer(monkeypatch, eng)
    out = g.matmul(torch.ones(2, 2), torch.ones(2, 2))
    _pin(g, "stub")
    g.build_plans()
    normalized = object()
    normalize = Mock(return_value=normalized)
    monkeypatch.setattr(g, "_normalize", normalize)
    result = torch.empty(2, 2)
    uids, shapes, strides = [out.get_uid()], [[1, 2]], [[2, 1]]
    g.execute({out: result}, override_uids=uids, override_shapes=shapes, override_strides=strides)
    assert normalize.call_args.args[2:] == (uids, shapes, strides)
    assert seen == [normalized]


def test_every_node_reaches_the_engine_with_its_buffers_resolved(monkeypatch):
    """A fused matmul + bias + relu graph arrives WHOLE: every node in build
    order, each input port resolved to the caller's storage, and the virtual
    intermediates left without any — that last one is the distinction an engine
    needs to allocate its own scratch."""
    g = pygraph()
    eng = StubEngine()
    _offer(monkeypatch, eng)

    a, b, bias = torch.randn(3, 4), torch.randn(4, 5), torch.randn(3, 5)
    mm = g.matmul(a, b, name="mm")
    biased = g.add(mm, g._ensure_tensor(bias, name="bias"), name="bias_add")
    out = g.relu(biased, name="act")
    c = torch.zeros(3, 5)

    _pin(g, "stub")
    g.execute({out: c})

    assert [name for name, _ in eng.seen] == ["mm", "bias_add", "act"]
    ports = dict(eng.seen)
    # detached views of the caller's tensors, so compare storage, not identity
    assert ports["mm"]["A"].data_ptr() == a.data_ptr()
    assert ports["mm"]["B"].data_ptr() == b.data_ptr()
    assert ports["bias_add"]["IN_1"].data_ptr() == bias.data_ptr()
    assert ports["bias_add"]["IN_0"] is None, "the matmul output is virtual — no storage of its own"
    assert _marked(c)


def test_select_plan_survives_build_and_execute(monkeypatch):
    """Regression (review item 2): select_plan(i) must not be reset by the
    implicit build() inside execute()."""

    class EngA(BaseEngine):
        name = "a"
        engine_id = _FAKE + 10
        ran = 0

        def execute(self, graph, tensor_data, ctx=None):
            type(self).ran += 1

    class EngB(BaseEngine):
        name = "b"
        engine_id = _FAKE + 11
        ran = 0

        def execute(self, graph, tensor_data, ctx=None):
            type(self).ran += 1

    g = pygraph()
    _offer(monkeypatch, EngA(), EngB())
    a = torch.randn(2, 2)
    C = g.matmul(a, torch.randn(2, 2))
    g.create_execution_plans()
    ia, ib = _index_of(g, "a"), _index_of(g, "b")
    assert ia < ib  # candidate order is preserved inside the python block
    g.select_plan(ia)
    assert g.selected_engine.name == "a"
    g.select_plan(ib)  # pin engine B
    assert g.selected_engine.name == "b"
    g.execute({C: torch.empty(2, 2)})  # implicit build() must preserve the pin
    assert EngB.ran == 1 and EngA.ran == 0


class _RejectingLowering:
    """A lowered C++ graph whose backend validate() rejects; every call is recorded."""

    def __init__(self, calls):
        self.calls = calls

    def validate(self):
        self.calls.append("validate")
        raise RuntimeError("backend rejected the descriptor")

    def build_operation_graph(self):
        self.calls.append("build_operation_graph")

    def key(self, *args, **kwargs):
        self.calls.append("key")
        return 0

    def serialize(self, *args, **kwargs):
        self.calls.append("serialize")
        return b""


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("call", ["key", "serialize"])
def test_a_rejected_lowering_is_not_reused(monkeypatch, call):
    """A python-native validator accepted the graph, so the backend's rejection
    surfaces at the first on-demand lowering; the next call lowers again and
    raises again instead of reading the rejected descriptor."""
    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3, 4), torch.randn(2, 4, 5), name="mm")
    calls = []
    monkeypatch.setattr(g, "_python_native_validator", lambda: lambda graph: True)
    monkeypatch.setattr(g, "_lower_to_cpp", lambda: _RejectingLowering(calls))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="rejected"):
            getattr(g, call)()
        assert g._lowered_graph is None
    assert calls == ["validate", "validate"]


def test_unexpected_engine_exception_propagates(monkeypatch):
    """Regression (review item 6): only NotImplementedError /
    cudnnGraphNotSupportedError decline; other exceptions are engine bugs."""

    class Buggy(BaseEngine):
        name = "buggy"
        engine_id = _FAKE + 30

        def check_support(self, graph):
            raise RuntimeError("driver exploded")

        def execute(self, graph, tensor_data, ctx=None):
            pass

    g = pygraph()
    a = g.tensor(dim=[2, 2], name="A")
    g.matmul(a, g.tensor(dim=[2, 2], name="B"))
    _offer(monkeypatch, Buggy())
    with pytest.raises(RuntimeError, match="driver exploded"):
        g.create_execution_plans()


@pytest.mark.cpu_only_test
def test_no_python_engine_plan_list_is_backend_only():
    """With no python engine claiming it, every ranked entry is a backend one
    and the selected plan reports no python engine."""
    g = pygraph()
    a = g.tensor(dim=[4, 8], name="A")
    b = g.tensor(dim=[8, 4], name="B")
    g.matmul(a, b, name="mm")

    from cudnn.engines import heuristics

    plans = heuristics.rank(g, [], g.backend_plan_entries())
    assert all(is_backend_engine(p.engine_id) for p in plans)
    g._plans = plans
    assert g.selected_engine is None  # backend path


def test_compiled_plan_lifecycle_knobs_and_reuse(monkeypatch):
    """Review item 1 acceptance: several knob candidates for one engine; the
    selected plan's knobs reach build_plan; compilation runs once per plan and
    the artifact is reused; caller workspace + stream context reach execute."""
    from cudnn.engines import CompiledPlan, PlanConfig

    compiled_log = []

    class TunablePlan(CompiledPlan):
        def __init__(self, knobs):
            self.knobs = knobs
            self.executed = []

        def get_workspace_size(self):
            return 4096

        def execute(self, graph, tensor_data, ctx):
            self.executed.append((self.knobs, ctx.workspace))

    class Tunable(BaseEngine):
        name = "tunable"
        engine_id = _FAKE + 40

        def build_plan(self, graph, plan, ctx=None):
            compiled_log.append(plan.knobs)
            return TunablePlan(plan.knobs)

    tunable = Tunable()
    _ranking(
        monkeypatch,
        lambda graph, engines, backend_plans, modes=None: [PlanConfig(tunable.engine_id, {"tile": 128}), PlanConfig(tunable.engine_id, {"tile": 256})],
    )

    g = pygraph()
    _offer(monkeypatch, tunable)
    C = g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    g.create_execution_plans()
    tuned = _python_indices(g)
    assert [g.plans[i].knobs for i in tuned] == [{"tile": 128}, {"tile": 256}]

    ws = torch.empty(4096, dtype=torch.uint8)
    out = torch.empty(2, 2)
    g.select_plan(tuned[1])  # the tile=256 plan
    g.build_plans()
    assert compiled_log == [{"tile": 256}]  # compiled once, correct knobs
    assert g.get_workspace_size() == 4096  # plan-specific workspace
    g.execute({C: out}, workspace=ws)
    g.execute({C: out}, workspace=ws)
    assert compiled_log == [{"tile": 256}]  # reused, no recompilation
    plan = g._compiled_plans[g._plan_index]
    assert plan.executed[0] == ({"tile": 256}, ws)  # knobs + caller workspace observed

    # same engine instance on a second graph: no state collision
    g2 = pygraph()
    _offer(monkeypatch, tunable)
    C2 = g2.matmul(torch.randn(2, 2), torch.randn(2, 2))
    g2.create_execution_plans()
    g2.select_plan(_python_indices(g2)[0])
    g2.execute({C2: torch.empty(2, 2)})
    assert compiled_log == [{"tile": 256}, {"tile": 128}]  # g2 compiled its own plan


def test_indexed_execution_keeps_each_callers_plan(monkeypatch):
    """Overlapping indexed calls must not borrow or change shared selection."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from cudnn.engines import CompiledPlan, PlanConfig

    executed = []

    class Plan(CompiledPlan):
        def __init__(self, tag):
            self.tag = tag

        def execute(self, graph, tensor_data, ctx):
            executed.append((ctx.workspace, self.tag))

    class Engine(BaseEngine):
        name = "indexed_recording"
        engine_id = _FAKE + 40

        def build_plan(self, graph, config, ctx=None):
            return Plan(config.knobs["tile"])

    engine = Engine()
    _offer(monkeypatch, engine)
    _ranking(monkeypatch, lambda *args: [PlanConfig(engine.engine_id, {"tile": tile}) for tile in (128, 256, 512)])
    graph = pygraph()
    output = graph.matmul(torch.randn(2, 2), torch.randn(2, 2))
    graph.create_execution_plans()
    indices = _python_indices(graph)
    for index in indices:
        graph.build_plan_at_index(index)
    retained = (graph._plan_index, graph._plan_pinned, graph._is_built)

    first_entered, second_entered, first_finished = (threading.Event() for _ in range(3))
    local = threading.local()

    def stream(handle, device=None):
        if local.first:
            first_entered.set()
            assert second_entered.wait(10)
        else:
            second_entered.set()
            assert first_finished.wait(10)
        return None

    monkeypatch.setattr(graph, "_resolve_stream", stream)

    def call(index, first):
        local.first = first
        tag = graph.plans[index].knobs["tile"]
        try:
            graph.execute_plan_at_index({output: torch.empty(2, 2)}, workspace=tag, index=index)
        finally:
            if first:
                first_finished.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(call, indices[0], True)
        assert first_entered.wait(10)
        second = pool.submit(call, indices[1], False)
        first.result(timeout=20)
        second.result(timeout=20)
    assert executed == [(128, 128), (256, 256)]
    assert (graph._plan_index, graph._plan_pinned, graph._is_built) == retained


def _ranking(monkeypatch, fn):
    """Replace the ranking policy for one graph's planning.

    What a Router subclass used to do. Ranking has one home now, so a test
    that wants a specific order says so here rather than by subclassing.
    """
    from cudnn.engines import heuristics

    monkeypatch.setattr(heuristics, "rank", fn)


def _offer(monkeypatch, *engines, node_type="MATMUL", analyzer=None, heuristics=None, name="fake_family"):
    """Make ``engines`` the manifest's answer for graphs anchored at ``node_type``.

    What register_backend() used to do, through the path production uses: the
    manifest is the only way a python engine exists, so a test engine is offered
    by putting it in one. The fakes share a block at _FAKE so their ids stay out
    of every shipped family's.
    """
    from cudnn.engines import manifest

    family = manifest.EngineFamily(
        _FAKE,
        name,
        __name__,
        "unused_factory",
        slots={e.name: manifest.EngineSlot(e.engine_id - _FAKE) for e in engines},
        analyzer=analyzer,
        heuristics=heuristics,
    )
    monkeypatch.setattr(manifest, "MANIFEST", (family,))
    monkeypatch.setattr(manifest, "_ANCHOR_NODE_TO_FAMILY", {node_type: name})
    monkeypatch.setattr(manifest, "instantiate", lambda fam, ids: [e for e in engines if e.name in ids])
    return engines[0] if len(engines) == 1 else engines


def _mk_engine(id_off, knobs=None, log=None):
    from cudnn.engines import CompiledPlan

    class _Plan(CompiledPlan):
        def __init__(self, k):
            self.knobs = k

        def execute(self, graph, tensor_data, ctx):
            (log if log is not None else []).append(self.knobs)

    class _E(BaseEngine):
        name = f"e{id_off}"
        engine_id = _FAKE + id_off

        def build_plan(self, graph, plan, ctx=None):
            # The ranking names the knobs now; this fake keeps its own marker
            # for the entries a test did not give any.
            return _Plan(plan.knobs if plan.knobs is not None else knobs)

        def execute(self, graph, tensor_data, ctx=None):
            pass

    return _E()


def test_planning_is_one_shot(monkeypatch):
    """Classic conformance: re-planning was never a supported call pattern (the
    C++ graph appends plans by accident on a second call; nobody re-plans).
    A second create_execution_plans() raises — a stale compiled artifact can
    therefore never execute. Plan differently => build a new graph."""
    log = []
    eng = _mk_engine(60, knobs="old", log=log)
    g = pygraph()
    _offer(monkeypatch, eng)
    C = g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    _pin(g, "e60")
    g.build_plans()
    with pytest.raises(RuntimeError, match="one-shot"):
        g.create_execution_plans()
    g.execute({C: torch.empty(2, 2)})
    assert log[-1] == "old"  # the planned artifact, unchanged


def test_mixed_ranking_dispatch(monkeypatch):
    """Follow-up item 2: dispatch honors arbitrary ranking (a backend entry in
    the MIDDLE), never a python-prefix assumption. Not hypothetical any more --
    the sdpa-fwd heuristics place backend entries between their own.

    The backend's own entries are stubbed so the ordering is the same with or
    without a cuDNN that accepts this toy graph; real execution THROUGH the
    backend slot of a mixed router is the GPU test
    test_mixed_ranking_backend_slot_executes in test_native_backend_lowering.py.
    """
    from cudnn.engines import PlanConfig

    ran = []
    ea, eb = _mk_engine(61, "A", ran), _mk_engine(62, "B", ran)
    stub = PlanConfig(0, {}, cpp_index=0)
    monkeypatch.setattr(pygraph, "backend_plan_entries", lambda self: [stub])

    _ranking(
        monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(ea.engine_id, "A")] + list(backend_plans) + [PlanConfig(eb.engine_id, "B")]
    )

    g = pygraph()
    _offer(monkeypatch, ea, eb)
    C = g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    g.create_execution_plans()
    # slot 0 = python A, slot 1 = the backend's entry, slot 2 = python B
    assert g.selected_engine.name == "e61"
    g.select_plan(1)  # the backend entry is selectable in place
    assert g.selected_engine is None  # None == the backend path
    g.select_plan(2)
    assert g.selected_engine.name == "e62"
    g.execute({C: torch.empty(2, 2)})
    assert ran[-1] == "B"
    # the middle entry is the backend's, and routed indices are STABLE: python-B
    # stays at index 2 regardless of lowering.
    assert is_backend_engine(g.plans[1].engine_id)
    assert g.selected_engine.name == "e62"


def test_pinned_plan_that_declines_raises(monkeypatch):
    """A select_plan() pin is STRICT: the walk starts there and a decline raises
    instead of quietly running a different plan. Without a pin the same decline
    only advances the walk."""

    class Declines(BaseEngine):
        name = "declines_at_build"
        engine_id = _FAKE + 80

        def build_plan(self, graph, plan, ctx=None):
            raise NotImplementedError("cannot compile this graph")

        def execute(self, graph, tensor_data, ctx=None):
            raise AssertionError("should never run")

    g = pygraph()
    _offer(monkeypatch, Declines())
    g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    _pin(g, "declines_at_build")
    with pytest.raises(NotImplementedError, match="cannot compile this graph"):
        g.build_plans()


def test_unpinned_plan_that_declines_advances_the_walk(monkeypatch, caplog):
    """The other half of the pin rule: WITHOUT a pin the same decline is logged
    and the walk moves to the next entry, so the graph still builds and no
    exception reaches the user."""
    import logging

    from cudnn.engines import PlanConfig

    class Declines(BaseEngine):
        name = "declines_at_build"
        engine_id = _FAKE + 81

        def build_plan(self, graph, plan, ctx=None):
            raise NotImplementedError("cannot compile this graph")

        def execute(self, graph, tensor_data, ctx=None):
            raise AssertionError("should never run")

    declines, works = Declines(), _mk_engine(82)
    _offer(monkeypatch, declines, works)
    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(declines.engine_id), PlanConfig(works.engine_id)])

    g = pygraph()
    g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    g.create_execution_plans()
    assert _plan_names(g) == ["declines_at_build", works.name]
    with caplog.at_level(logging.INFO, logger="cudnn.pygraph"):
        g.build_plans()
    assert any("declined at build time" in r.getMessage() for r in caplog.records)
    assert g.selected_engine is works
    assert _plan_names(g)[g._plan_index] == works.name


def test_empty_ranking_output_rejected(monkeypatch):
    """Ranking that returns [] is an error — there is no legal empty planning
    state (it would defeat the one-shot flag and every needs-planning check)."""
    import cudnn

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [])

    g = pygraph()
    g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="no engine"):
        g.create_execution_plans()
    # the failed call did NOT consume the one-shot: fixing the ranking by
    # rebuilding the graph is the documented path, but the graph must not be
    # left half-planned either
    assert not g._planning_done


def _any_facts(graph):
    """A family analyzer for the empty-plan-list test: any record, so the family hook is consulted."""
    return object()


def _no_proposals(kind, facts, offered):
    """A family hook that proposes nothing for every mode."""
    return []


def test_an_empty_plan_list_names_every_side(monkeypatch):
    """When nothing proposes a plan the error says WHY on both sides: the backend's own rejection, every
    python engine's decline reason, and the engines that accepted the graph but whose family proposed
    nothing -- the failure-path twin of accepts() (heuristics.decline_reasons)."""
    import cudnn
    from cudnn._pygraph import cudnn_graph_not_supported
    from cudnn._pygraph import pygraph as _graph_cls

    class _Declines(StubEngine):
        name = "stub_a"
        engine_id = _FAKE + 1

        def check_support(self, graph):
            raise NotImplementedError("stub_a: no")

    class _Accepts(StubEngine):
        name = "stub_b"
        engine_id = _FAKE + 2

    _offer(monkeypatch, _Declines(), _Accepts(), analyzer=(__name__, "_any_facts"), heuristics=(__name__, "_no_proposals"))

    def declining_backend(self):
        raise cudnn_graph_not_supported("fake backend: no engine for this graph")

    monkeypatch.setattr(_graph_cls, "_lower_backend_graph", declining_backend)
    g = pygraph()
    g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc:
        g.create_execution_plans()
    msg = str(exc.value)
    assert msg.startswith("no engine — python or backend — proposed a plan for this graph"), msg
    assert "the backend declined: fake backend: no engine for this graph" in msg, msg
    assert "python engines declined: stub_a: no" in msg, msg
    assert "python engines that accepted the graph but proposed no plan: stub_b" in msg, msg
    assert not g._planning_done


@pytest.mark.cpu_only_test
def test_decline_reasons_splits_the_decliners_from_the_accepters():
    from unittest.mock import Mock

    from cudnn.engines.heuristics import decline_reasons

    a, b, c = Mock(), Mock(), Mock()
    a.name, b.name, c.name = "a", "b", "c"
    a.check_support.side_effect = NotImplementedError("a: nope")
    b.check_support.return_value = None
    c.check_support.side_effect = ImportError("c: no cutedsl extra")
    assert decline_reasons([a, b, c], object()) == ({"a": "a: nope", "c": "c: no cutedsl extra"}, ["b"])


def test_plan_count_is_the_whole_ranked_list(monkeypatch):
    """get_execution_plan_count() counts ONE list — python engines and backend
    engines alike (``graph.plans``), so a python-only graph reports its python
    plans instead of raising."""

    eng = _mk_engine(71)

    from cudnn.engines import PlanConfig

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(eng.engine_id)])

    g = pygraph()
    _offer(monkeypatch, eng)
    C = g.matmul(torch.randn(2, 2), torch.randn(2, 2))
    g.create_execution_plans()
    assert len(g.plans) == 1
    assert g.get_execution_plan_count() == 1  # the routed list, not a backend count
    assert g.get_plan_name_at_index(0) == "e71"
    g.execute({C: torch.empty(2, 2)})  # the routed python plan still runs


def test_python_plan_accepts_the_classic_workspace_overloads(monkeypatch):
    """``get_workspace_size(handle)`` and the at-index override-shape form are
    what the native dynamic-shape API calls (test_override_shape_frost). A
    compiled python plan's workspace does not depend on either descriptor, so
    the answer is the plan's own size — rejecting the overload took a shipped
    L0 path out."""
    g = pygraph()
    _offer(monkeypatch, StubEngine())
    C = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    _pin(g, "stub")
    idx = _index_of(g, "stub")
    g.build_plans()
    plain = g.get_workspace_size()
    assert g.get_workspace_size(1234) == plain
    assert g.get_workspace_size_plan_at_index(idx, 1234, [1, 2, 3], [[2, 3]], [[3, 1]]) == plain
    g.execute({C: torch.empty(2, 2)})  # normal path unaffected


def test_failed_stream_query_on_supplied_handle_raises(monkeypatch):
    """Follow-up item 3: a supplied handle whose stream cannot be queried is a
    correctness error — never a silent stream-0 fallback."""
    import cudnn as _cudnn

    g = pygraph()
    _offer(monkeypatch, StubEngine())
    C = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    _pin(g, "stub")
    g.build_plans()

    def boom(handle):
        raise RuntimeError("stream query failed")

    monkeypatch.setattr(_cudnn, "get_stream", boom)
    with pytest.raises(RuntimeError, match="stream query failed"):
        g.execute({C: torch.empty(2, 2)}, handle=_cudnn.Handle(backend_handle=42))


# ---------------------------------------------------------------------------
# The opt-in gate: a manifest family may be withheld until its engines mature.
# ---------------------------------------------------------------------------


def _family(name):
    from cudnn.engines.manifest import MANIFEST

    return next(f for f in MANIFEST if f.name == name)


@pytest.mark.cpu_only_test
def test_every_manifest_engine_declares_runtime_compilation():
    """Every in-tree python engine JIT-compiles in build_plans(), so deselect_behavior_notes([RUNTIME_COMPILATION]) must bar
    all of them; one that inherits BaseEngine's empty notes slips through (review on #1962)."""
    import cudnn
    from cudnn.engines import manifest

    missing = []
    for family in manifest.MANIFEST:
        ids = {name: family.engine_id + slot.slot for name, slot in family.slots.items()}
        missing += [e.name for e in manifest.instantiate(family, ids) if cudnn.behavior_note.RUNTIME_COMPILATION not in e.behavior_notes]
    assert not missing, missing


def test_note_filters_reach_python_plans(monkeypatch):
    """The four classic note filters used to fall through to C++, so they
    filtered backend plans and silently skipped every python one. A python
    plan's notes are declared by its engine."""
    import cudnn

    class Jitted(StubEngine):
        name = "jitted"
        engine_id = _FAKE + 80
        behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def _fresh():
        g = pygraph()
        _offer(monkeypatch, Jitted())
        g.matmul(torch.randn(2, 3), torch.randn(3, 2))
        g.create_execution_plans()
        return g, _index_of(g, "jitted")

    g, idx = _fresh()
    assert g.get_behavior_notes_for_plan_at_index(idx) == [cudnn.behavior_note.RUNTIME_COMPILATION]

    g, idx = _fresh()  # deselect: the plan carrying the note is barred
    g.deselect_behavior_notes([cudnn.behavior_note.RUNTIME_COMPILATION])
    assert idx in g._barred_indices()

    g, idx = _fresh()  # select: the plan carrying it is kept
    g.select_behavior_notes([cudnn.behavior_note.RUNTIME_COMPILATION])
    assert idx not in g._barred_indices()

    g, idx = _fresh()  # select a note it does NOT carry: barred
    g.select_behavior_notes([cudnn.behavior_note.CUBLASLT_DEPENDENCY])
    assert idx in g._barred_indices()

    g, idx = _fresh()  # numerical notes travel the same path
    g.deselect_numeric_notes([cudnn.numerical_note.NONDETERMINISTIC])
    assert idx not in g._barred_indices(), "engine declares no numerical notes"


@pytest.mark.cpu_only_test
def test_a_barred_note_advances_the_walk(monkeypatch):
    """Barring by note must change which plan RUNS, not just _barred_indices()."""
    import cudnn

    from cudnn.engines.base import PlanConfig

    class Jitted(StubEngine):
        name = "jitted"
        engine_id = _FAKE + 81
        behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(e.engine_id, None) for e in engines] + [PlanConfig(0, {}, cpp_index=0)])

    def _fresh():
        g = pygraph()
        _offer(monkeypatch, Jitted())
        C = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
        g._lowered_graph = _FakeBackend()
        g._cpp_plans_created = g._cpp_bog_done = True
        g.create_execution_plans()
        return g, C

    g, C = _fresh()
    g.build_plans()
    assert g.selected_engine is not None and g.selected_engine.name == "jitted"

    g, C = _fresh()
    g.deselect_behavior_notes([cudnn.behavior_note.RUNTIME_COMPILATION])
    g.build_plans()
    assert g.selected_engine is None, "the note-barred python plan should have been skipped"


def test_every_at_index_path_applies_the_exclusions(monkeypatch):
    """The ranked list is never filtered, so indices stay stable — which means
    each at-index entry point has to apply the exclusions itself.
    build_plan_at_index() did; execute_plan_at_index() and
    get_workspace_size_plan_at_index() compiled and ran the excluded plan."""
    import cudnn

    class Jitted(StubEngine):
        name = "jitted"
        engine_id = _FAKE + 82
        behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def _fresh():
        g = pygraph()
        _offer(monkeypatch, Jitted())
        C = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
        g.create_execution_plans()
        i = _index_of(g, "jitted")
        g.deselect_behavior_notes([cudnn.behavior_note.RUNTIME_COMPILATION])
        return g, C, i

    g, C, i = _fresh()
    with pytest.raises(ValueError, match="excluded"):
        g.build_plan_at_index(i)

    g, C, i = _fresh()
    with pytest.raises(ValueError, match="excluded"):
        g.execute_plan_at_index({C: torch.empty(2, 2)}, None, i)

    g, C, i = _fresh()
    with pytest.raises(ValueError, match="excluded"):
        g.get_workspace_size_plan_at_index(i)


@pytest.mark.cpu_only_test
def test_a_note_filter_set_before_planning_reaches_the_backend(monkeypatch):
    """The backend's note filters mark indices into engine_configs
    (plans.h::filter_behavior_notes), so one forwarded while that list is empty
    marks nothing and is silently lost — measured: a plan deselected before
    create_execution_plans() still built, the same filter set after was
    refused. It has to be replayed once the plans exist."""
    import cudnn

    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    fake = _FakeBackend(planned=False)  # nothing for a filter to mark yet
    g._lowered_graph = fake
    g._cpp_bog_done = True

    g.deselect_behavior_notes([cudnn.behavior_note.RUNTIME_COMPILATION])
    assert fake.calls == [], "nothing to filter yet — the backend has no plans"
    g._create_backend_plans()
    # One create_execution_plans per heuristic mode (A, FALLBACK): that is how
    # the backend's entries get tagged with the mode that produced them.
    assert fake.calls == ["create_execution_plans", "create_execution_plans", "deselect_behavior_notes"], fake.calls


class _Activations:
    """Stands in for the tensors a caller holds while planning (weakref-able)."""


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("declined", ["fallback", "all"])
def test_a_declined_heuristic_mode_does_not_retain_caller_frames(monkeypatch, declined):
    """With the default [A, FALLBACK], FALLBACK can find no configs once A has
    added its plans (measured: an SDPA graph on SM100). The swallowed error must
    not stay referenced from the planning frame: its traceback holds that frame,
    so the cycle kept every caller frame, and the tensors in it, alive until gc
    ran. When every mode declines, the error is still raised, without a cycle."""
    import gc
    import weakref

    from cudnn import cudnnGraphNotSupportedError, heur_mode

    class Declines(_FakeBackend):
        def create_execution_plans(self, heur):
            if declined == "all" or heur == [heur_mode.FALLBACK]:
                raise cudnnGraphNotSupportedError(f"No valid engine configs for {heur[0]}")
            super().create_execution_plans(heur)

    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = Declines(planned=False)
    g._cpp_bog_done = True

    def plan():
        held = _Activations()  # a caller's local, as a training step's activations are
        try:
            g._create_backend_plans()
        except cudnnGraphNotSupportedError as exc:
            assert declined == "all" and "No valid engine configs" in str(exc)
        else:
            assert declined == "fallback" and g._cpp_plans_created
        return weakref.ref(held)

    was_enabled = gc.isenabled()
    gc.disable()  # refcounting alone must free it, as it does between gc runs
    try:
        held = plan()
        assert held() is None, "a declined mode's error kept the caller's frame alive"
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.cpu_only_test
def test_cuda_graph_capture_declines_a_python_plan(monkeypatch):
    """populate/update_cuda_graph record the BACKEND's plan. On a python plan
    they used to reach __getattr__ and report "graph not lowered yet", which
    points at the wrong thing."""
    import cudnn

    g, C = _backend_first(monkeypatch)
    _pin(g, "stub")
    g.build_plans()
    for name in ("populate_cuda_graph", "update_cuda_graph"):
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="stub"):
            getattr(g, name)(None, {}, None, None)


@pytest.mark.cpu_only_test
def test_key_says_which_op_has_no_backend_lowering():
    """key() is the backend's cache key, so it needs a lowered graph. For a
    python_only op that will never happen — say so instead of raising
    AttributeError about a lowering that is not pending."""
    import cudnn

    g = pygraph()
    T, N, H, K = 8, 1, 2, 4
    g.gdn(
        q=g.tensor([T, H, K], name="q"),
        k=g.tensor([T, H, K], name="k"),
        v=g.tensor([T, H, K], name="v"),
        g=g.tensor([T, H], name="g"),
        beta=g.tensor([T, H], name="beta"),
        cu_seqlens=g.tensor([N + 1], data_type=cudnn.data_type.INT32, name="cu_seqlens"),
        name="gdn",
    )
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="GDN"):
        g.key()


@pytest.mark.cpu_only_test
def test_opt_in_families_are_withheld_by_default(monkeypatch):
    """An ``opt_in=True`` family is offered only with the env flag set.

    The flag is read live (not cached at import) so a process can flip it, and
    it gates NOTHING but candidacy: a withheld family is simply absent from the
    plan list, never a different ranking or a silent fallback."""
    from cudnn.engines import manifest

    family = _family("frost_gemm")
    assert all(s.opt_in for s in family.slots.values()), "frost_gemm is expected to still be maturing"
    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    assert family.offered_ids() == {}

    monkeypatch.setenv(manifest._ENABLE_ENV, "1")
    assert family.offered_ids() == {"frost_gemm": family.engine_id}


@pytest.mark.cpu_only_test
def test_sole_implementation_families_are_never_gated(monkeypatch):
    """An engine that is the ONLY implementation of its op must not be gated —
    the backend has no lowering for GDN/KDA/GDN2 nodes, so withholding those
    families would delete the operation rather than defer an optimization."""
    from cudnn.engines import manifest

    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    for name in ("gdn", "kda", "gdn2"):
        family = _family(name)
        default_ids = {engine_name: family.engine_id + slot.slot for engine_name, slot in family.slots.items() if not slot.opt_in}
        assert default_ids, f"{name} must retain a default implementation"
        assert family.offered_ids() == default_ids, f"{name} must offer only default engines without the opt-in flag"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("value,offered", [("1", True), ("true", True), ("on", True), ("0", False), ("", False), ("no", False)])
def test_opt_in_flag_spellings(monkeypatch, value, offered):
    from cudnn.engines import manifest

    monkeypatch.setenv(manifest._ENABLE_ENV, value)
    assert manifest.opt_in_engines_enabled() is offered


def test_a_missing_optional_dependency_declines_rather_than_raising(monkeypatch):
    """Lowering imports resolve at build time now, so a missing extra surfaces
    from build_plan() rather than making the family vanish at import. The walk
    must treat that as a decline and move on -- otherwise a host without the
    cutedsl extra loses graphs the backend could have served."""

    class NeedsMissingExtra(StubEngine):
        name = "needs_extra"
        engine_id = _FAKE + 60

        def build_plan(self, graph, plan, ctx=None):
            raise ImportError("No module named 'not_installed_extra'")

    _offer(monkeypatch, NeedsMissingExtra(), StubEngine())

    g = pygraph()
    a, b = torch.randn(2, 3), torch.randn(3, 2)
    C = g.matmul(a, b)
    g.create_execution_plans()
    assert "needs_extra" in _plan_names(g), "it claims the graph; only lowering fails"

    g.build_plans()
    assert g.selected_engine is not None and g.selected_engine.name == "stub"

    c = torch.zeros(2, 2)
    g.execute({C: c})
    assert _marked(c)


@pytest.mark.cpu_only_test
def test_classification_is_a_partition():
    """Every node type names exactly ONE family, so "two families claimed this
    graph" is not a case that can arise — it is a lookup, not N competing
    claims that have to be proven disjoint."""
    from cudnn.engines.manifest import MANIFEST, _ANCHOR_NODE_TO_FAMILY

    known = {f.name for f in MANIFEST}
    for node_type, family in _ANCHOR_NODE_TO_FAMILY.items():
        assert family in known, f"{node_type} names {family!r}, which is not a family"


@pytest.mark.cpu_only_test
def test_a_graph_spanning_two_families_belongs_to_neither(monkeypatch):
    """A matmul and an sdpa in one graph is not a gemm graph and not an sdpa
    graph. No in-tree family serves that shape; the backend is the only
    candidate, and saying so beats letting one family half-claim it."""
    from cudnn.engines import manifest

    monkeypatch.setenv(manifest._ENABLE_ENV, "1")

    class Fake:
        def __init__(self, names):
            self.nodes = [type("N", (), {"node_type": type("T", (), {"name": n})})() for n in names]

    assert manifest.family_for(Fake(["MATMUL"])).name == "frost_gemm"
    assert manifest.family_for(Fake(["MATMUL", "POINTWISE"])).name == "frost_gemm"
    assert manifest.family_for(Fake(["MATMUL", "SDPA"])) is None
    assert manifest.family_for(Fake(["POINTWISE"])) is None
    assert manifest.family_for(Fake(["CONV_FPROP", "POINTWISE"])).name == "frost_conv_fprop"
    assert manifest.family_for(Fake(["CONV_WGRAD"])).name == "frost_conv_wgrad"
    assert manifest.family_for(Fake(["CONV_DGRAD", "POINTWISE"])).name == "frost_conv_dgrad"
    assert manifest.family_for(Fake(["CONV_FPROP", "CONV_WGRAD"])) is None
    assert manifest.family_for(Fake(["CONV_DGRAD", "CONV_WGRAD"])) is None


@pytest.mark.cpu_only_test
def test_classification_does_not_depend_on_the_machine(monkeypatch):
    """What kind of graph this is cannot depend on which machine is asking.

    Availability — arch range, maturity gate — is a separate question
    (offered_ids). Conflating them made "not that kind of graph"
    indistinguishable from "no engine for it here"."""
    from cudnn.engines import manifest

    class Fake:
        nodes = [type("N", (), {"node_type": type("T", (), {"name": "MATMUL"})})()]

    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    gated = manifest.family_for(Fake())
    monkeypatch.setenv(manifest._ENABLE_ENV, "1")
    assert manifest.family_for(Fake()) is gated, "the opt-in flag must not change the classification"

    family = _family("frost_gemm")
    assert manifest.family_for(Fake()) is family, "the opt-in state does not change what the graph IS"


@pytest.mark.cpu_only_test
def test_family_id_blocks_are_disjoint():
    """A family IS its id block: two families sharing one id would make the
    engine an autotune result names ambiguous."""
    from cudnn.engines.manifest import MANIFEST

    blocks = sorted((f.engine_id, f.id_end, f.name) for f in MANIFEST)
    for (_, prev_end, prev_name), (lo, _, name) in zip(blocks, blocks[1:]):
        assert lo >= prev_end, f"{prev_name} and {name} overlap in the id space"


# ---------------------------------------------------------------------------
# Facts: family-scoped, attached to the graph, read once.
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only_test
def test_every_engine_spec_has_a_manifest_slot():
    """The manifest assigns ids, so an engine added without a slot would simply
    never be built -- silently. Catch that here rather than at runtime.

    Only families whose engines are enumerable without a device are checked;
    the point is that the two lists cannot drift apart unnoticed."""
    from cudnn.engines import manifest

    for family, spec_names in (
        (_family("frost_sdpa_fwd"), _spec_names("cudnn.sdpa.fwd.engines")),
        (_family("frost_sdpa_bwd"), _spec_names("cudnn.sdpa.bwd.engines")),
    ):
        missing = spec_names - set(family.slots)
        assert not missing, f"{family.name}: specs with no manifest slot: {sorted(missing)}"
        stale = set(family.slots) - spec_names
        assert not stale, f"{family.name}: slots naming no spec: {sorted(stale)} (never reuse a slot; leave it retired)"

    slots = [s.slot for f in manifest.MANIFEST for s in f.slots.values()]
    for family in manifest.MANIFEST:
        taken = [s.slot for s in family.slots.values()]
        assert len(taken) == len(set(taken)), f"{family.name}: two engines share a slot"
        assert all(0 <= s < manifest.FAMILY_BLOCK for s in taken), f"{family.name}: slot outside its block"
    assert slots  # the table is not empty


def _spec_names(module: str) -> set:
    import importlib

    return {s.name for s in importlib.import_module(module).ENGINE_SPECS}


@pytest.mark.cpu_only_test
def test_declared_analyzers_are_importable():
    """``analyzer`` is a pair of strings so matching stays import-free — which
    means a typo in it survives until something tries to rank that family."""
    from cudnn.engines import manifest

    for family in manifest.MANIFEST:
        analyzer = manifest.resolve_analyzer(family)
        if family.analyzer is None:
            assert analyzer is None
        else:
            assert callable(analyzer), family.name


_PROBE_CALLS = []


def _probe_analyzer(graph):
    """Stands in for a family's analyzer; named at module scope so a manifest
    entry can reference it the way a real family does (module, callable)."""
    _PROBE_CALLS.append(graph)
    return {"nodes": len(graph.nodes)}


def test_planning_attaches_facts_without_anyone_asking(monkeypatch):
    """Facts are not a call the user makes. Planning finds the graph's families
    through the manifest, runs each declared analyzer once, and hangs the
    records off the graph — a graph no family claims carries none.

    After _freeze(), not at validate(): a snapshot of a graph that can still
    change has to chase every mutation point, and missing one leaves facts
    describing a graph that is no longer there."""
    import contextlib

    import cudnn

    _PROBE_CALLS.clear()
    _offer(monkeypatch, StubEngine(), analyzer=(__name__, "_probe_analyzer"), name="probe_family")

    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.validate()
    assert _PROBE_CALLS == [], "validate() must not snapshot a still-mutable graph"

    g.create_execution_plans()
    assert len(_PROBE_CALLS) == 1, "planning runs the family's analyzer itself"
    assert g._facts_for(_probe_analyzer) == {"nodes": 1}
    assert len(_PROBE_CALLS) == 1, "reading the payload must not re-parse"

    _offer(monkeypatch, StubEngine())

    # No MATMUL, so no family -- and with no family there is no python
    # candidate either, which on a box where the backend also declines a bare
    # relu leaves nothing to plan. The claim under test is about the payload,
    # not about the graph being servable, and _attach_facts runs either way.
    unclaimed = pygraph()
    unclaimed.relu(unclaimed.tensor(dim=[2, 2], name="X"))
    with contextlib.suppress(cudnn.cudnnGraphNotSupportedError):
        unclaimed.create_execution_plans()
    assert unclaimed._frozen and unclaimed._facts == {}


def test_ranking_and_engine_read_the_same_record(monkeypatch):
    """The contract is that the ranking and the engine cannot disagree about
    what the graph says — so exercise BOTH sides, not two calls to one
    accessor. The ranking resolves the analyzer from EngineFamily.analyzer;
    the engine passes the callable it already imports; keying on the analyzer
    itself is what makes those the same object."""
    seen = {}

    from cudnn.engines import heuristics

    real_rank = heuristics.rank

    def recording_rank(graph, engines, backend_plans, modes=None):
        # BEFORE reading it: planning must already have run the analyzer the
        # FAMILY declares. Without this the test passes even when the family
        # carries no analyzer at all, since the line below would resolve it.
        seen["parses_before_ranking"] = len(_PROBE_CALLS)
        seen["ranking"] = graph._facts_for(_probe_analyzer)
        return real_rank(graph, engines, backend_plans, modes)

    class Reader(StubEngine):
        name = "reader"
        engine_id = _FAKE + 0

        def check_support(self, graph):
            seen["engine"] = graph._facts_for(_probe_analyzer)

    _PROBE_CALLS.clear()
    monkeypatch.setattr(heuristics, "rank", recording_rank)
    # The analyzer has to reach the graph through EngineFamily.analyzer, which
    # is the path under test -- declaring a family by hand and then calling
    # _offer() would leave _offer's family the one that survives, with no
    # analyzer, and the assertions below would still pass because both sides
    # call _facts_for(_probe_analyzer) directly.
    _offer(monkeypatch, Reader(), analyzer=(__name__, "_probe_analyzer"), name="probe_family")
    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.create_execution_plans()

    assert seen["parses_before_ranking"] == 1, "planning did not resolve the analyzer from EngineFamily.analyzer"
    assert seen["ranking"] is seen["engine"], "ranking and engine saw different records"
    assert len(_PROBE_CALLS) == 1, "one graph, one parse"


@pytest.mark.cpu_only_test
def test_facts_are_recomputed_when_the_graph_grows(monkeypatch):
    """Facts describe the graph AS READ; a graph that gained a node since is a
    different graph."""

    def analyzer(graph):
        return len(graph.nodes)

    g = pygraph()
    mm = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    assert g._facts_for(analyzer) == 1
    g.relu(mm)
    assert g._facts_for(analyzer) == 2


# ---------------------------------------------------------------------------
# Regressions from the !2280 review. Each of these ran the wrong way round
# before the fix, so they are the reason the fix is there.
# ---------------------------------------------------------------------------


class _FakeBackend:
    """Stands in for the lowered C++ graph: the walk's backend side, scriptable."""

    def __init__(self, check=None, build=None, planned=True):
        self._check, self._build = check, build
        self.calls = []
        self._planned = planned  # a fresh C++ graph reports 0 plans until create_execution_plans()

    def check_support(self):
        if self._check:
            raise self._check

    def build_plan_at_index(self, index):
        if self._build:
            raise self._build

    def get_plan_name_at_index(self, index):
        return f"fake_backend_plan_{index}"

    def get_execution_plan_count(self):
        return 1 if self._planned else 0

    def create_execution_plans(self, heur):
        self.calls.append("create_execution_plans")
        self._planned = True

    def get_engine_and_knobs_at_index(self, index):
        return (0, {})

    def deselect_engines(self, names):
        return self

    def deselect_behavior_notes(self, notes):
        self.calls.append("deselect_behavior_notes")
        return self

    def select_behavior_notes(self, notes):
        return self

    def deselect_numeric_notes(self, notes):
        return self

    def select_numeric_notes(self, notes):
        return self


def _backend_first(monkeypatch, *, check=None, build=None):
    """A graph whose ranked list is [backend, python], with a scripted backend."""
    from cudnn.engines.base import PlanConfig

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(0, {}, cpp_index=0)] + [PlanConfig(e.engine_id, None) for e in engines])

    g = pygraph()
    _offer(monkeypatch, StubEngine())
    C = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend(check=check, build=build)
    g._cpp_plans_created = g._cpp_bog_done = True
    return g, C


def test_backend_check_support_decline_does_not_abort_the_walk(monkeypatch):
    """An aggregate backend check_support() answers for the BACKEND, not for one
    plan. Letting it raise from build() aborted the walk before it reached a
    python entry that can serve the graph."""
    import cudnn

    g, C = _backend_first(
        monkeypatch,
        check=cudnn.cudnnGraphNotSupportedError("backend cannot serve this graph"),
        build=cudnn.cudnnGraphNotSupportedError("backend cannot serve this graph"),
    )
    g.build()
    assert g.selected_engine is not None and g.selected_engine.name == "stub"
    g.execute({C: torch.empty(2, 2)})


@pytest.mark.cpu_only_test
def test_backend_check_support_decline_still_raises_when_it_is_the_only_plan():
    """...but with nothing else in the list, the decline is the answer."""
    import cudnn

    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend(check=cudnn.cudnnGraphNotSupportedError("nope"))
    g._cpp_plans_created = g._cpp_bog_done = True
    g.create_execution_plans()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="nope"):
        g.check_support()


def test_execute_time_handle_reaches_a_lazily_built_python_plan(monkeypatch):
    """A JIT engine must compile for the device/stream it will run on. When the
    backend entry declines and the walk falls through to python DURING
    execute(handle=...), that handle has to reach build_plan()."""
    import cudnn

    monkeypatch.setattr(cudnn, "get_stream", lambda handle: None)
    seen = []

    class Recording(StubEngine):
        def build_plan(self, graph, plan, ctx=None):
            seen.append(ctx.handle if ctx else None)
            return super().build_plan(graph, plan, ctx)

    from cudnn.engines.base import PlanConfig

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(0, {}, cpp_index=0)] + [PlanConfig(e.engine_id, None) for e in engines])

    g = pygraph()
    _offer(monkeypatch, Recording())
    C = g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend(build=cudnn.cudnnGraphNotSupportedError("backend build declined"))
    g._cpp_plans_created = g._cpp_bog_done = True

    h = cudnn.Handle(backend_handle=42)
    g.execute({C: torch.empty(2, 2)}, None, h)
    assert seen == [h], f"build_plan saw {seen}, execute was given a cudnn.Handle"


@pytest.mark.cpu_only_test
def test_backend_runtime_error_is_not_a_decline(monkeypatch):
    """A CUDA/handle/backend-API failure arrives as RuntimeError. Reading it as
    'the backend declines' would silently run a python engine on a failing
    device and call it a routing decision."""
    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))

    def boom():
        raise RuntimeError("CUDA driver error: invalid device ordinal")

    # Lowering succeeds (the backend CAN represent the graph); the failure comes
    # from the heuristics call, where RuntimeError is not a routing answer.
    g._lower_backend_graph = lambda: setattr(g, "_lowered_graph", _FakeBackend())
    g._create_backend_plans = boom
    with pytest.raises(RuntimeError, match="invalid device ordinal"):
        g.backend_plan_entries()


@pytest.mark.cpu_only_test
def test_pinned_plan_that_was_deselected_raises(monkeypatch):
    """select_plan() and deselect_engines() contradicting each other is a caller
    error, not a licence to run a third plan."""
    g, C = _backend_first(monkeypatch)
    g.create_execution_plans()
    idx = _index_of(g, "stub")
    g.select_plan(idx)
    g.deselect_engines(["stub"])
    with pytest.raises(ValueError, match="pinned by select_plan"):
        g.build_plans()


def test_the_arch_probe_survives_a_missing_cuda_python():
    """An arch-gated family is only filtered when the arch is KNOWN. A missing
    cuda-python in the image must not read as 'wrong architecture' — that cost
    every arch-gated engine its place in the plan list once already."""
    import builtins

    from cudnn.frost import buffers

    if buffers.current_sm() is None:
        pytest.skip("no CUDA device to probe")
    real = builtins.__import__

    def blocked(name, *a, **k):
        if name == "cuda" or name.startswith("cuda.bindings"):
            raise ImportError("cuda-python is not installed")
        return real(name, *a, **k)

    builtins.__import__ = blocked
    try:
        assert buffers.current_sm() is not None, "the probe has no fallback once cuda-python is gone"
    finally:
        builtins.__import__ = real


@pytest.mark.cpu_only_test
def test_replayed_backend_entry_addresses_the_plan_it_replayed(monkeypatch):
    """``create_execution_plan`` APPENDS in C++ and ``build_plans`` short-circuits
    once a candidate exists, so a replayed entry must be addressed by the index it
    landed at — the plain calls would run whichever plan the backend already had."""

    class FakeAppendingBackend(_FakeBackend):
        def __init__(self):
            super().__init__()
            self.configs, self.candidate, self.ws = [0, 1], -1, {0: 111, 1: 222, 2: 333}

        def get_execution_plan_count(self):
            return len(self.configs)

        def create_execution_plan(self, engine_id, knobs):
            self.configs.append(engine_id)

        def build_plans(self, *a, **k):
            if self.candidate == -1:
                self.candidate = 0

        def build_plan_at_index(self, i):
            self.candidate = i

        def get_workspace_size(self, *a, **k):
            return self.ws[self.candidate]

        def get_workspace_size_plan_at_index(self, i, *a, **k):
            return self.ws[i]

    from cudnn.engines.base import PlanConfig

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(0, {}, cpp_index=0), PlanConfig(7, {})])  # the 2nd is a replay

    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    be = FakeAppendingBackend()
    g._lowered_graph = be
    g._cpp_bog_done = g._cpp_plans_created = True
    g.create_execution_plans()
    g.select_plan(1)
    g.build_plans()
    assert be.candidate == 2, f"the replayed plan landed at C++ index 2, backend built {be.candidate}"
    assert g.get_workspace_size() == 333


def test_create_execution_plan_freezes_the_graph(monkeypatch):
    """A plan refers to the graph as it is now. Replaying one on a fresh graph
    used to leave it mutable while _is_built said the plan was ready, so a node
    added afterwards silently diverged from the compiled plan."""
    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.create_execution_plan(StubEngine.engine_id, None)
    assert g._frozen
    with pytest.raises(RuntimeError, match="frozen"):
        g.matmul(torch.randn(2, 3), torch.randn(3, 2))


@pytest.mark.cpu_only_test
def test_a_frontend_bug_during_lowering_is_not_a_decline(monkeypatch):
    """'The backend cannot represent this graph' is a routing answer; an
    AssertionError from our own translator is a bug, and hiding it behind a
    python engine that happens to serve the graph is how it would stay hidden."""
    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))

    def boom():
        raise AssertionError("translator invariant failed")

    g._lower_backend_graph = boom
    with pytest.raises(AssertionError, match="translator invariant failed"):
        g.backend_plan_entries()


def test_backend_lowering_decline_hands_the_graph_to_a_python_engine(monkeypatch):
    """The dtype case: cuDNN has no descriptor for the graph, so it declines at
    LOWERING rather than from check_support(). The walk must still reach a
    python engine and produce the right answer, and the half-lowered state must
    be rolled back — a later build_operation_graph() would otherwise walk back
    into the descriptor that just failed."""
    import cudnn

    g = pygraph()
    _offer(monkeypatch, StubEngine())
    A, B = torch.randn(2, 3), torch.randn(3, 2)
    C = g.matmul(A, B)

    def declines():
        raise cudnn.cudnnGraphNotSupportedError("no descriptor for this data type")

    g._lower_backend_graph = declines
    g.create_execution_plans()

    assert all(is_python_engine(p.engine_id) for p in g.plans), _plan_names(g)
    assert g._lowered_graph is None and not g._cpp_bog_done and not g._cpp_plans_created
    g.build()
    assert g.selected_engine is not None and g.selected_engine.name == "stub"
    out = torch.zeros(2, 2)
    g.execute({C: out})
    assert _marked(out)


def test_the_ranking_output_is_the_plan_list_position_for_position(monkeypatch):
    """Nothing rewrites what the ranking returned. The delegating entry that
    backend_plan_entries() appends under heur_mode.OPENSOURCE used to share its
    id with a 'the backend goes here' placeholder the frontend expanded, so
    planning spliced the backend's whole list in a second time — wrong count,
    wrong ranking, wrong autotune result."""
    from cudnn.engines import PlanConfig

    made = []

    def entries(self):
        made.append(1)
        return [PlanConfig(0, {}, cpp_index=0), PlanConfig(BACKEND_HEURISTIC_ENGINE_ID)]

    monkeypatch.setattr(pygraph, "backend_plan_entries", entries)
    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.create_execution_plans()

    assert [(p.engine_id, p.cpp_index) for p in g.plans] == [(0, 0), (BACKEND_HEURISTIC_ENGINE_ID, None)]
    assert len(made) == 1, "the backend's ranked list was queried twice in one planning pass"


@pytest.mark.cpu_only_test
def test_the_opensource_delegating_entry_outranks_the_concrete_plans(monkeypatch):
    """``Graph::build_plans`` builds the OSS engine BEFORE engine_configs and
    returns as soon as it succeeds. Ranking the delegating entry after the
    concrete plans made the walk build a native kernel first, so a caller who
    asked for heur_mode.OPENSOURCE silently got the thing they opted out of."""
    import cudnn

    class Fake:
        def get_execution_plan_count(self):
            return 2

        def get_engine_and_knobs_at_index(self, i):
            return (i, {})

        def get_engine_count(self):
            return 2

    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = Fake()
    g._cpp_plans_created = g._cpp_bog_done = True
    g._backend_heuristics = [cudnn.heur_mode.A, cudnn.heur_mode.OPENSOURCE]

    ids = [cfg.engine_id for cfg in g.backend_plan_entries()]
    assert ids[0] == BACKEND_HEURISTIC_ENGINE_ID, f"the OSS entry must rank first, got {ids}"


@pytest.mark.cpu_only_test
def test_backend_entries_are_queried_once_per_graph(monkeypatch):
    """A second C++ create_execution_plans() APPENDS to the same plan list, so
    asking the backend twice reports every plan twice. The ranking and the marker
    expansion both ask."""
    g = pygraph()
    _offer(monkeypatch, StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    first = g.backend_plan_entries()
    assert g.backend_plan_entries() is first


@pytest.mark.cpu_only_test
def test_at_index_build_honours_the_exclusions(monkeypatch):
    """deselect_engines() / deselect_workspace_greater_than() are properties of
    the plan, not of the walk: the list is never filtered (indices stay stable),
    so build_plan_at_index() has to apply them too or it compiles and selects a
    plan the caller excluded."""
    g, C = _backend_first(monkeypatch)
    g.create_execution_plans()
    idx = _index_of(g, "stub")
    g.deselect_engines(["stub"])
    with pytest.raises(ValueError, match="deselect_engines"):
        g.build_plan_at_index(idx)


def test_at_index_build_honours_the_workspace_cap(monkeypatch):
    import cudnn

    class Hungry(StubEngine):
        name = "hungry"
        engine_id = _FAKE + 70

        def build_plan(self, graph, plan, ctx=None):
            plan_obj = super().build_plan(graph, plan, ctx)
            plan_obj.get_workspace_size = lambda: 4096
            return plan_obj

    g = pygraph()
    _offer(monkeypatch, Hungry())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.create_execution_plans()
    idx = _index_of(g, "hungry")
    g.deselect_workspace_greater_than(16)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="over the 16 limit"):
        g.build_plan_at_index(idx)


@pytest.mark.cpu_only_test
def test_behaviour_notes_reject_a_negative_index(monkeypatch):
    """Python indexing would quietly answer for the LAST plan; every other
    at-index API rejects it."""
    g, C = _backend_first(monkeypatch)
    g.create_execution_plans()
    with pytest.raises(IndexError, match="out of range"):
        g.get_behavior_notes_for_plan_at_index(-1)


@pytest.mark.cpu_only_test
def test_a_python_only_op_never_asks_the_backend():
    """GDN/KDA have no cuDNN node at all, which is knowable from the IR. Asking
    anyway cost a lowering that must fail on every such graph and logged an
    expected routing outcome at WARNING — 2 lines per KDA test in CI."""
    import cudnn

    reached = []
    T, N, H, K, V = 8, 1, 2, 4, 4

    g = pygraph()
    g.gdn(
        q=g.tensor([T, H, K], name="q"),
        k=g.tensor([T, H, K], name="k"),
        v=g.tensor([T, H, V], name="v"),
        g=g.tensor([T, H], name="g"),
        beta=g.tensor([T, H], name="beta"),
        cu_seqlens=g.tensor([N + 1], data_type=cudnn.data_type.INT32, name="cu_seqlens"),
        name="gdn",
    )
    g._lower_backend_graph = lambda: reached.append("lowered")

    assert g.backend_plan_entries() == []
    assert reached == [], "the backend was asked to lower a graph it has no node for"
    assert "GDN" in str(g._backend_declined)


@pytest.mark.cpu_only_test
def test_frost_opt_in_does_not_leak_out_of_the_frost_suites():
    """The frost conftests opt in per test, not at collection: a module-level
    env write would turn every later test in the same process into an opt-in
    run without saying so."""
    from cudnn.engines import manifest

    assert not manifest.opt_in_engines_enabled(), "CUDNN_FRONTEND_ENABLE_FROST_ENGINES leaked into the default-path tests"


@pytest.mark.cpu_only_test
def test_at_index_queries_answer_from_the_unified_list(monkeypatch):
    """get_engine_and_knobs_at_index() must describe the plan the caller just
    saw at that index — forwarding a unified index to C++ reported the backend's
    entry for a python plan's slot."""
    g, C = _backend_first(monkeypatch)
    g.create_execution_plans()
    idx = _index_of(g, "stub")
    eid, knobs = g.get_engine_and_knobs_at_index(idx)
    assert eid == StubEngine.engine_id == g.plans[idx].engine_id
    # The public record speaks the shared vocabulary: a plan without tuning
    # axes (native knobs None) reports {}, never None, like a backend plan.
    assert g.plans[idx].knobs is None
    assert knobs == {} and isinstance(knobs, dict)
    assert g.get_behavior_notes_for_plan_at_index(idx) == []  # engine declares none


def test_create_execution_plan_appends_a_python_plan(monkeypatch):
    """The deterministic-replay idiom: record (engine_id, knobs), rebuild it
    later, address it with count-1. It has to work for a python engine id too,
    or 'one id space' is only true for the backend."""
    g, C = _backend_first(monkeypatch)
    g.create_execution_plans()
    before = g.get_execution_plan_count()
    g.create_execution_plan(StubEngine.engine_id, None)
    assert g.get_execution_plan_count() == before + 1
    last = g.get_execution_plan_count() - 1
    assert g.get_engine_and_knobs_at_index(last)[0] == StubEngine.engine_id
    g.select_plan(last)
    g.build_plans()
    g.execute({C: torch.empty(2, 2)})


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("chained", [False, True])
def test_backend_decline_does_not_retain_graph_frames(monkeypatch, caplog, chained):
    """A saved backend diagnostic must not retain the graph through exception frames,
    including after repeated build attempts re-raise it."""
    import gc
    import weakref
    import cudnn

    def decline(self):
        if chained:
            try:
                raise RuntimeError("inner backend diagnostic")
            except RuntimeError as cause:
                raise cudnn.cudnnGraphNotSupportedError("unsupported test graph") from cause
        raise cudnn.cudnnGraphNotSupportedError("unsupported test graph")

    monkeypatch.setattr(pygraph, "_lower_backend_graph", decline)
    graph = pygraph()
    graph.matmul(torch.randn(2, 3), torch.randn(3, 2))
    # Logging handlers may retain the original error as LogRecord.args. Keep
    # this detector scoped to the diagnostic retained by the graph itself.
    import logging

    with caplog.at_level(logging.CRITICAL, logger="cudnn.pygraph"):
        graph._finalize_backend_layout()
    saved = graph._backend_declined
    assert type(saved) is cudnn.cudnnGraphNotSupportedError
    assert str(saved) == "unsupported test graph"
    assert saved.__traceback__ is None and saved.__cause__ is None and saved.__context__ is None
    graph._planning_done = True
    for _ in range(3):
        try:
            graph.build_plans()
        except cudnn.cudnnGraphNotSupportedError as exc:
            assert type(exc) is type(saved) and str(exc) == str(saved)
        else:
            pytest.fail("the saved backend decline was not raised")
        assert saved.__traceback__ is None and saved.__cause__ is None and saved.__context__ is None
    graph_ref = weakref.ref(graph)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del graph
        assert graph_ref() is None, "backend diagnostics must not need cyclic GC to release CUDA resources"
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.cpu_only_test
def test_build_all_visits_plans_before_a_pinned_selection(monkeypatch):
    """ALL builds the whole list while preserving the explicit selection."""
    import cudnn

    g, _ = _backend_first(monkeypatch)
    g.create_execution_plans()
    python_index = _index_of(g, "stub")
    backend_index = next(i for i, cfg in enumerate(g.plans) if cfg.cpp_index == 0)
    assert backend_index < python_index  # the controlled ranking is [backend, python]
    visited = []
    monkeypatch.setattr(g._lowered_graph, "build_plan_at_index", lambda index: visited.append(index))
    g.select_plan(python_index)
    g.build_plans(cudnn.build_plan_policy.ALL)
    assert visited == [0], "the earlier backend config was never built"
    assert python_index in g._compiled_plans
    assert g._plan_index == python_index


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("pin_python", [False, True])
def test_build_all_tolerates_only_unpinned_declines(monkeypatch, pin_python):
    import cudnn
    from cudnn.engines.base import PlanConfig

    class Declining(StubEngine):
        def build_plan(self, graph, plan, ctx=None):
            raise NotImplementedError("python candidate declined")

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(0, {}, cpp_index=0)] + [PlanConfig(e.engine_id, None) for e in engines])
    g = pygraph()
    _offer(monkeypatch, Declining())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend()
    g._cpp_plans_created = g._cpp_bog_done = True
    g.create_execution_plans()
    selected = _index_of(g, "stub") if pin_python else next(i for i, cfg in enumerate(g.plans) if cfg.cpp_index == 0)
    g.select_plan(selected)
    if pin_python:
        with pytest.raises(NotImplementedError, match="python candidate declined"):
            g.build_plans(policy=cudnn.build_plan_policy.ALL)
        assert not g._is_built
    else:
        g.build_plans(policy=cudnn.build_plan_policy.ALL)
        assert g._is_built and g._plan_index == selected


@pytest.mark.cpu_only_test
def test_build_all_does_not_reuse_a_selection_above_the_workspace_cap(monkeypatch):
    import cudnn
    from cudnn.engines.base import PlanConfig

    class Hungry(StubEngine):
        def build_plan(self, graph, plan, ctx=None):
            built = super().build_plan(graph, plan, ctx)
            built.get_workspace_size = lambda: 4096
            return built

    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(e.engine_id, None) for e in engines])
    g = pygraph()
    _offer(monkeypatch, Hungry())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend()
    g._lowered_graph.deselect_workspace_greater_than = lambda limit: None
    g._cpp_plans_created = g._cpp_bog_done = True
    g.build()
    assert g._is_built and g.get_workspace_size() == 4096
    g.deselect_workspace_greater_than(16)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="over the 16 limit"):
        g.build_plans(cudnn.build_plan_policy.ALL)
    assert not g._is_built


def _device_of_bytes(monkeypatch, total):
    """Every GPU reports ``total`` bytes of memory (the cap a plan's workspace must fit without a caller's limit)."""
    from types import SimpleNamespace

    from cudnn import _pygraph

    monkeypatch.setattr(_pygraph.pygraph, "_python_plan_device", staticmethod(lambda handle: 0))
    monkeypatch.setattr(_pygraph, "device_info", lambda ordinal: SimpleNamespace(total_memory=total))


@pytest.mark.parametrize("limit", [None, 1 << 20])
def test_a_plan_needing_more_than_the_device_holds_is_skipped(monkeypatch, limit):
    """With no deselect_workspace_greater_than(), the cap is the GPU's memory: no allocation exceeds it, so the walk skips a
    plan over it and builds the next entry. A caller's limit replaces the cap, even one above the device's memory."""
    from cudnn.engines.base import PlanConfig

    class Hungry(StubEngine):
        name = "hungry"
        engine_id = _FAKE + 71

        def build_plan(self, graph, plan, ctx=None):
            built = super().build_plan(graph, plan, ctx)
            built.get_workspace_size = lambda: 4096
            return built

    _device_of_bytes(monkeypatch, 1024)
    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(e.engine_id, None) for e in engines])
    g = pygraph()
    _offer(monkeypatch, Hungry(), StubEngine())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend()
    g._lowered_graph.deselect_workspace_greater_than = lambda limit: None
    g._cpp_plans_created = g._cpp_bog_done = True
    if limit is not None:
        g.deselect_workspace_greater_than(limit)
    g.build()
    assert g.selected_engine.name == ("stub" if limit is None else "hungry")


def _sized(name, offset, need):
    """A stub engine whose plans need ``need`` workspace bytes."""

    class Sized(StubEngine):
        def build_plan(self, graph, plan, ctx=None):
            built = super().build_plan(graph, plan, ctx)
            built.get_workspace_size = lambda: need
            return built

    Sized.name, Sized.engine_id = name, _FAKE + offset
    return Sized()


def _walk(monkeypatch, *engines, limit=None, pin=None, sdpa=True):
    """Build a graph whose ranked list is ``engines`` in order on a 8192-byte GPU; return the selected engine's name. ``sdpa``
    stands in for an SDPA graph (the soft cap's scope, asserted on real graphs below)."""
    from cudnn import _pygraph
    from cudnn.engines.base import PlanConfig

    monkeypatch.setattr(_pygraph.pygraph, "_workspace_soft_cap_applies", lambda self: sdpa)
    _device_of_bytes(monkeypatch, 8192)
    _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(e.engine_id, None) for e in engines])
    g = pygraph()
    _offer(monkeypatch, *engines)
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g._lowered_graph = _FakeBackend()
    g._lowered_graph.deselect_workspace_greater_than = lambda limit: None
    g._cpp_plans_created = g._cpp_bog_done = True
    if limit is not None:
        g.deselect_workspace_greater_than(limit)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans()
    if pin is not None:
        g.select_plan(_index_of(g, pin))
    g.check_support()
    g.build_plans()
    assert g._is_built
    return g.selected_engine.name


@pytest.mark.parametrize("need,expected", [(4096, "big"), (4097, "small"), (8192, "small")])
def test_a_plan_over_half_the_gpu_yields_to_a_later_plan(monkeypatch, need, expected):
    """With no caller limit, a built plan whose workspace exceeds half of its GPU's memory is passed over for a later entry that
    builds within it; at exactly half it is kept."""
    assert _walk(monkeypatch, _sized("big", 80, need), _sized("small", 81, 16)) == expected


def test_the_deferred_plan_serves_when_no_later_entry_fits(monkeypatch):
    """The over-share plan is the fallback: later entries that decline or also exceed the share leave it selected."""

    class BuildDeclines(StubEngine):
        name = "declines"
        engine_id = _FAKE + 82

        def build_plan(self, graph, plan, ctx=None):
            raise NotImplementedError("declines: no")

    assert _walk(monkeypatch, _sized("big", 83, 6000), BuildDeclines(), _sized("bigger", 84, 7000)) == "big"
    assert _walk(monkeypatch, _sized("big", 85, 6000)) == "big"


def test_a_caller_limit_or_a_pin_keeps_the_over_share_plan(monkeypatch):
    """deselect_workspace_greater_than() states what the caller can allocate, and select_plan() is strict: neither is second-guessed."""
    assert _walk(monkeypatch, _sized("big", 86, 6000), _sized("small", 87, 16), limit=1 << 20) == "big"
    assert _walk(monkeypatch, _sized("big", 88, 6000), _sized("small", 89, 16), pin="big") == "big"


def test_the_soft_cap_is_sdpa_placement_only(monkeypatch):
    """Outside an SDPA graph the walk keeps the first plan that builds, whatever its workspace; an SDPA graph (forward or
    backward, recognised as the analyzer recognises it) is in scope and a matmul is not."""
    import cudnn

    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v = (g.tensor(name=n, dim=[1, 2, 64, 64], stride=[8192, 64, 128, 1]) for n in "qkv")
    g.sdpa(q=q, k=k, v=v, attn_scale=0.125, generate_stats=True)
    assert g._workspace_soft_cap_applies()
    m = pygraph()
    m.matmul(torch.randn(2, 3), torch.randn(3, 2))
    assert not m._workspace_soft_cap_applies()
    assert _walk(monkeypatch, _sized("big", 90, 6000), _sized("small", 91, 16), sdpa=False) == "big"


def test_a_cached_plan_is_capped_by_the_gpu_it_was_built_for(monkeypatch):
    """A rebuild reuses a compiled plan on the GPU it was built for, so a smaller GPU made current since does not reject it; a
    caller's limit still applies."""
    from types import SimpleNamespace

    import cudnn
    from cudnn import _pygraph

    class Hungry(StubEngine):
        name = "hungry"
        engine_id = _FAKE + 72

        def build_plan(self, graph, plan, ctx=None):
            built = super().build_plan(graph, plan, ctx)
            built.get_workspace_size = lambda: 4096
            return built

    current = [0]
    monkeypatch.setattr(_pygraph.pygraph, "_python_plan_device", staticmethod(lambda handle: current[0]))
    monkeypatch.setattr(_pygraph, "device_info", lambda ordinal: SimpleNamespace(total_memory={0: 8192, 1: 1024}[ordinal]))
    g = pygraph()
    _offer(monkeypatch, Hungry())
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.create_execution_plans()
    idx = _index_of(g, "hungry")
    g.build_plan_at_index(idx)
    current[0] = 1
    g.build_plan_at_index(idx)
    assert g._plan_devices[idx] == 0
    g.deselect_workspace_greater_than(4095)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="over the 4095 limit"):
        g.build_plan_at_index(idx)


@pytest.mark.cpu_only_test
def test_the_device_cap_reaches_the_backend_graph(monkeypatch):
    """The lowered C++ graph gets the same cap, so the backend's own plan walk skips a plan the GPU cannot hold."""

    class Lowered(_FakeBackend):
        def validate(self):
            pass

        def build_operation_graph(self):
            pass

        def deselect_workspace_greater_than(self, limit):
            self.calls.append(("workspace cap", limit))

    _device_of_bytes(monkeypatch, 1024)
    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    lowered = Lowered()
    monkeypatch.setattr(g, "_lower_to_cpp", lambda: lowered)
    monkeypatch.setattr(g, "_sync_ir_shapes_from_backend", lambda: None)
    g._lower_backend_graph()
    assert lowered.calls == [("workspace cap", 1024)]
    g.deselect_workspace_greater_than(1 << 40)  # the caller's limit replaces it
    assert lowered.calls[-1] == ("workspace cap", 1 << 40)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("pin_python", [False, True])
def test_build_all_skips_a_deselected_other_plan(monkeypatch, pin_python):
    import cudnn

    g, _ = _backend_first(monkeypatch)
    g.create_execution_plans()
    selected = _index_of(g, "stub") if pin_python else next(i for i, cfg in enumerate(g.plans) if cfg.cpp_index == 0)
    other = next(i for i in range(len(g.plans)) if i != selected)
    g.select_plan(selected)
    g.deselect_engines([g.get_plan_name_at_index(other)])
    g.build_plans(cudnn.build_plan_policy.ALL)
    assert g._is_built and g._plan_index == selected


def test_behavior_notes_follow_plan_configuration_and_selection(monkeypatch):
    """One engine can offer capable and incapable plans; notes and filters must agree."""
    import cudnn
    from cudnn.engines.base import PlanConfig

    note = cudnn.behavior_note.SUPPORTS_SDPA_STATS_STRIDE_OVERRIDE

    class PerPlan(StubEngine):
        name = "unfamiliar_name"
        engine_id = _FAKE + 83
        behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

        def get_behavior_notes(self, graph, plan):
            return self.behavior_notes + ((note,) if plan.knobs else ())

    engine = PerPlan()
    _offer(monkeypatch, engine)
    _ranking(
        monkeypatch,
        lambda graph, engines, backend_plans, modes=None: [PlanConfig(engine.engine_id, None), PlanConfig(engine.engine_id, {cudnn.knob_type.TILE_M: 128})],
    )
    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2))
    g.create_execution_plans()
    for index, expected in ((0, False), (1, True), (0, False)):
        g.select_plan(index)
        assert (note in g.get_behavior_notes()) == expected
        assert g.get_behavior_notes() == g.get_behavior_notes_for_plan_at_index(index)
    assert engine.behavior_notes == (cudnn.behavior_note.RUNTIME_COMPILATION,)
    g.select_behavior_notes([note])
    assert 0 in g._barred_indices() and 1 not in g._barred_indices()
    g.deselect_behavior_notes([note])
    assert {0, 1}.issubset(g._barred_indices())


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "entries, want",
    [
        pytest.param([(1, None), (5, "FALLBACK"), (9, "A"), (8, "A")], 9, id="first-A-entry"),
        pytest.param([(7, "B"), (9, "A")], 7, id="first-B-entry"),
        pytest.param([(1, None), (5, "FALLBACK")], None, id="no-A-or-B-entry"),
        pytest.param([], None, id="no-backend-plan"),
        pytest.param([(9, "A", True), (8, "A")], 8, id="first-A-entry-barred"),
        pytest.param([(9, "A", True), (7, "B", True)], None, id="every-A-and-B-entry-barred"),
    ],
)
def test_rank_hands_the_backend_lead_engine_to_a_family_that_declares_it(monkeypatch, entries, want):
    """``rank`` gives a family whose facts declare ``backend_lead_engine`` the engine of the backend's first mode-A / B entry
    that no filter bars: a mode-less delegate, FALLBACK and barred entries never count, and no such entry is None (the
    placement keys on it)."""
    from dataclasses import dataclass
    from typing import Optional

    import cudnn
    from cudnn.engines import heuristics, manifest
    from cudnn.engines.base import PlanConfig

    @dataclass(frozen=True)
    class Facts:
        backend_lead_engine: Optional[int] = None

    seen = []

    def hook(kind, facts, offered):
        seen.append(facts.backend_lead_engine)
        return []

    class Graph:
        def _facts_for(self, analyzer):
            return analyzer(self)

        def _backend_entry_barred(self, cfg):
            return cfg.cpp_index in barred

    family = object()
    monkeypatch.setattr(manifest, "family_for", lambda graph: family)
    monkeypatch.setattr(manifest, "resolve_heuristics", lambda fam: hook)
    monkeypatch.setattr(manifest, "resolve_analyzer", lambda fam: lambda graph: Facts())
    modes = {"A": cudnn.heur_mode.A, "B": cudnn.heur_mode.B, "FALLBACK": cudnn.heur_mode.FALLBACK, None: None}
    plans = [PlanConfig(e[0], None, cpp_index=i, mode=modes[e[1]]) for i, e in enumerate(entries)]
    barred = {i for i, e in enumerate(entries) if e[2:] == (True,)}
    heuristics.rank(Graph(), [], plans, [cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.FALLBACK])
    assert seen and set(seen) == {want}, seen


@pytest.mark.L0
def test_backend_lead_engine_skips_an_entry_deselected_before_planning(monkeypatch):
    """A restricted offer: ``deselect_engines()`` before planning bars the backend's first entry, so the lead engine a family
    places against is the first entry that can still run, not the one the backend ranked first."""
    from dataclasses import dataclass
    from typing import Optional

    import cudnn
    from cudnn.engines import heuristics, manifest

    def graph():
        half, fp32 = cudnn.data_type.HALF, cudnn.data_type.FLOAT
        g = pygraph(io_data_type=half, intermediate_data_type=fp32, compute_data_type=fp32)
        a, b = (g.tensor(dim=[1, 64, 64], stride=[4096, 64, 1], data_type=half) for _ in range(2))
        g.matmul(a, b).set_output(True).set_data_type(half)
        return g

    probe = graph()
    lead = [c for c in probe.backend_plan_entries() if c.mode in (cudnn.heur_mode.A, cudnn.heur_mode.B)]
    if not lead:
        pytest.skip("the backend offers no mode-A / B plan for the probe matmul")
    name = f"eng{lead[0].engine_id}_"  # every configuration of the backend's lead engine
    names = [probe._lowered_graph.get_plan_name_at_index(c.cpp_index) for c in lead]
    want = next((c.engine_id for c, n in zip(lead, names) if name not in n), None)
    if want is None or want == lead[0].engine_id:
        pytest.skip("the backend ranks a single engine in modes A / B for the probe matmul")

    @dataclass(frozen=True)
    class Facts:
        backend_lead_engine: Optional[int] = None

    seen = []

    def hook(kind, facts, offered):
        seen.append(facts.backend_lead_engine)
        return []

    unfiltered, restricted = graph(), graph()
    restricted.deselect_engines([name])
    entries = {g: g.backend_plan_entries() for g in (unfiltered, restricted)}  # the backend's answer, before the stub family
    family = object()
    monkeypatch.setattr(manifest, "family_for", lambda g: family)
    monkeypatch.setattr(manifest, "resolve_heuristics", lambda fam: hook)
    monkeypatch.setattr(manifest, "resolve_analyzer", lambda fam: lambda g: Facts())
    modes = [cudnn.heur_mode.A, cudnn.heur_mode.B]
    heuristics.rank(unfiltered, [], entries[unfiltered], modes)
    assert set(seen) == {lead[0].engine_id}, seen
    seen.clear()
    heuristics.rank(restricted, [], entries[restricted], modes)
    assert set(seen) == {want}, (name, names, seen)


# ---------------------------------------------------------------------------
# The declared pin: an opt-in slot may declare that an explicit plan can name
# its engine id with the opt-in flag unset (EngineSlot.pin_without_opt_in).
# The engines below are stand-ins handed a shipped slot's name and id by the
# manifest's own table, so these cells hold the contract of the table and of
# create_execution_plan(), not a kernel.
# ---------------------------------------------------------------------------


def _declared_pin():
    """``(family, engine id)`` of the slot that declares the pin."""
    family = _family("frost_gemm")
    return family, family.engine_id + family.slots["frost_gemm"].slot


class _SlotEngine(StubEngine):
    """A stand-in carrying the name and the id the manifest assigned to a shipped slot."""

    def __init__(self, name, engine_id):
        super().__init__()
        self.name, self.engine_id = name, engine_id

    def knobs_from_public(self, public):
        if public and len(public) < 2:
            raise ValueError("stand-in: the knob record is missing required axes")
        return dict(public) or None


def _slot_engines(monkeypatch):
    """Serve every manifest request for engines with stand-ins; returns the requests, ``[(family name, ids)]``."""
    from cudnn.engines import manifest

    built = []

    def instantiate(family, ids):
        built.append((family.name, dict(ids)))
        return [_SlotEngine(name, engine_id) for name, engine_id in ids.items()]

    monkeypatch.setattr(manifest, "instantiate", instantiate)
    return built


class _LoweredGraph(_FakeBackend):
    """The graph as lowered for the backend: its validation passes and it lists one backend plan. With
    ``unbuildable`` its operation graph does not build, which planning records as the backend's decline. With
    ``no_engine`` the operation graph builds and the backend has no engine config to list."""

    def __init__(self, unbuildable=False, no_engine=False):
        super().__init__(planned=False)
        self._unbuildable, self._no_engine = unbuildable, no_engine

    def validate(self):
        self.calls.append("validate")

    def build_operation_graph(self):
        self.calls.append("build_operation_graph")
        if self._unbuildable:
            raise RuntimeError("stand-in: the backend cannot build this operation graph")

    def create_execution_plans(self, heur):
        if self._no_engine:
            from cudnn import cudnnGraphNotSupportedError

            self.calls.append("create_execution_plans")
            raise cudnnGraphNotSupportedError("stand-in: No valid engine configs")
        super().create_execution_plans(heur)

    def deselect_workspace_greater_than(self, cap):
        return self

    def key(self):
        self.calls.append("key")
        return 0


def _scripted_lowering(monkeypatch, unbuildable=False, no_engine=False):
    """Lower every graph of the test to a scripted backend graph; returns the lowered graphs in order. Lowering
    freezes the graph, as the real one does."""
    lowered = []

    def lower(self):
        self._freeze()
        lowered.append(_LoweredGraph(unbuildable=unbuildable, no_engine=no_engine))
        return lowered[-1]

    monkeypatch.setattr(pygraph, "_lower_to_cpp", lower)
    return lowered


def _matmul_graph():
    g = pygraph()
    g.matmul(torch.randn(2, 3), torch.randn(3, 2), name="mm")
    return g


def _unlowerable_matmul_graph():
    """A graph of the matmul family that the backend has no lowering for: its quantize epilogue binds a global scale."""
    from cudnn import data_type

    g = pygraph(io_data_type=data_type.HALF, intermediate_data_type=data_type.FLOAT, compute_data_type=data_type.FLOAT)
    C = g.matmul(A=g.tensor(dim=[2, 64, 32], stride=[2048, 32, 1]), B=g.tensor(dim=[2, 32, 48], stride=[1536, 48, 1]), name="mm")
    scale = g.tensor(name="global_scale", dim=[1, 1, 1], stride=[1, 1, 1], data_type=data_type.FLOAT)
    Q, SF = g.block_scale_quantize(input=C, block_size=16, global_scale=scale)
    Q.set_output(True).set_data_type(data_type.FP4_E2M1)
    SF.set_output(True).set_data_type(data_type.FP8_E4M3)
    assert g._unlowerable_node() is not None
    return g


def _state(g):
    """What an explicit plan leaves on a graph, engine instances aside."""
    return {
        "plans": [(cfg.engine_id, cfg.knobs) for cfg in g.plans],
        "names": _plan_names(g),
        "candidates": [engine.name for engine in g._candidate_engines()],
        "validated": g._is_validated,
        "lowered": g._lowered_graph is not None,
        "frozen": g._frozen,
    }


_UNPLANNED = {"plans": [], "names": [], "candidates": [], "validated": False, "lowered": False, "frozen": False}


@pytest.fixture
def opt_in_unset(monkeypatch):
    from cudnn.engines import manifest

    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)


@pytest.mark.cpu_only_test
def test_exactly_one_slot_declares_the_pin():
    """The declaration is a contract of the product, so the set of slots that carry it is pinned: a slot that
    joins it owes the accept and reject cells below for its own family."""
    from cudnn.engines import manifest

    declaring = {(family.name, name) for family in manifest.MANIFEST for name, slot in family.slots.items() if slot.pin_without_opt_in}
    assert declaring == {("frost_gemm", "frost_gemm")}
    slot = _family("frost_gemm").slots["frost_gemm"]
    assert slot.opt_in, "a slot that is offered by default has nothing to declare"
    assert slot.required_numeric_note is None and not slot.unlocked_by
    assert not _family("frost_gemm").skip_hooks_when_disabled, "the pinned engine reads the family's facts while no slot is on offer"


@pytest.mark.cpu_only_test
def test_the_declaration_is_read_from_the_public_manifest():
    """A caller that must know whether the installed library declares the pin for an engine id reads the public
    table: no plan is created and no error text is matched. A library without the field answers False."""
    from cudnn.engines import MANIFEST

    def declares(engine_id):
        return any(
            getattr(slot, "pin_without_opt_in", False) and family.engine_id + slot.slot == engine_id
            for family in MANIFEST
            if family.owns(engine_id)
            for slot in family.slots.values()
        )

    family, pin_id = _declared_pin()
    assert declares(pin_id)
    undeclared = [f.engine_id + s.slot for f in MANIFEST for s in f.slots.values() if f.engine_id + s.slot != pin_id]
    assert undeclared and not any(declares(engine_id) for engine_id in undeclared)
    assert not declares(family.engine_id + FAMILY_BLOCK - 1), "an id of the block that names no slot"
    assert not declares(_FAKE), "an id of no family"


@pytest.mark.cpu_only_test
def test_declared_pin_leaves_the_default_path_unchanged(monkeypatch, opt_in_unset):
    """Declaring the pin offers nothing: with the flag unset the slot is absent from the offered ids, the
    candidates and the id lookup that planning and replay share, the graph has no python validator, and a graph
    that names no engine plans on the backend's list alone."""
    from cudnn.engines import manifest

    built = _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch)
    family, pin_id = _declared_pin()
    g = _matmul_graph()
    assert family.offered_ids() == {} and family.offered_ids(g) == {}
    assert manifest.offered_engine_id("frost_gemm") is None
    assert manifest.engines_for(g) == [] and manifest.engine_for_id(pin_id, g) is None and manifest.engine_for_id(pin_id) is None
    assert g._candidate_engines() == [] and g._python_native_validator() is None
    g.create_execution_plans()
    assert g.plans and all(is_backend_engine(cfg.engine_id) for cfg in g.plans), _plan_names(g)
    assert len(lowered) == 1 and "validate" in lowered[0].calls
    assert built == [], "no engine is constructed for a graph that names none"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("ranked_by", ["planning", "family_hook"])
def test_a_ranking_cannot_name_the_declared_pin(monkeypatch, opt_in_unset, ranked_by):
    """Only the caller's explicit plan reaches the slot. A ranked list that names its id with the flag unset is
    refused, at the family hook's own guard and at planning's check of the final list."""
    from cudnn.engines import heuristics, manifest
    from cudnn.engines.base import PlanConfig

    _slot_engines(monkeypatch)
    _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    g = _matmul_graph()
    if ranked_by == "planning":
        _ranking(monkeypatch, lambda graph, engines, backend_plans, modes=None: [PlanConfig(pin_id, None)])
        with pytest.raises(ValueError, match=f"unknown python engine_id {pin_id}"):
            g.create_execution_plans()
    else:
        monkeypatch.setattr(manifest, "resolve_analyzer", lambda family: lambda graph: object())
        monkeypatch.setattr(manifest, "resolve_heuristics", lambda family: lambda kind, facts, offered: [PlanConfig(pin_id, None)])
        with pytest.raises(ValueError, match=f"returned python engine_id {pin_id}"):
            heuristics.rank(g, g._candidate_engines(), [], None)
    assert not g._planning_done and g.plans == []


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("record", ["none", "empty", "two_axes"])
def test_declared_pin_resolves_with_the_opt_in_flag_unset(monkeypatch, opt_in_unset, record):
    """Naming the declaring slot's id appends its plan: the graph validates under the family's python rules, is
    not lowered for the backend, and is frozen with the engine as its one candidate. Only that slot is built."""
    from cudnn import knob_type

    knobs = {"none": None, "empty": {}, "two_axes": {knob_type.TILE_M: 128, knob_type.TILE_N: 64}}[record]
    built = _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch)
    family, pin_id = _declared_pin()
    g = _matmul_graph()
    assert g.create_execution_plan(pin_id, knobs) is g
    assert _state(g) == {
        "plans": [(pin_id, dict(knobs) if knobs else None)],
        "names": ["frost_gemm[TILE_M=128, TILE_N=64]" if knobs else "frost_gemm"],
        "candidates": ["frost_gemm"],
        "validated": True,
        "lowered": False,
        "frozen": True,
    }
    assert g.get_engine_and_knobs_at_index(0) == (pin_id, dict(knobs or {}))
    assert built == [(family.name, {"frost_gemm": pin_id})] and lowered == []
    g.select_plan(0)
    assert g.selected_engine.name == "frost_gemm" and g.selected_engine.engine_id == pin_id


@pytest.mark.cpu_only_test
def test_declared_pin_leaves_the_state_of_a_pin_under_the_opt_in_flag(monkeypatch):
    """The pin is the same plan either way: with the flag unset it leaves what the same call leaves with the
    flag set, a second plan of the same id included, and it dispatches to the engine's build and execute."""
    from cudnn import knob_type
    from cudnn.engines import manifest

    _slot_engines(monkeypatch)
    _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    states = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(manifest._ENABLE_ENV, flag)
        g = pygraph()
        C = g.matmul(torch.randn(2, 3), torch.randn(3, 2), name="mm")
        g.create_execution_plan(pin_id).create_execution_plan(pin_id, {knob_type.TILE_M: 128, knob_type.TILE_N: 64})
        states[flag] = _state(g)
        g.select_plan(1)
        out = torch.zeros(2, 2)
        g.execute({C: out})
        assert _marked(out), "the pinned plan ran the engine it named"
    assert states["0"] == states["1"]
    assert len(states["0"]["plans"]) == 2


@pytest.mark.cpu_only_test
def test_an_id_on_offer_is_not_a_declared_pin(monkeypatch):
    """With the flag set the slot is on offer, so the declaration is not consulted and the order rule does not
    apply: a graph that planning lowered still takes the explicit plan of the id, behind its ranked list."""
    from cudnn import knob_type
    from cudnn.engines import manifest

    monkeypatch.setenv(manifest._ENABLE_ENV, "1")
    _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    g = _matmul_graph()
    g.create_execution_plans()
    ranked = _plan_names(g)
    assert len(lowered) == 1 and g._lowered_graph is lowered[0], "planning lowers a graph the backend can lower"
    assert manifest.declared_pin_engine(pin_id, g) is None
    g.create_execution_plan(pin_id, {knob_type.TILE_M: 128, knob_type.TILE_N: 64})
    assert _plan_names(g) == ranked + ["frost_gemm[TILE_M=128, TILE_N=64]"]
    assert g._pinned_engines == [] and g._lowered_graph is lowered[0]


@pytest.mark.cpu_only_test
def test_a_note_selected_after_the_declared_pin_bars_its_plan(monkeypatch):
    """A numerical note asked for after the pin is a filter over the plans, as it is with the flag set: the
    general engine's plan does not carry the note and is barred."""
    from cudnn import numerical_note
    from cudnn.engines import manifest

    _slot_engines(monkeypatch)
    _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    barred = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(manifest._ENABLE_ENV, flag)
        g = _matmul_graph()
        g.create_execution_plan(pin_id)
        g.select_numeric_notes([numerical_note.BATCH_INVARIANT])
        barred[flag] = (0 in g._barred_indices(), sorted(engine.name for engine in g._candidate_engines()))
    assert barred["0"] == barred["1"] == (True, ["batch_invariant_gemm", "frost_gemm"])


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("since", ["key", "a_numerical_note", "another_numerical_note", "key_then_a_numerical_note"])
def test_a_further_declared_pin_is_declined_on_a_graph_that_changed_since_the_first(monkeypatch, opt_in_unset, since):
    """The rules of the pin are asked at every call that names the id, not only at the first. A graph that
    ``key()`` lowered, or that selected a numerical note, since its first pin declines the next one with the
    error a first pin gets on such a graph: whichever note it is, and on a graph that ``key()`` lowered before
    the note as well. The refusal appends nothing: the graph keeps its one plan and the engine that owns it."""
    from cudnn import cudnnGraphNotSupportedError, knob_type, numerical_note

    _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    g = _matmul_graph()
    g.create_execution_plan(pin_id)
    owner, held = g._engine_for(g.plans[0]), _state(g)
    assert lowered == []
    if since == "key":
        g.key()
        assert g._lowered_graph is lowered[0], "key() lowers a graph the backend has a lowering for"
        asked = list(lowered[0].calls)
        with pytest.raises(cudnnGraphNotSupportedError, match="not lowered for the backend"):
            g.create_execution_plan(pin_id, {knob_type.TILE_M: 128, knob_type.TILE_N: 64})
        assert lowered[0].calls == asked, "the declined pin asked the backend nothing"
        held = {**held, "lowered": True}
    else:
        if since == "key_then_a_numerical_note":
            g.key()
            held = {**held, "lowered": True}
        note = numerical_note.TENSOR_CORE if since == "another_numerical_note" else numerical_note.BATCH_INVARIANT
        g.select_numeric_notes([note])
        asked = [list(graph.calls) for graph in lowered]
        with pytest.raises(ValueError, match=f"no python engine on this graph owns engine_id {pin_id}"):
            g.create_execution_plan(pin_id, {knob_type.TILE_M: 128, knob_type.TILE_N: 64})
        assert g._barred_indices() == {0} and [graph.calls for graph in lowered] == asked, "the declined pin asked the backend nothing"
        assert len(lowered) == (1 if since == "key_then_a_numerical_note" else 0), "only key() lowers; the note and the declined pin do not"
        if note == numerical_note.BATCH_INVARIANT:
            held = {**held, "candidates": ["batch_invariant_gemm", "frost_gemm"]}  # the note brings its own engine in
    assert _state(g) == held and g.get_execution_plan_count() == 1
    assert len(g._pinned_engines) == 1 and g._engine_for(g.plans[0]) is owner


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("record", ["accepted", "refused"])
def test_a_further_declared_pin_joins_the_engine_of_the_first(monkeypatch, opt_in_unset, record):
    """One engine answers for an id on a graph: a second plan of the pinned id dispatches to the engine that
    owns the first, and a second call whose knob record the engine refuses leaves that engine and its plan."""
    from cudnn import knob_type

    _slot_engines(monkeypatch)
    _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    g = _matmul_graph()
    g.create_execution_plan(pin_id)
    owner, held = g._engine_for(g.plans[0]), _state(g)
    if record == "accepted":
        knobs = {knob_type.TILE_M: 128, knob_type.TILE_N: 64}
        g.create_execution_plan(pin_id, knobs)
        held = {**held, "plans": held["plans"] + [(pin_id, knobs)], "names": held["names"] + ["frost_gemm[TILE_M=128, TILE_N=64]"]}
    else:
        with pytest.raises(ValueError, match="missing required axes"):
            g.create_execution_plan(pin_id, {knob_type.TILE_M: 128})
    assert _state(g) == held
    assert len(g._pinned_engines) == 1 and all(g._engine_for(cfg) is owner for cfg in g.plans)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("refused_by", ["knob_record", "validation", "knob_record_after_validate"])
def test_a_refused_declared_pin_leaves_no_trace(monkeypatch, opt_in_unset, refused_by):
    """A pin that appends no plan leaves the graph as it was: the engine is not a candidate, the graph has no
    python validator and keeps the validation it came with (none, or its own from an earlier ``validate()``),
    and planning it afterwards lists the backend's plans alone."""
    from cudnn import cudnnGraphNotSupportedError, knob_type

    _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    g = pygraph()
    if refused_by == "knob_record":
        g.matmul(torch.randn(2, 3), torch.randn(3, 2), name="mm")
        with pytest.raises(ValueError, match="missing required axes"):
            g.create_execution_plan(pin_id, {knob_type.TILE_M: 128})
    elif refused_by == "validation":
        g.matmul(torch.randn(2, 3), torch.randn(4, 2), name="mm")
        with pytest.raises(cudnnGraphNotSupportedError, match="contraction mismatch"):
            g.create_execution_plan(pin_id)
    else:
        g = _unlowerable_matmul_graph()
        g.validate()
        with pytest.raises(ValueError, match="missing required axes"):
            g.create_execution_plan(pin_id, {knob_type.TILE_M: 128})
        assert _state(g) == {**_UNPLANNED, "validated": True} and g._pinned_engines == [] and lowered == []
        return
    assert _state(g) == _UNPLANNED and g._python_native_validator() is None and g._pinned_engines == [] and lowered == []
    if refused_by == "knob_record":
        g.create_execution_plans()
        assert g.plans and all(is_backend_engine(cfg.engine_id) for cfg in g.plans), _plan_names(g)
        assert len(lowered) == 1 and "validate" in lowered[0].calls, "the graph validates again on its own, on the backend"


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("order", ["validate", "build_operation_graph", "uncovered_node", "a_refused_plan_list"])
def test_declared_pin_declines_a_graph_lowered_for_the_backend(monkeypatch, opt_in_unset, order):
    """One rule for every order: with the flag unset the pin is asked for before the graph is lowered. A graph
    that ``validate()`` or ``build_operation_graph()`` lowered first, or that holds a node the family's python
    validation does not cover, declines with a typed error naming the order; the lowering is left as it is and
    the graph still plans on the backend's list. A graph the backend built and has no engine for stays lowered
    when ``create_execution_plans()`` refuses it, and declines the same way."""
    from cudnn import cudnnGraphNotSupportedError

    _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch, no_engine=order == "a_refused_plan_list")
    _, pin_id = _declared_pin()
    g = pygraph()
    C = g.matmul(torch.randn(2, 3), torch.randn(3, 2), name="mm")
    if order == "uncovered_node":
        g.slice(C, [slice(0, 1), slice(0, 2)])
    else:
        g.validate()
        if order == "build_operation_graph":
            g.build_operation_graph()
        elif order == "a_refused_plan_list":
            with pytest.raises(cudnnGraphNotSupportedError, match="No valid engine configs"):
                g.create_execution_plans()
            assert g._lowered_graph is lowered[0], "the backend built the graph: it stays lowered"
            refused = list(lowered[0].calls)
            assert refused[:2] == ["validate", "build_operation_graph"] and "create_execution_plans" in refused
    with pytest.raises(cudnnGraphNotSupportedError, match="not lowered for the backend") as declined:
        g.create_execution_plan(pin_id)
    assert f"engine_id {pin_id}" in str(declined.value) and "before validate()" in str(declined.value)
    assert len(lowered) == 1 and g._lowered_graph is lowered[0]
    assert _state(g) == {**_UNPLANNED, "validated": True, "lowered": True, "frozen": True} and g._pinned_engines == []
    if order == "a_refused_plan_list":
        assert lowered[0].calls == refused, "the declined pin asked the backend nothing"
        return
    assert lowered[0].calls == (["validate", "build_operation_graph"] if order == "build_operation_graph" else ["validate"])
    g.create_execution_plans()
    assert g.plans and all(is_backend_engine(cfg.engine_id) for cfg in g.plans), _plan_names(g)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("not_lowered_after", ["validate", "build_operation_graph", "a_refused_plan_build"])
def test_declared_pin_resolves_on_a_validated_graph_that_is_not_lowered(monkeypatch, opt_in_unset, not_lowered_after):
    """The rule is the lowering, not the calls made before the pin. A graph of the family that the backend has
    no lowering for stays unlowered through ``validate()`` and ``build_operation_graph()``, and
    ``create_execution_plans()`` drops the lowering of a graph the backend could not build. The pin resolves on
    each: the graph keeps the validation it has, the pin lowers nothing, and the state is a pin-first graph's."""
    from cudnn import cudnnGraphNotSupportedError

    _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch, unbuildable=True)
    _, pin_id = _declared_pin()
    if not_lowered_after == "a_refused_plan_build":
        make = _matmul_graph
        g = make()
        g.validate()
        assert g._lowered_graph is lowered[0], "validate() lowered it"
        with pytest.raises(cudnnGraphNotSupportedError, match="cannot build this operation graph"):
            g.create_execution_plans()
    else:
        make = _unlowerable_matmul_graph
        g = make()
        g.validate()
        if not_lowered_after == "build_operation_graph":
            g.build_operation_graph()
        assert lowered == []
    assert _state(g) == {**_UNPLANNED, "validated": True, "frozen": not_lowered_after == "a_refused_plan_build"}
    seen = len(lowered)
    g.create_execution_plan(pin_id)
    assert _state(g) == _state(make().create_execution_plan(pin_id))
    assert _state(g)["plans"] == [(pin_id, None)] and _state(g)["candidates"] == ["frost_gemm"] and not _state(g)["lowered"]
    assert len(lowered) == seen, "the pin lowers nothing"


@pytest.mark.cpu_only_test
def test_restoring_a_declared_pin_needs_the_opt_in_flag(monkeypatch):
    """``deserialize()`` validates the graph before it replays the plan, so with the flag unset the record of a
    declared pin declines by the same rule and the receiving graph stays empty; with the flag set it restores."""
    from cudnn import cudnnGraphNotSupportedError
    from cudnn.engines import manifest

    _slot_engines(monkeypatch)
    _scripted_lowering(monkeypatch)
    _, pin_id = _declared_pin()
    monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)
    g = _matmul_graph()
    g.create_execution_plan(pin_id).build_plans()
    record = g.serialize(as_bytes=True, include_kernels=False)

    restored = pygraph()
    with pytest.raises(cudnnGraphNotSupportedError, match="not lowered for the backend"):
        restored.deserialize(record)
    assert restored.nodes == [] and restored.plans == [] and restored._lowered_graph is None

    monkeypatch.setenv(manifest._ENABLE_ENV, "1")
    restored.deserialize(record)
    assert restored.selected_engine.name == "frost_gemm" and [cfg.engine_id for cfg in restored.plans] == [pin_id]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "request_kind",
    ["sibling_without_its_note", "no_such_slot", "another_familys_id", "another_familys_graph", "no_family", "beside_a_note", "beside_another_note"],
)
def test_requests_the_declaration_does_not_cover_decline_as_before(monkeypatch, opt_in_unset, request_kind):
    """Everything but the declaring slot's id on a graph of its own family that selects no numerical note keeps
    the answer it had: the same error at ``create_execution_plan``, after the same validation, with no engine of
    a gated slot constructed. A numerical note names its own engine, so the pin beside it is not honoured."""
    from cudnn import numerical_note
    from cudnn.engines import manifest

    built = _slot_engines(monkeypatch)
    lowered = _scripted_lowering(monkeypatch)
    family, pin_id = _declared_pin()
    conv = _family("frost_conv_fprop")
    g = pygraph()
    if request_kind == "another_familys_graph":
        g.conv_fprop(torch.randn(1, 4, 5, 5), torch.randn(4, 4, 3, 3), padding=[1, 1], stride=[1, 1], dilation=[1, 1])
    elif request_kind == "no_family":
        g.relu(torch.randn(4, 8))
    else:
        g.matmul(torch.randn(2, 3), torch.randn(3, 2), name="mm")
    engine_id = {
        "sibling_without_its_note": family.engine_id + family.slots["batch_invariant_gemm"].slot,
        "no_such_slot": family.engine_id + FAMILY_BLOCK - 1,
        "another_familys_id": conv.engine_id,
    }.get(request_kind, pin_id)
    if request_kind == "beside_a_note":
        g.select_numeric_notes([numerical_note.BATCH_INVARIANT])
        built.clear()
    elif request_kind == "beside_another_note":
        g.select_numeric_notes([numerical_note.TENSOR_CORE])
    assert manifest.declared_pin_engine(engine_id, g) is None and manifest.declared_pin_engine(engine_id, None) is None
    with pytest.raises(ValueError, match=f"no python engine on this graph owns engine_id {engine_id}"):
        g.create_execution_plan(engine_id)
    assert g.plans == [] and g._pinned_engines == []
    if request_kind == "beside_a_note":
        assert [engine.name for engine in g._candidate_engines()] == ["batch_invariant_gemm"] and lowered == [] and not g._frozen
        assert built == [(family.name, {"batch_invariant_gemm": family.engine_id + family.slots["batch_invariant_gemm"].slot})]
    else:
        assert g._candidate_engines() == [] and len(lowered) == 1 and g._frozen, "validated on the backend, as before"
        assert built == []


@pytest.mark.cpu_only_test
def test_undeclared_opt_in_slots_are_not_resolved_by_id(monkeypatch, opt_in_unset):
    """The declaration is per slot. Every other gated slot of the table answers None to the declared-pin read and
    to the shared id lookup, on a graph of the declaring family as well as without one."""
    from cudnn.engines import manifest

    built = _slot_engines(monkeypatch)
    g = _matmul_graph()
    gated = [f.engine_id + s.slot for f in manifest.MANIFEST for s in f.slots.values() if s.opt_in and not s.pin_without_opt_in]
    assert len(gated) > 1
    for engine_id in gated:
        assert manifest.declared_pin_engine(engine_id, g) is None and manifest.declared_pin_engine(engine_id, None) is None
        assert manifest.engine_for_id(engine_id, g) is None and manifest.engine_for_id(engine_id) is None
    assert built == []
