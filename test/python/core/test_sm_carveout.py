# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A graph's ``sm_count`` is honored or declined by every python engine, never ignored.

``sm_count < device SMs`` reserves SMs for other work (e.g. NCCL overlapping compute). The
backend declines each engine that cannot keep to the budget; a python engine does the same
unless it declares ``honors_sm_count``.
"""

import pytest

torch = pytest.importorskip("torch")

import cudnn
from cudnn._pygraph import pygraph
from cudnn.engines import BaseEngine
from cudnn.engines.base import sm_carveout
from cudnn.engines.engine_ids import PYTHON_ENGINE_ID_BASE

pytestmark = [pytest.mark.L0, pytest.mark.skipif(not torch.cuda.is_available(), reason="sm_count is judged against the device")]

_FAKE = PYTHON_ENGINE_ID_BASE + 9_000


def _offer(monkeypatch, *engines):
    """Make ``engines`` the manifest's answer for a matmul graph (the path production uses)."""
    from cudnn.engines import manifest

    family = manifest.EngineFamily(
        _FAKE, "carveout_family", __name__, "unused_factory", slots={e.name: manifest.EngineSlot(e.engine_id - _FAKE) for e in engines}
    )
    monkeypatch.setattr(manifest, "MANIFEST", (family,))
    monkeypatch.setattr(manifest, "_ANCHOR_NODE_TO_FAMILY", {"MATMUL": "carveout_family"})
    monkeypatch.setattr(manifest, "instantiate", lambda fam, ids: [e for e in engines if e.name in ids])


class _Ignores(BaseEngine):
    name = "ignores_sm_count"
    engine_id = _FAKE + 1

    def execute(self, graph, tensor_data, ctx=None):
        pass


class _Honors(_Ignores):
    name = "honors_sm_count"
    engine_id = _FAKE + 2
    honors_sm_count = True


def _device_sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _graph(sm_count):
    g = pygraph(sm_count=sm_count)
    g.matmul(g.tensor(dim=[4, 8], name="A"), g.tensor(dim=[8, 4], name="B"), name="mm")
    return g


def _offered(g):
    from cudnn.engines import heuristics

    return {p.engine_id for p in heuristics.rank(g, g._candidate_engines(), [])}


@pytest.mark.parametrize("fraction", ["half", "one_short"])
def test_a_carveout_declines_an_engine_that_does_not_honor_it(monkeypatch, fraction):
    sms = _device_sms()
    budget = sms // 2 if fraction == "half" else sms - 1
    _offer(monkeypatch, _Ignores(), _Honors())
    g = _graph(budget)
    assert sm_carveout(g) == (budget, sms)
    assert _offered(g) == {_Honors.engine_id}

    from cudnn.engines.heuristics import decline_reasons

    declined, accepted = decline_reasons(g._candidate_engines(), g)
    assert accepted == [_Honors.name]
    assert "sm_count" in declined[_Ignores.name]


@pytest.mark.parametrize("sm_count", ["unset", 0, "device", "over"])
def test_no_carveout_leaves_every_engine_offered(monkeypatch, sm_count):
    sms = _device_sms()
    value = {"unset": None, "device": sms, "over": sms + 64}.get(sm_count, sm_count)
    _offer(monkeypatch, _Ignores(), _Honors())
    g = _graph(value)
    assert sm_carveout(g) is None
    assert _offered(g) == {_Ignores.engine_id, _Honors.engine_id}


def test_a_negative_sm_count_is_declined_even_by_an_honoring_engine(monkeypatch):
    _offer(monkeypatch, _Honors())
    assert _offered(_graph(-1)) == set()


def test_an_explicitly_appended_plan_does_not_build_under_a_carveout(monkeypatch):
    """The build backstop: an entry that skipped the ranking (appended, deserialized) still declines."""
    _offer(monkeypatch, _Ignores())
    g = _graph(_device_sms() // 2)
    g.create_execution_plan(_Ignores.engine_id)
    g.select_plan(0)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="sm_count"):
        g.build_plans()


def test_the_no_plan_explanation_judges_the_device_the_ranking_judged(monkeypatch):
    """The explanation re-runs the declines in the planning scope: a budget that reserves SMs only on the graph's
    handle device must be named as the reason, not reported as an engine that accepted the graph."""
    import cudnn.engines.base as base
    from cudnn.frost.device import build_scope_device

    real = base.sm_carveout
    monkeypatch.setattr(base, "sm_carveout", lambda g: real(g) if build_scope_device() is not None else None)
    _offer(monkeypatch, _Ignores())
    g = pygraph(handle=cudnn.create_handle(), sm_count=_device_sms() // 2)
    g.matmul(g.tensor(dim=[4, 8], name="A"), g.tensor(dim=[8, 4], name="B"), name="mm")
    monkeypatch.setattr(g, "backend_plan_entries", lambda: [])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as raised:
        g.create_execution_plans()
    message = str(raised.value)
    assert f"{_Ignores.name}: sm_count=" in message
    assert "accepted the graph" not in message
