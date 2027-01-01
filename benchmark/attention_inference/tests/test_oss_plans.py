# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("cudnn")


class SpyGraph:
    """The plan-selection surface _collect_oss_plans uses; execute() runs the selected plan, as pygraph does."""

    def __init__(self, names, declines=()):
        self.names, self.declines, self.calls = names, set(declines), []
        self._plan_index = 0

    def get_execution_plan_count(self):
        return len(self.names)

    def get_plan_name_at_index(self, index):
        return self.names[index]

    def build_plan_at_index(self, index):
        if index in self.declines:
            raise NotImplementedError("declined")
        self._plan_index = index

    def get_workspace_size_plan_at_index(self, index):
        return 0

    def execute(self):
        self.calls.append(("default", self.names[self._plan_index]))

    def execute_plan_at_index(self, variant_pack, workspace, index, handle=None):
        self.calls.append(("indexed", self.names[index]))


@pytest.fixture
def bench(monkeypatch):
    from benchmark.attention_inference import benchmark_single_attention as bench

    monkeypatch.setattr(bench, "OSS_PLANS", [])
    monkeypatch.setattr(bench, "HOST", {})
    monkeypatch.setattr(bench.torch, "empty", lambda *a, **k: None)
    return bench


def _collect(bench, graph, k):
    bench._collect_oss_plans(SimpleNamespace(oss_plans=k), graph, variant_pack={}, handle=None)
    return [key for key, _ in bench.OSS_PLANS]


@pytest.mark.L0
def test_collecting_oss_plans_keeps_the_default_plan_selected(bench):
    graph = SpyGraph(["A", "B"])
    graph.execute()
    assert _collect(bench, graph, 2) == ["A", "B"]
    graph.execute()
    for _, run in bench.OSS_PLANS:
        run()
    assert graph.calls == [("default", "A"), ("default", "A"), ("indexed", "A"), ("indexed", "B")]


@pytest.mark.L0
def test_a_declining_oss_plan_is_recorded_and_the_rest_are_still_timed(bench):
    graph = SpyGraph(["A", "B", "C"], declines={1})
    assert _collect(bench, graph, 3) == ["A", "C"]
    assert list(bench.HOST["oss_plan_errors"]) == ["B"]
    assert graph._plan_index == 0
