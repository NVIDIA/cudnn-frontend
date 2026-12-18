# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import cudnn
from depthwise_test_utils import FAMILY
from conv_family_test_utils import (
    assert_aligned_binding,
    assert_capture_replay,
    assert_context_rejected,
    assert_handleless_replay,
    assert_persistent_reload,
    assert_resolved_stream,
    assert_resource_contract,
)
from test_depthwise_numerics import depthwise_lane

pytestmark = pytest.mark.L0


@pytest.fixture
def caller_handle(cudnn_handle):
    previous = cudnn.get_stream(cudnn_handle)
    try:
        yield cudnn_handle
    finally:
        cudnn.set_stream(cudnn_handle, previous)


def test_build_and_execute_own_no_device_memory(monkeypatch, caller_handle):
    # The caller owns the handle; a fresh process must not lazily create the
    # generic backend-lowering handle inside the depthwise build detector.
    graph = assert_resource_contract(FAMILY, monkeypatch, caller_handle)
    assert graph.get_workspace_size() == 0


@pytest.mark.parametrize("raw_default", [False, True])
def test_caller_stream_and_new_input_capture_replay(monkeypatch, caller_handle, raw_default):
    assert_capture_replay(FAMILY, monkeypatch, caller_handle, raw_default, gc_during_capture=True)


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_each_binding_checks_sixteen_byte_alignment(monkeypatch, caller_handle, slot):
    assert_aligned_binding(FAMILY, monkeypatch, caller_handle, slot)


@pytest.mark.parametrize("stream", [None, 0, 17])
def test_plan_requires_a_resolved_stream(stream):
    assert_resolved_stream(FAMILY, stream)


def test_graph_rejects_unused_context_before_depthwise_launch(monkeypatch):
    assert_context_rejected(FAMILY, monkeypatch)


def test_handleless_graph_uses_current_stream_and_replays_new_inputs(monkeypatch):
    assert_handleless_replay(FAMILY, monkeypatch)


def test_replan_loads_persistent_artifact(monkeypatch, caller_handle, tmp_path):
    assert_persistent_reload(FAMILY, monkeypatch, caller_handle, tmp_path, build_kwargs=dict(h=13, w=17))
