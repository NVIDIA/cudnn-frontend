# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import cudnn

from cudnn.conv.frost.low_channel_configs import SCHEMA, TCGEN_FLAT
from low_channel_test_utils import FAMILY, REGISTER_MMA, bindings, build_low_channel, check, config_id, require_lane
from conv_family_test_utils import assert_resource_contract, assert_capture_replay, assert_persistent_reload
from conv_family_test_utils import assert_context_rejected, assert_handleless_replay, assert_aligned_binding
from test_shared_engine import resource_detector

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def low_channel_lane():
    require_lane()


@pytest.fixture(params=[REGISTER_MMA, TCGEN_FLAT], ids=config_id)
def knobs(request):
    return SCHEMA.to_knobs(request.param)


@pytest.fixture(params=[(), ("bias", "relu")], ids=["plain", "bias-relu"])
def suffix(request):
    return request.param


@pytest.fixture(params=[cudnn.data_type.HALF, cudnn.data_type.BFLOAT16], ids=["fp16", "bf16"])
def dtype(request):
    return request.param


@pytest.fixture
def caller_handle(cudnn_handle):
    previous = cudnn.get_stream(cudnn_handle)
    try:
        yield cudnn_handle
    finally:
        cudnn.set_stream(cudnn_handle, previous)


def test_build_and_execute_own_no_device_memory(monkeypatch, caller_handle, knobs, suffix, dtype):
    graph = assert_resource_contract(FAMILY, monkeypatch, caller_handle, build_kwargs=dict(knobs=knobs, dtype=dtype, suffix=suffix), seed=208811)
    assert graph.get_workspace_size() == 0
    # The shared check guards one warm execute; retain three guarded launches.
    pack, expected = bindings(graph)
    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    with resource_detector(monkeypatch):
        for _ in range(2):
            graph.execute(pack, None, handle=caller_handle)
    check(list(pack.values())[-1], expected)


@pytest.mark.parametrize("raw_default", [False, True])
def test_caller_stream_fresh_bindings_and_changed_input_capture(monkeypatch, caller_handle, knobs, raw_default, suffix, dtype):
    assert_capture_replay(
        FAMILY,
        monkeypatch,
        caller_handle,
        raw_default,
        build_kwargs=dict(knobs=knobs, dtype=dtype, suffix=suffix),
        seeds=(208821, 208831, 208841),
    )


def test_replan_loads_persistent_artifact(monkeypatch, caller_handle, knobs, tmp_path, suffix, dtype):
    assert_persistent_reload(
        FAMILY,
        monkeypatch,
        caller_handle,
        tmp_path,
        build_kwargs=dict(knobs=knobs, dtype=dtype, h=37, w=41, suffix=suffix),
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_epilogue_cache_separation(monkeypatch, caller_handle, knobs, tmp_path, reverse, dtype):
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    suffixes = [(), ("bias",), ("relu",), ("bias", "relu")]
    if reverse:
        suffixes.reverse()
    graphs = [build_low_channel(monkeypatch, knobs=knobs, dtype=dtype, suffix=suffix) for suffix in suffixes]
    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    for graph in graphs + graphs[::-1]:
        pack, expected = bindings(graph)
        graph.execute(pack, None, handle=caller_handle)
        check(list(pack.values())[-1], expected)


def _forbid_compiled_launch(monkeypatch):
    from cudnn.frost import compiled_cache

    def forbidden(*args):
        pytest.fail("invalid binding reached compiled launch")

    monkeypatch.setattr(compiled_cache, "compile_cached", lambda *args, **kwargs: forbidden)


@pytest.mark.parametrize("slot", [0, 1, 2, 3], ids=["x", "w", "bias", "y"])
def test_each_binding_checks_sixteen_byte_alignment(monkeypatch, caller_handle, knobs, dtype, slot):
    _forbid_compiled_launch(monkeypatch)
    assert_aligned_binding(FAMILY, monkeypatch, caller_handle, slot, build_kwargs=dict(knobs=knobs, dtype=dtype, suffix=("bias", "relu")))


def test_output_aliasing_input_is_rejected_before_launch(monkeypatch, caller_handle, knobs, dtype):
    _forbid_compiled_launch(monkeypatch)
    graph = build_low_channel(monkeypatch, knobs=knobs, dtype=dtype, ci=16, co=16)
    pack, _ = bindings(graph)
    tensors = list(pack)
    pack[tensors[-1]] = pack[tensors[0]]
    with pytest.raises(ValueError, match="overlaps"):
        graph.execute(pack, None, handle=caller_handle)


def test_graph_rejects_unused_context_before_launch(monkeypatch, knobs, dtype, suffix):
    assert_context_rejected(FAMILY, monkeypatch, build_kwargs=dict(knobs=knobs, dtype=dtype, suffix=suffix))


def test_handleless_graph_uses_current_stream_and_replays_new_inputs(monkeypatch, knobs, dtype, suffix):
    assert_handleless_replay(FAMILY, monkeypatch, build_kwargs=dict(knobs=knobs, dtype=dtype, suffix=suffix), seeds=(208821, 208831))
