# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small-dense fprop: fixed immutable X/W/bias/residual, one Y, caller scratch.

No backward API or determinism mode. Explicit schedules cover replay and batch
invariance; automatic selection preserves the sample across batch sizes.
"""

import pytest
from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS
import torch
import cudnn
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from small_dense_test_utils import DTYPES, bindings, build_small_dense, check, declarations, reference, require_config, small_dense_runtime, workspace
from small_dense_test_utils import (
    config_id,
    TREE_ROWS16_LOAD4,
    TREE_ROWS16_LOAD8,
    DIRECT_ROWS16_BLOCK64,
    VECTORIZED_ROWS32_LOAD8,
    SPLIT16_LOAD1,
    SPLIT8_LOAD2,
    POINTWISE_ROWS16_LOAD4,
    graph_for,
)


def run(graph, handle, inputs, scratch):
    tensors = declarations(graph)
    before = snapshot({str(i): value for i, value in enumerate(inputs)})
    output = tensors[-1]
    y = torch.empty_strided(output.dim, output.stride, dtype=inputs[0].dtype, device=inputs[0].device).fill_(float("nan"))
    pack = dict(zip(tensors, (*inputs, y)))
    expected = reference(graph, pack)
    graph.execute(pack, scratch, handle=handle)
    check(y, expected)
    assert_bitwise({str(i): value for i, value in enumerate(inputs)}, before, "input immutability")
    return {"y": y}


@pytest.mark.L0
@pytest.mark.parametrize(
    "config,geometry",
    [
        pytest.param(TREE_ROWS16_LOAD8, dict(co=16, r=3, pad=1), id=config_id(TREE_ROWS16_LOAD8) + "-n2-ci256-co16-7x9-r3-p1"),
        pytest.param(POINTWISE_ROWS16_LOAD4, dict(co=24, r=1, pad=0), id=config_id(POINTWISE_ROWS16_LOAD4) + "-n2-ci256-co24-7x9-r1-p0"),
        pytest.param(SPLIT16_LOAD1, dict(co=24, r=3, pad=1), id=config_id(SPLIT16_LOAD1) + "-n2-ci256-co24-7x9-r3-p1"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
def test_golden(monkeypatch, cudnn_handle, small_dense_runtime, config, geometry, dtype):
    # Keep one small case per module that leads automatic routing. Other
    # configurations retain replay and batch coverage without saved hashes.
    require_config(config)
    graph = build_small_dense(
        monkeypatch, handle=cudnn_handle, config=config, dtype=dtype, n=2, ci=256, h=7, w=9, suffix=("bias", "residual", "relu"), **geometry
    )
    pack, _ = bindings(graph)
    tensors = declarations(graph)
    inputs = tuple(pack[tensor] for tensor in tensors[:-1])
    output = assert_replays(lambda: run(graph, cudnn_handle, inputs, workspace(graph)), repeats=8)
    input_names = {tensor.name: value for tensor, value in zip(tensors[:-1], inputs)}
    dtype_name = "fp16" if inputs[0].dtype == torch.float16 else "bf16"
    assert_golden(f"conv-small-dense-{config_id(config)}-{dtype_name}", input_names, output)


@pytest.mark.L1
@pytest.mark.parametrize("config", ADMITTED_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
def test_every_config_replays(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype):
    require_config(config)
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, config=config, dtype=dtype, suffix=("bias", "residual", "relu"))
    pack, _ = bindings(graph)
    inputs = tuple(pack.values())[:-1]
    # assert_replays supplies concurrent unrelated work. Each call owns fresh
    # output and scratch storage while preserving identical operand bytes.
    assert_replays(lambda: run(graph, cudnn_handle, inputs, workspace(graph)), repeats=8)


@pytest.mark.L1
@pytest.mark.parametrize(
    "config", [TREE_ROWS16_LOAD4, DIRECT_ROWS16_BLOCK64, VECTORIZED_ROWS32_LOAD8, SPLIT16_LOAD1, SPLIT8_LOAD2, POINTWISE_ROWS16_LOAD4], ids=config_id
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_invariance(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype):
    require_config(config)
    shape = dict(config=config, dtype=dtype, h=13, w=15, co=24, suffix=("bias", "residual", "relu"))
    pool_graph = build_small_dense(monkeypatch, handle=cudnn_handle, n=8, **shape)
    pack, _ = bindings(pool_graph)
    tensors = declarations(pool_graph)
    source = tuple(pack.values())[:-1]
    before = snapshot({str(i): value for i, value in enumerate(source)})
    plans = {8: pool_graph}

    def selected(indices, changed_neighbors=False):
        n = len(indices)
        if n not in plans:
            plans[n] = build_small_dense(monkeypatch, handle=cudnn_handle, n=n, **shape)
        inputs = []
        for tensor, value in zip(tensors[:-1], source):
            if tensor.name in ("image", "residual"):
                value = value[indices].contiguous(memory_format=torch.channels_last)
                if changed_neighbors:
                    value[1:].neg_()
            inputs.append(value)
        return snapshot(run(plans[n], cudnn_handle, inputs, workspace(plans[n])))

    alone = selected([0])
    for indices in ([0, 1], [0, 1, 2, 3], list(range(8)), [3, 2, 1, 0], [0, 1, 0, 2]):
        result = selected(indices)
        for position, original in enumerate(indices):
            if original == 0:
                assert_bitwise({"y": result["y"][position : position + 1]}, alone, f"batch {indices}, target {position}")
    changed = selected([0, 1, 2, 3], changed_neighbors=True)
    assert_bitwise({"y": changed["y"][:1]}, alone, "changed neighbors")
    assert_bitwise({str(i): value for i, value in enumerate(source)}, before, "source immutability")


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
def test_automatic_batch_invariance_across_dispatch_boundary(monkeypatch, cudnn_handle, small_dense_runtime, dtype):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 7)):
        pytest.skip("automatic small-dense placement is qualified on SM100/107")
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    geometry = dict(ci=256, co=64, h=8, w=8, r=1, dtype=dtype)
    pool = graph_for(n=8, **geometry)
    pack, _ = bindings(pool)
    source = {tensor.name: pack[tensor] for tensor in declarations(pool)[:-1]}
    before = snapshot(source)
    outputs, identities = [], []
    for n in (1, 8):
        graph = graph_for(n=n, **geometry)
        graph._handle = cudnn_handle
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        graph.check_support()
        graph.build_plans()
        assert graph.selected_engine is not None and graph.selected_engine.name == "conv_small_dense", "automatic regression must exercise the small-dense path"
        identities.append(graph.get_engine_and_knobs_at_index(graph._plan_index))
        inputs = tuple(
            source[tensor.name][:n].contiguous(memory_format=torch.channels_last) if tensor.name == "image" else source[tensor.name]
            for tensor in declarations(graph)[:-1]
        )
        outputs.append(snapshot(run(graph, cudnn_handle, inputs, workspace(graph))))
    assert identities[0] == identities[1], "batch size changed the selected numerical schedule"
    assert_bitwise({"y": outputs[1]["y"][:1]}, outputs[0], "automatic N1 versus N8")
    assert_bitwise(source, before, "source immutability")
