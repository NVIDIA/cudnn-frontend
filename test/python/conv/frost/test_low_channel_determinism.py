# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-plan forward bytes with immutable X/W/bias and one output; no backward.

Different reduction algorithms need not agree byte for byte. Each public knob
record must replay and preserve a sample when its batch neighbors change.
"""

import math

import cudnn
import pytest
import torch

from cudnn.conv.frost.low_channel_configs import CATALOG, PREFETCH, WINDOW, TCGEN_FLAT, TCGEN_ROW, SCHEMA
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from low_channel_test_utils import ROWPAD, bindings, build_low_channel, check, config_id, reference, require_lane
from warm_stress import StressCase, assert_warm_stress

DTYPES = [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16]
LEADING_CONFIGS = [PREFETCH, WINDOW, TCGEN_FLAT, TCGEN_ROW]
GOLDEN_CONFIGS = [PREFETCH, WINDOW, TCGEN_FLAT, ROWPAD]


@pytest.fixture(autouse=True)
def low_channel_runtime(cudnn_handle):
    require_lane()
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        yield
    finally:
        cudnn.set_stream(cudnn_handle, previous)


def _plan(monkeypatch, handle, config, **shape):
    knobs = None if config is None else SCHEMA.to_knobs(config)
    graph = build_low_channel(monkeypatch, handle=handle, knobs=knobs, **shape)
    if knobs is not None:
        assert graph.get_engine_and_knobs_at_index(0)[1] == knobs
    return graph


def _run(graph, handle, operands, expected):
    tensors = sorted((t for t in graph.tensors.values() if not t.is_virtual), key=lambda t: t.uid)
    before = snapshot(operands)
    x = operands["x"]
    y = torch.empty_strided(tensors[-1].dim, tensors[-1].stride, device=x.device, dtype=x.dtype).fill_(float("nan"))
    graph.execute(dict(zip(tensors, (*operands.values(), y))), None, handle=handle)
    check(y, expected)
    assert_bitwise(operands, before, "input immutability")
    return {"y": y}


def _inputs(graph):
    pack, expected = bindings(graph)
    values = list(pack.values())
    return dict(zip(("x", "w", "bias"), values[:-1])), expected


def _replay(monkeypatch, handle, config, dtype, **shape):
    graph = _plan(monkeypatch, handle, config, dtype=dtype, **shape)
    operands, expected = _inputs(graph)
    output = assert_replays(lambda: _run(graph, handle, operands, expected))
    return operands, output


@pytest.mark.L1
@pytest.mark.parametrize("config", CATALOG, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
@pytest.mark.parametrize("suffix", [(), ("bias", "relu")], ids=["n2-ci4-co16-h33-w35-plain", "n2-ci4-co16-h33-w35-bias-relu"])
def test_every_config_replays(monkeypatch, cudnn_handle, config, dtype, suffix):
    _replay(monkeypatch, cudnn_handle, config, dtype, n=2, ci=4, co=16, h=33, w=35, suffix=suffix)


def _batch_checks(monkeypatch, handle, config, dtype, **shape):
    pad, stride, suffix = shape["pad"], shape["stride"], shape["suffix"]
    graph = _plan(monkeypatch, handle, config, n=32, dtype=dtype, **shape)
    operands, expected = _inputs(graph)
    original = snapshot(operands)
    plans = {32: graph}

    def run(indices, changed_neighbors=False):
        if len(indices) not in plans:
            plans[len(indices)] = _plan(monkeypatch, handle, config, n=len(indices), dtype=dtype, **shape)
            if config is None:
                assert plans[len(indices)].get_engine_and_knobs_at_index(0) == graph.get_engine_and_knobs_at_index(0)
        selected = dict(operands)
        selected["x"] = operands["x"][indices].contiguous(memory_format=torch.channels_last)
        want = expected[indices].clone()
        if changed_neighbors:
            selected["x"][1:].neg_()
            # Recompute the nonlinear epilogue after changing neighbors.
            want = reference(selected["x"], selected["w"], want.shape, (pad, pad), (stride, stride))
            if "bias" in selected:
                want = want.float() + selected["bias"].float()
            if "relu" in suffix:
                want = want.clamp_min(0)
        actual = snapshot(_run(plans[len(indices)], handle, selected, want))
        assert_bitwise(operands, original, "source pool immutability")
        return actual

    alone = run([0])
    for indices in ([0, 1], [0, 1, 2, 3], list(range(8)), list(range(9)), list(range(32)), [3, 2, 1, 0], [0, 1, 0, 2]):
        actual = run(indices)
        for position, source in enumerate(indices):
            if source == 0:
                assert_bitwise({"y": actual["y"][position : position + 1]}, alone, f"batch {indices}, target {position}")
    changed = run([0, 1, 2, 3], changed_neighbors=True)
    assert_bitwise({"y": changed["y"][:1]}, alone, "changed neighbors")


@pytest.mark.parametrize(
    "config", [pytest.param(c, marks=pytest.mark.L0 if c is None or c in LEADING_CONFIGS else pytest.mark.L1) for c in [*CATALOG, None]], ids=config_id
)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
@pytest.mark.parametrize(
    "shape",
    [
        dict(ci=4, co=16, h=33, w=35, r=3, stride=1, pad=1, suffix=()),
        dict(ci=16, co=32, h=73, w=75, r=7, stride=2, pad=0, suffix=("bias", "relu")),
    ],
    ids=["ci4-co16-h33-w35-r3-s1-plain", "ci16-co32-h73-w75-r7-s2-bias-relu"],
)
def test_batch_invariance(monkeypatch, cudnn_handle, config, dtype, shape):
    # The 7x7 output has 1190 positions per sample: batching 32 crosses the
    # selector's former total-output threshold while one sample stays below it.
    _batch_checks(monkeypatch, cudnn_handle, config, dtype, **shape)


@pytest.mark.L0
@pytest.mark.parametrize("config", [TCGEN_ROW, None], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16-ci16-co64-h65-w67-r7-s1", "fprop-bf16-ci16-co64-h65-w67-r7-s1"])
def test_partial_row_batch_invariance(monkeypatch, cudnn_handle, config, dtype):
    # Co64 and Ci16 make the automatic pinned engine choose the row-local
    # path. Wo=61 leaves a partial 128-wide tile in every output row.
    _batch_checks(monkeypatch, cudnn_handle, config, dtype, ci=16, co=64, h=65, w=67, r=7, stride=1, pad=0, suffix=("bias", "relu"))


@pytest.mark.L0
@pytest.mark.parametrize("config", GOLDEN_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16-n2-ci4-co16-h33-w35", "fprop-bf16-n2-ci4-co16-h33-w35"])
def test_golden(monkeypatch, cudnn_handle, config, dtype):
    inputs, output = _replay(monkeypatch, cudnn_handle, config, dtype, n=2, ci=4, co=16, h=33, w=35, suffix=("bias", "relu"))
    name = "fp16" if dtype == cudnn.data_type.HALF else "bf16"
    assert_golden(f"conv-low-channel-{config_id(config)}-{name}", inputs, output)


@pytest.mark.gpu_exclusive(own_device=True)
@pytest.mark.L0
@pytest.mark.parametrize("config", [TCGEN_FLAT, TCGEN_ROW], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16-n32-ci8-co16-h65-w67", "fprop-bf16-n32-ci8-co16-h65-w67"])
def test_warm_stage_refill(monkeypatch, cudnn_handle, config, dtype):
    # Register-MMA variants use shared memory only once for the final output.
    # tcgen05 variants refill the operand stage for each reduction tile.
    graph = _plan(monkeypatch, cudnn_handle, config, dtype=dtype, n=32, ci=8, co=16, h=65, w=67)
    pack, expected = bindings(graph)
    y = list(pack.values())[-1]
    before = snapshot(dict(zip(("x", "w"), list(pack.values())[:-1])))
    _, _, ho, wo = y.shape
    rows = 32 * ho * wo
    blocks = math.ceil(wo / config.get("tile_m")) * 32 * ho if config.get("row") else math.ceil(rows / config.get("tile_m"))
    blocks *= math.ceil(16 / config.get("tile_n"))
    assert blocks > 2 * torch.cuda.get_device_properties(0).multi_processor_count

    def launch():
        graph.execute(pack, None, handle=cudnn_handle)

    for _ in range(2):
        y.fill_(float("nan"))
        launch()
        check(y, expected)
    try:
        assert_warm_stress(
            StressCase(
                f"conv-low-channel-{config_id(config)}-{dtype.name}",
                launch,
                {"y": y.permute(0, 2, 3, 1)},
                blocks,
                math.ceil(3 * 3 * 8 / (config.get("tile_k") // 2)) - 1,
            )
        )
    finally:
        check(y, expected)
        assert_bitwise(dict(zip(("x", "w"), list(pack.values())[:-1])), before, "warm input immutability")
