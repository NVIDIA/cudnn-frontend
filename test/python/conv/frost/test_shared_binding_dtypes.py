# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared binding byte ranges follow the declaration, independently of a kernel."""

from types import SimpleNamespace
from dataclasses import replace
from math import prod

import cudnn
import pytest

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("role", ["bias", "residual"])
@pytest.mark.parametrize("case", ["valid", "short", "overlap"])
def test_epilogue_bindings_use_their_declared_byte_spans(monkeypatch, role, case):
    from cudnn.conv.frost import engine_base
    from cudnn.conv.frost.fprop_heuristics import analyze_facts
    from cudnn.engines.base import ExecutionContext
    from shared_engine_utils import make_graph

    graph = make_graph(suffix=("bias", "residual"))
    graph.nodes[1].inputs["IN_1"].set_data_type(cudnn.data_type.FLOAT)
    graph.nodes[2].inputs["IN_1"].set_data_type(cudnn.data_type.DOUBLE)
    facts = analyze_facts(graph).require_2d()
    tensors = facts.bindings
    pointers = [0x100000 + 0x10000 * i for i in range(len(tensors))]
    names = ("float16", "float16", "float32", "float64", "float16")
    spans = [prod(t.dim) * width for t, width in zip(tensors, (2, 2, 4, 8, 2))]
    target = 2 if role == "bias" else 3
    # The final byte lies beyond an incorrectly inferred half-precision span.
    scratch = pointers[target] + spans[target] - 1 if case == "overlap" else 0
    if case == "short":
        spans[target] -= 1
    operands = [SimpleNamespace(shape=t.dim, dtype=name, stride=lambda t=t: t.stride) for t, name in zip(tensors, names)]
    pack = SimpleNamespace(
        overridden=False,
        index_of={t.uid: i for i, t in enumerate(tensors)}.__getitem__,
        native=SimpleNamespace(pointer=pointers.__getitem__),
        observed_bytes=spans.__getitem__,
        observed_device=lambda slot: (2, 0),
        operands=lambda indices: [operands[i] for i in indices],
        workspace=scratch,
    )
    monkeypatch.setattr(engine_base, "current_device", lambda: 0)
    launches = []
    plan = engine_base.ConvFamilyPlan("epilogue fixture", lambda *args: launches.append(args), facts, None, 0, 1 if scratch else 0, 1)
    if case == "valid":
        plan.execute(graph, pack, ExecutionContext(stream=0))
        assert len(launches) == 1 and launches[0][0] == operands
    else:
        with pytest.raises(ValueError, match="storage is smaller" if case == "short" else f"overlaps {role}"):
            plan.execute(graph, pack, ExecutionContext(stream=0))
        assert not launches


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "dtype,name,width",
    [(cudnn.data_type.FLOAT, "float32", 4), (cudnn.data_type.DOUBLE, "float64", 8), (cudnn.data_type.INT8, "int8", 1)],
)
@pytest.mark.parametrize("case", ["valid", "short", "alignment", "overlap", "dtype"])
def test_declared_dtype_controls_binding_validation(monkeypatch, dtype, name, width, case):
    from cudnn.conv.frost import engine_base
    from cudnn.conv.frost.family_analyzer import TensorFacts
    from cudnn.engines.base import ExecutionContext

    # Synthetic addresses never reach a GPU; only the launch recorder may run.
    monkeypatch.setattr(engine_base, "current_device", lambda: 0)
    ptr = 0x100000
    tensor = TensorFacts(1, "image", (1, 1, 1, 4), (4, 1, 4, 1), dtype)
    observed = 4 * width
    scratch = 0
    if case == "alignment":
        ptr = ptr + width // 2 if width > 1 else 0
    elif case == "short":
        observed -= 1
    elif case == "overlap":
        scratch = ptr + 3 * width
    operand = SimpleNamespace(shape=tensor.dim, dtype="bfloat16" if case == "dtype" else name, stride=lambda: tensor.stride)
    pack = SimpleNamespace(
        overridden=False,
        index_of=lambda uid: 0,
        native=SimpleNamespace(pointer=lambda slot: ptr),
        observed_bytes=lambda slot: observed,
        observed_device=lambda slot: (2, 0),
        operands=lambda indices: [operand],
        workspace=scratch,
    )
    launches = []
    plan = engine_base.ConvFamilyPlan(
        "binding fixture", lambda *args: launches.append(args), SimpleNamespace(bindings=(tensor,)), None, 0, 8 if scratch else 0, 1
    )
    if case == "valid":
        plan.execute(None, pack, ExecutionContext(stream=0))
        assert len(launches) == 1
    else:
        reason = {"short": "storage is smaller", "alignment": "aligned pointer", "overlap": "overlaps", "dtype": "dtype"}[case]
        with pytest.raises(ValueError, match=reason):
            plan.execute(None, pack, ExecutionContext(stream=0))
        assert not launches


def test_unmapped_binding_dtype_declines_at_support(monkeypatch):
    from cudnn.conv.frost import engine_base
    from cudnn.conv.frost.family_analyzer import Conv2dAnalysis
    from cudnn.frost import device
    from shared_engine_utils import fixture_engine, make_graph

    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 0))
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    facts = graph._facts_for(engine_base.analyze).require_2d()
    facts = replace(facts, image=replace(facts.image, data_type=None))
    # Isolate the shared support contract from the family's narrower reader.
    monkeypatch.setattr(engine_base, "_prepare_graph", lambda graph: None)
    monkeypatch.setattr(graph, "_facts_for", lambda analyze: Conv2dAnalysis(facts, None))
    with pytest.raises(NotImplementedError, match="dtype"):
        fixture_engine().check_support(graph)
