# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant collectives: ``cudnn.ops.<collective>_forward(..., batch_invariant=True)`` and the ``pygraph`` collective nodes.

Every collective in both forms is compared byte for byte with an independent CPU reference, over gloo ranks sharing one
GPU and over NCCL ranks with a GPU each; the graph execute is checked for allocations, host synchronization and CUDA
graph replay; the declines and argument errors name their reason.
"""

import pytest
import torch
import torch.distributed as dist

import cudnn
from communication.batch_invariant.collective_workers import execute_contract_worker, reference_worker
from cudnn.engines import manifest

_DT = cudnn.data_type


@pytest.mark.parametrize(
    "backend, world",
    [
        pytest.param("gloo", 3, marks=pytest.mark.L0, id="gloo-3"),
        pytest.param("nccl", 2, marks=pytest.mark.L0, id="nccl-2"),
        pytest.param("gloo", 2, marks=pytest.mark.L1, id="gloo-2"),
        pytest.param("gloo", 4, marks=pytest.mark.L1, id="gloo-4"),
        pytest.param("nccl", 4, marks=pytest.mark.L1, id="nccl-4"),
    ],
)
def test_collectives_match_the_reference(spawn_ranks, backend, world):
    spawn_ranks(reference_worker, backend, world)


@pytest.mark.L0
def test_graph_execute_allocates_nothing_never_blocks_and_replays_in_a_cuda_graph(spawn_ranks):
    spawn_ranks(execute_contract_worker, "nccl", 1)


@pytest.fixture
def one_rank_group(tmp_path):
    if dist.is_initialized():
        pytest.skip("this process already has a torch.distributed process group")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _graph(kind="all_reduce", dtype=_DT.BFLOAT16, strides=(64, 1), compute=_DT.FLOAT, **attrs):
    graph = cudnn.pygraph(io_data_type=dtype, compute_data_type=compute)
    x = graph.tensor(dim=[8, 64], stride=list(strides), data_type=dtype, name="x")
    y = getattr(graph, kind)(x, **attrs)
    y.set_output(True)
    return graph, y


def _two_collectives():
    graph, y = _graph()
    y.set_output(False)
    graph.all_reduce(y).set_output(True)
    return graph, None


def _declared_output_dims():
    graph, y = _graph()
    y.set_dim([4, 64]).set_stride([64, 1])
    return graph, y


_DECLINES = {
    "int32 all_reduce": (lambda: _graph(dtype=_DT.INT32), "adds BF16, FP16 or FP32"),
    "half compute": (lambda: _graph(compute=_DT.HALF), "adds in FP32"),
    "root outside the group": (lambda: _graph("reduce", root=1), "root must be a rank"),
    "boolean root": (lambda: _graph("broadcast", root=True), "root must be a rank"),
    "two collectives": (_two_collectives, "exactly one collective node"),
    "declared output dims": (_declared_output_dims, "maps input dims"),
    "strided input": (lambda: _graph(strides=(128, 1)), "dense row-major"),
}


@pytest.mark.L0
@pytest.mark.parametrize("case", sorted(_DECLINES))
def test_graph_decline_names_the_reason(one_rank_group, case):
    build, token = _DECLINES[case]
    graph, _ = build()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=token):
        graph.build()


@pytest.mark.L0
def test_graph_rejects_tuning_knobs(one_rank_group):
    graph, _ = _graph()
    family = next(row for row in manifest.MANIFEST if row.name == "communication")
    graph.create_execution_plan(family.engine_id + family.slots["batch_invariant_collective"].slot, {cudnn.knob_type.TILE_M: 128})
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="accepts no tuning knobs"):
        graph.build_plans()


@pytest.mark.L0
def test_batch_invariant_note_offers_the_collective_engine(one_rank_group):
    graph, _ = _graph("all_gather", dtype=_DT.INT32)  # a copying collective moves any whole-byte dtype
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.create_execution_plans()
    family = next(row for row in manifest.MANIFEST if row.name == "communication")
    assert [plan.engine_id for plan in graph.plans] == [family.engine_id + family.slots["batch_invariant_collective"].slot]
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine.name == "batch_invariant_collective"
    assert graph.get_workspace_size() == 0


@pytest.mark.L0
def test_graph_without_a_process_group_names_it():
    if dist.is_initialized():
        pytest.skip("this process already has a torch.distributed process group")
    with pytest.raises(RuntimeError, match="initialized torch.distributed"):
        _graph("all_gather")[0].build()


@pytest.mark.L0
def test_graph_group_must_be_a_process_group(one_rank_group):
    with pytest.raises(TypeError, match="ProcessGroup"):
        _graph("reduce_scatter", group="world")[0].build()


@pytest.mark.L0
def test_direct_call_without_a_process_group_names_it():
    if dist.is_initialized():
        pytest.skip("this process already has a torch.distributed process group")
    with pytest.raises(RuntimeError, match="initialized torch.distributed"):
        cudnn.ops.all_reduce_forward(torch.ones(4, 8, device="cuda"), batch_invariant=True)


_ON = dict(batch_invariant=True)
_ARGUMENT_ERRORS = {
    "batch_invariant not requested": (lambda: cudnn.ops.all_reduce_forward(torch.ones(4, 8, device="cuda")), ValueError, "batch_invariant=True"),
    "host tensor": (lambda: cudnn.ops.all_gather_forward(torch.ones(4, 8), **_ON), ValueError, "CUDA"),
    "non-contiguous": (lambda: cudnn.ops.all_reduce_forward(torch.ones(8, 4, device="cuda").t(), **_ON), ValueError, "contiguous"),
    "integer sum": (lambda: cudnn.ops.reduce_scatter_forward(torch.ones(4, 8, dtype=torch.int32, device="cuda"), **_ON), ValueError, "dtype"),
    "zero dimensions": (lambda: cudnn.ops.broadcast_forward(torch.ones((), device="cuda"), **_ON), ValueError, "dimension"),
    "root outside the group": (lambda: cudnn.ops.reduce_forward(torch.ones(4, 8, device="cuda"), root=1, **_ON), ValueError, "root"),
    "boolean root": (lambda: cudnn.ops.scatter_forward(torch.ones(4, 8, device="cuda"), root=False, **_ON), ValueError, "root"),
    "group of another type": (lambda: cudnn.ops.all_to_all_forward(torch.ones(4, 8, device="cuda"), group=0, **_ON), TypeError, "ProcessGroup"),
}


@pytest.mark.L0
@pytest.mark.parametrize("case", sorted(_ARGUMENT_ERRORS))
def test_direct_call_argument_errors(one_rank_group, case):
    call, error, token = _ARGUMENT_ERRORS[case]
    with pytest.raises(error, match=token):
        call()
