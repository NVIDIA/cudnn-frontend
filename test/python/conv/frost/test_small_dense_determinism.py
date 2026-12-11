# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small-dense fprop: fixed immutable X/W/bias/residual, one Y, caller scratch.

No backward API or determinism mode. Different reduction variants need not be
byte-equal. Replay and batch tests pin one variant throughout each comparison.
"""

import pytest
import torch
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from small_dense_test_utils import DTYPES, bindings, build_small_dense, check, declarations, reference, require_variant, small_dense_runtime, workspace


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
    "module,variant,geometry",
    [
        ("tree_reduction", 1, dict(co=16, r=3, pad=1)),
        ("pointwise_prefetch", 9, dict(co=24, r=1, pad=0)),
        ("implicit_gemm_split_k", 7, dict(co=24, r=3, pad=1)),
    ],
    ids=["conv-tree-cfg1-n2-ci256-co16-7x9-r3-p1", "tiny-prefetch-cfg9-n2-ci256-co24-7x9-r1-p0", "mma-grid-split-cfg7-n2-ci256-co24-7x9-r3-p1"],
)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
def test_golden(monkeypatch, cudnn_handle, small_dense_runtime, module, variant, geometry, dtype):
    # Keep one small case per module that leads automatic routing. Other
    # configurations retain replay and batch coverage without saved hashes.
    require_variant(variant)
    graph = build_small_dense(
        monkeypatch, handle=cudnn_handle, variant=variant, dtype=dtype, n=2, ci=256, h=7, w=9, suffix=("bias", "residual", "relu"), **geometry
    )
    pack, _ = bindings(graph)
    tensors = declarations(graph)
    inputs = tuple(pack[tensor] for tensor in tensors[:-1])
    output = assert_replays(lambda: run(graph, cudnn_handle, inputs, workspace(graph)), repeats=8)
    input_names = {tensor.name: value for tensor, value in zip(tensors[:-1], inputs)}
    dtype_name = "fp16" if inputs[0].dtype == torch.float16 else "bf16"
    assert_golden(f"conv-small-dense-{module}-cfg{variant}-{dtype_name}", input_names, output)


@pytest.mark.L1
@pytest.mark.parametrize("variant", range(11))
@pytest.mark.parametrize("dtype", DTYPES)
def test_every_config_replays(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype):
    require_variant(variant)
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, variant=variant, dtype=dtype, suffix=("bias", "residual", "relu"))
    pack, _ = bindings(graph)
    inputs = tuple(pack.values())[:-1]
    # assert_replays supplies concurrent unrelated work. Each call owns fresh
    # output and scratch storage while preserving identical operand bytes.
    assert_replays(lambda: run(graph, cudnn_handle, inputs, workspace(graph)), repeats=8)


@pytest.mark.L1
@pytest.mark.parametrize("variant", [0, 3, 6, 7, 8, 9])
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_invariance(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype):
    require_variant(variant)
    shape = dict(variant=variant, dtype=dtype, h=13, w=15, co=24, suffix=("bias", "residual", "relu"))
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
