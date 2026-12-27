# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bytewise replay and batch-invariance detectors for selected-key sparse attention."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays
from selected_reference import ROUTE_IDS, ROUTES, check_reference, pool, rows, run
from test_simplified_sparse_attention import supported_gpu

pytestmark = [pytest.mark.L0, pytest.mark.usefixtures("supported_gpu")]

TOKENS = 4096


def checked_run(query, key, value, indices, lengths):
    actual = run(query, key, value, indices, lengths)
    check_reference(query, key, value, indices, lengths, actual)
    return actual


@pytest.mark.parametrize("heads,topk", ROUTES, ids=ROUTE_IDS)
def test_replay(heads, topk):
    key, value = pool(TOKENS)
    query, indices, lengths = rows(19, heads, topk, TOKENS)
    inputs = (query, key, value, indices, lengths)
    before = [tensor.clone() for tensor in inputs]
    assert_replays(lambda: checked_run(*inputs))
    for tensor, original in zip(inputs, before):
        assert torch.equal(tensor, original), "input mutated"


# h32-k2048: the full batch runs one CTA per row range and a single row one CTA per chunk.
@pytest.mark.parametrize("heads,topk", [(16, 2048), (32, 512), (32, 2048), (96, 2048)], ids=["h16-k2048", "h32-k512", "h32-k2048", "h96-k2048"])
def test_scheduling_boundary(heads, topk):
    count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * 2 + 1
    key, value = pool(TOKENS)
    query, indices, lengths = rows(count, heads, topk, TOKENS)
    full = assert_replays(lambda: checked_run(query, key, value, indices, lengths))
    for row in (0, count // 2, count - 1):
        single = run(query[row : row + 1], key, value, indices[row : row + 1], lengths[row : row + 1])
        assert_bitwise(single, {name: tensor[row : row + 1] for name, tensor in full.items()}, f"row {row} alone")


# A full batch and a single row cover both Hq32 grids; lengths past top-k must read no index slot past top-k.
@pytest.mark.parametrize("heads,topk", [(32, 512), (32, 2048)], ids=["h32-k512", "h32-k2048"])
def test_lengths_past_topk(heads, topk):
    count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * 2 + 1
    key, value = pool(TOKENS)
    query, indices, _ = rows(count, heads, topk, TOKENS)
    full = torch.full((count,), topk, dtype=torch.int32, device="cuda")
    over = full + torch.tensor([1, 7, 1 << 20], dtype=torch.int32, device="cuda").repeat(count)[:count]
    assert_bitwise(run(query, key, value, indices, over), run(query, key, value, indices, full), "lengths past top-k, full batch")
    single = run(query[:1], key, value, indices[:1], over[:1])
    assert_bitwise(single, run(query[:1], key, value, indices[:1], full[:1]), "lengths past top-k, one row")


# The CTA that owns the last row must not read the length one past it.
@pytest.mark.parametrize("heads,topk", [(32, 512), (32, 2048)], ids=["h32-k512", "h32-k2048"])
def test_length_past_last_row(heads, topk):
    count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * 2 + 1
    key, value = pool(TOKENS)
    for batch in (count, 1):
        query, indices, lengths = rows(batch, heads, topk, TOKENS)
        results = []
        for trailing in (0, -1, 1 << 30):
            backing = torch.cat([lengths, torch.tensor([trailing], dtype=torch.int32, device="cuda")])
            results.append(run(query, key, value, indices, backing[:batch]))
        assert_bitwise(results[1], results[0], f"{batch} rows, trailing -1")
        assert_bitwise(results[2], results[0], f"{batch} rows, trailing 2^30")


@pytest.mark.parametrize("heads,topk", ROUTES, ids=ROUTE_IDS)
def test_batch_invariance(heads, topk):
    key, value = pool(TOKENS)
    target = rows(23, heads, topk, TOKENS, seed=3)
    neighbor = rows(9, heads, topk, TOKENS, seed=31)
    changed = rows(9, heads, topk, TOKENS, seed=99)
    alone = checked_run(target[0], key, value, *target[1:])

    def packed(layout, slot):
        query, indices, lengths = (torch.cat([part[i] for part in layout]) for i in range(3))
        actual = checked_run(query, key, value, indices, lengths)
        offset = sum(part[0].shape[0] for part in layout[:slot])
        stop = offset + target[0].shape[0]
        return {name: tensor[offset:stop] for name, tensor in actual.items()}

    for label, layout, slot in (
        ("insert", [target, neighbor], 0),
        ("reorder", [neighbor, target], 1),
        ("duplicate", [target, target], 1),
        ("changed neighbor", [changed, target], 1),
    ):
        assert_bitwise(packed(layout, slot), alone, label)

    # Remove neighbors: each target row alone.
    for row in (0, 1, 2, 22):
        single = checked_run(target[0][row : row + 1], key, value, target[1][row : row + 1], target[2][row : row + 1])
        assert_bitwise(single, {name: tensor[row : row + 1] for name, tensor in alone.items()}, f"row {row} alone")

    # Relocate the selected keys inside a larger cache; the gathered data is unchanged.
    shift = 1536
    big_key, big_value = pool(TOKENS + shift, seed=77)
    big_key[shift:].copy_(key)
    big_value[shift:].copy_(value)
    moved = checked_run(target[0], big_key, big_value, target[1] + shift, target[2])
    assert_bitwise(moved, alone, "relocated cache")


@pytest.mark.parametrize("heads,topk", ROUTES, ids=ROUTE_IDS)
def test_golden(heads, topk):
    key, value = pool(1024)
    query, indices, lengths = rows(5, heads, topk, 1024)
    actual = assert_replays(lambda: checked_run(query, key, value, indices, lengths))
    from cutlass.base_dsl.version_info import CUDA_VERSION

    tensors = {"q": query, "k": key, "v": value, "indices": indices, "lengths": lengths}
    assert_golden(f"ssa-selected-cu{CUDA_VERSION.major}.{CUDA_VERSION.minor}-h{heads}-k{topk}-fprop", tensors, actual)
