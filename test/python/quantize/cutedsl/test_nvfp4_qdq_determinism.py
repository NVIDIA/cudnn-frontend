# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L0 bitwise replay determinism and batch/expert invariance tests for NVFP4 QDQ and amax."""

from __future__ import annotations

import pytest
import torch

import cudnn
from cudnn.frost.buffers import cutedsl_requirement_error
from determinism_utils import assert_bitwise, assert_replays

from nvfp4_qdq_reference import CORE_QDQ_CONFIGS, config_id, make_test_tensor

_dsl_error = cutedsl_requirement_error("NVFP4 QDQ", floor=(4, 8, 0), require_installed=True)
if _dsl_error is not None:
    pytest.skip(_dsl_error, allow_module_level=True)

_CC = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(
        _CC not in ((10, 0), (10, 3), (10, 7)),
        reason="NVFP4 QDQ requires SM100, SM103, or SM107; found " + ("no CUDA" if _CC is None else f"SM{_CC[0]}{_CC[1]}"),
    ),
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_single_replay_and_row_invariance(dtype, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    x = make_test_tensor((135, 256), dtype, "boundary", device, seed=1201)
    amax = cudnn.ops.nvfp4_amax_forward(x)

    # Bitwise replay under concurrent GPU scheduling pressure with fresh allocations.
    full = assert_replays(lambda: {"y": cudnn.ops.nvfp4_qdq_forward(x, amax, **cfg)})["y"]

    # With per-tensor amax held fixed, each row's QDQ bytes depend only on that row.
    rows = [129, 0, 129, 134, 17]
    assert_bitwise(
        {"y": cudnn.ops.nvfp4_qdq_forward(x[rows].contiguous(), amax, **cfg)},
        {"y": full[rows]},
        f"row reorder/duplicate {dtype} {config_id(cfg)}",
    )
    assert_bitwise(
        {"y": cudnn.ops.nvfp4_qdq_forward(x[129:130].contiguous(), amax, **cfg)},
        {"y": full[129:130]},
        f"single row {dtype} {config_id(cfg)}",
    )

    # Mutating neighbor rows while holding amax fixed must not change target rows.
    y = x.clone()
    y[:129] = make_test_tensor((129, 256), dtype, "random", device, seed=1202)
    mutated = cudnn.ops.nvfp4_qdq_forward(y, amax, **cfg)
    assert_bitwise({"y": mutated[129:]}, {"y": full[129:]}, f"neighbor mutation {dtype} {config_id(cfg)}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("cfg", CORE_QDQ_CONFIGS, ids=config_id)
@torch.inference_mode()
def test_nvfp4_qdq_grouped_replay_and_expert_invariance(dtype, cfg):
    device = torch.device("cuda", torch.cuda.current_device())
    num_experts = 12
    xs = [make_test_tensor((64, 256), dtype, "boundary" if i % 2 == 0 else "random", device, seed=1300 + i) for i in range(num_experts)]
    amaxes = cudnn.ops.nvfp4_amax_grouped_forward(xs)
    ptr_table = torch.tensor(
        [w.data_ptr() for w in xs] + [a.data_ptr() for a in amaxes],
        dtype=torch.int64,
        device=device,
    )

    # Replay under scheduling pressure for chunked inline and pointer-table paths.
    ref_chunked = assert_replays(lambda: {f"e{i}": t for i, t in enumerate(cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, **cfg))})
    ref_meta = assert_replays(lambda: {f"e{i}": t for i, t in enumerate(cudnn.ops.nvfp4_qdq_grouped_forward(xs, amaxes, ptr_table=ptr_table, **cfg))})
    assert_bitwise(ref_meta, ref_chunked, f"meta vs chunked {dtype} {config_id(cfg)}")

    # Expert invariance: alone, inline-4 subset, reordered, duplicated, and with mutated/non-finite neighbors.
    order = [11, 0, 11, 7, 3]
    reordered = cudnn.ops.nvfp4_qdq_grouped_forward([xs[i] for i in order], [amaxes[i] for i in order], **cfg)
    assert_bitwise(
        {f"r{pos}": out for pos, out in enumerate(reordered)},
        {f"r{pos}": ref_chunked[f"e{i}"] for pos, i in enumerate(order)},
        f"expert reorder/duplicate {dtype} {config_id(cfg)}",
    )
    assert_bitwise(
        {"alone": cudnn.ops.nvfp4_qdq_forward(xs[7], amaxes[7], **cfg)},
        {"alone": ref_chunked["e7"]},
        f"single vs grouped {dtype} {config_id(cfg)}",
    )

    # Replace neighbors with infs/zeros; expert 7 must remain bit-exact.
    noisy = list(xs)
    noisy[0] = make_test_tensor((64, 256), dtype, "infs", device, seed=1399)
    noisy[6] = make_test_tensor((64, 256), dtype, "zeros", device, seed=1398)
    noisy_amaxes = cudnn.ops.nvfp4_amax_grouped_forward(noisy)
    noisy_outs = cudnn.ops.nvfp4_qdq_grouped_forward(noisy, noisy_amaxes, **cfg)
    assert_bitwise({"e7": noisy_outs[7]}, {"e7": ref_chunked["e7"]}, f"noisy neighbor isolation {dtype} {config_id(cfg)}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@torch.inference_mode()
def test_nvfp4_amax_replay_and_expert_invariance(dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    xs = [make_test_tensor((256, 512), dtype, "boundary" if i % 2 == 0 else "random", device, seed=1400 + i) for i in range(10)]
    xs_orig = [x.clone() for x in xs]

    ref = assert_replays(lambda: {f"a{i}": t for i, t in enumerate(cudnn.ops.nvfp4_amax_grouped_forward(xs))})

    # Expert invariance across single vs grouped and reordered groups.
    for idx in (0, 5, 9):
        assert_bitwise({"a": cudnn.ops.nvfp4_amax_forward(xs[idx])}, {"a": ref[f"a{idx}"]}, f"amax alone[{idx}]")

    order = [9, 3, 9, 0]
    reordered = cudnn.ops.nvfp4_amax_grouped_forward([xs[i] for i in order])
    assert_bitwise(
        {f"r{pos}": out for pos, out in enumerate(reordered)},
        {f"r{pos}": ref[f"a{i}"] for pos, i in enumerate(order)},
        f"amax reorder {dtype}",
    )

    # Canonical NaN replay determinism across multiple CTAs with distinct NaN payloads.
    nan_x = make_test_tensor((256, 512), dtype, "random", device, seed=1499)
    nan_u16 = nan_x.view(torch.uint16)
    nan_u16[1, 3] = 0x7FC1 if dtype == torch.bfloat16 else 0x7E01
    nan_u16[200, 500] = 0xFFFF
    first_bits = cudnn.ops.nvfp4_amax_forward(nan_x).view(torch.int32).clone()
    assert int(first_bits.item()) == 0x7FC00000
    for _ in range(8):
        cur_bits = cudnn.ops.nvfp4_amax_forward(nan_x).view(torch.int32)
        assert torch.equal(cur_bits, first_bits)

    # Inputs were not mutated.
    for orig, cur in zip(xs_orig, xs, strict=True):
        assert_bitwise({"x": cur}, {"x": orig}, "amax input non-mutation")
